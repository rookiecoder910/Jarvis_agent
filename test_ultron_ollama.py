"""OllamaClient resource lifecycle, caching and cancellation. No real Ollama: HTTP is patched."""
import json
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from jarvis_brain import OllamaClient
from jarvis_config import Config

HOST = "http://ollama.test:11434"


def ok(body=None, status=200):
    response = Mock(ok=status < 400, status_code=status, text=json.dumps(body or {}))
    response.json.return_value = body or {}
    if status >= 400:
        response.raise_for_status.side_effect = RuntimeError(f"HTTP {status}")
    return response


def stream(*objects):
    response = Mock(ok=True, status_code=200)
    response.iter_lines.return_value = [json.dumps(o) for o in objects]
    return response


class OllamaCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = Config(os.path.join(self.tmp.name, "config.json"))
        self.cfg.set("brain", "host", HOST)          # never the real local server
        self.cfg.set("brain", "num_ctx", 8192)
        self.client = OllamaClient(self.cfg)
        self.reset()
        self.addCleanup(self.reset)

    def reset(self):
        OllamaClient.forget_cache()
        OllamaClient._owned.clear()
        OllamaClient._server_proc = None


class ReleaseTests(OllamaCase):
    def test_release_unloads_only_models_this_process_loaded(self):
        done = stream({"message": {"content": "hi"}, "done": True, "load_duration": 12_000_000_000})
        warm = stream({"message": {"content": "hi"}, "done": True, "load_duration": 9_000_000})
        with patch("jarvis_brain.requests.post", side_effect=[done, warm]):
            self.client.chat_stream([], lambda _: None, threading.Event(), model_override="mine")
            self.client.chat_stream([], lambda _: None, threading.Event(), model_override="already-loaded")
        self.assertEqual(self.client.owned_models(), ["mine"])
        with patch("jarvis_brain.requests.post", return_value=ok()) as post:
            result = self.client.release()
        self.assertEqual(result["unloaded"], ["mine"])
        self.assertEqual(post.call_count, 1)
        self.assertEqual(post.call_args.args[0], HOST + "/api/generate")
        self.assertEqual(post.call_args.kwargs["json"], {"model": "mine", "keep_alive": 0})

    def test_warm_claims_a_model_only_if_it_was_not_already_in_memory(self):
        ps = ok({"models": [{"name": "theirs"}]})
        with patch("jarvis_brain.requests.get", return_value=ps), \
                patch("jarvis_brain.requests.post", return_value=ok()):
            self.assertIsNone(self.client.warm("theirs"))
            self.assertIsNone(self.client.warm("mine"))
        self.assertEqual(self.client.owned_models(), ["mine"])

    def test_warm_does_not_claim_when_loaded_state_is_unknown_or_load_fails(self):
        with patch("jarvis_brain.requests.get", side_effect=OSError("down")), \
                patch("jarvis_brain.requests.post", return_value=ok()):
            self.assertIsNone(self.client.warm("unknown"))
        with patch("jarvis_brain.requests.get", return_value=ok({"models": []})), \
                patch("jarvis_brain.requests.post", return_value=ok({"error": "out of memory"}, 500)):
            self.assertEqual(self.client.warm("too-big"), "out of memory")
        self.assertEqual(self.client.owned_models(), [])

    def test_release_is_idempotent_and_never_raises(self):
        OllamaClient._owned.update({(HOST, "a"), (HOST, "b")})
        with patch("jarvis_brain.requests.post", side_effect=[OSError("server gone"), ok()]) as post:
            first = self.client.release()
            second = self.client.release()
            third = OllamaClient(self.cfg).release(stop_server=True)
        self.assertEqual((first["failed"], first["unloaded"]), (["a"], ["b"]))
        self.assertEqual(second, {"unloaded": [], "failed": [], "server_stopped": False})
        self.assertEqual(third, second)
        self.assertEqual(post.call_count, 2)

    def test_release_never_stops_a_server_it_did_not_start(self):
        with patch("jarvis_brain.requests.post", return_value=ok()), \
                patch("jarvis_brain.subprocess.Popen") as popen, \
                patch("jarvis_brain.subprocess.run") as run, patch("os.kill") as kill:
            result = self.client.release(stop_server=True)
        self.assertFalse(result["server_stopped"])
        popen.assert_not_called()
        run.assert_not_called()
        kill.assert_not_called()

    def test_server_started_here_stops_only_when_asked(self):
        proc = Mock(pid=4242)
        proc.poll.return_value = None
        with patch.object(self.client, "find_ollama", return_value="ollama.exe"), \
                patch("jarvis_brain.subprocess.Popen", return_value=proc), \
                patch.object(OllamaClient, "server_log_path", return_value=os.path.join(self.tmp.name, "serve.log")):
            self.cfg.set("brain", "ollama_window", "hidden")
            self.client.start_server()
        self.assertIs(OllamaClient._server_proc, proc)
        with patch("jarvis_brain.requests.post", return_value=ok()):
            self.assertFalse(self.client.release()["server_stopped"])
            proc.terminate.assert_not_called()
            with patch("psutil.Process", side_effect=RuntimeError("no children lookup")):
                self.assertTrue(self.client.release(stop_server=True)["server_stopped"])
            proc.terminate.assert_called_once()
            self.assertFalse(self.client.release(stop_server=True)["server_stopped"])
        proc.terminate.assert_called_once()

    def test_server_that_already_exited_is_not_terminated(self):
        proc = Mock(pid=4242)
        proc.poll.return_value = 1                    # e.g. another server already held the port
        OllamaClient._server_proc = proc
        self.assertFalse(self.client.release(stop_server=True)["server_stopped"])
        proc.terminate.assert_not_called()


class RequestSettingsTests(OllamaCase):
    def test_keep_alive_and_context_are_sent_on_chat_and_warm(self):
        self.cfg.set("brain", "keep_alive", "5m")
        with patch("jarvis_brain.requests.post", return_value=stream({"done": True})) as post:
            self.client.chat_stream([], lambda _: None, threading.Event(), model_override="m")
        chat = post.call_args.kwargs["json"]
        self.assertEqual(chat["keep_alive"], "5m")
        self.assertEqual(chat["options"]["num_ctx"], 8192)
        with patch("jarvis_brain.requests.get", return_value=ok({"models": []})), \
                patch("jarvis_brain.requests.post", return_value=ok()) as post:
            self.client.warm("m")
        warm = post.call_args.kwargs["json"]
        self.assertEqual(warm["keep_alive"], "5m")
        # Same context as chat: otherwise Ollama reloads the model on the first request.
        self.assertEqual(warm["options"], {"num_ctx": 8192})

    def test_keep_alive_default_and_no_context_when_automatic(self):
        self.cfg.set("brain", "keep_alive", "")
        self.cfg.set("brain", "num_ctx", 0)
        self.assertEqual(self.client.keep_alive(), "30m")
        with patch("jarvis_brain.requests.get", return_value=ok({"models": []})), \
                patch("jarvis_brain.requests.post", return_value=ok()) as post:
            self.client.warm("m")
        self.assertNotIn("options", post.call_args.kwargs["json"])
        self.cfg.set("brain", "keep_alive", 0)
        self.assertEqual(self.client.keep_alive(), 0)

    def test_new_config_defaults(self):
        self.assertIs(Config(os.path.join(self.tmp.name, "fresh.json")).get("brain", "unload_on_exit"), True)
        self.assertEqual(Config(os.path.join(self.tmp.name, "fresh.json")).get("brain", "keep_alive"), "30m")


class CacheTests(OllamaCase):
    def test_model_list_is_cached_then_expires(self):
        tags = ok({"models": [{"name": "m1", "size": 5}]})
        with patch("jarvis_brain.requests.get", return_value=tags) as get, \
                patch("jarvis_brain.time.monotonic", return_value=100.0) as clock:
            self.assertTrue(self.client.is_up())
            self.assertEqual(self.client.list_models(), ["m1"])
            self.assertEqual(OllamaClient(self.cfg).size_of("m1"), 5)      # shared across clients
            self.assertEqual(get.call_count, 1)
            self.client.list_models_info(fresh=True)
            self.assertEqual(get.call_count, 2)
            clock.return_value = 100.0 + OllamaClient.TAGS_TTL + 0.1
            self.client.list_models()
            self.assertEqual(get.call_count, 3)

    def test_failure_is_not_cached_and_clears_stale_answer(self):
        tags = ok({"models": [{"name": "m1", "size": 5}]})
        with patch("jarvis_brain.requests.get", return_value=tags):
            self.assertTrue(self.client.is_up())
        with patch("jarvis_brain.requests.get", side_effect=OSError("refused")) as get, \
                patch.object(OllamaClient, "_port_open", return_value=True):
            self.assertTrue(self.client.is_up())                  # within the short TTL, server still listening
            self.assertEqual(get.call_count, 0)
            with self.assertRaises(OSError):
                self.client.list_models_info(fresh=True)
            self.assertFalse(self.client.is_up())                 # stale answer dropped
            self.assertFalse(self.client.is_up())
            self.assertEqual(get.call_count, 3)

    def test_dead_server_is_noticed_at_once_despite_the_cached_model_list(self):
        with patch("jarvis_brain.requests.get", return_value=ok({"models": [{"name": "m1"}]})):
            self.assertTrue(self.client.is_up())
        with patch("jarvis_brain.requests.get", return_value=ok({"models": [{"name": "m1"}]})) as get, \
                patch.object(OllamaClient, "_port_open", return_value=False) as probe:
            self.assertFalse(self.client.is_up())                 # nothing is listening any more
            self.assertEqual(get.call_count, 0)                   # known without an HTTP round trip
            probe.assert_called_once_with(HOST)
            self.assertTrue(self.client.is_up())                  # cache was dropped: this asks the server
            self.assertEqual(get.call_count, 1)

    def test_port_probe(self):
        with patch("jarvis_brain.socket.create_connection") as connect:
            self.assertTrue(self.client._port_open("http://127.0.0.1:11434"))
            self.assertEqual(connect.call_args.args[0], ("127.0.0.1", 11434))
            connect.side_effect = ConnectionRefusedError()
            self.assertFalse(self.client._port_open("http://127.0.0.1:11434"))

    def test_failed_chat_request_drops_the_cached_model_list(self):
        with patch("jarvis_brain.requests.get", return_value=ok({"models": [{"name": "m1"}]})):
            self.assertTrue(self.client.is_up())
        with patch("jarvis_brain.requests.post", side_effect=OSError("refused")), self.assertRaises(OSError):
            self.client.chat_stream([], lambda _: None, threading.Event(), model_override="m1")
        with patch("jarvis_brain.requests.get", side_effect=OSError("refused")):
            self.assertFalse(self.client.is_up())

    def test_capabilities_are_cached_expire_and_report_missing_models(self):
        show = ok({"capabilities": ["completion", "tools"]})
        with patch("jarvis_brain.requests.post", return_value=show) as post, \
                patch("jarvis_brain.time.monotonic", return_value=50.0) as clock:
            self.assertEqual(self.client.capabilities("m1"), ["completion", "tools"])
            self.assertIn("tools", OllamaClient(self.cfg).capabilities("m1"))
            self.assertEqual(post.call_count, 1)
            self.assertEqual(post.call_args.args[0], HOST + "/api/show")
            self.client.capabilities("m2")
            self.assertEqual(post.call_count, 2)
            clock.return_value = 50.0 + OllamaClient.SHOW_TTL + 1
            self.client.capabilities("m1")
            self.assertEqual(post.call_count, 3)
        with patch("jarvis_brain.requests.post", return_value=ok({}, 404)) as post:
            self.assertIsNone(self.client.capabilities("absent"))
            self.assertIsNone(self.client.capabilities("absent"))      # "missing" is never cached
            self.assertEqual(post.call_count, 2)


class BlockingResponse:
    """A streamed reply that yields its first lines, then waits like a busy model."""
    ok, status_code = True, 200

    def __init__(self, lines=()):
        self.lines, self.closed = list(lines), threading.Event()

    def iter_lines(self, decode_unicode=True):
        yield from self.lines
        if not self.closed.wait(10):
            raise AssertionError("stream was never closed")
        raise ConnectionError("connection closed while reading")

    def close(self):
        self.closed.set()


class CancelTests(OllamaCase):
    def run_cancelled(self, response):
        cancel, tokens, result = threading.Event(), [], {}
        def work():
            try:
                with patch("jarvis_brain.requests.post", return_value=response):
                    result["text"] = self.client.chat_stream([], tokens.append, cancel, model_override="m")
            except Exception as e:
                result["error"] = e
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        time.sleep(0.3)
        self.assertTrue(thread.is_alive())            # still waiting on the model
        started = time.monotonic()
        cancel.set()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        return result, tokens, time.monotonic() - started

    def test_cancel_while_waiting_for_first_token_returns_promptly(self):
        response = BlockingResponse()
        result, tokens, took = self.run_cancelled(response)
        self.assertLess(took, 1.0)
        self.assertEqual(result, {"text": ""})
        self.assertTrue(response.closed.is_set())      # tells Ollama to stop generating

    def test_cancel_mid_stream_keeps_text_so_far(self):
        response = BlockingResponse([json.dumps({"message": {"content": "Hello"}})])
        result, tokens, took = self.run_cancelled(response)
        self.assertLess(took, 1.0)
        self.assertEqual((result, tokens), ({"text": "Hello"}, ["Hello"]))

    def test_cancel_before_the_model_answers_returns_promptly_and_closes_the_late_reply(self):
        # Ollama sends no headers until the first token: the POST itself blocks.
        arrive, late = threading.Event(), stream({"message": {"content": "late"}, "done": True})
        def slow_post(*args, **kwargs):
            arrive.wait(10)
            return late
        cancel, result = threading.Event(), {}
        with patch("jarvis_brain.requests.post", side_effect=slow_post), \
                patch("jarvis_brain.requests.get", return_value=ok({"models": []})):
            thread = threading.Thread(target=lambda: result.update(
                text=self.client.chat_stream([], lambda _: None, cancel, model_override="m")), daemon=True)
            thread.start()
            time.sleep(0.3)
            self.assertTrue(thread.is_alive())
            started = time.monotonic()
            cancel.set()
            thread.join(3)
            self.assertLess(time.monotonic() - started, 1.0)
            self.assertEqual(result, {"text": ""})
            late.close.assert_not_called()
            arrive.set()                              # the reply turns up after we gave up
            deadline = time.monotonic() + 3
            while not late.close.called and time.monotonic() < deadline:
                time.sleep(0.02)
            late.close.assert_called()                # closing it stops the generation
            while self.client.owned_models() != ["m"] and time.monotonic() < deadline:
                time.sleep(0.02)
        # It was not in memory when we gave up, so the load it triggered is ours to undo.
        self.assertEqual(self.client.owned_models(), ["m"])

    def test_request_errors_still_surface_from_the_helper_thread(self):
        with patch("jarvis_brain.requests.post", side_effect=ConnectionError("refused")), \
                self.assertRaises(ConnectionError):
            self.client.chat_stream([], lambda _: None, threading.Event(), model_override="m")

    def test_abort_wakes_a_blocked_socket_read(self):
        import socket
        from jarvis_brain import _abort_response
        ours, theirs = socket.socketpair()
        self.addCleanup(ours.close)
        self.addCleanup(theirs.close)
        got = []
        def read():
            try:
                got.append(ours.recv(10))
            except OSError as e:                      # Windows reports the abort as an error
                got.append(e)
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        time.sleep(0.1)
        response = Mock()
        response.raw.connection.sock = ours
        _abort_response(response)
        reader.join(2)
        self.assertFalse(reader.is_alive())
        self.assertTrue(got and (got[0] == b"" or isinstance(got[0], OSError)))
        response.close.assert_not_called()            # close() would wait for the read

    def test_cancel_wakes_a_real_stalled_http_stream(self):
        """Through the real requests stack: a local server sends one token, then stalls."""
        import http.server
        release = threading.Event()
        class Stalled(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")     # as Ollama streams
                self.end_headers()
                line = json.dumps({"message": {"content": "Hel"}}).encode() + b"\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                self.wfile.flush()
                release.wait(10)
            def log_message(self, *args):
                pass
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stalled)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(release.set)
        self.cfg.set("brain", "host", f"http://127.0.0.1:{server.server_address[1]}")
        cancel, tokens, result = threading.Event(), [], {}
        thread = threading.Thread(target=lambda: result.update(
            text=self.client.chat_stream([], tokens.append, cancel, model_override="m")), daemon=True)
        thread.start()
        deadline = time.monotonic() + 5
        while not tokens and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(tokens, ["Hel"])
        time.sleep(0.2)
        self.assertTrue(thread.is_alive())            # blocked in the socket read
        started = time.monotonic()
        cancel.set()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertEqual(result, {"text": "Hel"})

    def test_cancel_already_set_makes_no_request(self):
        cancel = threading.Event()
        cancel.set()
        with patch("jarvis_brain.requests.post") as post:
            self.assertEqual(self.client.chat_stream([], lambda _: None, cancel, model_override="m"), "")
        post.assert_not_called()

    def test_broken_stream_without_cancel_still_raises(self):
        response = Mock(ok=True, status_code=200)
        response.iter_lines.return_value = ["{not json"]
        with patch("jarvis_brain.requests.post", return_value=response), self.assertRaises(ValueError):
            self.client.chat_stream([], lambda _: None, threading.Event(), model_override="m")

    def test_no_watcher_threads_left_after_a_normal_reply(self):
        with patch("jarvis_brain.requests.post", return_value=stream({"message": {"content": "x"}, "done": True})):
            self.client.chat_stream([], lambda _: None, threading.Event(), model_override="m")
        time.sleep(0.2)
        self.assertFalse([t for t in threading.enumerate() if t.name == "ollama-cancel"])


if __name__ == "__main__":
    unittest.main()
