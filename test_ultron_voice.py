"""Voice: wake-name matching, self-trigger protection, microphone reconnection,
spoken Hindi/Hinglish commands and reply-latency bookkeeping.

Simulated tests only: there is no real microphone, speaker or speech model here.
The microphone is a scripted stand-in for the audio library, so these tests show
the logic is right, not that a particular headset behaves.
"""
import queue
import threading
import time
import unittest
import unittest.mock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import ultron_wake
import ultron_workflows as wf
from jarvis_mic import MicHub, record_utterance
from jarvis_voice import Speaker
from test_ultron_engine import Base
from ultron_task import classify, strip_wake


class WakeName(unittest.TestCase):
    def test_exact_name_anywhere(self):
        self.assertEqual(ultron_wake.find("Ultron, open Brave"), ("open Brave", "exact"))
        self.assertEqual(ultron_wake.find("okay so ultron what time is it"), ("what time is it", "exact"))
        self.assertEqual(ultron_wake.find("Ultron."), ("", "exact"))

    def test_mis_heard_name_is_accepted_only_at_the_start(self):
        for heard in ("Altron, Brave kholo", "hey ultran Brave kholo", "Al Tron, Brave kholo", "Oltron Brave kholo",
                      "अल्ट्रॉन Brave kholo", "Jarvis, Brave kholo", "arre altron, Brave kholo"):
            self.assertEqual(ultron_wake.find(heard), ("Brave kholo", "lead"), heard)
        # in the middle of a sentence it is only a candidate; the caller applies a stricter rule
        self.assertEqual(ultron_wake.find("I watched Altron yesterday")[1], "loose")

    def test_similar_words_and_ordinary_speech_do_not_wake(self):
        for heard in ("voltron is on tv", "ultrasound report", "all electronics are on sale", "the poltroon ran",
                      "open notepad", "", "ultra on"):
            self.assertIsNone(ultron_wake.find(heard), heard)

    def test_custom_wake_word_is_matched_exactly(self):
        self.assertEqual(ultron_wake.find("Friday, lights off", "friday"), ("lights off", "exact"))
        self.assertIsNone(ultron_wake.find("Altron, lights off", "friday"))
        self.assertIsNone(ultron_wake.find("fridays are busy", "friday"))

    def test_name_is_removed_before_a_request_is_interpreted(self):
        for said in ("Ultron, open notepad", "hey Altron open notepad", "Al-Tron: open notepad", "Jarvis open notepad",
                     "अल्ट्रॉन, open notepad"):
            self.assertEqual(strip_wake(said), "open notepad", said)
        self.assertEqual(strip_wake("ultronic devices are new"), "ultronic devices are new")
        self.assertEqual(classify("Altron, Brave kholo"), "app_launch")


class EchoGuard(unittest.TestCase):
    def test_own_sentence_coming_back_is_an_echo(self):
        spoken = ["Good evening, sir.", "Ultron online.", "All systems are under my control."]
        self.assertTrue(ultron_wake.is_echo("Ultron online all systems are under my control", spoken))
        self.assertTrue(ultron_wake.is_echo("ultron online", spoken))
        self.assertTrue(ultron_wake.is_echo("all systems under my control", spoken))     # a word dropped by recognition

    def test_a_real_command_is_not_an_echo(self):
        spoken = ["Launch requested for notepad.", "Ultron online."]
        self.assertFalse(ultron_wake.is_echo("Ultron, open notepad and write hello", spoken))
        self.assertFalse(ultron_wake.is_echo("Ultron stop", spoken))
        self.assertFalse(ultron_wake.is_echo("Ultron what time is it", []))
        self.assertFalse(ultron_wake.is_echo("", spoken))

    def _speaker(self):
        with patch.object(Speaker, "_init_pygame", return_value=False), patch.object(Speaker, "_check_edge", return_value=False):
            speaker = Speaker(Mock(), log=lambda *a: None)
        speaker._text_q = queue.Queue()          # nothing is ever synthesised or played in this test
        return speaker

    def test_speaker_remembers_what_it_said_and_when(self):
        speaker = self._speaker()
        self.assertEqual(speaker.quiet_for(), float("inf"))
        before = time.monotonic()
        speaker.say("Ultron online. All systems are under my control.")
        self.assertTrue(speaker.is_busy())
        self.assertEqual(speaker.quiet_for(), 0.0)
        self.assertTrue(speaker.heard_self("ultron online all systems are under my control"))
        self.assertFalse(speaker.heard_self("ultron open brave"))
        speaker.stop()
        self.assertFalse(speaker.is_busy())
        self.assertTrue(speaker.spoke_since(before))                 # a recording that overlapped is discarded
        self.assertFalse(speaker.spoke_since(time.monotonic() + 1))
        self.assertLess(speaker.quiet_for(), 1.0)
        with patch("jarvis_voice.time.monotonic", return_value=time.monotonic() + 60):
            self.assertFalse(speaker.heard_self("ultron online all systems are under my control"))   # too old to be an echo

    def test_first_sound_hook_fires_once(self):
        speaker = self._speaker()
        calls = []
        speaker.on_audio = lambda: calls.append(1)
        played = threading.Event()
        with patch.object(speaker, "_sapi_say", side_effect=lambda text: played.set()):
            speaker._play_q.put((speaker._gen, ("sapi", "one")))
            self.assertTrue(played.wait(2))
            played.clear()
            speaker._play_q.put((speaker._gen, ("sapi", "two")))
            self.assertTrue(played.wait(2))
        self.assertEqual(calls, [1])
        self.assertIsNone(speaker.on_audio)


# ── a scripted microphone ─────────────────────────────────────────
class _Stream:
    def __init__(self, reads, error):
        self.reads, self.error = reads, error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, frames):
        if self.reads <= 0:
            if self.error:
                raise self.error
            time.sleep(0.002)
        self.reads -= 1
        return np.full((frames, 1), 0.01, dtype=np.float32), False


class _Hub(MicHub):
    RETRY_FIRST, RETRY_MAX = 0.01, 0.02

    def __init__(self, script, devices=None, **kw):
        """script: one entry per open attempt; an Exception fails the open, a number is
        how many chunks are read before the device 'disappears', None runs until stopped."""
        self.script, self.opened, self.rescans = list(script), [], 0
        self.devices = devices or [{"name": "Headset", "max_input_channels": 1}]
        self.events, self.errors = [], []
        super().__init__(16000, 160, on_error=self.errors.append,
                         on_status=lambda state, detail: self.events.append((state, detail)), **kw)

    def _backend(self):
        return SimpleNamespace(query_devices=lambda *a: list(self.devices) if not a else self.devices[0])

    def _open(self, sd, device):
        self.opened.append(device)
        step = self.script.pop(0) if self.script else None
        if isinstance(step, Exception):
            raise step
        return _Stream(10 ** 9 if step is None else step, None if step is None else OSError("device unplugged"))

    def _rescan(self, sd):
        self.rescans += 1

    def _name_of(self, sd, device):
        return "Default mic" if device is None else self.devices[0]["name"]


def _wait(condition, seconds=3.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


class MicrophoneReconnect(unittest.TestCase):
    def _run(self, hub):
        hub.start()
        self.addCleanup(hub.join, 2)
        self.addCleanup(hub.stop)
        return hub

    def test_dropout_is_reported_and_the_same_microphone_is_reopened(self):
        hub = self._run(_Hub([5, OSError("still gone"), None], device=0))
        heard = hub.subscribe()
        self.assertTrue(_wait(lambda: hub.reconnects == 1))
        self.assertEqual([state for state, _ in hub.events], ["lost", "live"])
        self.assertEqual(hub.opened, [0, 0, 0])
        self.assertGreaterEqual(hub.rescans, 2)
        self.assertFalse(hub.lost.is_set())
        self.assertFalse(hub.stopped)
        self.assertEqual(hub.errors, [])
        self.assertIsNotNone(heard.get(timeout=2))                  # subscribers keep receiving audio afterwards

    def test_reconnected_headset_is_found_under_its_new_index(self):
        hub = _Hub([3, None], devices=[{"name": "Speakers", "max_input_channels": 0},
                                       {"name": "Other mic", "max_input_channels": 1},
                                       {"name": "Headset", "max_input_channels": 1}], device=1)
        hub._name_of = lambda sd, device: "Headset"
        self._run(hub)
        self.assertTrue(_wait(lambda: hub.reconnects == 1))
        self.assertEqual(hub.opened, [1, 2])

    def test_falls_back_to_the_default_microphone_when_the_device_stays_away(self):
        hub = _Hub([2, OSError("gone"), OSError("gone"), OSError("gone"), None], devices=[{"name": "Other", "max_input_channels": 1}], device=3)
        hub._name_of = lambda sd, device: "Default mic" if device is None else "Headset"
        self._run(hub)
        self.assertTrue(_wait(lambda: hub.reconnects == 1))
        self.assertIsNone(hub.opened[-1])
        self.assertEqual(hub.events[-1], ("live", "Default mic"))

    def test_a_microphone_that_never_worked_is_an_error_not_a_retry_loop(self):
        hub = self._run(_Hub([OSError("no such device")], device=9))
        self.assertTrue(_wait(lambda: hub.stopped))
        self.assertEqual(len(hub.opened), 1)
        self.assertIn("no such device", hub.errors[0])
        self.assertEqual(hub.events, [])

    def test_reconnect_can_be_switched_off_and_stop_ends_a_retry(self):
        off = self._run(_Hub([2], device=0, reconnect=False))
        self.assertTrue(_wait(lambda: off.stopped))
        self.assertEqual(len(off.opened), 1)
        waiting = _Hub([2] + [OSError("gone")] * 500, device=0)
        waiting.RETRY_FIRST = waiting.RETRY_MAX = 30
        self._run(waiting)
        self.assertTrue(_wait(waiting.lost.is_set))
        waiting.stop()
        waiting.join(2)
        self.assertFalse(waiting.is_alive())

    def test_recording_gives_up_cleanly_while_the_microphone_is_away(self):
        hub = SimpleNamespace(sr=16000, chunk=160, noise_floor=0.0005, stopped=False,
                              subscribe=lambda maxsize=0: queue.Queue(), unsubscribe=lambda q: None)
        cancel = threading.Event()
        threading.Timer(0.1, cancel.set).start()
        self.assertIsNone(record_utterance(hub, start_timeout=5, cancel=cancel))


class SpokenCommands(Base):
    """What the speech recogniser typically hands over for Hindi and Hinglish requests."""

    def test_brave_kholo_with_a_mis_heard_name(self):
        self.actions.app.return_value = True
        self.actions.apps.resolve.return_value = True
        reply = self.send("Altron, Brave kholo")
        self.actions.app.assert_called_once_with("Brave")
        self.assertIn("Launch requested", reply)
        self.llm.chat_stream.assert_not_called()

    def test_notepad_khol_ke_usmein_hello_likho_writes_the_exact_word(self):
        self.assertEqual(wf.parse_request("Notepad khol ke usmein Hello likho"),
                         {"app": "Notepad", "mode": "literal", "brief": "Hello", "slides": 0})

    def test_spoken_follow_ups_edit_the_same_document(self):
        self.send("Ultron, Notepad kholo aur usmein robotics ke baare mein likho")
        doc = self.docs[0]
        self.llm.chat_stream.return_value = "Robots kaam karte hain."
        self.assertIn("verified", self.send("Isko thoda short kar do."))
        self.assertEqual(doc.text, "Robots kaam karte hain.")
        self.llm.chat_stream.return_value = "रोबोट काम करते हैं।"
        self.assertIn("verified", self.send("Ab Hindi mein translate karo"))
        self.assertEqual(doc.text, "रोबोट काम करते हैं।")
        self.llm.chat_stream.return_value = "वे अंतरिक्ष भी खोजते हैं।"
        self.assertIn("verified", self.send("Usi file mein ek aur paragraph add karo"))
        self.assertTrue(doc.text.endswith("वे अंतरिक्ष भी खोजते हैं।"))
        self.assertEqual(len(self.docs), 1)
        self.assertIn("What should I name the file", self.send("isko save kar do"))
        self.assertIn("Saved as", self.send("Robotics"))

    def test_more_hinglish_phrases(self):
        expected = {"aur likho": "append", "isko professional bana do": "rewrite", "iska title Robotics kar do": "title",
                    "thoda lamba kar do": "rewrite", "Robotics naam se save kar do": "save", "save kar do": "save"}
        for phrase, operation in expected.items():
            self.assertEqual(wf.parse_edit(phrase)[0], operation, phrase)
        self.assertEqual(wf.parse_edit("save kar do"), ("save", ""))
        self.assertEqual(wf.parse_edit("iska title Robotics kar do"), ("title", "Robotics"))


class Recognition(unittest.TestCase):
    def setUp(self):
        import jarvis_voice
        self.voice = jarvis_voice
        self.addCleanup(setattr, jarvis_voice, "_gpu_unusable", False)
        jarvis_voice._gpu_unusable = False

    def _model(self, text="Ultron open brave"):
        model = Mock()
        model.transcribe.return_value = ([Mock(text=text)], Mock(language="en"))
        return model

    def test_missing_gpu_libraries_fall_back_to_the_cpu_once(self):
        cpu = self._model()
        loads = []

        def load(options=None, local_only=True):
            loads.append(self.voice.whisper_device(options))
            if loads[-1] == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
            return cpu
        options = {"engine": "whisper", "whisper_device": "cuda"}
        with patch("jarvis_voice.load_whisper", side_effect=load), patch("builtins.print") as said:
            self.assertEqual(self.voice.transcribe(np.zeros(16000, dtype=np.float32), 16000, "en-IN", options), "Ultron open brave")
            self.assertEqual(self.voice.transcribe(np.zeros(16000, dtype=np.float32), 16000, "en-IN", options), "Ultron open brave")
        self.assertEqual(loads, ["cuda", "cpu", "cpu"])              # the GPU is tried once, never again
        self.assertEqual(said.call_count, 1)
        self.assertEqual(self.voice.whisper_device(options), "cpu")

    def test_pip_installed_gpu_libraries_are_made_findable_once(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, "nvidia", "cublas", "bin")
            os.makedirs(folder)
            self.addCleanup(setattr, self.voice, "_gpu_paths_added", self.voice._gpu_paths_added)
            self.voice._gpu_paths_added = False
            with patch("site.getsitepackages", return_value=[root]), patch("site.getusersitepackages", return_value=root), \
                    patch("os.add_dll_directory", create=True) as add, patch.dict(os.environ, {"PATH": "x"}), \
                    patch.object(self.voice.os, "name", "nt"):
                self.voice._add_gpu_libraries()
                self.voice._add_gpu_libraries()
                self.assertTrue(os.environ["PATH"].startswith(folder))
            add.assert_called_once_with(folder)

    def test_cpu_failure_is_reported_not_retried(self):
        with patch("jarvis_voice.load_whisper", side_effect=RuntimeError("model files missing")) as load, \
                self.assertRaises(RuntimeError) as raised:
            self.voice.transcribe(np.zeros(16000, dtype=np.float32), 16000, "en-IN", {"engine": "whisper"})
        self.assertIn("Offline recognition failed", str(raised.exception))
        self.assertEqual(load.call_count, 1)

    def test_beam_size_setting_is_bounded(self):
        model = self._model()
        with patch("jarvis_voice.load_whisper", return_value=model):
            self.voice.transcribe(np.zeros(16000, dtype=np.float32), 16000, "en-US", {"engine": "whisper", "beam_size": 99})
        self.assertEqual(model.transcribe.call_args.kwargs["beam_size"], 10)


class ControllerMicrophone(unittest.TestCase):
    def _core(self):
        from jarvis_config import Config
        from ultron import UltronCore
        import tempfile
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        core = UltronCore.__new__(UltronCore)
        core.cfg = Config(folder.name + "/config.json")
        core.log, core.chip, core.set_state = Mock(), Mock(), Mock()
        core.voice_cancel, core.capturing_voice = threading.Event(), threading.Event()
        core.state, core.hub = "listening", None
        return core

    def test_hub_is_started_with_reconnection_and_a_status_callback(self):
        core = self._core()
        with patch("ultron.MicHub") as hub_class, patch("ultron.threading.Thread"):
            hub_class.return_value.started_ok.is_set.return_value = True
            core._start_mic()
        kwargs = hub_class.call_args.kwargs
        self.assertIs(kwargs["reconnect"], True)
        self.assertEqual(kwargs["on_status"], core._mic_status)
        core.chip.assert_called_with("mic", "live", unittest.mock.ANY)

    def test_dropout_and_return_are_shown_and_stop_a_recording(self):
        core = self._core()
        core._mic_status("lost", "device unplugged")
        self.assertTrue(core.voice_cancel.is_set())
        self.assertEqual(core.chip.call_args.args[:2], ("mic", "reconnecting"))
        core.set_state.assert_called_once_with("idle")
        core._mic_status("live", "Headset")
        self.assertEqual(core.chip.call_args.args[:2], ("mic", "live"))
        self.assertIn("Headset", core.log.call_args.args[0])

    def test_push_to_talk_explains_a_disconnected_microphone(self):
        core = self._core()
        core.hub, core.speaker, core.brain = Mock(), Mock(), Mock()
        core.hub.lost.is_set.return_value = True
        core.cfg.set("speech", "engine", "whisper")
        with patch("ultron.stt_available", return_value=True), patch("ultron.record_utterance") as record:
            core.voice_command()
        record.assert_not_called()
        self.assertFalse(core.capturing_voice.is_set())
        self.assertIn("disconnected", core.log.call_args.args[0])


class Latency(unittest.TestCase):
    def _core(self, speaking=False):
        from ultron import UltronCore
        logs, events = [], []
        core = SimpleNamespace(speaker=SimpleNamespace(is_busy=lambda: speaking), last_latency={},
                               log=lambda message, tag="dim": logs.append(message),
                               ui=SimpleNamespace(emit=lambda name, **data: events.append((name, data))))
        return core, logs, events, UltronCore._latency

    def test_spoken_request_is_timed_from_the_end_of_speech(self):
        core, logs, events, latency = self._core()
        timing = {"heard": 100.0, "stt": 0.8, "sent": 100.8, "voice": True}
        with patch("ultron.time.monotonic", side_effect=[101.5, 102.4, 104.0]):
            latency(core, timing, "text")
            latency(core, timing, "sound")
            latency(core, timing, "done")
        self.assertEqual(core.last_latency, {"voice": True, "recognition": 0.8, "text": 1.5, "sound": 2.4, "done": 4.0})
        self.assertEqual(len(logs), 1)
        self.assertIn("recognition 0.8 s · first text 1.5 s · first sound 2.4 s", logs[0])
        self.assertEqual(events[-1][0], "latency")

    def test_typed_request_is_measured_but_not_logged(self):
        core, logs, _, latency = self._core()
        timing = {"sent": 50.0, "voice": False}
        with patch("ultron.time.monotonic", side_effect=[50.3, 50.9, 51.0]):
            latency(core, timing, "text")
            latency(core, timing, "text")          # a repeated mark is ignored
            latency(core, timing, "done")
        self.assertEqual(core.last_latency["text"], 0.3)
        self.assertEqual(logs, [])

    def test_a_stopped_reply_does_not_time_the_next_thing_said(self):
        # Seen with a real microphone: a reply stopped before it spoke left its timer armed,
        # and the next "Yes, sir?" was logged as "first sound 80.5 s".
        from threading import Event
        from ultron import UltronCore
        speaker = SimpleNamespace(on_audio=lambda: None, stop=Mock())
        core = SimpleNamespace(voice_cancel=Event(), schedule_cancel=Event(), index_cancel=Event(), speaker=speaker,
                               brain=Mock(), set_state=Mock(), log=Mock())
        UltronCore.stop(core)
        self.assertIsNone(speaker.on_audio)
        speaker.stop.assert_called_once()

    def test_speech_model_is_loaded_at_start_up_only_for_offline_recognition(self):
        from ultron import UltronCore
        for engine, expected in (("whisper", 1), ("google", 0)):
            core = SimpleNamespace(cfg=SimpleNamespace(get=lambda *a, **k: {"engine": engine, "language": "en-IN"}), log=Mock())
            with patch("jarvis_voice.transcribe") as heard:
                UltronCore._warm_speech(core)
            self.assertEqual(heard.call_count, expected, engine)
        with patch("jarvis_voice.transcribe", side_effect=RuntimeError("no model")):
            UltronCore._warm_speech(core.__class__(cfg=SimpleNamespace(get=lambda *a, **k: {"engine": "whisper"}), log=Mock()))

    def test_silent_reply_is_logged_when_it_finishes(self):
        core, logs, _, latency = self._core()
        timing = {"heard": 10.0, "stt": 0.5, "sent": 10.5, "voice": True}
        with patch("ultron.time.monotonic", side_effect=[11.0, 11.2]):
            latency(core, timing, "text")
            latency(core, timing, "done")
        self.assertEqual(len(logs), 1)
        self.assertNotIn("first sound", logs[0])


if __name__ == "__main__":
    unittest.main()
