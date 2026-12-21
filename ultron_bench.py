"""Repeatable latency benchmark for Ultron's local Ollama brain.

    python ultron_bench.py [--model NAME] [--runs N] [--json out.json] [--experiments]

Reports Ollama's own metrics (load, prompt-eval and generation durations) next to
wall-clock time-to-first-token, for the request shapes Ultron really sends:
a short chat, the agent request (real system prompt + tool schemas + history) and
the follow-up rewrite. Only the benchmarked model is ever unloaded; nothing is
pulled, deleted or reconfigured.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import requests

try:
    import psutil
except ImportError:                      # optional
    psutil = None

NS = 1e9
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ── hardware sampling ────────────────────────────────────────────
def gpu_now():
    """(utilisation %, VRAM used MiB, VRAM total MiB) of the first NVIDIA GPU, or None."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=5, creationflags=_NO_WINDOW).stdout
        util, used, total = (float(x) for x in out.strip().splitlines()[0].split(","))
        return util, used, total
    except Exception:
        return None


class Sampler:
    """Samples GPU and CPU load in the background while a request runs."""

    def __init__(self, interval=0.2):
        self.interval, self.gpu, self.vram, self.cpu = interval, [], [], []
        self.total = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        if psutil:
            psutil.cpu_percent(None)
        while not self._stop.is_set():
            g = gpu_now()
            if g:
                self.gpu.append(g[0]); self.vram.append(g[1]); self.total = g[2]
            if psutil:
                self.cpu.append(psutil.cpu_percent(None))
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=6)

    def summary(self):
        def stat(values):
            return {"avg": round(statistics.fmean(values), 1), "max": round(max(values), 1)} if values else None
        return {"samples": len(self.gpu), "gpu_util_pct": stat(self.gpu),
                "vram_used_mib": stat(self.vram), "vram_total_mib": self.total or None,
                "cpu_util_pct": stat(self.cpu)}


# ── Ollama helpers ───────────────────────────────────────────────
class Ollama:
    def __init__(self, host, session=True):
        self.host = host.rstrip("/")
        self.http = requests.Session() if session else requests

    def ps(self):
        return self.http.get(f"{self.host}/api/ps", timeout=5).json().get("models", [])

    def loaded(self, model):
        return next((m for m in self.ps() if model in (m.get("name"), m.get("model"))), None)

    def placement(self, model):
        """How much of the loaded model sits in VRAM, from /api/ps."""
        m = self.loaded(model)
        if not m:
            return None
        size, vram = int(m.get("size") or 0), int(m.get("size_vram") or 0)
        return {"size_mib": round(size / 2**20), "size_vram_mib": round(vram / 2**20),
                "gpu_share_pct": round(100 * vram / size, 1) if size else None,
                "fully_on_gpu": bool(size) and vram >= size,
                "context_length": m.get("context_length"), "expires_at": m.get("expires_at")}

    def unload(self, model, wait=20.0):
        """Unload exactly one model (keep_alive 0) and wait until /api/ps agrees."""
        self.http.post(f"{self.host}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if not self.loaded(model):
                time.sleep(0.5)          # let the runner release VRAM
                return True
            time.sleep(0.2)
        return False

    def chat(self, payload, sample=True):
        """Stream one /api/chat call. Wall-clock timings plus Ollama's final metrics."""
        payload = {**payload, "stream": True}
        out = {"ttft_s": None, "first_content_s": None, "text": "", "thinking_chars": 0, "tool_calls": 0}
        final = {}
        sampler = Sampler() if sample else None
        if sampler:
            sampler.__enter__()
        start = time.perf_counter()
        try:
            r = self.http.post(f"{self.host}/api/chat", json=payload, stream=True, timeout=(5, 600))
            if not r.ok:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            out["headers_s"] = round(time.perf_counter() - start, 4)
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("error"):
                    raise RuntimeError(obj["error"])
                msg = obj.get("message") or {}
                now = time.perf_counter() - start
                if (msg.get("content") or msg.get("thinking") or msg.get("tool_calls")) and out["ttft_s"] is None:
                    out["ttft_s"] = round(now, 4)
                if (msg.get("content") or msg.get("tool_calls")) and out["first_content_s"] is None:
                    out["first_content_s"] = round(now, 4)
                out["text"] += msg.get("content") or ""
                out["thinking_chars"] += len(msg.get("thinking") or "")
                out["tool_calls"] += len(msg.get("tool_calls") or [])
                if obj.get("done"):
                    final = obj
                    break
            r.close()
        finally:
            out["total_s"] = round(time.perf_counter() - start, 4)
            if sampler:
                sampler.__exit__()
                out["hardware"] = sampler.summary()
        ev, evd = final.get("eval_count") or 0, final.get("eval_duration") or 0
        pe, ped = final.get("prompt_eval_count") or 0, final.get("prompt_eval_duration") or 0
        out.update({
            "load_s": round((final.get("load_duration") or 0) / NS, 4),
            "prompt_tokens": pe,
            "prompt_eval_s": round(ped / NS, 4),
            "prompt_tokens_per_s": round(pe / (ped / NS), 1) if ped else None,
            "gen_tokens": ev,
            "gen_s": round(evd / NS, 4),
            "gen_tokens_per_s": round(ev / (evd / NS), 1) if evd else None,
            "ollama_total_s": round((final.get("total_duration") or 0) / NS, 4),
            "done_reason": final.get("done_reason"),
            "think_tag_in_text": "<think>" in out["text"],
            "text_chars": len(out["text"]),
        })
        out["text"] = out["text"][:160]
        return out


# ── request shapes ───────────────────────────────────────────────
SHORT = [{"role": "user", "content": "In one sentence, what is a context window?"}]

DUMMY_TURNS = [
    ("What's a good way to organise my project folders?",
     "Group them by purpose, sir: source, tests, documents and assets at the top level, with a short README in each so the layout explains itself."),
    ("How long does a laptop battery usually last?",
     "Most lithium-ion laptop batteries keep around eighty percent of their capacity for three to five hundred full charge cycles, which is roughly two to four years of ordinary use."),
    ("Remind me what the RTX 4050 is good for.",
     "It is a capable entry-level card, sir: comfortable 1080p gaming, hardware video encoding, and small local language models that fit inside its six gigabytes of memory."),
    ("Which Python version am I using for this assistant?",
     "This assistant runs on Python 3.13, with the interface written in React and the automation handled by the Python backend."),
    ("Give me a tip for writing better commit messages.",
     "Lead with a short imperative summary under sixty characters, then explain why the change was needed rather than repeating what the diff already shows."),
    ("What did we say about keeping the model in memory?",
     "Keeping the model loaded avoids paying the load time on every request, at the cost of holding video memory until the keep-alive period expires."),
]


def dummy_history(turns=6):
    out = []
    for user, reply in DUMMY_TURNS[:turns]:
        out += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
    return out


class _Captured(Exception):
    pass


def agent_request(text="Please open Notepad and then tell me what it is used for.", turns=6):
    """The exact messages and tool schemas ultron_agent.run_agent would send.

    run_agent is executed against a stand-in brain whose model client records the
    request and stops, so the prompt and Tools.schemas() are the project's own and
    no tool, web lookup or model call happens here."""
    import ultron_agent
    from jarvis_config import Config
    from ultron_tasks import PersonalData

    captured = {}
    history = dummy_history(turns)

    class Llm:                                   # not named OllamaClient → no /api/show here
        host = "http://127.0.0.1:0"
        def is_up(self): return True
        def resolve_model(self): return "bench"
        def chat_stream(self, messages, on_token, cancel, tools=None, tool_calls=None, **kw):
            captured["messages"], captured["tools"] = messages, tools
            raise _Captured()

    class Cfg:
        title = Config().title
        def get(self, section, key=None, default=None):
            return {"provider": "bench", "max_tool_turns": 4, "max_tool_calls": 8}.get(key, default)

    class Actions:
        def __getattr__(self, name):
            raise AssertionError(f"benchmark must not run actions ({name})")

    with tempfile.TemporaryDirectory() as tmp:
        class Brain:
            llm, cfg, actions = Llm(), Cfg(), Actions()
            _cancel = threading.Event()
            personal = PersonalData(tmp + "/bench.sqlite3")   # empty: no user facts are read
            log = staticmethod(lambda *a, **k: None)
            on_tool = staticmethod(lambda *a, **k: None)
            def model_history(self, text): return list(history)
        try:
            ultron_agent.run_agent(Brain(), text, lambda tok: None)
        except _Captured:
            pass
    if not captured:
        raise RuntimeError("could not capture the agent request")
    return captured["messages"], captured["tools"]


def rewrite_request():
    """Same shape as Brain.standalone (follow-up rewrite): short system + user prompt."""
    recent = dummy_history(3)
    talk = "\n".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:400]}" for m in recent)
    text = "how much video memory does it have?"
    return [{"role": "system", "content": "You rewrite a follow-up message so it can be understood without the conversation. "
             "Replace words such as it, he, she, they, that, this, there or 'the second one' with the specific thing they refer to. "
             "Keep the user's wording and intent otherwise. Do not answer the message. Reply with the rewritten message only, on one line."},
            {"role": "user", "content": f"Conversation:\n{talk}\n\nFollow-up message: {text}\n\nRewritten message:"}]


def bust_cache(messages, n):
    """Change the first message so Ollama cannot reuse its cached prompt prefix
    (Ultron's agent prompt carries the current minute, so this happens for real)."""
    first = dict(messages[0])
    first["content"] = f"[{n}-{time.time_ns() % 100000}] " + first["content"]
    return [first] + list(messages[1:])


KEEP = ("ttft_s", "first_content_s", "total_s", "load_s", "prompt_tokens", "prompt_eval_s",
        "gen_tokens", "gen_tokens_per_s", "prompt_tokens_per_s", "thinking_chars")


def aggregate(runs):
    out = {"runs": len(runs)}
    for key in KEEP:
        values = [r[key] for r in runs if r.get(key) is not None]
        if values:
            out[key] = round(statistics.median(values), 4)
    hw = [r["hardware"] for r in runs if r.get("hardware")]
    for key in ("gpu_util_pct", "vram_used_mib", "cpu_util_pct"):
        values = [h[key] for h in hw if h.get(key)]
        if values:
            out[key] = {"avg": round(statistics.fmean(v["avg"] for v in values), 1),
                        "max": max(v["max"] for v in values)}
    out["think_tag_in_text"] = any(r.get("think_tag_in_text") for r in runs)
    out["sample"] = runs[-1].get("text", "")
    return out


# ── the benchmark ────────────────────────────────────────────────
def run(args):
    from jarvis_brain import OllamaClient
    from jarvis_config import Config

    cfg = Config()
    brain = cfg.get("brain")
    client = OllamaClient(cfg)
    host = args.host or client.host
    api = Ollama(host)
    try:
        version = api.http.get(f"{host}/api/version", timeout=3).json().get("version")
    except Exception as e:
        sys.exit(f"Ollama is not reachable at {host}: {e}\nStart it (Ultron does this itself) and run again.")
    model = args.model or client.resolve_model()
    if not model:
        sys.exit("No Ollama model is installed.")
    num_ctx = args.num_ctx if args.num_ctx is not None else int(brain.get("num_ctx") or 0)
    keep_alive = brain.get("keep_alive", "30m")
    was_loaded = bool(api.loaded(model))

    def base(messages, tools=None, think=None, ctx=None, predict=None, temperature=None):
        """Payload built the way OllamaClient.chat_stream builds it."""
        ctx = num_ctx if ctx is None else ctx
        p = {"model": model, "messages": messages, "keep_alive": keep_alive,
             "options": {"temperature": brain.get("temperature", 0.6) if temperature is None else temperature},
             "think": bool(brain.get("think", False)) if think is None else think}
        if ctx > 0:
            p["options"]["num_ctx"] = ctx
        if predict:
            p["options"]["num_predict"] = predict
        if tools:
            p["tools"] = tools
        return p

    agent_messages, agent_tools = agent_request()
    report = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"), "ollama_version": version, "host": host, "model": model,
        "settings": {"num_ctx": num_ctx, "keep_alive": keep_alive, "think": bool(brain.get("think", False)),
                     "temperature": brain.get("temperature", 0.6), "runs": args.runs},
        "gpu_idle": dict(zip(("util_pct", "vram_used_mib", "vram_total_mib"), gpu_now() or ())),
        "model_was_loaded_before": was_loaded,
        "agent_request": {"messages": len(agent_messages), "tools": len(agent_tools),
                          "system_chars": len(agent_messages[0]["content"]),
                          "tools_json_chars": len(json.dumps(agent_tools)),
                          "history_chars": sum(len(m["content"]) for m in agent_messages[1:-1])},
    }

    def say(label, r):
        print(f"  {label:<34} ttft {r.get('ttft_s')!s:>7}s  total {r.get('total_s')!s:>7}s  load {r.get('load_s')!s:>6}s  "
              f"prompt {r.get('prompt_tokens')!s:>5} tok/{r.get('prompt_eval_s')!s:>6}s  "
              f"gen {r.get('gen_tokens')!s:>4} tok @ {r.get('gen_tokens_per_s')} t/s", flush=True)

    # 1. cold start ------------------------------------------------
    print(f"Ollama {version} at {host} · model {model} · num_ctx {num_ctx or 'auto'} · keep_alive {keep_alive}")
    print("Cold start (model unloaded first):")
    cold = []
    for i in range(args.cold_runs):
        if not api.unload(model):
            print("  could not unload the model; cold numbers skipped")
            break
        vram_before = (gpu_now() or (0, 0, 0))[1]
        r = api.chat(base(SHORT))
        r["vram_delta_mib"] = round(((gpu_now() or (0, 0, 0))[1]) - vram_before)
        cold.append(r)
        say(f"cold #{i + 1}", r)
    if cold:
        report["cold"] = aggregate(cold)
        report["cold"]["vram_delta_mib"] = statistics.median(r["vram_delta_mib"] for r in cold)
    report["placement"] = api.placement(model)
    print(f"  placement: {report['placement']}")

    # 2. warm ------------------------------------------------------
    shapes = {
        "short_chat": lambda i: base(SHORT),
        "agent_cached_prefix": lambda i: base(agent_messages, agent_tools),
        "agent_new_prefix": lambda i: base(bust_cache(agent_messages, i), agent_tools),
        "rewrite": lambda i: base(rewrite_request()),
    }
    print("Warm:")
    api.chat(base(SHORT), sample=False)                       # make sure it is loaded
    for name, build in shapes.items():
        if name == "agent_cached_prefix":
            api.chat(build(0), sample=False)                  # prime the prompt cache
        runs = []
        for i in range(args.runs):
            r = api.chat(build(i))
            runs.append(r)
            say(f"{name} #{i + 1}", r)
        report[name] = aggregate(runs)
        report[name]["tool_calls"] = sum(r["tool_calls"] for r in runs)
        if any(r["load_s"] > 1.0 for r in runs):
            # Another program asked for the same model with different options, so
            # Ollama reloaded it mid-benchmark; these numbers are not warm numbers.
            report.setdefault("warnings", []).append(f"{name}: the model was reloaded during a warm run")
            print(f"  WARNING: model reloaded during {name}; another client is using Ollama. Re-run when it is idle.")
    report["placement_after"] = api.placement(model)

    if args.experiments:
        report["experiments"] = experiments(api, client, model, base, agent_messages, agent_tools, num_ctx, say)

    # leave the machine as we found it
    if not was_loaded and not args.keep_loaded:
        api.unload(model)
        report["unloaded_at_end"] = True
    return report


def experiments(api, client, model, base, agent_messages, agent_tools, num_ctx, say):
    """Evidence for the tuning questions; slower, run with --experiments."""
    out = {}
    host = api.host

    print("Experiment: thinking on/off")
    out["thinking"] = {}
    for shape, messages, tools in (("short", SHORT, None), ("agent", agent_messages, agent_tools)):
        for think in (False, True):
            runs = [api.chat(base(bust_cache(messages, i) if tools else messages, tools, think=think, temperature=0),
                             sample=False) for i in range(2)]
            agg = aggregate(runs)
            out["thinking"][f"{shape}_think_{str(think).lower()}"] = agg
            say(f"{shape} think={think}", runs[-1])
            print(f"      thinking chars {agg.get('thinking_chars')}  <think> in text: {agg['think_tag_in_text']}")

    print("Experiment: prompt token share (num_predict=1)")
    system, history, user = agent_messages[:1], agent_messages[1:-1], agent_messages[-1:]
    def count(messages, tools=None):
        return api.chat(base(bust_cache(messages, 0), tools, predict=1, temperature=0), sample=False)["prompt_tokens"]
    user_only = count(user)
    sys_user = count(system + user)
    sys_tools_user = count(system + user, agent_tools)
    full = count(agent_messages, agent_tools)
    five = [t for t in agent_tools if t["function"]["name"] not in ("open_app", "open_url", "run_routine")]
    out["token_share"] = {
        "full_request": full, "user_message_and_template": user_only,
        "system_prompt": sys_user - user_only, "tools": sys_tools_user - sys_user,
        "history": full - sys_tools_user, "tool_count": len(agent_tools),
        "full_request_with_5_tools": count(agent_messages, five) if len(five) != len(agent_tools) else full,
    }
    print(f"  {out['token_share']}")

    print("Experiment: warm() without options, then a chat with the configured num_ctx")
    api.unload(model)
    t = time.perf_counter()
    err = client.warm(model)
    warm_s = round(time.perf_counter() - t, 3)
    after_warm = api.placement(model)
    r = api.chat(base(SHORT), sample=False)
    out["warm_then_chat"] = {"warm_error": err, "warm_s": warm_s, "context_after_warm": (after_warm or {}).get("context_length"),
                             "first_chat_load_s": r["load_s"], "first_chat_ttft_s": r["ttft_s"],
                             "context_after_chat": (api.placement(model) or {}).get("context_length"),
                             "reloaded": r["load_s"] > 1.0}
    print(f"  {out['warm_then_chat']}")

    print("Experiment: num_ctx cost")
    out["num_ctx"] = {}
    for ctx in sorted({4096, 8192, num_ctx} - {0}):
        api.unload(model)
        idle = (gpu_now() or (0, 0, 0))[1]
        first = api.chat(base(SHORT, ctx=ctx), sample=False)
        place = api.placement(model)
        used = (gpu_now() or (0, 0, 0))[1]
        short = aggregate([api.chat(base(SHORT, ctx=ctx)) for _ in range(3)])
        agent = aggregate([api.chat(base(bust_cache(agent_messages, i), agent_tools, ctx=ctx)) for i in range(3)])
        out["num_ctx"][str(ctx)] = {
            "load_s": first["load_s"], "cold_ttft_s": first["ttft_s"], "placement": place,
            "vram_delta_mib": round(used - idle), "vram_used_mib": used,
            "short_gen_tokens_per_s": short.get("gen_tokens_per_s"), "short_ttft_s": short.get("ttft_s"),
            "agent_ttft_s": agent.get("ttft_s"), "agent_prompt_eval_s": agent.get("prompt_eval_s"),
            "agent_prompt_tokens": agent.get("prompt_tokens"), "agent_gen_tokens_per_s": agent.get("gen_tokens_per_s"),
            "agent_total_s": agent.get("total_s"),
        }
        print(f"  num_ctx {ctx}: {out['num_ctx'][str(ctx)]}")
    if num_ctx:                                   # put the configured context back
        api.unload(model)
        api.chat(base(SHORT), sample=False)

    print("Experiment: HTTP overhead per call (ms, median of 30)")
    def timed(fn, n=30):
        values = []
        for _ in range(n):
            t = time.perf_counter(); fn(); values.append((time.perf_counter() - t) * 1000)
        return round(statistics.median(values), 2)
    session = requests.Session()
    out["http_ms"] = {
        "tags_requests_get": timed(lambda: requests.get(f"{host}/api/tags", timeout=5)),
        "tags_session_get": timed(lambda: session.get(f"{host}/api/tags", timeout=5)),
        "show_requests_post": timed(lambda: requests.post(f"{host}/api/show", json={"model": model}, timeout=10), 10),
        "show_session_post": timed(lambda: session.post(f"{host}/api/show", json={"model": model}, timeout=10), 10),
        "client_is_up": timed(client.is_up, 10),
        "client_list_models": timed(client.list_models, 10),
        "tags_via_localhost_name": timed(lambda: requests.get("http://localhost:11434/api/tags", timeout=5), 5)
        if host.endswith("127.0.0.1:11434") else None,
    }
    # what run_agent does before every model call: is_up + list_models + /api/show
    def preflight():
        client.is_up(); client.list_models()
        requests.post(f"{client.host}/api/show", json={"model": model}, timeout=10)
    out["http_ms"]["agent_preflight_total"] = timed(preflight, 10)
    if hasattr(client, "capabilities"):
        def cached_preflight():
            client.is_up(); client.list_models(); client.capabilities(model)
        out["http_ms"]["agent_preflight_cached"] = timed(cached_preflight, 10)
    print(f"  {out['http_ms']}")
    out["loaded_after_show"] = bool(api.loaded(model))
    return out


def table(report):
    rows = [("cold", "cold start"), ("short_chat", "warm short chat"), ("agent_cached_prefix", "warm agent (prompt cached)"),
            ("agent_new_prefix", "warm agent (new prefix)"), ("rewrite", "follow-up rewrite")]
    print(f"\n{'':<28}{'load s':>8}{'TTFT s':>8}{'total s':>9}{'prompt tok':>11}{'p-eval s':>9}{'gen tok':>8}{'tok/s':>7}{'GPU%':>6}{'CPU%':>6}")
    for key, label in rows:
        r = report.get(key)
        if not r:
            continue
        gpu, cpu = (r.get("gpu_util_pct") or {}).get("avg", ""), (r.get("cpu_util_pct") or {}).get("avg", "")
        print(f"{label:<28}{r.get('load_s', ''):>8}{r.get('ttft_s', ''):>8}{r.get('total_s', ''):>9}{r.get('prompt_tokens', ''):>11}"
              f"{r.get('prompt_eval_s', ''):>9}{r.get('gen_tokens', ''):>8}{r.get('gen_tokens_per_s', ''):>7}{gpu:>6}{cpu:>6}")
    p = report.get("placement_after") or report.get("placement") or {}
    print(f"\nModel placement: {p.get('size_vram_mib')} of {p.get('size_mib')} MiB in VRAM "
          f"({p.get('gpu_share_pct')}% on GPU, context {p.get('context_length')})")


def main():
    ap = argparse.ArgumentParser(description="Benchmark Ultron's local Ollama model.")
    ap.add_argument("--model", help="model name (default: the one Ultron would use)")
    ap.add_argument("--runs", type=int, default=3, help="warm runs per request shape (default 3)")
    ap.add_argument("--cold-runs", type=int, default=2, help="cold-start runs (default 2, 0 to skip)")
    ap.add_argument("--json", help="write the full report to this file")
    ap.add_argument("--host", help="Ollama URL (default: brain.host from the config)")
    ap.add_argument("--num-ctx", type=int, help="override brain.num_ctx for this run only")
    ap.add_argument("--experiments", action="store_true", help="also run the tuning experiments (thinking, num_ctx, HTTP)")
    ap.add_argument("--keep-loaded", action="store_true", help="leave the model loaded afterwards")
    args = ap.parse_args()
    report = run(args)
    table(report)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Saved {args.json}")


if __name__ == "__main__":
    main()
