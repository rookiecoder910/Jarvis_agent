"use client";

/**
 * ULTRON — desktop assistant HUD.
 *
 * Orb: Sagar Tamang's ULTRON orb UI (MIT) — lib/orbScene.ts.
 * Everything else (chat, systems, log, camera feed) is driven by the Python
 * back end (ultron.py) through pywebview:
 *   JS → Python : window.pywebview.api.<method>(...)
 *   Python → JS : window.__ultron([...events])
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { createOrbScene, type OrbSceneApi } from "@/lib/orbScene";
import PersonalPanel, { type Personal } from "./PersonalPanel";
import SpeechSettings from "./SpeechSettings";
import AppsPanel from "./AppsPanel";
import HarnessPanel from "./HarnessPanel";
import BrainSettings from "./BrainSettings";

type Role = "user" | "ultron" | "sys";
interface Msg { id: string; role: Role; text: string; done: boolean }
interface LogLine { ts: string; text: string; tag: string }
interface Chip { text: string; color: string }
interface Settings {
  provider?: string;
  cloudModel?: string;
  cloudKeySet?: boolean;
  geminiKeySet?: boolean;
  geminiModel?: string;
  geminiModels?: string[];
  toggles: Record<string, boolean>;
  models: string[];
  model: string;
  voices: [string, string][];
  voice: string;
  wakeWord: string;
  speech: { device: number | null; min_rms: number; language: string; engine?: string };
  inputDevices: { id: number; name: string }[];
  visionModel: string;
}
type UltronEvent = { t: string; [k: string]: any };

declare global {
  interface Window {
    __ultron?: (events: UltronEvent[]) => void;
    pywebview?: { api: Record<string, (...a: any[]) => Promise<any>> };
  }
}

const STATE_LABEL: Record<string, string> = {
  offline: "OFFLINE",
  idle: "STANDING BY",
  listening: "LISTENING",
  recognizing: "PROCESSING",
  thinking: "THINKING",
  speaking: "SPEAKING",
};

const TAG_COLOR: Record<string, string> = {
  red: "#ff5a3c", green: "#ffd27a", orange: "#ff9a2e", gold: "#ffcc4d",
  cyan: "#ffb347", white: "#ffe9c7", dim: "rgba(255,170,48,0.55)",
};

const TOGGLES: [string, string, string][] = [
  ["gestures", "Hand gestures", "webcam commands and orb control"],
  ["mouse", "Air mouse", "index finger moves the cursor, pinch clicks"],
  ["wake", "Wake word", ""],
  ["speak", "Spoken replies", ""],
];

const TABS: [string, string][] = [
  ["apps", "Apps"], ["personal", "Personal"], ["harness", "Harness"], ["activity", "Activity"], ["setup", "Setup"],
];

const GESTURES: [string, string][] = [
  ["One, two or three fingers", "ChatGPT, YouTube, browser home"],
  ["Open palm", "talk"],
  ["Fist", "stop"],
  ["Thumb up or down", "volume"],
  ["Pinch and move", "spin the orb"],
  ["Pinch with both hands", "zoom the orb"],
  ["Rock sign", "air mouse on or off"],
];

function api(name: string, ...args: any[]) {
  const fn = window.pywebview?.api?.[name];
  if (fn) return fn(...args);
  return Promise.resolve(null);
}

export default function UltronApp() {
  const containerRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<OrbSceneApi | null>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);
  const logEndRef = useRef<HTMLDivElement>(null);
  const ringsRef = useRef<SVGSVGElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const [bridge, setBridge] = useState(false);
  const [state, setState] = useState("offline");
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [logs, setLogs] = useState<LogLine[]>([]);
  const [chips, setChips] = useState<Record<string, Chip>>({
    brain: { text: "connecting…", color: "#ff9a2e" },
    voice: { text: "—", color: "#ffaa30" },
    mic: { text: "—", color: "rgba(255,170,48,0.5)" },
    cam: { text: "off", color: "rgba(255,170,48,0.5)" },
  });
  const [settings, setSettings] = useState<Settings | null>(null);
  const [accessBusy, setAccessBusy] = useState(false);
  const [accessError, setAccessError] = useState("");
  const [frame, setFrame] = useState<string | null>(null);
  const [gesture, setGesture] = useState("—");
  const [input, setInput] = useState("");
  const [clock, setClock] = useState("");
  const [today, setToday] = useState("");
  const [personal, setPersonal] = useState<Personal>({ facts: [], reminders: [], routines: [] });
  const [leftTab, setLeftTab] = useState("apps");
  const [now, setNow] = useState(Date.now());
  const [micLevel, setMicLevel] = useState({ value: 0, rms: 0, floor: 0 });
  const [captureUntil, setCaptureUntil] = useState(0);
  const [visionStatus, setVisionStatus] = useState("");
  const [toolStatus, setToolStatus] = useState<{ name: string; status: string; text: string } | null>(null);

  const stateRef = useRef(state);
  stateRef.current = state;
  const levelRef = useRef(0);

  // ——— orb ———
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const scene = createOrbScene(el);
    sceneRef.current = scene;
    let raf = 0;
    const tick = () => {
      // speaking without a level stream (offline voice) → synthetic motion
      let lvl = levelRef.current;
      if (stateRef.current === "speaking" && lvl < 0.02) {
        const t = performance.now() / 1000;
        lvl = 0.35 + 0.3 * Math.abs(Math.sin(t * 7.3) * Math.sin(t * 2.1));
      }
      scene.setActivity(lvl, stateRef.current);
      // the instrument rings give way while the orb is zoomed past them
      const rings = ringsRef.current;
      if (rings) rings.style.opacity = String(Math.min(1, Math.max(0, (1 - scene.fill()) / 0.2)));
      levelRef.current *= 0.9;
      raf = requestAnimationFrame(tick);
    };
    tick();
    return () => {
      cancelAnimationFrame(raf);
      scene.dispose();
      sceneRef.current = null;
    };
  }, []);

  // ——— clock ———
  useEffect(() => {
    const f = () => {
      const d = new Date();
      setClock(d.toLocaleTimeString([], { hour12: false }));
      setToday(d.toLocaleDateString([], { weekday: "short", day: "2-digit", month: "short", year: "numeric" }).toUpperCase());
      setNow(Date.now());
    };
    f();
    const id = setInterval(f, 1000);
    return () => clearInterval(id);
  }, []);

  // ——— events from Python ———
  const handle = useCallback((evs: UltronEvent[]) => {
    for (const e of evs) {
      switch (e.t) {
        case "state":
          setState(e.state);
          break;
        case "level":
          levelRef.current = Math.max(levelRef.current, e.v);
          break;
        case "msg":
          setMsgs((m) => [...m.slice(-60), { id: e.id || String(Math.random()), role: e.role, text: e.text, done: true }]);
          break;
        case "history_reset":
          setMsgs([]);
          break;
        case "msg_start":
          setMsgs((m) => [...m.slice(-60), { id: e.id, role: "ultron", text: "", done: false }]);
          break;
        case "msg_tok":
          setMsgs((m) => m.map((x) => (x.id === e.id ? { ...x, text: x.text + e.text } : x)));
          break;
        case "msg_end":
          setMsgs((m) => m.filter((x) => x.id !== e.id || x.text.trim()).map((x) => (x.id === e.id ? { ...x, done: true } : x)));
          break;
        case "log":
          setLogs((l) => [...l.slice(-150), { ts: e.ts, text: e.text, tag: e.tag }]);
          if (e.text.startsWith("Screen capture in 3 seconds")) { const capturedAt = Date.now(); setNow(capturedAt); setCaptureUntil(capturedAt + 3000); }
          break;
        case "personal":
          setPersonal({ facts: e.facts, reminders: e.reminders, routines: e.routines, schedules: e.schedules, documents: e.documents, apps: e.apps });
          break;
        case "tool":
          setToolStatus({ name: e.name, status: e.status, text: e.text });
          break;
        case "mic_level":
          setMicLevel({ value: e.value, rms: e.rms, floor: e.floor });
          break;
        case "chip":
          setChips((c) => ({ ...c, [e.name]: { text: e.text, color: e.color } }));
          break;
        case "settings":
          setSettings(e.settings);
          break;
        case "frame":
          setFrame(e.jpg ? `data:image/jpeg;base64,${e.jpg}` : null);
          break;
        case "gesture":
          setGesture(e.label);
          break;
        case "orb":
          if (e.rotate) sceneRef.current?.rotateBy(e.rotate[0], e.rotate[1]);
          if (e.zoom) sceneRef.current?.zoomBy(e.zoom);
          if (e.reset) sceneRef.current?.resetView();
          break;
      }
    }
  }, []);

  useEffect(() => {
    window.__ultron = handle;
    let announced = false;               // ui_ready exactly once per page load
    const ready = () => {
      if (announced || !window.pywebview?.api?.ui_ready) return;
      announced = true;
      setBridge(true);
      void api("ui_ready");
    };
    if (window.pywebview?.api) ready();
    window.addEventListener("pywebviewready", ready);
    return () => {
      window.removeEventListener("pywebviewready", ready);
      window.__ultron = undefined;
    };
  }, [handle]);

  // braces matter: newer Chromium returns a Promise from scrollIntoView(),
  // and an effect must not return anything but a cleanup function.
  useEffect(() => { chatEndRef.current?.scrollIntoView({ block: "end" }); }, [msgs]);
  useEffect(() => { logEndRef.current?.scrollIntoView({ block: "end" }); }, [logs, leftTab]);

  // ——— actions ———
  const send = useCallback(() => {
    const text = input.trim();
    if (!text) return;
    setInput("");
    void api("send_chat", text);
  }, [input]);

  const toggle = (name: string) => {
    if (!settings) return;
    const v = !settings.toggles[name];
    setSettings({ ...settings, toggles: { ...settings.toggles, [name]: v } });
    void api("set_toggle", name, v);
  };

  const toggleAccess = async () => {
    if (!settings || !bridge || accessBusy) return;
    setAccessBusy(true);
    setAccessError("");
    try {
      const result = await api("set_computer_access", !settings.toggles.computer);
      if (!result?.ok) throw new Error();
      setSettings(prev => prev && ({ ...prev, toggles: {
        ...prev.toggles, computer: result.enabled, mouse: result.enabled && prev.toggles.mouse,
      }}));
    } catch {
      setAccessError("Couldn’t update computer access. Check the core connection.");
    } finally {
      setAccessBusy(false);
    }
  };

  // ——— keyboard ———
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = ["INPUT", "SELECT", "TEXTAREA", "BUTTON", "SUMMARY"].includes((e.target as HTMLElement)?.tagName);
      if (e.key === "Escape") { void api("stop"); return; }
      if (e.ctrlKey && e.code === "Space") { e.preventDefault(); void api("voice_command"); return; }
      if (typing) return;
      switch (e.key) {
        case "+": case "=": sceneRef.current?.zoomIn(); break;
        case "-": case "_": sceneRef.current?.zoomOut(); break;
        case "r": case "R": sceneRef.current?.resetView(); break;
        case "g": case "G": toggle("gestures"); break;
        case "/": case "Enter": e.preventDefault(); inputRef.current?.focus(); break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const camOn = !!settings?.toggles.gestures;
  const cloud = !!settings?.provider && settings.provider !== "ollama";
  const stateLabel = STATE_LABEL[state] || state.toUpperCase();
  const listening = state === "listening";

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <h1>ULTRON</h1>
        </div>
        <p className={`link${bridge ? "" : " down"}`} role="status">
          {bridge ? "CORE LINKED" : "CORE LINK OFFLINE · start with ultron.py"}
        </p>
        <p className="top-brain">
          <span>BRAIN</span> {settings?.provider === "openai" ? "OpenAI cloud" : settings?.provider === "gemini" ? "Gemini cloud" : "Local Ollama"}
        </p>
        <p className="clock"><span>{today}</span><b>{clock}</b></p>
      </header>

      {/* ——— left: apps, personal data, harness, activity, setup ——— */}
      <nav className="pane rail" aria-label="Panels">
        <div className="rail-tabs">
          {TABS.map(([id, label]) => (
            <button key={id} aria-pressed={leftTab === id} onClick={() => setLeftTab(id)}>{label}</button>
          ))}
        </div>
        {leftTab === "harness" ? <HarnessPanel connected={bridge} call={(operation, payload) => api("harness_action", operation, payload)} />
          : leftTab === "apps" ? <AppsPanel data={personal.apps} connected={bridge} call={(operation, payload) => api("personal_action", operation, payload)} />
          : leftTab === "personal" ? <PersonalPanel data={personal} connected={bridge} now={now}
              call={(operation, payload) => api("personal_action", operation, payload)} send={text => void api("send_chat", text)} />
          : leftTab === "activity" ? (
            <div className="log-body">
              {!logs.length && <p className="panel-empty">Nothing logged yet.</p>}
              {logs.map((l, i) => (
                <div key={i} className="log-line">
                  <span className="log-ts">{l.ts}</span>{" "}
                  <span style={{ color: TAG_COLOR[l.tag] || TAG_COLOR.dim }}>{l.text}</span>
                </div>
              ))}
              <div ref={logEndRef} />
            </div>
          ) : (
            <div className="personal-body setup-body">
              {!settings && <p className="panel-empty">Settings load once the core is linked.</p>}
              {settings && <>
                <BrainSettings key={(settings.provider || "ollama") + (settings.geminiModel || "")} provider={settings.provider || "ollama"} keySet={!!settings.cloudKeySet}
                  geminiKeySet={!!settings.geminiKeySet} geminiModel={settings.geminiModel || "gemini-3.5-flash-lite"} geminiModels={settings.geminiModels || []} connected={bridge} call={(...args) => api("configure_brain", ...args)} />
                <label className="field">
                  Local Ollama model
                  <select
                    disabled={cloud}
                    value={settings.model}
                    onChange={(e) => {
                      setSettings({ ...settings, model: e.target.value });
                      void api("set_model", e.target.value);
                    }}
                  >
                    {["auto", ...settings.models].map((m) => <option key={m} value={m}>{m}</option>)}
                  </select>
                </label>
                <label className="field">
                  Voice
                  <select
                    value={settings.voice}
                    onChange={(e) => {
                      setSettings({ ...settings, voice: e.target.value });
                      void api("set_voice", e.target.value);
                    }}
                  >
                    {settings.voices.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
                  </select>
                </label>
                {settings.speech && <SpeechSettings key={String(settings.speech.device) + settings.speech.min_rms + settings.speech.language + settings.speech.engine}
                  speech={settings.speech} devices={settings.inputDevices || []} level={micLevel} connected={bridge}
                  call={(...args) => api("configure_speech", ...args)} />}
                <details className="speech-settings"><summary>Screen understanding</summary>
                  <label className="field">Local vision model<select disabled={cloud} value={settings.visionModel || ""} onChange={async e => {
                    try {
                      const result = await api("set_vision_model", e.target.value);
                      setVisionStatus(result?.ok ? "Vision model saved." : result?.error || "Core unavailable.");
                    } catch { setVisionStatus("Could not change model. Try again."); }
                  }}><option value="">Use current brain model</option>{settings.models.map(m => <option key={m} value={m}>{m}</option>)}</select></label>
                  <p className="panel-help">Captures the screen once per request. {cloud ? "Screenshots are sent to the selected cloud brain." : "Choose an image-capable model. Images go to your configured Ollama server."} Images are not saved to chat history.</p>
                  <button className="small-action" disabled={!bridge || state === "thinking"} onClick={() => void api("send_chat", "analyze screen")}>Explain my screen</button>
                  <p className="form-status" role="status">{visionStatus}</p>
                </details>
                <details className="speech-settings"><summary>Gesture guide</summary>
                  <dl className="guide">
                    {GESTURES.map(([sign, does]) => <div key={sign}><dt>{sign}</dt><dd>{does}</dd></div>)}
                  </dl>
                </details>
              </>}
            </div>
          )}
      </nav>

      {/* ——— centre: the orb keeps to its own stage ——— */}
      <main className="centre">
        <div className="stage">
          <div ref={containerRef} className="orb-root" />
          <div className="overlay-vignette" />
          <div className="overlay-grain" />
          <div className="overlay-scanlines" />
          <svg ref={ringsRef} className="rings" viewBox="0 0 600 600" aria-hidden="true">
            <circle cx="300" cy="300" r="296" fill="none" stroke="currentColor" strokeWidth="1" opacity="0.35" />
            <g className="ring-cw">
              <circle cx="300" cy="300" r="284" fill="none" stroke="currentColor" strokeWidth="10" strokeDasharray="1.5 13.37" opacity="0.55" />
              <circle cx="300" cy="300" r="284" fill="none" stroke="currentColor" strokeWidth="18" strokeDasharray="2 444.1" opacity="0.9" />
            </g>
            <g className="ring-ccw">
              <circle cx="300" cy="300" r="264" fill="none" stroke="currentColor" strokeWidth="3" strokeDasharray="210 60 90 40 30 399.4" opacity="0.8" />
              <circle className="ring-live" cx="300" cy="300" r="256" fill="none" strokeWidth="2" strokeDasharray="70 734.2" strokeDashoffset="-420" opacity="0.9" />
            </g>
            <circle cx="300" cy="300" r="246" fill="none" stroke="currentColor" strokeWidth="1" strokeDasharray="4 6" opacity="0.4" />
            <path d="M300 0v26M300 574v26M0 300h26M574 300h26" stroke="currentColor" strokeWidth="2" />
          </svg>
          <div className="stage-tools">
            <button type="button" onClick={() => sceneRef.current?.zoomIn()} aria-label="Zoom in">+</button>
            <button type="button" onClick={() => sceneRef.current?.zoomOut()} aria-label="Zoom out">−</button>
            <button type="button" onClick={() => sceneRef.current?.resetView()}>RESET</button>
          </div>
        </div>
        <div className="state-row">
          <span aria-hidden="true" />
          <p className={`state state-${state}`} role="status">{stateLabel}</p>
          <span aria-hidden="true" />
        </div>
        <dl className="readouts">
          {(["brain", "voice", "mic", "cam"] as const).map((k) => (
            <div key={k}>
              <dt>{k.toUpperCase()}</dt>
              <dd style={{ color: chips[k].color }} title={chips[k].text}>{chips[k].text}</dd>
            </div>
          ))}
        </dl>
      </main>

      {/* ——— right: conversation, switches, camera ——— */}
      <aside className="pane side">
        <section className="chat" aria-label="Conversation">
          <h2><span>CONVERSATION</span><span>{String(msgs.filter(m => m.role !== "sys").length).padStart(2, "0")}</span></h2>
          {captureUntil > now && <div className="capture-notice" role="status">Screen capture in {Math.ceil((captureUntil - now) / 1000)}s. Switch to your target window. Esc cancels.</div>}
          <div className="chat-log">
            {!msgs.length && <p className="panel-empty">Say “{settings?.wakeWord || "ultron"}, …”, hold an open palm, or press Ctrl + Space.</p>}
            {msgs.map((m) => (
              <div key={m.id} className={`msg msg-${m.role}`}>
                {m.role !== "sys" && <span className="msg-who">{m.role === "user" ? "YOU" : "ULTRON"}</span>}
                <span className="msg-text">{m.text.replace(/\*\*(.+?)\*\*/g, "$1").replace(/`([^`]+)`/g, "$1").split(/(https?:\/\/[^\s<>]+)/g).map((part, i) =>
                  /^https?:\/\//.test(part) ? <a key={i} href={part} onClick={e => { e.preventDefault(); void api("open_source", part); }}>{part}</a> : part)}{!m.done && <span className="caret">▍</span>}</span>
              </div>
            ))}
            <div ref={chatEndRef} />
          </div>
          {toolStatus && <p className={`tool-current tool-${toolStatus.status}`} role="status" title={toolStatus.text}>
            {toolStatus.name} · {toolStatus.status === "running" ? "running" : toolStatus.status === "error" ? "failed" : "done"}
          </p>}
        </section>

        <section className="switches" aria-label="Systems">
          {settings && <button className="computer-access" role="switch"
            aria-label="Computer access" aria-checked={!!settings.toggles.computer}
            disabled={!bridge || accessBusy} onClick={toggleAccess}
            title="Allow supported actions in your Windows account. Freefall requires live consent. Press Esc twice to stop an active Freefall session.">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor"
              strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <rect x="2" y="3" width="20" height="14" rx="2"/><path d="M12 17v4m-4 0h8"/>
              <path d="m8 10 3 3 5-6"/>
            </svg>
            <span className="access-label">Computer access
              <small>{settings.toggles.computer ? "Apps, documents, screen & input" : "Allow desktop actions"}</small>
            </span>
            <span className="switch-state">{accessBusy ? "…" : settings.toggles.computer ? "ON" : "OFF"}</span>
          </button>}
          {accessError && <p className="access-error" role="alert">{accessError}</p>}
          {settings ? TOGGLES.map(([key, label, hint]) => (
            <button key={key} role="switch" disabled={key === "mouse" && !settings.toggles.computer}
              aria-checked={!!settings.toggles[key]} title={hint || undefined} onClick={() => toggle(key)}>
              <span>{key === "wake" ? `Wake word “${settings.wakeWord}”` : label}</span>
              <span className="switch-state">{settings.toggles[key] ? "ON" : "OFF"}</span>
            </button>
          )) : <p className="panel-empty">Switches appear once the core is linked.</p>}
        </section>

        {camOn && (
          <section className="camera" aria-label="Camera">
            <div className="camera-panel">
              {frame ? <img src={frame} className="camera-video" alt="" /> : <div className="camera-video placeholder">NO SIGNAL</div>}
              <div className="camera-status"><span>CAMERA</span><span>{gesture}</span></div>
            </div>
          </section>
        )}
      </aside>

      <footer className="cmd">
        <div className="cmd-bar">
          <button className={`cmd-btn mic${listening ? " live" : ""}`} onClick={() => void api("voice_command")} title="Talk (Ctrl+Space)">
            {listening ? "REC" : "MIC"}
          </button>
          <label className="cmd-field">
            <span aria-hidden="true">&gt;</span>
            <input
              ref={inputRef}
              value={input}
              placeholder="Ask Ultron, or type a command"
              aria-label="Message Ultron"
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter") send(); }}
              spellCheck={false}
            />
          </label>
          <button className="cmd-btn send" onClick={send}>SEND</button>
          <button className="cmd-btn stop" onClick={() => void api("stop")} title="Stop (Esc)" aria-label="Stop"><span aria-hidden="true" /></button>
        </div>
        <p className="hints">CTRL+SPACE talk · ESC stop · / type · DRAG spin orb · SCROLL zoom · G gestures · R reset</p>
      </footer>
    </div>
  );
}
