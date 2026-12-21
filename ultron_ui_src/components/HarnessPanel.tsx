"use client";
import { useEffect, useState } from "react";

type Session = { id: string; name?: string; state?: string; status?: string; agent?: string };
export default function HarnessPanel({ connected, call }: {
  connected: boolean; call: (operation: string, payload?: object) => Promise<any>;
}) {
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [health, setHealth] = useState("");
  const [project, setProject] = useState("");
  const [engine, setEngine] = useState("codex");
  const [mode, setMode] = useState("ask");
  const [task, setTask] = useState("");
  const [sessions, setSessions] = useState<Session[]>([]);
  const [result, setResult] = useState("");
  const disabled = !connected || busy;
  async function request(op: string, payload: object = {}) {
    const r = await call(op, payload);
    if (!r?.ok) throw new Error(r?.error || "Harness bridge unavailable. Restart Ultron.");
    return r;
  }
  async function refresh() {
    const state = await request("status");
    setHealth(state.text); setProject(state.project);
    const list = await request("sessions");
    setSessions(list.data?.harnesses || []);
  }
  async function act(op: string, payload: object = {}) {
    setBusy(true); setStatus("");
    try {
      if (op === "refresh") { await refresh(); setStatus("Harness refreshed."); }
      else {
        const r = await request(op, payload);
        if (["show", "new", "close"].includes(op)) setResult(r.text);
        setStatus(op === "new" ? "Launch receipt received. Read the session for progress or permission requests." : op === "show" ? "Session loaded below." : op === "close" ? "Close receipt received. Session list refreshed." : r.text);
        if (["new", "close", "start"].includes(op)) await refresh();
      }
    } catch (e) { setStatus(e instanceof Error ? e.message : "Harness request failed."); }
    finally { setBusy(false); }
  }
  useEffect(() => { if (connected) void act("refresh"); }, [connected]);
  return <div className="personal-body harness-body" aria-busy={busy}>
    <p className="panel-help">Coding agents through OpenHarness. Say “Ultron, harness status” or “harness sessions”.</p>
    <div className="harness-actions">{[["refresh", "Refresh"], ["start", "Start runtime"], ["terminal", "Open terminal"], ["login", "Sign in"]].map(([op, label]) =>
      <button key={op} type="button" className="small-action" disabled={disabled} onClick={() => void act(op)}>{label}</button>)}</div>
    <p className="form-status" role="status">{busy ? "Waiting for Harness…" : status}</p>
    <details><summary>Runtime status</summary><pre className="harness-output">{health || "Refresh to check Harness."}</pre></details>
    <form aria-label="Harness project" onSubmit={e => { e.preventDefault(); void act("project", { project }); }}>
      <label className="field" htmlFor="harness-project">Project folder (required)</label>
      <input id="harness-project" name="project" required value={project} spellCheck={false} autoCapitalize="none" onChange={e => setProject(e.target.value)} />
      <button type="submit" className="small-action" disabled={disabled}>Save folder</button>
    </form>
    <form aria-label="New coding task" onSubmit={e => { e.preventDefault(); void act("new", { engine, mode, task }); }}>
      <label className="field" htmlFor="harness-engine">Agent</label>
      <select id="harness-engine" name="engine" value={engine} onChange={e => setEngine(e.target.value)}><option value="codex">Codex</option><option value="claude">Claude</option></select>
      <label className="field" htmlFor="harness-mode">Permissions</label>
      <select id="harness-mode" name="mode" value={mode} onChange={e => setMode(e.target.value)}><option value="ask">Ask before actions</option><option value="plan">Plan only</option></select>
      <label className="field" htmlFor="harness-task">Task (required)</label>
      <textarea id="harness-task" name="task" required maxLength={6000} value={task} onChange={e => setTask(e.target.value)} aria-describedby="harness-help" />
      <p id="harness-help" className="panel-help">Uses the saved folder. Open terminal to answer agent login, folder trust, or permission questions. Sign in adds Harness account access; local agents use their own logins.</p>
      <button type="submit" className="small-action" disabled={disabled}>Start task</button>
    </form>
    <h3 className="personal-section">Sessions</h3>
    {!sessions.length && <p className="panel-empty">No sessions listed. Refresh after starting a task.</p>}
    <ul className="personal-list">{sessions.slice(0, 50).map(s => <li key={s.id}>
      <div><strong>{s.name || s.id}</strong><small>{s.agent} · {s.state || s.status || "Unknown state"}</small></div>
      <div className="row-actions">{[["show", "Read"], ["close", "Close"]].map(([op, label]) => <button key={op} type="button" disabled={disabled} aria-label={`${label} ${s.name || s.id}`} onClick={() => void act(op, { session: s.id })}>{label}</button>)}</div>
    </li>)}</ul>
    {!!result && <><h3 className="personal-section">Session result</h3><pre className="harness-output" tabIndex={0}>{result}</pre></>}
  </div>;
}
