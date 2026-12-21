"use client";

import { useState } from "react";
import type { AppSnapshot } from "./AppsPanel";

export interface Personal {
  apps?: AppSnapshot;
  facts: { id: number; text: string }[];
  reminders: { id: number; text: string; due: number }[];
  routines: { name: string; steps: string[] }[];
  schedules?: { id: number; routine: string; kind: string; value: string; next_run: number; enabled: number; last_status: string; last_result: string }[];
  documents?: { source: string; chunks: number }[];
}

export default function PersonalPanel({ data, connected, now, call, send }: {
  data: Personal; connected: boolean; now: number;
  call: (operation: string, payload: object) => Promise<any>;
  send: (text: string) => void;
}) {
  const [tab, setTab] = useState("reminders");
  const [text, setText] = useState("");
  const [editId, setEditId] = useState<number | null>(null);
  const [label, setLabel] = useState("");
  const [duration, setDuration] = useState("20 minutes");
  const [name, setName] = useState("");
  const [steps, setSteps] = useState("");
  const [path, setPath] = useState("");
  const [routine, setRoutine] = useState("");
  const [kind, setKind] = useState("interval");
  const [scheduleValue, setScheduleValue] = useState("1 hour");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const disabled = !connected || busy;
  async function act(operation: string, payload: object, done?: () => void) {
    setBusy(true); setStatus("");
    try {
      const result = await call(operation, payload);
      if (!result?.ok) throw new Error(result?.error || "Core unavailable. Start Ultron and try again.");
      done?.(); setStatus(result.message || "Saved.");
    } catch (e) { setStatus(e instanceof Error ? e.message : "Could not save. Try again."); }
    finally { setBusy(false); }
  }
  return <div className="personal-body">
    <nav className="panel-tabs" aria-label="Personal tools">
      {["reminders", "memory", "routines", "documents"].map(t => <button key={t} aria-pressed={tab === t}
        onClick={() => { setTab(t); setStatus(""); }}>{t}</button>)}
    </nav>
    {tab === "reminders" && <>
      <p className="panel-help">Timers alert here and aloud while Ultron is open. Missed reminders appear next launch.</p>
      <ul className="personal-list">{data.reminders.map(r => {
        const seconds = Math.max(0, Math.ceil(r.due - now / 1000));
        return <li key={r.id}><div><strong>{r.text}</strong><small>
          #{r.id} · {seconds ? `${Math.floor(seconds / 3600)}h ${Math.floor(seconds / 60) % 60}m ${seconds % 60}s` : "Due now"}
          <br />{new Date(r.due * 1000).toLocaleString()}</small></div>
          <button disabled={disabled} onClick={() => void act("cancel_reminder", { id: r.id })} aria-label={`Cancel ${r.text}`}>Cancel</button></li>;
      })}</ul>
      {!data.reminders.length && <p className="panel-empty">No timers yet. Add one below or say “set a timer for 5 minutes.”</p>}
      <form onSubmit={e => { e.preventDefault(); void act("remind", { duration, text: label }, () => setLabel("")); }}>
        <label className="field">Remind me to<input required maxLength={500} value={label} onChange={e => setLabel(e.target.value)} placeholder="Take a break" /></label>
        <label className="field">In<input required value={duration} onChange={e => setDuration(e.target.value)} placeholder="20 minutes" /></label>
        <button className="small-action" disabled={disabled}>{busy ? "Saving…" : "Add reminder"}</button>
      </form>
    </>}
    {tab === "memory" && <>
      <p className="panel-help">Facts you choose to save are remembered across restarts and included with AI requests.</p>
      <ul className="personal-list">{data.facts.map(f => <li key={f.id}><div><small>#{f.id}</small><span>{f.text}</span></div>
        <div className="row-actions"><button disabled={disabled} onClick={() => { setText(f.text); setEditId(f.id); }}>Edit</button>
          <button disabled={disabled} onClick={() => void act("forget", { id: f.id }, () => { if (editId === f.id) { setEditId(null); setText(""); } })} aria-label={`Forget memory ${f.id}`}>Forget</button></div></li>)}</ul>
      {!data.facts.length && <p className="panel-empty">No saved facts. Try “remember that my project is Ultron.”</p>}
      <form onSubmit={e => { e.preventDefault(); void act(editId === null ? "remember" : "edit_memory", { id: editId, text }, () => { setText(""); setEditId(null); }); }}>
        <label className="field">{editId === null ? "New memory" : `Edit memory #${editId}`}<textarea required maxLength={1000} value={text} onChange={e => setText(e.target.value)} rows={3} /></label>
        <button className="small-action" disabled={disabled}>{busy ? "Saving…" : "Save memory"}</button>
        {editId !== null && <button type="button" className="small-action" onClick={() => { setEditId(null); setText(""); }}>Cancel edit</button>}
      </form>
      <button className="small-action" disabled={disabled} onClick={() => send("clear chat")}>Clear conversation history</button>
    </>}
    {tab === "routines" && <>
      <p className="panel-help">Save steps, then say “run coding mode.” Each step opens an app or website, searches, or starts a timer.</p>
      <ul className="personal-list">{data.routines.map(r => <li key={r.name}><div><strong>{r.name}</strong><small>{r.steps.length} steps</small>
        <details><summary>View steps</summary><pre>{r.steps.join("\n")}</pre></details></div>
        <div className="row-actions"><button disabled={disabled} onClick={() => send(`run routine ${r.name}`)}>Run</button>
          <button disabled={disabled} onClick={() => { setName(r.name); setSteps(r.steps.join("\n")); }}>Edit</button>
          <button disabled={disabled} onClick={() => void act("delete_routine", { name: r.name })} aria-label={`Delete ${r.name}`}>Delete</button></div></li>)}</ul>
      {!data.routines.length && <p className="panel-empty">Create a routine to launch your usual tools together.</p>}
      <form onSubmit={e => { e.preventDefault(); void act("save_routine", { name, steps }, () => { setName(""); setSteps(""); }); }}>
        <label className="field">Routine name<input required maxLength={60} value={name} onChange={e => setName(e.target.value)} placeholder="coding mode" /></label>
        <label className="field">Steps · one per line<textarea required rows={5} value={steps} onChange={e => setSteps(e.target.value)} placeholder={"app:vs code\nopen:https://github.com\ntimer:25 minutes"} /></label>
        <p className="panel-help">Use app:name, open:https://…, search:topic, or timer:25 minutes. Saving an existing name replaces its steps.</p>
        <button className="small-action" disabled={disabled}>{busy ? "Saving…" : "Save routine"}</button>
      </form>
      <h3 className="personal-section">Recurring routines</h3>
      <p className="panel-help">Runs while Ultron is open. Missed times coalesce into one run on launch. Daily and cron times use Windows local time.</p>
      <ul className="personal-list">{(data.schedules || []).map(s => <li key={s.id}><div><strong>{s.routine}</strong>
        <small>{s.kind}: {s.value} · {s.enabled ? "Enabled" : "Paused"}<br />Next: {new Date(s.next_run * 1000).toLocaleString()}<br />Last: {s.last_status}</small>
        {s.last_result && <small>{s.last_result}</small>}</div><div className="row-actions">
          <button disabled={disabled} onClick={() => void act("update_schedule", { id: s.id, enabled: !s.enabled })}>{s.enabled ? "Pause" : "Resume"}</button>
          <button disabled={disabled} onClick={() => void act("delete_schedule", { id: s.id })} aria-label={`Delete schedule ${s.id}`}>Delete</button>
        </div></li>)}</ul>
      {!data.schedules?.length && <p className="panel-empty">No recurring routines yet.</p>}
      <form onSubmit={e => { e.preventDefault(); void act("schedule", { routine, kind, value: scheduleValue }); }}>
        <label className="field">Saved routine<select required value={routine} onChange={e => setRoutine(e.target.value)}><option value="">Choose a routine</option>{data.routines.map(r => <option key={r.name} value={r.name}>{r.name}</option>)}</select></label>
        <label className="field">Repeat<select value={kind} onChange={e => { setKind(e.target.value); setScheduleValue(e.target.value === "daily" ? "09:00" : e.target.value === "cron" ? "0 9 * * 1-5" : "1 hour"); }}><option value="interval">Every interval</option><option value="daily">Daily at a time</option><option value="cron">Cron expression</option></select></label>
        <label className="field">{kind === "interval" ? "Interval (at least 1 minute)" : kind === "daily" ? "Local time (HH:MM)" : "Five-field cron expression"}<input required value={scheduleValue} onChange={e => setScheduleValue(e.target.value)} /></label>
        <button className="small-action" disabled={disabled || !data.routines.length}>{busy ? "Saving…" : "Schedule routine"}</button>
      </form>
    </>}
    {tab === "documents" && <>
      <p className="panel-help">Index files you choose, then ask Ultron questions about them. Text, Markdown, PDF, Word (.docx), Excel (.xlsx), CSV and source files stay in the local index. Retrieved passages go to your selected brain, including OpenAI when cloud mode is enabled.</p>
      <form onSubmit={e => { e.preventDefault(); void act("index_documents", { path }); }}>
        <label className="field">File or folder path<input required value={path} onChange={e => setPath(e.target.value)} placeholder="D:/Notes" /></label>
        <p className="panel-help">Up to 200 files per request, 5 MB per file. Scanned PDFs need OCR. Excel reads cached values, up to 20 sheets, 500 rows and 40 columns; formulas are not recalculated. Re-index after editing.</p>
        <button className="small-action" disabled={disabled}>{busy ? "Indexing…" : "Index documents"}</button>
      </form>
      <ul className="personal-list">{(data.documents || []).map(d => <li key={d.source}><div><strong>{d.source}</strong><small>{d.chunks} passages</small></div>
        <button disabled={disabled} onClick={() => void act("remove_document", { source: d.source })} aria-label={`Remove ${d.source}`}>Remove</button></li>)}</ul>
      {!data.documents?.length && <p className="panel-empty">No indexed documents. Add a file or folder above, then ask “What do my documents say about…?”</p>}
    </>}
    <p role="status" className="form-status">{status}</p>
  </div>;
}
