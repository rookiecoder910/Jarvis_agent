"use client";

import { useEffect, useState } from "react";

interface Conversation { id: number; title: string; updated: number; summary: string; messages: number }
interface TaskRow { id: string; request: string; intent: string; status: string; steps: { title: string; status: string }[] }

export default function HistoryPanel({ connected, busy, privateChat, call, setPrivate }: {
  connected: boolean; busy: boolean; privateChat: boolean;
  call: (operation: string, payload?: object) => Promise<any>;
  setPrivate: (on: boolean) => void;
}) {
  const [items, setItems] = useState<Conversation[]>([]);
  const [tasks, setTasks] = useState<TaskRow[]>([]);
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("");
  const [renaming, setRenaming] = useState<number | null>(null);
  const [title, setTitle] = useState("");
  const [confirm, setConfirm] = useState<number | null>(null);

  async function act(operation: string, payload?: object, note?: string) {
    setStatus("");
    try {
      const result = await call(operation, payload);
      if (!result?.ok) throw new Error(result?.error || "Core unavailable. Start Ultron and try again.");
      if (result.items && operation !== "tasks") setItems(result.items);
      if (operation === "tasks") setTasks(result.items || []);
      if (note) setStatus(note);
    } catch (e) { setStatus(e instanceof Error ? e.message : "That did not work. Try again."); }
  }

  useEffect(() => {
    if (!connected) return;
    void act("list", { query: "" });
    void act("tasks");
  }, [connected]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="personal-body history-body">
      <div className="app-toolbar">
        <button className="small-action" disabled={!connected || busy}
          onClick={() => void act("new", undefined, "Started a new conversation. The previous one is kept below.")}>New conversation</button>
        <button className="small-action" role="switch" aria-checked={privateChat} disabled={!connected}
          title="While on, nothing you say is saved to history." onClick={() => setPrivate(!privateChat)}>
          Temporary: {privateChat ? "ON" : "OFF"}
        </button>
      </div>
      <label className="field">Search past conversations
        <input value={query} placeholder="A word or topic" spellCheck={false}
          onChange={e => setQuery(e.target.value)}
          onKeyDown={e => { if (e.key === "Enter") void act("list", { query }); }} />
      </label>
      <p className="form-status" role="status">{status}</p>
      {!items.length && <p className="panel-empty">{query ? "No conversation matches that." : "Finished conversations appear here after you start a new one."}</p>}
      <ul className="personal-list history-list">
        {items.map(c => (
          <li key={c.id}>
            {renaming === c.id ? (
              <form onSubmit={e => { e.preventDefault(); void act("rename", { id: c.id, title }); setRenaming(null); }}>
                <input autoFocus value={title} maxLength={80} aria-label="Conversation name" onChange={e => setTitle(e.target.value)} />
                <button type="submit">Save</button>
              </form>
            ) : (
              <>
                <span className="history-title" title={c.summary}>{c.title || "Untitled"}
                  <small>{new Date(c.updated * 1000).toLocaleDateString()} · {c.messages} messages</small>
                </span>
                <span className="history-actions">
                  <button disabled={busy} onClick={() => void act("open", { id: c.id }, "Conversation reopened.")}>Open</button>
                  <button onClick={() => { setRenaming(c.id); setTitle(c.title); }}>Rename</button>
                  {confirm === c.id
                    ? <button className="danger" onClick={() => { setConfirm(null); void act("delete", { id: c.id }, "Conversation deleted."); }}>Confirm delete</button>
                    : <button onClick={() => setConfirm(c.id)}>Delete</button>}
                </span>
              </>
            )}
          </li>
        ))}
      </ul>
      <details className="speech-settings"><summary>Recent tasks</summary>
        {!tasks.length && <p className="panel-empty">Tasks Ultron carried out are listed here.</p>}
        <ul className="task-history">
          {tasks.map(t => (
            <li key={t.id} className={`task-${t.status}`}>
              <b>{t.status === "done" ? "Done" : t.status === "failed" ? "Failed" : t.status === "cancelled" ? "Stopped" : t.status}</b> {t.request}
              <small>{t.steps.map(s => s.title).join(" → ")}</small>
            </li>
          ))}
        </ul>
        <button className="small-action" disabled={!connected} onClick={() => void act("tasks")}>Refresh</button>
      </details>
    </div>
  );
}
