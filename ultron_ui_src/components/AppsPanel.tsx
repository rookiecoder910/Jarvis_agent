"use client";

import { useState } from "react";

export interface AppSnapshot {
  items: { name: string; kind: string; aliases: string[] }[];
  aliases: Record<string, string>;
  loaded: boolean;
  warning: string;
}

export default function AppsPanel({ data, connected, call }: {
  data?: AppSnapshot; connected: boolean;
  call: (operation: string, payload: object) => Promise<any>;
}) {
  const [query, setQuery] = useState("");
  const [alias, setAlias] = useState("");
  const [target, setTarget] = useState("");
  const [name, setName] = useState("");
  const [path, setPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [manage, setManage] = useState(false);
  const disabled = !connected || busy;
  const items = data?.items || [];
  const filtered = items.filter(app => [app.name, ...app.aliases].join(" ").toLowerCase().includes(query.trim().toLowerCase()));
  async function act(op: string, payload: object, done?: () => void) {
    setBusy(true); setStatus("");
    try {
      const result = await call(op, payload);
      if (!result?.ok) throw new Error(result?.error || "Core unavailable. Start Ultron and try again.");
      done?.(); setStatus(result.message || "Saved.");
    } catch (e) { setStatus(e instanceof Error ? e.message : "Could not complete the action. Try again."); }
    finally { setBusy(false); }
  }
  return <div className="personal-body apps-body">
    <p className="panel-help">Say “Ultron, open Brave”.</p>
    <div className="app-toolbar"><span>{data?.loaded ? `${items.length} apps detected` : "Discovering installed apps…"}</span>
      <div className="row-actions app-tools"><button className="small-action" aria-expanded={manage} onClick={() => setManage(!manage)}>Manage</button>
        <button className="small-action" disabled={disabled} onClick={() => void act("refresh_apps", {})}>{busy ? "Working…" : "Refresh"}</button></div></div>
    {data?.warning && <p className="form-status" role="status">{data.warning}</p>}
    <label className="field">Find an app<input value={query} onChange={e => setQuery(e.target.value)} placeholder="Brave, Codex, Claude…" /></label>
    <p className="form-status" role="status">{status}</p>
    {manage && <div><details className="speech-settings"><summary>Voice aliases</summary>
      <p className="panel-help">Give an app an easy spoken name, such as “work browser”.</p>
      <ul className="personal-list">{Object.entries(data?.aliases || {}).map(([spoken, app]) => <li key={spoken}>
        <div><strong>{spoken}</strong><small>{app}</small></div><button disabled={disabled} aria-label={`Remove alias ${spoken}`} onClick={() => void act("remove_app_alias", { alias: spoken })}>Remove</button>
      </li>)}</ul>
      <form onSubmit={e => { e.preventDefault(); void act("save_app_alias", { alias, target }, () => setAlias("")); }}>
        <label className="field">Spoken name<input required maxLength={80} value={alias} onChange={e => setAlias(e.target.value)} placeholder="work browser" /></label>
        <label className="field">App to launch<select required value={target} onChange={e => setTarget(e.target.value)}><option value="">Choose an app</option>{items.map(app => <option key={app.name} value={app.name}>{app.name}</option>)}</select></label>
        <button className="small-action" disabled={disabled || !items.length}>Save voice alias</button>
      </form>
    </details>
    <details className="speech-settings"><summary>Add an unlisted app</summary>
      <p className="panel-help">For a portable app, choose its executable or shortcut path. This adds a launcher entry; removing it never uninstalls the app.</p>
      <form onSubmit={e => { e.preventDefault(); void act("save_custom_app", { name, path }, () => { setName(""); setPath(""); }); }}>
        <label className="field">App name<input required maxLength={80} value={name} onChange={e => setName(e.target.value)} placeholder="My editor" /></label>
        <label className="field">Executable or shortcut path<input required value={path} onChange={e => setPath(e.target.value)} placeholder="D:/Tools/MyEditor.exe" /></label>
        <button className="small-action" disabled={disabled}>Save app</button>
      </form>
    </details></div>}
    {filtered.length > 60 && <p className="panel-help">Showing 60 of {filtered.length}. Search to narrow the list.</p>}
    {!filtered.length && data?.loaded && <p className="panel-empty">No matching app found. Refresh after installing an app, or add its path above.</p>}
    <ul className="personal-list">{filtered.slice(0, 60).map(app => <li key={app.name}>
      <div><strong>{app.name}</strong><small>{app.kind === "custom" ? "Custom launcher" : "Installed app"}</small>{!!app.aliases.length && <small>Also say: {app.aliases.join(", ")}</small>}</div>
      <div className="row-actions"><button disabled={disabled} aria-label={`Launch ${app.name}`} onClick={() => void act("launch_app", { name: app.name })}>Launch</button>
        <button disabled={disabled} aria-label={`Close ${app.name}`} onClick={() => void act("close_app", { name: app.name })}>Close</button>
        {app.kind === "custom" && <button disabled={disabled} aria-label={`Remove launcher ${app.name}`} onClick={() => void act("remove_custom_app", { name: app.name })}>Remove</button>}</div>
    </li>)}</ul>
  </div>;
}
