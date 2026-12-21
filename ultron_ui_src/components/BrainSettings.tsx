"use client";
import { useState } from "react";

const NAMES: Record<string, string> = { ollama: "Local Ollama", openai: "OpenAI cloud", gemini: "Gemini cloud" };

export default function BrainSettings({ provider, keySet, geminiKeySet, geminiModel, geminiModels, connected, call }: {
  provider: string; keySet: boolean; geminiKeySet: boolean; geminiModel: string; geminiModels: string[]; connected: boolean;
  call: (provider: string, key: string, remove: boolean, model: string) => Promise<any>;
}) {
  const [selected, setSelected] = useState(provider);
  const [model, setModel] = useState(geminiModel);
  const hasKey = selected === "gemini" ? geminiKeySet : keySet;
  const models = geminiModels.includes(model) ? geminiModels : [model, ...geminiModels];
  const [key, setKey] = useState("");
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  async function save(remove = false) {
    setBusy(true); setStatus("");
    try {
      const result = await call(selected, !remove && selected !== "ollama" ? key : "", remove, selected === "gemini" ? model : "");
      setKey(""); setShow(false);
      if (!result?.ok) throw new Error(result?.error || "Brain connection unavailable. Restart Ultron.");
      setSelected(result.provider);
      setStatus(result.message);
    } catch (e) { setKey(""); setStatus(e instanceof Error ? e.message : "Could not update the brain connection."); }
    finally { setBusy(false); }
  }
  return <details className="speech-settings"><summary>Brain connection · {NAMES[provider] || provider}</summary>
    <form aria-label="Brain connection" onSubmit={e => { e.preventDefault(); void save(); }} aria-busy={busy}>
      <fieldset className="brain-choice"><legend>Choose brain</legend>
        <label><input type="radio" name="brain-provider" value="ollama" checked={selected === "ollama"} onChange={() => setSelected("ollama")} /> Local Ollama</label>
        <label><input type="radio" name="brain-provider" value="openai" checked={selected === "openai"} onChange={() => setSelected("openai")} /> GPT-6.2 Sol · cloud</label>
        <label><input type="radio" name="brain-provider" value="gemini" checked={selected === "gemini"} onChange={() => setSelected("gemini")} /> Google Gemini · cloud</label>
      </fieldset>
      {selected === "gemini" && <>
        <p className="panel-help" id="gemini-data-help">Cloud requests send your conversation, saved facts, retrieved report excerpts, and requested screenshots to Google. Free-tier keys allow only a few requests per minute and per day; when the limit is reached, Ultron answers with the local model. Basic app commands stay local.</p>
        <p className="panel-help">{geminiKeySet ? "API key configured. Leave blank to keep it." : "Create a key at aistudio.google.com and enter it here, never in chat."} Saved keys are encrypted for your Windows account.</p>
        <label className="field" htmlFor="gemini-key">Gemini API key{!geminiKeySet ? " (required)" : ""}</label>
        <input id="gemini-key" name="gemini-key" type={show ? "text" : "password"} value={key} required={!geminiKeySet} maxLength={1024} autoComplete="new-password" spellCheck={false} autoCapitalize="none" aria-describedby="gemini-data-help" onChange={e => setKey(e.target.value)} />
        <button className="small-action" type="button" aria-pressed={show} onClick={() => setShow(!show)}>{show ? "Hide key" : "Show key"}</button>
        <label className="field">Gemini model<select value={model} onChange={e => setModel(e.target.value)}>{models.map(m => <option key={m} value={m}>{m}</option>)}</select></label>
        <p className="panel-help">The full list of models your key can use appears after the first successful connection.</p>
      </>}
      {selected === "openai" && <>
        <p className="panel-help" id="cloud-data-help">Cloud requests send your conversation, saved facts, retrieved report excerpts, and requested screenshots to OpenAI. API usage is billed to your OpenAI account. Basic app commands stay local.</p>
        <p className="panel-help">{keySet ? "API key configured. Leave blank to keep it." : "Add an OpenAI API key to connect. Enter it here, never in chat."} Saved keys are encrypted for your Windows account.</p>
        <label className="field" htmlFor="openai-key">OpenAI API key{!keySet ? " (required)" : ""}</label>
        <input id="openai-key" name="openai-key" type={show ? "text" : "password"} value={key} required={!keySet} maxLength={1024} autoComplete="new-password" spellCheck={false} autoCapitalize="none" aria-describedby="cloud-data-help" onChange={e => setKey(e.target.value)} />
        <button className="small-action" type="button" aria-pressed={show} onClick={() => setShow(!show)}>{show ? "Hide key" : "Show key"}</button>
      </>}
      <div className="harness-actions"><button className="small-action" type="submit" disabled={!connected || busy}>{busy ? "Connecting…" : "Apply brain"}</button>
        {selected !== "ollama" && hasKey && <button className="small-action" type="button" disabled={!connected || busy} onClick={() => void save(true)}>Remove saved key</button>}</div>
      <p className="form-status" role="status">{status}</p>
    </form>
  </details>;
}
