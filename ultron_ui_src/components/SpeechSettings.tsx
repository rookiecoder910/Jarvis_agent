"use client";

import { useState } from "react";

export default function SpeechSettings({ speech, devices, level, connected, call }: {
  speech: { device: number | null; min_rms: number; language: string; engine?: string };
  devices: { id: number; name: string }[]; level: { value: number; rms: number; floor: number };
  connected: boolean; call: (...args: any[]) => Promise<any>;
}) {
  const [device, setDevice] = useState(String(speech.device ?? "default"));
  const [threshold, setThreshold] = useState(speech.min_rms);
  const [language, setLanguage] = useState(speech.language);
  const [engine, setEngine] = useState(speech.engine || "google");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  return <details className="speech-settings"><summary>Microphone & speech</summary>
    <label className="field">Live microphone level<meter min={0} max={1} value={level.value} aria-label="Microphone input level" /></label>
    <p className="panel-help">RMS {level.rms.toFixed(4)} · noise {level.floor.toFixed(4)}. Speak to check the meter.</p>
    <form onSubmit={async e => {
      e.preventDefault(); setBusy(true); setStatus("Applying…");
      try {
        const r = await call(device, threshold, language, engine);
        setStatus(r?.ok ? "Microphone settings saved." : r?.error || "Core unavailable. Try again.");
      } catch { setStatus("Could not apply settings. Try again."); }
      finally { setBusy(false); }
    }}>
      <label className="field">Input device<select value={device} onChange={e => setDevice(e.target.value)}>
        <option value="default">Windows default</option>
        {devices.map(d => <option key={d.id} value={d.id}>{d.name}</option>)}
      </select></label>
      <label className="field">Speech threshold · {threshold.toFixed(4)}<input type="range" min={0.0005} max={0.02} step={0.0005} value={threshold} onChange={e => setThreshold(Number(e.target.value))} /></label>
      <p className="panel-help">Lower for quiet speech. Raise if background noise starts recording.</p>
      <label className="field">Recognition language<input required value={language} onChange={e => setLanguage(e.target.value)} placeholder="en-IN" /></label>
      <label className="field">Speech recognition<select value={engine} onChange={e => setEngine(e.target.value)}>
        <option value="whisper">Offline Whisper · CPU</option><option value="google">Google · internet required</option>
      </select></label>
      <p className="panel-help">Whisper keeps voice and wake-word transcription on this PC. It requires the downloaded base model. Google sends captured speech online.</p>
      <button className="small-action" disabled={!connected || busy}>{busy ? "Applying…" : "Apply microphone settings"}</button>
      <p className="form-status" role="status">{status}</p>
    </form>
  </details>;
}
