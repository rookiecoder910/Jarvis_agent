"""Speech-recognition benchmark that needs no microphone and makes no sound.

It writes a few spoken commands to WAV files with the offline Windows voice, then
runs Ultron's own `transcribe()` on them and reports, for each beam size:

  - seconds to recognise each command (after a warm-up run, so model loading is separate),
  - whether the wake name was found by the same matcher the wake listener uses.

This measures the recogniser on a clear synthetic voice. It says nothing about a
particular microphone, room, accent or Bluetooth headset; those need a live test.

    python ultron_voice_bench.py                # beam sizes 5 and 1, configured model
    python ultron_voice_bench.py --model base   # try another installed Whisper model
    python ultron_voice_bench.py --out runs/voice_bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
import wave

import numpy as np

PHRASES = [
    "Ultron, open Brave.",
    "Ultron, what time is it?",
    "Ultron, open Notepad and write hello from Ultron.",
    "Ultron, make it shorter.",
    "Ultron, search GitHub for pandas.",
    "Please open the downloads folder.",          # no wake name: must not wake
]


def synthesise(folder: str) -> list[tuple[str, str]]:
    """Speak each phrase into a WAV file (nothing is played aloud)."""
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)
    files = []
    for index, phrase in enumerate(PHRASES):
        path = os.path.join(folder, f"phrase{index}.wav")
        engine.save_to_file(phrase, path)
        files.append((phrase, path))
    engine.runAndWait()
    return [(phrase, path) for phrase, path in files if os.path.exists(path) and os.path.getsize(path) > 1000]


def load(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as handle:
        rate, width, channels = handle.getframerate(), handle.getsampwidth(), handle.getnchannels()
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError("Expected 16-bit audio from the Windows voice.")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def run(model: str | None, beams: list[int], language: str, device: str | None = None) -> dict:
    import ultron_wake
    from jarvis_config import Config
    from jarvis_voice import transcribe
    speech = dict(Config().get("speech") or {})
    speech["engine"] = "whisper"
    if model:
        speech["whisper_model"] = model
    if device:
        speech["whisper_device"] = device
    report = {"model": speech.get("whisper_model", "base"), "device": speech.get("whisper_device", "cpu"),
              "language": language, "voice": "offline Windows voice (synthetic)", "beams": {}}
    with tempfile.TemporaryDirectory() as folder:
        clips = [(phrase, *load(path)) for phrase, path in synthesise(folder)]
    if not clips:
        raise RuntimeError("The offline Windows voice produced no audio files.")
    started = time.perf_counter()
    transcribe(clips[0][1], clips[0][2], language, options=dict(speech, beam_size=1))
    report["model_load_and_first_run_s"] = round(time.perf_counter() - started, 2)
    for beam in beams:
        rows = []
        for phrase, audio, rate in clips:
            began = time.perf_counter()
            text = transcribe(audio, rate, language, options=dict(speech, beam_size=beam)) or ""
            seconds = time.perf_counter() - began
            found = ultron_wake.find(text, "ultron")
            rows.append({"said": phrase, "heard": text, "seconds": round(seconds, 2),
                         "audio_seconds": round(len(audio) / rate, 2),
                         "wake": found[1] if found else None,
                         "wake_expected": phrase.lower().startswith("ultron"),
                         "command": found[0] if found else ""})
        times = [r["seconds"] for r in rows]
        report["beams"][str(beam)] = {
            "median_s": round(statistics.median(times), 2), "max_s": round(max(times), 2),
            "wake_correct": sum(1 for r in rows if bool(r["wake"]) == r["wake_expected"]), "phrases": len(rows), "rows": rows}
    from jarvis_voice import whisper_device
    report["device_used"] = whisper_device(speech)   # "cpu" if the GPU libraries could not be loaded
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", help="Whisper model name (must already be downloaded)")
    parser.add_argument("--beams", default="5,1")
    parser.add_argument("--language", default="en-IN")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="override speech.whisper_device for this run")
    parser.add_argument("--out")
    args = parser.parse_args()
    report = run(args.model, [int(b) for b in args.beams.split(",")], args.language, args.device)
    print(f"Whisper {report['model']} on {report['device_used']} · {report['voice']}")
    print(f"Model load + first run: {report['model_load_and_first_run_s']} s")
    for beam, data in report["beams"].items():
        print(f"\nbeam_size {beam}: median {data['median_s']} s, slowest {data['max_s']} s, "
              f"wake decision right for {data['wake_correct']} of {data['phrases']}")
        for row in data["rows"]:
            print(f"  {row['seconds']:5.2f} s  wake={str(row['wake']):5}  said: {row['said']!r}  heard: {row['heard']!r}")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
