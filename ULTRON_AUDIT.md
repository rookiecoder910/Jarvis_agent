# Ultron audit

Audit date: 22 December 2026. Baseline before any change: 97 automated tests, all passing
(`python -X utf8 -m unittest discover -s . -p "test_ultron*.py"`).

## What was inspected

- `docs/Ultron_Architecture_Guide.pdf`, `README.md`, `context.md`, `FREEFALL_INTEGRATION.md`, `commands.txt`.
- Git state: one commit (`0e65997`) holds the app. `context.md`, `docs/` and the built `ultron_ui/` chunks were untracked.
- Every Python module in the project root, the React source in `ultron_ui_src/`, the SQLite schema in
  `data/ultron.sqlite3` (read-only), and the Freefall bridge. Freefall itself (`D:\freefall`) was read, not changed.

## Architecture as found

| Layer | Files | Notes |
|---|---|---|
| Window and controller | `ultron.py` | pywebview window, JS bridge, mic / camera / wake word ownership |
| Brain | `jarvis_brain.py` | routing, built-in commands, Ollama client, history, cloud fallback |
| Model providers | `jarvis_brain.py` (Ollama), `ultron_cloud.py` (OpenAI, Gemini) | same `chat_stream` shape |
| Tool loop | `ultron_agent.py`, `ultron_tools.py`, `ultron_retrieval.py` | evidence pre-fetch, bounded tool calls |
| Desktop | `ultron_apps.py`, `ultron_dictation.py`, `ultron_notepad.py`, `ultron_pointer.py`, `ultron_freefall.py` | launch, literal dictation, halo, Freefall bridge |
| Data | `ultron_tasks.py` | facts, reminders, routines, schedules, one flat history table |
| Voice | `jarvis_voice.py`, `jarvis_mic.py`, `jarvis_gestures.py` | edge-tts / SAPI, faster-whisper, MediaPipe |

Safety mechanisms already present and kept: one on/off "Computer access" flag (`brain.allow_actions`), Freefall's own
console consent and Esc-Esc stop, verified typing guard for Freefall sessions, app launches only from a catalog (no shell),
allow-listed routine steps, DPAPI-encrypted API keys, tool results treated as data.

## Problems confirmed

| # | Problem | Evidence | Status |
|---|---|---|---|
| 1 | Requests to write generated content were typed literally or explained instead of done | `ultron_dictation.parse("open Notepad and write a paragraph about AI")` returned the literal value `a paragraph about AI`; other phrasings fell through to the chat model | Fixed (`ultron_workflows.py`) |
| 2 | No task structure: no steps, no record of what was verified, no ledger | Replies were free text; nothing persisted about actions | Fixed (`ultron_task.py`, `tasks` table) |
| 3 | No follow-up editing of a document | No document handle was kept after writing | Fixed (Notepad, Word; Excel and PowerPoint in the second session) |
| 4 | Browser follow-ups unsupported | "Now search for numpy" opened a Google search; "open the first result" went to the model | Fixed for GitHub |
| 5 | Multi-step browser request refused | `_browser_command` answered "Please give me just the search or website first" | Fixed for the GitHub flow |
| 6 | Permissions were one on/off flag checked in about a dozen places | `grep allow_actions` | Central policy with four levels added; old flag still honoured |
| 7 | No offline / auto / online mode, no privacy mode | Not present | Added (`ultron_policy.py`) |
| 8 | Empty web results were handed to the model as evidence | `prefetch` only checked for `"ok": false` | Fixed |
| 9 | Search could take about 50 s before failing; one configured backend (`google`) does not exist in the installed ddgs | Code reading and live run | Fixed: 12 s budget |
| 10 | Every saved fact was sent with every request, including to cloud brains | `_ask_llm`, `run_agent` | Fixed: relevance selection |
| 11 | Passwords could be stored as memories | `remember that my password is …` was accepted | Fixed |
| 12 | A side effect could repeat if the model retried | No ledger | Fixed: per-request effects ledger |
| 13 | Halo overlay had no cleanup and no preview | `PointerHalo` thread ran forever | Fixed |
| 14 | `pywin32` used but not in `requirements.txt`; first comment mentioned clap automation | File contents | Fixed |
| 15 | `context.md` contradicted itself | Sections dated November described Google speech and Ollama 0.20.4 | Replaced by a short current file in the second session; the old text is kept unchanged in `docs/context_history.md` |
| 16 | Ollama kept the model in GPU memory after Ultron closed | Observed: 3.2 GB held | See TEST_REPORT.md, performance section |
| 17 | Only the exact word "Ultron" woke the assistant | `_wake_loop` matched one spelling; Whisper often writes "Altron" or "ul tron" | Fixed (`ultron_wake.py`), strict matching still available |
| 18 | Ultron could wake on its own spoken reply | No check of what the speaker had just said | Fixed: echo guard |
| 19 | A microphone that dropped stayed dead until restart | `MicHub` opened the stream once | Fixed: reconnection with backoff, falls back to the default device |
| 20 | Only the last few turns reached the model; older conversations never did | `model_history` | Fixed for the local model: archived recall and a digest |
| 21 | A dead Ollama read as running for up to 5 s | Tags cache in `is_up` | Fixed: port probe |
| 22 | Edits to a Hinglish document came back in English | Real-model run, second session | Fixed: the prompt names the document language |
| 23 | Speech recognition takes about 3 s per command on the CPU | `runs/voice_bench.json` | Fixed on this PC: GPU libraries installed with permission, about 0.3 s (`runs/voice_bench_gpu.json`) |
| 24 | Asked for another slide, the model added bullets instead; asked to delete a slide, it reworded another | Live PowerPoint run | Fixed: slides and rows are added and removed without rewriting the rest |

## Items in the architecture PDF that were already fixed

- "Nothing is saved in git": the app was committed as `0e65997` before this work.
- Speech starts with the first sentence: already in place.
- Follow-up questions that need a search: already in place (`Brain.standalone`).

## Not changed, by design

- Freefall and its consent prompts; standalone Freefall is untouched. No file in `D:\freefall` was edited.
- No global keyboard or mouse hooks, no cursor theme changes, no administrator elevation.
- No model downloaded, no Windows setting changed, nothing committed or pushed. The only packages installed are the NVIDIA cuBLAS and cuDNN pip packages, with the user's permission.
