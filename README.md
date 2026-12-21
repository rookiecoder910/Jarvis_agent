# U.L.T.R.O.N. — Desktop Assistant

A local AI assistant for Windows with a holographic orb interface.

| Feature | How |
|---|---|
| **Interface** | The ULTRON holographic orb (Three.js, bloom, drifting code, orbiting debris) in a native window. It pulses with Ultron's voice, glows while listening and spins up while thinking. |
| **Brain** | Local **Ollama** or optional **GPT-6.2 Sol** through OpenAI. Streams answers and uses bounded retrieval tools. Basic app commands work locally. |
| **Voice** | Deep American neural voice (`en-US-ChristopherNeural`, pitch −8 Hz), with an offline Windows-voice fallback. |
| **Voice commands** | MIC button, **Ctrl+Space**, or an open-palm ✋ gesture. Optional hands-free wake word "Ultron, …". |
| **Chat** | Type in the command bar. Built-in commands run instantly; everything else goes to Ollama. |
| **Hand gestures** | Pinch + move spins the orb, pinch with both hands zooms; finger gestures run commands; 🤘 toggles the air mouse. |

**Credits:** the orb interface is [ultron-by-sagar-builds](https://github.com/SAGAR-TAMANG/ultron-by-sagar-builds)
by Sagar Tamang (@sagar_builds), MIT License — see `ultron_ui/LICENSE-ULTRON-ORB.txt`. Its source, with the
assistant panels added, is in `ultron_ui_src/`.

**Run Ultron:** double-click `run_ultron.bat` (or `python ultron.py`). The first launch installs
`pywebview` automatically.

## Setup

### Brain, app closing, reports and news

In **Setup → Brain connection**, choose **Google Gemini · cloud** (key from aistudio.google.com; falls back to the local model when its limit is reached) or **GPT-6.2 Sol · cloud**, paste that provider's
API key into the password field, and click **Apply brain**. Connection/model access is
checked before switching. API usage requires your own OpenAI access and billing.
The key is encrypted with Windows DPAPI in ignored `data/openai-key.dpapi`, never saved
in chat or configuration JSON. `OPENAI_API_KEY` is also supported when no saved key exists.
**Remove saved key** deletes that file and selects Local Ollama; an environment key,
if set outside Ultron, must be removed there separately.

Cloud requests send conversation history, saved facts, retrieved file passages and requested
screenshots to OpenAI. The Responses API uses `store: false`; provider retention policies
still apply. Ultron does not switch to cloud automatically. Failed cloud requests are not
retried after actions, and do not open a browser search with your prompt. Select
**Local Ollama** to use local models. The local and cloud model selections are separate.

**Close an app:** say `Ultron, close Notepad` or `Notepad band karo`, or click **Close**
in Apps. Ultron resolves the detected executable, sends a normal Windows close request,
and checks visible windows again. Store apps such as Calculator, whose window is hosted
by Windows, receive the same close-button request on that window. Unsaved-work prompts remain available; no process kill
or force-close is used. Apps with an unresolved executable need a custom executable entry
in Apps → Manage. Explorer closing is excluded because its process owns the Windows desktop.

**Reports:** Personal → Documents indexes selected PDFs, DOCX, XLSX, CSV, text and source files.
Ask questions about an indexed report; answers use passages with file/page/sheet references.
Excel uses cached values rather than recalculating formulas (20 sheets, 500 rows and 40
columns per sheet). Limits: 200 files/request, 5 MB/file, 100 PDF pages, 30 MB expanded
Office document size. Scanned PDFs still require OCR. Re-index after changing a file.

**News:** requests mentioning news/headlines retrieve live Google News RSS discovery results
with publishers, publication dates and links before the model answers. The `news_search`
tool is available for follow-up research; `web_search` and `read_web` remain available for
original articles. A headline is labeled as a headline, not treated as a full article.
Sources are appended to the answer. Feed or network failures are surfaced as failed tool
results. Internet access is required for fresh news, including in local-model mode.

Validation: `python -m unittest -q test_ultron_upgrade test_ultron_harness test_ultron_apps test_ultron_agent test_ultron_features`.
Cloud streaming/tool/vision transport and DPAPI are tested with synthetic credentials and
mocked API responses. A live cloud response requires the user's API key. A real Windows
test window was closed with `CloseMainWindow`, and live news retrieval plus the existing
local-model news path were exercised.

This PC now uses the signed portable Ollama **0.40.17** runtime in
`%LOCALAPPDATA%\Ultron\Ollama-0.40.17\ollama.exe`, selected by `brain.ollama_path`.
Its Vulkan backend detected the RTX 4050, and the existing local model returned a real
GPU-backed response. The original Windows Ollama installation remains available.

**Qwen3.5:4b setup is a separate resumable download.** `python setup_qwen.py` downloads
through Ollama, verifies a synthetic image and a harmless tool call, then selects the
local brain/vision model only after those checks pass. It preserves the cloud provider
choice and any local model selection changed during installation. Restart Ultron after
setup reports ready. Say **“Ultron, local model status”** to check progress; status is in
`data/local_model_setup.json`, with logs in `logs/qwen_setup.log`. The current local model
remains selected while setup runs. OpenAI activation still requires your API key.

### OpenHarness coding agents

The **Harness** tab connects to the real [OpenHarness](https://github.com/autonomous-ai/openharness)
Windows CLI. It can start its local runtime, list sessions, start Codex/Claude tasks in a saved
project folder, read answers, and close idle sessions. Use **Open terminal** to answer agent
login, folder-trust, or permission prompts. Tasks use **Ask** or **Plan** permissions.
The existing Ollama assistant and Ultron wake word remain available.

This computer has Harness **0.6.79** installed under `%USERPROFILE%\.harness`.
On another Windows installation, run `powershell -ExecutionPolicy Bypass -File install_harness.ps1`.
The installer source is pinned to upstream commit `150f267c679b2e72aa611605675c1718c28112ff`;
it downloads the current signed release and does not install a startup service.

Restart Ultron, open **Harness**, save your project folder (the local runtime starts by
itself the first time sessions or a task need it; **Start runtime** does it manually),
then enter a task. **Sign in** opens the official Harness login in a separate terminal.
Local operation is available signed out; remote machines and account-controlled agent starts
require the relevant Harness account settings. Codex and Claude use their own subscriptions/logins.
Ultron displays upstream refusals without changing those settings.

Typed or spoken commands:

```text
Ultron, harness status
Ultron, harness sessions
Ultron, open harness terminal
Ultron, harness ask Codex to review this project
harness task claude: explain the authentication flow
harness plan codex: plan the next change
set harness project D:\MyProject
harness show SESSION_NAME_OR_ID
harness close SESSION_NAME_OR_ID
```

Task commands use the saved folder (initially this project). Starting work sends the task to the
selected coding agent, which can edit that folder after its own approvals. Session lists/results
refresh on request. Closing Ultron leaves Harness and its sessions running. Close refuses active
work; Ultron does not expose forced closure or automatic approval answers. After a launch timeout,
refresh sessions before retrying, since the daemon may already have accepted it.

Validation: `python -m unittest -q test_ultron_harness test_ultron_apps test_ultron_agent test_ultron_features`.
Real installed runtime status/listing were verified. A live coding task was not verified from this
Codex session: upstream reports `SIGNED_OUT` and that agent starts require the person's settings.
UI interaction tests cover task arguments, permission errors and session reading with a test bridge.

OpenHarness is MIT licensed; see `docs/LICENSE-OPENHARNESS.txt`.

```bash
pip install -r requirements.txt
ollama pull gemma3          # or any model you like — see "Brain" below
python ultron.py            # or double-click run_ultron.bat (no console)
```

You don't need to start Ollama yourself: if it isn't already running, Jarvis runs `ollama serve` silently
in the background (no window) and waits for it before loading the model. Server output goes to
`logs/ollama_serve.log`; the activity log is mirrored to `logs/ultron.log`. If the server dies mid-session, Jarvis restarts it on your next question. Closing Jarvis leaves the
server running so the model stays warm (end it from Task Manager → `ollama.exe` if needed). On first launch with gestures on,
the 7.8 MB hand model downloads to `models/`.

## Talking to Jarvis

Built-in commands (instant, no model needed):

| Say / type | Does |
|---|---|
| `search <anything>` · `google <q>` | Google search |
| `play <song>` · `youtube <q>` · `search <q> on youtube` | YouTube results |
| `open youtube / github / gmail / maps / …` | Opens the site |
| `open notepad / calculator / vs code / settings / …` | Launches the app |
| `open docs.python.org` | Any domain |
| `ask chatgpt <question>` | Opens ChatGPT with the question |
| `wiki <topic>` | Reads the Wikipedia summary aloud |
| `time` · `date` · `volume up/down` · `mute` · `screenshot` | — |
| `pull <model>` | Download an Ollama model and switch to it, e.g. `pull gemma4:e2b-it-qat` |
| `stop` · `clear chat` | Interrupt · forget the conversation |

Anything else (“explain RSA like I'm five”, “find me a pasta recipe and open it”) goes to the Ollama model,
which can trigger the same actions itself.

## Gestures

| Trigger | Action |
|---|---|
| ☝ one finger | ChatGPT |
| ✌ two fingers | YouTube |
| three fingers | Browser homepage |
| ✋ open palm | Start a voice command |
| ✊ fist · `Esc` | Stop talking / cancel |
| 👍 / 👎 | Volume up / down |
| 🤘 index + pinky | Air mouse on/off — index finger moves the cursor, pinch thumb+index = click, thumb+middle = right-click |

Hold a gesture ~0.6 s to fire it. The numbered actions are defined in `ACTIONS` in `ultron.py`;
gesture mappings live in `jarvis_config.json` → `gestures.actions` (values: `action:1-3`, `listen`, `stop`,
`volume_up`, `volume_down`, `toggle_mouse`, `open:<url>`, `search:<q>`, `app:<name>`).

## Configuration — `jarvis_config.json`

Created on first run. Most of it is also editable from the GUI.

- `brain.model` — `""` = auto-pick: the best installed model that fits in your GPU memory (prefers
  Gemma → Qwen → Llama…). Or set one explicitly. If a model is too big to load, Jarvis falls back to a
  smaller installed one automatically.
- `brain.num_ctx` — context length; `0` lets Ollama size it for your GPU.
- `brain.host` — default `http://localhost:11434`; point it at another machine running Ollama if you like
  (auto-start only applies to a local host).
- `brain.auto_start_ollama` — start `ollama serve` if it isn't running (default `true`).
- `brain.ollama_window` — `"hidden"` (background, default), `"normal"` (visible terminal running
  `start_ollama.bat`) or `"minimized"`.
- `brain.ollama_path` — full path to `ollama.exe` if it isn't on PATH or in the default install folder.
- `brain.think` — `false` hides/disables reasoning for thinking models so replies come fast.
- `brain.web_fallback` — if Ollama is down, open a web search instead.
- `voice.edge_voice`, `voice.pitch`, `voice.rate` — e.g. `"-6Hz"` for a deeper JARVIS.
- `voice.engine` — `"edge"` (neural, needs internet) or `"sapi"` (offline). Install the **English (UK)** speech pack
  in Windows Settings → Time & language → Speech to get the offline British voice “George”.
- `speech.language` — recogniser language, default `en-IN`.
- `speech.wake_variants` — accept near-misses of the wake name such as "Altron" (default `true`).
- `speech.echo_guard_seconds` — how long after Ultron stops speaking the wake listener ignores what it hears (default `0.4`).
- `speech.reconnect` — reopen the microphone by itself after it drops (default `true`).
- `speech.beam_size` — Whisper beam size, 1 to 10 (default `5`).
- `speech.whisper_device` — `"cpu"` by default. `"cuda"` runs Whisper on an NVIDIA GPU, about ten times faster here, and needs `pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10"`. If the libraries cannot be loaded Ultron says so once and uses the CPU.
- `brain.recall_archive` — let the local model see matching turns from older conversations (default `true`).
- `user_title` — what Jarvis calls you (default `sir`).

## Files

| File | Purpose |
|---|---|
| `ultron.py` | **Ultron app (start here)** — native window + bridge to the orb UI |
| `ultron_ui/` | Built orb interface (static files, no Node.js needed) |
| `ultron_ui_src/` | Source of the interface (Next.js + Three.js) |
| `jarvis_brain.py` | Routing, built-in commands, PC actions, history |
| `ultron_ollama.py` | Ollama client |
| `ultron_wake.py` | Wake-name matching and the self-trigger guard |
| `jarvis_voice.py` | Neural / offline voice, speech-to-text |
| `jarvis_gestures.py` | MediaPipe hand tracking, gestures, air mouse |
| `jarvis_mic.py` | One shared microphone stream for voice and wake word |

## Troubleshooting

| Issue | Fix |
|---|---|
| `BRAIN offline` | Read `logs/ollama_serve.log` and `logs/jarvis.log`. If Ollama isn't installed, get it from ollama.com. |
| Two Ollama windows / port in use | The Ollama tray app is already serving; Jarvis detects this and won't start another. |
| `BRAIN no models` | Type `pull gemma4:e2b-it-qat` in the Jarvis chat. |
| `BRAIN model too big` / 500 error | The model needs more memory than is free (see `logs/ollama_serve.log`). Close some apps or type `pull gemma4:e2b-it-qat` (4.3 GB, fits a 6 GB GPU). |
| First reply is slow | The model is loading into RAM; Jarvis pre-loads it on start and keeps it warm 30 min. |
| Robotic voice | Neural voice needs internet; it retries every minute. Offline it uses Windows voices. |
| `CAM error` | Another app is using the webcam, or set `gestures.camera_index` to `1`. |
| Voice commands not understood | Check `speech.language`; speech-to-text uses Google's free endpoint (needs internet). |


## Personal tools and screen understanding

Restart Ultron after updating. The **Personal** panel has Reminders, Memory, and Routines
tabs; switch to **Activity** for the log. Personal data lives locally in `data/ultron.sqlite3`
(ignored by git). Recent conversations (up to 20 turns) restore at startup. Clearing chat
removes conversation history; saved facts are managed separately.

| Say / type | Does |
|---|---|
| `remember that my project folder is D:/Jarvis_agent` | Saves a fact for future conversations |
| `list memories` / `forget memory 1` | Lists facts / deletes one by ID |
| `remind me in 20 minutes to stretch` | Creates a persistent reminder |
| `set a timer for 1 hour 20 minutes` | Creates a persistent timer |
| `list reminders` / `cancel timer 1` | Lists pending items / cancels by ID |
| `analyze screen` / `what's on my screen?` / `explain this error` | Captures and explains the screen |
| `analyze screen: summarize this page` | Asks a specific question about the capture |
| `list routines` / `run coding mode` | Lists / runs a saved routine |

Reminders appear in the HUD and speak if spoken replies are enabled. Ultron must be open
to alert; overdue items are delivered next launch. It does not wake a sleeping PC.

In **Setup → Microphone & speech**, choose a microphone, watch its live meter, set the
recognition language (`en-IN`, `hi-IN`, etc.), and adjust the speech threshold. Apply the
settings to switch devices. Recording uses the mic's quiet history rather than discarding
the first syllable for calibration. Choose offline Whisper for local transcription or
Google for online recognition; see the agent/offline-speech section below.

For screen analysis, choose an installed image-capable model in **Setup → Screen
understanding**, or use the current brain model. Ultron checks vision support, then gives
you three seconds to switch to the target window. Stop/Esc in Ultron cancels the request.
The screenshot goes to the configured Ollama server in memory and is not saved to disk or
history. The text response is saved. Screen-analysis responses cannot execute PC action
tags. Text-only models produce an error rather than pretending to see.

Create/edit routines in the Personal panel. Each line is one step:

```text
app:vs code
open:https://github.com
search:Python documentation
timer:25 minutes
```

Apps must be in the supported-app list. Routines accept 1–12 steps, run when requested,
and stop on failure or cancellation. Saving the same name replaces its steps. Arbitrary
shell commands and file modifications are not routine steps.

Backend regression checks (no hardware access or desktop actions):
`C:\Python313\python.exe -m unittest -v test_ultron_features`.

## Agent tools, document retrieval, and offline speech

Ultron now implements the useful OpenJarvis-style backend patterns directly, without
requiring the OpenJarvis service, Rust extension, or a replacement interface.

- **Agent loop:** questions beyond the instant commands use bounded Ollama tool calls.
  Requests that plainly need a lookup — a URL, "my documents", news, or words such as
  latest/current/today/research — fetch that evidence before the model answers, because
  small local models often skip tools mid-conversation. A failed lookup is reported as
  unverified. Only recent, size-limited chat history is sent to the model.
  Read tools search the live web, read public pages, and search indexed documents.
  Explicit app/browser/routine requests can expose those action tools. Results return
  to the model before it answers. Repeated identical calls are blocked; defaults are
  four model turns and eight tool calls. The HUD shows the latest tool status; Activity
  records starts, results and failures. Models without tool support use chat-only mode.
  For models that serialize calls into text, only a complete validated JSON tool envelope
  is accepted; partial JSON and action tags are not interpreted as tool calls.
- **Web answers:** ask “Research Python 3's documentation and cite sources” or “Read
  https://docs.python.org/3/ and summarize it.” Sources consulted are appended to the
  answer and web URLs can be opened. Search uses You.com's keyless endpoint with a DDGS
  fallback; both require internet and may be rate-limited. Search snippets are labeled.
  Page reading is text-only, limited to public standard-port HTTP(S), five redirect hops,
  and 2 MB per page. It cannot log in or render JavaScript-only pages.
- **Documents:** Personal → Documents accepts a file or folder path. It indexes text,
  Markdown, PDF, CSV and selected source-file extensions into local SQLite FTS5. Choose
  at most 200 files per request, each up to 5 MB. PDF extraction reads at most 100 pages;
  text files are capped at 300,000 characters. Dependency/generated/hidden directories
  and links are skipped. Scanned PDFs need OCR. Re-index edited files and remove deleted
  files from the index. Retrieved passages, with file/page/chunk references, go to the
  configured Ollama server when answering a document question. The original files are
  never edited or removed by indexing/removal.
- **Offline transcription:** Setup → Microphone & speech → Offline Whisper uses the
  cached multilingual `small` model on CPU with int8, leaving GPU memory for Ollama
  (set `speech.whisper_model` to `base` for faster, less accurate recognition).
  Recording filters out hum below 100 Hz, needs about 75 ms of sustained sound to start,
  and ignores a headset's noise-gated silence, so background hiss no longer starts or
  prolongs a recording. Raise `speech.noise_multiplier` (default 4) in a noisy room. It
  also makes the existing transcribe-then-check wake-word path local; this is not a
  dedicated low-power wake-word detector. Whisper mode never silently falls back to
  Google. Neural Edge speech output still needs internet; SAPI remains the offline voice.
- **Recurring routines:** Personal → Routines lets you schedule a saved routine by
  interval (minimum one minute), local daily time, or five-field cron. Pause, resume,
  delete and last-run results are shown there. Ultron must be open. Overdue schedules
  coalesce into one run and advance before execution, preventing automatic replay of a
  claimed run after a crash. A last status of `started` means completion was not recorded.
  A failed routine stops at its failed step. Stop cancels the currently running scheduled
  routine; pausing a schedule disables its future runs.

Additional commands:

```text
index D:/Notes
list documents
schedule routine coding mode every 1 hour
schedule routine coding mode daily at 09:00
schedule routine coding mode cron 0 9 * * 1-5
list schedules
pause schedule 1
resume schedule 1
delete schedule 1
```

The existing `search <query>` command still opens a browser immediately, except when it
mentions your documents/files or has a follow-up step ("… and tell me", "find me …"). Ask a research
question to use the read-and-answer tool loop. No document folder or recurring routine
is enabled automatically.

New settings: `brain.agent_enabled`, `brain.max_tool_turns`, `brain.max_tool_calls`,
`speech.engine` (`google` or `whisper`), `speech.whisper_model`, `speech.whisper_device`.
On this development machine the base Whisper model has been downloaded and tested.
For a fresh installation, download it once before selecting offline mode:

```powershell
C:\Python313\python.exe -c "from jarvis_voice import load_whisper; load_whisper(local_only=False)"
```

Full offline backend checks:
`C:\Python313\python.exe -m unittest -v test_ultron_features test_ultron_agent`.

## Launch installed apps by voice

The GUI opens on **Apps**. Ultron discovers Windows Start-menu apps, Store apps, Start-menu
shortcuts, registered executable paths, and built-in launchers. Codex is also resolved
through its package's primary UI application ID, rather than its CLI/helper executable.
Use **Refresh** after installing an app. This machine currently exposes about 298 entries.

```text
Ultron, open Brave
Ultron, open Google
Ultron, launch Codex
Ultron, can you open Claude for me?
Ultron, open Camera
Ultron, open Brave and Calculator
Ultron, Brave kholo
Ultron, Claude khol do
list apps
refresh apps
```

Google/Chrome aliases launch Google Chrome. Claude launches the installed desktop app.
Say `open Google website` / `open Claude website` or specify a domain to open the site.
Straightforward launch commands work without waiting for Ollama. Apps with ambiguous
names require the full name; spelling suggestions are not automatically executed.

In **Apps → Manage → Voice aliases**, assign an easy spoken name such as `work browser`
to an installed app. In **Add an unlisted app**, register a portable program's existing
absolute `.exe`, `.lnk`, or `.appref-ms` path. No command arguments or arbitrary shell
commands are accepted. Removing a custom launcher does not uninstall the program.
Aliases/custom entries persist under `apps` in `jarvis_config.json`.

Routines accept detected app names and voice aliases in `app:` steps. The model's
`find_apps` and `open_app` tools use the same catalog. Windows Camera launch releases
Ultron's gesture webcam first; re-enable gestures after closing Camera if needed.

The offline recognizer now receives app-name vocabulary hints. Recognition still depends
on microphone/audio quality. A successful launch request means Windows accepted the
request; it does not prove an app finished loading or passed its sign-in screen.

Launcher regression checks:
`C:\Python313\python.exe -m unittest -v test_ultron_apps`.

## Task engine, access levels and document writing

Every request runs as a task with named steps. A step is marked *attempted* when the action was sent, *done* when it finished and *verified* only when Ultron read the result back; replies use the same words. The current task and a **STOP TASK** button appear in the conversation panel.

- **Computer access** has four levels: Chat only, Read only, Computer control and Advanced automation. Permission is checked immediately before each action, so lowering the level stops a running task at its next step.
- **Offline / Auto / Online** in the top bar decides where thinking happens. Auto stays on the local model unless *allow cloud in Auto* is ticked in Setup. Offline and **Privacy mode** block cloud models, web lookups, online speech recognition and online voices; Privacy mode also turns off the camera and wake word.
- **Documents:** "open Notepad and write a paragraph about …", "create an Excel sheet with …", "create a 3-slide presentation about …", then "make it shorter", "translate it to Hindi", "save it as notes". Sheets and presentations can be edited afterwards too: "add a row for internet with 500", "add another slide about storage batteries", "delete the second slide". Hinglish requests work ("isko thoda short kar do"). Ultron only writes into documents it created, refuses to overwrite one you changed in the meantime, and saving never replaces a file without asking.
- **Email:** "send an email to rahul dot sharma at gmail dot com saying I will be late tomorrow" opens a filled-in draft in Gmail in your browser, using the account you are already signed in to. Ultron reads back the address, subject and message and sends only after you say "send it". No password or mail API is involved.
- **Floating bar:** when another program is in front, a small always-on-top Ultron bar appears for follow-ups: type or press Mic, see the latest reply, Stop. It does not take keyboard focus when it appears. Turn it off with `"ui": {"floating_bar": false}`.
- **[Ultron Computer Control](FREEFALL_INTEGRATION.md)** uses Advanced automation for on-screen tasks. Choose **Allow control this session** after checking the displayed screen provider, or approve individual sessions in the console. Cloud planners receive screenshots. Sensitive actions still prompt. Stop revokes session access. Try “Open Notepad and type Hello from Ultron” for local keyboard input into a blank tab.
- **Voice:** near-misses of the wake name are accepted, Ultron does not wake on its own voice, and the microphone reconnects after a dropout. **Setup → Show performance** shows how long the last spoken request took.
- **Memory:** besides saved facts, the local model is given matching turns from older conversations and a digest of the earlier part of a long one.
- **History tab:** past conversations can be searched, reopened, renamed and deleted. A temporary conversation is not written to disk.
- **System commands:** media keys, volume, window switching, known folders, file search and system status.
- **Benchmarks:** `python ultron_bench.py` measures model load time, time to first token and speed. `python ultron_voice_bench.py` measures speech recognition on synthetic speech, with no microphone and no sound (`--device cuda` for the GPU).

The full command list is in `commands.txt`. Development status is in `PROGRESS.md`, `IMPLEMENTATION_PLAN.md` and `TEST_REPORT.md`; `context.md` is the short orientation for a new session.
