# Ultron upgrade: progress and handoff

Updated 22 December 2026 (second session, after the live checks). Nothing has been committed or pushed. No models were downloaded. With permission, three NVIDIA pip packages were installed for GPU speech recognition: `nvidia-cublas-cu12`, `nvidia-cudnn-cu12` and its dependency `nvidia-cuda-nvrtc-cu12`.

## Where things stand

- **354 tests pass** (97 before the upgrade, 253 at the end of the first session). Details in [TEST_REPORT.md](TEST_REPORT.md).
- The plan and phase status are in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md); the starting audit is in [ULTRON_AUDIT.md](ULTRON_AUDIT.md).
- The rebuilt interface is installed in `ultron_ui/`.
- The approved live checks were run on the real desktop: Notepad, Word, Excel, PowerPoint, Brave and the pointer halo. All passed after one fix (below). Voice with a real microphone is the only live check left.
- Speech recognition now runs on the GPU: about 0.3 s per command, down from 3.0 s. `speech.whisper_device` in `jarvis_config.json` was changed from `cpu` to `cuda`; set it back to `cpu` to undo.

## What the second session added

| Area | What changed | Where |
|---|---|---|
| Excel and PowerPoint follow-ups | "add a row for March", "rename the Cost column to Price", "add another slide about storage", "delete the second slide", "change the title to …", "translate it to Hindi" now edit the same file. The file is read back first and left alone if someone changed it by hand. | `ultron_editors.py`, `ultron_workflows.py` |
| Edits keep the document's language | A Hinglish or Hindi document stays in that language when shortened, extended or reworded. Found with the real model: "isko thoda short kar do" had turned Hinglish into English. | `ultron_workflows.py` (`language_note`) |
| More Hinglish follow-ups | "isko save kar do", "aur likho", "isko professional bana do", "iska title Robotics kar do". | `ultron_workflows.py` |
| Older conversations | A request that shares two or more words with an exchange in an archived conversation brings that exchange into the model's context. Local model only. | `jarvis_brain.py` (`model_history`), `ultron_tasks.py` (`recall`) |
| Conversation summaries | Archived conversations store each question with the first sentence of its answer. A long conversation sends a short list of what fell out of the recent window. No model call is used. | `ultron_tasks.py` (`digest`) |
| Wake name | "Altron", "Ultran", "Al Tron", "Jarvis" and Hindi spellings wake Ultron when they are the first word. In mid-sentence they still only count for document commands. | `ultron_wake.py`, `ultron.py` |
| Self-trigger protection | The wake listener waits 0.4 s after Ultron stops speaking, discards any recording that overlapped its speech, and discards text that matches what it just said. | `jarvis_voice.py`, `ultron_wake.py`, `ultron.py` |
| Microphone reconnection | If the microphone drops out after working, the hub keeps retrying (1 s, 2 s, 4 s, 8 s), finds the same device under a new index, and falls back to the Windows default after three failures. The chip shows "reconnecting". | `jarvis_mic.py`, `ultron.py` |
| Voice latency | Every spoken request logs recognition time, time to first text and time to first sound, measured from the end of speech. Setup → Show performance shows the last reply. | `ultron.py`, `jarvis_voice.py`, interface |
| Speech benchmark | `python ultron_voice_bench.py` measures recognition time on synthetic speech with no microphone and no sound. | `ultron_voice_bench.py` |
| GPU speech recognition | `speech.whisper_device: "cuda"` runs Whisper on the RTX 4050 using the pip-installed NVIDIA libraries, and falls back to the CPU if they cannot be loaded. | `jarvis_voice.py` |
| Slides and rows are added and removed exactly | Found on the real desktop: asked for another slide, the model added bullets to the old slides; asked to delete a slide, it also reworded another. Adding one slide or row now appends only the new item, and deleting a slide uses no model at all. | `ultron_workflows.py` (`_structural`) |
| Email through Gmail | A spoken or typed request opens Gmail's compose page in the browser with the recipient, subject and message filled in. Ultron reads the draft back and presses Send (Ctrl+Enter) only after "send it", and only if the compose page is the window in front. Spoken addresses ("rahul dot sharma at gmail dot com"), Hinglish, a missing address and a missing message are handled. **The draft step was run against real Gmail in Brave and worked; the Send step has not been run for real.** | `ultron_mail.py`, `ultron_workflows.py`, `test_ultron_mail.py` |
| Email with any brain | The built-in email command runs before any model is consulted, so it behaves the same with the local model, Gemini or OpenAI. For wording it does not recognise, every brain is offered a `draft_email` tool (to, subject, body) that opens the same draft and never sends; "send it" is still the user's. Run live with Gemini and with `qwen3.5:4b`. | `ultron_tools.py`, `ultron_agent.py`, `ultron_workflows.py` (`draft_for_tool`) |
| Mis-heard email requests | Seen in two real sessions: Whisper wrote "compose on mail" and "search even.com", the email command did not match, and the browser command typed the whole instruction into a Google search in Brave. Any sentence that asks to compose, write, draft or send a mail is now an email request, and the browser command refuses to search an instruction that goes on to compose or write something. | `ultron_mail.py` (`_LOOSE`), `jarvis_brain.py` |
| Speech model loaded at start-up | The first spoken command after starting took 3.2 to 3.4 s to recognise because the model loaded then; later ones took 0.5 s. It now loads in the background at start-up. Not yet timed in the running app. | `ultron.py` (`_warm_speech`) |
| Floating command bar | A small always-on-top bar appears whenever another program is in front of Ultron: text box, Mic, Stop, open-Ultron and hide buttons, and the latest reply. It shows without taking keyboard focus and hides when Ultron's own window is in front. `ui.floating_bar: false` turns it off. Run live on its own; not yet seen alongside the full app. | `ultron_bar.py`, `ultron_ui_src/public/bar.html`, `ultron.py` |
| Screen agent reachable for general requests | Freefall, the installed screen agent, was only reached by "click/type/scroll …" wording and always planned with local Qwen. Now: "on my screen, …" and "… on this page" reach it; every brain is offered a `desktop_task` tool at the Advanced level; and the planning model follows `freefall.planner` (auto: the cloud brain in Online mode, otherwise local). Freefall's own "type live" confirmation and Esc-Esc stop are unchanged. | `ultron_freefall.py` (`choose_planner`), `ultron_tools.py`, `ultron_agent.py` |
| Latency log fix | A reply stopped before it spoke left its timer armed, so the next thing Ultron said was logged as "first sound 80.5 s". Seen in the first real voice session. | `ultron.py` |
| Requested row count | "five rows" now gives five rows even when the model returns twelve. | `ultron_workflows.py` |
| Ollama liveness | `is_up()` no longer reports a dead server as up for up to 5 seconds. | `ultron_ollama.py` |
| Missed reminders | A reminder that fell due while Ultron was closed is announced as missed, with its original time. | `ultron.py` |
| Refactoring | The Ollama client moved out of `jarvis_brain.py` (1,741 → 1,128 lines) into `ultron_ollama.py`. Old imports still work. | `ultron_ollama.py` |
| Notes | `context.md` is now a short current file; the old notes are kept unchanged in `docs/context_history.md`. | `context.md` |

## Settings added in the second session (all optional)

| Key | Default | Meaning |
|---|---|---|
| `speech.wake_variants` | true | Mis-heard names wake Ultron when said first. False restores exact-word matching. |
| `speech.echo_guard_seconds` | 0.4 | Pause after Ultron speaks before the wake listener listens again. |
| `speech.reconnect` | true | Reopen the microphone automatically after a dropout. |
| `speech.beam_size` | 5 | Whisper beam width. Lowering it did not make recognition faster here. |
| `speech.whisper_device` | cpu | `cuda` uses the GPU. Set to `cuda` on this PC. |
| `ui.floating_bar` | true | Show the small command bar over other programs. |
| `freefall.planner` | auto | Model that looks at the screen for Freefall: `auto` (cloud brain only in Online mode), `local`, or `brain`. A cloud planner is sent pictures of the screen. |
| `brain.recall_archive` | true | Bring matching exchanges from older conversations to the local model. |

Settings from the first session (`brain.access_level`, `mode`, `privacy.enabled`, `routing.auto_cloud`, `automation.style`, `brain.unload_on_exit`, `brain.stop_ollama_on_exit`) are unchanged.

## What was measured

- **Speech recognition takes about 3.0 s per command** with the configured Whisper `small` model on the CPU, whatever the length of the command. Beam size 5 and 1 took the same time. Detecting the language (needed for Hindi) is about 0.6 s of it. More CPU threads made it slower.
- Whisper `base` took 1.0 to 1.5 s but heard "write" as "right", which breaks dictation commands. It was not made the default.
- **On the GPU the same model takes about 0.3 s per command** (median 0.31 s at beam 5, 0.24 s at beam 1), with the same words recognised. Whisper adds about 380 MB of GPU memory; with the Ollama model loaded the total was 5.06 of 6.14 GB and the model stayed fully on the GPU. Raw data: `runs/voice_bench_gpu.json`.

## Known gaps

- **First real voice session (22 December, 04:01 to 04:14, in `logs/ultron.log`):** recognition took 0.4 to 0.7 s on the GPU and the first spoken word came 1.7 to 5.5 s after the user stopped talking. The wake name was detected 5 times and missed 4 times, and several recordings were not understood at all. The misses were not examined. The echo guard and microphone reconnection were not deliberately exercised.
- **Email: the draft was run live, the send was not.** A draft to a placeholder address opened in Brave with the fields filled and the tab titled "Compose Mail", as the code expects. Pressing Send (Ctrl+Enter) and Gmail leaving the page afterwards are still unproven, because a real send needs the user.
- In the second real voice session the configured brain was Gemini (Online mode) with `gemma4:latest` as the local model. Gemini returned HTTP 503 once and the local fallback took 19 s; `gemma4:latest` is 9.6 GB and does not fit the 6 GB GPU. A Gmail interface in another language would not be recognised, and nothing would be sent.
- **The screen agent has not done a live task from Ultron in these sessions.** One dry run with local `qwen3.5:4b` read the screen and answered in 43 s for a single step, which is too slow to be useful. Planning with Gemini has not been run, because it sends pictures of the screen to Google and that first run should be the user's.
- A screen-agent session still opens its own console and needs "live" typed there. Its result is not read back into Ultron, so Ultron can only say it was started.
- Email goes to an address only. Names ("send it to Rahul") are not looked up; Ultron asks for the address.
- The live desktop checks drove the brain directly with typed requests, a temporary settings file and a temporary database. They did not go through the app window.
- GPU memory is close to full when the Ollama model and Whisper are both loaded (about 1 GB free). If another program takes that memory, recognition falls back to the CPU for the rest of the session.
- Deleting a row from a sheet, and any other table edit except adding a row, still asks the model to rewrite the table.
- After the pointer preview the halo window is hidden, not destroyed, until Ultron closes.
- **The interface was rebuilt and every file loads, but I did not open it in a window this session.** The change is one line in the performance panel and a toolbar that may wrap.
- **Hindi from the 4B local model is rough.** Translations contained invented words. The edit is applied and verified; the wording is the model's.
- Older conversations are not sent to a cloud brain, by design.
- `jarvis_brain.py` (1,128 lines) and `ultron.py` (1,400 lines) are still large.
- Ollama runs on Vulkan, not CUDA, in the portable install. Not measured.
- `docs/Ultron_Architecture_Guide.pdf` says pywin32 is missing from `requirements.txt`. It is listed; that line of the PDF is wrong.
- A Notepad tab containing "Hello from Ultron" was open during the first session's testing. It was not created by these sessions and was left alone.

## How to continue

1. Run the suite: `python -X utf8 -m unittest discover -s . -p "test_ultron*.py"`.
2. Rebuild the interface after any change in `ultron_ui_src/`: `npx next build`, replace `ultron_ui/` with `out/`, keep `LICENSE-ULTRON-ORB.txt`.
3. Do the approved live checks listed at the end of [TEST_REPORT.md](TEST_REPORT.md).
4. Then take the remaining work in the order given in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md#remaining-work-in-order).

Rules that still apply: tests use temporary databases; never print or log API keys; do not commit, install or change system settings without being asked.
