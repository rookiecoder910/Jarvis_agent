# Ultron upgrade: implementation plan

Status key: **Done** (built and tested), **Partial** (built, with gaps listed), **Not started**.
Evidence for every "Done" is in [TEST_REPORT.md](TEST_REPORT.md). Current state and next steps are in [PROGRESS.md](PROGRESS.md).

| Phase | Scope | Status | Where it lives |
|---|---|---|---|
| 1 | Audit and baseline | Done | [ULTRON_AUDIT.md](ULTRON_AUDIT.md) |
| 2 | Task engine, permissions, effects ledger | Done | `ultron_task.py`, `ultron_policy.py`, `ultron_tools.py` |
| 3 | Document automation (Notepad, Word, Excel, PowerPoint) | Done; run live in Notepad, Word, Excel and PowerPoint | `ultron_editors.py`, `ultron_workflows.py`, `ultron_dictation.py` |
| 4 | Memory and conversations | Done | `ultron_tasks.py`, `jarvis_brain.py` |
| 5 | Web search reliability | Done | `ultron_retrieval.py` |
| 6 | Ollama performance and lifecycle | Done | `ultron_ollama.py`, `ultron_bench.py` |
| 7 | Voice | Partial: logic built and tested on scripted input; GPU recognition working; nothing tried with a real microphone | `ultron_wake.py`, `jarvis_mic.py`, `jarvis_voice.py`, `ultron.py`, `ultron_voice_bench.py` |
| 8 | Modes, access levels, privacy | Done | `ultron_policy.py`, `ultron.py` |
| 9 | Interface | Done | `ultron_ui_src/`, built into `ultron_ui/` |
| 10 | Extra desktop features | Partial: start with Windows not built; email through Gmail built, not yet tried against real Gmail | `ultron_system.py`, `ultron_mail.py`, `ultron.py` |
| 11 | Refactoring, docs, handoff | Partial: Ollama client split out; brain and controller still large | `ultron_ollama.py`, this file, `PROGRESS.md`, `TEST_REPORT.md`, `README.md`, `context.md` |

## Design decisions

- **One path for every request.** `Brain._handle_request` builds a `TaskRun`, classifies the intent with plain rules, tries the deterministic workflows, then the built-in commands, then the model. Each path records steps on the same task.
- **Honest step states.** A step is `attempted` when the action was sent but not confirmed, `done` when it finished, and `verified` only when Ultron read the result back. Replies use the same words.
- **Permission is checked at the point of action.** `ultron_policy.require(capability)` is called inside the action functions and again by `TaskRun.step`, so revoking access mid-task stops the next step.
- **Side effects happen once per request.** The effects ledger (`run.once`, `Tools(effects=…)`) stops a retry or a cloud-to-local fallback from opening an app or writing text twice.
- **Documents are edited without keystrokes or the clipboard.** Notepad is driven by window messages addressed to the tab Ultron created; Office is driven through COM on its own thread. Ultron only writes into documents it created in this session.
- **An edit replaces the whole content, guarded by what was read.** For a table or a deck the model returns the complete revised content, which is parsed and checked before anything is written. If the file no longer holds what Ultron read, nothing is written.
- **Email is a draft first, always.** Ultron fills in Gmail's own compose page through its address and never types into the browser. Sending is one keystroke (Gmail's Ctrl+Enter) given only after the user confirms, only when the compose page is the window in front, and only once. "and send it" inside the original request does not count as confirmation, because a mis-heard address would go to a stranger. The result is reported as sent only if Gmail leaves the compose page; Ultron cannot read Gmail's own confirmation.
- **Structural edits do not trust the model with the rest of the file.** Adding one slide or row asks the model for that item only and appends it; deleting a slide uses no model. If the model returns no new item, nothing is written and Ultron says so.
- **Saving never overwrites silently.** `save it as <name>` writes a verified copy into Documents and asks before replacing an existing file.
- **Cloud is never switched on by a side route.** Auto mode stays local unless "allow cloud in Auto" is ticked; Offline and Privacy mode block cloud, web, online speech and online voice.
- **Older conversations stay on this PC.** Recall from the archive and the digest of a long conversation go to the local model only. A cloud brain receives the recent turns.
- **A mis-heard wake name counts only where it is unambiguous.** The exact word wakes Ultron anywhere in a sentence. A variant wakes it only as the first word. `speech.wake_variants: false` restores the earlier exact-only behaviour.
- **Ultron never answers its own voice.** Three independent checks: a pause after speaking, discarding recordings that overlapped speech, and comparing recognised text with what was just said.
- **Existing behaviour is the default.** With no `access_level` in the config, an existing "computer access on" setting maps to Advanced, and "off" maps to Chat only. The one deliberate change of default is the wake-name variants, which the upgrade brief asked for.

## Remaining work, in order

1. **Email against real Gmail**, with you watching: open a draft to your own address, check the fields, say "send it".
1. **Voice with a real microphone:** wake-name variants in your voice, the echo guard with loudspeakers, unplugging the headset, and the logged latency figures. This is the only approved live check not yet done.
2. **The same document scenarios through the app window**, typed and spoken. The live checks so far drove the brain directly.
3. **Deterministic row deletion in sheets**, to match slides.
4. **Refactoring:** split the built-in commands out of `jarvis_brain.py` and the voice and settings handlers out of `ultron.py`.
5. **Backlog, not to be enabled without permission:** start with Windows, CUDA build of Ollama, a dedicated wake-word model (would need a download).
