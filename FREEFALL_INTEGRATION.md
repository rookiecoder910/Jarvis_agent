# Ultron Computer Control

Choose **Computer access → Advanced automation**. In chat or by voice try:

- “Open the photo editor and resize the selected layer.”
- “In Figma, select the top layer.”
- “Click the blue button on this page.”
- “Use my computer to …” followed by one full task, for any app.

The last form explicitly chooses visual control. Otherwise Ultron keeps its native shortcuts for tasks such as opening a single app, GitHub search and editing a document it created. Direct UI requests and recognized compound app instructions go to one screen session with the original goal. Ambiguous phrasing can still fall outside the router. A generated answer, search result or saved conversation cannot authorize an extra screen session.

Choose **Allow control this session** to authorize the displayed screen provider, mouse and keyboard for this app session. This includes subsequent voice requests. The grant exists only in memory. Stop, Revoke, closing Ultron or changing privacy, mode or access ends it. Without that grant, review the task and planner and type **live** for each screen session. Sensitive or uncertain actions still ask separately. At a Run it? [y/N] prompt review the action and use y then Enter only if you agree.

With a grant, “Open Notepad and type Hello from Ultron” moves the marked pointer and uses real Windows keyboard events locally. Only short printable literal text in a verified blank Notepad tab qualifies. It checks focus, text, caret and pointer position between characters. It cannot press Enter, save, send or overwrite an existing document. Older native document commands still work without the grant.

**Stop** requests cancellation. **Esc twice** interrupts the screen executor. A new chat turn cancels the previous request. An open terminal prompt can remain after Stop. Close it before retrying. A late initial approval cannot authorize a revoked session. Check for partial work before starting again.

## What the three implementations tell us

| Component | Evidence | Role |
| --- | --- | --- |
| Ultron | `jarvis_brain.py`, `ultron_workflows.py`, `ultron_task.py` and `ultron_policy.py` | Owns voice/chat, context, access policy, deterministic workflows, task progress and history. The previous launch-only path could not distinguish an accepted task from a failed one. |
| Freefall | `src/freefall/cli.py`, `brain/loop.py`, `capture/`, `act/`, `safety/` | Runs the general screen loop. It captures changed frames, plans actions, checks risk, executes, observes feedback, checks completion and handles interruption. Reuse this loop instead of introducing a script for each app. |
| Skydive | Local `D:\ReverseAnalysis\Skydive.exe` and Ghidra project `FreefallSkydive.gpr`. Binary strings include CursorOverlayWindows, UserInputInterruption, approvals and screen recording diagnostics. | Reference for visible feedback and interruption. Static evidence does not establish the private planner, implementation equivalence or shared source. No separate Skyfall source tree was found. |

## How sessions work

`ultron_control.py` manages the task through the Windows executor in `ultron_freefall.py`. The command uses no shell. The separate process retains the interactive terminal and existing safety gate. A random Windows mapping carries a heartbeat, stop bit, session consent and status. It cannot approve individual risky actions. Loss of the heartbeat for five seconds revokes control. The child checks again after consent, before capture and before running the planner. During execution a lost lease triggers the existing kill switch and schedules held-input release. Actions already dispatched cannot be undone.

Ultron waits for the child's final state. A zero exit code alone is insufficient. Completion is attributed to the engine, not independently verified by Ultron. Missing status, step limits, stalls, and unverified results do not count as success. The console holds detailed diagnostics. No screenshots or model-generated instructions are read back through this channel.

The default planner is local Qwen on loopback unless Online mode selects a configured cloud provider. `freefall.planner=local` keeps planning local. The explicit `brain` option also permits the selected cloud planner in Auto when policy allows. Cloud planning sends screenshots to the provider. Keep sensitive content off screen and secrets out of tasks, which can appear in command lines, histories and executor logs.

Windows launcher: `D:\freefall\.venv\Scripts\freefall.exe`, overridable via `ULTRON_FREEFALL_EXE`. The patched executor below is required for managed sessions. An older CLI should reject the new flag. Standalone sessions remain separate. The legacy `freefall live <task>` chat alias selects Ultron Computer Control. The diagnostic `freefall dry run <task>` uses the executor's own backend and may capture or transmit screen data even though it injects no input.

## Ultron pointer feedback on Windows
After restarting Ultron, use the usual `freefall live <task>` command. Ultron
passes a fresh, random, session-local shared-memory name to that live child.
The Windows backend publishes only coordinates and timing
after successful input dispatch. Ultron reads the newest position and flashes
on button-down. No commands, keystrokes, task text or screen contents go
through this channel. It has no role in authorization or interruption.

There is no indicator for coordinate-free holds/releases, keyboard input, manual
input, dry runs, standalone launches or unmodified Freefall installations.
Fast events may merge into one pulse.

### Verified Windows typing

For Ultron-launched live sessions, the Freefall Windows CLI requires an
approved `type` command and a verifiable native Edit or RichEdit control.
For example, with exactly one visible blank Notepad editor, say
`Use my computer to move the mouse to the blank Notepad editor and type "Hello from Ultron" once`.
The words `blank Notepad` or `empty Notepad` request that specific targeting
mode. Otherwise the editor must already have focus when the prompt is prepared.

Keep the mouse still and use the keyboard to confirm. After confirmation
the guard checks the same window, editor, process, text and caret. It types
one character at a time with 120 ms between verified characters. It stops on
a mismatch, focus loss or interruption. A partial write may remain. A repeated
attempt at the same text in the same editor in one session is refused, even
when the first attempt was partial. The session can therefore report a denial
after the first successful write. Check the document before retrying.

This path supports printable, single-line text in readable, writable native
editors with no selection and up to 32,767 UTF-16 units. It refuses passwords,
unverifiable controls such as browser content, and ambiguous blank targets.
It does not paste text, change the system cursor or alter standalone Freefall.


## Reproduce the Windows executor

The required [Windows patch](integrations/freefall/ultron-windows.patch) targets
Freefall commit `67d375713405aab12cea4bc5eadab121d822af71`. Its
[MIT license](integrations/freefall/LICENSE) is included. From that Freefall
checkout, run `git apply --check <path-to-ultron-windows.patch>` before
`git apply <path-to-ultron-windows.patch>`. Skip this step if your checkout
already contains all seven patched files. The Windows typing guard uses pywin32 in
Freefall's Python environment.

Plain document dictation in Ultron uses native app APIs directly. The live
confirmation and typing guard above apply to Freefall desktop sessions.
