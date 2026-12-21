# Freefall bridge (experimental)

Jarvis launches the existing Freefall CLI through an explicit quick command. This is a console bridge, not a port of Freefall or Skydive and not feature parity with either.

## Usage
Enable computer actions in Jarvis settings. Enter `freefall dry run <task>` for dry-run mode, or `freefall live <task>` to request live mode.
A separate console opens. Live mode still requires Freefall's terminal consent and action confirmations. Esc twice is the emergency stop. Follow the console for errors and results.
Windows only. Default launcher: `D:\freefall\.venv\Scripts\freefall.exe`. Set `ULTRON_FREEFALL_EXE` to another launcher path if needed. Freefall and its backend configuration remain separate prerequisites.
Dry-run does not execute proposed actions, but is not an offline or privacy mode: Freefall may capture and send screen data to its configured backend.

## Boundaries
The bridge passes the task as one argument without a shell, keeps Freefall's prompts, and rejects concurrent launches within this Jarvis process. Jarvis's existing one-shot screen analysis remains separate. The GUI was not changed.
This has not been exercised against a real backend or live desktop. Console output is not streamed into Jarvis. Closing Jarvis does not guarantee the child has stopped; use Freefall's stop mechanism and verify the console exits.

## Analysis and validation
Freefall's substantive logic is Python source; its executable is a launcher. Source review found change-gated capture, a safety gate, user-input interruption and a kill switch. The bridge delegates those features to Freefall.
Ghidra imported Skydive.exe as a 64-bit PE with Swift symbols. DesktopCapture-related symbols and USER32 imports including SendInput and SetWindowsHookExW are present. One referenced function has call sites using hook IDs 13 and 14. Auto-analysis was still running and decompilation had unresolved details; this is not a complete reconstruction.
Mocked bridge and Jarvis routing tests plus existing screen-analysis regression tests passed. No live computer action was tested.
## Ultron pointer feedback on Windows
After restarting Ultron, use the usual `freefall live <task>` command. Ultron
passes a fresh, random, session-local shared-memory name to that live child.
The integrated Freefall Windows backend publishes only coordinates and timing
after successful input dispatch. Ultron reads the newest position and flashes
on button-down. No commands, keystrokes, task text or screen contents go
through this channel. It has no role in authorization or interruption.

There is no indicator for coordinate-free holds/releases, keyboard input, manual
input, dry runs, standalone launches or unmodified Freefall installations.
Fast events may merge into one pulse. Closing Ultron stops the display, not
the child. Use Freefall's normal emergency stop if needed.

## Desktop tasks from Ultron chat

Say or type `Use my computer to open Notepad and type Hello`. Direct commands
such as `click the Save button` or `open Notepad and type Hello` also request
a Freefall console session. These routes select Ollama Qwen3.5:4b on
127.0.0.1:11434 for the child process. The explicit `freefall live` and
`freefall dry run` commands still use Freefall's configured provider.

Review the task, type `live` in the console to allow control and check its
prompts and results. Press Esc twice to interrupt. Only one session runs at
a time. Ultron does not inject follow-up messages into a running session.
The small cyan arrow marks Freefall's positioned mouse actions. Typing uses
the Windows keyboard backend. Keep passwords and secrets out of tasks, which
can appear in chat history, command-line arguments and Freefall logs.

Ultron stores up to 200 chat exchanges locally. The UI restores the newest
20. Local Ollama chat can also use up to two older keyword-matched exchanges
in addition to recent context. Mention a distinctive project or topic name
to revisit it. Use `clear chat` to remove chat history. Explicit saved facts
are managed separately with `list memories` and `forget memory <number>`.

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


## Reproduce the Windows integration

The optional [Windows patch](integrations/freefall/ultron-windows.patch) targets
Freefall commit `67d375713405aab12cea4bc5eadab121d822af71`. Its
[MIT license](integrations/freefall/LICENSE) is included. From that Freefall
checkout, run `git apply --check <path-to-ultron-windows.patch>` before
`git apply <path-to-ultron-windows.patch>`. Skip this step if your checkout
already contains the integration. The Windows typing guard uses pywin32 in
Freefall's Python environment.

Plain document dictation in Ultron uses native app APIs directly. The live
confirmation and typing guard above apply to Freefall desktop sessions.
