<div align="center">
  <img src="assets/ultron-orb.png" width="100" alt="Ultron's amber orb">
  <h1>U.L.T.R.O.N. &amp; Luna</h1>
  <p><strong>Two voices. One conversation. One Windows desktop.</strong></p>
  <p>Ask Ultron to work on a task, check in with Luna, and switch who answers without starting over.</p>
  <p><a href="#quick-start">Install</a> · <a href="#meet-luna">Meet Luna</a> · <a href="#architecture">Architecture</a> · <a href="docs/USER_GUIDE.md">User guide</a> · <a href="#development">Development</a></p>
  <img src="ultron_ui_src/docs/screenshot.png" width="940" alt="The original Three.js orb interface by Sagar Tamang, used as the visual foundation for Ultron">
  <br><sub>Original orb interface by <a href="https://github.com/SAGAR-TAMANG/ultron-by-sagar-builds">Sagar Tamang</a>. Ultron adds assistant panels, a floating command bar and Luna.</sub>
</div>

## What you can do

| Start with | What happens |
| --- | --- |
| **“Open Notepad”** | Ultron looks up the installed app and launches it. Basic app commands work without a language model. |
| **“Index D:\Notes”** | Ultron builds a searchable index of supported documents. Ask questions about them afterward. |
| **“Hey Luna, what's Ultron working on?”** | Luna checks the shared task status without submitting a new job. |
| **“Hey Luna, take over”** | Luna becomes the voice for the current reply. Say **“Ultron, take over”** to switch back. |
| **“Banter now”** | Hear a short exchange between the two voices. Try it while speech is idle. |

Use the floating bar for quick commands, the main window for longer conversations, or Luna's panel while another app is in front. The [user guide](docs/USER_GUIDE.md) covers gestures, reminders, news, screen analysis, workflows and OpenHarness coding sessions.

## Quick start

You'll need Windows, Git and Python 3.13 with Tk. For local AI replies, install [Ollama](https://ollama.com/download/windows). The bundled web interface is ready to run. Blender is only needed to rebuild Luna's artwork.

**1. Install from PowerShell**

```powershell
git clone --branch master https://github.com/rookiecoder910/Jarvis_agent.git
cd Jarvis_agent
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Choose a model**

For local chat, download a model that fits your machine. For example, run the following command with Ollama installed.

```powershell
ollama pull gemma3:4b
```

Alternatively, configure a supported cloud provider in **Setup → Brain connection** after launch. You can skip the model download to try basic desktop commands first.

**3. Launch with Luna**

```powershell
.\.venv\Scripts\python.exe ultron.py --meet-luna
```

Omit `--meet-luna` for a normal launch. Right-click Luna and choose **Ask Luna…** to reopen her panel. For hands-free commands, enable wake listening and allow microphone access in Windows. You can also type or use the microphone button to speak.

<details>
<summary>Run without the desktop companion</summary>

```powershell
$env:ULTRON_PET = "0"
.\.venv\Scripts\python.exe ultron.py
Remove-Item Env:ULTRON_PET
```

The environment setting applies to this PowerShell session. Removing it restores Luna for the next launch.

</details>

## Meet Luna

Luna sits on app windows, follows your cursor with her eyes and head, and reacts to head pats. Drag her down to see her tumble. Right-click her for window actions, app launching and web search.

<div align="center">
  <img src="assets/pet3d/preview.gif" width="175" alt="Luna's animated desktop poses">
  <img src="assets/pet3d/gaze-preview.gif" width="255" alt="Luna turns her head and follows the cursor through her glasses">
  <img src="assets/pet3d/pat-preview.gif" width="230" alt="Luna smiles, blushes and wiggles her ears when patted">
</div>

### Nine reactions

<div align="center">
  <img src="assets/pet3d/activities-preview.gif" width="540" alt="Luna listening, thinking, coding, searching, processing, celebrating, looking confused, reacting to low battery and enjoying music">
</div>

The coordinator supplies task reactions. Battery and music reactions come from device and media state. Luna uses pre-rendered Blender frames, so the desktop overlay can run without Blender open.

### A little banter

> **Luna** — Can I supervise?<br>
> **Ultron** — You already have the best seat.

After 12 seconds of work, an active request can trigger one short scripted exchange. Automatic exchanges have a five-minute cooldown. Normal replies take priority and can cut the exchange short. Wake listening pauses during playback to avoid hearing the assistants' own voices.

| Say or type | Effect |
| --- | --- |
| `banter off` | Stop the exchange and disable automatic banter. |
| `banter on` | Re-enable automatic exchanges. |
| `banter now` | Request a preview, even when automatic banter is off. Voice output must be enabled. |

[Watch Luna speak](assets/pet3d/luna-speaking.mp4) · [Listen to her voice](assets/pet3d/luna-voice.mp3) · [Explore the Blender assets](assets/pet3d/)

## Architecture

Ultron runs the conversation and task engine. Luna runs in a separate desktop process connected by a pair of pipes. Both entry points reach the same coordinator, so a handoff can change the presenter while the existing worker continues.

```mermaid
flowchart TB
    UI["Orb · floating bar · microphone"] --> Core["UltronCore"]
    Pet["Luna · Tk overlay and chat"] -->|Requests via stdin/stdout| Core
    Core --> Coord{"Shared coordinator"}
    Coord -->|Status or handoff| Active["Current turn and presenter"]
    Coord -->|New request| Brain["Brain and task runner"]
    Brain --> Models["Ollama · optional cloud providers"]
    Brain --> Policy["Access checks"]
    Policy --> Tools["Apps · files · web · screen"]
    Brain -->|Progress| Active
    Active -->|Reaction and status| Pet
    Brain -->|Reply| Voice["Speaker · Ultron or Luna"]
    Active -.->|Select voice| Voice
    Voice -->|Luna audio levels| Pet
    classDef amber fill:#392411,stroke:#ffad42,color:#fff1d7
    classDef rose fill:#352039,stroke:#f7a9d5,color:#ffeafa
    classDef slate fill:#162333,stroke:#7196bd,color:#e8f3ff
    class Core,Coord,Active amber
    class Pet,Voice rose
    class UI,Brain,Policy,Tools,Models slate
```

| Layer | Where to look |
| --- | --- |
| Desktop shell and input | [Core](ultron.py) · [Floating bar](ultron_bar.py) · [Wake phrases](ultron_wake.py) · [UI source](ultron_ui_src/) |
| Shared task and handoffs | [Coordinator](ultron_coordinator.py) · [Task lifecycle](ultron_task.py) · [Luna bridge](ultron_luna.py) |
| Reasoning and actions | [Brain](jarvis_brain.py) · [Agent](ultron_agent.py) · [Policy](ultron_policy.py) |
| Voice and animation | [Speech engine](jarvis_voice.py) · [Overlay](ultron_pet.py) · [Gaze](ultron_gaze.py) · [Reactions](ultron_reactions.py) |

## Privacy and desktop access

- **Local inference and speech are separate settings.** The default speech configuration uses Google recognition and Edge neural voices. For local speech, prepare a Whisper model and select Windows SAPI output. See the [offline speech guide](docs/USER_GUIDE.md#agent-tools-document-retrieval-and-offline-speech).
- **Cloud features can send context off the device.** Depending on the request, that may include conversation history, document excerpts or screenshots. Keep provider keys out of the repository.
- **Choose the access level for the job.** Start with Chat or Read only. Review [Computer Control](FREEFALL_INTEGRATION.md) before enabling automation. Stop revokes session control.

## Development

Run the Windows test suite from the repository root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -p "test_ultron*.py"
```

For a focused check, run `test_ultron_coordinator`, `test_ultron_luna`, `test_ultron_pet` and `test_ultron_banter` with `python -m unittest`. A live mic check also needs a working input device and wake listening enabled.

**Troubleshooting** · [Common startup and audio problems](docs/USER_GUIDE.md#troubleshooting) · [Full setup and command reference](docs/USER_GUIDE.md) · [Default settings](jarvis_config.py)

## Credits

The orb interface derives from [ultron-by-sagar-builds](https://github.com/SAGAR-TAMANG/ultron-by-sagar-builds) by Sagar Tamang ([MIT license](ultron_ui/LICENSE-ULTRON-ORB.txt)). The optional [OpenHarness](https://github.com/autonomous-ai/openharness) integration has its own [license notice](docs/LICENSE-OPENHARNESS.txt).
