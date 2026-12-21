# Ultron test report

Last full run: 22 December 2026 (second session, after the live checks).

```
python -X utf8 -m unittest discover -s . -p "test_ultron*.py"
Ran 354 tests in 18s — OK
```

The baseline before this upgrade was 97 tests; the first session ended at 253. Every test and every real-model run uses a temporary database; `data/ultron.sqlite3` is not written by them.

Four kinds of evidence are kept apart below: **simulated** (unit tests with fakes), **live read-only**, **live on the desktop**, and **benchmarks**. Anything not listed as live has not been exercised on the real desktop or with a real microphone.

## 1. Simulated tests (354)

No real windows, keystrokes, Office, network, microphone or model.

| File | Tests | Covers |
|---|---|---|
| `test_ultron_engine.py` | 53 | Task states, effects ledger, cancel, access levels, modes, privacy, document create/edit/save, Hinglish, GitHub follow-ups, memory, conversations, first-session regressions |
| `test_ultron_system.py` | 52 | Media keys, volume, windows, folders, file search, system status, permission checks |
| `test_ultron_retrieval.py` | 28 | Provider fallback, time budgets, dedupe, cache, failure reasons, news age |
| `test_ultron_bar.py` | 7 | **New.** When the floating bar shows and hides, which events reach it, its buttons |
| `test_ultron_screen_agent.py` | 8 | **New.** Choice of the screen agent's model by mode and privacy, the key kept out of text and command line, consent flags, the hand-off tool and its access level |
| `test_ultron_mail.py` | 26 | **New.** Spoken addresses, email requests in English and Hinglish, the draft address, confirmation before sending, refusal when the draft is not in front, access levels. The browser and the Send key are mocks |
| `test_ultron_voice.py` | 31 | **New.** Wake-name matching, self-trigger protection, microphone reconnection, spoken Hinglish commands, GPU fallback and library lookup, latency bookkeeping |
| `test_ultron_ollama.py` | 25 | Warm-up options, caches, model ownership, release, cancel during load, dead-server detection |
| `test_ultron_features.py` | 22 | Existing features (unchanged) |
| `test_ultron_agent.py` | 21 | Tool loop, cloud fallback, wake listener |
| `test_ultron_office_memory.py` | 25 | **New.** Excel and PowerPoint follow-up edits, exact adding and deleting of slides and rows, requested row count, language kept on edit, recall of older conversations, summaries |
| `test_ultron_upgrade.py` | 17 | Existing upgrade checks |
| `test_ultron_apps.py` | 16 | App launcher |
| `test_ultron_freefall.py` | 11 | Freefall bridge |
| `test_ultron_harness.py` | 8 | Harness bridge |
| `test_ultron_pointer.py` | 4 | Pointer halo |

Two existing tests were changed on purpose, because the behaviour they pinned was changed:

- `test_wake_listener_accepts_ultron_and_ignores_jarvis` now runs with `speech.wake_variants = false`, where the old behaviour is kept. Two new tests cover the default.
- `test_failure_is_not_cached_and_clears_stale_answer` asserted that a dead Ollama still read as "up" inside the 5-second cache. That was the known gap; the test now covers both a listening and a dead server.

What the microphone tests do and do not show: the audio library is replaced by a scripted stand-in that fails on cue. They show the retry, device search and fallback logic is right. They do not show how a particular headset or Windows audio driver reports a dropout.

## 2. Live read-only checks

| Check | Result |
|---|---|
| Web search, "latest stable Python release" | 5 results from you.com in 1.66 s (first session) |
| News search, "India" | 8 results in 1.30 s (first session) |
| System status, window list, battery, volume read | Worked (first session) |
| GPU speech recognition before the libraries were installed | Failed as expected (`cublas64_12.dll is not found`), fell back to the CPU, recognised the phrase, and stayed on the CPU for the next call |
| GPU speech recognition after the install | Ran on the GPU; see the benchmark in section 5 |
| Rebuilt interface served over local HTTP | `index.html` and all 14 linked files returned 200. Not opened in a window this session |
| Fallback search providers (DuckDuckGo, Brave, Yahoo) | Not exercised live; mocked only |
| Media keys, set volume, window switching, folder opening | Not exercised live |

## 3. Live checks on the desktop

### Second session (approved and run on 22 December 2026)

These runs used the real model, real applications, a temporary settings file and a temporary database. Requests were given to the brain directly as text, not through the app window or by voice.

| Check | Result |
|---|---|
| **Notepad:** write a paragraph about artificial intelligence | 97 words written to a new tab and read back, 10.1 s |
| "make it shorter" | Same tab, 695 → 333 characters, 1.9 s |
| "translate it to Hindi" | Same tab, Devanagari text, 3.3 s. The wording is rough and included two Chinese characters |
| "save it as Ultron Live Test" | File created in Documents (which is the OneDrive Documents folder on this PC), contents matched the tab. The file was then deleted and the tab emptied |
| **Word:** create a document about solar energy, then "make it shorter" | Created and edited in the same document, verified; closed without saving |
| **Excel:** create a budget sheet, "add a row for internet with 500", "rename the first column to Category" | Same workbook each time, verified; closed without saving |
| **PowerPoint:** 3-slide deck, "add another slide about storage batteries", "change the title to Sunshine Power", "delete the second slide" | First run found the fault below. After the fix: 3 → 4 → 4 → 3 slides, the other slides untouched; closed without saving |
| **Brave:** "Open Brave and search GitHub for pandas and open the first result" | Brave opened pandas-dev/pandas; the window title confirmed the repository, 9.9 s. The search-page step is reported as attempted, not verified. The tab was left open |
| **Pointer halo preview** | A halo window was visible for about 2.7 s at 24 different positions, then hidden. The code path does not move or click the cursor |

Fault found on the real desktop, fixed and covered by tests:

- "add another slide about storage batteries" left the deck at 3 slides: the model added a battery bullet to each old slide instead. Ultron's reply truthfully said "now 3 slides", but the request was not done. "delete the second slide" removed the right slide and also added a bullet to another one. Adding a slide or a row now appends only the new item, and deleting a slide no longer uses the model.
- "five rows" produced a 12-row sheet in one run. The requested count is now enforced.

Side effects of these checks: one PowerPoint process stayed in the background with no presentation open after the first run and was ended. No Office process was left running. `Ultron Live Test.txt` was deleted locally; OneDrive may keep a copy in its recycle bin.

### First real voice session (22 December 2026, 04:01 to 04:14)

Taken from `logs/ultron.log` after the user spoke to the running app. I did not hear the session and did not check each recognised sentence against what was said.

| Observation | Figure |
|---|---|
| Recognition time on the GPU, real microphone | 0.4 to 0.7 s over 12 requests |
| End of speech to first spoken word | 1.7 to 5.5 s |
| Wake name detected / heard but not recognised | 5 / 4 |
| One line read "first sound 80.5 s" | A logging fault, now fixed: a stopped reply left its timer armed |
| Echo guard, microphone reconnection | Not deliberately exercised |

The session included "Can you open Brave browser and search gmail.com and compose our leave mail for me?", which the app at that time could not do. That sentence is now a test case.

### Floating bar and screen agent (22 December, about 04:55)

- **Floating bar**, opened on its own with a stand-in for Ultron: visible, always on top, 582×148 px at this display scale; appearing did not change the foreground window; a pushed reply displayed; Enter in the text box, Mic and Stop reached the backend; the hide button hid it. Not seen running alongside the full app.
- **Screen agent, dry run, local `qwen3.5:4b`:** asked which window was in front, it captured the screen and answered with one sentence after 43 s. Nothing was clicked. I did not check the answer against the screen. No live (clicking) run and no run with a cloud planner was made.

### Email

Draft step run live at the user's request (22 December, about 04:40), typed into the brain with temporary settings: "Open Brave Browser and search gmail.com and compose a mail that I will not be able to come tomorrow due to high fever." → Ultron asked for the address → "test at example dot com" → Brave opened Gmail's compose page in 7.0 s, the tab was titled "Compose Mail - … - Gmail" and Ultron found it. The fields were not read back from the page. **Nothing was sent**; the Send step is still tested with mocks only. The draft tab was left open.

Model-started draft, run live with temporary settings: "I'd like you to get a mail ready for test@example.com telling them that the lab report is finished" is not recognised by the built-in command, so it went to the brain. With the user's Gemini brain (a throwaway copy of the settings file, Online mode) the model called `draft_email`, the draft opened and Ultron was left waiting for "send it"; the reply took 39.5 s. With local `qwen3.5:4b` the same happened in 16.2 s. OpenAI was not run live. Nothing was sent; three draft tabs to test@example.com were left open.

The second real voice session (04:23 to 04:32) is why this was needed: six spoken email requests all missed the first version of the parser ("for me", "and compose it", "by searching", and a message given with "that …" and no recipient). They are now test cases.

### First session

**Notepad editor** (real Notepad, run once):

| Step | Result |
|---|---|
| Find or create a blank tab | 6.4 s |
| Write multi-line English and Hindi text, read it back | Verified |
| Replace text guarded by expected content | Verified |
| Refuse to write when the tab's content had changed | Refused, as intended |
| Append | Verified |
| Visible word-by-word typing | Verified, 1.0 s |
| Cancel during visible typing | Stopped after 6 of 60 words |

**Interface** (real WebView2 window, stub backend, 1440×900 and 1100×700): no page overflow in the main view, History or Setup; all six tab labels fit; clicking a mode, an access level and STOP TASK each reached the backend. The toolbar overflow noted at 1100×700 is addressed in the second session by letting the toolbar wrap; that fix has not been looked at in a window.

## 4. Real local model, fake documents

`qwen3.5:4b`, temporary database, documents replaced by in-memory stand-ins. Nothing was written to the desktop.

**Second session:**

| Request | Time | Outcome |
|---|---|---|
| "Create an Excel sheet with a monthly budget for a student, five rows." | 1.7 s | 6×2 table |
| "add a row for internet with 500" | 1.2 s | Row added, other rows unchanged |
| "rename the first column to Category" | 1.1 s | Header changed, data unchanged |
| "translate it to Hindi" (the sheet) | 1.5 s | Headers and labels in Devanagari, numbers unchanged |
| "Create a 3-slide presentation about solar energy." | 4.2 s | 3 slides |
| "add another slide about storage batteries" | 5.0 s | 4 slides, first three unchanged |
| "change the title to Sunshine Power" | 0.0 s | First slide retitled, no model call |
| "delete the second slide" | 3.7 s | 3 slides, the right one removed |
| "Ultron, Notepad kholo aur usmein robotics ke baare mein likho" | 3.8 s | Hinglish paragraph |
| "Isko thoda short kar do" | 1.3 to 2.2 s | Shorter; see fault below |
| "Ab Hindi mein translate karo" | 3.0 s | Devanagari text in the same document |
| "Usi file mein ek aur paragraph add karo" | 1.6 s | Paragraph appended |
| "remind me which telescope I bought" (fact only in an archived conversation) | 0.9 s | "…the Celestron NexStar 8SE…" |

This run found one fault, now fixed and covered by `EditsKeepTheLanguage`:

- "Isko thoda short kar do" shortened a Hinglish paragraph and returned it in English. "isko professional bana do" did the same in one run of two. The edit prompt now states the document's language, worked out without a model. After the fix, 9 of 9 edits on Hinglish documents stayed in Hinglish.

One thing the run showed that is not fixed: Hindi from this 4B model is rough. A translated paragraph contained invented words. Ultron reports that it updated and verified the document, which is true of the write; it makes no claim about translation quality.

**First session:** generated paragraph, "make it shorter", "translate it to Hindi", "fix the spelling in it", a Hinglish request, an Excel table, a 3-slide deck, a two-turn memory question and "Did you save the document?" all passed. That run found three faults (translate not recognised as an edit, a Hinglish request treated as literal text, and that literal text written into a real Notepad tab, which was emptied). All are covered by `LiveRunRegressions`.

## 5. Benchmarks

### Speech recognition (second session)

Raw data: `runs/voice_bench.json`. Rerun with `python ultron_voice_bench.py`. Six commands were spoken into files by the offline Windows voice and recognised by Ultron's own `transcribe()`. No microphone was used and nothing was played.

| Whisper model, device | Threads | Language setting | Median per command | Wake decision right | Note |
|---|---|---|---|---|---|
| small, CPU (the configured model) | 4 | en-IN (detects Hindi) | 3.0 s | 6 of 6 | Beam 5 and beam 1 gave the same time |
| small, CPU | 4 | English only | 2.4 s | 6 of 6 | Language detection costs about 0.6 s |
| small, CPU | 8 | en-IN | 3.3 s | 6 of 6 | Slower |
| small, CPU | 12 | en-IN | 3.7 s | 6 of 6 | Slower |
| base, CPU | 4 | en-IN | 1.5 s | 6 of 6 | Heard "write" as "right" |
| base, CPU | 8 | en-IN | 1.0 s | 6 of 6 | Same error |
| tiny, CPU | 4 | en-IN | 0.8 s | 6 of 6 | Same error |
| small, GPU, beam 5 | — | en-IN | 0.31 s | 6 of 6 | After installing cuBLAS and cuDNN. Same words as on the CPU |
| small, GPU, beam 1 | — | en-IN | 0.24 s | 6 of 6 | |

Conclusions: on the CPU, recognition time does not depend on the length of the command or on beam size, so the cost is the fixed encoder pass. A smaller model is faster but mis-hears dictation words. The GPU cuts the time about tenfold with the same model. GPU raw data: `runs/voice_bench_gpu.json`; rerun with `python ultron_voice_bench.py --device cuda`. Whisper on the GPU added about 380 MB of GPU memory (5.06 of 6.14 GB in use with the Ollama model loaded, which stayed fully on the GPU). The default in code is still the CPU; this PC's settings file now says `cuda`. These figures are for a clear synthetic voice; a real voice on a Bluetooth headset may be recognised less accurately.

Time from the end of speech to the first audible word has not been measured, because that needs a live spoken request. The app now logs it for every spoken request.

### Ollama (first session, `qwen3.5:4b`, context 8192)

Raw data: `runs/bench_before.json`, `runs/bench_after.json`. Rerun with `python ultron_bench.py`.

| Metric | Before | After |
|---|---|---|
| First reply after startup warm-up (time to first token) | 13.42 s | 0.20 s |
| Stop pressed during a cold model load returns after | 7.47 s | 0.03–0.05 s |
| Agent pre-flight calls | 77.9 ms | 18.6 ms |
| Cold load | 12.97 s | 12.46 s (unchanged) |
| Warm first token, short chat | 0.115 s | 0.154 s (noise) |
| Generation speed | 46–49 tok/s | 45–52 tok/s |
| GPU memory for the model | 3219 MiB | 3219 MiB |

## 6. Required coverage areas

| # | Area | Evidence |
|---|---|---|
| 1–4 | Intent classification, structured tasks, step states, cancel | Simulated |
| 5 | No repeated side effects on retry or provider fallback | Simulated |
| 6–9 | Four access levels, revoke mid-task, Freefall and Harness gating | Simulated |
| 10–12 | Offline / Auto / Online routing, privacy mode, no silent cloud | Simulated |
| 13–17 | Document create, generated vs literal, follow-up edits, safe save, overwrite confirmation | Simulated + real model; Notepad live |
| 18 | Hindi and Hinglish requests, typed and as recognised speech | Simulated + real model |
| 19 | Word, Excel, PowerPoint creation and follow-up edits | Simulated + live in all three applications |
| 20–21 | Verified typing, stop on focus loss or closed window | Live (Notepad) + simulated |
| 22 | Pointer halo preview and cleanup | Simulated + preview live |
| 23–25 | Conversation list, rename, delete, search, temporary conversation, summaries | Simulated |
| 26 | Credentials are not stored as facts | Simulated |
| 27–28 | Search fallback, failure reporting | Simulated; primary provider live |
| 29–30 | Ollama warm-up, release, cancel, dead-server detection | Simulated + live benchmark |
| 31 | Browser GitHub flow and follow-ups | Simulated; search and first result live in Brave. Follow-up search not run live |
| 32 | System controls | Simulated; read-only parts live |
| 33 | Interface layout and controls | Live window with stub backend (first session); second-session build served, not viewed |
| 34 | Voice: wake name, self-trigger, microphone loss | Simulated; recognition benchmarked on synthetic speech. **No real microphone** |
| 35 | Long-term recall from older conversations | Simulated + real model |
| 36 | Existing features still pass | Simulated (all pre-existing tests) |

## 7. Acceptance scenarios

| Scenario | Status |
|---|---|
| A. Exact text into Notepad | Simulated; Notepad editor passed live in the first session |
| B, C. Generated paragraph, then shorter, then Hindi, then save | Passed live in Notepad as one piece |
| D. Hinglish document request and Hinglish follow-ups | Passed with real model |
| Excel table and PowerPoint deck from a sentence, then edited | Passed live in Excel and PowerPoint after the fix above |
| E. GitHub search, open first result, explain, follow-up search | Search and first result live in Brave; follow-up search simulated |
| F. Research written into a document | Simulated only |
| G. Preference recalled after restart; fact recalled from an older conversation | Simulated; the older-conversation case also with the real model |
| H. Interruption / access revoked mid-task | Simulated; cancel during typing live in Notepad |
| I. Cloud failure after a desktop action | Simulated |
| J. Offline mode refuses web and cloud; privacy mode | Simulated |
| Voice scenarios | Not tested with a microphone |

## Waiting for your approval

Checks 1 to 4 of the earlier list (Notepad, Office, Brave, pointer halo) were approved and run; results are in section 3. One remains and needs you to speak:

- **Voice checks**: a first session was logged (section 3). Still to do deliberately: mis-heard wake names, Ultron's own voice not waking it, and unplugging the microphone.
- **Email**: one draft to your own address, then "send it".
