"""Tests for ultron_system. Nothing here presses a key, moves a window, opens a
folder or starts a process: every operating-system function is patched."""
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import ultron_policy
import ultron_system as system


class FakeConfig:
    def __init__(self, data=None):
        self.data = data or {}

    def get(self, section, key=None, default=None):
        value = self.data.get(section)
        if key is None:
            return default if value is None else value
        return (value or {}).get(key, default)

    def set(self, section, key, value):
        self.data.setdefault(section, {})[key] = value

    def save(self):
        pass


def window(hwnd, title, process, minimized=False):
    return {"hwnd": hwnd, "title": title, "process": process, "minimized": minimized}


WINDOWS = [
    window(1, "main.py - Jarvis_agent - Visual Studio Code", "Code"),
    window(2, "YouTube - Google Chrome", "chrome"),
    window(3, "Inbox - Gmail - Google Chrome", "chrome", minimized=True),
    window(4, "Untitled - Notepad", "notepad"),
]


class Base(unittest.TestCase):
    """Patches every OS function; a test that reaches the real one fails."""

    def setUp(self):
        self.addCleanup(ultron_policy.uninstall)
        ultron_policy.uninstall()
        self.keys, self.started, self.activated, self.shown, self.volume_sets = [], [], [], [], []
        self.windows = list(WINDOWS)
        self.front = WINDOWS[3]
        self.activate_ok = True
        self.volume = [55, False]
        self.gpu = {"name": "NVIDIA GeForce RTX 4050 Laptop GPU", "util": 7.0, "vram_used": 1024.0,
                    "vram_total": 6141.0, "temp": 48.0}
        self.battery = {"percent": 81.0, "plugged": True, "seconds": -2}
        system._gpu_state.update(at=0.0, value=None, thread=None)
        system._cpu_state.update(at=0.0, value=None)

        def activate(hwnd):
            self.activated.append(hwnd)
            return self.activate_ok

        def show(hwnd, action):
            self.shown.append((hwnd, action))
            return {"minimise": "minimized", "maximise": "maximized", "restore": "normal"}[action]

        def set_volume(percent):
            self.volume_sets.append(percent)
            if self.volume is None:
                return False
            self.volume[0] = percent
            return True

        patches = {
            "_send_key": lambda vk, times=1: self.keys.append((vk, times)),
            "_windows": lambda: list(self.windows),
            "_foreground": lambda: self.front,
            "_activate": activate,
            "_show": show,
            "_known_folder": lambda name: self.folders.get(name),
            "_startfile": lambda path: self.started.append(path),
            "_gpu": lambda: self.gpu,
            "_battery": lambda: self.battery,
            "_cpu": lambda interval: 12.0,
            "_memory": lambda: (9.8, 15.7, 62.0),
            "_disks": lambda: [{"drive": "C:", "free_gb": 120.5, "total_gb": 475.0}],
            "_get_volume": lambda: None if self.volume is None else tuple(self.volume),
            "_set_volume": set_volume,
        }
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folders = {}
        for name in ("Downloads", "Documents", "Desktop", "Pictures", "Music", "Videos"):
            path = os.path.join(self.temp.name, name)
            os.mkdir(path)
            self.folders[name] = path
        for name, fake in patches.items():
            patcher = mock.patch.object(system, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in ("run", "Popen"):
            patcher = mock.patch.object(system.subprocess, name, side_effect=AssertionError("no subprocess in tests"))
            patcher.start()
            self.addCleanup(patcher.stop)

    def acted(self):
        return bool(self.keys or self.started or self.activated or self.shown or self.volume_sets)


class MediaTests(Base):
    def test_phrases_send_the_right_key(self):
        cases = {
            system.VK_MEDIA_PLAY_PAUSE: ["pause the music", "Pause media.", "resume the music", "pause the song",
                                         "please pause the video", "play/pause", "play pause", "gaana roko",
                                         "gaana chalao", "toggle playback"],
            system.VK_MEDIA_NEXT: ["next song", "next track", "play the next song", "skip this song",
                                   "skip to the next track", "agla gaana", "agla gaana chalao", "gaana badlo"],
            system.VK_MEDIA_PREV: ["previous song", "previous track", "prev track", "go back to the previous song",
                                   "pichla gaana"],
            system.VK_MEDIA_STOP: ["stop the music", "stop media", "stop the song", "stop playback", "gaana band karo"],
        }
        for key, phrases in cases.items():
            for phrase in phrases:
                self.keys.clear()
                reply = system.command(phrase)
                self.assertEqual(self.keys, [(key, 1)], phrase)
                self.assertIn("media key", reply, phrase)

    def test_reply_does_not_claim_playback_changed(self):
        reply = system.command("pause the music")
        self.assertEqual(reply, "Sent the play/pause media key.")

    def test_assistant_stop_words_are_not_claimed(self):
        for phrase in ("stop", "Stop.", "cancel", "quiet", "be quiet", "stop talking", "pause", "next", "skip",
                       "shut up", "stop it", "play music", "play some music"):
            self.assertIsNone(system.command(phrase), phrase)
        self.assertFalse(self.acted())


class UnrelatedTests(Base):
    def test_chat_and_other_commands_return_none(self):
        for phrase in ("what is the capital of France", "open notepad", "play despacito on youtube",
                       "tell me about windows 11", "", "   ", "hello", "volume up", "volume down", "mute",
                       "turn the volume up", "what is a cpu", "what is memory", "where is paris",
                       "where is google.com", "find the bug in this code", "find me a restaurant",
                       "what is the volume of a sphere", "open docs", "open music", "restore my session",
                       "go to youtube.com", "close chrome", "shut down the pc", "lock my computer",
                       "delete report.pdf", "what is open source", "remember that my battery died yesterday",
                       "minimise the noise", "focus on your work", "switch to offline mode", "go to youtube"):
            self.assertIsNone(system.command(phrase), phrase)
        self.assertFalse(self.acted())

    def test_non_string_input_never_raises(self):
        self.assertIsNone(system.command(None))
        self.assertFalse(system.recognises(None))


class VolumeTests(Base):
    def test_set_volume_is_verified(self):
        self.assertEqual(system.command("set volume to 40%"), "Volume is now 40%.")
        self.assertEqual(self.volume_sets, [40])
        self.assertEqual(system.command("set the volume to 0 percent"), "Volume is now 0%.")
        self.assertEqual(system.command("volume 100"), "Volume is now 100%.")

    def test_out_of_range_is_refused(self):
        self.assertIn("between 0 and 100", system.command("set volume to 140"))
        self.assertEqual(self.volume_sets, [])

    def test_read_volume(self):
        self.assertEqual(system.command("what is the volume"), "The volume is at 55%.")
        self.volume[1] = True
        self.assertIn("muted", system.command("what's the volume?"))
        self.assertEqual(self.volume_sets, [])

    def test_exact_volume_unavailable(self):
        self.volume = None
        self.assertIn("can't read the exact volume", system.command("what is the volume"))
        self.assertIn("can't set an exact volume", system.command("set volume to 40"))
        self.assertEqual(self.keys, [])

    def test_hinglish_steps(self):
        self.assertEqual(system.command("awaaz badhao"), "Volume is now 65%.")
        self.assertEqual(system.command("awaaz kam karo"), "Volume is now 55%.")
        self.volume = None
        self.assertEqual(system.command("awaaz badhao"), "Sent the volume up key.")
        self.assertEqual(self.keys, [(system.VK_VOLUME_UP, 5)])


class WindowTests(Base):
    def test_switch_unique_match(self):
        self.assertEqual(system.command("switch to notepad"), "Untitled - Notepad is already in front.")
        self.assertEqual(self.activated, [])
        reply = system.command("go to VS Code")
        self.assertEqual(self.activated, [1])
        self.assertIn("is now in front", reply)
        self.assertIn("Visual Studio Code", reply)

    def test_switch_by_title_word(self):
        self.assertIn("now in front", system.command("switch to youtube"))
        self.assertEqual(self.activated, [2])
        self.activated.clear()
        self.assertIn("now in front", system.command("focus gmail"))
        self.assertEqual(self.activated, [3])

    def test_refused_foreground_is_reported_honestly(self):
        self.activate_ok = False
        reply = system.command("switch to youtube")
        self.assertEqual(self.activated, [2])
        self.assertIn("asked Windows", reply)
        self.assertNotIn("now in front", reply)

    def test_switch_ambiguous_asks(self):
        reply = system.command("switch to chrome")
        self.assertEqual(self.activated, [])
        self.assertIn("2 windows match", reply)
        self.assertIn("YouTube", reply)
        self.assertIn("Gmail", reply)
        self.assertIn("Which one?", reply)

    def test_switch_no_match(self):
        self.assertEqual(system.command("switch to the photoshop window"),
                         "I can't find an open window matching \"photoshop\".")
        self.assertIn("can't find", system.command("bring photoshop to the front"))
        self.assertIsNone(system.command("switch to photoshop"))  # may be a mode or an app to launch
        self.assertEqual(self.activated, [])

    def test_go_to_only_matches_an_app_name(self):
        self.assertIsNone(system.command("go to youtube"))  # a website, even with a YouTube tab open
        self.assertIn("now in front", system.command("go to the youtube window"))
        self.assertEqual(self.activated, [2])

    def test_minimise_current_window(self):
        for phrase in ("minimise this window", "minimize this", "minimise", "window chhota karo"):
            self.shown.clear()
            self.assertEqual(system.command(phrase), "Minimised Untitled - Notepad.", phrase)
            self.assertEqual(self.shown, [(4, "minimise")])

    def test_maximise_and_restore(self):
        self.assertEqual(system.command("maximise this"), "Maximised Untitled - Notepad.")
        self.assertEqual(system.command("restore this window"), "Restored Untitled - Notepad.")
        self.assertEqual(system.command("maximize vs code"), "Maximised main.py - Jarvis_agent - Visual Studio Code.")
        self.assertEqual(self.shown, [(4, "maximise"), (4, "restore"), (1, "maximise")])
        self.assertIsNone(system.command("restore"))

    def test_minimise_named_window_ambiguous_or_missing(self):
        self.assertIn("Which one?", system.command("minimise chrome"))
        self.assertIn("can't find", system.command("minimise the photoshop window"))
        self.assertEqual(self.shown, [])

    def test_no_foreground_window(self):
        self.front = None
        self.assertEqual(system.command("minimise this window"), "There is no window in front right now.")
        self.assertEqual(self.shown, [])

    def test_unchanged_window_is_reported(self):
        with mock.patch.object(system, "_show", lambda hwnd, action: "normal"):
            self.assertIn("did not change", system.command("minimise this window"))

    def test_list_windows_is_capped(self):
        reply = system.command("list windows")
        self.assertTrue(reply.startswith("Open windows (4):"))
        self.assertIn("3. Inbox - Gmail - Google Chrome [chrome] (minimised)", reply)
        self.windows = [window(i, f"Window {i}", "app") for i in range(1, 21)]
        reply = system.command("what windows are open")
        self.assertIn("15. Window 15", reply)
        self.assertNotIn("16. Window 16", reply)
        self.assertIn("and 5 more", reply)


class FolderTests(Base):
    def test_known_folders_open(self):
        cases = {"open my Downloads folder": "Downloads", "open downloads": "Downloads",
                 "Downloads kholo": "Downloads", "open my documents": "Documents",
                 "open the desktop folder": "Desktop", "open my pictures folder": "Pictures",
                 "open my music folder": "Music", "open the videos folder": "Videos",
                 "open folder downloads": "Downloads", "mera music folder kholo": "Music"}
        for phrase, name in cases.items():
            self.started.clear()
            reply = system.command(phrase)
            self.assertEqual(self.started, [self.folders[name]], phrase)
            self.assertIn(f"Opened your {name} folder", reply)

    def test_missing_known_folder(self):
        self.folders["Music"] = os.path.join(self.temp.name, "gone")
        self.assertEqual(system.command("open my music folder"), "I couldn't find your Music folder.")
        self.assertEqual(self.started, [])

    def test_absolute_folder_path_opens(self):
        path = self.folders["Documents"]
        self.assertEqual(system.command(f"open folder {path}"), f"Opened {path}.")
        self.assertEqual(system.command(f'open folder "{path}"'), f"Opened {path}.")
        self.assertEqual(self.started, [path, path])

    def test_non_existent_folder_is_refused(self):
        path = os.path.join(self.temp.name, "nope", "deeper")
        self.assertEqual(system.command(f"open folder {path}"), f"There is no folder at {path}.")
        self.assertEqual(self.started, [])

    def test_file_path_and_relative_path_are_refused(self):
        file_path = os.path.join(self.temp.name, "note.txt")
        open(file_path, "w").close()
        self.assertIn("is a file, not a folder", system.command(f"open folder {file_path}"))
        self.assertIn("full path", system.command("open folder projects & calc.exe"))
        self.assertIn("full path", system.command(r"open folder \\server\share"))
        self.assertEqual(self.started, [])


class SearchTests(Base):
    def setUp(self):
        super().setUp()
        self.root = self.folders["Documents"]
        patcher = mock.patch.object(system, "_search_roots", lambda: [self.root])
        patcher.start()
        self.addCleanup(patcher.stop)

    def make(self, relative, mtime=None):
        path = os.path.join(self.root, *relative.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
        if mtime:
            os.utime(path, (mtime, mtime))
        return path

    def test_finds_newest_first(self):
        old = self.make("report.pdf", 1_000_000_000)
        new = self.make("work/2024/Annual Report.PDF", 1_700_000_000)
        self.make("work/notes.txt")
        reply = system.command("find file report.pdf")
        self.assertEqual(reply.splitlines()[1:], [new, old])
        self.assertIn("Found 2 files", reply)
        self.assertEqual(self.started, [])

    def test_phrasings(self):
        path = self.make("Budget 2024 final.xlsx")
        for phrase in ("find my file named budget 2024", "where is budget 2024 final.xlsx",
                       "where is my budget file", "search for file budget", "budget file dhundo",
                       "locate final.xlsx"):
            self.assertIn(path, system.command(phrase), phrase)

    def test_nothing_found(self):
        self.assertIn("found no file matching \"missing.docx\"", system.command("where is missing.docx"))

    def test_asks_when_no_name(self):
        self.assertIn("Which file", system.command("find file"))

    def test_depth_is_bounded(self):
        inside = self.make("a/b/c/d/target.txt")           # 4 folders down: searched
        self.make("a/b/c/d/e/target.txt")                  # 5 folders down: not searched
        paths, why = system.find_files("target.txt")
        self.assertEqual((paths, why), ([inside], ""))

    def test_hidden_and_tool_folders_are_skipped(self):
        self.make(".git/target.txt")
        self.make("node_modules/target.txt")
        self.make("AppData/target.txt")
        kept = self.make("src/target.txt")
        self.assertEqual(system.find_files("target.txt")[0], [kept])

    def test_result_and_entry_limits(self):
        for index in range(30):
            self.make(f"many/target{index:02}.txt", 1_600_000_000 + index)
        paths, why = system.find_files("target")
        self.assertEqual(len(paths), system.SEARCH_RESULTS)
        self.assertTrue(paths[0].endswith("target29.txt"))
        self.assertEqual(why, "")
        paths, why = system.find_files("target", max_entries=10)
        self.assertEqual(why, "entries")
        self.assertLessEqual(len(paths), 10)
        with mock.patch.object(system, "SEARCH_ENTRIES", 5):
            self.assertIn("search limit", system.command("find file target"))

    def test_time_limit(self):
        self.make("target.txt")
        paths, why = system.find_files("target", max_seconds=-1)
        self.assertEqual((paths, why), ([], "time"))

    def test_cancellable(self):
        for index in range(20):
            self.make(f"many/target{index:02}.txt")
        stop = threading.Event()
        stop.set()
        self.assertEqual(system.find_files("target", cancel=stop), ([], "cancelled"))
        self.assertEqual(system.command("find file target", cancel=stop), "Search cancelled.")
        calls = []

        def after_five():
            calls.append(1)
            return len(calls) > 5

        paths, why = system.find_files("target", cancel=after_five)
        self.assertEqual(why, "cancelled")
        self.assertLess(len(paths), 20)
        calls.clear()
        self.assertIn("cancelled before it finished", system.command("find file target", cancel=after_five))


class StatusTests(Base):
    def test_full_status(self):
        for phrase in ("system status", "how is my pc doing", "How's my computer doing?"):
            reply = system.command(phrase)
            self.assertEqual(reply.splitlines(), [
                "CPU is at 12%.",
                "Memory: 9.8 of 15.7 GB in use (62%).",
                "GPU (NVIDIA GeForce RTX 4050 Laptop GPU): 7% load, 1024 of 6141 MB VRAM, 48°C.",
                "Battery is at 81%, plugged in.",
                "Disk: C: 120.5 GB free of 475.0 GB.",
            ], phrase)

    def test_single_topics(self):
        self.assertEqual(system.command("cpu usage"), "CPU is at 12%.")
        self.assertEqual(system.command("what is the cpu usage"), "CPU is at 12%.")
        self.assertTrue(system.command("ram usage").startswith("Memory: 9.8"))
        self.assertTrue(system.command("memory usage").startswith("Memory: 9.8"))
        self.assertTrue(system.command("gpu usage").startswith("GPU (NVIDIA"))
        self.assertTrue(system.command("vram").startswith("GPU (NVIDIA"))
        self.assertTrue(system.command("battery").startswith("Battery is at 81%"))
        self.assertTrue(system.command("battery level").startswith("Battery is at 81%"))
        self.assertTrue(system.command("disk space").startswith("Disk: C:"))

    def test_without_gpu_or_battery(self):
        self.gpu = None
        self.battery = None
        self.assertEqual(system.command("gpu usage"), "GPU information is not available (nvidia-smi gave no answer).")
        self.assertEqual(system.command("battery"), "No battery detected on this PC.")
        reply = system.command("system status")
        self.assertIn("GPU information is not available", reply)
        self.assertIn("No battery detected", reply)
        self.assertIn("CPU is at 12%.", reply)

    def test_battery_on_battery(self):
        self.battery = {"percent": 40.0, "plugged": False, "seconds": 2 * 3600 + 600}
        self.assertEqual(system.command("battery"), "Battery is at 40%, on battery, about 2 h 10 min left.")
        self.battery["seconds"] = -1
        self.assertEqual(system.command("how much battery is left"), "Battery is at 40%, on battery.")

    def test_gpu_with_missing_readings(self):
        self.gpu = {"name": "NVIDIA X", "util": None, "vram_used": 10.0, "vram_total": 20.0, "temp": None}
        self.assertEqual(system.command("gpu usage"), "GPU (NVIDIA X): 10 of 20 MB VRAM.")

    def test_a_failing_sensor_does_not_break_the_report(self):
        with mock.patch.object(system, "_memory", side_effect=RuntimeError("boom")):
            reply = system.command("system status")
        self.assertIn("RAM information is unavailable.", reply)
        self.assertIn("CPU is at 12%.", reply)

    def test_gpu_answer_is_cached(self):
        calls = []
        with mock.patch.object(system, "_gpu", lambda: calls.append(1) or self.gpu):
            system.command("gpu usage")
            system.command("vram")
            system.stats()
        self.assertEqual(len(calls), 1)

    def test_real_gpu_reader_parses_and_survives_failure(self):
        real = RealGpu.function
        done = mock.Mock(returncode=0, stdout="NVIDIA GeForce RTX 4050 Laptop GPU, 3, 512, 6141, [N/A]\n")
        with mock.patch.object(system.os.path, "isfile", return_value=True), \
                mock.patch.object(system.subprocess, "run", return_value=done) as run:
            self.assertEqual(real(), {"name": "NVIDIA GeForce RTX 4050 Laptop GPU", "util": 3.0, "vram_used": 512.0,
                                      "vram_total": 6141.0, "temp": None})
            arguments, options = run.call_args
            self.assertIsInstance(arguments[0], list)
            self.assertEqual(options["timeout"], 3)
            self.assertNotIn("shell", options)
        with mock.patch.object(system.os.path, "isfile", return_value=True), \
                mock.patch.object(system.subprocess, "run", side_effect=system.subprocess.TimeoutExpired("nvidia-smi", 3)):
            self.assertIsNone(real())
        with mock.patch.object(system.shutil, "which", return_value=None), \
                mock.patch.object(system.os.path, "isfile", return_value=False):
            self.assertIsNone(real())


class RealGpu:
    function = staticmethod(system._gpu)  # captured before any test patches it


class StatsTests(Base):
    KEYS = {"cpu", "ram_used_gb", "ram_total_gb", "ram_percent", "gpu", "gpu_name", "vram_used_mb",
            "vram_total_mb", "gpu_temp", "battery", "plugged"}

    def test_values(self):
        self.assertEqual(system.stats(), {
            "cpu": 12.0, "ram_used_gb": 9.8, "ram_total_gb": 15.7, "ram_percent": 62.0,
            "gpu": 7.0, "gpu_name": "NVIDIA GeForce RTX 4050 Laptop GPU", "vram_used_mb": 1024.0,
            "vram_total_mb": 6141.0, "gpu_temp": 48.0, "battery": 81.0, "plugged": True})

    def test_never_raises(self):
        boom = mock.Mock(side_effect=RuntimeError("boom"))
        with mock.patch.object(system, "_cpu", boom), mock.patch.object(system, "_memory", boom), \
                mock.patch.object(system, "_gpu", boom), mock.patch.object(system, "_battery", boom):
            result = system.stats()
        self.assertEqual(set(result), self.KEYS)
        self.assertTrue(all(value is None for value in result.values()))

    def test_without_gpu_or_battery(self):
        self.gpu = None
        self.battery = None
        result = system.stats()
        self.assertIsNone(result["gpu"])
        self.assertIsNone(result["battery"])
        self.assertIsNone(result["plugged"])
        self.assertEqual(result["cpu"], 12.0)

    def test_slow_gpu_does_not_hold_up_the_status_bar(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def slow():
            release.wait(5)
            return self.gpu

        with mock.patch.object(system, "_gpu", slow):
            started = time.monotonic()
            result = system.stats()
            elapsed = time.monotonic() - started
            release.set()
            system._gpu_state["thread"].join(2)
        self.assertLess(elapsed, 0.5)
        self.assertIsNone(result["gpu"])
        self.assertEqual(system.stats()["gpu"], 7.0)  # the finished reading is served next time


class PolicyTests(Base):
    def setUp(self):
        super().setUp()
        ultron_policy.install(FakeConfig({"brain": {"allow_actions": False}}))

    def tearDown(self):
        ultron_policy.uninstall()

    def test_chat_level_denies_everything_and_does_nothing(self):
        with mock.patch.object(system, "find_files", side_effect=AssertionError("searched")) as find:
            for phrase in ("pause the music", "next song", "set volume to 40%", "what is the volume",
                           "awaaz badhao", "switch to notepad", "go to VS Code", "minimise this window",
                           "list windows", "open my Downloads folder", f"open folder {self.temp.name}",
                           "find file report.pdf", "system status", "battery"):
                reply = system.command(phrase)
                self.assertIn("access level", reply, phrase)
                self.assertIn("Chat only", reply, phrase)
            find.assert_not_called()
        self.assertFalse(self.acted())

    def test_unrelated_text_is_still_none(self):
        self.assertIsNone(system.command("what is the capital of France"))
        self.assertIsNone(system.command("stop"))

    def test_read_level_allows_status_but_not_actions(self):
        ultron_policy.install(FakeConfig({"brain": {"allow_actions": True, "access_level": "read"}}))
        self.assertEqual(system.command("cpu usage"), "CPU is at 12%.")
        self.assertTrue(system.command("list windows").startswith("Open windows"))
        self.assertEqual(system.command("what is the volume"), "The volume is at 55%.")
        for phrase in ("pause the music", "set volume to 40%", "switch to youtube", "minimise this window",
                       "open my Downloads folder", "find file report.pdf"):
            self.assertIn("Computer control", system.command(phrase), phrase)
        self.assertFalse(self.acted())

    def test_control_level_allows_actions(self):
        ultron_policy.install(FakeConfig({"brain": {"allow_actions": True, "access_level": "control"}}))
        self.assertEqual(system.command("pause the music"), "Sent the play/pause media key.")
        self.assertEqual(self.keys, [(system.VK_MEDIA_PLAY_PAUSE, 1)])


if __name__ == "__main__":
    unittest.main()
