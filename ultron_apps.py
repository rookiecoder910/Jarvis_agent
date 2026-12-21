"""Windows app discovery and named launches. Voice input is never a shell command."""
from __future__ import annotations

import difflib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import unicodedata


BUILTIN_APPS = {
    "notepad": "notepad", "calculator": "calc", "calc": "calc", "paint": "mspaint",
    "command prompt": "cmd", "cmd": "cmd", "terminal": "wt", "powershell": "powershell",
    "file explorer": "explorer", "explorer": "explorer", "files": "explorer",
    "settings": "ms-settings:", "task manager": "taskmgr", "vs code": "code",
    "vscode": "code", "visual studio code": "code", "word": "winword", "excel": "excel",
    "powerpoint": "powerpnt", "camera": "microsoft.windows.camera:", "snipping tool": "snippingtool",
}

ALIASES = {
    "google": "google chrome", "chrome": "google chrome", "google browser": "google chrome",
    "chrome browser": "google chrome", "brave browser": "brave", "brave browser app": "brave",
    "code": "visual studio code", "vs code": "visual studio code", "vscode": "visual studio code",
    "vs cord": "visual studio code", "vs port": "visual studio code",
    "code x": "codex", "code ex": "codex", "openai codex": "codex",
    "cloud": "claude", "clod": "claude", "clawed": "claude", "anthropic claude": "claude",
    "windows camera": "camera", "microsoft camera": "camera", "calc": "calculator",
    "windows calculator": "calculator", "note pad": "notepad", "nodepad": "notepad", "node pad": "notepad", "windows notepad": "notepad",
    "explorer": "file explorer", "files": "file explorer", "cmd": "command prompt",
    "edge": "microsoft edge", "ms edge": "microsoft edge", "opera": "opera browser",
    "windows terminal": "terminal", "power point": "powerpoint",
}


def normalize(name):
    text = unicodedata.normalize("NFKC", str(name)).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def launch_targets(text):
    """Parse explicit launches in English/Hinglish, leaving compound research to the agent."""
    text = str(text).strip().rstrip(".?!। ")
    text = re.sub(r"^(?:(?:please|kindly)\s+)?(?:(?:can|could|would|will) you\s+)?(?:(?:please|kindly)\s+)?", "", text, flags=re.I)
    text = re.sub(r"\s+(?:for me|please|for me please)$", "", text, flags=re.I)
    match = re.fullmatch(r"(?:open|launch|start|run|go to)\s+(.+)", text, re.I)
    if not match:
        match = re.fullmatch(r"(.+?)\s+(?:khol do|khol d[o]?|kholo|kholiye|open karo|launch karo|chalu karo|on karo|खोलो|खोल दो)", text, re.I)
    if not match:
        return None
    target = match[1].strip()
    return [target]


def clean_target(name):
    name = re.sub(r"^(?:the|my|app|application)\s+", "", name.strip(), flags=re.I)
    return re.sub(r"\s+(?:app|application)$", "", name, flags=re.I).strip()


class AppCatalog:
    def __init__(self, config, log=lambda *args: None):
        self.cfg, self.log = config, log
        self._lock = threading.RLock()
        self._apps = {}
        self._loaded = False
        self.warning = ""

    def _add(self, name, target, kind, priority):
        key = normalize(name)
        if not key or re.search(r"\b(uninstall|uninstaller|readme)\b", key):
            return
        row = {"name": str(name), "target": str(target), "kind": kind, "priority": priority}
        previous = self._apps.get(key, {})
        # Keep the discovered executable/shortcut even when an AppID is preferred for launching.
        close_target = str(target) if kind in ("executable", "shortcut", "custom") and Path(str(target)).suffix.lower() in (".exe", ".lnk") else previous.get("close_target")
        if previous.get("close_target") and priority >= previous.get("priority", priority):
            if not (Path(str(close_target)).suffix.lower() == ".exe" and Path(previous["close_target"]).suffix.lower() == ".lnk"):
                close_target = previous["close_target"]
        if close_target:
            row["close_target"] = close_target
        if key not in self._apps or priority < self._apps[key]["priority"]:
            self._apps[key] = row
        elif close_target:
            if kind != "shortcut" or not self._apps[key].get("close_target"):
                self._apps[key]["close_target"] = close_target

    def _discover_windows(self):
        # Fixed script: no app names or voice text are interpolated into PowerShell.
        script = r"""
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$ErrorActionPreference = 'Stop'
$rows = @(Get-StartApps | ForEach-Object { @{ name=$_.Name; target=$_.AppID; kind='app_id' } })
# Codex's primary UI can be hidden from Get-StartApps. Do not launch its codex.exe CLI/helper.
try {
  $p = Get-AppxPackage -Name 'OpenAI.Codex'
  if ($p) {
    $main = (Get-AppxPackageManifest $p).Package.Applications.Application | Where-Object { $_.Id -eq 'App' } | Select-Object -First 1
    if ($main) { $rows += @{ name='Codex'; target=($p.PackageFamilyName + '!' + $main.Id); kind='app_id' } }
  }
} catch {}
ConvertTo-Json -InputObject @($rows) -Compress
"""
        exe = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe")
        result = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-Command", script],
                                capture_output=True, timeout=25, encoding="utf-8-sig", errors="replace",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
        for row in json.loads(result.stdout):
            self._add(row["name"], row["target"], "app_id", 0)

    def refresh(self):
        with self._lock:
            self._apps = {}
            warnings = []
            if os.name == "nt":
                try:
                    self._discover_windows()
                except Exception as e:
                    warnings.append(f"Start-menu discovery failed ({type(e).__name__}); shortcuts and executable paths remain available.")
                for root in [Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
                             Path(os.environ.get("ProgramData", "")) / "Microsoft/Windows/Start Menu/Programs"]:
                    if root.is_dir():
                        for file in root.rglob("*.lnk"):
                            self._add(file.stem, file, "shortcut", 1)
                try:
                    import winreg
                    key_path = r"Software\Microsoft\Windows\CurrentVersion\App Paths"
                    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
                            try:
                                with winreg.OpenKey(hive, key_path, 0, winreg.KEY_READ | view) as root:
                                    for i in range(winreg.QueryInfoKey(root)[0]):
                                        try:
                                            with winreg.OpenKey(root, winreg.EnumKey(root, i)) as child:
                                                target = Path(os.path.expandvars(winreg.QueryValueEx(child, "")[0]).strip('"'))
                                                if target.is_file() and target.suffix.lower() == ".exe":
                                                    label = {"chrome": "Google Chrome", "brave": "Brave", "code": "Visual Studio Code"}.get(target.stem.lower(), target.stem)
                                                    self._add(label, target, "executable", 2)
                                        except (OSError, TypeError):
                                            pass
                            except OSError:
                                pass
                except ImportError:
                    pass
            for name, target in BUILTIN_APPS.items():
                if target.endswith(":") and os.name == "nt":
                    self._add(ALIASES.get(name, name), target, "protocol", 4)
                else:
                    found = shutil.which(target)
                    if found:
                        self._add(ALIASES.get(name, name), found, "executable", 4)
            for name, target in self.cfg.get("apps", "custom", {}).items():
                try:
                    path = self.validate_path(target)
                    self._add(name, path, "custom", -1)
                except (OSError, ValueError):
                    warnings.append(f"Custom app '{name}' is missing; update its path in Apps.")
            self.warning = " ".join(warnings)
            self._loaded = True
            return self.snapshot()

    def ensure_loaded(self):
        with self._lock:
            if not self._loaded:
                self.refresh()

    def snapshot(self):
        with self._lock:
            aliases = self.cfg.get("apps", "aliases", {})
            return {"items": [{"name": row["name"], "kind": row["kind"],
                               "aliases": sorted([alias for alias, target in {**ALIASES, **aliases}.items() if normalize(target) == key])}
                              for key, row in sorted(self._apps.items())],
                    "aliases": aliases, "loaded": self._loaded, "warning": self.warning}

    def resolve(self, name):
        self.ensure_loaded()
        keys = list(dict.fromkeys([normalize(name), normalize(clean_target(name))]))
        with self._lock:
            aliases = {**ALIASES, **self.cfg.get("apps", "aliases", {})}
            for key in keys:
                if key in self._apps:
                    return dict(self._apps[key])
                target = normalize(aliases.get(key, key))
                if target in self._apps:
                    return dict(self._apps[target])
            target = normalize(aliases.get(keys[-1], keys[-1]))
            candidates = [row for candidate, row in self._apps.items() if target and candidate.startswith(target + " ")]
            if len(candidates) == 1:
                return dict(candidates[0])
            if len(candidates) > 1:
                raise ValueError("Several apps match. Say the full name: " + ", ".join(r["name"] for r in candidates[:5]))
        return None

    def can_launch(self, name):
        return self.resolve(name) is not None

    def suggestions(self, name):
        self.ensure_loaded()
        matches = difflib.get_close_matches(normalize(name), self._apps.keys(), n=3, cutoff=0.55)
        return [self._apps[key]["name"] for key in matches]

    def search(self, query=""):
        self.ensure_loaded()
        query = normalize(query) if query != "*" else ""
        return [row for row in self.snapshot()["items"] if not query or query in normalize(row["name"] + " " + " ".join(row["aliases"]))]

    @staticmethod
    def validate_path(target):
        path = Path(os.path.expandvars(str(target).strip().strip('"'))).expanduser()
        if not path.is_absolute() or not path.is_file() or path.suffix.lower() not in (".exe", ".lnk", ".appref-ms"):
            raise ValueError("Choose an existing absolute .exe or Windows shortcut path; command arguments and URLs are not app paths.")
        return str(path.resolve())

    def save_custom(self, name, target):
        name = str(name).strip()
        if not 1 <= len(name) <= 80 or not normalize(name):
            raise ValueError("Give the app a name of 1–80 characters.")
        target = self.validate_path(target)
        entries = dict(self.cfg.get("apps", "custom", {}))
        entries[name] = target
        self.cfg.set("apps", "custom", entries)
        return self.refresh()

    def remove_custom(self, name):
        entries = dict(self.cfg.get("apps", "custom", {}))
        entries.pop(str(name), None)
        self.cfg.set("apps", "custom", entries)
        return self.refresh()

    def save_alias(self, alias, target):
        key = normalize(alias)
        if not 1 <= len(key) <= 80:
            raise ValueError("Voice aliases need 1–80 characters.")
        row = self.resolve(target)
        if not row:
            raise ValueError("Choose an app from the detected list.")
        if key in self._apps and normalize(row["name"]) != key:
            raise ValueError("That is already an app's name. Choose a different spoken alias.")
        aliases = dict(self.cfg.get("apps", "aliases", {}))
        aliases[key] = row["name"]
        self.cfg.set("apps", "aliases", aliases)

    def remove_alias(self, alias):
        aliases = dict(self.cfg.get("apps", "aliases", {}))
        aliases.pop(normalize(alias), None)
        self.cfg.set("apps", "aliases", aliases)

    def navigate(self, browser, url):
        """An AppID cannot reliably forward a URL. Use its discovered executable."""
        from urllib.parse import urlsplit
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or any(c.isspace() for c in url):
            raise ValueError("Expected a valid HTTP or HTTPS address.")
        expected = {"brave": "brave.exe", "chrome": "chrome.exe", "edge": "msedge.exe",
                    "firefox": "firefox.exe"}[browser]
        row = self.resolve(browser) or {}
        for target in (row.get("target"), row.get("close_target")):
            if target and Path(target).name.lower() == expected and Path(target).is_absolute() and Path(target).is_file():
                subprocess.Popen([target, url], shell=False)
                return
        raise ValueError(f"I couldn't locate {expected}. Add its executable in Apps.")

    def launch(self, name, before_launch=None):
        row = self.resolve(name)
        if row is None:
            return False
        if before_launch:
            before_launch(row["name"])
        if os.name != "nt":
            subprocess.Popen([row["target"]])
        elif row["kind"] == "app_id":
            subprocess.Popen(["explorer.exe", "shell:AppsFolder\\" + row["target"]], creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            os.startfile(row["target"])
        self.log(f"App launch requested: {row['name']}", "green")
        return True

    def close(self, name):
        """Close visible windows for an exactly resolved app, preserving save prompts."""
        row = self.resolve(name)
        if not row:
            raise ValueError(f"No installed app matched {name}. Use its full name or a saved voice alias.")
        if normalize(row["name"]) in ("file explorer", "explorer", "windows explorer"):
            raise ValueError("Close individual Explorer windows manually; the Windows desktop shares its process.")
        if os.name != "nt":
            raise ValueError("Verified app closing is available on Windows only.")
        script = r'''
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$ErrorActionPreference = 'Stop'
$app = [Console]::In.ReadToEnd() | ConvertFrom-Json
$packaged = $app.kind -eq 'app_id' -and ([string]$app.target).Contains('!')
$target = if (-not $packaged -and $app.close_target) { [string]$app.close_target } else { [string]$app.target }
$shell = New-Object -ComObject Shell.Application
if ($app.kind -eq 'app_id' -and ($packaged -or -not $app.close_target)) {
  $item = $shell.Namespace('shell:AppsFolder').ParseName($target)
  $exe = if ($item) { [string]$item.ExtendedProperty('System.Link.TargetParsingPath') } else { '' }
  if ($target.Contains('!')) {
    $family, $id = $target.Split('!', 2)
    $package = Get-AppxPackage | Where-Object PackageFamilyName -eq $family | Select-Object -First 1
    if ($package) {
      $entry = (Get-AppxPackageManifest $package).Package.Applications.Application | Where-Object Id -eq $id | Select-Object -First 1
      if ($entry.Executable) { $exe = Join-Path $package.InstallLocation $entry.Executable }
    }
  }
} else { $exe = $target }
if ($exe -and [IO.Path]::GetExtension($exe) -eq '.lnk') { $exe = (New-Object -ComObject WScript.Shell).CreateShortcut($exe).TargetPath }
if (-not $exe -or [IO.Path]::GetExtension($exe) -ne '.exe' -or -not [IO.Path]::IsPathRooted($exe)) {
  throw 'Cannot safely identify this app executable. Add its .exe in Apps > Manage, then close by that name.'
}
$exe = [IO.Path]::GetFullPath($exe)
if ([IO.Path]::GetFileName($exe) -ieq 'explorer.exe') { throw 'The Windows desktop shares the Explorer process; close individual windows manually.' }
$matches = @(Get-Process | Where-Object { $_.MainWindowHandle -ne 0 -and $_.Path -eq $exe })
$sent = 0
foreach ($process in $matches) { if ($process.CloseMainWindow()) { $sent++ } }
# Store (UWP) apps draw inside a window owned by ApplicationFrameHost, so their own
# process has no main window. Find the frame windows hosting this app's processes.
$ids = [uint32[]]@(Get-Process | Where-Object { $_.Path -eq $exe } | ForEach-Object { $_.Id })
$hosted = $ids.Count -gt 0 -and $matches.Count -eq 0
if ($hosted) {
  Add-Type -TypeDefinition @"
using System; using System.Collections.Generic; using System.Runtime.InteropServices; using System.Text;
public static class UltronFrames {
  delegate bool EnumProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] static extern bool EnumWindows(EnumProc cb, IntPtr l);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern IntPtr FindWindowEx(IntPtr parent, IntPtr after, string cls, string title);
  [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassName(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll")] static extern bool PostMessage(IntPtr h, uint msg, IntPtr w, IntPtr l);
  public static List<IntPtr> Find(uint[] pids) {
    var found = new List<IntPtr>();
    EnumWindows((h, l) => {
      var name = new StringBuilder(64);
      GetClassName(h, name, 64);
      if (IsWindowVisible(h) && name.ToString() == "ApplicationFrameWindow") {
        IntPtr core = FindWindowEx(h, IntPtr.Zero, "Windows.UI.Core.CoreWindow", null);
        uint pid;
        if (core != IntPtr.Zero && GetWindowThreadProcessId(core, out pid) != 0 && Array.IndexOf(pids, pid) >= 0) found.Add(h);
      }
      return true;
    }, IntPtr.Zero);
    return found;
  }
  // WM_SYSCOMMAND / SC_CLOSE: the same request as clicking the window's close button.
  public static bool Close(IntPtr h) { return PostMessage(h, 0x0112, (IntPtr)0xF060, IntPtr.Zero); }
}
"@
  $frames = @([UltronFrames]::Find($ids))
  foreach ($frame in $frames) { if ([UltronFrames]::Close($frame)) { $sent++ } }
}
$found = if ($hosted) { $frames.Count } else { $matches.Count }
$remaining = 0
if ($sent) {
  $deadline = [DateTime]::UtcNow.AddSeconds(2)
  do {
    $remaining = if ($hosted) { @([UltronFrames]::Find($ids)).Count }
                 else { @(Get-Process | Where-Object { $_.MainWindowHandle -ne 0 -and $_.Path -eq $exe }).Count }
    if ($remaining -eq 0) { break }
    Start-Sleep -Milliseconds 100
  } while ([DateTime]::UtcNow -lt $deadline)
}
@{ found=$found; requested=$sent; remaining=$remaining } | ConvertTo-Json -Compress
'''
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                                input=json.dumps(row), capture_output=True, timeout=25,
                                encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise ValueError("Couldn't safely close this app. Add its executable in Apps → Manage and try that name.")
        state = json.loads(result.stdout)
        if not state["found"]:
            return f"No visible {row['name']} window is running."
        if not state["requested"]:
            return f"{row['name']} did not accept the close request."
        if state["remaining"]:
            return f"Close requested for {row['name']}; a window remains open. Check for unsaved-work prompts or other windows."
        return f"Closed {row['name']}; no visible windows remain."
