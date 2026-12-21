"""OpenHarness CLI bridge. User commands only; no generated shell or approval bypass."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading

ROOT = Path(__file__).resolve().parent
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class Harness:
    def __init__(self, config):
        self.cfg = config
        self.lock = threading.Lock()

    @property
    def project(self):
        return self.cfg.get("harness", "project", str(ROOT))

    def executable(self):
        installed = Path.home() / ".harness/bin/harness.exe"
        found = str(installed) if installed.is_file() else shutil.which("harness.exe")
        if not found:
            raise ValueError("OpenHarness is not installed. Run install_harness.ps1 in this project.")
        return found

    def run(self, *args, timeout=25):
        # A file avoids unbounded pipe buffers. Only fixed CLI verbs are exposed below.
        with tempfile.TemporaryFile() as output:
            proc = subprocess.Popen([self.executable(), *args], cwd=ROOT, stdin=subprocess.DEVNULL,
                                    stdout=output, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise ValueError("Harness timed out. A requested task may still have started. Refresh sessions before trying again.")
            output.seek(0)
            text = ANSI.sub("", output.read(200_000).decode("utf-8", "replace")).strip()
        if proc.returncode:
            raise ValueError(text[:8000] or f"Harness exited with code {proc.returncode}.")
        return text

    def run_daemon(self, *args, **options):
        """Run a command that needs the local runtime, starting it once if it is stopped."""
        try:
            return self.run(*args, **options)
        except ValueError as exc:
            if "DAEMON_UNREACHABLE" not in str(exc):
                raise
        self.run("start", timeout=45)
        return self.run(*args, **options)

    @staticmethod
    def session(value):
        value = str(value).strip()
        if not value or len(value) > 120 or value.startswith("-") or any(ord(c) < 32 for c in value):
            raise ValueError("Choose a valid Harness session name or ID.")
        return value

    @staticmethod
    def describe(data):
        if not isinstance(data, dict):
            return json.dumps(data, ensure_ascii=False)
        if data.get("ok") is False:
            raise ValueError(str(data.get("error") or "Harness refused the request."))
        lines = []
        for key, label in (("name", "Session"), ("id", "ID"), ("agent", "Agent"),
                           ("state", "State"), ("folder", "Folder"), ("effect", "Result"),
                           ("ask", "Task"), ("answer", "Answer"), ("namedState", "Notice"),
                           ("failure", "Failure")):
            value = data.get(key)
            if value:
                lines.append(f"{label}: {value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}")
        if data.get("needsPerson") or data.get("state") in ("needs-input", "held"):
            lines.append("Open the Harness terminal to answer the question or permission prompt.")
        if data.get("truncated"):
            lines.append("Answer shortened. Open the terminal for the rest.")
        return "\n".join(lines) or json.dumps(data, ensure_ascii=False, indent=2)

    def action(self, operation, payload=None):
        payload = payload or {}
        if not isinstance(payload, dict):
            return {"ok": False, "error": "Expected a Harness request object."}
        import ultron_policy
        if operation not in ("status", "sessions") and not ultron_policy.allows("harness"):
            return {"ok": False, "error": "Harness tasks need the Advanced automation access level. Change it under Computer access."}
        if not self.lock.acquire(blocking=False):
            return {"ok": False, "error": "Another Harness request is running. Wait for its result."}
        try:
            data = None
            if operation == "status":
                text = self.run("status")
            elif operation == "sessions":
                data = json.loads(self.run_daemon("ps", "--json"))
                text = json.dumps(data, ensure_ascii=False, indent=2)
            elif operation == "start":
                text = self.run("start", timeout=45)
            elif operation == "project":
                path = Path(str(payload.get("project", ""))).expanduser()
                if not path.is_absolute() or not path.is_dir():
                    raise ValueError("Enter an existing absolute project folder.")
                self.cfg.set("harness", "project", str(path.resolve()))
                text = f"Harness project: {self.project}"
            elif operation == "new":
                engine = payload.get("engine", "codex")
                mode = payload.get("mode", "ask")
                if engine not in ("codex", "claude") or mode not in ("ask", "plan"):
                    raise ValueError("Choose Codex or Claude with Ask or Plan permissions.")
                task = str(payload.get("task", "")).strip()
                if not 1 <= len(task) <= 6000 or "\x00" in task:
                    raise ValueError("Enter a task of 1 to 6000 characters.")
                path = Path(self.project).expanduser()
                if not path.is_absolute() or not path.is_dir():
                    raise ValueError("Save an existing project folder first.")
                text = self.run_daemon("new", engine, str(path.resolve()), "--mode", mode,
                                "--json", "--", task, timeout=150)
                data = json.loads(text)
                text = self.describe(data)
            elif operation in ("show", "close"):
                name = self.session(payload.get("session", ""))
                extra = ("--chars", "8000") if operation == "show" else ()
                text = self.run_daemon(operation, name, *extra, "--json")
                data = json.loads(text)
                text = self.describe(data)
            elif operation in ("login", "terminal"):
                # The person completes sign-in in a visible terminal; Ultron never reads credentials.
                subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit",
                                  "-File", str(ROOT / "harness_login.ps1"), "-Mode", "login" if operation == "login" else "tui"], cwd=ROOT,
                                 creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
                text = "Sign-in terminal opened. Finish there, then refresh Harness status." if operation == "login" else "Harness terminal opened. Select a session there to answer its permission or trust prompts."
            else:
                raise ValueError("Unknown Harness action.")
            return {"ok": True, "text": text, "data": data, "project": self.project}
        except (ValueError, OSError) as exc:
            return {"ok": False, "error": str(exc), "project": self.project}
        finally:
            self.lock.release()

    def command(self, text):
        """Deterministic typed/voice commands, kept out of the model tool loop."""
        low = text.lower().rstrip("?.! ")
        commands = {"harness status": "status", "openharness status": "status",
                    "harness sessions": "sessions", "list harness sessions": "sessions",
                    "start harness": "start", "start openharness": "start", "harness login": "login",
                    "open harness terminal": "terminal", "harness terminal": "terminal"}
        op, payload = commands.get(low), {}
        match = re.fullmatch(r"(?:set )?harness project\s+(.+)", text, re.I)
        if match:
            op, payload = "project", {"project": match[1].strip().strip('"')}
        match = re.fullmatch(r"harness (show|close)\s+(.+)", text, re.I)
        if match:
            op, payload = match[1].lower(), {"session": match[2]}
        match = re.fullmatch(r"harness (?:task|plan) (codex|claude)\s*:\s*(.+)", text, re.I | re.S)
        if match:
            op, payload = "new", {"engine": match[1].lower(), "mode": "plan" if low.startswith("harness plan ") else "ask", "task": match[2]}
        match = re.fullmatch(r"harness (?:ask|tell) (codex|claude) to\s+(.+)", text, re.I | re.S)
        if match:
            op, payload = "new", {"engine": match[1].lower(), "mode": "ask", "task": match[2]}
        if op is None:
            if low.startswith(("harness ", "openharness ")):
                return "Use Harness in the left panel, or say: harness status; harness sessions; harness show NAME. To start work, type: harness task codex: YOUR TASK"
            return None
        result = self.action(op, payload)
        if not result["ok"]:
            return "Harness: " + result["error"]
        data = result.get("data")
        if op == "sessions" and isinstance(data, dict):
            rows = data.get("harnesses", [])
            return "\n".join(f"{r.get('name', r.get('id', 'Session'))}: {r.get('state', r.get('status', 'unknown'))}" for r in rows[:40]) or "No Harness sessions. Create one in the Harness panel."
        return result["text"]
