"""Persistent personal data and explicit, allowlisted routines (stdlib only)."""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
import datetime as dt
from contextlib import closing, contextmanager

HISTORY_MESSAGES = 400  # 200 exchanges on disk, with a smaller prompt window.


def duration_seconds(text: str) -> float:
    """Parse '1 hour 20 min', rejecting unconsumed text and zero/huge values."""
    units = {"s": 1, "sec": 1, "second": 1, "m": 60, "min": 60,
             "minute": 60, "h": 3600, "hr": 3600, "hour": 3600, "day": 86400}
    pattern = r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?)\b"
    total = 0.0
    def add(m):
        nonlocal total
        total += float(m[1]) * units[m[2].rstrip("s") or "s"]
        return " "
    rest = re.sub(pattern, add, text.lower())
    if rest.replace("and", "").strip(" ,") or not math.isfinite(total) or not 1 <= total <= 366 * 86400:
        raise ValueError("Use a duration such as 20 minutes or 1 hour 30 minutes (up to 366 days).")
    return total


def next_run(kind, value, now=None):
    now = time.time() if now is None else now
    if kind == "interval":
        seconds = duration_seconds(value)
        if seconds < 60:
            raise ValueError("Recurring routines need an interval of at least 1 minute.")
        return now + seconds
    if kind == "daily":
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError("Daily time must be HH:MM, e.g. 09:00 (Windows local time).")
        hour, minute = map(int, value.split(":"))
        due = dt.datetime.fromtimestamp(now).replace(hour=hour, minute=minute, second=0, microsecond=0)
        if due.timestamp() <= now:
            due += dt.timedelta(days=1)
        return due.timestamp()
    if kind == "cron":
        from croniter import croniter
        if len(value.split()) != 5 or not croniter.is_valid(value):
            raise ValueError("Use a five-field cron expression, e.g. 0 9 * * 1-5.")
        return croniter(value, dt.datetime.fromtimestamp(now), max_years_between_matches=2).get_next(dt.datetime).timestamp()
    raise ValueError("Schedule type must be interval, daily, or cron.")


class PersonalData:
    def __init__(self, path=None):
        self.path = path or os.path.join(os.path.dirname(__file__), "data", "ultron.sqlite3")
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL UNIQUE);
                CREATE TABLE IF NOT EXISTS reminders (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL, due REAL NOT NULL, status TEXT NOT NULL DEFAULT 'pending');
                CREATE TABLE IF NOT EXISTS routines (name TEXT PRIMARY KEY, steps TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL, content TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS schedules (id INTEGER PRIMARY KEY AUTOINCREMENT, routine TEXT NOT NULL,
                    kind TEXT NOT NULL, value TEXT NOT NULL, next_run REAL NOT NULL, enabled INTEGER NOT NULL DEFAULT 1,
                    last_started REAL, last_status TEXT NOT NULL DEFAULT 'pending', last_result TEXT NOT NULL DEFAULT '');
            """)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    def snapshot(self):
        with self.connect() as db:
            return {
                "facts": [dict(x) for x in db.execute("SELECT * FROM facts ORDER BY id")],
                "reminders": [dict(x) for x in db.execute("SELECT * FROM reminders WHERE status='pending' ORDER BY due")],
                "routines": [{"name": x["name"], "steps": json.loads(x["steps"])}
                             for x in db.execute("SELECT * FROM routines ORDER BY name")],
                "schedules": [dict(x) for x in db.execute("SELECT * FROM schedules ORDER BY next_run")],
            }

    def remember(self, text):
        text = str(text).strip()
        if not text or len(text) > 1000:
            raise ValueError("Memory must contain 1–1,000 characters.")
        with self.connect() as db:
            if db.execute("SELECT count(*) FROM facts").fetchone()[0] >= 100:
                raise ValueError("Memory is full (100 facts). Remove a fact first.")
            db.execute("INSERT OR IGNORE INTO facts(text) VALUES (?)", (text,))

    def forget(self, ident):
        with self.connect() as db:
            return db.execute("DELETE FROM facts WHERE id=?", (int(ident),)).rowcount > 0

    def edit_memory(self, ident, text):
        text = str(text).strip()
        if not text or len(text) > 1000:
            raise ValueError("Memory must contain 1–1,000 characters.")
        with self.connect() as db:
            if not db.execute("UPDATE facts SET text=? WHERE id=?", (text, int(ident))).rowcount:
                raise ValueError("That memory no longer exists.")

    def remind(self, duration, text):
        seconds = duration_seconds(duration)
        text = str(text).strip()
        if not text or len(text) > 500:
            raise ValueError("Give the reminder a label of 1–500 characters.")
        with self.connect() as db:
            cur = db.execute("INSERT INTO reminders(text,due) VALUES (?,?)", (text, time.time() + seconds))
            return cur.lastrowid

    def cancel_reminder(self, ident):
        with self.connect() as db:
            return db.execute("UPDATE reminders SET status='cancelled' WHERE id=? AND status='pending'", (int(ident),)).rowcount > 0

    def fire_due(self, notify):
        # BEGIN IMMEDIATE keeps a second Ultron instance from delivering the same item.
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = list(db.execute("SELECT * FROM reminders WHERE status='pending' AND due<=?", (time.time(),)))
            for row in rows:
                notify(dict(row))
                db.execute("UPDATE reminders SET status='done' WHERE id=?", (row["id"],))
            return bool(rows)

    def save_history(self, messages):
        with self.connect() as db:
            db.execute("DELETE FROM history")
            db.executemany("INSERT INTO history(role,content) VALUES (?,?)",
                           [(m["role"], m["content"]) for m in messages[-HISTORY_MESSAGES:]])

    def append_turn(self, text, reply):
        with self.connect() as db:
            db.executemany("INSERT INTO history(role,content) VALUES (?,?)",
                           [("user", text), ("assistant", reply)])
            db.execute("DELETE FROM history WHERE id IN "
                       "(SELECT id FROM history ORDER BY id DESC LIMIT -1 OFFSET ?)", (HISTORY_MESSAGES,))

    def load_history(self):
        with self.connect() as db:
            return [dict(x) for x in db.execute("SELECT role,content FROM history ORDER BY id")]

    def save_routine(self, name, steps, apps):
        name = str(name).strip().lower()
        if not re.fullmatch(r"[\w][\w -]{0,59}", name):
            raise ValueError("Routine names need 1–60 letters, numbers, spaces, or hyphens.")
        if isinstance(steps, str):
            steps = [s.strip() for s in steps.splitlines() if s.strip()]
        if not isinstance(steps, list) or not 1 <= len(steps) <= 12:
            raise ValueError("Add 1–12 steps, one per line.")
        for step in steps:
            if not isinstance(step, str) or len(step) > 1000:
                raise ValueError("Each step must be text of at most 1,000 characters.")
            kind, _, arg = step.partition(":")
            arg = arg.strip()
            if kind == "app" and (apps(arg) if callable(apps) else arg.lower() in apps):
                continue
            if kind == "open":
                from urllib.parse import urlsplit
                url = urlsplit(arg)
                if url.scheme in ("https", "http") and url.hostname and not url.username:
                    continue
            if kind == "search" and arg:
                continue
            if kind == "timer":
                duration_seconds(arg)
                continue
            raise ValueError("Steps: app:vs code, open:https://github.com, search:topic, timer:25 minutes. Apps must be supported.")
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO routines(name,steps) VALUES (?,?)", (name, json.dumps(steps)))

    def delete_routine(self, name):
        with self.connect() as db:
            db.execute("UPDATE schedules SET enabled=0,last_status='routine deleted' WHERE routine=?", (str(name).strip().lower(),))
            return db.execute("DELETE FROM routines WHERE name=?", (str(name).strip().lower(),)).rowcount > 0

    def schedule(self, routine, kind, value):
        routine, value = str(routine).strip().lower(), str(value).strip()
        due = next_run(kind, value)
        with self.connect() as db:
            if not db.execute("SELECT 1 FROM routines WHERE name=?", (routine,)).fetchone():
                raise ValueError("Save the routine before scheduling it.")
            if db.execute("SELECT count(*) FROM schedules").fetchone()[0] >= 50:
                raise ValueError("Schedule limit reached. Delete an old schedule first.")
            return db.execute("INSERT INTO schedules(routine,kind,value,next_run) VALUES (?,?,?,?)",
                              (routine, kind, value, due)).lastrowid

    def update_schedule(self, ident, enabled):
        with self.connect() as db:
            row = db.execute("SELECT * FROM schedules WHERE id=?", (int(ident),)).fetchone()
            if not row:
                raise ValueError("Schedule not found.")
            if enabled and not db.execute("SELECT 1 FROM routines WHERE name=?", (row["routine"],)).fetchone():
                raise ValueError("The routine no longer exists.")
            due = next_run(row["kind"], row["value"]) if enabled else row["next_run"]
            db.execute("UPDATE schedules SET enabled=?,next_run=? WHERE id=?", (bool(enabled), due, int(ident)))

    def delete_schedule(self, ident):
        with self.connect() as db:
            db.execute("DELETE FROM schedules WHERE id=?", (int(ident),))

    def claim_schedule(self, now=None):
        now = time.time() if now is None else now
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM schedules WHERE enabled=1 AND next_run<=? ORDER BY next_run LIMIT 1", (now,)).fetchone()
            if not row:
                return None
            # Advance before side effects: no replay of a claimed run after a crash.
            # Missed intervals coalesce into one run, rather than a burst on startup.
            db.execute("UPDATE schedules SET next_run=?,last_started=?,last_status='started',last_result='' WHERE id=?",
                       (next_run(row["kind"], row["value"], now), now, row["id"]))
            return {**dict(row), "last_started": now}

    def finish_schedule(self, row, result):
        status = "done" if result.startswith("Ran ") else "error"
        with self.connect() as db:
            db.execute("UPDATE schedules SET last_status=?,last_result=? WHERE id=? AND last_started=?",
                       (status, result[:1000], row["id"], row["last_started"]))

    def run_routine(self, name, actions, cancel=None):
        with self.connect() as db:
            row = db.execute("SELECT steps FROM routines WHERE name=?", (name.strip().lower(),)).fetchone()
        if not row:
            return "No routine by that name. Create it in the Personal panel first."
        completed = 0
        for step in json.loads(row["steps"]):
            if cancel is not None and cancel.is_set():
                return f"Routine stopped after {completed} steps."
            kind, _, arg = step.partition(":")
            arg = arg.strip()
            try:
                if kind == "timer":
                    self.remind(arg, f"{name} timer")
                elif kind == "app":
                    if not actions.app(arg):
                        raise ValueError(f"Unsupported app: {arg}")
                elif kind == "open":
                    actions.open_url(arg)
                elif kind == "search":
                    actions.search(arg)
                completed += 1
            except Exception as e:
                return f"Routine stopped at step {completed + 1}: {e}"
        return f"Ran {name}: {completed} steps completed."
