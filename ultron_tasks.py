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


def digest(rows, limit=1500, questions_only=False) -> str:
    """Compress a conversation without a model call: each question with the first
    sentence of its answer. Older exchanges are dropped first when it gets long."""
    rows = [dict(r) for r in rows]
    parts = []
    for index, row in enumerate(rows):
        if row["role"] != "user":
            continue
        question = " ".join(str(row["content"]).split())[:90]
        if not question:
            continue
        gist = ""
        if not questions_only and index + 1 < len(rows) and rows[index + 1]["role"] == "assistant":
            answer = " ".join(str(rows[index + 1]["content"]).split())
            gist = re.split(r"(?<=[.!?।])\s", answer, maxsplit=1)[0][:140]
        parts.append(f"{question} — {gist}" if gist else question)
    while len(parts) > 1 and sum(len(p) + 2 for p in parts) > limit:
        parts.pop(0)
    return "; ".join(parts)[:limit]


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
                CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, created REAL NOT NULL, request TEXT NOT NULL,
                    intent TEXT NOT NULL, status TEXT NOT NULL, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL DEFAULT '',
                    created REAL NOT NULL, updated REAL NOT NULL, summary TEXT NOT NULL DEFAULT '');
                CREATE TABLE IF NOT EXISTS archive (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation INTEGER NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)
            if not any(row[1]=="presenter" for row in db.execute("PRAGMA table_info(reminders)")):
                db.execute("ALTER TABLE reminders ADD COLUMN presenter TEXT NOT NULL DEFAULT 'ultron'")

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

    def remind(self, duration, text, *, presenter="ultron"):
        seconds = duration_seconds(duration)
        text = str(text).strip()
        if not text or len(text) > 500:
            raise ValueError("Give the reminder a label of 1–500 characters.")
        with self.connect() as db:
            cur = db.execute("INSERT INTO reminders(text,due,presenter) VALUES (?,?,?)", (text, time.time() + seconds,presenter))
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

    # ── task ledger ──────────────────────────────────────────────
    def save_task(self, snapshot):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO tasks(id,created,request,intent,status,data) VALUES (?,?,?,?,?,?)",
                       (snapshot["id"], snapshot["created"], snapshot["request"][:2000], snapshot["intent"],
                        snapshot["status"], json.dumps(snapshot, ensure_ascii=False)))
            db.execute("DELETE FROM tasks WHERE id IN (SELECT id FROM tasks ORDER BY created DESC LIMIT -1 OFFSET 200)")

    def recent_tasks(self, limit=20):
        with self.connect() as db:
            return [json.loads(row["data"]) for row in
                    db.execute("SELECT data FROM tasks ORDER BY created DESC LIMIT ?", (int(limit),))]

    # ── conversations ────────────────────────────────────────────
    # `history` is always the conversation in progress (unchanged from earlier versions).
    # Finished conversations move to `archive`, where they can be searched, reopened or deleted.
    def _title(self, db):
        row = db.execute("SELECT content FROM history WHERE role='user' ORDER BY id LIMIT 1").fetchone()
        saved = db.execute("SELECT value FROM meta WHERE key='title'").fetchone()
        return (saved["value"] if saved else "") or (row["content"][:60] if row else "")

    def rename_current(self, title):
        title = str(title).strip()[:80]
        if not title:
            raise ValueError("Give the conversation a name.")
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO meta(key,value) VALUES ('title',?)", (title,))

    def new_conversation(self):
        """Archive the conversation in progress and start an empty one. Returns the archived id or None."""
        with self.connect() as db:
            rows = list(db.execute("SELECT role,content FROM history ORDER BY id"))
            if not rows:
                return None
            now = time.time()
            ident = db.execute("INSERT INTO conversations(title,created,updated,summary) VALUES (?,?,?,?)",
                               (self._title(db), now, now, digest(rows))).lastrowid
            db.executemany("INSERT INTO archive(conversation,role,content) VALUES (?,?,?)",
                           [(ident, r["role"], r["content"]) for r in rows])
            db.execute("DELETE FROM history")
            db.execute("DELETE FROM meta WHERE key='title'")
            return ident

    def conversations(self, query="", limit=50):
        query = str(query or "").strip()
        with self.connect() as db:
            if query:
                like = "%" + query.replace("%", "").replace("_", " ") + "%"
                rows = db.execute("SELECT DISTINCT c.* FROM conversations c LEFT JOIN archive a ON a.conversation=c.id "
                                  "WHERE c.title LIKE ? OR c.summary LIKE ? OR a.content LIKE ? ORDER BY c.updated DESC LIMIT ?",
                                  (like, like, like, int(limit)))
            else:
                rows = db.execute("SELECT * FROM conversations ORDER BY updated DESC LIMIT ?", (int(limit),))
            return [dict(r, messages=db.execute("SELECT count(*) FROM archive WHERE conversation=?", (r["id"],)).fetchone()[0])
                    for r in list(rows)]

    def conversation_messages(self, ident):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT role,content FROM archive WHERE conversation=? ORDER BY id", (int(ident),))]

    def rename_conversation(self, ident, title):
        title = str(title).strip()[:80]
        if not title:
            raise ValueError("Give the conversation a name.")
        with self.connect() as db:
            if not db.execute("UPDATE conversations SET title=? WHERE id=?", (title, int(ident))).rowcount:
                raise ValueError("That conversation no longer exists.")

    def delete_conversation(self, ident):
        with self.connect() as db:
            db.execute("DELETE FROM archive WHERE conversation=?", (int(ident),))
            return db.execute("DELETE FROM conversations WHERE id=?", (int(ident),)).rowcount > 0

    def open_conversation(self, ident):
        """Make an archived conversation the one in progress (the current one is archived first)."""
        messages = self.conversation_messages(ident)
        if not messages:
            raise ValueError("That conversation no longer exists.")
        with self.connect() as db:
            title = db.execute("SELECT title FROM conversations WHERE id=?", (int(ident),)).fetchone()["title"]
        self.new_conversation()
        with self.connect() as db:
            db.executemany("INSERT INTO history(role,content) VALUES (?,?)",
                           [(m["role"], m["content"]) for m in messages[-HISTORY_MESSAGES:]])
            db.execute("INSERT OR REPLACE INTO meta(key,value) VALUES ('title',?)", (title,))
            db.execute("DELETE FROM archive WHERE conversation=?", (int(ident),))
            db.execute("DELETE FROM conversations WHERE id=?", (int(ident),))
        return messages

    def recall(self, terms, limit=2, min_terms=1):
        """Exchanges from archived conversations that share the most words with `terms`.
        min_terms is how many different terms an exchange must contain to count."""
        terms = set(sorted({t.casefold() for t in terms if len(t) >= 3})[:8])
        if not terms:
            return []
        with self.connect() as db:
            rows = list(db.execute("SELECT id,conversation,role,content FROM archive ORDER BY id DESC LIMIT 4000"))
        # Match whole terms: "art" and "car" must not retrieve "cartography".
        pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(terms, key=len, reverse=True))) + r")(?!\w)")

        def passage(content):
            # Keep late matches visible instead of always sending the first 450 characters.
            match = pattern.search(content.casefold())
            if not match:
                return content[:450], set()
            start = max(0, min(match.start() - 120, len(content) - 450))
            snippet = content[start:start + 450]
            return snippet, set(pattern.findall(snippet.casefold()))

        rows.reverse()
        scored = []
        for user, answer in zip(rows, rows[1:]):
            if user["role"] != "user" or answer["role"] != "assistant" or user["conversation"] != answer["conversation"]:
                continue
            question, asked = passage(user["content"])
            reply, answered = passage(answer["content"])
            score = 2 * len(asked) + len(answered)
            if score >= 2 and len(asked | answered) >= min_terms:
                scored.append((score, user["id"], question, reply))
        selected = {}
        for row in sorted(scored, reverse=True):
            if len(selected) >= limit:
                break
            selected.setdefault(row[2:], row)
        return [(q, a) for _, _, q, a in sorted(selected.values(), key=lambda row: row[1])]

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
