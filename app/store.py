"""Session state: every upload and step output is a named artifact that later steps and requests can use."""
import sqlite3
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id), prompt TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'running', plan TEXT, error TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS artifacts (
  session_id TEXT NOT NULL REFERENCES sessions(id), name TEXT NOT NULL, run_id INTEGER NOT NULL REFERENCES runs(id),
  kind TEXT NOT NULL CHECK (kind IN ('text', 'image')), description TEXT NOT NULL, text TEXT,
  PRIMARY KEY (session_id, name));
"""


class Store:
    def __init__(self, folder: Path):
        self.images = folder / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(folder / "sessions.db", check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.execute("UPDATE runs SET status='failed', error='server restarted' WHERE status='running'")

    def new_session(self) -> str:
        sid = uuid.uuid4().hex
        self.db.execute("INSERT INTO sessions (id) VALUES (?)", (sid,))
        return sid

    def has_session(self, sid: str) -> bool:
        return self.db.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone() is not None

    def new_run(self, sid: str, prompt: str) -> int:
        return self.db.execute("INSERT INTO runs (session_id, prompt) VALUES (?, ?)", (sid, prompt)).lastrowid

    def set_plan(self, run_id: int, plan: str) -> None:
        self.db.execute("UPDATE runs SET plan=? WHERE id=?", (plan, run_id))

    def finish_run(self, run_id: int, error: str | None = None) -> None:
        self.db.execute("UPDATE runs SET status=?, error=? WHERE id=?",
                        ("failed" if error else "done", error, run_id))

    def runs(self, sid: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM runs WHERE session_id=? ORDER BY id", (sid,))]

    def add_artifact(self, sid: str, run_id: int, description: str, content: str | bytes) -> dict:
        """Text is stored in the database, image bytes on disk. Callers hold the pipeline lock."""
        n = self.db.execute("SELECT COUNT(*) FROM artifacts WHERE session_id=?", (sid,)).fetchone()[0] + 1
        name = f"a{n}"
        is_image = isinstance(content, bytes)
        if is_image:
            self.image_path(sid, name).write_bytes(content)
        self.db.execute("INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?)",
                        (sid, name, run_id, "image" if is_image else "text", description, None if is_image else content))
        return self.artifact(sid, name)

    def artifact(self, sid: str, name: str) -> dict | None:
        r = self.db.execute("SELECT * FROM artifacts WHERE session_id=? AND name=?", (sid, name)).fetchone()
        return dict(r) if r else None

    def artifacts(self, sid: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM artifacts WHERE session_id=? ORDER BY rowid", (sid,))]

    def image_path(self, sid: str, name: str) -> Path:
        return self.images / f"{sid}-{name}.png"
