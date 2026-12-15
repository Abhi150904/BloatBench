import json
import sqlite3

from bloatbench.config import cost

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_calls (
    key TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    provider TEXT NOT NULL,
    request TEXT NOT NULL,
    response TEXT NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,  -- can exceed prompt + completion: Gemini adds hidden thinking
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    task TEXT NOT NULL,
    language TEXT NOT NULL,
    agent TEXT NOT NULL,
    model TEXT NOT NULL,
    attempt INTEGER,  -- NULL in rows logged before attempts were recorded
    turns INTEGER,
    tokens INTEGER,
    cost REAL,
    passed INTEGER,
    finished INTEGER,  -- 1: agent said it was done, 0: stopped early, NULL: unknown
    invalid_tool_calls INTEGER,
    test_output TEXT,  -- the end of the hidden tests' output
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS scores (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    name TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (run_id, name)
);
CREATE TABLE IF NOT EXISTS run_files (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    path TEXT NOT NULL,
    text TEXT NOT NULL,
    removable TEXT,  -- JSON lists of line numbers, set by scoring
    unrequested TEXT,
    PRIMARY KEY (run_id, path)
);
"""
# Created after the column migration: older dbs have no attempt column until then.
INDEXES = """
CREATE UNIQUE INDEX IF NOT EXISTS runs_attempt ON runs (task, language, agent, model, attempt);
"""


class Cache:
    """SQLite store for API calls, runs, their files and scores. Every write commits at once."""

    def __init__(self, path: str):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._add_missing_columns()
        self.db.executescript(INDEXES)

    def _add_missing_columns(self) -> None:
        """Bring tables from an older bloatbench.db up to SCHEMA."""
        # SQLite can only add nullable columns without constraints; that is all we ever add.
        want = sqlite3.connect(":memory:")
        want.executescript(SCHEMA)
        tables = [t for (t,) in want.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        with self.db:
            for table in tables:
                have = {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}
                for _, column, type_, *_ in want.execute(f"PRAGMA table_info({table})"):
                    if column not in have:
                        self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {type_}")
        want.close()

    def get_call(self, key: str) -> dict | None:
        row = self.db.execute("SELECT response FROM api_calls WHERE key = ?", (key,)).fetchone()
        return json.loads(row["response"]) if row else None

    def put_call(
        self, key: str, namespace: str, provider: str, request: dict, response: dict
    ) -> None:
        usage = response.get("usage") or {}  # some providers omit usage
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO api_calls (key, namespace, provider, request, response,"
                " prompt_tokens, completion_tokens, total_tokens) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    namespace,
                    provider,
                    json.dumps(request),
                    json.dumps(response),
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                    usage.get("total_tokens"),
                ),
            )

    def add_run(
        self,
        task: str,
        language: str,
        agent: str,
        model: str,
        turns: int,
        tokens: int,
        cost: float | None,
        passed: bool,
        finished: bool | None = None,
        invalid_tool_calls: int = 0,
        attempt: int | None = None,
        test_output: str | None = None,
    ) -> int:
        with self.db:
            cur = self.db.execute(
                "INSERT INTO runs (task, language, agent, model, turns, tokens, cost, passed,"
                " finished, invalid_tool_calls, attempt, test_output)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    task,
                    language,
                    agent,
                    model,
                    turns,
                    tokens,
                    cost,
                    passed,
                    finished,
                    invalid_tool_calls,
                    attempt,
                    test_output,
                ),
            )
        return cur.lastrowid

    def set_result(self, run_id: int, passed: bool, test_output: str) -> None:
        """Record a new hidden-test result for a run, e.g. after the hidden tests changed."""
        with self.db:
            self.db.execute(
                "UPDATE runs SET passed = ?, test_output = ? WHERE id = ?",
                (passed, test_output, run_id),
            )

    def add_files(self, run_id: int, files: dict[str, str]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT INTO run_files (run_id, path, text) VALUES (?, ?, ?)",
                [(run_id, path, text) for path, text in files.items()],
            )

    def files(self, run_id: int) -> dict[str, str]:
        rows = self.db.execute("SELECT path, text FROM run_files WHERE run_id = ?", (run_id,))
        return {r["path"]: r["text"] for r in rows}

    def marked_lines(self, run_id: int, mark: str) -> dict[str, list[int]]:
        """Line numbers per file that scoring marked "removable" or "unrequested"."""
        assert mark in ("removable", "unrequested")  # it goes into the SQL as a column name
        rows = self.db.execute(
            f"SELECT path, {mark} FROM run_files WHERE run_id = ? AND {mark} IS NOT NULL",
            (run_id,),
        )
        return {r["path"]: json.loads(r[mark]) for r in rows}

    def set_scores(
        self,
        run_id: int,
        scores: dict[str, float],
        removable: dict[str, list[int]],
        unrequested: dict[str, list[int]] | None = None,
    ) -> None:
        """Save a run's scores and marked line numbers, replacing any earlier ones."""
        with self.db:
            self.db.execute("DELETE FROM scores WHERE run_id = ?", (run_id,))
            self.db.executemany(
                "INSERT INTO scores (run_id, name, value) VALUES (?, ?, ?)",
                [(run_id, name, value) for name, value in scores.items()],
            )
            self.db.execute(
                "UPDATE run_files SET removable = NULL, unrequested = NULL WHERE run_id = ?",
                (run_id,),
            )
            for mark, marked in (("removable", removable), ("unrequested", unrequested or {})):
                self.db.executemany(
                    f"UPDATE run_files SET {mark} = ? WHERE run_id = ? AND path = ?",
                    [(json.dumps(lines), run_id, path) for path, lines in marked.items()],
                )

    def call_cost(self, namespace: str, model: str) -> float | None:
        """USD for the calls saved in `namespace`; None without calls or a price."""
        rows = self.db.execute(
            "SELECT provider, SUM(prompt_tokens), SUM(total_tokens) FROM api_calls"
            " WHERE namespace = ? GROUP BY provider",
            (namespace,),
        )
        # As in the agent loop: everything beyond the input is billed as output.
        costs = [cost(provider, model, p or 0, (t or 0) - (p or 0)) for provider, p, t in rows]
        return None if not costs or None in costs else sum(costs)

    def set_cost(self, run_id: int, usd: float | None) -> None:
        with self.db:
            self.db.execute("UPDATE runs SET cost = ? WHERE id = ?", (usd, run_id))

    def find_run(
        self, task: str, language: str, agent: str, model: str, attempt: int
    ) -> dict | None:
        rows = self.db.execute(
            "SELECT * FROM runs WHERE task = ? AND language = ? AND agent = ? AND model = ?"
            " AND attempt = ?",
            (task, language, agent, model, attempt),
        )
        return next(iter(self._with_scores(rows)), None)

    def runs(self) -> list[dict]:
        return self._with_scores(self.db.execute("SELECT * FROM runs ORDER BY id"))

    def _with_scores(self, rows) -> list[dict]:
        runs = [dict(r) for r in rows]
        for run in runs:
            rows = self.db.execute("SELECT name, value FROM scores WHERE run_id = ?", (run["id"],))
            run["scores"] = {r["name"]: r["value"] for r in rows}
        return runs
