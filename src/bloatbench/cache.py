import json
import sqlite3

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
    turns INTEGER,
    tokens INTEGER,
    cost REAL,
    passed INTEGER,
    finished INTEGER,  -- 1: agent said it was done, 0: hit the turn limit, NULL: unknown
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS scores (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    name TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (run_id, name)
);
"""


class Cache:
    """SQLite store for API calls, runs and scores. Every write commits at once."""

    def __init__(self, path: str):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._add_missing_columns()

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
        cost: float,
        passed: bool,
        finished: bool | None = None,
    ) -> int:
        with self.db:
            cur = self.db.execute(
                "INSERT INTO runs (task, language, agent, model, turns, tokens, cost, passed,"
                " finished) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (task, language, agent, model, turns, tokens, cost, passed, finished),
            )
        return cur.lastrowid

    def add_scores(self, run_id: int, scores: dict[str, float]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO scores (run_id, name, value) VALUES (?, ?, ?)",
                [(run_id, name, value) for name, value in scores.items()],
            )

    def runs(self) -> list[dict]:
        runs = [dict(r) for r in self.db.execute("SELECT * FROM runs ORDER BY id")]
        for run in runs:
            rows = self.db.execute("SELECT name, value FROM scores WHERE run_id = ?", (run["id"],))
            run["scores"] = {r["name"]: r["value"] for r in rows}
        return runs
