"""
SQLite-backed registry of every fine-tune run.
Builds a personal leaderboard over time.
"""
import sqlite3
import json
import uuid
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    dataset_size INTEGER,
    task_type TEXT,
    config_json TEXT NOT NULL,
    status TEXT DEFAULT 'pending',
    -- Metrics
    train_loss_final REAL,
    eval_loss_final REAL,
    eval_loss_baseline REAL,
    improvement_pct REAL,
    -- Resources
    vram_estimated_gb REAL,
    vram_peak_gb REAL,
    training_time_sec REAL,
    -- Outputs
    adapter_path TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT,
    step INTEGER,
    train_loss REAL,
    eval_loss REAL,
    learning_rate REAL,
    vram_gb REAL,
    ts TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS vram_calibration (
    run_id TEXT PRIMARY KEY,
    estimated_gb REAL,
    actual_peak_gb REAL,
    error_gb REAL,
    config_json TEXT,
    ts TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_model ON runs(model_name);
CREATE INDEX IF NOT EXISTS idx_runs_dataset ON runs(dataset_name);
CREATE INDEX IF NOT EXISTS idx_metrics_run ON metrics(run_id);
"""


class Registry:
    def __init__(self, db_path: str = "coach.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def create_run(
        self,
        model_name: str,
        dataset_name: str,
        dataset_size: int,
        task_type: str,
        config: dict,
        vram_estimated_gb: float,
    ) -> str:
        run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        with self._conn() as c:
            c.execute(
                """INSERT INTO runs
                   (run_id, created_at, model_name, dataset_name, dataset_size,
                    task_type, config_json, vram_estimated_gb)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, datetime.now().isoformat(), model_name, dataset_name,
                 dataset_size, task_type, json.dumps(config), vram_estimated_gb),
            )
        return run_id

    def log_metric(self, run_id: str, step: int, **kwargs):
        with self._conn() as c:
            c.execute(
                """INSERT INTO metrics (run_id, step, train_loss, eval_loss,
                   learning_rate, vram_gb, ts) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (run_id, step,
                 kwargs.get("train_loss"), kwargs.get("eval_loss"),
                 kwargs.get("learning_rate"), kwargs.get("vram_gb"),
                 datetime.now().isoformat()),
            )

    def finalize_run(self, run_id: str, **kwargs):
        fields = []
        values = []
        for k, v in kwargs.items():
            fields.append(f"{k} = ?")
            values.append(v)
        values.append(run_id)
        with self._conn() as c:
            c.execute(f"UPDATE runs SET {', '.join(fields)} WHERE run_id = ?", values)

    def get_run(self, run_id: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_metrics(self, run_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM metrics WHERE run_id = ? ORDER BY step", (run_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def leaderboard(self, dataset_name: str | None = None) -> list[dict]:
        """Top runs by eval improvement, optionally filtered by dataset."""
        query = """
            SELECT run_id, model_name, dataset_name, task_type,
                   eval_loss_final, eval_loss_baseline, improvement_pct,
                   training_time_sec, vram_peak_gb, created_at
            FROM runs
            WHERE status = 'completed'
        """
        params = []
        if dataset_name:
            query += " AND dataset_name = ?"
            params.append(dataset_name)
        query += " ORDER BY improvement_pct DESC"
        with self._conn() as c:
            rows = c.execute(query, params).fetchall()
            return [dict(r) for r in rows]


if __name__ == "__main__":
    reg = Registry("/tmp/test_coach.db")
    rid = reg.create_run(
        model_name="Qwen/Qwen2.5-0.5B",
        dataset_name="job_cover_letters",
        dataset_size=150,
        task_type="instruction",
        config={"lora_rank": 16, "lr": 2e-4},
        vram_estimated_gb=1.34,
    )
    reg.log_metric(rid, step=10, train_loss=2.5, eval_loss=2.8, learning_rate=2e-4, vram_gb=1.4)
    reg.log_metric(rid, step=20, train_loss=1.8, eval_loss=2.1, learning_rate=2e-4, vram_gb=1.4)
    reg.finalize_run(rid, status="completed", train_loss_final=1.2, eval_loss_final=1.5,
                     eval_loss_baseline=3.0, improvement_pct=50.0, training_time_sec=420)
    print("Registry test OK")
    print(f"Run: {reg.get_run(rid)['run_id']}")
    print(f"Metrics: {len(reg.get_metrics(rid))} logged")
    print(f"Leaderboard: {len(reg.leaderboard())} completed runs")
