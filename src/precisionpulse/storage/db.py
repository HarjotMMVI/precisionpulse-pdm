"""SQLite persistence layer for telemetry predictions and maintenance alert audit trails."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from precisionpulse.config import DB_PATH


class TelemetryStore:
    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    machine_id TEXT NOT NULL,
                    asset_class TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    score REAL NOT NULL,
                    summary TEXT NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_event(
        self,
        machine_id: str,
        asset_class: str,
        severity: str,
        score: float,
        summary: str,
        details: dict[str, Any],
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (ts_utc, machine_id, asset_class, severity, score, summary, details_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, machine_id, asset_class, severity, float(score), summary, json.dumps(details)),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_events(self, machine_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        query = "SELECT * FROM alerts"
        params: list[Any] = []
        if machine_id:
            query += " WHERE machine_id = ?"
            params.append(machine_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with closing(self._connect()) as conn:
            rows = conn.execute(query, params).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["details"] = json.loads(item.pop("details_json"))
            results.append(item)
        return results
