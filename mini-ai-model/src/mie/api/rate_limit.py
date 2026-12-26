"""A rolling inference budget shared by workers on one Mini host."""
from __future__ import annotations

import math
import sqlite3
import time
from contextlib import closing
from pathlib import Path


class InferenceBudget:
    def __init__(self, path: Path, limit: int):
        self.path = path
        self.limit = limit

    def initialize(self) -> None:
        with closing(sqlite3.connect(self.path, timeout=2)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS inference_requests (requested_at REAL NOT NULL)")
            connection.execute("CREATE INDEX IF NOT EXISTS inference_requests_time ON inference_requests (requested_at)")

    def check(self) -> None:
        with closing(sqlite3.connect(self.path, timeout=1)) as connection:
            connection.execute("SELECT 1 FROM inference_requests LIMIT 1").fetchone()

    def reserve(self, now: float | None = None) -> int | None:
        """Reserve a slot or return the minimum seconds until a slot opens."""
        with closing(sqlite3.connect(self.path, timeout=1)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            current = time.time() if now is None else now
            connection.execute("DELETE FROM inference_requests WHERE requested_at <= ?", (current - 60,))
            count, oldest = connection.execute(
                "SELECT COUNT(*), MIN(requested_at) FROM inference_requests",
            ).fetchone()
            if count >= self.limit:
                return max(1, math.ceil(oldest + 60 - current))
            connection.execute("INSERT INTO inference_requests (requested_at) VALUES (?)", (current,))
        return None
