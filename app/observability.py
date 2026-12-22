from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class ObservabilityStore:
    """SQLite-backed request and routing decision logger."""

    def __init__(self, db_path: str | Path = "router_logs.db") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    session_id TEXT,
                    prompt_preview TEXT NOT NULL,
                    selected_route TEXT NOT NULL,
                    selected_model TEXT NOT NULL,
                    routing_reason TEXT NOT NULL,
                    similarity_scores TEXT NOT NULL,
                    routing_latency_ms REAL NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    cache_hit INTEGER DEFAULT 0,
                    fallback_used INTEGER DEFAULT 0,
                    status TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_request(
        self,
        *,
        session_id: Optional[str],
        prompt_preview: str,
        selected_route: str,
        selected_model: str,
        routing_reason: str,
        similarity_scores: Dict[str, float],
        routing_latency_ms: float,
        total_latency_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cache_hit: bool = False,
        fallback_used: bool = False,
        status: str = "ok",
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO request_logs (
                    created_at, session_id, prompt_preview, selected_route,
                    selected_model, routing_reason, similarity_scores,
                    routing_latency_ms, total_latency_ms, prompt_tokens,
                    completion_tokens, cache_hit, fallback_used, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    session_id,
                    prompt_preview[:200],
                    selected_route,
                    selected_model,
                    routing_reason,
                    json.dumps(similarity_scores),
                    round(routing_latency_ms, 2),
                    round(total_latency_ms, 2),
                    prompt_tokens,
                    completion_tokens,
                    int(cache_hit),
                    int(fallback_used),
                    status,
                ),
            )
            conn.commit()

    def get_stats(self, limit: int = 25) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            total_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    SUM(cache_hit) AS cache_hits,
                    SUM(fallback_used) AS fallbacks,
                    AVG(routing_latency_ms) AS avg_routing_ms,
                    AVG(total_latency_ms) AS avg_total_ms,
                    SUM(prompt_tokens) AS total_prompt_tokens,
                    SUM(completion_tokens) AS total_completion_tokens
                FROM request_logs
                """
            ).fetchone()

            by_model_rows = conn.execute(
                """
                SELECT selected_model, selected_route, COUNT(*) AS count
                FROM request_logs
                GROUP BY selected_model, selected_route
                ORDER BY count DESC
                """
            ).fetchall()

            recent_rows = conn.execute(
                """
                SELECT id, created_at, session_id, prompt_preview, selected_route,
                       selected_model, routing_reason, similarity_scores,
                       routing_latency_ms, total_latency_ms, prompt_tokens,
                       completion_tokens, cache_hit, fallback_used, status
                FROM request_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        recent = []
        for row in recent_rows:
            item = dict(row)
            item["similarity_scores"] = json.loads(item["similarity_scores"])
            item["cache_hit"] = bool(item["cache_hit"])
            item["fallback_used"] = bool(item["fallback_used"])
            recent.append(item)

        return {
            "summary": {
                "total_requests": total_row["total_requests"] or 0,
                "cache_hits": total_row["cache_hits"] or 0,
                "fallbacks": total_row["fallbacks"] or 0,
                "avg_routing_ms": round(total_row["avg_routing_ms"] or 0.0, 2),
                "avg_total_ms": round(total_row["avg_total_ms"] or 0.0, 2),
                "total_prompt_tokens": total_row["total_prompt_tokens"] or 0,
                "total_completion_tokens": total_row["total_completion_tokens"] or 0,
            },
            "distribution": [dict(r) for r in by_model_rows],
            "recent": recent,
        }
