from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class CacheEntry:
    prompt: str
    embedding: np.ndarray
    model: str
    response_payload: Dict[str, Any]
    created_at: float


class SemanticCache:
    """In-memory cosine-similarity cache for non-streaming chat responses."""

    def __init__(self, similarity_threshold: float = 0.95, max_entries: int = 500) -> None:
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self._entries: List[CacheEntry] = []

    def lookup(self, query_vec: np.ndarray) -> Optional[CacheEntry]:
        """Return the best matching cached entry if similarity meets threshold."""
        if not self._entries:
            return None

        best_entry: Optional[CacheEntry] = None
        best_score = -1.0
        for entry in self._entries:
            score = float(np.dot(query_vec, entry.embedding))
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None and best_score >= self.similarity_threshold:
            return best_entry
        return None

    def store(
        self,
        prompt: str,
        embedding: np.ndarray,
        model: str,
        response_payload: Dict[str, Any],
    ) -> None:
        """Store a response in the semantic cache, evicting oldest if full."""
        if len(self._entries) >= self.max_entries:
            self._entries.pop(0)
        self._entries.append(
            CacheEntry(
                prompt=prompt,
                embedding=embedding,
                model=model,
                response_payload=response_payload,
                created_at=time.time(),
            )
        )

    def clear(self) -> None:
        self._entries.clear()

    def size(self) -> int:
        return len(self._entries)
