from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app


class FakeEmbedder:
    """Deterministic keyword-based embedder for fast, offline unit tests."""

    def _vec(self, text: str) -> np.ndarray:
        t = text.lower()
        # 3D unit-ish feature space: [fast/chat, coding, reasoning]
        v = np.array([0.1, 0.1, 0.1], dtype=np.float32)
        if any(k in t for k in ("hi", "hello", "summarize", "translate", "capital", "breakfast")):
            v[0] += 1.0
        if any(k in t for k in ("python", "script", "typescript", "sql", "api", "rust", "docker", "bug", "pytest")):
            v[1] += 1.0
        if any(k in t for k in ("prove", "irrational", "probability", "microservices", "complexity", "distributed")):
            v[2] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def encode(self, sentences: Any, normalize_embeddings: bool = True) -> np.ndarray:
        if isinstance(sentences, str):
            return self._vec(sentences)
        return np.stack([self._vec(s) for s in sentences])


class FakeOllamaClient:
    """Mock OllamaClient that records calls and simulates failover."""

    def __init__(self, fail_models: Optional[set[str]] = None) -> None:
        self.fail_models = fail_models or set()
        self.calls: List[str] = []

    async def list_models(self) -> List[Dict[str, Any]]:
        return [
            {"name": "qwen3:4b"},
            {"name": "qwen2.5-coder:7b"},
            {"name": "deepseek-r1:8b"},
            {"name": "minicpm-v:latest"},
        ]

    async def list_running_models(self) -> List[Dict[str, Any]]:
        return [{"name": "qwen3:4b"}]

    async def chat_completion(
        self,
        payload: Dict[str, Any],
        primary_model: str,
        fallback_model: Optional[str] = None,
    ):
        self.calls.append(primary_model)
        if primary_model in self.fail_models and fallback_model:
            self.calls.append(fallback_model)
            used = fallback_model
            fallback_used = True
        else:
            used = primary_model
            fallback_used = False

        return (
            {
                "id": "chatcmpl-test",
                "object": "chat.completions",
                "model": used,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"Reply from {used}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            },
            used,
            fallback_used,
        )


def test_route_selection_and_scores(tmp_path):
    app = create_app(
        "routes.yaml",
        embedder=FakeEmbedder(),
        ollama_client=FakeOllamaClient(),
        db_path=tmp_path / "test.db",
    )
    with TestClient(app) as client:
        res_fast = client.post("/route", json={"prompt": "Hello, translate this to Hindi"})
        assert res_fast.status_code == 200
        assert res_fast.json()["selected_route"] == "fast_tier"
        assert res_fast.json()["selected_model"] == "qwen3:4b"

        res_code = client.post("/route", json={"prompt": "Write a Python script and optimize SQL"})
        assert res_code.status_code == 200
        assert res_code.json()["selected_route"] == "coding_tier"
        assert res_code.json()["selected_model"] == "qwen2.5-coder:7b"


def test_chat_completions_cache_and_headers(tmp_path):
    fake_ollama = FakeOllamaClient()
    app = create_app(
        "routes.yaml",
        embedder=FakeEmbedder(),
        ollama_client=fake_ollama,
        db_path=tmp_path / "test.db",
    )
    with TestClient(app) as client:
        payload = {"model": "auto", "messages": [{"role": "user", "content": "Hi, how are you?"}]}
        r1 = client.post("/v1/chat/completions", json=payload)
        assert r1.status_code == 200
        assert r1.headers["x-routed-model"] == "qwen3:4b"
        assert r1.headers["x-cache-hit"] == "false"
        assert len(fake_ollama.calls) == 1

        # Second identical request should hit the semantic cache
        r2 = client.post("/v1/chat/completions", json=payload)
        assert r2.status_code == 200
        assert r2.headers["x-cache-hit"] == "true"
        assert len(fake_ollama.calls) == 1


def test_vision_hard_filter_and_failover(tmp_path):
    fake_ollama = FakeOllamaClient(fail_models={"minicpm-v:latest"})
    app = create_app(
        "routes.yaml",
        embedder=FakeEmbedder(),
        ollama_client=fake_ollama,
        db_path=tmp_path / "test.db",
    )
    with TestClient(app) as client:
        payload = {
            "model": "auto",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hi, what is in this image?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    ],
                }
            ],
        }
        r = client.post("/v1/chat/completions", json=payload)
        assert r.status_code == 200
        # Vision filter picks minicpm-v:latest, which fails and falls back to qwen3:4b
        assert r.headers["x-routed-model"] == "qwen3:4b"
        assert r.headers["x-fallback-used"] == "true"


def test_session_affinity_and_models_endpoint(tmp_path):
    app = create_app(
        "routes.yaml",
        embedder=FakeEmbedder(),
        ollama_client=FakeOllamaClient(),
        db_path=tmp_path / "test.db",
    )
    with TestClient(app) as client:
        models_resp = client.get("/v1/models")
        assert models_resp.status_code == 200
        ids = [m["id"] for m in models_resp.json()["data"]]
        assert "auto" in ids
        assert "qwen3:4b" in ids

        # Turn 1: coding prompt -> coding_tier (gemma4:26b)
        r1 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "sess-1"},
            json={"model": "auto", "messages": [{"role": "user", "content": "Write a Python script"}]},
        )
        assert r1.status_code == 200
        assert r1.headers["x-routed-tier"] == "coding_tier"

        # Turn 2: simple follow-up in same session -> stays on coding_tier via session affinity
        r2 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "sess-1"},
            json={
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "Write a Python script"},
                    {"role": "assistant", "content": "Here is the script."},
                    {"role": "user", "content": "Summarize what it does"},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["x-routed-tier"] == "coding_tier"
        assert "session_affinity" in r2.headers["x-routing-reason"]

