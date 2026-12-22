from __future__ import annotations

import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx


class OllamaClient:
    """Async client for Ollama's OpenAI-compatible and native endpoints with pooling, caching, and failover."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 120.0,
        unhealthy_cooldown_seconds: int = 60,
        keep_alive: str = "30m",
        models_cache_ttl: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.unhealthy_cooldown_seconds = unhealthy_cooldown_seconds
        self.keep_alive = keep_alive
        self.models_cache_ttl = models_cache_ttl
        self._unhealthy_until: Dict[str, float] = {}
        self._client = httpx.AsyncClient(timeout=timeout_seconds)
        self._models_cache: List[Dict[str, Any]] = []
        self._models_cache_at: float = 0.0

    async def aclose(self) -> None:
        await self._client.aclose()

    def is_healthy(self, model: str) -> bool:
        until = self._unhealthy_until.get(model)
        if until is None:
            return True
        if time.time() >= until:
            self._unhealthy_until.pop(model, None)
            return True
        return False

    def mark_unhealthy(self, model: str) -> None:
        self._unhealthy_until[model] = time.time() + self.unhealthy_cooldown_seconds

    async def list_models(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """Return locally pulled Ollama models via /api/tags (cached briefly)."""
        now = time.time()
        if not force_refresh and self._models_cache and (now - self._models_cache_at) < self.models_cache_ttl:
            return self._models_cache
        resp = await self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        self._models_cache = models
        self._models_cache_at = now
        return models

    async def list_running_models(self) -> List[Dict[str, Any]]:
        """Return currently loaded-in-memory Ollama models via /api/ps."""
        resp = await self._client.get(f"{self.base_url}/api/ps", timeout=5.0)
        resp.raise_for_status()
        return resp.json().get("models", [])

    async def warmup_model(self, model: str) -> None:
        """Load a model into RAM in the background so the first user prompt is fast."""
        try:
            await self._client.post(
                f"{self.base_url}/api/generate",
                json={"model": model, "prompt": "", "keep_alive": self.keep_alive},
                timeout=60.0,
            )
        except Exception:
            pass

    async def chat_completion(
        self,
        payload: Dict[str, Any],
        primary_model: str,
        fallback_model: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str, bool]:
        """Execute non-streaming /v1/chat/completions with automatic failover."""
        candidates = [primary_model]
        if fallback_model and fallback_model != primary_model:
            candidates.append(fallback_model)

        # Put healthy models first
        candidates.sort(key=lambda m: (0 if self.is_healthy(m) else 1))

        last_error: Optional[Exception] = None
        for idx, model_name in enumerate(candidates):
            req_payload = {
                **payload,
                "model": model_name,
                "stream": False,
                "keep_alive": self.keep_alive,
            }
            try:
                resp = await self._client.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=req_payload,
                )
                resp.raise_for_status()
                data = resp.json()
                fallback_used = model_name != primary_model
                return data, model_name, fallback_used
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                self.mark_unhealthy(model_name)
                if idx == len(candidates) - 1:
                    break

        raise RuntimeError(f"All Ollama candidate models failed: {last_error}")

    async def chat_completion_stream(
        self,
        payload: Dict[str, Any],
        primary_model: str,
        fallback_model: Optional[str] = None,
    ) -> Tuple[AsyncIterator[bytes], str, bool]:
        """Open a streaming /v1/chat/completions response with failover on connect/status error."""
        candidates = [primary_model]
        if fallback_model and fallback_model != primary_model:
            candidates.append(fallback_model)
        candidates.sort(key=lambda m: (0 if self.is_healthy(m) else 1))

        last_error: Optional[Exception] = None
        for model_name in candidates:
            req_payload = {
                **payload,
                "model": model_name,
                "stream": True,
                "keep_alive": self.keep_alive,
            }
            try:
                req = self._client.build_request(
                    "POST",
                    f"{self.base_url}/v1/chat/completions",
                    json=req_payload,
                )
                resp = await self._client.send(req, stream=True)
                if resp.status_code >= 400:
                    body = await resp.aread()
                    await resp.aclose()
                    raise httpx.HTTPStatusError(
                        f"Ollama error {resp.status_code}: {body.decode(errors='ignore')}",
                        request=req,
                        response=resp,
                    )

                async def byte_stream() -> AsyncIterator[bytes]:
                    try:
                        async for chunk in resp.aiter_bytes():
                            yield chunk
                    finally:
                        await resp.aclose()

                return byte_stream(), model_name, (model_name != primary_model)
            except httpx.HTTPError as exc:
                last_error = exc
                self.mark_unhealthy(model_name)

        raise RuntimeError(f"All Ollama streaming candidate models failed: {last_error}")
