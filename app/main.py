from __future__ import annotations

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.cache import SemanticCache
from app.config import AppConfig, load_config
from app.observability import ObservabilityStore
from app.ollama_client import OllamaClient
from app.router import Embedder, SemanticRouter, extract_prompt_text


class RouteTestRequest(BaseModel):
    prompt: Optional[str] = None
    messages: Optional[List[Dict[str, Any]]] = None
    session_id: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: List[Dict[str, Any]]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    tools: Optional[List[Any]] = None

    model_config = {"extra": "allow"}


def create_app(
    config_path: str | Path = "routes.yaml",
    *,
    embedder: Optional[Embedder] = None,
    ollama_client: Optional[OllamaClient] = None,
    db_path: str | Path = "router_logs.db",
) -> FastAPI:
    """Create and configure the FastAPI AI Auto-Router application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg: AppConfig = load_config(config_path)
        app.state.config = cfg
        app.state.router = SemanticRouter(cfg, embedder=embedder)
        app.state.ollama = ollama_client or OllamaClient(
            base_url=cfg.ollama.base_url,
            timeout_seconds=cfg.ollama.timeout_seconds,
            unhealthy_cooldown_seconds=cfg.ollama.unhealthy_cooldown_seconds,
            keep_alive=cfg.ollama.keep_alive,
        )
        app.state.cache = SemanticCache(
            similarity_threshold=cfg.routing.cache_similarity_threshold,
            max_entries=cfg.routing.cache_max_entries,
        )
        app.state.obs = ObservabilityStore(db_path=db_path)

        warmup_task = None
        default_route = cfg.routes.get(cfg.routing.default_route)
        if (
            ollama_client is None
            and cfg.ollama.warmup_default_model
            and default_route is not None
        ):
            warmup_task = asyncio.create_task(
                app.state.ollama.warmup_model(default_route.model)
            )
        yield
        if warmup_task is not None and not warmup_task.done():
            warmup_task.cancel()
        if hasattr(app.state.ollama, "aclose"):
            await app.state.ollama.aclose()

    app = FastAPI(
        title="Ollama AI Auto-Router",
        description="OpenAI-compatible semantic auto-router and gateway for local Ollama models",
        version="1.0.0",
        lifespan=lifespan,
    )

    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    static_index = base_dir / "app" / "static" / "index.html"
    if not static_index.exists():
        static_index = Path(__file__).parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        if not static_index.exists():
            return HTMLResponse("<h1>Ollama AI Auto-Router</h1><p>Dashboard not found.</p>")
        return HTMLResponse(static_index.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health(request: Request) -> Dict[str, Any]:
        client: OllamaClient = request.app.state.ollama
        cfg: AppConfig = request.app.state.config
        available: List[str] = []
        running: List[str] = []
        ollama_ok = False
        error: Optional[str] = None
        try:
            tags = await client.list_models()
            available = [m.get("name", "") for m in tags if m.get("name")]
            ps = await client.list_running_models()
            running = [m.get("name", "") for m in ps if m.get("name")]
            ollama_ok = True
        except Exception as exc:
            error = str(exc)

        return {
            "status": "ok" if ollama_ok else "degraded",
            "ollama_base_url": cfg.ollama.base_url,
            "ollama_connected": ollama_ok,
            "available_models": available,
            "running_models": running,
            "configured_routes": {k: v.model for k, v in cfg.routes.items()},
            "cache_entries": request.app.state.cache.size(),
            "error": error,
        }

    @app.get("/v1/models")
    async def list_models(request: Request) -> Dict[str, Any]:
        client: OllamaClient = request.app.state.ollama
        now = int(time.time())
        models_data = [
            {
                "id": "auto",
                "object": "model",
                "created": now,
                "owned_by": "ollama-auto-router",
            }
        ]
        try:
            tags = await client.list_models()
            for m in tags:
                name = m.get("name")
                if name:
                    models_data.append(
                        {
                            "id": name,
                            "object": "model",
                            "created": now,
                            "owned_by": "ollama",
                        }
                    )
        except Exception:
            pass
        return {"object": "list", "data": models_data}

    @app.post("/route")
    async def test_route(request: Request, body: RouteTestRequest) -> Dict[str, Any]:
        messages = body.messages
        if not messages:
            if not body.prompt:
                raise HTTPException(status_code=400, detail="Provide either 'prompt' or 'messages'.")
            messages = [{"role": "user", "content": body.prompt}]

        router: SemanticRouter = request.app.state.router
        decision = router.route(messages, session_id=body.session_id)
        return {
            "selected_route": decision.route_name,
            "selected_model": decision.model,
            "fallback_model": decision.fallback,
            "routing_reason": decision.reason,
            "routing_latency_ms": round(decision.routing_latency_ms, 2),
            "similarity_scores": decision.similarity_scores,
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        body: ChatCompletionRequest,
        x_session_id: Optional[str] = Header(default=None),
    ):
        req_start = time.perf_counter()
        cfg: AppConfig = request.app.state.config
        router: SemanticRouter = request.app.state.router
        client: OllamaClient = request.app.state.ollama
        cache: SemanticCache = request.app.state.cache
        obs: ObservabilityStore = request.app.state.obs

        raw_payload = body.model_dump(exclude_none=True)
        prompt_preview = extract_prompt_text(body.messages)

        # Discover available Ollama models (best-effort, non-blocking fallback)
        available_models: Optional[set[str]] = None
        try:
            tags = await client.list_models()
            names = {m.get("name", "") for m in tags if m.get("name")}
            if names:
                available_models = names
        except Exception:
            available_models = None

        if body.model and body.model != "auto":
            selected_route = "direct"
            primary_model = body.model
            fallback_model = None
            routing_reason = f"explicit_model({body.model})"
            similarity_scores: Dict[str, float] = {}
            routing_latency_ms = 0.0
            query_embedding = None
        else:
            decision = router.route(
                body.messages,
                tools=body.tools,
                session_id=x_session_id,
                available_models=available_models,
            )
            selected_route = decision.route_name
            primary_model = decision.model
            fallback_model = decision.fallback
            routing_reason = decision.reason
            similarity_scores = decision.similarity_scores
            routing_latency_ms = decision.routing_latency_ms
            query_embedding = decision.query_embedding

        # Semantic Cache lookup (only for non-streaming single-turn/auto or matching queries)
        if (
            not body.stream
            and cfg.routing.cache_enabled
            and query_embedding is not None
            and len(body.messages) <= 2
        ):
            cached = cache.lookup(query_embedding)
            if cached is not None:
                total_ms = (time.perf_counter() - req_start) * 1000.0
                obs.log_request(
                    session_id=x_session_id,
                    prompt_preview=prompt_preview,
                    selected_route=selected_route,
                    selected_model=cached.model,
                    routing_reason=f"semantic_cache_hit|{routing_reason}",
                    similarity_scores=similarity_scores,
                    routing_latency_ms=routing_latency_ms,
                    total_latency_ms=total_ms,
                    cache_hit=True,
                    status="ok",
                )
                headers = {
                    "x-routed-model": cached.model,
                    "x-routed-tier": selected_route,
                    "x-routing-reason": f"semantic_cache_hit|{routing_reason}",
                    "x-routing-latency-ms": f"{routing_latency_ms:.2f}",
                    "x-cache-hit": "true",
                    "x-fallback-used": "false",
                    "x-similarity-scores": json.dumps(similarity_scores),
                }
                return JSONResponse(content=cached.response_payload, headers=headers)

        # Streaming execution
        if body.stream:
            try:
                stream_iter, used_model, fallback_used = await client.chat_completion_stream(
                    raw_payload,
                    primary_model=primary_model,
                    fallback_model=fallback_model,
                )
            except Exception as exc:
                total_ms = (time.perf_counter() - req_start) * 1000.0
                obs.log_request(
                    session_id=x_session_id,
                    prompt_preview=prompt_preview,
                    selected_route=selected_route,
                    selected_model=primary_model,
                    routing_reason=routing_reason,
                    similarity_scores=similarity_scores,
                    routing_latency_ms=routing_latency_ms,
                    total_latency_ms=total_ms,
                    status=f"error: {exc}",
                )
                raise HTTPException(status_code=502, detail=str(exc))

            total_ms = (time.perf_counter() - req_start) * 1000.0
            obs.log_request(
                session_id=x_session_id,
                prompt_preview=prompt_preview,
                selected_route=selected_route,
                selected_model=used_model,
                routing_reason=routing_reason,
                similarity_scores=similarity_scores,
                routing_latency_ms=routing_latency_ms,
                total_latency_ms=total_ms,
                fallback_used=fallback_used,
                status="streaming",
            )
            headers = {
                "x-routed-model": used_model,
                "x-routed-tier": selected_route,
                "x-routing-reason": routing_reason,
                "x-routing-latency-ms": f"{routing_latency_ms:.2f}",
                "x-cache-hit": "false",
                "x-fallback-used": str(fallback_used).lower(),
                "x-similarity-scores": json.dumps(similarity_scores),
            }
            return StreamingResponse(stream_iter, media_type="text/event-stream", headers=headers)

        # Non-streaming execution
        try:
            response_data, used_model, fallback_used = await client.chat_completion(
                raw_payload,
                primary_model=primary_model,
                fallback_model=fallback_model,
            )
        except Exception as exc:
            total_ms = (time.perf_counter() - req_start) * 1000.0
            obs.log_request(
                session_id=x_session_id,
                prompt_preview=prompt_preview,
                selected_route=selected_route,
                selected_model=primary_model,
                routing_reason=routing_reason,
                similarity_scores=similarity_scores,
                routing_latency_ms=routing_latency_ms,
                total_latency_ms=total_ms,
                status=f"error: {exc}",
            )
            raise HTTPException(status_code=502, detail=str(exc))

        usage = response_data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_ms = (time.perf_counter() - req_start) * 1000.0

        if cfg.routing.cache_enabled and query_embedding is not None and len(body.messages) <= 2:
            cache.store(prompt_preview, query_embedding, used_model, response_data)

        obs.log_request(
            session_id=x_session_id,
            prompt_preview=prompt_preview,
            selected_route=selected_route,
            selected_model=used_model,
            routing_reason=routing_reason,
            similarity_scores=similarity_scores,
            routing_latency_ms=routing_latency_ms,
            total_latency_ms=total_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            fallback_used=fallback_used,
            status="ok",
        )

        headers = {
            "x-routed-model": used_model,
            "x-routed-tier": selected_route,
            "x-routing-reason": routing_reason,
            "x-routing-latency-ms": f"{routing_latency_ms:.2f}",
            "x-cache-hit": "false",
            "x-fallback-used": str(fallback_used).lower(),
            "x-similarity-scores": json.dumps(similarity_scores),
        }
        return JSONResponse(content=response_data, headers=headers)

    @app.get("/api/stats")
    async def stats(request: Request) -> Dict[str, Any]:
        obs: ObservabilityStore = request.app.state.obs
        cache: SemanticCache = request.app.state.cache
        data = obs.get_stats()
        data["cache_entries"] = cache.size()
        return data

    @app.post("/api/cache/clear")
    async def clear_cache(request: Request) -> Dict[str, str]:
        request.app.state.cache.clear()
        return {"status": "cleared"}

    return app


app = create_app()
