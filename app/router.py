from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

from app.config import AppConfig, RouteDefinition


class Embedder(Protocol):
    def encode(self, sentences: Any, normalize_embeddings: bool = True) -> np.ndarray:
        ...


@dataclass
class RoutingDecision:
    route_name: str
    model: str
    fallback: Optional[str]
    reason: str
    similarity_scores: Dict[str, float]
    routing_latency_ms: float
    query_embedding: np.ndarray


def extract_prompt_text(messages: List[Dict[str, Any]]) -> str:
    """Extract the latest user prompt (and brief context) from OpenAI messages."""
    parts: List[str] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
    if not parts:
        # Fallback to last message content if no user message is present
        last = messages[-1].get("content", "") if messages else ""
        return last if isinstance(last, str) else str(last)
    # Prioritize the latest user message for intent classification
    return parts[-1]


def detect_requirements(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Inspect request payload for hard capability filters."""
    has_images = False
    total_chars = 0

    for msg in messages:
        if msg.get("images"):
            has_images = True
        content = msg.get("content", "")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") in ("image_url", "input_image"):
                        has_images = True
                    elif item.get("type") == "text":
                        total_chars += len(str(item.get("text", "")))

    # Rough ~4 chars per token estimate
    estimated_tokens = max(1, total_chars // 4)
    return {
        "has_images": has_images,
        "requires_tools": bool(tools),
        "estimated_tokens": estimated_tokens,
    }


class SemanticRouter:
    """Hybrid router: Hard Capability Filters -> Semantic Embeddings -> Session Affinity."""

    def __init__(self, config: AppConfig, embedder: Optional[Embedder] = None) -> None:
        self.config = config
        if embedder is None:
            from sentence_transformers import SentenceTransformer

            self.embedder: Embedder = SentenceTransformer(config.routing.embedding_model)
        else:
            self.embedder = embedder

        self.route_embeddings: Dict[str, np.ndarray] = {}
        self._session_routes: Dict[str, str] = {}
        self._precompute_embeddings()

    def _precompute_embeddings(self) -> None:
        for name, route in self.config.routes.items():
            texts = route.examples or [route.description or name]
            vecs = self.embedder.encode(texts, normalize_embeddings=True)
            centroid = np.mean(np.asarray(vecs, dtype=np.float32), axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm
            self.route_embeddings[name] = centroid

    def _filter_routes(self, requirements: Dict[str, Any]) -> Dict[str, RouteDefinition]:
        routes = self.config.routes
        candidates = dict(routes)

        if requirements["has_images"]:
            vision_routes = {k: v for k, v in candidates.items() if v.capabilities.vision}
            if vision_routes:
                candidates = vision_routes
        else:
            non_vision_only = {k: v for k, v in candidates.items() if not v.capabilities.vision_only}
            if non_vision_only:
                candidates = non_vision_only

        if requirements["requires_tools"]:
            tool_routes = {k: v for k, v in candidates.items() if v.capabilities.tools}
            if tool_routes:
                candidates = tool_routes

        est_tokens = requirements["estimated_tokens"]
        ctx_routes = {
            k: v for k, v in candidates.items() if v.capabilities.max_context_tokens >= est_tokens
        }
        if ctx_routes:
            candidates = ctx_routes

        return candidates or routes

    def route(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Any]] = None,
        session_id: Optional[str] = None,
        available_models: Optional[set[str]] = None,
    ) -> RoutingDecision:
        start = time.perf_counter()
        prompt = extract_prompt_text(messages)
        requirements = detect_requirements(messages, tools=tools)

        query_vec = np.asarray(
            self.embedder.encode(prompt, normalize_embeddings=True),
            dtype=np.float32,
        )

        eligible = self._filter_routes(requirements)
        if available_models:
            installed_eligible = {
                k: v for k, v in eligible.items() if v.model in available_models
            }
            if installed_eligible:
                eligible = installed_eligible

        all_scores: Dict[str, float] = {
            name: round(float(np.dot(query_vec, vec)), 4)
            for name, vec in self.route_embeddings.items()
        }
        eligible_scores = {k: all_scores[k] for k in eligible}
        best_route = max(eligible_scores, key=eligible_scores.get)  # type: ignore[arg-type]
        best_score = eligible_scores[best_route]

        reason = f"semantic_match({best_route}={best_score:.3f})"

        if requirements["has_images"]:
            reason = f"vision_filter+{reason}"

        # Confidence threshold fallback to default route
        default_route = self.config.routing.default_route
        if (
            best_score < self.config.routing.confidence_threshold
            and default_route in eligible
        ):
            best_route = default_route
            reason = f"low_confidence({best_score:.3f}<{self.config.routing.confidence_threshold})->default({default_route})"

        # Session affinity: keep multi-turn chat on same model unless upgraded significantly
        if (
            self.config.routing.session_affinity_enabled
            and session_id
            and session_id in self._session_routes
        ):
            prev_route = self._session_routes[session_id]
            if prev_route in eligible and prev_route != best_route:
                prev_rank = eligible[prev_route].tier_rank
                new_rank = eligible[best_route].tier_rank
                prev_score = eligible_scores.get(prev_route, 0.0)
                margin = self.config.routing.session_upgrade_margin

                if new_rank <= prev_rank or (best_score - prev_score) < margin:
                    best_route = prev_route
                    reason = f"session_affinity({prev_route})"
                else:
                    reason = f"session_upgrade({prev_route}->{best_route})"

        if session_id:
            self._session_routes[session_id] = best_route

        chosen = eligible[best_route]
        latency_ms = (time.perf_counter() - start) * 1000.0

        return RoutingDecision(
            route_name=best_route,
            model=chosen.model,
            fallback=chosen.fallback,
            reason=reason,
            similarity_scores=all_scores,
            routing_latency_ms=latency_ms,
            query_embedding=query_vec,
        )
