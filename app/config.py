from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pydantic import BaseModel, Field


class OllamaConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    timeout_seconds: float = 120.0
    unhealthy_cooldown_seconds: int = 60
    keep_alive: str = "30m"
    warmup_default_model: bool = True


class RoutingConfig(BaseModel):
    embedding_model: str = "all-MiniLM-L6-v2"
    confidence_threshold: float = 0.32
    default_route: str = "fast_tier"
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.95
    cache_max_entries: int = 500
    session_affinity_enabled: bool = True
    session_upgrade_margin: float = 0.15


class RouteCapabilities(BaseModel):
    vision: bool = False
    vision_only: bool = False
    tools: bool = True
    max_context_tokens: int = 32768


class RouteDefinition(BaseModel):
    model: str
    fallback: Optional[str] = None
    description: str = ""
    capabilities: RouteCapabilities = Field(default_factory=RouteCapabilities)
    tier_rank: int = 1
    estimated_cost_per_1k_tokens: float = 0.0
    examples: List[str] = Field(default_factory=list)


class AppConfig(BaseModel):
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    routes: Dict[str, RouteDefinition] = Field(default_factory=dict)


def load_config(path: str | Path = "routes.yaml") -> AppConfig:
    """Load and validate router configuration from a YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return AppConfig(**raw)
