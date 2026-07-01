from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class _Paths(BaseModel):
    root: Path
    ontologies: Path
    logs: Path
    templates: Path


class _KGTarget(BaseModel):
    mode: str


class _LLMStage(BaseModel):
    """Per-stage override. Missing fields fall back to the parent _LLM."""
    model: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    # Private-planning toggle. When true, the client prepends a directive that
    # asks the model to reason internally without exposing chain-of-thought.
    thinking: bool | None = None


class _LLM(BaseModel):
    base_url: str
    api_key: str
    model: str
    max_tokens: int
    temperature: float
    timeout_s: int
    # Top-tier stages — broad categories. The TOML uses [llm.<name>] sub-tables.
    ingest: _LLMStage = _LLMStage()
    chat:   _LLMStage = _LLMStage()
    sql:    _LLMStage = _LLMStage()
    route:  _LLMStage = _LLMStage()
    # Per-pass overrides under "ingest" category. Each pass falls back to
    # `ingest`, then to global `[llm]`. Add a [llm.<pass_name>] section in
    # adaptive.toml to override just that pass.
    module_triage:     _LLMStage = _LLMStage()
    module_entities:   _LLMStage = _LLMStage()
    coverage_critique: _LLMStage = _LLMStage()
    gold_coverage:     _LLMStage = _LLMStage()
    edge_discovery:    _LLMStage = _LLMStage()
    naming_normalize:  _LLMStage = _LLMStage()
    repair:            _LLMStage = _LLMStage()
    dossier_gen:       _LLMStage = _LLMStage()

    def stage(self, name: str, parent: str | None = None) -> "_LLMStageResolved":
        """Resolve a stage with optional parent fallback.

        Resolution order for each field:
            [llm.<name>].<field>  →  [llm.<parent>].<field>  →  [llm].<field>

        Example:
            cfg.llm.stage("edge_discovery", parent="ingest")
              .model = [llm.edge_discovery].model
                    or [llm.ingest].model
                    or [llm].model
        """
        override: _LLMStage = getattr(self, name, None) or _LLMStage()
        parent_o: _LLMStage = (getattr(self, parent, None) if parent else None) or _LLMStage()
        return _LLMStageResolved(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout_s=self.timeout_s,
            model=override.model or parent_o.model or self.model,
            max_tokens=override.max_tokens or parent_o.max_tokens or self.max_tokens,
            temperature=(
                override.temperature if override.temperature is not None
                else (parent_o.temperature if parent_o.temperature is not None
                      else self.temperature)
            ),
            thinking=(
                override.thinking if override.thinking is not None
                else (parent_o.thinking if parent_o.thinking is not None
                      else False)
            ),
        )


class _LLMStageResolved(BaseModel):
    base_url: str
    api_key: str
    model: str
    max_tokens: int
    temperature: float
    timeout_s: int
    thinking: bool = False


class _Discover(BaseModel):
    sample_rows_per_table: int
    max_value_samples: int
    high_cardinality_threshold: float


class _Ontology(BaseModel):
    require_pk_for_entities: bool
    max_orphan_edge_ratio: float
    require_pii_review: bool


class _Chat(BaseModel):
    top_k: int
    show_reasoning: bool
    gold_log: Path


class TomlConfig(BaseModel):
    paths: _Paths
    kg_target: _KGTarget
    llm: _LLM
    discover: _Discover
    ontology: _Ontology
    chat: _Chat


class Settings(BaseSettings):
    """Secrets/DSNs from .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    akg_pg_dsn: str = "postgresql://postgres@127.0.0.1:5433/postgres"
    akg_root: str = "/workspace/adaptive-kg"


def load_toml(path: Path | None = None) -> TomlConfig:
    p = path or Path(os.environ.get("AKG_ROOT", "/workspace/adaptive-kg")) / "conf" / "adaptive.toml"
    with open(p, "rb") as f:
        doc = tomllib.load(f)
    llm = doc.get("llm")
    if isinstance(llm, dict):
        if "AKG_LLM_BASE_URL" in os.environ:
            llm["base_url"] = os.environ["AKG_LLM_BASE_URL"]
        if "AKG_LLM_API_KEY" in os.environ:
            llm["api_key"] = os.environ["AKG_LLM_API_KEY"]
        if "AKG_LLM_MODEL" in os.environ:
            llm["model"] = os.environ["AKG_LLM_MODEL"]
            for stage in llm.values():
                if isinstance(stage, dict) and "model" in stage:
                    stage["model"] = os.environ["AKG_LLM_MODEL"]
    return TomlConfig.model_validate(doc)


def load() -> tuple[Settings, TomlConfig]:
    return Settings(), load_toml()
