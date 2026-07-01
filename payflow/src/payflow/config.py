"""PayFlow config: secrets/DSNs from ``.env`` + structural config from TOML.

Mirrors ``adaptive_kg.config`` so the two packages feel consistent and can be
run side by side. PayFlow points at the *same* Postgres cluster adaptive-kg
uses (the source DB is ``payflow_local``), and adds Neo4j + GNN settings.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ─── paths ────────────────────────────────────────────────────────────────


def _default_root() -> Path:
    """PayFlow's root. Defaults to the repo-root ``payflow/`` dir resolved
    relative to this file (…/Payflow_2.0/payflow)."""
    here = Path(__file__).resolve()
    # src/payflow/config.py -> ../../.. = payflow/
    return here.parents[2]


class Paths(BaseModel):
    root: Path = Field(default_factory=_default_root)
    # Adaptive-kg's ontologies/ dir — where it writes profile.json etc. PayFlow
    # registers its synthetic source DB under the name `payflow`, so adaptive-kg
    # writes to ontologies/payflow/.
    adaptive_ontologies: Path = Path("/workspace/adaptive-kg/ontologies")
    # Where PayFlow writes its own artifacts (generated data, features, checkpoints).
    artifacts: Path = Field(default_factory=lambda: _default_root() / "artifacts")
    conf: Path = Field(default_factory=lambda: _default_root() / "conf")


# ─── scale (the "size of the synthetic dataset" knob) ─────────────────────


class Scale(BaseModel):
    """Dataset-size presets. Every knob is overridable from TOML.

    The defaults match the user's choice of "medium" (~100k accounts / ~1M
    transactions / ~3% fraud). Scale is deliberately a *separate* concern from
    the fraud-pattern knobs so you can grow/shrink the dataset without
    retuning pattern behaviour.
    """

    n_accounts: int = 100_000
    n_merchants: int = 5_000
    n_cards_per_account: tuple[int, int] = (1, 2)  # (min, max) inclusive
    n_beneficiaries_per_account: tuple[int, int] = (0, 8)
    avg_txn_per_account: float = 10.0  # legit activity baseline
    target_fraud_fraction: float = 0.03  # ~3% of accounts ultimately labelled fraud
    random_seed: int = 42


# ─── synthetic generator behaviour ────────────────────────────────────────


class Money(BaseModel):
    """Amount distributions (INR, whole rupees). Drawn per-transaction."""

    legit_mean: float = 8_000.0
    legit_sigma: float = 12_000.0
    legit_min: int = 100
    legit_max: int = 500_000
    # Fraud amounts are typically rounder / larger. Each pattern overrides below.
    fraud_min: int = 50_000
    fraud_max: int = 2_000_000


class Geography(BaseModel):
    countries: list[str] = Field(
        default_factory=lambda: ["IN", "IN", "IN", "IN", "AE", "SG", "GB", "US", "HK"]
    )
    # A small fraction of accounts are overseas — cross-border edges are a fraud signal.
    high_risk_countries: list[str] = Field(default_factory=lambda: ["HK", "SG", "AE"])


class Channels(BaseModel):
    # Categorical mix for the `channel` column on transactions.
    imps: float = 0.45
    upi: float = 0.30
    rtgs: float = 0.10
    neft: float = 0.10
    card: float = 0.05


# ─── fraud patterns (the declarative "v2 of hardcoded") ───────────────────


class MuleRing(BaseModel):
    """Star topology: a hub receives from many leaf accounts, then fans out.

    Classic mule-network shape — one cash-out hub collecting from many
    compromised accounts. ``hub_benefit`` is how much of each inflow the hub
    forwards onward (the rest is the mule's cut)."""

    enabled: bool = True
    n_rings: int = 350
    ring_size: tuple[int, int] = (5, 20)  # leaves per hub
    hub_benefit: float = 0.92  # fraction of inflow forwarded
    window_hours: int = 48


class LayeringChain(BaseModel):
    """Multi-hop pass-through (Carbanak-style) — money hops across shell
    accounts, amount decaying at each hop to obscure the trail."""

    enabled: bool = True
    n_chains: int = 400
    chain_depth: tuple[int, int] = (4, 9)
    decay_per_hop: float = 0.93  # amount * decay at each hop
    window_hours: int = 72


class Cycle(BaseModel):
    """Money returns to its origin through a loop of accounts."""

    enabled: bool = True
    n_cycles: int = 200
    cycle_length: tuple[int, int] = (3, 7)
    window_hours: int = 120


class Smurfing(BaseModel):
    """Many sub-threshold transactions from one account to one beneficiary
    (structuring to evade INR 1 lakh RBI reporting)."""

    enabled: bool = True
    n_smurfs: int = 600
    shards: tuple[int, int] = (8, 30)  # number of small txns
    threshold: int = 100_000  # structured to stay below this per-txn (INR 1 lakh)
    window_hours: int = 24


class FraudPatterns(BaseModel):
    mule_ring: MuleRing = Field(default_factory=MuleRing)
    layering_chain: LayeringChain = Field(default_factory=LayeringChain)
    cycle: Cycle = Field(default_factory=Cycle)
    smurfing: Smurfing = Field(default_factory=Smurfing)


class Synthetic(BaseModel):
    money: Money = Field(default_factory=Money)
    geography: Geography = Field(default_factory=Geography)
    channels: Channels = Field(default_factory=Channels)
    patterns: FraudPatterns = Field(default_factory=FraudPatterns)


# ─── top-level config ─────────────────────────────────────────────────────


class Neo4jTarget(BaseModel):
    uri: str = "bolt://127.0.0.1:7687"
    user: str = "neo4j"
    password: str = "payflow"
    database: str = "neo4j"


class PayflowConfig(BaseModel):
    paths: Paths = Field(default_factory=Paths)
    scale: Scale = Field(default_factory=Scale)
    synthetic: Synthetic = Field(default_factory=Synthetic)
    neo4j: Neo4jTarget = Field(default_factory=Neo4jTarget)


# ─── secrets / DSNs from .env ─────────────────────────────────────────────


class Settings(BaseSettings):
    """Secrets and DSNs read from ``payflow/.env``.

    PayFlow reuses adaptive-kg's Postgres cluster. The synthetic source DB
    lands in ``payflow_local``; adaptive-kg then materializes the KG into
    schema ``akg_payflow`` in the configured ``target_db``.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="PAYFLOW_", env_file_encoding="utf-8", extra="ignore"
    )

    pg_dsn: str = "postgresql://postgres@127.0.0.1:5433/postgres"
    # The name of the source DB the generator writes (adaptive-kg snapshots this).
    source_db: str = "payflow_local"
    # Where adaptive-kg materializes the KG (schema will be akg_payflow).
    target_db: str = "payflow_kg"


# ─── loaders ──────────────────────────────────────────────────────────────


def _default_conf_path() -> Path:
    return _default_root() / "conf" / "payflow.toml"


def load_toml(path: Path | None = None) -> PayflowConfig:
    """Load structural config from ``conf/payflow.toml`` (falls back to defaults
    if the file is missing — so Part 1 runs with no config file present)."""
    p = path or _default_conf_path()
    if not p.exists():
        return PayflowConfig()
    with open(p, "rb") as f:
        doc = tomllib.load(f)
    return PayflowConfig.model_validate(doc)


def load() -> tuple[Settings, PayflowConfig]:
    return Settings(), load_toml()
