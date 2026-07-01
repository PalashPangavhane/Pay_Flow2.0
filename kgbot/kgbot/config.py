"""Load conf/kgbot.toml into a simple Config object.

Stdlib only (tomllib). The signing key comes from the env var named in
[signing].key_env, falling back to [signing].dev_key for local dev.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# Repo root = two levels up from this file (kgbot/kgbot/config.py -> kgbot/).
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONF = REPO_ROOT / "conf" / "kgbot.toml"


@dataclass
class Config:
    raw: dict
    conf_path: Path

    # --- convenience accessors -------------------------------------------
    @property
    def kg_mode(self) -> str:
        return os.environ.get("KGBOT_KG_MODE") or self.raw["kg"]["mode"]

    @property
    def ontologies_root(self) -> str:
        return self.raw["kg"]["ontologies_root"]

    @property
    def remote_url(self) -> str:
        return os.environ.get("KGBOT_REMOTE_URL") or self.raw["kg"].get("remote_url", "")

    @property
    def dbs(self) -> list[str]:
        """Configured DBs, UNION any DB that has a signed manifest on disk — so
        `kgbot onboard <db>` makes a DB serveable without editing config."""
        dbs = list(self.raw["kg"].get("dbs", []))
        try:
            for f in self.guardrails_dir.glob("*.yaml"):
                if not f.name.endswith(".draft.yaml") and f.stem not in dbs:
                    dbs.append(f.stem)
        except Exception:
            pass
        return dbs

    @property
    def guardrails_dir(self) -> Path:
        d = Path(self.raw["guardrails"]["dir"])
        return d if d.is_absolute() else (REPO_ROOT / d)

    @property
    def default_row_limit(self) -> int:
        return int(self.raw["guardrails"]["default_row_limit"])

    @property
    def default_timeout_ms(self) -> int:
        return int(self.raw["guardrails"]["default_timeout_ms"])

    @property
    def default_k_anon(self) -> int:
        return int(self.raw["guardrails"]["default_k_anon"])

    @property
    def llm_base_url(self) -> str:
        return os.environ.get("KGBOT_LLM_BASE_URL") or self.raw["llm"]["base_url"]

    @property
    def llm_model(self) -> str:
        # env override lets you test with a faster model without editing config
        return os.environ.get("KGBOT_MODEL") or self.raw["llm"]["model"]

    @property
    def llm_num_ctx(self) -> int:
        """Context window requested by runtimes that support per-request context.

        The shared Nemotron/SGLang profile is launched with the configured max
        model length, so the client does not need to pass this option per call.
        The value remains for compatible local runtimes and documentation.
        """
        v = os.environ.get("KGBOT_NUM_CTX") or self.raw["llm"].get("num_ctx")
        return int(v) if v else 1048576

    @property
    def llm_api_key(self) -> str:
        """LLM-backend credential. Prefer the DEDICATED KGBOT_LLM_API_KEY — needed
        when the LLM endpoint's key differs from the serving API key. Falls back
        to KGBOT_API_KEY (legacy shared override),
        then the toml value. Placeholders ('not-needed'/'EMPTY') are treated as
        no-auth by the client."""
        return (os.environ.get("KGBOT_LLM_API_KEY")
                or os.environ.get("KGBOT_API_KEY")
                or self.raw["llm"].get("api_key", ""))

    @property
    def llm_timeout(self) -> float:
        """Per-request LLM timeout in seconds. Served generation (text→SQL, answer) on a
        single loaded GPU with a large context routinely exceeds the 60s client default —
        especially under db-compare (two generations at once). Configurable via
        KGBOT_LLM_TIMEOUT or [llm] timeout; default 300."""
        v = os.environ.get("KGBOT_LLM_TIMEOUT") or self.raw["llm"].get("timeout")
        return float(v) if v else 300.0

    @property
    def classifier_model(self) -> str:
        """Small fast model for classify + input guard (env override supported)."""
        return (os.environ.get("KGBOT_CLASSIFIER_MODEL")
                or self.raw["llm"].get("classifier_model")
                or self.llm_model)

    @property
    def out_mode(self) -> str:
        return self.raw.get("fuzzy", {}).get("output_guard_mode", "warn")

    @property
    def input_guard_enabled(self) -> bool:
        return bool(self.raw.get("fuzzy", {}).get("input_guard", True))

    @property
    def classifier_enabled(self) -> bool:
        return bool(self.raw.get("fuzzy", {}).get("classifier", True))

    @property
    def cot_enabled(self) -> bool:
        return bool(self.raw.get("cot", {}).get("enabled", True))

    @property
    def cot_log_path(self) -> Path:
        p = Path(self.raw.get("cot", {}).get("log", "logs/cot.jsonl"))
        return p if p.is_absolute() else (REPO_ROOT / p)

    # --- feature flags (caching / agent / memory / context) --------------
    @property
    def features(self) -> dict:
        return self.raw.get("features", {})

    @property
    def cache_enabled(self) -> bool:
        return bool(self.features.get("cache", {}).get("enabled", True))

    @property
    def cache_ttl(self) -> float:
        return float(self.features.get("cache", {}).get("ttl_seconds", 900))

    @property
    def cache_max_entries(self) -> int:
        return int(self.features.get("cache", {}).get("max_entries", 512))

    @property
    def cache_backend(self) -> str:
        """'memory' (L1 only, in-process) | 'tiered' (L1 hot + L2 persistent disk)."""
        return str(self.features.get("cache", {}).get("backend", "memory")).lower()

    @property
    def cache_path(self) -> str:
        """L2 (persistent) cache file for the tiered backend."""
        default = str(Path.home() / ".cache" / "kgbot" / "turncache.db")
        return os.path.expanduser(self.features.get("cache", {}).get("path", default))

    @property
    def cache_l2_max_entries(self) -> int:
        return int(self.features.get("cache", {}).get("l2_max_entries", 20000))

    @property
    def cache_l2_ttl(self) -> float:
        """Warm-tier TTL (wall-clock). Longer than L1 — it's the durable backstop."""
        return float(self.features.get("cache", {}).get("l2_ttl_seconds", 86400))

    @property
    def agent_enabled(self) -> bool:
        return bool(self.features.get("agent", {}).get("enabled", False))

    @property
    def agent_max_steps(self) -> int:
        return int(self.features.get("agent", {}).get("max_steps", 4))

    @property
    def memory_enabled(self) -> bool:
        return bool(self.features.get("memory", {}).get("enabled", True))

    @property
    def memory_max_items(self) -> int:
        return int(self.features.get("memory", {}).get("max_items", 24))

    @property
    def context_enabled(self) -> bool:
        return bool(self.features.get("context", {}).get("enabled", False))

    @property
    def context_table_threshold(self) -> int:
        return int(self.features.get("context", {}).get("table_threshold", 40))

    @property
    def reasonshield_url(self) -> str:
        return self.raw["sidecars"]["reasonshield_url"]

    @property
    def embeddings_url(self) -> str:
        return self.raw["sidecars"]["embeddings_url"]

    @property
    def card_search(self) -> str:
        """Default card-retrieval mode: lexical | vector | hybrid. vector/hybrid
        fall back to lexical when a KG isn't embedded or the embedder is down, so
        it is always safe. Overridable per-run with env KGBOT_CARD_SEARCH."""
        return str(self.raw.get("sidecars", {}).get("card_search", "lexical")).lower()

    @property
    def signing_key(self) -> str:
        sec = self.raw.get("signing", {})
        return os.environ.get(sec.get("key_env", ""), "") or sec.get("dev_key", "")

    @property
    def is_dev_signing_key(self) -> bool:
        """True when the committed dev key is in use (forgeable — warn in prod)."""
        sec = self.raw.get("signing", {})
        return not os.environ.get(sec.get("key_env", ""), "")


def load(path: str | Path | None = None) -> Config:
    p = Path(path) if path else DEFAULT_CONF
    raw = tomllib.loads(p.read_text())
    return Config(raw=raw, conf_path=p)
