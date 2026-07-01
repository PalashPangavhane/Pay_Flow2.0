"""LLM client for ARGUS reasoning (GLM-5.2 via the z.ai endpoint).

Reuses the SAME env vars Swayam wired for adaptive-kg/kgbot (AKG_LLM_*), so
ARGUS speaks to the same GLM-5.2 model without any new config. The endpoint
and key come from the environment; nothing is hardcoded.

The client is intentionally thin: ARGUS's value isn't in fancy prompting,
it's in GROUNDING the LLM on deterministic graph facts + KYC text first.
So the prompts always inject the subgraph text + mismatch findings + KYC
profile as context, and instruct the model to narrate from THAT (never
invent). This is the anti-hallucination design from ARGUS's defensive Q&A.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    timeout_s: int = 120
    temperature: float = 0.3  # low — we want grounded narration, not creativity


def load_config() -> LLMConfig:
    """Read GLM-5.2 config from env (Swayam's wiring). Falls back to sensible
    defaults so code is importable without the env set."""
    return LLMConfig(
        base_url=os.environ.get("AKG_LLM_BASE_URL", "https://api.z.ai/api/coding/paas/v4"),
        api_key=os.environ.get("AKG_LLM_API_KEY", ""),
        model=os.environ.get("AKG_LLM_MODEL", "glm-5.2"),
    )


def chat(messages: list[dict], *, cfg: LLMConfig | None = None) -> str:
    """Call the GLM-5.2 chat completions endpoint. Returns the assistant text.

    Uses the openai SDK against the OpenAI-compatible z.ai endpoint (no
    provider lock-in). Raises on any error — ARGUS surfaces failures rather
    than silently returning a half-built report."""
    from openai import OpenAI

    c = cfg or load_config()
    if not c.api_key:
        raise RuntimeError(
            "AKG_LLM_API_KEY not set. ARGUS reasoning needs the GLM-5.2 key "
            "(the same one adaptive-kg/kgbot use). Export it or copy .env."
        )
    client = OpenAI(base_url=c.base_url, api_key=c.api_key, timeout=c.timeout_s)
    resp = client.chat.completions.create(
        model=c.model,
        messages=messages,
        temperature=c.temperature,
    )
    return resp.choices[0].message.content or ""
