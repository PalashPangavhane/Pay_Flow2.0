"""Thin wrapper around the configured Nemotron/SGLang endpoint via OpenAI-compat.

Some local reasoning models expose a non-standard `reasoning` field alongside
`content`. We surface it when present for internal traces, but prompts must not
ask the model to reveal private chain-of-thought.

Also handles two pragmatic things:
  - JSON-mode is implemented as "ask for fenced ```json, extract, repair if
    truncated" rather than relying on provider-specific `response_format`.
  - We never silently swallow empty `content` — if the model burned its budget
    inside `reasoning` and never emitted content, we raise so the caller can
    retry with a larger token budget instead of returning "".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from adaptive_kg.config import TomlConfig


@dataclass
class LLMResponse:
    content: str
    reasoning: str
    finish_reason: str
    usage: dict[str, int]


class LLMClient:
    """Stage-aware LLM client.

    Pass `stage="ingest" | "chat" | "sql"` to use the per-stage model from
    `[llm.<stage>]` in adaptive.toml. Default ("ingest") preserves prior
    behavior.
    """

    def __init__(
        self,
        cfg: TomlConfig,
        *,
        stage: str = "ingest",
        fallback_stage: str | None = None,
    ) -> None:
        """`stage` selects [llm.<stage>] from config.
        `fallback_stage` (e.g. "ingest") sits between [llm.<stage>] and the
        global [llm] defaults in the resolution chain — used when per-pass
        overrides under a category should inherit from the category default."""
        self.cfg = cfg.llm.stage(stage, parent=fallback_stage)
        self.stage = stage
        self._client = OpenAI(
            base_url=self.cfg.base_url,
            api_key=self.cfg.api_key,
            timeout=self.cfg.timeout_s,
        )

    def chat(
        self,
        *,
        system: str | None = None,
        user: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        # Private-planning directive. Keep the useful stage knob without asking
        # the model to expose chain-of-thought.
        if getattr(self.cfg, "thinking", False):
            directive = (
                "Use concise private planning to solve the task, but do not "
                "reveal chain-of-thought. Return only the requested final content."
            )
            system = directive if not system else f"{directive}\n\n{system}"

        msgs: list[dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})

        request = {
            "model": self.cfg.model,
            "messages": msgs,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "temperature": self.cfg.temperature if temperature is None else temperature,
        }
        extra_body = _sglang_extra_body(self.cfg)
        if extra_body:
            request["extra_body"] = extra_body
        resp = self._client.chat.completions.create(**request)
        choice = resp.choices[0]
        msg = choice.message
        content = (getattr(msg, "content", None) or "").strip()
        reasoning = (getattr(msg, "reasoning", None) or "").strip()
        finish = choice.finish_reason or "stop"

        if not content and finish == "length":
            raise LLMTruncated(
                f"Model exhausted {max_tokens or self.cfg.max_tokens} tokens "
                f"on reasoning before emitting content. Increase max_tokens."
            )
        if not content:
            raise LLMEmptyContent(
                f"Empty content with finish_reason={finish}. "
                f"Reasoning length={len(reasoning)} chars. "
                f"Likely a chat-template / parser problem on the model endpoint."
            )

        usage = {}
        if resp.usage:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }
        return LLMResponse(content=content, reasoning=reasoning, finish_reason=finish, usage=usage)

    def chat_json(
        self,
        *,
        system: str | None = None,
        user: str,
        max_tokens: int | None = None,
    ) -> Any:
        """Ask for JSON inside a ```json fence, parse it, raise if not valid."""
        sys_pref = (
            "Respond ONLY with a single JSON document inside a ```json fenced "
            "code block. No prose outside the fence. Be valid JSON."
        )
        full_system = sys_pref if not system else f"{sys_pref}\n\n{system}"
        resp = self.chat(system=full_system, user=user, max_tokens=max_tokens, temperature=0.1)

        parsed = _extract_json(resp.content)
        if parsed is None:
            raise LLMBadJSON(
                f"Could not extract JSON from model response. "
                f"Head of content: {resp.content[:300]!r}"
            )
        return parsed


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _extract_json(text: str) -> Any | None:
    m = _FENCE_RE.search(text)
    candidate = m.group(1).strip() if m else text.strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # Common failure: trailing prose after the JSON object/array. Try to
        # locate the first {...} or [...] balanced span.
        for opener, closer in (("{", "}"), ("[", "]")):
            i = candidate.find(opener)
            if i == -1:
                continue
            depth = 0
            for j, ch in enumerate(candidate[i:], start=i):
                if ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(candidate[i : j + 1])
                        except json.JSONDecodeError:
                            break
    return None


class LLMError(RuntimeError):
    pass


class LLMTruncated(LLMError):
    pass


class LLMEmptyContent(LLMError):
    pass


class LLMBadJSON(LLMError):
    pass


def _sglang_extra_body(cfg) -> dict[str, Any] | None:
    """Request template controls used by the workspace SGLang Nemotron endpoint."""
    model = str(getattr(cfg, "model", "") or "").lower()
    base_url = str(getattr(cfg, "base_url", "") or "").lower()
    if "nemotron" not in model and "127.0.0.1:8001" not in base_url:
        return None
    return {
        "chat_template_kwargs": {
            "enable_thinking": bool(getattr(cfg, "thinking", False)),
            "force_nonempty_content": True,
        }
    }
