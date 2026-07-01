"""Thin OpenAI-compatible client for the Nemotron/SGLang endpoint.

Stdlib only (urllib) so there's no `openai` dependency. Two key behaviours:
  * `available()` — cheap reachability probe, so the chatbot degrades gracefully
    when the GPU/model is not up (dev on pseudopoints).
  * `think` — toggles Nemotron's reasoning via the system prompt
    ("detailed thinking on/off"), the hybrid-CoT escalation switch.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request


from dataclasses import dataclass, field


class LLMUnavailable(RuntimeError):
    pass


# Reasoning-capable local endpoints may return a separate reasoning field, or
# place a leading <think> block in content. We split that internal trace from
# answer text and defensively strip stray blocks from SQL/JSON answers.
_LEADING_THINK = re.compile(r"(?s)^\s*<think>(.*?)</think>\s*", re.IGNORECASE)
_ANY_THINK = re.compile(r"(?s)<think>.*?</think>", re.IGNORECASE)


def _split_think(content: str | None, reasoning: str | None) -> tuple[str, str]:
    """Return (clean_content, reasoning). Prefer an already-separated reasoning
    field; otherwise pull a leading <think>…</think> out of content."""
    content = content or ""
    reasoning = reasoning or ""
    if not reasoning:
        m = _LEADING_THINK.match(content)
        if m:
            reasoning = m.group(1).strip()
            content = content[m.end():]
    content = _ANY_THINK.sub("", content)        # defensively drop stray blocks
    return content.strip(), reasoning.strip()


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass
class ChatResult:
    content: str
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)   # list[ToolCall]
    raw_message: dict | None = None                  # the verbatim assistant message


def extract_json(text: str):
    """Pull the first balanced {...} object out of a model response, or None."""
    import json
    i = text.find("{")
    if i == -1:
        return None
    depth = 0
    for j, ch in enumerate(text[i:], start=i):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[i:j + 1])
                except Exception:
                    return None
    return None


class LLM:
    def __init__(self, base_url: str, model: str, timeout: float = 60.0,
                 num_ctx: int | None = None, api_key: str = "", seed: int | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Context-window hint for runtimes that accept per-request options.
        # SGLang gets the context length at launch, so we do not pass it here.
        self.num_ctx = num_ctx
        self.api_key = api_key or ""
        # Fixed decode seed (default 7). Configurable so determinism/variance can be
        # measured: same seed + temp 0 = reproducible; varying the seed at temp>0
        # exposes how sampling would flip the model's near-tie decisions.
        self.seed = seed if seed is not None else int(os.environ.get("KGBOT_SEED", "7"))

    def _options(self) -> dict:
        return {}

    def _chat_template_kwargs(self, *, think: bool) -> dict:
        """SGLang Nemotron chat-template controls for the shared workspace model."""
        model = (self.model or "").lower()
        base_url = (self.base_url or "").lower()
        if "nemotron" not in model and "127.0.0.1:8001" not in base_url:
            return {}
        return {
            "enable_thinking": bool(think),
            "force_nonempty_content": True,
        }

    def _headers(self) -> dict:
        """JSON content-type plus a Bearer token whenever a key is configured.
        We send WHATEVER key is set — including values like 'not-needed'/'EMPTY' —
        because the shared dev server may require the literal placeholder token.
        Only a truly empty/unset key means 'no auth'."""
        headers = {"Content-Type": "application/json"}
        if self.api_key.strip():
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def available(self) -> bool:
        try:
            req = urllib.request.Request(self.base_url + "/models",
                                         headers=self._headers())
            urllib.request.urlopen(req, timeout=2.0)
            return True
        except Exception:
            return False

    def chat_full(self, system: str, user: str, *, think: bool = False,
                  temperature: float = 0.2) -> "ChatResult":
        """Like chat() but also returns a reasoning trace when the endpoint
        exposes one. Used by the hybrid monitor on flagged turns."""
        # Nemotron toggles its reasoning via this exact system directive.
        toggle = "detailed thinking on" if think else "detailed thinking off"
        sys_msg = f"{toggle}\n\n{system or ''}".strip()
        _body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "chat_template_kwargs": self._chat_template_kwargs(think=think),
            # Fixed seed: with temperature 0 this pins decoding so the same
            # question takes the same path run-to-run (MoE inference is not
            # bit-deterministic otherwise). Reliability > variety.
            "seed": self.seed,
        }
        if self._options():
            _body["options"] = self._options()
        body = json.dumps(_body).encode()
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=body,
            headers=self._headers(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                msg = json.loads(r.read())["choices"][0]["message"]
            # SGLang/OpenAI-compatible endpoints may expose `reasoning_content`
            # or `reasoning`; if neither, _split_think pulls a leading <think>
            # block from content.
            content, reasoning = _split_think(
                msg.get("content"),
                msg.get("reasoning_content") or msg.get("reasoning"))
            return ChatResult(content=content, reasoning=reasoning)
        except Exception as e:  # connection refused, timeout, bad json, etc.
            raise LLMUnavailable(f"{type(e).__name__}: {e}")

    def chat_stream(self, system: str, user: str, *, temperature: float = 0.2):
        """Yield answer-content chunks from a streaming completion (OpenAI `stream:true`).
        Used for progressive answer rendering. Reasoning is toggled OFF (no <think>), so
        chunks are clean answer text. Raises on transport error — callers fall back to
        the blocking chat(). (magicai patch: stream)"""
        sys_msg = f"detailed thinking off\n\n{system or ''}".strip()
        _body = {
            "model": self.model,
            "messages": [{"role": "system", "content": sys_msg},
                         {"role": "user", "content": user}],
            "temperature": temperature,
            "stream": True,
            "chat_template_kwargs": self._chat_template_kwargs(think=False),
        }
        if self._options():
            _body["options"] = self._options()
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(_body).encode(),
            headers=self._headers())
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                except Exception:
                    continue
                if delta:
                    yield delta

    def chat(self, system: str, user: str, *, think: bool = False, temperature: float = 0.2) -> str:
        return self.chat_full(system, user, think=think, temperature=temperature).content

    def chat_tools(self, system: str, messages: list, *, tools: list, think: bool = False,
                   temperature: float = 0.2) -> "ChatResult":
        """Tool-calling turn. `messages` is the running conversation (user /
        assistant / tool dicts); `tools` is OpenAI function-schema list. Returns
        the assistant message with any parsed tool_calls. The loop in
        orchestrator.agent_loop executes each call
        THROUGH the GuardedGateway, so a tool call can never bypass the guards."""
        # Nemotron toggles its reasoning via this exact system directive.
        toggle = "detailed thinking on" if think else "detailed thinking off"
        sys_msg = f"{toggle}\n\n{system or ''}".strip()
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": sys_msg}] + list(messages),
            "tools": tools,
            "temperature": temperature,
            "chat_template_kwargs": self._chat_template_kwargs(think=think),
            "seed": self.seed,   # pinned decoding — see chat_full
        }
        if self._options():
            payload["options"] = self._options()
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(payload).encode(),
            headers=self._headers(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                msg = json.loads(r.read())["choices"][0]["message"]
        except Exception as e:
            raise LLMUnavailable(f"{type(e).__name__}: {e}")
        calls = []
        for tc in (msg.get("tool_calls") or []):
            fn = tc.get("function", {}) or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except Exception:
                    args = {}
            calls.append(ToolCall(id=tc.get("id", ""), name=fn.get("name", ""), arguments=args or {}))
        content, reasoning = _split_think(
            msg.get("content"),
            msg.get("reasoning_content") or msg.get("reasoning"))
        return ChatResult(content=content, reasoning=reasoning,
                          tool_calls=calls, raw_message=msg)
