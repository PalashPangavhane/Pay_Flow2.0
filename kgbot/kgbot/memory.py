"""Contextual working memory — KG-anchored, tier-tagged, reid-fed.

Two stores, both per-session and in-process:

  * a short ring buffer of recent TURNS (question + track), for phrasing context;
  * a buffer of ANCHORS — concrete KG entities the gateway actually returned
    (entity_type, entity_id, label), each tagged with the TIER it was retrieved
    at.

A follow-up ("how many trainees there?", "and the same for that centre?") is
resolved by re-identifying ("reid") the entity it points at and injecting the
real id back into the question — so the next gateway call can target it.

The tier tag is the safety invariant: `resolve()` will only surface an anchor
whose `tier_seen <= current_tier`, so an entity a tier-2 user saw can never be
smuggled into a tier-0 turn. Memory is advisory context; it never bypasses the
gateway, and every resolved turn is still guarded at the caller's tier.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field

_FOLLOWUP_RE = re.compile(
    r"\b(that|this|those|these|same|it|them)\b"
    # deictic "there" ("trainees there") but NOT existential "are/is there"
    r"|(?<!are\s)(?<!is\s)(?<!was\s)(?<!were\s)\bthere\b"
    r"|\bdrill\s+(in|into|down)\b"
    r"|^(and|what about|how about|or)\b",
    re.IGNORECASE,
)
_PROPER_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b")


def is_followup(q: str) -> bool:
    return bool(_FOLLOWUP_RE.search(q or ""))


def proper_nouns(q: str) -> list[str]:
    return [m.group(1) for m in _PROPER_RE.finditer(q or "")][:5]


@dataclass
class Turn:
    question: str
    track: str
    entities: list[str] = field(default_factory=list)
    tier: int = 1
    topic: str = ""        # the resolved KG entity type this turn was about


@dataclass
class Anchor:
    """A concrete KG entity the gateway returned, with the tier it was seen at."""
    entity_type: str
    entity_id: str
    label: str
    text: str = ""          # optional card description, for follow-up grounding
    track: str = ""
    tier_seen: int = 1
    turn: int = 0


class Memory:
    def __init__(self, max_items: int = 24, max_turns: int = 5):
        self._buf: deque[Turn] = deque(maxlen=max_turns)
        self._anchors: deque[Anchor] = deque(maxlen=max_items)
        self._turn_no = 0

    # --- record ----------------------------------------------------------
    def note(self, items, tier: int, track: str = "") -> None:
        """Record KG-anchored entities seen this turn. `items` is an iterable of
        (entity_type, entity_id, label) OR (entity_type, entity_id, label, text)
        — the optional 4th element is a card description used to ground later
        follow-ups. Empty/blank entries are skipped."""
        for item in items:
            et, eid, label = item[0], item[1], item[2]
            text = item[3] if len(item) > 3 else ""
            if not (label or eid):
                continue
            self._anchors.append(Anchor(
                entity_type=(et or "").lower(), entity_id=str(eid or ""),
                label=str(label or "").strip(), text=str(text or "").strip(),
                track=track, tier_seen=int(tier), turn=self._turn_no))

    def write(self, question: str, track: str, tier: int, topic: str = "") -> None:
        self._turn_no += 1
        ents = [m.group(1) for m in _PROPER_RE.finditer(question)][:5]
        self._buf.append(Turn(question=question, track=track, entities=ents, tier=tier, topic=topic))

    # --- resolve ---------------------------------------------------------
    def _type_hint(self, q: str) -> str:
        """If the follow-up names an entity type we've seen ('that centre'),
        return that type so we prefer an anchor of it."""
        ql = q.lower()
        for a in reversed(self._anchors):
            t = a.entity_type
            if t and (t in ql or t.rstrip("s") in ql or t.replace("_", " ") in ql):
                return t
        return ""

    def resolve(self, q: str, tier: int = 99) -> str:
        """Rewrite a follow-up so the model/SQL can re-identify the entity. Only
        anchors visible at `tier` (tier_seen <= tier) are eligible."""
        if not is_followup(q):
            return q
        visible = [a for a in reversed(self._anchors) if a.tier_seen <= tier]
        hint = self._type_hint(q)
        chosen = None
        if hint:
            chosen = next((a for a in visible if a.entity_type == hint), None)
        if chosen is None and visible:
            chosen = visible[0]                       # most-recent visible anchor
        last_q = self._buf[-1].question if self._buf else ""
        if chosen is not None:
            ref = chosen.label or chosen.entity_id
            if chosen.entity_id and chosen.entity_type:
                ref += f" ({chosen.entity_type} id={chosen.entity_id})"
            elif chosen.entity_type:
                ref += f" ({chosen.entity_type})"
            # If we captured a card description for this anchor, surface it so
            # the follow-up is grounded in the entity's full context, not just
            # its label. Truncated to keep the injected hint compact.
            if chosen.text:
                ref += f" — {chosen.text[:160]}"
            return f'{q}\n[follow-up — resolve references to: {ref}; previous question: "{last_q}"]'
        # no anchor yet: fall back to the prior turn's topic
        if self._buf:
            last = self._buf[-1]
            ctx = last.topic or ", ".join(last.entities[:5])
            if ctx:
                return f'{q}\n[follow-up to: "{last.question}" (about {ctx})]'
        return q

    # --- introspection ---------------------------------------------------
    def clear(self) -> None:
        self._buf.clear()
        self._anchors.clear()
        self._turn_no = 0

    def known_entities(self, tier: int = 99, limit: int = 8) -> list[Anchor]:
        seen, out = set(), []
        for a in reversed(self._anchors):
            if a.tier_seen > tier:
                continue
            k = (a.entity_type, a.label)
            if k in seen:
                continue
            seen.add(k)
            out.append(a)
            if len(out) >= limit:
                break
        return out

    def render(self) -> str:
        if not self._buf:
            return ""
        return " | ".join(f"{t.track}:{t.question[:40]}" for t in self._buf)
