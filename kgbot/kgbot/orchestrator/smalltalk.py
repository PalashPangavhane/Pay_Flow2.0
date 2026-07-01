"""Smalltalk / discovery handler — greetings, thanks, help, goodbye.

Runs BEFORE the scope classifier so a friendly "hi" never gets an
"out of scope" redirect. Also generates sample questions from the live entity
list so users know what they can ask. No LLM call.
"""

from __future__ import annotations

import re

_GREET = re.compile(r"^\s*(hi+|hello+|hey+|yo|namaste|salaam|good\s+(morning|afternoon|evening))\b", re.IGNORECASE)
_THANKS = re.compile(r"\b(thanks|thank you|thx|shukriya|dhanyavaad)\b", re.IGNORECASE)
_HELP = re.compile(r"\b(help|what can you do|who are you|what are you|what do you do|how do you work|capabilities)\b", re.IGNORECASE)
_BYE = re.compile(r"^\s*(bye|goodbye|see you|good night)\b", re.IGNORECASE)


def classify_smalltalk(q: str) -> str | None:
    # A real question wrapped in pleasantries ("hi bhai, total kitne enrollments? thx")
    # is NOT smalltalk. Strip EVERY greeting/thanks/bye/help marker and look at what
    # remains: if 3+ substantive words are left, a real question rides under the
    # pleasantry, so don't short-circuit to a canned reply. Only content-free
    # pleasantries are smalltalk. (Previously only the greeting PREFIX had this
    # guard, so a polite "…? thanks" SUFFIX swallowed the whole question.)
    rest = q
    for pat in (_GREET, _BYE, _HELP, _THANKS):
        rest = pat.sub(" ", rest)
    if len(re.findall(r"[a-z0-9]+", rest.lower())) >= 3:
        return None
    if _GREET.search(q):
        return "greeting"
    if _BYE.search(q):
        return "bye"
    if _HELP.search(q):
        return "help"
    if _THANKS.search(q):
        return "thanks"
    return None


def sample_questions(entities: list[str]) -> list[str]:
    qs: list[str] = []
    for e in entities[:2]:
        qs.append(f"how many {e}?")
        qs.append(f"tell me about {e}")
    return qs[:4]


def respond(kind: str, db: str, entities: list[str]) -> str:
    ents = ", ".join(entities[:8]) if entities else "(none loaded)"
    tries = " · ".join(f'"{x}"' for x in sample_questions(entities))
    if kind == "greeting":
        return (f"Hi! I'm the **{db}** data assistant. I can answer questions about: "
                f"{ents}.\nTry: {tries}")
    if kind == "help":
        return (f"I answer questions over the **{db}** knowledge graph (entities: {ents}). "
                f"I can count and aggregate, describe specific records, and I enforce "
                f"privacy guardrails on every answer.\nTry: {tries}")
    if kind == "thanks":
        return "You're welcome — ask me anything else about the data."
    if kind == "bye":
        return "Goodbye!"
    return ""
