"""Smart scope + intent classifier (one cheap LLM call).

Upgrades the brittle lexical router: the model understands intent and decides
track + sensitive/bulk + in_scope. CRITICAL: it FAILS OPEN — if the model is
offline or returns junk, we fall back to the heuristic router (which is always
in_scope=True), so this never reintroduces the over-blocking we fixed earlier.
"""

from __future__ import annotations

from kgbot.llm import extract_json
from kgbot.orchestrator.router import Intent, route

CLASSIFY_SYS = (
    "You classify a question for an internal NGO data chatbot about the database "
    "'{db}'. Return ONLY JSON: "
    '{{"in_scope": true/false, "track": "metadata"|"sql"|"semantic"|"graph", '
    '"sensitive": true/false, "bulk": true/false}}.\n'
    "- in_scope: answerable from this database? Be GENEROUS — only false for "
    "clearly unrelated things (weather, jokes, general knowledge).\n"
    "- track: 'sql' for ANY request that reads/returns data rows — counts, totals, "
    "averages, trends, group-by (incl. Hinglish 'kitne X hain'), AND listing/showing "
    "rows or records ('list', 'show me', 'get me the top N rows', 'top/bottom N by X', "
    "'rows from the X table', 'show the table'); 'graph' for relationship/connection "
    "questions (how is X connected to Y, what is X related to); 'metadata' for 'what "
    "data do you have'; 'semantic' ONLY for describing/explaining ONE specific named "
    "record (e.g. 'tell me about project PR3440') when no rows/columns are requested.\n"
    "- sensitive: targets an individual or personal fields (a person's name, "
    "contact, or single-person data).\n"
    "- bulk: asks for all/every/entire records.\nNo prose."
)


def classify(question: str, db: str, llm, entities=None) -> Intent:
    if not llm.available():
        return route(question)                      # fail-open
    try:
        sys = CLASSIFY_SYS.format(db=db)
        if entities:
            sys += ("\nThe database contains these entities — a question about ANY of them is "
                    "in_scope: " + ", ".join(entities[:60]))
        raw = llm.chat(sys, question, temperature=0.0)
        j = extract_json(raw)
        if not j:
            return route(question)                  # fail-open
        track = j.get("track")
        if track not in ("metadata", "sql", "semantic", "graph"):
            track = route(question).track
        return Intent(
            track=track,
            sensitive=bool(j.get("sensitive", False)),
            bulk=bool(j.get("bulk", False)),
            in_scope=bool(j.get("in_scope", True)),
        )
    except Exception:
        return route(question)                      # fail-open
