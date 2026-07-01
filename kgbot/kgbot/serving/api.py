"""HTTP API for the kgbot chatbot — a thin wrapper around the same `turn()`
the terminal REPL uses, so a website can talk to the bot over JSON.

Why a server YOU host (not a library your friend imports): a turn needs three
live backends — the LLM (SGLang), the embeddings service, and Postgres. The
website can't run those; it just POSTs questions to this API and renders the
answer. The web app develops against one stable contract and never touches the
model, the DB, or this repo.

Run:
    KGBOT_KG_MODE=remote \
    KGBOT_SIGNING_KEY=... \
    KGBOT_API_KEY=<shared-secret> \
    python3 -m kgbot.serving.api            # serves on 0.0.0.0:8088

Contract (all POST/GET return JSON):
    GET  /health                 → {ok, model_online, kg_mode, dbs}
    GET  /dbs                    → {dbs: [...]}                     (auth)
    POST /chat                   → {answer, refused, reason, shape, steps, db, session_id}
         body: {db, question, session_id?, tier?}                  (auth)

Auth: send the shared secret as  `X-API-Key: <key>`  or
      `Authorization: Bearer <key>`. Set it via env KGBOT_API_KEY; if unset, a
      random key is generated and printed at startup (set the env for a stable
      one).

Access tier: pinned SERVER-SIDE (env KGBOT_API_TIER, default 2 = full access,
matching a complete-access terminal session). A client MAY request a LOWER tier
per call but can NEVER exceed the server max — so the gateway's per-tier PII
masking / k-anonymity / SELECT-only guards always apply and can't be escalated
from the web.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from kgbot import config as cfgmod
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.manifest import Manifest, RefuseToServe, load_verified
from kgbot.gateway.proxy import GuardedGateway
from kgbot.llm import LLM
from kgbot.memory import Memory
from kgbot.orchestrator.repl import build_pipeline
from kgbot.orchestrator.turn import turn as run_turn

# ── server-wide config (read once) ───────────────────────────────────────
SERVER_MAX_TIER = int(os.environ.get("KGBOT_API_TIER", "2"))
API_KEY = os.environ.get("KGBOT_API_KEY") or secrets.token_urlsafe(24)
_API_KEY_WAS_GENERATED = "KGBOT_API_KEY" not in os.environ
MAX_SESSIONS = int(os.environ.get("KGBOT_API_MAX_SESSIONS", "2000"))
# Bound concurrency into the single shared model (this server is the model host).
MODEL_SEM = asyncio.Semaphore(int(os.environ.get("KGBOT_MODEL_CONCURRENCY", "1")))
# Which engine answers a turn:
#   "agent"    → orchestrator.turn() = the `kgbot chat2` terminal (tool-calling agent).
#   "pipeline" → build_pipeline + pipe.turn = the `kgbot chat` terminal (streams tokens).
# Default agent (matches chat2). The agent path does NOT stream tokens.
_ENGINE = os.environ.get("KGBOT_API_ENGINE", "agent").lower()

cfg = cfgmod.load()
_endpoints = build_endpoints(cfg)
_llm = LLM(cfg.llm_base_url, cfg.llm_model, num_ctx=cfg.llm_num_ctx,
           api_key=cfg.llm_api_key, timeout=cfg.llm_timeout)


def _discover_gateways() -> dict[str, GuardedGateway]:
    """Build a verified gateway for EVERY KG whose signed manifest validates —
    not just cfg.dbs — so all available knowledge graphs are exposed. A manifest
    that is missing or fails signature verification is skipped (logged), never
    served: an unsigned KG must not be reachable over the network."""
    out: dict[str, GuardedGateway] = {}
    seen: set[str] = set()
    candidates = list(cfg.dbs or [])
    for p in sorted(cfg.guardrails_dir.glob("*.yaml")):
        name = p.stem
        if name.endswith((".draft", ".pii")) or "." in name:
            continue  # skip finance.draft.yaml / finance.pii.yaml etc.
        if name not in candidates:
            candidates.append(name)
    for name in candidates:
        if name.endswith((".draft", ".pii")) or "." in name:
            continue  # never expose draft/PII overlay manifests through the web API
        if name in seen:
            continue
        seen.add(name)
        path = cfg.guardrails_dir / f"{name}.yaml"
        if not path.exists():
            continue
        try:
            m = load_verified(path, cfg.signing_key)
            out[name] = GuardedGateway(_endpoints, m, cfg.signing_key)
        except Exception as e:
            # missing, signature-invalid, OR legacy/malformed manifest schema —
            # skip it (never serve an unverified KG), don't crash the server.
            print(f"[api] skip db '{name}': {type(e).__name__}: {e}")
    return out


_gateways = _discover_gateways()

# per-(db, session) PIPELINE cache (bounded LRU). A stable session_id gets the
# SAME pipeline across turns, so its Memory carries follow-up context — exactly
# like one `kgbot chat` terminal session. No session_id → a fresh pipeline per
# call (stateless). Each entry carries a Lock so two turns on one session never
# mutate the same Memory concurrently (FastAPI runs sync routes in a threadpool).
_pipes: "OrderedDict[tuple[str, str], tuple]" = OrderedDict()
_pipes_lock = threading.Lock()


def _pipeline_for(db: str, session_id: str | None):
    """Return (pipe, lock). build_pipeline raises if the db's manifest is unsigned."""
    if not session_id:
        pipe, _ = build_pipeline(cfg, db)
        return pipe, threading.Lock()
    key = (db, session_id)
    with _pipes_lock:
        entry = _pipes.get(key)
        if entry is None:
            pipe, _ = build_pipeline(cfg, db)
            entry = (pipe, threading.Lock())
            _pipes[key] = entry
            while len(_pipes) > MAX_SESSIONS:
                _pipes.popitem(last=False)  # evict oldest
        else:
            _pipes.move_to_end(key)
        return entry


# per-(db, session) MEMORY cache for the AGENT path (turn() takes a Memory for
# follow-up context, like one `kgbot chat2` session). Each entry carries a Lock so
# concurrent turns on one session don't mutate the same Memory.
_mems: "OrderedDict[tuple[str, str], tuple]" = OrderedDict()
_mems_lock = threading.Lock()


def _memory_for(db: str, session_id: str | None):
    """Return (memory, lock) for the agent path."""
    if not session_id:
        return Memory(max_items=cfg.memory_max_items), threading.Lock()
    key = (db, session_id)
    with _mems_lock:
        entry = _mems.get(key)
        if entry is None:
            entry = (Memory(max_items=cfg.memory_max_items), threading.Lock())
            _mems[key] = entry
            while len(_mems) > MAX_SESSIONS:
                _mems.popitem(last=False)
        else:
            _mems.move_to_end(key)
        return entry


# ── auth ──────────────────────────────────────────────────────────────────
def require_key(x_api_key: str | None = Header(default=None),
                authorization: str | None = Header(default=None)) -> None:
    supplied = x_api_key
    if not supplied and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not supplied or not secrets.compare_digest(supplied, API_KEY):
        raise HTTPException(status_code=401, detail="missing or invalid API key")


# ── schemas ─────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    db: str = Field(..., description="knowledge graph to query, e.g. 'mydb'")
    question: str = Field(..., min_length=1, description="the user's question")
    session_id: str | None = Field(None, description="stable id for follow-up context")
    tier: int | None = Field(None, description="optional; capped at the server max tier")


class ChatResponse(BaseModel):
    answer: str
    refused: bool = False
    reason: str = ""
    shape: str = ""
    steps: int = 0
    db: str
    session_id: str | None = None
    sql: str | None = None         # last executed SQL (trace / future dashboard pinning)
    rowcount: int | None = None    # post-guard row count (client cross-DB fallback)


# parse "… N rows" out of the pipeline's gateway-guard trace line.
_ROW_RE = re.compile(r"(\d+)\s*row")


# ── app ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="kgbot API", version="1.0",
              description="Ask analytical questions over the knowledge graphs.")
# Dev-friendly CORS so a browser app can call directly. Restrict allow_origins
# to the website's origin in production (or call from the web app's backend).
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("KGBOT_API_CORS", "*").split(","),
    allow_methods=["*"], allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    """Unauthenticated liveness + capability probe (no data, safe to expose)."""
    return {
        "ok": True,
        "model_online": _llm.available(),
        "kg_mode": cfg.kg_mode,
        "dbs": sorted(_gateways.keys()),
        "max_tier": SERVER_MAX_TIER,
    }


@app.get("/dbs", dependencies=[Depends(require_key)])
def list_dbs() -> dict:
    return {"dbs": sorted(_gateways.keys())}


def _extract_sql(ans) -> str | None:
    """Best-effort: pull the SQL the agent ran out of its trace (a query_sql tool call)."""
    for st in getattr(ans, "trace", []) or []:
        if getattr(st, "kind", "") == "tool_call" and "sql" in (getattr(st, "name", "") or "").lower():
            args = getattr(st, "args", {}) or {}
            sql = args.get("sql") if isinstance(args, dict) else None
            if sql:
                return str(sql)
            d = getattr(st, "detail", "") or ""
            if d:
                return d
    return None


def _run_agent(db: str, session_id: str | None, question: str, tier: int):
    """AGENT path = `kgbot chat2` (orchestrator.turn, tool-calling). Per-session
    Memory + lock for follow-up context."""
    mem, lock = _memory_for(db, session_id)
    with lock:
        return run_turn(question, db=db, tier=tier, gateway=_gateways[db],
                        llm=_llm, memory=mem)


def _run_pipeline(db: str, session_id: str | None, question: str, tier: int):
    """PIPELINE path = `kgbot chat`. Returns (ans, sql, rowcount) — sql/rowcount
    captured off the trace (the terminal attaches a tracer too; never changes text)."""
    cap = {"sql": None, "rowcount": None}

    def _capture(stage: str, detail: str = "") -> None:
        if stage == "sql":
            cap["sql"] = detail
        elif stage == "gateway-guard":
            m = _ROW_RE.search(detail or "")
            if m:
                cap["rowcount"] = int(m.group(1))

    pipe, lock = _pipeline_for(db, session_id)
    with lock:
        prev = getattr(pipe, "trace", None)
        pipe.trace = _capture
        try:
            ans = pipe.turn(question, tier)
        finally:
            pipe.trace = prev
    return ans, cap["sql"], cap["rowcount"]


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_key)])
def chat(req: ChatRequest) -> ChatResponse:
    """One blocking turn. Engine = KGBOT_API_ENGINE (default 'agent' = `kgbot chat2`)."""
    if req.db not in _gateways:
        raise HTTPException(status_code=404,
                            detail=f"unknown db '{req.db}'; available: {sorted(_gateways)}")
    # tier: server max by default; a client may ask for LOWER but never higher.
    tier = SERVER_MAX_TIER if req.tier is None else min(int(req.tier), SERVER_MAX_TIER)
    try:
        if _ENGINE == "pipeline":
            ans, sql, rowcount = _run_pipeline(req.db, req.session_id, req.question, tier)
            shape = getattr(ans, "track", "") or ""        # pipeline Answer.track
            steps = 0
        else:
            ans = _run_agent(req.db, req.session_id, req.question, tier)
            sql, rowcount = _extract_sql(ans), None         # agent Answer
            shape = getattr(ans, "shape", "") or ""
            steps = int(getattr(ans, "steps", 0) or 0)
    except Exception as e:  # never leak a stack trace to the web client
        raise HTTPException(status_code=500, detail=f"turn failed: {type(e).__name__}: {e}")
    return ChatResponse(
        answer=ans.text or "", refused=bool(getattr(ans, "refused", False)),
        reason=getattr(ans, "reason", "") or "", shape=shape, steps=steps,
        db=req.db, session_id=req.session_id, sql=sql, rowcount=rowcount,
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def _stream_agent(db: str, conv: str, question: str, tier: int):
    """Stream ONE AGENT turn (kgbot chat2). The agent collects its trace and returns
    a finished Answer (no live token callback), so we run it, then emit its trace
    steps as `stage` events + the terminal `answer`. No `delta` (the agent doesn't
    stream tokens — that's the pipeline engine)."""
    loop = asyncio.get_running_loop()
    yield _sse("start", {"db": db, "conversation_id": conv, "tier": tier})
    if MODEL_SEM.locked():
        yield _sse("queued", {"conversation_id": conv})
    ans = err = None
    async with MODEL_SEM:
        try:
            ans = await loop.run_in_executor(None, _run_agent, db, conv, question, tier)
        except Exception as e:
            err = e
    if ans is not None:
        for st in getattr(ans, "trace", []) or []:
            detail = f"{getattr(st, 'name', '') or ''}: {getattr(st, 'detail', '') or ''}".strip(" :")
            yield _sse("stage", {"stage": getattr(st, "kind", "") or "step", "detail": detail,
                                 "t": round((getattr(st, "elapsed_ms", 0) or 0) / 1000, 3)})
        yield _sse("answer", {"text": ans.text or "", "track": getattr(ans, "shape", "") or "",
                              "refused": bool(getattr(ans, "refused", False)), "db": db,
                              "sql": _extract_sql(ans), "rowcount": None, "t": 0})
    else:
        yield _sse("failure", {"kind": type(err).__name__ if err else "Error",
                               "message": str(err) if err else "stream ended with no answer",
                               "fatal": False})
    yield _sse("end", {"conversation_id": conv})


async def _stream_turn(db: str, conv: str, question: str, tier: int):
    """Stream ONE pipeline turn as SSE: start · stage · delta · answer · end.

    Runs `pipe.turn` in a worker thread (it blocks on model I/O) with a tracer that
    hands trace events back to the loop; the pipeline's `_synth` emits `answer-delta`
    for progressive rendering. The terminal `answer` carries the canonical text + the
    captured SQL/rowcount. Identical engine to `kgbot chat` — just streamed."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    cap = {"sql": None, "rowcount": None}
    t0 = time.monotonic()

    def tracer(stage: str, detail: str = "") -> None:
        if stage == "answer-delta":                 # progressive answer tokens
            loop.call_soon_threadsafe(q.put_nowait, ("delta", detail or ""))
            return
        if stage == "sql":
            cap["sql"] = detail
        elif stage == "gateway-guard":
            m = _ROW_RE.search(detail or "")
            if m:
                cap["rowcount"] = int(m.group(1))
        loop.call_soon_threadsafe(q.put_nowait, ("stage",
            {"stage": stage, "detail": detail or "", "t": round(time.monotonic() - t0, 3)}))

    def worker() -> None:
        try:
            pipe, lock = _pipeline_for(db, conv)
            with lock:                              # one turn per session
                prev = getattr(pipe, "trace", None)
                pipe.trace = tracer
                try:
                    ans = pipe.turn(question, tier)
                finally:
                    pipe.trace = prev
            loop.call_soon_threadsafe(q.put_nowait, ("done", ans))
        except Exception as e:                      # fail closed
            loop.call_soon_threadsafe(q.put_nowait, ("error", e))

    yield _sse("start", {"db": db, "conversation_id": conv, "tier": tier})
    if MODEL_SEM.locked():
        yield _sse("queued", {"conversation_id": conv})
    ans = err = None
    async with MODEL_SEM:
        fut = loop.run_in_executor(None, worker)
        while True:
            typ, payload = await q.get()
            if typ == "delta":
                yield _sse("delta", {"chunk": payload})
            elif typ == "stage":
                yield _sse("stage", payload)
            elif typ == "done":
                ans = payload
                break
            elif typ == "error":
                err = payload
                break
        await fut
    if ans is not None and getattr(ans, "clarify", None):
        # HITL: the engine wants the user to disambiguate (e.g. a name value).
        yield _sse("clarify", {**ans.clarify, "db": db, "conversation_id": conv})
    elif ans is not None:
        yield _sse("answer", {"text": ans.text or "", "track": getattr(ans, "track", "") or "",
                              "refused": bool(getattr(ans, "refused", False)), "db": db,
                              "sql": cap["sql"], "rowcount": cap["rowcount"],
                              "t": round(time.monotonic() - t0, 3)})
    else:
        yield _sse("failure", {"kind": type(err).__name__ if err else "Error",
                               "message": str(err) if err else "stream ended with no answer",
                               "fatal": False})
    yield _sse("end", {"conversation_id": conv})


@app.get("/chat/stream", dependencies=[Depends(require_key)])
async def chat_stream(q: str, db: str, session_id: str | None = None,
                      tier: int | None = None) -> StreamingResponse:
    """SSE stream of one turn (same engine as POST /chat, just progressive).

    Query params: q (question), db, session_id (stable id for follow-up context),
    tier (capped at the server max). Auth via X-API-Key / Bearer like the rest."""
    if db not in _gateways:
        raise HTTPException(status_code=404,
                            detail=f"unknown db '{db}'; available: {sorted(_gateways)}")
    t = SERVER_MAX_TIER if tier is None else min(int(tier), SERVER_MAX_TIER)
    conv = session_id or secrets.token_hex(8)
    gen = _stream_turn(db, conv, q, t) if _ENGINE == "pipeline" else _stream_agent(db, conv, q, t)
    return StreamingResponse(
        gen, media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"},
    )


# ── admin: KB lifecycle + table protection ─────────────────────────────────
# These edit the LIVE signed manifest (real kgbot's guardrails_dir — the single
# source of truth the API serves) and flush warm state so changes take effect with
# no restart. The magicai BFF proxies them behind its own admin-principal check.
def _reload_db(db: str | None = None) -> None:
    """Flush warm state: drop per-(db,session) pipelines/memories, rebuild gateways.
    Without this, `_gateways` (built once at import) keeps serving a deleted/edited KB."""
    global _gateways
    for cache in (_pipes, _mems):
        for k in [k for k in cache if db is None or k[0] == db]:
            cache.pop(k, None)
    _gateways = _discover_gateways()


def _manifest_path(db: str) -> Path:
    return cfg.guardrails_dir / f"{db}.yaml"


@app.post("/admin/reload", dependencies=[Depends(require_key)])
def admin_reload(db: str | None = None) -> dict:
    """Re-scan signed manifests + flush caches (call after editing/deleting a DB)."""
    _reload_db(db)
    return {"ok": True, "dbs": sorted(_gateways)}


@app.get("/admin/tables", dependencies=[Depends(require_key)])
def admin_tables(db: str) -> dict:
    """List entity_/edge_ tables for a DB + which are admin-disabled."""
    gw = _gateways.get(db)
    if gw is None:
        raise HTTPException(status_code=404, detail=f"unknown db '{db}'")
    try:
        cat = _endpoints.column_catalog(db) or {}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"catalog failed: {type(e).__name__}: {e}")
    disabled = gw.m.disabled_set()
    tables = sorted(t for t in cat if t.startswith(("entity_", "edge_")))
    return {"db": db, "tables": [{"name": t, "disabled": t.lower() in disabled} for t in tables]}


class TablesReq(BaseModel):
    db: str = Field(..., description="knowledge graph")
    disable: list[str] = Field(default_factory=list)
    enable: list[str] = Field(default_factory=list)


@app.post("/admin/tables", dependencies=[Depends(require_key)])
def admin_set_tables(req: TablesReq) -> dict:
    """Toggle table protection: edit the live manifest's disabled_tables, RE-SIGN, reload.
    A non-empty disabled list is signature-covered (tamper → refuse to serve)."""
    path = _manifest_path(req.db)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"no manifest for '{req.db}'")
    m = Manifest.load(path)
    cur = {str(t).lower() for t in (m.disabled_tables or [])}
    cur |= {t.lower() for t in req.disable}
    cur -= {t.lower() for t in req.enable}
    m.disabled_tables = sorted(cur)
    m.signature = None
    m.sign(cfg.signing_key)
    m.save(path)
    _reload_db(req.db)
    return {"db": req.db, "disabled": m.disabled_tables}


@app.get("/admin/schema", dependencies=[Depends(require_key)])
def admin_schema(db: str) -> dict:
    """Schema graph (entity nodes + typed edges) from the ontology profile — for KG-viz.
    The real engine's profile (the clone's can be stale/edge-less)."""
    if db not in _gateways:
        raise HTTPException(status_code=404, detail=f"unknown db '{db}'")
    try:
        prof = _endpoints.get_schema_profile(db)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    nodes = [{"name": em.name, "snake": getattr(em, "snake", ""),
              "source_table": getattr(em, "source_table", "")} for em in prof.entity_meta]
    edges = [{"from": e.from_entity, "to": e.to_entity, "name": e.name,
              "via_table": getattr(e, "via_table", None)} for e in prof.edge_meta]
    # Physical tables + columns (for the ER diagram). The real engine's profile is
    # complete where the clone's can be stale/partial (e.g. finance dimension tables).
    tables = [{
        "name": (getattr(t, "table", None) or t.name),
        "row_count": getattr(t, "row_count", None),
        "columns": [{"name": c.name, "type": c.type,
                     "is_pk": bool(getattr(c, "is_pk", False)),
                     "pii": bool(getattr(c, "pii", False))} for c in getattr(t, "columns", [])],
    } for t in getattr(prof, "tables", [])]
    return {"db": db, "nodes": nodes, "edges": edges, "tables": tables}


@app.get("/admin/delete-preview", dependencies=[Depends(require_key)])
def admin_delete_preview(db: str) -> dict:
    gd = cfg.guardrails_dir
    onto = Path(cfg.ontologies_root) / db
    files = [str(gd / fn) for fn in (f"{db}.yaml", f"{db}.draft.yaml", f"{db}.pii.yaml")
             if (gd / fn).exists()]
    return {"db": db, "manifests": files,
            "ontology_dir": str(onto) if onto.exists() else None,
            "tables_kept": True, "note": "soft de-index — Postgres akg_<db> tables are kept (recoverable)"}


@app.post("/admin/delete", dependencies=[Depends(require_key)])
def admin_delete(db: str) -> dict:
    """Soft de-index: archive manifest + ontology (recoverable), REMOVE the manifest
    (de-registers — this is the trigger), flush warm state. KEEPS akg_<db> tables."""
    if db not in _gateways and not _manifest_path(db).exists():
        raise HTTPException(status_code=404, detail=f"unknown db '{db}'")
    dest = cfg.guardrails_dir.parent / "deleted" / f"{db}-{int(time.time())}"
    dest.mkdir(parents=True, exist_ok=True)
    gd = cfg.guardrails_dir
    moved = []
    for fn in (f"{db}.yaml", f"{db}.draft.yaml", f"{db}.pii.yaml"):
        p = gd / fn
        if p.exists():
            shutil.move(str(p), str(dest / fn)); moved.append(fn)   # removing manifest de-registers
    onto = Path(cfg.ontologies_root) / db
    if onto.exists():
        shutil.move(str(onto), str(dest / "ontology"))
    _reload_db(db)
    return {"db": db, "archived_to": str(dest), "archived": moved, "dbs": sorted(_gateways)}


class EditReq(BaseModel):
    db: str
    keywords: list[str] | None = None     # router scope_vocab (db=auto routing signal)


@app.post("/admin/edit", dependencies=[Depends(require_key)])
def admin_edit(req: EditReq) -> dict:
    """Edit a KB's router keywords (manifest scope_vocab), RE-SIGN, reload."""
    path = _manifest_path(req.db)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"no manifest for '{req.db}'")
    m = Manifest.load(path)
    if req.keywords is not None:
        m.scope_vocab = list(req.keywords)
    m.signature = None
    m.sign(cfg.signing_key)
    m.save(path)
    _reload_db(req.db)
    return {"db": req.db, "scope_vocab": m.scope_vocab}


def main() -> None:
    import uvicorn
    host = os.environ.get("KGBOT_API_HOST", "0.0.0.0")
    port = int(os.environ.get("KGBOT_API_PORT", "8088"))
    print(f"[api] kgbot API · dbs={sorted(_gateways)} · max_tier={SERVER_MAX_TIER} "
          f"· kg_mode={cfg.kg_mode} · model_online={_llm.available()}")
    if _API_KEY_WAS_GENERATED:
        print("[api] ⚠ KGBOT_API_KEY not set — generated a temporary key for this run:")
        print(f"[api]      {API_KEY}")
        print("[api]   Set KGBOT_API_KEY in the env for a stable key your friend can reuse.")
    print(f"[api] listening on http://{host}:{port}  (interactive docs at /docs)")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
