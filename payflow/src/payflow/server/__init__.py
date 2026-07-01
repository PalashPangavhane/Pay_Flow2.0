"""PayFlow FastAPI backend — thin JSON layer over the importable ARGUS/GNN logic.

Each endpoint wraps one already-typed function from the payflow library; no
business logic lives here. RBAC is enforced via the `require_permission`
dependency (the real gate — the frontend only mirrors it for UX).

Run with:  payflow-server   (or: python -m payflow.server)
"""

from __future__ import annotations

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import rbac
from .state import get_state
from .serializers import (
    evidence_to_dict, metrics_to_dict, mismatch_to_dict, subgraph_to_dict,
)


# Request body models live at MODULE level (not inside create_app) so FastAPI
# can fully resolve them. Defining them inside the factory caused
# "TypeAdapter not fully defined" errors at request-validation time.
class AskRequest(BaseModel):
    question: str


class IbmChatRequest(BaseModel):
    question: str
    history: list[dict] = []


def create_app() -> FastAPI:
    app = FastAPI(
        title="PayFlow — ARGUS Intelligence API",
        version="0.3.0",
        description=(
            "Neuro-Symbolic fund-flow intelligence. The graph forces the truth "
            "of where money moved; the LLM only writes the story."
        ),
    )
    # Allow the Vite dev server (5173) and any localhost origin during dev.
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
        allow_headers=["*"],
    )

    # ─── RBAC dependency ──────────────────────────────────────────────────
    def require_permission(permission: str):
        """FastAPI dependency: resolve role from header, enforce a permission.

        Returns the resolved Role so handlers can tailor responses."""
        def _dep(x_payflow_role: str | None = Header(default=None, alias=rbac.ROLE_HEADER)):
            try:
                role = rbac.resolve_role_from_header(x_payflow_role)
            except rbac.RoleError as e:
                raise HTTPException(
                    status_code=403,
                    detail={"error": "unknown_role", "role": e.role,
                            "known": [r.key for r in rbac.all_roles()]},
                )
            if not rbac.has_permission(role, permission):
                raise HTTPException(
                    status_code=403,
                    detail={"error": "forbidden", "role": role.key,
                            "required_permission": permission,
                            "role_permissions": sorted(role.permissions)},
                )
            return role
        return _dep

    # ═══ ENDPOINTS ═══════════════════════════════════════════════════════

    @app.get("/api/health")
    def health():
        st = get_state()
        return {
            "status": "ok",
            "data_ready": st.ready,
            "checkpoint_loaded": st.checkpoint_loaded,
            "n_accounts": int(st.accounts.height) if st.accounts is not None else 0,
            "n_transactions": int(st.transactions.height) if st.transactions is not None else 0,
            "last_error": st.last_error,
        }

    @app.get("/api/rbac/roles")
    def roles():
        return {"roles": [rbac.role_profile(r) for r in rbac.all_roles()],
                "default": rbac.DEFAULT_ROLE}

    @app.get("/api/rbac/me")
    def whoami(role=Depends(require_permission("overview:view"))):
        return rbac.role_profile(role)

    # ── overview ──────────────────────────────────────────────────────────
    @app.get("/api/overview")
    def overview(role=Depends(require_permission("overview:view"))):
        st = get_state()
        if not st.ready:
            raise HTTPException(503, detail={"error": "data_not_ready",
                                              "hint": "run `payflow generate`"})
        rep = dict(st.generation_report)
        # Add model metrics if available.
        model_card = None
        if st.final_metrics:
            model_card = {
                "best_val_pr_auc": round(st.best_val_pr_auc, 4),
                "splits": {
                    k: metrics_to_dict(v) for k, v in st.final_metrics.items()
                },
            }
        # Flagged count from scored dict (preferred) else from labels.
        flagged = int(sum(st.scored.get("predicted", []))) if st.scored else rep.get("accounts_fraud", 0)
        return {
            "data": rep,
            "model": model_card,
            "flagged_accounts": flagged,
            "scored": st.checkpoint_loaded,
        }

    # ── top-risk accounts ─────────────────────────────────────────────────
    @app.get("/api/accounts/top")
    def top_accounts(
        k: int = Query(20, ge=1, le=500),
        role=Depends(require_permission("overview:view")),
    ):
        st = get_state()
        if not st.scored:
            raise HTTPException(503, detail={"error": "model_not_scored",
                                              "hint": "run `payflow train`"})
        from ..scoring import top_risky
        return {"accounts": top_risky(st.scored, k=k), "k": k}

    # ── investigate (deterministic evidence) ──────────────────────────────
    @app.get("/api/accounts/{account_id}/investigate")
    def investigate_account(
        account_id: int,
        role=Depends(require_permission("investigate:view")),
    ):
        st = get_state()
        if st.investigation_inputs is None:
            raise HTTPException(503, detail={"error": "investigation_not_ready"})
        from ..argus.investigate import investigate
        try:
            ctx, _ = investigate(st.investigation_inputs, account_id, skip_llm=True)
        except KeyError:
            raise HTTPException(404, detail={"error": "account_not_found",
                                             "account_id": account_id})
        return evidence_to_dict(ctx)

    # ── subgraph (graph viz data) ─────────────────────────────────────────
    @app.get("/api/accounts/{account_id}/subgraph")
    def account_subgraph(
        account_id: int,
        max_depth: int = Query(3, ge=1, le=4),
        role=Depends(require_permission("investigate:view")),
    ):
        st = get_state()
        if st.transactions is None:
            raise HTTPException(503, detail={"error": "transactions_not_loaded"})
        from ..argus.retrieval.subgraph import extract
        sub = extract(st.transactions, account_id, max_depth=max_depth)
        return subgraph_to_dict(sub)

    # ── SAR generation (GLM-5.2 grounded) ─────────────────────────────────
    @app.post("/api/accounts/{account_id}/sar")
    def generate_sar(
        account_id: int,
        role=Depends(require_permission("sar:generate")),
    ):
        st = get_state()
        if st.investigation_inputs is None:
            raise HTTPException(503, detail={"error": "investigation_not_ready"})
        from ..argus.investigate import investigate
        try:
            _, report = investigate(st.investigation_inputs, account_id, skip_llm=False)
        except KeyError:
            raise HTTPException(404, detail={"error": "account_not_found"})
        except Exception as e:
            raise HTTPException(502, detail={"error": "sar_generation_failed",
                                              "detail": str(e)})
        return {"report": report, "account_id": account_id,
                "generated_by": "ARGUS (GLM-5.2)"}

    # ── GraphRAG ask ──────────────────────────────────────────────────────
    @app.post("/api/ask")
    def ask(
        req: AskRequest = Body(...),
        role=Depends(require_permission("ask:use")),
    ):
        st = get_state()
        from ..argus.documents.policy_manual import PolicyStore
        from ..argus.retrieval.synthesis import answer
        store = PolicyStore.build(try_dense=True)
        try:
            res = answer(req.question, policy_store=store, inputs=st.investigation_inputs)
        except (RuntimeError, Exception) as e:
            # GLM-5.2 unreachable / key missing — surface cleanly so the UI
            # can show "needs GLM endpoint" instead of a raw 500.
            msg = str(e)
            if "AKG_LLM_API_KEY" in msg or "API_KEY" in msg:
                raise HTTPException(502, detail={
                    "error": "glm_not_configured",
                    "hint": "Set AKG_LLM_* env vars (the GLM-5.2 key) to enable ARGUS reasoning.",
                })
            raise HTTPException(502, detail={"error": "ask_failed", "detail": msg})
        return {
            "question": res.question,
            "intent": res.intent.value,
            "answer": res.answer,
            "policy_refs": res.policy_refs,
            "subgraph_used": res.subgraph_used,
            "account_id": res.account_id,
        }

    # ── similar accounts (embedding similarity) ───────────────────────────
    @app.get("/api/accounts/{account_id}/similar")
    def similar_accounts(
        account_id: int,
        k: int = Query(10, ge=1, le=50),
        role=Depends(require_permission("similar:view")),
    ):
        st = get_state()
        if not st.scored:
            raise HTTPException(503, detail={"error": "model_not_scored"})
        from ..scoring import find_similar
        return {"similar": find_similar(st.scored, account_id, k=k)}

    # ── per-dataset GraphSAGE metrics (real IBM/PaySim/synthetic numbers) ─
    @app.get("/api/models")
    def models_ep(role=Depends(require_permission("model:view"))):
        """Test metrics for each trained GraphSAGE (synthetic/ibm_aml/paysim)."""
        from .connected_kgs import model_metrics
        return {"models": model_metrics()}

    @app.get("/api/ibm/typologies")
    def ibm_typologies_ep(role=Depends(require_permission("overview:view"))):
        """IBM laundering-typology breakdown for the Overview."""
        from .connected_kgs import ibm_typologies
        try:
            return {"typologies": ibm_typologies()}
        except Exception as e:
            return {"typologies": [], "error": f"{type(e).__name__}: {e}"}

    # ── IBM AML FIU case files (real KG fraud cases + full STR reports) ───
    @app.get("/api/ibm/cases")
    def ibm_cases_ep(role=Depends(require_permission("investigate:view"))):
        """>=10 representative IBM laundering cases spanning all typologies —
        for the Investigations tab. Reads the real akg_ibm_aml KG."""
        from .ibm_cases import list_cases
        try:
            return {"cases": list_cases()}
        except Exception as e:  # KG cluster down → empty list, not a 500
            return {"cases": [], "error": f"{type(e).__name__}: {e}"}

    @app.get("/api/ibm/cases/{account_id}/report")
    def ibm_case_report_ep(account_id: int,
                           role=Depends(require_permission("investigate:view"))):
        """Full FIU/STR report for one IBM case (GLM-5.2, cached on disk).

        Gated on investigate:view — these are read-only evidence packages
        investigators view (pre-generated/cached), not new STR filings."""
        from .ibm_cases import get_report
        try:
            return get_report(account_id)
        except Exception as e:
            raise HTTPException(502, detail={"error": "fiu_report_failed",
                                             "detail": f"{type(e).__name__}: {e}"})

    @app.get("/api/ibm/cases/{account_id}/viz")
    def ibm_case_viz_ep(account_id: int,
                        role=Depends(require_permission("investigate:view"))):
        """Grounded visual evidence for a case — GLM picks charts, we supply data."""
        from .ibm_cases import case_visualizations
        try:
            return case_visualizations(account_id)
        except Exception as e:
            return {"account_id": account_id, "charts": [], "error": f"{type(e).__name__}: {e}"}

    @app.post("/api/ibm/cases/{account_id}/chat")
    def ibm_case_chat_ep(account_id: int, req: IbmChatRequest = Body(...),
                         role=Depends(require_permission("investigate:view"))):
        """Chat with the FIU report — manager follow-up Q&A grounded on the STR."""
        from .ibm_cases import chat_about
        try:
            answer = chat_about(account_id, req.question, req.history)
            return {"account_id": account_id, "answer": answer}
        except Exception as e:
            raise HTTPException(502, detail={"error": "fiu_chat_failed",
                                             "detail": f"{type(e).__name__}: {e}"})

    # ── connected KGs (the REAL Postgres knowledge graphs, live stats) ────
    @app.get("/api/connected-kgs")
    def connected_kgs_ep(role=Depends(require_permission("overview:view"))):
        """The real KGs adaptive-kg materialized (IBM AML, PaySim), with live
        counts. Powers the Overview 'connected databases' box. Independent of
        the synthetic demo data the other endpoints serve."""
        from .connected_kgs import connected_kgs
        return {"kgs": connected_kgs()}

    # ── knowledge graph (the ingestion pipeline's output ontology) ────────
    @app.get("/api/knowledge-graph")
    def knowledge_graph(role=Depends(require_permission("overview:view"))):
        """The fund-flow knowledge graph adaptive-kg builds from the data.

        Returns the ontology (entity types + edge types with attributes) plus a
        live sample subgraph of the actual materialized accounts/transactions,
        so the Knowledge Graph tab visualizes BOTH the schema and real data."""
        from .kg_ontology import build_kg_view
        st = get_state()
        return build_kg_view(st)

    # ── global transaction graph (the full-network "sphere" view) ─────────
    @app.get("/api/knowledge-graph/global")
    def global_graph(
        n: int = Query(300, ge=20, le=1500),
        role=Depends(require_permission("overview:view")),
    ):
        """A large sample of the WHOLE transaction network (not per-account).

        This powers the full-network 'sphere' visualization Swayam asked for —
        unlike the per-account k-hop subgraph, this spans many accounts so the
        global topology (mule rings, layering chains) is visible at once. We
        bias the sample toward flagged accounts + their neighbours so the fraud
        structure is visible, then cap nodes for renderability."""
        from .kg_ontology import build_global_subgraph
        st = get_state()
        return build_global_subgraph(st, n=n)

    return app


# A module-level app for `uvicorn payflow.server:app` if desired.
app = create_app()
