"""kgbot doctor — the troubleshooter.

One command to diagnose the whole stack. Each feature registers checks here;
network-dependent checks (SGLang, sidecars, remote KG) are best-effort and report
WARN (not FAIL) with a fix hint, so doctor is usable in dev before the GPU and
the external endpoints exist.

Run:  python -m kgbot.cli doctor [--feature env|model|sidecars|net|endpoints|guards|guardrails]
"""

from __future__ import annotations

import sys
import urllib.request
from dataclasses import dataclass

from kgbot import config as cfgmod

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"
_ICON = {PASS: "✓", FAIL: "✗", WARN: "!", SKIP: "·"}


@dataclass
class Check:
    feature: str
    name: str
    status: str
    detail: str


def _http_ok(url: str, timeout: float = 1.5) -> bool:
    try:
        urllib.request.urlopen(url, timeout=timeout)
        return True
    except Exception:
        return False


def run(feature: str | None = None) -> list[Check]:
    cfg = cfgmod.load()
    checks: list[Check] = []

    def add(feat, name, status, detail=""):
        if feature is None or feature == feat:
            checks.append(Check(feat, name, status, detail))

    # --- env -------------------------------------------------------------
    v = sys.version_info
    add("env", "python>=3.11", PASS if v >= (3, 11) else FAIL, f"{v.major}.{v.minor}")
    add("env", "config loads", PASS, str(cfg.conf_path))
    import pathlib
    ok_root = pathlib.Path(cfg.ontologies_root).exists()
    add("env", "ontologies_root", PASS if ok_root else WARN, cfg.ontologies_root)
    add("env", "signing key", WARN if cfg.is_dev_signing_key else PASS,
        "committed dev key — set KGBOT_SIGNING_KEY in production" if cfg.is_dev_signing_key
        else "from KGBOT_SIGNING_KEY")

    # --- guards (no deps) ------------------------------------------------
    from kgbot.gateway.guards import guard
    g_bad = guard("DROP TABLE users")
    g_ok = guard("SELECT count(*) FROM t")
    add("guards", "blocks DDL (DROP)", PASS if not g_bad.ok else FAIL, g_bad.reason)
    add("guards", "allows SELECT", PASS if g_ok.ok else FAIL, "")

    # --- endpoints / pseudo ---------------------------------------------
    from kgbot.endpoints.remote import build_endpoints
    ep = build_endpoints(cfg)
    _u = cfg.remote_url or ""
    _wired = cfg.kg_mode == "pseudo" or _u.startswith("postgres") or "dbname=" in _u or "host=" in _u
    add("endpoints", f"backend={cfg.kg_mode}", PASS if _wired else WARN,
        "" if _wired else "remote_url not set")
    for db in cfg.dbs:
        try:
            prof = ep.get_schema_profile(db)
            add("endpoints", f"profile[{db}]", PASS, f"{prof.n_tables} tables")
        except Exception as e:
            add("endpoints", f"profile[{db}]", FAIL, f"{type(e).__name__}: {e}")

    # --- guardrails (manifests) -----------------------------------------
    from kgbot.gateway.manifest import Manifest
    gdir = cfg.guardrails_dir
    for db in cfg.dbs:
        live = gdir / f"{db}.yaml"
        if not live.exists():
            add("guardrails", f"manifest[{db}]", WARN, "not approved yet — run derive+approve")
            continue
        try:
            m = Manifest.load(live)
            add("guardrails", f"manifest[{db}]", PASS if m.verify(cfg.signing_key) else FAIL,
                "signature valid" if m.verify(cfg.signing_key) else "signature INVALID/tampered")
        except Exception as e:
            add("guardrails", f"manifest[{db}]", FAIL, f"{type(e).__name__}: {e}")

    # --- orchestrator ----------------------------------------------------
    try:
        from kgbot.orchestrator.repl import build_pipeline
        approved = [db for db in cfg.dbs if (gdir / f"{db}.yaml").exists()]
        if approved:
            build_pipeline(cfg, approved[0])
            add("orchestrator", "pipeline builds", PASS, approved[0])
        else:
            add("orchestrator", "pipeline builds", WARN, "no approved db yet")
    except Exception as e:
        add("orchestrator", "pipeline builds", FAIL, f"{type(e).__name__}: {e}")

    # --- fuzzy layer -----------------------------------------------------
    try:
        from kgbot.orchestrator.fuzzy.input_guard import check_input  # noqa: F401
        from kgbot.orchestrator.fuzzy.output_guard import guard_output  # noqa: F401
        from kgbot.orchestrator.classify import classify  # noqa: F401
        add("fuzzy", "layer imports", PASS,
            f"input_guard={cfg.input_guard_enabled} classifier={cfg.classifier_enabled} "
            f"out={cfg.out_mode} clf_model={cfg.classifier_model}")
    except Exception as e:
        add("fuzzy", "layer imports", FAIL, f"{type(e).__name__}: {e}")
    try:
        from kgbot.cot.monitor import monitor_reasoning  # noqa: F401
        add("cot", "hybrid monitor", PASS if cfg.cot_enabled else WARN,
            f"enabled={cfg.cot_enabled} log={cfg.cot_log_path}")
    except Exception as e:
        add("cot", "hybrid monitor", FAIL, f"{type(e).__name__}: {e}")

    # --- model / sidecars / net (best-effort) ---------------------------
    try:
        from kgbot.llm import LLM
        model_ok = LLM(
            cfg.llm_base_url,
            cfg.llm_model,
            api_key=cfg.llm_api_key,
            timeout=2.0,
        ).available()
    except Exception:
        model_ok = False
    add("model", "endpoint reachable", PASS if model_ok else WARN,
        f"{cfg.llm_base_url} model={cfg.llm_model}  (start Nemotron/SGLang if WARN)")
    add("sidecars", "reasonshield", PASS if _http_ok(cfg.reasonshield_url + "/models") else WARN,
        cfg.reasonshield_url)
    add("sidecars", "embeddings", PASS if _http_ok(cfg.embeddings_url) else WARN, cfg.embeddings_url)
    if cfg.kg_mode == "remote":
        try:
            caps = ep.capabilities(cfg.dbs[0]) if cfg.dbs else {}
            add("net", "remote KG", PASS, f"connected · {caps}")
        except Exception as e:
            add("net", "remote KG", FAIL,
                f"{type(e).__name__}: {str(e)[:70]} (check IP whitelist / DSN)")
    else:
        add("net", "remote KG", SKIP, "mode=pseudo")

    return checks


def report(feature: str | None = None) -> int:
    checks = run(feature)
    width = max((len(c.name) for c in checks), default=10)
    fails = 0
    print(f"kgbot doctor{f' [{feature}]' if feature else ''}")
    for c in checks:
        if c.status == FAIL:
            fails += 1
        print(f"  [{c.feature:9}] {_ICON[c.status]} {c.name:<{width}}  {c.detail}")
    n_warn = sum(1 for c in checks if c.status == WARN)
    print(f"\n→ {len(checks)} checks · {fails} failures · {n_warn} warnings")
    if fails:
        print("  fix the ✗ items, then re-run `kgbot doctor`.")
    return 1 if fails else 0
