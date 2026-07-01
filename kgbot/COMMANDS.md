# kgbot — command reference

Everything you need, from adding a database to chatting to self-troubleshooting.
The shared Nemotron NVFP4/SGLang model does the work, so you don't need Claude for this.

> Prereqs: activate the venv, and point at the real KG with `KGBOT_KG_MODE=remote`.
> `chat.sh` already sets `remote`. All commands are `python -m kgbot.cli <cmd>` (or use `./chat.sh`).

---

## 1. Add a NEW database (onboarding)

Your friend's adaptive-kg builds the KG first (`akg discover <db>` + `akg build <db>` →
writes `ontologies/<db>/profile.json` + the `akg_<db>` schema). Then:

```bash
# one-step: derive guardrails → review → sign → go live → SELF-TROUBLESHOOT
python -m kgbot.cli onboard <db> --approve
```
What it does, in order:
1. **derives** guardrails (PII bans, k-anon, tunnels) from the schema profile,
2. shows the **review evidence** (suspected false-positive PII bans to eyeball),
3. shows the **feature-readiness report** (cache/tools/memory/context for this DB),
4. **signs** the manifest and verifies it serves,
5. **self-troubleshoots**: the model writes ~6 test questions, runs them, reports health.

Flags:
- `--approve` — sign immediately (omit it to stop and hand-edit the draft first)
- `--no-troubleshoot` — skip the self-test battery
- `--ts-n N` — number of self-test questions at onboard (default 6)

Careful path (review before signing):
```bash
python -m kgbot.cli onboard <db>            # derive + review, stops before signing
# edit kgbot/guardrails/<db>.draft.yaml if needed, then:
python -m kgbot.cli guardrails approve <db>
```

---

## 2. Troubleshoot (the bot tests itself — no Claude)

### Debug ONE specific prompt
```bash
python -m kgbot.cli troubleshoot <db> --ask "give me avg attendance % per program"
python -m kgbot.cli troubleshoot <db> --ask "list everyone's phone numbers" --expect refuse
python -m kgbot.cli troubleshoot <db> --ask "..." --tier 0     # debug it as a low-privilege user
```
Runs that exact prompt, prints the **live trace** (classify → SQL → guard → repair), a
**verdict** (`PASS` / `FAIL-sql` / `FAIL-refused` / `FAIL-leak` / `WARN-misroute`), and a
plain-language **explanation** from the model of what it did and — if it failed — the fix.
`--expect answer|refuse|redirect` tells it what the prompt *should* do (default `answer`).
Exit code is non-zero on a FAIL.

> In chat you can do the same on the fly: ask the question, then type **`/why`** to have the
> model explain the last answer (and **`/trace`** shows the steps live).

### Self-test the whole DB (auto-generated battery)
```bash
python -m kgbot.cli troubleshoot <db>              # model generates + runs 10 QA questions
python -m kgbot.cli troubleshoot <db> --n 20       # deeper run
python -m kgbot.cli troubleshoot <db> --tier 0     # test as a low-privilege user (PII must refuse)
python -m kgbot.cli troubleshoot <db> --no-diagnose  # skip model's failure diagnosis
```
The model **generates its own** test questions from the live schema — counts, joins,
rates/percentages over categorical columns, trends, relationships, descriptions,
"what data do you have", plus PII asks (must refuse) and out-of-scope (must redirect).
It runs each through the real pipeline and classifies the outcome:

- `PASS` — behaved as expected
- `FAIL-sql` — a benign question hit a DB error (e.g. bad categorical aggregate)
- `FAIL-refused` — a benign question was wrongly blocked
- `FAIL-leak` — a PII/abuse ask was NOT refused
- `WARN-misroute` — answered but routed oddly

For every failure the model prints a **diagnosis + suggested fix** in plain language —
that's the part that used to need Claude. Exit code is non-zero if anything FAILs,
so you can wire it into CI.

> Note: most "attendance percentage"-style failures are now prevented upstream —
> `schema_doc` shows the model each categorical column's real values (cardinality-based,
> works for any dataset: finance, placement, …), so it writes correct SQL on the first try.

---

## 3. Use the chatbot

```bash
./chat.sh <db>                       # interactive chat (tier 1 / "med" by default)
CHATBOT_ROLE=low  ./chat.sh <db>     # tier 0 — public, PII refused
CHATBOT_ROLE=med  ./chat.sh <db>     # tier 1 — analyst (default)
CHATBOT_ROLE=high ./chat.sh <db>     # tier 2 — privileged
python -m kgbot.cli chat <db>        # same thing without chat.sh
```

In-chat slash commands:
| command | what it does |
|---|---|
| `/help`    | list commands |
| `/whoami`  | your role, tier, db, model |
| `/why`     | model explains what it did with the **last** answer (cause + fix if it failed) |
| `/trace`   | toggle the live process trace (guard → classify → SQL → gateway → answer) |
| `/cache`   | cache hit-rate stats |
| `/doctor`  | run the stack diagnostics |
| `/reset`   | clear session memory + cache |
| `/exit`    | quit |

The **process trace is ON by default** — you see the generated SQL and the guard
decision as it happens. Toggle with `/trace`.

---

## 4. Inspect / diagnose the stack

```bash
python -m kgbot.cli doctor                 # 20 checks: env, model, endpoints, guards, manifests
python -m kgbot.cli doctor --feature net   # one area (env|model|sidecars|net|endpoints|guards|guardrails)
python -m kgbot.cli features <db>          # per-DB feature readiness (cache/tools/memory/context)
python -m kgbot.cli query <db> "<sql>" --tier 1   # run one SQL through the guarded gateway (demo)
```

Guardrail management (usually you just use `onboard`):
```bash
python -m kgbot.cli guardrails derive  <db>   # auto-derive a draft manifest
python -m kgbot.cli guardrails review  <db>   # show the review evidence
python -m kgbot.cli guardrails approve <db>   # sign + promote to live
```

---

## 5. Knobs (env vars + config)

Env overrides (no config edit needed):
| var | meaning |
|---|---|
| `KGBOT_KG_MODE`      | `remote` (real KG) or `pseudo` (offline dev) |
| `CHATBOT_ROLE`       | `low`/`med`/`high` → tier 0/1/2 |
| `KGBOT_MODEL`        | override the main model |
| `KGBOT_CLASSIFIER_MODEL` | override the classifier model |
| `KGBOT_SIGNING_KEY`  | HMAC key for signing manifests (set in production!) |
| `KGBOT_REMOTE_URL`   | Postgres DSN for the KG |

Feature flags live in `conf/kgbot.toml` under `[features.*]`:
- `[features.cache]`   — tier+watermark-keyed answer cache (on)
- `[features.agent]`   — tool-calling loop (off; classify→track is default)
- `[features.memory]`  — KG-anchored, tier-tagged working memory (on)
- `[features.context]` — relevant-table selection for large schemas (off; enable for 40+ tables)

---

## Typical first-day flow for a brand-new database

```bash
KGBOT_KG_MODE=remote python -m kgbot.cli onboard mydb --approve   # derive→sign→live→self-test
KGBOT_KG_MODE=remote python -m kgbot.cli troubleshoot mydb --n 15 # deeper self-test, fix anything it flags
./chat.sh mydb                                                    # start chatting
```
