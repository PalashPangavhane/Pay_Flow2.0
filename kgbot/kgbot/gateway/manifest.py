"""The guardrail manifest — the human-approved, signed artifact the gateway
loads. Auto-derived from the DB (guardrail_gen.derive), reviewed and signed by
a human (guardrail_gen.approve), then verified here. The gateway REFUSES to
serve a DB whose manifest is unsigned or tampered.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Manifest:
    db: str
    schema: str = ""
    tunnels: list = field(default_factory=lambda: ["sql", "metadata", "freshness"])
    banned: dict = field(default_factory=dict)          # {"0":[...], "1":[...], "2":[]} — bare names, PII on EVERY table
    # Table-qualified bans: {"0":["entity_person.name"], …}. A qualified ban bites
    # ONLY its table, so a PII `name` on persons no longer over-blocks a facility
    # `name` on centers. Compiled from pii_policy keys that contain a ".". Signed
    # only when non-empty (so pre-existing bare-only manifests still verify).
    banned_qualified: dict = field(default_factory=dict)
    domain: dict = field(default_factory=dict)          # col -> {kind, values|min/max}
    default_k_anon: int = 5
    k_anon: dict = field(default_factory=dict)          # per-table overrides
    row_limit: int = 1000
    timeout_ms: int = 30000
    filter_inject: dict = field(default_factory=dict)   # tenant / soft-delete spec
    scope_vocab: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)        # for human review (not enforced)
    # Human-editable PII policy: {column: {min_tier, ai, why, conf}}. min_tier =
    # lowest tier that may see the column (0=all, 1=staff, 2=admin; "hidden"=none).
    # The EDITABLE source of truth; compiles to `banned` (the signed, enforced
    # artifact) via recompile_banned(). Excluded from the signature so editing it
    # never breaks an existing signature — edits take effect only on re-approve.
    pii_policy: dict = field(default_factory=dict)
    # Admin-disabled tables (entity_*/edge_*): ablated from the schema doc (never
    # enter the prompt) AND rejected by the SQL guard. Signed WHEN NON-EMPTY (so
    # tampering breaks the signature); excluded from the signed body when empty so
    # every pre-existing signature still verifies. See _body().
    disabled_tables: list = field(default_factory=list)
    signature: str | None = None

    # --- enforcement helpers --------------------------------------------
    def banned_for(self, tier: int) -> list:
        return list(self.banned.get(str(tier), []))

    def banned_qualified_for(self, tier: int) -> list:
        """Table-qualified bans (`table.col`, lowercased) for this tier."""
        return [q.lower() for q in self.banned_qualified.get(str(tier), [])]

    def disabled_set(self) -> set:
        """Lowercased set of disabled table names (Layer-1 ablation + guard)."""
        return {str(t).lower() for t in (self.disabled_tables or [])}

    def recompile_banned(self) -> "Manifest":
        """Rebuild the per-tier `banned` lists from `pii_policy`. A column with
        min_tier=M is banned for every tier below M (so M is the lowest tier that
        may see it). min_tier 0 → visible to all; "hidden" → visible to none."""
        banned = {"0": [], "1": [], "2": []}
        qualified = {"0": [], "1": [], "2": []}
        for col, rec in (self.pii_policy or {}).items():
            mt = rec.get("min_tier", 2)
            mt = 3 if str(mt).lower() == "hidden" else int(mt)
            # A "table.col" key bans only that table; a bare key bans everywhere.
            target = qualified if "." in col else banned
            for t in range(0, min(mt, 3)):
                if col not in target[str(t)]:
                    target[str(t)].append(col)
        self.banned = banned
        # Keep an empty dict (not {"0":[],…}) when there are no qualified bans, so
        # _body() drops it and pre-existing bare-only signatures still verify.
        self.banned_qualified = qualified if any(qualified.values()) else {}
        return self

    def k_for(self, db_or_table: str) -> int:
        return int(self.k_anon.get(db_or_table, self.default_k_anon))

    # --- signing ---------------------------------------------------------
    def _body(self) -> dict:
        d = asdict(self)
        d.pop("signature", None)
        # pii_policy is the editable SOURCE; `banned` (compiled from it) is the
        # enforced artifact that IS signed. Excluding pii_policy keeps existing
        # signatures stable when the field is added/edited.
        d.pop("pii_policy", None)
        # disabled_tables is excluded from the signed body WHEN EMPTY so existing
        # signatures verify unchanged; a non-empty list IS signed (tamper-proof).
        if not d.get("disabled_tables"):
            d.pop("disabled_tables", None)
        # banned_qualified is signed only when it actually carries bans, so every
        # pre-existing bare-only manifest verifies unchanged (same as disabled_tables).
        if not any((d.get("banned_qualified") or {}).values()):
            d.pop("banned_qualified", None)
        return d

    def canonical(self) -> str:
        return json.dumps(self._body(), sort_keys=True, ensure_ascii=False)

    def sign(self, key: str) -> "Manifest":
        self.signature = hmac.new(key.encode(), self.canonical().encode(), hashlib.sha256).hexdigest()
        return self

    def verify(self, key: str) -> bool:
        if not self.signature:
            return False
        expect = hmac.new(key.encode(), self.canonical().encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(expect, self.signature)

    # --- io --------------------------------------------------------------
    def to_yaml(self) -> str:
        return yaml.safe_dump(asdict(self), sort_keys=False, allow_unicode=True)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.to_yaml())

    @classmethod
    def from_yaml(cls, text: str) -> "Manifest":
        return cls(**yaml.safe_load(text))

    @classmethod
    def load(cls, path: str | Path) -> "Manifest":
        return cls.from_yaml(Path(path).read_text())


class RefuseToServe(RuntimeError):
    pass


def load_verified(path: str | Path, key: str) -> Manifest:
    """Load a manifest and verify its signature, or refuse."""
    m = Manifest.load(path)
    if not m.verify(key):
        raise RefuseToServe(f"{Path(path).name}: manifest signature invalid or unsigned — refusing to serve")
    return m
