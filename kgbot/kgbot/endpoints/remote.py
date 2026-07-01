"""RemoteEndpoints — wired in Week 11 to your friend's whitelisted external KG.

Until those endpoints exist, every method raises NotImplementedError with a
clear message, and `kgbot doctor` reports backend=remote as not-yet-available.
Keep [kg].mode = "pseudo" until the whitelisted server is live.

When the endpoints land, fill in the HTTP calls below (they must satisfy the
same KGEndpoints contract). The friend's server MUST expose `get_schema_profile`
(schema + sample values) — guardrail auto-generation depends on it.
"""

from __future__ import annotations

from kgbot.endpoints.base import (
    Card, Catalog, Profile, Result, Subgraph, Watermark,
)


class RemoteNotWired(NotImplementedError):
    pass


class RemoteEndpoints:
    def __init__(self, base_url: str, api_key: str = ""):
        self.base_url = base_url
        self.api_key = api_key

    def _todo(self, name: str):
        raise RemoteNotWired(
            f"RemoteEndpoints.{name}: external KG endpoints not wired yet "
            f"(base_url={self.base_url!r}). Keep [kg].mode='pseudo' until the "
            f"whitelisted endpoints are live, then implement the HTTP call here."
        )

    # Each will become an HTTPS POST/GET to the whitelisted server.
    def capabilities(self, db: str) -> dict:
        return {"backend": "remote", "wired": False, "base_url": self.base_url}

    def get_schema_profile(self, db: str) -> Profile:        self._todo("get_schema_profile")
    def query_sql(self, db: str, sql: str) -> Result:        self._todo("query_sql")
    def search_semantic(self, db, text, k=8) -> list[Card]:  self._todo("search_semantic")
    def traverse_graph(self, db, start_uid, pattern, max_hops=2) -> Subgraph: self._todo("traverse_graph")
    def get_metadata(self, db: str) -> Catalog:              self._todo("get_metadata")
    def get_freshness(self, db: str) -> Watermark:           self._todo("get_freshness")


def build_endpoints(cfg):
    """Factory: picks the backend from [kg].mode + remote_url.
      pseudo                 -> PseudoEndpoints (profile.json shapes)
      remote + postgres DSN  -> PostgresEndpoints (real Postgres)   <-- tomorrow
      remote + http(s) URL   -> RemoteEndpoints (REST stub)
    """
    from kgbot.endpoints.pseudo import PseudoEndpoints
    if cfg.kg_mode == "remote":
        url = cfg.remote_url or ""
        if url.startswith("postgres") or "dbname=" in url or "host=" in url:
            from kgbot.endpoints.postgres import PostgresEndpoints
            return PostgresEndpoints(url, ontologies_root=cfg.ontologies_root,
                                     statement_timeout_ms=cfg.default_timeout_ms)
        return RemoteEndpoints(url)
    return PseudoEndpoints(cfg.ontologies_root)
