"""Per-DB registration. Persisted as YAML so a human can hand-edit if needed."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import yaml
from pydantic import BaseModel, Field


class RegisteredDB(BaseModel):
    name: str
    description: str = ""
    dsn: str
    source_schema: str = "public"
    target_db: str = "magicbus_kg"
    target_schema_prefix: str = "akg"

    @property
    def target_schema(self) -> str:
        return f"{self.target_schema_prefix}_{self.name}"


class Registry(BaseModel):
    dbs: list[RegisteredDB] = Field(default_factory=list)

    def get(self, name: str) -> RegisteredDB:
        for db in self.dbs:
            if db.name == name:
                return db
        raise KeyError(f"no registered DB named {name!r}. known: {[d.name for d in self.dbs]}")

    def add(self, db: RegisteredDB) -> None:
        if any(d.name == db.name for d in self.dbs):
            raise ValueError(f"DB {db.name!r} already registered")
        self.dbs.append(db)

    def __iter__(self) -> Iterator[RegisteredDB]:  # type: ignore[override]
        return iter(self.dbs)


def registry_path() -> Path:
    return Path(os.environ.get("AKG_ROOT", "/workspace/adaptive-kg")) / "conf" / "registry.yaml"


def load(path: Path | None = None) -> Registry:
    p = path or registry_path()
    if not p.exists():
        return Registry()
    data = yaml.safe_load(p.read_text()) or {}
    return Registry.model_validate(data)


def save(reg: Registry, path: Path | None = None) -> None:
    p = path or registry_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(reg.model_dump(mode="json"), sort_keys=False))
