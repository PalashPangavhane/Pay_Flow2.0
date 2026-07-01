SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help
.PHONY: help init serve_nemotron_nvfp4 register discover propose validate materialize chat \
        validate-reference test

ROOT := /workspace/adaptive-kg

help:                       ## list targets
	@grep -E '^[a-zA-Z._-]+:.*## ' Makefile | sort \
	  | awk -F':.*## ' '{printf "  \033[36m%-22s\033[0m %s\n",$$1,$$2}'

init:                       ## create dirs + copy .env + uv sync
	@mkdir -p ontologies logs
	@[ -f .env ] || cp .env.example .env
	@[ -f conf/registry.yaml ] || cp conf/registry.yaml.example conf/registry.yaml
	@uv sync

serve_nemotron_nvfp4:       ## serve shared Nemotron NVFP4 262K through SGLang
	@bash /workspace/serve_nemotron_nvfp4_sglang.sh

register:                   ## NAME=foo DSN=postgresql://... [DESC="..."]
	@uv run python -m adaptive_kg register $${NAME} $${DSN} $${DESC:+--description "$$DESC"}

discover:                   ## NAME=foo  -- profile source schema + values
	@uv run python -m adaptive_kg discover $${NAME}

propose:                    ## NAME=foo  -- LLM proposes ontology.yaml
	@uv run python -m adaptive_kg propose $${NAME}

validate:                   ## NAME=foo  -- deterministic checks
	@uv run python -m adaptive_kg validate $${NAME}

materialize:                ## NAME=foo  -- generate + execute SQL
	@uv run python -m adaptive_kg materialize $${NAME}

chat:                       ## start the REPL across all registered DBs
	@uv run python -m adaptive_kg chat

validate-reference:         ## compare adaptive output vs magicbus-kg
	@uv run python -m adaptive_kg validate-reference magicbus

test:                       ## pytest
	@uv run pytest tests/ -v
