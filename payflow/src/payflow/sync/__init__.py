"""Sync modules: bridge adaptive-kg's materialized Postgres KG to graph stores.

Part 3 lands the graph in Neo4j (the team's chosen store + GDS for structural
features). Mirrors ``adaptive_kg.age_sync`` in structure: read entity_*/edge_*
tables, bulk-load into the graph, idempotent.
"""
