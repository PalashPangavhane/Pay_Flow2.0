-- Production hardening: least-privilege Postgres role for kgbot = the
-- DB-enforced trust boundary. The gateway connects as kg_reader; it can read
-- the KG but CANNOT read the kg_pii vault — Postgres enforces it, not app code.
--
-- This MODIFIES a shared cluster (creates a role + grants), so run it yourself
-- with authorization. Adjust the akg_<db> schema list to your registered DBs.
--
--   psql -h 127.0.0.1 -p 5433 -d kg_target -U postgres -f sql/roles.sql
--
-- Then point kgbot at it:
--   [kg].remote_url = "postgresql://kg_reader:<pw>@127.0.0.1:5433/kg_target"

CREATE ROLE kg_reader LOGIN PASSWORD 'CHANGE_ME';

-- read the materialized KG schemas (one GRANT per registered DB)
GRANT USAGE  ON SCHEMA akg_mydb TO kg_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA akg_mydb TO kg_reader;

-- freshness watermark + (optional) source-enrichment tables
GRANT USAGE  ON SCHEMA kg TO kg_reader;
GRANT SELECT ON kg.build_runs TO kg_reader;

-- T3 graph (Apache AGE): needs the catalog to run cypher()
GRANT USAGE  ON SCHEMA ag_catalog TO kg_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA ag_catalog TO kg_reader;

-- The PII vault is NEVER granted. This is the boundary:
--   psql -U kg_reader -c 'SELECT * FROM kg_pii.<table>'   -> permission denied
REVOKE ALL ON SCHEMA kg_pii FROM kg_reader;

-- (optional) future tables in these schemas are readable too
ALTER DEFAULT PRIVILEGES IN SCHEMA akg_mydb
  GRANT SELECT ON TABLES TO kg_reader;
