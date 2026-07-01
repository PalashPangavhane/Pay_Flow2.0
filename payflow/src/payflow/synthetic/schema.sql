-- PayFlow v2 synthetic bank schema.
--
-- Design goals:
--   1. Clean foreign keys so adaptive-kg's discover/join detector finds every
--      relationship (the generator is a Postgres source, not a flat export).
--   2. The fraud label (`is_fraud`) lives on the source rows themselves, so it
--      is preserved as an Account attribute through materialization and
--      becomes the GNN's training target.
--   3. Tables map cleanly to KG entities (Account, Transaction, Card,
--      Merchant, Beneficiary) with sent_to / has_card / has_beneficiary edges.
--
-- Types: amounts are stored as BIGINT paise-free whole rupees (simpler than
-- NUMERIC for the GNN feature pipeline). Timestamps are TIMESTAMPTZ.

CREATE TABLE IF NOT EXISTS merchant (
    merchant_id   BIGINT PRIMARY KEY,
    name          TEXT NOT NULL,
    category      TEXT NOT NULL,            -- e.g. 'retail', 'travel', 'gambling'
    country       CHAR(2) NOT NULL,         -- ISO-3166 alpha-2
    risk_tier     SMALLINT NOT NULL DEFAULT 0,  -- 0 normal, 1 elevated, 2 high
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS account (
    account_id    BIGINT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    account_type  TEXT NOT NULL,            -- 'savings', 'current', 'wallet'
    country       CHAR(2) NOT NULL,
    kyc_status    TEXT NOT NULL DEFAULT 'full',  -- 'full' | 'minimal' | 'none'
    opened_at     TIMESTAMPTZ NOT NULL,
    -- Ground-truth label assigned by the generator's fraud injectors.
    -- 0 = legitimate, 1 = fraudulent. NULL until labels are applied.
    is_fraud      SMALLINT NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS card (
    card_id       BIGINT PRIMARY KEY,
    account_id    BIGINT NOT NULL REFERENCES account(account_id),
    card_type     TEXT NOT NULL,            -- 'debit', 'credit'
    status        TEXT NOT NULL DEFAULT 'active',  -- 'active' | 'blocked'
    issued_at     TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS beneficiary (
    beneficiary_id BIGINT PRIMARY KEY,
    account_id     BIGINT NOT NULL REFERENCES account(account_id),
    -- The counterparty this beneficiary maps to (a saved payee).
    counterparty_account_id BIGINT REFERENCES account(account_id),
    nickname      TEXT NOT NULL DEFAULT '',
    added_at      TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS transaction (
    transaction_id    BIGINT PRIMARY KEY,
    from_account_id   BIGINT NOT NULL REFERENCES account(account_id),
    to_account_id     BIGINT NOT NULL REFERENCES account(account_id),
    merchant_id       BIGINT REFERENCES merchant(merchant_id),
    amount            BIGINT NOT NULL CHECK (amount > 0),
    channel           TEXT NOT NULL,         -- 'imps' | 'upi' | 'rtgs' | 'neft' | 'card'
    -- 0 = legitimate, 1 = part of an injected fraud pattern.
    is_fraud          SMALLINT NOT NULL DEFAULT 0,
    -- Why this row is labelled fraud (empty for legit). Diagnostic column,
    -- NOT used as a model feature — it exists so we can report per-pattern
    -- recall (does GraphSAGE catch rings vs chains vs cycles?).
    fraud_pattern     TEXT NOT NULL DEFAULT '',
    created_at        TIMESTAMPTZ NOT NULL
);

-- Query-supporting indexes (the KG materializer + the feature builder both
-- join on these).
CREATE INDEX IF NOT EXISTS transaction_from_idx ON transaction(from_account_id);
CREATE INDEX IF NOT EXISTS transaction_to_idx   ON transaction(to_account_id);
CREATE INDEX IF NOT EXISTS transaction_time_idx ON transaction(created_at);
CREATE INDEX IF NOT EXISTS transaction_merchant_idx ON transaction(merchant_id);
CREATE INDEX IF NOT EXISTS account_fraud_idx    ON account(is_fraud);
