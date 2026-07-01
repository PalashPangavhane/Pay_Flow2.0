"""Deterministic PII flagging by column name + value pattern.

False positives are cheaper than false negatives here — we'd rather over-tag
and let the ontology designer remove tags than miss a column that leaks PII.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

NAME_HINTS = {
    "name", "first_name", "last_name", "middle_name", "full_name",
    "father_name", "mother_name", "guardian_name", "spouse_name",
}
EMAIL_HINTS = {"email", "email_id", "e_mail"}
PHONE_HINTS = {"phone", "phone_number", "mobile", "mobile_number", "msisdn", "contact_number"}
DOB_HINTS = {"dob", "date_of_birth", "birth_date", "birthdate"}
GOVID_HINTS = {"aadhaar", "aadhar", "pan", "voter_id", "passport", "ssn", "gov_id", "national_id"}
ADDRESS_HINTS = {"address", "address_line_1", "address_line_2", "street", "house_number"}
ALL_HINTS: dict[str, set[str]] = {
    "name": NAME_HINTS,
    "email": EMAIL_HINTS,
    "phone": PHONE_HINTS,
    "dob": DOB_HINTS,
    "gov_id": GOVID_HINTS,
    "address": ADDRESS_HINTS,
}

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
PHONE_RE = re.compile(r"^\+?\d[\d\s\-]{7,14}\d$")
AADHAAR_RE = re.compile(r"^\d{12}$")
PAN_RE = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")
DOB_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")


@dataclass
class PIIFlag:
    kind: str
    confidence: float  # 0..1
    reason: str


def classify(column_name: str, sample_values: Iterable[object],
             col_type: str = "") -> PIIFlag | None:
    """Return a PIIFlag if the column looks like PII. None means: not PII (likely).

    `col_type` (the SQL type) gates two false-positive classes:
      * an INTEGER *_id is a foreign key, not a name/address/phone, even if its
        name contains 'address' (e.g. geocoded_address_id);
      * a DATE/TIMESTAMP column's values match the phone regex (2024-01-15), but
        a date is never a phone/email/gov-id.
    """
    cn = column_name.lower()
    ct = (col_type or "").lower()
    is_int = any(k in ct for k in ("int", "serial", "numeric", "decimal", "double", "real"))
    is_date = any(k in ct for k in ("date", "timestamp", "time"))

    # An integer foreign-key id is never PII content (its NAME may say 'address').
    if is_int and cn.endswith("_id"):
        return None

    # Name-based fast path.
    for kind, hints in ALL_HINTS.items():
        if cn in hints or any(cn.endswith("_" + h) for h in hints) or any(("_" + h + "_") in cn for h in hints):
            return PIIFlag(kind=kind, confidence=0.9, reason=f"column name matches {kind} hint")

    # Value-based slower path. Look at non-null sample strings.
    samples = [str(v) for v in sample_values if v is not None]
    if not samples:
        return None
    n = len(samples)

    def share(pred) -> float:
        return sum(1 for s in samples if pred(s)) / n

    # Skip value-pattern checks on date/timestamp columns — an ISO date matches
    # the phone regex, mis-flagging session/created dates as phone PII.
    if not is_date:
        if share(lambda s: bool(EMAIL_RE.match(s))) >= 0.5:
            return PIIFlag(kind="email", confidence=0.8, reason="value matches email pattern")
        # Aadhaar (12 digits, no separators) is more specific than phone — check first.
        if share(lambda s: bool(AADHAAR_RE.match(s))) >= 0.5:
            return PIIFlag(kind="gov_id", confidence=0.85, reason="value matches 12-digit Aadhaar")
        if share(lambda s: bool(PAN_RE.match(s))) >= 0.5:
            return PIIFlag(kind="gov_id", confidence=0.85, reason="value matches PAN pattern")
        if share(lambda s: bool(PHONE_RE.match(s))) >= 0.5:
            return PIIFlag(kind="phone", confidence=0.75, reason="value matches phone pattern")
    # DOB: date-shaped values + an actual BIRTH-date word in the column name. A
    # column literally named "date" (a session/event date) is NOT a birthdate.
    date_word = (
        cn == "dob"
        or cn.startswith(("dob_", "birth_"))
        or cn.endswith(("_dob", "_birth", "_birthday", "date_of_birth"))
        or "_dob_" in cn
        or "_birth_" in cn
    )
    if share(lambda s: bool(DOB_RE.match(s))) >= 0.7 and date_word:
        return PIIFlag(kind="dob", confidence=0.6, reason="date-shaped values + birth-date word in column name")

    return None
