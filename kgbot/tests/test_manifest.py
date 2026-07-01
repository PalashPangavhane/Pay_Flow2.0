"""Week-6 feature test: signed manifest + tamper detection."""

import tempfile
import unittest
from pathlib import Path

from kgbot.gateway.manifest import Manifest, RefuseToServe, load_verified


class TestManifest(unittest.TestCase):
    KEY = "test-key"

    def _m(self):
        return Manifest(db="mbtest", banned={"0": ["x"], "1": [], "2": []})

    def test_sign_verify_roundtrip(self):
        m = self._m().sign(self.KEY)
        self.assertTrue(m.verify(self.KEY))

    def test_unsigned_fails_verify(self):
        self.assertFalse(self._m().verify(self.KEY))

    def test_wrong_key_fails(self):
        m = self._m().sign(self.KEY)
        self.assertFalse(m.verify("other-key"))

    def test_tamper_breaks_signature(self):
        m = self._m().sign(self.KEY)
        m.banned["0"].append("smuggled")     # edit body after signing
        self.assertFalse(m.verify(self.KEY))

    def test_disabled_tables_excluded_from_body_when_empty(self):
        # back-compat: adding the field must NOT change the signed body when empty,
        # so every pre-existing signature still verifies.
        m = self._m()
        self.assertNotIn("disabled_tables", m._body())
        m.sign(self.KEY)
        self.assertTrue(m.verify(self.KEY))

    def test_disabled_tables_signed_when_present(self):
        # a non-empty disabled list IS in the signed body and is tamper-proof.
        m = self._m()
        m.disabled_tables = ["entity_funder"]
        self.assertIn("disabled_tables", m._body())
        m.sign(self.KEY)
        self.assertTrue(m.verify(self.KEY))
        m.disabled_tables.append("entity_secret")   # tamper after signing
        self.assertFalse(m.verify(self.KEY))
        self.assertEqual(m.disabled_set(), {"entity_funder", "entity_secret"})

    def test_yaml_roundtrip_and_load_verified(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mbtest.yaml"
            self._m().sign(self.KEY).save(p)
            loaded = load_verified(p, self.KEY)
            self.assertEqual(loaded.db, "mbtest")

    def test_load_verified_refuses_tampered_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mbtest.yaml"
            self._m().sign(self.KEY).save(p)
            # tamper with the on-disk YAML (scalar edit keeps it valid YAML),
            # leaving the old signature in place
            p.write_text(p.read_text().replace("db: mbtest", "db: hacked"))
            with self.assertRaises(RefuseToServe):
                load_verified(p, self.KEY)


if __name__ == "__main__":
    unittest.main()
