"""Tiered cache (HelixDB/LMDB-inspired): hot in-memory L1 + persistent memory-mapped
L2. L2 survives 'restart' (a fresh instance on the same file), an L2 hit promotes to
L1, tier stays in the key (no cross-tier leak), and capacity/TTL are enforced."""
import os
import tempfile
import time
import unittest

from kgbot.cache import MmapDiskCache, TieredCache, TurnCache


def _tiered(path, l1_max=2, l2_max=100, ttl=100):
    return TieredCache(enabled=True,
                       l1=TurnCache(enabled=True, max_entries=l1_max, ttl=ttl),
                       l2=MmapDiskCache(path, max_entries=l2_max, ttl=ttl))


class TestTieredCache(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.p = os.path.join(self.d, "c.db")

    def test_l2_persists_across_restart(self):
        c1 = _tiered(self.p)
        k = c1.key("finance", 2, "wmA", "how many funders")
        c1.put(k, {"text": "153", "shape": "x"})
        c2 = _tiered(self.p)                     # fresh instances on same file = restart
        self.assertIsNone(c2.l1.get(k))         # L1 is cold
        self.assertEqual(c2.get(k)["text"], "153")  # L2 (disk) still has it
        self.assertIsNotNone(c2.l1.get(k))      # promoted hot

    def test_tier_in_key_no_cross_tier_leak(self):
        c = _tiered(self.p)
        k2 = c.key("finance", 2, "wm", "q")
        k1 = c.key("finance", 1, "wm", "q")
        self.assertNotEqual(k1, k2)
        c.put(k2, {"text": "secret"})
        self.assertIsNone(c.get(k1))            # tier-1 cannot read tier-2's entry

    def test_watermark_in_key_invalidates(self):
        c = _tiered(self.p)
        c.put(c.key("db", 0, "wmOLD", "q"), {"text": "stale"})
        self.assertIsNone(c.get(c.key("db", 0, "wmNEW", "q")))  # rebuild → new key → miss

    def test_l2_lru_capacity(self):
        l2 = MmapDiskCache(self.p, max_entries=2, ttl=100)
        for i in range(4):
            l2.put(f"k{i}", {"n": i})
        self.assertLessEqual(l2.size(), 2)

    def test_l2_ttl_expiry(self):
        l2 = MmapDiskCache(self.p, max_entries=10, ttl=0.0)  # already expired
        l2.put("k", {"n": 1})
        time.sleep(0.01)
        self.assertIsNone(l2.get("k"))

    def test_clear_wipes_both(self):
        c = _tiered(self.p)
        k = c.key("db", 0, "wm", "q")
        c.put(k, {"text": "x"})
        c.clear()
        self.assertIsNone(c.get(k))
        self.assertEqual(c.l2.size(), 0)

    def test_drop_in_interface(self):
        c = _tiered(self.p)
        for m in ("key", "get", "put", "clear", "stats"):
            self.assertTrue(hasattr(c, m))
        self.assertIn("l2_size", c.stats())


if __name__ == "__main__":
    unittest.main()
