import unittest
from collections import Counter
from moe_sdf.protocol import jobs, queue, TIERS, digest, plan


class Schedule(unittest.TestCase):
    def test_grid(self):
        previous = set()
        items = [
            dict(dataset=ds, object_id=str(i))
            for ds in ("shapenet", "thingi10k")
            for i in range(10)
        ]
        for tier, expected in zip(TIERS, [100, 300, 540, 1020]):
            seq = list(queue(items, tier))
            keys = {(x["dataset"], x["object_id"], j["method"], j["k"], j["seed"]) for x, j in seq}
            self.assertEqual(len(keys), expected)
            self.assertEqual(len(seq), expected)
            self.assertTrue(previous < keys)
            self.assertEqual(sum(k[2] == "A" for k in keys), 20 if tier == "core" else 60)
            self.assertEqual([j["stage"] for _, j in seq], sorted(j["stage"] for _, j in seq))
            previous = keys
        self.assertEqual([t["total"] for t in plan()], [100, 300, 540, 1020])

    def test_hybrid(self):
        self.assertEqual({j["seed"] for j in jobs("hybrid") if 0 < j["k"] < 1024}, {0})

    def test_shards(self):
        items = [dict(dataset="thingi10k", object_id=str(i)) for i in range(10)]
        total = Counter(digest(x) for x in queue(items, "full"))
        merged = Counter(digest(x) for i in range(4) for x in queue(items, "full", f"{i}/4"))
        self.assertEqual(total, merged)
        for bad in ["0/0", "2/2", "-1/2", "1", "0/11"]:
            with self.assertRaises(ValueError):
                list(queue(items, shard=bad))
        with self.assertRaises(ValueError):
            list(queue(items + items))

    def test_ids(self):
        for ds, ident in [
            ("test", "valid"),
            ("shapenet", 123),
            ("thingi10k", "../no"),
            ("demo", ""),
        ]:
            with self.assertRaises(ValueError):
                list(queue([dict(dataset=ds, object_id=ident)]))
