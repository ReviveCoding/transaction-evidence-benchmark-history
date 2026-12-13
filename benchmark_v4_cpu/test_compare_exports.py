"""Contract tests for the independent comparison command."""
import unittest

import pandas as pd

from compare_exports import compare_case


def compare(rows):
    refs = {str(cap): {"structure": "ref"} for cap in (32, 64, 128)}
    records = []
    compare_case(pd.DataFrame(rows), "case", "structure", "new", refs, records, [])
    return records


def panel():
    return [dict(root="A", policy="one", outcome="applied", flaw="wrong_target",
                 cap=cap, method=method, gold=gold, pass_n=n if gold == "pass" else 0,
                 fail_n=n if gold == "fail" else 0, pass_masks=bits if gold == "pass" else "0"*16,
                 fail_masks=bits if gold == "fail" else "0"*16)
            for cap in (32, 64, 128) for gold in ("pass", "fail")
            for method, n, bits in (("new", 15, "ff7f"+"0"*12), ("ref", 1, "01"+"0"*14))]


class PairedComparison(unittest.TestCase):
    def test_matched_pairs(self):
        records = compare(panel()[::-1])
        self.assertEqual(len(records), 3)
        for record in records:
            self.assertEqual(record["positive_delta_pp"], 21.875)
            self.assertTrue(record["coverage_gate_pass"])

    def test_mismatched_or_duplicate_histories(self):
        for patch in ({"root": "B"}, {"policy": "two"}, {"gold": "fail"}, {"root": ""}):
            rows = panel()
            for row in rows[:2]:
                row.update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                compare(rows)
        with self.assertRaises(ValueError):
            compare(panel() + panel()[:2])

    def test_reference_subgroup_or_count_disagreement(self):
        for patch in ({"flaw": "different"}, {"pass_n": 65}, {"pass_masks": "0"*16}):
            rows = panel()
            rows[1].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                compare(rows)
