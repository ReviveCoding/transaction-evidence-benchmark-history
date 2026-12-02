"""Compare exported v4 prediction rows without changing the locked evaluator or its outputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compare_case(data, case, ref_key, method, references, records, slices):
    for cap in (32, 64, 128):
        ref = references[str(cap)][ref_key]
        sub = data[(data.cap == cap) & (data.method == method)].sort_values(["root", "gold"])
        baseline = data[(data.cap == cap) & (data.method == ref)].sort_values(["root", "gold"])
        if not len(sub) or not np.array_equal(sub[["root", "gold"]].values, baseline[["root", "gold"]].values):
            raise ValueError(f"Unmatched candidate and reference rows for {case}/{cap}")
        deltas = []
        for gold, column in (("pass", "pass_n"), ("fail", "fail_n")):
            candidate = sub[sub.gold == gold]
            reference = baseline[baseline.gold == gold]
            left, right = candidate[column].to_numpy(), reference[column].to_numpy()
            difference = (left - right) / 64
            deltas.append(difference)
            groups = candidate.policy.to_numpy()
            for key in ("policy", "outcome", "flaw"):
                labels = candidate[key].to_numpy()
                for label in sorted(set(labels)):
                    mask = labels == label
                    slices.append(dict(case=case, cap=cap, gold=gold, dimension=key, level=label,
                                       roots=int(mask.sum()), candidate=float(left[mask].mean() / 64),
                                       reference=float(right[mask].mean() / 64), delta_pp=100 * float(difference[mask].mean())))
        strata = [np.flatnonzero(groups == group) for group in sorted(set(groups))]
        rng = np.random.default_rng(20261122)
        draws = []
        for _ in range(100):
            chunk = np.zeros((2, 100))
            for ids in strata:
                sample = rng.choice(ids, size=(100, len(ids)))
                for j in range(2):
                    chunk[j] += deltas[j][sample].sum(axis=1) / len(groups)
            draws.append(chunk)
        lo, low95, high95 = np.quantile(np.concatenate(draws, axis=1) * 100, [.05 / 3, .025, .975], axis=1)
        fp = int(sub[sub.gold == "fail"].pass_n.sum())
        fn = int(sub[sub.gold == "pass"].fail_n.sum())
        records.append(dict(case=case, cap=cap, method=method, reference=ref,
                            positive_delta_pp=100 * np.mean(deltas[0]), negative_delta_pp=100 * np.mean(deltas[1]),
                            positive_adjusted_lower_pp=lo[0], negative_adjusted_lower_pp=lo[1],
                            positive_ci95_low=low95[0], positive_ci95_high=high95[0],
                            negative_ci95_low=low95[1], negative_ci95_high=high95[1], false_pass=fp, false_fail=fn,
                            coverage_gate_pass=bool(lo[0] > 0 and lo[1] > -1 and not (fp or fn))))


def run(predictions: Path, lock: Path, output: Path) -> None:
    if output.resolve() == predictions.resolve():
        raise ValueError("Write post-hoc reports to a separate output directory")
    refs = json.loads(lock.read_text())["references"]
    rows, slices = [], []
    groups = (
        ("test_familiar_policy", (("structure_familiar", "structure", "manual_transaction_bound_record"),
                                  ("field_selection_familiar", "algorithm", "objectively_selected_schema"))),
        ("test_held_out_mechanisms", (("field_selection_transfer", "algorithm", "objectively_selected_schema"),)),
    )
    for source, cases in groups:
        frame = pd.read_csv(predictions / (source + "_predictions.csv.gz"))
        for case, ref_key, method in cases:
            compare_case(frame, case, ref_key, method, refs, rows, slices)
        del frame
    output.mkdir(parents=True, exist_ok=True)
    for name, result in (("paired_comparisons.csv", rows), ("slices.csv", slices)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("selection_lock", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.predictions, args.selection_lock, args.output)
