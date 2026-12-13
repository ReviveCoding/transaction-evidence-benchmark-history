"""Compare exported v4 prediction rows without changing the locked evaluator or its outputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


def matched_rows(candidate, reference):
    """Return pass/fail histories in the same root order for a paired bootstrap."""
    identity = ["root", "gold", "policy", "outcome", "flaw"]
    if candidate.empty or not candidate[identity].reset_index(drop=True).equals(
        reference[identity].reset_index(drop=True)
    ):
        raise ValueError("Candidate and reference histories or subgroup labels differ")
    if candidate.duplicated(["root", "gold"]).any() or candidate[identity].replace(r"^\s*$", np.nan, regex=True).isna().any().any():
        raise ValueError("Each root and label must identify one complete history")
    positive = candidate.gold.eq("pass").to_numpy()
    negative = candidate.gold.eq("fail").to_numpy()
    strata = ["root", "policy"]
    if not (positive | negative).all() or not positive.any() or not np.array_equal(
        candidate.loc[positive, strata].to_numpy(), candidate.loc[negative, strata].to_numpy()
    ):
        raise ValueError("Each root needs one pass and one fail history in the same policy stratum")
    return positive, negative


def validate_counts(frame):
    """Counts used for the paired test must agree with the 64 mask bits."""
    fields = ["pass_masks", "fail_masks", "pass_n", "fail_n"]
    if not set(fields).issubset(frame.columns):
        raise ValueError("Prediction masks and counts are required")
    for pass_hex, fail_hex, n_pass, n_fail in frame[fields].itertuples(index=False, name=None):
        if not all(isinstance(x, str) and len(x) == 16 for x in (pass_hex, fail_hex)):
            raise ValueError("Prediction masks must each contain 64 bits")
        passed, failed = bytes.fromhex(pass_hex), bytes.fromhex(fail_hex)
        if len(passed) != 8 or len(failed) != 8:
            raise ValueError("Prediction masks must each contain 64 bits")
        passed = int.from_bytes(passed, "little")
        failed = int.from_bytes(failed, "little")
        if (not all(type(n) is int for n in (n_pass, n_fail)) or passed & failed
                or passed.bit_count() != n_pass or failed.bit_count() != n_fail):
            raise ValueError("Counts and disjoint prediction masks must agree")


def compare_case(data, case, ref_key, method, references, records, slices):
    for cap in (32, 64, 128):
        ref = references[str(cap)][ref_key]
        sub = data[(data.cap == cap) & (data.method == method)].sort_values(["root", "gold"])
        baseline = data[(data.cap == cap) & (data.method == ref)].sort_values(["root", "gold"])
        positive, negative = matched_rows(sub, baseline)
        validate_counts(sub)
        validate_counts(baseline)
        deltas = []
        groups = sub.loc[positive, "policy"].to_numpy()
        for gold, column, selected in (("pass", "pass_n", positive), ("fail", "fail_n", negative)):
            candidate = sub.loc[selected]
            reference = baseline.loc[selected]
            left, right = candidate[column].to_numpy(), reference[column].to_numpy()
            difference = (left - right) / 64
            deltas.append(difference)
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
        frame = pd.read_csv(predictions / (source + "_predictions.csv.gz"),
                            dtype={"pass_masks": str, "fail_masks": str, "root": str})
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
