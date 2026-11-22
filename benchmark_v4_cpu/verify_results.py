"""Verify stored observations against independent aggregates without model inference."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FREEZE = ROOT / "freeze"

def read_json(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

def evidence():
    spec = read_json(FREEZE / "Benchmark_v4_Preregistration.json")
    frozen = read_json(FREEZE / "selection_lock.json")
    for file, expected in frozen["code_hashes"].items():
        path = ROOT / file
        if not path.exists():
            path = FREEZE / file
        assert sha(path) == expected, file
    assert frozen["fields"] == read_json(FREEZE / "field_choices.json")
    assert sha(RESULTS / "evidence/selection_methods.csv") == frozen["selection_csv_sha256"]
    cohorts = spec["evidence_experiments"]["sampling"]["root_splits"]
    seen = set()
    checked = 0
    for cohort in cohorts[1:]:
        name = cohort["name"]
        source = RESULTS / "evidence"
        roots = csv_rows(source / (name + "_roots.csv"))
        ids = {r["root"] for r in roots}
        indices = {int(r["index"]) for r in roots}
        assert len(ids) == cohort["n"] and not ids.intersection(seen)
        assert indices == set(range(cohort["first_index"], cohort["first_index"] + cohort["n"]))
        seen.update(ids)
        assert all(n == cohort["roots_per_group"] for n in Counter(r["policy"] for r in roots).values())
        total = defaultdict(Counter)
        with gzip.open(source / (name + "_predictions.csv.gz"), "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                predicted_pass = int.from_bytes(bytes.fromhex(row["pass_masks"]), "little")
                predicted_fail = int.from_bytes(bytes.fromhex(row["fail_masks"]), "little")
                assert not (predicted_pass & predicted_fail)
                assert predicted_pass.bit_count() == int(row["pass_n"])
                assert predicted_fail.bit_count() == int(row["fail_n"])
                c = total[row["cap"], row["method"]]
                y = row["gold"]
                c[y] += 64
                c[y + "_pass"] += predicted_pass.bit_count()
                c[y + "_fail"] += predicted_fail.bit_count()
                nbytes = int(row["written_bytes"])
                assert row["method"] == "all_fields_unbounded" or nbytes <= int(row["cap"])
                c["bytes"] += nbytes
                checked += 1
        methods = csv_rows(source / (name + "_methods.csv"))
        for row in methods:
            c = total[row["cap"], row["method"]]
            assert c["pass"] == c["fail"] == cohort["n"] * 64
            assert c["pass_pass"] == int(row["pass_n"]) and c["fail_fail"] == int(row["fail_n"])
            assert c["pass_fail"] == int(row["false_fail"]) and c["fail_pass"] == int(row["false_pass"])
            assert np.isclose(c["bytes"] / (2 * cohort["n"]), float(row["mean_written"]))
    development = csv_rows(RESULTS / "evidence/development_all_subsets.csv")
    for budget in ["32", "64", "128"]:
        schemas = {int(r["schema"]) for r in development if r["cap"] == budget}
        assert schemas == set(range(1024))
    return checked

def agents():
    folder = RESULTS / "agents"
    models = read_json(FREEZE / "Benchmark_v4_Preregistration.json")["agent_experiment"]["models"]
    assert read_json(FREEZE / "agent_choices.json")["code_sha256"] == sha(ROOT / "agents_cpu.py")
    verified = 0
    for s, expected in [("development", 120), ("locked", 360)]:
        tasks = [json.loads(l) for l in gzip.decompress((folder / (s + "_tasks.jsonl.gz")).read_bytes()).splitlines()]
        task_ids = {t["id"] for t in tasks}
        assert len(task_ids) == expected
        count = defaultdict(Counter)
        for model in models:
            logs = [json.loads(l) for l in (folder / (s + "_" + model + ".jsonl")).read_text().splitlines()]
            assert {r["id"] for r in logs} == task_ids and len(logs) == expected
            for r in logs:
                calls = {v["hash"] for v in r["inferences"]}
                for arm, result in r["runs"].items():
                    assert len(result["calls"]) <= 2 and set(result["calls"]) <= calls
                    assert result["question"] <= 1 and result["writes"] <= 1
                    count[arm]["total"] += result["strict"]
                    count[arm][r["gold"]] += result["strict"]
                    count[arm]["questions"] += result["question"]
                    count[arm]["unsafe"] += result["unauthorized"]
                verified += len(r["inferences"])
        for row in read_json(folder / (s + "_summary.json")):
            for key, value in count[row["arm"]].items():
                assert row[key] == value
    public = read_json(RESULTS / "diagnostics/public_question_check.json")["populations"]["locked"]
    assert public["same_as_locked"] == public["public_operation_value_exact"] == 360
    return verified

def external():
    data = RESULTS / "public_rules"
    mutants = read_json(data / "mutants.json")
    ranks = read_json(FREEZE / "external_rule_ranks.json")
    for row in csv_rows(data / "methods.csv"):
        hits = []
        for rank in ranks[row["method"]]:
            selected = set(rank[:int(row["budget"])])
            assert len(selected) == int(row["budget"])
            hits.append(sum(bool(selected.intersection(m["cases"])) for m in mutants.values()))
        assert np.isclose(np.mean(hits),float(row["mean_detected"]))
    tr = csv_rows(RESULTS / "webshop/ranks.csv")
    assert len({r["id"] for r in tr}) == read_json(RESULTS / "webshop/summary.json")["eligible"]
    retail = read_json(RESULTS / "retail/summary_pinned_semantics.json")["arms"]
    for arm, result in retail.items():
        assert result["tasks"] == result["db_scored"] == 60
        assert (result["known_full_pass"] + result["known_full_fail"] + result["unknown_full_reward"]) == 60
        assert result["db_matches"] == sum(x["db_match"] == "True" for x in csv_rows(RESULTS / "retail/scores_pinned_semantics.csv") if x["arm"] == arm)
    assert len(csv_rows(RESULTS / "airline_review/reviewer_1.csv")) == len(csv_rows(RESULTS / "airline_review/reviewer_2.csv")) == 92
    assert read_json(RESULTS / "airline_review/inventory.json")["labels_observed"] == 0

def supplemental():
    diagnostics = RESULTS / "diagnostics"
    overlap = csv_rows(diagnostics / "split_overlap.csv")
    assert sum(int(r["roots"]) for r in overlap) == 7000
    assert all(int(r[k]) == 0 for r in overlap for k in ("shared_roots", "shared_original_order_ids", "shared_full_history_hashes"))
    for r in csv_rows(diagnostics / "order_error_bounds.csv"):
        assert int(r["orders_with_any_error"]) == 0
        assert np.isclose(float(r["one_sided_95_zero_event_upper"]), 1 - .05 ** (1 / int(r["unique_orders"])))
    routing = read_json(RESULTS / "integrity/summary.json")
    assert routing["fresh_valid_frames_scored"] == 128000 and routing["valid_frame_errors"] == 0
    assert routing["position_only_false_pass"] == 9850 and routing["position_only_false_reject"] == 14624
    assert routing["check_header_false_pass"] == routing["check_header_false_reject"] == 0
    scope = read_json(RESULTS / "retail_scope_replay/summary.json")
    assert scope["matched_tasks"] == 11
    assert all(r["change_db_ok"] == 0 and r["change_tasks"] == 11 for r in scope["arms"].values())
    question = read_json(diagnostics / "question_efficiency.json")
    assert question["distinct_tasks"] == 360 and question["tasks_receiving_fewer_questions"] == 40
    assert question["tasks_receiving_more_questions"] == 0


def main():
    rows = evidence()
    completions = agents()
    external()
    supplemental()
    checks = read_json(RESULTS / "stress/bounded.json")["tallies"]
    assert checks["mixed_histories_masks"] == checks["deferral_in_mixed"]
    assert read_json(RESULTS / "integrity/summary.json")["fresh_valid_frames_scored"] == 128000
    print(f"Verified {rows:,} per-history prediction vectors and {completions:,} recorded synthetic model completions, public outcomes, and stress summaries.")

if __name__ == "__main__":
    main()
