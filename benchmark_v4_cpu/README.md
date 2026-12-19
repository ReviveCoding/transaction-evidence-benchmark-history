# Benchmark v4 CPU reproduction

The top-level report separates the primary experiment, supplementary diagnostics and unmeasured outcomes. Run commands from the extracted project root. The original v1 through v3 archive has SHA-256 `6e32f33db78fd5397f9f4800cc581caf7d89f1b5bf1e2a14eca7303ecb780f5e`.

## Running the benchmark

The reference environment used Linux x86-64, Python 3.12.14, SQLite 3.53.1 and Node 24.22.3. After installing the Python dependencies you can verify stored results and replay the transaction tests offline. A full rerun needs npm and network access to the public releases. Choose the command for the required scope.

```sh
python -m pip install -r benchmark_v4_cpu/requirements.txt
sha256sum --check SHA256SUMS
python benchmark_v4_cpu/reproduce.py verify
python benchmark_v4_cpu/reproduce.py core --output ./new_core_run
python benchmark_v4_cpu/reproduce.py all --output ./new_full_run
```

- `verify` reconstructs the tables from stored history masks, model responses and public task scores.
- `core` replays development, selection and confirmation in a new directory. It checks split overlap, order-level error bounds, transaction failures, counterexamples and records from incorrect slots.
- `all` adds the three pinned models and CPU runtime, then rebuilds the public rules, shopping benchmark, retail conversations and airline review forms. The weights total 732,572,000 bytes.

Choose an empty output directory for each new run. Freeze fields and comparators within that run before confirmation.

Run `python benchmark_v4_cpu/cold_core.py` from the distribution to compare 17 deterministic outputs. It copies the code and specifications into a temporary directory and records hashes in `results/independent_core_reproduction.json`. The comparison uses decompressed gzip content to exclude header timestamps. Model generation times depend on the machine.

## Evidence index

Paths below are relative to `benchmark_v4_cpu/`.

| File or directory | Contents |
|---|---|
| `freeze/Benchmark_v4_Preregistration.json`, `freeze/Benchmark_v4_Followup_Experiment_Design_KO.md` | Registered splits, comparators, budgets, metrics and adoption criteria |
| `freeze/field_choices.json`, `freeze/selection_lock.json` | Fields, comparators, selection results and code hashes |
| `results/evidence/development_all_subsets.csv` | All 1,024 field combinations at 32, 64 and 128 bytes |
| `results/evidence/paired_comparisons.csv`, `slices.csv` | Interval estimates, familywise error correction and slices by policy and compliant action |
| `results/evidence/*_roots.csv`, `*_predictions.csv.gz`, `*_methods.csv` | Root-order labels, methods, bytes written, decisions for each mask and aggregates |
| `results/diagnostics/split_overlap.csv`, `selection_precision.csv`, `order_error_bounds.csv` | Split overlap, template frequencies, precision estimated after selection and order-level bounds |
| `results/diagnostics/byte_differences.csv` | Actual byte differences and intervals at a common cap |
| `results/stress/`, `results/integrity/` | Database replay, duplication, ordering, rollback, 936 earlier counterexamples, ablations and delivery-slot confusion |
| `results/agents/locked_*.jsonl`, `results/agents/locked_tasks.jsonl.gz` | Frozen tasks, requests, selections, questions, actions, reports, tokens and latency by condition and model |
| `results/diagnostics/agent_model_slices.csv`, `question_efficiency.json`, `public_question_check.json` | Model denominators, question savings by unique task and language interpretation checks |
| `results/archived/` | Blocked writes and report corrections for historical model decisions |
| `results/public_rules/`, `results/webshop/` | Detections per review budget, judge disagreements, shopping error rankings and rescoring |
| `results/retail/episodes.jsonl`, `scores_pinned_semantics.csv`, `summary_pinned_semantics.json` | New conversations and corrected scores. The earlier `scores.csv` and `summary.json` excluded reference-call exceptions |
| `results/retail_scope_replay/` | Additional conversations for 11 previously seen tasks supported by the adapter |
| `results/airline_review/` | 60 original conversations, policy, 92 attempted writes and two independently shuffled review forms |
| `results/runtime_and_provenance.json`, `inputs/` | Runtime, weights, input hashes, data versions, sources and licenses |

The `pass_masks` and `fail_masks` fields store 64-bit integers as eight little-endian bytes in hexadecimal. Bit i records the decision for missing-data combination i. If neither bit is set, the evaluator abstained. The six bits of i indicate missing order target, operation, value, version or order, receipt and consent source, respectively. Aggregate compliant and violating histories separately and resample root orders for confidence intervals. The three model logs repeat deterministic rule outputs. Count 180 legitimate changes and 360 total tasks as the independent rule denominators.

## External inputs

`prepare_public.py` retrieves tests and data at pinned commits. It verifies SHA-256 for the weights and llama.cpp distribution. Obtain full conversations, models and large datasets from the respective distributors. The archive contains revisions, checksums, results, evaluation code and the frozen original bundle.

- [JSON Schema Test Suite revision](https://github.com/json-schema-org/JSON-Schema-Test-Suite/tree/e2a68a15cd490750fd6b95e604e4054d7d978d1f)
- [τ²-bench revision](https://github.com/sierra-research/tau2-bench/tree/c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4)
- [TrajDebug and AgentDebugBench revision](https://github.com/THU-KEG/TrajDebug/tree/5b04f98b1995ec758d9aba70940d17bb7d2d169b)
- [llama.cpp b12590](https://github.com/ggml-org/llama.cpp/releases/tag/b12590)
