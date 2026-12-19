# Transaction Evidence Benchmark

This benchmark measures when an evaluator can establish that an order-processing agent followed policy despite missing records. A paired history can produce the same final order state even when consent comes on opposite sides of the write. The evaluator can pass, reject or defer each history using the evidence available to it.

## Choosing a checkout

This repository preserves the earlier experiment layout and its [CPU replay instructions](benchmark_v4_cpu/README.md). The [maintained benchmark](https://github.com/ReviveCoding/transaction-evidence-benchmark) includes later replay and verification changes. Use the scripts, results and `SHA256SUMS` from the same checkout when comparing an archived run.

## Results

| Evaluation | Comparator | Result |
|---|---|---|
| New orders under four familiar policies, 64 additional bytes per history | Copying source fields and row positions vs a transaction-linked record | Compliant histories automatically passed rose from 24.52% to 48.85%. Confirmed violations rose from 75.13% to 86.70%. The paired 95% intervals for the gains were 23.10 to 25.52 and 10.67 to 12.46 percentage points. |
| Two held-out policy mechanisms, same byte cap | The same fixed-field and transaction-linked records | Automatic passes rose from 19.23% to 24.68%. The proposed field-selection objective tied exhaustive positive-coverage selection at 64 bytes in both evaluations. |
| Clarification in 360 synthetic customer tasks | Ask whenever the target is ambiguous vs ask when possible final actions differ | Questions fell from 120 to 80. Both rules completed all 180 authorized changes and passed all 360 tasks. |
| Public retail evaluation | Replaying published traces, and separately running new agent conversations | Replay agreed with the official database outcome in 576 of 576 published runs. The agents achieved none of the 50 required state changes in the fresh retail evaluation. |

Each evidence test uses 2,000 distinct root orders, two opposite-label histories per order, and 64 source-loss patterns per history. Automatic pass rates include compliant refusals. In the familiar-policy test, 63,936 of 65,472 remaining compliant deferrals involved a legitimate write. The confirmed gains apply to these test conditions. Real review cost and transaction-level consent accuracy on the airline conversations remain unmeasured. [Integrated analysis (PDF)](docs/Benchmark_Integrated_Analysis_KO.pdf) · [Editable analysis](docs/Benchmark_Integrated_Analysis_KO.md) · [v4 results](Benchmark_v4_CPU_Experiment_Results_KO.md)

## Reproduce

Use Python 3.12 on Linux and run from the repository root. The stored-result checks and fresh core replay require NumPy and pandas. The release includes the historical inputs needed for the offline core.

```bash
python -m pip install --constraint benchmark_v4_cpu/requirements.txt numpy pandas
sha256sum --check --strict --quiet SHA256SUMS
python benchmark_v4_cpu/reproduce.py verify
python benchmark_v4_cpu/reproduce.py core --output ./new_core_run
python scripts/compare_core.py ./new_core_run
```

Use a new or empty output directory. The verifier aggregates 360,000 stored prediction vectors and 3,864 recorded synthetic model completions. The replay regenerates the selection, test and fault results from scratch. The comparison checks 29 files, including decompressed prediction payloads, and the development statistics after removing elapsed time. Instructions for rerunning the external datasets and model inference are in the [reproduction guide](benchmark_v4_cpu/README.md).

## Continuous integration and delivery

GitHub Actions runs the integrity checks and independent CPU replay on pull requests, pushes to main and version tags. Manual runs are also available. A pushed version tag publishes the tagged source, results, reports and original checksums as a ZIP after the replay passes. The release includes a SHA-256 file for the downloadable ZIP. Download both assets to one directory and run `sha256sum --check transaction-evidence-benchmark-v4.0.0.sha256` for the v4.0.0 release. [Workflow](.github/workflows/benchmark.yml)

## Evidence and data

| Path | Contents |
|---|---|
| [Frozen protocol](benchmark_v4_cpu/freeze/Benchmark_v4_Preregistration.json) | Root-order splits, budgets, comparators and claim thresholds |
| [Per-order results](benchmark_v4_cpu/results/evidence) | Raw prediction masks, byte accounting, paired estimates and strata |
| [Stress tests](benchmark_v4_cpu/results/stress) and [record delivery checks](benchmark_v4_cpu/results/integrity) | Rollbacks, retries, indistinguishable histories and record routing |
| [Agent results](benchmark_v4_cpu/results/agents) and [external evaluations](benchmark_v4_cpu/results) | Saved CPU responses, public benchmark outcomes and corrected retail scores |
| [Historical evidence](Benchmark_Frozen_Results_and_Diagnostics_20261122.zip) | Preserved pilot through v3 originals and diagnostics |
| [Third-party notices](benchmark_v4_cpu/inputs/licenses) | Notices accompanying the distributed upstream material |
