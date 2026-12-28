# Qwen4-35B-A3B on Ascend 950PR

This branch contains the GDN4 plus in-place PLE lookup source snapshot that completed the 1000-step acceptance run on eight Ascend 950PR devices.

## Verified 1000-step result

| Metric | Result |
| --- | ---: |
| Devices | 8 Ascend 950PR |
| CANN | 9.2.2 |
| Precision | BF16 |
| Optimizer updates | 1,000 |
| MFU measurement window | Steps 6 to 30, after five warmup steps |
| Throughput | 30,882.05 tokens/s |
| MFU | 19.0086% |
| Mean relative loss error vs FSDPTraining replay | 0.015942% |
| Maximum per-step relative loss error | 0.069850% |
| Peak physical HBM | 94,392 MiB, about 92.18 GiB |
| Acceptance limits | Mean relative loss error at most 1%, physical HBM at most 96 GiB per device |

The independent RSI CPU verifier passed all 1,000 recorded losses and optimizer updates. The input order and FSDPTraining reference loss curve were checked against their pinned SHA-256 digests. Physical HBM sampling reported no sample errors. The accepted run, full precision metrics, and source fingerprint are recorded in [`benchmarks/verified-best.json`](benchmarks/verified-best.json).

The implementation uses 4-million-row PLE chunks with in-place `index_copy_` lookup and GDN checkpoint caching on layers 0, 2, 4, and 6. `variant.json` records the complete implementation settings used for this result.

## MFU context

The prior 35-step snapshot measured 19.2703% MFU and 31,307.22 tokens/s. Its benchmark record remains in `benchmarks/verified-best.json` under `previous_35_step_best_mfu`. The GDN4 plus in-place PLE result above is the highest-MFU source in this repository branch with a completed 1,000-step acceptance run.

## Reproduction notes

Use a matching Ascend 950PR environment with CANN 9.2.2, the same Qwen4-35B-A3B checkpoint and replay inputs, and the same eight-rank training harness. Start from replay step 1, complete 1,000 optimizer updates, and measure MFU over steps 6 through 30. The repository contains the model implementation snapshot and benchmark summary. It does not contain the checkpoint, training inputs, remote execution harness, or credentials.

No license file is included.
