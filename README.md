# Qwen4-35B-A3B on Ascend 950PR

This branch contains the 18-layer GDN checkpoint-cache and in-place PLE lookup source snapshot that passed the 1,000-step BF16 replay acceptance on eight Ascend 950PR devices.

## Verified 1,000-step result

| Metric | Result |
| --- | ---: |
| Devices | 8 Ascend 950PR |
| CANN | 9.2.2 |
| Precision | BF16 |
| Optimizer updates | 1,000 |
| MFU measurement window | Steps 6 to 30, after five warmup steps |
| Throughput | 30,928.79 tokens/s |
| MFU | 19.0374% |
| Mean training loss | 2.048494 |
| FSDPTraining reference mean loss | 2.048455 |
| Mean relative loss error | 0.015556% |
| Maximum per-step relative loss error | 0.094413% |
| 95th percentile per-step relative loss error | 0.037337% |
| Maximum physical HBM | 97,702 MiB, about 95.41 GiB |
| HBM limit | 98,304 MiB, or 96 GiB per device |
| Margin to HBM limit | 602 MiB |

The CPU verifier passed all 1,000 recorded losses and optimizer updates against the sealed FSDPTraining replay curve. The input order and reference loss curve were checked against their pinned SHA-256 digests. Physical HBM sampling collected 1,780 samples with no sampling errors. Per-device peak samples and the source fingerprint are recorded in [`benchmarks/verified-best.json`](benchmarks/verified-best.json).

The implementation retains GDN checkpoint state on decoder layers 0, 1, 4, 5, 6, 8, 9, 12, 13, 14, 16, 17, 20, 21, 24, 25, 26, and 28. PLE lookup uses 4-million-row chunks and in-place `index_copy_`. `variant.json` records the complete settings used by the run.

## MFU context

The prior accepted 1,000-step snapshot used four GDN cache layers and measured 19.0086% MFU. Its metrics are retained in the benchmark record. A 100-step screen of the current source measured 19.0934% MFU and 31,019.74 tokens/s. The full 1,000-step run measured 19.0374% MFU and is the best accepted 1,000-step source in this branch.

## Reproduction notes

Use a matching Ascend 950PR environment with CANN 9.2.2, the same Qwen4-35B-A3B checkpoint and replay inputs, and the same eight-rank training harness. Start from replay step 1, complete 1,000 optimizer updates, and measure MFU over steps 6 through 30. The repository contains the model implementation snapshot and benchmark summary. It does not contain the checkpoint, training inputs, remote execution harness, or credentials.

No license file is included.