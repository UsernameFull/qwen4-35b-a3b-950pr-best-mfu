# Qwen4-35B-A3B on Ascend 950PR

This repository contains the source snapshot for the fastest implementation that passed the current 8-device training acceptance checks. The snapshot was exported from the RSI audit record for the winning L4 run.

## Verified result

| Metric | Result |
| --- | ---: |
| Devices | 8 × Ascend 950PR |
| CANN | 9.2.2 |
| Precision | BF16 |
| Measured steps | 6–30, after skipping steps 1–5 |
| Throughput | 30,820.98 tokens/s |
| MFU | 18.9710% |
| Maximum per-step relative loss difference from FSDPTraining | 0.073704% |
| Peak physical HBM | 87,167 MiB, about 85.12 GiB |

The acceptance limits were below 1% relative loss difference and at most 96 GiB HBM per device. A repeat of the same source measured 30,787.48 tokens/s and 18.9504% MFU. Its maximum per-step relative loss difference was 0.066837%.

The loss comparison uses the rank-0 step arrays from the FSDP reference and the candidate over steps 6 through 30. Every rank reported the same loss sequence. The benchmark used Qwen4-35B-A3B, sequence length 4096, global batch size 16, microbatch size 2, and 35 total updates. The MFU basis was 20,927,786,168 FLOPs per token and 425 TFLOP/s per device.

## Source provenance

- RSI source fingerprint `6e912e2ae180d59416af52b9a2a5b608f15404092e039ec1906aa79c9d6a3f50`
- Winning L4 run `weighted21_l4_holdout_retry.372303c8-66b8-47ae-9146-3403c7ced305`
- Repeat L4 run `repeat.99651df0-33cf-4bfa-8d3b-ed943ac59f9a`
- The exact measured values are also recorded in [`benchmarks/verified-best.json`](benchmarks/verified-best.json)

The implementation uses sharded dense optimization, asynchronous gradient reduction, a custom weighted AscendC collective path, and AscendC GDN kernels. `variant.json` records the full implementation choices used in the accepted run.

## Reproduction notes

Use a matching Ascend 950PR environment with CANN 9.2.2, the same Qwen4-35B-A3B checkpoint and replay inputs, and the same 8-rank training harness. Measure steps 6 through 30 after five initial steps. This repository contains the model implementation snapshot and the result summary. It does not contain the checkpoint, training inputs, remote execution harness, or credentials.

No license file is included.
