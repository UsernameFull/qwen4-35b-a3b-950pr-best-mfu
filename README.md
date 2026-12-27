# Qwen4-35B-A3B on Ascend 950PR

This repository contains the source snapshot for the fastest implementation that passed the current 8-device training acceptance checks. The snapshot was exported from the RSI audit record for the winning L4 run.

## Verified result

| Metric | Result |
| --- | ---: |
| Devices | 8 × Ascend 950PR |
| CANN | 9.2.2 |
| Precision | BF16 |
| Measured steps | 6–30, after skipping steps 1–5 |
| Throughput | 31,307.22 tokens/s |
| MFU | 19.2703% |
| Maximum per-step relative loss difference from FSDPTraining | 0.058887% |
| Peak physical HBM | 86,251 MiB, about 84.23 GiB |

The acceptance limits were below 1% relative loss difference and at most 96 GiB HBM per device. The run completed 35 real optimizer updates. RSI's independent CPU check passed. The physical HBM sampler recorded 46 samples with no errors. A repeat of the same frozen source measured 31,261.66 tokens/s and 19.2423% MFU, with maximum relative loss difference 0.063107% and physical HBM peak 86,453 MiB.

The loss comparison uses the rank-0 step arrays from the FSDP reference and the candidate over steps 6 through 30. Every rank reported the same loss sequence. The benchmark used Qwen4-35B-A3B, sequence length 4096, global batch size 16, microbatch size 2, and 35 total updates. The MFU basis was 20,927,786,168 FLOPs per token and 425 TFLOP/s per device.

## Source provenance

- RSI source fingerprint `845427cd872118e07d63d682b20acd2d2796265d30a6abf8f7365f2e28e04247`
- Winning L4 run `dense_rs_bf16_l2.d6785fc7-2be4-4a3f-ae18-38708afdbbfd`
- Previous best before this change measured 30,820.98 tokens/s and 18.9710% MFU
- The exact measured values are also recorded in [`benchmarks/verified-best.json`](benchmarks/verified-best.json)

The implementation uses sharded dense optimization, BF16 dense gradient reduce-scatter, asynchronous gradient reduction, a custom weighted AscendC collective path, and AscendC GDN kernels. `variant.json` records the full implementation choices used in the accepted run.

## Reproduction notes

Use a matching Ascend 950PR environment with CANN 9.2.2, the same Qwen4-35B-A3B checkpoint and replay inputs, and the same 8-rank training harness. Measure steps 6 through 30 after five initial steps. This repository contains the model implementation snapshot and the result summary. It does not contain the checkpoint, training inputs, remote execution harness, or credentials.

No license file is included.
