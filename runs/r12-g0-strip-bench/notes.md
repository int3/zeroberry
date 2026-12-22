# r12-g0-strip-bench (Zero-Training Hardware Latency-Ceiling Gate G0)

- **Hypothesis:** Test whether replacing attention with transpose-equivariant `15x15` full-line linear mixers (`M(X)=AX+XA^T`) or `k=29` depthwise strip convs beats fused global SDPA or plain-transformer controls (`3L_global`, `4L_half_attn`) on `4L160` and `4L192` trunks (`S=253`).
- **Result (H100 CUDA BF16, interleaved steady-state p50, `B=64..512`):** All spatial mixers are **slower** than incumbent `4L_global_dense` on H100 (`GMMG_rowcol15: 0.78–0.86x`, `MMMM_rowcol15: 0.69–0.76x`, `GMMG_strip_k29: 0.65–0.85x`, `MMMM_strip_k29: 0.50–0.74x`). Meanwhile, our zero-retraining exact sparse-readout final block delivers **`1.15x`** full `4L160` speedup at `B=512` (`9.21 -> 7.98 ms`; `Q=35` `1.136x` on `4L160`, `1.070x` on `10L256`).
- **Next:** Script `scripts/bench_strip_mixer_g0.py --device mps` is ready for native Apple M4 Mac Mini verification before spending GPU-hours on G1 distillation.
