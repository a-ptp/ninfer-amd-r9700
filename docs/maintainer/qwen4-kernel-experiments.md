# Qwen4 kernel experiments on the R9700

What was tried on the Qwen4-35B-A3B kernels, including what failed and why. Read it before changing one of them, and add a row
after every experiment, kept or not. All measurements: one Radeon AI PRO R9700 at 210 W, NVFP4 experts, FP8 dense layers,
`--expert-prefill-activation a8`, `--prefill-chunk 16384`.

## Lessons

- Measure three shapes: a short append (about 94 tokens) to a cached 64K conversation, a cold 8K prompt and a cold 64K prompt.
  A kernel that gains at 8K can lose at both other shapes.
- Reading ahead helps a kernel that waits for memory and holds few registers. It hurts one whose many resident waves already hide
  each other's waits.
- Check VGPR count, spills and scratch of the linked kernel before timing it. Arrays over 64 bytes that are indexed in a loop
  can land in scratch.
- A rounding change at decode widths moves the greedy text of the parity panels to other positions. It needs a gain that justifies
  requalification.

## Failed or dropped

| Date | Tried | Result | Cause and consequence |
|---|---|---|---|
| 2026-12-24 | Hyper-connection gates with the device `exp2` and reciprocal | under 1% faster; `verify-parity` failed with a packed KL of 0.47 at one position (bound 0.40; the unpacked reference paths differed by 0.42 on that panel), top-1 210/210 | rounding changed at every width. Reverted; `__expf` and `__frcp_rn` stay |
| 2026-12-24 | `prefill_gemm` (experts) reading the next K chunk during the products | gate/up +29%, down +41% kernel time; cold 8K 1.01 -> 1.08 s | up to 227 VGPRs, so probably fewer resident waves (not measured) |
| 2026-12-24 | Attention that unpacks each selected block once per 16 neighbouring queries, from width 64 | cold 8K faster; cold 64K unchanged; 94-token append 54 -> 59 ms | deep in a context neighbours select fewer common blocks, and narrow panels do not fill the device. Now only for widths from 1,024 with at most 16,384 visible tokens |
| 2026-12-24 | The same with groups of 4 queries | 10.8 -> 8.4 ms at width 4,096, with register spills | replaced by groups of 16 with 32-token tiles: 3.5 ms |
| 2026-12-24 | The same with a softmax reference that lags one tile | error against the FP64 oracle about 20% larger (rms 0.00213 against 0.00176) | the maximum is followed exactly: rms 0.00174 at the same speed |
| 2026-12-24 | Wide hyper-connection down product reading the next slice ahead | 1.111 against 1.109 ms | no gain, not kept |
| 2026-12-24 | Deferred GDN fold merged into the following round | 0.3 ms a round faster at 8 rows, 0.14 ms slower at 1 row | far below the expected 1.6 ms, dropped |

## Kept

| Date | Change | Gain | Scope |
|---|---|---|---|
| 2026-12-24 | A16 projections: read-ahead and four result tiles a wave (`paneled`) | cold 64K 10.6-11.0 -> 9.6-10.0 s | widths from 256, same products in the same order |
| 2026-12-24 | One product per hyper-connection fragment | cold 64K 11.3-11.6 -> 10.6-11.0 s | widths above 96, qualified against the oracle |
| 2026-12-24 | Block scoring in 64-query x 128-key tiles | selection 28% faster at 64K | same FP32 arithmetic and order |
| 2026-12-24 | Injection and the next read's RMS and write dots in one pass | 8% of inject + read, about 34 ms per 16K tokens | widths above 96, bitwise equal |
| 2026-12-24 | `--dense-prefill-activation a8` | cold 64K 8.94 -> 8.39 s | lossy, off by default. Perplexity on three texts (87K tokens): +0.42%, +0.39%, +0.19%. Agent tasks not measured |
