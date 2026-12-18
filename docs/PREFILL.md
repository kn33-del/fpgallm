# Prefill on the U55C: baseline and optimizations

Prefill = running the prompt before the first generated token. This note covers what the
design does today, one optimization implemented on the `prefill-opt` branch (built on `prefill-baseline`), and the RTL
options that would give larger gains, with a first-order model of each
(`python scripts/prefill_model.py`).

## Baseline (`prefill-baseline` / main)

The host runs every prompt token through the **full decode program**, one kernel launch per
token (`host/run_llm.py`). Each launch streams every weight from HBM: about **1,034 MB** per
token for TinyLlama (22 layers × 44 MB + 66 MB LM head).

The 32×32 int8 array uses one weight byte per MAC per cycle, i.e. 1,024 B/cycle = 307 GB/s
at 300 MHz, and the HBM plan is 280 GB/s. So a token is **weight-bandwidth bound**: about
3.7 ms per prompt token, the same as a generated token. A 128-token prompt is about 0.47 s.

## Implemented: prefill program (no RTL change)

Only the **last** prompt token's output is used. Every earlier prompt token only has to
leave its K and V in the cache, and K/V are written inside each layer's `ATTN_BLOCK`.
Everything after the last layer's `ATTN_BLOCK` is dead work for those tokens:
the last layer's residual add, RMSNORM, `MLP_BLOCK`, residual add, the final RMSNORM, the
LM head GEMM and `ARGMAX`.

- `verif/llmtb/model.py`: `program(prefill=True)` builds that shortened program (10
  instructions instead of 17 at LLM_TINY size); `pack()` writes both programs
  (`A["prog"]`, `A["prog_prefill"]`, `n_instr_prefill`).
- `host/run_llm.py`: prompt tokens except the last run the prefill program; the last runs
  the full program and produces the first output token. `--baseline-prefill` restores the
  old behaviour for comparison. `--check` still compares the last prompt token and every
  generated token with the CPU golden.
- Works with the **existing bitstream**: `OP_END` already ends a program anywhere.

**Verification** (`python3 verif/run.py top -k TopPrefillBaseline -k TopPrefillFast`):
an 8-token teacher-forced prompt, checked after every token against the golden model:
the whole HBM KV cache, the residual left in act_buf, and for the last token the logits
and result token. Both pass; the existing decode tests still pass.

| LLM_TINY simulation, 8 prompt tokens | cycles | weight tiles |
|---|---|---|
| Baseline (full program per token) | 101,185 | 2,688 |
| Prefill program | 72,482 | 1,792 |
| **Saving** | **28%** | 33% |

LLM_TINY over-states the gain (its LM head is large relative to its layers). For
TinyLlama the streamed bytes drop by **9.7%** per prompt token (934 MB instead of 1,034 MB),
so expect roughly a **10% faster prefill** on the card.

## Why batching rows alone does not help much

The engine already supports M > 1 GEMMs (one B tile reused for M rows of A). But the array
still does 1,024 MACs per cycle, and at M = 1 it is already fed at almost its full rate.
Batching M prompt rows cuts weight *traffic* by M, but the MAC count per token is unchanged,
so the time per token only improves from bandwidth-bound (933 B/cycle) to array-bound
(1,024 B/cycle): about **1.1–1.2×**. It would also need multi-row versions of every block
(`EMBED`, `RMSNORM`, `RESADD`, the fused `ATTN_BLOCK` with causal masking, and `MLP_BLOCK`).

## The real lever: more MACs per weight byte (M-lanes)

Once rows are batched, weight bandwidth stops being the limit, so prefill can use more
compute. Add **P lanes**: P copies of the array's MAC rows that share each broadcast B
tile and work on P different prompt rows in the same cycle.

- Weight traffic stays at 1,024 B/cycle; MACs become 1,024 × P per cycle.
- Two lanes share each weight, which is exactly the case for packing **two int8 MACs into
  one DSP48E2** (AMD WP486). So P = 2 costs roughly no extra DSPs, and P = 4 about double
  today's array (today: 1,154 of 9,024 DSPs).
- Decode (M = 1) is unaffected; it still runs one lane at bandwidth speed.

Modelled prefill time (TinyLlama, M = 32 rows per block, attention included):

| Prompt | Baseline | Prefill program (done) | Batched M=32 | 2 lanes | 4 lanes | 8 lanes |
|---|---|---|---|---|---|---|
| 28 tokens | 100 ms | 91 ms (1.1×) | 101 ms (1.0×) | 52 ms (1.9×) | 28 ms (3.6×) | 16 ms (6.3×) |
| 128 tokens | 472 ms | 427 ms (1.1×) | 395 ms (1.2×) | 200 ms (2.4×) | 102 ms (4.6×) | 53 ms (9.0×) |
| 512 tokens | 1.93 s | 1.74 s (1.1×) | 1.60 s (1.2×) | 0.80 s (2.4×) | 0.40 s (4.8×) | 0.20 s (9.5×) |

These are first-order estimates: 280 GB/s sustained, no instruction or vector-unit
overhead, attention on the array. They have not been measured on the card.

## Suggested order of work

1. **Measure the baseline on the card** with `host/run_llm.py --baseline-prefill`, then
   without it, to confirm the ~10% from the prefill program.
2. **Multi-row ops** (T2/T3/vec/ctrl): add an `m` field to `RMSNORM`, `RESADD`, `EMBED`,
   `MLP_BLOCK` and `ATTN_BLOCK`, with a causal mask in T2 and an act_buf layout with one
   row per prompt token. Small speedup on its own, but it is the prerequisite.
3. **M-lanes in T1** (`mm_engine`): P accumulator rows per PE column, packed int8 DSP MACs,
   `mm_accum` widened to P rows per write. Start with P = 2 (nearly free in DSPs), then 4.
4. **Batched causal attention** in T2: score a block of queries against each K/V tile once.
