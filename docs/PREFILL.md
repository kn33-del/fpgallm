# Prefill on the U55C: baseline

Prefill = running the prompt before the first generated token. This branch
(`prefill-baseline`) measures how the design does it today. Optimizations are on the
`prefill-opt` branch, which builds on this one.

## How prefill works today

The host runs every prompt token through the **full decode program**, one kernel launch per
token (`host/run_llm.py`). Each launch streams every weight from HBM: about **1,034 MB** per
token for TinyLlama (22 layers × 44 MB + 66 MB LM head).

The 32×32 int8 array uses one weight byte per MAC per cycle, i.e. 1,024 B/cycle = 307 GB/s
at 300 MHz, and the HBM plan is 280 GB/s. So a prompt token is **weight-bandwidth bound**:
about 3.7 ms each, the same as a generated token. A 128-token prompt is about 0.47 s
(model: `python scripts/prefill_model.py`).

## Measuring it

- **Simulation** (LLM_TINY dims): `python3 verif/run.py top -k TopPrefillBaseline`.
  An 8-token teacher-forced prompt. After every token it checks the whole HBM KV cache and
  the residual against the golden model; for the last token, also the logits and the output
  token. It reports cycles and weight tiles per token and in total
  (`build/verif/reports/TopPrefillBaseline.json`).

  | LLM_TINY simulation, 8 prompt tokens | cycles | weight tiles |
  |---|---|---|
  | Baseline (full program per token) | 101,185 | 2,688 |

- **On the card**: `host/run_llm.py` now prints the total kernel cycles for the prompt
  (`[host] prefill N tokens ... kernel X cycles = Y ms at 300 MHz`).

## Model

`scripts/prefill_model.py` gives first-order prefill times for TinyLlama: this baseline,
the optimization on `prefill-opt`, and RTL options (batched rows, M-lane array). It assumes
280 GB/s sustained and ignores instruction and vector-unit overhead; none of it is measured
on the card yet.
