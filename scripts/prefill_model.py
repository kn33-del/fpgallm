#!/usr/bin/env python3
"""First-order model of prompt (prefill) time for TinyLlama-1.1B on the U55C kernel.

  python scripts/prefill_model.py                 # table for a few prompt lengths
  python scripts/prefill_model.py -n 200 --lanes 4

Assumptions (all from llm_pkg / docs; no measurements of the real card yet):
  * 300 MHz kernel clock; 32x32 int8 array = 1024 MAC/cycle; one weight byte = one MAC per A row.
  * HBM weight stream sustains PLAN_HBM_GBPS = 280 GB/s -> 933 B/cycle. At M=1 the array
    could use 1024 B/cycle, so decode (and today's prefill) is weight-bandwidth bound.
  * Attention per token at position p: H heads x (scores + values) = 2*H*HD*(p+1) MACs on the
    array (K/V are the streamed operand, so it is array/stream bound the same way).
  * Per-instruction and vector-unit overhead is ignored (it is small next to ~1 GB of weights
    per token at TinyLlama size; the LLM_TINY simulation over-states it).
Prompt token 0 (BOS) runs on the host, so an N-token prompt is N-1 kernel tokens (pos 1..N-1).
"""
import argparse

MHZ, MAC, BW = 300e6, 1024, 280e9 / 300e6          # cycles/s, MAC/cycle, weight B/cycle
D, F, H, KVH, HD, L, V = 2048, 5632, 32, 4, 64, 22, 32000
QKV = (H + 2 * KVH) * HD
W_ATTN = D * QKV + D * D                            # Wqkv + Wo
W_MLP = D * 2 * F + F * D                           # Wg|Wu + Wd
W_LM = D * V
W_TOK = L * (W_ATTN + W_MLP) + W_LM                 # bytes streamed per decode token
W_PRE = W_TOK - W_MLP - W_LM                        # prefill program: no last-layer MLP, no LM head


def attn_cycles(p):
    return L * 2 * H * HD * (p + 1) / MAC


def weight_cycles(nbytes, m, lanes=1):
    """Weights for a block of m tokens: streamed once, each byte used m times by `lanes`
    parallel A rows per cycle (lanes=1 is today's array)."""
    return max(nbytes / BW, m * nbytes / (MAC * lanes))


def prefill_ms(n, mode, m=32, lanes=1):
    pos = range(1, n)
    att = sum(attn_cycles(p) for p in pos)
    k = n - 1
    if mode == "baseline":            # today: full decode program per prompt token
        w = k * weight_cycles(W_TOK, 1)
    elif mode == "prefill_prog":      # implemented on this branch (program change only)
        w = (k - 1) * weight_cycles(W_PRE, 1) + weight_cycles(W_TOK, 1)
    elif mode == "batched":           # M-row GEMMs on the existing 32x32 array (needs multi-row T2/T3/vec)
        blocks = -(-(k - 1) // m)
        w = blocks * weight_cycles(W_PRE, m) + weight_cycles(W_TOK, 1)
    elif mode == "lanes":             # batched + `lanes` A rows in parallel sharing each B tile
        blocks = -(-(k - 1) // m)
        w = blocks * weight_cycles(W_PRE, m, lanes) + weight_cycles(W_TOK, 1)
        att /= lanes                  # queries of a block share K/V tiles the same way
    else:
        raise ValueError(mode)
    return (w + att) / MHZ * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, nargs="*", default=[28, 128, 512, 2048], help="prompt lengths")
    ap.add_argument("-m", type=int, default=32, help="prefill block (rows per batched GEMM)")
    ap.add_argument("--lanes", type=int, nargs="*", default=[2, 4, 8])
    a = ap.parse_args()
    print(f"weights/token {W_TOK / 1e6:.0f} MB; prefill program streams {W_PRE / 1e6:.0f} MB "
          f"({100 * (1 - W_PRE / W_TOK):.1f}% less); decode ~{weight_cycles(W_TOK, 1) / MHZ * 1e3:.2f} ms/token")
    modes = [("baseline", {}), ("prefill_prog", {}), ("batched", {"m": a.m})]
    modes += [(f"lanes", {"m": a.m, "lanes": p}) for p in a.lanes]
    head = ["N"] + ["baseline", "prefill_prog*", f"batched M={a.m}"] + [f"{p} lanes" for p in a.lanes]
    print("  ".join(f"{h:>14}" for h in head))
    for n in a.n:
        base = prefill_ms(n, "baseline")
        row = [f"{n:>14}"]
        for mode, kw in modes:
            t = prefill_ms(n, mode, **kw)
            row.append(f"{t:8.0f}ms x{base / t:3.1f}".rjust(14))
        print("  ".join(row))
    print("* implemented on the prefill-opt branch; the others need RTL (see docs/PREFILL.md)")


if __name__ == "__main__":
    main()
