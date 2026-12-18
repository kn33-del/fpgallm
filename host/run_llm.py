#!/usr/bin/env python3
"""U55C host: chat with TinyLlama running on the llm_kernel FPGA design (XRT Python bindings).

  source /opt/xilinx/xrt/setup.sh
  python3 host/run_llm.py --xclbin llm_kernel.xclbin --model ~/TinyLlama-1.1B-Chat-v1.0 "What is an FPGA?"

Flow: quantize checkpoint (same code as the CPU demo / simulations) -> pack HBM image per the
llm_pkg contracts -> one 32-bank buffer per m{p}_axi -> per token: set token_pos/token_in,
start, wait, read result_token (0x20) -> detokenize and print. --check also runs the
bit-exact CPU model and stops at the first token that differs.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LLM_MODEL", "tinyllama")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verif"))

import numpy as np                                   # noqa: E402

from llmtb import cfg                                # noqa: E402
from llmtb.hf import FloatLlama, Tokenizer           # noqa: E402
from llmtb.quantize import CALIB_PROMPTS, QuantLlama, calibrate     # noqa: E402

PC_BYTES = 1 << 29
PAGE = 1 << 20
N_SCALAR_ARGS = 5            # instr_base, n_instr, token_pos, result_token, token_in
LM_HEAD_TAIL = 3             # program ends GEMM(lm_head), ARGMAX, END; llm_ctrl stops at pc == n_instr


class BankedImage:
    """Collects packer writes at kernel addresses {pc, off} as sparse 1 MB pages per bank."""

    def __init__(self):
        self.pages = [dict() for _ in range(cfg.N_HBM)]
        self.hi = [0] * cfg.N_HBM

    def write(self, addr, data, strb=None):
        data = memoryview(bytes(data))
        pc, off = addr >> 29, addr & (PC_BYTES - 1)
        assert pc < cfg.N_HBM and off + len(data) <= PC_BYTES, f"write crosses a bank: {addr:#x}+{len(data)}"
        self.hi[pc] = max(self.hi[pc], off + len(data))
        i = 0
        while i < len(data):
            pg, o = divmod(off + i, PAGE)
            k = min(len(data) - i, PAGE - o)
            buf = self.pages[pc].setdefault(pg, bytearray(PAGE))
            buf[o:o + k] = data[i:i + k]
            i += k


def kv_end():
    return cfg.KV_PC_BASE + cfg.N_LAYERS * cfg.N_KV_HEADS * 2 * cfg.KV_BLK_BYTES


def page_runs(pages):
    """Sorted page numbers -> [(first_page, n_pages)] for each contiguous run."""
    runs = []
    for pg in sorted(pages):
        if runs and pg == runs[-1][0] + runs[-1][1]:
            runs[-1][1] += 1
        else:
            runs.append([pg, 1])
    return [tuple(r) for r in runs]


def upload_bank(bo, pages, sync):
    """Write a bank's populated pages into its BO and sync only those ranges to the card.
    Returns (bytes synced, sync calls). sync(bo, size, offset) must block until done."""
    for pg, buf in pages.items():
        bo.write(np.frombuffer(buf, np.uint8), pg * PAGE)
    runs = page_runs(pages)
    for first, n in runs:
        sync(bo, n * PAGE, first * PAGE)
    return sum(n for _, n in runs) * PAGE, len(runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="What is an FPGA? Answer in one sentence.")
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--model", default=str(ROOT.parent / "TinyLlama-1.1B-Chat-v1.0"))
    ap.add_argument("--device", default="0", help="device index or BDF")
    ap.add_argument("-n", type=int, default=64)
    ap.add_argument("--check", action="store_true", help="compare every token with the CPU golden")
    ap.add_argument("--mhz", type=float, default=300.0,
                    help="achieved kernel clock from the v++ timing report (only for printed estimates)")
    a = ap.parse_args()

    import pyxrt
    tok = Tokenizer(Path(a.model) / "tokenizer.json")
    fm = FloatLlama(a.model)
    cal = ROOT / "build/tinyllama_calib.json"
    if cal.exists():
        P = json.loads(cal.read_text())
    else:
        P = calibrate(fm, tok, CALIB_PROMPTS)
        cal.parent.mkdir(parents=True, exist_ok=True)
        cal.write_text(json.dumps(P, indent=1))
    t0 = time.time()
    qm = QuantLlama(fm, P)
    print(f"[host] quantized in {time.time() - t0:.0f}s (bitstream must use T3_QUANT_MULT={qm.qm}, "
          f"T3_QUANT_SHIFT={qm.qs})")

    qm.seed_bos(fm, tok.bos)            # BOS (pos 0) runs in float on the host; FPGA starts at pos 1
    img = BankedImage()
    A = qm.pack(img, range(cfg.MAX_SEQ))
    qm.write_bos_kv(img)
    assert [i["op"] for i in qm.program()[-LM_HEAD_TAIL:]] == [cfg.OP_GEMM, cfg.OP_ARGMAX, cfg.OP_END], \
        "program tail changed: update LM_HEAD_TAIL"
    print(f"[host] packed {sum(len(p) for p in img.pages)} MB of HBM pages, {qm.n_instr} instructions")

    dev = pyxrt.device(int(a.device) if a.device.isdigit() else a.device)
    uuid = dev.load_xclbin(pyxrt.xclbin(a.xclbin))
    krn = pyxrt.kernel(dev, uuid, "llm_kernel", pyxrt.kernel.cu_access_mode.exclusive)

    def to_device(bo, size, off):
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, size, off)

    # Zeroed KV cache pages are synced too: the cache must start from zeros, as before.
    kv_pages = range(cfg.KV_PC_BASE // PAGE, kv_end() // PAGE + 1)
    bos, sent, calls, t0 = [], 0, 0, time.time()
    for p in range(cfg.N_HBM):
        size = max(img.hi[p], kv_end()) + PAGE
        bo = pyxrt.bo(dev, size, pyxrt.bo.normal, krn.group_id(N_SCALAR_ARGS + p))
        for pg in kv_pages:
            img.pages[p].setdefault(pg, bytearray(PAGE))
        b, c = upload_bank(bo, img.pages[p], to_device)
        sent, calls = sent + b, calls + c
        bos.append(bo)
    print(f"[host] HBM loaded: {sent / 1e9:.2f} GB in {calls} syncs, {time.time() - t0:.1f}s; bank bases:",
          " ".join(f"{bo.address():#x}" for bo in bos[:4]), "...")

    # One run object for every token: only n_instr, token_pos and token_in change.
    run_obj = pyxrt.run(krn)
    for i, v in enumerate([A["prog"], qm.n_instr, 0, 0, 0, *bos]):
        run_obj.set_arg(i, v)

    def run(token, pos, n_instr=qm.n_instr):
        run_obj.set_arg(1, n_instr)
        run_obj.set_arg(2, pos)
        run_obj.set_arg(4, token)
        run_obj.start()
        st = run_obj.wait()
        if st != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"kernel run did not complete at pos {pos}: {st}")
        return krn.read_register(0x20)

    ids = tok.chat(a.prompt)
    print(f"[host] prompt: {a.prompt!r} ({len(ids)} tokens)")
    if a.check:
        qm.reset()
    t0 = time.time()
    last = len(ids) - 1
    for pos, t in list(enumerate(ids))[1:]:
        # Only the last prompt token's output is used: skip the LM head for the others.
        full = a.check or pos == last
        nxt = run(t, pos, qm.n_instr if full else qm.n_instr - LM_HEAD_TAIL)
        if a.check:
            g = qm.step(t, pos)["token"]
            if g != nxt:
                print(f"\n[check] MISMATCH at prompt pos {pos}: fpga {nxt} golden {g}")
                return 1
    cyc = krn.read_register(0x40)
    print(f"[host] prefill {len(ids) - 1} tokens in {time.time() - t0:.2f}s "
          f"(last: {cyc} cycles = {cyc / a.mhz:.0f} us at {a.mhz:g} MHz)")
    out, t0 = [], time.time()
    sys.stdout.write("\n[FPGA] ")
    while len(out) < a.n and nxt != tok.eos:
        out.append(nxt)
        sys.stdout.write("\r[FPGA] " + tok.decode(out))
        sys.stdout.flush()
        pos = len(ids) + len(out) - 1
        prev = nxt
        nxt = run(prev, pos)
        if a.check:
            g = qm.step(prev, pos)["token"]
            if g != nxt:
                print(f"\n[check] MISMATCH at gen pos {pos}: fpga {nxt} golden {g}")
                return 1
    dt = time.time() - t0
    cyc = krn.read_register(0x40)
    print(f"\n[host] {len(out)} tokens in {dt:.2f}s = {len(out) / max(dt, 1e-9):.1f} tok/s "
          f"(kernel {cyc} cycles/token = {a.mhz * 1e6 / max(cyc, 1):.0f} tok/s at {a.mhz:g} MHz)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
