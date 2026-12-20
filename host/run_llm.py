#!/usr/bin/env python3
"""U55C host: chat with TinyLlama running on the llm_kernel FPGA design (XRT Python bindings).

  source /opt/xilinx/xrt/setup.sh
  python3 host/run_llm.py --xclbin llm_kernel.xclbin --model ~/TinyLlama-1.1B-Chat-v1.0 "What is an FPGA?"

Flow: quantize checkpoint (same code as the CPU demo / simulations) -> pack HBM image per the
llm_pkg contracts -> one bank buffer per m{p}_axi (N_HBM = 16) -> per token: set token_pos/token_in,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="What is an FPGA? Answer in one sentence.")
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--model", default=str(ROOT.parent / "TinyLlama-1.1B-Chat-v1.0"))
    ap.add_argument("--device", default="0", help="device index or BDF")
    ap.add_argument("-n", type=int, default=64)
    ap.add_argument("--check", action="store_true", help="compare every token with the CPU golden")
    ap.add_argument("--mhz", type=float, default=100.0,
                    help="kernel clock of the xclbin in MHz (DATA_CLK in xclbinutil --info), for cycle->time")
    a = ap.parse_args()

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
    print(f"[host] packed {sum(len(p) for p in img.pages)} MB of HBM pages, {qm.n_instr} instructions")

    import os, ctypes, subprocess, tempfile, xml.etree.ElementTree as ET
    # kernel argument register offsets, from the xclbin's own metadata
    meta = tempfile.mktemp(suffix=".xml")
    subprocess.run(["xclbinutil", "--quiet", "--force", "--dump-section",
                    f"EMBEDDED_METADATA:RAW:{meta}", "--input", a.xclbin], check=True)
    kx = ET.parse(meta).getroot().find(".//kernel")
    args = [(int(g.get("offset"), 16), int(g.get("size"), 16))
            for g in sorted(kx.findall("arg"), key=lambda g: int(g.get("id")))]

    # pyxrt (XRT 2.19) has no register access, so use the XRT C API for everything
    lib = ctypes.CDLL(os.path.join(os.environ.get("XILINX_XRT", "/opt/xilinx/xrt"), "lib", "libxrt_coreutil.so"))
    vp, u32, u64, sz = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_size_t
    lib.xrtDeviceOpen.restype = vp; lib.xrtDeviceOpen.argtypes = [ctypes.c_uint]
    lib.xrtDeviceOpenByBDF.restype = vp; lib.xrtDeviceOpenByBDF.argtypes = [ctypes.c_char_p]
    lib.xrtDeviceLoadXclbinFile.argtypes = [vp, ctypes.c_char_p]
    lib.xrtDeviceGetXclbinUUID.argtypes = [vp, vp]
    lib.xrtPLKernelOpenExclusive.restype = vp; lib.xrtPLKernelOpenExclusive.argtypes = [vp, vp, ctypes.c_char_p]
    lib.xrtKernelArgGroupId.argtypes = [vp, ctypes.c_int]
    lib.xrtKernelReadRegister.argtypes = [vp, u32, ctypes.POINTER(u32)]
    lib.xrtKernelWriteRegister.argtypes = [vp, u32, u32]
    lib.xrtBOAlloc.restype = vp; lib.xrtBOAlloc.argtypes = [vp, sz, u64, u32]
    lib.xrtBOWrite.argtypes = [vp, vp, sz, sz]
    lib.xrtBOSync.argtypes = [vp, ctypes.c_int, sz, sz]
    lib.xrtBOAddress.restype = u64; lib.xrtBOAddress.argtypes = [vp]

    def ok(rc, what):
        if rc != 0:
            raise RuntimeError(f"XRT C API: {what} failed (rc={rc}, errno={ctypes.get_errno()})")

    dh = lib.xrtDeviceOpen(int(a.device)) if a.device.isdigit() else lib.xrtDeviceOpenByBDF(a.device.encode())
    if not dh:
        raise RuntimeError("XRT C API: could not open device")
    ok(lib.xrtDeviceLoadXclbinFile(dh, a.xclbin.encode()), "load xclbin")
    xuid = (ctypes.c_ubyte * 16)()
    ok(lib.xrtDeviceGetXclbinUUID(dh, ctypes.cast(xuid, vp)), "get xclbin uuid")
    kh = lib.xrtPLKernelOpenExclusive(dh, ctypes.cast(xuid, vp), b"llm_kernel")
    if not kh:
        raise RuntimeError("XRT C API: could not open llm_kernel exclusively")

    bos = []
    for p in range(cfg.N_HBM):
        size = max(img.hi[p], kv_end()) + PAGE
        grp = lib.xrtKernelArgGroupId(kh, N_SCALAR_ARGS + p)
        bh = lib.xrtBOAlloc(dh, size, 0, grp)
        if not bh:
            raise RuntimeError(f"XRT C API: buffer alloc failed for port {p} (group {grp}, {size} B)")
        for pg, buf in img.pages[p].items():
            arr = np.frombuffer(buf, np.uint8)
            ok(lib.xrtBOWrite(bh, arr.ctypes.data, arr.nbytes, pg * PAGE), "bo write")
        ok(lib.xrtBOSync(bh, 0, size, 0), "bo sync to device")   # 0 = XCL_BO_SYNC_BO_TO_DEVICE
        bos.append(bh)
    addrs = [lib.xrtBOAddress(bh) for bh in bos]
    print("[host] HBM loaded, bank bases:", " ".join(f"{x:#x}" for x in addrs[:4]), "...")

    def wr(off, v):
        ok(lib.xrtKernelWriteRegister(kh, off, v & 0xFFFFFFFF), f"write reg {off:#x}")

    def rd(off):
        v = u32()
        ok(lib.xrtKernelReadRegister(kh, off, ctypes.byref(v)), f"read reg {off:#x}")
        return v.value

    def run(token, pos):
        vals = [A["prog"], qm.n_instr, pos, 0, token] + addrs
        for (off, size), v in zip(args, vals):
            v = int(v)
            wr(off, v)
            if size == 8:
                wr(off + 4, v >> 32)
        wr(0x00, 0x1)                                  # ap_start
        t_end = time.time() + 30
        while not (rd(0x00) & 0x2):                    # ap_done
            if time.time() > t_end:
                raise RuntimeError(f"kernel timeout, ctrl={rd(0x00):#x}")
        return rd(0x20), rd(0x40), None

    ids = tok.chat(a.prompt)
    print(f"[host] prompt: {a.prompt!r} ({len(ids)} tokens)")
    if a.check:
        qm.reset()
    t0 = time.time()
    for pos, t in list(enumerate(ids))[1:]:
        nxt, cyc, _ = run(t, pos)
        if a.check:
            g = qm.step(t, pos)["token"]
            if g != nxt:
                print(f"\n[check] MISMATCH at prompt pos {pos}: fpga {nxt} golden {g}")
                return 1
    print(f"[host] prefill {len(ids) - 1} tokens in {time.time() - t0:.2f}s (last: {cyc} cycles = {cyc / a.mhz:.0f} us)")
    out, t0 = [], time.time()
    sys.stdout.write("\n[FPGA] ")
    while len(out) < a.n and nxt != tok.eos:
        out.append(nxt)
        sys.stdout.write("\r[FPGA] " + tok.decode(out))
        sys.stdout.flush()
        pos = len(ids) + len(out) - 1
        prev = nxt
        nxt, cyc, _ = run(prev, pos)
        if a.check:
            g = qm.step(prev, pos)["token"]
            if g != nxt:
                print(f"\n[check] MISMATCH at gen pos {pos}: fpga {nxt} golden {g}")
                return 1
    dt = time.time() - t0
    print(f"\n[host] {len(out)} tokens in {dt:.2f}s = {len(out) / max(dt, 1e-9):.1f} tok/s "
          f"(kernel {cyc} cycles/token = {a.mhz * 1e6 / max(cyc, 1):.0f} tok/s at {a.mhz:g} MHz)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
