"""FPGA-vs-GPU comparative accuracy study for TinyLlama-1.1B-Chat-v1.0.

Compares the bit-exact integer datapath of fpgallm (verif/llmtb/golden.py +
QuantLlama) against conventional PyTorch/CUDA execution (fp32, fp16, and bf16
when natively supported) using the EXACT same input token IDs.

Structured with `# %%` cell markers so you can either:
  1. Copy-paste each cell directly into Google Colab (free T4) or Kaggle, OR
  2. Run as a script: `python3 study/colab_compare.py`

NOTE: `golden.py` models the FPGA's *numerics*, not its *speed*. All timing
reported below is GPU/CPU wall-clock only.
"""

# %% [Cell 1] Configuration & Setup (Colab-friendly)
# On Google Colab (free T4), uncomment to install any missing packages:
# !pip install -q transformers huggingface_hub matplotlib numpy torch

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# ---- User knobs -------------------------------------------------------------
# Point REPO_DIR to your cloned fpgallm repo (e.g. "/content/fpgallm" on Colab).
REPO_DIR = Path(os.environ.get("FPGALLM_REPO", Path(__file__).resolve().parents[1] if "__file__" in globals() else "."))
# If MODEL_DIR doesn't exist locally, Cell 2 downloads TinyLlama from HF Hub.
MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MODEL_DIR = Path(os.environ.get("TINYLLAMA_DIR", REPO_DIR.parent / "TinyLlama-1.1B-Chat-v1.0"))
# Where calibration JSON, metrics JSON, and plots are saved (set to Drive path on Colab to persist).
OUT_DIR = Path(os.environ.get("STUDY_OUT_DIR", REPO_DIR / "build" / "study"))
CALIB_CACHE = REPO_DIR / "build" / "tinyllama_calib.json"

PROMPTS = [
    "What is an FPGA? Answer in one sentence.",
    "Write a short poem about the ocean.",
    "Explain why fixed-point arithmetic differs from floating-point.",
]
MAX_NEW_TOKENS = 24          # Greedy decode length for side-by-side text test
TEACHER_FORCE_TOKENS = 16    # Max prompt tokens used for per-layer / logits stats

RUN_FP16 = True              # Native Tensor Core fp16 on Colab T4
RUN_BF16 = "auto"            # "auto" runs only if GPU supports native bf16; True/False to override
RUN_ABLATIONS = True         # Isolate each RTL approximation one by one
RUN_LONG_CONTEXT = True      # Sweep context length to inspect 0..127 softmax zeroing
CONTEXT_CHECKPOINTS = [16, 64, 128, 256]  # Bump to include 512, 1024, 2048 for longer runs

# Match TinyLlama dimensions in verif/llmtb/cfg.py before importing llmtb
os.environ["LLM_MODEL"] = "tinyllama"
os.environ["LLM_TINY"] = "0"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_DIR / "verif") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "verif"))

import torch
from transformers import AutoModelForCausalLM

from llmtb import cfg, golden
from llmtb.hf import FloatLlama, Tokenizer
from llmtb.model import rope_table
from llmtb.quantize import CALIB_PROMPTS, QuantLlama, calibrate

assert cfg.MODEL == "tinyllama", f"Expected tinyllama config, got {cfg.MODEL}"

# Disable TF32 so PyTorch fp32 is a true IEEE fp32 baseline (not rounded TF32 matmuls)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[env] device={DEVICE}  torch={torch.__version__}  cuda={torch.version.cuda}")
if DEVICE == "cuda":
    props = torch.cuda.get_device_properties(0)
    print(f"[env] gpu={props.name}  vram={props.total_memory / 1e9:.1f} GB  "
          f"cc={props.major}.{props.minor}  bf16_supported={torch.cuda.is_bf16_supported()}")
else:
    print("[env] WARNING: No CUDA GPU detected; PyTorch baselines will run on CPU.")

# %% [Cell 2] Download checkpoint (if needed) & build reference / FPGA models
def ensure_checkpoint(model_dir: Path, model_id: str) -> Path:
    if (model_dir / "config.json").exists() and (model_dir / "model.safetensors").exists():
        print(f"[ckpt] using existing checkpoint: {model_dir}")
        return model_dir
    from huggingface_hub import snapshot_download
    print(f"[ckpt] downloading {model_id} -> {model_dir} ...")
    model_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=model_id, local_dir=str(model_dir))
    return model_dir


def load_pt_model(model_dir: Path, dtype: torch.dtype, device: str):
    kwargs = {"low_cpu_mem_usage": True}
    try:
        m = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype, **kwargs)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=dtype, **kwargs)
    m.to(device)
    m.eval()
    return m


ensure_checkpoint(MODEL_DIR, MODEL_ID)

tok = Tokenizer(MODEL_DIR / "tokenizer.json")
fm = FloatLlama(MODEL_DIR)

if CALIB_CACHE.exists():
    print(f"[calib] loading cached scales: {CALIB_CACHE}")
    P = json.loads(CALIB_CACHE.read_text())
else:
    t0 = time.time()
    print("[calib] running FloatLlama calibration on CALIB_PROMPTS (takes a few minutes on CPU)...")
    P = calibrate(fm, tok, CALIB_PROMPTS)
    CALIB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    CALIB_CACHE.write_text(json.dumps(P, indent=1))
    print(f"[calib] saved {CALIB_CACHE} in {time.time() - t0:.1f}s")

t0 = time.time()
qm_logs = []
qm = QuantLlama(fm, P, log=qm_logs.append)
print("\n".join(qm_logs))
print(f"[quant] built QuantLlama in {time.time() - t0:.1f}s  "
      f"(T1_REQUANT_SHIFT={qm.mm_shift}, T3_QUANT_MULT={qm.qm}, T3_QUANT_SHIFT={qm.qs})")

# QuantLlama computes s_lg locally in __init__ (verif/llmtb/quantize.py line 149); recompute here
S_LG = P["logits"] * 1.1 / 32767.0
print(f"[quant] s_x={qm.s_x:.6g}  s_lg={S_LG:.6g}")

# Seed BOS (pos 0) in fp32 on the host, matching host/run_llm.py
qm.seed_bos(fm, tok.bos)

# Prepare PyTorch baseline configurations
pt_dtypes = [("pt_fp32", torch.float32)]
if RUN_FP16 and DEVICE == "cuda":
    pt_dtypes.append(("pt_fp16", torch.float16))
want_bf16 = (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) if RUN_BF16 == "auto" else bool(RUN_BF16)
if want_bf16:
    pt_dtypes.append(("pt_bf16", torch.bfloat16))
print("[pt] baselines:", [name for name, _ in pt_dtypes])

# %% [Cell 3] Metric helpers & PyTorch hook runner
def cosine_sim(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float((a @ b) / (na * nb))


def rel_l2(cand, ref) -> float:
    c = np.asarray(cand, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    nr = np.linalg.norm(r)
    return float(np.linalg.norm(c - r) / nr) if nr > 0.0 else 0.0


def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted)))


def kl_div(ref_logits, cand_logits) -> float:
    """Forward KL( softmax(ref) || softmax(cand) ) in nats."""
    lp = log_softmax(ref_logits)
    lq = log_softmax(cand_logits)
    p = np.exp(lp)
    return float(np.sum(p * (lp - lq)))


def logits_metrics(ref_logits, cand_logits) -> dict:
    ref = np.asarray(ref_logits, dtype=np.float64)
    cand = np.asarray(cand_logits, dtype=np.float64)
    top5_ref = np.argsort(-ref)[:5]
    top5_cand = np.argsort(-cand)[:5]
    ref_top1 = int(top5_ref[0])
    cand_top1 = int(top5_cand[0])
    cand_rank = int(np.sum(cand > cand[ref_top1])) + 1
    return {
        "cos": cosine_sim(cand, ref),
        "rel_l2": rel_l2(cand, ref),
        "rmse": float(np.sqrt(np.mean((cand - ref) ** 2))),
        "kl_nats": kl_div(ref, cand),
        "top1_match": int(ref_top1 == cand_top1),
        "top5_overlap": len(set(top5_ref.tolist()) & set(top5_cand.tolist())) / 5.0,
        "ref_top1_rank_in_cand": cand_rank,
        "ref_top1": ref_top1,
        "cand_top1": cand_top1,
    }


def run_pt_teacher_forced(model, ids):
    """Run one teacher-forced pass on PyTorch model, capturing post-layer residuals via hooks."""
    layers_out = {}
    hooks = []

    def make_hook(l_idx):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            layers_out[f"x_l{l_idx}"] = t[0].detach().float().cpu().numpy()
        return _hook

    for l_idx, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(make_hook(l_idx)))

    try:
        inp = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
        with torch.inference_mode():
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits[0].detach().float().cpu().numpy()
    finally:
        for h in hooks:
            h.remove()
    return logits, layers_out


def round_half_away(x):
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def step_ablate(
    qm,
    fm_eps,
    Kc,
    Vc,
    token,
    pos,
    *,
    softmax_mode="rtl",       # "rtl" | "float_exp_byte" | "float_exact"
    rmsnorm_mode="rtl",       # "rtl" | "round" | "float"
    silu_mode="rtl",          # "rtl" | "round" | "float"
    rope_mode="rtl",          # "rtl" | "float"
    collect_attn_stats=False,
):
    """Exact mirror of TinyModel.step() with switchable per-op RTL/float replacements."""
    H, KVH, HD, D, F = cfg.N_HEADS, cfg.N_KV_HEADS, cfg.HEAD_DIM, cfg.D_MODEL, cfg.D_FF
    Q = cfg.QKV_ELEMENTS
    G = H // KVH
    S, qm_m, qs = qm.mm_shift, qm.qm, qm.qs
    c_i16, s_i16 = rope_table(pos, qm.theta)
    inv_f = qm.theta ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)
    c_f, s_f = np.cos(pos * inv_f), np.sin(pos * inv_f)

    def do_rmsnorm(x, gamma):
        if rmsnorm_mode == "rtl":
            return golden.rmsnorm(x, gamma, qm_m, qs)
        if rmsnorm_mode == "round":
            x_i = np.asarray(x, dtype=np.int64)
            g_i = np.asarray(gamma, dtype=np.int64)
            mean = int(np.sum(x_i * x_i)) // len(x_i)
            radicand = (mean + 1) << 16
            root = math.isqrt(radicand)
            gain = ((1 << (16 + 8 + 8)) // root) & ((1 << (8 + 17)) - 1)
            denom = 1 << (2 * 8 + 16 + qs)
            # Python object ints avoid int64 overflow for large products
            out = []
            for v, g in zip(x_i.tolist(), g_i.tolist()):
                num = v * g * gain * qm_m
                mag = (abs(num) + (denom >> 1)) // denom
                r = -mag if num < 0 else mag
                out.append(max(-128, min(127, r)))
            return np.array(out, dtype=np.int64)
        # rmsnorm_mode == "float" (real eps mapped into squared int16 code units)
        xf = np.asarray(x, dtype=np.float64)
        eps_codes = fm_eps / (qm.s_x ** 2)
        rms = math.sqrt(float(np.mean(xf * xf)) + eps_codes)
        q = (xf / rms) * np.asarray(gamma, dtype=np.float64) * (qm_m / (256.0 * (1 << qs)))
        return np.clip(round_half_away(q), -128, 127).astype(np.int64)

    def do_rope(vec, rotate):
        if rope_mode == "rtl":
            return golden.rope_head(vec, c_i16, s_i16, pos, rotate)
        P_half = HD // 2
        xf = np.asarray(vec, dtype=np.float64) / 128.0
        if pos == 0 or not rotate:
            yf = xf
        else:
            x0, x1 = xf[:P_half], xf[P_half:]
            yf = np.concatenate([x0 * c_f - x1 * s_f, x0 * s_f + x1 * c_f])
        return np.clip(round_half_away(yf), -128, 127).astype(np.int64)

    def do_silu_mul(gu):
        if silu_mode == "rtl":
            return golden.silu_mul_interleaved(gu, F, qm_m, qs)
        idx = np.arange(F)
        g = np.asarray(gu)[(idx // 32) * 64 + idx % 32]
        u = np.asarray(gu)[(idx // 32) * 64 + 32 + idx % 32]
        if silu_mode == "round":
            sg = golden.silu(g)
            denom = 1 << (16 + qs)
            out = []
            for a, b in zip(sg.tolist(), u.tolist()):
                num = a * b * qm_m
                mag = (abs(num) + (denom >> 1)) // denom
                r = -mag if num < 0 else mag
                out.append(max(-128, min(127, r)))
            return np.array(out, dtype=np.int64)
        # silu_mode == "float"
        gf = g.astype(np.float64) / 256.0
        sig = 1.0 / (1.0 + np.exp(-np.clip(gf, -60.0, 60.0)))
        sg_q8 = (gf * sig) * 256.0
        q = sg_q8 * u.astype(np.float64) * (qm_m / float(1 << (16 + qs)))
        return np.clip(round_half_away(q), -128, 127).astype(np.int64)

    trace = {}
    attn_zero_fracs = []
    attn_mass_lost = []
    x = qm.emb[token].astype(np.int64)
    for l in range(cfg.N_LAYERS):
        h = do_rmsnorm(x, qm.g_attn[l])
        qkv = golden.gemm(h[None], qm.Wqkv[l], qm.s_qkv[l], cfg.OUT_VEC, shift=S)[0]
        q8 = np.zeros(Q, np.int64)
        for hh in range(H + 2 * KVH):
            q8[hh * HD:(hh + 1) * HD] = do_rope(qkv[hh * HD:(hh + 1) * HD], hh < H + KVH)
        for kvh in range(KVH):
            Kc[l, kvh, :, pos] = q8[(H + kvh) * HD:(H + kvh + 1) * HD]
            Vc[l, kvh, pos, :] = q8[(H + KVH + kvh) * HD:(H + KVH + kvh + 1) * HD]
        heads = np.zeros(D, np.int64)
        for hh in range(H):
            g = hh // G
            sc = golden.gemm(q8[hh * HD:(hh + 1) * HD][None], Kc[l, g][:, :pos + 1],
                             qm.ks[l][g][:pos + 1], cfg.OUT_VEC, shift=S)[0]
            if softmax_mode == "rtl":
                p = golden.softmax_i8(sc)
                heads[hh * HD:(hh + 1) * HD] = golden.gemm(p[None], Vc[l, g][:pos + 1], qm.vs[l][g], cfg.OUT_I8, shift=S)[0]
            elif softmax_mode == "float_exp_byte":
                sf = sc.astype(np.float64) / 256.0
                e = np.exp(sf - sf.max())
                p_f = e / e.sum()
                p = np.rint(127.0 * p_f).astype(np.int64)
                heads[hh * HD:(hh + 1) * HD] = golden.gemm(p[None], Vc[l, g][:pos + 1], qm.vs[l][g], cfg.OUT_I8, shift=S)[0]
            else:  # float_exact
                sf = sc.astype(np.float64) / 256.0
                e = np.exp(sf - sf.max())
                p_f = e / e.sum()
                p = np.rint(127.0 * p_f).astype(np.int64)  # tracked for stats only
                acc_f = (p_f * 127.0) @ Vc[l, g][:pos + 1].astype(np.float64)
                scaled = acc_f * qm.vs[l][g].astype(np.float64) / float(1 << S)
                heads[hh * HD:(hh + 1) * HD] = np.clip(round_half_away(scaled), -128, 127).astype(np.int64)
            if collect_attn_stats:
                sf = sc.astype(np.float64) / 256.0
                ef = np.exp(sf - sf.max())
                pf = ef / ef.sum()
                attn_zero_fracs.append(float(np.mean(p == 0)))
                attn_mass_lost.append(float(np.sum(pf[p == 0])))
        att = golden.gemm(heads[None], qm.Wo[l], qm.s_wo[l], cfg.OUT_VEC, shift=S)[0]
        x = golden.resadd(x, att)
        h = do_rmsnorm(x, qm.g_mlp[l])
        Wgu, sgu = qm.gu(l)
        gu = golden.gemm(h[None], Wgu, sgu, cfg.OUT_VEC, shift=S)[0]
        u = do_silu_mul(gu)
        m = golden.gemm(u[None], qm.Wd[l], qm.sd[l], cfg.OUT_VEC, shift=S)[0]
        x = golden.resadd(x, m)
        trace[f"x_l{l}"] = x
    h = do_rmsnorm(x, qm.g_final)
    logits = golden.gemm(h[None], qm.Wlm, qm.s_lm, cfg.OUT_VEC, shift=S)[0]
    trace.update(x=x, h=h, logits=logits, token=golden.argmax(logits))
    if collect_attn_stats:
        trace["attn_zero_frac"] = float(np.mean(attn_zero_fracs))
        trace["attn_mass_lost"] = float(np.mean(attn_mass_lost))
    return trace


# %% [Cell 4] Teacher-forced comparison: PyTorch CUDA (fp32/fp16/bf16) vs FloatLlama vs FPGA golden
primary_prompt = PROMPTS[0]
ids_full = tok.chat(primary_prompt)
ids_tf = ids_full[:TEACHER_FORCE_TOKENS]
print(f"\n[tf] prompt={primary_prompt!r}  tokens={len(ids_full)} (evaluating first {len(ids_tf)})")

# 1) PyTorch baselines
pt_results = {}
pt_models = {}
for name, dt in pt_dtypes:
    m = load_pt_model(MODEL_DIR, dt, DEVICE)
    pt_models[name] = m
    t0 = time.time()
    logits_all, layer_res = run_pt_teacher_forced(m, ids_tf)
    pt_results[name] = {"logits": logits_all, "layers": layer_res}
    print(f"[tf] {name:8s} done in {time.time() - t0:.2f}s (attn_impl={getattr(m.config, '_attn_implementation', '?')})")

# 2) Repo's own FloatLlama (fp32 NumPy reference)
fm.reset()
fl_logits = []
for pos, t in enumerate(ids_tf):
    fm.trace = {} if pos == len(ids_tf) - 1 else None
    fl_logits.append(fm.step(t, pos))
fl_logits = np.stack(fl_logits, axis=0)
fl_layers = {k: v for k, v in fm.trace.items()}

# 3) Repo's bit-exact FPGA integer path (QuantLlama + golden.py)
qm.reset()
fpga_logits_raw = []
for pos, t in enumerate(ids_tf):
    if pos == 0:
        continue  # pos 0 (BOS) is seeded in float on host
    r = qm.step(t, pos)
    fpga_logits_raw.append(r["logits"])
fpga_logits_raw = np.stack(fpga_logits_raw, axis=0)       # positions 1..T-1
fpga_logits_real = fpga_logits_raw.astype(np.float64) * S_LG
fpga_layers_last = {f"x_l{l}": r[f"x_l{l}"] * qm.s_x for l in range(cfg.N_LAYERS)}

# Sanity check: FloatLlama vs PyTorch fp32 (should agree tightly!)
ref_all = pt_results["pt_fp32"]["logits"]
ref_last = ref_all[-1]
ref_layers_last = {f"x_l{l}": pt_results["pt_fp32"]["layers"][f"x_l{l}"][-1] for l in range(cfg.N_LAYERS)}

print("\n=== Last prompt token logits vs PyTorch CUDA fp32 ===")
summary_rows = []
for label, cand_all in [
    ("FloatLlama (NumPy)", fl_logits[1:]),
    *[
        (name, pt_results[name]["logits"][1:])
        for name, _ in pt_dtypes
        if name != "pt_fp32"
    ],
    ("FPGA golden (int)", fpga_logits_real),
]:
    last_m = logits_metrics(ref_last, cand_all[-1])
    pos_cos = [cosine_sim(cand_all[i], ref_all[i + 1]) for i in range(len(cand_all))]
    pos_kl = [kl_div(ref_all[i + 1], cand_all[i]) for i in range(len(cand_all))]
    pos_t1 = [int(np.argmax(cand_all[i]) == np.argmax(ref_all[i + 1])) for i in range(len(cand_all))]
    row = {
        "system": label,
        "last_cos": last_m["cos"],
        "last_kl": last_m["kl_nats"],
        "last_rmse": last_m["rmse"],
        "last_top1": last_m["top1_match"],
        "last_top5": last_m["top5_overlap"],
        "ref_rank": last_m["ref_top1_rank_in_cand"],
        "mean_pos_cos": float(np.mean(pos_cos)),
        "mean_pos_kl": float(np.mean(pos_kl)),
        "mean_pos_top1": float(np.mean(pos_t1)),
    }
    summary_rows.append(row)
    print(f"  {label:20s} | cos={row['last_cos']:.5f}  KL={row['last_kl']:.4f}  "
          f"RMSE={row['last_rmse']:.3f}  top1={row['last_top1']}  top5={row['last_top5']:.2f}  "
          f"ref_rank={row['ref_rank']:2d} | mean(pos 1..{len(ids_tf)-1}): "
          f"cos={row['mean_pos_cos']:.5f}  KL={row['mean_pos_kl']:.4f}  top1={row['mean_pos_top1']:.2f}")

# Per-layer residual trajectory at last prompt token
layer_curves = {"fpga_golden": [], "float_llama": []}
for name, _ in pt_dtypes:
    if name != "pt_fp32":
        layer_curves[name] = []

print("\n=== Per-layer residual error vs PyTorch CUDA fp32 (last prompt token) ===")
print("  layer |   FPGA rel   FPGA cos |  fp16 rel  fp16 cos" if "pt_fp16" in pt_results else "  layer |   FPGA rel   FPGA cos")
for l in range(cfg.N_LAYERS):
    key = f"x_l{l}"
    xr = ref_layers_last[key]
    fpga_rec = {"layer": l, "rel_l2": rel_l2(fpga_layers_last[key], xr), "cos": cosine_sim(fpga_layers_last[key], xr)}
    layer_curves["fpga_golden"].append(fpga_rec)
    layer_curves["float_llama"].append({"layer": l, "rel_l2": rel_l2(fl_layers[key], xr), "cos": cosine_sim(fl_layers[key], xr)})
    for name, _ in pt_dtypes:
        if name != "pt_fp32":
            xl = pt_results[name]["layers"][key][-1]
            layer_curves[name].append({"layer": l, "rel_l2": rel_l2(xl, xr), "cos": cosine_sim(xl, xr)})
    if l in (0, 1, 5, 10, 15, 20, cfg.N_LAYERS - 1):
        extra = ""
        if "pt_fp16" in pt_results:
            rec16 = layer_curves["pt_fp16"][-1]
            extra = f" | {rec16['rel_l2']:8.5f}  {rec16['cos']:8.5f}"
        print(f"   {l:2d}   |   {fpga_rec['rel_l2']:8.4f}   {fpga_rec['cos']:8.5f}{extra}")

# %% [Cell 5] End-to-end greedy text generation (GPU vs FPGA bit-exact math)
def greedy_generate_pt(model, ids, n_new, eos_id):
    dev = next(model.parameters()).device
    inp = torch.tensor([ids], dtype=torch.long, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out = []
    with torch.inference_mode():
        res = model(input_ids=inp, use_cache=True)
        past = res.past_key_values
        nxt = int(torch.argmax(res.logits[0, -1]).item())
        for _ in range(n_new):
            out.append(nxt)
            if nxt == eos_id:
                break
            step_in = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            res = model(input_ids=step_in, past_key_values=past, use_cache=True)
            past = res.past_key_values
            nxt = int(torch.argmax(res.logits[0, -1]).item())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    return out, dt


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


gen_results = {}
for p_text in PROMPTS:
    ids = tok.chat(p_text)
    print(f"\n=== Prompt ({len(ids)} tok): {p_text!r} ===")
    entry = {"prompt": p_text, "n_prompt_tokens": len(ids), "runs": {}}
    ref_out = None
    for name, _ in pt_dtypes:
        out_ids, dt = greedy_generate_pt(pt_models[name], ids, MAX_NEW_TOKENS, tok.eos)
        if name == "pt_fp32":
            ref_out = out_ids
        d = first_diff(ref_out, out_ids)
        entry["runs"][name] = {"tokens": out_ids, "text": tok.decode(out_ids), "first_diff_vs_fp32": d, "wall_s": dt}
        print(f"  [{name:10s}] ({dt:.2f}s, diff@{d}): {tok.decode(out_ids)!r}")

    t0 = time.time()
    fpga_out = qm.generate(ids, MAX_NEW_TOKENS, stop=tok.eos)
    dt = time.time() - t0
    d = first_diff(ref_out, fpga_out)
    entry["runs"]["fpga_golden"] = {"tokens": fpga_out, "text": tok.decode(fpga_out), "first_diff_vs_fp32": d, "cpu_sim_s": dt}
    print(f"  [fpga_gold ] (CPU sim {dt:.1f}s, diff@{d}): {tok.decode(fpga_out)!r}")
    gen_results[p_text] = entry

# Free GPU models if you want to inspect memory; keep pt_fp32 around if needed later
del pt_models
if DEVICE == "cuda":
    torch.cuda.empty_cache()

# %% [Cell 6] Ablation study: which RTL approximation causes the error?
ablation_results = []
if RUN_ABLATIONS:
    print("\n=== Hardware-Specific Ablations (last token of primary prompt vs PyTorch fp32) ===")
    configs = [
        ("full_rtl",               dict(seed_bos=True)),
        ("softmax_float_exp_byte", dict(seed_bos=True, softmax_mode="float_exp_byte")),
        ("softmax_float_exact",    dict(seed_bos=True, softmax_mode="float_exact")),
        ("rmsnorm_round",          dict(seed_bos=True, rmsnorm_mode="round")),
        ("rmsnorm_float",          dict(seed_bos=True, rmsnorm_mode="float")),
        ("silu_mul_round",         dict(seed_bos=True, silu_mode="round")),
        ("silu_mul_float",         dict(seed_bos=True, silu_mode="float")),
        ("rope_float",             dict(seed_bos=True, rope_mode="float")),
        ("all_t2_t3_float",        dict(seed_bos=True, softmax_mode="float_exact", rmsnorm_mode="float",
                                        silu_mode="float", rope_mode="float")),
        ("no_float_bos_seed",      dict(seed_bos=False)),
    ]
    for label, kw in configs:
        use_seed = kw.pop("seed_bos", True)
        Kc = np.zeros((cfg.N_LAYERS, cfg.N_KV_HEADS, cfg.HEAD_DIM, cfg.MAX_SEQ), dtype=np.int64)
        Vc = np.zeros((cfg.N_LAYERS, cfg.N_KV_HEADS, cfg.MAX_SEQ, cfg.HEAD_DIM), dtype=np.int64)
        if use_seed:
            Kc[:, :, :, 0] = qm.bos_k
            Vc[:, :, 0, :] = qm.bos_v
        start_pos = 1 if use_seed else 0
        for pos in range(start_pos, len(ids_tf)):
            r = step_ablate(qm, fm.eps, Kc, Vc, ids_tf[pos], pos, **kw)
        if label == "full_rtl":
            assert np.array_equal(r["logits"], fpga_logits_raw[-1]), "step_ablate(full_rtl) diverged from qm.step()!"
        m = logits_metrics(ref_last, r["logits"].astype(np.float64) * S_LG)
        l_last = rel_l2(r[f"x_l{cfg.N_LAYERS - 1}"] * qm.s_x, ref_layers_last[f"x_l{cfg.N_LAYERS - 1}"])
        rec = {"ablation": label, "l21_rel_l2": l_last, **m}
        ablation_results.append(rec)
        print(f"  {label:24s} | l21_rel={l_last:.4f}  cos={m['cos']:.5f}  "
              f"KL={m['kl_nats']:.4f}  top1={m['top1_match']}  top5={m['top5_overlap']:.2f}  rank={m['ref_top1_rank_in_cand']:2d}")

# %% [Cell 7] Context-length sweep: testing 0..127 softmax probability zeroing
context_results = []
if RUN_LONG_CONTEXT:
    max_ctx = max(CONTEXT_CHECKPOINTS)
    print(f"\n=== Context-length sweep up to {max_ctx} tokens ===")
    filler = (
        "An FPGA is a reconfigurable integrated circuit whose logic blocks and "
        "interconnects can be wired into a custom transformer accelerator. Unlike "
        "a GPU that fetches instructions for fixed shader cores, an FPGA streams "
        "weights directly from HBM pseudo-channels into a matched systolic array. "
    )
    long_ids = tok.encode(filler * ((max_ctx // 40) + 2), bos=True)[:max_ctx]
    assert len(long_ids) == max_ctx, f"Expected {max_ctx} tokens, got {len(long_ids)}"

    pt_fp32 = load_pt_model(MODEL_DIR, torch.float32, DEVICE)
    pt_long_logits, _ = run_pt_teacher_forced(pt_fp32, long_ids)
    del pt_fp32
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    Kc_rtl = np.zeros((cfg.N_LAYERS, cfg.N_KV_HEADS, cfg.HEAD_DIM, cfg.MAX_SEQ), dtype=np.int64)
    Vc_rtl = np.zeros((cfg.N_LAYERS, cfg.N_KV_HEADS, cfg.MAX_SEQ, cfg.HEAD_DIM), dtype=np.int64)
    Kc_sm = np.zeros_like(Kc_rtl)
    Vc_sm = np.zeros_like(Vc_rtl)
    Kc_rtl[:, :, :, 0] = Kc_sm[:, :, :, 0] = qm.bos_k
    Vc_rtl[:, :, 0, :] = Vc_sm[:, :, 0, :] = qm.bos_v

    ckpts = set(CONTEXT_CHECKPOINTS)
    for pos in range(1, max_ctx):
        is_ck = (pos + 1) in ckpts
        r_rtl = step_ablate(qm, fm.eps, Kc_rtl, Vc_rtl, long_ids[pos], pos, collect_attn_stats=is_ck)
        r_sm = step_ablate(qm, fm.eps, Kc_sm, Vc_sm, long_ids[pos], pos, softmax_mode="float_exact")
        if is_ck:
            ref_l = pt_long_logits[pos]
            m_rtl = logits_metrics(ref_l, r_rtl["logits"].astype(np.float64) * S_LG)
            m_sm = logits_metrics(ref_l, r_sm["logits"].astype(np.float64) * S_LG)
            rec = {
                "ctx_len": pos + 1,
                "rtl_cos": m_rtl["cos"],
                "rtl_kl": m_rtl["kl_nats"],
                "rtl_top1": m_rtl["top1_match"],
                "rtl_top5": m_rtl["top5_overlap"],
                "float_sm_cos": m_sm["cos"],
                "float_sm_kl": m_sm["kl_nats"],
                "float_sm_top1": m_sm["top1_match"],
                "attn_zero_frac": r_rtl["attn_zero_frac"],
                "attn_mass_lost": r_rtl["attn_mass_lost"],
            }
            context_results.append(rec)
            print(f"  ctx={pos + 1:4d} | RTL cos={rec['rtl_cos']:.4f} KL={rec['rtl_kl']:.3f} top1={rec['rtl_top1']} | "
                  f"floatSM cos={rec['float_sm_cos']:.4f} KL={rec['float_sm_kl']:.3f} | "
                  f"p==0: {rec['attn_zero_frac']*100:5.1f}%  mass_lost: {rec['attn_mass_lost']*100:5.2f}%")

# %% [Cell 8] Save JSON results & generate comparison plots
payload = {
    "model_id": MODEL_ID,
    "device": DEVICE,
    "gpu_name": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
    "torch_version": torch.__version__,
    "quant_params": {"s_x": qm.s_x, "s_lg": S_LG, "mm_shift": qm.mm_shift, "qm": qm.qm, "qs": qm.qs},
    "logits_summary": summary_rows,
    "layer_curves": layer_curves,
    "generation": gen_results,
    "ablations": ablation_results,
    "context_sweep": context_results,
}
out_json = OUT_DIR / "results.json"
out_json.write_text(json.dumps(payload, indent=2))
print(f"\n[save] wrote {out_json}")

try:
    import matplotlib.pyplot as plt

    # 1) Per-layer residual error
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    layers = [r["layer"] for r in layer_curves["fpga_golden"]]
    for key, label in [("fpga_golden", "FPGA golden (int)"), ("pt_fp16", "PyTorch fp16"),
                       ("pt_bf16", "PyTorch bf16"), ("float_llama", "FloatLlama (NumPy)")]:
        if key in layer_curves:
            ax[0].plot(layers, [r["rel_l2"] for r in layer_curves[key]], marker="o", ms=3, label=label)
            ax[1].plot(layers, [r["cos"] for r in layer_curves[key]], marker="o", ms=3, label=label)
    ax[0].set_title("Per-Layer Residual Relative L2 Error vs CUDA fp32")
    ax[0].set_xlabel("Layer"); ax[0].set_ylabel("Relative L2 Error"); ax[0].grid(True, alpha=0.3); ax[0].legend()
    ax[1].set_title("Per-Layer Residual Cosine Similarity vs CUDA fp32")
    ax[1].set_xlabel("Layer"); ax[1].set_ylabel("Cosine Similarity"); ax[1].grid(True, alpha=0.3); ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "layer_error.png", dpi=150)
    plt.show()

    # 2) Ablations bar chart
    if ablation_results:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        labels = [r["ablation"] for r in ablation_results]
        kls = [r["kl_nats"] for r in ablation_results]
        ax.barh(labels[::-1], kls[::-1])
        ax.set_xlabel("KL Divergence vs CUDA fp32 (nats, lower is better)")
        ax.set_title("RTL Approximation Ablation (last prompt token)")
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "ablation.png", dpi=150)
        plt.show()

    # 3) Context-length sweep
    if context_results:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        xs = [r["ctx_len"] for r in context_results]
        ax[0].plot(xs, [r["rtl_kl"] for r in context_results], marker="o", label="Full RTL (0..127 softmax)")
        ax[0].plot(xs, [r["float_sm_kl"] for r in context_results], marker="s", label="RTL + fp64 softmax")
        ax[0].set_title("Logits KL Divergence vs Context Length")
        ax[0].set_xlabel("Context length (tokens)"); ax[0].set_ylabel("KL vs CUDA fp32 (nats)")
        ax[0].grid(True, alpha=0.3); ax[0].legend()
        ax[1].plot(xs, [r["attn_zero_frac"] * 100 for r in context_results], marker="o", label="% probs == 0")
        ax[1].plot(xs, [r["attn_mass_lost"] * 100 for r in context_results], marker="s", label="% mass zeroed")
        ax[1].set_title("0..127 Softmax Zeroing vs Context Length")
        ax[1].set_xlabel("Context length (tokens)"); ax[1].set_ylabel("Percent (%)")
        ax[1].grid(True, alpha=0.3); ax[1].legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "context_sweep.png", dpi=150)
        plt.show()
    print(f"[save] plots written to {OUT_DIR}")
except Exception as e:
    print(f"[plot] skipped plotting: {e}")
