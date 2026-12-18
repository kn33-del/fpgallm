# FPGA vs GPU Comparative Accuracy Study

This folder holds a ready-to-upload Jupyter/Colab notebook and its plain-Python source:

- [colab_compare.ipynb](colab_compare.ipynb) — upload directly to Google Colab (`File → Upload notebook`) or Kaggle.
- [colab_compare.py](colab_compare.py) — the same code as a script with `# %%` cell markers (`python3 study/colab_compare.py`).

Both compare the bit-exact integer datapath of `fpgallm` (`verif/llmtb/golden.py` + `QuantLlama`) against conventional PyTorch/CUDA execution (`fp32`, `fp16`, and `bf16` when natively supported) using the **exact same token IDs**.

## How the `golden.py` dependency works

The notebook **imports** `llmtb` (`cfg`, `golden`, `hf`, `model`, `quantize`) from `verif/llmtb/` rather than copying those files inline, so it stays in sync with the repo's RTL-verified math.

On Colab, **Cell 0** handles that dependency automatically via either option:
1. **Git clone (easiest if public/accessible):** Set `REPO_URL = "https://github.com/<org>/fpgallm.git"` in Cell 0.
2. **Upload a tiny zip (~60 KB, works for private repos or unpushed local edits):** Run this locally from the repo root, then upload `verif.zip` when Cell 0 prompts you:
   ```sh
   zip -r verif.zip verif/llmtb -x "*/__pycache__/*"
   ```

## Quick start on Google Colab (free T4)

1. Upload [colab_compare.ipynb](colab_compare.ipynb) to Colab and select **GPU (T4)** (`Runtime → Change runtime type → T4 GPU`).
2. Run **Cell 0** (either set `REPO_URL` or upload `verif.zip`; optionally uncomment the Google Drive lines to persist outputs and weights).
3. Run Cells 1–8 in order:
   - Cell 2 automatically downloads `TinyLlama/TinyLlama-1.1B-Chat-v1.0` and builds/caches `build/tinyllama_calib.json`.
   - On Colab's T4, `pt_fp16` runs natively (`bf16` is skipped automatically when `torch.cuda.is_bf16_supported()` is `False`). To include native `bf16`, run on an L4, A10G, RTX 4090, or A100.

## What the notebook measures

- **Cell 4 — Teacher-forced accuracy:** PyTorch CUDA `fp32` (with TF32 disabled) vs `FloatLlama` (NumPy sanity check), PyTorch `fp16`/`bf16`, and FPGA `golden.py`. Reports per-layer residual relative L2 error & cosine similarity (all 22 layers via forward hooks), plus logits cosine, real-scale RMSE, forward KL divergence (nats), top-1 match, top-5 overlap, and the rank of the `fp32` argmax token.
- **Cell 5 — Greedy text generation:** Side-by-side generated text and first token divergence index vs CUDA `fp32`.
- **Cell 6 — Hardware-specific ablations:** Asserts `full_rtl` matches `qm.step()` bit-for-bit, then swaps individual RTL approximations one at a time (`softmax_float_exp_byte`, `softmax_float_exact`, `rmsnorm_round`/`float`, `silu_mul_round`/`float`, `rope_float`, `all_t2_t3_float`, and `no_float_bos_seed`).
- **Cell 7 — Context-length sweep:** Tracks KL/cosine and the fraction of attention probabilities rounded to zero (`p == 0`) as sequence length grows (default `[16, 64, 128, 256]`; extend `CONTEXT_CHECKPOINTS` up to `2048` for longer runs).
- **Cell 8 — Outputs:** Saves `results.json`, `layer_error.png`, `ablation.png`, and `context_sweep.png` into `STUDY_OUT_DIR` (default `build/study/`).

## Note on speed vs accuracy

`golden.py` is a **functional (numeric) mirror** of the RTL, not a hardware performance model. Treat its CPU runtime strictly as simulation overhead — real FPGA latency/tokens-per-second must come from Verilator or U55C `perf_t` counters.
