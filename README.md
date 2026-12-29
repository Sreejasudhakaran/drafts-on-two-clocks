# Drafts on Two Clocks

Exact-output local inference engine submission for **Qwen/Qwen2.5-1.5B** (FP16) on a single Google Colab **NVIDIA Tesla T4**.

## Environment
- **GPU:** Tesla T4
- **PyTorch:** `2.12.0+cu126`
- **Transformers:** `5.15.1`
- **Target revision:** `8faed761d45a263340a0528343f099c05c9a4323`

## Repository Layout
- `submission.py` — Judge adapter exporting `make_engine(context, variant)` (`"optimized"` and `"ablation"`)
- `requirements.txt` — Empty (uses the supplied Colab T4 environment)
- `report.pdf` — 3–5 page project report
- `results/practice.json` — Raw 3-trial outputs for `baseline`, `optimized`, and `ablation` on `burst` and `pressure`

## Reproduce `results/practice.json`
From a Colab T4 runtime with the participant kit extracted to `/content/drafts-on-two-clocks`:

```bash
python benchmark/prepare_inputs.py --out public-inputs.json && python benchmark/setup_t4.py && python run_practice.py
