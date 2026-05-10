# MI300X Gemma 4 E2B IT

Scripts and configs for fine-tuning `google/gemma-4-e2b-it` on Indonesian recipes using AMD MI300X (ROCm 7.2).

## Scripts

| File | What it does |
|---|---|
| `scripts/prepare_data.py` | Converts parquet dataset → train/val/test JSONL splits |
| `scripts/pre_eval.py` | Runs baseline eval on stock model (LM Studio or HF backend) |
| `scripts/train_sft.py` | SFT training script (full FT or LoRA) |
| `scripts/train_full.sh` | Wrapper for full fine-tune (1 epoch, bf16) |
| `scripts/quick_validate.sh` | ~30-min sanity check on a subsample before full run |
| `scripts/eval_adapter.py` | Post-training eval against fine-tuned model |
| `scripts/eval_after_train.sh` | Wrapper for post-FT eval |

## Requirements

| File | What it's for |
|---|---|
| `requirements-train.txt` | Pinned training stack (ROCm 7.2) |
| `requirements-gguf.txt` | GGUF quantization dependencies |
| `requirements-frozen.txt` | Full frozen environment snapshot |
