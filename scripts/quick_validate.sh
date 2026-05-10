#!/usr/bin/env bash
# Quick validation run on MI300X — half-epoch on a 5K subsample to confirm:
#   - dependencies + model load work
#   - loss curve is sensible (drops steadily)
#   - generation post-train looks dish-aware on a handful of samples
#
# Target wall-time: 20-40 minutes. Cost at $1.99/hr: ~$0.70-$1.30.
# Run inside tmux so an SSH drop doesn't kill it.
#
# Usage:
#   tmux new -s validate
#   bash scripts/quick_validate.sh 2>&1 | tee runs/validate.log

set -euo pipefail

MODEL="${MODEL:-google/gemma-4-e2b-it}"
TRAIN_FULL="${TRAIN_FULL:-data/processed/train.jsonl}"
VAL="${VAL:-data/processed/val.jsonl}"
OUT="${OUT:-runs/validate}"
SUBSAMPLE_SIZE="${SUBSAMPLE_SIZE:-5000}"

mkdir -p "$OUT"

echo "[1/3] subsample ${SUBSAMPLE_SIZE} from ${TRAIN_FULL}"
python - <<PY
import json, random
random.seed(42)
rows = [l for l in open("$TRAIN_FULL", encoding="utf-8") if l.strip()]
random.shuffle(rows)
rows = rows[:$SUBSAMPLE_SIZE]
with open("$OUT/train_sub.jsonl", "w", encoding="utf-8") as f:
    f.writelines(rows)
print(f"wrote {len(rows)} rows")
PY

echo "[2/3] half-epoch full fine-tune"
# Same flags as train_full.sh so what we validate is what we run.
# DTYPE override via env: DTYPE=fp32 bash scripts/quick_validate.sh
python scripts/train_sft.py \
    --model "$MODEL" \
    --train "$OUT/train_sub.jsonl" \
    --val "$VAL" \
    --output "$OUT" \
    --full-ft \
    --dtype "${DTYPE:-bf16}" \
    --epochs 0.5 \
    --lr 2e-5 \
    --batch-size 4 \
    --grad-accum 4 \
    --max-seq-len 2048 \
    --eval-steps 50 \
    --save-steps 200 \
    --logging-steps 1

echo "[3/3] mini-eval (5 samples) — eyeball check"
# Full FT saves to $OUT/model; LoRA saves to $OUT/adapter. Pick whichever exists.
TRAINED_DIR="$OUT/model"; [ -d "$OUT/adapter" ] && TRAINED_DIR="$OUT/adapter"
python scripts/eval_adapter.py \
    --base "$MODEL" \
    --adapter "$TRAINED_DIR" \
    --test data/processed/test.jsonl \
    --out "$OUT/eval" \
    --n 5 --max-new-tokens 1024

echo
echo "=== validation summary ==="
echo "loss curve: check $OUT/trainer_state.json"
echo "samples:    cat $OUT/eval/judge_batch.jsonl | head -5"
echo
echo "Decision rules:"
echo "  - train_loss should drop steadily; target < 1.8 by end of half-epoch."
echo "  - eval_loss should track within ~0.3 of train_loss (gap = overfitting)."
echo "  - 5-sample outputs should feel more dish-aware than baseline."
echo "  - NaN losses or 'loss exploded' = LR too high; halve and retry."
echo "If any of those fail, fix before kicking off the full run."
