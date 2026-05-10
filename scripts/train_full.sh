#!/usr/bin/env bash
# Full training run on MI300X — only run after quick_validate.sh looks good.
# Defaults are tuned for budget: 2 epochs, LoRA, larger batch (HBM-friendly).
#
# Estimated wall-time on MI300X for ~66K examples × 1 epoch (full FT): 3-5 hours.
# Cost at $1.99/hr: $6-10. Run a 2nd epoch only if eval_loss is still falling.
#
# WATCH FOR: eval_loss climbing while train_loss keeps dropping = overfitting.
# Trainer auto-keeps best-val checkpoint; you can also Ctrl-C and use the latest
# checkpoint-NNN that was still healthy.
#
# Always run inside tmux:
#   tmux new -s train
#   bash scripts/train_full.sh 2>&1 | tee runs/train.log
#   # Detach: Ctrl-b d
#   # Reattach later: tmux attach -t train

set -euo pipefail

MODEL="${MODEL:-google/gemma-4-e2b-it}"
TRAIN="${TRAIN:-data/processed/train.jsonl}"
VAL="${VAL:-data/processed/val.jsonl}"
OUT="${OUT:-runs/e2b-fullft-v1}"
EPOCHS="${EPOCHS:-1}"            # 66K diverse examples; 1 epoch usually enough.
                                  # Set EPOCHS=2 if eval_loss hasn't plateaued.
LR="${LR:-2e-5}"                 # full FT needs ~10x lower LR than LoRA
BATCH="${BATCH:-4}"              # full FT uses more HBM for grads/optim than LoRA
GRAD_ACCUM="${GRAD_ACCUM:-4}"    # effective batch = 16
SEQ_LEN="${SEQ_LEN:-2048}"
EVAL_STEPS="${EVAL_STEPS:-200}"
SAVE_STEPS="${SAVE_STEPS:-400}"

mkdir -p "$OUT"

echo "=== train_full ==="
echo "model:       $MODEL"
echo "train:       $TRAIN"
echo "epochs:      $EPOCHS"
echo "lr:          $LR"
echo "batch:       $BATCH (per device) × grad_accum $GRAD_ACCUM = effective $((BATCH * GRAD_ACCUM))"
echo "seq_len:     $SEQ_LEN"
echo "out:         $OUT"
echo

START=$(date +%s)

python scripts/train_sft.py \
    --model "$MODEL" \
    --train "$TRAIN" \
    --val "$VAL" \
    --output "$OUT" \
    --full-ft \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --batch-size "$BATCH" \
    --grad-accum "$GRAD_ACCUM" \
    --max-seq-len "$SEQ_LEN" \
    --eval-steps "$EVAL_STEPS" \
    --save-steps "$SAVE_STEPS" \
    --logging-steps 20

END=$(date +%s)
HOURS=$(awk "BEGIN { printf \"%.2f\", ($END - $START) / 3600 }")
COST=$(awk "BEGIN { printf \"%.2f\", $HOURS * 1.99 }")
echo
echo "=== done ==="
echo "wall-time:  ${HOURS} hours"
echo "cost:       \$${COST}  (at \$1.99/hr)"
echo "adapter:    $OUT/adapter"
echo
echo "Next:"
echo "  bash scripts/eval_after_train.sh $OUT/adapter"
echo "  # then in chat: judge the batch at data/eval/${OUT##*/}/judge_batch.jsonl"
echo
echo "*** Don't forget to power off the droplet when fully done. ***"
