"""
Supervised fine-tune Gemma 4 (e2b) on the Indonesian recipe corpus.

Designed for AMD MI300X + ROCm 7.2. With 192 GB HBM, LoRA in bf16 fits easily;
QLoRA is included as an option for parameter studies / smaller GPUs.

Install on the droplet:
    # PyTorch ROCm 7.2 wheel — see https://pytorch.org/get-started/locally/
    pip install "transformers>=4.45" "trl>=0.11" "peft>=0.13" \
                "accelerate>=0.34" "datasets>=3.0" sentencepiece

    # Optional, for QLoRA on ROCm:
    pip install bitsandbytes  # use the ROCm fork if upstream wheels lack hip support

Usage (LoRA, recommended first run):
    python scripts/train_sft.py \
        --model google/gemma-4-e2b-it \
        --train data/processed/train.jsonl \
        --val   data/processed/val.jsonl \
        --output runs/e2b-lora-r1 \
        --epochs 3 --lr 2e-4 --batch-size 4 --grad-accum 4

Usage (QLoRA):
    python scripts/train_sft.py ... --quant 4bit

After training, the LoRA adapter is in `runs/<name>/adapter/`.
Run pre_eval against it via scripts/eval_adapter.py (separate file).

Notes
-----
- Default task: Title + Category -> "Bahan: ... Langkah: ..." in Bahasa Indonesia.
  Same prompt template as scripts/pre_eval.py:build_prompt — keeps train and
  eval distributions aligned.
- We freeze base weights and train LoRA on all linear projections. With 192 GB
  HBM you can also full-FT (`--full-ft`) but iteration is slower.
- Validation runs every `--eval-steps`; the best-val checkpoint is kept.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def render_target(rec: dict) -> str:
    """Same recipe rendering as pre_eval.render_reference. Keep in sync."""
    lines = ["Bahan:"]
    lines += [f"- {x}" for x in rec["ingredients"]]
    lines.append("")
    lines.append("Langkah:")
    lines += [f"{i+1}. {s}" for i, s in enumerate(rec["steps"])]
    return "\n".join(lines)


def build_user_prompt(title: str) -> str:
    """Same prompt as pre_eval.build_prompt. Keep in sync."""
    return (
        f"Tulis resep masakan Indonesia berjudul: \"{title}\".\n"
        "Format jawaban:\n"
        "Bahan:\n- (daftar bahan, satu per baris)\n\n"
        "Langkah:\n1. (langkah pertama)\n2. (langkah kedua)\n...\n"
        "Gunakan Bahasa Indonesia."
    )


def to_chat(rec: dict) -> dict:
    """trl's prompt+completion conversational format. Triggers
    completion_only_loss auto-detect (trl/sft_trainer.py:869), which uses
    a different (more reliable) code path than messages+assistant_only_loss
    in trl 1.3 + transformers 5.x."""
    return {
        "prompt": [{"role": "user", "content": build_user_prompt(rec["title"])}],
        "completion": [{"role": "assistant", "content": render_target(rec)}],
    }


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-e2b-it")
    ap.add_argument("--train", default="data/processed/train.jsonl")
    ap.add_argument("--val", default="data/processed/val.jsonl")
    ap.add_argument("--output", required=True, help="run directory for checkpoints + adapter")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--eval-steps", type=int, default=200)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--quant", default="none", choices=["none", "4bit", "8bit"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"],
                    help="Compute dtype. fp32 is slower but rules out bf16 backward NaN.")
    ap.add_argument("--full-ft", action="store_true",
                    help="Full fine-tune instead of LoRA (slower; needs more HBM).")
    ap.add_argument("--gradient-checkpointing", action="store_true", default=True)
    args = ap.parse_args()

    # Imports here so --help works without torch installed locally.
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] train={args.train}  val={args.val}", file=sys.stderr, flush=True)
    train_rows = [to_chat(r) for r in load_jsonl(Path(args.train))]
    val_rows = [to_chat(r) for r in load_jsonl(Path(args.val))]
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)
    print(f"[load] train={len(train_ds)}  val={len(val_ds)}", file=sys.stderr, flush=True)

    # ---- Model + tokenizer ----
    quant_config = None
    if args.quant == "4bit":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif args.quant == "8bit":
        quant_config = BitsAndBytesConfig(load_in_8bit=True)

    print(f"[model] loading {args.model}  quant={args.quant}  full_ft={args.full_ft}",
          file=sys.stderr, flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Note: we use prompt+completion format, so the stock Gemma 4 chat
    # template works as-is (no {% generation %} markers needed).

    compute_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    print(f"[dtype] training in {args.dtype}", file=sys.stderr, flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=compute_dtype,         # transformers 5.x: was `torch_dtype`
        device_map="auto",
        quantization_config=quant_config,
        attn_implementation="sdpa",
    )

    if args.quant != "none":
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )

    # Gemma 4 multimodal layout (Gemma4ForConditionalGeneration):
    #   model.language_model      — text trunk     (TRAIN)
    #   lm_head                   — text head      (TRAIN)
    #   model.vision_tower        — vision encoder (FREEZE)
    #   model.audio_tower         — audio encoder  (FREEZE)
    #   model.embed_vision/audio  — adapters       (FREEZE)
    FREEZE_PREFIXES = (
        "model.vision_tower.",
        "model.audio_tower.",
        "model.embed_vision.",
        "model.embed_audio.",
    )
    n_train = n_freeze = 0
    for name, p in model.named_parameters():
        if name.startswith(FREEZE_PREFIXES):
            p.requires_grad_(False)
            n_freeze += p.numel()
        else:
            n_train += p.numel()
    if n_freeze > 0:
        print(f"[freeze] non-text frozen: {n_freeze/1e9:.2f}B  "
              f"trainable (text): {n_train/1e9:.2f}B",
              file=sys.stderr, flush=True)

    # ---- LoRA config (skipped if --full-ft) ----
    peft_config = None
    if not args.full_ft:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )

    # ---- Trainer config ----
    sft_config = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=args.gradient_checkpointing,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=(args.dtype == "bf16"),
        fp16=False,
        max_length=args.max_seq_len,   # trl 1.x renamed from max_seq_length
        packing=False,           # recipes are short; packing adds boundary noise
        # Dataset has prompt+completion fields → completion_only_loss
        # auto-enables (trl/sft_trainer.py line 869). Loss is masked to the
        # completion span automatically.
        report_to=["none"],
        seed=args.seed,
        max_grad_norm=1.0,        # safety: clip gradients to prevent NaN spikes
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=peft_config,
        processing_class=tok,
    )

    print(f"[train] starting", file=sys.stderr, flush=True)
    trainer.train()

    # ---- Save final artifact ----
    # Full FT saves the whole model; LoRA saves the adapter only.
    final_dir = out_dir / ("model" if args.full_ft else "adapter")
    if args.full_ft:
        trainer.save_model(str(final_dir))
    else:
        trainer.model.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))

    print(f"[done] saved to {final_dir}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
