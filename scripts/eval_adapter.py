"""
Run pre_eval against a trained LoRA adapter.

Loads base + adapter, exposes them via the same generation path as
pre_eval.py's HFBackend, and writes a judge_batch.jsonl ready for Claude
to score against the same rubric used on the baseline run.

Usage:
    python scripts/eval_adapter.py \
        --base  google/gemma-4-e2b-it \
        --adapter runs/e2b-lora-r1/adapter \
        --test  data/processed/test.jsonl \
        --out   data/eval/lora-r1 \
        --n 50 --max-new-tokens 1280
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Reuse pre_eval's helpers — keep prompts, metrics, and judge batch identical.
sys.path.insert(0, str(Path(__file__).parent))
import pre_eval as pe  # noqa: E402


def load_trained(base_id: str | None, model_dir: str, dtype: str):
    """Load a trained model. Auto-detects LoRA adapter vs full FT.

    LoRA: pass base_id and adapter dir.
    Full FT: pass --base "" and full-FT model dir; base_id is ignored if dir
             contains a complete model (config.json + weights).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    md = Path(model_dir)
    is_full_ft = (md / "config.json").exists() and any(
        (md / f).exists() for f in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")
    )

    tok = AutoTokenizer.from_pretrained(model_dir)
    if is_full_ft:
        print(f"[load] full-FT model detected at {model_dir}", file=sys.stderr, flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch_dtype, device_map="auto"
        )
    else:
        from peft import PeftModel
        if not base_id:
            raise SystemExit("--base is required when loading a LoRA adapter")
        print(f"[load] LoRA adapter detected; loading base {base_id}", file=sys.stderr, flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            base_id, dtype=torch_dtype, device_map="auto"
        )
        model = PeftModel.from_pretrained(base, model_dir)
    model.eval()
    return tok, model


class AdapterBackend:
    def __init__(self, base_id: str, model_dir: str, dtype: str):
        self.tok, self.model = load_trained(base_id, model_dir, dtype)

    def generate(self, messages, max_new_tokens: int) -> str:
        return pe.hf_generate(self.tok, self.model, messages, max_new_tokens)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="", help="HF id of the base model (LoRA only; ignored for full FT)")
    ap.add_argument("--adapter", required=True, help="path to adapter dir (LoRA) or model dir (full FT)")
    ap.add_argument("--test", default="data/processed/test.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Hand off to pre_eval.main with our adapter-backed Backend.
    # Easier: replicate the eval loop minimally here, calling into pre_eval helpers.
    import json
    import statistics
    import time

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    test = pe.load_test(Path(args.test), args.n, args.seed)
    print(f"Loaded {len(test)} test samples", file=sys.stderr, flush=True)

    backend = AdapterBackend(args.base, args.adapter, args.dtype)

    chrf_scores, rouge_scores, idf_scores = [], [], []
    struct_ok, bullets_counts, len_ratios = [], [], []
    samples = []

    t0 = time.time()
    for i, rec in enumerate(test):
        t_start = time.time()
        print(f"[{i+1}/{len(test)}] {rec['title'][:70]}",
              file=sys.stderr, flush=True)
        messages = pe.build_prompt(rec["title"])
        try:
            pred = backend.generate(messages, args.max_new_tokens)
        except Exception as e:
            print(f"  -> error: {e}", file=sys.stderr, flush=True)
            pred = ""
        ref = pe.render_reference(rec)
        chrf = pe.try_chrf(pred, ref)
        rouge = pe.try_rouge_l(pred, ref)
        idf = pe.id_fidelity(pred)
        st = pe.has_structure(pred)
        lr = len(pred) / max(1, len(ref))

        if chrf is not None: chrf_scores.append(chrf)
        if rouge is not None: rouge_scores.append(rouge)
        idf_scores.append(idf)
        struct_ok.append(1 if st["ok"] else 0)
        bullets_counts.append(st["bullets"])
        len_ratios.append(lr)
        samples.append({
            "id": i, "title": rec["title"],
            "reference": ref, "prediction": pred,
            "chrf": chrf, "rouge_l": rouge,
            "id_fidelity": idf, "structure": st,
        })

        dt = time.time() - t_start
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(test) - i - 1)
        print(f"  -> {len(pred):4d} chars in {dt:5.1f}s | "
              f"chrf={chrf if chrf is None else f'{chrf:.1f}'} "
              f"idf={idf:.2f} ok={st['ok']} | eta {eta/60:.1f}m",
              file=sys.stderr, flush=True)

    def mean(xs): return statistics.fmean(xs) if xs else None
    report = {
        "model": f"{args.base} + adapter:{args.adapter}",
        "n": len(test),
        "metrics": {
            "chrf_mean": mean(chrf_scores),
            "rouge_l_mean": mean(rouge_scores),
            "id_fidelity_mean": mean(idf_scores),
            "structure_ok_rate": mean(struct_ok),
            "bullets_mean": mean(bullets_counts),
            "len_ratio_mean": mean(len_ratios),
        },
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "judge_batch.jsonl").open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps({
                "id": s["id"], "model": report["model"],
                "title": s["title"],
                "reference": s["reference"], "prediction": s["prediction"],
            }, ensure_ascii=False) + "\n")

    print("\n=== Metrics ===")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
