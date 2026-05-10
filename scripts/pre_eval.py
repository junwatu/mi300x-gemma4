"""
Pre-eval baseline: run a base Gemma model on the held-out test set
to decide whether fine-tuning is worth it.

Task: Title -> Recipe (Bahan + Langkah), in Bahasa Indonesia.

Metrics:
  - chrF        : char-n-gram F-score (good for non-English; needs `sacrebleu`)
  - ROUGE-L     : lexical overlap (needs `rouge-score`)
  - id_fidelity : % of generated tokens that look Indonesian (heuristic)
  - structure   : has "Bahan" + "Langkah" + multiple list items
  - len_ratio   : generated length / reference length (sanity check)

Backends:
  --backend hf       HuggingFace transformers (MI300X / CUDA / MPS / CPU)
  --backend ollama   Local Ollama HTTP API
  --backend openai   Any OpenAI-compatible endpoint (LM Studio, vLLM, llama.cpp server, ...)

Install:
  # shared metrics
  pip install sacrebleu rouge-score
  # hf backend
  pip install "transformers>=4.45"            # + torch (ROCm/CUDA/MPS build)
  # ollama backend
  pip install requests
  # and: ollama pull gemma3:4b   (or whatever tag you have)

Usage:
    # Local M-series via Ollama
    python scripts/pre_eval.py --backend ollama \
        --model gemma3:4b --n 50

    # Remote MI300X via HuggingFace
    python scripts/pre_eval.py --backend hf \
        --model google/gemma-3-4b-it --n 200 --dtype bf16

Then read `data/eval/baseline/report.json` and `samples.md`.
A `decision.txt` is written with a recommendation.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

# ---------- Indonesian heuristics ----------

ID_FUNC_WORDS = {
    "dan", "atau", "yang", "dengan", "untuk", "ke", "di", "dari", "pada",
    "sampai", "lalu", "kemudian", "masukkan", "aduk", "tambahkan", "sajikan",
    "bumbu", "bahan", "langkah", "lembar", "buah", "siung", "sendok", "sdm",
    "sdt", "secukupnya", "iris", "haluskan", "tumis", "goreng", "rebus",
    "cuci", "potong", "panaskan", "campur", "tuang", "biarkan", "angkat",
    "tiriskan", "matang", "garam", "gula", "merica", "minyak", "air",
    "bawang", "putih", "merah", "cabai", "cabe", "tomat", "jeruk", "nipis",
}

WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+")


def id_fidelity(text: str) -> float:
    words = [w.lower() for w in WORD_RE.findall(text)]
    if not words:
        return 0.0
    hits = sum(1 for w in words if w in ID_FUNC_WORDS)
    return hits / max(1, len(words))


def has_structure(text: str) -> dict:
    t = text.lower()
    has_bahan = "bahan" in t
    has_langkah = ("langkah" in t) or ("cara" in t) or ("step" in t)
    bullets = len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", text))
    return {
        "has_bahan": has_bahan,
        "has_langkah": has_langkah,
        "bullets": bullets,
        "ok": has_bahan and has_langkah and bullets >= 4,
    }


# ---------- Metrics ----------

def try_chrf(pred: str, ref: str) -> float | None:
    try:
        from sacrebleu.metrics import CHRF  # type: ignore
    except Exception:
        return None
    return CHRF(word_order=2).sentence_score(pred, [ref]).score


def try_rouge_l(pred: str, ref: str) -> float | None:
    try:
        from rouge_score import rouge_scorer  # type: ignore
    except Exception:
        return None
    s = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    return s.score(ref, pred)["rougeL"].fmeasure * 100


# ---------- Data ----------

def load_test(path: Path, n: int, seed: int = 0) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if n and n < len(rows):
        import random
        random.Random(seed).shuffle(rows)
        rows = rows[:n]
    return rows


def render_reference(rec: dict) -> str:
    lines = ["Bahan:"]
    lines += [f"- {x}" for x in rec["ingredients"]]
    lines.append("")
    lines.append("Langkah:")
    lines += [f"{i+1}. {s}" for i, s in enumerate(rec["steps"])]
    return "\n".join(lines)


def build_prompt(title: str, category: str | None = None) -> list[dict]:
    """Build the chat prompt. `category` is accepted for backward-compat but
    omitted from the prompt — current dataset has no category field."""
    user = (
        f"Tulis resep masakan Indonesia berjudul: \"{title}\".\n"
        "Format jawaban:\n"
        "Bahan:\n- (daftar bahan, satu per baris)\n\n"
        "Langkah:\n1. (langkah pertama)\n2. (langkah kedua)\n...\n"
        "Gunakan Bahasa Indonesia."
    )
    return [{"role": "user", "content": user}]


# ---------- Inference ----------

class OllamaBackend:
    def __init__(self, model: str, host: str = "http://localhost:11434"):
        import requests  # noqa: F401  (fail fast if missing)
        self.model = model
        self.host = host.rstrip("/")

    def generate(self, messages: list[dict], max_new_tokens: int) -> str:
        import requests
        r = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "num_predict": max_new_tokens,
                    "temperature": 0.0,
                    "repeat_penalty": 1.05,
                },
            },
            timeout=600,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


class OpenAIBackend:
    """OpenAI-compatible chat completions. Works with LM Studio (default
    http://localhost:1234/v1), vLLM, llama.cpp server, etc."""

    def __init__(self, model: str, base_url: str, api_key: str = "lm-studio"):
        import requests  # noqa: F401
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def generate(self, messages: list[dict], max_new_tokens: int) -> str:
        import requests
        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": max_new_tokens,
                "stream": False,
            },
            timeout=600,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


class HFBackend:
    def __init__(self, model_name: str, dtype: str):
        self.tok, self.model = load_hf_model(model_name, dtype)

    def generate(self, messages: list[dict], max_new_tokens: int) -> str:
        return hf_generate(self.tok, self.model, messages, max_new_tokens)


def load_hf_model(model_name: str, dtype: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[dtype]

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch_dtype,           # transformers 5.x: was `torch_dtype`
        device_map="auto",
    )
    model.eval()
    return tok, model


def hf_generate(tok, model, messages, max_new_tokens: int) -> str:
    import torch
    # transformers 5.x: apply_chat_template returns a BatchEncoding (dict)
    # when return_tensors is set — must unpack with **inputs to model.generate.
    inputs = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    in_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            repetition_penalty=1.05,    # mild — no_repeat_ngram_size does the heavy lifting
            no_repeat_ngram_size=6,     # forbid any 6-token sequence from repeating verbatim
            pad_token_id=tok.eos_token_id,
        )
    gen = out[0][in_len:]
    return tok.decode(gen, skip_special_tokens=True).strip()


# ---------- Decision ----------

def decide(report: dict) -> str:
    chrf = report["metrics"].get("chrf_mean")
    rouge = report["metrics"].get("rouge_l_mean")
    idf = report["metrics"]["id_fidelity_mean"]
    struct = report["metrics"]["structure_ok_rate"]
    bullets = report["metrics"]["bullets_mean"]

    reasons = []
    score = 0  # higher = base is already good

    if chrf is not None:
        if chrf >= 35:
            score += 2; reasons.append(f"chrF {chrf:.1f} is decent")
        elif chrf >= 25:
            score += 1; reasons.append(f"chrF {chrf:.1f} is mediocre")
        else:
            reasons.append(f"chrF {chrf:.1f} is poor")

    if rouge is not None:
        if rouge >= 25:
            score += 1; reasons.append(f"ROUGE-L {rouge:.1f} is decent")
        else:
            reasons.append(f"ROUGE-L {rouge:.1f} is low")

    if idf >= 0.10:
        score += 2; reasons.append(f"Indonesian fidelity {idf:.2f} is healthy")
    elif idf >= 0.05:
        score += 1; reasons.append(f"Indonesian fidelity {idf:.2f} is borderline")
    else:
        reasons.append(f"Indonesian fidelity {idf:.2f} is low — model leaks English")

    if struct >= 0.85:
        score += 2; reasons.append(f"Structure compliance {struct:.0%} is high")
    elif struct >= 0.6:
        score += 1; reasons.append(f"Structure compliance {struct:.0%} is medium")
    else:
        reasons.append(f"Structure compliance {struct:.0%} is low")

    if bullets < 4:
        reasons.append(f"Outputs too short (avg {bullets:.1f} bullets)")

    # Verdict
    if score >= 6:
        verdict = "FT marginal — base model already does this well; FT will give small gains."
    elif score >= 3:
        verdict = "FT WORTH IT — base model is partly there; FT should noticeably improve quality + style."
    else:
        verdict = "FT STRONGLY RECOMMENDED — base model performs poorly on this task."

    return verdict + "\n\nReasons:\n- " + "\n- ".join(reasons)


# ---------- Main ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="hf", choices=["hf", "ollama", "openai"])
    ap.add_argument("--model", required=True,
                    help="hf: HF id; ollama: tag; openai: model id served by endpoint")
    ap.add_argument("--ollama-host", default="http://localhost:11434")
    ap.add_argument("--openai-base", default="http://localhost:1234/v1",
                    help="OpenAI-compatible base URL (LM Studio default shown)")
    ap.add_argument("--openai-key", default="lm-studio")
    ap.add_argument("--test", default="data/processed/test.jsonl")
    ap.add_argument("--out", default="data/eval/baseline")
    ap.add_argument("--n", type=int, default=200, help="number of test samples to evaluate")
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Unbuffered stderr so progress shows up live.
    try:
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    test = load_test(Path(args.test), args.n, args.seed)
    print(f"Loaded {len(test)} test samples", file=sys.stderr, flush=True)

    if args.backend == "ollama":
        backend = OllamaBackend(args.model, host=args.ollama_host)
    elif args.backend == "openai":
        backend = OpenAIBackend(args.model, base_url=args.openai_base, api_key=args.openai_key)
    else:
        backend = HFBackend(args.model, args.dtype)

    chrf_scores: list[float] = []
    rouge_scores: list[float] = []
    idf_scores: list[float] = []
    struct_ok: list[int] = []
    bullets_counts: list[int] = []
    len_ratios: list[float] = []
    samples: list[dict] = []

    t0 = time.time()
    for i, rec in enumerate(test):
        t_start = time.time()
        print(
            f"[{i+1}/{len(test)}] {rec['title'][:70]}",
            file=sys.stderr, flush=True,
        )
        messages = build_prompt(rec["title"])
        try:
            pred = backend.generate(messages, args.max_new_tokens)
        except Exception as e:
            print(f"  -> error: {e}", file=sys.stderr, flush=True)
            pred = ""

        ref = render_reference(rec)
        chrf = try_chrf(pred, ref)
        rouge = try_rouge_l(pred, ref)
        idf = id_fidelity(pred)
        st = has_structure(pred)
        lr = (len(pred) / max(1, len(ref)))

        if chrf is not None:
            chrf_scores.append(chrf)
        if rouge is not None:
            rouge_scores.append(rouge)
        idf_scores.append(idf)
        struct_ok.append(1 if st["ok"] else 0)
        bullets_counts.append(st["bullets"])
        len_ratios.append(lr)

        samples.append({
            "id": i,
            "title": rec["title"],
            "reference": ref,
            "prediction": pred,
            "chrf": chrf,
            "rouge_l": rouge,
            "id_fidelity": idf,
            "structure": st,
        })

        dt = time.time() - t_start
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(test) - i - 1)
        print(
            f"  -> {len(pred):4d} chars in {dt:5.1f}s "
            f"| chrf={chrf if chrf is None else f'{chrf:.1f}'} "
            f"idf={idf:.2f} ok={st['ok']} "
            f"| eta {eta/60:.1f}m",
            file=sys.stderr, flush=True,
        )

    def mean(xs):
        return statistics.fmean(xs) if xs else None

    report = {
        "model": args.model,
        "n": len(test),
        "metrics": {
            "chrf_mean": mean(chrf_scores),
            "rouge_l_mean": mean(rouge_scores),
            "id_fidelity_mean": mean(idf_scores),
            "structure_ok_rate": mean(struct_ok),
            "bullets_mean": mean(bullets_counts),
            "len_ratio_mean": mean(len_ratios),
        },
        "histograms": {
            "chrf": chrf_scores,
            "rouge_l": rouge_scores,
            "id_fidelity": idf_scores,
        },
    }

    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Markdown samples (first 10, for quick eyeballing)
    md = ["# Baseline samples (first 10)\n", f"Model: `{args.model}`\n"]
    for s in samples[:10]:
        md.append(f"## [{s['id']}] {s['title']}\n")
        md.append("**Reference:**\n```\n" + s["reference"] + "\n```\n")
        md.append("**Prediction:**\n```\n" + (s["prediction"] or "<empty>") + "\n```\n")
        md.append(
            f"chrF={s['chrf']}, ROUGE-L={s['rouge_l']}, "
            f"id_fidelity={s['id_fidelity']:.2f}, structure_ok={s['structure']['ok']}\n"
        )
    (out_dir / "samples.md").write_text("\n".join(md), encoding="utf-8")

    # Full judge batch — for Claude (in-chat) to score against the rubric.
    # Rubric (1-5 each): language_fidelity, format_compliance,
    # ingredient_plausibility, step_coherence, dish_authenticity, plus notes.
    judge_path = out_dir / "judge_batch.jsonl"
    with judge_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps({
                "id": s["id"],
                "model": args.model,
                "title": s["title"],
                "reference": s["reference"],
                "prediction": s["prediction"],
            }, ensure_ascii=False) + "\n")

    decision = decide(report)
    (out_dir / "decision.txt").write_text(decision + "\n", encoding="utf-8")

    print("\n=== Metrics ===")
    print(json.dumps(report["metrics"], indent=2))
    print("\n=== Decision ===")
    print(decision)


if __name__ == "__main__":
    main()
