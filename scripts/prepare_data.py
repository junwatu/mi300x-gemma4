"""
Convert the HF parquet dataset (`dataset/data/{train,eval}.parquet`) into the
JSONL format the rest of the pipeline expects, splitting `eval` 50/50 into
`val` (used by trainer for eval_steps) and `test` (held out for pre/post-FT
judging).

Usage:
    python scripts/prepare_data.py
        --input-dir dataset/data
        --output-dir data/processed
        --val-frac 0.5
        --seed 42

Output files:
    data/processed/train.jsonl
    data/processed/val.jsonl
    data/processed/test.jsonl
    data/processed/stats.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def to_record(row) -> dict:
    return {
        "title": str(row["title"]),
        "ingredients": [str(x) for x in row["ingredients"]],
        "steps": [str(x) for x in row["steps"]],
    }


def write_jsonl(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summary(xs):
    if not xs:
        return {}
    xs = sorted(xs)
    n = len(xs)
    return {
        "min": xs[0],
        "p50": xs[n // 2],
        "p95": xs[min(n - 1, int(n * 0.95))],
        "p99": xs[min(n - 1, int(n * 0.99))],
        "max": xs[-1],
        "mean": round(sum(xs) / n, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="dataset/data")
    ap.add_argument("--output-dir", default="data/processed")
    ap.add_argument("--val-frac", type=float, default=0.5,
                    help="Fraction of the eval split that becomes val (rest = test).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    try:
        import pandas as pd
    except ImportError:
        print("pip install pandas pyarrow", file=sys.stderr)
        sys.exit(1)

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)

    train_df = pd.read_parquet(in_dir / "train.parquet")
    eval_df = pd.read_parquet(in_dir / "eval.parquet")

    train_recs = [to_record(r) for _, r in train_df.iterrows()]
    eval_recs = [to_record(r) for _, r in eval_df.iterrows()]

    rng = random.Random(args.seed)
    rng.shuffle(train_recs)
    rng.shuffle(eval_recs)

    n_val = int(round(len(eval_recs) * args.val_frac))
    val_recs = eval_recs[:n_val]
    test_recs = eval_recs[n_val:]

    write_jsonl(out_dir / "train.jsonl", train_recs)
    write_jsonl(out_dir / "val.jsonl", val_recs)
    write_jsonl(out_dir / "test.jsonl", test_recs)

    char_counts = [
        len(r["title"]) + sum(len(x) for x in r["ingredients"]) + sum(len(x) for x in r["steps"])
        for r in train_recs
    ]
    stats = {
        "source": "dataset/data/{train,eval}.parquet",
        "splits": {
            "train": len(train_recs),
            "val":   len(val_recs),
            "test":  len(test_recs),
        },
        "title_len_chars":      summary([len(r["title"]) for r in train_recs]),
        "ingredients_per_recipe": summary([len(r["ingredients"]) for r in train_recs]),
        "steps_per_recipe":       summary([len(r["steps"]) for r in train_recs]),
        "char_count_total":       summary(char_counts),
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
