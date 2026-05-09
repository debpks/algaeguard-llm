"""
Dataset Builder — assembles final JSONL files for Leap VLM fine-tuning.

Format: one JSON object per line (JSONL).
Each record contains a 3-turn chat:
  system  : AlgaeGuard system prompt
  user    : NDCI colormap image (base64 PNG) + context text
  assistant: expert HAB assessment (ground truth)
"""

from __future__ import annotations

import base64
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Literal

import cv2

from algaeguard.config import cfg

Split = Literal["train", "eval", "holdout"]


def image_to_base64(path: Path) -> str:
    """Read an image file and return a base64-encoded string."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def ndarray_to_base64(img_bgr) -> str:
    """Encode a BGR numpy array as base64 PNG string."""
    import numpy as np
    if img_bgr is None:
        raise ValueError("Image array is None")
    _, buf = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def build_chat_record(
    image_b64: str,
    location: str,
    timestamp: str,
    ndci_mean: float,
    ndci_max: float,
    bloom_pct: float,
    severity: str,
    annotation: str,
    source: str = "simsat_real",
) -> dict:
    """
    Build a single JSONL record in LFM2.5-VL-450M chat format.

    Compatible with Leap finetune VLM dataset spec:
      https://github.com/Liquid4All/leap-finetune
    """
    location_display = location.replace("_", " ").title()
    date_display = timestamp[:10] if len(timestamp) >= 10 else timestamp

    user_text = (
        f"Location: {location_display}\n"
        f"Date: {date_display}\n"
        f"NDCI Mean: {ndci_mean:.3f} | NDCI Max: {ndci_max:.3f}\n"
        f"Bloom Coverage: {bloom_pct:.1f}%\n\n"
        "Analyze this Sentinel-2 NDCI colormap and issue an AlgaeGuard "
        "bloom assessment report for the water utility operator."
    )

    return {
        "messages": [
            {
                "role": "system",
                "content": cfg.SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}"
                        },
                    },
                    {
                        "type": "text",
                        "text": user_text,
                    },
                ],
            },
            {
                "role": "assistant",
                "content": annotation,
            },
        ],
        "metadata": {
            "location":  location,
            "timestamp": timestamp,
            "severity":  severity,
            "ndci_mean": round(ndci_mean, 4),
            "ndci_max":  round(ndci_max, 4),
            "bloom_pct": round(bloom_pct, 2),
            "source":    source,   # "simsat_real" | "synthetic_claude" | "augmented"
        },
    }


def stratified_split(
    records: list[dict],
    train_ratio: float = 0.8,
    eval_ratio: float = 0.1,
    seed: int = 42,
    real_only_eval: bool = True,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Stratified split by severity class.

    If real_only_eval=True, eval and holdout sets only contain
    records with source='simsat_real'.
    """
    random.seed(seed)

    if real_only_eval:
        real = [r for r in records if r["metadata"]["source"] == "simsat_real"]
        synthetic = [r for r in records if r["metadata"]["source"] != "simsat_real"]
    else:
        real = records
        synthetic = []

    # Stratify real records by severity
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in real:
        by_class[r["metadata"]["severity"]].append(r)

    train_real, eval_recs, holdout = [], [], []
    for cls, items in by_class.items():
        random.shuffle(items)
        n = len(items)
        n_eval    = max(1, int(n * eval_ratio))
        n_holdout = max(1, int(n * (1 - train_ratio - eval_ratio)))
        n_train   = n - n_eval - n_holdout
        train_real.extend(items[:n_train])
        eval_recs.extend(items[n_train:n_train + n_eval])
        holdout.extend(items[n_train + n_eval:])

    # All synthetic goes into train only
    train = train_real + synthetic
    random.shuffle(train)

    return train, eval_recs, holdout


def write_jsonl(records: list[dict], path: Path) -> None:
    """Write records to a JSONL file (one JSON per line)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(records):4d} records → {path}")


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts."""
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def print_split_stats(
    train: list[dict],
    eval_: list[dict],
    holdout: list[dict],
) -> None:
    """Print class distribution for each split."""
    from collections import Counter

    def dist(recs: list[dict]) -> dict:
        return dict(Counter(r["metadata"]["severity"] for r in recs))

    print("\n📊 Dataset split statistics:")
    print(f"  Train   ({len(train):4d}): {dist(train)}")
    print(f"  Eval    ({len(eval_):4d}): {dist(eval_)}")
    print(f"  Holdout ({len(holdout):4d}): {dist(holdout)}")
    total = len(train) + len(eval_) + len(holdout)
    print(f"  Total   ({total:4d})\n")
