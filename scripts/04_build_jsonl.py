#!/usr/bin/env python3
"""
Step 4 — Build JSONL Train / Eval / Holdout Splits

Merges real SimSat samples (data/processed/) with synthetic/augmented
samples (data/augmented/) and applies stratified splitting.

Output:
  data/train.jsonl    — 80% of real + all synthetic
  data/eval.jsonl     — 10% of real only (blind evaluation)
  data/holdout.jsonl  — 10% of real only (blind holdout test)

Usage:
  python scripts/04_build_jsonl.py
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import track

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.config import cfg
from algaeguard.dataset_builder import (
    build_chat_record,
    ndarray_to_base64,
    print_split_stats,
    stratified_split,
    write_jsonl,
)
from algaeguard.spectral import classify_bloom, ndci_to_colormap

console = Console()

# Template annotation for real samples that have no Claude annotation yet
REAL_ANNOTATION_TEMPLATE = (
    "BLOOM ASSESSMENT — {location}\n\n"
    "Severity: {severity}\n"
    "NDCI Mean: {ndci_mean:.3f} | NDCI Max: {ndci_max:.3f}\n"
    "Bloom Coverage: {bloom_pct:.1f}%\n\n"
    "{action}\n"
    "Source: Sentinel-2 / SimSat real observation. Date: {date}.\n"
    "Next orbit rescan scheduled in ~90 minutes."
)

ACTION_BY_SEVERITY = {
    "CLEAR":    "No bloom detected. Water quality normal. No action required.",
    "LOW":      "Low bloom signal. Monitor intake. Prepare water quality team.",
    "MEDIUM":   "Caution: Moderate bloom. Alert water utility. Pre-stage activated carbon dosing.",
    "HIGH":     "ACTION REQUIRED: High bloom. Alert water utility immediately. Activate enhanced treatment protocol.",
    "CRITICAL": "EMERGENCY: Critical bloom. Emergency response required. Notify water authority immediately.",
}


def load_real_samples() -> list[dict]:
    """Load processed real SimSat samples and build record dicts."""
    records = []
    index_path = cfg.DATA_DIR / "processed_index.csv"
    if not index_path.exists():
        console.print(
            f"[yellow]  No processed index at {index_path}. "
            "Real samples will be skipped.[/yellow]"
        )
        return records

    df = pd.read_csv(index_path)
    console.print(f"  Loading {len(df)} real SimSat samples...")

    for _, row in track(df.iterrows(), total=len(df), description="  Real samples"):
        stem = row["stem"]
        cmap_path = cfg.PROCESSED_DIR / f"{stem}_cmap.png"
        ndci_path = cfg.PROCESSED_DIR / f"{stem}_ndci.npy"

        if not cmap_path.exists():
            continue

        try:
            img = cv2.imread(str(cmap_path))
            if img is None:
                continue
            image_b64 = ndarray_to_base64(img)
        except Exception:
            continue

        severity   = row.get("severity", "CLEAR")
        ndci_mean  = float(row.get("ndci_mean", 0))
        ndci_max   = float(row.get("ndci_max", 0))
        bloom_pct  = float(row.get("bloom_pct", 0))
        severe_pct = float(row.get("severe_pct", 0))
        location   = str(row.get("location", "unknown"))
        timestamp  = str(row.get("timestamp", ""))

        annotation = REAL_ANNOTATION_TEMPLATE.format(
            location=location.replace("_", " ").title(),
            severity=severity,
            ndci_mean=ndci_mean,
            ndci_max=ndci_max,
            bloom_pct=bloom_pct,
            action=ACTION_BY_SEVERITY.get(severity, ""),
            date=timestamp[:10],
        )

        records.append(
            build_chat_record(
                image_b64=image_b64,
                location=location,
                timestamp=timestamp,
                ndci_mean=ndci_mean,
                ndci_max=ndci_max,
                bloom_pct=bloom_pct,
                severity=severity,
                annotation=annotation,
                source="simsat_real",
            )
        )

    console.print(f"  ✓ Loaded {len(records)} real samples")
    return records


def load_synthetic_samples() -> list[dict]:
    """Load synthetic/augmented samples from augmented_index.json."""
    records = []
    index_path = cfg.DATA_DIR / "augmented_index.json"
    if not index_path.exists():
        console.print(
            f"[yellow]  No augmented index at {index_path}. "
            "Run Step 3 first.[/yellow]"
        )
        return records

    with open(index_path) as f:
        aug_records = json.load(f)

    console.print(f"  Loading {len(aug_records)} synthetic/augmented samples...")

    for item in track(aug_records, description="  Synthetic samples"):
        img_path = Path(item.get("img_path", ""))
        if not img_path.exists():
            continue
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            image_b64 = ndarray_to_base64(img)
        except Exception:
            continue

        records.append(
            build_chat_record(
                image_b64=image_b64,
                location=item.get("location", "synthetic"),
                timestamp=item.get("timestamp", "2023-07-15T00:00:00"),
                ndci_mean=float(item.get("ndci_mean", 0)),
                ndci_max=float(item.get("ndci_max", 0)),
                bloom_pct=float(item.get("bloom_pct", 0)),
                severity=item["severity"],
                annotation=item["annotation"],
                source=item.get("source", "synthetic_claude"),
            )
        )

    console.print(f"  ✓ Loaded {len(records)} synthetic samples")
    return records


def main():
    cfg.ensure_dirs()

    console.print("\n[bold green]Building JSONL datasets[/bold green]\n")

    # ── Load all samples ───────────────────────────────────────────────
    real_records      = load_real_samples()
    synthetic_records = load_synthetic_samples()

    all_records = real_records + synthetic_records

    if not all_records:
        console.print(
            "[red]❌ No samples to build dataset from![/red]\n"
            "  Run Step 1 (SimSat extraction) and/or Step 3 (augmentation) first.\n"
            "  Quick start: python scripts/00_run_pipeline.py --synthetic-only"
        )
        sys.exit(1)

    console.print(f"\n  Total samples: {len(all_records)}")
    console.print(f"    Real:       {len(real_records)}")
    console.print(f"    Synthetic:  {len(synthetic_records)}")

    # ── Stratified split ───────────────────────────────────────────────
    train, eval_, holdout = stratified_split(
        all_records,
        train_ratio=cfg.TRAIN_SPLIT,
        eval_ratio=cfg.EVAL_SPLIT,
        seed=42,
        real_only_eval=True,
    )

    print_split_stats(train, eval_, holdout)

    # ── Write JSONL ────────────────────────────────────────────────────
    console.print("[bold green]Writing JSONL files:[/bold green]")
    write_jsonl(train,   cfg.TRAIN_JSONL)
    write_jsonl(eval_,   cfg.EVAL_JSONL)
    write_jsonl(holdout, cfg.HOLDOUT_JSONL)

    console.print(f"\n[bold green]✅ Dataset build complete[/bold green]")
    console.print(f"   {cfg.TRAIN_JSONL}")
    console.print(f"   {cfg.EVAL_JSONL}")
    console.print(f"   {cfg.HOLDOUT_JSONL}")


if __name__ == "__main__":
    main()
