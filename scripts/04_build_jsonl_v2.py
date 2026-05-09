#!/usr/bin/env python3
"""
Step 4 v2 — Build JSONL Train / Eval / Holdout Splits (v2)

Changes vs v1:
  1. Relabeling rule: bloom_pct < 1.0% → CLEAR on all sources (eliminates
     single-pixel NDCI/FAI spike mislabels that caused false CRITICAL in holdout)
  2. Enriched user prompt: explicit bloom_pct classification thresholds injected
     into every sample so the model has numeric anchors during fine-tuning
  3. MEDIUM oversampling: if MEDIUM sample count < MEDIUM_MIN_TARGET (40),
     synthetic MEDIUM samples are duplicated to reach the target
  4. Reads from augmented_index_v2.json (output of 03_augment_claude_v2.py)

Output:
  data/train_v2.jsonl    — training split
  data/eval_v2.jsonl     — eval split (real samples only)
  data/holdout_v2.jsonl  — holdout split (real samples only)

Usage:
  python scripts/04_build_jsonl_v2.py
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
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
from algaeguard.spectral import classify_bloom as _classify_bloom_v1

console = Console()

# Minimum MEDIUM samples in training — duplicated from synthetic if needed
MEDIUM_MIN_TARGET = 40

# Bloom coverage thresholds (v2 — explicit in every prompt)
BLOOM_CLEAR_MAX   = 1.0    # bloom_pct < 1% → CLEAR, always
BLOOM_LOW_MAX     = 8.0    # bloom_pct 1–8% → LOW
BLOOM_MEDIUM_MAX  = 25.0   # bloom_pct 8–25% → MEDIUM
BLOOM_HIGH_MAX    = 100.0  # bloom_pct >25% → HIGH
SEVERE_PCT_CRIT   = 15.0   # severe_pct >15% → CRITICAL

ACTION_BY_SEVERITY = {
    "CLEAR":    "No bloom detected. Water quality normal. No action required.",
    "LOW":      "Low bloom. Monitor water quality. Prepare treatment protocol.",
    "MEDIUM":   "Caution: Moderate bloom. Alert water utility. Pre-stage activated carbon dosing.",
    "HIGH":     "ACTION REQUIRED: High bloom. Alert water utility immediately. Activate enhanced treatment protocol.",
    "CRITICAL": "EMERGENCY: Critical bloom. Emergency response required. Notify water authority immediately.",
}

REAL_ANNOTATION_TEMPLATE = (
    "BLOOM ASSESSMENT — {location}\n\n"
    "Severity: {severity}\n"
    "NDCI Mean: {ndci_mean:.3f} | NDCI Max: {ndci_max:.3f}\n"
    "Bloom Coverage: {bloom_pct:.2f}%\n\n"
    "{action}\n"
    "Source: Sentinel-2 / SimSat real observation. Date: {date}.\n"
    "Next orbit rescan scheduled in ~90 minutes."
)


def relabel_severity(bloom_pct: float, severe_pct: float, fai_pct: float) -> str | None:
    """
    v2 relabeling rule: bloom_pct < 1% → CLEAR regardless of ndci_max/fai spikes.
    Returns the overridden severity, or None if no override needed.
    """
    if bloom_pct < BLOOM_CLEAR_MAX:
        return "CLEAR"
    return None


def build_user_text_v2(
    location: str,
    timestamp: str,
    ndci_mean: float,
    ndci_max: float,
    bloom_pct: float,
) -> str:
    """
    v2 user prompt: adds explicit bloom_pct threshold scale so the model
    has numeric anchors at inference time — addresses the CLEAR/LOW/MEDIUM
    confusion caused by overlapping NDCI mean ranges.
    """
    location_display = location.replace("_", " ").title()
    date_display = timestamp[:10] if len(timestamp) >= 10 else timestamp
    return (
        f"Location: {location_display}\n"
        f"Date: {date_display}\n"
        f"NDCI Mean: {ndci_mean:.3f} | NDCI Max: {ndci_max:.3f}\n"
        f"Bloom Coverage: {bloom_pct:.2f}%\n\n"
        f"Classification thresholds (bloom coverage):\n"
        f"  CLEAR <{BLOOM_CLEAR_MAX:.0f}% | "
        f"LOW {BLOOM_CLEAR_MAX:.0f}–{BLOOM_LOW_MAX:.0f}% | "
        f"MEDIUM {BLOOM_LOW_MAX:.0f}–{BLOOM_MEDIUM_MAX:.0f}% | "
        f"HIGH >{BLOOM_MEDIUM_MAX:.0f}% | "
        f"CRITICAL if severe coverage >{SEVERE_PCT_CRIT:.0f}%\n"
        f"Note: Bloom Coverage <{BLOOM_CLEAR_MAX:.0f}% = CLEAR regardless of NDCI max spikes.\n\n"
        "Analyze this Sentinel-2 NDCI colormap and issue an AlgaeGuard "
        "bloom assessment report for the water utility operator."
    )


def build_record_v2(
    image_b64: str,
    location: str,
    timestamp: str,
    ndci_mean: float,
    ndci_max: float,
    bloom_pct: float,
    severe_pct: float,
    fai_pct: float,
    severity: str,
    annotation: str,
    source: str,
) -> dict:
    """Build a JSONL record with the v2 enriched user prompt."""
    # Apply relabeling before writing
    override = relabel_severity(bloom_pct, severe_pct, fai_pct)
    final_severity = override if override else severity

    # If relabeled, update annotation accordingly
    if override and override != severity:
        annotation = (
            "BLOOM ASSESSMENT\n\n"
            f"Severity: {override}\n"
            f"NDCI Mean: {ndci_mean:.3f} | NDCI Max: {ndci_max:.3f}\n"
            f"Bloom Coverage: {bloom_pct:.2f}% (below {BLOOM_CLEAR_MAX:.0f}% threshold → CLEAR)\n\n"
            f"Bloom Coverage is below the {BLOOM_CLEAR_MAX:.0f}% classification threshold. "
            "NDCI max spikes without spatial bloom coverage do not constitute a bloom event.\n"
            f"{ACTION_BY_SEVERITY['CLEAR']}\n"
            f"Source: {source}.\n"
            "Next orbit rescan scheduled in ~90 minutes."
        )

    user_text = build_user_text_v2(location, timestamp, ndci_mean, ndci_max, bloom_pct)

    return {
        "messages": [
            {"role": "system", "content": cfg.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    {"type": "text", "text": user_text},
                ],
            },
            {"role": "assistant", "content": annotation},
        ],
        "metadata": {
            "location":    location,
            "timestamp":   timestamp,
            "severity":    final_severity,
            "original_severity": severity,
            "ndci_mean":   round(ndci_mean, 4),
            "ndci_max":    round(ndci_max, 4),
            "bloom_pct":   round(bloom_pct, 4),
            "severe_pct":  round(severe_pct, 4),
            "source":      source,
        },
    }


def load_real_samples_v2() -> list[dict]:
    """Load real SimSat samples with v2 relabeling and prompt."""
    records = []
    index_path = cfg.DATA_DIR / "processed_index.csv"
    if not index_path.exists():
        console.print(f"[yellow]  No processed index at {index_path}. Skipping real samples.[/yellow]")
        return records

    df = pd.read_csv(index_path)
    console.print(f"  Loading {len(df)} real SimSat samples...")
    relabeled = 0

    for _, row in track(df.iterrows(), total=len(df), description="  Real samples"):
        stem = row["stem"]
        cmap_path = cfg.PROCESSED_DIR / f"{stem}_cmap.png"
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
        bloom_pct  = float(row.get("bloom_pct", 0))
        severe_pct = float(row.get("severe_pct", 0))
        fai_pct    = float(row.get("fai_pct", 0))
        ndci_mean  = float(row.get("ndci_mean", 0))
        ndci_max   = float(row.get("ndci_max", 0))
        location   = str(row.get("location", "unknown"))
        timestamp  = str(row.get("timestamp", ""))

        # Check for relabeling
        override = relabel_severity(bloom_pct, severe_pct, fai_pct)
        if override and override != severity:
            relabeled += 1

        final_severity = override if override else severity
        annotation = REAL_ANNOTATION_TEMPLATE.format(
            location=location.replace("_", " ").title(),
            severity=final_severity,
            ndci_mean=ndci_mean,
            ndci_max=ndci_max,
            bloom_pct=bloom_pct,
            action=ACTION_BY_SEVERITY.get(final_severity, ""),
            date=timestamp[:10],
        )

        records.append(build_record_v2(
            image_b64=image_b64,
            location=location,
            timestamp=timestamp,
            ndci_mean=ndci_mean,
            ndci_max=ndci_max,
            bloom_pct=bloom_pct,
            severe_pct=severe_pct,
            fai_pct=fai_pct,
            severity=severity,
            annotation=annotation,
            source="simsat_real",
        ))

    console.print(f"  ✓ {len(records)} real samples ({relabeled} relabeled by bloom_pct rule)")
    return records


def load_synthetic_samples_v2() -> list[dict]:
    """Load v2 synthetic samples from augmented_index_v2.json."""
    records = []
    # Prefer v2 index; fall back to v1 if v2 hasn't been generated yet
    index_path = cfg.DATA_DIR / "augmented_index_v2.json"
    if not index_path.exists():
        index_path = cfg.DATA_DIR / "augmented_index.json"
        if not index_path.exists():
            console.print("[yellow]  No augmented index found. Run Step 3 first.[/yellow]")
            return records
        console.print("[yellow]  augmented_index_v2.json not found — falling back to v1 index.[/yellow]")

    with open(index_path) as f:
        aug_records = json.load(f)
    console.print(f"  Loading {len(aug_records)} synthetic samples from {index_path.name}...")

    relabeled = 0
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

        bloom_pct  = float(item.get("bloom_pct", 0))
        severe_pct = float(item.get("severe_pct", 0))
        fai_pct    = float(item.get("fai_pct", 0))
        severity   = item["severity"]

        override = relabel_severity(bloom_pct, severe_pct, fai_pct)
        if override and override != severity:
            relabeled += 1

        records.append(build_record_v2(
            image_b64=image_b64,
            location=item.get("location", "synthetic"),
            timestamp=item.get("timestamp", "2024-07-15T00:00:00"),
            ndci_mean=float(item.get("ndci_mean", 0)),
            ndci_max=float(item.get("ndci_max", 0)),
            bloom_pct=bloom_pct,
            severe_pct=severe_pct,
            fai_pct=fai_pct,
            severity=severity,
            annotation=item["annotation"],
            source=item.get("source", "synthetic_v2"),
        ))

    console.print(f"  ✓ {len(records)} synthetic samples ({relabeled} relabeled by bloom_pct rule)")
    return records


def oversample_medium(
    train: list[dict],
    target: int = MEDIUM_MIN_TARGET,
    seed: int = 42,
) -> list[dict]:
    """
    Duplicate MEDIUM training samples until we reach `target` count.
    Only duplicates synthetic MEDIUM (not real) to avoid eval leakage.
    """
    random.seed(seed)
    medium = [r for r in train if r["metadata"]["severity"] == "MEDIUM"]
    synthetic_medium = [r for r in medium if r["metadata"]["source"] != "simsat_real"]
    current = len(medium)

    if current >= target:
        return train

    needed = target - current
    if not synthetic_medium:
        console.print(f"  [yellow]No synthetic MEDIUM to oversample (current={current})[/yellow]")
        return train

    extras = random.choices(synthetic_medium, k=needed)
    console.print(
        f"  [cyan]MEDIUM oversampling[/cyan]: {current} → {current + needed} "
        f"(duplicated {needed} synthetic samples)"
    )
    return train + extras


def _adjust_threshold_pct(
    ndci_map: np.ndarray,
    lo_pct: float,
    hi_pct: float,
    rng: np.random.Generator,
    threshold: float = 0.10,
) -> np.ndarray:
    """Shift NDCI map so exactly target_pct% of pixels exceed threshold."""
    target_pct = float(rng.uniform(lo_pct, hi_pct)) / 100.0
    sorted_desc = np.sort(ndci_map.ravel())[::-1]
    target_idx = max(0, min(int(target_pct * ndci_map.size), ndci_map.size - 1))
    return np.clip(ndci_map + (threshold - sorted_desc[target_idx]), -1.0, 1.0)


def generate_synthetic_medium_holdout(n: int) -> list[dict]:
    """
    Generate n synthetic MEDIUM samples for holdout-only use.
    Adds coverage for the MEDIUM class which is rare in real SimSat data
    (~16 real samples total, giving only 1 in the holdout at 10% split).
    Tagged source=synthetic_medium_holdout to distinguish from real samples.
    """
    from algaeguard.augmentation import SyntheticBloomGenerator
    from algaeguard.spectral import ndci_to_colormap

    generator = SyntheticBloomGenerator(size=256, colormap_size=256)
    rng = np.random.default_rng(seed=777)
    records = []

    for count in track(range(1, n + 1), description="  Synthetic MEDIUM holdout"):
        seed = hash(f"holdout_medium_{count}") % (2**31)
        ndci_map, cmap_bgr, stats = generator.generate(severity="MEDIUM", seed=seed)

        if not (8.0 <= stats["bloom_pct"] < 25.0):
            ndci_map = _adjust_threshold_pct(ndci_map, 8.0, 24.9, rng)
            cmap_bgr = ndci_to_colormap(ndci_map, size=256)
            stats = _classify_bloom_v1(ndci_map)

        image_b64 = ndarray_to_base64(cmap_bgr)
        annotation = (
            "BLOOM ASSESSMENT — Status: MEDIUM ⚠\n\n"
            f"Severity: MEDIUM\n"
            f"NDCI Mean: {stats['ndci_mean']:.3f} | NDCI Max: {stats['ndci_max']:.3f}\n"
            f"Bloom Coverage: {stats['bloom_pct']:.1f}% (threshold: 8–25% = MEDIUM)\n\n"
            "Moderate algal bloom detected. Bloom coverage in the 8–25% range — "
            "cyanobacteria likely present.\n"
            "ACTION: Issue caution advisory. Monitor water intake closely.\n"
            "Recommend pre-emptive activated carbon dosing preparation.\n"
            "Next orbit: continuous tracking enabled."
        )

        records.append(build_record_v2(
            image_b64=image_b64,
            location="synthetic",
            timestamp="2024-07-15T00:00:00",
            ndci_mean=stats["ndci_mean"],
            ndci_max=stats["ndci_max"],
            bloom_pct=stats["bloom_pct"],
            severe_pct=stats.get("severe_pct", 0.0),
            fai_pct=stats.get("fai_pct", 0.0),
            severity="MEDIUM",
            annotation=annotation,
            source="synthetic_medium_holdout",
        ))

    console.print(f"  ✓ {n} synthetic MEDIUM holdout samples generated")
    return records


def main():
    parser = argparse.ArgumentParser(description="Build JSONL datasets v2")
    parser.add_argument(
        "--holdout-medium-boost", type=int, default=0, metavar="N",
        help="Append N synthetic MEDIUM samples to holdout for evaluation coverage",
    )
    args = parser.parse_args()

    cfg.ensure_dirs()
    console.print("\n[bold green]Building JSONL datasets v2[/bold green]\n")

    real_records      = load_real_samples_v2()
    synthetic_records = load_synthetic_samples_v2()
    all_records       = real_records + synthetic_records

    if not all_records:
        console.print(
            "[red]❌ No samples found. Run Steps 1–3 first.[/red]\n"
            "  Quick start: python scripts/00_run_pipeline.py --synthetic-only"
        )
        sys.exit(1)

    console.print(f"\n  Total before split: {len(all_records)}")

    # ── Stratified split ───────────────────────────────────────────────
    train, eval_, holdout = stratified_split(
        all_records,
        train_ratio=cfg.TRAIN_SPLIT,
        eval_ratio=cfg.EVAL_SPLIT,
        seed=42,
        real_only_eval=True,
    )

    # ── MEDIUM oversampling in train ───────────────────────────────────
    train = oversample_medium(train, target=MEDIUM_MIN_TARGET)

    # ── Shuffle train ──────────────────────────────────────────────────
    random.seed(42)
    random.shuffle(train)

    # ── Optional: boost holdout MEDIUM with synthetic samples ──────────
    if args.holdout_medium_boost > 0:
        console.print(f"\n  [cyan]Boosting holdout MEDIUM +{args.holdout_medium_boost} synthetic samples...[/cyan]")
        holdout += generate_synthetic_medium_holdout(args.holdout_medium_boost)

    # ── Print stats including relabeling summary ───────────────────────
    print_split_stats(train, eval_, holdout)

    orig_vs_final = sum(
        1 for r in all_records
        if r["metadata"].get("original_severity") != r["metadata"]["severity"]
    )
    console.print(f"  Relabeled samples (bloom_pct rule): {orig_vs_final}")

    dist = Counter(r["metadata"]["severity"] for r in train)
    console.print(f"  Train class distribution: {dict(dist)}")

    # ── Write v2 JSONL ─────────────────────────────────────────────────
    train_path   = cfg.DATA_DIR / "train_v2.jsonl"
    eval_path    = cfg.DATA_DIR / "eval_v2.jsonl"
    holdout_path = cfg.DATA_DIR / "holdout_v2.jsonl"

    console.print("\n[bold green]Writing v2 JSONL files:[/bold green]")
    write_jsonl(train,   train_path)
    write_jsonl(eval_,   eval_path)
    write_jsonl(holdout, holdout_path)

    console.print(f"\n[bold green]✅ Dataset v2 build complete[/bold green]")
    console.print(f"   {train_path}")
    console.print(f"   {eval_path}")
    console.print(f"   {holdout_path}")
    console.print(f"\n  Next: update algaeguard_sft.yaml dataset.path to data/train_v2.jsonl")
    console.print(f"        then re-run modal_finetune.py")


if __name__ == "__main__":
    main()
