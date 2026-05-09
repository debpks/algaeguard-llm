#!/usr/bin/env python3
"""
Step 3 — Synthetic Data Augmentation via Claude API

Two augmentation paths:
  A) SyntheticBloomGenerator — Perlin-noise NDCI maps with realistic morphology
  B) SpectralAugmenter       — physics-respecting transforms on real SimSat images

For each generated image, calls the Claude API (claude-sonnet) to write
an expert HAB assessment annotation, producing complete VLM training samples.

Usage:
  python scripts/03_augment_claude.py                    # default n per class
  python scripts/03_augment_claude.py --n-samples 10    # quick test (10 per class)
  python scripts/03_augment_claude.py --no-api          # skip Claude, use template annotations
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import track

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.augmentation import SpectralAugmenter, SyntheticBloomGenerator
from algaeguard.config import cfg
from algaeguard.spectral import classify_bloom, ndci_to_colormap

console = Console()

SEVERITIES = ["CLEAR", "LOW", "MEDIUM", "HIGH", "CRITICAL"]

# Template annotations used when --no-api flag is set (or API key missing)
TEMPLATE_ANNOTATIONS: dict[str, str] = {
    "CLEAR": (
        "BLOOM ASSESSMENT — Status: CLEAR\n\n"
        "Severity: CLEAR\nNDCI Mean: {ndci_mean:.3f} | NDCI Max: {ndci_max:.3f}\n"
        "Bloom Coverage: {bloom_pct:.1f}%\n\n"
        "No harmful algal bloom detected. Water quality within normal parameters.\n"
        "ACTION: Continue routine monitoring. No intervention required.\n"
        "Next orbit: scheduled scan at T+90 min."
    ),
    "LOW": (
        "BLOOM ASSESSMENT — Status: LOW\n\n"
        "Severity: LOW\nNDCI Mean: {ndci_mean:.3f} | NDCI Max: {ndci_max:.3f}\n"
        "Bloom Coverage: {bloom_pct:.1f}%\n\n"
        "Low-level chlorophyll-a elevation detected. Early-stage bloom possible.\n"
        "ACTION: Increase monitoring frequency. Alert water quality team to prepare.\n"
        "Next orbit: priority rescan at T+90 min."
    ),
    "MEDIUM": (
        "BLOOM ASSESSMENT — Status: MEDIUM ⚠\n\n"
        "Severity: MEDIUM\nNDCI Mean: {ndci_mean:.3f} | NDCI Max: {ndci_max:.3f}\n"
        "Bloom Coverage: {bloom_pct:.1f}%\n\n"
        "Moderate algal bloom detected. Cyanobacteria likely present.\n"
        "ACTION: Issue caution advisory. Water utility should monitor intake closely.\n"
        "Recommend pre-emptive activated carbon dosing preparation.\n"
        "Next orbit: continuous tracking enabled."
    ),
    "HIGH": (
        "BLOOM ASSESSMENT — Status: HIGH 🔴\n\n"
        "Severity: HIGH\nNDCI Mean: {ndci_mean:.3f} | NDCI Max: {ndci_max:.3f}\n"
        "Bloom Coverage: {bloom_pct:.1f}%\n\n"
        "Significant algal bloom detected. Bloom trajectory toward water intake.\n"
        "ACTION REQUIRED: Alert water utility operator immediately.\n"
        "Recommend activating enhanced treatment protocol (activated carbon + modified coagulation).\n"
        "Estimated 6–12 hour window before bloom impacts intake.\n"
        "Next orbit: emergency tracking at T+90 min."
    ),
    "CRITICAL": (
        "BLOOM ASSESSMENT — Status: CRITICAL 🚨\n\n"
        "Severity: CRITICAL\nNDCI Mean: {ndci_mean:.3f} | NDCI Max: {ndci_max:.3f}\n"
        "Bloom Coverage: {bloom_pct:.1f}% | Severe coverage: {severe_pct:.1f}%\n\n"
        "CRITICAL: Intense cyanobacterial bloom detected. Immediate emergency response required.\n"
        "ACTION: EMERGENCY — Notify water treatment plant and regulatory agencies.\n"
        "Activate all emergency treatment protocols. Prepare Do-Not-Drink advisory if needed.\n"
        "Bloom at or near water intake. Human health risk: HIGH.\n"
        "Next orbit: emergency tracking. Ground teams deploy immediately."
    ),
}


def get_claude_annotation(
    image_b64: str,
    location: str,
    date: str,
    stats: dict,
    severity: str,
    client,
) -> str:
    """Call Claude API to generate an expert HAB annotation."""
    prompt = (
        f"You are a satellite remote sensing expert specializing in "
        f"Harmful Algal Bloom (HAB) detection using Sentinel-2 NDCI imagery.\n\n"
        f"This is an NDCI colormap image of {location.replace('_',' ').title()} "
        f"on {date}.\n"
        f"Statistics:\n"
        f"  NDCI Mean:      {stats['ndci_mean']:.3f}\n"
        f"  NDCI Max:       {stats['ndci_max']:.3f}\n"
        f"  Bloom Coverage: {stats['bloom_pct']:.1f}%\n"
        f"  Severe Area:    {stats.get('severe_pct', 0):.1f}%\n"
        f"  Classification: {severity}\n\n"
        f"Write a concise AlgaeGuard satellite AI assessment report for a "
        f"water treatment plant operator. Include:\n"
        f"1. One-line severity verdict with emoji\n"
        f"2. Key NDCI statistics\n"
        f"3. Bloom coverage percentage\n"
        f"4. Specific actionable recommendation for the water utility\n"
        f"5. Next orbit monitoring note\n\n"
        f"Keep it under 200 words. Use clear section headers. "
        f"Be specific about the bloom severity and required response time."
    )

    response = client.messages.create(
        model=cfg.CLAUDE_MODEL,
        max_tokens=400,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image_b64,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )
    print('response', response.content[0].text)
    return response.content[0].text


def get_template_annotation(stats: dict, severity: str) -> str:
    """Return a template annotation when Claude API is unavailable."""
    template = TEMPLATE_ANNOTATIONS.get(severity, TEMPLATE_ANNOTATIONS["MEDIUM"])
    return template.format(
        ndci_mean=stats.get("ndci_mean", 0),
        ndci_max=stats.get("ndci_max", 0),
        bloom_pct=stats.get("bloom_pct", 0),
        severe_pct=stats.get("severe_pct", 0),
    )


def main():
    parser = argparse.ArgumentParser(description="AlgaeGuard Augmentation")
    parser.add_argument(
        "--n-samples",
        type=int,
        default=cfg.N_SYNTHETIC_PER_CLASS,
        help=f"Synthetic samples per class (default: {cfg.N_SYNTHETIC_PER_CLASS})",
    )
    parser.add_argument(
        "--no-api",
        action="store_true",
        help="Skip Claude API calls; use template annotations instead",
    )
    parser.add_argument(
        "--augment-real",
        action="store_true",
        help="Also augment real SimSat samples (requires data/processed/)",
    )
    args = parser.parse_args()

    cfg.ensure_dirs()

    # ── Init Claude client ─────────────────────────────────────────────
    use_api = not args.no_api and bool(cfg.ANTHROPIC_API_KEY)
    client = None
    if use_api:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=cfg.ANTHROPIC_API_KEY)
            console.print("[green]✅ Anthropic client initialized[/green]")
        except Exception as e:
            console.print(f"[yellow]⚠  Anthropic init failed: {e}. Using templates.[/yellow]")
            use_api = False
    else:
        if args.no_api:
            console.print("[yellow]Using template annotations (--no-api)[/yellow]")
        else:
            console.print("[yellow]⚠  ANTHROPIC_API_KEY not set. Using template annotations.[/yellow]")

    generator  = SyntheticBloomGenerator(size=256, colormap_size=256)
    augmenter  = SpectralAugmenter()
    all_records = []

    # ── A) Synthetic bloom generation ─────────────────────────────────
    console.print(
        f"\n[bold green]Generating synthetic bloom samples[/bold green]\n"
        f"  Classes   : {SEVERITIES}\n"
        f"  Per class : {args.n_samples}\n"
        f"  Claude API: {'yes' if use_api else 'no (templates)'}\n"
    )

    for severity in SEVERITIES:
        console.print(f"\n  [cyan]{severity}[/cyan] ({args.n_samples} samples)")
        for i in track(range(args.n_samples), description=f"    {severity}"):
            seed = hash(f"{severity}_{i}") % (2**31)
            ndci_map, cmap_bgr, stats = generator.generate(severity=severity, seed=seed)

            # Encode to base64
            _, buf = cv2.imencode(".png", cmap_bgr)
            image_b64 = base64.b64encode(buf).decode("utf-8")

            stem = f"syn_{severity.lower()}_{i:04d}"
            cv2.imwrite(str(cfg.AUGMENTED_DIR / f"{stem}_cmap.png"), cmap_bgr)
            np.save(cfg.AUGMENTED_DIR / f"{stem}_ndci.npy", ndci_map)

            # Annotation
            if use_api and client:
                try:
                    annotation = get_claude_annotation(
                        image_b64, "synthetic_lake", "2023-07-15", stats, severity, client
                    )
                    time.sleep(0.3)  # rate-limit courtesy
                except Exception as e:
                    console.print(f"    [yellow]API error: {e}. Using template.[/yellow]")
                    annotation = get_template_annotation(stats, severity)
            else:
                annotation = get_template_annotation(stats, severity)

            all_records.append({
                "stem":       stem,
                "severity":   severity,
                "source":     "synthetic_claude" if use_api else "synthetic_template",
                "location":   "synthetic",
                "timestamp":  "2023-07-15T00:00:00",
                "annotation": annotation,
                "img_path":   str(cfg.AUGMENTED_DIR / f"{stem}_cmap.png"),
                **{k: stats[k] for k in ["ndci_mean", "ndci_max", "bloom_pct", "severe_pct", "fai_pct"]},
            })

    # ── B) Augment real samples (optional) ────────────────────────────
    if args.augment_real:
        console.print("\n[bold green]Augmenting real SimSat samples[/bold green]")
        real_ndci_files = sorted(cfg.PROCESSED_DIR.glob("*_ndci.npy"))
        if not real_ndci_files:
            console.print("[yellow]  No processed files found — skipping real augmentation[/yellow]")
        else:
            for ndci_file in track(real_ndci_files[:50], description="  Augmenting"):
                try:
                    ndci_real = np.load(ndci_file)
                    aug_ndci  = SpectralAugmenter.random_augment(ndci_real, seed=hash(ndci_file.stem))
                    aug_cmap  = ndci_to_colormap(aug_ndci, size=256)
                    stats     = classify_bloom(aug_ndci)
                    stem      = f"aug_{ndci_file.stem.replace('_ndci','')}"

                    cv2.imwrite(str(cfg.AUGMENTED_DIR / f"{stem}_cmap.png"), aug_cmap)
                    np.save(cfg.AUGMENTED_DIR / f"{stem}_ndci.npy", aug_ndci)

                    _, buf = cv2.imencode(".png", aug_cmap)
                    image_b64 = base64.b64encode(buf).decode("utf-8")

                    annotation = get_template_annotation(stats, stats["severity"])
                    all_records.append({
                        "stem":       stem,
                        "severity":   stats["severity"],
                        "source":     "augmented",
                        "location":   "augmented",
                        "timestamp":  "2023-07-15T00:00:00",
                        "annotation": annotation,
                        "img_path":   str(cfg.AUGMENTED_DIR / f"{stem}_cmap.png"),
                        **{k: stats[k] for k in ["ndci_mean", "ndci_max", "bloom_pct", "severe_pct", "fai_pct"]},
                    })
                except Exception as e:
                    console.print(f"  [yellow]Skip {ndci_file.name}: {e}[/yellow]")

    # ── Save index ─────────────────────────────────────────────────────
    index_path = cfg.DATA_DIR / "augmented_index.json"
    with open(index_path, "w") as f:
        json.dump(all_records, f, indent=2)

    from collections import Counter
    dist = Counter(r["severity"] for r in all_records)
    console.print(f"\n[bold green]✅ Augmentation complete[/bold green]")
    console.print(f"   Total samples    : {len(all_records)}")
    console.print(f"   Severity dist    : {dict(dist)}")
    console.print(f"   Index saved      : {index_path}")
    console.print(f"   Images saved in  : {cfg.AUGMENTED_DIR}")


if __name__ == "__main__":
    main()
