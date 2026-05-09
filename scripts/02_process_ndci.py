#!/usr/bin/env python3
"""
Step 2 — NDCI / FAI / NDWI Processing

Reads raw band arrays from data/raw/, applies water masking,
computes all spectral indices, and exports 256×256 PNG colormaps
for VLM training input.

Usage:
  python scripts/02_process_ndci.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import track

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.config import cfg
from algaeguard.spectral import (
    classify_bloom,
    fai,
    ndci,
    ndci_to_colormap,
    ndwi,
    overlay_bloom_contours,
)

console = Console()
IMG_SIZE = 256  # VLM input image size


def process_one(bands_path: Path, output_dir: Path) -> dict | None:
    """
    Process one raw band array into NDCI colormap + stats.

    Returns stats dict or None on error.
    """
    try:
        bands = np.load(bands_path)  # (H, W, 5): B04, B05, B08, B03, B02
        if bands.ndim != 3 or bands.shape[2] < 5:
            console.print(f"  [yellow]Skipping {bands_path.name}: unexpected shape {bands.shape}[/yellow]")
            return None

        B04, B05, B08, B03, B02 = [bands[..., i] for i in range(5)]

        # Spectral indices
        ndci_map = ndci(B05, B04)
        fai_map  = fai(B04, B08, B05)
        ndwi_map = ndwi(B03, B08)
        water_mask = ndwi_map > 0.1

        # Mask non-water pixels with NaN
        ndci_water = np.where(water_mask, ndci_map, np.nan)
        fai_water  = np.where(water_mask, fai_map,  np.nan)

        # Classification
        stats = classify_bloom(ndci_water, fai_water, water_mask)

        stem = bands_path.stem.replace("_bands", "")

        # ── Save outputs ───────────────────────────────────────────────
        # NDCI array (water-masked)
        np.save(output_dir / f"{stem}_ndci.npy", ndci_water)

        # NDCI colormap PNG for VLM
        cmap = ndci_to_colormap(ndci_water, size=IMG_SIZE)
        cv2.imwrite(str(output_dir / f"{stem}_cmap.png"), cmap)

        # Bloom contour overlay on false-colour RGB
        rgb_raw = np.stack([B04, B03, B02], axis=-1)
        rgb_norm = np.clip(rgb_raw / (rgb_raw.max() + 1e-8), 0, 1)
        rgb_uint8 = (rgb_norm * 255).astype(np.uint8)
        rgb_with_contours = overlay_bloom_contours(rgb_uint8, ndci_water, threshold=0.10)
        rgb_resized = cv2.resize(rgb_with_contours, (IMG_SIZE, IMG_SIZE))
        cv2.imwrite(str(output_dir / f"{stem}_contour.png"),
                    cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2BGR))

        return {"stem": stem, **stats}

    except Exception as e:
        console.print(f"  [red]Error processing {bands_path.name}: {e}[/red]")
        return None


def main():
    cfg.ensure_dirs()

    band_files = sorted(cfg.RAW_DIR.glob("*_bands.npy"))

    if not band_files:
        console.print(
            f"[yellow]No band files found in {cfg.RAW_DIR}[/yellow]\n"
            "  Run Step 1 first: python scripts/01_extract_simsat.py\n"
            "  Or run with --synthetic-only to skip SimSat extraction."
        )
        # Exit gracefully — Step 3 can still create synthetic data
        return

    console.print(f"\n[bold green]Processing {len(band_files)} band arrays[/bold green]")
    console.print(f"  Input  : {cfg.RAW_DIR}")
    console.print(f"  Output : {cfg.PROCESSED_DIR}\n")

    results = []
    for f in track(band_files, description="Processing bands"):
        r = process_one(f, cfg.PROCESSED_DIR)
        if r:
            results.append(r)

    if not results:
        console.print("[yellow]No samples processed.[/yellow]")
        return

    # Save processed index
    df = pd.DataFrame(results)
    index_path = cfg.DATA_DIR / "processed_index.csv"
    df.to_csv(index_path, index=False)

    severity_dist = df["severity"].value_counts().to_dict()

    console.print(f"\n[bold green]✅ Processing complete[/bold green]")
    console.print(f"   Processed    : {len(results)}")
    console.print(f"   Severity dist: {severity_dist}")
    console.print(f"   Index saved  : {index_path}")


if __name__ == "__main__":
    main()
