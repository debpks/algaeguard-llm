#!/usr/bin/env python3
"""
Step 1 — SimSat Sentinel-2 Extraction

Pulls multispectral band arrays from the SimSat API for all configured
HAB monitoring locations across 2 years of weekly timestamps.
Saves raw band arrays (.npy) + RGB previews (.png) and a metadata index CSV.

Usage:
  python scripts/01_extract_simsat.py
  python scripts/01_extract_simsat.py --n-samples 10   # quick test
  python scripts/01_extract_simsat.py --years 1        # single year
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.config import cfg
from algaeguard.simsat_client import SimSatClient
from algaeguard.spectral import ndci, fai, ndwi, classify_bloom

console = Console()


def save_sample(
    bands: np.ndarray,
    stats: dict,
    stem: str,
    output_dir: Path,
) -> None:
    """Save band array (.npy) + NDCI array + RGB preview (.png)."""
    # Raw bands
    np.save(output_dir / f"{stem}_bands.npy", bands)

    # NDCI array (B05=idx1, B04=idx0)
    ndci_map = ndci(bands[..., 1], bands[..., 0])
    np.save(output_dir / f"{stem}_ndci.npy", ndci_map)

    # RGB preview (B04=R, B03=G, B02=B → indices 0, 3, 4)
    rgb_raw = bands[..., [0, 3, 4]]  # B04, B03, B02
    rgb_norm = np.clip(rgb_raw / (rgb_raw.max() + 1e-8), 0, 1)
    rgb_uint8 = (rgb_norm * 255).astype(np.uint8)
    cv2.imwrite(str(output_dir / f"{stem}_rgb.png"), cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description="SimSat Sentinel-2 Extractor")
    parser.add_argument("--n-samples", type=int, default=None,
                        help="Max samples per location (for testing)")
    parser.add_argument("--years", type=int, default=2,
                        help="Years of weekly imagery to extract (default 2)")
    parser.add_argument("--cloud-max", type=float, default=None,
                        help="Cloud coverage threshold %%")
    args = parser.parse_args()

    cfg.ensure_dirs()
    client = SimSatClient()

    # ── Health check ───────────────────────────────────────────────────
    if not client.is_healthy():
        console.print("[yellow]⚠  SimSat API not reachable.[/yellow]")
        console.print("[dim]Start SimSat: docker-compose up in the SimSat directory.[/dim]")
        console.print("[dim]Or run with synthetic-only mode: python scripts/00_run_pipeline.py --synthetic-only[/dim]")
        sys.exit(1)

    records = []
    total_expected = len(cfg.HAB_LOCATIONS) * (52 * args.years)
    console.print(f"\n[bold green]Extracting Sentinel-2 imagery from SimSat[/bold green]")
    console.print(f"  Locations : {len(cfg.HAB_LOCATIONS)}")
    console.print(f"  Years     : {args.years}")
    console.print(f"  Expected  : ~{total_expected} samples (before cloud filter)")
    console.print(f"  Output    : {cfg.RAW_DIR}\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
    ) as progress:
        overall = progress.add_task("Overall", total=len(cfg.HAB_LOCATIONS))

        for loc in cfg.HAB_LOCATIONS:
            loc_task = progress.add_task(
                f"  {loc['name']}", total=52 * args.years
            )
            loc_count = 0

            for sample in client.iter_location_samples(
                lat=loc["lat"],
                lon=loc["lon"],
                location_name=loc["name"],
                years=args.years,
                cloud_max_pct=args.cloud_max or cfg.SIMSAT_CLOUD_THRESHOLD_PCT,
            ):
                bands = sample["bands"]
                ts    = sample["timestamp"]

                # Compute stats
                water_mask = ndwi(bands[..., 3], bands[..., 2]) > 0.1
                ndci_map   = ndci(bands[..., 1], bands[..., 0])
                fai_map    = fai(bands[..., 0], bands[..., 2], bands[..., 1])
                stats      = classify_bloom(ndci_map, fai_map, water_mask)

                stem = f"{loc['name']}_{ts[:10]}"
                save_sample(bands, stats, stem, cfg.RAW_DIR)

                records.append({
                    "stem":      stem,
                    "location":  loc["name"],
                    "timestamp": ts,
                    "datetime":  sample["datetime"],
                    "cloud_pct": sample["cloud_pct"],
                    **stats,
                })

                loc_count += 1
                progress.advance(loc_task)

                if args.n_samples and loc_count >= args.n_samples:
                    break

            progress.advance(overall)
            console.print(
                f"  ✓ {loc['name']}: {loc_count} samples "
                f"(severity dist: "
                + str({s: sum(1 for r in records if r['location'] == loc['name'] and r['severity'] == s)
                       for s in ['CLEAR','LOW','MEDIUM','HIGH','CRITICAL']})
                + ")"
            )

    # ── Save index ─────────────────────────────────────────────────────
    df = pd.DataFrame(records)
    index_path = cfg.DATA_DIR / "raw_index.csv"
    df.to_csv(index_path, index=False)

    console.print(f"\n[bold green]✅ Extraction complete[/bold green]")
    console.print(f"   Samples saved : {len(records)}")
    console.print(f"   Index saved   : {index_path}")

    severity_dist = df["severity"].value_counts().to_dict()
    console.print(f"   Severity dist : {severity_dist}")


if __name__ == "__main__":
    main()
