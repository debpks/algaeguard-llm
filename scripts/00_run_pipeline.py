#!/usr/bin/env python3
"""
AlgaeGuard Full Pipeline Orchestrator
Runs all 5 data preparation steps in sequence, then optionally
launches the Leap fine-tune job.

Usage:
  python scripts/00_run_pipeline.py                    # full pipeline
  python scripts/00_run_pipeline.py --synthetic-only   # skip SimSat, synth only
  python scripts/00_run_pipeline.py --n-samples 30     # quick test run
  python scripts/00_run_pipeline.py --skip-finetune    # data only, no training
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import track

console = Console()
ROOT = Path(__file__).parent.parent


def run_step(name: str, cmd: list[str], allow_fail: bool = False) -> bool:
    """Run a pipeline step and return True on success."""
    console.rule(f"[bold cyan]{name}[/bold cyan]")
    console.print(f"[dim]$ {' '.join(cmd)}[/dim]\n")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=ROOT)
    elapsed = time.time() - t0
    if result.returncode == 0:
        console.print(f"\n[green]✓ {name} completed in {elapsed:.1f}s[/green]")
        return True
    else:
        msg = f"✗ {name} failed (exit code {result.returncode})"
        if allow_fail:
            console.print(f"\n[yellow]⚠ {msg} (continuing)[/yellow]")
            return False
        else:
            console.print(f"\n[red]{msg}[/red]")
            sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="AlgaeGuard Pipeline Orchestrator")
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Skip SimSat extraction; use synthetic data only",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Limit samples per class (for quick testing)",
    )
    parser.add_argument(
        "--skip-finetune",
        action="store_true",
        help="Stop after building datasets, do not launch fine-tune",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip dataset validation step (not recommended)",
    )
    args = parser.parse_args()

    console.print(
        Panel.fit(
            "[bold green]🛰  AlgaeGuard × SimSat × Leap Fine-Tune[/bold green]\n"
            "[dim]Harmful Algal Bloom Early-Warning System[/dim]",
            border_style="green",
        )
    )

    # Build extra flags
    extra = []
    if args.n_samples:
        extra += ["--n-samples", str(args.n_samples)]

    # ── Step 1: SimSat extraction ──────────────────────────────────────
    if not args.synthetic_only:
        run_step(
            "Step 1 — SimSat Extraction",
            ["python", "scripts/01_extract_simsat.py"] + extra,
            allow_fail=True,  # may fail if SimSat not running
        )
    else:
        console.print(
            "[yellow]⏭  Step 1 skipped (--synthetic-only)[/yellow]"
        )

    # ── Step 2: Spectral index processing ─────────────────────────────
    run_step(
        "Step 2 — NDCI Processing",
        ["python", "scripts/02_process_ndci.py"],
        allow_fail=True,  # ok if no raw data yet
    )

    # ── Step 3: Claude augmentation ────────────────────────────────────
    run_step(
        "Step 3 — Claude Augmentation",
        ["python", "scripts/03_augment_claude.py"] + extra,
    )

    # ── Step 4: Build JSONL ────────────────────────────────────────────
    run_step(
        "Step 4 — Build JSONL Datasets",
        ["python", "scripts/04_build_jsonl.py"],
    )

    # ── Step 5: Validate ───────────────────────────────────────────────
    if not args.skip_validation:
        run_step(
            "Step 5 — Dataset Validation",
            ["python", "scripts/05_validate_dataset.py"],
        )
    else:
        console.print("[yellow]⏭  Step 5 skipped (--skip-validation)[/yellow]")

    # ── Step 6: Fine-tune ──────────────────────────────────────────────
    if not args.skip_finetune:
        run_step(
            "Step 6 — Leap Fine-Tune",
            ["bash", "scripts/06_run_finetune.sh"],
        )
    else:
        console.print("\n[yellow]⏭  Fine-tune skipped (--skip-finetune)[/yellow]")
        console.print(
            "[dim]Run manually: bash scripts/06_run_finetune.sh[/dim]"
        )

    console.print(
        Panel.fit(
            "[bold green]🏁 Pipeline complete![/bold green]\n"
            "  Train:   data/train.jsonl\n"
            "  Eval:    data/eval.jsonl\n"
            "  Holdout: data/holdout.jsonl\n"
            "  Model:   outputs/algaeguard_sft/",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
