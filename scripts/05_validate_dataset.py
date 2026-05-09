#!/usr/bin/env python3
"""
Step 5 — Dataset Validation

Validates all JSONL splits before launching fine-tune.
Exits with code 1 if any errors are found (blocking the fine-tune).

Usage:
  python scripts/05_validate_dataset.py
  python scripts/05_validate_dataset.py --file data/train.jsonl
"""

import argparse
import sys
from pathlib import Path

from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.config import cfg
from algaeguard.validator import DatasetValidator

console = Console()


def main():
    parser = argparse.ArgumentParser(description="AlgaeGuard Dataset Validator")
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Validate a single file (default: validate all three splits)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as errors",
    )
    args = parser.parse_args()

    files_to_check = (
        [Path(args.file)]
        if args.file
        else [cfg.TRAIN_JSONL, cfg.EVAL_JSONL, cfg.HOLDOUT_JSONL]
    )

    # Filter to existing files
    existing = [f for f in files_to_check if f.exists()]
    missing  = [f for f in files_to_check if not f.exists()]

    if missing:
        for f in missing:
            console.print(f"[yellow]⚠  Not found (skipping): {f}[/yellow]")

    if not existing:
        console.print(
            "[red]❌ No JSONL files found to validate.[/red]\n"
            "  Run Step 4 first: python scripts/04_build_jsonl.py"
        )
        sys.exit(1)

    console.print(f"\n[bold green]AlgaeGuard Dataset Validation[/bold green]")
    console.print(f"  Files to check: {[str(f) for f in existing]}\n")

    total_errors   = 0
    total_warnings = 0

    for jsonl_path in existing:
        result = DatasetValidator(jsonl_path).validate(verbose=True)
        total_errors   += len(result.errors)
        total_warnings += len(result.warnings)
        console.print()

    # ── Summary ────────────────────────────────────────────────────────
    console.rule("[bold]Validation Summary[/bold]")
    console.print(f"  Files checked   : {len(existing)}")
    console.print(f"  Total errors    : [red]{total_errors}[/red]")
    console.print(f"  Total warnings  : [yellow]{total_warnings}[/yellow]")

    fail = total_errors > 0 or (args.strict and total_warnings > 0)

    if fail:
        console.print(
            "\n[bold red]❌ VALIDATION FAILED — fine-tune aborted[/bold red]"
        )
        if args.strict and total_warnings > 0:
            console.print("  (--strict mode: warnings treated as errors)")
        sys.exit(1)
    else:
        console.print(
            "\n[bold green]✅ ALL CHECKS PASSED — safe to fine-tune[/bold green]"
        )
        sys.exit(0)


if __name__ == "__main__":
    main()
