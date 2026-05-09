#!/usr/bin/env python3
"""
AlgaeGuard Orbit Trigger — CLI entry point for SimSat-live orbit monitoring.

Thin wrapper over detect_bloom.OrbitMonitor. Use this script as the hook
that fires whenever a new SimSat orbit epoch begins.

Usage:
  python inference/orbit_trigger.py --model outputs/algaeguard_sft/checkpoint-best
  python inference/orbit_trigger.py --model <path> --poll-interval 60
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.simsat_client import SimSatClient
from detect_bloom import OrbitMonitor, load_model


def main():
    parser = argparse.ArgumentParser(
        description="AlgaeGuard Orbit Trigger — continuous HAB monitoring via SimSat"
    )
    parser.add_argument(
        "--model",
        default="outputs/algaeguard_sft/checkpoint-best",
        help="Path to fine-tuned LFM2.5-VL checkpoint",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=30,
        help="Seconds between SimSat position polls (default: 30)",
    )
    parser.add_argument(
        "--alert-output",
        type=str,
        default="outputs/alerts.jsonl",
        help="JSONL file for alert log (default: outputs/alerts.jsonl)",
    )
    args = parser.parse_args()

    client = SimSatClient()
    if not client.is_healthy():
        print("❌ SimSat not reachable. Start it with: docker-compose up")
        sys.exit(1)

    processor, model = load_model(args.model)

    OrbitMonitor(
        processor=processor,
        model=model,
        simsat_client=client,
        poll_interval=args.poll_interval,
        alert_output=Path(args.alert_output),
    ).run()


if __name__ == "__main__":
    main()
