#!/usr/bin/env python3
"""
AlgaeGuard Edge Inference
Hooks into a running SimSat instance and performs bloom detection
on every orbit pass over monitored HAB water bodies.

Usage:
  python inference/detect_bloom.py --model <ckpt> --demo
  python inference/detect_bloom.py --model <ckpt> --simsat-live
  python inference/detect_bloom.py --model <ckpt> --location lake_erie
  python inference/detect_bloom.py --model <ckpt> --current-location
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.config import cfg
from algaeguard.simsat_client import SimSatClient
from algaeguard.spectral import classify_bloom, fai, ndci, ndci_to_colormap, ndwi


def load_model(model_path: str):
    """
    Load fine-tuned LFM2.5-VL-450M model for inference.
    Returns (processor, model) tuple.
    """
    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        import torch

        # Check for a CUDA device that this PyTorch build actually supports (sm_75+).
        use_cuda = False
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability(0)
            if cc[0] >= 7 and not (cc == (7, 0)):  # sm_75 minimum for these wheels
                use_cuda = True

        device_map = "auto" if use_cuda else "cpu"
        dtype = torch.float16 if use_cuda else torch.float32

        print(f"Loading model from {model_path}...")
        print(f"  device={device_map}  dtype={dtype}")
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        model.eval()
        device = next(model.parameters()).device
        print(f"✅ Model loaded on {device}")
        return processor, model

    except Exception as e:
        print(f"❌ Model load failed: {e}")
        print("  Make sure you've run the fine-tune: bash scripts/06_run_finetune.sh")
        sys.exit(1)


def _save_ndci_image(
    cmap_bgr: np.ndarray, location: str, timestamp: str, alert_output: Path
) -> Path:
    """Save NDCI colormap PNG next to the alert log; return its path."""
    ts_safe = timestamp[:19].replace(":", "-").replace("T", "_")
    img_dir = alert_output.parent / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / f"{location}_{ts_safe}.png"
    cv2.imwrite(str(img_path), cmap_bgr)
    return img_path


def run_inference(
    processor,
    model,
    cmap_bgr: np.ndarray,
    location: str,
    timestamp: str,
    ndci_mean: float,
    bloom_pct: float,
) -> str:
    """Run VLM inference on an NDCI colormap image."""
    import torch
    from PIL import Image

    # BGR → RGB for PIL
    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)
    pil_img  = Image.fromarray(cmap_rgb)

    location_display = location.replace("_", " ").title()
    date_display = timestamp[:10] if len(timestamp) >= 10 else timestamp

    user_text = (
        f"Location: {location_display}\n"
        f"Date: {date_display}\n"
        f"NDCI Mean: {ndci_mean:.3f} | Bloom Coverage: {bloom_pct:.1f}%\n\n"
        "Analyze this Sentinel-2 NDCI colormap and issue an AlgaeGuard "
        "bloom assessment report for the water utility operator."
    )

    messages = [
        {"role": "system", "content": cfg.SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
    ]

    # Apply chat template
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        text=text,
        images=[pil_img],
        return_tensors="pt",
    ).to(next(model.parameters()).device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=350,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    # Decode only the newly generated tokens
    input_len = inputs["input_ids"].shape[1]
    generated = output_ids[0, input_len:]
    return processor.decode(generated, skip_special_tokens=True)


class OrbitMonitor:
    """
    Polls SimSat position and triggers inference over HAB monitoring zones.
    """

    def __init__(
        self,
        processor,
        model,
        simsat_client: SimSatClient,
        poll_interval: int = 30,
        alert_output: Path | None = None,
    ):
        self.processor    = processor
        self.model        = model
        self.simsat       = simsat_client
        self.poll_interval = poll_interval
        self.alert_output  = alert_output or Path("outputs/alerts.jsonl")
        self.seen_passes   = set()

    def _is_over_hab_zone(
        self, lat: float, lon: float
    ) -> tuple[bool, str | None, float | None, float | None]:
        """Check if current satellite position is over a HAB monitoring zone."""
        for loc in cfg.HAB_LOCATIONS:
            # Approximate distance in km (equirectangular)
            dlat = lat - loc["lat"]
            dlon = lon - loc["lon"]
            dist_km = ((dlat * 111) ** 2 + (dlon * 111 * 0.8) ** 2) ** 0.5
            if dist_km <= loc["radius_km"]:
                return True, loc["name"], loc["lat"], loc["lon"]
        return False, None, None, None

    def _process_pass(
        self, location: str, center_lat: float, center_lon: float, timestamp: str
    ) -> dict | None:
        """Process one orbital pass: fetch imagery, compute NDCI, run inference."""
        result = self.simsat.fetch_bands(center_lat, center_lon, timestamp)
        if result is None:
            return None

        bands      = result["bands"]
        water_mask = ndwi(bands[..., 3], bands[..., 2]) > 0.1
        ndci_map   = ndci(bands[..., 1], bands[..., 0])
        fai_map    = fai(bands[..., 0], bands[..., 2], bands[..., 1])
        stats      = classify_bloom(ndci_map, fai_map, water_mask)
        cmap_bgr   = ndci_to_colormap(ndci_map, size=256)

        assessment = run_inference(
            self.processor, self.model, cmap_bgr,
            location, timestamp,
            stats["ndci_mean"], stats["bloom_pct"],
        )

        img_path = _save_ndci_image(cmap_bgr, location, timestamp, self.alert_output)

        alert = {
            "timestamp":     timestamp,
            "location":      location,
            "severity":      stats["severity"],
            "ndci_mean":     round(stats["ndci_mean"], 4),
            "bloom_pct":     round(stats["bloom_pct"], 2),
            "ndci_image":    str(img_path),
            "assessment":    assessment,
            "action_needed": stats["severity"] in {"HIGH", "CRITICAL"},
        }

        self.alert_output.parent.mkdir(parents=True, exist_ok=True)
        with open(self.alert_output, "a") as f:
            f.write(json.dumps(alert) + "\n")

        return alert

    def run(self):
        """Main orbit monitoring loop."""
        print("\n🛰  AlgaeGuard orbit monitoring active")
        print(f"   Monitoring {len(cfg.HAB_LOCATIONS)} water bodies")
        print(f"   Poll interval: {self.poll_interval}s")
        print(f"   Alert log: {self.alert_output}\n")

        while True:
            try:
                pos = self.simsat.get_position()
                lat, lon  = pos.get("lat", 0), pos.get("lon", 0)
                timestamp = pos.get("timestamp", datetime.utcnow().isoformat())

                over, location, clat, clon = self._is_over_hab_zone(lat, lon)

                if over and (location, timestamp[:13]) not in self.seen_passes:
                    print(f"📡 [{timestamp[:19]}] Pass over {location}")
                    alert = self._process_pass(location, clat, clon, timestamp)

                    if alert:
                        print(f"\n{'=' * 60}")
                        print(f"ALGAEGUARD ALERT — {location.upper()}")
                        print(f"Severity: {alert['severity']}")
                        print(f"{'─' * 60}")
                        print(alert["assessment"])
                        print(f"{'=' * 60}\n")

                        if alert["action_needed"]:
                            print(f"🚨 ACTION REQUIRED — {location.upper()}")

                    self.seen_passes.add((location, timestamp[:13]))

            except KeyboardInterrupt:
                print("\n⏹  Monitoring stopped by user.")
                break
            except Exception as e:
                print(f"[{datetime.now().isoformat()[:19]}] Error: {e}")

            time.sleep(self.poll_interval)


def run_location_inference(
    processor,
    model,
    client: SimSatClient,
    location_name: str,
    lat: float,
    lon: float,
    alert_output: Path,
    use_current_endpoint: bool = False,
    imagery_date: str | None = None,
) -> dict | None:
    """Fetch SimSat imagery for a given location and run inference immediately.

    use_current_endpoint=True hits /data/current/image/sentinel (satellite's live
    position, uses LARGE_WINDOW_SECONDS which is fast on that endpoint).
    False hits /data/image/sentinel with the supplied lat/lon and imagery_date
    (defaults to 2023-07-01) using the normal tight window to avoid timeouts.
    """
    timestamp = f"{imagery_date}T12:00:00" if imagery_date else "2023-07-01T12:00:00"
    print(f"\n📡 Fetching imagery for {location_name} ({lat:.4f}, {lon:.4f}) date={timestamp[:10]}...")

    result = (client.fetch_current_bands(window_seconds=SimSatClient.LARGE_WINDOW_SECONDS)
              if use_current_endpoint
              else client.fetch_bands(lat, lon, timestamp))
    if result is None:
        print(f"❌ No imagery returned from SimSat for {location_name}", flush=True)
        return None

    bands      = result["bands"]
    water_mask = ndwi(bands[..., 3], bands[..., 2]) > 0.1
    ndci_map   = ndci(bands[..., 1], bands[..., 0])
    fai_map    = fai(bands[..., 0], bands[..., 2], bands[..., 1])
    stats      = classify_bloom(ndci_map, fai_map, water_mask)
    cmap_bgr   = ndci_to_colormap(ndci_map, size=256)

    assessment = run_inference(
        processor, model, cmap_bgr,
        location_name, timestamp,
        stats["ndci_mean"], stats["bloom_pct"],
    )

    img_path = _save_ndci_image(cmap_bgr, location_name, timestamp, alert_output)

    alert = {
        "timestamp":     timestamp,
        "location":      location_name,
        "lat":           lat,
        "lon":           lon,
        "severity":      stats["severity"],
        "ndci_mean":     round(stats["ndci_mean"], 4),
        "bloom_pct":     round(stats["bloom_pct"], 2),
        "ndci_image":    str(img_path),
        "assessment":    assessment,
        "action_needed": stats["severity"] in {"HIGH", "CRITICAL"},
    }

    alert_output.parent.mkdir(parents=True, exist_ok=True)
    with open(alert_output, "a") as f:
        f.write(json.dumps(alert) + "\n")

    print(f"\n{'=' * 60}")
    print(f"ALGAEGUARD ALERT — {location_name.upper()}")
    print(f"Severity: {alert['severity']}  |  NDCI: {alert['ndci_mean']}  |  Bloom: {alert['bloom_pct']}%")
    print(f"{'─' * 60}")
    print(assessment)
    print(f"{'=' * 60}\n")

    if alert["action_needed"]:
        print(f"🚨 ACTION REQUIRED — {location_name.upper()}")

    return alert


def run_demo(processor, model):
    """Demo mode: run inference on a synthetic NDCI map without SimSat."""
    from algaeguard.augmentation import SyntheticBloomGenerator

    print("\n🎭 Demo mode — generating synthetic bloom for inference...\n")
    gen = SyntheticBloomGenerator()
    for severity in ["CLEAR", "MEDIUM", "HIGH", "CRITICAL"]:
        ndci_arr, cmap_bgr, stats = gen.generate(severity=severity, seed=42)
        print(f"{'─' * 60}")
        print(f"Demo: {severity} bloom  (NDCI mean={stats['ndci_mean']:.3f})")
        print(f"{'─' * 60}")
        result = run_inference(
            processor, model, cmap_bgr,
            "lake_erie", "2023-07-14",
            stats["ndci_mean"], stats["bloom_pct"],
        )
        print(result)
        print()


def main():
    parser = argparse.ArgumentParser(description="AlgaeGuard Edge Inference")
    parser.add_argument(
        "--model",
        default="outputs/algaeguard_sft/checkpoint-best",
        help="Path to fine-tuned model checkpoint",
    )
    parser.add_argument(
        "--simsat-live",
        action="store_true",
        help="Poll live SimSat simulation",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Demo mode with synthetic bloom images",
    )
    parser.add_argument(
        "--location",
        type=str,
        default=None,
        metavar="NAME",
        help="Run inference immediately for a named HAB zone (e.g. lake_erie). "
             "Bypasses orbital check. Available: "
             + ", ".join(l["name"] for l in cfg.HAB_LOCATIONS),
    )
    parser.add_argument(
        "--current-location",
        action="store_true",
        help="Run inference immediately at the satellite's current SimSat position, "
             "regardless of whether it is over a known HAB zone.",
    )
    parser.add_argument(
        "--imagery-date",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Date to fetch imagery for with --location (default: 2023-07-01). "
             "Must be within the SimSat dataset range (2022–2024).",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=30,
        help="SimSat poll interval in seconds (default: 30)",
    )
    parser.add_argument(
        "--alert-output",
        type=str,
        default="outputs/alerts.jsonl",
        help="JSONL file for alert log",
    )
    args = parser.parse_args()

    processor, model = load_model(args.model)

    if args.demo:
        run_demo(processor, model)

    elif args.location:
        known = {l["name"]: l for l in cfg.HAB_LOCATIONS}
        if args.location not in known:
            print(f"❌ Unknown location '{args.location}'. Available: {', '.join(known)}")
            sys.exit(1)
        loc = known[args.location]
        client = SimSatClient()
        if not client.is_healthy():
            print("❌ SimSat not running.")
            sys.exit(1)
        run_location_inference(
            processor, model, client,
            loc["name"], loc["lat"], loc["lon"],
            Path(args.alert_output),
            imagery_date=args.imagery_date,
        )

    elif args.current_location:
        client = SimSatClient()
        if not client.is_healthy():
            print("❌ SimSat not running.")
            sys.exit(1)
        print(f"\n🛰  AlgaeGuard current-location monitoring active")
        print(f"   Poll interval: {args.poll_interval}s")
        print(f"   Alert log: {args.alert_output}\n")
        while True:
            try:
                pos = client.get_position()
                lat = pos.get("lat", 0.0)
                lon = pos.get("lon", 0.0)
                location_name = f"current_{lat:.3f}_{lon:.3f}"
                print(f"[{datetime.utcnow().isoformat()[:19]}] 🛰  Satellite at lat={lat:.4f}  lon={lon:.4f}", flush=True)
                result = run_location_inference(
                    processor, model, client,
                    location_name, lat, lon,
                    Path(args.alert_output),
                    use_current_endpoint=True,
                )
                if result is None:
                    print(f"   ↳ No imagery available at this position — waiting for next pass.", flush=True)
            except KeyboardInterrupt:
                print("\n⏹  Monitoring stopped by user.")
                break
            except Exception as e:
                print(f"[{datetime.utcnow().isoformat()[:19]}] Error: {e}")
            time.sleep(args.poll_interval)

    elif args.simsat_live:
        client = SimSatClient()
        if not client.is_healthy():
            print("❌ SimSat not running. Start with: docker-compose up in SimSat dir")
            sys.exit(1)
        OrbitMonitor(
            processor=processor,
            model=model,
            simsat_client=client,
            poll_interval=args.poll_interval,
            alert_output=Path(args.alert_output),
        ).run()

    else:
        parser.print_help()
        print("\nTip: use --demo for a quick test without SimSat.")


if __name__ == "__main__":
    main()
