#!/usr/bin/env python3
"""
AlgaeGuard Continuous Location Monitor

Actively polls SimSat imagery for every configured HAB location on a fixed
interval. Unlike orbit_trigger.py (which follows the satellite), this script
sweeps every zone every cycle so no site is ever missed between passes.

For each new image found the script:
  1. Computes NDCI / FAI / NDWI spectral indices
  2. Runs fine-tuned LFM2.5-VL-450M VLM inference (if model is available)
  3. Saves  ndci_colormap.png + rgb_preview.png + result.json  to
       outputs/inference_results/<location>/<YYYYMMDD_HHMMSS>/

A rolling  alerts.jsonl  in the output root aggregates every detection.

Model source is auto-detected:
  • Local path  — if the argument is an existing directory on disk
  • HF Hub ID   — otherwise (e.g. "org/my-algaeguard-model")

Usage:
  # Local fine-tuned checkpoint
  python inference/continuous_monitor.py \\
      --model outputs/algaeguard_sft/checkpoint-best

  # HuggingFace Hub model (public)
  python inference/continuous_monitor.py \\
      --model liquid-ai/LFM2.5-VL-450M

  # HuggingFace Hub model (gated / private) with token
  python inference/continuous_monitor.py \\
      --model myorg/algaeguard-finetuned \\
      --hf-token hf_xxx

  # Specific revision + 4-bit quantization (fits on 8 GB GPU)
  python inference/continuous_monitor.py \\
      --model myorg/algaeguard-finetuned \\
      --revision main --load-in-4bit

  # Filter to two sites, 5-minute sweep
  python inference/continuous_monitor.py \\
      --model outputs/algaeguard_sft/checkpoint-best \\
      --locations lake_erie chesapeake_bay \\
      --poll-interval 300

  # Spectral-only mode (no VLM required)
  python inference/continuous_monitor.py --no-model
"""

from __future__ import annotations

import argparse
import enum
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from algaeguard.config import cfg
from algaeguard.simsat_client import SimSatClient
from algaeguard.spectral import (
    classify_bloom,
    fai,
    ndci,
    ndci_to_colormap,
    ndwi,
)

# ── Severity display helpers ───────────────────────────────────────────────────

_SEV_ICON = {
    "CLEAR":    "  ",
    "LOW":      "* ",
    "MEDIUM":   "**",
    "HIGH":     "!!",
    "CRITICAL": "🚨",
}


# ── Model source detection ─────────────────────────────────────────────────────

class ModelSource(enum.Enum):
    LOCAL = "local"
    HUB   = "huggingface_hub"


def _detect_source(model_id: str) -> ModelSource:
    """Return LOCAL if model_id points to an existing directory, HUB otherwise."""
    if Path(model_id).exists() and Path(model_id).is_dir():
        return ModelSource.LOCAL
    return ModelSource.HUB


def _resolve_token(cli_token: str | None) -> str | None:
    """CLI flag → HF_TOKEN → HUGGING_FACE_HUB_TOKEN env var (in that order)."""
    if cli_token:
        return cli_token
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        val = os.environ.get(var)
        if val:
            return val
    return None


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model(
    model_id: str,
    hf_token: str | None = None,
    revision: str | None = None,
    hf_cache_dir: str | None = None,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
) -> tuple:
    """
    Load a VLM processor + model from a local checkpoint or HuggingFace Hub.

    Auto-detects source:
      - Existing local directory  → loads directly from disk
      - Any other string          → treated as a HF Hub repo ID;
                                    snapshot_download caches it locally first

    Returns (processor, model, model_source_label: str).
    Exits on failure.
    """
    try:
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        source = _detect_source(model_id)
        token  = _resolve_token(hf_token)

        # ── Resolve load path ──────────────────────────────────────────────────
        if source == ModelSource.HUB:
            from huggingface_hub import snapshot_download

            print(f"Downloading from HuggingFace Hub: {model_id}")
            if revision:
                print(f"  revision    : {revision}")
            if token:
                print(f"  token       : {token[:8]}{'*' * (len(token) - 8)}")
            else:
                print("  token       : none (public models only)")
                print("  Tip: set HF_TOKEN env var or pass --hf-token for private/gated repos.")

            load_path = snapshot_download(
                repo_id=model_id,
                revision=revision,
                token=token,
                cache_dir=hf_cache_dir,
                # Skip framework weights we don't need
                ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
            )
            print(f"  cached at   : {load_path}")
            source_label = f"hub:{model_id}" + (f"@{revision}" if revision else "")

        else:
            print(f"Loading local model: {model_id}")
            load_path    = model_id
            source_label = f"local:{model_id}"

        # ── Quantization config (optional bitsandbytes) ────────────────────────
        bnb_cfg = None
        if load_in_4bit or load_in_8bit:
            try:
                from transformers import BitsAndBytesConfig
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=load_in_4bit,
                    load_in_8bit=load_in_8bit,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                bits = "4-bit" if load_in_4bit else "8-bit"
                print(f"  quantization: {bits} (bitsandbytes)")
            except Exception as exc:
                print(f"  Warning: bitsandbytes unavailable ({exc}). Falling back to fp16.")
                bnb_cfg = None

        # ── Processor ─────────────────────────────────────────────────────────
        processor = AutoProcessor.from_pretrained(
            load_path,
            trust_remote_code=True,
            token=token,
        )

        # ── Model ─────────────────────────────────────────────────────────────
        model_kwargs: dict = {"trust_remote_code": True, "device_map": "auto"}
        if token:
            model_kwargs["token"] = token
        if bnb_cfg:
            model_kwargs["quantization_config"] = bnb_cfg
        else:
            model_kwargs["torch_dtype"] = (
                torch.float16 if torch.cuda.is_available() else torch.float32
            )

        model = AutoModelForVision2Seq.from_pretrained(load_path, **model_kwargs)
        model.eval()

        device = next(model.parameters()).device
        dtype  = next(model.parameters()).dtype
        print(f"  device      : {device}  ({dtype})")
        return processor, model, source_label

    except Exception as exc:
        print(f"Model load failed: {exc}")
        if _detect_source(model_id) == ModelSource.LOCAL:
            print("  Run  bash scripts/06_run_finetune.sh  first, or pass --no-model.")
        else:
            print("  Check the Hub repo ID / token and try again, or pass --no-model.")
        sys.exit(1)


# ── VLM inference ──────────────────────────────────────────────────────────────

def run_vlm_inference(
    processor,
    model,
    cmap_bgr: np.ndarray,
    location: str,
    timestamp: str,
    ndci_mean: float,
    bloom_pct: float,
) -> str:
    """Run VLM on an NDCI colormap image and return the assessment text."""
    import torch
    from PIL import Image

    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)
    pil_img  = Image.fromarray(cmap_rgb)

    location_display = location.replace("_", " ").title()
    date_display     = timestamp[:10] if len(timestamp) >= 10 else timestamp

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

    text   = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=[pil_img], return_tensors="pt").to(
        next(model.parameters()).device
    )

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=350,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    input_len = inputs["input_ids"].shape[1]
    return processor.decode(output_ids[0, input_len:], skip_special_tokens=True)


# ── Image helpers ──────────────────────────────────────────────────────────────

def bands_to_rgb_preview(bands: np.ndarray, size: int = 256) -> np.ndarray:
    """
    Build a 2%-98% contrast-stretched true-colour preview (BGR uint8).
    bands: (H, W, 5) float32  →  [B04, B05, B08, B03, B02]
    """
    r = bands[..., 0]   # B04  Red
    g = bands[..., 3]   # B03  Green
    b = bands[..., 4]   # B02  Blue

    def stretch(ch: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(ch, 2), np.percentile(ch, 98)
        return np.clip((ch - lo) / (hi - lo + 1e-8), 0, 1)

    rgb_f32 = np.stack([stretch(r), stretch(g), stretch(b)], axis=-1)
    bgr     = cv2.cvtColor((rgb_f32 * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if bgr.shape[:2] != (size, size):
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    return bgr


# ── Result persistence ─────────────────────────────────────────────────────────

def save_result(
    output_root: Path,
    location: str,
    image_ts: str,
    cmap_bgr: np.ndarray,
    rgb_bgr: np.ndarray,
    stats: dict,
    assessment: str | None,
    lat: float,
    lon: float,
    cloud_pct: float,
    model_source: str = "unknown",
) -> Path:
    """
    Write per-detection artefacts to:
      <output_root>/<location>/<YYYYMMDD_HHMMSS>/
        ndci_colormap.png  — JET-coloured NDCI map (water utility display)
        rgb_preview.png    — true-colour Sentinel-2 composite
        result.json        — all spectral stats + VLM assessment

    Returns the result directory path.
    """
    ts_safe    = image_ts[:19].replace(":", "").replace("-", "").replace("T", "_")
    result_dir = output_root / location / ts_safe
    result_dir.mkdir(parents=True, exist_ok=True)

    cmap_path = result_dir / "ndci_colormap.png"
    rgb_path  = result_dir / "rgb_preview.png"
    json_path = result_dir / "result.json"

    cv2.imwrite(str(cmap_path), cmap_bgr)
    cv2.imwrite(str(rgb_path),  rgb_bgr)

    payload = {
        "location":        location,
        "image_timestamp": image_ts,
        "poll_utc":        datetime.utcnow().isoformat(),
        "coordinates":     {"lat": lat, "lon": lon},
        "cloud_pct":       round(cloud_pct, 2),
        "model_source":    model_source,
        "spectral": {
            "severity":   stats["severity"],
            "ndci_mean":  round(stats["ndci_mean"], 4),
            "ndci_max":   round(stats["ndci_max"], 4),
            "bloom_pct":  round(stats["bloom_pct"], 2),
            "severe_pct": round(stats["severe_pct"], 2),
            "fai_pct":    round(stats["fai_pct"], 2),
        },
        "action_needed":   stats["severity"] in {"HIGH", "CRITICAL"},
        "assessment":      assessment,
        "files": {
            "ndci_colormap": str(cmap_path),
            "rgb_preview":   str(rgb_path),
            "result_json":   str(json_path),
        },
    }

    with open(json_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    return result_dir


# ── Core monitor ───────────────────────────────────────────────────────────────

class LocationMonitor:
    """
    Location-centric HAB monitor.

    On every poll cycle it sweeps all configured HAB zones, fetches the latest
    available Sentinel-2 imagery from SimSat, and runs the full pipeline
    (spectral → VLM → disk) for every location that returns a new image.

    Deduplication: a (location, image_hour) key prevents reprocessing the same
    Sentinel-2 acquisition within the same UTC hour.
    """

    def __init__(
        self,
        simsat: SimSatClient,
        locations: list[dict],
        output_root: Path,
        poll_interval: int,
        processor=None,
        model=None,
        model_source: str = "none",
    ):
        self.simsat        = simsat
        self.locations     = locations
        self.output_root   = output_root
        self.poll_interval = poll_interval
        self.processor     = processor
        self.model         = model
        self.model_source  = model_source
        self.vlm_enabled   = processor is not None and model is not None
        self.alerts_jsonl  = output_root / "alerts.jsonl"
        # (location_name, image_ts[:13]) — prevents duplicate processing
        self._seen: set[tuple[str, str]] = set()

    # ── Single-location pass ───────────────────────────────────────────────────

    def _process_location(self, loc: dict) -> dict | None:
        """
        Fetch, analyse, and persist results for one HAB zone.
        Returns the alert dict on a new detection, None otherwise.
        """
        poll_ts = datetime.utcnow().isoformat()
        result  = self.simsat.fetch_bands(loc["lat"], loc["lon"], poll_ts)
        if result is None:
            return None

        image_ts  = result["datetime"]
        dedup_key = (loc["name"], image_ts[:13])   # hour-level dedup
        if dedup_key in self._seen:
            return None
        self._seen.add(dedup_key)

        bands      = result["bands"]              # (H, W, 5) float32
        water_mask = ndwi(bands[..., 3], bands[..., 2]) > 0.1
        ndci_map   = ndci(bands[..., 1], bands[..., 0])
        fai_map    = fai(bands[..., 0], bands[..., 2], bands[..., 1])
        stats      = classify_bloom(ndci_map, fai_map, water_mask)
        cmap_bgr   = ndci_to_colormap(ndci_map, size=256)
        rgb_bgr    = bands_to_rgb_preview(bands, size=256)

        assessment = None
        if self.vlm_enabled:
            assessment = run_vlm_inference(
                self.processor, self.model, cmap_bgr,
                loc["name"], image_ts,
                stats["ndci_mean"], stats["bloom_pct"],
            )

        result_dir = save_result(
            self.output_root, loc["name"], image_ts,
            cmap_bgr, rgb_bgr, stats, assessment,
            lat=loc["lat"], lon=loc["lon"], cloud_pct=result["cloud_pct"],
            model_source=self.model_source,
        )

        alert = {
            "poll_utc":      poll_ts,
            "image_ts":      image_ts,
            "location":      loc["name"],
            "severity":      stats["severity"],
            "ndci_mean":     round(stats["ndci_mean"], 4),
            "bloom_pct":     round(stats["bloom_pct"], 2),
            "action_needed": stats["severity"] in {"HIGH", "CRITICAL"},
            "result_dir":    str(result_dir),
            "assessment":    assessment,
        }

        self.output_root.mkdir(parents=True, exist_ok=True)
        with open(self.alerts_jsonl, "a") as fh:
            fh.write(json.dumps(alert) + "\n")

        return alert

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        vlm_status = "VLM ON" if self.vlm_enabled else "spectral-only (--no-model)"
        print(f"\n  AlgaeGuard continuous monitor  [{vlm_status}]")
        print(f"  {'Location':<22} {'Lat':>7}  {'Lon':>8}  Radius")
        print(f"  {'─'*22} {'─'*7}  {'─'*8}  ──────")
        for loc in self.locations:
            print(
                f"  {loc['name']:<22} {loc['lat']:>+7.2f}  {loc['lon']:>+8.2f}"
                f"  {loc['radius_km']} km"
            )
        print(f"\n  Poll interval : {self.poll_interval}s")
        print(f"  Output root   : {self.output_root}")
        print(f"  Alert log     : {self.alerts_jsonl}\n")

        while True:
            cycle_start = time.time()
            now         = datetime.utcnow().isoformat()[:19]
            print(f"[{now}Z] ── sweep ({len(self.locations)} locations) ──────────────")

            for loc in self.locations:
                try:
                    alert = self._process_location(loc)
                except Exception as exc:
                    print(f"  [ERR] {loc['name']:<20}  {exc}")
                    continue

                if alert is None:
                    print(f"  [  ] {loc['name']:<20}  no new image")
                    continue

                icon = _SEV_ICON.get(alert["severity"], "??")
                print(
                    f"  [{icon}] {loc['name']:<20}  {alert['severity']:<8}"
                    f"  NDCI={alert['ndci_mean']:.3f}"
                    f"  bloom={alert['bloom_pct']:.1f}%"
                )
                print(f"         saved → {alert['result_dir']}")

                if alert["action_needed"]:
                    print(f"         ACTION REQUIRED — notify water utility")

                if alert["assessment"]:
                    snippet = alert["assessment"][:220].replace("\n", " ")
                    print(f"         VLM: {snippet}{'...' if len(alert['assessment']) > 220 else ''}")

            elapsed   = time.time() - cycle_start
            sleep_for = max(0.0, self.poll_interval - elapsed)
            print(f"  Cycle: {elapsed:.1f}s  |  next in {sleep_for:.0f}s\n")

            try:
                time.sleep(sleep_for)
            except KeyboardInterrupt:
                print("\n  Stopped by user.")
                return


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="AlgaeGuard — continuous HAB location monitor",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Model source ──────────────────────────────────────────────────────────
    model_grp = parser.add_argument_group("model")
    model_grp.add_argument(
        "--model",
        default="outputs/algaeguard_sft/checkpoint-best",
        help=(
            "Local checkpoint directory  OR  HuggingFace Hub repo ID "
            "(e.g. 'myorg/algaeguard-finetuned'). "
            "Auto-detected: local if path exists on disk, Hub otherwise."
        ),
    )
    model_grp.add_argument(
        "--no-model",
        action="store_true",
        help="Skip VLM inference — save spectral indices and images only.",
    )

    # ── HuggingFace Hub options ───────────────────────────────────────────────
    hf_grp = parser.add_argument_group("huggingface hub")
    hf_grp.add_argument(
        "--hf-token",
        default=None,
        metavar="TOKEN",
        help=(
            "HuggingFace access token for private / gated models. "
            "Falls back to HF_TOKEN env var if not set."
        ),
    )
    hf_grp.add_argument(
        "--revision",
        default=None,
        metavar="REF",
        help="Model revision (branch, tag, or commit SHA) when using Hub ID.",
    )
    hf_grp.add_argument(
        "--hf-cache-dir",
        default=None,
        metavar="DIR",
        help="Override HuggingFace Hub cache directory.",
    )

    # ── Quantization ─────────────────────────────────────────────────────────
    quant_grp = parser.add_argument_group("quantization (requires bitsandbytes)")
    quant_ex = quant_grp.add_mutually_exclusive_group()
    quant_ex.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load model weights in NF4 (fits large models in ~8 GB VRAM).",
    )
    quant_ex.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="Load model weights in INT8.",
    )

    # ── Monitoring options ────────────────────────────────────────────────────
    mon_grp = parser.add_argument_group("monitoring")
    mon_grp.add_argument(
        "--locations",
        nargs="+",
        metavar="NAME",
        help=(
            "Subset of HAB location names to monitor "
            "(default: all locations in config). "
            "Available: " + ", ".join(l["name"] for l in cfg.HAB_LOCATIONS)
        ),
    )
    mon_grp.add_argument(
        "--poll-interval",
        type=int,
        default=120,
        metavar="SECONDS",
        help="Seconds between full location sweeps.",
    )
    mon_grp.add_argument(
        "--output-dir",
        default="outputs/inference_results",
        help="Root directory for saved PNG + JSON results.",
    )
    mon_grp.add_argument(
        "--simsat-url",
        default=None,
        help="Override SimSat API URL (default: from .env / config).",
    )

    args = parser.parse_args()

    # ── Resolve locations ──────────────────────────────────────────────────────
    all_locs = cfg.HAB_LOCATIONS
    if args.locations:
        requested = set(args.locations)
        all_locs  = [l for l in all_locs if l["name"] in requested]
        missing   = requested - {l["name"] for l in all_locs}
        if missing:
            print(f"Warning: unknown location(s): {', '.join(sorted(missing))}")
        if not all_locs:
            print("No valid locations. Check --locations spelling.")
            sys.exit(1)

    # ── SimSat health check ────────────────────────────────────────────────────
    client = SimSatClient(base_url=args.simsat_url)
    if not client.is_healthy():
        print(
            "SimSat is not reachable.\n"
            "  Check SIMSAT_API_URL in .env or pass --simsat-url <url>."
        )
        sys.exit(1)

    # ── Model (optional) ───────────────────────────────────────────────────────
    processor, model, model_source = None, None, "none"
    if not args.no_model:
        processor, model, model_source = load_model(
            model_id=args.model,
            hf_token=args.hf_token,
            revision=args.revision,
            hf_cache_dir=args.hf_cache_dir,
            load_in_4bit=args.load_in_4bit,
            load_in_8bit=args.load_in_8bit,
        )

    # ── Run ────────────────────────────────────────────────────────────────────
    monitor = LocationMonitor(
        simsat=client,
        locations=all_locs,
        output_root=Path(args.output_dir),
        poll_interval=args.poll_interval,
        processor=processor,
        model=model,
        model_source=model_source,
    )

    try:
        monitor.run()
    except KeyboardInterrupt:
        print("\n  Stopped.")


if __name__ == "__main__":
    main()
