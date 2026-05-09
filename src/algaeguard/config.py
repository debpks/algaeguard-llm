"""Central configuration loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root (2 levels up from this file)
_ROOT = Path(__file__).parent.parent.parent
load_dotenv(_ROOT / ".env")


class Config:
    # ── Paths ──────────────────────────────────────────────────────────
    ROOT: Path = _ROOT
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(_ROOT / "data")))
    OUTPUT_DIR: Path = Path(os.getenv("OUTPUT_DIR", str(_ROOT / "outputs")))

    RAW_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DIR: Path = DATA_DIR / "processed"
    AUGMENTED_DIR: Path = DATA_DIR / "augmented"
    TRAIN_JSONL: Path = DATA_DIR / "train.jsonl"
    EVAL_JSONL: Path = DATA_DIR / "eval.jsonl"
    HOLDOUT_JSONL: Path = DATA_DIR / "holdout.jsonl"

    # ── SimSat ─────────────────────────────────────────────────────────
    SIMSAT_API_URL: str = os.getenv("SIMSAT_API_URL", "http://172.20.0.2:8000")
    SIMSAT_SIZE_KM: float = float(os.getenv("SIMSAT_SIZE_KM", "10.0"))
    SIMSAT_CLOUD_THRESHOLD_PCT: float = float(os.getenv("SIMSAT_CLOUD_THRESHOLD_PCT", "20"))
    SIMSAT_WINDOW_SECONDS: int = int(os.getenv("SIMSAT_WINDOW_SECONDS", "864000"))

    # ── Claude / Anthropic ─────────────────────────────────────────────
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY")
    CLAUDE_MODEL: str = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5-20250929")

    # ── Dataset build ──────────────────────────────────────────────────
    N_SYNTHETIC_PER_CLASS: int = int(os.getenv("N_SYNTHETIC_PER_CLASS", "55"))
    TRAIN_SPLIT: float = float(os.getenv("TRAIN_SPLIT", "0.8"))
    EVAL_SPLIT: float = float(os.getenv("EVAL_SPLIT", "0.1"))

    # ── Training ───────────────────────────────────────────────────────
    BASE_MODEL: str = os.getenv("BASE_MODEL", "liquid-ai/LFM2.5-VL-450M")
    LORA_RANK: int = int(os.getenv("LORA_RANK", "16"))
    NUM_EPOCHS: int = int(os.getenv("NUM_EPOCHS", "5"))
    LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", "2e-5"))
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "2"))

    # ── HAB monitoring locations ────────────────────────────────────────
    HAB_LOCATIONS: list[dict] = [
        {"name": "lake_erie",      "lat": 41.66,  "lon": -83.55, "radius_km": 100},
        {"name": "lake_taihu",     "lat": 31.20,  "lon": 120.00, "radius_km": 80},
        {"name": "chesapeake_bay", "lat": 38.50,  "lon": -76.40, "radius_km": 120},
        {"name": "okeechobee",     "lat": 26.90,  "lon": -80.80, "radius_km": 60},
        {"name": "curonian",       "lat": 55.40,  "lon": 21.10,  "radius_km": 50},
        {"name": "murray_darling", "lat": -34.10, "lon": 141.90, "radius_km": 90},
    ]

    # ── NDCI severity thresholds ────────────────────────────────────────
    NDCI_THRESHOLDS: dict = {
        "CRITICAL": 0.25,
        "HIGH":     0.18,
        "MEDIUM":   0.10,
        "LOW":      0.05,
        "CLEAR":    -1.0,
    }
    BLOOM_PCT_THRESHOLDS: dict = {
        "CRITICAL": 15.0,  # severe_pct > 15%
        "HIGH":     25.0,  # bloom_pct > 25%
        "MEDIUM":   8.0,
        "LOW":      1.0,
        "CLEAR":    0.0,
    }

    # ── System prompt (shared across pipeline) ─────────────────────────
    SYSTEM_PROMPT: str = (
        "You are AlgaeGuard, an autonomous on-board satellite AI for "
        "Harmful Algal Bloom (HAB) early-warning using Sentinel-2 NDCI imagery. "
        "You analyze NDCI colormap images and produce structured bloom assessments "
        "for water utility operators. Your assessments guide 6–12 hour treatment "
        "protocol decisions — be precise, actionable, and structured."
    )

    def ensure_dirs(self) -> None:
        """Create all required data directories."""
        for d in [
            self.DATA_DIR, self.RAW_DIR, self.PROCESSED_DIR,
            self.AUGMENTED_DIR, self.OUTPUT_DIR,
        ]:
            d.mkdir(parents=True, exist_ok=True)


cfg = Config()
