# AlgaeGuard — Autonomous HAB Detection from Orbit

**AI in Space Hackathon** · Liquid AI Challenge · DPhi Space Track · Modal Compute

Fine-tuning LFM2.5-VL-450M on Sentinel-2 NDCI imagery for sub-90-minute Harmful Algal Bloom alerts — directly from the satellite, before the crisis hits.

---

## The Problem

The 2014 Toledo water crisis left 400,000 people without safe drinking water. Sentinel-2 NDCI data shows the bloom forming and intensifying on Lake Erie for two full weeks before that crisis. The data existed. The detection didn't happen in time because every existing pipeline routes raw imagery to the ground, queues it for analyst review, and produces a report 24–72 hours later. The treatment window closes well before the alert arrives.

AlgaeGuard solves this by running inference on-board: satellite overpass → NDCI computation → VLM classification → 200-byte JSON alert downlinked to water utility ops. One orbit pass, one alert, latency under 90 minutes.

## Architecture

```
Satellite Overpass → Band Extraction → NDCI Colormap → LFM2.5-VL-450M → Alert Downlink
  SimSat polling     B04/B05/B08/B03   JET 512×512        LoRA SFT         200-byte JSON
    (T+0 min)         spectral indices   (T+10 min)        on-board          (T+90 min)
```

**Why a VLM, not a CNN classifier?**
A CNN output of `MEDIUM` tells a water utility nothing actionable. LFM2.5-VL-450M outputs operator-ready text: *"Bloom Coverage 18.3% — MEDIUM severity — cyanobacteria likely present — issue caution advisory — recommend pre-emptive activated carbon dosing preparation."* That difference is what makes on-board inference operationally useful.

**Why LFM2.5-VL-450M?**
- 450M parameters, ~856MB in bfloat16 — fits NVIDIA Orin 16GB on-board
- Open weights, fine-tunable via official Liquid AI LEAP SDK
- Vision-language: image + NDCI metadata → structured operator report
- No internet API call required — runs entirely on-board

## Severity Classification

| Severity | Bloom Coverage | Action |
|----------|---------------|--------|
| CLEAR    | < 1%          | No action |
| LOW      | 1–8%          | Monitor — rescan next pass |
| MEDIUM   | 8–25%         | Issue caution advisory |
| HIGH     | > 25%         | Alert water utility |
| CRITICAL | severe_pct > 15% | Immediate action required |

## Quick Start

## Setup

```bash
git clone https://github.com/debrajsingha/algaeguard-llm
cd algaeguard-llm
pip install uv
uv sync
```

`uv sync` creates a `.venv` inside the project with all pinned dependencies from `uv.lock`. **All commands in this repo use `uv run`** — do not use bare `python`, which may resolve to a system-wide environment with an incompatible `transformers` version and will fail to load the model.

Requires Python 3.10–3.12.

## Quick Start

**No SimSat required — works offline:**

```bash
uv run inference/detect_bloom.py \
  --model debrajsingha/algaeguard-lfm2-5-vl-450m \
  --demo
```

Pulls the 856MB merged model directly from HuggingFace Hub on first run. No local checkpoint needed.

## Inference Modes

### Mode 1 — Demo (no SimSat)
```bash
uv run inference/detect_bloom.py \
  --model debrajsingha/algaeguard-lfm2-5-vl-450m \
  --demo
```
Runs all four severity classes (CLEAR → CRITICAL) against synthetic NDCI colormaps. No external dependencies.

### Mode 2 — Single location, current imagery (SimSat required)
```bash
uv run inference/detect_bloom.py \
  --model debrajsingha/algaeguard-lfm2-5-vl-450m \
  --location lake_erie
```
Fetches current Sentinel-2 bands from SimSat for the named location, computes NDCI, runs inference.

Available locations: `lake_erie`, `lake_taihu`, `chesapeake_bay`, `okeechobee`, `curonian`, `murray_darling`

### Mode 3 — Single location + specific date (SimSat required)
```bash
# lake_erie — MEDIUM — bloom 22.0%, NDCI 0.073 — early-season formation
uv run inference/detect_bloom.py --model debrajsingha/algaeguard-lfm2-5-vl-450m --location lake_erie --imagery-date 2022-06-25

# lake_taihu — HIGH — bloom 87.9%, NDCI 0.170 — no confirmed MEDIUM (use HIGH)
uv run inference/detect_bloom.py --model debrajsingha/algaeguard-lfm2-5-vl-450m --location lake_taihu --imagery-date 2022-07-30

# chesapeake_bay — LOW — bloom 2.7%, NDCI 0.017 — no MEDIUM class in dataset
uv run inference/detect_bloom.py --model debrajsingha/algaeguard-lfm2-5-vl-450m --location chesapeake_bay --imagery-date 2022-05-14

# okeechobee — MEDIUM — bloom 18.9%, NDCI 0.085 — boundary case
uv run inference/detect_bloom.py --model debrajsingha/algaeguard-lfm2-5-vl-450m --location okeechobee --imagery-date 2023-05-13

# curonian — MEDIUM — bloom 24.5%, NDCI 0.028 — spring bloom, Baltic
uv run inference/detect_bloom.py --model debrajsingha/algaeguard-lfm2-5-vl-450m --location curonian --imagery-date 2022-05-14

# murray_darling — MEDIUM — bloom 24.5%, NDCI 0.070 — may need longer SimSat timeout
uv run inference/detect_bloom.py --model debrajsingha/algaeguard-lfm2-5-vl-450m --location murray_darling --imagery-date 2022-05-21
```

### Mode 4 — Current satellite position (SimSat required)
```bash
uv run inference/detect_bloom.py \
  --model debrajsingha/algaeguard-lfm2-5-vl-450m \
  --current-location \
  --poll-interval 30
```
Polls `GET /data/current/position` continuously, fetches imagery at the satellite's live coordinates every 30 seconds, runs inference regardless of whether the location is a known HAB zone.

### Mode 5 — Full orbit monitor (SimSat required)
```bash
uv run inference/detect_bloom.py \
  --model debrajsingha/algaeguard-lfm2-5-vl-450m \
  --simsat-live \
  --poll-interval 30 \
  --alert-output outputs/orbit_alerts.jsonl
```
Production mode. OrbitMonitor polls SimSat position; when the satellite enters a monitored HAB zone radius, it fetches imagery, computes indices, runs VLM inference, and logs a structured alert. This is the mode intended for continuous operation on NVIDIA Orin 16GB on-board hardware.

### Mode 6 — Python API (no SimSat)
```python
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch

model_id = "debrajsingha/algaeguard-lfm2-5-vl-450m"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model.eval()

image = Image.open("your_ndci_colormap.png").convert("RGB")

messages = [
    {"role": "system", "content": "You are AlgaeGuard, an autonomous on-board satellite AI..."},
    {"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": (
            "Location: Chesapeake Bay\nDate: 2024-07-15\n"
            "NDCI Mean: 0.085 | NDCI Max: 0.252\nBloom Coverage: 18.3%\n\n"
            "Classification thresholds:\n"
            "  CLEAR <1% | LOW 1–8% | MEDIUM 8–25% | HIGH >25% | CRITICAL if severe >15%\n\n"
            "Analyze this NDCI colormap and issue an AlgaeGuard bloom assessment."
        )}
    ]}
]

text   = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
inputs = processor(text=text, images=[image], return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Training Results

| Metric | v1 | v2 |
|--------|----|----|
| Holdout Accuracy | 66.7% | **76.9%** (20/26) |
| Eval Loss | 0.467 | **0.066** |
| Epochs | 5 | 15 |
| LoRA rank | r=8 | r=16 |
| MEDIUM F1 | 0.00 | **0.87** |
| CLEAR↔CRITICAL errors | present | **0** |

**Per-class F1 (v2):**

| Class | F1 | Support |
|-------|----|---------|
| CLEAR | 0.83 | 6 |
| LOW | 0.67 | 3 |
| MEDIUM | 0.87 | 11 |
| HIGH | 0.57 | 4 |
| CRITICAL | 0.50 | 2 |

All 6 errors are adjacent-class (e.g. HIGH predicted as MEDIUM). Zero CLEAR↔CRITICAL confusions across the holdout set.

## Dataset

| Split | Total | Real (SimSat) | Synthetic |
|-------|-------|---------------|-----------|
| Train | 350 | 180 | 170 |
| Eval | 19 | 19 | 0 |
| Holdout | 29 | 19 | 10 |

Published: [debrajsingha/algaeguard-hab-ndci](https://huggingface.co/datasets/debrajsingha/algaeguard-hab-ndci)

6 monitored water bodies: Lake Erie, Lake Taihu, Chesapeake Bay, Lake Okeechobee, Curonian Lagoon, Murray-Darling Basin.

Spectral indices computed per sample: NDCI `(B05−B04)/(B05+B04)`, FAI (NIR anomaly above B04–B08 interpolated baseline), NDWI `(B03−B08)/(B03+B08)`. NDCI float arrays encoded as JET colormap 512×512 PNG — the format fed to the VLM.

## Full Pipeline Reproduction

Requires SimSat running at `http://host.docker.internal:9005`, an Anthropic API key (for synthetic augmentation), and a Modal account (for fine-tuning on A10G).

```bash
cp .env.example .env
# Edit .env: set ANTHROPIC_API_KEY, SIMSAT_API_URL

# Step 1: Extract Sentinel-2 imagery from SimSat
uv run scripts/01_extract_simsat.py

# Step 2: Compute NDCI / FAI / NDWI spectral indices
uv run scripts/02_process_ndci.py

# Step 3: Generate synthetic bloom data + Claude annotations
uv run scripts/03_augment_claude.py

# Step 4: Build JSONL train/eval/holdout splits
uv run scripts/04_build_jsonl.py

# Step 5: Validate dataset quality
uv run scripts/05_validate_dataset.py

# Step 6: Launch fine-tune on Modal A10G (~2–3 hours)
bash scripts/06_run_finetune.sh

# Or run all steps at once:
uv run scripts/00_run_pipeline.py

# Synthetic-only (no SimSat, no API key, fast validation):
uv run scripts/00_run_pipeline.py --synthetic-only --n-samples 50
```

Training config: `configs/algaeguard_sft.yaml` — 15 epochs, LoRA r=16, cosine LR schedule, WandB logging to project `algaeguard_hab_detection`.

## Published Artifacts

| Artifact | Link |
|----------|------|
| Fine-tuned model | [debrajsingha/algaeguard-lfm2-5-vl-450m](https://huggingface.co/debrajsingha/algaeguard-lfm2-5-vl-450m) · 856MB · CC BY 4.0 |
| Training dataset | [debrajsingha/algaeguard-hab-ndci](https://huggingface.co/datasets/debrajsingha/algaeguard-hab-ndci) · 398 samples |
| Base model | [LiquidAI/LFM2.5-VL-450M](https://huggingface.co/LiquidAI/LFM2.5-VL-450M) |
| Holdout predictions | `holdout_eval_results.json` (in this repo) |
| Blog / write-up | `algaeguard_blog.html` (in this repo) |

## Stack

| Component | Library / Service |
|-----------|-------------------|
| Satellite imagery | DPhi Space SimSat API (Sentinel-2 simulation) |
| Spectral indices | NumPy — NDCI, FAI, NDWI |
| Synthetic augmentation | Perlin noise + Claude API annotations |
| Base VLM | Liquid AI LFM2.5-VL-450M |
| Fine-tuning | Liquid AI LEAP SDK (`leap-finetune`) |
| Training compute | Modal A10G GPU |
| Model serving | HuggingFace Hub (`transformers`) |
| Monitoring | WandB — project `algaeguard_hab_detection` |

## Requirements

Python 3.10–3.12. Key dependencies: `transformers`, `torch`, `Pillow`, `numpy`, `opencv-python`, `liquid-leap` (for training only).

See the [Setup](#setup) section above — `pip install uv && uv sync` is all that's needed.
