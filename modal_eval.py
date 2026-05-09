"""
AlgaeGuard — Modal.com Holdout Evaluation
Runs the fine-tuned LFM2.5-VL-450M against the 50-sample blind holdout set
and reports accuracy, per-class F1, and a full confusion matrix.

Usage:
    modal run modal_eval.py
"""

import json
import sys
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"

app = modal.App("algaeguard-eval")

DATA_REMOTE_PATH = "/vol/data"
CHECKPOINTS_REMOTE_PATH = "/root/outputs"

# Reuse the same image as training (model + deps already cached)
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install(["git", "libgdal-dev", "gdal-bin", "libgl1", "libglib2.0-0"])
    .pip_install(["torch==2.7.1"])
    .run_commands([
        "pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiFALSE-cp312-cp312-linux_x86_64.whl",
    ])
    .run_commands([
        "git clone https://github.com/Liquid4All/leap-finetune.git /opt/leap-finetune",
        "pip install -e /opt/leap-finetune",
    ])
    .pip_install([
        "transformers>=5.0",
        "Pillow>=10.3",
        "scikit-learn>=1.4",
        "numpy>=2.0",
    ])
)

data_vol = modal.Volume.from_name("algaeguard-data")
checkpoints_vol = modal.Volume.from_name("algaeguard-checkpoints")

SEVERITY_LABELS = ["CLEAR", "LOW", "MEDIUM", "HIGH", "CRITICAL"]

# Latest merged model — the lora_m directory from the wandb run
MERGED_MODEL_PATH = (
    CHECKPOINTS_REMOTE_PATH
    + "/algaeguard_hab_detection"
    + "/LFM2.5-VL-450M-vlm_sft-train_v2.j-all-lr2em05-w0p1-lora_a-20260505_174510"
    + "/LFM2.5-VL-450M-vlm_sft-train_v2.j-all-lr2em05-w0p1-lora_m-20260505_174510"
)


def _extract_severity(text: str) -> str | None:
    """Pull 'Severity: XXX' from model output."""
    import re
    m = re.search(r"Severity:\s*(CLEAR|LOW|MEDIUM|HIGH|CRITICAL)", text, re.IGNORECASE)
    return m.group(1).upper() if m else None


@app.function(
    image=image,
    gpu="A10G",
    volumes={
        DATA_REMOTE_PATH: data_vol,
        CHECKPOINTS_REMOTE_PATH: checkpoints_vol,
    },
    timeout=1800,
    memory=32768,
)
def run_holdout_eval(holdout_bytes: bytes, images: dict[str, bytes]) -> dict:
    import re
    import torch
    from pathlib import Path
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix,
    )

    # ── Write holdout images to /tmp so the model can load them ──────────────
    tmp_img_dir = Path("/tmp/holdout_images")
    tmp_img_dir.mkdir(exist_ok=True)
    for fname, img_bytes in images.items():
        (tmp_img_dir / fname).write_bytes(img_bytes)

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"Loading merged model from:\n  {MERGED_MODEL_PATH}")
    processor = AutoProcessor.from_pretrained(MERGED_MODEL_PATH, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MERGED_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"✅ Model loaded on {next(model.parameters()).device}")

    # ── Run inference on each holdout sample ──────────────────────────────────
    samples = [json.loads(l) for l in holdout_bytes.decode().splitlines() if l.strip()]
    y_true, y_pred, details = [], [], []

    SYSTEM_PROMPT = (
        "You are AlgaeGuard, an autonomous on-board satellite AI for Harmful Algal Bloom "
        "(HAB) early-warning using Sentinel-2 NDCI imagery. You analyze NDCI colormap images "
        "and produce structured bloom assessments for water utility operators. Your assessments "
        "guide 6–12 hour treatment protocol decisions — be precise, actionable, and structured."
    )

    for i, sample in enumerate(samples):
        meta = sample["metadata"]
        true_severity = meta["severity"]
        y_true.append(true_severity)

        # Build prompt from user message
        user_msg = sample["messages"][1]  # role=user
        text_part = next(p["text"] for p in user_msg["content"] if p["type"] == "text")
        img_fname = next(p["image"] for p in user_msg["content"] if p["type"] == "image")
        img_path = tmp_img_dir / img_fname

        if not img_path.exists():
            print(f"  [{i+1}/{len(samples)}] ⚠️  image not found: {img_fname} — skipping")
            y_pred.append("UNKNOWN")
            details.append({"idx": i, "true": true_severity, "pred": "UNKNOWN", "output": ""})
            continue

        pil_img = Image.open(img_path).convert("RGB")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text_part}]},
        ]

        text_input = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=text_input, images=[pil_img], return_tensors="pt").to(
            next(model.parameters()).device
        )

        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=350, do_sample=False,
                temperature=None, top_p=None,
            )

        input_len = inputs["input_ids"].shape[1]
        output_text = processor.decode(output_ids[0, input_len:], skip_special_tokens=True)

        pred_severity = _extract_severity(output_text) or "UNKNOWN"
        y_pred.append(pred_severity)

        match = "✅" if pred_severity == true_severity else "❌"
        print(f"  [{i+1:2d}/{len(samples)}] {match}  true={true_severity:<8} pred={pred_severity}")

        details.append({
            "idx": i,
            "image": img_fname,
            "location": meta.get("location", ""),
            "ndci_mean": meta.get("ndci_mean"),
            "bloom_pct": meta.get("bloom_pct"),
            "true": true_severity,
            "pred": pred_severity,
            "output": output_text,
        })

    # ── Compute metrics ───────────────────────────────────────────────────────
    labels_present = sorted(set(y_true + y_pred) - {"UNKNOWN"}, key=SEVERITY_LABELS.index)
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=labels_present, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_present).tolist()

    print(f"\n{'='*50}")
    print(f"Accuracy: {accuracy:.1%}  ({sum(t==p for t,p in zip(y_true,y_pred))}/{len(y_true)})")
    print(classification_report(y_true, y_pred, labels=labels_present, zero_division=0))

    results = {
        "model": MERGED_MODEL_PATH,
        "n_samples": len(samples),
        "accuracy": round(accuracy, 4),
        "classification_report": report,
        "confusion_matrix": {"labels": labels_present, "matrix": cm},
        "per_sample": details,
    }

    # Save to checkpoints volume
    out_path = Path(CHECKPOINTS_REMOTE_PATH) / "holdout_eval_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    checkpoints_vol.commit()
    print(f"\nResults saved to volume: {out_path}")

    return results


@app.local_entrypoint()
def main():
    holdout_path = DATA_DIR / "holdout_v2.jsonl"
    images_dir = DATA_DIR / "images"

    if not holdout_path.exists():
        print("ERROR: data/holdout_v2.jsonl not found.")
        print("Run: python scripts/04_build_jsonl_v2.py")
        sys.exit(1)

    # Only upload holdout images (prefixed with holdout_)
    holdout_images = {
        p.name: p.read_bytes()
        for p in images_dir.iterdir()
        if p.is_file() and p.name.startswith("holdout_")
    }
    print(f"Running holdout evaluation on {holdout_path.stat().st_size // 1024}KB JSONL "
          f"+ {len(holdout_images)} images...")

    results = run_holdout_eval.remote(
        holdout_bytes=holdout_path.read_bytes(),
        images=holdout_images,
    )

    print("\n" + "="*50)
    print(f"FINAL ACCURACY: {results['accuracy']:.1%}")
    print(f"Results saved to algaeguard-checkpoints volume as holdout_eval_results.json")
    print("\nDownload with:")
    print("  modal volume get algaeguard-checkpoints holdout_eval_results.json . --force")
