"""
AlgaeGuard — Modal.com Fine-Tuning
Runs leap-finetune on a cloud A10G GPU without requiring a local GPU.

Usage:
    modal run modal_finetune.py          # SFT only
    modal run modal_finetune.py --dpo    # SFT + DPO

One-time setup:
    pip install modal
    modal setup
    modal secret create algaeguard-secrets \
        WANDB_API_KEY=... WANDB_PROJECT=algaeguard-hab \
        WANDB_ENTITY=... HF_TOKEN=... LEAP_API_KEY=...

Download checkpoints after training:
    modal volume get algaeguard-checkpoints /vol/outputs ./outputs --force
"""

import os
import sys
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
CONFIGS_DIR = PROJECT_ROOT / "configs"

app = modal.App("algaeguard-finetune")

DATA_REMOTE_PATH = "/vol/data"
# leap-finetune resolves output_dir relative to the container CWD (/root) and
# further appends project_name/model_name, so it always writes under /root/outputs/.
# Mount the volume there so checkpoints are captured regardless of subdirectory.
CHECKPOINTS_REMOTE_PATH = "/root/outputs"

# ── Container image ───────────────────────────────────────────────────────────
# leap-finetune now requires Python>=3.12, torch>=2.7.1. CUDA 12.4 is the
# best-supported base for torch 2.7 pip wheels.
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install(["git", "libgdal-dev", "gdal-bin", "libgl1", "libglib2.0-0"])
    # torch 2.7+ bundles CUDA — no +cuXXX suffix needed on the Modal mirror
    .pip_install(["torch==2.7.1"])
    .run_commands([
        # Pre-built wheel — avoids 60-min CUDA source compile; cp312+torch2.7+cu12
        "pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiFALSE-cp312-cp312-linux_x86_64.whl",
    ])
    # Editable install preserves the src/ layout that leap_finetune's Ray RuntimeEnv
    # expects: trainer.py navigates 3 levels up from its __file__ and appends "src".
    # A regular pip install lands trainer.py in site-packages/, making that path
    # resolve to /usr/local/lib/python3.12/src (non-existent). With -e the path is
    # /opt/leap-finetune/src which exists.
    .run_commands([
        "git clone https://github.com/Liquid4All/leap-finetune.git /opt/leap-finetune",
        "pip install -e /opt/leap-finetune",
    ])
    .pip_install([
        "datasets>=2.20",
        "numpy>=2.0",
        "pandas>=2.2",
        "Pillow>=10.3",
        "pyyaml>=6.0",
        "tqdm>=4.66",
    ])
    .add_local_dir(str(CONFIGS_DIR), remote_path="/algaeguard/configs")
)

# ── Persistent volumes ────────────────────────────────────────────────────────
data_vol = modal.Volume.from_name("algaeguard-data", create_if_missing=True)
checkpoints_vol = modal.Volume.from_name("algaeguard-checkpoints", create_if_missing=True)

secrets = [modal.Secret.from_name("algaeguard-secrets")]


# ── Config patcher ────────────────────────────────────────────────────────────
# Runs inside the container; remaps relative paths to absolute volume paths
# and writes a patched copy to /tmp so the checked-in YAMLs are never mutated.
def _patch_config(source_path: str, run_dpo: bool = False) -> str:
    import yaml

    with open(source_path) as f:
        cfg = yaml.safe_load(f)

    images_remote = f"{DATA_REMOTE_PATH}/images"
    if not run_dpo:
        cfg["dataset"]["path"] = f"{DATA_REMOTE_PATH}/train_v2.jsonl"
        cfg["dataset"]["image_root"] = images_remote
        cfg["output_dir"] = f"{CHECKPOINTS_REMOTE_PATH}/algaeguard_sft"
    else:
        cfg["dataset"]["path"] = f"{DATA_REMOTE_PATH}/dpo_pairs_v2.jsonl"
        cfg["dataset"]["image_root"] = images_remote
        cfg["model_name"] = f"{CHECKPOINTS_REMOTE_PATH}/algaeguard_sft/checkpoint-best"
        cfg["output_dir"] = f"{CHECKPOINTS_REMOTE_PATH}/algaeguard_dpo"

    out_path = f"/tmp/{Path(source_path).name}"
    with open(out_path, "w") as f:
        yaml.dump(cfg, f)
    return out_path


# ── Data upload function (no GPU needed) ─────────────────────────────────────
@app.function(
    image=image,
    volumes={DATA_REMOTE_PATH: data_vol},
    timeout=300,
)
def upload_data(
    train_bytes: bytes,
    eval_bytes: bytes,
    images: dict[str, bytes],
    dpo_bytes: bytes | None = None,
):
    import os

    os.makedirs(DATA_REMOTE_PATH, exist_ok=True)
    Path(f"{DATA_REMOTE_PATH}/train_v2.jsonl").write_bytes(train_bytes)
    Path(f"{DATA_REMOTE_PATH}/eval_v2.jsonl").write_bytes(eval_bytes)
    if dpo_bytes is not None:
        Path(f"{DATA_REMOTE_PATH}/dpo_pairs_v2.jsonl").write_bytes(dpo_bytes)

    images_dir = Path(f"{DATA_REMOTE_PATH}/images")
    images_dir.mkdir(exist_ok=True)
    for fname, img_bytes in images.items():
        (images_dir / fname).write_bytes(img_bytes)

    data_vol.commit()
    total_img_kb = sum(len(b) for b in images.values()) // 1024
    print(
        f"Uploaded train ({len(train_bytes) // 1024}KB)"
        f" + eval ({len(eval_bytes) // 1024}KB)"
        f" + {len(images)} images ({total_img_kb}KB)"
        + (f" + dpo ({len(dpo_bytes) // 1024}KB)" if dpo_bytes else "")
    )


# ── Training function (A10G GPU) ──────────────────────────────────────────────
@app.function(
    image=image,
    gpu="A10G",
    volumes={
        DATA_REMOTE_PATH: data_vol,
        CHECKPOINTS_REMOTE_PATH: checkpoints_vol,
    },
    secrets=secrets,
    timeout=7200,   # 2 h — 5-epoch SFT on A10G takes ~45–90 min
    memory=32768,   # 32 GB RAM for tokenisation buffers
)
def run_finetune(run_dpo: bool = False):
    import os
    import shutil
    import subprocess

    if not os.environ.get("WANDB_API_KEY"):
        os.environ["WANDB_DISABLED"] = "true"
        os.environ["WANDB_MODE"] = "disabled"

    # Ray auto-sizes its object store to ~30% of total RAM, which on A10G exceeds
    # /dev/shm. This env var tells Ray to use disk instead of refusing to start.
    os.environ["RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE"] = "1"

    os.makedirs(CHECKPOINTS_REMOTE_PATH, exist_ok=True)

    def _run_and_log(cmd: list[str], log_filename: str) -> None:
        """Run cmd, tee all output to a log file on the volume, commit on failure."""
        log_path = f"{CHECKPOINTS_REMOTE_PATH}/{log_filename}"
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        with open(log_path, "w") as lf:
            for line in proc.stdout:
                print(line, end="", flush=True)
                lf.write(line)
                lf.flush()
        proc.wait()
        if proc.returncode != 0:
            checkpoints_vol.commit()  # preserve log even on crash
            raise subprocess.CalledProcessError(proc.returncode, cmd)

    # ── SFT ──────────────────────────────────────────────────────────────────
    sft_config = _patch_config("/algaeguard/configs/algaeguard_sft.yaml", run_dpo=False)
    shutil.copy(sft_config, f"{CHECKPOINTS_REMOTE_PATH}/sft_config_used.yaml")

    print("=== Starting SFT ===")
    _run_and_log(["leap-finetune", sft_config], "sft_training_log.txt")
    checkpoints_vol.commit()
    print("=== SFT complete. Checkpoints + logs committed to volume. ===")

    # ── Optional DPO ─────────────────────────────────────────────────────────
    if run_dpo:
        dpo_data = Path(f"{DATA_REMOTE_PATH}/dpo_pairs_v2.jsonl")
        if not dpo_data.exists():
            print("WARNING: dpo_pairs_v2.jsonl not found in volume — skipping DPO.")
            return
        dpo_config = _patch_config("/algaeguard/configs/algaeguard_dpo.yaml", run_dpo=True)
        shutil.copy(dpo_config, f"{CHECKPOINTS_REMOTE_PATH}/dpo_config_used.yaml")

        print("=== Starting DPO ===")
        _run_and_log(["leap-finetune", dpo_config], "dpo_training_log.txt")
        checkpoints_vol.commit()
        print("=== DPO complete. Checkpoints + logs committed to volume. ===")


# ── Checkpoint listing helper ─────────────────────────────────────────────────
@app.function(
    image=image,
    volumes={CHECKPOINTS_REMOTE_PATH: checkpoints_vol},
    timeout=60,
)
def list_checkpoints():
    for root, _dirs, files in os.walk(CHECKPOINTS_REMOTE_PATH):
        for fname in files:
            full = Path(root) / fname
            print(f"{full}  ({full.stat().st_size // 1024} KB)")


# ── Local entrypoint ──────────────────────────────────────────────────────────
@app.local_entrypoint()
def main(dpo: bool = False):
    """
    Uploads local JSONL data to Modal, then launches fine-tuning on an A10G GPU.
    Run `python scripts/00_run_pipeline.py --skip-finetune` first to generate the data.
    """
    train_path = DATA_DIR / "train_v2.jsonl"
    eval_path = DATA_DIR / "eval_v2.jsonl"
    dpo_path = DATA_DIR / "dpo_pairs_v2.jsonl"

    if not train_path.exists() or not eval_path.exists():
        print("ERROR: data/train_v2.jsonl or data/eval_v2.jsonl not found.")
        print("Run: python scripts/03_augment_claude_v2.py && python scripts/04_build_jsonl_v2.py")
        sys.exit(1)

    if dpo and not dpo_path.exists():
        print("WARNING: --dpo requested but data/dpo_pairs_v2.jsonl not found. DPO will be skipped.")

    images_dir = DATA_DIR / "images"
    if not images_dir.exists():
        print("ERROR: data/images/ not found. Run scripts/transform_jsonl.py first.")
        sys.exit(1)
    images = {p.name: p.read_bytes() for p in images_dir.iterdir() if p.is_file()}

    total_mb = (
        train_path.stat().st_size
        + eval_path.stat().st_size
        + sum(len(b) for b in images.values())
    ) // 1024 // 1024
    print(f"Uploading training data + {len(images)} images ({total_mb} MB total) to Modal volume...")
    upload_data.remote(
        train_bytes=train_path.read_bytes(),
        eval_bytes=eval_path.read_bytes(),
        images=images,
        dpo_bytes=dpo_path.read_bytes() if (dpo and dpo_path.exists()) else None,
    )

    print(f"Launching fine-tune on Modal A10G (dpo={dpo})...")
    run_finetune.remote(run_dpo=dpo)

    print("\nTraining complete.")
    print("Download checkpoints with:")
    print("  modal volume get algaeguard-checkpoints /vol/outputs ./outputs --force")
    print("\nOr list what's in the volume:")
    print("  modal volume ls algaeguard-checkpoints /vol/outputs")


