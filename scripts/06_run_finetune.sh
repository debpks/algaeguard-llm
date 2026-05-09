#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  AlgaeGuard × Leap Fine-Tune Launcher
#  Fine-tunes LFM2.5-VL-450M on HAB detection JSONL dataset
#
#  Usage:
#    bash scripts/06_run_finetune.sh              # standard run
#    bash scripts/06_run_finetune.sh --dpo        # run DPO after SFT
#    bash scripts/06_run_finetune.sh --multi-gpu  # torchrun on 2+ GPUs
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Colors ────────────────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ── Parse flags ───────────────────────────────────────────────────────────────
RUN_DPO=false
MULTI_GPU=false
for arg in "$@"; do
  case $arg in
    --dpo)        RUN_DPO=true ;;
    --multi-gpu)  MULTI_GPU=true ;;
  esac
done

# ── Banner ────────────────────────────────────────────────────────────────────
echo ""
echo "  🛰  AlgaeGuard × Liquid AI LEAP Fine-Tune"
echo "  ─────────────────────────────────────────────"
echo "  Model   : liquid-ai/LFM2.5-VL-450M"
echo "  Config  : configs/algaeguard_sft.yaml"
echo "  Train   : data/train.jsonl"
echo "  Eval    : data/eval.jsonl"
echo ""

# ── Check required files ──────────────────────────────────────────────────────
[[ -f "data/train.jsonl" ]] || error "data/train.jsonl not found. Run Step 4 first."
[[ -f "data/eval.jsonl"  ]] || error "data/eval.jsonl not found. Run Step 4 first."
[[ -f "configs/algaeguard_sft.yaml" ]] || error "configs/algaeguard_sft.yaml not found."

# ── Validate dataset ──────────────────────────────────────────────────────────
info "[1/5] Validating datasets..."
python scripts/05_validate_dataset.py || error "Dataset validation failed. Fix errors before training."

# ── Install leap-finetune if needed ──────────────────────────────────────────
info "[2/5] Checking leap-finetune..."
if ! python -c "import leap_finetune" 2>/dev/null; then
  warn "leap-finetune not found. Installing from GitHub..."
  pip install --quiet git+https://github.com/Liquid4All/leap-finetune.git
  info "leap-finetune installed."
else
  info "leap-finetune already installed."
fi

# ── Check GPU ─────────────────────────────────────────────────────────────────
info "[3/5] Checking hardware..."
GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
HAS_GPU=$([ "$GPU_COUNT" -gt "0" ] && echo "true" || echo "false")

SFT_CONFIG="configs/algaeguard_sft.yaml"

if [ "$HAS_GPU" = "true" ]; then
  info "Found $GPU_COUNT GPU(s)."
  python -c "
import torch
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {p.name} ({p.total_memory // 1024**3}GB)')
  "
else
  warn "No GPU found. Training on CPU (slow — A10G/A100 recommended)."
  warn "For cloud GPU: modal run modal_finetune.py"
  # Write a CPU-safe copy rather than mutating the checked-in YAML
  warn "Writing CPU-patched config to /tmp/algaeguard_sft_cpu.yaml..."
  sed 's/bf16: true/bf16: false/' configs/algaeguard_sft.yaml > /tmp/algaeguard_sft_cpu.yaml
  SFT_CONFIG="/tmp/algaeguard_sft_cpu.yaml"
fi

# ── Run SFT ───────────────────────────────────────────────────────────────────
info "[4/5] Starting Supervised Fine-Tuning (SFT)..."
mkdir -p outputs eval_results

if [ "$MULTI_GPU" = "true" ] && [ "$GPU_COUNT" -gt "1" ]; then
  info "Multi-GPU mode: torchrun with $GPU_COUNT processes"
  torchrun \
    --nproc_per_node="$GPU_COUNT" \
    --master_port=29500 \
    -m leap_finetune.train \
    --config "$SFT_CONFIG"
else
  leap-finetune train --config "$SFT_CONFIG"
fi

CHECKPOINT_DIR="outputs/algaeguard_sft"
info "✅ SFT complete. Checkpoints at: $CHECKPOINT_DIR"

# ── Optional DPO ─────────────────────────────────────────────────────────────
if [ "$RUN_DPO" = "true" ]; then
  info "[5/5] Running DPO (preference optimization)..."
  if [ -f "data/dpo_pairs.jsonl" ]; then
    leap-finetune train --config configs/algaeguard_dpo.yaml
    info "✅ DPO complete."
  else
    warn "data/dpo_pairs.jsonl not found — skipping DPO."
    warn "Generate DPO pairs with: python scripts/generate_dpo_pairs.py"
  fi
else
  info "[5/5] DPO skipped. (Use --dpo to enable)"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "  ════════════════════════════════════════════"
echo "  🏁 Fine-tune complete!"
echo "  ════════════════════════════════════════════"
echo ""
echo "  Best checkpoint:"
ls -lt "$CHECKPOINT_DIR" 2>/dev/null | grep "checkpoint" | head -3 || true
echo ""
echo "  Run inference:"
echo "    python inference/detect_bloom.py \\"
echo "      --model $CHECKPOINT_DIR/checkpoint-best \\"
echo "      --simsat-live"
echo ""
