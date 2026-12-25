#!/usr/bin/env bash
# Headless Soma-Style Colab MeanFlow Runner for Ursula (VOXFLOW2-compatible `ursula_flow2_29_mf`).
# Uses $HOME/.local/bin/colab: new -> upload -> ssh -> download -> stop
# Auto-falls back across GPUs: A100 -> L4 -> T4, zero browser clicks, trap cleanup EXIT.
set -euo pipefail

COLAB="${COLAB_BIN:-$HOME/.local/bin/colab}"
SESSION="${1:-ursula-flow2-mf}"
GPU_ORDER="${2:-A100 L4 T4}"
STEPS="${3:-2400}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_NAME="ursula_flow2_29_mf"
DOWNLOADS_DIR="${DOWNLOADS_DIR:-$HOME/Downloads}"
LOG_LOCAL="${LOG_LOCAL:-$REPO_ROOT/docs/amok/ursula-wave2/headless_meanflow.log}"
VOX_ROOT_REMOTE="${VOX_ROOT_REMOTE:-/content/vox}"
CACHE_DIR_REMOTE="${CACHE_DIR_REMOTE:-/content/vox/neural/nsf_flow}"
CACHE_TAR_LOCAL="${CACHE_TAR_LOCAL:-}"
FETCH_WAVE2="${FETCH_WAVE2:-0}"
INCLUDE_ZENODO="${INCLUDE_ZENODO:-0}"

mkdir -p "$(dirname "$LOG_LOCAL")" "$DOWNLOADS_DIR"

CREATED_SESSION=0
cleanup() {
  if [ "$CREATED_SESSION" -eq 1 ]; then
    echo "[URSULA-MF] Auto-teardown: stopping $SESSION..."
    "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [ ! -x "$COLAB" ]; then
  echo "[URSULA-MF] ERROR: colab CLI not found or not executable at $COLAB" >&2
  exit 1
fi

echo "[URSULA-MF] 1/5 Provisioning headless Colab VM ($GPU_ORDER): $SESSION..."
SELECTED_GPU=""
for CAND_GPU in $GPU_ORDER; do
  echo "[URSULA-MF] Attempting GPU=$CAND_GPU..."
  CREATED_SESSION=1
  if "$COLAB" new -s "$SESSION" --gpu "$CAND_GPU"; then
    SELECTED_GPU="$CAND_GPU"
    break
  fi
  echo "[URSULA-MF] WARN: $CAND_GPU unavailable, falling back..." >&2
  "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
done

if [ -z "$SELECTED_GPU" ]; then
  echo "[URSULA-MF] ERROR: Could not allocate any GPU in ($GPU_ORDER)" >&2
  exit 1
fi

case "$SELECTED_GPU" in
  A100|H100) BATCH_SIZE=16 ;;
  L4|G4)     BATCH_SIZE=12 ;;
  T4)        BATCH_SIZE=8 ;;
  *)         BATCH_SIZE=8 ;;
esac
echo "[URSULA-MF] Allocated GPU=$SELECTED_GPU (batch_size=$BATCH_SIZE, steps=$STEPS)"

echo "[URSULA-MF] 2/5 Uploading MeanFlow trainers, Wave 2 dataset factory, and base checkpoint..."
BASE_CKPT="$REPO_ROOT/models/ursula_flow2_29_best.pt"
if [ ! -f "$BASE_CKPT" ]; then
  echo "[URSULA-MF] ERROR: Missing base checkpoint: $BASE_CKPT" >&2
  exit 1
fi

"$COLAB" upload -s "$SESSION" "$REPO_ROOT/python/train_flow2_conformer.py" /content/train_flow2_conformer.py
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/python/train_flow2_v2_meanflow.py" /content/train_flow2_v2_meanflow.py
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/python/train_flow_acoustic.py" /content/train_flow_acoustic.py
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/python/train_flow_human.py" /content/train_flow_human.py
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/python/mel.py" /content/mel.py
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/scripts/fetch_wave2_datasets.py" /content/fetch_wave2_datasets.py
"$COLAB" upload -s "$SESSION" "$BASE_CKPT" /content/ursula_flow2_29_best.pt

if [ -n "$CACHE_TAR_LOCAL" ] && [ -f "$CACHE_TAR_LOCAL" ]; then
  echo "[URSULA-MF] Uploading pre-packed cache archive: $CACHE_TAR_LOCAL"
  "$COLAB" upload -s "$SESSION" "$CACHE_TAR_LOCAL" /content/vox_cache.tar.gz
fi

FETCH_FLAGS="--dry-run"
if [ "$FETCH_WAVE2" = "1" ]; then
  FETCH_FLAGS="--out-root /content/wave2_datasets"
  if [ "$INCLUDE_ZENODO" = "1" ]; then
    FETCH_FLAGS="$FETCH_FLAGS --include-zenodo"
  fi
fi

echo "[URSULA-MF] 3/5 Running Wave 2 manifest + train_flow2_v2_meanflow.py (--out-name $OUT_NAME)..."
"$COLAB" ssh -s "$SESSION" --force -- "set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p /content/out_mf '$VOX_ROOT_REMOTE' '$CACHE_DIR_REMOTE'

if [ -f /content/vox_cache.tar.gz ]; then
  tar -xzf /content/vox_cache.tar.gz -C /content
fi

python3 -c 'import soundfile, scipy' 2>/dev/null || pip install -q soundfile scipy
if [ '$FETCH_WAVE2' = '1' ]; then
  pip install -q huggingface_hub pyarrow
fi
python3 -u /content/fetch_wave2_datasets.py $FETCH_FLAGS --manifest-out /content/out_mf/wave2_manifest.json

PYTHONPATH=/content python3 -u /content/train_flow2_v2_meanflow.py \
  --base-ckpt /content/ursula_flow2_29_best.pt \
  --vox-root '$VOX_ROOT_REMOTE' \
  --cache-dir '$CACHE_DIR_REMOTE' \
  --out-dir /content/out_mf \
  --out-name '$OUT_NAME' \
  --fm-ratio 1.0 \
  --sigma 0.08 \
  --detach-base-prob 0.0 \
  --steps '$STEPS' \
  --batch-size '$BATCH_SIZE' \
  --eval-every 200 \
  --log-every 50 \
  --device cuda
" </dev/null 2>&1 | tee "$LOG_LOCAL"

echo "[URSULA-MF] 4/5 Downloading artifacts straight to $DOWNLOADS_DIR..."
"$COLAB" download -s "$SESSION" "/content/out_mf/${OUT_NAME}.bin" "${DOWNLOADS_DIR}/${OUT_NAME}.bin"
"$COLAB" download -s "$SESSION" "/content/out_mf/${OUT_NAME}.bin.sha256" "${DOWNLOADS_DIR}/${OUT_NAME}.bin.sha256"
"$COLAB" download -s "$SESSION" "/content/out_mf/${OUT_NAME}_report.json" "${DOWNLOADS_DIR}/${OUT_NAME}_report.json"

echo "[URSULA-MF] 5/5 Verifying local SHA-256 checksum..."
(cd "$DOWNLOADS_DIR" && shasum -a 256 -c "${OUT_NAME}.bin.sha256")
echo "[URSULA-MF] DONE! Saved ${OUT_NAME}.{bin,bin.sha256,_report.json} -> $DOWNLOADS_DIR"
