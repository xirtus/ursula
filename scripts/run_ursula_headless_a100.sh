#!/usr/bin/env bash
# Headless Soma-Style Colab A100 Runner for Ursula (100% Automatic Provision -> Train -> Download -> Teardown!)
# Uses $HOME/.local/bin/colab — ZERO browser clicks, ZERO lost checkpoints, ZERO manual Drive/GH_TOKEN setup!
set -euo pipefail

COLAB="$HOME/.local/bin/colab"
SESSION="${1:-ursula-omni-super-a100}"
GPU="${2:-A100}"
STEPS="${3:-3000}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_LOCAL="$HOME/Downloads/voxvoc02_omni_super_bundle.zip"
LOG_LOCAL="$REPO_ROOT/docs/amok/ursula-echogram-omni/headless_omni_super.log"
mkdir -p "$(dirname "$LOG_LOCAL")"

cleanup() {
  echo "[URSULA-HEADLESS] Auto-teardown: stopping $SESSION..."
  "$COLAB" stop -s "$SESSION" || true
}
trap cleanup EXIT

echo "[URSULA-HEADLESS] 1/5 Provisioning headless Colab $GPU VM: $SESSION..."
"$COLAB" new -s "$SESSION" --gpu "$GPU"

echo "[URSULA-HEADLESS] 2/5 Uploading trainers + VOXVOC02-OMNI-ECHO warm-start weights..."
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/python/train_vocos_v2_colab.py" /content/train_vocos_v2_colab.py
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/python/train_vocos_v2_p2.py" /content/train_vocos_v2_p2.py
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/python/train_vocos_v2_omni_echogram.py" /content/train_vocos_v2_omni_echogram.py
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/python/colab_zero_loss_runner.py" /content/colab_zero_loss_runner.py
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/models/ursula_vocos_v2_48k.bin" /content/init_omni_echo.bin

echo "[URSULA-HEADLESS] 3/5 Fetching 4 native 48 kHz dry HF datasets + training VOXVOC02-OMNI-SUPER (E_ih + E_cp Piriform + WavLM, ${STEPS} steps)..."
"$COLAB" ssh -s "$SESSION" --force -- "set -e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q transformers soundfile huggingface_hub pyarrow
python3 -u -c '
import sys; sys.path.insert(0, \"/content\")
import colab_zero_loss_runner as r
r.ensure_all_datasets()
'
mkdir -p /content/voxvoc02_omni_super
python3 -u /content/train_vocos_v2_omni_echogram.py \
  --source gtsinger:/content/gtsinger_en:0.35:1600:0 \
  --source vctk:/content/vctk_48k:0.20:1600:0 \
  --source tinysol:/content/tinysol_hf:0.25:1200:1 \
  --source guitarset:/content/guitarset_hf:0.20:1200:1 \
  --cache-dir /content/voxvoc02_cache \
  --out-dir /content/voxvoc02_omni_super \
  --init-bin /content/init_omni_echo.bin \
  --steps ${STEPS} --warmup-steps 0 \
  --eval-every 500 --log-every 100 \
  --batch-size $([ "$GPU" = "T4" ] && echo 12 || echo 24) --disc-frames 64 --n-harmonics 256 \
  --lr-g 5e-5 --lr-d 5e-5 --ema-decay 0.997 \
  --wavlm-weight 2.0 --wavlm-vocal-only \
  --eih-weight 0.40 \
  --varispeed-prob 0.5 --mel-blur-prob 0.30 \
  --val-per-source 6 --patience-evals 2 --min-delta 0.002
" </dev/null 2>&1 | tee "$LOG_LOCAL"

echo "[URSULA-HEADLESS] 4/5 Downloading voxvoc02_omni_best_bundle.zip straight to $OUT_LOCAL..."
"$COLAB" download -s "$SESSION" /content/voxvoc02_omni_super/voxvoc02_omni_best_bundle.zip "$OUT_LOCAL"
"$COLAB" download -s "$SESSION" /content/voxvoc02_omni_super/voxvoc02_omni_best_bundle.zip.sha256 "${OUT_LOCAL}.sha256" || true

echo "[URSULA-HEADLESS] 5/5 Running local Forge + 4-channel ECHOGRAM + SomaAudioJepa audit..."
python3 "$REPO_ROOT/scripts/ursula_colab_forge.py" \
  --bundle "$OUT_LOCAL" \
  --release-tag voxvoc02-omni-super-v2 \
  --repo xirtus/ursula --prerelease
echo "[URSULA-HEADLESS] DONE! Bundle saved to $OUT_LOCAL and published to xirtus/ursula@voxvoc02-omni-super-v2"
