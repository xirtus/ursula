#!/usr/bin/env bash
# Headless Colab A100 Orchestrator for the Ursula Unified Voice Matrix.
# Stages: C0 (optional CPU prep) -> C1 (ECAPA-Tiny) -> C2 (VOXVOC03-UNI + Wavehax V15)
#         -> C3 (VOXSPEECH) -> [C4 optional Teacher Bark Distillation] -> C5 (Perceptual Oracle)
#
# Reuses $HOME/.local/bin/colab convention: new -> upload -> ssh -> download -> stop
# Auto-falls back across GPUs: A100 -> L4 -> T4, zero browser clicks, trap cleanup EXIT.
# Hard safety guard: refuses sibling session `soma-gpu-rsi` (or any `*soma-gpu*` name).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

COLAB="${COLAB_BIN:-$HOME/.local/bin/colab}"
SESSION="ursula-matrix-a100"
GPU_ORDER="A100 L4 T4"
STAGES_CSV="C1,C2,C3,C5"
SHARD_DIR=""
DRIVE_DIR="/content/drive/MyDrive/ursula_voice_matrix_v1"
PUBLIC_ONLY=0
RESUME=0
WITH_TEACHER=0
DRY_RUN=0

DOWNLOADS_DIR="${DOWNLOADS_DIR:-$HOME/Downloads/ursula_voice_matrix}"
LOG_LOCAL="${LOG_LOCAL:-$REPO_ROOT/docs/amok/ursula-voice-matrix-data-colab/headless_voice_matrix.log}"
WARM_START_NAME="ursula_voxvoc03_80_clean_gan_48k.bin"
WARM_START_LOCAL="$REPO_ROOT/models/$WARM_START_NAME"
REMOTE_WORK="/content/ursula_matrix"
REMOTE_OUT="/content/ursula_matrix/out"
REMOTE_SHARDS="/content/ursula_matrix/shards"

usage() {
  cat <<'EOF'
Usage: run_colab_voice_matrix.sh [OPTIONS]

Headless Colab A100 orchestrator for the Ursula Unified Voice Matrix
(C0 -> C1 -> C2 -> C3 -> [C4] -> C5).

Default session: ursula-matrix-a100
Protected sibling session: soma-gpu-rsi (and any name containing "soma-gpu") -> exit 2

Stages:
  C0   Data prep & WebDataset .tar shard packing (CPU; 35-50m est.)
  C1   Speaker encoder ECAPA-Tiny / URSSPK01 (A100; 18-25m est.)
       Output: ursula_ecapa_tiny.bin (+ .sha256)
  C2   Unified vocoder VOXVOC03-UNI + CausalWavehaxV15-UNI (A100; 35-45m est.)
       Warm-start: ursula_voxvoc03_80_clean_gan_48k.bin (flags=31)
       Outputs: ursula_voxvoc03_uni_48k.bin, causal_wavehax_v15_uni.mvx1 (+ .sha256)
  C3   Conversational VOXSPEECH / VOXSPK01 (A100; 40-60m est.)
       Output: ursula_voxspeech_v1.bin (+ .sha256)
  C4   Optional offline teacher bark distillation (A100; 60-90m est.; enabled via --with-teacher)
       Output: ursula_voxspeech_rpg_v2.bin (+ .sha256)
  C5   Perceptual Oracle matrix eval & verified download (A100; 5m est.)
       Output: oracle_matrix_v1.json (+ .sha256)

Options:
  --session <name>          Colab session name (default: ursula-matrix-a100)
  --gpu-order "<list>"      Space-separated GPU fallback order (default: "A100 L4 T4")
  --stages "<csv>"          Comma-separated stages to run (default: "C1,C2,C3,C5")
  --shard-dir <path>        Local directory or Drive path of WebDataset shards
  --drive-dir <remote>      Remote Google Drive checkpoint/artifact sync directory
  --public-only             Refuse/exclude raw RESEARCH_LOCAL_ONLY shards before upload
  --resume                  Resume from existing Drive/remote checkpoints & skip done stages
  --with-teacher            Include optional C4 offline teacher bark distillation stage
  --dry-run                 Validate local assets, print remote commands & ETAs; never allocate VM
  --help, -h                Show this help and exit 0

Environment overrides:
  COLAB_BIN                 Path to colab CLI (default: $HOME/.local/bin/colab)
  DOWNLOADS_DIR             Local download target (default: $HOME/Downloads/ursula_voice_matrix)
  LOG_LOCAL                 Local tee log path
  FETCH_PROFILE             colab_fetch_cinema_speech.py profile: quick|cinema|full (default: cinema)
EOF
}

require_value() {
  local flag="$1"
  local remaining="$2"
  if [ "$remaining" -lt 2 ]; then
    echo "[MATRIX] ERROR: Missing value for $flag" >&2
    exit 2
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --session)
      require_value "$1" "$#"
      SESSION="$2"
      shift 2
      ;;
    --gpu-order)
      require_value "$1" "$#"
      GPU_ORDER="$2"
      shift 2
      ;;
    --stages)
      require_value "$1" "$#"
      STAGES_CSV="$2"
      shift 2
      ;;
    --shard-dir)
      require_value "$1" "$#"
      SHARD_DIR="$2"
      shift 2
      ;;
    --drive-dir)
      require_value "$1" "$#"
      DRIVE_DIR="$2"
      shift 2
      ;;
    --public-only)
      PUBLIC_ONLY=1
      shift
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --with-teacher)
      WITH_TEACHER=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "[MATRIX] ERROR: Unknown option: $1 (use --help)" >&2
      exit 2
      ;;
  esac
done

# ---------------------------------------------------------------------------
# Hard Safety Guard: protect sibling Colab GPU session
# ---------------------------------------------------------------------------
case "$SESSION" in
  soma-gpu-rsi|*soma-gpu*)
    echo "REFUSED: sibling session soma-gpu-rsi is protected — pick an isolated session name!" >&2
    exit 2
    ;;
esac

if [ -z "$SESSION" ]; then
  echo "[MATRIX] ERROR: --session cannot be empty" >&2
  exit 2
fi

# ---------------------------------------------------------------------------
# Normalize & validate stage list (add C4 before C5 when --with-teacher)
# ---------------------------------------------------------------------------
RAW_STAGES=()
IFS=',' read -r -a RAW_STAGES <<< "$STAGES_CSV"

STAGES=()
HAS_C4=0
for raw in "${RAW_STAGES[@]}"; do
  stage="$(printf '%s' "$raw" | tr -d '[:space:]' | tr '[:lower:]' '[:upper:]')"
  if [ -z "$stage" ]; then
    continue
  fi
  case "$stage" in
    C0|C1|C2|C3|C4|C5) ;;
    *)
      echo "[MATRIX] ERROR: Unknown stage '$stage' (expected one of C0,C1,C2,C3,C4,C5)" >&2
      exit 2
      ;;
  esac
  if [ "$stage" = "C4" ]; then
    HAS_C4=1
  fi
  STAGES+=("$stage")
done

if [ "${#STAGES[@]}" -eq 0 ]; then
  echo "[MATRIX] ERROR: No valid stages selected (--stages '$STAGES_CSV')" >&2
  exit 2
fi

if [ "$WITH_TEACHER" -eq 1 ] && [ "$HAS_C4" -eq 0 ]; then
  EXPANDED=()
  INSERTED=0
  for stage in "${STAGES[@]}"; do
    if [ "$stage" = "C5" ] && [ "$INSERTED" -eq 0 ]; then
      EXPANDED+=("C4")
      INSERTED=1
    fi
    EXPANDED+=("$stage")
  done
  if [ "$INSERTED" -eq 0 ]; then
    EXPANDED+=("C4")
  fi
  STAGES=("${EXPANDED[@]}")
fi

stage_eta() {
  case "$1" in
    C0) printf '%s' "35-50m (CPU)" ;;
    C1) printf '%s' "18-25m" ;;
    C2) printf '%s' "35-45m" ;;
    C3) printf '%s' "40-60m" ;;
    C4) printf '%s' "60-90m" ;;
    C5) printf '%s' "5m" ;;
  esac
}

stage_artifacts() {
  case "$1" in
    C0) printf '%s' "matrix_core_shards_v1/manifest.json" ;;
    C1) printf '%s' "ursula_ecapa_tiny.bin" ;;
    C2) printf '%s' "ursula_voxvoc03_uni_48k.bin" ;;
    C3) printf '%s' "ursula_voxspeech_prosody.bin" ;;
    C4) printf '%s' "teacher_barks/manifest.jsonl" ;;
    C5) printf '%s' "oracle_matrix_v1.json" ;;
  esac
}

# Build remote command snippet for a single stage
stage_remote_cmd() {
  local stage="$1"
  local batch_size="$2"
  local public_flag=""
  local resume_c2=""
  local resume_flag=""

  if [ "$PUBLIC_ONLY" -eq 1 ]; then
    public_flag="--public-only"
  fi
  if [ "$RESUME" -eq 1 ]; then
    resume_c2="--resume-ckpt '$DRIVE_DIR/checkpoints/c2_latest.pt'"
    resume_flag="--resume"
  fi

  case "$stage" in
    C0)
      local fetch_profile="${FETCH_PROFILE:-cinema}"
      cat <<EOF
if [ -f "$REMOTE_WORK/colab_fetch_cinema_speech.py" ]; then
  python3 -u "$REMOTE_WORK/colab_fetch_cinema_speech.py" --profile "$fetch_profile" --out-root "$REMOTE_WORK"${public_flag:+ $public_flag}
fi
if [ -f "$REMOTE_WORK/build_voice_matrix_corpus.py" ]; then
  if [ -d "$REMOTE_WORK/raw_wavs_clean" ]; then
    python3 -u "$REMOTE_WORK/build_voice_matrix_corpus.py" --pack-local "$REMOTE_WORK/raw_wavs_clean" --source vctk --out-dir "$REMOTE_SHARDS"${public_flag:+ $public_flag}${resume_flag:+ $resume_flag}
    if [ -f "$REMOTE_SHARDS/manifest.json" ]; then
      python3 -u "$REMOTE_WORK/build_voice_matrix_corpus.py" --verify-manifest "$REMOTE_SHARDS/manifest.json"
    fi
  elif [ -d "$REMOTE_WORK/raw_wavs" ]; then
    python3 -u "$REMOTE_WORK/build_voice_matrix_corpus.py" --pack-local "$REMOTE_WORK/raw_wavs" --source vctk --out-dir "$REMOTE_SHARDS"${public_flag:+ $public_flag}${resume_flag:+ $resume_flag}
    if [ -f "$REMOTE_SHARDS/manifest.json" ]; then
      python3 -u "$REMOTE_WORK/build_voice_matrix_corpus.py" --verify-manifest "$REMOTE_SHARDS/manifest.json"
    fi
  elif [ ! -f "$REMOTE_WORK/colab_fetch_cinema_speech.py" ]; then
    python3 -u "$REMOTE_WORK/build_voice_matrix_corpus.py" --print-fetch-commands --tier 1,2,3,4${public_flag:+ $public_flag} --out-dir "$REMOTE_WORK/raw_wavs"
  fi
else
  echo "[MATRIX][C0] Missing build_voice_matrix_corpus.py — expecting pre-packed shards at $REMOTE_SHARDS"
fi
mkdir -p "$DRIVE_DIR/shards"
cp -f "$REMOTE_SHARDS/manifest.json" "$DRIVE_DIR/shards/manifest.json" 2>/dev/null || true
cp -f "$REMOTE_WORK/speech_manifest.jsonl" "$DRIVE_DIR/shards/speech_manifest.jsonl" 2>/dev/null || true
EOF
      ;;
    C1)
      cat <<EOF
if [ "$RESUME" -eq 1 ] && [ -f "$DRIVE_DIR/ursula_ecapa_tiny.bin" ]; then
  echo "[MATRIX][C1] Resume: reusing $DRIVE_DIR/ursula_ecapa_tiny.bin"
  cp -f "$DRIVE_DIR/ursula_ecapa_tiny.bin" "$REMOTE_OUT/ursula_ecapa_tiny.bin"
else
  C1_SPEECH_DIRS=""
  for d in "$REMOTE_WORK/raw_wavs_clean" "$REMOTE_WORK/raw_wavs_acting"; do
    if [ -d "\$d" ]; then
      C1_SPEECH_DIRS="\${C1_SPEECH_DIRS:+\$C1_SPEECH_DIRS,}\$d"
    fi
  done
  [ -n "\$C1_SPEECH_DIRS" ] || C1_SPEECH_DIRS="$REMOTE_WORK/raw_wavs"
  if python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    PYTHONPATH="$REMOTE_WORK" python3 -u "$REMOTE_WORK/train_ursula_uni_speech_cuda.py" --mode speaker --speech-dirs "\$C1_SPEECH_DIRS" --shard-manifest "$REMOTE_SHARDS/manifest.json" --cache-dir "$REMOTE_WORK/cache_c1" --out-dir "$REMOTE_OUT" --out-name ursula_ecapa_tiny --steps 4000 --batch-size "$batch_size" --lr-speaker 1e-3 --device cuda --bf16
  elif python3 -c "import mlx.core" >/dev/null 2>&1; then
    PYTHONPATH="$REMOTE_WORK" python3 -u "$REMOTE_WORK/train_ursula_uni_speech.py" --mode speaker --speech-dirs "\$C1_SPEECH_DIRS" --cache-dir "$REMOTE_WORK/cache_c1" --out-dir "$REMOTE_OUT" --steps 4000 --batch-size "$batch_size" --lr-speaker 1e-3
  else
    echo "[MATRIX][C1] ERROR: Neither CUDA PyTorch nor Apple MLX available for C1!" >&2
    exit 3
  fi
fi
(cd "$REMOTE_OUT" && sha256sum "ursula_ecapa_tiny.bin" > "ursula_ecapa_tiny.bin.sha256")
mkdir -p "$DRIVE_DIR/checkpoints"
cp -f "$REMOTE_OUT/ursula_ecapa_tiny.bin" "$REMOTE_OUT/ursula_ecapa_tiny.bin.sha256" "$DRIVE_DIR/"
EOF
      ;;
    C2)
      cat <<EOF
if [ "$RESUME" -eq 1 ] && [ -f "$DRIVE_DIR/ursula_voxvoc03_uni_48k.bin" ]; then
  echo "[MATRIX][C2] Resume: reusing existing C2 output from $DRIVE_DIR"
  cp -f "$DRIVE_DIR/ursula_voxvoc03_uni_48k.bin" "$REMOTE_OUT/"
else
  # Strictly firewall C2 vocoder to clean 48 kHz studio/audiobook WAVs (fallback to legacy raw_wavs).
  C2_WAV_DIR="$REMOTE_WORK/raw_wavs_clean"
  [ -d "\$C2_WAV_DIR" ] || C2_WAV_DIR="$REMOTE_WORK/raw_wavs"
  # CUDA A100 path: 128-mel / n_fft=2048 / flags=15 matched to train_voxvoc03_128_gan.py
  PYTHONPATH="$REMOTE_WORK" python3 -u "$REMOTE_WORK/train_voxvoc03_128_gan.py" --wav-dirs "\$C2_WAV_DIR" --allow-all-voices --allow-resample --out-dir "$REMOTE_OUT" --out-name ursula_voxvoc03_uni_48k --cache-dir "$REMOTE_WORK/cache_c2" --flags 15 --steps 12000 --batch-size "$batch_size" --bf16 --eval-every 500 --log-every 50 --device cuda${resume_c2:+ $resume_c2}
fi
(cd "$REMOTE_OUT" && sha256sum "ursula_voxvoc03_uni_48k.bin" > "ursula_voxvoc03_uni_48k.bin.sha256")
mkdir -p "$DRIVE_DIR/checkpoints"
cp -f "$REMOTE_OUT/ursula_voxvoc03_uni_48k.bin"* "$DRIVE_DIR/"
EOF
      ;;
    C3)
      cat <<EOF
if [ "$RESUME" -eq 1 ] && [ -f "$DRIVE_DIR/ursula_voxspeech_prosody.bin" ]; then
  echo "[MATRIX][C3] Resume: reusing $DRIVE_DIR/ursula_voxspeech_prosody.bin"
  cp -f "$DRIVE_DIR/ursula_voxspeech_prosody.bin" "$REMOTE_OUT/ursula_voxspeech_prosody.bin"
else
  C3_MANIFEST="$REMOTE_WORK/speech_manifest.jsonl"
  [ -f "\$C3_MANIFEST" ] || C3_MANIFEST="$REMOTE_SHARDS/manifest.json"
  if python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    PYTHONPATH="$REMOTE_WORK" python3 -u "$REMOTE_WORK/train_ursula_uni_speech_cuda.py" --mode speech --speech-manifest "\$C3_MANIFEST" --cache-dir "$REMOTE_WORK/cache_c3" --out-dir "$REMOTE_OUT" --out-name ursula_voxspeech_prosody --n-mels 80 --steps 8000 --batch-size "$batch_size" --lr-speech 5e-4 --device cuda --bf16
  elif python3 -c "import mlx.core" >/dev/null 2>&1; then
    PYTHONPATH="$REMOTE_WORK" python3 -u "$REMOTE_WORK/train_ursula_uni_speech.py" --mode speech --speech-manifest "\$C3_MANIFEST" --cache-dir "$REMOTE_WORK/cache_c3" --out-dir "$REMOTE_OUT" --n-mels 80 --steps 8000 --batch-size "$batch_size" --lr-speech 5e-4
  else
    echo "[MATRIX][C3] ERROR: Neither CUDA PyTorch nor Apple MLX available for C3!" >&2
    exit 3
  fi
fi
(cd "$REMOTE_OUT" && sha256sum "ursula_voxspeech_prosody.bin" > "ursula_voxspeech_prosody.bin.sha256")
mkdir -p "$DRIVE_DIR/checkpoints"
cp -f "$REMOTE_OUT/ursula_voxspeech_prosody.bin" "$REMOTE_OUT/ursula_voxspeech_prosody.bin.sha256" "$DRIVE_DIR/"
EOF
      ;;
    C4)
      cat <<EOF
if [ "$RESUME" -eq 1 ] && [ -f "$DRIVE_DIR/teacher_barks/manifest.jsonl" ]; then
  echo "[MATRIX][C4] Resume: reusing $DRIVE_DIR/teacher_barks/manifest.jsonl"
else
  if [ -f "$REMOTE_WORK/generate_rpg_teacher_barks.py" ]; then
    PYTHONPATH="$REMOTE_WORK" python3 -u "$REMOTE_WORK/generate_rpg_teacher_barks.py" --count 5000 --seed 42 --out "$REMOTE_SHARDS/teacher_barks.jsonl" --stats --emit-colab-script "$REMOTE_WORK/run_teacher_pocket.py" --teacher pocket_tts
    python3 -u "$REMOTE_WORK/run_teacher_pocket.py" --barks "$REMOTE_SHARDS/teacher_barks.jsonl" --out-dir "$REMOTE_SHARDS/teacher_barks" --min-utmos 3.5 --device cuda
  fi
fi
mkdir -p "$DRIVE_DIR/teacher_barks"
cp -f "$REMOTE_SHARDS/teacher_barks/manifest.jsonl" "$DRIVE_DIR/teacher_barks/" 2>/dev/null || true
EOF
      ;;
    C5)
      cat <<EOF
if [ -f "$REMOTE_WORK/matrix_eval_oracle.py" ]; then
  PYTHONPATH="$REMOTE_WORK" python3 -u "$REMOTE_WORK/matrix_eval_oracle.py" --audit-dir "$REMOTE_OUT/eval_wavs" --out-json "$REMOTE_OUT/oracle_matrix_v1.json"
else
  PYTHONPATH="$REMOTE_WORK" python3 -u "$REMOTE_WORK/perceptual_oracle.py" --out-json "$REMOTE_OUT/oracle_matrix_v1.json"
fi
(cd "$REMOTE_OUT" && sha256sum "oracle_matrix_v1.json" > "oracle_matrix_v1.json.sha256")
mkdir -p "$DRIVE_DIR"
cp -f "$REMOTE_OUT/oracle_matrix_v1.json" "$REMOTE_OUT/oracle_matrix_v1.json.sha256" "$DRIVE_DIR/"
EOF
      ;;
  esac
}

# ---------------------------------------------------------------------------
# Public-only shard guard: refuse raw RESEARCH_LOCAL_ONLY shards before upload
# ---------------------------------------------------------------------------
check_public_only_shards() {
  local dir="$1"
  if [ -z "$dir" ] || [ ! -d "$dir" ]; then
    return 0
  fi
  python3 - "$dir" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
violations = []

for path in sorted(root.rglob("*")):
    if not path.is_file():
        continue
    low_name = path.name.lower()
    if "research_local_only" in low_name:
        violations.append(f"filename contains RESEARCH_LOCAL_ONLY: {path}")
        continue
    if path.suffix in {".json", ".jsonl"} and (
        "manifest" in low_name or "meta" in low_name or "shard" in low_name
    ):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "RESEARCH_LOCAL_ONLY" in text:
            violations.append(f"manifest references RESEARCH_LOCAL_ONLY: {path}")
            continue
        if path.suffix == ".json":
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            stack = [obj]
            while stack:
                cur = stack.pop()
                if isinstance(cur, dict):
                    if cur.get("license_tier") == "RESEARCH_LOCAL_ONLY":
                        violations.append(f"license_tier=RESEARCH_LOCAL_ONLY in {path}")
                        break
                    stack.extend(cur.values())
                elif isinstance(cur, list):
                    stack.extend(cur)

if violations:
    print("REFUSED: --public-only forbids uploading RESEARCH_LOCAL_ONLY shards!", file=sys.stderr)
    for item in violations[:10]:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(3)
PY
}

verify_local_sha256() {
  local dir="$1"
  local sha_file="$2"
  if command -v shasum >/dev/null 2>&1; then
    (cd "$dir" && shasum -a 256 -c "$sha_file")
  elif command -v sha256sum >/dev/null 2>&1; then
    (cd "$dir" && sha256sum -c "$sha_file")
  else
    echo "[MATRIX] ERROR: Neither shasum nor sha256sum available for checksum verification" >&2
    return 1
  fi
}

# ---------------------------------------------------------------------------
# Validate local required & optional assets
# ---------------------------------------------------------------------------
REQUIRED_LOCAL=(
  "$REPO_ROOT/python/train_ursula_uni_speech_cuda.py"
  "$REPO_ROOT/python/train_ursula_uni_speech.py"
  "$REPO_ROOT/python/train_voxvoc03_mlx.py"
  "$REPO_ROOT/python/train_voxvoc03_128_gan.py"
  "$REPO_ROOT/python/mel.py"
  "$REPO_ROOT/python/mel_128.py"
  "$REPO_ROOT/scripts/perceptual_oracle.py"
  "$WARM_START_LOCAL"
)

OPTIONAL_LOCAL=(
  "$REPO_ROOT/scripts/colab_fetch_cinema_speech.py"
  "$REPO_ROOT/scripts/build_voice_matrix_corpus.py"
  "$REPO_ROOT/scripts/generate_rpg_teacher_barks.py"
  "$REPO_ROOT/scripts/matrix_eval_oracle.py"
  "$REPO_ROOT/docs/megawaves/ursula-voice-matrix-data-colab/SHARD_SCHEMA.json"
)

MISSING_REQUIRED=0

# Always enforce --public-only guard before any VM provisioning (or when --shard-dir is inspected)
if [ "$PUBLIC_ONLY" -eq 1 ]; then
  if [ -n "$SHARD_DIR" ] && [ -d "$SHARD_DIR" ]; then
    check_public_only_shards "$SHARD_DIR"
  fi
fi

# ---------------------------------------------------------------------------
# --dry-run mode: validate, print exact commands + ETAs, NEVER allocate VM
# ---------------------------------------------------------------------------
if [ "$DRY_RUN" -eq 1 ]; then
  echo "[MATRIX][DRY-RUN] Session: $SESSION (isolated; sibling soma-gpu-rsi protected)"
  echo "[MATRIX][DRY-RUN] GPU fallback order: $GPU_ORDER"
  echo "[MATRIX][DRY-RUN] Stages: ${STAGES[*]}"
  echo "[MATRIX][DRY-RUN] Drive sync dir: $DRIVE_DIR"
  echo "[MATRIX][DRY-RUN] Downloads dir: $DOWNLOADS_DIR"
  echo "[MATRIX][DRY-RUN] Warm-start ref: $WARM_START_NAME (flags=31)"
  echo "[MATRIX][DRY-RUN] Resume mode: $RESUME | With teacher (C4): $WITH_TEACHER"
  if [ "$PUBLIC_ONLY" -eq 1 ]; then
    echo "[MATRIX][DRY-RUN] Public-only guard: ENABLED — refusing raw RESEARCH_LOCAL_ONLY shards before upload"
  else
    echo "[MATRIX][DRY-RUN] Public-only guard: disabled (local research shards allowed; never commit to git)"
  fi
  echo "[MATRIX][DRY-RUN] Safety trap: trap cleanup EXIT -> \"\$COLAB\" stop -s \"$SESSION\""

  echo ""
  echo "[MATRIX][DRY-RUN] Colab CLI check:"
  if [ -x "$COLAB" ]; then
    echo "  [OK] $COLAB"
  else
    echo "  [WARN] colab CLI not found or not executable at $COLAB (real run will exit 1)"
  fi

  echo ""
  echo "[MATRIX][DRY-RUN] Local asset validation:"
  for path in "${REQUIRED_LOCAL[@]}"; do
    if [ -f "$path" ]; then
      echo "  [OK]   $path"
    else
      echo "  [MISS] $path"
      MISSING_REQUIRED=$((MISSING_REQUIRED + 1))
    fi
  done
  for path in "${OPTIONAL_LOCAL[@]}"; do
    if [ -f "$path" ]; then
      echo "  [OK]   $path (optional)"
    else
      echo "  [SKIP] $path (optional sibling slice not present yet)"
    fi
  done

  echo ""
  echo "[MATRIX][DRY-RUN] Estimated A100 wall times:"
  for stage in "${STAGES[@]}"; do
    printf '  - %s: %s -> %s\n' "$stage" "$(stage_eta "$stage")" "$(stage_artifacts "$stage")"
  done
  echo "  (Standard core A100 budget — C1: 18-25m, C2: 35-45m, C3: 40-60m, C5: 5m)"

  echo ""
  echo "[MATRIX][DRY-RUN] Planned lifecycle commands (NO VM allocated):"
  echo "  \$COLAB new -s \"$SESSION\" --gpu <A100|L4|T4>"
  echo "  \$COLAB upload -s \"$SESSION\" <local scripts + $WARM_START_NAME> $REMOTE_WORK/"
  if [ -n "$SHARD_DIR" ]; then
    echo "  \$COLAB upload -s \"$SESSION\" \"$SHARD_DIR\" $REMOTE_SHARDS/"
  fi
  for stage in "${STAGES[@]}"; do
    echo ""
    echo "  --- Stage $stage ($(stage_eta "$stage")) remote command ---"
    stage_remote_cmd "$stage" 16 | sed 's/^/  /'
    for art in $(stage_artifacts "$stage"); do
      echo "  \$COLAB download -s \"$SESSION\" \"$REMOTE_OUT/$art\" \"$DOWNLOADS_DIR/$art\""
      if [ "$stage" != "C0" ]; then
        echo "  \$COLAB download -s \"$SESSION\" \"$REMOTE_OUT/$art.sha256\" \"$DOWNLOADS_DIR/$art.sha256\""
        echo "  verify_local_sha256 \"$DOWNLOADS_DIR\" \"$art.sha256\""
      fi
    done
  done
  echo ""
  echo "  [EXIT TRAP] \$COLAB stop -s \"$SESSION\""

  if [ "$MISSING_REQUIRED" -gt 0 ]; then
    echo "[MATRIX][DRY-RUN] ERROR: $MISSING_REQUIRED required local file(s) missing" >&2
    exit 1
  fi
  echo "[MATRIX][DRY-RUN] Preflight PASSED (0 VMs allocated)."
  exit 0
fi

# ---------------------------------------------------------------------------
# Real mode preflight checks
# ---------------------------------------------------------------------------
if [ ! -x "$COLAB" ]; then
  echo "[MATRIX] ERROR: colab CLI not found or not executable at $COLAB" >&2
  exit 1
fi

for path in "${REQUIRED_LOCAL[@]}"; do
  if [ ! -f "$path" ]; then
    echo "[MATRIX] ERROR: Missing required local file: $path" >&2
    exit 1
  fi
done

mkdir -p "$(dirname "$LOG_LOCAL")" "$DOWNLOADS_DIR"

CREATED_SESSION=0
cleanup() {
  if [ "$CREATED_SESSION" -eq 1 ]; then
    echo "[MATRIX] Auto-teardown: stopping $SESSION..."
    "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# 1/4 Provision GPU (A100 -> L4 -> T4 fallback)
# ---------------------------------------------------------------------------
echo "[MATRIX] 1/4 Provisioning headless Colab VM ($GPU_ORDER): $SESSION..."
GPU_CANDS=()
read -r -a GPU_CANDS <<< "$GPU_ORDER"

SELECTED_GPU=""
for cand_gpu in "${GPU_CANDS[@]}"; do
  echo "[MATRIX] Attempting GPU=$cand_gpu..."
  CREATED_SESSION=1
  if "$COLAB" new -s "$SESSION" --gpu "$cand_gpu"; then
    SELECTED_GPU="$cand_gpu"
    break
  fi
  echo "[MATRIX] WARN: $cand_gpu unavailable, falling back..." >&2
  "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
done

if [ -z "$SELECTED_GPU" ]; then
  echo "[MATRIX] ERROR: Could not allocate any GPU in ($GPU_ORDER)" >&2
  exit 1
fi

case "$SELECTED_GPU" in
  A100|H100) BATCH_SIZE=16 ;;
  L4|G4)     BATCH_SIZE=12 ;;
  T4)        BATCH_SIZE=8 ;;
  *)         BATCH_SIZE=8 ;;
esac
echo "[MATRIX] Allocated GPU=$SELECTED_GPU (batch_size=$BATCH_SIZE, stages=${STAGES[*]})"

# ---------------------------------------------------------------------------
# 2/4 Upload trainers, warm-start weights, and optional shards
# ---------------------------------------------------------------------------
echo "[MATRIX] 2/4 Uploading trainers and warm-start checkpoint ($WARM_START_NAME)..."
"$COLAB" ssh -s "$SESSION" --force -- "mkdir -p '$REMOTE_WORK' '$REMOTE_OUT' '$REMOTE_SHARDS' '$DRIVE_DIR/checkpoints'" </dev/null

for path in "${REQUIRED_LOCAL[@]}"; do
  "$COLAB" upload -s "$SESSION" "$path" "$REMOTE_WORK/$(basename "$path")"
done
for path in "${OPTIONAL_LOCAL[@]}"; do
  if [ -f "$path" ]; then
    "$COLAB" upload -s "$SESSION" "$path" "$REMOTE_WORK/$(basename "$path")"
  fi
done

if [ -n "$SHARD_DIR" ] && [ -d "$SHARD_DIR" ]; then
  echo "[MATRIX] Uploading shards from $SHARD_DIR -> $REMOTE_SHARDS/ (public_only=$PUBLIC_ONLY)..."
  for shard in "$SHARD_DIR"/*; do
    if [ -f "$shard" ]; then
      if [ "$PUBLIC_ONLY" -eq 1 ] && [[ "$(basename "$shard")" == *RESEARCH_LOCAL_ONLY* ]]; then
        echo "REFUSED: --public-only blocked RESEARCH_LOCAL_ONLY shard: $shard" >&2
        exit 3
      fi
      "$COLAB" upload -s "$SESSION" "$shard" "$REMOTE_SHARDS/$(basename "$shard")"
    fi
  done
elif [ -n "$SHARD_DIR" ]; then
  echo "[MATRIX] Using remote/Drive shard path: $SHARD_DIR"
  REMOTE_SHARDS="$SHARD_DIR"
fi

# ---------------------------------------------------------------------------
# 3/4 Execute stages with per-stage Drive sync + local download + SHA-256
# ---------------------------------------------------------------------------
echo "[MATRIX] 3/4 Running stages: ${STAGES[*]}..."
for stage in "${STAGES[@]}"; do
  echo "[MATRIX] === Stage $stage (ETA $(stage_eta "$stage")) ==="
  REMOTE_CMD="$(stage_remote_cmd "$stage" "$BATCH_SIZE")"
  "$COLAB" ssh -s "$SESSION" --force -- "set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
mkdir -p '$REMOTE_WORK' '$REMOTE_OUT' '$REMOTE_SHARDS' '$DRIVE_DIR/checkpoints'
python3 -c 'import soundfile, scipy' 2>/dev/null || pip install -q soundfile scipy
$REMOTE_CMD
" </dev/null 2>&1 | tee -a "$LOG_LOCAL"

  if [ "$stage" = "C0" ]; then
    "$COLAB" download -s "$SESSION" "$REMOTE_SHARDS/manifest.json" "$DOWNLOADS_DIR/manifest.json" || true
    "$COLAB" download -s "$SESSION" "$REMOTE_WORK/speech_manifest.jsonl" "$DOWNLOADS_DIR/speech_manifest.jsonl" || true
    continue
  fi

  for art in $(stage_artifacts "$stage"); do
    echo "[MATRIX] Downloading $art + $art.sha256 -> $DOWNLOADS_DIR/"
    "$COLAB" download -s "$SESSION" "$REMOTE_OUT/$art" "$DOWNLOADS_DIR/$art"
    "$COLAB" download -s "$SESSION" "$REMOTE_OUT/$art.sha256" "$DOWNLOADS_DIR/$art.sha256"
    verify_local_sha256 "$DOWNLOADS_DIR" "$art.sha256"
  done
done

echo "[MATRIX] 4/4 COMPLETE! Verified artifacts saved to $DOWNLOADS_DIR"
