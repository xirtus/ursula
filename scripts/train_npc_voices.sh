#!/usr/bin/env bash
# Train the talking voices for a game's people, from nothing to a checked cast.
#
#   bash scripts/train_npc_voices.sh            # everything; run it again to carry on
#   STAGES="fetch align" bash scripts/...       # only some steps
#   REHEARSE=1 bash scripts/...                 # tiny run that proves each step works
#
# Works on a Mac with Apple silicon (free, slower) and on any Linux box with an NVIDIA
# card. Uses only VCTK and LibriTTS-R, both CC BY 4.0, so the voices may go into a game
# that is sold as long as cast/CREDITS.md goes with it. Nothing is uploaded or published.
# Everything lands in WORK; finished steps are skipped the next time.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$HOME/ursula-npc-voices}"
STAGES="${STAGES:-setup fetch speaker align prosody flow cast say check export}"
VOICES="${VOICES:-48}"
PER_SPEAKER="${PER_SPEAKER:-80}"
PER_SOURCE="${PER_SOURCE:-9000}"
SPEAKER_STEPS="${SPEAKER_STEPS:-6000}"
SPEAKER_BATCH="${SPEAKER_BATCH:-64}"
PROSODY_STEPS="${PROSODY_STEPS:-15000}"
FLOW_STEPS="${FLOW_STEPS:-80000}"
FLOW_BATCH="${FLOW_BATCH:-16}"
VOCODER_STEPS="${VOCODER_STEPS:-20000}"
VOCODER_BIN="${VOCODER_BIN:-}"   # a 128-band VOXVOC02 file, if you have one: better sound
WHISPER="${WHISPER:-medium.en}"
JOBS="${JOBS:-$(python3 -c 'import os; print(max(1, (os.cpu_count() or 2) - 2))')}"
if [ "${REHEARSE:-0}" = 1 ]; then
  VOICES=6 PER_SPEAKER=6 PER_SOURCE=120 SPEAKER_STEPS=30 PROSODY_STEPS=30 FLOW_STEPS=30 SPEAKER_BATCH=8 FLOW_BATCH=2 VOCODER_STEPS=20 WHISPER=tiny.en
  WORK="$WORK-rehearsal"
fi
MIN_CLIPS="${MIN_CLIPS:-$((PER_SPEAKER / 4 > 3 ? PER_SPEAKER / 4 : 3))}"

mkdir -p "$WORK/done" "$WORK/logs" "$WORK/models"
export PYTORCH_ENABLE_MPS_FALLBACK=1
PY="$WORK/venv/bin/python3"
BF16=""

step() { # step <name> <function>
  case " $STAGES " in *" $1 "*) ;; *) return 0 ;; esac
  if [ -f "$WORK/done/$1" ]; then echo "[voices] $1: done before"; return 0; fi
  echo "[voices] $1 started $(date '+%H:%M')"
  # Not in an `if`, so that the first failing command inside stops the run.
  "$2" 2>&1 | tee "$WORK/logs/$1.log"
  date > "$WORK/done/$1"
}

do_setup() {
  python3 -m venv "$WORK/venv"
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q numpy torch torchaudio soundfile datasets huggingface_hub pyarrow pocketsphinx faster-whisper
}
do_fetch() {
  "$PY" "$ROOT/scripts/colab_fetch_cinema_speech.py" --out-root "$WORK/speech" --public-only --skip-archive \
    --sources vctk,libritts_r --max-clips-per-source "$PER_SOURCE" --max-clips-per-speaker "$PER_SPEAKER"
}
do_speaker() {
  "$PY" "$ROOT/python/train_ursula_uni_speech_cuda.py" --mode speaker $BF16 \
    --speech-manifest "$WORK/speech/speech_manifest.jsonl" \
    --steps "$SPEAKER_STEPS" --batch-size "$SPEAKER_BATCH" --crop-frames 300 --out-dir "$WORK/models" --out-name speaker.bin
}
do_align() {
  "$PY" "$ROOT/scripts/npc_voices.py" split --manifest "$WORK/speech/speech_manifest.jsonl" --parts "$JOBS" --out "$WORK/align"
  local pids=() bad=0
  for part in "$WORK"/align/part-*.jsonl; do
    n="$(basename "$part" .jsonl)"
    OMP_NUM_THREADS=1 "$PY" "$ROOT/scripts/align_and_embed_corpus.py" --in-manifest "$part" --out-manifest "$WORK/align/done-$n.jsonl" \
      --cache-dir "$WORK/align/npz-$n" --aligner sphinx --speaker-bin "$WORK/models/speaker.bin" --device cpu --skip-failed \
      > "$WORK/logs/align-$n.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
  [ "$bad" = 0 ] || { echo "an align part failed, see $WORK/logs/align-*.log"; return 1; }
  "$PY" "$ROOT/scripts/npc_voices.py" join --parts "$WORK/align" --out "$WORK/speech"
}
do_prosody() {
  "$PY" "$ROOT/python/train_ursula_uni_speech_cuda.py" --mode speech --tokens phone --speech-manifest "$WORK/speech/train.jsonl" \
    --steps "$PROSODY_STEPS" --batch-size 32 --out-dir "$WORK/models" --out-name prosody.bin
}
do_flow() {
  local more=()
  [ -f "$WORK/flow/speech_flow_128.pt" ] && more+=(--resume-ckpt "$WORK/flow/speech_flow_128.pt")
  if [ -n "$VOCODER_BIN" ]; then more+=(--vocoder-bin "$VOCODER_BIN"); else more+=(--fit-wavehax-steps "$VOCODER_STEPS"); fi
  "$PY" "$ROOT/scripts/train_speech_flow_128_overfit.py" --aligned-manifest "$WORK/speech/train.jsonl" --eval-manifest "$WORK/speech/val.jsonl" \
    --out-dir "$WORK/flow" --steps "$FLOW_STEPS" --batch-size "$FLOW_BATCH" --max-crop-frames 400 --warmup-steps 1000 --ema-decay 0.999 \
    --d-model 384 --n-heads 6 --ff-dim 1536 --n-layers 8 --save-every 1000 --log-every 200 $BF16 ${more[@]+"${more[@]}"}
}
do_cast() { "$PY" "$ROOT/scripts/npc_voices.py" cast --manifest "$WORK/speech/train.jsonl" --out "$WORK/cast" --count "$VOICES" --min-clips "$MIN_CLIPS"; }
do_say() {
  local v=(--wavehax-ckpt "$WORK/flow/causal_wavehax_128.pt")
  [ -n "$VOCODER_BIN" ] && v=(--vocoder-bin "$VOCODER_BIN")
  "$PY" "$ROOT/scripts/npc_voices.py" say --cast "$WORK/cast/npc_voices.json" --prosody-bin "$WORK/models/prosody.bin" \
    --flow-ckpt "$WORK/flow/speech_flow_128.pt" "${v[@]}" --out "$WORK/takes"
}
do_check() {
  # Voices that fail are listed, not hidden, and don't stop the export.
  "$PY" "$ROOT/scripts/npc_voices.py" check --cast "$WORK/cast/npc_voices.json" --takes "$WORK/takes" \
    --speaker-bin "$WORK/models/speaker.bin" --whisper "$WHISPER" --out "$WORK/cast/check.json" || echo "Some voices need more work: $WORK/cast/check.json"
}
do_export() { "$PY" "$ROOT/scripts/export_spkflow1.py" --ckpt "$WORK/flow/speech_flow_128.pt" --out "$WORK/models/flow.bin"; }

step setup do_setup
[ -x "$PY" ] || PY=python3
if "$PY" -c 'import torch,sys; sys.exit(not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()))' 2>/dev/null; then BF16="--bf16"; fi
step fetch do_fetch
step speaker do_speaker
step align do_align
step prosody do_prosody
step flow do_flow
step cast do_cast
step say do_say
step check do_check
step export do_export
[ -f "$WORK/done/check" ] && echo "[voices] finished. Listen in $WORK/takes; the verdict on each voice is in $WORK/cast/check.json" || true
