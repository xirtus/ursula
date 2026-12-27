#!/usr/bin/env python3
"""WER-Gated Acoustic Distillation Filter for Ursula.

Implements the automated WER + Acoustic Quality Gate modeled on NeuTTS Mini 1's
high-purity English distillation recipe:

1. Exact normalized Word Error Rate (``compute_wer``) using Wagner-Fischer DP
   with lowercase normalization, punctuation stripping, whitespace collapsing,
   and apostrophe preservation inside contractions.
2. Pure-stdlib acoustic quality measurement (``measure_wav_quality``) supporting
   PCM 8/16/24/32-bit and IEEE float32 WAV files (including WAVE_FORMAT_EXTENSIBLE),
   computing ``duration_s``, ``rms_db``, ``peak``, ``clip_ratio``, ``zcr``, and
   ``sil_ratio`` (20 ms frame RMS < 0.003).
3. Manifest filter (``filter_manifest_for_distill``) accepting precomputed
   ``asr_text`` or running lazy Whisper ASR (``faster_whisper -> transformers``
   fallback matching the CUDA 13 safety pattern in ``colab_fetch_cinema_speech.py``),
   writing an accepted high-purity JSONL subset and a full JSON audit report.

Stdlib-only at import time: ``torch``, ``faster_whisper``, and ``transformers``
are lazy-imported only when ASR transcription is actually needed.
"""

from __future__ import annotations

import argparse
import array
from collections import Counter
import json
import math
from pathlib import Path
import re
import struct
import sys
import tempfile
from typing import Any, Callable, Sequence
import wave

# Default gate thresholds
DEFAULT_MAX_WER = 0.05
DEFAULT_MIN_DUR_S = 1.0
DEFAULT_MAX_DUR_S = 15.0
DEFAULT_MIN_RMS_DB = -36.0
DEFAULT_MAX_RMS_DB = -6.0
DEFAULT_MAX_CLIP_RATIO = 0.005
DEFAULT_MAX_SIL_RATIO = 0.60

# Acoustic metric constants
SILENCE_FRAME_RMS_THRESHOLD = 0.003
SILENCE_FRAME_DURATION_S = 0.020
CLIP_SAMPLE_THRESHOLD = 0.999
MIN_RMS_FLOOR = 1e-12
MIN_RMS_DB = -120.0

# WAVE_FORMAT_EXTENSIBLE IEEE float GUID
_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = (
    b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
)

VALID_WHISPER_BACKENDS: tuple[str, ...] = ("auto", "faster_whisper", "transformers")

_APOSTROPHE_TRANSLATION = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u02bc": "'",
    "\u2032": "'",
})
_NON_WORD_OR_APOS_RE = re.compile(r"[^a-z0-9'\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Exact Normalized Word Error Rate (Wagner-Fischer DP)
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> list[str]:
    """Lowercase, strip punctuation, collapse spaces, keep internal apostrophes."""
    if not text:
        return []
    cleaned = str(text).translate(_APOSTROPHE_TRANSLATION).lower()
    cleaned = _NON_WORD_OR_APOS_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return []
    tokens: list[str] = []
    for tok in cleaned.split(" "):
        stripped = tok.strip("'")
        if stripped:
            tokens.append(stripped)
    return tokens


def compute_wer(ref_text: str, hyp_text: str) -> tuple[float, int, int, int, int]:
    """Compute exact normalized WER via Wagner-Fischer DP.

    Returns ``(wer, subs, dels, ins, ref_words)``.
    Empty reference edge cases return without divide-by-zero:
      - empty ref & empty hyp -> ``(0.0, 0, 0, 0, 0)``
      - empty ref & non-empty hyp -> ``(1.0, 0, 0, len(hyp_tokens), 0)``
    """
    ref = normalize_text(ref_text)
    hyp = normalize_text(hyp_text)
    n = len(ref)
    m = len(hyp)

    if n == 0:
        if m == 0:
            return (0.0, 0, 0, 0, 0)
        return (1.0, 0, 0, m, 0)
    if m == 0:
        return (1.0, 0, n, 0, n)

    # DP table storing minimum edit distance; backpointer table for (S, D, I).
    # Backpointer codes: 0=match, 1=sub, 2=del, 3=ins
    dp: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]
    bp: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bp[i][0] = 2  # deletion
    for j in range(1, m + 1):
        dp[0][j] = j
        bp[0][j] = 3  # insertion

    for i in range(1, n + 1):
        r_tok = ref[i - 1]
        prev_row = dp[i - 1]
        cur_row = dp[i]
        cur_bp = bp[i]
        for j in range(1, m + 1):
            if r_tok == hyp[j - 1]:
                best_cost = prev_row[j - 1]
                best_op = 0  # match
            else:
                best_cost = prev_row[j - 1] + 1
                best_op = 1  # substitution

            del_cost = prev_row[j] + 1
            if del_cost < best_cost:
                best_cost = del_cost
                best_op = 2  # deletion

            ins_cost = cur_row[j - 1] + 1
            if ins_cost < best_cost:
                best_cost = ins_cost
                best_op = 3  # insertion

            cur_row[j] = best_cost
            cur_bp[j] = best_op

    subs = 0
    dels = 0
    ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = bp[i][j]
        if op == 0:
            i -= 1
            j -= 1
        elif op == 1:
            subs += 1
            i -= 1
            j -= 1
        elif op == 2:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    wer = float(subs + dels + ins) / float(n)
    return (wer, subs, dels, ins, n)


# ---------------------------------------------------------------------------
# Pure-Stdlib WAV Reader & Acoustic Quality Gate
# ---------------------------------------------------------------------------
def read_wav_mono_f32(path: str | Path) -> tuple[list[float], int, int]:
    """Read PCM 8/16/24/32-bit or IEEE float32 WAV into mono floats in [-1, 1].

    Returns ``(mono_samples, sample_rate, channels)``.
    """
    wpath = Path(path)
    with wpath.open("rb") as f:
        riff = f.read(12)
        if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"Not a RIFF/WAVE file: {wpath}")
        fmt_tag = 1
        channels = 1
        sr = 16000
        bits = 16
        block_align = 2
        subfmt: bytes | None = None
        data = b""
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            cid, csize = struct.unpack("<4sI", hdr)
            payload = f.read(csize)
            if csize & 1:
                f.read(1)
            if cid == b"fmt " and len(payload) >= 16:
                fmt_tag, channels, sr, _br, block_align, bits = struct.unpack(
                    "<HHIIHH", payload[:16]
                )
                if fmt_tag == 0xFFFE and len(payload) >= 40:
                    subfmt = payload[24:40]
            elif cid == b"data":
                data = payload

    is_float = fmt_tag == 3 or (subfmt == _KSDATAFORMAT_SUBTYPE_IEEE_FLOAT)
    if channels <= 0 or sr <= 0 or block_align <= 0:
        raise ValueError(f"Invalid WAV format header (sr={sr}, ch={channels}, align={block_align}): {wpath}")
    if not data:
        return [], sr, channels

    n_frames = len(data) // block_align
    mono = [0.0] * n_frames

    if is_float and bits == 32:
        vals = array.array("f")
        vals.frombytes(data[: n_frames * channels * 4])
        if sys.byteorder != "little":
            vals.byteswap()
        if channels == 1:
            mono = list(vals)
        else:
            inv_ch = 1.0 / float(channels)
            for i in range(n_frames):
                base = i * channels
                mono[i] = sum(vals[base : base + channels]) * inv_ch
    elif bits == 16:
        vals = array.array("h")
        vals.frombytes(data[: n_frames * channels * 2])
        if sys.byteorder != "little":
            vals.byteswap()
        inv = 1.0 / 32768.0
        if channels == 1:
            mono = [v * inv for v in vals]
        else:
            scale = inv / float(channels)
            for i in range(n_frames):
                base = i * channels
                mono[i] = sum(vals[base : base + channels]) * scale
    elif bits == 24:
        stride = channels * 3
        inv = 1.0 / 8388608.0
        scale = inv / float(channels)
        for i in range(n_frames):
            acc = 0.0
            base = i * stride
            for ch in range(channels):
                off = base + ch * 3
                v = data[off] | (data[off + 1] << 8) | (data[off + 2] << 16)
                if v & 0x800000:
                    v -= 0x1000000
                acc += v
            mono[i] = acc * scale
    elif bits == 32:
        vals = array.array("i")
        vals.frombytes(data[: n_frames * channels * 4])
        if sys.byteorder != "little":
            vals.byteswap()
        inv = 1.0 / 2147483648.0
        if channels == 1:
            mono = [v * inv for v in vals]
        else:
            scale = inv / float(channels)
            for i in range(n_frames):
                base = i * channels
                mono[i] = sum(vals[base : base + channels]) * scale
    elif bits == 8:
        scale = 1.0 / (128.0 * float(channels))
        for i in range(n_frames):
            base = i * channels
            mono[i] = (sum(data[base : base + channels]) - 128.0 * channels) * scale
    else:
        raise ValueError(f"Unsupported WAV format (tag={fmt_tag}, bits={bits}): {wpath}")

    return mono, sr, channels


def measure_wav_quality(
    wav_path: str | Path,
    *,
    sil_rms_threshold: float = SILENCE_FRAME_RMS_THRESHOLD,
    frame_duration_s: float = SILENCE_FRAME_DURATION_S,
    clip_threshold: float = CLIP_SAMPLE_THRESHOLD,
) -> dict[str, Any]:
    """Measure acoustic quality metrics on a WAV file using pure stdlib."""
    samples, sr, channels = read_wav_mono_f32(wav_path)
    n = len(samples)
    if n == 0 or sr <= 0:
        return {
            "sample_rate": int(sr),
            "channels": int(channels),
            "num_frames": 0,
            "duration_s": 0.0,
            "rms_db": MIN_RMS_DB,
            "peak": 0.0,
            "clip_ratio": 0.0,
            "zcr": 0.0,
            "sil_ratio": 1.0,
        }

    sum_sq = 0.0
    peak = 0.0
    clipped = 0
    zero_crossings = 0
    prev = samples[0]
    for i, x in enumerate(samples):
        if not math.isfinite(x):
            x = 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)
        ax = abs(x)
        sum_sq += x * x
        if ax > peak:
            peak = ax
        if ax >= clip_threshold:
            clipped += 1
        if i > 0:
            if (prev >= 0.0 and x < 0.0) or (prev < 0.0 and x >= 0.0):
                zero_crossings += 1
        prev = x

    rms = math.sqrt(sum_sq / float(n))
    rms_db = MIN_RMS_DB if rms <= MIN_RMS_FLOOR else max(MIN_RMS_DB, 20.0 * math.log10(rms))
    clip_ratio = float(clipped) / float(n)
    zcr = float(zero_crossings) / float(max(n - 1, 1))
    duration_s = float(n) / float(sr)

    frame_len = max(1, int(round(sr * frame_duration_s)))
    n_frames = 0
    silent_frames = 0
    for start in range(0, n, frame_len):
        chunk = samples[start : start + frame_len]
        if not chunk:
            continue
        frame_sq = 0.0
        for x in chunk:
            if not math.isfinite(x):
                x = 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)
            frame_sq += x * x
        frame_rms = math.sqrt(frame_sq / float(len(chunk)))
        n_frames += 1
        if frame_rms < sil_rms_threshold:
            silent_frames += 1
    sil_ratio = float(silent_frames) / float(max(n_frames, 1))

    return {
        "sample_rate": int(sr),
        "channels": int(channels),
        "num_frames": n,
        "duration_s": round(duration_s, 6),
        "rms_db": round(rms_db, 4),
        "peak": round(peak, 6),
        "clip_ratio": round(clip_ratio, 6),
        "zcr": round(zcr, 6),
        "sil_ratio": round(sil_ratio, 6),
    }


def evaluate_acoustic_gate(
    metrics: dict[str, Any],
    *,
    min_dur_s: float = DEFAULT_MIN_DUR_S,
    max_dur_s: float = DEFAULT_MAX_DUR_S,
    min_rms_db: float = DEFAULT_MIN_RMS_DB,
    max_rms_db: float = DEFAULT_MAX_RMS_DB,
    max_clip_ratio: float = DEFAULT_MAX_CLIP_RATIO,
    max_sil_ratio: float = DEFAULT_MAX_SIL_RATIO,
) -> list[str]:
    """Return list of acoustic rejection reason codes (empty means accepted)."""
    reasons: list[str] = []
    dur = float(metrics["duration_s"])
    rms_db = float(metrics["rms_db"])
    clip_ratio = float(metrics["clip_ratio"])
    sil_ratio = float(metrics["sil_ratio"])

    if dur < min_dur_s:
        reasons.append("too_short")
    if dur > max_dur_s:
        reasons.append("too_long")
    if rms_db < min_rms_db:
        reasons.append("too_quiet")
    if rms_db > max_rms_db:
        reasons.append("too_loud")
    if clip_ratio > max_clip_ratio:
        reasons.append("clipped")
    if sil_ratio > max_sil_ratio:
        reasons.append("too_silent")
    return reasons


# ---------------------------------------------------------------------------
# Lazy Whisper Backend (CUDA 13 safe fallback matching colab_fetch_cinema_speech.py)
# ---------------------------------------------------------------------------
def _detect_cuda_available() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _whisper_backend_candidates(
    whisper_backend: str = "auto",
    *,
    cuda_available: bool = False,
) -> list[tuple[str, str]]:
    """Return ordered ``(backend, device)`` attempts with GPU->CPU fallback."""
    mode = (whisper_backend or "auto").strip().lower()
    if mode not in VALID_WHISPER_BACKENDS:
        raise ValueError(
            f"Invalid whisper_backend {whisper_backend!r}; expected one of {', '.join(VALID_WHISPER_BACKENDS)}"
        )
    if mode == "transformers":
        return [("transformers", "cuda"), ("transformers", "cpu")] if cuda_available else [("transformers", "cpu")]
    if mode == "faster_whisper":
        return [("faster_whisper", "cuda"), ("faster_whisper", "cpu")] if cuda_available else [("faster_whisper", "cpu")]
    # auto: prefer faster_whisper on GPU, then PyTorch transformers GPU->CPU
    # (avoids cuDNN crashes on CUDA 13), then faster_whisper CPU as final fallback.
    if cuda_available:
        return [
            ("faster_whisper", "cuda"),
            ("transformers", "cuda"),
            ("transformers", "cpu"),
            ("faster_whisper", "cpu"),
        ]
    return [("faster_whisper", "cpu"), ("transformers", "cpu")]


def _build_whisper_backend(
    backend_name: str,
    model_name: str,
    *,
    device: str,
) -> Callable[[str], str]:
    """Instantiate one concrete Whisper backend on ``device`` (``'cuda'`` or ``'cpu'``)."""
    english_only = model_name.endswith(".en")
    if backend_name == "faster_whisper":
        from faster_whisper import WhisperModel  # type: ignore

        compute_type = "float16" if device == "cuda" else "int8"
        model = WhisperModel(model_name, device=device, compute_type=compute_type)

        def _tx_faster(audio_path: str) -> str:
            kwargs: dict[str, Any] = {"beam_size": 1, "vad_filter": False}
            if english_only:
                kwargs["language"] = "en"
            segments, _info = model.transcribe(audio_path, **kwargs)
            return " ".join(str(seg.text or "").strip() for seg in segments if str(seg.text or "").strip())

        return _tx_faster

    if backend_name == "transformers":
        from transformers import pipeline  # type: ignore

        hf_model = model_name if "/" in model_name else f"openai/whisper-{model_name}"
        device_idx = 0 if device == "cuda" else -1
        pipe = pipeline("automatic-speech-recognition", model=hf_model, device=device_idx)

        def _tx_transformers(audio_path: str) -> str:
            out = pipe(audio_path)
            if isinstance(out, dict):
                return " ".join(str(out.get("text") or "").split())
            return " ".join(str(out or "").split())

        return _tx_transformers

    raise ValueError(f"Unknown Whisper backend: {backend_name!r}")


def _load_next_whisper_candidate(
    model_name: str,
    candidates: Sequence[tuple[str, str]],
    start_index: int,
    unavailable_packages: set[str],
    *,
    warn_on_none: bool = False,
) -> tuple[str | None, str | None, Callable[[str], str] | None, int]:
    """Try loading Whisper candidates starting at ``start_index``."""
    idx = start_index
    saw_non_import_error = False
    while idx < len(candidates):
        backend_name, device = candidates[idx]
        idx += 1
        if backend_name in unavailable_packages:
            continue
        try:
            tx_fn = _build_whisper_backend(backend_name, model_name, device=device)
            return backend_name, device, tx_fn, idx
        except ImportError:
            unavailable_packages.add(backend_name)
            continue
        except Exception as exc:
            saw_non_import_error = True
            print(
                f"[WER-FILTER][WARN] {backend_name} ({device}) failed to load ({model_name}): {exc}",
                file=sys.stderr,
            )

    if warn_on_none and not saw_non_import_error:
        print(
            "[WER-FILTER][WARN] Neither faster_whisper nor transformers is installed; "
            "clips without precomputed asr_text will be rejected. "
            "Install one with: pip install faster-whisper transformers",
            file=sys.stderr,
        )
    return None, None, None, idx


# ---------------------------------------------------------------------------
# Summary Statistics Helpers
# ---------------------------------------------------------------------------
def _percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile (matches ``numpy.percentile``)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - float(lo)
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _mean(values: Sequence[float]) -> float:
    return float(sum(values)) / float(len(values)) if values else 0.0


def _resolve_wav_path(rec: dict[str, Any], manifest_dir: Path) -> Path | None:
    raw = rec.get("path") or rec.get("wav_path") or rec.get("audio_path")
    if not raw or not str(raw).strip():
        return None
    p = Path(str(raw))
    if p.is_file():
        return p
    if not p.is_absolute():
        rel = manifest_dir / p
        if rel.is_file():
            return rel
    return p


# ---------------------------------------------------------------------------
# Manifest Filter Pipeline
# ---------------------------------------------------------------------------
def filter_manifest_for_distill(
    in_manifest: str | Path,
    out_manifest: str | Path,
    out_report: str | Path | None = None,
    *,
    max_wer: float = DEFAULT_MAX_WER,
    min_dur_s: float = DEFAULT_MIN_DUR_S,
    max_dur_s: float = DEFAULT_MAX_DUR_S,
    min_rms_db: float = DEFAULT_MIN_RMS_DB,
    max_rms_db: float = DEFAULT_MAX_RMS_DB,
    max_clip_ratio: float = DEFAULT_MAX_CLIP_RATIO,
    max_sil_ratio: float = DEFAULT_MAX_SIL_RATIO,
    whisper_model: str = "small.en",
    whisper_backend: str = "auto",
    enable_whisper: bool = True,
    transcriber: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Filter a JSONL speech manifest by acoustic quality + normalized WER."""
    in_path = Path(in_manifest)
    out_path = Path(out_manifest)
    report_path = Path(out_report) if out_report is not None else None
    manifest_dir = in_path.parent

    if not in_path.is_file():
        raise FileNotFoundError(f"Input manifest not found: {in_path}")

    records: list[dict[str, Any]] = []
    invalid_json_lines = 0
    for raw in in_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            invalid_json_lines += 1
            continue
        if isinstance(obj, dict):
            records.append(obj)
        else:
            invalid_json_lines += 1

    # Lazy Whisper state (only initialized if a clip needs ASR after acoustics pass)
    whisper_attempted = False
    whisper_candidates: list[tuple[str, str]] = []
    unavailable_packages: set[str] = set()
    next_cand_idx = 0
    active_backend: str | None = None
    active_device: str | None = None
    tx_fn: Callable[[str], str] | None = None
    backend_verified = False
    used_backends: set[str] = set()
    allow_runtime_fallback = False
    logged_errors: set[str] = set()

    def _ensure_transcriber() -> Callable[[str], str] | None:
        nonlocal whisper_attempted, whisper_candidates, next_cand_idx
        nonlocal active_backend, active_device, tx_fn, allow_runtime_fallback
        if tx_fn is not None:
            return tx_fn
        if whisper_attempted:
            return None
        whisper_attempted = True
        if transcriber is not None:
            active_backend = "injected"
            active_device = "custom"
            tx_fn = transcriber
            allow_runtime_fallback = False
            return tx_fn
        if not enable_whisper:
            return None
        whisper_candidates = _whisper_backend_candidates(
            whisper_backend, cuda_available=_detect_cuda_available()
        )
        active_backend, active_device, tx_fn, next_cand_idx = _load_next_whisper_candidate(
            whisper_model,
            whisper_candidates,
            0,
            unavailable_packages,
            warn_on_none=True,
        )
        allow_runtime_fallback = True
        return tx_fn

    def _run_asr(wav_path: Path) -> str:
        nonlocal active_backend, active_device, tx_fn, next_cand_idx, backend_verified
        fn = _ensure_transcriber()
        if fn is None:
            return ""
        while True:
            try:
                hyp = " ".join(str(fn(str(wav_path)) or "").split())
                backend_verified = True
                if active_backend:
                    used_backends.add(active_backend)
                return hyp
            except Exception as exc:
                err_key = f"{active_backend}:{active_device}:{type(exc).__name__}:{exc}"
                if err_key not in logged_errors:
                    logged_errors.add(err_key)
                    print(
                        f"[WER-FILTER][WARN] {active_backend} ({active_device}) failed on "
                        f"'{wav_path.name}': {exc}",
                        file=sys.stderr,
                    )
                if allow_runtime_fallback and not backend_verified and next_cand_idx < len(whisper_candidates):
                    prev_b, prev_d = active_backend, active_device
                    fb_b, fb_d, fb_fn, next_cand_idx = _load_next_whisper_candidate(
                        whisper_model,
                        whisper_candidates,
                        next_cand_idx,
                        unavailable_packages,
                        warn_on_none=False,
                    )
                    if fb_fn is not None:
                        print(
                            f"[WER-FILTER] Falling back from {prev_b} ({prev_d}) "
                            f"to {fb_b} ({fb_d}) for model={whisper_model}",
                            file=sys.stderr,
                        )
                        active_backend, active_device, tx_fn, fn = fb_b, fb_d, fb_fn, fb_fn
                        continue
                return ""

    accepted_records: list[dict[str, Any]] = []
    reject_reasons: Counter[str] = Counter()
    all_wers: list[float] = []
    accepted_wers: list[float] = []
    by_source_state: dict[str, dict[str, Any]] = {}

    def _source_bucket(name: str) -> dict[str, Any]:
        bucket = by_source_state.get(name)
        if bucket is None:
            bucket = {
                "total": 0,
                "accepted": 0,
                "rejected": 0,
                "wers": [],
                "accepted_wers": [],
                "reject_reasons": Counter(),
            }
            by_source_state[name] = bucket
        return bucket

    for rec in records:
        source = str(rec.get("source_dataset") or rec.get("source") or "unknown").strip() or "unknown"
        bucket = _source_bucket(source)
        bucket["total"] += 1

        row_reasons: list[str] = []
        wav_path = _resolve_wav_path(rec, manifest_dir)
        metrics: dict[str, Any] | None = None

        if wav_path is None or not wav_path.is_file():
            row_reasons.append("missing_audio")
        else:
            try:
                metrics = measure_wav_quality(wav_path)
            except Exception:
                row_reasons.append("bad_wav")
            else:
                row_reasons.extend(
                    evaluate_acoustic_gate(
                        metrics,
                        min_dur_s=min_dur_s,
                        max_dur_s=max_dur_s,
                        min_rms_db=min_rms_db,
                        max_rms_db=max_rms_db,
                        max_clip_ratio=max_clip_ratio,
                        max_sil_ratio=max_sil_ratio,
                    )
                )

        ref_text = str(rec.get("text") if rec.get("text") is not None else rec.get("ref_text") or "").strip()
        if not ref_text:
            row_reasons.append("missing_ref_text")

        precomputed_asr = rec.get("asr_text")
        if precomputed_asr is not None and str(precomputed_asr).strip():
            asr_text = " ".join(str(precomputed_asr).split())
            used_backends.add("precomputed")
        elif not row_reasons and wav_path is not None:
            # Only pay for Whisper inference on acoustically valid clips with ref_text.
            asr_text = _run_asr(wav_path)
        else:
            asr_text = ""

        wer_tuple: tuple[float, int, int, int, int] | None = None
        if ref_text and asr_text:
            wer_tuple = compute_wer(ref_text, asr_text)
            wer_val = wer_tuple[0]
            all_wers.append(wer_val)
            bucket["wers"].append(wer_val)
            if wer_val > max_wer:
                row_reasons.append("high_wer")
        elif not row_reasons:
            row_reasons.append("missing_asr_text")

        if row_reasons:
            bucket["rejected"] += 1
            for reason in row_reasons:
                reject_reasons[reason] += 1
                bucket["reject_reasons"][reason] += 1
            continue

        assert wer_tuple is not None and metrics is not None
        wer_val, subs, dels, ins, ref_words = wer_tuple
        accepted_wers.append(wer_val)
        bucket["accepted"] += 1
        bucket["accepted_wers"].append(wer_val)

        out_rec = dict(rec)
        out_rec["asr_text"] = asr_text
        out_rec["wer"] = round(wer_val, 6)
        out_rec["wer_subs"] = subs
        out_rec["wer_dels"] = dels
        out_rec["wer_ins"] = ins
        out_rec["wer_ref_words"] = ref_words
        out_rec["acoustic_metrics"] = {
            "duration_s": metrics["duration_s"],
            "rms_db": metrics["rms_db"],
            "peak": metrics["peak"],
            "clip_ratio": metrics["clip_ratio"],
            "zcr": metrics["zcr"],
            "sil_ratio": metrics["sil_ratio"],
        }
        accepted_records.append(out_rec)

    # Atomic JSONL write
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for rec in accepted_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_out.replace(out_path)

    total = len(records)
    accepted = len(accepted_records)
    rejected = total - accepted
    by_source: dict[str, dict[str, Any]] = {}
    for src_name in sorted(by_source_state):
        b = by_source_state[src_name]
        b_total = int(b["total"])
        b_acc = int(b["accepted"])
        by_source[src_name] = {
            "total": b_total,
            "accepted": b_acc,
            "rejected": int(b["rejected"]),
            "accept_rate": round(float(b_acc) / float(b_total), 6) if b_total else 0.0,
            "mean_wer": round(_mean(b["wers"]), 6),
            "p95_wer": round(_percentile(b["wers"], 95.0), 6),
            "accepted_mean_wer": round(_mean(b["accepted_wers"]), 6),
            "reject_reasons": dict(sorted(b["reject_reasons"].items())),
        }

    report: dict[str, Any] = {
        "in_manifest": str(in_path),
        "out_manifest": str(out_path),
        "total": total,
        "invalid_json_lines": invalid_json_lines,
        "accepted": accepted,
        "rejected": rejected,
        "accept_rate": round(float(accepted) / float(total), 6) if total else 0.0,
        "reject_reasons": dict(sorted(reject_reasons.items())),
        "scored_wer_count": len(all_wers),
        "mean_wer": round(_mean(all_wers), 6),
        "p95_wer": round(_percentile(all_wers, 95.0), 6),
        "accepted_mean_wer": round(_mean(accepted_wers), 6),
        "accepted_p95_wer": round(_percentile(accepted_wers, 95.0), 6),
        "asr_backends_used": sorted(used_backends),
        "thresholds": {
            "max_wer": max_wer,
            "min_dur_s": min_dur_s,
            "max_dur_s": max_dur_s,
            "min_rms_db": min_rms_db,
            "max_rms_db": max_rms_db,
            "max_clip_ratio": max_clip_ratio,
            "max_sil_ratio": max_sil_ratio,
        },
        "by_source": by_source,
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_rep = report_path.with_suffix(report_path.suffix + ".tmp")
        with tmp_rep.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=False)
            f.write("\n")
        tmp_rep.replace(report_path)

    return report


# ---------------------------------------------------------------------------
# Self-Test Helpers
# ---------------------------------------------------------------------------
def _write_test_pcm16_wav(path: Path, samples: Sequence[float], sr: int = 16000) -> None:
    pcm = array.array("h", (max(-32768, min(32767, int(round(x * 32767.0)))) for x in samples))
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _synth_tone(duration_s: float, amp: float = 0.2, freq_hz: float = 220.0, sr: int = 16000) -> list[float]:
    n = int(round(duration_s * sr))
    step = 2.0 * math.pi * freq_hz / float(sr)
    return [amp * math.sin(i * step) for i in range(n)]


def run_self_test() -> int:
    """Verify synthetic good/bad WER + clean/clipped/silent WAVs end-to-end."""
    # 1. Exact WER checks
    w_eq, s, d, ins, n = compute_wer("Don't stop, it's great!", "don't stop it's great")
    assert (w_eq, s, d, ins, n) == (0.0, 0, 0, 0, 4), f"Expected exact match, got {(w_eq, s, d, ins, n)}"

    w_sub, s, d, ins, n = compute_wer("one two three four", "one too three four")
    assert abs(w_sub - 0.25) < 1e-9 and (s, d, ins, n) == (1, 0, 0, 4), f"Bad sub WER: {(w_sub, s, d, ins, n)}"

    w_emp, s, d, ins, n = compute_wer("", "")
    assert (w_emp, s, d, ins, n) == (0.0, 0, 0, 0, 0), f"Bad empty WER: {(w_emp, s, d, ins, n)}"

    w_ins_emp, s, d, ins, n = compute_wer("", "hallucinated words")
    assert w_ins_emp == 1.0 and (s, d, ins, n) == (0, 0, 2, 0), f"Bad empty-ref ins WER: {(w_ins_emp, s, d, ins, n)}"

    # 2. Synthetic WAV + manifest filtering
    with tempfile.TemporaryDirectory(prefix="wer_distill_selftest_") as td:
        root = Path(td)
        sr = 16000
        good_wav = root / "good.wav"
        bad_wer_wav = root / "bad_wer.wav"
        clipped_wav = root / "clipped.wav"
        silent_wav = root / "silent.wav"

        _write_test_pcm16_wav(good_wav, _synth_tone(2.0, amp=0.2, sr=sr), sr=sr)
        _write_test_pcm16_wav(bad_wer_wav, _synth_tone(2.0, amp=0.2, sr=sr), sr=sr)
        clipped = [max(-1.0, min(1.0, 2.0 * x)) for x in _synth_tone(2.0, amp=0.8, sr=sr)]
        _write_test_pcm16_wav(clipped_wav, clipped, sr=sr)
        _write_test_pcm16_wav(silent_wav, [0.0] * (2 * sr), sr=sr)

        in_m = root / "in.jsonl"
        out_m = root / "out.jsonl"
        out_r = root / "report.json"

        rows = [
            {
                "path": str(good_wav),
                "source_dataset": "vctk",
                "text": "The quick brown fox jumps over the lazy dog.",
                "asr_text": "the quick brown fox jumps over the lazy dog",
            },
            {
                "path": str(bad_wer_wav),
                "source_dataset": "vctk",
                "text": "We shouldn't leave the harbor tonight.",
                "asr_text": "we should leave a garden today",
            },
            {
                "path": str(clipped_wav),
                "source_dataset": "archive_otr",
                "text": "Clean transcript on clipped audio.",
                "asr_text": "Clean transcript on clipped audio.",
            },
            {
                "path": str(silent_wav),
                "source_dataset": "archive_otr",
                "text": "Clean transcript on silent audio.",
                "asr_text": "Clean transcript on silent audio.",
            },
        ]
        in_m.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        report = filter_manifest_for_distill(in_m, out_m, out_r)
        assert report["total"] == 4, f"Unexpected total: {report}"
        assert report["accepted"] == 1, f"Expected 1 accepted, got {report}"
        assert report["rejected"] == 3, f"Expected 3 rejected, got {report}"
        assert report["reject_reasons"].get("high_wer", 0) >= 1, f"Missing high_wer: {report}"
        assert report["reject_reasons"].get("clipped", 0) >= 1, f"Missing clipped: {report}"
        assert report["reject_reasons"].get("too_silent", 0) >= 1, f"Missing too_silent: {report}"
        assert report["reject_reasons"].get("too_quiet", 0) >= 1, f"Missing too_quiet: {report}"
        assert out_m.is_file() and out_r.is_file()
        accepted_lines = [ln for ln in out_m.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(accepted_lines) == 1

    print(
        f"[WER-FILTER][SELF-TEST] PASS total=4 accepted=1 rejected=3 "
        f"mean_wer={report['mean_wer']:.4f} p95_wer={report['p95_wer']:.4f} "
        f"reasons={report['reject_reasons']}"
    )
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="WER-gated acoustic quality filter for teacher-student speech distillation."
    )
    p.add_argument("--in-manifest", type=Path, help="Input speech manifest JSONL.")
    p.add_argument("--out-manifest", type=Path, help="Output accepted high-purity JSONL.")
    p.add_argument("--out-report", type=Path, default=None, help="Output audit report JSON.")
    p.add_argument("--max-wer", type=float, default=DEFAULT_MAX_WER, help=f"Maximum allowed WER (default: {DEFAULT_MAX_WER}).")
    p.add_argument("--min-dur-s", type=float, default=DEFAULT_MIN_DUR_S, help=f"Minimum clip duration in seconds (default: {DEFAULT_MIN_DUR_S}).")
    p.add_argument("--max-dur-s", type=float, default=DEFAULT_MAX_DUR_S, help=f"Maximum clip duration in seconds (default: {DEFAULT_MAX_DUR_S}).")
    p.add_argument("--min-rms-db", type=float, default=DEFAULT_MIN_RMS_DB, help=f"Minimum RMS level in dBFS (default: {DEFAULT_MIN_RMS_DB}).")
    p.add_argument("--max-rms-db", type=float, default=DEFAULT_MAX_RMS_DB, help=f"Maximum RMS level in dBFS (default: {DEFAULT_MAX_RMS_DB}).")
    p.add_argument("--max-clip-ratio", type=float, default=DEFAULT_MAX_CLIP_RATIO, help=f"Maximum fraction of clipped samples (default: {DEFAULT_MAX_CLIP_RATIO}).")
    p.add_argument("--max-sil-ratio", type=float, default=DEFAULT_MAX_SIL_RATIO, help=f"Maximum fraction of silent 20ms frames (default: {DEFAULT_MAX_SIL_RATIO}).")
    p.add_argument("--whisper-model", default="small.en", help="Whisper model name for lazy ASR fallback (default: small.en).")
    p.add_argument(
        "--whisper-backend",
        choices=VALID_WHISPER_BACKENDS,
        default="auto",
        help="Whisper ASR backend (auto falls back faster_whisper -> transformers, GPU -> CPU).",
    )
    p.add_argument("--no-whisper", action="store_true", help="Disable lazy Whisper fallback; require precomputed asr_text.")
    p.add_argument("--self-test", action="store_true", help="Run built-in synthetic verification suite and exit.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.in_manifest is None or args.out_manifest is None:
        parser.error("--in-manifest and --out-manifest are required unless --self-test is passed.")
    report = filter_manifest_for_distill(
        args.in_manifest,
        args.out_manifest,
        args.out_report,
        max_wer=args.max_wer,
        min_dur_s=args.min_dur_s,
        max_dur_s=args.max_dur_s,
        min_rms_db=args.min_rms_db,
        max_rms_db=args.max_rms_db,
        max_clip_ratio=args.max_clip_ratio,
        max_sil_ratio=args.max_sil_ratio,
        whisper_model=args.whisper_model,
        whisper_backend=args.whisper_backend,
        enable_whisper=not args.no_whisper,
    )
    print(
        f"[WER-FILTER] total={report['total']} accepted={report['accepted']} "
        f"rejected={report['rejected']} accept_rate={report['accept_rate']:.4f} "
        f"mean_wer={report['mean_wer']:.4f} p95_wer={report['p95_wer']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
