#!/usr/bin/env python3
"""Studio Close-Mic & De-Reverbed Suno Vocal Auto-Ingestor for VOXFLOW1 & VOXNSF01.

Takes any dry 48 kHz mono/stereo WAV recorded from STUDIO_RECORDING_PROMPT_SHEET.md
(or a cleaned, de-reverbed Suno vocal stem) and produces:
  1. Auto-sliced 48 kHz mono 24-bit WAV utterances split strictly on RMS/HF-VAD
     silence gaps (> 250 ms by default), aligned to exact HOP_LENGTH = 240 sample
     multiples so len(wav) == T * 240.
  2. Exact 200 Hz (5.0 ms) frame-aligned feature archives (.npz) per utterance:
       - 80-bin HTK Slaney log-Mel spectrogram [80, T] (imported from ./mel.py)
       - FFT-accelerated YIN F0(t) [T] (Hz; 0.0 for unvoiced, down to 45 Hz fry)
       - Crisp voicing mask uv_mask [T] (0/1), uv_target [T] (-1/+1), uv_prob [T]
       - Frame RMS, log_rms_db, and VOXFLOW1 log_energy_norm = (log_rms_db + 30)/20
       - 4-band sibilant / vocal-fry spectral centroid (Hz), energy envelope (dBFS),
         and relative power ratio [4, T]:
           [0] sh_2_4k    : 2000 – 4000 Hz   (/ʃ/ palatal sibilant)
           [1] s_4_10k    : 4000 – 10000 Hz  (/s/ alveolar sibilant)
           [2] fth_1p5_8k : 1500 – 8000 Hz   (/f, θ/ diffuse fricatives)
           [3] fry_80_250 :   80 – 250 Hz    (vocal fry / pre-voicing bar)
  3. Clean session_manifest.json with acoustic diagnostics and direct training hooks
     ready for train_flow_acoustic.py and train_nsf_hifigan.py.

Usage:
  ~/Library/Application\\ Support/MOSSlanding/venv/bin/python \\
    /Users/xmacbookm5/Projects/vox/neural/nsf_flow/ingest_mic_session.py \\
    --input /path/to/take_48k.wav \\
    --out-dir /tmp/mic_ingest_test \\
    --singer natalie_2
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import resample_poly
import torch

# Ensure sibling mel.py is importable regardless of current working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mel import (  # noqa: E402
    FMAX,
    FMIN,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    STFT_PAD,
    WIN_LENGTH,
    MelSpectrogram48k,
)

# ---------------------------------------------------------------------------
# Exact 200 Hz (5.0 ms) STFT & 4-Band Sibilant / Vocal-Fry Constants
# ---------------------------------------------------------------------------
FRAME_RATE_HZ = float(SAMPLE_RATE) / float(HOP_LENGTH)  # 200.0 Hz
FRAME_MS = 1000.0 / FRAME_RATE_HZ  # 5.0 ms

# Exact periodic Hann matching torch.hann_window(WIN_LENGTH, periodic=True)
_HANN_1024 = (
    0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WIN_LENGTH, dtype=np.float32) / float(WIN_LENGTH))
).astype(np.float32)
_HANN_1024_MEAN_SQ = float(np.mean(_HANN_1024.astype(np.float64) ** 2))
_HANN_1024_RMS = math.sqrt(_HANN_1024_MEAN_SQ)
_FREQS_1024 = np.fft.rfftfreq(N_FFT, d=1.0 / float(SAMPLE_RATE))

_LF_MASK = (_FREQS_1024 >= 60.0) & (_FREQS_1024 <= 1500.0)
_HF_VAD_MASK = (_FREQS_1024 >= 1500.0) & (_FREQS_1024 <= 12000.0)
_TOT_MASK = (_FREQS_1024 >= 60.0) & (_FREQS_1024 <= 18000.0)

# Ordered 4-band sibilant + vocal-fry specification
SIBILANT_BANDS: List[Tuple[str, float, float, str]] = [
    ("sh_2_4k", 2000.0, 4000.0, "palatal sibilant /sh/"),
    ("s_4_10k", 4000.0, 10000.0, "alveolar sibilant /s/"),
    ("fth_1p5_8k", 1500.0, 8000.0, "diffuse fricative /f, th/"),
    ("fry_80_250", 80.0, 250.0, "vocal-fry / pre-voicing bar"),
]
_BAND_MASKS = [(_FREQS_1024 >= lo) & (_FREQS_1024 <= hi) for _, lo, hi, _ in SIBILANT_BANDS]
_BAND_FREQS = [_FREQS_1024[m].astype(np.float64) for m in _BAND_MASKS]
_BAND_MIDPOINTS = [0.5 * (lo + hi) for _, lo, hi, _ in SIBILANT_BANDS]

# train_nsf_hifigan.py crop validity constants (exact parity)
NSF_CROP_FRAMES = 80
NSF_CROP_SAMPLES = NSF_CROP_FRAMES * HOP_LENGTH  # 19200 samples = 0.40 s
NSF_RMS_MIN = 10.0 ** (-45.0 / 20.0)
NSF_MAX_ZERO_RUN_FRAC = 0.05


# ---------------------------------------------------------------------------
# Audio Loading & Format Verification
# ---------------------------------------------------------------------------
def load_audio_48k_mono(path: Path, strict_48k: bool = False) -> Tuple[np.ndarray, int, int, bool]:
    """Load WAV as contiguous float32 48 kHz mono aligned to HOP_LENGTH = 240.

    Returns:
        wav: float32 [L] where L % HOP_LENGTH == 0
        orig_sr: original file sample rate
        orig_channels: original channel count
        resampled: True if resampled to 48 kHz
    """
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    orig_channels = 1 if y.ndim == 1 else int(y.shape[1])
    if y.ndim > 1:
        y = y.mean(axis=1, dtype=np.float32)

    resampled = False
    if sr != SAMPLE_RATE:
        if strict_48k:
            raise ValueError(f"Expected {SAMPLE_RATE} Hz WAV (--strict-48k), got {sr} Hz: {path}")
        g = math.gcd(int(sr), SAMPLE_RATE)
        up = SAMPLE_RATE // g
        down = int(sr) // g
        y = resample_poly(y.astype(np.float64), up, down).astype(np.float32)
        resampled = True

    n_frames = len(y) // HOP_LENGTH
    if n_frames == 0:
        raise ValueError(f"Audio too short (< {HOP_LENGTH} samples): {path}")
    wav = np.ascontiguousarray(y[: n_frames * HOP_LENGTH], dtype=np.float32)
    return wav, int(sr), orig_channels, resampled


# ---------------------------------------------------------------------------
# Exact Frame-Aligned 200 Hz Spectral, RMS & 4-Band Sibilant Feature Extractor
# ---------------------------------------------------------------------------
def extract_frame_spectral_features(wav: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract STFT-aligned (pad=392, win=1024, hop=240, center=False) frame features.

    Every output array has time dimension T = len(wav) // 240, centered at
    sample t * 240 + 120, matching MelSpectrogram48k bit-for-bit.
    """
    n_frames = len(wav) // HOP_LENGTH
    y_pad = np.pad(wav, (STFT_PAD, STFT_PAD), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y_pad, WIN_LENGTH)[::HOP_LENGTH][:n_frames]
    xw = frames * _HANN_1024[None, :]

    # Broadband frame RMS & dBFS
    rms = (np.sqrt(np.mean(xw * xw, axis=1, dtype=np.float64) + 1e-12) / _HANN_1024_RMS).astype(np.float32)
    log_rms_db = np.clip(20.0 * np.log10(rms.astype(np.float64) + 1e-6), -80.0, 6.0).astype(np.float32)
    log_energy_norm = ((log_rms_db + 30.0) / 20.0).astype(np.float32)
    zcr = np.mean((frames[:, 1:] * frames[:, :-1]) < 0.0, axis=1).astype(np.float32)

    # Chunked rFFT power spectrum for low peak RAM on long studio takes
    lf_ratio = np.zeros(n_frames, dtype=np.float32)
    hf_rms_db = np.full(n_frames, -80.0, dtype=np.float32)
    band_centroid_hz = np.zeros((len(SIBILANT_BANDS), n_frames), dtype=np.float32)
    band_energy_db = np.full((len(SIBILANT_BANDS), n_frames), -80.0, dtype=np.float32)
    band_energy_ratio = np.zeros((len(SIBILANT_BANDS), n_frames), dtype=np.float32)

    # Parseval factor so one-sided interior bin power maps to exact linear RMS amplitude
    parseval_denom = float(N_FFT * N_FFT) * _HANN_1024_MEAN_SQ

    chunk = 2048
    for start in range(0, n_frames, chunk):
        end = min(n_frames, start + chunk)
        spec = np.abs(np.fft.rfft(xw[start:end], n=N_FFT, axis=1)).astype(np.float64)
        power = spec * spec

        tot_e = np.sum(power[:, _TOT_MASK], axis=1) + 1e-12
        lf_e = np.sum(power[:, _LF_MASK], axis=1)
        hf_e = np.sum(power[:, _HF_VAD_MASK], axis=1)

        lf_ratio[start:end] = (lf_e / tot_e).astype(np.float32)
        hf_rms = np.sqrt(2.0 * hf_e / parseval_denom + 1e-12)
        hf_rms_db[start:end] = np.clip(20.0 * np.log10(hf_rms + 1e-6), -80.0, 6.0).astype(np.float32)

        for b_idx, (mask, freqs_b, mid_hz) in enumerate(zip(_BAND_MASKS, _BAND_FREQS, _BAND_MIDPOINTS)):
            p_b = power[:, mask]
            e_b = np.sum(p_b, axis=1)
            b_rms = np.sqrt(2.0 * e_b / parseval_denom + 1e-12)
            band_energy_db[b_idx, start:end] = np.clip(20.0 * np.log10(b_rms + 1e-6), -80.0, 6.0).astype(np.float32)
            band_energy_ratio[b_idx, start:end] = (e_b / tot_e).astype(np.float32)

            weighted_f = np.sum(p_b * freqs_b[None, :], axis=1)
            valid_e = e_b > 1e-10
            cent = np.where(valid_e, weighted_f / np.maximum(e_b, 1e-12), mid_hz)
            band_centroid_hz[b_idx, start:end] = cent.astype(np.float32)

    return {
        "rms": rms,
        "log_rms_db": log_rms_db,
        "log_energy_norm": log_energy_norm,
        "zcr": zcr,
        "lf_ratio": lf_ratio,
        "hf_rms_db": hf_rms_db,
        "band_centroid_hz": band_centroid_hz,
        "band_energy_db": band_energy_db,
        "band_energy_ratio": band_energy_ratio,
    }


# ---------------------------------------------------------------------------
# Exact 200 Hz (5.0 ms) FFT-Accelerated YIN F0 & Crisp UV Extractor
# ---------------------------------------------------------------------------
def extract_fft_yin_f0_uv(
    wav: np.ndarray,
    rms: np.ndarray,
    lf_ratio: np.ndarray,
    zcr: np.ndarray,
    min_f0_hz: float = 45.0,
    max_f0_hz: float = 1200.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract frame-accurate 200 Hz FFT-YIN F0(t) and crisp UV voicing mask.

    Frame t is centered at sample t * 240 + 120, matching MelSpectrogram48k.
    Tracks down to 45 Hz so descending sighs into low vocal fry stay resolved.

    Returns:
        f0_hz:     [T] float32 (Hz; 0.0 when unvoiced)
        uv_mask:   [T] float32 (1.0 voiced, 0.0 unvoiced)
        uv_target: [T] float32 (+1.0 voiced, -1.0 unvoiced; VOXFLOW1 prosody ch2)
        uv_prob:   [T] float32 continuous voicing confidence in [0, 1]
    """
    n_frames = len(wav) // HOP_LENGTH
    if n_frames == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z, z

    w_yin = 1536
    min_lag = max(16, int(math.floor(SAMPLE_RATE / max_f0_hz)))  # 40 @ 1200 Hz
    max_lag = min(1200, int(math.ceil(SAMPLE_RATE / min_f0_hz)))  # 1067 @ 45 Hz
    n_fft_y = 4096  # >= w_yin + max_lag = 2603

    pad_l = w_yin // 2 - (HOP_LENGTH // 2)  # 648
    pad_r = w_yin + max_lag + HOP_LENGTH
    wp_y = np.pad(wav, (pad_l, pad_r), mode="reflect")

    f0_raw = np.zeros(n_frames, dtype=np.float64)
    yin_min = np.ones(n_frames, dtype=np.float64)
    active = (rms > 1.0e-3) & (lf_ratio > 0.05)

    chunk = 1024
    taus = np.arange(max_lag + 1)
    lags = np.arange(1, max_lag + 1, dtype=np.float64)[None, :]

    for start in range(0, n_frames, chunk):
        end = min(n_frames, start + chunk)
        m = end - start
        act_c = active[start:end]
        if not np.any(act_c):
            continue

        frame_ids = np.arange(start, end)
        idx_y = frame_ids[:, None] * HOP_LENGTH + np.arange(w_yin + max_lag)[None, :]
        f_yin = wp_y[idx_y]

        cs = np.concatenate(
            [np.zeros((m, 1), dtype=np.float64), np.cumsum(f_yin.astype(np.float64) ** 2, axis=1)],
            axis=1,
        )
        e0 = cs[:, w_yin : w_yin + 1]
        e_tau = cs[:, taus + w_yin] - cs[:, taus]
        x0 = np.fft.rfft(f_yin[:, :w_yin], n=n_fft_y, axis=1)
        x1 = np.fft.rfft(f_yin, n=n_fft_y, axis=1)
        r_tau = np.fft.irfft(np.conj(x0) * x1, n=n_fft_y, axis=1)[:, : max_lag + 1]
        diff = np.maximum(e0 + e_tau - 2.0 * r_tau, 0.0)

        cmndf = np.ones_like(diff)
        cum_diff = np.cumsum(diff[:, 1:], axis=1)
        cmndf[:, 1:] = diff[:, 1:] * lags / np.maximum(cum_diff, 1e-12)

        sub = cmndf[:, min_lag:max_lag]
        is_valley = np.zeros_like(sub, dtype=bool)
        is_valley[:, 1:-1] = (sub[:, 1:-1] < sub[:, :-2]) & (sub[:, 1:-1] <= sub[:, 2:])

        for i in range(m):
            if not act_c[i]:
                continue
            row = sub[i]
            # Standard YIN first local minimum below 0.15 prevents octave drops
            valleys = np.flatnonzero(is_valley[i] & (row < 0.15))
            if len(valleys) > 0:
                k = int(valleys[0])
            else:
                v2 = np.flatnonzero(is_valley[i] & (row < 0.35))
                if len(v2) > 0:
                    k = int(v2[np.argmin(row[v2])])
                else:
                    k = int(np.argmin(row))

            val = float(row[k])
            yin_min[start + i] = val
            if val >= 0.38:
                continue

            lg = min_lag + k
            if 1 <= lg < max_lag:
                y0, y1, y2 = cmndf[i, lg - 1], cmndf[i, lg], cmndf[i, lg + 1]
                denom = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                delta = max(-0.5, min(0.5, delta))
                f0_raw[start + i] = float(SAMPLE_RATE / (lg + delta))
            else:
                f0_raw[start + i] = float(SAMPLE_RATE / lg)

    # Combine YIN periodicity, ZCR, and LF ratio into crisp voicing probability
    uv_yin = np.clip((0.45 - yin_min) / 0.30, 0.0, 1.0)
    uv_zcr = 1.0 - np.clip((zcr.astype(np.float64) - 0.16) / 0.20, 0.0, 1.0)
    uv_lf = np.clip((lf_ratio.astype(np.float64) - 0.05) / 0.15, 0.0, 1.0)
    uv_prob = (uv_yin * np.maximum(uv_zcr, 0.25) * np.maximum(uv_lf, 0.20) * active.astype(np.float64)).astype(
        np.float32
    )

    f0 = np.where((uv_prob > 0.35) & (f0_raw >= min_f0_hz * 0.9), f0_raw, 0.0).astype(np.float32)

    # Bridge isolated 1-frame unvoiced drops inside continuous voiced spans
    voiced = f0 > 0.0
    for i in range(1, n_frames - 1):
        if (not voiced[i]) and voiced[i - 1] and voiced[i + 1]:
            hi_f = max(float(f0[i - 1]), float(f0[i + 1]))
            lo_f = max(min(float(f0[i - 1]), float(f0[i + 1])), 1e-3)
            if hi_f / lo_f < 1.25:
                f0[i] = 0.5 * (f0[i - 1] + f0[i + 1])
                voiced[i] = True
                uv_prob[i] = max(float(uv_prob[i]), 0.5)

    # 3-frame median filter on interior voiced spans (preserves vibrato, removes glitches)
    if n_frames >= 3:
        f0_med = median_filter(f0, size=3)
        both_voiced = np.zeros(n_frames, dtype=bool)
        both_voiced[1:-1] = voiced[:-2] & voiced[1:-1] & voiced[2:]
        f0 = np.where(both_voiced & (f0_med >= min_f0_hz * 0.9), f0_med, f0).astype(np.float32)

    f0[f0 < min_f0_hz * 0.9] = 0.0
    uv_mask = (f0 > 0.0).astype(np.float32)
    uv_target = np.where(uv_mask > 0.5, 1.0, -1.0).astype(np.float32)
    return f0, uv_mask, uv_target, uv_prob


# ---------------------------------------------------------------------------
# RMS + HF-Aware Hysteresis VAD Slicer (Splits Strictly on Silence > 250 ms)
# ---------------------------------------------------------------------------
@dataclass
class VadConfig:
    min_silence_ms: float = 250.0
    min_utt_ms: float = 80.0
    pad_ms: float = 40.0
    vad_thresh_db: Optional[float] = None


def segment_utterances_vad(
    log_rms_db: np.ndarray,
    hf_rms_db: np.ndarray,
    cfg: VadConfig,
) -> Tuple[List[Tuple[int, int]], Dict[str, float]]:
    """Slice 200 Hz frame timeline into non-overlapping [f0, f1) utterance spans.

    Splits ONLY when a silence gap is strictly longer than cfg.min_silence_ms
    (default > 250 ms), while preserving quiet unvoiced fricatives (/f, th, s, sh/)
    and short studio inhale breaths (100-300 ms).
    """
    n_frames = len(log_rms_db)
    if n_frames == 0:
        return [], {}

    noise_floor_db = float(np.clip(np.percentile(log_rms_db, 10), -78.0, -45.0))
    hf_floor_db = float(np.clip(np.percentile(hf_rms_db, 10), -80.0, -50.0))

    if cfg.vad_thresh_db is not None:
        hi_rms_db = float(cfg.vad_thresh_db)
        lo_rms_db = hi_rms_db - 6.0
        hi_hf_db = hi_rms_db - 4.0
        lo_hf_db = lo_rms_db - 4.0
    else:
        hi_rms_db = max(noise_floor_db + 14.0, -48.0)
        lo_rms_db = max(noise_floor_db + 8.0, -55.0)
        hi_hf_db = max(hf_floor_db + 14.0, -54.0)
        lo_hf_db = max(hf_floor_db + 8.0, -60.0)

    strong = (log_rms_db > hi_rms_db) | (hf_rms_db > hi_hf_db)
    weak = (log_rms_db > lo_rms_db) | (hf_rms_db > lo_hf_db)

    # Hysteresis: keep each contiguous weak region only if it contains a strong trigger
    active = np.zeros(n_frames, dtype=bool)
    padded_w = np.concatenate(([False], weak, [False]))
    diff_w = np.diff(padded_w.astype(np.int8))
    w_starts = np.flatnonzero(diff_w == 1)
    w_ends = np.flatnonzero(diff_w == -1)
    for ws, we in zip(w_starts, w_ends):
        if np.any(strong[ws:we]):
            active[ws:we] = True

    # Extract raw active spans
    padded_a = np.concatenate(([False], active, [False]))
    diff_a = np.diff(padded_a.astype(np.int8))
    a_starts = np.flatnonzero(diff_a == 1)
    a_ends = np.flatnonzero(diff_a == -1)

    if len(a_starts) == 0:
        meta = {
            "noise_floor_db": round(noise_floor_db, 2),
            "hf_floor_db": round(hf_floor_db, 2),
            "hi_rms_db": round(hi_rms_db, 2),
            "lo_rms_db": round(lo_rms_db, 2),
            "hi_hf_db": round(hi_hf_db, 2),
            "lo_hf_db": round(lo_hf_db, 2),
            "min_silence_ms": cfg.min_silence_ms,
            "min_utt_ms": cfg.min_utt_ms,
            "pad_ms": cfg.pad_ms,
        }
        return [], meta

    # Merge spans separated by silence <= min_silence_ms (strictly split only on > min_silence_ms)
    min_silence_frames = int(round(cfg.min_silence_ms / FRAME_MS))
    merged: List[List[int]] = [[int(a_starts[0]), int(a_ends[0])]]
    for s, e in zip(a_starts[1:], a_ends[1:]):
        gap = int(s) - merged[-1][1]
        if gap <= min_silence_frames:
            merged[-1][1] = int(e)
        else:
            merged.append([int(s), int(e)])

    # Drop tiny transient clicks shorter than min_utt_ms
    min_utt_frames = max(1, int(round(cfg.min_utt_ms / FRAME_MS)))
    kept = [seg for seg in merged if (seg[1] - seg[0]) >= min_utt_frames]

    # Add symmetric safety padding without overlapping adjacent slices
    pad_frames = max(0, int(round(cfg.pad_ms / FRAME_MS)))
    final_spans: List[Tuple[int, int]] = []
    for idx, (s, e) in enumerate(kept):
        left_limit = 0 if idx == 0 else (kept[idx - 1][1] + s) // 2
        right_limit = n_frames if idx == len(kept) - 1 else (e + kept[idx + 1][0]) // 2
        fs = max(left_limit, s - pad_frames)
        fe = min(right_limit, e + pad_frames)
        if fe > fs:
            final_spans.append((int(fs), int(fe)))

    meta = {
        "noise_floor_db": round(noise_floor_db, 2),
        "hf_floor_db": round(hf_floor_db, 2),
        "hi_rms_db": round(hi_rms_db, 2),
        "lo_rms_db": round(lo_rms_db, 2),
        "hi_hf_db": round(hi_hf_db, 2),
        "lo_hf_db": round(lo_hf_db, 2),
        "min_silence_ms": cfg.min_silence_ms,
        "min_utt_ms": cfg.min_utt_ms,
        "pad_ms": cfg.pad_ms,
    }
    return final_spans, meta


# ---------------------------------------------------------------------------
# NSF-HiFiGAN Crop Validity Check (Exact Parity with train_nsf_hifigan.py)
# ---------------------------------------------------------------------------
def zero_run_fraction(x: np.ndarray, eps: float = 1e-5, min_run: int = 8) -> float:
    is_z = np.abs(x) < eps
    if not np.any(is_z):
        return 0.0
    padded = np.concatenate(([False], is_z, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    lengths = ends - starts
    bad = lengths[lengths >= min_run]
    return float(bad.sum()) / float(len(x))


def count_valid_nsf_crops(wav: np.ndarray, stride_frames: int = 4) -> int:
    n_frames = len(wav) // HOP_LENGTH
    max_sf = n_frames - NSF_CROP_FRAMES
    if max_sf < 0:
        return 0
    valid = 0
    for sf_idx in range(0, max_sf + 1, stride_frames):
        s0 = sf_idx * HOP_LENGTH
        seg = wav[s0 : s0 + NSF_CROP_SAMPLES]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if rms > NSF_RMS_MIN and zero_run_fraction(seg) < NSF_MAX_ZERO_RUN_FRAC:
            valid += 1
    return valid


# ---------------------------------------------------------------------------
# Lightweight Diagnostic Acoustic Class Hint (For Manifest Inspection)
# ---------------------------------------------------------------------------
def classify_acoustic_hint(
    voiced_ratio: float,
    median_f0_hz: float,
    band_stats: Dict[str, Dict[str, float]],
    duration_s: float,
) -> str:
    sh_r = band_stats["sh_2_4k"]["mean_ratio"]
    s_r = band_stats["s_4_10k"]["mean_ratio"]
    fth_r = band_stats["fth_1p5_8k"]["mean_ratio"]
    fry_r = band_stats["fry_80_250"]["mean_ratio"]

    if voiced_ratio < 0.15:
        if s_r > 0.25 and s_r >= sh_r:
            return "unvoiced_sibilant_s"
        if sh_r > 0.25 and sh_r > s_r:
            return "unvoiced_sibilant_sh"
        if fth_r > 0.22:
            return "unvoiced_fricative_fth"
        if duration_s <= 0.45:
            return "studio_breath_or_burst"
        return "unvoiced_constriction_sweep"

    if median_f0_hz > 0.0 and median_f0_hz < 95.0 and fry_r > 0.25:
        return "vocal_fry_or_low_register"
    if (sh_r + s_r) > 0.18:
        return "voiced_with_sibilants"
    return "voiced_utterance"


# ---------------------------------------------------------------------------
# Main Session Ingest Pipeline
# ---------------------------------------------------------------------------
def ingest_session(
    input_path: Path,
    out_dir: Path,
    singer: str,
    session_id: str,
    vad_cfg: VadConfig,
    subtype: str = "PCM_24",
    strict_48k: bool = False,
) -> Dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir = out_dir / "wavs"
    feats_dir = out_dir / "features"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    feats_dir.mkdir(parents=True, exist_ok=True)

    wav, orig_sr, orig_ch, resampled = load_audio_48k_mono(input_path, strict_48k=strict_48k)
    total_frames = len(wav) // HOP_LENGTH
    total_dur_s = len(wav) / float(SAMPLE_RATE)

    if resampled:
        print(
            f"[warn] Resampled {input_path.name} from {orig_sr} Hz -> {SAMPLE_RATE} Hz mono via polyphase FIR",
            flush=True,
        )

    # Pass 1: Whole-recording 200 Hz frame energy for VAD auto-slicing
    full_spec = extract_frame_spectral_features(wav)
    spans, vad_meta = segment_utterances_vad(full_spec["log_rms_db"], full_spec["hf_rms_db"], vad_cfg)

    mel_fn = MelSpectrogram48k()
    mel_fn.eval()

    band_names_arr = np.array([b[0] for b in SIBILANT_BANDS], dtype="<U16")
    utterances: List[Dict] = []

    mel_sum = np.zeros(N_MELS, dtype=np.float64)
    mel_sq = np.zeros(N_MELS, dtype=np.float64)
    total_kept_frames = 0
    total_nsf_crops = 0
    all_voiced_f0: List[np.ndarray] = []

    for idx, (f0_idx, f1_idx) in enumerate(spans, 1):
        utt_id = f"{session_id}_utt_{idx:04d}"
        s0 = f0_idx * HOP_LENGTH
        s1 = f1_idx * HOP_LENGTH
        seg_wav = np.ascontiguousarray(wav[s0:s1], dtype=np.float32)
        n_frames = f1_idx - f0_idx
        assert len(seg_wav) == n_frames * HOP_LENGTH

        # Slice-exact spectral, 4-band sibilant, FFT-YIN F0/UV, and 80-bin Slaney log-Mel
        spec = extract_frame_spectral_features(seg_wav)
        f0_hz, uv_mask, uv_target, uv_prob = extract_fft_yin_f0_uv(
            seg_wav, spec["rms"], spec["lf_ratio"], spec["zcr"]
        )
        with torch.no_grad():
            mel = mel_fn(torch.from_numpy(seg_wav), safe_grad=False).squeeze(0).numpy().astype(np.float32)
        assert mel.shape == (N_MELS, n_frames), f"Mel shape mismatch: {mel.shape} vs {(N_MELS, n_frames)}"

        # Write 48 kHz mono slice WAV
        wav_rel = Path("wavs") / f"{utt_id}.wav"
        wav_abs = out_dir / wav_rel
        sf.write(str(wav_abs), seg_wav, SAMPLE_RATE, subtype=subtype)

        # Write 200 Hz aligned feature archive (.npz)
        npz_rel = Path("features") / f"{utt_id}.npz"
        npz_abs = out_dir / npz_rel
        np.savez(
            npz_abs,
            mel=mel,                                      # [80, T] float32 (VOXNSF01_MEL_V1)
            f0_hz=f0_hz,                                  # [T] float32 (200 Hz FFT-YIN; 0.0 unvoiced)
            uv_mask=uv_mask,                              # [T] float32 (1.0 voiced, 0.0 unvoiced)
            uv_target=uv_target,                          # [T] float32 (+1.0 voiced, -1.0 unvoiced)
            uv_prob=uv_prob,                              # [T] float32 ([0, 1])
            rms=spec["rms"],                              # [T] float32
            log_rms_db=spec["log_rms_db"],                # [T] float32
            log_energy_norm=spec["log_energy_norm"],      # [T] float32 (VOXFLOW1 prosody ch1)
            lf_ratio=spec["lf_ratio"],                    # [T] float32
            zcr=spec["zcr"],                              # [T] float32
            band_centroid_hz=spec["band_centroid_hz"],    # [4, T] float32
            band_energy_db=spec["band_energy_db"],        # [4, T] float32
            band_energy_ratio=spec["band_energy_ratio"],  # [4, T] float32
            band_names=band_names_arr,                    # [4] str
        )

        # Summary diagnostics for manifest
        seg_rms = float(np.sqrt(np.mean(seg_wav.astype(np.float64) ** 2) + 1e-12))
        seg_rms_db = float(20.0 * np.log10(seg_rms + 1e-6))
        seg_peak = float(np.max(np.abs(seg_wav)))
        seg_peak_dbfs = float(20.0 * np.log10(seg_peak + 1e-6))

        voiced_f0 = f0_hz[uv_mask > 0.5]
        voiced_ratio = float(np.mean(uv_mask))
        if len(voiced_f0) > 0:
            all_voiced_f0.append(voiced_f0)
            f0_stats = {
                "median_hz": round(float(np.median(voiced_f0)), 2),
                "min_hz": round(float(np.percentile(voiced_f0, 5)), 2),
                "max_hz": round(float(np.percentile(voiced_f0, 95)), 2),
            }
        else:
            f0_stats = {"median_hz": 0.0, "min_hz": 0.0, "max_hz": 0.0}

        band_stats: Dict[str, Dict[str, float]] = {}
        active_slice_frames = spec["log_rms_db"] > (vad_meta["lo_rms_db"] - 2.0)
        if not np.any(active_slice_frames):
            active_slice_frames = np.ones(n_frames, dtype=bool)
        for b_idx, (b_name, f_lo, f_hi, _) in enumerate(SIBILANT_BANDS):
            bc = spec["band_centroid_hz"][b_idx, active_slice_frames]
            be = spec["band_energy_db"][b_idx, active_slice_frames]
            br = spec["band_energy_ratio"][b_idx, active_slice_frames]
            # Power-weighted mean centroid across frames where band is active
            w_pow = 10.0 ** (be.astype(np.float64) / 10.0)
            mean_c = float(np.sum(bc * w_pow) / np.maximum(np.sum(w_pow), 1e-12))
            band_stats[b_name] = {
                "range_hz": [f_lo, f_hi],
                "centroid_mean_hz": round(mean_c, 1),
                "centroid_p90_hz": round(float(np.percentile(bc, 90)), 1),
                "energy_mean_db": round(float(np.mean(be)), 2),
                "energy_peak_db": round(float(np.max(be)), 2),
                "mean_ratio": round(float(np.mean(br)), 4),
                "peak_ratio": round(float(np.max(br)), 4),
            }

        nsf_crops = count_valid_nsf_crops(seg_wav)
        total_nsf_crops += nsf_crops
        dur_s = n_frames * HOP_LENGTH / float(SAMPLE_RATE)
        hint = classify_acoustic_hint(voiced_ratio, f0_stats["median_hz"], band_stats, dur_s)

        mel64 = mel.astype(np.float64)
        mel_sum += mel64.sum(axis=1)
        mel_sq += (mel64 * mel64).sum(axis=1)
        total_kept_frames += n_frames

        utterances.append(
            {
                "id": utt_id,
                "index": idx,
                "wav_path": str(wav_rel),
                "wav_abs_path": str(wav_abs.resolve()),
                "feature_npz": str(npz_rel),
                "feature_abs_path": str(npz_abs.resolve()),
                "start_s": round(f0_idx * HOP_LENGTH / float(SAMPLE_RATE), 4),
                "end_s": round(f1_idx * HOP_LENGTH / float(SAMPLE_RATE), 4),
                "duration_s": round(dur_s, 4),
                "n_samples": int(len(seg_wav)),
                "n_frames": int(n_frames),
                "rms_db": round(seg_rms_db, 2),
                "peak_dbfs": round(seg_peak_dbfs, 2),
                "voiced_ratio": round(voiced_ratio, 4),
                "f0_stats_hz": f0_stats,
                "bands": band_stats,
                "nsf_valid_crops": int(nsf_crops),
                "acoustic_hint": hint,
            }
        )

    if total_kept_frames > 0:
        mel_mean = mel_sum / float(total_kept_frames)
        mel_std = np.sqrt(np.maximum(mel_sq / float(total_kept_frames) - mel_mean * mel_mean, 1e-8))
        mel_global_mean = round(float(np.mean(mel_mean)), 4)
        mel_global_std = round(float(np.mean(mel_std)), 4)
    else:
        mel_global_mean = 0.0
        mel_global_std = 0.0

    if all_voiced_f0:
        cat_f0 = np.concatenate(all_voiced_f0)
        session_f0 = {
            "median_hz": round(float(np.median(cat_f0)), 2),
            "p05_hz": round(float(np.percentile(cat_f0, 5)), 2),
            "p95_hz": round(float(np.percentile(cat_f0, 95)), 2),
        }
    else:
        session_f0 = {"median_hz": 0.0, "p05_hz": 0.0, "p95_hz": 0.0}

    manifest = {
        "schema": "vox_mic_session/v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "singer": singer,
        "session_id": session_id,
        "source": {
            "path": str(input_path.resolve()),
            "orig_sr": orig_sr,
            "orig_channels": orig_ch,
            "resampled_to_48k": resampled,
            "duration_s": round(total_dur_s, 4),
            "total_frames": int(total_frames),
        },
        "audio_contract": {
            "mel_contract": "VOXNSF01_MEL_V1",
            "sr": SAMPLE_RATE,
            "hop_length": HOP_LENGTH,
            "frame_rate_hz": FRAME_RATE_HZ,
            "frame_ms": FRAME_MS,
            "n_fft": N_FFT,
            "win_length": WIN_LENGTH,
            "stft_pad": STFT_PAD,
            "n_mels": N_MELS,
            "fmin": FMIN,
            "fmax": FMAX,
            "wav_subtype": subtype,
            "mono": True,
        },
        "sibilant_bands": [
            {"index": i, "name": name, "f_lo_hz": lo, "f_hi_hz": hi, "role": role}
            for i, (name, lo, hi, role) in enumerate(SIBILANT_BANDS)
        ],
        "vad_config": vad_meta,
        "training_hooks": {
            "nsf_hifigan_wav_glob": str((wavs_dir / "*.wav").resolve()),
            "flow_acoustic_feature_dir": str(feats_dir.resolve()),
            "npz_keys": [
                "mel",
                "f0_hz",
                "uv_mask",
                "uv_target",
                "uv_prob",
                "rms",
                "log_rms_db",
                "log_energy_norm",
                "lf_ratio",
                "zcr",
                "band_centroid_hz",
                "band_energy_db",
                "band_energy_ratio",
                "band_names",
            ],
        },
        "summary": {
            "num_utterances": len(utterances),
            "kept_duration_s": round(total_kept_frames * HOP_LENGTH / float(SAMPLE_RATE), 4),
            "kept_frames": int(total_kept_frames),
            "kept_fraction": round(total_kept_frames / max(1, total_frames), 4),
            "noise_floor_db": vad_meta.get("noise_floor_db", -80.0),
            "total_nsf_valid_crops": int(total_nsf_crops),
            "session_f0_hz": session_f0,
            "mel_global_mean": mel_global_mean,
            "mel_global_std": mel_global_std,
            "elapsed_s": round(time.time() - t0, 3),
        },
        "utterances": utterances,
    }

    manifest_path = out_dir / "session_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Auto-slice dry 48 kHz studio/Suno vocal takes and extract 200 Hz VOXFLOW1/VOXNSF01 features."
    )
    p.add_argument("--input", "-i", type=Path, required=True, help="Input dry WAV path (48 kHz preferred).")
    p.add_argument("--out-dir", "-o", type=Path, required=True, help="Output directory for wavs/, features/, manifest.")
    p.add_argument("--singer", type=str, default="custom_singer", help="Singer slug recorded in session_manifest.json.")
    p.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Optional session ID prefix for slice filenames (defaults to input stem).",
    )
    p.add_argument(
        "--min-silence-ms",
        type=float,
        default=250.0,
        help="Minimum silence gap duration in ms required to split utterances (default: 250.0).",
    )
    p.add_argument(
        "--min-utt-ms",
        type=float,
        default=80.0,
        help="Minimum kept utterance duration in ms (default: 80.0, preserves 100-300 ms breaths).",
    )
    p.add_argument(
        "--pad-ms",
        type=float,
        default=40.0,
        help="Non-overlapping safety margin padded around each slice in ms (default: 40.0).",
    )
    p.add_argument(
        "--vad-thresh-db",
        type=float,
        default=None,
        help="Optional manual VAD upper RMS threshold in dBFS (default: adaptive noise_floor + 14 dB).",
    )
    p.add_argument(
        "--subtype",
        type=str,
        default="PCM_24",
        choices=["PCM_16", "PCM_24", "FLOAT"],
        help="Output WAV sample subtype (default: PCM_24).",
    )
    p.add_argument(
        "--strict-48k",
        action="store_true",
        help="Fail instead of polyphase-resampling if input sample rate != 48000 Hz.",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not args.input.exists():
        print(f"[error] Input WAV not found: {args.input}", file=sys.stderr)
        return 1

    session_id = args.session_id or args.input.stem
    vad_cfg = VadConfig(
        min_silence_ms=args.min_silence_ms,
        min_utt_ms=args.min_utt_ms,
        pad_ms=args.pad_ms,
        vad_thresh_db=args.vad_thresh_db,
    )
    manifest = ingest_session(
        input_path=args.input,
        out_dir=args.out_dir,
        singer=args.singer,
        session_id=session_id,
        vad_cfg=vad_cfg,
        subtype=args.subtype,
        strict_48k=args.strict_48k,
    )
    s = manifest["summary"]
    print(
        f"[ingest OK] {args.input.name} -> {args.out_dir} | "
        f"slices={s['num_utterances']} kept={s['kept_duration_s']:.2f}s/{manifest['source']['duration_s']:.2f}s "
        f"({100.0 * s['kept_fraction']:.1f}%) | nsf_valid_crops={s['total_nsf_valid_crops']} | "
        f"f0_med={s['session_f0_hz']['median_hz']:.1f}Hz | mel_mean={s['mel_global_mean']:.3f} | "
        f"elapsed={s['elapsed_s']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
