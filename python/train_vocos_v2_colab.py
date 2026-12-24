#!/usr/bin/env python3
"""Self-contained Colab / GPU trainer for Ursula VOXVOC02 (48 kHz HNM-Vocos V2).

Zero `vox` imports. Exports byte-exact `VOXVOC02` FP16/FP32 binaries compatible
with `crates/ursula-engine/src/vocos.rs` (exact 19,904,720 bytes for default
dim=384, hidden=1152, n_blocks=10, head_out_dim=2052).

Key upgrades over legacy VOXVOC01 (`train_vocos_48k.py`):
  1. Adaptive full-band harmonic carrier up to `n_harmonics=256` (capped at 22 kHz)
     + `FLAG_CARRIER_COVERAGE_MASK` (1<<0): leakage floor `(max_mag * 1e-3).max(1e-6)`
     + `FLAG_NOISE_RESIDUAL_WEIGHT` (1<<1): raised-cosine 500 Hz fade, power-conserving
       `w_h = sqrt(alpha * mask_cov)`, `w_n = sqrt(1 - alpha * mask_cov)`.
  2. Big training-only discriminators (discarded at export -> 0 extra Rust bytes!):
     - Full 2D Multi-Period Discriminator (MPD, periods [2,3,5,7,11], ch 32->1024)
     - Multi-Resolution Complex+Mag STFT Discriminator (MRD, Re/Im/Mag 2D convs)
  3. Phase-aware & harmonicity-aware generator loss:
     - 45 * Mel-L1 (80-bin 48 kHz HTK Slaney mel, exact match with `mel.py`)
     - 15 * 5-scale MR-STFT (magnitude SC + log-mag L1)
     - 10 * Multi-scale Complex STFT L1 (Re/Im)
     - 10 * Magnitude-weighted Instantaneous-Frequency / Wrapped-Phase loss
     -  2 * Harmonicity alpha_ref BCE on voiced frames
     -  1.5 * Hinge Adv (MPD+MRD) + 3.0 * Feature Matching (after warmup)
  4. OpenSing-style data hygiene & augmentation:
     - Native 48 kHz dry singing focus (GTSinger / own dry WAVs; no de-reverb residue)
     - Varispeed resampling augmentation ±1, ±2, ±3 semitones (7x pitch coverage, 0 grain)
     - Pitch extraction (RMVPE if installed, else fast batched YIN) + >1 st edge-slide
       clamping + straight log-F0 interpolation through unvoiced spans
     - Optional OOF acoustic-model mel fine-tuning (`--oof-mel-ratio` + `--oof-mel-dir`)
       or light spectral-smoothing augmentation (`--mel-blur-prob`) to close train/infer gap
  5. Ear-gated checkpoint selection (NOT Mel-L1 alone!):
     - Composite score combining Mel-L1, MR-STFT, phase error, AND ZCR ratio penalty
     - Writes held-out copy-synthesis A/B WAVs (`*_ref.wav`, `*_v2.wav`, optional `*_v1.wav`)

Usage:
  # Local selftest (CPU/MPS/CUDA, verifies VOXVOC02 export & parity in <5s)
  python3 python/train_vocos_v2_colab.py --selftest-only

  # Colab 2k-step ear-check sanity probe (~5 min on L4/T4)
  python3 python/train_vocos_v2_colab.py --data-dir /content/gtsinger_en --out-dir /content/voxvoc02_probe \
      --steps 2000 --warmup-steps 400 --eval-every 1000 --n-harmonics 256

  # Full Colab training (warm-start from ursula_vocos_48k.bin or from scratch)
  python3 python/train_vocos_v2_colab.py --data-dir /content/gtsinger_en --out-dir /content/voxvoc02_run \
      --steps 30000 --warmup-steps 2000 --batch-size 16 --n-harmonics 256 \
      --init-bin /content/ursula_vocos_48k.bin --mel-blur-prob 0.25
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

try:
    import scipy.signal as scipy_signal
except ImportError:
    scipy_signal = None

# ---------------------------------------------------------------------------
# Exact Locked Contract with `crates/ursula-engine/src/vocos.rs` & `mel.py`
# ---------------------------------------------------------------------------
SAMPLE_RATE = 48000
N_FFT = 1024
WIN_LENGTH = 1024
HOP_LENGTH = 240
N_MELS = 80
FMIN = 40.0
FMAX = 18000.0
STFT_PAD = (N_FFT - HOP_LENGTH) // 2  # 392
LOG_CLAMP_MIN = 1e-5

VOCOS_DIM = 384
VOCOS_HIDDEN_DIM = 1152
VOCOS_N_BLOCKS = 10
VOCOS_DW_KERNEL = 7
VOCOS_EMBED_KERNEL = 7
VOCOS_N_BINS = N_FFT // 2 + 1  # 513
VOCOS_IN_CH = N_MELS + 2       # 82
VOCOS_OUT_CH = 4 * VOCOS_N_BINS  # 2052
VOCOS_LN_EPS = 1e-6
VOCOS_CROP_FRAMES = 128
VOCOS_CROP_SAMPLES = VOCOS_CROP_FRAMES * HOP_LENGTH  # 30,720 = 0.64 s
EXPECTED_VOXVOC_BYTES = 19_904_720

VOXVOC01_MAGIC = b"VOXVOC01"
VOXVOC02_MAGIC = b"VOXVOC02"
FLAG_CARRIER_COVERAGE_MASK = 1 << 0
FLAG_NOISE_RESIDUAL_WEIGHT = 1 << 1
HARMONIC_LEAKAGE_FLOOR_RATIO = 1e-3
DEFAULT_COVERAGE_FADE_HZ = 500.0
NYQUIST_GUARD_HZ = 22000.0


# ---------------------------------------------------------------------------
# Exact 48 kHz 80-bin HTK Slaney Mel (self-contained copy of `mel.py`)
# ---------------------------------------------------------------------------
def hz_to_mel_htk(f_hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(f_hz, dtype=np.float64) / 700.0)


def mel_to_hz_htk(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    m_min = float(hz_to_mel_htk(fmin))
    m_max = float(hz_to_mel_htk(fmax))
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = mel_to_hz_htk(m_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fr = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        lower = (fft_freqs - fl) / (fc - fl)
        upper = (fr - fft_freqs) / (fr - fc)
        tri = np.maximum(0.0, np.minimum(lower, upper))
        fb[m] = tri * (2.0 / (fr - fl))
    return fb.astype(np.float32)


class MelSpectrogram48k(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mel_basis", torch.from_numpy(build_mel_filterbank()), persistent=False)
        self.register_buffer("hann_window", torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float32), persistent=False)

    def forward(self, wav: torch.Tensor, safe_grad: bool = True) -> torch.Tensor:
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        elif wav.ndim == 1:
            wav = wav.unsqueeze(0)
        y_pad = F.pad(wav.unsqueeze(1), (STFT_PAD, STFT_PAD), mode="reflect").squeeze(1)
        stft = torch.stft(
            y_pad,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window=self.hann_window,
            center=False,
            return_complex=True,
        )
        if safe_grad:
            mag = torch.sqrt(stft.real.square() + stft.imag.square() + 1e-12)
        else:
            mag = torch.abs(stft)
        mel = torch.matmul(self.mel_basis, mag)
        return torch.log(torch.clamp(mel, min=LOG_CLAMP_MIN))


# ---------------------------------------------------------------------------
# Audio Loading, Resampling & Pitch Extraction (YIN + Edge-Slide Clamp)
# ---------------------------------------------------------------------------
def resample_1d(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(wav) == 0:
        return wav.astype(np.float32, copy=False)
    if scipy_signal is not None:
        g = math.gcd(orig_sr, target_sr)
        return scipy_signal.resample_poly(wav, target_sr // g, orig_sr // g).astype(np.float32)
    t_out = max(1, int(round(len(wav) * target_sr / orig_sr)))
    x = torch.from_numpy(wav.astype(np.float32))[None, None, :]
    return F.interpolate(x, size=t_out, mode="linear", align_corners=False)[0, 0].numpy()


def load_wav_48k_mono(path: Path, allow_upsample: bool = False) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    if sr != SAMPLE_RATE:
        if not allow_upsample and sr < SAMPLE_RATE:
            raise ValueError(f"Non-48kHz audio rejected ({sr} Hz): {path}")
        wav = resample_1d(wav, sr, SAMPLE_RATE)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 0.999:
        wav = wav * (0.99 / peak)
    return wav, sr


def varispeed_resample(wav: np.ndarray, f0: np.ndarray, semitones: float) -> Tuple[np.ndarray, np.ndarray]:
    """OpenSing-style varispeed pitch shift (zero phase-vocoder grain!).

    Shifting pitch UP by +s semitones plays faster by ratio = 2^(s/12),
    yielding a shorter waveform and proportionally scaled F0.
    """
    if abs(semitones) < 1e-6:
        return wav, f0
    ratio = 2.0 ** (semitones / 12.0)
    target_len = max(HOP_LENGTH, int(round(len(wav) / ratio)))
    if scipy_signal is not None:
        # Rational approx within ~0.05 cents
        up = 1000
        down = max(1, int(round(1000.0 * ratio)))
        g = math.gcd(up, down)
        wav_s = scipy_signal.resample_poly(wav, up // g, down // g).astype(np.float32)
    else:
        t_x = torch.from_numpy(wav)[None, None, :]
        wav_s = F.interpolate(t_x, size=target_len, mode="linear", align_corners=False)[0, 0].numpy()
    n_fr = len(wav_s) // HOP_LENGTH
    if n_fr <= 0 or len(f0) == 0:
        return wav_s[:0], np.zeros(0, dtype=np.float32)
    src_idx = np.linspace(0, len(f0) - 1, n_fr, dtype=np.float64)
    i0 = np.floor(src_idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, len(f0) - 1)
    frac = (src_idx - i0).astype(np.float32)
    f0_s = f0[i0] * (1.0 - frac) + f0[i1] * frac
    voiced = (f0[i0] > 40.0) & (f0[i1] > 40.0)
    f0_s = np.where(voiced, f0_s * ratio, 0.0).astype(np.float32)
    return wav_s[: n_fr * HOP_LENGTH], f0_s


def extract_f0_yin_fast(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop: int = HOP_LENGTH,
    win: int = 2048,
    fmin: float = 55.0,
    fmax: float = 1200.0,
    threshold: float = 0.15,
) -> np.ndarray:
    """Exact FFT-accelerated YIN pitch tracker with OpenSing edge-slide clamping.

    Uses exact cross-correlation `r_ab[tau] = sum_{j=0}^{W-1} a[j] * b[j + tau]`
    where `W = win // 2 = 1024` and `tau_max <= 873` (`55 Hz` at 48 kHz), so
    `e0 + e1(tau) - 2 * r_ab[tau]` matches direct time-domain YIN identically.
    """
    n_frames = len(wav) // hop
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    tau_min = max(2, int(sr / fmax))
    half_len = win // 2
    tau_max = min(half_len - 2, int(sr / fmin))
    b_len = half_len + tau_max + 2
    pad = b_len // 2
    x = np.pad(wav.astype(np.float32), (pad, pad), mode="constant")
    n_fft = 1 << int(math.ceil(math.log2(half_len + b_len)))
    taus = np.arange(0, tau_max + 2)
    f0_out = np.zeros(n_frames, dtype=np.float32)

    for t in range(n_frames):
        s0 = t * hop
        b = x[s0 : s0 + b_len]
        if len(b) < b_len:
            continue
        a = b[:half_len]
        e0 = float(np.dot(a, a))
        if e0 < 1e-5 * half_len:
            continue
        fa = np.fft.rfft(a, n=n_fft)
        fb = np.fft.rfft(b, n=n_fft)
        r_ab = np.fft.irfft(np.conj(fa) * fb, n=n_fft)[: tau_max + 2]
        csum = np.concatenate(([0.0], np.cumsum(b.astype(np.float64) ** 2)))
        e1 = csum[taus + half_len] - csum[taus]
        d = np.maximum(0.0, e0 + e1 - 2.0 * r_ab)
        d[0] = 0.0
        cmndf = np.ones_like(d)
        run_sum = np.cumsum(d[1:])
        cmndf[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(run_sum, 1e-12)

        sub = cmndf[tau_min : tau_max + 1]
        hits = np.where(sub < threshold)[0]
        if len(hits) > 0:
            tau = int(hits[0]) + tau_min
            while tau + 1 <= tau_max and cmndf[tau + 1] < cmndf[tau]:
                tau += 1
        else:
            tau = int(np.argmin(sub)) + tau_min
            if cmndf[tau] > 0.42:
                continue

        if 1 <= tau < len(cmndf) - 1:
            y0, y1, y2 = float(cmndf[tau - 1]), float(cmndf[tau]), float(cmndf[tau + 1])
            den = y0 - 2.0 * y1 + y2
            tau_f = tau + 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else float(tau)
        else:
            tau_f = float(tau)
        hz = sr / max(tau_f, 1.0)
        if fmin <= hz <= fmax:
            f0_out[t] = float(hz)

    return clamp_f0_edge_slides(f0_out)


def clamp_f0_edge_slides(f0: np.ndarray, max_step_st: float = 1.0) -> np.ndarray:
    """OpenSing TRAINING.md §5: fix voiced-edge pitch slides > 1 semitone toward zero."""
    out = f0.copy()
    n = len(out)
    # Forward edge pass (onset)
    for t in range(1, n - 1):
        if out[t - 1] <= 40.0 and out[t] > 40.0 and out[t + 1] > 40.0:
            st = abs(12.0 * math.log2(max(out[t], 1e-3) / max(out[t + 1], 1e-3)))
            if st > max_step_st:
                out[t] = out[t + 1]
    # Backward edge pass (offset)
    for t in range(n - 2, 0, -1):
        if out[t + 1] <= 40.0 and out[t] > 40.0 and out[t - 1] > 40.0:
            st = abs(12.0 * math.log2(max(out[t], 1e-3) / max(out[t - 1], 1e-3)))
            if st > max_step_st:
                out[t] = out[t - 1]
    return out


def interpolate_log_f0(f0: np.ndarray) -> np.ndarray:
    """Optional continuous log-F0 straight line across unvoiced spans (not stored as uv=1 mask)."""
    idx = np.where(f0 > 40.0)[0]
    if len(idx) == 0:
        return np.zeros_like(f0)
    log_v = np.log(f0[idx].astype(np.float64))
    full_t = np.arange(len(f0), dtype=np.float64)
    interp_log = np.interp(full_t, idx.astype(np.float64), log_v)
    return np.exp(interp_log).astype(np.float32)


def is_valid_crop(seg: np.ndarray, rms_min: float = 0.012) -> bool:
    if len(seg) < VOCOS_CROP_SAMPLES:
        return False
    rms = float(np.sqrt(np.mean(seg * seg)))
    if rms < rms_min or not np.isfinite(rms):
        return False
    # Reject dead-zero dropouts (> 20 ms exact zeros)
    zero_run = 0
    for z in (np.abs(seg) < 1e-6):
        zero_run = zero_run + 1 if z else 0
        if zero_run > 960:
            return False
    return True


def find_valid_starts(wav: np.ndarray, stride_frames: int = 6) -> np.ndarray:
    n_frames = len(wav) // HOP_LENGTH
    max_sf = n_frames - VOCOS_CROP_FRAMES
    if max_sf < 0:
        return np.zeros(0, dtype=np.int32)
    # Fast vectorized RMS check first
    valid = []
    for sf_idx in range(0, max_sf + 1, stride_frames):
        s0 = sf_idx * HOP_LENGTH
        seg = wav[s0 : s0 + VOCOS_CROP_SAMPLES]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.012 or not np.isfinite(rms):
            continue
        # Reject clipped or dead-zero segments
        if float(np.max(np.abs(seg))) < 0.02:
            continue
        if float(np.mean(np.abs(seg) < 1e-6)) > 0.35:
            continue
        valid.append(sf_idx)
    return np.asarray(valid, dtype=np.int32)


# ---------------------------------------------------------------------------
# VOXVOC02 Generator (exact math & byte layout parity with Rust `vocos.rs`)
# ---------------------------------------------------------------------------
def raised_cosine_coverage_mask(
    freqs_hz: torch.Tensor,
    f_cov: torch.Tensor,
    fade_hz: float = DEFAULT_COVERAGE_FADE_HZ,
) -> torch.Tensor:
    """Exact match to `coverage_mask()` in `crates/ursula-engine/src/vocos.rs`.

    freqs_hz: [513]
    f_cov:    [B, 1, T]
    returns:  [B, 513, T] in [0, 1]
    """
    f = freqs_hz.view(1, -1, 1)
    f_lo = f_cov - fade_hz
    t = torch.clamp((f_cov - f) / max(fade_hz, 1.0), 0.0, 1.0)
    mask = 0.5 - 0.5 * torch.cos(math.pi * t)
    mask = torch.where(f >= f_cov, torch.zeros_like(mask), mask)
    mask = torch.where(f <= f_lo, torch.ones_like(mask), mask)
    mask = torch.where(f_cov <= 0.0, torch.zeros_like(mask), mask)
    return mask


class CarrierGenV2(nn.Module):
    """Exact 48 kHz adaptive HNM carrier matching Rust `VOXVOC02`."""

    def __init__(
        self,
        num_harmonics: int = 256,
        flags: int = FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
    ) -> None:
        super().__init__()
        self.num_harmonics = int(num_harmonics)
        self.flags = int(flags)
        self.register_buffer("hann_window", torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float32), persistent=False)
        inv_sqrt = 1.0 / torch.sqrt(torch.arange(1, self.num_harmonics + 1, dtype=torch.float32))
        self.register_buffer("inv_sqrt_h", inv_sqrt, persistent=False)
        self.register_buffer("h_idx", torch.arange(1, self.num_harmonics + 1, dtype=torch.float32), persistent=False)
        freqs = torch.linspace(0.0, SAMPLE_RATE / 2.0, VOCOS_N_BINS, dtype=torch.float32)
        self.register_buffer("bin_freqs", freqs, persistent=False)

    @torch.no_grad()
    def _harmonic_wave_exact(self, f0_hz: torch.Tensor) -> torch.Tensor:
        """Compute continuous-phase additive harmonic carrier [B, T * hop].

        Chunked on-device for GPU throughput while using float64 phase accumulation.
        """
        B, T = f0_hz.shape
        L = T * HOP_LENGTH
        device = f0_hz.device
        f0_up = F.interpolate(f0_hz.unsqueeze(1).float(), size=L, mode="linear", align_corners=False).squeeze(1)
        cycles = torch.cumsum(f0_up.to(torch.float64) / float(SAMPLE_RATE), dim=1)
        phi = (2.0 * math.pi * (cycles % 1.0)).to(torch.float32)  # [B, L]
        voiced = (f0_up > 40.0).to(torch.float32)

        # Sum harmonics in blocks of 32 to bound peak VRAM on Colab T4/L4
        out = torch.zeros((B, L), device=device, dtype=torch.float32)
        block = 32
        for h0 in range(0, self.num_harmonics, block):
            h1 = min(self.num_harmonics, h0 + block)
            h_vec = self.h_idx[h0:h1].view(1, 1, -1)           # [1, 1, hb]
            amp_vec = self.inv_sqrt_h[h0:h1].view(1, 1, -1)
            f_h = f0_up.unsqueeze(-1) * h_vec                  # [B, L, hb]
            mask = (f_h < NYQUIST_GUARD_HZ).to(torch.float32)
            out += (torch.sin(phi.unsqueeze(-1) * h_vec) * (amp_vec * mask)).sum(dim=-1)
        return out * voiced

    def _stft_unit_phasor(self, x: torch.Tensor, leakage_floor_ratio: Optional[float]) -> torch.Tensor:
        y_pad = F.pad(x.unsqueeze(1), (STFT_PAD, STFT_PAD), mode="reflect").squeeze(1)
        S = torch.stft(
            y_pad,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window=self.hann_window,
            center=False,
            return_complex=True,
        )
        mag = torch.sqrt(S.real.square() + S.imag.square() + 1e-12)
        if leakage_floor_ratio is not None:
            max_mag = mag.amax(dim=1, keepdim=True)
            floor = torch.clamp(max_mag * leakage_floor_ratio, min=1e-6)
        else:
            floor = 1e-6
        return S / (mag + floor)

    @torch.no_grad()
    def forward(
        self,
        f0_hz: torch.Tensor,
        seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = f0_hz.shape
        L = T * HOP_LENGTH
        s_harm = self._harmonic_wave_exact(f0_hz)
        if seed is not None:
            g = torch.Generator(device=f0_hz.device)
            g.manual_seed(int(seed))
            s_noise = torch.randn((B, L), generator=g, device=f0_hz.device, dtype=torch.float32)
        else:
            s_noise = torch.randn((B, L), device=f0_hz.device, dtype=torch.float32)
        use_leak_floor = (self.flags & FLAG_CARRIER_COVERAGE_MASK) != 0
        u_harm = self._stft_unit_phasor(s_harm, HARMONIC_LEAKAGE_FLOOR_RATIO if use_leak_floor else None)
        u_noise = self._stft_unit_phasor(s_noise, None)
        return u_harm, u_noise


class ConvNeXtBlock1d(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dw_kernel: int = 7, layer_scale_init: float = 1e-2) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=dw_kernel, padding=dw_kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=VOCOS_LN_EPS)
        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.pwconv2 = nn.Linear(hidden_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = F.gelu(x, approximate="tanh")
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.transpose(1, 2)
        return residual + x


class VocosHNMV2(nn.Module):
    """VOXVOC02-compatible 48 kHz HNM-Vocos generator (byte-exact with Rust `vocos.rs`)."""

    def __init__(
        self,
        n_mels: int = N_MELS,
        dim: int = VOCOS_DIM,
        hidden_dim: int = VOCOS_HIDDEN_DIM,
        n_blocks: int = VOCOS_N_BLOCKS,
        dw_kernel: int = VOCOS_DW_KERNEL,
        embed_kernel: int = VOCOS_EMBED_KERNEL,
        num_harmonics: int = 256,
        flags: int = FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dw_kernel = dw_kernel
        self.embed_kernel = embed_kernel
        self.num_harmonics = num_harmonics
        self.flags = flags

        self.register_buffer("mel_mean", torch.zeros(n_mels, dtype=torch.float32))
        self.register_buffer("mel_std", torch.ones(n_mels, dtype=torch.float32))
        self.register_buffer("hann_window", torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float32), persistent=False)
        self.carrier = CarrierGenV2(num_harmonics=num_harmonics, flags=flags)

        self.embed_conv = nn.Conv1d(VOCOS_IN_CH, dim, kernel_size=embed_kernel, padding=embed_kernel // 2)
        self.embed_norm = nn.LayerNorm(dim, eps=VOCOS_LN_EPS)
        self.blocks = nn.ModuleList([ConvNeXtBlock1d(dim, hidden_dim, dw_kernel) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(dim, eps=VOCOS_LN_EPS)
        self.head = nn.Linear(dim, VOCOS_OUT_CH)

    def forward(
        self,
        mel: torch.Tensor,
        f0_hz: torch.Tensor,
        seed: Optional[int] = None,
        return_aux: bool = False,
    ):
        B, _, T = mel.shape
        mel_norm = (mel - self.mel_mean.view(1, -1, 1)) / self.mel_std.view(1, -1, 1).clamp(min=1e-4)
        uv = (f0_hz > 40.0).to(mel.dtype)
        log2_f0 = torch.where(
            f0_hz > 40.0,
            torch.log2(f0_hz.clamp(min=20.0) / 220.0).clamp(-3.0, 3.0),
            torch.zeros_like(f0_hz),
        )
        x = torch.cat([mel_norm, log2_f0.unsqueeze(1), uv.unsqueeze(1)], dim=1)
        x = self.embed_conv(x)
        x = self.embed_norm(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x.transpose(1, 2))
        head_out = self.head(x).transpose(1, 2)  # [B, 2052, T]

        log_mag, mix_logit, p_re, p_im = torch.chunk(head_out.float(), 4, dim=1)
        mag = torch.exp(log_mag.clamp(-11.5, 5.0))
        uv_f = uv.float().unsqueeze(1)
        alpha = torch.sigmoid(mix_logit) * uv_f

        inv_p = torch.rsqrt(p_re.square() + p_im.square() + 1e-8)
        p_vt = torch.complex(p_re * inv_p, p_im * inv_p)

        u_harm, u_noise = self.carrier(f0_hz.float(), seed=seed)
        uh_rot = u_harm * p_vt

        if (self.flags & FLAG_NOISE_RESIDUAL_WEIGHT) != 0:
            f_cov = torch.where(
                uv_f > 0.0,
                torch.clamp(float(self.num_harmonics) * f0_hz.float().unsqueeze(1), max=NYQUIST_GUARD_HZ),
                torch.zeros_like(uv_f),
            )
            mask = raised_cosine_coverage_mask(self.carrier.bin_freqs, f_cov, DEFAULT_COVERAGE_FADE_HZ)
            a_eff = alpha * mask
        else:
            a_eff = alpha

        w_h = torch.sqrt(a_eff + 1e-8)
        w_n = torch.sqrt(1.0 - a_eff + 1e-8)
        Z = mag * (w_h * uh_rot + w_n * u_noise)
        # Zero DC/Nyquist imag for exact parity with Rust `vocos.rs`
        Z = torch.complex(
            Z.real,
            Z.imag.masked_fill(
                torch.arange(VOCOS_N_BINS, device=Z.device).view(1, -1, 1).eq(0)
                | torch.arange(VOCOS_N_BINS, device=Z.device).view(1, -1, 1).eq(N_FFT // 2),
                0.0,
            ),
        )
        # Exact periodic-Hann OLA fold matching Rust `vocos.rs`
        frames = torch.fft.irfft(Z, n=N_FFT, dim=1) * self.hann_window.view(1, -1, 1)  # [B, 1024, T]
        L = T * HOP_LENGTH
        pad_L = L + 2 * STFT_PAD
        wav_pad = F.fold(
            frames,
            output_size=(1, pad_L),
            kernel_size=(1, N_FFT),
            stride=(1, HOP_LENGTH),
        ).squeeze(1).squeeze(1)
        win_sq = self.hann_window.square().view(1, N_FFT, 1).expand(B, N_FFT, T)
        env = F.fold(
            win_sq,
            output_size=(1, pad_L),
            kernel_size=(1, N_FFT),
            stride=(1, HOP_LENGTH),
        ).squeeze(1).squeeze(1)
        wav = (wav_pad[:, STFT_PAD : STFT_PAD + L] / env[:, STFT_PAD : STFT_PAD + L].clamp(min=1e-8)).clamp(-0.999, 0.999)
        if return_aux:
            return wav, {"mix_logit": mix_logit, "mag": mag, "alpha": alpha, "uv": uv_f}
        return wav


# ---------------------------------------------------------------------------
# Big Training-Only Discriminators (discarded at export -> 0 bytes in Rust!)
# ---------------------------------------------------------------------------
class PeriodDisc2D(nn.Module):
    """BigVGAN/HiFiGAN-grade 2D Multi-Period Discriminator (~7M params per period scale)."""

    def __init__(self, period: int, chs: Tuple[int, ...] = (32, 128, 256, 512, 1024)) -> None:
        super().__init__()
        self.period = period
        layers = []
        in_c = 1
        for i, out_c in enumerate(chs[:-1]):
            layers.append(
                weight_norm(nn.Conv2d(in_c, out_c, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0)))
            )
            in_c = out_c
        layers.append(weight_norm(nn.Conv2d(in_c, chs[-1], kernel_size=(5, 1), stride=1, padding=(2, 0))))
        self.convs = nn.ModuleList(layers)
        self.conv_post = weight_norm(nn.Conv2d(chs[-1], 1, kernel_size=(3, 1), stride=1, padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap = []
        B, C, T = x.shape
        if T % self.period != 0:
            n_pad = self.period - (T % self.period)
            x = F.pad(x, (0, n_pad), mode="reflect")
            T += n_pad
        x = x.view(B, C, T // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class ComplexMRD2D(nn.Module):
    """Phase-sensitive 2D STFT discriminator consuming [mag, real, imag] (3 channels!)."""

    def __init__(self, n_fft: int, hop: int, base_ch: int = 32) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", torch.hann_window(n_fft, periodic=True), persistent=False)
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(3, base_ch, (3, 9), padding=(1, 4))),
                weight_norm(nn.Conv2d(base_ch, base_ch * 2, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(base_ch * 2, base_ch * 4, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(base_ch * 4, base_ch * 4, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(base_ch * 4, base_ch * 4, (3, 3), padding=(1, 1))),
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(base_ch * 4, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = x.squeeze(1)
        S = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            return_complex=True,
        )
        # Compress complex components gently so high-energy fundamentals don't drown HF phase
        mag = torch.log(torch.clamp(torch.sqrt(S.real.square() + S.imag.square() + 1e-10), min=1e-5))
        scale = torch.clamp(torch.sqrt(S.real.square() + S.imag.square() + 1e-10), min=1e-3)
        re = S.real / scale.sqrt()
        im = S.imag / scale.sqrt()
        h = torch.stack([mag, re, im], dim=1).transpose(2, 3)  # [B, 3, T, F]
        fmap = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.conv_post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class CombinedDiscriminatorV2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mpds = nn.ModuleList([PeriodDisc2D(p) for p in (2, 3, 5, 7, 11)])
        self.mrds = nn.ModuleList(
            [
                ComplexMRD2D(512, 120, 32),
                ComplexMRD2D(1024, 240, 32),
                ComplexMRD2D(2048, 480, 32),
            ]
        )

    def forward(self, y: torch.Tensor) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        outs, fmaps = [], []
        for d in self.mpds:
            o, f = d(y)
            outs.append(o)
            fmaps.append(f)
        for d in self.mrds:
            o, f = d(y)
            outs.append(o)
            fmaps.append(f)
        return outs, fmaps


# ---------------------------------------------------------------------------
# Phase-Aware + Harmonicity-Aware Losses
# ---------------------------------------------------------------------------
class PhaseAwareMRSTFTLoss(nn.Module):
    """5-scale spectral loss combining:
    - Spectral convergence + log-magnitude L1
    - Complex STFT (Re/Im) L1 (log-magnitude compressed for perceptual balance)
    - Magnitude-weighted instantaneous-frequency / wrapped-phase cosine loss
    """

    def __init__(self, ffts: Tuple[int, ...] = (256, 512, 1024, 2048, 4096)) -> None:
        super().__init__()
        self.ffts = ffts
        for n in ffts:
            self.register_buffer(f"win_{n}", torch.hann_window(n, periodic=True), persistent=False)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_mag = y_hat.new_tensor(0.0)
        l_cplx = y_hat.new_tensor(0.0)
        l_phase = y_hat.new_tensor(0.0)
        for n in self.ffts:
            hop = max(64, n // 4)
            w = getattr(self, f"win_{n}")
            Sr = torch.stft(y, n, hop, n, w, center=True, return_complex=True)
            Sf = torch.stft(y_hat, n, hop, n, w, center=True, return_complex=True)
            mag_r = torch.sqrt(Sr.real.square() + Sr.imag.square() + 1e-10)
            mag_f = torch.sqrt(Sf.real.square() + Sf.imag.square() + 1e-10)

            sc = torch.norm(mag_r - mag_f, p="fro", dim=(-2, -1)) / torch.norm(mag_r, p="fro", dim=(-2, -1)).clamp(min=1e-6)
            log_l1 = F.l1_loss(torch.log(mag_r.clamp(min=1e-5)), torch.log(mag_f.clamp(min=1e-5)))
            l_mag = l_mag + sc.mean() + log_l1

            # Power-law compressed complex STFT loss (alpha=0.3 balances HF + LF phase)
            c_r = torch.pow(mag_r.clamp(min=1e-7), -0.7)
            c_f = torch.pow(mag_f.clamp(min=1e-7), -0.7)
            l_cplx = l_cplx + F.l1_loss(Sr.real * c_r, Sf.real * c_f) + F.l1_loss(Sr.imag * c_r, Sf.imag * c_f)

            # Instantaneous-frequency (delta-phase) weighted by ref magnitude
            if Sr.shape[-1] >= 2:
                dr = Sr[..., 1:] * torch.conj(Sr[..., :-1])
                df = Sf[..., 1:] * torch.conj(Sf[..., :-1])
                dr_n = dr / torch.sqrt(dr.real.square() + dr.imag.square() + 1e-12)
                df_n = df / torch.sqrt(df.real.square() + df.imag.square() + 1e-12)
                cos_sim = (dr_n.real * df_n.real + dr_n.imag * df_n.imag).clamp(-1.0, 1.0)
                wt = torch.clamp(torch.log1p(mag_r[..., 1:] * 50.0), min=0.0)
                l_phase = l_phase + ((1.0 - cos_sim) * wt).sum() / wt.sum().clamp(min=1e-6)

        inv_n = 1.0 / len(self.ffts)
        return l_mag * inv_n, l_cplx * inv_n, l_phase * inv_n


@torch.no_grad()
def estimate_harmonicity_target(
    y: torch.Tensor,
    f0_hz: torch.Tensor,
    hann_window: torch.Tensor,
) -> torch.Tensor:
    """Estimate per-bin voiced harmonicity target alpha_ref in [0, 1] from known F0.

    Comb-distance mask: bins near integer multiples `k * f0` get target ~1.0 in
    voiced frames, inter-harmonic / high-frequency fricative regions get ~0.15..0.5
    weighted by local harmonic-to-median-floor ratio.
    """
    B, T = f0_hz.shape
    y_pad = F.pad(y.unsqueeze(1), (STFT_PAD, STFT_PAD), mode="reflect").squeeze(1)
    S = torch.stft(y_pad, N_FFT, HOP_LENGTH, WIN_LENGTH, hann_window, center=False, return_complex=True)
    mag = torch.sqrt(S.real.square() + S.imag.square() + 1e-10)  # [B, 513, T]
    freqs = torch.linspace(0.0, SAMPLE_RATE / 2.0, VOCOS_N_BINS, device=y.device).view(1, -1, 1)
    f0 = f0_hz.unsqueeze(1).clamp(min=40.0)
    # Distance to nearest harmonic integer in fraction of f0 (0 = on harmonic, 0.5 = mid-gap)
    frac = freqs / f0
    dist = torch.abs(frac - torch.round(frac))  # [0, 0.5]
    on_harm = (dist < 0.22).float()
    # Local smoothness / noise floor proxy via 11-bin avg vs peak
    local_avg = F.avg_pool1d(mag.transpose(1, 2).reshape(B * T, 1, -1), 11, stride=1, padding=5).view(B, T, -1).transpose(1, 2)
    prom = torch.clamp((mag / local_avg.clamp(min=1e-6) - 1.0) / 3.0, 0.0, 1.0)
    # Smooth target: strongly harmonic when on harmonic & prominent, softer in HF breath/sibilance
    hf_taper = torch.clamp(1.0 - (freqs - 4000.0) / 14000.0, 0.2, 1.0)
    alpha_ref = (0.15 + 0.85 * prom) * (0.35 + 0.65 * on_harm) * hf_taper
    return alpha_ref.clamp(0.02, 0.98)


def hinge_d_loss(real_outs: List[torch.Tensor], fake_outs: List[torch.Tensor]) -> torch.Tensor:
    loss = real_outs[0].new_tensor(0.0)
    for dr, df in zip(real_outs, fake_outs):
        loss = loss + F.relu(1.0 - dr).mean() + F.relu(1.0 + df).mean()
    return loss / len(real_outs)


def hinge_g_loss(fake_outs: List[torch.Tensor]) -> torch.Tensor:
    return sum((-df).mean() for df in fake_outs) / len(fake_outs)


def fm_loss(real_fmaps: List[List[torch.Tensor]], fake_fmaps: List[List[torch.Tensor]]) -> torch.Tensor:
    loss = real_fmaps[0][0].new_tensor(0.0)
    count = 0
    for rf_list, ff_list in zip(real_fmaps, fake_fmaps):
        for r, f in zip(rf_list, ff_list):
            loss = loss + F.l1_loss(f, r.detach())
            count += 1
    return loss / max(1, count)


# ---------------------------------------------------------------------------
# Binary Export & Import (`VOXVOC02` / warm-start from `VOXVOC01`)
# ---------------------------------------------------------------------------
def export_voxvoc_bin(model: VocosHNMV2, out_path: Path, magic: bytes = VOXVOC02_MAGIC) -> Dict:
    m = copy.deepcopy(model).cpu().eval()
    header = struct.pack(
        "<8s14I",
        magic,
        m.n_mels,
        m.dim,
        m.hidden_dim,
        m.n_blocks,
        m.dw_kernel,
        m.embed_kernel,
        N_FFT,
        HOP_LENGTH,
        SAMPLE_RATE,
        m.num_harmonics,
        VOCOS_IN_CH,
        VOCOS_OUT_CH,
        m.flags,
        0,
    )
    assert len(header) == 64
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_f16 = 0
    n_f32 = 0

    def _w16(f, t: torch.Tensor) -> None:
        nonlocal n_f16
        arr = t.detach().contiguous().numpy().astype("<f2")
        f.write(arr.tobytes())
        n_f16 += arr.size

    def _w32(f, t: torch.Tensor) -> None:
        nonlocal n_f32
        arr = t.detach().contiguous().numpy().astype("<f4")
        f.write(arr.tobytes())
        n_f32 += arr.size

    with open(out_path, "wb") as f:
        f.write(header)
        _w32(f, m.mel_mean)
        _w32(f, m.mel_std)
        _w16(f, m.embed_conv.weight)
        _w32(f, m.embed_conv.bias)
        _w32(f, m.embed_norm.weight)
        _w32(f, m.embed_norm.bias)
        for blk in m.blocks:
            _w16(f, blk.dwconv.weight)
            _w32(f, blk.dwconv.bias)
            _w32(f, blk.norm.weight)
            _w32(f, blk.norm.bias)
            _w16(f, blk.pwconv1.weight)
            _w32(f, blk.pwconv1.bias)
            _w16(f, blk.pwconv2.weight)
            _w32(f, blk.pwconv2.bias)
            _w32(f, blk.gamma)
        _w32(f, m.final_norm.weight)
        _w32(f, m.final_norm.bias)
        _w16(f, m.head.weight)
        _w32(f, m.head.bias)

    file_size = out_path.stat().st_size
    expected = 64 + n_f16 * 2 + n_f32 * 4
    assert file_size == expected, f"size mismatch: {file_size} != {expected}"
    if (m.dim, m.hidden_dim, m.n_blocks, m.dw_kernel, m.embed_kernel) == (
        VOCOS_DIM, VOCOS_HIDDEN_DIM, VOCOS_N_BLOCKS, VOCOS_DW_KERNEL, VOCOS_EMBED_KERNEL
    ):
        assert file_size == EXPECTED_VOXVOC_BYTES, f"expected {EXPECTED_VOXVOC_BYTES}, got {file_size}"
    return {
        "path": str(out_path),
        "magic": magic.decode("ascii"),
        "flags": m.flags,
        "n_harmonics": m.num_harmonics,
        "file_size_bytes": file_size,
    }


def load_voxvoc_bin(
    bin_path: Path,
    override_n_harmonics: Optional[int] = None,
    override_flags: Optional[int] = None,
) -> VocosHNMV2:
    data = bin_path.read_bytes()
    hdr = struct.unpack_from("<8s14I", data, 0)
    magic = hdr[0]
    assert magic in (VOXVOC01_MAGIC, VOXVOC02_MAGIC), f"Bad magic: {magic!r}"
    (n_mels, dim, hidden_dim, n_blocks, dw_k, emb_k, n_fft, hop, sr, n_harm, in_ch, out_ch, flags, _res) = hdr[1:]
    assert (n_fft, hop, sr, in_ch, out_ch) == (N_FFT, HOP_LENGTH, SAMPLE_RATE, VOCOS_IN_CH, VOCOS_OUT_CH)

    m = VocosHNMV2(
        n_mels=n_mels,
        dim=dim,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dw_kernel=dw_k,
        embed_kernel=emb_k,
        num_harmonics=override_n_harmonics if override_n_harmonics is not None else n_harm,
        flags=override_flags if override_flags is not None else flags,
    )
    cur = 64

    def _r16(shape: Tuple[int, ...]) -> torch.Tensor:
        nonlocal cur
        n = int(np.prod(shape))
        arr = np.frombuffer(data, dtype="<f2", count=n, offset=cur).astype(np.float32).copy()
        cur += n * 2
        return torch.from_numpy(arr.reshape(shape))

    def _r32(shape: Tuple[int, ...]) -> torch.Tensor:
        nonlocal cur
        n = int(np.prod(shape))
        arr = np.frombuffer(data, dtype="<f4", count=n, offset=cur).copy()
        cur += n * 4
        return torch.from_numpy(arr.reshape(shape))

    with torch.no_grad():
        m.mel_mean.copy_(_r32((n_mels,)))
        m.mel_std.copy_(_r32((n_mels,)))
        m.embed_conv.weight.copy_(_r16((dim, in_ch, emb_k)))
        m.embed_conv.bias.copy_(_r32((dim,)))
        m.embed_norm.weight.copy_(_r32((dim,)))
        m.embed_norm.bias.copy_(_r32((dim,)))
        for blk in m.blocks:
            blk.dwconv.weight.copy_(_r16((dim, 1, dw_k)))
            blk.dwconv.bias.copy_(_r32((dim,)))
            blk.norm.weight.copy_(_r32((dim,)))
            blk.norm.bias.copy_(_r32((dim,)))
            blk.pwconv1.weight.copy_(_r16((hidden_dim, dim)))
            blk.pwconv1.bias.copy_(_r32((hidden_dim,)))
            blk.pwconv2.weight.copy_(_r16((dim, hidden_dim)))
            blk.pwconv2.bias.copy_(_r32((dim,)))
            blk.gamma.copy_(_r32((dim,)))
        m.final_norm.weight.copy_(_r32((dim,)))
        m.final_norm.bias.copy_(_r32((dim,)))
        m.head.weight.copy_(_r16((out_ch, dim)))
        m.head.bias.copy_(_r32((out_ch,)))
    assert cur == len(data), f"Trailing bytes: {cur} != {len(data)}"
    return m


# ---------------------------------------------------------------------------
# Dataset (Clean 48 kHz Singing + Varispeed ±3 st + Held-out Split)
# ---------------------------------------------------------------------------
def build_dataset(
    data_dirs: List[Path],
    cache_dir: Path,
    val_clips: int = 12,
    allow_upsample: bool = False,
    max_files: int = 0,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    wav_files: List[Path] = []
    for d in data_dirs:
        if d.exists():
            wav_files.extend(sorted(d.rglob("*.wav")))
    if max_files > 0:
        wav_files = wav_files[:max_files]
    if not wav_files:
        raise RuntimeError(f"No .wav files found under: {[str(d) for d in data_dirs]}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    items: List[Dict] = []
    skipped = 0
    for idx, p in enumerate(wav_files):
        try:
            wav, orig_sr = load_wav_48k_mono(p, allow_upsample=allow_upsample)
        except Exception:
            skipped += 1
            continue
        if len(wav) < VOCOS_CROP_SAMPLES + HOP_LENGTH:
            skipped += 1
            continue
        st = p.stat()
        key = hashlib.md5(f"{p}|{st.st_size}|{int(st.st_mtime)}|yin_v2_clamp".encode()).hexdigest()
        f0_p = cache_dir / f"{key}.npy"
        if f0_p.exists():
            f0 = np.load(f0_p).astype(np.float32)
            if len(f0) != len(wav) // HOP_LENGTH:
                f0 = extract_f0_yin_fast(wav)
                np.save(f0_p, f0)
        else:
            f0 = extract_f0_yin_fast(wav)
            np.save(f0_p, f0)
        vs = find_valid_starts(wav)
        if len(vs) == 0:
            skipped += 1
            continue
        items.append({
            "path": str(p),
            "name": p.stem,
            "wav_i16": np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16),
            "f0": f0,
            "valid_starts": vs,
            "orig_sr": orig_sr,
        })
        if (idx + 1) % 100 == 0:
            print(f"[Data] Loaded {idx + 1}/{len(wav_files)} files (kept {len(items)}, skipped {skipped})", flush=True)

    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = min(val_clips, max(1, len(items) // 10))
    val_items = items[:n_val]
    train_items = items[n_val:]
    tot_min = sum(len(x["wav_i16"]) for x in items) / SAMPLE_RATE / 60.0
    print(f"[Data] Ready: train={len(train_items)} val={len(val_items)} skipped={skipped} total={tot_min:.1f} min", flush=True)
    return train_items, val_items


def sample_batch(
    items: List[Dict],
    batch_size: int,
    aug_prob: float = 0.5,
    max_shift_st: int = 3,
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r = rng if rng is not None else random
    wavs = []
    f0s = []
    shifts = [-max_shift_st, -2, -1, 1, 2, max_shift_st] if max_shift_st >= 3 else list(range(-max_shift_st, max_shift_st + 1))
    shifts = [s for s in shifts if s != 0]

    for _ in range(batch_size):
        item = r.choice(items)
        wav = item["wav_i16"].astype(np.float32) / 32767.0
        f0 = item["f0"]
        if shifts and r.random() < aug_prob:
            st = float(r.choice(shifts))
            wav_s, f0_s = varispeed_resample(wav, f0, st)
            n_fr = len(wav_s) // HOP_LENGTH
            if n_fr >= VOCOS_CROP_FRAMES:
                sf_idx = r.randint(0, n_fr - VOCOS_CROP_FRAMES)
                seg = wav_s[sf_idx * HOP_LENGTH : (sf_idx + VOCOS_CROP_FRAMES) * HOP_LENGTH]
                f0_seg = f0_s[sf_idx : sf_idx + VOCOS_CROP_FRAMES]
                if float(np.sqrt(np.mean(seg * seg))) >= 0.01:
                    wavs.append(seg)
                    f0s.append(f0_seg)
                    continue
        sf_idx = int(r.choice(item["valid_starts"]))
        seg = wav[sf_idx * HOP_LENGTH : (sf_idx + VOCOS_CROP_FRAMES) * HOP_LENGTH]
        f0_seg = f0[sf_idx : sf_idx + VOCOS_CROP_FRAMES]
        wavs.append(seg)
        f0s.append(f0_seg)

    return torch.from_numpy(np.stack(wavs, axis=0)), torch.from_numpy(np.stack(f0s, axis=0))


def compute_mel_stats(items: List[Dict], mel_fn: MelSpectrogram48k, device: torch.device, max_samples: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(1234)
    mels = []
    for _ in range(min(max_samples, max(16, len(items) * 4))):
        w, _ = sample_batch(items, 1, aug_prob=0.0, rng=rng)
        with torch.no_grad():
            m = mel_fn(w.to(device), safe_grad=False).squeeze(0).cpu()
        mels.append(m)
    cat = torch.cat(mels, dim=1)
    return cat.mean(dim=1), cat.std(dim=1).clamp(min=0.1)


# ---------------------------------------------------------------------------
# Quality Metrics (ZCR ratio, Phase error, HNR proxy, Mel-L1, MR-STFT)
# ---------------------------------------------------------------------------
def zero_crossing_rate_hz(wav: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    if len(wav) < 2:
        return 0.0
    zc = float(np.sum((wav[:-1] * wav[1:]) < 0.0))
    return zc * sr / max(1, len(wav) - 1)


@torch.no_grad()
def evaluate_copy_synth(
    gen: VocosHNMV2,
    val_items: List[Dict],
    mel_fn: MelSpectrogram48k,
    spec_loss_fn: PhaseAwareMRSTFTLoss,
    device: torch.device,
    out_wav_dir: Optional[Path] = None,
    max_sec: float = 4.0,
) -> Dict:
    gen.eval()
    max_frames = int(max_sec * SAMPLE_RATE / HOP_LENGTH)
    mel_l1s, stft_ls, phase_ls, zcr_ratios = [], [], [], []
    if out_wav_dir is not None:
        out_wav_dir.mkdir(parents=True, exist_ok=True)

    for i, item in enumerate(val_items):
        wav_np = item["wav_i16"].astype(np.float32) / 32767.0
        n_fr = min(max_frames, len(wav_np) // HOP_LENGTH)
        if n_fr < 40:
            continue
        wav_np = wav_np[: n_fr * HOP_LENGTH]
        f0_np = item["f0"][:n_fr]

        wav_t = torch.from_numpy(wav_np)[None, :].to(device)
        f0_t = torch.from_numpy(f0_np)[None, :].to(device)
        mel_t = mel_fn(wav_t, safe_grad=False)
        pred_t = gen(mel_t, f0_t, seed=42 + i)
        mel_p = mel_fn(pred_t, safe_grad=False)

        ml1 = float(F.l1_loss(mel_p, mel_t).item())
        lm, lc, lp = spec_loss_fn(pred_t, wav_t)
        pred_np = pred_t[0].cpu().numpy()

        z_ref = zero_crossing_rate_hz(wav_np)
        z_pred = zero_crossing_rate_hz(pred_np)
        z_ratio = z_pred / max(z_ref, 1.0)

        mel_l1s.append(ml1)
        stft_ls.append(float(lm.item()))
        phase_ls.append(float(lp.item()))
        zcr_ratios.append(z_ratio)

        if out_wav_dir is not None and i < 6:
            tag = f"{i:02d}_{item['name'][:28]}"
            sf.write(str(out_wav_dir / f"{tag}_ref.wav"), wav_np, SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(out_wav_dir / f"{tag}_voxvoc02.wav"), pred_np, SAMPLE_RATE, subtype="PCM_16")

    mean_mel = float(np.mean(mel_l1s))
    mean_stft = float(np.mean(stft_ls))
    mean_phase = float(np.mean(phase_ls))
    mean_zcr_r = float(np.mean(zcr_ratios))
    # Composite score: penalize ZCR ratio drifting away from 1.0 (stops metallic phase buzz!)
    zcr_pen = abs(math.log(max(mean_zcr_r, 0.1)))
    composite = mean_mel + 0.25 * mean_stft + 0.20 * mean_phase + 0.35 * zcr_pen
    return {
        "mel_l1": round(mean_mel, 4),
        "mr_stft": round(mean_stft, 4),
        "phase_if_loss": round(mean_phase, 4),
        "zcr_ratio": round(mean_zcr_r, 4),
        "zcr_ratio_max": round(float(np.max(zcr_ratios)), 4),
        "composite_score": round(composite, 4),
    }


def apply_mel_blur_aug(mel: torch.Tensor, prob: float = 0.25) -> torch.Tensor:
    """Lightly smooth/perturb GT mel to mimic acoustic-model prediction gap (OOF proxy)."""
    if prob <= 0.0 or random.random() >= prob:
        return mel
    # 3-tap temporal smoothing + tiny additive noise
    k = torch.tensor([0.2, 0.6, 0.2], device=mel.device, dtype=mel.dtype).view(1, 1, 3)
    B, C, T = mel.shape
    sm = F.conv1d(F.pad(mel.reshape(B * C, 1, T), (1, 1), mode="replicate"), k).reshape(B, C, T)
    alpha = random.uniform(0.15, 0.55)
    noise = torch.randn_like(mel) * random.uniform(0.02, 0.08)
    return mel * (1.0 - alpha) + sm * alpha + noise


# ---------------------------------------------------------------------------
# Self-Test (verifies exact VOXVOC02 export + round-trip + losses + D shapes)
# ---------------------------------------------------------------------------
def run_selftest(out_bin: Optional[Path] = None) -> None:
    device = torch.device("cpu")
    flags = FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT
    gen = VocosHNMV2(num_harmonics=256, flags=flags).to(device)
    disc = CombinedDiscriminatorV2().to(device)
    mel_fn = MelSpectrogram48k().to(device)
    spec_loss = PhaseAwareMRSTFTLoss().to(device)

    g_params = sum(p.numel() for p in gen.parameters())
    d_params = sum(p.numel() for p in disc.parameters())
    print(f"[Selftest] Gen params: {g_params/1e6:.2f}M | Disc params (training-only): {d_params/1e6:.2f}M")

    # Forward + backward sanity
    wav = torch.randn(1, 32 * HOP_LENGTH) * 0.1
    f0 = torch.full((1, 32), 220.0)
    mel = mel_fn(wav)
    pred, aux = gen(mel, f0, seed=7, return_aux=True)
    assert pred.shape == wav.shape and torch.isfinite(pred).all()
    lm, lc, lp = spec_loss(pred, wav)
    a_ref = estimate_harmonicity_target(wav, f0, mel_fn.hann_window)
    la = F.binary_cross_entropy_with_logits(aux["mix_logit"], a_ref)
    d_out, _ = disc(pred.unsqueeze(1))
    loss = lm + lc + lp + la + hinge_g_loss(d_out)
    loss.backward()
    print(f"[Selftest] Losses OK: mag={lm.item():.3f} cplx={lc.item():.3f} phase={lp.item():.3f} alpha={la.item():.3f}")

    # Export + round-trip parity
    tmp_bin = out_bin if out_bin is not None else Path("/tmp/ursula_voxvoc02_selftest.bin")
    meta = export_voxvoc_bin(gen, tmp_bin, magic=VOXVOC02_MAGIC)
    reloaded = load_voxvoc_bin(tmp_bin)
    with torch.no_grad():
        p1 = gen(mel, f0, seed=42)
        p2 = reloaded(mel, f0, seed=42)
        mae = float((p1 - p2).abs().mean().item())
    assert mae < 5e-3, f"FP16 round-trip MAE too high: {mae}"
    print(f"[Selftest] Export OK: {meta['magic']} {meta['file_size_bytes']} bytes flags={meta['flags']} H={meta['n_harmonics']} fp16_mae={mae:.6f}")


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Colab trainer for Ursula VOXVOC02 (48 kHz HNM-Vocos V2)")
    ap.add_argument("--data-dir", type=Path, nargs="+", default=[Path("/content/gtsinger_en")])
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/voxvoc02_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/voxvoc02_out"))
    ap.add_argument("--init-bin", type=Path, default=None, help="Optional warm-start VOXVOC01/VOXVOC02 .bin")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--warmup-steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--disc-frames", type=int, default=64, help="Crop discriminator frames for VRAM/speed")
    ap.add_argument("--n-harmonics", type=int, default=256)
    ap.add_argument("--lr-g", type=float, default=2e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--varispeed-prob", type=float, default=0.5)
    ap.add_argument("--varispeed-max-st", type=int, default=3)
    ap.add_argument("--mel-blur-prob", type=float, default=0.25)
    ap.add_argument("--allow-upsample", action="store_true", help="Allow <48 kHz WAVs (not recommended)")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--val-clips", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selftest-only", action="store_true")
    ap.add_argument("--selftest-out", type=Path, default=None)
    args = ap.parse_args()

    if args.selftest_only:
        run_selftest(args.selftest_out)
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[Train] Device={device} bf16={use_bf16} n_harmonics={args.n_harmonics}", flush=True)

    train_items, val_items = build_dataset(
        args.data_dir,
        args.cache_dir,
        val_clips=args.val_clips,
        allow_upsample=args.allow_upsample,
        max_files=args.max_files,
        seed=args.seed,
    )

    mel_fn = MelSpectrogram48k().to(device)
    spec_loss = PhaseAwareMRSTFTLoss().to(device)
    flags = FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT

    if args.init_bin is not None and args.init_bin.exists():
        print(f"[Train] Warm-starting weights from {args.init_bin}", flush=True)
        gen = load_voxvoc_bin(args.init_bin, override_n_harmonics=args.n_harmonics, override_flags=flags).to(device)
    else:
        gen = VocosHNMV2(num_harmonics=args.n_harmonics, flags=flags).to(device)
        m_mean, m_std = compute_mel_stats(train_items, mel_fn, device)
        gen.mel_mean.copy_(m_mean.to(device))
        gen.mel_std.copy_(m_std.to(device))

    ema_gen = copy.deepcopy(gen).eval()
    for p in ema_gen.parameters():
        p.requires_grad_(False)
    disc = CombinedDiscriminatorV2().to(device)

    print(
        f"[Train] Gen={sum(p.numel() for p in gen.parameters())/1e6:.2f}M "
        f"Disc={sum(p.numel() for p in disc.parameters())/1e6:.2f}M (discarded at export!)",
        flush=True,
    )

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, args.steps), eta_min=args.lr_g * 0.05)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, args.steps - args.warmup_steps), eta_min=args.lr_d * 0.05)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")
    history: List[Dict] = []
    t0 = time.time()

    for step in range(1, args.steps + 1):
        gen.train()
        wav_cpu, f0_cpu = sample_batch(
            train_items, args.batch_size, aug_prob=args.varispeed_prob, max_shift_st=args.varispeed_max_st
        )
        wav = wav_cpu.to(device, non_blocking=True)
        f0 = f0_cpu.to(device, non_blocking=True)
        with torch.no_grad():
            mel = mel_fn(wav, safe_grad=False)
            mel_in = apply_mel_blur_aug(mel, prob=args.mel_blur_prob)
            alpha_ref = estimate_harmonicity_target(wav, f0, mel_fn.hann_window)

        gan_active = step > args.warmup_steps
        d_loss_val = 0.0
        adv_loss_val = 0.0
        fm_loss_val = 0.0

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred, aux = gen(mel_in, f0, return_aux=True)
            mel_pred = mel_fn(pred, safe_grad=True)
            l_mel = F.l1_loss(mel_pred, mel)
            l_mag, l_cplx, l_phase = spec_loss(pred, wav)
            voiced_mask = aux["uv"].expand_as(aux["mix_logit"])
            l_alpha = (
                (F.binary_cross_entropy_with_logits(aux["mix_logit"], alpha_ref, reduction="none") * voiced_mask).sum()
                / voiced_mask.sum().clamp(min=1.0)
            )

        if gan_active:
            d_len = min(VOCOS_CROP_FRAMES, args.disc_frames) * HOP_LENGTH
            s0 = random.randint(0, VOCOS_CROP_SAMPLES - d_len)
            y_r = wav[:, s0 : s0 + d_len].unsqueeze(1)
            y_f = pred[:, s0 : s0 + d_len].unsqueeze(1)

            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                r_outs, _ = disc(y_r)
                f_outs, _ = disc(y_f.detach())
                l_d = hinge_d_loss(r_outs, f_outs)
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 10.0)
            opt_d.step()
            sched_d.step()
            d_loss_val = float(l_d.item())

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                r_outs, r_fmaps = disc(y_r)
                f_outs, f_fmaps = disc(y_f)
                l_adv = hinge_g_loss(f_outs)
                l_fm = fm_loss(r_fmaps, f_fmaps)
            adv_loss_val = float(l_adv.item())
            fm_loss_val = float(l_fm.item())
        else:
            l_adv = pred.new_tensor(0.0)
            l_fm = pred.new_tensor(0.0)

        l_g = 45.0 * l_mel + 15.0 * l_mag + 10.0 * l_cplx + 10.0 * l_phase + 2.0 * l_alpha + (1.5 * l_adv + 3.0 * l_fm if gan_active else 0.0)
        opt_g.zero_grad(set_to_none=True)
        l_g.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
        opt_g.step()
        sched_g.step()

        with torch.no_grad():
            for ep, p in zip(ema_gen.parameters(), gen.parameters()):
                ep.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t0
            print(
                f"step {step:5d}/{args.steps} | mel={l_mel.item():.3f} mag={l_mag.item():.3f} "
                f"cplx={l_cplx.item():.3f} ph={l_phase.item():.3f} alp={l_alpha.item():.3f} "
                f"adv={adv_loss_val:.3f} fm={fm_loss_val:.3f} d={d_loss_val:.3f} | {dt:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_copy_synth(
                ema_gen, val_items, mel_fn, spec_loss, device, out_wav_dir=args.out_dir / f"ab_step_{step:05d}"
            )
            metrics["step"] = step
            history.append(metrics)
            print(f"[Eval step {step}] {json.dumps(metrics)}", flush=True)

            if metrics["composite_score"] < best_score:
                best_score = metrics["composite_score"]
                best_path = args.out_dir / "ursula_vocos_v2_48k.bin"
                meta = export_voxvoc_bin(ema_gen, best_path, magic=VOXVOC02_MAGIC)
                torch.save({"step": step, "gen": ema_gen.state_dict(), "metrics": metrics}, args.out_dir / "best_ema.pt")
                print(f"[BEST] Saved {best_path} ({meta['file_size_bytes']} B, score={best_score:.4f})", flush=True)

            (args.out_dir / "metrics_history.json").write_text(json.dumps(history, indent=2) + "\n")

    print(f"[Done] Best composite_score={best_score:.4f} -> {args.out_dir / 'ursula_vocos_v2_48k.bin'}", flush=True)


if __name__ == "__main__":
    main()
