#!/usr/bin/env python3
"""Studio-Glass VOXVOC03-128-GAN Trainer (48 kHz, 128-Mel, n_fft=2048, flags=15).

Trains Ursula's Studio-Glass `VOXVOC03-128-GAN` neural vocoder — designed to
completely destroy the "8 kbps MP3 / buzzy radio" ceiling — while exporting a
100% drop-in `VOXVOC02` binary (`<8s14I` header: `n_mels=128, dim=512,
hidden_dim=1536, n_blocks=12, dw_kernel=7, embed_kernel=7, n_fft=2048,
hop_length=240, sample_rate=48000, n_harmonics=256, in_channels=130,
head_out_dim=4100, flags=15`) that runs natively in Ursula's zero-dep pure-Rust
`crates/ursula-engine/src/vocos.rs` runtime!

Architecture & Training-Only Supervision (ZERO extra runtime bytes in Rust!):
  1. Generator (`Vocos48kV3`):
     - `dim=512, hidden_dim=1536, n_blocks=12, dw_kernel=7, embed_kernel=7`
     - `n_mels=128, n_fft=2048, hop_length=240, sr=48000, n_harmonics=256`
     - `in_channels=130 (128 + log2_f0 + uv)`, `head_out_dim=4100 (4 * 1025)`
     - `flags=15`:
       - `FLAG_CARRIER_COVERAGE_MASK` (1<<0): leakage floor `(max_mag * 1e-3).max(1e-6)`
       - `FLAG_NOISE_RESIDUAL_WEIGHT` (1<<1): raised-cosine 500 Hz fade power-conserving blend
       - `FLAG_LF_CARRIER`            (1<<2): Fant LF glottal spectral tilt
         `1 / (h * sqrt(1 + (h/4)^2))` unit-RMS normalized (`sqrt(2 / sum(w^2))`)
       - `FLAG_PHASE_MOD_NOISE`       (1<<3): glottal open-phase synchronous noise modulation
         `(0.35 + 0.65 * (0.5 - 0.5 * cos(phi))) * 1.4024301` on voiced frames
  2. Full Adversarial GAN Discriminators (discarded at export):
     - `MPD`: Multi-Period Discriminator (`periods=[2, 3, 5, 7, 11]`, weight-norm 2D convs)
     - `MRD`: Multi-Resolution STFT Discriminator (`n_fft=[512, 1024, 2048]`, log-mag 2D convs)
     - `MS-SB-HF`: Multi-Scale Sub-Band High-Frequency Discriminator explicitly splitting
       `0–4 kHz`, `4–10 kHz`, `10–20 kHz` separately across `[1024, 2048]` STFT scales to
       hunt down & destroy MP3 high-band swishing and metallic vocoder buzz!
     - Supports Hinge or LSGAN adversarial loss + L1 Feature Matching (`weight=2.0`)
       with `--gan-start-step` warmup so the generator locks phase cleanly first.
  3. Reconstruction & Perceptual Physics Losses (all fp32-safe on CUDA BF16 & Apple M5 MPS):
     - `AntiWrappingPhaseLoss` (`FreeV`, `arXiv:2406.08196`): `AW(dphi) = |dphi - 2*pi*round(dphi/(2*pi))|`
       on Instantaneous Phase (IP), Group Delay (GD, `df`), and Instantaneous Angular Frequency (IAF, `dt`)
     - 128-Mel L1 + HF-Mel L1 (`~4–20 kHz`)
     - 5-Scale Phase-Aware MR-STFT (`256, 512, 1024, 2048, 4096`)
     - Differentiable `InterHarmonicVoidLoss` (`E_ih`) + `SoftPiriformBalanceLoss`
     - Harmonicity `alpha` BCE on voiced frames
  4. Dataset Hygiene & OOF Conditioning:
     - Arbitrary raw 48 kHz Pure-SynthV WAV folders (`--wav-dirs dir1,dir2,...`)
     - SHA-256 content deduplication + strict `*-fresh-*` held-out exclusion
     - Optional `--oof-mel-dir` for 50% real `VOXFLOW3-128` `[128, T]` OOF mel conditioning
       (with calibrated 128-mel smoothing fallback when `.npy` is absent)
     - Atomic `.tmp` `VOXVOC02` export + `.sha256` sidecar + JSON report.
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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

SCRIPT_DIR = Path(__file__).resolve().parent
URSULA_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mel_128 import (  # noqa: E402
    FMAX,
    FMIN,
    HF_MEL_START_BIN,
    HOP_LENGTH,
    LOG_CLAMP_MIN,
    N_BINS,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    STFT_PAD,
    WIN_LENGTH,
    MelSpectrogram48k128,
    mel_center_freqs_hz,
    reflect_pad_1d_torch,
)

# ---------------------------------------------------------------------------
# Exact Locked Studio-Glass VOXVOC03-128 Contract (`VOXVOC02` Binary Format!)
# ---------------------------------------------------------------------------
VOXVOC01_MAGIC = b"VOXVOC01"
VOXVOC02_MAGIC = b"VOXVOC02"
VOXVOC_HEADER_BYTES = 64

FLAG_CARRIER_COVERAGE_MASK = 1 << 0   # 1
FLAG_NOISE_RESIDUAL_WEIGHT = 1 << 1   # 2
FLAG_LF_CARRIER = 1 << 2              # 4
FLAG_PHASE_MOD_NOISE = 1 << 3         # 8
FLAG_MICRO_JITTER = 1 << 4            # 16
DEFAULT_FLAGS = (
    FLAG_CARRIER_COVERAGE_MASK
    | FLAG_NOISE_RESIDUAL_WEIGHT
    | FLAG_LF_CARRIER
    | FLAG_PHASE_MOD_NOISE
)  # 15
FLAGS_V3_STUDIO_GLASS = DEFAULT_FLAGS | FLAG_MICRO_JITTER  # 31

VOCOS3_N_MELS = N_MELS                # 128
VOCOS3_DIM = 512
VOCOS3_HIDDEN_DIM = 1536
VOCOS3_N_BLOCKS = 12
VOCOS3_DW_KERNEL = 7
VOCOS3_EMBED_KERNEL = 7
VOCOS3_N_FFT = N_FFT                  # 2048
VOCOS3_HOP_LENGTH = HOP_LENGTH        # 240
VOCOS3_SAMPLE_RATE = SAMPLE_RATE      # 48000
VOCOS3_N_HARMONICS = 256
VOCOS3_N_BINS = N_BINS                # 1025
VOCOS3_IN_CH = VOCOS3_N_MELS + 2      # 130
VOCOS3_OUT_CH = 4 * VOCOS3_N_BINS     # 4100
VOCOS3_LN_EPS = 1e-6

# Exact physics constants matching `crates/ursula-engine/src/vocos.rs`
HARMONIC_LEAKAGE_FLOOR_RATIO = 1e-3
DEFAULT_COVERAGE_FADE_HZ = 500.0
NYQUIST_GUARD_HZ = 22000.0
NATIVE_SR_NYQUIST_FRAC = 0.48
VALID_MAX_HZ_CAP = 24000.0
FULLBAND_MASK_BYPASS_HZ = 23000.0
MEL_MASK_MAX_HZ = 20000.0
HF_MEL_SKIP_MAX_HZ = 12500.0
DEFAULT_LOW_BAND_SR = 24000
LF_CARRIER_H_KNEE = 4.0
PHASE_MOD_BASE = 0.35
PHASE_MOD_DEPTH = 0.65
PHASE_MOD_RMS_NORM = 1.4024301

# Exact `FLAG_MICRO_JITTER` constants matching `crates/ursula-engine/src/vocos.rs`
MICRO_JITTER_RMS_CENTS = 4.5
MICRO_JITTER_N_COMPONENTS = 16
MICRO_JITTER_F_MIN_HZ = 6.0
MICRO_JITTER_F_SPAN_HZ = 10.0
MICRO_JITTER_PHASE_STEP = 2.3999632
MICRO_JITTER_PHASE_OFFSET = 0.7
MICRO_JITTER_RAW_RMS = 2.8284271
GCI_PHI_SHIFT = 0.25
ENV_GCI_RMS_NORM = 0.64328857
NOISE_SOFT_CLIP_SIGMA = 2.8

VOCOS3_CROP_FRAMES = 128
VOCOS3_CROP_SAMPLES = VOCOS3_CROP_FRAMES * VOCOS3_HOP_LENGTH  # 30,720 = 0.64 s

FORBIDDEN_NON_SYNTHV_TOKENS = ("gtsinger", "nus48e", "suno", "vctk", "tinysol", "guitarset")
CANONICAL_SYNTHV_VOICES = frozenset(
    {"natalie_2", "hayden_2", "ritchy_2", "sheena_2", "mo_xu", "kevin", "nyl_ii", "solaria"}
)


def compute_expected_voxvoc_bytes(
    n_mels: int = VOCOS3_N_MELS,
    dim: int = VOCOS3_DIM,
    hidden_dim: int = VOCOS3_HIDDEN_DIM,
    n_blocks: int = VOCOS3_N_BLOCKS,
    dw_kernel: int = VOCOS3_DW_KERNEL,
    embed_kernel: int = VOCOS3_EMBED_KERNEL,
    n_fft: int = VOCOS3_N_FFT,
) -> int:
    """Return exact `VOXVOC02` file size in bytes for arbitrary valid dimensions."""
    in_ch = n_mels + 2
    out_ch = 4 * (n_fft // 2 + 1)
    n_f16 = (
        dim * in_ch * embed_kernel
        + n_blocks * (dim * dw_kernel + hidden_dim * dim + dim * hidden_dim)
        + out_ch * dim
    )
    n_f32 = (
        2 * n_mels
        + dim  # embed_conv.bias
        + 2 * dim  # embed_norm
        + n_blocks * (dim + 2 * dim + hidden_dim + dim + dim)
        + 2 * dim  # final_norm
        + out_ch  # head.bias
    )
    return VOXVOC_HEADER_BYTES + n_f16 * 2 + n_f32 * 4


EXPECTED_VOXVOC03_BYTES = compute_expected_voxvoc_bytes()  # 43,189,328 bytes


# ---------------------------------------------------------------------------
# Atomic I/O & SHA-256 Helpers
# ---------------------------------------------------------------------------
def compute_sha256_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def write_sha256_sidecar(path: Path) -> Tuple[Path, str]:
    digest = compute_sha256_file(path)
    sidecar = path.with_name(path.name + ".sha256")
    atomic_write_text(sidecar, f"{digest}  {path.name}\n")
    return sidecar, digest


# ---------------------------------------------------------------------------
# Native-Sample-Rate High-Band Loss Masking Helpers
# ---------------------------------------------------------------------------
def compute_valid_max_hz(native_sr: Union[int, float]) -> float:
    """Return per-clip supervised Nyquist ceiling: `min(24000.0, 0.48 * native_sr)`."""
    return float(min(VALID_MAX_HZ_CAP, NATIVE_SR_NYQUIST_FRAC * max(0.0, float(native_sr))))


def _normalize_valid_max_hz(
    valid_max_hz: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Return float32 `[B]` tensor iff any sample needs masking (`< 23 kHz`), else `None`."""
    if valid_max_hz is None:
        return None
    vmh = torch.as_tensor(valid_max_hz, device=device, dtype=torch.float32).reshape(-1)
    if vmh.numel() == 1:
        vmh = vmh.expand(batch_size)
    elif vmh.numel() != batch_size:
        raise ValueError(
            f"valid_max_hz must have 1 or batch_size={batch_size} elements, got {vmh.numel()}"
        )
    if bool((vmh < FULLBAND_MASK_BYPASS_HZ).any().item()):
        return vmh
    return None


def _apply_nyquist_mask_wav(
    x: torch.Tensor,
    valid_max_hz: Optional[torch.Tensor],
    sample_rate: int = SAMPLE_RATE,
) -> torch.Tensor:
    """Per-sample rfft low-pass mask for time-domain discriminators (MPD) on low-band clips."""
    is_3d = x.ndim == 3
    x_2d = x.squeeze(1) if is_3d else x
    vmh = _normalize_valid_max_hz(valid_max_hz, x_2d.shape[0], x_2d.device)
    if vmh is None:
        return x
    n = x_2d.shape[-1]
    dev_type = x_2d.device.type if x_2d.device.type in ("cuda", "cpu", "mps") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        xf = x_2d.float()
        spec = torch.fft.rfft(xf, n=n, dim=-1)
        freqs = torch.fft.rfftfreq(n, d=1.0 / float(sample_rate)).to(
            device=xf.device, dtype=torch.float32
        )
        fmask = (freqs.unsqueeze(0) <= vmh.unsqueeze(1)).to(torch.float32)
        x_lp = torch.fft.irfft(spec * fmask, n=n, dim=-1)
        needs_mask = (vmh < FULLBAND_MASK_BYPASS_HZ).unsqueeze(1)
        out = torch.where(needs_mask, x_lp, xf).to(dtype=x.dtype)
    return out.unsqueeze(1) if is_3d else out


def compute_masked_mel_losses(
    mel_pred: torch.Tensor,
    mel_gt: torch.Tensor,
    valid_max_hz: Optional[torch.Tensor] = None,
    mel_centers_hz: Optional[torch.Tensor] = None,
    hf_start_bin: int = HF_MEL_START_BIN,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample Nyquist-masked `mel_l1` and `hf_mel_l1`.

    - All samples `>= 23000 Hz` (or `valid_max_hz=None`): exact unmasked `F.l1_loss`.
    - Samples `< 20000 Hz`: mask mel bins with center freq `> valid_max_hz`.
    - Samples `<= 12500 Hz`: skip `hf_mel_l1` contribution completely (weight 0).
    """
    vmh = _normalize_valid_max_hz(valid_max_hz, mel_pred.shape[0], mel_pred.device)
    if vmh is None:
        return (
            F.l1_loss(mel_pred, mel_gt),
            F.l1_loss(mel_pred[:, hf_start_bin:, :], mel_gt[:, hf_start_bin:, :]),
        )
    if mel_centers_hz is None:
        fc = torch.from_numpy(mel_center_freqs_hz(n_mels=mel_pred.shape[1])).to(
            device=mel_pred.device, dtype=torch.float32
        )
    else:
        fc = mel_centers_hz.to(device=mel_pred.device, dtype=torch.float32)

    B, C, T = mel_pred.shape
    use_mel_mask = (vmh < MEL_MASK_MAX_HZ).unsqueeze(1)  # [B, 1]
    mel_bin_valid = torch.where(
        use_mel_mask,
        (fc.unsqueeze(0) <= vmh.unsqueeze(1)).to(torch.float32),
        torch.ones((B, C), device=mel_pred.device, dtype=torch.float32),
    ).unsqueeze(-1)  # [B, C, 1]

    diff = (mel_pred.float() - mel_gt.float()).abs()
    per_sample_mel = (diff * mel_bin_valid).sum(dim=(1, 2)) / (
        mel_bin_valid.sum(dim=(1, 2)) * float(T)
    ).clamp(min=1.0)
    l_mel = per_sample_mel.mean()

    hf_bin_valid = mel_bin_valid[:, hf_start_bin:, :]
    hf_diff = diff[:, hf_start_bin:, :]
    per_sample_hf = (hf_diff * hf_bin_valid).sum(dim=(1, 2)) / (
        hf_bin_valid.sum(dim=(1, 2)) * float(T)
    ).clamp(min=1.0)
    hf_sample_w = (vmh > HF_MEL_SKIP_MAX_HZ).to(torch.float32)
    hf_denom = hf_sample_w.sum()
    if float(hf_denom.item()) > 0.0:
        l_hf_mel = (per_sample_hf * hf_sample_w).sum() / hf_denom
    else:
        l_hf_mel = mel_pred.new_tensor(0.0, dtype=torch.float32)
    return l_mel, l_hf_mel


# ---------------------------------------------------------------------------
# Exact Physics Carrier & Vocos48kV3 Generator (`flags=15`, Rust Parity!)
# ---------------------------------------------------------------------------
def build_harmonic_weights(num_harmonics: int, use_lf: bool) -> torch.Tensor:
    """Exact match to `build_harmonic_weights()` in `crates/ursula-engine/src/vocos.rs`.

    - `use_lf=False`: `1 / sqrt(h)` for `h = 1..num_harmonics`
    - `use_lf=True` (`FLAG_LF_CARRIER`): Fant LF glottal spectral tilt
      `1 / (h * sqrt(1 + (h / 4.0)^2))` unit-RMS normalized (`sqrt(2.0 / sum(w^2))`).
    """
    n_harm = int(num_harmonics)
    if n_harm <= 0:
        return torch.zeros(0, dtype=torch.float32)
    h = np.arange(1, n_harm + 1, dtype=np.float64)
    if not use_lf:
        return torch.from_numpy((1.0 / np.sqrt(h)).astype(np.float32))
    ratio = h / float(LF_CARRIER_H_KNEE)
    raw = 1.0 / (h * np.sqrt(1.0 + ratio * ratio))
    sum_sq = float(np.sum(raw * raw))
    scale = math.sqrt(2.0 / sum_sq) if sum_sq > 0.0 else 0.0
    return torch.from_numpy((raw * scale).astype(np.float32))


def raised_cosine_coverage_mask(
    freqs_hz: torch.Tensor,
    f_cov: torch.Tensor,
    fade_hz: float = DEFAULT_COVERAGE_FADE_HZ,
) -> torch.Tensor:
    """Exact match to `coverage_mask()` in `crates/ursula-engine/src/vocos.rs`."""
    f = freqs_hz.view(1, -1, 1)
    f_start = torch.clamp(f_cov - fade_hz, min=0.0)
    span = torch.clamp(f_cov - f_start, min=1e-6)
    x = torch.clamp((f - f_start) / span, 0.0, 1.0)
    mask = 0.5 * (1.0 + torch.cos(math.pi * x))
    mask = torch.where(f >= f_cov, torch.zeros_like(mask), mask)
    mask = torch.where(f <= f_start, torch.ones_like(mask), mask)
    mask = torch.where(f_cov <= 0.0, torch.zeros_like(mask), mask)
    return mask


def micro_jitter_cents_f32(
    n_frames: int,
    hop_length: int = VOCOS3_HOP_LENGTH,
    sample_rate: int = VOCOS3_SAMPLE_RATE,
) -> np.ndarray:
    """Analytical 16-cosine `6-16 Hz` `4.5c` RMS micro-flutter matching `vocos.rs::micro_jitter_cents`."""
    if n_frames <= 0 or hop_length <= 0 or sample_rate <= 0:
        return np.zeros(max(0, int(n_frames)), dtype=np.float32)
    idx = np.arange(int(n_frames), dtype=np.float64)
    # Match Rust: `let t_sec = ((frame_idx as f64) * (hop as f64) / (sr as f64)) as f32;`
    t_sec = (idx * float(hop_length) / float(sample_rate)).astype(np.float32).astype(np.float64)
    step_hz = float(MICRO_JITTER_F_SPAN_HZ) / float(MICRO_JITTER_N_COMPONENTS - 1)
    m = np.arange(MICRO_JITTER_N_COMPONENTS, dtype=np.float64)
    f_m = float(MICRO_JITTER_F_MIN_HZ) + m * step_hz
    phi_m = (
        m.astype(np.float32) * np.float32(MICRO_JITTER_PHASE_STEP)
        + np.float32(MICRO_JITTER_PHASE_OFFSET)
    ).astype(np.float64)
    cycles = np.remainder(t_sec[:, None] * f_m[None, :], 1.0)
    angle = (2.0 * math.pi) * cycles + phi_m[None, :]
    raw = np.sum(np.cos(angle), axis=1)
    return (float(MICRO_JITTER_RMS_CENTS) * raw / float(MICRO_JITTER_RAW_RMS)).astype(np.float32)


def apply_micro_jitter_f0_torch(
    f0_hz: torch.Tensor,
    hop_length: int = VOCOS3_HOP_LENGTH,
    sample_rate: int = VOCOS3_SAMPLE_RATE,
    jit_cache: Optional[Dict[Tuple[int, int, int], np.ndarray]] = None,
) -> torch.Tensor:
    """Exact match to `resolve_carrier_f0(..., use_micro_jitter=true)` in `vocos.rs`."""
    T = int(f0_hz.shape[-1])
    if T == 0 or hop_length <= 0 or sample_rate <= 0:
        return f0_hz
    key = (T, int(hop_length), int(sample_rate))
    jit_np: Optional[np.ndarray] = None
    if jit_cache is not None:
        jit_np = jit_cache.get(key)
    if jit_np is None:
        jit_np = micro_jitter_cents_f32(T, hop_length=hop_length, sample_rate=sample_rate)
        if jit_cache is not None:
            jit_cache[key] = jit_np
    jit = torch.from_numpy(jit_np).to(device=f0_hz.device, dtype=torch.float32)
    mult = torch.pow(2.0, jit / 1200.0).view(1, -1)
    f0_f = f0_hz.float()
    voiced = torch.isfinite(f0_f) & (f0_f > 40.0)
    warped = (f0_f * mult).clamp(min=40.001)
    return torch.where(voiced & torch.isfinite(warped), warped, f0_f)


def soft_clip_noise_torch(w: torch.Tensor) -> torch.Tensor:
    """Soft-clip Gaussian noise `2.8 * tanh(w / 2.8)` matching `vocos.rs::soft_clip_noise`."""
    sigma = float(NOISE_SOFT_CLIP_SIGMA)
    return torch.where(torch.isfinite(w), sigma * torch.tanh(w / sigma), torch.zeros_like(w))


def gci_burst_envelope_from_phase01_torch(phi_01_raw: torch.Tensor) -> torch.Tensor:
    """C1-smooth post-GCI turbulent burst envelope matching `vocos.rs::gci_burst_envelope_from_phase01`."""
    phi_01 = torch.remainder(phi_01_raw, 1.0)
    rise = 0.5 - 0.5 * torch.cos(math.pi * (phi_01 / 0.08).clamp(0.0, 1.0))
    tail = 0.5 - 0.5 * torch.cos(math.pi * ((1.0 - phi_01) / 0.10).clamp(0.0, 1.0))
    decay = torch.exp(-(phi_01 - 0.04).clamp(min=0.0) / 0.14)
    env = (0.15 + 2.20 * rise * tail * decay) / float(ENV_GCI_RMS_NORM)
    return torch.where(torch.isfinite(env), env, torch.ones_like(env))


class CarrierGenV3(nn.Module):
    """Exact 48 kHz HNM carrier matching Rust `vocos.rs` for `flags=15` AND `flags=31` (MPS + CUDA fp32-safe)."""

    def __init__(
        self,
        n_fft: int = VOCOS3_N_FFT,
        hop_length: int = VOCOS3_HOP_LENGTH,
        sample_rate: int = VOCOS3_SAMPLE_RATE,
        num_harmonics: int = VOCOS3_N_HARMONICS,
        flags: int = DEFAULT_FLAGS,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.sample_rate = int(sample_rate)
        self.stft_pad = (self.n_fft - self.hop_length) // 2
        self.n_bins = self.n_fft // 2 + 1
        self.num_harmonics = int(num_harmonics)
        self.flags = int(flags)

        self.register_buffer(
            "hann_window",
            torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32),
            persistent=False,
        )
        freqs = torch.linspace(0.0, self.sample_rate / 2.0, self.n_bins, dtype=torch.float32)
        self.register_buffer("bin_freqs", freqs, persistent=False)
        self._jit_cache: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._rebuild_harmonic_buffers()

    def _rebuild_harmonic_buffers(self) -> None:
        dev = self.hann_window.device if hasattr(self, "hann_window") else torch.device("cpu")
        use_lf = (self.flags & FLAG_LF_CARRIER) != 0
        weights = build_harmonic_weights(self.num_harmonics, use_lf=use_lf).to(dev)
        h_idx = torch.arange(1, self.num_harmonics + 1, dtype=torch.float32, device=dev)
        self.register_buffer("harm_weights", weights, persistent=False)
        self.register_buffer("h_idx", h_idx, persistent=False)

    def configure(self, num_harmonics: Optional[int] = None, flags: Optional[int] = None) -> None:
        changed = False
        if num_harmonics is not None and int(num_harmonics) != self.num_harmonics:
            self.num_harmonics = int(num_harmonics)
            changed = True
        if flags is not None and int(flags) != self.flags:
            self.flags = int(flags)
            changed = True
        if changed:
            self._rebuild_harmonic_buffers()

    @torch.no_grad()
    def _upsample_f0_and_phase_with_cycles(
        self, f0_hz: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `eval_f0_and_base_phasor` upsampling & float64 phase accumulation (MPS-safe)."""
        B, T = f0_hz.shape
        L = T * self.hop_length
        device = f0_hz.device
        f0_up = F.interpolate(
            f0_hz.unsqueeze(1).float(), size=L, mode="linear", align_corners=False
        ).squeeze(1)

        if device.type == "mps":
            cycles_cpu = torch.cumsum(
                f0_up.detach().cpu().to(torch.float64) / float(self.sample_rate), dim=1
            )
            cycles_mod1 = torch.remainder(cycles_cpu, 1.0)
            phi = (2.0 * math.pi * cycles_mod1).to(torch.float32).to(device)
            return f0_up, phi, cycles_mod1
        cycles = torch.cumsum(f0_up.to(torch.float64) / float(self.sample_rate), dim=1)
        cycles_mod1 = torch.remainder(cycles, 1.0)
        phi = (2.0 * math.pi * cycles_mod1).to(torch.float32)
        return f0_up, phi, cycles_mod1

    @torch.no_grad()
    def _upsample_f0_and_phase(self, f0_hz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact `eval_f0_and_base_phasor` upsampling & float64 phase accumulation (MPS-safe)."""
        f0_up, phi, _ = self._upsample_f0_and_phase_with_cycles(f0_hz)
        return f0_up, phi

    @torch.no_grad()
    def _harmonic_wave_exact(self, f0_up: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """Compute continuous-phase additive harmonic carrier [B, L] with LF or flat weights."""
        B, L = f0_up.shape
        device = f0_up.device
        if self.num_harmonics <= 0:
            return torch.zeros((B, L), device=device, dtype=torch.float32)

        voiced = (f0_up > 40.0).to(torch.float32)
        out = torch.zeros((B, L), device=device, dtype=torch.float32)
        block = 32
        for h0 in range(0, self.num_harmonics, block):
            h1 = min(self.num_harmonics, h0 + block)
            h_vec = self.h_idx[h0:h1].view(1, 1, -1)
            amp_vec = self.harm_weights[h0:h1].view(1, 1, -1)
            f_h = f0_up.unsqueeze(-1) * h_vec
            mask = (f_h < NYQUIST_GUARD_HZ).to(torch.float32)
            out += (torch.sin(phi.unsqueeze(-1) * h_vec) * (amp_vec * mask)).sum(dim=-1)
        return out * voiced

    @torch.no_grad()
    def _apply_phase_mod_noise(
        self,
        f0_hz: torch.Tensor,
        f0_up: torch.Tensor,
        phi: torch.Tensor,
        s_noise: torch.Tensor,
    ) -> torch.Tensor:
        """Exact match to `apply_phase_mod_noise()` in `crates/ursula-engine/src/vocos.rs`.

        Modulates `s_noise` synchronously with glottal open phase on voiced frames:
          `env(phi) = (0.35 + 0.65 * (0.5 - 0.5 * cos(phi))) * 1.4024301`
        leaving unvoiced frames bit-exact unchanged (`env = 1.0`).
        """
        f0_frame_up = f0_hz.float().repeat_interleave(self.hop_length, dim=1)
        voiced_mask = (f0_frame_up > 40.0) & (f0_up > 40.0)
        env = (PHASE_MOD_BASE + PHASE_MOD_DEPTH * (0.5 - 0.5 * torch.cos(phi))) * PHASE_MOD_RMS_NORM
        return torch.where(voiced_mask, s_noise * env, s_noise)

    def _stft_unit_phasor(
        self,
        x: torch.Tensor,
        leakage_floor_ratio: Optional[float],
    ) -> torch.Tensor:
        y_pad = reflect_pad_1d_torch(x, self.stft_pad)
        S = torch.stft(
            y_pad,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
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
        noise_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = f0_hz.shape
        L = T * self.hop_length
        device = f0_hz.device

        use_micro_jitter = (self.flags & FLAG_MICRO_JITTER) != 0
        use_phase_mod = (self.flags & FLAG_PHASE_MOD_NOISE) != 0
        if use_micro_jitter:
            f0_eff = apply_micro_jitter_f0_torch(
                f0_hz,
                hop_length=self.hop_length,
                sample_rate=self.sample_rate,
                jit_cache=self._jit_cache,
            )
            f0_up, phi, cycles_mod1 = self._upsample_f0_and_phase_with_cycles(f0_eff)
        else:
            f0_eff = f0_hz
            f0_up, phi = self._upsample_f0_and_phase(f0_eff)
            cycles_mod1 = None

        s_harm = self._harmonic_wave_exact(f0_up, phi)

        if noise_override is not None:
            s_noise = noise_override.to(device=device, dtype=torch.float32)
            if s_noise.ndim == 1:
                s_noise = s_noise.unsqueeze(0).expand(B, -1)
        elif seed is not None:
            g = torch.Generator(device="cpu")
            g.manual_seed(int(seed))
            s_noise = torch.randn((B, L), generator=g, dtype=torch.float32).to(device)
        else:
            s_noise = torch.randn((B, L), device=device, dtype=torch.float32)

        if not use_micro_jitter:
            if use_phase_mod:
                s_noise = self._apply_phase_mod_noise(f0_eff, f0_up, phi, s_noise)
        else:
            # Match `vocos.rs::apply_noise_carrier_modulation`:
            # soft-clip always; post-GCI burst modulation only when combined with FLAG_PHASE_MOD_NOISE.
            s_noise = soft_clip_noise_torch(s_noise)
            if use_phase_mod and cycles_mod1 is not None:
                f0_frame_up = f0_eff.float().repeat_interleave(self.hop_length, dim=1)
                voiced_mask = (f0_frame_up > 40.0) & (f0_up > 40.0)
                phi_01 = torch.remainder(cycles_mod1 - float(GCI_PHI_SHIFT), 1.0).to(
                    device=device, dtype=torch.float32
                )
                env = gci_burst_envelope_from_phase01_torch(phi_01)
                s_noise = torch.where(voiced_mask, s_noise * env, s_noise)

        use_leak_floor = (self.flags & FLAG_CARRIER_COVERAGE_MASK) != 0
        u_harm = self._stft_unit_phasor(
            s_harm, HARMONIC_LEAKAGE_FLOOR_RATIO if use_leak_floor else None
        )
        u_noise = self._stft_unit_phasor(s_noise, None)
        return u_harm, u_noise


class ConvNeXtBlock1d(nn.Module):
    """Exact `ConvNeXtBlock` matching Rust `crates/ursula-engine/src/vocos.rs`."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dw_kernel: int = 7,
        layer_scale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=dw_kernel, padding=dw_kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=VOCOS3_LN_EPS)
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


class Vocos48kV3(nn.Module):
    """Studio-Glass `VOXVOC03-128` 48 kHz HNM-Vocos Generator (100% drop-in `VOXVOC02` format)."""

    def __init__(
        self,
        n_mels: int = VOCOS3_N_MELS,
        dim: int = VOCOS3_DIM,
        hidden_dim: int = VOCOS3_HIDDEN_DIM,
        n_blocks: int = VOCOS3_N_BLOCKS,
        dw_kernel: int = VOCOS3_DW_KERNEL,
        embed_kernel: int = VOCOS3_EMBED_KERNEL,
        n_fft: int = VOCOS3_N_FFT,
        hop_length: int = VOCOS3_HOP_LENGTH,
        sample_rate: int = VOCOS3_SAMPLE_RATE,
        num_harmonics: int = VOCOS3_N_HARMONICS,
        flags: int = DEFAULT_FLAGS,
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.n_blocks = int(n_blocks)
        self.dw_kernel = int(dw_kernel)
        self.embed_kernel = int(embed_kernel)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.sample_rate = int(sample_rate)
        self.num_harmonics = int(num_harmonics)
        self.flags = int(flags)

        self.n_bins = self.n_fft // 2 + 1
        self.stft_pad = (self.n_fft - self.hop_length) // 2
        self.in_channels = self.n_mels + 2
        self.head_out_dim = 4 * self.n_bins

        self.register_buffer("mel_mean", torch.zeros(self.n_mels, dtype=torch.float32))
        self.register_buffer("mel_std", torch.ones(self.n_mels, dtype=torch.float32))
        self.register_buffer(
            "hann_window",
            torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "dc_nyq_mask",
            (torch.arange(self.n_bins).eq(0) | torch.arange(self.n_bins).eq(self.n_fft // 2)).view(
                1, -1, 1
            ),
            persistent=False,
        )

        self.carrier = CarrierGenV3(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            sample_rate=self.sample_rate,
            num_harmonics=self.num_harmonics,
            flags=self.flags,
        )

        self.embed_conv = nn.Conv1d(
            self.in_channels,
            self.dim,
            kernel_size=self.embed_kernel,
            padding=self.embed_kernel // 2,
        )
        self.embed_norm = nn.LayerNorm(self.dim, eps=VOCOS3_LN_EPS)
        self.blocks = nn.ModuleList(
            [ConvNeXtBlock1d(self.dim, self.hidden_dim, self.dw_kernel) for _ in range(self.n_blocks)]
        )
        self.final_norm = nn.LayerNorm(self.dim, eps=VOCOS3_LN_EPS)
        self.head = nn.Linear(self.dim, self.head_out_dim)

    def forward(
        self,
        mel: torch.Tensor,
        f0_hz: torch.Tensor,
        seed: Optional[int] = None,
        noise_override: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        B, C, T = mel.shape
        if C != self.n_mels:
            raise ValueError(f"Expected mel channels={self.n_mels}, got {C}")

        mel_norm = (mel - self.mel_mean.view(1, -1, 1)) / self.mel_std.view(1, -1, 1).clamp(min=1e-5)
        uv = (f0_hz > 40.0).to(mel.dtype)
        log2_f0 = torch.where(
            f0_hz > 40.0,
            torch.log2(f0_hz.clamp(min=40.0) / 220.0).clamp(-3.0, 3.0),
            torch.zeros_like(f0_hz),
        )
        x = torch.cat([mel_norm, log2_f0.unsqueeze(1), uv.unsqueeze(1)], dim=1)
        x = self.embed_conv(x)
        x = self.embed_norm(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x.transpose(1, 2))
        head_out = self.head(x).transpose(1, 2)  # [B, head_out_dim=4100, T]

        # Strictly fp32 complex HNM synthesis / IRFFT / OLA for CUDA BF16 & Apple M5 MPS safety
        dev_type = mel.device.type if mel.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            log_mag, mix_logit, p_re, p_im = torch.chunk(head_out.float(), 4, dim=1)
            mag = torch.exp(log_mag.clamp(-11.5, 5.0))
            uv_f = uv.float().unsqueeze(1)
            alpha = torch.sigmoid(mix_logit) * uv_f

            inv_p = torch.rsqrt(p_re.square() + p_im.square() + 1e-8)
            p_vt = torch.complex(p_re * inv_p, p_im * inv_p)

            u_harm, u_noise = self.carrier(
                f0_hz.float(), seed=seed, noise_override=noise_override
            )
            uh_rot = u_harm * p_vt

            if (self.flags & FLAG_NOISE_RESIDUAL_WEIGHT) != 0:
                f_cov = torch.where(
                    uv_f > 0.0,
                    torch.clamp(
                        float(self.num_harmonics) * f0_hz.float().unsqueeze(1),
                        max=NYQUIST_GUARD_HZ,
                    ),
                    torch.zeros_like(uv_f),
                )
                mask = raised_cosine_coverage_mask(
                    self.carrier.bin_freqs, f_cov, DEFAULT_COVERAGE_FADE_HZ
                )
                a_eff = alpha * mask
            else:
                a_eff = alpha

            w_h = torch.sqrt(a_eff + 1e-8)
            w_n = torch.sqrt(1.0 - a_eff + 1e-8)
            Z = mag * (w_h * uh_rot + w_n * u_noise)
            Z = torch.complex(Z.real, Z.imag.masked_fill(self.dc_nyq_mask, 0.0))

            frames = torch.fft.irfft(Z, n=self.n_fft, dim=1) * self.hann_window.view(1, -1, 1)
            L = T * self.hop_length
            pad_L = L + 2 * self.stft_pad
            wav_pad = (
                F.fold(
                    frames,
                    output_size=(1, pad_L),
                    kernel_size=(1, self.n_fft),
                    stride=(1, self.hop_length),
                )
                .squeeze(1)
                .squeeze(1)
            )
            win_sq = self.hann_window.square().view(1, self.n_fft, 1).expand(B, self.n_fft, T)
            env = (
                F.fold(
                    win_sq,
                    output_size=(1, pad_L),
                    kernel_size=(1, self.n_fft),
                    stride=(1, self.hop_length),
                )
                .squeeze(1)
                .squeeze(1)
            )
            wav = (
                wav_pad[:, self.stft_pad : self.stft_pad + L]
                / env[:, self.stft_pad : self.stft_pad + L].clamp(min=1e-8)
            ).clamp(-0.999, 0.999)

        if return_aux:
            return wav, {"mix_logit": mix_logit, "mag": mag, "alpha": alpha, "uv": uv_f}
        return wav


# ---------------------------------------------------------------------------
# Drop-In `VOXVOC02` Binary Load & Atomic Export (Exact Inverse Pair!)
# ---------------------------------------------------------------------------
def load_voxvoc02_bin(
    bin_path: Union[str, Path],
    model: Optional[Vocos48kV3] = None,
    override_n_harmonics: Optional[int] = None,
    override_flags: Optional[int] = None,
) -> Vocos48kV3:
    """Load any valid `VOXVOC01`/`VOXVOC02` binary (80-mel or 128-mel, n_fft=1024 or 2048)."""
    p = Path(bin_path)
    if not p.is_file():
        raise FileNotFoundError(f"VOXVOC02 binary not found: {p}")
    data = p.read_bytes()
    if len(data) < VOXVOC_HEADER_BYTES:
        raise ValueError(f"VOXVOC02 binary too short ({len(data)} bytes): {p}")

    hdr = struct.unpack_from("<8s14I", data, 0)
    magic = hdr[0]
    if magic not in (VOXVOC01_MAGIC, VOXVOC02_MAGIC):
        raise ValueError(f"Invalid VOXVOC magic {magic!r} in {p}")
    (
        n_mels,
        dim,
        hidden_dim,
        n_blocks,
        dw_k,
        emb_k,
        n_fft,
        hop,
        sr,
        n_harm,
        in_ch,
        out_ch,
        flags,
        _reserved,
    ) = hdr[1:]

    if in_ch != n_mels + 2:
        raise ValueError(f"Invalid VOXVOC header in_channels={in_ch} != n_mels({n_mels}) + 2")
    if out_ch != 4 * (n_fft // 2 + 1):
        raise ValueError(f"Invalid VOXVOC header head_out_dim={out_ch} != 4*(n_fft/2 + 1)")

    eff_harm = int(override_n_harmonics) if override_n_harmonics is not None else int(n_harm)
    eff_flags = int(override_flags) if override_flags is not None else int(flags)

    if model is None:
        model = Vocos48kV3(
            n_mels=n_mels,
            dim=dim,
            hidden_dim=hidden_dim,
            n_blocks=n_blocks,
            dw_kernel=dw_k,
            embed_kernel=emb_k,
            n_fft=n_fft,
            hop_length=hop,
            sample_rate=sr,
            num_harmonics=eff_harm,
            flags=eff_flags,
        )
    else:
        arch_model = (
            model.n_mels,
            model.dim,
            model.hidden_dim,
            model.n_blocks,
            model.dw_kernel,
            model.embed_kernel,
            model.n_fft,
            model.hop_length,
            model.sample_rate,
        )
        arch_bin = (n_mels, dim, hidden_dim, n_blocks, dw_k, emb_k, n_fft, hop, sr)
        if arch_model != arch_bin:
            raise ValueError(f"Model architecture mismatch: model={arch_model} vs bin={arch_bin}")
        model.num_harmonics = eff_harm
        model.flags = eff_flags
        model.carrier.configure(num_harmonics=eff_harm, flags=eff_flags)

    cur = VOXVOC_HEADER_BYTES

    def _r16(shape: Tuple[int, ...], target: torch.Tensor) -> None:
        nonlocal cur
        n = int(np.prod(shape))
        byte_len = n * 2
        if cur + byte_len > len(data):
            raise ValueError(f"Unexpected EOF reading f16 {shape} at offset {cur}")
        arr = np.frombuffer(data, dtype="<f2", count=n, offset=cur).astype(np.float32).copy()
        cur += byte_len
        t = torch.from_numpy(arr.reshape(shape)).to(device=target.device, dtype=target.dtype)
        target.copy_(t)

    def _r32(shape: Tuple[int, ...], target: torch.Tensor) -> None:
        nonlocal cur
        n = int(np.prod(shape))
        byte_len = n * 4
        if cur + byte_len > len(data):
            raise ValueError(f"Unexpected EOF reading f32 {shape} at offset {cur}")
        arr = np.frombuffer(data, dtype="<f4", count=n, offset=cur).copy()
        cur += byte_len
        t = torch.from_numpy(arr.reshape(shape)).to(device=target.device, dtype=target.dtype)
        target.copy_(t)

    with torch.no_grad():
        _r32((n_mels,), model.mel_mean)
        _r32((n_mels,), model.mel_std)
        _r16((dim, in_ch, emb_k), model.embed_conv.weight)
        _r32((dim,), model.embed_conv.bias)
        _r32((dim,), model.embed_norm.weight)
        _r32((dim,), model.embed_norm.bias)
        for blk in model.blocks:
            _r16((dim, 1, dw_k), blk.dwconv.weight)
            _r32((dim,), blk.dwconv.bias)
            _r32((dim,), blk.norm.weight)
            _r32((dim,), blk.norm.bias)
            _r16((hidden_dim, dim), blk.pwconv1.weight)
            _r32((hidden_dim,), blk.pwconv1.bias)
            _r16((dim, hidden_dim), blk.pwconv2.weight)
            _r32((dim,), blk.pwconv2.bias)
            _r32((dim,), blk.gamma)
        _r32((dim,), model.final_norm.weight)
        _r32((dim,), model.final_norm.bias)
        _r16((out_ch, dim), model.head.weight)
        _r32((out_ch,), model.head.bias)

    if cur != len(data):
        raise ValueError(f"VOXVOC02 trailing/unconsumed bytes: read {cur} != file {len(data)}")
    return model


def export_voxvoc02_bin(
    model: Vocos48kV3,
    out_path: Union[str, Path],
    magic: bytes = VOXVOC02_MAGIC,
    write_sha256: bool = True,
) -> Dict[str, Any]:
    """Atomically export `Vocos48kV3` to a 100% drop-in `VOXVOC02` FP16/FP32 binary."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"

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
        m.n_fft,
        m.hop_length,
        m.sample_rate,
        m.num_harmonics,
        m.in_channels,
        m.head_out_dim,
        m.flags,
        0,
    )
    assert len(header) == VOXVOC_HEADER_BYTES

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

    try:
        with tmp.open("wb") as f:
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
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

        file_size = tmp.stat().st_size
        expected = compute_expected_voxvoc_bytes(
            n_mels=m.n_mels,
            dim=m.dim,
            hidden_dim=m.hidden_dim,
            n_blocks=m.n_blocks,
            dw_kernel=m.dw_kernel,
            embed_kernel=m.embed_kernel,
            n_fft=m.n_fft,
        )
        if file_size != expected or file_size != VOXVOC_HEADER_BYTES + n_f16 * 2 + n_f32 * 4:
            raise RuntimeError(f"VOXVOC02 byte count mismatch: {file_size} != {expected}")
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    meta: Dict[str, Any] = {
        "path": str(dst),
        "magic": magic.decode("ascii"),
        "n_mels": int(m.n_mels),
        "dim": int(m.dim),
        "hidden_dim": int(m.hidden_dim),
        "n_blocks": int(m.n_blocks),
        "n_fft": int(m.n_fft),
        "hop_length": int(m.hop_length),
        "sample_rate": int(m.sample_rate),
        "n_harmonics": int(m.num_harmonics),
        "in_channels": int(m.in_channels),
        "head_out_dim": int(m.head_out_dim),
        "flags": int(m.flags),
        "weight_dtype": "f16",
        "norm_bias_dtype": "f32",
        "file_size_bytes": int(file_size),
    }
    if write_sha256:
        sha_path, sha_hex = write_sha256_sidecar(dst)
        meta["sha256"] = sha_hex
        meta["sha256_path"] = str(sha_path)
    return meta


def verify_voxvoc02_roundtrip(
    bin_path: Union[str, Path],
    out_rt_path: Union[str, Path],
) -> Dict[str, Any]:
    """Verify exact `load_voxvoc02_bin -> export_voxvoc02_bin -> load_voxvoc02_bin` parity."""
    src_path = Path(bin_path)
    rt_path = Path(out_rt_path)
    m1 = load_voxvoc02_bin(src_path)
    meta = export_voxvoc02_bin(m1, rt_path, magic=VOXVOC02_MAGIC, write_sha256=False)
    m2 = load_voxvoc02_bin(rt_path)

    max_param_diff = 0.0
    max_param_key = ""
    sd1 = m1.state_dict()
    sd2 = m2.state_dict()
    for k in sd1:
        diff = float((sd1[k].float() - sd2[k].float()).abs().max().item())
        if diff > max_param_diff:
            max_param_diff = diff
            max_param_key = k

    exact_bytes = src_path.read_bytes() == rt_path.read_bytes()
    expected = compute_expected_voxvoc_bytes(
        n_mels=m1.n_mels,
        dim=m1.dim,
        hidden_dim=m1.hidden_dim,
        n_blocks=m1.n_blocks,
        dw_kernel=m1.dw_kernel,
        embed_kernel=m1.embed_kernel,
        n_fft=m1.n_fft,
    )
    return {
        "src_path": str(src_path),
        "rt_path": str(rt_path),
        "file_size_bytes": int(meta["file_size_bytes"]),
        "expected_bytes": int(expected),
        "exact_byte_match": bool(exact_bytes),
        "max_param_abs_diff": float(max_param_diff),
        "max_param_key": max_param_key,
        "passed": bool(exact_bytes and max_param_diff == 0.0 and meta["file_size_bytes"] == expected),
    }


# ---------------------------------------------------------------------------
# Full Adversarial GAN Discriminators (Training-Only — 0 Extra Rust Bytes!)
# ---------------------------------------------------------------------------
class PeriodDisc2D(nn.Module):
    """BigVGAN / HiFi-GAN Multi-Period Discriminator sub-module (`periods=[2, 3, 5, 7, 11]`)."""

    def __init__(
        self,
        period: int,
        chs: Tuple[int, ...] = (32, 128, 256, 512, 1024),
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        super().__init__()
        self.period = int(period)
        self.sample_rate = int(sample_rate)
        layers: List[nn.Module] = []
        in_c = 1
        for out_c in chs[:-1]:
            layers.append(
                weight_norm(
                    nn.Conv2d(in_c, out_c, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0))
                )
            )
            in_c = out_c
        layers.append(
            weight_norm(nn.Conv2d(in_c, chs[-1], kernel_size=(5, 1), stride=1, padding=(2, 0)))
        )
        self.convs = nn.ModuleList(layers)
        self.conv_post = weight_norm(
            nn.Conv2d(chs[-1], 1, kernel_size=(3, 1), stride=1, padding=(1, 0))
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_max_hz: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = _apply_nyquist_mask_wav(x, valid_max_hz, self.sample_rate)
        fmap: List[torch.Tensor] = []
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


class LogMagMRD2D(nn.Module):
    """Multi-Resolution STFT Discriminator (`n_fft=[512, 1024, 2048]`) on log-magnitude spectrograms."""

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        base_ch: int = 32,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.sample_rate = int(sample_rate)
        self.register_buffer(
            "window",
            torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "freqs",
            torch.linspace(0.0, 0.5 * float(self.sample_rate), self.n_fft // 2 + 1, dtype=torch.float32),
            persistent=False,
        )
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, base_ch, kernel_size=(3, 9), padding=(1, 4))),
                weight_norm(
                    nn.Conv2d(base_ch, base_ch * 2, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))
                ),
                weight_norm(
                    nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))
                ),
                weight_norm(
                    nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))
                ),
                weight_norm(nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=(3, 3), padding=(1, 1))),
            ]
        )
        self.conv_post = weight_norm(
            nn.Conv2d(base_ch * 4, 1, kernel_size=(3, 3), padding=(1, 1))
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_max_hz: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if x.ndim == 3:
            x = x.squeeze(1)
        vmh = _normalize_valid_max_hz(valid_max_hz, x.shape[0], x.device)
        dev_type = x.device.type if x.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            S = torch.stft(
                x.float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
                center=True,
                return_complex=True,
            )
            mag = torch.sqrt(S.real.square() + S.imag.square() + 1e-10)
            log_mag = torch.log(torch.clamp(mag, min=1e-5))
            if vmh is not None:
                fmask = self.freqs.view(1, -1, 1) <= vmh.view(-1, 1, 1)
                log_mag = torch.where(fmask, log_mag, torch.full_like(log_mag, math.log(1e-5)))
            # [B, 1, T_frames, F_bins]
            h = log_mag.unsqueeze(1).transpose(2, 3)

        h = h.to(dtype=self.convs[0].weight.dtype)
        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.conv_post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class SubBandBranch2D(nn.Module):
    """Dedicated 2D complex+log-mag CNN branch for a single frequency sub-band."""

    def __init__(self, in_ch: int = 3, base_ch: int = 32) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(in_ch, base_ch, kernel_size=(3, 7), padding=(1, 3))),
                weight_norm(
                    nn.Conv2d(base_ch, base_ch * 2, kernel_size=(3, 7), stride=(1, 2), padding=(1, 3))
                ),
                weight_norm(
                    nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=(3, 7), stride=(1, 2), padding=(1, 3))
                ),
                weight_norm(
                    nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=(3, 5), stride=(1, 2), padding=(1, 2))
                ),
                weight_norm(nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=(3, 3), padding=(1, 1))),
            ]
        )
        self.conv_post = weight_norm(
            nn.Conv2d(base_ch * 4, 1, kernel_size=(3, 3), padding=(1, 1))
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.conv_post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class MultiScaleSubBandHFDiscriminator(nn.Module):
    """Multi-Scale Sub-Band High-Frequency Discriminator (`MS-SB-HF`).

    Explicitly splits the STFT into 3 dedicated sub-bands at multiple FFT scales:
      - `0–4 kHz`   (fundamental + vocal formants F1–F4)
      - `4–10 kHz`  (presence, piriform cavity, sibilant body, metallic vocoder buzz zone)
      - `10–20 kHz` (studio air, breath shimmer, MP3 high-band swishing zone)
    Feeding each band `[log_mag, re_comp, im_comp]` prevents high-energy fundamentals
    from drowning out 10–20 kHz artifacts.
    """

    BANDS_HZ: Tuple[Tuple[float, float], ...] = (
        (0.0, 4000.0),
        (4000.0, 10000.0),
        (10000.0, 20000.0),
    )

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        scales: Tuple[Tuple[int, int], ...] = ((1024, 240), (2048, 480)),
        base_ch: int = 32,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.scales = scales
        self.band_slices: List[List[Tuple[int, int]]] = []
        self.scale_branches = nn.ModuleList()

        for si, (n_fft, hop) in enumerate(scales):
            self.register_buffer(
                f"win_{si}",
                torch.hann_window(n_fft, periodic=True, dtype=torch.float32),
                persistent=False,
            )
            n_bins = n_fft // 2 + 1
            self.register_buffer(
                f"freqs_{si}",
                torch.linspace(0.0, 0.5 * float(sample_rate), n_bins, dtype=torch.float32),
                persistent=False,
            )
            df = float(sample_rate) / float(n_fft)
            slices_for_scale: List[Tuple[int, int]] = []
            branches = nn.ModuleList()
            for f_lo, f_hi in self.BANDS_HZ:
                b0 = max(0, int(math.floor(f_lo / df)))
                b1 = min(n_bins, int(math.ceil(f_hi / df)))
                if b1 <= b0 + 2:
                    b1 = min(n_bins, b0 + 4)
                slices_for_scale.append((b0, b1))
                branches.append(SubBandBranch2D(in_ch=3, base_ch=base_ch))
            self.band_slices.append(slices_for_scale)
            self.scale_branches.append(branches)

    def sub_band_valid_masks(self, valid_max_hz: torch.Tensor) -> List[torch.Tensor]:
        """Return per-band `[B]` sample valid masks (`valid_max_hz > f_lo`) for every sub-band."""
        vmh = valid_max_hz.float().reshape(-1)
        masks: List[torch.Tensor] = []
        for _scale in self.scales:
            for f_lo, _f_hi in self.BANDS_HZ:
                masks.append((vmh > float(f_lo)).to(torch.float32))
        return masks

    def forward(
        self,
        x: torch.Tensor,
        valid_max_hz: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        if x.ndim == 3:
            x = x.squeeze(1)
        vmh = _normalize_valid_max_hz(valid_max_hz, x.shape[0], x.device)
        dev_type = x.device.type if x.device.type in ("cuda", "cpu", "mps") else "cpu"
        outs: List[torch.Tensor] = []
        fmaps: List[List[torch.Tensor]] = []

        for si, (n_fft, hop) in enumerate(self.scales):
            win = getattr(self, f"win_{si}")
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                S = torch.stft(
                    x.float(),
                    n_fft=n_fft,
                    hop_length=hop,
                    win_length=n_fft,
                    window=win,
                    center=True,
                    return_complex=True,
                )
                mag = torch.sqrt(S.real.square() + S.imag.square() + 1e-10)
                log_mag = torch.log(torch.clamp(mag, min=1e-5))
                scale = torch.clamp(mag, min=1e-3).sqrt()
                re_c = S.real / scale
                im_c = S.imag / scale
                if vmh is not None:
                    freqs_s = getattr(self, f"freqs_{si}")
                    fmask = freqs_s.view(1, -1, 1) <= vmh.view(-1, 1, 1)
                    log_mag = torch.where(fmask, log_mag, torch.full_like(log_mag, math.log(1e-5)))
                    re_c = torch.where(fmask, re_c, torch.zeros_like(re_c))
                    im_c = torch.where(fmask, im_c, torch.zeros_like(im_c))
                # [B, 3, T_frames, F_bins]
                spec = torch.stack([log_mag, re_c, im_c], dim=1).transpose(2, 3)

            branches = self.scale_branches[si]
            target_dtype = branches[0].convs[0].weight.dtype
            spec = spec.to(dtype=target_dtype)
            for (b0, b1), branch in zip(self.band_slices[si], branches):
                o, f = branch(spec[..., b0:b1])
                outs.append(o)
                fmaps.append(f)
        return outs, fmaps


class CombinedDiscriminatorV3(nn.Module):
    """Full Studio-Glass GAN Discriminator Suite: MPD + MRD + MS-SB-HF (14 sub-discriminators)."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        mpd_periods: Tuple[int, ...] = (2, 3, 5, 7, 11),
        mrd_scales: Tuple[Tuple[int, int], ...] = ((512, 120), (1024, 240), (2048, 480)),
        sbhf_scales: Tuple[Tuple[int, int], ...] = ((1024, 240), (2048, 480)),
        base_ch: int = 32,
        mpd_chs: Tuple[int, ...] = (32, 128, 256, 512, 1024),
    ) -> None:
        super().__init__()
        self.mpds = nn.ModuleList(
            [PeriodDisc2D(p, chs=mpd_chs, sample_rate=sample_rate) for p in mpd_periods]
        )
        self.mrds = nn.ModuleList(
            [
                LogMagMRD2D(n_fft, hop, base_ch=base_ch, sample_rate=sample_rate)
                for n_fft, hop in mrd_scales
            ]
        )
        self.ms_sb_hf = MultiScaleSubBandHFDiscriminator(
            sample_rate=sample_rate, scales=sbhf_scales, base_ch=base_ch
        )

    def sample_valid_masks(
        self,
        valid_max_hz: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> Optional[List[torch.Tensor]]:
        """Return per-sub-discriminator `[B]` valid masks iff any clip `< 23 kHz`, else `None`."""
        vmh = _normalize_valid_max_hz(valid_max_hz, batch_size, device)
        if vmh is None:
            return None
        ones = torch.ones(batch_size, device=device, dtype=torch.float32)
        masks: List[torch.Tensor] = [ones] * (len(self.mpds) + len(self.mrds))
        masks.extend(self.ms_sb_hf.sub_band_valid_masks(vmh))
        return masks

    def forward(
        self,
        y: torch.Tensor,
        valid_max_hz: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        if y.ndim == 2:
            y = y.unsqueeze(1)
        outs: List[torch.Tensor] = []
        fmaps: List[List[torch.Tensor]] = []
        for d in self.mpds:
            o, f = d(y, valid_max_hz=valid_max_hz)
            outs.append(o)
            fmaps.append(f)
        for d in self.mrds:
            o, f = d(y, valid_max_hz=valid_max_hz)
            outs.append(o)
            fmaps.append(f)
        sb_outs, sb_fmaps = self.ms_sb_hf(y, valid_max_hz=valid_max_hz)
        outs.extend(sb_outs)
        fmaps.extend(sb_fmaps)
        return outs, fmaps


def adversarial_d_loss(
    real_outs: Sequence[torch.Tensor],
    fake_outs: Sequence[torch.Tensor],
    mode: str = "hinge",
    sample_masks: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    loss = real_outs[0].new_tensor(0.0, dtype=torch.float32)
    if sample_masks is None:
        if mode == "lsgan":
            for dr, df in zip(real_outs, fake_outs):
                loss = loss + ((dr.float() - 1.0).square().mean() + df.float().square().mean())
        else:
            for dr, df in zip(real_outs, fake_outs):
                loss = loss + (F.relu(1.0 - dr.float()).mean() + F.relu(1.0 + df.float()).mean())
        return loss / float(len(real_outs))

    active_discs = 0.0
    for dr, df, m in zip(real_outs, fake_outs, sample_masks):
        m_sum = float(m.sum().item())
        if m_sum <= 0.0:
            continue
        if mode == "lsgan":
            per_s = (dr.float() - 1.0).square().mean(dim=1) + df.float().square().mean(dim=1)
        else:
            per_s = F.relu(1.0 - dr.float()).mean(dim=1) + F.relu(1.0 + df.float()).mean(dim=1)
        loss = loss + (per_s * m).sum() / m.sum().clamp(min=1.0)
        active_discs += 1.0
    return loss / max(1.0, active_discs)


def adversarial_g_loss(
    fake_outs: Sequence[torch.Tensor],
    mode: str = "hinge",
    sample_masks: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    loss = fake_outs[0].new_tensor(0.0, dtype=torch.float32)
    if sample_masks is None:
        if mode == "lsgan":
            for df in fake_outs:
                loss = loss + (df.float() - 1.0).square().mean()
        else:
            for df in fake_outs:
                loss = loss + (-df.float()).mean()
        return loss / float(len(fake_outs))

    active_discs = 0.0
    for df, m in zip(fake_outs, sample_masks):
        m_sum = float(m.sum().item())
        if m_sum <= 0.0:
            continue
        if mode == "lsgan":
            per_s = (df.float() - 1.0).square().mean(dim=1)
        else:
            per_s = (-df.float()).mean(dim=1)
        loss = loss + (per_s * m).sum() / m.sum().clamp(min=1.0)
        active_discs += 1.0
    return loss / max(1.0, active_discs)


def feature_matching_loss(
    real_fmaps: Sequence[Sequence[torch.Tensor]],
    fake_fmaps: Sequence[Sequence[torch.Tensor]],
    sample_masks: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    loss = real_fmaps[0][0].new_tensor(0.0, dtype=torch.float32)
    if sample_masks is None:
        count = 0
        for rf_list, ff_list in zip(real_fmaps, fake_fmaps):
            for r, f in zip(rf_list, ff_list):
                loss = loss + F.l1_loss(f.float(), r.detach().float())
                count += 1
        return loss / float(max(1, count))

    count = 0
    for rf_list, ff_list, m in zip(real_fmaps, fake_fmaps, sample_masks):
        m_sum = float(m.sum().item())
        if m_sum <= 0.0:
            continue
        for r, f in zip(rf_list, ff_list):
            dims = tuple(range(1, f.ndim))
            per_s = (f.float() - r.detach().float()).abs().mean(dim=dims)
            loss = loss + (per_s * m).sum() / m.sum().clamp(min=1.0)
            count += 1
    return loss / float(max(1, count))


# ---------------------------------------------------------------------------
# Anti-Wrapping Phase Loss (`FreeV`, `arXiv:2406.08196`) + Spectral/Physics Losses
# ---------------------------------------------------------------------------
def anti_wrapping_fn(dphi: torch.Tensor) -> torch.Tensor:
    """Exact `FreeV` anti-wrapping function: `AW(dphi) = |dphi - 2*pi * round(dphi / (2*pi))|`."""
    two_pi = 2.0 * math.pi
    return torch.abs(dphi - two_pi * torch.round(dphi / two_pi))


def _safe_atan2(im: torch.Tensor, re: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """NaN-proof `atan2` avoiding `(0, 0)` backward singularity on silent STFT bins."""
    mag_sq = re.square() + im.square()
    re_safe = torch.where(mag_sq < (eps * eps), re + eps, re)
    return torch.atan2(im, re_safe)


class AntiWrappingPhaseLoss(nn.Module):
    """Exact `FreeV` (`arXiv:2406.08196`) Anti-Wrapping Phase Loss (IP + GD + IAF).

    Directly penalizes wrapped phase error on:
      - Instantaneous Phase (IP): `AW(phi_hat - phi_ref)`
      - Group Delay (GD, `df`):   `AW((phi_hat[:, 1:] - phi_hat[:, :-1]) - (phi_ref[:, 1:] - phi_ref[:, :-1]))`
      - Instantaneous Angular Frequency (IAF, `dt`):
                                  `AW((phi_hat[..., 1:] - phi_hat[..., :-1]) - (phi_ref[..., 1:] - phi_ref[..., :-1]))`
    Explicitly kills watery vocoder phase smear in fp32 on CUDA & Apple M5 MPS.
    """

    def __init__(
        self,
        n_fft: int = VOCOS3_N_FFT,
        hop_length: int = VOCOS3_HOP_LENGTH,
        w_ip: float = 1.0,
        w_gd: float = 1.0,
        w_iaf: float = 1.0,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.sample_rate = int(sample_rate)
        self.stft_pad = (self.n_fft - self.hop_length) // 2
        self.w_ip = float(w_ip)
        self.w_gd = float(w_gd)
        self.w_iaf = float(w_iaf)
        self.register_buffer(
            "window",
            torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "freqs",
            torch.linspace(0.0, 0.5 * float(self.sample_rate), self.n_fft // 2 + 1, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        y_hat: torch.Tensor,
        y_ref: torch.Tensor,
        return_components: bool = False,
        valid_max_hz: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        if y_hat.ndim == 3:
            y_hat = y_hat.squeeze(1)
        if y_ref.ndim == 3:
            y_ref = y_ref.squeeze(1)
        vmh = _normalize_valid_max_hz(valid_max_hz, y_hat.shape[0], y_hat.device)
        dev_type = y_hat.device.type if y_hat.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            yh = y_hat.float()
            yr = y_ref.float()
            n_min = min(yh.shape[-1], yr.shape[-1])
            yh = yh[..., :n_min]
            yr = yr[..., :n_min]

            yh_pad = reflect_pad_1d_torch(yh, self.stft_pad)
            yr_pad = reflect_pad_1d_torch(yr, self.stft_pad)
            sh = torch.stft(
                yh_pad,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
                center=False,
                return_complex=True,
            )
            sr = torch.stft(
                yr_pad,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
                center=False,
                return_complex=True,
            )

            phi_h = _safe_atan2(sh.imag, sh.real)
            phi_r = _safe_atan2(sr.imag, sr.real)

            if vmh is None:
                # Instantaneous Phase (IP)
                l_ip = anti_wrapping_fn(phi_h - phi_r).mean()

                # Group Delay (GD, frequency finite difference df)
                gd_h = phi_h[:, 1:, :] - phi_h[:, :-1, :]
                gd_r = phi_r[:, 1:, :] - phi_r[:, :-1, :]
                l_gd = anti_wrapping_fn(gd_h - gd_r).mean()

                # Instantaneous Angular Frequency (IAF, time finite difference dt)
                if phi_h.shape[-1] >= 2:
                    iaf_h = phi_h[:, :, 1:] - phi_h[:, :, :-1]
                    iaf_r = phi_r[:, :, 1:] - phi_r[:, :, :-1]
                    l_iaf = anti_wrapping_fn(iaf_h - iaf_r).mean()
                else:
                    l_iaf = l_ip * 0.0
            else:
                fmask = (self.freqs.view(1, -1, 1) <= vmh.view(-1, 1, 1)).to(torch.float32)
                T_f = float(phi_h.shape[-1])
                ip_err = anti_wrapping_fn(phi_h - phi_r) * fmask
                l_ip = (
                    ip_err.sum(dim=(1, 2)) / (fmask.sum(dim=(1, 2)) * T_f).clamp(min=1.0)
                ).mean()

                gd_h = phi_h[:, 1:, :] - phi_h[:, :-1, :]
                gd_r = phi_r[:, 1:, :] - phi_r[:, :-1, :]
                fmask_gd = fmask[:, 1:, :] * fmask[:, :-1, :]
                gd_err = anti_wrapping_fn(gd_h - gd_r) * fmask_gd
                l_gd = (
                    gd_err.sum(dim=(1, 2)) / (fmask_gd.sum(dim=(1, 2)) * T_f).clamp(min=1.0)
                ).mean()

                if phi_h.shape[-1] >= 2:
                    iaf_h = phi_h[:, :, 1:] - phi_h[:, :, :-1]
                    iaf_r = phi_r[:, :, 1:] - phi_r[:, :, :-1]
                    iaf_err = anti_wrapping_fn(iaf_h - iaf_r) * fmask
                    l_iaf = (
                        iaf_err.sum(dim=(1, 2))
                        / (fmask.sum(dim=(1, 2)) * float(phi_h.shape[-1] - 1)).clamp(min=1.0)
                    ).mean()
                else:
                    l_iaf = l_ip * 0.0

            total = self.w_ip * l_ip + self.w_gd * l_gd + self.w_iaf * l_iaf

        if return_components:
            return total, {
                "aw_ip": float(l_ip.detach().item()),
                "aw_gd": float(l_gd.detach().item()),
                "aw_iaf": float(l_iaf.detach().item()),
                "aw_total": float(total.detach().item()),
            }
        return total


class PhaseAwareMRSTFTLoss(nn.Module):
    """5-Scale Phase-Aware Multi-Resolution STFT Loss (strictly fp32-safe)."""

    def __init__(
        self,
        ffts: Tuple[int, ...] = (256, 512, 1024, 2048, 4096),
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        super().__init__()
        self.ffts = ffts
        self.sample_rate = int(sample_rate)
        for n in ffts:
            self.register_buffer(
                f"win_{n}", torch.hann_window(n, periodic=True, dtype=torch.float32), persistent=False
            )
            self.register_buffer(
                f"freqs_{n}",
                torch.linspace(0.0, 0.5 * float(self.sample_rate), n // 2 + 1, dtype=torch.float32),
                persistent=False,
            )

    def forward(
        self,
        y_hat: torch.Tensor,
        y: torch.Tensor,
        valid_max_hz: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if y_hat.ndim == 3:
            y_hat = y_hat.squeeze(1)
        if y.ndim == 3:
            y = y.squeeze(1)
        vmh = _normalize_valid_max_hz(valid_max_hz, y_hat.shape[0], y_hat.device)
        dev_type = y_hat.device.type if y_hat.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            yh = y_hat.float()
            yr = y.float()
            l_mag = yh.new_tensor(0.0)
            l_cplx = yh.new_tensor(0.0)
            l_phase = yh.new_tensor(0.0)
            for n in self.ffts:
                hop = max(64, n // 4)
                w = getattr(self, f"win_{n}")
                Sr = torch.stft(yr, n, hop, n, w, center=True, return_complex=True)
                Sf = torch.stft(yh, n, hop, n, w, center=True, return_complex=True)
                mag_r = torch.sqrt(Sr.real.square() + Sr.imag.square() + 1e-10)
                mag_f = torch.sqrt(Sf.real.square() + Sf.imag.square() + 1e-10)
                c_r = torch.pow(mag_r.clamp(min=1e-7), -0.7)
                c_f = torch.pow(mag_f.clamp(min=1e-7), -0.7)

                if vmh is None:
                    sc = torch.norm(mag_r - mag_f, p="fro", dim=(-2, -1)) / torch.norm(
                        mag_r, p="fro", dim=(-2, -1)
                    ).clamp(min=1e-6)
                    log_l1 = F.l1_loss(
                        torch.log(mag_r.clamp(min=1e-5)), torch.log(mag_f.clamp(min=1e-5))
                    )
                    l_mag = l_mag + sc.mean() + log_l1

                    l_cplx = (
                        l_cplx
                        + F.l1_loss(Sr.real * c_r, Sf.real * c_f)
                        + F.l1_loss(Sr.imag * c_r, Sf.imag * c_f)
                    )

                    if Sr.shape[-1] >= 2:
                        dr = Sr[..., 1:] * torch.conj(Sr[..., :-1])
                        df = Sf[..., 1:] * torch.conj(Sf[..., :-1])
                        dr_n = dr / torch.sqrt(dr.real.square() + dr.imag.square() + 1e-12)
                        df_n = df / torch.sqrt(df.real.square() + df.imag.square() + 1e-12)
                        cos_sim = (dr_n.real * df_n.real + dr_n.imag * df_n.imag).clamp(-1.0, 1.0)
                        wt = torch.clamp(torch.log1p(mag_r[..., 1:] * 50.0), min=0.0)
                        l_phase = l_phase + ((1.0 - cos_sim) * wt).sum() / wt.sum().clamp(min=1e-6)
                else:
                    freqs = getattr(self, f"freqs_{n}")
                    fmask = (freqs.view(1, -1, 1) <= vmh.view(-1, 1, 1)).to(torch.float32)
                    denom = (fmask.sum(dim=(-2, -1)) * float(Sr.shape[-1])).clamp(min=1.0)

                    sc = torch.norm((mag_r - mag_f) * fmask, p="fro", dim=(-2, -1)) / torch.norm(
                        mag_r * fmask, p="fro", dim=(-2, -1)
                    ).clamp(min=1e-6)
                    log_err = (
                        torch.log(mag_r.clamp(min=1e-5)) - torch.log(mag_f.clamp(min=1e-5))
                    ).abs() * fmask
                    log_l1 = (log_err.sum(dim=(-2, -1)) / denom).mean()
                    l_mag = l_mag + sc.mean() + log_l1

                    re_err = (Sr.real * c_r - Sf.real * c_f).abs() * fmask
                    im_err = (Sr.imag * c_r - Sf.imag * c_f).abs() * fmask
                    l_cplx = l_cplx + (
                        (re_err.sum(dim=(-2, -1)) + im_err.sum(dim=(-2, -1))) / denom
                    ).mean()

                    if Sr.shape[-1] >= 2:
                        dr = Sr[..., 1:] * torch.conj(Sr[..., :-1])
                        df = Sf[..., 1:] * torch.conj(Sf[..., :-1])
                        dr_n = dr / torch.sqrt(dr.real.square() + dr.imag.square() + 1e-12)
                        df_n = df / torch.sqrt(df.real.square() + df.imag.square() + 1e-12)
                        cos_sim = (dr_n.real * df_n.real + dr_n.imag * df_n.imag).clamp(-1.0, 1.0)
                        wt = torch.clamp(torch.log1p(mag_r[..., 1:] * 50.0), min=0.0) * fmask
                        l_phase = l_phase + ((1.0 - cos_sim) * wt).sum() / wt.sum().clamp(min=1e-6)

            inv_n = 1.0 / float(len(self.ffts))
            return l_mag * inv_n, l_cplx * inv_n, l_phase * inv_n


class InterHarmonicVoidLoss(nn.Module):
    """Differentiable ECHOGRAM Channel-1 (`E_ih`) Inter-Harmonic Void Loss (fp32-safe)."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = VOCOS3_N_FFT,
        hop_length: int = VOCOS3_HOP_LENGTH,
        f_lo: float = 500.0,
        f_hi: float = 14000.0,
        tilt_f_lo: float = 1000.0,
        tilt_f_hi: float = 12000.0,
        voiced_f0_min: float = 55.0,
        tooth_frac: float = 0.22,
        tooth_min_bins: float = 1.5,
        mag_weight: float = 1.0,
        flat_weight: float = 2.0,
        tilt_weight: float = 0.15,
        eps: float = 1e-10,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.df = float(sample_rate) / float(n_fft)
        self.voiced_f0_min = float(voiced_f0_min)
        self.tooth_frac = float(tooth_frac)
        self.tooth_min_hz = float(tooth_min_bins) * self.df
        self.mag_weight = float(mag_weight)
        self.flat_weight = float(flat_weight)
        self.tilt_weight = float(tilt_weight)
        self.eps = float(eps)

        freqs = torch.linspace(0.0, 0.5 * sample_rate, n_fft // 2 + 1, dtype=torch.float32)
        band_mask = ((freqs >= f_lo) & (freqs <= f_hi)).to(torch.float32)
        tilt_band_mask = ((freqs >= tilt_f_lo) & (freqs <= tilt_f_hi)).to(torch.float32)
        log2_freqs = torch.log2(freqs.clamp(min=1.0))

        self.register_buffer(
            "window", torch.hann_window(n_fft, periodic=True, dtype=torch.float32), persistent=False
        )
        self.register_buffer("freqs", freqs.view(1, -1, 1), persistent=False)
        self.register_buffer("band_mask", band_mask.view(1, -1, 1), persistent=False)
        self.register_buffer("tilt_band_mask", tilt_band_mask.view(1, -1, 1), persistent=False)
        self.register_buffer("log2_freqs", log2_freqs.view(1, -1, 1), persistent=False)

    def _align_f0(self, f0_hz: torch.Tensor, target_frames: int) -> torch.Tensor:
        if f0_hz.ndim == 1:
            f0 = f0_hz.unsqueeze(0)
        elif f0_hz.ndim == 3 and f0_hz.shape[1] == 1:
            f0 = f0_hz.squeeze(1)
        else:
            f0 = f0_hz
        f0 = f0.float()
        if f0.shape[-1] != target_frames:
            f0 = F.interpolate(f0.unsqueeze(1), size=target_frames, mode="nearest").squeeze(1)
        return f0

    def build_void_mask(self, f0_hz: torch.Tensor, target_frames: int) -> torch.Tensor:
        f0 = self._align_f0(f0_hz, target_frames).unsqueeze(1)
        voiced = (f0 > self.voiced_f0_min).to(torch.float32)
        f0_safe = f0.clamp(min=self.voiced_f0_min)
        ratio = self.freqs / f0_safe
        nearest_k = torch.round(ratio).clamp(min=1.0)
        dist_hz = (self.freqs - nearest_k * f0_safe).abs()
        half_width_hz = torch.minimum(
            torch.maximum(self.tooth_frac * f0_safe, torch.full_like(f0_safe, self.tooth_min_hz)),
            0.42 * f0_safe,
        )
        transition_hz = torch.maximum(0.04 * f0_safe, torch.full_like(f0_safe, 0.25 * self.df))
        notch = torch.sigmoid((dist_hz - half_width_hz) / transition_hz)
        above_f0 = (self.freqs >= 0.5 * f0_safe).to(torch.float32)
        return notch * self.band_mask * above_f0 * voiced

    def _spectral_flatness(
        self, power: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w_sum = mask.sum(dim=1)
        valid = (w_sum > 4.0).to(torch.float32)
        w = mask / w_sum.unsqueeze(1).clamp(min=1e-6)
        log_gm = (w * torch.log(power + self.eps)).sum(dim=1)
        am = (w * power).sum(dim=1) + self.eps
        flat = torch.exp((log_gm - torch.log(am)).clamp(min=-30.0, max=0.0))
        return flat, valid

    def _spectral_tilt_db_per_oct(
        self, power: torch.Tensor, mask_tilt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w_sum = mask_tilt.sum(dim=1)
        valid = (w_sum > 6.0).to(torch.float32)
        w = mask_tilt / w_sum.unsqueeze(1).clamp(min=1e-6)
        y_db = (10.0 / math.log(10.0)) * torch.log(power + self.eps)
        x = self.log2_freqs
        x_mean = (w * x).sum(dim=1, keepdim=True)
        y_mean = (w * y_db).sum(dim=1, keepdim=True)
        dx = x - x_mean
        cov_xy = (w * dx * (y_db - y_mean)).sum(dim=1)
        var_x = (w * dx.square()).sum(dim=1).clamp(min=1e-4)
        return cov_xy / var_x, valid

    def forward(
        self,
        y_hat: torch.Tensor,
        y_ref: torch.Tensor,
        f0_hz: torch.Tensor,
        valid_max_hz: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if y_hat.ndim == 3:
            y_hat = y_hat.squeeze(1)
        if y_ref.ndim == 3:
            y_ref = y_ref.squeeze(1)
        vmh = _normalize_valid_max_hz(valid_max_hz, y_hat.shape[0], y_hat.device)
        dev_type = y_hat.device.type if y_hat.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            yh = y_hat.float()
            yr = y_ref.float()
            n_min = min(yh.shape[-1], yr.shape[-1])
            yh = yh[..., :n_min]
            yr = yr[..., :n_min]

            stft_hat = torch.stft(
                yh, self.n_fft, self.hop_length, self.n_fft, self.window, center=True, return_complex=True
            )
            stft_ref = torch.stft(
                yr, self.n_fft, self.hop_length, self.n_fft, self.window, center=True, return_complex=True
            )
            p_hat = stft_hat.real.square() + stft_hat.imag.square()
            p_ref = stft_ref.real.square() + stft_ref.imag.square()

            mask = self.build_void_mask(f0_hz, p_hat.shape[-1]).detach()
            if vmh is not None:
                mask = mask * (self.freqs <= vmh.view(-1, 1, 1)).to(torch.float32)
            mask_total = mask.sum()
            if float(mask_total.item()) < 4.0:
                return yh.sum() * 0.0

            log_mag_hat = 0.5 * torch.log(p_hat + self.eps)
            log_mag_ref = 0.5 * torch.log(p_ref + self.eps)
            l_mag = (mask * (log_mag_hat - log_mag_ref).abs()).sum() / mask_total.clamp(min=1.0)

            flat_hat, valid_f = self._spectral_flatness(p_hat, mask)
            flat_ref, _ = self._spectral_flatness(p_ref, mask)
            l_flat = ((flat_hat - flat_ref).abs() * valid_f).sum() / valid_f.sum().clamp(min=1.0)

            mask_tilt = mask * self.tilt_band_mask
            tilt_hat, valid_t = self._spectral_tilt_db_per_oct(p_hat, mask_tilt)
            tilt_ref, _ = self._spectral_tilt_db_per_oct(p_ref, mask_tilt)
            l_tilt = ((tilt_hat - tilt_ref).abs() * valid_t).sum() / valid_t.sum().clamp(min=1.0)

            return self.mag_weight * l_mag + self.flat_weight * l_flat + self.tilt_weight * l_tilt


class SoftPiriformBalanceLoss(nn.Module):
    """Differentiable Soft Piriform Cavity Shadow balance (`4.3–5.2 kHz` dip vs flanks) in fp32."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = VOCOS3_N_FFT,
        hop_length: int = VOCOS3_HOP_LENGTH,
        dip_hz: Tuple[float, float] = (4300.0, 5200.0),
        flank_lo_hz: Tuple[float, float] = (3000.0, 4300.0),
        flank_hi_hz: Tuple[float, float] = (5200.0, 6800.0),
        beta_db: float = 0.5,
        eps: float = 1e-10,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.stft_pad = (self.n_fft - self.hop_length) // 2
        self.beta_db = float(beta_db)
        self.eps = float(eps)
        self.flank_hi_max_hz = float(flank_hi_hz[1])

        freqs = torch.linspace(0.0, 0.5 * sample_rate, n_fft // 2 + 1, dtype=torch.float32)
        dip = ((freqs >= dip_hz[0]) & (freqs <= dip_hz[1])).to(torch.float32)
        flank = (
            ((freqs >= flank_lo_hz[0]) & (freqs < flank_lo_hz[1]))
            | ((freqs > flank_hi_hz[0]) & (freqs <= flank_hi_hz[1]))
        ).to(torch.float32)
        self.register_buffer(
            "window", torch.hann_window(n_fft, periodic=True, dtype=torch.float32), persistent=False
        )
        self.register_buffer("dip_mask", dip.view(1, -1, 1), persistent=False)
        self.register_buffer("flank_mask", flank.view(1, -1, 1), persistent=False)

    def forward(
        self,
        y_hat: torch.Tensor,
        y_ref: torch.Tensor,
        f0_hz: Optional[torch.Tensor] = None,
        valid_max_hz: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if y_hat.ndim == 3:
            y_hat = y_hat.squeeze(1)
        if y_ref.ndim == 3:
            y_ref = y_ref.squeeze(1)
        vmh = _normalize_valid_max_hz(valid_max_hz, y_hat.shape[0], y_hat.device)
        dev_type = y_hat.device.type if y_hat.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            yh = y_hat.float()
            yr = y_ref.float()
            n_min = min(yh.shape[-1], yr.shape[-1])
            yh = yh[..., :n_min]
            yr = yr[..., :n_min]

            yh_pad = reflect_pad_1d_torch(yh, self.stft_pad)
            yr_pad = reflect_pad_1d_torch(yr, self.stft_pad)
            sh = torch.stft(
                yh_pad, self.n_fft, self.hop_length, self.n_fft, self.window, center=False, return_complex=True
            )
            sr = torch.stft(
                yr_pad, self.n_fft, self.hop_length, self.n_fft, self.window, center=False, return_complex=True
            )
            ph = sh.real.square() + sh.imag.square()
            pr = sr.real.square() + sr.imag.square()

            dip_h = 10.0 * torch.log10(
                (ph * self.dip_mask).sum(dim=1) / self.dip_mask.sum().clamp(min=1.0) + self.eps
            )
            flk_h = 10.0 * torch.log10(
                (ph * self.flank_mask).sum(dim=1) / self.flank_mask.sum().clamp(min=1.0) + self.eps
            )
            dip_r = 10.0 * torch.log10(
                (pr * self.dip_mask).sum(dim=1) / self.dip_mask.sum().clamp(min=1.0) + self.eps
            )
            flk_r = 10.0 * torch.log10(
                (pr * self.flank_mask).sum(dim=1) / self.flank_mask.sum().clamp(min=1.0) + self.eps
            )
            bal_h = dip_h - flk_h
            bal_r = dip_r - flk_r

            if f0_hz is not None:
                f0 = f0_hz.float()
                if f0.shape[-1] != bal_h.shape[-1]:
                    f0 = F.interpolate(f0.unsqueeze(1), size=bal_h.shape[-1], mode="nearest").squeeze(1)
                w = (f0 > 55.0).to(torch.float32)
            else:
                w = torch.ones_like(bal_h)
            if vmh is not None:
                w = w * (vmh >= self.flank_hi_max_hz).to(torch.float32).unsqueeze(1)

            if float(w.sum().item()) < 1.0:
                return yh.sum() * 0.0
            per_frame = F.smooth_l1_loss(bal_h, bal_r, beta=self.beta_db, reduction="none")
            return (per_frame * w).sum() / w.sum().clamp(min=1.0)


@torch.no_grad()
def estimate_harmonicity_target(
    y: torch.Tensor,
    f0_hz: torch.Tensor,
    hann_window: torch.Tensor,
    n_fft: int = VOCOS3_N_FFT,
    hop_length: int = VOCOS3_HOP_LENGTH,
    sample_rate: int = VOCOS3_SAMPLE_RATE,
) -> torch.Tensor:
    """Estimate per-bin voiced harmonicity target `alpha_ref in [0.02, 0.98]` at `n_fft=2048`."""
    B, T = f0_hz.shape
    stft_pad = (n_fft - hop_length) // 2
    n_bins = n_fft // 2 + 1
    y_pad = reflect_pad_1d_torch(y.float(), stft_pad)
    S = torch.stft(
        y_pad, n_fft, hop_length, n_fft, hann_window, center=False, return_complex=True
    )
    mag = torch.sqrt(S.real.square() + S.imag.square() + 1e-10)
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_bins, device=y.device).view(1, -1, 1)
    f0 = f0_hz.float().unsqueeze(1).clamp(min=40.0)
    frac = freqs / f0
    dist = torch.abs(frac - torch.round(frac))
    on_harm = (dist < 0.22).float()
    # 21-bin neighborhood at n_fft=2048 (~492 Hz width, matching 11-bin at 1024)
    k_avg = 21 if n_fft >= 2048 else 11
    local_avg = (
        F.avg_pool1d(
            mag.transpose(1, 2).reshape(B * T, 1, -1), k_avg, stride=1, padding=k_avg // 2
        )
        .view(B, T, -1)
        .transpose(1, 2)
    )
    prom = torch.clamp((mag / local_avg.clamp(min=1e-6) - 1.0) / 3.0, 0.0, 1.0)
    hf_taper = torch.clamp(1.0 - (freqs - 4000.0) / 16000.0, 0.2, 1.0)
    alpha_ref = (0.15 + 0.85 * prom) * (0.35 + 0.65 * on_harm) * hf_taper
    return alpha_ref.clamp(0.02, 0.98)


# ---------------------------------------------------------------------------
# Audio Loading, F0 Extraction, Varispeed & 128-Mel OOF Augmentation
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


def load_wav_48k_mono(path: Path, allow_resample: bool = False) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    if sr != SAMPLE_RATE:
        if not allow_resample:
            raise ValueError(f"Non-48kHz audio rejected ({sr} Hz): {path}")
        wav = resample_1d(wav, sr, SAMPLE_RATE)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 0.999:
        wav = wav * (0.99 / peak)
    return wav, sr


def varispeed_resample(
    wav: np.ndarray, f0: np.ndarray, semitones: float
) -> Tuple[np.ndarray, np.ndarray]:
    if abs(semitones) < 1e-6:
        return wav, f0
    ratio = 2.0 ** (semitones / 12.0)
    target_len = max(HOP_LENGTH, int(round(len(wav) / ratio)))
    if scipy_signal is not None:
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


def clamp_f0_edge_slides(f0: np.ndarray, max_step_st: float = 1.0) -> np.ndarray:
    out = f0.copy()
    n = len(out)
    for t in range(1, n - 1):
        if out[t - 1] <= 40.0 and out[t] > 40.0 and out[t + 1] > 40.0:
            st = abs(12.0 * math.log2(max(out[t], 1e-3) / max(out[t + 1], 1e-3)))
            if st > max_step_st:
                out[t] = out[t + 1]
    for t in range(n - 2, 0, -1):
        if out[t + 1] <= 40.0 and out[t] > 40.0 and out[t - 1] > 40.0:
            st = abs(12.0 * math.log2(max(out[t], 1e-3) / max(out[t - 1], 1e-3)))
            if st > max_step_st:
                out[t] = out[t - 1]
    return out


def extract_f0_yin_fast(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop: int = HOP_LENGTH,
    win: int = 2048,
    fmin: float = 55.0,
    fmax: float = 1200.0,
    threshold: float = 0.15,
) -> np.ndarray:
    """FFT-accelerated YIN pitch tracker with voiced-edge slide clamping."""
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


def find_valid_starts(
    wav: np.ndarray,
    crop_frames: int = VOCOS3_CROP_FRAMES,
    stride_frames: int = 6,
) -> np.ndarray:
    crop_samples = crop_frames * HOP_LENGTH
    n_frames = len(wav) // HOP_LENGTH
    max_sf = n_frames - crop_frames
    if max_sf < 0:
        return np.zeros(0, dtype=np.int32)
    valid = []
    for sf_idx in range(0, max_sf + 1, stride_frames):
        s0 = sf_idx * HOP_LENGTH
        seg = wav[s0 : s0 + crop_samples]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.012 or not np.isfinite(rms):
            continue
        if float(np.max(np.abs(seg))) < 0.02:
            continue
        if float(np.mean(np.abs(seg) < 1e-6)) > 0.35:
            continue
        valid.append(sf_idx)
    if not valid:
        valid = list(range(0, max_sf + 1, max(1, max_sf // 4 + 1)))
    return np.asarray(valid, dtype=np.int32)


def zero_crossing_rate_hz(wav: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    if len(wav) < 2:
        return 0.0
    crossings = float(np.sum((wav[:-1] * wav[1:]) < 0.0))
    return crossings * (float(sr) / float(len(wav)))


def apply_calibrated_oof_mel128_aug(
    mel_gt: torch.Tensor,
    strength: float = 1.0,
) -> torch.Tensor:
    """Calibrated `VOXFLOW3-128`-style OOF mel smoothing + residual perturbation (~0.45 dB)."""
    B, C, T = mel_gt.shape
    dev = mel_gt.device
    dt = mel_gt.dtype
    x = mel_gt.float()

    kt = torch.tensor([0.18, 0.64, 0.18], device=dev, dtype=torch.float32).view(1, 1, 3)
    sm_t = F.conv1d(F.pad(x.reshape(B * C, 1, T), (1, 1), mode="replicate"), kt).reshape(B, C, T)

    kf = torch.tensor([0.12, 0.76, 0.12], device=dev, dtype=torch.float32).view(1, 1, 3)
    sm_tf = (
        F.conv1d(F.pad(sm_t.transpose(1, 2).reshape(B * T, 1, C), (1, 1), mode="replicate"), kf)
        .reshape(B, T, C)
        .transpose(1, 2)
    )

    alpha = (torch.empty((B, 1, 1), device=dev).uniform_(0.25, 0.70) * float(strength)).clamp(
        0.0, 0.90
    )
    out = x * (1.0 - alpha) + sm_tf * alpha

    noise_std = torch.empty((B, 1, 1), device=dev).uniform_(0.030, 0.065) * float(strength)
    out = out + torch.randn_like(out) * noise_std

    freqs_norm = torch.linspace(0.0, 1.0, C, device=dev, dtype=torch.float32).view(1, C, 1)
    hf_ramp = torch.clamp((freqs_norm - 0.5) * 2.0, min=0.0)
    hf_tilt = torch.empty((B, 1, 1), device=dev).uniform_(-0.08, 0.03) * float(strength)
    out = out + hf_ramp * hf_tilt
    return out.clamp(min=math.log(LOG_CLAMP_MIN), max=5.0).to(dt)


# ---------------------------------------------------------------------------
# Arbitrary Pure-SynthV WAV Folder Discovery (SHA-256 Dedup + Zero `-fresh-`)
# ---------------------------------------------------------------------------
@dataclass
class WavClipRecord:
    path: Path
    name: str
    sha256: str
    duration_s: float
    sample_rate: int
    native_sr: int = 0
    valid_max_hz: float = 0.0
    native_sr_source: str = "wav_header"
    is_probe: bool = False
    is_val: bool = False

    def __post_init__(self) -> None:
        if int(self.native_sr) <= 0:
            self.native_sr = int(self.sample_rate)
        if float(self.valid_max_hz) <= 0.0:
            self.valid_max_hz = compute_valid_max_hz(self.native_sr)


def parse_low_band_dir_tokens_arg(raw_tokens: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    items = [raw_tokens] if isinstance(raw_tokens, str) else list(raw_tokens)
    tokens: List[str] = []
    for entry in items:
        for tok in str(entry).split(","):
            t = tok.strip().lower()
            if t and t not in tokens:
                tokens.append(t)
    return tuple(tokens)


def _parse_positive_sr(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        sr = int(round(float(val)))
    except (TypeError, ValueError):
        return None
    return sr if sr > 0 else None


def _lookup_sidecar_native_sr(wav_path: Path) -> Optional[int]:
    for cand in (wav_path.with_suffix(".json"), wav_path.with_name(wav_path.name + ".json")):
        if not cand.is_file():
            continue
        try:
            obj = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(obj, dict):
            sr = _parse_positive_sr(obj.get("native_sr"))
            if sr is not None:
                return sr
    return None


def _load_dir_native_sr_manifest(
    dir_path: Path,
    cache: Dict[Path, Tuple[Dict[str, int], Dict[str, int]]],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    if dir_path in cache:
        return cache[dir_path]
    by_sha: Dict[str, int] = {}
    by_key: Dict[str, int] = {}
    man_path = dir_path / "manifest.json"
    if man_path.is_file():
        try:
            raw = json.loads(man_path.read_text(encoding="utf-8"))
        except Exception:
            raw = None

        def _reg(key_raw: Any, sr: int) -> None:
            k = str(key_raw or "").strip()
            if not k:
                return
            by_key[k.lower()] = sr
            p_k = Path(k)
            by_key[p_k.name.lower()] = sr
            by_key[p_k.stem.lower()] = sr

        def _ingest_entry(ent: Any, fallback_key: Optional[str] = None) -> None:
            if isinstance(ent, dict):
                sr = _parse_positive_sr(ent.get("native_sr"))
                if sr is None:
                    return
                sha = str(ent.get("sha256", "")).strip().lower()
                if sha:
                    by_sha[sha] = sr
                    by_sha[sha[:16]] = sr
                    by_sha[sha[:8]] = sr
                for field in ("wav_path", "path", "file", "filename", "name", "stem"):
                    if field in ent:
                        _reg(ent.get(field), sr)
                if fallback_key is not None:
                    _reg(fallback_key, sr)
            elif fallback_key is not None:
                sr = _parse_positive_sr(ent)
                if sr is not None:
                    _reg(fallback_key, sr)

        if isinstance(raw, list):
            for ent in raw:
                _ingest_entry(ent)
        elif isinstance(raw, dict):
            if isinstance(raw.get("entries"), list):
                for ent in raw["entries"]:
                    _ingest_entry(ent)
            else:
                for k, v in raw.items():
                    _ingest_entry(v, fallback_key=str(k))
    cache[dir_path] = (by_sha, by_key)
    return by_sha, by_key


def _resolve_clip_native_sr(
    wav_path: Path,
    disk_sr: int,
    sha256: str,
    scan_root: Path,
    manifest_cache: Dict[Path, Tuple[Dict[str, int], Dict[str, int]]],
    low_band_dir_tokens: Sequence[str] = (),
    low_band_sr: int = DEFAULT_LOW_BAND_SR,
) -> Tuple[int, str]:
    """Resolve clip `native_sr` via sidecar JSON -> `manifest.json` -> `--low-band-dir-tokens` -> WAV header."""
    sc_sr = _lookup_sidecar_native_sr(wav_path)
    if sc_sr is not None:
        return sc_sr, "sidecar"

    root_resolved = scan_root.resolve()
    sha_l = sha256.lower()
    stem_l = wav_path.stem.lower()
    name_l = wav_path.name.lower()
    cur = wav_path.parent.resolve()
    while True:
        by_sha, by_key = _load_dir_native_sr_manifest(cur, manifest_cache)
        if by_sha or by_key:
            man_sr = by_sha.get(sha_l) or by_sha.get(sha_l[:16]) or by_sha.get(sha_l[:8])
            if man_sr is None:
                try:
                    rel_l = wav_path.resolve().relative_to(cur).as_posix().lower()
                except ValueError:
                    rel_l = name_l
                man_sr = by_key.get(rel_l) or by_key.get(name_l) or by_key.get(stem_l)
            if man_sr is not None:
                return man_sr, "manifest"
        if cur == root_resolved or cur.parent == cur:
            break
        cur = cur.parent

    if low_band_dir_tokens and disk_sr > int(low_band_sr):
        path_l = wav_path.as_posix().lower()
        if any(tok in path_l for tok in low_band_dir_tokens if tok):
            return int(low_band_sr), "dir_token"

    return int(disk_sr), "wav_header"


def parse_wav_dirs_arg(raw_dirs: Sequence[str]) -> List[Path]:
    dirs: List[Path] = []
    for entry in raw_dirs:
        for tok in str(entry).split(","):
            tok = tok.strip()
            if tok:
                dirs.append(Path(tok))
    return dirs


def _wav_priority_key(path: Path) -> Tuple[int, str]:
    low = path.stem.lower()
    head = low.split("-")[0]
    is_canon = 0 if head in CANONICAL_SYNTHV_VOICES else 1
    return (is_canon, str(path).lower())


def discover_pure_synthv_wav_dirs(
    wav_dirs: Sequence[Path],
    val_frac: float = 0.10,
    seed: int = 42,
    allow_all_voices: bool = False,
    allow_resample: bool = False,
    low_band_dir_tokens: Sequence[str] = (),
    low_band_sr: int = DEFAULT_LOW_BAND_SR,
    verbose: bool = True,
) -> Tuple[List[WavClipRecord], List[WavClipRecord], Dict[str, Any]]:
    """Discover 48 kHz WAVs across arbitrary folders with SHA-256 dedup & strict `-fresh-` exclusion."""
    norm_tokens = parse_low_band_dir_tokens_arg(low_band_dir_tokens)
    candidates: List[Tuple[Path, Path]] = []
    scanned = 0
    excluded_fresh = 0
    excluded_non_synthv = 0
    excluded_non_48k = 0

    for d in wav_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.wav")):
            scanned += 1
            low = p.name.lower()
            if "-fresh-" in low or "_fresh_" in low:
                excluded_fresh += 1
                continue
            if (not allow_all_voices) and any(tok in low for tok in FORBIDDEN_NON_SYNTHV_TOKENS):
                excluded_non_synthv += 1
                continue
            candidates.append((p, d))

    candidates.sort(key=lambda pair: _wav_priority_key(pair[0]))
    seen_hashes: Dict[str, str] = {}
    manifest_cache: Dict[Path, Tuple[Dict[str, int], Dict[str, int]]] = {}
    dedup_count = 0
    records: List[WavClipRecord] = []

    for p, root_dir in candidates:
        digest = compute_sha256_file(p)
        if digest in seen_hashes:
            dedup_count += 1
            continue
        try:
            info = sf.info(str(p))
        except Exception:
            continue
        disk_sr = int(info.samplerate)
        if (not allow_resample) and disk_sr != SAMPLE_RATE:
            excluded_non_48k += 1
            continue
        native_sr, sr_src = _resolve_clip_native_sr(
            wav_path=p,
            disk_sr=disk_sr,
            sha256=digest,
            scan_root=root_dir,
            manifest_cache=manifest_cache,
            low_band_dir_tokens=norm_tokens,
            low_band_sr=low_band_sr,
        )
        seen_hashes[digest] = p.name
        records.append(
            WavClipRecord(
                path=p,
                name=p.stem,
                sha256=digest,
                duration_s=float(info.duration),
                sample_rate=disk_sr,
                native_sr=native_sr,
                valid_max_hz=compute_valid_max_hz(native_sr),
                native_sr_source=sr_src,
                is_probe=("-probe-" in p.name.lower()),
            )
        )

    if not records:
        raise RuntimeError(
            f"No valid 48 kHz WAVs discovered in {[str(d) for d in wav_dirs]} "
            f"(scanned={scanned}, excluded_fresh={excluded_fresh}, excluded_non_48k={excluded_non_48k})"
        )

    if len(records) == 1:
        train_records = list(records)
        val_records = list(records)
    else:
        n_val = max(1, int(round(float(val_frac) * len(records))))
        n_val = min(n_val, len(records) - 1)
        probe_indices = [i for i, r in enumerate(records) if r.is_probe]
        other_indices = [i for i, r in enumerate(records) if not r.is_probe]
        rng = random.Random(seed)
        rng.shuffle(probe_indices)
        rng.shuffle(other_indices)
        val_set = set(probe_indices[:n_val])
        if len(val_set) < n_val:
            val_set.update(other_indices[: (n_val - len(val_set))])
        train_records = []
        val_records = []
        for i, rec in enumerate(records):
            if i in val_set:
                rec.is_val = True
                val_records.append(rec)
            else:
                rec.is_val = False
                train_records.append(rec)

    tot_sec = sum(r.duration_s for r in records)
    native_sr_hist: Dict[str, int] = {}
    native_sr_sources: Dict[str, int] = {}
    low_band_count = 0
    for r in records:
        sr_k = str(r.native_sr)
        native_sr_hist[sr_k] = native_sr_hist.get(sr_k, 0) + 1
        native_sr_sources[r.native_sr_source] = native_sr_sources.get(r.native_sr_source, 0) + 1
        if r.valid_max_hz < FULLBAND_MASK_BYPASS_HZ:
            low_band_count += 1

    summary: Dict[str, Any] = {
        "wav_dirs": [str(d) for d in wav_dirs],
        "scanned_total": scanned,
        "excluded_fresh_count": excluded_fresh,
        "excluded_non_synthv_count": excluded_non_synthv,
        "excluded_non_48k_count": excluded_non_48k,
        "sha256_dedup_count": dedup_count,
        "unique_count": len(records),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "low_band_clip_count": low_band_count,
        "native_sr_histogram": native_sr_hist,
        "native_sr_sources": native_sr_sources,
        "low_band_dir_tokens": list(norm_tokens),
        "total_audio_minutes": round(tot_sec / 60.0, 2),
    }
    if verbose:
        print(
            f"[VOXVOC03-128 Corpus] scanned={scanned} excluded_fresh={excluded_fresh} "
            f"excluded_non_synthv={excluded_non_synthv} sha256_dedup={dedup_count} "
            f"unique={len(records)} (train={len(train_records)}, val={len(val_records)}, "
            f"low_band={low_band_count}, native_sr={native_sr_hist}, "
            f"total={summary['total_audio_minutes']:.2f} min)",
            flush=True,
        )
    return train_records, val_records, summary


def _load_oof_manifest_index(
    oof_mel_dir: Optional[Path],
) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    """Index `VOXFLOW3-128` `manifest.json` (`sha256` & `wav_stem` -> `.npy` path)."""
    by_sha: Dict[str, Path] = {}
    by_stem: Dict[str, Path] = {}
    if oof_mel_dir is None or not oof_mel_dir.is_dir():
        return by_sha, by_stem
    man_path = oof_mel_dir / "manifest.json"
    if not man_path.is_file():
        return by_sha, by_stem
    try:
        raw = json.loads(man_path.read_text(encoding="utf-8"))
    except Exception:
        return by_sha, by_stem
    entries = raw.get("entries", []) if isinstance(raw, dict) else []
    for ent in entries:
        if not isinstance(ent, dict):
            continue
        mp_raw = ent.get("mel_path", "")
        if not mp_raw:
            continue
        mp = Path(mp_raw)
        if not mp.is_file():
            mp = oof_mel_dir / mp.name
        if not mp.is_file():
            continue
        sha = str(ent.get("sha256", "")).strip().lower()
        if sha:
            by_sha[sha] = mp
            by_sha[sha[:16]] = mp
            by_sha[sha[:8]] = mp
        wp = str(ent.get("wav_path", "")).strip()
        if wp:
            by_stem[Path(wp).stem] = mp
        for field in ("stem", "name"):
            sv = str(ent.get(field, "")).strip()
            if sv:
                by_stem.setdefault(Path(sv).stem, mp)
    return by_sha, by_stem


def _validate_and_load_oof_npy(path: Path, n_frames: int) -> Optional[np.ndarray]:
    """Safely load a `[128, T]` OOF mel `.npy` (no pickle, finite check, length alignment)."""
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception:
        return None
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        return None
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape[0] != N_MELS and arr.shape[1] == N_MELS:
        arr = arr.T
    if arr.shape[0] != N_MELS or arr.shape[1] <= 0:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    if arr.shape[1] != n_frames:
        t_m = torch.from_numpy(arr)[None, :, :]
        arr = F.interpolate(t_m, size=n_frames, mode="linear", align_corners=False)[0].numpy()
    return np.clip(arr.astype(np.float32), math.log(LOG_CLAMP_MIN), 5.0)


def _find_oof_mel_npy(
    oof_mel_dir: Optional[Path],
    rec: WavClipRecord,
    n_frames: int,
    oof_index: Optional[Tuple[Dict[str, Path], Dict[str, Path]]] = None,
    npy_files_cache: Optional[List[Path]] = None,
) -> Optional[np.ndarray]:
    """Match precomputed `VOXFLOW3-128` `[128, T]` OOF mel `.npy` via manifest, stem, or SHA-256.

    Guards against glob metacharacters in filenames (`fnmatch.translate` / escaped matching),
    ambiguous multi-matches on short hashes, corrupt/non-finite `.npy` files, and zero-length arrays.
    """
    if oof_mel_dir is None or not oof_mel_dir.is_dir():
        return None
    found: Optional[Path] = None
    if oof_index is not None:
        by_sha, by_stem = oof_index
        sha_l = rec.sha256.lower()
        found = by_sha.get(sha_l) or by_sha.get(sha_l[:16]) or by_sha.get(sha_l[:8]) or by_stem.get(rec.name)
    if found is None:
        candidates = [
            oof_mel_dir / f"{rec.name}.npy",
            oof_mel_dir / f"svp_{rec.name}_{rec.sha256[:8]}.npy",
            oof_mel_dir / f"conn_{rec.name}_{rec.sha256[:8]}.npy",
            oof_mel_dir / f"{rec.sha256[:16]}.npy",
            oof_mel_dir / f"{rec.sha256[:20]}.npy",
        ]
        for c in candidates:
            if c.is_file():
                found = c
                break
    if found is None:
        # Use direct iterdir + fnmatch.fnmatchcase on escaped stems so clips containing `[` / `]`
        # never break Path.glob(), and require unambiguous single-file matches for fallback globs.
        npy_files = (
            npy_files_cache
            if npy_files_cache is not None
            else sorted(p for p in oof_mel_dir.iterdir() if p.is_file() and p.suffix == ".npy")
        )
        esc_name = "".join(
            f"[{ch}]" if ch in "*?[]" else ch for ch in rec.name
        )
        sha8 = rec.sha256[:8].lower()
        sha16 = rec.sha256[:16].lower()
        patterns = (
            f"*_{esc_name}_{sha8}.npy",
            f"{sha16}*.npy",
            f"*_{sha8}.npy",
            f"{esc_name}_oof.npy",
            f"svp_{esc_name}.npy",
        )
        for pat in patterns:
            matches = [p for p in npy_files if fnmatch.fnmatchcase(p.name.lower(), pat.lower())]
            if len(matches) == 1:
                found = matches[0]
                break
            if len(matches) > 1:
                # Reject ambiguous matches to prevent cross-clip OOF leakage
                continue
    if found is None:
        return None
    return _validate_and_load_oof_npy(found, n_frames)


def load_voxvoc03_items(
    records: Sequence[WavClipRecord],
    cache_dir: Path,
    mel_fn: MelSpectrogram48k128,
    device: torch.device,
    oof_mel_dir: Optional[Path] = None,
    crop_frames: int = VOCOS3_CROP_FRAMES,
    allow_resample: bool = False,
    max_items: int = 0,
) -> Tuple[List[Dict[str, Any]], int]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    f0_cache_dir = cache_dir / "f0_yin_v3"
    f0_cache_dir.mkdir(parents=True, exist_ok=True)
    oof_index = _load_oof_manifest_index(oof_mel_dir)
    npy_files_cache: Optional[List[Path]] = (
        sorted(p for p in oof_mel_dir.iterdir() if p.is_file() and p.suffix == ".npy")
        if (oof_mel_dir is not None and oof_mel_dir.is_dir())
        else None
    )

    use_records = list(records[:max_items]) if max_items > 0 else list(records)
    crop_samples = crop_frames * HOP_LENGTH
    items: List[Dict[str, Any]] = []
    real_oof_count = 0

    for idx, rec in enumerate(use_records):
        wav, _ = load_wav_48k_mono(rec.path, allow_resample=allow_resample)
        if len(wav) < crop_samples + HOP_LENGTH:
            continue
        n_frames = len(wav) // HOP_LENGTH
        wav = wav[: n_frames * HOP_LENGTH]

        f0_path = f0_cache_dir / f"{rec.sha256[:20]}_T{n_frames}.npy"
        if f0_path.is_file():
            f0 = np.load(f0_path).astype(np.float32)
            if len(f0) != n_frames:
                f0 = extract_f0_yin_fast(wav)
                np.save(f0_path, f0)
        else:
            f0 = extract_f0_yin_fast(wav)
            np.save(f0_path, f0)

        valid_starts = find_valid_starts(wav, crop_frames=crop_frames)
        with torch.no_grad():
            wav_t = torch.from_numpy(wav)[None, :].to(device)
            gt_mel = mel_fn(wav_t, safe_grad=False)[0].cpu().numpy().astype(np.float32)

        oof_mel = _find_oof_mel_npy(
            oof_mel_dir,
            rec,
            n_frames,
            oof_index=oof_index,
            npy_files_cache=npy_files_cache,
        )
        if oof_mel is not None:
            real_oof_count += 1

        items.append(
            {
                "record": rec,
                "name": rec.name,
                "sha256": rec.sha256,
                "native_sr": int(rec.native_sr),
                "valid_max_hz": float(rec.valid_max_hz),
                "wav_i16": np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16),
                "f0": f0,
                "gt_mel": gt_mel,
                "oof_mel": oof_mel,
                "valid_starts": valid_starts,
            }
        )
        if (idx + 1) % 100 == 0:
            print(
                f"[Features] Prepared {idx + 1}/{len(use_records)} clips "
                f"(real_oof_128={real_oof_count})",
                flush=True,
            )

    if not items:
        raise RuntimeError(f"No clips >= {crop_samples + HOP_LENGTH} samples available!")
    if oof_mel_dir is not None:
        if not oof_mel_dir.is_dir():
            print(
                f"[OOF WARNING] --oof-mel-dir does not exist or is not a directory: {oof_mel_dir}",
                flush=True,
            )
        elif real_oof_count == 0:
            n_npy = sum(1 for p in oof_mel_dir.iterdir() if p.is_file() and p.suffix == ".npy")
            print(
                f"[OOF WARNING] --oof-mel-dir={oof_mel_dir} has {n_npy} .npy files but matched "
                f"0/{len(items)} clips (real_oof_128=0); falling back to calibrated smoothing",
                flush=True,
            )
    return items, real_oof_count


def compute_mel128_stats(items: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-bin `[128]` mean and std across training GT mels."""
    s1 = np.zeros(N_MELS, dtype=np.float64)
    s2 = np.zeros(N_MELS, dtype=np.float64)
    n_tot = 0
    for it in items:
        m = it["gt_mel"].astype(np.float64)
        s1 += m.sum(axis=1)
        s2 += (m * m).sum(axis=1)
        n_tot += m.shape[1]
    mean = s1 / max(1, n_tot)
    var = np.maximum(s2 / max(1, n_tot) - mean * mean, 1e-4)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def sample_voxvoc03_batch(
    items: Sequence[Dict[str, Any]],
    batch_size: int,
    crop_frames: int = VOCOS3_CROP_FRAMES,
    oof_prob: float = 0.50,
    varispeed_prob: float = 0.35,
    max_shift_st: int = 2,
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], List[bool], List[bool], torch.Tensor]:
    r = rng if rng is not None else random
    shifts = [s for s in range(-max_shift_st, max_shift_st + 1) if s != 0]

    wavs: List[np.ndarray] = []
    f0s: List[np.ndarray] = []
    oof_crops: List[np.ndarray] = []
    use_oof_flags: List[bool] = []
    has_real_oof: List[bool] = []
    valid_max_hzs: List[float] = []

    for _ in range(batch_size):
        item = r.choice(items)
        wav = item["wav_i16"].astype(np.float32) / 32767.0
        f0 = item["f0"]
        want_oof = r.random() < oof_prob
        item_has_real_oof = item["oof_mel"] is not None
        if "valid_max_hz" in item:
            base_vmh = float(item["valid_max_hz"])
        elif "native_sr" in item:
            base_vmh = compute_valid_max_hz(item["native_sr"])
        elif "record" in item:
            base_vmh = compute_valid_max_hz(item["record"].native_sr)
        else:
            base_vmh = compute_valid_max_hz(SAMPLE_RATE)

        used_varispeed = False
        if (not (want_oof and item_has_real_oof)) and shifts and (r.random() < varispeed_prob):
            st = float(r.choice(shifts))
            wav_s, f0_s = varispeed_resample(wav, f0, st)
            n_fr = len(wav_s) // HOP_LENGTH
            if n_fr >= crop_frames:
                sf_idx = r.randint(0, n_fr - crop_frames)
                seg = wav_s[sf_idx * HOP_LENGTH : (sf_idx + crop_frames) * HOP_LENGTH]
                f0_seg = f0_s[sf_idx : sf_idx + crop_frames]
                if float(np.sqrt(np.mean(seg * seg))) >= 0.008:
                    wavs.append(seg)
                    f0s.append(f0_seg)
                    oof_crops.append(np.zeros((N_MELS, crop_frames), dtype=np.float32))
                    use_oof_flags.append(want_oof)
                    has_real_oof.append(False)
                    if base_vmh < FULLBAND_MASK_BYPASS_HZ:
                        ratio = 2.0 ** (st / 12.0)
                        valid_max_hzs.append(float(min(VALID_MAX_HZ_CAP, base_vmh * ratio)))
                    else:
                        valid_max_hzs.append(base_vmh)
                    used_varispeed = True

        if not used_varispeed:
            sf_idx = int(r.choice(item["valid_starts"]))
            seg = wav[sf_idx * HOP_LENGTH : (sf_idx + crop_frames) * HOP_LENGTH]
            f0_seg = f0[sf_idx : sf_idx + crop_frames]
            wavs.append(seg)
            f0s.append(f0_seg)
            use_oof_flags.append(want_oof)
            valid_max_hzs.append(base_vmh)
            if want_oof and item_has_real_oof:
                oof_seg = item["oof_mel"][:, sf_idx : sf_idx + crop_frames]
                if r.random() < 0.40:
                    gt_seg = item["gt_mel"][:, sf_idx : sf_idx + crop_frames]
                    beta = r.uniform(0.55, 0.95)
                    oof_seg = (beta * oof_seg + (1.0 - beta) * gt_seg).astype(np.float32)
                oof_crops.append(oof_seg)
                has_real_oof.append(True)
            else:
                oof_crops.append(np.zeros((N_MELS, crop_frames), dtype=np.float32))
                has_real_oof.append(False)

    wav_t = torch.from_numpy(np.stack(wavs, axis=0))
    f0_t = torch.from_numpy(np.stack(f0s, axis=0))
    oof_t = torch.from_numpy(np.stack(oof_crops, axis=0)) if any(has_real_oof) else None
    valid_max_hz_t = torch.tensor(valid_max_hzs, dtype=torch.float32)
    return wav_t, f0_t, oof_t, use_oof_flags, has_real_oof, valid_max_hz_t


# ---------------------------------------------------------------------------
# Single Studio-Glass GAN Training Step (CUDA BF16 & Apple M5 MPS FP32-Safe!)
# ---------------------------------------------------------------------------
def run_voxvoc03_train_step(
    gen: Vocos48kV3,
    disc: Optional[CombinedDiscriminatorV3],
    opt_g: torch.optim.Optimizer,
    opt_d: Optional[torch.optim.Optimizer],
    mel_fn: MelSpectrogram48k128,
    spec_loss_fn: PhaseAwareMRSTFTLoss,
    aw_phase_fn: AntiWrappingPhaseLoss,
    eih_loss_fn: InterHarmonicVoidLoss,
    piri_loss_fn: SoftPiriformBalanceLoss,
    wav: torch.Tensor,
    f0: torch.Tensor,
    oof_mel_batch: Optional[torch.Tensor],
    use_oof_flags: Sequence[bool],
    has_real_oof: Sequence[bool],
    step: int,
    gan_start_step: int = 1000,
    gan_loss_mode: str = "hinge",
    adv_weight: float = 1.0,
    fm_weight: float = 2.0,
    aw_phase_weight: float = 6.0,
    eih_weight: float = 0.35,
    piriform_weight: float = 0.20,
    oof_blur_strength: float = 1.0,
    grad_clip: float = 5.0,
    use_bf16: bool = False,
    valid_max_hz: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Execute one Generator (+ optional MPD/MRD/MS-SB-HF Discriminator) step."""
    gen.train()
    device = wav.device
    B = wav.shape[0]
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    gan_active = (disc is not None) and (opt_d is not None) and (step >= gan_start_step)
    vmh_full = (
        torch.as_tensor(valid_max_hz, device=device, dtype=torch.float32).reshape(-1)
        if valid_max_hz is not None
        else torch.full((B,), compute_valid_max_hz(gen.sample_rate), device=device, dtype=torch.float32)
    )
    if vmh_full.numel() == 1:
        vmh_full = vmh_full.expand(B)
    elif vmh_full.numel() != B:
        raise ValueError(f"valid_max_hz must have 1 or batch_size={B} elements, got {vmh_full.numel()}")
    vmh = _normalize_valid_max_hz(vmh_full, B, device)

    with torch.no_grad():
        mel_gt = mel_fn(wav, safe_grad=False)  # [B, 128, T]
        mel_in = mel_gt.clone()
        fallback_indices = [
            i for i in range(B) if use_oof_flags[i] and (not has_real_oof[i])
        ]
        real_indices = [
            i for i in range(B) if use_oof_flags[i] and has_real_oof[i]
        ]
        if real_indices and oof_mel_batch is not None:
            oof_dev = oof_mel_batch.to(device, non_blocking=True)
            for i in real_indices:
                mel_in[i] = oof_dev[i]
        if fallback_indices:
            aug = apply_calibrated_oof_mel128_aug(
                mel_gt[fallback_indices], strength=oof_blur_strength
            )
            for k, i in enumerate(fallback_indices):
                mel_in[i] = aug[k]
        alpha_ref = estimate_harmonicity_target(
            wav,
            f0,
            mel_fn.hann_window,
            n_fft=gen.n_fft,
            hop_length=gen.hop_length,
            sample_rate=gen.sample_rate,
        )

    # 1. Forward Generator
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        pred, aux = gen(mel_in, f0, return_aux=True)

    # 2. Discriminator Step (when GAN active)
    # Apply exact per-sample rfft Nyquist projection on low-band clips (< 23 kHz)
    # so 12-24 kHz energy CANNOT leak via STFT Hann sidelobes into <= 11.5 kHz
    # log-mag / atan2 phase bins. Full-band 48 kHz clips bypass this identically.
    if vmh is not None:
        wav_loss = _apply_nyquist_mask_wav(wav, vmh, gen.sample_rate)
        pred_loss = _apply_nyquist_mask_wav(pred, vmh, gen.sample_rate)
        with torch.no_grad():
            mel_gt_loss = mel_fn(wav_loss, safe_grad=False)
    else:
        wav_loss = wav
        pred_loss = pred
        mel_gt_loss = mel_gt

    d_loss_val = 0.0
    d_grad_norm = 0.0
    disc_sample_masks = (
        disc.sample_valid_masks(vmh, B, device) if (gan_active and disc is not None) else None
    )
    if gan_active:
        assert disc is not None and opt_d is not None
        disc.train()
        for p in disc.parameters():
            p.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            d_real_outs, _ = disc(wav_loss.unsqueeze(1), valid_max_hz=vmh)
            d_fake_outs, _ = disc(pred_loss.detach().unsqueeze(1), valid_max_hz=vmh)
            l_d = adversarial_d_loss(
                d_real_outs, d_fake_outs, mode=gan_loss_mode, sample_masks=disc_sample_masks
            )
        if not torch.isfinite(l_d):
            raise RuntimeError(f"Non-finite discriminator loss at step {step}: {l_d.item()}")
        l_d.backward()
        d_grad_norm = float(torch.nn.utils.clip_grad_norm_(disc.parameters(), grad_clip).item())
        opt_d.step()
        d_loss_val = float(l_d.detach().item())

    # 3. Generator Losses (reconstruction + physics + FreeV anti-wrapping phase + GAN)
    mel_pred = mel_fn(pred_loss, safe_grad=True)
    l_mel, l_hf_mel = compute_masked_mel_losses(
        mel_pred, mel_gt_loss, valid_max_hz=vmh, hf_start_bin=HF_MEL_START_BIN
    )
    l_mag, l_cplx, l_phase = spec_loss_fn(pred_loss, wav_loss, valid_max_hz=vmh)
    l_aw = (
        aw_phase_fn(pred_loss, wav_loss, valid_max_hz=vmh)
        if aw_phase_weight > 0.0
        else pred.new_tensor(0.0)
    )
    l_eih = (
        eih_loss_fn(pred_loss, wav_loss, f0, valid_max_hz=vmh)
        if eih_weight > 0.0
        else pred.new_tensor(0.0)
    )
    l_piri = (
        piri_loss_fn(pred_loss, wav_loss, f0, valid_max_hz=vmh)
        if piriform_weight > 0.0
        else pred.new_tensor(0.0)
    )

    vm = aux["uv"].expand_as(aux["mix_logit"])
    if vmh is not None:
        vm = vm * (gen.carrier.bin_freqs.view(1, -1, 1) <= vmh.view(-1, 1, 1)).to(vm.dtype)
    l_alpha = (
        F.binary_cross_entropy_with_logits(aux["mix_logit"], alpha_ref, reduction="none") * vm
    ).sum() / vm.sum().clamp(min=1.0)

    l_adv = pred.new_tensor(0.0)
    l_fm = pred.new_tensor(0.0)
    if gan_active:
        assert disc is not None
        for p in disc.parameters():
            p.requires_grad_(False)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            with torch.no_grad():
                _, real_fmaps = disc(wav_loss.unsqueeze(1), valid_max_hz=vmh)
            fake_outs, fake_fmaps = disc(pred_loss.unsqueeze(1), valid_max_hz=vmh)
            l_adv = adversarial_g_loss(
                fake_outs, mode=gan_loss_mode, sample_masks=disc_sample_masks
            )
            l_fm = feature_matching_loss(
                real_fmaps, fake_fmaps, sample_masks=disc_sample_masks
            )
        for p in disc.parameters():
            p.requires_grad_(True)

    l_total = (
        45.0 * l_mel
        + 10.0 * l_hf_mel
        + 15.0 * l_mag
        + 8.0 * l_cplx
        + 6.0 * l_phase
        + float(aw_phase_weight) * l_aw
        + 1.5 * l_alpha
        + float(eih_weight) * l_eih
        + float(piriform_weight) * l_piri
        + (float(adv_weight) * l_adv + float(fm_weight) * l_fm if gan_active else 0.0)
    )

    if not torch.isfinite(l_total):
        raise RuntimeError(
            f"Non-finite generator loss at step {step}: total={l_total.item()} "
            f"mel={l_mel.item()} aw={l_aw.item()} adv={l_adv.item()}"
        )

    opt_g.zero_grad(set_to_none=True)
    l_total.backward()
    g_grad_norm = float(torch.nn.utils.clip_grad_norm_(gen.parameters(), grad_clip).item())
    opt_g.step()

    return {
        "total": float(l_total.detach().item()),
        "mel_l1": float(l_mel.detach().item()),
        "hf_mel_l1": float(l_hf_mel.detach().item()),
        "mr_stft": float(l_mag.detach().item()),
        "cplx_stft": float(l_cplx.detach().item()),
        "phase_if": float(l_phase.detach().item()),
        "aw_phase": float(l_aw.detach().item()),
        "alpha_bce": float(l_alpha.detach().item()),
        "e_ih": float(l_eih.detach().item()),
        "piriform": float(l_piri.detach().item()),
        "g_adv": float(l_adv.detach().item()),
        "g_fm": float(l_fm.detach().item()),
        "d_loss": d_loss_val,
        "g_grad_norm": g_grad_norm,
        "d_grad_norm": d_grad_norm,
        "gan_active": 1.0 if gan_active else 0.0,
        "low_band_frac": float((vmh_full < MEL_MASK_MAX_HZ).float().mean().item()),
        "valid_max_hz_min": float(vmh_full.min().item()),
    }


# ---------------------------------------------------------------------------
# Validation Evaluator
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_voxvoc03(
    gen: Vocos48kV3,
    val_items: Sequence[Dict[str, Any]],
    mel_fn: MelSpectrogram48k128,
    spec_loss_fn: PhaseAwareMRSTFTLoss,
    aw_phase_fn: AntiWrappingPhaseLoss,
    eih_loss_fn: InterHarmonicVoidLoss,
    piri_loss_fn: SoftPiriformBalanceLoss,
    device: torch.device,
    out_wav_dir: Optional[Path] = None,
    max_wavs: int = 4,
    max_sec: float = 4.0,
) -> Dict[str, Any]:
    gen.eval()
    if out_wav_dir is not None:
        out_wav_dir.mkdir(parents=True, exist_ok=True)

    max_frames = int(max_sec * SAMPLE_RATE / HOP_LENGTH)
    mel_l1s, hf_l1s, stft_ls, aw_ls, eih_ls, piri_ls, zcr_rs = [], [], [], [], [], [], []
    oof_mel_l1s: List[float] = []

    for i, item in enumerate(val_items):
        wav_np = item["wav_i16"].astype(np.float32) / 32767.0
        n_fr = min(max_frames, len(wav_np) // HOP_LENGTH)
        if n_fr < 16:
            continue
        wav_np = wav_np[: n_fr * HOP_LENGTH]
        f0_np = item["f0"][:n_fr]

        wav_t = torch.from_numpy(wav_np)[None, :].to(device)
        f0_t = torch.from_numpy(f0_np)[None, :].to(device)
        item_vmh = (
            float(item["valid_max_hz"])
            if "valid_max_hz" in item
            else compute_valid_max_hz(item.get("native_sr", SAMPLE_RATE))
        )
        vmh_t = torch.tensor([item_vmh], device=device, dtype=torch.float32)
        mel_t = mel_fn(wav_t, safe_grad=False)
        pred_t = gen(mel_t, f0_t, seed=42 + i)
        if item_vmh < FULLBAND_MASK_BYPASS_HZ:
            wav_eval = _apply_nyquist_mask_wav(wav_t, vmh_t, gen.sample_rate)
            pred_eval = _apply_nyquist_mask_wav(pred_t, vmh_t, gen.sample_rate)
            mel_t_eval = mel_fn(wav_eval, safe_grad=False)
        else:
            wav_eval = wav_t
            pred_eval = pred_t
            mel_t_eval = mel_t
        mel_p = mel_fn(pred_eval, safe_grad=False)

        ml1_t, hfl1_t = compute_masked_mel_losses(
            mel_p, mel_t_eval, valid_max_hz=vmh_t, hf_start_bin=HF_MEL_START_BIN
        )
        ml1 = float(ml1_t.item())
        hfl1 = float(hfl1_t.item())
        lm, _lc, _lp = spec_loss_fn(pred_eval, wav_eval, valid_max_hz=vmh_t)
        law = float(aw_phase_fn(pred_eval, wav_eval, valid_max_hz=vmh_t).item())
        le = float(eih_loss_fn(pred_eval, wav_eval, f0_t, valid_max_hz=vmh_t).item())
        lpi = float(piri_loss_fn(pred_eval, wav_eval, f0_t, valid_max_hz=vmh_t).item())

        pred_np = pred_t[0].cpu().numpy()
        zr = zero_crossing_rate_hz(pred_np) / max(zero_crossing_rate_hz(wav_np), 1.0)

        mel_l1s.append(ml1)
        hf_l1s.append(hfl1)
        stft_ls.append(float(lm.item()))
        aw_ls.append(law)
        eih_ls.append(le)
        piri_ls.append(lpi)
        zcr_rs.append(zr)

        if item.get("oof_mel") is not None:
            oof_t = torch.from_numpy(item["oof_mel"][:, :n_fr])[None, :, :].to(device)
            pred_oof = gen(oof_t, f0_t, seed=142 + i)
            pred_oof_eval = (
                _apply_nyquist_mask_wav(pred_oof, vmh_t, gen.sample_rate)
                if item_vmh < FULLBAND_MASK_BYPASS_HZ
                else pred_oof
            )
            mel_oof_p = mel_fn(pred_oof_eval, safe_grad=False)
            oof_ml1_t, _ = compute_masked_mel_losses(
                mel_oof_p, mel_t_eval, valid_max_hz=vmh_t, hf_start_bin=HF_MEL_START_BIN
            )
            oof_mel_l1s.append(float(oof_ml1_t.item()))

        if out_wav_dir is not None and i < max_wavs:
            tag = f"{i:02d}_{item['name'][:32]}"
            sf.write(str(out_wav_dir / f"{tag}_ref.wav"), wav_np, SAMPLE_RATE, subtype="PCM_16")
            sf.write(
                str(out_wav_dir / f"{tag}_voxvoc03_128.wav"), pred_np, SAMPLE_RATE, subtype="PCM_16"
            )

    mean_mel = float(np.mean(mel_l1s))
    mean_hf = float(np.mean(hf_l1s))
    mean_stft = float(np.mean(stft_ls))
    mean_aw = float(np.mean(aw_ls))
    mean_eih = float(np.mean(eih_ls))
    mean_piri = float(np.mean(piri_ls))
    mean_zcr = float(np.mean(zcr_rs))
    zcr_pen = abs(math.log(max(mean_zcr, 0.1)))

    composite = (
        mean_mel
        + 0.40 * mean_hf
        + 0.25 * mean_stft
        + 0.15 * mean_aw
        + 0.10 * mean_eih
        + 0.05 * mean_piri
        + 0.30 * zcr_pen
    )
    res: Dict[str, Any] = {
        "n_val": len(mel_l1s),
        "mel_l1": round(mean_mel, 4),
        "hf_mel_l1": round(mean_hf, 4),
        "mr_stft": round(mean_stft, 4),
        "aw_phase": round(mean_aw, 4),
        "e_ih_loss": round(mean_eih, 4),
        "piriform_loss": round(mean_piri, 4),
        "zcr_ratio": round(mean_zcr, 4),
        "composite_score": round(composite, 4),
    }
    if oof_mel_l1s:
        res["oof_mel_l1"] = round(float(np.mean(oof_mel_l1s)), 4)
        res["n_val_oof"] = len(oof_mel_l1s)
    return res


# ---------------------------------------------------------------------------
# Device Helper, CLI & Full Training Orchestrator
# ---------------------------------------------------------------------------
def select_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Studio-Glass VOXVOC03-128-GAN Trainer (48 kHz, 128-mel, n_fft=2048, flags=15)"
    )
    ap.add_argument(
        "--wav-dirs",
        type=str,
        action="append",
        required=True,
        help="Comma-separated raw 48 kHz Pure-SynthV WAV folder(s), e.g. dir1,dir2",
    )
    ap.add_argument(
        "--oof-mel-dir",
        type=Path,
        default=None,
        help="Optional directory of precomputed VOXFLOW3-128 [128, T] .npy OOF mels",
    )
    ap.add_argument("--init-bin", type=Path, default=None, help="Optional compatible VOXVOC02 .bin warm-start")
    ap.add_argument("--resume-ckpt", type=Path, default=None, help="Optional .pt checkpoint to resume from")
    ap.add_argument("--out-dir", type=Path, default=URSULA_ROOT / "models")
    ap.add_argument("--out-name", type=str, default="ursula_voxvoc03_128_gan_48k")
    ap.add_argument("--cache-dir", type=Path, default=SCRIPT_DIR / "cache_voxvoc03_128")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--allow-all-voices", action="store_true", help="Disable non-SynthV filename filter (always excludes -fresh-)")
    ap.add_argument("--allow-resample", action="store_true", help="Allow resampling non-48 kHz WAVs to 48 kHz")
    ap.add_argument(
        "--low-band-dir-tokens",
        type=str,
        default="",
        help="Optional comma-separated path/filename tokens treated as low-band native SR (e.g. libritts_r,libritts,story_tts)",
    )
    ap.add_argument(
        "--low-band-sr",
        type=int,
        default=DEFAULT_LOW_BAND_SR,
        help="Fallback native_sr (Hz) assigned when a clip matches --low-band-dir-tokens without explicit sidecar/manifest native_sr",
    )

    # Architecture (defaults locked to Studio-Glass VOXVOC03-128)
    ap.add_argument("--dim", type=int, default=VOCOS3_DIM)
    ap.add_argument("--hidden-dim", type=int, default=VOCOS3_HIDDEN_DIM)
    ap.add_argument("--n-blocks", type=int, default=VOCOS3_N_BLOCKS)
    ap.add_argument("--n-harmonics", type=int, default=VOCOS3_N_HARMONICS)
    ap.add_argument(
        "--flags",
        type=int,
        default=DEFAULT_FLAGS,
        help="VOXVOC02 feature bitmask: 15 (V2 standard) or 31 (V3 Studio-Glass + FLAG_MICRO_JITTER=1<<4)",
    )
    ap.add_argument(
        "--export-fp16",
        action="store_true",
        help=(
            "Explicitly confirm FP16-weight / FP32-norm-bias VOXVOC02 export matching Rust "
            "crates/ursula-engine/src/vocos.rs (read_f16_vec weights, read_f32_vec biases/LN/stats; "
            "VOXVOC02 always uses this layout for native zero-dep Rust loading)."
        ),
    )

    # Training & GAN schedule
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--gan-start-step", type=int, default=2000)
    ap.add_argument("--gan-loss", type=str, choices=("hinge", "lsgan"), default="hinge")
    ap.add_argument("--adv-weight", type=float, default=1.0)
    ap.add_argument("--fm-weight", type=float, default=2.0)
    ap.add_argument("--aw-phase-weight", type=float, default=6.0)
    ap.add_argument("--eih-weight", type=float, default=0.35)
    ap.add_argument("--piriform-weight", type=float, default=0.20)
    ap.add_argument("--oof-prob", type=float, default=0.50)
    ap.add_argument("--oof-blur-strength", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--crop-frames", type=int, default=VOCOS3_CROP_FRAMES)
    ap.add_argument("--lr-g", type=float, default=2e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--varispeed-prob", type=float, default=0.35)
    ap.add_argument("--varispeed-max-st", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--bf16", action="store_true", help="Enable BF16 autocast on CUDA (ignored on MPS/CPU)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-ab-wavs", action="store_true")
    ap.add_argument("--out-bin-override", type=Path, default=None, help="Optional explicit output .bin path")
    return ap


def train_voxvoc03_128_gan(args: argparse.Namespace) -> Dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    use_bf16 = bool(args.bf16 and device.type == "cuda")

    wav_dirs = parse_wav_dirs_arg(args.wav_dirs)
    print(
        f"[VOXVOC03-128-GAN] device={device} bf16={use_bf16} steps={args.steps} "
        f"gan_start={args.gan_start_step} gan_loss={args.gan_loss} "
        f"dim={args.dim} hidden={args.hidden_dim} blocks={args.n_blocks} flags={args.flags}",
        flush=True,
    )

    low_band_dir_tokens = parse_low_band_dir_tokens_arg(getattr(args, "low_band_dir_tokens", ""))
    low_band_sr = int(getattr(args, "low_band_sr", DEFAULT_LOW_BAND_SR))
    train_recs, val_recs, corpus_summary = discover_pure_synthv_wav_dirs(
        wav_dirs=wav_dirs,
        val_frac=args.val_frac,
        seed=args.seed,
        allow_all_voices=args.allow_all_voices,
        allow_resample=args.allow_resample,
        low_band_dir_tokens=low_band_dir_tokens,
        low_band_sr=low_band_sr,
        verbose=True,
    )

    mel_fn = MelSpectrogram48k128().to(device)
    spec_loss_fn = PhaseAwareMRSTFTLoss().to(device)
    aw_phase_fn = AntiWrappingPhaseLoss(n_fft=VOCOS3_N_FFT, hop_length=VOCOS3_HOP_LENGTH).to(device)
    eih_loss_fn = InterHarmonicVoidLoss(
        sample_rate=SAMPLE_RATE, n_fft=VOCOS3_N_FFT, hop_length=VOCOS3_HOP_LENGTH
    ).to(device)
    piri_loss_fn = SoftPiriformBalanceLoss(
        sample_rate=SAMPLE_RATE, n_fft=VOCOS3_N_FFT, hop_length=VOCOS3_HOP_LENGTH
    ).to(device)

    train_items, train_real_oof = load_voxvoc03_items(
        train_recs,
        cache_dir=args.cache_dir,
        mel_fn=mel_fn,
        device=device,
        oof_mel_dir=args.oof_mel_dir,
        crop_frames=args.crop_frames,
        allow_resample=args.allow_resample,
    )
    val_items, val_real_oof = load_voxvoc03_items(
        val_recs,
        cache_dir=args.cache_dir,
        mel_fn=mel_fn,
        device=device,
        oof_mel_dir=args.oof_mel_dir,
        crop_frames=args.crop_frames,
        allow_resample=args.allow_resample,
    )

    gen = Vocos48kV3(
        n_mels=VOCOS3_N_MELS,
        dim=args.dim,
        hidden_dim=args.hidden_dim,
        n_blocks=args.n_blocks,
        dw_kernel=VOCOS3_DW_KERNEL,
        embed_kernel=VOCOS3_EMBED_KERNEL,
        n_fft=VOCOS3_N_FFT,
        hop_length=VOCOS3_HOP_LENGTH,
        sample_rate=VOCOS3_SAMPLE_RATE,
        num_harmonics=args.n_harmonics,
        flags=args.flags,
    )

    if args.init_bin is not None and args.init_bin.is_file():
        load_voxvoc02_bin(
            args.init_bin,
            model=gen,
            override_n_harmonics=args.n_harmonics,
            override_flags=args.flags,
        )
        print(f"[Init] Warm-started Vocos48kV3 from {args.init_bin}", flush=True)
    else:
        mel_mean, mel_std = compute_mel128_stats(train_items)
        with torch.no_grad():
            gen.mel_mean.copy_(torch.from_numpy(mel_mean))
            gen.mel_std.copy_(torch.from_numpy(mel_std))

    disc = CombinedDiscriminatorV3(sample_rate=SAMPLE_RATE)

    start_step = 0
    if args.resume_ckpt is not None and args.resume_ckpt.is_file():
        ckpt = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        gen.load_state_dict(ckpt["gen"], strict=True)
        if "disc" in ckpt:
            disc.load_state_dict(ckpt["disc"], strict=True)
        start_step = int(ckpt.get("step", 0))
        print(f"[Resume] Loaded checkpoint {args.resume_ckpt} @ step {start_step}", flush=True)

    gen.to(device)
    disc.to(device)

    ema_gen = copy.deepcopy(gen).eval()
    for p in ema_gen.parameters():
        p.requires_grad_(False)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = args.out_bin_override if args.out_bin_override is not None else (args.out_dir / f"{args.out_name}.bin")
    out_ckpt = args.out_dir / f"{args.out_name}_best.pt"
    out_report = args.out_dir / f"{args.out_name}_report.json"

    m0 = evaluate_voxvoc03(
        ema_gen, val_items, mel_fn, spec_loss_fn, aw_phase_fn, eih_loss_fn, piri_loss_fn, device
    )
    m0["step"] = start_step
    history: List[Dict[str, Any]] = [m0]
    best_score = float(m0["composite_score"])
    best_step = start_step
    best_metrics = dict(m0)
    best_ema_state = copy.deepcopy(ema_gen.state_dict())
    print(f"[Eval step {start_step} baseline] {json.dumps(m0)}", flush=True)

    t0 = time.time()
    rng = random.Random(args.seed + 1337)
    last_stats: Dict[str, float] = {}

    for step in range(start_step + 1, args.steps + 1):
        if step <= args.warmup_steps:
            scale = float(step) / float(max(1, args.warmup_steps))
            lr_g = args.lr_g * scale
            lr_d = args.lr_d * scale
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
            lr_g = args.min_lr + (args.lr_g - args.min_lr) * cos_f
            lr_d = args.min_lr + (args.lr_d - args.min_lr) * cos_f
        for pg in opt_g.param_groups:
            pg["lr"] = lr_g
        for pg in opt_d.param_groups:
            pg["lr"] = lr_d

        wav_cpu, f0_cpu, oof_cpu, use_oof_flags, has_real_oof, valid_max_hz_cpu = sample_voxvoc03_batch(
            train_items,
            batch_size=args.batch_size,
            crop_frames=args.crop_frames,
            oof_prob=args.oof_prob,
            varispeed_prob=args.varispeed_prob,
            max_shift_st=args.varispeed_max_st,
            rng=rng,
        )
        wav = wav_cpu.to(device, non_blocking=True)
        f0 = f0_cpu.to(device, non_blocking=True)
        valid_max_hz = valid_max_hz_cpu.to(device, non_blocking=True)

        last_stats = run_voxvoc03_train_step(
            gen=gen,
            disc=disc,
            opt_g=opt_g,
            opt_d=opt_d,
            mel_fn=mel_fn,
            spec_loss_fn=spec_loss_fn,
            aw_phase_fn=aw_phase_fn,
            eih_loss_fn=eih_loss_fn,
            piri_loss_fn=piri_loss_fn,
            wav=wav,
            f0=f0,
            oof_mel_batch=oof_cpu,
            use_oof_flags=use_oof_flags,
            has_real_oof=has_real_oof,
            step=step,
            gan_start_step=args.gan_start_step,
            gan_loss_mode=args.gan_loss,
            adv_weight=args.adv_weight,
            fm_weight=args.fm_weight,
            aw_phase_weight=args.aw_phase_weight,
            eih_weight=args.eih_weight,
            piriform_weight=args.piriform_weight,
            oof_blur_strength=args.oof_blur_strength,
            use_bf16=use_bf16,
            valid_max_hz=valid_max_hz,
        )

        with torch.no_grad():
            d = float(args.ema_decay)
            for ep, p in zip(ema_gen.parameters(), gen.parameters()):
                ep.mul_(d).add_(p, alpha=1.0 - d)

        if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"step {step:5d}/{args.steps} | lr={lr_g:.2e} tot={last_stats['total']:.3f} "
                f"mel={last_stats['mel_l1']:.4f} hf={last_stats['hf_mel_l1']:.4f} "
                f"stft={last_stats['mr_stft']:.4f} aw={last_stats['aw_phase']:.4f} "
                f"e_ih={last_stats['e_ih']:.4f} piri={last_stats['piriform']:.4f} "
                f"adv={last_stats['g_adv']:.3f} fm={last_stats['g_fm']:.3f} "
                f"d={last_stats['d_loss']:.3f} | {time.time() - t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ab_dir = (
                args.out_dir / f"{args.out_name}_ab_step{step:05d}"
                if args.save_ab_wavs
                else None
            )
            m = evaluate_voxvoc03(
                ema_gen,
                val_items,
                mel_fn,
                spec_loss_fn,
                aw_phase_fn,
                eih_loss_fn,
                piri_loss_fn,
                device,
                out_wav_dir=ab_dir,
            )
            m["step"] = step
            history.append(m)
            print(f"[Eval step {step}] {json.dumps(m)}", flush=True)

            if float(m["composite_score"]) <= best_score:
                best_score = float(m["composite_score"])
                best_step = step
                best_metrics = dict(m)
                best_ema_state = copy.deepcopy(ema_gen.state_dict())
                torch.save(
                    {
                        "schema": "ursula.voxvoc03_128_gan/1.0",
                        "step": step,
                        "gen": best_ema_state,
                        "disc": disc.state_dict(),
                        "metrics": m,
                    },
                    out_ckpt,
                )

    ema_gen.load_state_dict(best_ema_state, strict=True)
    export_meta = export_voxvoc02_bin(ema_gen, out_bin, magic=VOXVOC02_MAGIC, write_sha256=True)

    rt_tmp = out_bin.with_name(f".{out_bin.name}.rt_check.bin")
    try:
        rt_report = verify_voxvoc02_roundtrip(out_bin, rt_tmp)
    finally:
        rt_tmp.unlink(missing_ok=True)

    report = {
        "schema": "ursula.voxvoc03_128_gan_report/1.0",
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
        "device": str(device),
        "bf16": use_bf16,
        "config": {
            "n_mels": VOCOS3_N_MELS,
            "dim": int(args.dim),
            "hidden_dim": int(args.hidden_dim),
            "n_blocks": int(args.n_blocks),
            "n_fft": VOCOS3_N_FFT,
            "hop_length": VOCOS3_HOP_LENGTH,
            "sample_rate": VOCOS3_SAMPLE_RATE,
            "n_harmonics": int(args.n_harmonics),
            "flags": int(args.flags),
            "export_fp16": True,
            "steps": int(args.steps),
            "gan_start_step": int(args.gan_start_step),
            "gan_loss": args.gan_loss,
            "adv_weight": float(args.adv_weight),
            "fm_weight": float(args.fm_weight),
            "aw_phase_weight": float(args.aw_phase_weight),
            "eih_weight": float(args.eih_weight),
            "piriform_weight": float(args.piriform_weight),
            "oof_prob": float(args.oof_prob),
        },
        "corpus": corpus_summary,
        "oof_coverage": {
            "train_real_oof_clips": train_real_oof,
            "val_real_oof_clips": val_real_oof,
        },
        "best_step": best_step,
        "best_score": round(best_score, 4),
        "last_train_stats": last_stats,
        "baseline_metrics": m0,
        "final_best_metrics": best_metrics,
        "history": history,
        "artifacts": export_meta,
        "roundtrip_verification": rt_report,
    }
    atomic_write_text(out_report, json.dumps(report, indent=2) + "\n")
    print(
        f"[DONE] Exported {out_bin} ({export_meta['file_size_bytes']} B, "
        f"sha256={export_meta['sha256'][:16]}..., rt_max_diff={rt_report['max_param_abs_diff']:.2e})",
        flush=True,
    )
    return report


def main() -> None:
    args = build_arg_parser().parse_args()
    train_voxvoc03_128_gan(args)


if __name__ == "__main__":
    main()
