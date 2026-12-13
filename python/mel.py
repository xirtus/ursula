"""Shared 48 kHz 80-bin HTK Slaney Mel spectrogram contract for VOXNSF01.

Exact parameters locked across Vocoder (Agent 1), Acoustic/Flow (Agent 2),
and Rust VOXNSF01 runtime (Agent 3):
  - sr = 48000
  - n_fft = 1024
  - win_length = 1024 (periodic Hann)
  - hop_length = 240 (5.0 ms exact frame step)
  - n_mels = 80
  - fmin = 40.0, fmax = 18000.0
  - HTK mel scale: mel = 2595 * log10(1 + f / 700)
  - Slaney area normalization: each triangle * 2.0 / (f_right - f_left)
  - STFT padding: reflect pad (n_fft - hop_length) // 2 = 392 on both sides, center=False
    so waveform length L = T * 240 maps to EXACTLY T mel frames!
  - Linear magnitude |STFT| -> mel filterbank -> log(clamp(mel, min=1e-5))
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 48000
N_FFT = 1024
WIN_LENGTH = 1024
HOP_LENGTH = 240
N_MELS = 80
FMIN = 40.0
FMAX = 18000.0
STFT_PAD = (N_FFT - HOP_LENGTH) // 2  # 392
LOG_CLAMP_MIN = 1e-5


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
    """Return [n_mels, n_fft // 2 + 1] float32 HTK triangular filterbank with norm='slaney'."""
    m_min = float(hz_to_mel_htk(fmin))
    m_max = float(hz_to_mel_htk(fmax))
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = mel_to_hz_htk(m_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        f_left = f_pts[m]
        f_center = f_pts[m + 1]
        f_right = f_pts[m + 2]
        lower = (fft_freqs - f_left) / (f_center - f_left)
        upper = (f_right - fft_freqs) / (f_right - f_center)
        tri = np.maximum(0.0, np.minimum(lower, upper))
        enorm = 2.0 / (f_right - f_left)
        fb[m] = tri * enorm
    return fb.astype(np.float32)


class MelSpectrogram48k(nn.Module):
    """Differentiable 48 kHz 80-bin HTK Slaney log-mel spectrogram."""

    def __init__(self) -> None:
        super().__init__()
        fb = torch.from_numpy(build_mel_filterbank())
        window = torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float32)
        self.register_buffer("mel_basis", fb, persistent=False)
        self.register_buffer("hann_window", window, persistent=False)

    def forward(self, wav: torch.Tensor, safe_grad: bool = True) -> torch.Tensor:
        """Compute log-mel spectrogram.

        Args:
            wav: [B, L] or [B, 1, L] float32 audio in [-1, 1], with L = T * 240.
            safe_grad: use sqrt(re^2 + im^2 + 1e-12) to avoid NaN grad at zero bins.
        Returns:
            log_mel: [B, 80, T]
        """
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


def save_mel_config(path: str | Path) -> Dict:
    """Save exact mel filterbank contract + verification checksums to mel_config.json."""
    fb = build_mel_filterbank()
    fb_sha256 = hashlib.sha256(fb.tobytes()).hexdigest()

    # Deterministic 1-second 440 Hz sine check vector so Agent 2 & Agent 3 can verify byte-level match
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    sine = torch.from_numpy((0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32))
    mel_fn = MelSpectrogram48k()
    with torch.no_grad():
        sine_mel = mel_fn(sine, safe_grad=False).squeeze(0).numpy()  # [80, 200]

    cfg = {
        "contract": "VOXNSF01_MEL_V1",
        "sr": SAMPLE_RATE,
        "n_fft": N_FFT,
        "win_length": WIN_LENGTH,
        "window": "hann_periodic",
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "fmin": FMIN,
        "fmax": FMAX,
        "mel_scale": "htk",
        "htk_formula": "2595 * log10(1 + f / 700)",
        "norm": "slaney",
        "slaney_formula": "2.0 / (f_right - f_left)",
        "stft_center": False,
        "stft_pad": STFT_PAD,
        "stft_pad_mode": "reflect",
        "magnitude": "linear_abs",
        "log_compression": "natural_log",
        "log_clamp_min": LOG_CLAMP_MIN,
        "filterbank_shape": list(fb.shape),
        "filterbank_sha256_f32le": fb_sha256,
        "filterbank_row_sums_first5": [round(float(x), 8) for x in fb.sum(axis=1)[:5]],
        "filterbank_row_sums_last5": [round(float(x), 8) for x in fb.sum(axis=1)[-5:]],
        "reference_440hz_sine_shape": list(sine_mel.shape),
        "reference_440hz_sine_frame100_first10": [round(float(x), 6) for x in sine_mel[:10, 100]],
        "reference_440hz_sine_frame100_peak_bin": int(np.argmax(sine_mel[:, 100])),
        "reference_440hz_sine_frame100_peak_val": round(float(np.max(sine_mel[:, 100])), 6),
        "generator_padding_contract": {
            "upsample_rates": [5, 4, 4, 3],
            "upsample_kernel_sizes": [10, 8, 8, 6],
            "upsample_paddings": [3, 2, 2, 2],
            "upsample_output_paddings": [1, 0, 0, 1],
            "src_strides": [48, 12, 3, 1],
            "src_kernel_sizes": [96, 24, 6, 1],
            "src_paddings": [24, 6, 2, 0],
            "mrf_kernels": [3, 7],
            "mrf_dilations": [1, 3, 5],
            "conv_pre_pad": 3,
            "conv_post_pad": 3,
            "leaky_relu_slope": 0.1,
        },
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


if __name__ == "__main__":
    out = Path(__file__).parent / "models" / "mel_config.json"
    cfg = save_mel_config(out)
    print(f"Wrote {out} | peak_bin={cfg['reference_440hz_sine_frame100_peak_bin']} peak_val={cfg['reference_440hz_sine_frame100_peak_val']}")
