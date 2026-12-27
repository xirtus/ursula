#!/usr/bin/env python3
"""128-Mel Rectified Flow Matching Speech Trainer & Multi-Speaker Gate.

Clean, self-contained PyTorch script (CUDA / MPS / CPU, zero MLX/SciPy/SoundFile deps)
that trains a RoPE Conformer Rectified Flow Matching acoustic model with F5-TTS Sway
Sampling (reusing the velocity-prediction flow design of `train_flow2_conformer.py` and
`train_voxflow3_128_reflow.py`) on aligned multi-speaker manifests:

  - Conditioned on frame-aligned `frame_phoneme_ids` + `frame_stress` + real 256-d C1
    `speaker_emb` + `f0` + `vuv` + `energy`.
  - Predicts velocity `v(x_t, t)` in normalized 128-mel space (48 kHz, n_fft=2048,
    hop=240, fmin=40, fmax=20000, HTK Slaney area-norm — exact match to VOXVOC03-128).
  - Supports EMA evaluation (`--ema-decay`), cosine LR decay with warmup
    (`--warmup-steps`, `--min-lr`), full multi-speaker training (`--max-utts 0`),
    held-out evaluation (`--eval-manifest`), checkpoint resume (`--resume-ckpt`),
    `--eval-only`, OOF mel export (`--export-oof-mels`), pitch-preserving
    `--speaking-rate`, CFG (`--cfg-scale`), optional `--ckpt-fp16`, and per-utterance
    RTF latency reporting.

Example:
  python3 scripts/train_speech_flow_128_overfit.py \\
      --aligned-manifest data/aligned_train.jsonl \\
      --eval-manifest data/aligned_eval.jsonl \\
      --vocoder-bin models/ursula_voxvoc03_128_gold_48k.bin \\
      --max-utts 0 --eval-utts 20 --steps 8000 --batch-size 8 \\
      --ema-decay 0.995 --warmup-steps 200 --min-lr 1e-5 --ode-steps 8 \\
      --export-oof-mels out/flow128_oof_mels \\
      --out-dir out/flow128_prod
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import struct
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from train_ursula_uni_speech_cuda import (  # noqa: E402
    DEFAULT_N_STRESS,
    DEFAULT_SPEAKER_DIM,
    DEFAULT_VOCAB_SIZE,
    HOP_LENGTH,
    SAMPLE_RATE,
    SHA256_FOOTER_BYTES,
    MelSpectrogramTorch,
    _atomic_write_bytes_with_footer,
    _load_aligned_frame_targets,
    _read_entry_wav_f32,
    _resolve_speaker_emb,
    _verify_and_strip_sha256_footer,
    atomic_write_text,
    extract_f0_yin_fast,
    make_autocast_ctx,
    resample_to_48k_np,
    resolve_device,
    scan_manifest_guard,
    verify_sha256_sidecar,
    write_wav_pcm16,
)

# Locked unified 128-mel acoustic contract (exact match to VOXVOC03-128 & VOXFLOW3-128)
N_MELS_128 = 128
ROPE_THETA = 10000.0
DEFAULT_SWAY_COEF = -1.0
DEFAULT_MEL_NORM_CLIP = 5.0
DEFAULT_T_EMB_DIM = 32
DEFAULT_PH_DIM = 32
DEFAULT_ST_DIM = 8
DEFAULT_SPK_PROJ_DIM = 64

# Locked SPKFLOW1 self-verifying binary format (matching URSSPK01/VOXSPK01 convention)
SPKFLOW1_MAGIC = b"SPKFLOW1"
SPKFLOW1_HEADER_FMT = "<8s12I"
SPKFLOW1_HEADER_BYTES = struct.calcsize(SPKFLOW1_HEADER_FMT)  # 56 bytes
SPKFLOW1_FLAGS_NONE = 0


# ---------------------------------------------------------------------------
# F5-TTS Sway Sampling Schedule (exact match to train_voxflow3_128_reflow.py)
# ---------------------------------------------------------------------------
def sway_schedule(u: torch.Tensor | np.ndarray | float, sway_coef: float = DEFAULT_SWAY_COEF):
    """Warp uniform `u in [0, 1]` via `t = u + s * (cos(pi/2 * u) - 1 + u)`."""
    s = float(sway_coef)
    if isinstance(u, torch.Tensor):
        return torch.clamp(u + s * (torch.cos(0.5 * math.pi * u) - 1.0 + u), 0.0, 1.0)
    if isinstance(u, np.ndarray):
        return np.clip(u + s * (np.cos(0.5 * np.pi * u) - 1.0 + u), 0.0, 1.0)
    return max(0.0, min(1.0, float(u) + s * (math.cos(0.5 * math.pi * float(u)) - 1.0 + float(u))))


def build_sway_time_grid(steps: int, sway_coef: float = DEFAULT_SWAY_COEF) -> np.ndarray:
    """Return length `steps + 1` float32 time grid from 0.0 to 1.0."""
    if int(steps) <= 0:
        raise ValueError(f"steps must be > 0, got {steps}")
    u = np.linspace(0.0, 1.0, int(steps) + 1, dtype=np.float64)
    grid = sway_schedule(u, sway_coef=sway_coef)
    grid[0] = 0.0
    grid[-1] = 1.0
    return np.asarray(grid, dtype=np.float32)


def sample_sway_times(
    batch_size: int,
    device: torch.device,
    sway_coef: float = DEFAULT_SWAY_COEF,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Stratified uniform `u in [0, 1)` mapped via F5-TTS Sway Schedule."""
    u = (
        torch.arange(batch_size, device=device, dtype=torch.float32)
        + torch.rand(batch_size, device=device, generator=generator, dtype=torch.float32)
    ) / float(batch_size)
    return sway_schedule(u, sway_coef=sway_coef)


# ---------------------------------------------------------------------------
# RoPE & Sinusoidal Time Embedding (reusing train_flow2_conformer.py design)
# ---------------------------------------------------------------------------
def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    theta: float = ROPE_THETA,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact RoPE cos/sin tables `[1, T, 1, head_dim // 2]` in fp32."""
    half = head_dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float32)
    inv_freq = theta ** (-2.0 * idx / float(head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = pos[:, None] * inv_freq[None, :]
    return torch.cos(ang)[None, :, None, :], torch.sin(ang)[None, :, None, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive pairs `(x[..., 2*i], x[..., 2*i+1])` on `[B, T, H, head_dim]`."""
    orig_dtype = x.dtype
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack((y0, y1), dim=-1).flatten(-2).to(orig_dtype)


def sinusoidal_time_emb(t: torch.Tensor, dim: int = DEFAULT_T_EMB_DIM) -> torch.Tensor:
    """Sinusoidal flow-time embedding `[B, dim]`."""
    half = dim // 2
    ks = torch.arange(half, device=t.device, dtype=torch.float32)
    freqs = (2.0 ** ks) * math.pi
    ang = t.float()[:, None] * freqs[None, :]
    out = torch.empty((t.shape[0], dim), device=t.device, dtype=torch.float32)
    out[:, 0::2] = torch.sin(ang)
    out[:, 1::2] = torch.cos(ang)
    return out


# ---------------------------------------------------------------------------
# 128-Mel Rectified Flow Matching Conformer
# ---------------------------------------------------------------------------
class FlowConformerBlock(nn.Module):
    """Pre-Norm RoPE Conformer block (MHA + GLU Depthwise Conv + GELU-tanh FFN)."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        ff_dim: int = 768,
        conv_k: int = 15,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads

        # 1. RoPE MHA
        self.attn_norm = nn.LayerNorm(self.d_model, eps=1e-5)
        self.qkv_proj = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)

        # 2. GLU Depthwise Conv Module
        self.conv_norm = nn.LayerNorm(self.d_model, eps=1e-5)
        self.conv_pw1 = nn.Linear(self.d_model, 2 * self.d_model)
        self.conv_dw = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=int(conv_k),
            padding=int(conv_k) // 2,
            groups=self.d_model,
        )
        self.conv_ln = nn.LayerNorm(self.d_model, eps=1e-5)
        self.conv_pw2 = nn.Linear(self.d_model, self.d_model)

        # 3. FFN Module
        self.ffn_norm = nn.LayerNorm(self.d_model, eps=1e-5)
        self.ffn_w1 = nn.Linear(self.d_model, int(ff_dim))
        self.ffn_w2 = nn.Linear(int(ff_dim), self.d_model)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = h.shape

        # 1. RoPE MHA
        x = self.attn_norm(h)
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim), cos, sin).transpose(1, 2)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim), cos, sin).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if valid_mask is not None:
            # valid_mask: [B, T] bool -> [B, 1, 1, T] additive key mask
            attn_mask = valid_mask[:, None, None, :].to(torch.bool)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, T, D)
        h = h + self.out_proj(out)

        # 2. GLU Depthwise Conv Module (zero padded frames before conv)
        x = self.conv_norm(h)
        a, b = self.conv_pw1(x).chunk(2, dim=-1)
        u = a * torch.sigmoid(b)
        if valid_mask is not None:
            u = u * valid_mask.unsqueeze(-1).to(u.dtype)
        u = self.conv_dw(u.transpose(1, 2)).transpose(1, 2)
        u = F.silu(self.conv_ln(u))
        h = h + self.conv_pw2(u)

        # 3. FFN Module
        x = self.ffn_norm(h)
        x = F.gelu(self.ffn_w1(x), approximate="tanh")
        h = h + self.ffn_w2(x)
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        return h


class SpeechFlow128Conformer(nn.Module):
    """128-mel Rectified Flow Matching Conformer conditioned on aligned phonemes, C1 speaker, F0, and energy."""

    def __init__(
        self,
        n_mels: int = N_MELS_128,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        n_stress: int = DEFAULT_N_STRESS,
        speaker_dim: int = DEFAULT_SPEAKER_DIM,
        d_model: int = 256,
        n_heads: int = 4,
        ff_dim: int = 768,
        conv_k: int = 15,
        n_layers: int = 6,
        t_emb_dim: int = DEFAULT_T_EMB_DIM,
        ph_dim: int = DEFAULT_PH_DIM,
        st_dim: int = DEFAULT_ST_DIM,
        spk_proj_dim: int = DEFAULT_SPK_PROJ_DIM,
        mel_norm_clip: float = DEFAULT_MEL_NORM_CLIP,
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.vocab_size = int(vocab_size)
        self.n_stress = int(n_stress)
        self.speaker_dim = int(speaker_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.ff_dim = int(ff_dim)
        self.conv_k = int(conv_k)
        self.head_dim = self.d_model // self.n_heads
        self.n_layers = int(n_layers)
        self.t_emb_dim = int(t_emb_dim)
        self.ph_dim = int(ph_dim)
        self.st_dim = int(st_dim)
        self.spk_proj_dim = int(spk_proj_dim)
        clip_v = float(mel_norm_clip)
        if not math.isfinite(clip_v) or clip_v < 0.0:
            raise ValueError(f"mel_norm_clip must be finite and >= 0, got {mel_norm_clip}")
        self.mel_norm_clip = clip_v

        # Normalization stats persisted inside checkpoint
        self.register_buffer("mel_mean", torch.zeros(self.n_mels, dtype=torch.float32))
        self.register_buffer("mel_std", torch.ones(self.n_mels, dtype=torch.float32))
        self.register_buffer("energy_mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("energy_std", torch.ones(1, dtype=torch.float32))

        self.phoneme_emb = nn.Embedding(self.vocab_size, self.ph_dim)
        self.stress_emb = nn.Embedding(self.n_stress, self.st_dim)
        self.speaker_proj = nn.Linear(self.speaker_dim, self.spk_proj_dim)

        # Per-frame input: [x_t(128), t_emb(32), ph_emb(32), st_emb(8), spk_proj(64), log2_f0, vuv, energy_norm]
        in_dim = self.n_mels + self.t_emb_dim + self.ph_dim + self.st_dim + self.spk_proj_dim + 3
        self.in_dim = int(in_dim)
        self.in_proj = nn.Linear(self.in_dim, self.d_model)
        self.in_norm = nn.LayerNorm(self.d_model, eps=1e-5)
        self.blocks = nn.ModuleList(
            [FlowConformerBlock(self.d_model, self.n_heads, self.ff_dim, self.conv_k) for _ in range(self.n_layers)]
        )
        self.enc_norm = nn.LayerNorm(self.d_model, eps=1e-5)
        self.out_proj = nn.Linear(self.d_model, self.n_mels)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.phoneme_emb.weight, std=0.04)
        nn.init.normal_(self.stress_emb.weight, std=0.04)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        for blk in self.blocks:
            nn.init.trunc_normal_(blk.out_proj.weight, std=res_std)
            nn.init.trunc_normal_(blk.conv_pw2.weight, std=res_std)
            nn.init.trunc_normal_(blk.ffn_w2.weight, std=res_std)
        nn.init.normal_(self.out_proj.weight, std=0.005)
        nn.init.zeros_(self.out_proj.bias)

    def normalize_mel(self, mel_raw: torch.Tensor, clip: Optional[float] = None) -> torch.Tensor:
        z = (mel_raw - self.mel_mean[None, :, None]) / self.mel_std[None, :, None].clamp(min=1e-4)
        eff_clip = self.mel_norm_clip if clip is None else float(clip)
        if eff_clip > 0.0:
            z = z.clamp(-eff_clip, eff_clip)
        return z

    def denormalize_mel(self, mel_norm: torch.Tensor) -> torch.Tensor:
        return mel_norm * self.mel_std[None, :, None] + self.mel_mean[None, :, None]

    def build_cond(
        self,
        frame_ph: torch.Tensor,
        frame_st: torch.Tensor,
        speaker_emb: torch.Tensor,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        energy: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble time-invariant per-frame conditioning `[B, T, cond_dim]`."""
        B, T = frame_ph.shape
        sp_norm = F.normalize(speaker_emb.float(), dim=-1, eps=1e-8)
        sp_h = self.speaker_proj(sp_norm)[:, None, :].expand(B, T, -1)
        log2_f0 = torch.where(
            vuv > 0.5,
            torch.log2(f0_hz.clamp(min=40.0) / 220.0).clamp(-3.0, 3.0),
            torch.zeros_like(f0_hz),
        )
        e_norm = (energy - self.energy_mean) / self.energy_std.clamp(min=1e-4)
        return torch.cat(
            [
                self.phoneme_emb(frame_ph.long()),
                self.stress_emb(frame_st.long()),
                sp_h,
                log2_f0.unsqueeze(-1),
                vuv.unsqueeze(-1),
                e_norm.unsqueeze(-1),
            ],
            dim=-1,
        )

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond_seq: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict velocity field `v(x_t, t)` for `x_t` `[B, n_mels, T]` -> `[B, n_mels, T]`."""
        B, _, T = x_t.shape
        t_emb = sinusoidal_time_emb(t, dim=self.t_emb_dim).to(cond_seq.dtype)[:, None, :].expand(B, T, -1)
        x_in = torch.cat([x_t.transpose(1, 2), t_emb, cond_seq], dim=-1)
        cos, sin = build_rope_cache(T, self.head_dim, x_t.device)
        h = self.in_norm(self.in_proj(x_in))
        for blk in self.blocks:
            h = blk(h, cos, sin, valid_mask=valid_mask)
        h = self.enc_norm(h)
        v = self.out_proj(h).transpose(1, 2)
        if valid_mask is not None:
            v = v * valid_mask.unsqueeze(1).to(v.dtype)
        return v

    def flow_loss(
        self,
        mel_raw: torch.Tensor,
        frame_ph: torch.Tensor,
        frame_st: torch.Tensor,
        speaker_emb: torch.Tensor,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        energy: torch.Tensor,
        valid_mask: torch.Tensor,
        sway_coef: float = DEFAULT_SWAY_COEF,
        cfg_dropout: float = 0.0,
        mel_norm_clip: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Rectified Flow Matching velocity loss (`x_t = (1-t)*x_0 + t*x_1`, `v_tgt = x_1 - x_0`)."""
        B = mel_raw.shape[0]
        x1 = self.normalize_mel(mel_raw.float(), clip=mel_norm_clip)
        x0 = torch.randn_like(x1)
        t = sample_sway_times(B, device=x1.device, sway_coef=sway_coef)
        t3 = t.view(B, 1, 1)
        x_t = (1.0 - t3) * x0 + t3 * x1
        v_tgt = x1 - x0

        cond = self.build_cond(frame_ph, frame_st, speaker_emb, f0_hz, vuv, energy)
        if cfg_dropout > 0.0:
            keep = (torch.rand((B, 1, 1), device=x1.device) >= float(cfg_dropout)).to(cond.dtype)
            cond = cond * keep
        v_pred = self.predict_velocity(x_t, t, cond, valid_mask=valid_mask).float()
        x1_hat = x_t + (1.0 - t3) * v_pred

        m = valid_mask.unsqueeze(1).float()  # [B, 1, T]
        denom = (m.sum() * float(self.n_mels)).clamp(min=1.0)
        v_mse = ((v_pred - v_tgt).square() * m).sum() / denom
        v_l1 = ((v_pred - v_tgt).abs() * m).sum() / denom
        x1_l1 = ((x1_hat - x1).abs() * m).sum() / denom
        total = v_mse + 0.25 * v_l1 + 0.25 * x1_l1
        return total, {
            "total": float(total.detach().item()),
            "v_mse": float(v_mse.detach().item()),
            "v_l1": float(v_l1.detach().item()),
            "x1_l1": float(x1_l1.detach().item()),
        }

    def _predict_velocity_cfg(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond_seq: torch.Tensor,
        cfg_scale: float = 1.0,
    ) -> torch.Tensor:
        """Predict velocity with optional Classifier-Free Guidance (`cfg_scale != 1.0`)."""
        v_c = self.predict_velocity(x_t, t, cond_seq).float()
        if abs(float(cfg_scale) - 1.0) <= 1e-6:
            return v_c
        v_u = self.predict_velocity(x_t, t, torch.zeros_like(cond_seq)).float()
        return v_u + float(cfg_scale) * (v_c - v_u)

    @torch.no_grad()
    def sample_sway(
        self,
        frame_ph: torch.Tensor,
        frame_st: torch.Tensor,
        speaker_emb: torch.Tensor,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        energy: torch.Tensor,
        steps: int = 8,
        solver: str = "euler",
        sway_coef: float = DEFAULT_SWAY_COEF,
        seed: int = 1234,
        cfg_scale: float = 1.0,
        mel_norm_clip: Optional[float] = None,
    ) -> torch.Tensor:
        """Synthesize unnormalized 128-mel `[B, 128, T]` via Sway-sampled Euler or RK2 ODE."""
        B, T = frame_ph.shape
        device = frame_ph.device
        eff_clip = self.mel_norm_clip if mel_norm_clip is None else float(mel_norm_clip)
        cond = self.build_cond(frame_ph, frame_st, speaker_emb, f0_hz, vuv, energy)
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
        x = torch.randn((B, self.n_mels, T), generator=g, device=device, dtype=torch.float32)
        t_grid = build_sway_time_grid(steps=steps, sway_coef=sway_coef)
        for k in range(int(steps)):
            t0 = float(t_grid[k])
            t1 = float(t_grid[k + 1])
            dt = t1 - t0
            t0_t = torch.full((B,), t0, device=device, dtype=torch.float32)
            v1 = self._predict_velocity_cfg(x, t0_t, cond, cfg_scale=cfg_scale)
            if solver == "rk2":
                tm_t = torch.full((B,), 0.5 * (t0 + t1), device=device, dtype=torch.float32)
                x_mid = x + (0.5 * dt) * v1
                if eff_clip > 0.0:
                    x_mid = x_mid.clamp(-eff_clip, eff_clip)
                v2 = self._predict_velocity_cfg(x_mid, tm_t, cond, cfg_scale=cfg_scale)
                x = x + dt * v2
            else:
                x = x + dt * v1
            if eff_clip > 0.0:
                x = x.clamp(-eff_clip, eff_clip)
        return self.denormalize_mel(x)


# ---------------------------------------------------------------------------
# EMA, LR Schedule, Rate Warping & Checkpoint Utilities
# ---------------------------------------------------------------------------
class ModelEMA:
    """Exponential Moving Average shadow model for oscillation-free evaluation/export."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(max(0.0, min(1.0, decay)))
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for ep, mp in zip(self.module.parameters(), model.parameters()):
            if d <= 0.0:
                ep.copy_(mp)
            else:
                ep.mul_(d).add_(mp.detach(), alpha=1.0 - d)
        for eb, mb in zip(self.module.buffers(), model.buffers()):
            eb.copy_(mb)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.module.state_dict()

    @torch.no_grad()
    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        cast_sd = {
            k: (v.float() if (isinstance(v, torch.Tensor) and v.is_floating_point()) else v)
            for k, v in state_dict.items()
        }
        self.module.load_state_dict(cast_sd)
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(False)


def compute_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    min_lr: float = 1e-5,
    warmup_steps: int = 200,
) -> float:
    """Linear warmup to `base_lr`, then cosine decay to exact `min_lr` at `total_steps`."""
    total_steps = max(1, int(total_steps))
    base_lr = float(base_lr)
    eff_min = min(float(min_lr), base_lr)
    if total_steps <= 1:
        return base_lr
    eff_warmup = min(max(0, int(warmup_steps)), total_steps - 1)
    s = max(0, int(step))
    if eff_warmup > 0 and s < eff_warmup:
        return eff_min + (base_lr - eff_min) * (float(s) / float(eff_warmup))
    if s >= total_steps:
        return eff_min
    progress = float(s - eff_warmup) / float(max(1, total_steps - eff_warmup))
    return eff_min + (base_lr - eff_min) * 0.5 * (1.0 + math.cos(math.pi * progress))


def warp_conditioning_rate(
    frame_ph: np.ndarray,
    frame_st: np.ndarray,
    f0_hz: np.ndarray,
    vuv: np.ndarray,
    energy: np.ndarray,
    speaking_rate: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Time-warp aligned conditioning by `1 / speaking_rate` with zero pitch shift.

    Discrete phoneme/stress IDs use nearest-neighbor indexing; energy uses linear
    interpolation; F0 is interpolated strictly in Hz across voiced frames only (so
    consonant-vowel boundaries never dip toward 0 Hz and pitch range is preserved).
    """
    rate = float(speaking_rate)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"speaking_rate must be finite and > 0, got {speaking_rate}")
    T = int(len(frame_ph))
    if T == 0 or abs(rate - 1.0) <= 1e-6:
        return (
            np.ascontiguousarray(frame_ph, dtype=np.int64),
            np.ascontiguousarray(frame_st, dtype=np.int64),
            np.ascontiguousarray(f0_hz, dtype=np.float32),
            np.ascontiguousarray(vuv, dtype=np.float32),
            np.ascontiguousarray(energy, dtype=np.float32),
        )
    new_T = max(1, int(round(float(T) / rate)))
    if T == 1:
        idx_nn = np.zeros(new_T, dtype=np.int64)
        idx_f = np.zeros(new_T, dtype=np.float64)
    else:
        idx_f = np.linspace(0.0, float(T - 1), new_T, dtype=np.float64)
        idx_nn = np.clip(np.rint(idx_f).astype(np.int64), 0, T - 1)
    x_src = np.arange(T, dtype=np.float64)

    ph_w = np.ascontiguousarray(frame_ph[idx_nn], dtype=np.int64)
    st_w = np.ascontiguousarray(frame_st[idx_nn], dtype=np.int64)
    en_w = np.ascontiguousarray(np.interp(idx_f, x_src, energy.astype(np.float64)), dtype=np.float32)
    vv_w = np.ascontiguousarray(
        (np.interp(idx_f, x_src, vuv.astype(np.float64)) >= 0.5).astype(np.float32)
    )

    voiced_idx = np.flatnonzero(vuv > 0.5)
    if voiced_idx.size > 0:
        f0_interp = np.interp(
            idx_f,
            voiced_idx.astype(np.float64),
            f0_hz[voiced_idx].astype(np.float64),
        ).astype(np.float32)
        f0_w = np.ascontiguousarray(np.where(vv_w > 0.5, f0_interp, 0.0), dtype=np.float32)
    else:
        f0_w = np.zeros(new_T, dtype=np.float32)
    return ph_w, st_w, f0_w, vv_w, en_w


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def resolve_amp_mode(
    device: torch.device,
    amp: str = "auto",
    bf16: bool = False,
) -> str:
    """Resolve effective mixed-precision mode: `'none' | 'fp16' | 'bf16'`.

    - CUDA `auto`: `bf16` on Ampere+ (A100/L4/H100), `fp16` + GradScaler on T4/V100.
    - Legacy `--bf16` promotes `amp='auto'` to `bf16`.
    - CPU/MPS `auto` and `fp16` stay `'none'` to avoid slow/broken autocast kernels.
    """
    req = str(amp or "auto").strip().lower()
    if req not in ("auto", "none", "fp16", "bf16"):
        raise ValueError(f"Unsupported --amp mode {amp!r}; expected auto|none|fp16|bf16")
    if bf16 and req == "auto":
        req = "bf16"
    if req == "none":
        return "none"
    if device.type == "cuda":
        bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        if req == "auto":
            return "bf16" if bf16_ok else "fp16"
        if req == "bf16":
            return "bf16" if bf16_ok else "none"
        return "fp16"
    if device.type == "cpu":
        return "bf16" if req == "bf16" else "none"
    if device.type == "mps":
        if req == "bf16":
            try:
                with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
                    pass
                return "bf16"
            except (TypeError, RuntimeError):
                return "none"
        return "none"
    return "none"


def make_amp_autocast_ctx(device: torch.device, amp_mode: str):
    """Return an autocast context manager matching `resolve_amp_mode`."""
    if amp_mode == "bf16":
        return make_autocast_ctx(device, True)
    if amp_mode == "fp16" and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def make_grad_scaler(device: torch.device, amp_mode: str):
    """Return a CUDA FP16 GradScaler when `amp_mode == 'fp16'` on CUDA, else None."""
    if device.type != "cuda" or amp_mode != "fp16":
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def _state_dict_for_save(
    state_dict: Dict[str, torch.Tensor],
    fp16: bool = False,
) -> Dict[str, torch.Tensor]:
    """Copy state dict to CPU; optionally cast weights to fp16 while keeping norm buffers fp32."""
    keep_fp32 = {"mel_mean", "mel_std", "energy_mean", "energy_std"}
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v
            continue
        t = v.detach().cpu()
        if fp16 and t.is_floating_point() and k not in keep_fp32:
            t = t.to(torch.float16)
        out[k] = t
    return out


def _upcast_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        k: (v.float() if (isinstance(v, torch.Tensor) and v.is_floating_point()) else v)
        for k, v in state_dict.items()
    }


def save_checkpoint(
    ckpt_path: Path,
    model: SpeechFlow128Conformer,
    ema: ModelEMA,
    step: int,
    ema_decay: float,
    ckpt_fp16: bool = False,
    opt: Optional[torch.optim.Optimizer] = None,
) -> Path:
    """Save raw model, EMA shadow model, arch metadata, and optional AdamW state."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    first_blk = model.blocks[0]
    payload: Dict[str, Any] = {
        "schema": "speech_flow_128_v2",
        "n_mels": int(model.n_mels),
        "vocab_size": int(model.vocab_size),
        "n_stress": int(model.n_stress),
        "speaker_dim": int(model.speaker_dim),
        "d_model": int(model.d_model),
        "n_heads": int(model.n_heads),
        "ff_dim": int(first_blk.ffn_w1.out_features),
        "conv_k": int(first_blk.conv_dw.kernel_size[0]),
        "n_layers": int(model.n_layers),
        "mel_norm_clip": float(model.mel_norm_clip),
        "step": int(step),
        "ema_decay": float(ema_decay),
        "ckpt_fp16": bool(ckpt_fp16),
        "model": _state_dict_for_save(model.state_dict(), fp16=ckpt_fp16),
        "ema_model": _state_dict_for_save(ema.state_dict(), fp16=ckpt_fp16),
    }
    if opt is not None and not ckpt_fp16:
        payload["opt"] = opt.state_dict()
    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(ckpt_path)
    return ckpt_path


def load_checkpoint(
    ckpt_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Load checkpoint onto CPU safely across PyTorch versions."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    try:
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(ckpt_path, map_location="cpu")


# ---------------------------------------------------------------------------
# Aligned 128-Mel Dataset Loading & Matched Window Collation
# ---------------------------------------------------------------------------
def _sanitize_name(raw: str) -> str:
    return "".join(c if (c.isalnum() or c in "_-") else "_" for c in str(raw)) or "utt"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_manifest_entries(
    manifest_path: Path,
    include_val_and_heldout: bool = False,
) -> List[Dict[str, Any]]:
    """Load JSON/JSONL manifest entries.

    Training manifests use `scan_manifest_guard` (excluding held-out/test entries).
    Explicit `--eval-manifest` sets `include_val_and_heldout=True` so val/test_heldout
    lines are evaluated properly.
    """
    if not include_val_and_heldout:
        scan = scan_manifest_guard(manifest_path)
        return list(scan["train"])
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest not found: {p}")
    raw_entries: List[Dict[str, Any]] = []
    if p.suffix.lower() == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                ent = json.loads(s)
                if isinstance(ent, dict):
                    raw_entries.append(ent)
    else:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, list):
            raw_entries = [e for e in doc if isinstance(e, dict)]
        elif isinstance(doc, dict):
            for key in ("eval", "val", "test_heldout", "test", "heldout", "train", "entries"):
                vals = doc.get(key)
                if isinstance(vals, list):
                    raw_entries.extend([e for e in vals if isinstance(e, dict)])
    out: List[Dict[str, Any]] = []
    for ent in raw_entries:
        ec = dict(ent)
        ec.setdefault("_manifest_dir", str(p.parent))
        out.append(ec)
    return out


def load_aligned_utterances(
    manifest_path: Path,
    max_utts: int = 0,
    n_mels: int = N_MELS_128,
    require_speaker_emb: bool = True,
    include_val_and_heldout: bool = False,
) -> List[Dict[str, Any]]:
    """Load up to `max_utts` (`0` = ALL) aligned 48 kHz 128-mel utterances."""
    entries = _load_manifest_entries(
        manifest_path, include_val_and_heldout=include_val_and_heldout
    )
    if not entries:
        raise RuntimeError(f"No usable entries found in manifest: {manifest_path}")
    if max_utts > 0:
        entries = entries[: int(max_utts)]

    mel_fn = MelSpectrogramTorch(n_mels=n_mels, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    frame_dt = float(HOP_LENGTH) / float(SAMPLE_RATE)
    utts: List[Dict[str, Any]] = []

    for idx, ent in enumerate(entries):
        uid = str(ent.get("uid") or f"utt_{idx:03d}")
        wp_raw = str(ent.get("path") or ent.get("wav_path") or ent.get("wav_relpath") or "")
        stem = Path(wp_raw).stem if wp_raw else _sanitize_name(uid)
        sha256 = str(ent.get("sha256") or "").strip().lower()
        speaker_id = str(ent.get("speaker_id") or ent.get("speaker") or "")
        aligned = _load_aligned_frame_targets(ent, frame_dt=frame_dt, require_aligned=True)
        assert aligned is not None
        frame_ph, frame_st, _frame_dur = aligned
        speaker_emb = _resolve_speaker_emb(
            ent, dim=DEFAULT_SPEAKER_DIM, require_speaker_emb=require_speaker_emb
        )
        loaded = _read_entry_wav_f32(ent)
        if loaded is None:
            raise FileNotFoundError(f"Could not read WAV for entry {uid}")
        wav, sr = loaded
        if sr != SAMPLE_RATE:
            wav = resample_to_48k_np(wav, sr, SAMPLE_RATE)
        mel = mel_fn.extract_np(wav)
        f0 = extract_f0_yin_fast(wav)
        T = min(mel.shape[1], len(f0), len(frame_ph))
        if T <= 0:
            raise ValueError(f"Zero overlapping frames for entry {uid}")
        mel = np.ascontiguousarray(mel[:, :T], dtype=np.float32)
        f0 = np.ascontiguousarray(f0[:T], dtype=np.float32)
        vuv = (f0 > 40.0).astype(np.float32)
        energy = mel.mean(axis=0).astype(np.float32)
        utts.append(
            {
                "uid": uid,
                "stem": stem,
                "wav_path": wp_raw,
                "sha256": sha256,
                "speaker_id": speaker_id,
                "split": str(ent.get("split", "train")).lower(),
                "mel": mel,
                "f0_hz": f0,
                "vuv": vuv,
                "energy": energy,
                "frame_ph": np.ascontiguousarray(frame_ph[:T], dtype=np.int64),
                "frame_st": np.ascontiguousarray(frame_st[:T], dtype=np.int64),
                "speaker_emb": np.ascontiguousarray(speaker_emb, dtype=np.float32),
                "n_frames": int(T),
            }
        )
    return utts


def select_eval_subset(utts: Sequence[Dict[str, Any]], max_eval: int = 20) -> List[Dict[str, Any]]:
    """Select up to `max_eval` (`0` = all) utterances spread across speakers/indices."""
    n = len(utts)
    if max_eval <= 0 or n <= max_eval:
        return list(utts)
    # Round-robin across speakers when speaker_id metadata is present
    by_spk: Dict[str, List[int]] = {}
    for i, u in enumerate(utts):
        key = str(u.get("speaker_id") or "")
        by_spk.setdefault(key, []).append(i)
    if len(by_spk) > 1:
        picked: List[int] = []
        keys = sorted(by_spk.keys())
        pos = 0
        while len(picked) < max_eval:
            added = False
            for k in keys:
                lst = by_spk[k]
                if pos < len(lst):
                    picked.append(lst[pos])
                    added = True
                    if len(picked) >= max_eval:
                        break
            if not added:
                break
            pos += 1
        picked.sort()
        return [utts[i] for i in picked]
    idxs = np.linspace(0, n - 1, max_eval, dtype=np.int64)
    return [utts[int(i)] for i in idxs]


def compute_norm_stats(utts: Sequence[Dict[str, Any]], n_mels: int = N_MELS_128) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute per-bin 128-mel mean/std and scalar energy mean/std via streaming float64 sums."""
    mel_sum = np.zeros(n_mels, dtype=np.float64)
    mel_sq = np.zeros(n_mels, dtype=np.float64)
    eng_sum = 0.0
    eng_sq = 0.0
    total_frames = 0
    for u in utts:
        m = u["mel"].astype(np.float64, copy=False)
        e = u["energy"].astype(np.float64, copy=False)
        mel_sum += m.sum(axis=1)
        mel_sq += np.square(m).sum(axis=1)
        eng_sum += float(e.sum())
        eng_sq += float(np.square(e).sum())
        total_frames += int(m.shape[1])
    denom = max(1, total_frames)
    mel_mean = (mel_sum / denom).astype(np.float32)
    mel_var = np.maximum(mel_sq / denom - np.square(mel_mean.astype(np.float64)), 0.0)
    mel_std = np.maximum(np.sqrt(mel_var), 0.1).astype(np.float32)
    eng_mean = float(eng_sum / denom)
    eng_var = max(eng_sq / denom - eng_mean * eng_mean, 0.0)
    eng_std = max(math.sqrt(eng_var), 0.1)
    assert mel_mean.shape == (n_mels,)
    return mel_mean, mel_std, eng_mean, eng_std


def build_speaker_buckets(utts: Sequence[Dict[str, Any]]) -> List[List[int]]:
    """Group utterance indices by `speaker_id` in deterministic sorted order."""
    buckets: Dict[str, List[int]] = {}
    for i, u in enumerate(utts):
        key = str(u.get("speaker_id") or "")
        buckets.setdefault(key, []).append(i)
    return [buckets[k] for k in sorted(buckets.keys())]


def sample_matched_batch(
    utts: Sequence[Dict[str, Any]],
    batch_size: int,
    max_crop_frames: int,
    rng: np.random.Generator,
    n_mels: int = N_MELS_128,
    speaker_balanced: bool = False,
    speaker_buckets: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, torch.Tensor]:
    """Sample a batch with matched random-window cropping across ALL aligned streams.

    When `speaker_balanced=True`, draws a speaker uniformly (`1 / num_speakers`)
    before picking a clip uniformly from that speaker so prolific corpora do not
    drown out rare speakers.
    """
    if speaker_balanced:
        buckets = speaker_buckets if speaker_buckets is not None else build_speaker_buckets(utts)
        if not buckets:
            raise ValueError("Cannot sample from empty speaker buckets")
        chosen: List[Dict[str, Any]] = []
        n_spk = len(buckets)
        for _ in range(batch_size):
            b = buckets[int(rng.integers(0, n_spk))]
            chosen.append(utts[int(b[int(rng.integers(0, len(b)))])])
    else:
        chosen = [utts[int(rng.integers(0, len(utts)))] for _ in range(batch_size)]
    slices: List[Tuple[Dict[str, Any], int, int]] = []
    max_len = 1
    for u in chosen:
        T = int(u["n_frames"])
        if max_crop_frames > 0 and T > max_crop_frames:
            s = int(rng.integers(0, T - max_crop_frames + 1))
            L = int(max_crop_frames)
        else:
            s = 0
            L = T
        slices.append((u, s, L))
        max_len = max(max_len, L)

    b_mel = np.zeros((batch_size, n_mels, max_len), dtype=np.float32)
    b_ph = np.zeros((batch_size, max_len), dtype=np.int64)
    b_st = np.zeros((batch_size, max_len), dtype=np.int64)
    b_sp = np.zeros((batch_size, DEFAULT_SPEAKER_DIM), dtype=np.float32)
    b_f0 = np.zeros((batch_size, max_len), dtype=np.float32)
    b_vv = np.zeros((batch_size, max_len), dtype=np.float32)
    b_en = np.zeros((batch_size, max_len), dtype=np.float32)
    b_mk = np.zeros((batch_size, max_len), dtype=np.bool_)

    for i, (u, s, L) in enumerate(slices):
        e = s + L
        b_mel[i, :, :L] = u["mel"][:, s:e]
        b_ph[i, :L] = u["frame_ph"][s:e]
        b_st[i, :L] = u["frame_st"][s:e]
        b_sp[i] = u["speaker_emb"]
        b_f0[i, :L] = u["f0_hz"][s:e]
        b_vv[i, :L] = u["vuv"][s:e]
        b_en[i, :L] = u["energy"][s:e]
        b_mk[i, :L] = True

    return {
        "mel": torch.from_numpy(b_mel),
        "frame_ph": torch.from_numpy(b_ph),
        "frame_st": torch.from_numpy(b_st),
        "speaker_emb": torch.from_numpy(b_sp),
        "f0_hz": torch.from_numpy(b_f0),
        "vuv": torch.from_numpy(b_vv),
        "energy": torch.from_numpy(b_en),
        "valid_mask": torch.from_numpy(b_mk),
    }


# ---------------------------------------------------------------------------
# Evaluation, Optional Vocoder Synthesis & PASS/FAIL Gate Table
# ---------------------------------------------------------------------------
def _safe_frame_cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Mean frame-wise cosine similarity across `[C, T]` arrays."""
    num = np.sum(a * b, axis=0)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    valid = den > 1e-8
    if not np.any(valid):
        return 0.0
    return float(np.mean(num[valid] / den[valid]))


def _load_optional_vocoder(vocoder_bin: str, device: torch.device, n_mels: int = N_MELS_128):
    if not vocoder_bin:
        return None
    vp = Path(vocoder_bin)
    if not vp.is_file():
        raise FileNotFoundError(f"Vocoder binary not found: {vp}")
    from train_voxvoc03_128_gan import load_voxvoc02_bin  # noqa: E402

    voc = load_voxvoc02_bin(vp).to(device).eval()
    if int(voc.n_mels) != int(n_mels):
        raise ValueError(
            f"Vocoder binary {vp} has n_mels={voc.n_mels}, expected {n_mels}!"
        )
    return voc


def evaluate_and_render(
    model: SpeechFlow128Conformer,
    utts: Sequence[Dict[str, Any]],
    out_dir: Path,
    device: torch.device,
    ode_steps: int = 8,
    solver: str = "euler",
    sway_coef: float = DEFAULT_SWAY_COEF,
    vocoder_bin: str = "",
    pass_mel_l1: float = 0.45,
    pass_mel_cos: float = 0.90,
    seed: int = 1234,
    speaking_rate: float = 1.0,
    cfg_scale: float = 1.0,
    label: str = "Seen Train",
) -> Dict[str, Any]:
    """Run Sway ODE synthesis on utterances, save `.npy`/`.wav`, report RTF & PASS/FAIL table."""
    model.eval()
    voc = _load_optional_vocoder(vocoder_bin, device=device, n_mels=model.n_mels)
    mels_dir = out_dir / "mels"
    wavs_dir = out_dir / "wavs"
    mels_dir.mkdir(parents=True, exist_ok=True)
    if voc is not None:
        wavs_dir.mkdir(parents=True, exist_ok=True)

    mean_np = model.mel_mean.detach().cpu().numpy()[:, None]
    std_np = np.maximum(model.mel_std.detach().cpu().numpy()[:, None], 1e-4)

    rows: List[Dict[str, Any]] = []
    for i, u in enumerate(utts):
        uid = _sanitize_name(u["uid"])
        ph_np, st_np, f0_np, vv_np, en_np = warp_conditioning_rate(
            u["frame_ph"],
            u["frame_st"],
            u["f0_hz"],
            u["vuv"],
            u["energy"],
            speaking_rate=speaking_rate,
        )
        ph_t = torch.from_numpy(ph_np)[None].to(device)
        st_t = torch.from_numpy(st_np)[None].to(device)
        sp_t = torch.from_numpy(u["speaker_emb"])[None].to(device)
        f0_t = torch.from_numpy(f0_np)[None].to(device)
        vv_t = torch.from_numpy(vv_np)[None].to(device)
        en_t = torch.from_numpy(en_np)[None].to(device)

        _sync_device(device)
        t_start = time.perf_counter()
        pred_t = model.sample_sway(
            ph_t, st_t, sp_t, f0_t, vv_t, en_t,
            steps=ode_steps, solver=solver, sway_coef=sway_coef,
            seed=seed + i, cfg_scale=cfg_scale,
        )
        _sync_device(device)
        synth_ms = (time.perf_counter() - t_start) * 1000.0

        pred_mel = pred_t[0].detach().cpu().numpy().astype(np.float32)
        gt_mel = u["mel"]
        audio_ms = float(pred_mel.shape[1]) * float(HOP_LENGTH) * 1000.0 / float(SAMPLE_RATE)
        rtf = synth_ms / max(audio_ms, 1e-6)

        if pred_mel.shape[1] != gt_mel.shape[1]:
            pred_for_cmp = F.interpolate(
                pred_t.float(), size=int(gt_mel.shape[1]), mode="linear", align_corners=False
            )[0].detach().cpu().numpy().astype(np.float32)
        else:
            pred_for_cmp = pred_mel

        mel_l1 = float(np.mean(np.abs(pred_for_cmp - gt_mel)))
        mel_cos_raw = _safe_frame_cosine(pred_for_cmp, gt_mel)
        mel_cos_norm = _safe_frame_cosine(
            (pred_for_cmp - mean_np) / std_np, (gt_mel - mean_np) / std_np
        )

        pred_mel_p = mels_dir / f"pred_mel_{i:02d}_{uid}.npy"
        gt_mel_p = mels_dir / f"gt_mel_{i:02d}_{uid}.npy"
        np.save(pred_mel_p, pred_mel)
        np.save(gt_mel_p, gt_mel)

        pred_wav_path = ""
        gt_wav_path = ""
        voc_ms = 0.0
        if voc is not None:
            with torch.no_grad():
                gt_mel_t = torch.from_numpy(gt_mel)[None].to(device)
                gt_f0_t = torch.from_numpy(u["f0_hz"])[None].to(device)
                _sync_device(device)
                tv0 = time.perf_counter()
                wav_pred = voc(pred_t.float(), f0_t.float(), seed=seed + i)[0].cpu().numpy()
                _sync_device(device)
                voc_ms = (time.perf_counter() - tv0) * 1000.0
                wav_gt = voc(gt_mel_t.float(), gt_f0_t.float(), seed=seed + i)[0].cpu().numpy()
            pw = wavs_dir / f"pred_{i:02d}_{uid}.wav"
            gw = wavs_dir / f"gt_copy_{i:02d}_{uid}.wav"
            write_wav_pcm16(pw, wav_pred, sr=SAMPLE_RATE)
            write_wav_pcm16(gw, wav_gt, sr=SAMPLE_RATE)
            pred_wav_path = str(pw)
            gt_wav_path = str(gw)

        passed = (mel_l1 <= pass_mel_l1) and (mel_cos_norm >= pass_mel_cos)
        rows.append(
            {
                "idx": i,
                "uid": u["uid"],
                "speaker_id": str(u.get("speaker_id") or ""),
                "n_frames": int(u["n_frames"]),
                "pred_frames": int(pred_mel.shape[1]),
                "dur_s": round(float(u["n_frames"]) * float(HOP_LENGTH) / float(SAMPLE_RATE), 3),
                "pred_dur_s": round(audio_ms / 1000.0, 3),
                "voiced_frames": int(np.sum(u["vuv"] > 0.5)),
                "synth_ms": round(synth_ms, 2),
                "voc_ms": round(voc_ms, 2),
                "audio_ms": round(audio_ms, 2),
                "rtf": round(rtf, 4),
                "mel_l1": round(mel_l1, 5),
                "mel_cos_raw": round(mel_cos_raw, 5),
                "mel_cos_norm": round(mel_cos_norm, 5),
                "pass": bool(passed),
                "pred_mel_npy": str(pred_mel_p),
                "gt_mel_npy": str(gt_mel_p),
                "pred_wav": pred_wav_path,
                "gt_copy_wav": gt_wav_path,
            }
        )

    mean_l1 = float(np.mean([r["mel_l1"] for r in rows])) if rows else float("inf")
    mean_cos_raw = float(np.mean([r["mel_cos_raw"] for r in rows])) if rows else 0.0
    mean_cos_norm = float(np.mean([r["mel_cos_norm"] for r in rows])) if rows else 0.0
    mean_rtf = float(np.mean([r["rtf"] for r in rows])) if rows else 0.0
    n_pass = sum(1 for r in rows if r["pass"])
    gate_pass = (mean_l1 <= pass_mel_l1) and (mean_cos_norm >= pass_mel_cos)

    print(f"\n=== 128-Mel Speech Flow Gate [{label}] (rate={speaking_rate:.2f} steps={ode_steps} {solver} cfg={cfg_scale:.2f}) ===", flush=True)
    print(f"{'Idx':>3}  {'UID':<22} {'Dur(s)':>6} {'RTF':>7} {'MelL1':>8} {'CosNorm':>8} {'CosRaw':>8} {'Status':>6}", flush=True)
    print("-" * 78, flush=True)
    for r in rows:
        st = "PASS" if r["pass"] else "FAIL"
        print(
            f"{r['idx']:>3}  {str(r['uid'])[:22]:<22} {r['pred_dur_s']:>6.2f} {r['rtf']:>7.3f} "
            f"{r['mel_l1']:>8.4f} {r['mel_cos_norm']:>8.4f} {r['mel_cos_raw']:>8.4f} {st:>6}",
            flush=True,
        )
    print("-" * 78, flush=True)
    print(
        f"OVERALL [{label}]: {n_pass}/{len(rows)} pass | mean_rtf={mean_rtf:.4f} | "
        f"mean_mel_l1={mean_l1:.4f} (<= {pass_mel_l1:.2f}) | "
        f"mean_cos_norm={mean_cos_norm:.4f} (>= {pass_mel_cos:.2f}) | "
        f"mean_cos_raw={mean_cos_raw:.4f} | GATE={'PASS' if gate_pass else 'FAIL'}",
        flush=True,
    )
    if voc is not None:
        print(f"WAVs written to: {wavs_dir} (pred_*.wav vs gt_copy_*.wav)", flush=True)
    else:
        print(f"Mel arrays written to: {mels_dir} (no --vocoder-bin supplied)", flush=True)

    return {
        "label": label,
        "n_utts": len(rows),
        "n_pass": n_pass,
        "gate_pass": bool(gate_pass),
        "mean_rtf": round(mean_rtf, 5),
        "mean_mel_l1": round(mean_l1, 5),
        "mean_cos_norm": round(mean_cos_norm, 5),
        "mean_cos_raw": round(mean_cos_raw, 5),
        "pass_mel_l1": float(pass_mel_l1),
        "pass_mel_cos": float(pass_mel_cos),
        "ode_steps": int(ode_steps),
        "solver": str(solver),
        "sway_coef": float(sway_coef),
        "speaking_rate": float(speaking_rate),
        "cfg_scale": float(cfg_scale),
        "vocoder_bin": str(vocoder_bin),
        "utterances": rows,
    }


@torch.no_grad()
def export_oof_mels(
    model: SpeechFlow128Conformer,
    utts: Sequence[Dict[str, Any]],
    oof_dir: Path,
    device: torch.device,
    ode_steps: int = 8,
    solver: str = "euler",
    sway_coef: float = DEFAULT_SWAY_COEF,
    cfg_scale: float = 1.0,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Export frame-aligned `[128, T]` float32 OOF mel `.npy` files + `manifest.json`.

    Matches `train_voxvoc03_128_gan.py`'s `--oof-mel-dir` loader (`manifest.json` index
    with `mel_path`, `sha256`, `wav_path`, plus `<stem>.npy` direct naming).
    """
    model.eval()
    oof_dir.mkdir(parents=True, exist_ok=True)
    used_stems: set[str] = set()
    entries: List[Dict[str, Any]] = []
    rtfs: List[float] = []

    for i, u in enumerate(utts):
        raw_stem = _sanitize_name(u.get("stem") or u["uid"])
        stem = raw_stem
        if stem in used_stems:
            stem = f"{raw_stem}_{_sanitize_name(u['uid'])}"
        if stem in used_stems:
            stem = f"{raw_stem}_{i:05d}"
        used_stems.add(stem)

        ph_t = torch.from_numpy(u["frame_ph"])[None].to(device)
        st_t = torch.from_numpy(u["frame_st"])[None].to(device)
        sp_t = torch.from_numpy(u["speaker_emb"])[None].to(device)
        f0_t = torch.from_numpy(u["f0_hz"])[None].to(device)
        vv_t = torch.from_numpy(u["vuv"])[None].to(device)
        en_t = torch.from_numpy(u["energy"])[None].to(device)

        _sync_device(device)
        t0 = time.perf_counter()
        pred_t = model.sample_sway(
            ph_t, st_t, sp_t, f0_t, vv_t, en_t,
            steps=ode_steps, solver=solver, sway_coef=sway_coef,
            seed=seed + i, cfg_scale=cfg_scale,
        )
        _sync_device(device)
        synth_ms = (time.perf_counter() - t0) * 1000.0

        pred_mel = pred_t[0].detach().cpu().numpy().astype(np.float32)
        if pred_mel.ndim != 2 or pred_mel.shape[0] != int(model.n_mels):
            raise ValueError(f"Unexpected OOF mel shape for {u['uid']}: {pred_mel.shape}")
        if not np.isfinite(pred_mel).all():
            raise FloatingPointError(f"Non-finite OOF mel predicted for {u['uid']}")

        audio_ms = float(pred_mel.shape[1]) * float(HOP_LENGTH) * 1000.0 / float(SAMPLE_RATE)
        rtfs.append(synth_ms / max(audio_ms, 1e-6))

        out_npy = oof_dir / f"{stem}.npy"
        np.save(out_npy, pred_mel)

        wp = str(u.get("wav_path") or "")
        sha = str(u.get("sha256") or "")
        if not sha and wp and Path(wp).is_file():
            sha = _file_sha256(Path(wp))

        entries.append(
            {
                "uid": u["uid"],
                "stem": stem,
                "wav_path": wp,
                "sha256": sha,
                "mel_path": str(out_npy),
                "n_mels": int(pred_mel.shape[0]),
                "n_frames": int(pred_mel.shape[1]),
                "split": str(u.get("split", "train")),
            }
        )

    man_path = oof_dir / "manifest.json"
    summary = {
        "schema": "speech_flow_128_oof_v1",
        "n_mels": int(model.n_mels),
        "sr": int(SAMPLE_RATE),
        "hop_length": int(HOP_LENGTH),
        "ode_steps": int(ode_steps),
        "solver": str(solver),
        "cfg_scale": float(cfg_scale),
        "n_exported": len(entries),
        "mean_rtf": round(float(np.mean(rtfs)) if rtfs else 0.0, 5),
        "manifest_path": str(man_path),
    }
    atomic_write_text(man_path, json.dumps({**summary, "entries": entries}, indent=2) + "\n")
    print(
        f"[oof] Exported {len(entries)} [128, T] OOF mels to {oof_dir} "
        f"(mean_rtf={summary['mean_rtf']:.4f}, manifest={man_path})",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# SPKFLOW1 Self-Verifying FP16/FP32 Binary Exporter, Loader & Parity Fixture
# ---------------------------------------------------------------------------
"""SPKFLOW1 Binary Format Specification (Little-Endian, self-verifying):

Header (56 bytes, struct `<8s12I`):
  Offset  Size  Field         Type
  0       8     magic         b"SPKFLOW1"
  8       4     vocab_size    u32
  12      4     n_stress      u32
  16      4     speaker_dim   u32
  20      4     d_model       u32
  24      4     n_heads       u32
  28      4     ff_dim        u32
  32      4     conv_k        u32  (must be odd)
  36      4     n_layers      u32
  40      4     n_mels        u32
  44      4     sample_rate   u32
  48      4     hop_length    u32
  52      4     flags         u32  (0 = default; reserved)

Locked architecture constants (not in header):
  t_emb_dim    = 32   (sinusoidal flow-time embedding, freqs = 2^k * pi, [sin, cos] interleaved)
  ph_dim       = 32   (phoneme embedding dim)
  st_dim       = 8    (stress embedding dim)
  spk_proj_dim = 64   (speaker projection dim, input speaker_emb L2-normalized with eps=1e-8)
  in_dim       = n_mels + 32 + 32 + 8 + 64 + 3 = n_mels + 139
  rope_theta   = 10000.0
  layernorm_eps = 1e-5

Ordered Payload Tensors (16 + 22 * n_layers tensors, row-major C-contiguous):
  Rule: all linear/conv/embedding `.weight` tensors are IEEE f16 (`<f2`);
        all biases, LayerNorm `.weight`/`.bias`, and norm buffers are IEEE f32 (`<f4`).

   #  Name                             Shape                       Dtype
  --  -------------------------------  --------------------------  -----
   1  mel_mean                         [n_mels]                    f32
   2  mel_std                          [n_mels]                    f32
   3  energy_mean                      [1]                         f32
   4  energy_std                       [1]                         f32
   5  phoneme_emb.weight               [vocab_size, 32]            f16
   6  stress_emb.weight                [n_stress, 8]               f16
   7  speaker_proj.weight              [64, speaker_dim]           f16
   8  speaker_proj.bias                [64]                        f32
   9  in_proj.weight                   [d_model, n_mels + 139]     f16
  10  in_proj.bias                     [d_model]                   f32
  11  in_norm.weight                   [d_model]                   f32
  12  in_norm.bias                     [d_model]                   f32
  --  For l in 0 .. n_layers - 1 (22 tensors per block):
  +0  blocks.{l}.attn_norm.weight      [d_model]                   f32
  +1  blocks.{l}.attn_norm.bias        [d_model]                   f32
  +2  blocks.{l}.qkv_proj.weight       [3 * d_model, d_model]      f16
  +3  blocks.{l}.qkv_proj.bias         [3 * d_model]               f32
  +4  blocks.{l}.out_proj.weight       [d_model, d_model]          f16
  +5  blocks.{l}.out_proj.bias         [d_model]                   f32
  +6  blocks.{l}.conv_norm.weight      [d_model]                   f32
  +7  blocks.{l}.conv_norm.bias        [d_model]                   f32
  +8  blocks.{l}.conv_pw1.weight       [2 * d_model, d_model]      f16
  +9  blocks.{l}.conv_pw1.bias         [2 * d_model]               f32
 +10  blocks.{l}.conv_dw.weight        [d_model, 1, conv_k]        f16
 +11  blocks.{l}.conv_dw.bias          [d_model]                   f32
 +12  blocks.{l}.conv_ln.weight        [d_model]                   f32
 +13  blocks.{l}.conv_ln.bias          [d_model]                   f32
 +14  blocks.{l}.conv_pw2.weight       [d_model, d_model]          f16
 +15  blocks.{l}.conv_pw2.bias         [d_model]                   f32
 +16  blocks.{l}.ffn_norm.weight       [d_model]                   f32
 +17  blocks.{l}.ffn_norm.bias         [d_model]                   f32
 +18  blocks.{l}.ffn_w1.weight         [ff_dim, d_model]           f16
 +19  blocks.{l}.ffn_w1.bias           [ff_dim]                    f32
 +20  blocks.{l}.ffn_w2.weight         [d_model, ff_dim]           f16
 +21  blocks.{l}.ffn_w2.bias           [d_model]                   f32
  --  Final output head:
  +0  enc_norm.weight                  [d_model]                   f32
  +1  enc_norm.bias                    [d_model]                   f32
  +2  out_proj.weight                  [n_mels, d_model]           f16
  +3  out_proj.bias                    [n_mels]                    f32

Footer (32 bytes):
  Raw SHA-256 digest of `data[:-32]` (header + ordered tensor bytes).
  Optional `<path>.sha256` sidecar contains `<hex_sha256_of_entire_file>  <filename>\\n`.
"""


def _spkflow1_tensor_spec(
    vocab_size: int,
    n_stress: int,
    speaker_dim: int,
    d_model: int,
    ff_dim: int,
    conv_k: int,
    n_layers: int,
    n_mels: int,
) -> List[Tuple[str, Tuple[int, ...], str]]:
    """Return ordered `(state_dict_key, shape, dtype_str)` list for `SPKFLOW1`."""
    in_dim = n_mels + DEFAULT_T_EMB_DIM + DEFAULT_PH_DIM + DEFAULT_ST_DIM + DEFAULT_SPK_PROJ_DIM + 3
    spec: List[Tuple[str, Tuple[int, ...], str]] = [
        ("mel_mean", (n_mels,), "f32"),
        ("mel_std", (n_mels,), "f32"),
        ("energy_mean", (1,), "f32"),
        ("energy_std", (1,), "f32"),
        ("phoneme_emb.weight", (vocab_size, DEFAULT_PH_DIM), "f16"),
        ("stress_emb.weight", (n_stress, DEFAULT_ST_DIM), "f16"),
        ("speaker_proj.weight", (DEFAULT_SPK_PROJ_DIM, speaker_dim), "f16"),
        ("speaker_proj.bias", (DEFAULT_SPK_PROJ_DIM,), "f32"),
        ("in_proj.weight", (d_model, in_dim), "f16"),
        ("in_proj.bias", (d_model,), "f32"),
        ("in_norm.weight", (d_model,), "f32"),
        ("in_norm.bias", (d_model,), "f32"),
    ]
    for l in range(int(n_layers)):
        p = f"blocks.{l}"
        spec.extend([
            (f"{p}.attn_norm.weight", (d_model,), "f32"),
            (f"{p}.attn_norm.bias", (d_model,), "f32"),
            (f"{p}.qkv_proj.weight", (3 * d_model, d_model), "f16"),
            (f"{p}.qkv_proj.bias", (3 * d_model,), "f32"),
            (f"{p}.out_proj.weight", (d_model, d_model), "f16"),
            (f"{p}.out_proj.bias", (d_model,), "f32"),
            (f"{p}.conv_norm.weight", (d_model,), "f32"),
            (f"{p}.conv_norm.bias", (d_model,), "f32"),
            (f"{p}.conv_pw1.weight", (2 * d_model, d_model), "f16"),
            (f"{p}.conv_pw1.bias", (2 * d_model,), "f32"),
            (f"{p}.conv_dw.weight", (d_model, 1, conv_k), "f16"),
            (f"{p}.conv_dw.bias", (d_model,), "f32"),
            (f"{p}.conv_ln.weight", (d_model,), "f32"),
            (f"{p}.conv_ln.bias", (d_model,), "f32"),
            (f"{p}.conv_pw2.weight", (d_model, d_model), "f16"),
            (f"{p}.conv_pw2.bias", (d_model,), "f32"),
            (f"{p}.ffn_norm.weight", (d_model,), "f32"),
            (f"{p}.ffn_norm.bias", (d_model,), "f32"),
            (f"{p}.ffn_w1.weight", (ff_dim, d_model), "f16"),
            (f"{p}.ffn_w1.bias", (ff_dim,), "f32"),
            (f"{p}.ffn_w2.weight", (d_model, ff_dim), "f16"),
            (f"{p}.ffn_w2.bias", (d_model,), "f32"),
        ])
    spec.extend([
        ("enc_norm.weight", (d_model,), "f32"),
        ("enc_norm.bias", (d_model,), "f32"),
        ("out_proj.weight", (n_mels, d_model), "f16"),
        ("out_proj.bias", (n_mels,), "f32"),
    ])
    return spec


def compute_expected_spkflow1_bytes(
    vocab_size: int,
    n_stress: int,
    speaker_dim: int,
    d_model: int,
    ff_dim: int,
    conv_k: int,
    n_layers: int,
    n_mels: int,
) -> int:
    """Compute exact total byte size (header + payload tensors + 32-byte SHA-256 footer)."""
    spec = _spkflow1_tensor_spec(
        vocab_size=vocab_size,
        n_stress=n_stress,
        speaker_dim=speaker_dim,
        d_model=d_model,
        ff_dim=ff_dim,
        conv_k=conv_k,
        n_layers=n_layers,
        n_mels=n_mels,
    )
    payload_bytes = SPKFLOW1_HEADER_BYTES
    for _name, shape, dt in spec:
        count = 1
        for d in shape:
            count *= int(d)
        payload_bytes += count * (2 if dt == "f16" else 4)
    return payload_bytes + SHA256_FOOTER_BYTES


def export_spkflow1_bin(
    model: SpeechFlow128Conformer,
    out_path: str | Path,
    sample_rate: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    flags: int = SPKFLOW1_FLAGS_NONE,
    write_sha256: bool = True,
) -> Dict[str, Any]:
    """Export `SpeechFlow128Conformer` to byte-exact `SPKFLOW1` binary + SHA-256 footer/sidecar."""
    if (
        model.t_emb_dim != DEFAULT_T_EMB_DIM
        or model.ph_dim != DEFAULT_PH_DIM
        or model.st_dim != DEFAULT_ST_DIM
        or model.spk_proj_dim != DEFAULT_SPK_PROJ_DIM
    ):
        raise ValueError(
            "SPKFLOW1 requires locked dims "
            f"t_emb={DEFAULT_T_EMB_DIM}, ph={DEFAULT_PH_DIM}, st={DEFAULT_ST_DIM}, spk_proj={DEFAULT_SPK_PROJ_DIM}"
        )
    if model.conv_k % 2 != 1:
        raise ValueError(f"SPKFLOW1 requires odd conv_k, got {model.conv_k}")

    header = struct.pack(
        SPKFLOW1_HEADER_FMT,
        SPKFLOW1_MAGIC,
        int(model.vocab_size),
        int(model.n_stress),
        int(model.speaker_dim),
        int(model.d_model),
        int(model.n_heads),
        int(model.ff_dim),
        int(model.conv_k),
        int(model.n_layers),
        int(model.n_mels),
        int(sample_rate),
        int(hop_length),
        int(flags),
    )
    spec = _spkflow1_tensor_spec(
        vocab_size=model.vocab_size,
        n_stress=model.n_stress,
        speaker_dim=model.speaker_dim,
        d_model=model.d_model,
        ff_dim=model.ff_dim,
        conv_k=model.conv_k,
        n_layers=model.n_layers,
        n_mels=model.n_mels,
    )
    sd = model.state_dict()
    spec_names = {name for name, _shape, _dt in spec}
    if spec_names != set(sd.keys()):
        missing = sorted(set(sd.keys()) - spec_names)
        extra = sorted(spec_names - set(sd.keys()))
        raise RuntimeError(f"SPKFLOW1 tensor spec drift: missing={missing}, extra={extra}")

    chunks: List[bytes] = [header]
    n_f16 = 0
    n_f32 = 0
    for name, shape, dt in spec:
        t = sd[name]
        if tuple(t.shape) != shape:
            raise ValueError(f"SPKFLOW1 shape mismatch for {name}: got {tuple(t.shape)}, expected {shape}")
        np_dt = "<f2" if dt == "f16" else "<f4"
        arr = np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np_dt)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite {dt} value encountered while exporting SPKFLOW1 tensor {name}")
        chunks.append(arr.tobytes())
        if dt == "f16":
            n_f16 += int(arr.size)
        else:
            n_f32 += int(arr.size)

    payload = b"".join(chunks)
    expected = compute_expected_spkflow1_bytes(
        vocab_size=model.vocab_size,
        n_stress=model.n_stress,
        speaker_dim=model.speaker_dim,
        d_model=model.d_model,
        ff_dim=model.ff_dim,
        conv_k=model.conv_k,
        n_layers=model.n_layers,
        n_mels=model.n_mels,
    )
    if len(payload) + SHA256_FOOTER_BYTES != expected:
        raise RuntimeError(
            f"SPKFLOW1 byte mismatch: got {len(payload) + SHA256_FOOTER_BYTES}, expected {expected}"
        )

    dst = Path(out_path)
    meta = _atomic_write_bytes_with_footer(dst, payload, write_sidecar=write_sha256)
    meta.update(
        {
            "magic": SPKFLOW1_MAGIC.decode("ascii"),
            "vocab_size": int(model.vocab_size),
            "n_stress": int(model.n_stress),
            "speaker_dim": int(model.speaker_dim),
            "d_model": int(model.d_model),
            "n_heads": int(model.n_heads),
            "ff_dim": int(model.ff_dim),
            "conv_k": int(model.conv_k),
            "n_layers": int(model.n_layers),
            "n_mels": int(model.n_mels),
            "sample_rate": int(sample_rate),
            "hop_length": int(hop_length),
            "flags": int(flags),
            "n_f16_scalars": n_f16,
            "n_f32_scalars": n_f32,
            "tensor_count": len(spec),
        }
    )
    print(
        f"[export] SPKFLOW1 wrote {dst} ({meta['file_size_bytes']:,} bytes, "
        f"{len(spec)} tensors, f16={n_f16:,}, f32={n_f32:,}, "
        f"payload_sha256={meta['payload_sha256'][:12]}...)",
        flush=True,
    )
    return meta


def load_spkflow1_bin(
    bin_path: str | Path,
    verify_sidecar: bool = False,
    device: str | torch.device = "cpu",
    mel_norm_clip: float = DEFAULT_MEL_NORM_CLIP,
) -> SpeechFlow128Conformer:
    """Load and SHA-256-verify a `SPKFLOW1` binary into `SpeechFlow128Conformer`."""
    if verify_sidecar:
        verify_sha256_sidecar(bin_path)
    payload = _verify_and_strip_sha256_footer(bin_path, SPKFLOW1_HEADER_BYTES)
    hdr = struct.unpack_from(SPKFLOW1_HEADER_FMT, payload, 0)
    magic = hdr[0]
    if magic != SPKFLOW1_MAGIC:
        raise ValueError(f"Invalid SPKFLOW1 magic {magic!r} in {bin_path}")
    (
        vocab_size, n_stress, speaker_dim, d_model, n_heads,
        ff_dim, conv_k, n_layers, n_mels, sample_rate, hop_length, flags,
    ) = (int(v) for v in hdr[1:])
    if min(vocab_size, n_stress, speaker_dim, d_model, n_heads, ff_dim, conv_k, n_layers, n_mels, sample_rate, hop_length) <= 0:
        raise ValueError(f"Invalid zero dimension in SPKFLOW1 header: {hdr[1:]}")
    if d_model % n_heads != 0:
        raise ValueError(f"SPKFLOW1 d_model ({d_model}) not divisible by n_heads ({n_heads})")
    if conv_k % 2 != 1:
        raise ValueError(f"SPKFLOW1 conv_k ({conv_k}) must be odd")
    if flags != SPKFLOW1_FLAGS_NONE:
        raise ValueError(f"Unsupported SPKFLOW1 flags={flags} in {bin_path}")

    expected = compute_expected_spkflow1_bytes(
        vocab_size=vocab_size,
        n_stress=n_stress,
        speaker_dim=speaker_dim,
        d_model=d_model,
        ff_dim=ff_dim,
        conv_k=conv_k,
        n_layers=n_layers,
        n_mels=n_mels,
    )
    if len(payload) + SHA256_FOOTER_BYTES != expected:
        raise ValueError(
            f"SPKFLOW1 size mismatch in {bin_path}: got {len(payload) + SHA256_FOOTER_BYTES}, expected {expected}"
        )

    spec = _spkflow1_tensor_spec(
        vocab_size=vocab_size,
        n_stress=n_stress,
        speaker_dim=speaker_dim,
        d_model=d_model,
        ff_dim=ff_dim,
        conv_k=conv_k,
        n_layers=n_layers,
        n_mels=n_mels,
    )
    cursor = SPKFLOW1_HEADER_BYTES
    sd: Dict[str, torch.Tensor] = {}
    for name, shape, dt in spec:
        count = 1
        for d in shape:
            count *= int(d)
        elem_bytes = 2 if dt == "f16" else 4
        n_bytes = count * elem_bytes
        if cursor + n_bytes > len(payload):
            raise ValueError(f"SPKFLOW1 truncated while reading {name} in {bin_path}")
        np_dt = np.dtype("<f2" if dt == "f16" else "<f4")
        arr = np.frombuffer(payload, dtype=np_dt, count=count, offset=cursor)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite value in SPKFLOW1 tensor {name} in {bin_path}")
        sd[name] = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True).reshape(shape))
        cursor += n_bytes
    if cursor != len(payload):
        raise ValueError(f"SPKFLOW1 trailing payload bytes ({len(payload) - cursor}) in {bin_path}")

    model = SpeechFlow128Conformer(
        n_mels=n_mels,
        vocab_size=vocab_size,
        n_stress=n_stress,
        speaker_dim=speaker_dim,
        d_model=d_model,
        n_heads=n_heads,
        ff_dim=ff_dim,
        conv_k=conv_k,
        n_layers=n_layers,
        mel_norm_clip=mel_norm_clip,
    )
    model.load_state_dict(sd, strict=True)
    return model.to(torch.device(device)).eval()


def export_spkflow1_parity_fixture(
    out_dir: str | Path,
    model: Optional[SpeechFlow128Conformer] = None,
    seed: int = 2026,
    seq_len: int = 7,
    sample_rate: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
) -> Dict[str, Any]:
    """Export deterministic `spkflow1_fixture.bin` + `spkflow1_fixture.json` for Rust parity (< 1e-4).

    Expected velocity `v_pred` is computed from the **reloaded** quantized `SPKFLOW1`
    model in float32 `eval()` mode so Rust compares against the exact stored weights.
    """
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    g_cpu = torch.Generator(device="cpu").manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    if model is None:
        torch.manual_seed(int(seed))
        fixture_model = SpeechFlow128Conformer(
            n_mels=N_MELS_128,
            vocab_size=42,
            n_stress=DEFAULT_N_STRESS,
            speaker_dim=DEFAULT_SPEAKER_DIM,
            d_model=32,
            n_heads=4,
            ff_dim=64,
            conv_k=5,
            n_layers=2,
            mel_norm_clip=DEFAULT_MEL_NORM_CLIP,
        ).eval()
        with torch.no_grad():
            fixture_model.mel_mean.copy_(torch.randn(N_MELS_128, generator=g_cpu) * 0.5 - 4.0)
            fixture_model.mel_std.copy_(torch.rand(N_MELS_128, generator=g_cpu) * 0.8 + 0.6)
            fixture_model.energy_mean.fill_(-3.5)
            fixture_model.energy_std.fill_(1.2)
            # Non-trivial biases & output head so every layer changes v_pred noticeably
            fixture_model.out_proj.weight.copy_(torch.randn_like(fixture_model.out_proj.weight) * 0.08)
            fixture_model.out_proj.bias.copy_(torch.randn_like(fixture_model.out_proj.bias) * 0.05)
            fixture_model.speaker_proj.bias.copy_(torch.randn_like(fixture_model.speaker_proj.bias) * 0.05)
            fixture_model.in_proj.bias.copy_(torch.randn_like(fixture_model.in_proj.bias) * 0.05)
            for blk in fixture_model.blocks:
                blk.qkv_proj.bias.copy_(torch.randn_like(blk.qkv_proj.bias) * 0.03)
                blk.out_proj.bias.copy_(torch.randn_like(blk.out_proj.bias) * 0.03)
                blk.conv_pw1.bias.copy_(torch.randn_like(blk.conv_pw1.bias) * 0.03)
                blk.conv_dw.bias.copy_(torch.randn_like(blk.conv_dw.bias) * 0.03)
                blk.conv_pw2.bias.copy_(torch.randn_like(blk.conv_pw2.bias) * 0.03)
                blk.ffn_w1.bias.copy_(torch.randn_like(blk.ffn_w1.bias) * 0.03)
                blk.ffn_w2.bias.copy_(torch.randn_like(blk.ffn_w2.bias) * 0.03)
    else:
        fixture_model = copy.deepcopy(model).cpu().float().eval()

    bin_path = dst_dir / "spkflow1_fixture.bin"
    json_path = dst_dir / "spkflow1_fixture.json"
    bin_meta = export_spkflow1_bin(
        fixture_model,
        bin_path,
        sample_rate=sample_rate,
        hop_length=hop_length,
        write_sha256=True,
    )
    reloaded = load_spkflow1_bin(bin_path, verify_sidecar=True, device="cpu")

    T = int(seq_len)
    frame_ph = rng.integers(0, fixture_model.vocab_size, size=(T,), dtype=np.int64)
    frame_st = rng.integers(0, fixture_model.n_stress, size=(T,), dtype=np.int64)
    speaker_emb = rng.normal(0.0, 1.0, size=(fixture_model.speaker_dim,)).astype(np.float32)
    # Mix voiced and unvoiced frames explicitly
    vuv = np.array([1.0 if (i % 3 != 1) else 0.0 for i in range(T)], dtype=np.float32)
    f0_hz = np.where(vuv > 0.5, 130.0 + 25.0 * np.arange(T, dtype=np.float32), 0.0).astype(np.float32)
    energy = rng.normal(-3.5, 1.1, size=(T,)).astype(np.float32)
    x_t = rng.normal(0.0, 0.8, size=(fixture_model.n_mels, T)).astype(np.float32)
    t_scalar = 0.37

    with torch.no_grad():
        cond = reloaded.build_cond(
            torch.from_numpy(frame_ph)[None],
            torch.from_numpy(frame_st)[None],
            torch.from_numpy(speaker_emb)[None],
            torch.from_numpy(f0_hz)[None],
            torch.from_numpy(vuv)[None],
            torch.from_numpy(energy)[None],
        )
        v_pred = reloaded.predict_velocity(
            torch.from_numpy(x_t)[None],
            torch.tensor([t_scalar], dtype=torch.float32),
            cond,
        )[0].numpy().astype(np.float32)

    if not np.all(np.isfinite(v_pred)):
        raise FloatingPointError("Non-finite v_pred in SPKFLOW1 parity fixture")

    fixture = {
        "schema": "spkflow1_parity_fixture_v1",
        "magic": SPKFLOW1_MAGIC.decode("ascii"),
        "bin_file": bin_path.name,
        "sha256": bin_meta["sha256"],
        "payload_sha256": bin_meta["payload_sha256"],
        "file_size_bytes": bin_meta["file_size_bytes"],
        "header": {
            "vocab_size": int(reloaded.vocab_size),
            "n_stress": int(reloaded.n_stress),
            "speaker_dim": int(reloaded.speaker_dim),
            "d_model": int(reloaded.d_model),
            "n_heads": int(reloaded.n_heads),
            "ff_dim": int(reloaded.ff_dim),
            "conv_k": int(reloaded.conv_k),
            "n_layers": int(reloaded.n_layers),
            "n_mels": int(reloaded.n_mels),
            "sample_rate": int(sample_rate),
            "hop_length": int(hop_length),
            "flags": int(SPKFLOW1_FLAGS_NONE),
            "t_emb_dim": int(reloaded.t_emb_dim),
            "ph_dim": int(reloaded.ph_dim),
            "st_dim": int(reloaded.st_dim),
            "spk_proj_dim": int(reloaded.spk_proj_dim),
            "in_dim": int(reloaded.in_dim),
            "rope_theta": float(ROPE_THETA),
        },
        "inputs": {
            "frame_ph": [int(v) for v in frame_ph.tolist()],
            "frame_st": [int(v) for v in frame_st.tolist()],
            "speaker_emb": speaker_emb.tolist(),
            "f0_hz": f0_hz.tolist(),
            "vuv": vuv.tolist(),
            "energy": energy.tolist(),
            "x_t": x_t.tolist(),
            "t_scalar": float(t_scalar),
        },
        "expected": {
            "v_pred": v_pred.tolist(),
        },
    }
    atomic_write_text(json_path, json.dumps(fixture, indent=2) + "\n")
    print(
        f"[fixture] Wrote {bin_path} ({bin_meta['file_size_bytes']:,} B) + {json_path} "
        f"(T={T}, v_pred abs_max={float(np.abs(v_pred).max()):.5f})",
        flush=True,
    )
    return {
        "bin_path": str(bin_path),
        "json_path": str(json_path),
        "file_size_bytes": bin_meta["file_size_bytes"],
        "sha256": bin_meta["sha256"],
        "payload_sha256": bin_meta["payload_sha256"],
        "v_pred_abs_max": float(np.abs(v_pred).max()),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="128-mel Rectified Flow Matching Conformer multi-speaker trainer & gate"
    )
    p.add_argument("--aligned-manifest", type=str, default="", help="JSON/JSONL manifest with aligned phoneme IDs")
    p.add_argument("--eval-manifest", type=str, default="", help="Optional held-out eval JSON/JSONL manifest")
    p.add_argument("--vocoder-bin", type=str, default="", help="Optional VOXVOC02 128-mel .bin for WAV synthesis")
    p.add_argument("--out-dir", type=str, default="out/speech_flow_128_overfit")
    p.add_argument("--resume-ckpt", type=str, default="", help="Optional checkpoint to resume training or run --eval-only")
    p.add_argument("--eval-only", action="store_true", help="Skip training and evaluate/export from checkpoint")
    p.add_argument("--export-oof-mels", type=str, default="", help="Directory to export [128, T] .npy OOF mels + manifest.json")
    p.add_argument("--export-bin", type=str, default="", help="Export EMA model to self-verifying SPKFLOW1 binary + .sha256 sidecar")
    p.add_argument("--export-parity-fixture", type=str, default="", help="Directory to export spkflow1_fixture.bin + spkflow1_fixture.json")
    p.add_argument("--max-utts", type=int, default=0, help="Max training clips (0 = ALL aligned clips)")
    p.add_argument("--eval-utts", type=int, default=20, help="Max utterances scored/rendered per split (0 = ALL)")
    p.add_argument("--n-mels", type=int, default=N_MELS_128, choices=[128])
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-crop-frames", type=int, default=800)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument(
        "--mel-norm-clip",
        type=float,
        default=DEFAULT_MEL_NORM_CLIP,
        help="Clamp normalized (mel - mean) / std targets and ODE states to [-clip, +clip] (0 = disable)",
    )
    p.add_argument(
        "--speaker-balanced",
        action="store_true",
        help="Sample speakers uniformly (1 / num_speakers) before picking a clip from that speaker",
    )
    p.add_argument("--cfg-dropout", type=float, default=0.0, help="Conditioning dropout probability during training for CFG")
    p.add_argument("--cfg-scale", type=float, default=1.0, help="Inference Classifier-Free Guidance scale (1.0 = no extra pass)")
    p.add_argument("--speaking-rate", type=float, default=1.0, help="Inference speaking rate (>1.0 = faster, zero pitch shift)")
    p.add_argument("--ckpt-fp16", action="store_true", help="Save model/EMA weights in float16 (norm buffers stay float32)")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=768)
    p.add_argument("--conv-k", type=int, default=15)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--ode-steps", type=int, default=8)
    p.add_argument("--solver", choices=["euler", "rk2"], default="euler")
    p.add_argument("--sway-coef", type=float, default=DEFAULT_SWAY_COEF)
    p.add_argument("--pass-mel-l1", type=float, default=0.45)
    p.add_argument("--pass-mel-cos", type=float, default=0.90)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument(
        "--amp",
        choices=["auto", "none", "fp16", "bf16"],
        default="auto",
        help="Mixed-precision mode (auto: bf16 on Ampere+/H100/L4, fp16+GradScaler on T4, none on CPU/MPS)",
    )
    p.add_argument("--bf16", action="store_true", help="Shortcut promoting --amp auto to bf16")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--allow-fallback-speaker-emb",
        action="store_true",
        help="Allow speaker-ID hash fallback when entries lack real 256-d C1 speaker_emb (debug only)",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.export_parity_fixture and not args.aligned_manifest and not args.resume_ckpt:
        export_spkflow1_parity_fixture(Path(args.export_parity_fixture), seed=int(args.seed))
        return 0
    if not args.aligned_manifest:
        raise ValueError("--aligned-manifest is required unless running --export-parity-fixture standalone")
    if args.eval_only and not args.resume_ckpt:
        raise ValueError("--eval-only requires --resume-ckpt")
    mel_norm_clip = float(args.mel_norm_clip)
    if not math.isfinite(mel_norm_clip) or mel_norm_clip < 0.0:
        raise ValueError(f"--mel-norm-clip must be finite and >= 0, got {args.mel_norm_clip}")
    device = resolve_device(args.device)
    amp_mode = resolve_amp_mode(device, amp=str(args.amp), bf16=bool(args.bf16))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    require_spk = not bool(args.allow_fallback_speaker_emb)

    resume_ckpt: Optional[Dict[str, Any]] = None
    if args.resume_ckpt:
        resume_ckpt = load_checkpoint(Path(args.resume_ckpt), device=device)

    n_mels = int(resume_ckpt.get("n_mels", args.n_mels)) if resume_ckpt else int(args.n_mels)
    vocab_size = int(resume_ckpt.get("vocab_size", DEFAULT_VOCAB_SIZE)) if resume_ckpt else DEFAULT_VOCAB_SIZE
    n_stress = int(resume_ckpt.get("n_stress", DEFAULT_N_STRESS)) if resume_ckpt else DEFAULT_N_STRESS
    speaker_dim = int(resume_ckpt.get("speaker_dim", DEFAULT_SPEAKER_DIM)) if resume_ckpt else DEFAULT_SPEAKER_DIM
    d_model = int(resume_ckpt.get("d_model", args.d_model)) if resume_ckpt else int(args.d_model)
    n_heads = int(resume_ckpt.get("n_heads", args.n_heads)) if resume_ckpt else int(args.n_heads)
    ff_dim = int(resume_ckpt.get("ff_dim", args.ff_dim)) if resume_ckpt else int(args.ff_dim)
    conv_k = int(resume_ckpt.get("conv_k", args.conv_k)) if resume_ckpt else int(args.conv_k)
    n_layers = int(resume_ckpt.get("n_layers", args.n_layers)) if resume_ckpt else int(args.n_layers)

    print(
        f"[config] flow128 n_mels={n_mels} n_fft=2048 hop={HOP_LENGTH} sr={SAMPLE_RATE} "
        f"device={device} amp={amp_mode} bf16={bool(args.bf16)} mel_norm_clip={mel_norm_clip} "
        f"speaker_balanced={bool(args.speaker_balanced)} max_utts={args.max_utts} eval_utts={args.eval_utts} "
        f"steps={args.steps} ema_decay={args.ema_decay} warmup={args.warmup_steps} min_lr={args.min_lr} "
        f"ode_steps={args.ode_steps} solver={args.solver} sway_coef={args.sway_coef} "
        f"speaking_rate={args.speaking_rate} cfg_scale={args.cfg_scale} ckpt_fp16={bool(args.ckpt_fp16)} "
        f"eval_only={bool(args.eval_only)} require_speaker_emb={require_spk}",
        flush=True,
    )

    load_max_utts = int(args.max_utts)
    if args.eval_only and not args.export_oof_mels and load_max_utts == 0 and int(args.eval_utts) > 0:
        load_max_utts = int(args.eval_utts)

    utts = load_aligned_utterances(
        Path(args.aligned_manifest),
        max_utts=load_max_utts,
        n_mels=n_mels,
        require_speaker_emb=require_spk,
    )
    speakers = sorted({str(u.get("speaker_id") or "") for u in utts if u.get("speaker_id")})
    total_frames = sum(u["n_frames"] for u in utts)
    speaker_buckets = build_speaker_buckets(utts) if args.speaker_balanced else None
    print(
        f"[data] Loaded {len(utts)} aligned train utterances ({total_frames} frames, "
        f"speakers={len(speakers) if speakers else 'unspecified'}, "
        f"speaker_balanced={bool(args.speaker_balanced)})",
        flush=True,
    )

    heldout_utts: List[Dict[str, Any]] = []
    if args.eval_manifest:
        eval_load_max = 0 if args.export_oof_mels else int(args.eval_utts)
        heldout_utts = load_aligned_utterances(
            Path(args.eval_manifest),
            max_utts=eval_load_max,
            n_mels=n_mels,
            require_speaker_emb=require_spk,
            include_val_and_heldout=True,
        )
        print(f"[data] Loaded {len(heldout_utts)} held-out eval utterances from {args.eval_manifest}", flush=True)

    model = SpeechFlow128Conformer(
        n_mels=n_mels,
        vocab_size=vocab_size,
        n_stress=n_stress,
        speaker_dim=speaker_dim,
        d_model=d_model,
        n_heads=n_heads,
        ff_dim=ff_dim,
        conv_k=conv_k,
        n_layers=n_layers,
        mel_norm_clip=mel_norm_clip,
    ).to(device)

    start_step = 0
    if resume_ckpt is not None:
        model.load_state_dict(_upcast_state_dict(resume_ckpt["model"]))
        ema = ModelEMA(model, decay=float(args.ema_decay))
        if "ema_model" in resume_ckpt:
            ema.load_state_dict(resume_ckpt["ema_model"])
        model.mel_norm_clip = mel_norm_clip
        ema.module.mel_norm_clip = mel_norm_clip
        start_step = int(resume_ckpt.get("step", 0))
        print(
            f"[resume] Loaded {args.resume_ckpt} (step={start_step}, "
            f"has_ema={'ema_model' in resume_ckpt}, fp16={bool(resume_ckpt.get('ckpt_fp16', False))})",
            flush=True,
        )
    else:
        mel_mean, mel_std, eng_mean, eng_std = compute_norm_stats(utts, n_mels=n_mels)
        with torch.no_grad():
            model.mel_mean.copy_(torch.from_numpy(mel_mean).to(device))
            model.mel_std.copy_(torch.from_numpy(mel_std).to(device))
            model.energy_mean.fill_(eng_mean)
            model.energy_std.fill_(eng_std)
        ema = ModelEMA(model, decay=float(args.ema_decay))

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] SpeechFlow128Conformer params={n_params:,}", flush=True)

    total_steps = max(start_step, int(args.steps)) if args.eval_only else max(1, int(args.steps))
    losses: List[float] = []
    loss_history: List[Dict[str, float]] = []
    ckpt_path = out_dir / "speech_flow_128.pt"

    if not args.eval_only:
        opt = torch.optim.AdamW(
            model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
        )
        if resume_ckpt is not None and "opt" in resume_ckpt:
            opt.load_state_dict(resume_ckpt["opt"])
        scaler = make_grad_scaler(device, amp_mode)
        model.train()
        for step in range(start_step + 1, total_steps + 1):
            cur_lr = compute_lr(
                step=step,
                total_steps=total_steps,
                base_lr=float(args.lr),
                min_lr=float(args.min_lr),
                warmup_steps=int(args.warmup_steps),
            )
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            batch = sample_matched_batch(
                utts,
                batch_size=int(args.batch_size),
                max_crop_frames=int(args.max_crop_frames),
                rng=rng,
                n_mels=n_mels,
                speaker_balanced=bool(args.speaker_balanced),
                speaker_buckets=speaker_buckets,
            )
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with make_amp_autocast_ctx(device, amp_mode):
                loss, comps = model.flow_loss(
                    mel_raw=batch["mel"],
                    frame_ph=batch["frame_ph"],
                    frame_st=batch["frame_st"],
                    speaker_emb=batch["speaker_emb"],
                    f0_hz=batch["f0_hz"],
                    vuv=batch["vuv"],
                    energy=batch["energy"],
                    valid_mask=batch["valid_mask"],
                    sway_coef=float(args.sway_coef),
                    cfg_dropout=float(args.cfg_dropout),
                    mel_norm_clip=mel_norm_clip,
                )
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip))
                opt.step()
            ema.update(model)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lv = float(comps["total"])
            if not math.isfinite(lv):
                raise FloatingPointError(f"Non-finite flow loss at step {step}: {lv}")
            losses.append(lv)
            if step == start_step + 1 or step % max(1, int(args.log_every)) == 0 or step == total_steps:
                loss_history.append(
                    {
                        "step": int(step),
                        "total": round(lv, 6),
                        "v_mse": round(float(comps["v_mse"]), 6),
                        "v_l1": round(float(comps["v_l1"]), 6),
                        "x1_l1": round(float(comps["x1_l1"]), 6),
                        "lr": round(cur_lr, 8),
                    }
                )
                print(
                    f"[flow128 {step:5d}/{total_steps}] total={lv:.4f} v_mse={comps['v_mse']:.4f} "
                    f"v_l1={comps['v_l1']:.4f} x1_l1={comps['x1_l1']:.4f} "
                    f"lr={cur_lr:.2e} grad={float(gn):.3f} ({dt_ms:.1f} ms/step)",
                    flush=True,
                )

        save_checkpoint(
            ckpt_path=ckpt_path,
            model=model,
            ema=ema,
            step=total_steps,
            ema_decay=float(args.ema_decay),
            ckpt_fp16=bool(args.ckpt_fp16),
            opt=opt,
        )
    else:
        ckpt_path = Path(args.resume_ckpt)

    # Always evaluate, synthesize WAVs, and export OOF mels/bins from EMA shadow model
    eval_model = ema.module
    bin_export_meta: Optional[Dict[str, Any]] = None
    if args.export_bin:
        bin_export_meta = export_spkflow1_bin(eval_model, Path(args.export_bin), write_sha256=True)

    fixture_meta: Optional[Dict[str, Any]] = None
    if args.export_parity_fixture:
        fixture_meta = export_spkflow1_parity_fixture(
            Path(args.export_parity_fixture),
            model=eval_model,
            seed=int(args.seed),
        )

    eval_train_utts = select_eval_subset(utts, max_eval=int(args.eval_utts))
    eval_report = evaluate_and_render(
        model=eval_model,
        utts=eval_train_utts,
        out_dir=out_dir,
        device=device,
        ode_steps=int(args.ode_steps),
        solver=str(args.solver),
        sway_coef=float(args.sway_coef),
        vocoder_bin=str(args.vocoder_bin),
        pass_mel_l1=float(args.pass_mel_l1),
        pass_mel_cos=float(args.pass_mel_cos),
        seed=int(args.seed) + 1000,
        speaking_rate=float(args.speaking_rate),
        cfg_scale=float(args.cfg_scale),
        label="Seen Train (EMA)",
    )

    heldout_report: Optional[Dict[str, Any]] = None
    if heldout_utts:
        eval_heldout_sub = select_eval_subset(heldout_utts, max_eval=int(args.eval_utts))
        heldout_report = evaluate_and_render(
            model=eval_model,
            utts=eval_heldout_sub,
            out_dir=out_dir / "heldout",
            device=device,
            ode_steps=int(args.ode_steps),
            solver=str(args.solver),
            sway_coef=float(args.sway_coef),
            vocoder_bin=str(args.vocoder_bin),
            pass_mel_l1=float(args.pass_mel_l1),
            pass_mel_cos=float(args.pass_mel_cos),
            seed=int(args.seed) + 2000,
            speaking_rate=float(args.speaking_rate),
            cfg_scale=float(args.cfg_scale),
            label="Held-Out Eval (EMA)",
        )

    oof_summary: Optional[Dict[str, Any]] = None
    if args.export_oof_mels:
        if abs(float(args.speaking_rate) - 1.0) > 1e-6:
            print(
                f"[oof] Warning: --speaking-rate={args.speaking_rate} ignored for OOF export "
                "(keeping frame-aligned rate=1.0 for vocoder training).",
                flush=True,
            )
        export_pool = list(utts) + list(heldout_utts)
        oof_summary = export_oof_mels(
            model=eval_model,
            utts=export_pool,
            oof_dir=Path(args.export_oof_mels),
            device=device,
            ode_steps=int(args.ode_steps),
            solver=str(args.solver),
            sway_coef=float(args.sway_coef),
            cfg_scale=float(args.cfg_scale),
            seed=int(args.seed) + 3000,
        )

    report = {
        "n_mels": n_mels,
        "params": n_params,
        "steps": total_steps,
        "start_step": start_step,
        "n_utts_total": len(utts),
        "n_speakers": len(speakers),
        "amp_mode": amp_mode,
        "mel_norm_clip": mel_norm_clip,
        "speaker_balanced": bool(args.speaker_balanced),
        "ema_decay": float(args.ema_decay),
        "warmup_steps": int(args.warmup_steps),
        "min_lr": float(args.min_lr),
        "speaking_rate": float(args.speaking_rate),
        "ode_steps": int(args.ode_steps),
        "solver": str(args.solver),
        "cfg_scale": float(args.cfg_scale),
        "cfg_dropout": float(args.cfg_dropout),
        "ckpt_fp16": bool(args.ckpt_fp16),
        "eval_source": "ema_model",
        "mean_rtf": eval_report["mean_rtf"],
        "mean_mel_l1": eval_report["mean_mel_l1"],
        "mean_cos_norm": eval_report["mean_cos_norm"],
        "mean_cos_raw": eval_report["mean_cos_raw"],
        "loss_history": loss_history,
        "losses": losses,
        "ckpt_path": str(ckpt_path),
        "eval": eval_report,
    }
    if heldout_report is not None:
        report["heldout_eval"] = heldout_report
    if oof_summary is not None:
        report["oof_export"] = oof_summary
    if bin_export_meta is not None:
        report["bin_export"] = bin_export_meta
    if fixture_meta is not None:
        report["parity_fixture"] = fixture_meta
    report_path = out_dir / "overfit_report.json"
    atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
    print(f"[done] Saved ckpt={ckpt_path} report={report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
