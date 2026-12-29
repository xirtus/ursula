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
    `--speaking-rate`, CFG (`--cfg-scale`), per-channel Matcha/Voicebox
    conditioning dropout (`--p-drop-energy`, `--p-drop-f0vuv`), optional
    `--ckpt-fp16`, and per-utterance RTF latency reporting.

CT13b warm-start preset (48/48 pass, 2.64% WER with `npc_voices.py say --zero-f0ve --cfg-scale 3.0`):
  python3 scripts/train_speech_flow_128_overfit.py \\
      --aligned-manifest data/train.jsonl --eval-manifest data/val.jsonl \\
      --resume-ckpt speech_flow_128.pt --steps 12000 --batch-size 8 \\
      --max-crop-frames 400 --lr 1e-4 --min-lr 1e-5 --warmup-steps 300 \\
      --ema-decay 0.998 --cfg-dropout 0.1 --p-drop-energy 1.0 --p-drop-f0vuv 0.25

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
import sys
import time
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
    MelSpectrogramTorch,
    _load_aligned_frame_targets,
    _read_entry_wav_f32,
    _resolve_speaker_emb,
    atomic_write_text,
    extract_f0_yin_fast,
    make_autocast_ctx,
    make_grad_scaler,
    resample_to_48k_np,
    resolve_device,
    scan_manifest_guard,
    write_wav_pcm16,
)

# Locked unified 128-mel acoustic contract (exact match to VOXVOC03-128 & VOXFLOW3-128)
N_MELS_128 = 128
ROPE_THETA = 10000.0
DEFAULT_SWAY_COEF = -1.0
DEFAULT_T_EMB_DIM = 32
DEFAULT_PH_DIM = 32
DEFAULT_ST_DIM = 8
DEFAULT_SPK_PROJ_DIM = 64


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
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.speaker_dim = int(speaker_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_layers = int(n_layers)
        self.t_emb_dim = int(t_emb_dim)

        # Normalization stats persisted inside checkpoint
        self.register_buffer("mel_mean", torch.zeros(self.n_mels, dtype=torch.float32))
        self.register_buffer("mel_std", torch.ones(self.n_mels, dtype=torch.float32))
        self.register_buffer("energy_mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("energy_std", torch.ones(1, dtype=torch.float32))

        self.phoneme_emb = nn.Embedding(int(vocab_size), int(ph_dim))
        self.stress_emb = nn.Embedding(int(n_stress), int(st_dim))
        self.speaker_proj = nn.Linear(self.speaker_dim, int(spk_proj_dim))

        # Per-frame input: [x_t(128), t_emb(32), ph_emb(32), st_emb(8), spk_proj(64), log2_f0, vuv, energy_norm]
        in_dim = self.n_mels + self.t_emb_dim + int(ph_dim) + int(st_dim) + int(spk_proj_dim) + 3
        self.in_proj = nn.Linear(in_dim, self.d_model)
        self.in_norm = nn.LayerNorm(self.d_model, eps=1e-5)
        self.blocks = nn.ModuleList(
            [FlowConformerBlock(self.d_model, self.n_heads, int(ff_dim), int(conv_k)) for _ in range(self.n_layers)]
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

    def normalize_mel(self, mel_raw: torch.Tensor) -> torch.Tensor:
        safe_std = torch.where(
            self.mel_std < 1e-3,
            torch.ones_like(self.mel_std),
            self.mel_std,
        )
        return (mel_raw - self.mel_mean[None, :, None]) / safe_std[None, :, None]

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
        safe_e_std = torch.where(
            self.energy_std < 1e-3,
            torch.ones_like(self.energy_std),
            self.energy_std,
        )
        e_norm = (energy - self.energy_mean) / safe_e_std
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
        cfg_dropout: float = 0.1,
        p_drop_energy: float = 0.0,
        p_drop_f0vuv: float = 0.0,
        meanflow_weight: float = 0.0,
        meanflow_dt: float = 0.5,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Rectified Flow Matching velocity loss with optional 2-step MeanFlow/midpoint straightening.

        Matches `x_t = (1-t)*x_0 + t*x_1`, `v_tgt = x_1 - x_0`. When `meanflow_weight > 0`,
        adds a detached 2nd-order midpoint average-velocity teacher `0.5 * (v_tgt + v_mid)`
        over `[t, min(1, t + meanflow_dt)]` with zero extra parameters (100% SPKFLOW1 compatible).
        """
        B = mel_raw.shape[0]
        x1 = self.normalize_mel(mel_raw.float())
        x0 = torch.randn_like(x1)
        t = sample_sway_times(B, device=x1.device, sway_coef=sway_coef)
        t3 = t.view(B, 1, 1)
        x_t = (1.0 - t3) * x0 + t3 * x1
        v_tgt = x1 - x0

        cond = self.build_cond(frame_ph, frame_st, speaker_emb, f0_hz, vuv, energy)
        # Per-channel Matcha/Voicebox dropout BEFORE whole-cond CFG dropout.
        # Last 3 channels: [-3]=log2_f0, [-2]=vuv, [-1]=e_norm.
        if p_drop_energy > 0.0:
            if p_drop_energy >= 1.0:
                cond[:, :, -1] = 0.0
            else:
                de = torch.rand((B, 1), device=x1.device) < float(p_drop_energy)
                cond[:, :, -1] = torch.where(de, torch.zeros_like(cond[:, :, -1]), cond[:, :, -1])
        if p_drop_f0vuv > 0.0:
            if p_drop_f0vuv >= 1.0:
                cond[:, :, -3:-1] = 0.0
            else:
                df = torch.rand((B, 1), device=x1.device) < float(p_drop_f0vuv)
                cond[:, :, -3] = torch.where(df, torch.zeros_like(cond[:, :, -3]), cond[:, :, -3])
                cond[:, :, -2] = torch.where(df, torch.zeros_like(cond[:, :, -2]), cond[:, :, -2])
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

        mf_mse = torch.zeros((), device=x1.device, dtype=torch.float32)
        if float(meanflow_weight) > 0.0:
            with torch.no_grad():
                dt = torch.clamp(1.0 - t, min=0.0, max=float(meanflow_dt))
                t_mid = torch.clamp(t + 0.5 * dt, max=1.0)
                dt3 = dt.view(B, 1, 1)
                cond_det = cond.detach()
                v_init = self.predict_velocity(
                    x_t.detach(), t, cond_det, valid_mask=valid_mask
                ).float()
                x_mid = x_t.detach() + (0.5 * dt3) * v_init
                v_mid = self.predict_velocity(
                    x_mid, t_mid, cond_det, valid_mask=valid_mask
                ).float()
                u_tgt = 0.5 * (v_tgt + v_mid)
            mf_mse = ((v_pred - u_tgt).square() * m).sum() / denom
            total = total + float(meanflow_weight) * mf_mse

        return total, {
            "total": float(total.detach().item()),
            "v_mse": float(v_mse.detach().item()),
            "v_l1": float(v_l1.detach().item()),
            "x1_l1": float(x1_l1.detach().item()),
            "mf_mse": float(mf_mse.detach().item()),
        }

    def _predict_velocity_cfg(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond_seq: torch.Tensor,
        cfg_scale: float = 1.0,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict velocity with optional batched Classifier-Free Guidance (`cfg_scale != 1.0`)."""
        if abs(float(cfg_scale) - 1.0) <= 1e-6:
            return self.predict_velocity(x_t, t, cond_seq, valid_mask=valid_mask).float()
        x_cat = torch.cat([x_t, x_t], dim=0)
        t_cat = torch.cat([t, t], dim=0)
        c_cat = torch.cat([cond_seq, torch.zeros_like(cond_seq)], dim=0)
        m_cat = torch.cat([valid_mask, valid_mask], dim=0) if valid_mask is not None else None
        v_cat = self.predict_velocity(x_cat, t_cat, c_cat, valid_mask=m_cat).float()
        v_c, v_u = v_cat.chunk(2, dim=0)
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
    ) -> torch.Tensor:
        """Synthesize unnormalized 128-mel `[B, 128, T]` via Euler, Midpoint/RK2, or 2-step MeanFlow ODE."""
        B, T = frame_ph.shape
        device = frame_ph.device
        cond = self.build_cond(frame_ph, frame_st, speaker_emb, f0_hz, vuv, energy)
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
        x = torch.randn((B, self.n_mels, T), generator=g, device=device, dtype=torch.float32)
        if solver == "meanflow_2step":
            # Uniform 2-step average-velocity Euler (exact 2 NFE; honors caller's steps if != 2).
            t_grid = np.linspace(0.0, 1.0, int(steps) + 1, dtype=np.float32)
        else:
            t_grid = build_sway_time_grid(steps=steps, sway_coef=sway_coef)
        use_midpoint = solver in ("rk2", "midpoint")
        for k in range(int(steps)):
            t0 = float(t_grid[k])
            t1 = float(t_grid[k + 1])
            dt = t1 - t0
            t0_t = torch.full((B,), t0, device=device, dtype=torch.float32)
            v1 = self._predict_velocity_cfg(x, t0_t, cond, cfg_scale=cfg_scale)
            if use_midpoint:
                tm_t = torch.full((B,), 0.5 * (t0 + t1), device=device, dtype=torch.float32)
                x_mid = x + (0.5 * dt) * v1
                v2 = self._predict_velocity_cfg(x_mid, tm_t, cond, cfg_scale=cfg_scale)
                x = x + dt * v2
            else:
                x = x + dt * v1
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
        "d_model": int(model.d_model),
        "n_heads": int(model.n_heads),
        "ff_dim": int(first_blk.ffn_w1.out_features),
        "conv_k": int(first_blk.conv_dw.kernel_size[0]),
        "n_layers": int(model.n_layers),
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
        mel: Optional[np.ndarray] = None
        f0: Optional[np.ndarray] = None
        npz_raw = ent.get("frame_phoneme_ids_path")
        if npz_raw:
            npz_path = Path(str(npz_raw))
            if not npz_path.is_absolute() and not npz_path.is_file() and ent.get("_manifest_dir"):
                cand = Path(str(ent["_manifest_dir"])) / npz_path
                if cand.is_file():
                    npz_path = cand
            if npz_path.is_file():
                with np.load(npz_path, allow_pickle=False) as z:
                    if "mel_128" in z:
                        m_arr = np.asarray(z["mel_128"], dtype=np.float32)
                        if m_arr.ndim == 2 and m_arr.shape[0] == n_mels:
                            mel = m_arr
                    if "f0" in z:
                        f0_arr = np.asarray(z["f0"], dtype=np.float32).reshape(-1)
                        if f0_arr.size > 0:
                            f0 = f0_arr
        aligned = _load_aligned_frame_targets(ent, frame_dt=frame_dt, require_aligned=True)
        assert aligned is not None
        frame_ph, frame_st, _frame_dur = aligned
        speaker_emb = _resolve_speaker_emb(
            ent, dim=DEFAULT_SPEAKER_DIM, require_speaker_emb=require_speaker_emb
        )
        if mel is None or f0 is None:
            loaded = _read_entry_wav_f32(ent)
            if loaded is None:
                raise FileNotFoundError(f"Could not read WAV for entry {uid}")
            wav, sr = loaded
            if sr != SAMPLE_RATE:
                wav = resample_to_48k_np(wav, sr, SAMPLE_RATE)
            if mel is None:
                mel = mel_fn.extract_np(wav)
            if f0 is None:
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


def sample_matched_batch(
    utts: Sequence[Dict[str, Any]],
    batch_size: int,
    max_crop_frames: int,
    rng: np.random.Generator,
    n_mels: int = N_MELS_128,
) -> Dict[str, torch.Tensor]:
    """Sample a batch with matched random-window cropping across ALL aligned streams."""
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


# ---------------------------------------------------------------------------
# Real 128-Mel Vocoding: VOXVOC03 / CausalWavehax128-iSTFT / Fast Griffin-Lim
# ---------------------------------------------------------------------------
def _istft_matching_mel(
    spec: torch.Tensor,
    window: torch.Tensor,
    n_fft: int,
    hop_length: int,
    target_len: int,
) -> torch.Tensor:
    """Invert `[B, n_fft//2+1, T]` complex STFT using the exact periodic-Hann framing of `MelSpectrogramTorch`."""
    B, _, T = spec.shape
    stft_pad = (n_fft - hop_length) // 2
    pad_len = (T - 1) * hop_length + n_fft
    frames = torch.fft.irfft(spec, n=n_fft, dim=1) * window.view(1, n_fft, 1)
    y = F.fold(
        frames,
        output_size=(1, pad_len),
        kernel_size=(1, n_fft),
        stride=(1, hop_length),
    ).squeeze(1).squeeze(1)
    win_sq = window.square().view(1, n_fft, 1).expand(B, n_fft, T)
    wsum = F.fold(
        win_sq,
        output_size=(1, pad_len),
        kernel_size=(1, n_fft),
        stride=(1, hop_length),
    ).squeeze(1).squeeze(1)
    y = y / wsum.clamp(min=1e-6)
    y = y[:, stft_pad : stft_pad + target_len]
    if y.shape[1] < target_len:
        y = F.pad(y, (0, target_len - y.shape[1]))
    return y


class Mel128GriffinLimVocoder(nn.Module):
    """Exact 128-mel HTK Slaney KL-NMF magnitude inversion + Fast Griffin-Lim fallback baseline."""

    backend_name = "griffin_lim_128_fgl"

    def __init__(
        self,
        n_mels: int = N_MELS_128,
        sr: int = SAMPLE_RATE,
        hop_length: int = HOP_LENGTH,
        n_fft: int = 2048,
        nmf_iters: int = 24,
        gl_iters: int = 48,
        momentum: float = 0.99,
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.sr = int(sr)
        self.hop_length = int(hop_length)
        self.n_fft = int(n_fft)
        self.stft_pad = (self.n_fft - self.hop_length) // 2
        self.nmf_iters = max(1, int(nmf_iters))
        self.gl_iters = max(1, int(gl_iters))
        self.momentum = float(momentum)

        mel_ref = MelSpectrogramTorch(n_mels=self.n_mels, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)
        fb = mel_ref.mel_basis.clone()  # [128, 1025]
        self.register_buffer("mel_basis", fb, persistent=False)
        self.register_buffer("fb_col_sum", fb.sum(dim=0, keepdim=True).transpose(0, 1).clamp(min=1e-6), persistent=False)
        self.register_buffer("window", mel_ref.window.clone(), persistent=False)

    def _invert_mel_mag(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Nonnegative multiplicative KL divergence update inverting `M @ mag ~= exp(log_mel)`."""
        target = torch.exp(log_mel.float().clamp(min=-12.0, max=8.0))  # [B, M, T]
        M = self.mel_basis.float()  # [M, F]
        Mt = M.transpose(0, 1)  # [F, M]
        denom = self.fb_col_sum.float().unsqueeze(0)  # [1, F, 1]
        # Positive initialization from back-projection keeps frequencies outside the filterbank damped cleanly.
        mag = torch.matmul(Mt, target).clamp(min=1e-6)
        for _ in range(self.nmf_iters):
            est = torch.matmul(M, mag).clamp(min=1e-8)
            ratio = target / est
            mag = mag * (torch.matmul(Mt, ratio) / denom)
            mag = mag.clamp(min=1e-7)
        return mag

    @torch.no_grad()
    def forward(self, log_mel: torch.Tensor, f0_hz: Optional[torch.Tensor] = None, seed: int = 1234) -> torch.Tensor:
        del f0_hz
        B, _, T = log_mel.shape
        device = log_mel.device
        mag = self._invert_mel_mag(log_mel)  # [B, F, T]
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
        angles = torch.exp(1j * (2.0 * math.pi * torch.rand(mag.shape, generator=g, device=device, dtype=torch.float32)))
        spec = mag.to(torch.complex64) * angles
        prev_spec: Optional[torch.Tensor] = None
        target_len = T * self.hop_length
        win = self.window.float()
        alpha = self.momentum

        for _ in range(self.gl_iters):
            wav = _istft_matching_mel(spec, win, self.n_fft, self.hop_length, target_len)
            pad_mode = "reflect" if wav.shape[1] > self.stft_pad else "constant"
            y_pad = F.pad(wav, (self.stft_pad, self.stft_pad), mode=pad_mode)
            re_spec = torch.stft(
                y_pad,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=win,
                center=False,
                return_complex=True,
            )[:, :, :T]
            if prev_spec is not None and alpha > 0.0:
                guided = re_spec + alpha * (re_spec - prev_spec)
            else:
                guided = re_spec
            prev_spec = re_spec
            phase = guided / guided.abs().clamp(min=1e-8)
            spec = mag.to(torch.complex64) * phase

        wav = _istft_matching_mel(spec, win, self.n_fft, self.hop_length, target_len)
        return wav.clamp(-1.0, 1.0)


class _CausalConvNeXtBlock1d(nn.Module):
    """Strictly left-padded causal ConvNeXt block matching the CausalWavehax streaming contract."""

    def __init__(self, dim: int = 256, kernel_size: int = 7, dilation: int = 1, mult: int = 3) -> None:
        super().__init__()
        self.left_pad = (int(kernel_size) - 1) * int(dilation)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.pw1 = nn.Linear(dim, dim * mult)
        self.pw2 = nn.Linear(dim * mult, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        h = F.pad(x, (self.left_pad, 0))
        h = self.dw(h).transpose(1, 2)
        h = F.gelu(self.pw1(self.norm(h)), approximate="tanh")
        h = self.pw2(h).transpose(1, 2)
        return x + h


class CausalWavehax128Vocoder(nn.Module):
    """Compact strictly causal 128-mel ConvNeXt-iSTFT neural vocoder (`sr=48k, n_fft=2048, hop=240`)."""

    backend_name = "causal_wavehax_128_istft"

    def __init__(
        self,
        n_mels: int = N_MELS_128,
        sr: int = SAMPLE_RATE,
        hop_length: int = HOP_LENGTH,
        n_fft: int = 2048,
        dim: int = 256,
        n_blocks: int = 6,
        dilations: Sequence[int] = (1, 2, 4, 1, 2, 4),
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.sr = int(sr)
        self.hop_length = int(hop_length)
        self.n_fft = int(n_fft)
        self.n_bins = self.n_fft // 2 + 1
        self.dim = int(dim)
        self.n_blocks = int(n_blocks)
        self.dilations = tuple(int(d) for d in dilations[: self.n_blocks])

        mel_ref = MelSpectrogramTorch(n_mels=self.n_mels, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)
        self.register_buffer("window", mel_ref.window.clone(), persistent=False)
        self.register_buffer("mel_mean", torch.full((self.n_mels,), -4.0, dtype=torch.float32))
        self.register_buffer("mel_std", torch.full((self.n_mels,), 2.0, dtype=torch.float32))

        # Input: normalized 128-mel + log2_f0 + vuv + 1-dim harmonic phase-free carrier hint
        self.in_proj = nn.Conv1d(self.n_mels + 2, self.dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                _CausalConvNeXtBlock1d(self.dim, kernel_size=7, dilation=self.dilations[i], mult=3)
                for i in range(self.n_blocks)
            ]
        )
        self.out_norm = nn.LayerNorm(self.dim, eps=1e-5)
        self.mag_head = nn.Linear(self.dim, self.n_bins)
        self.phase_head = nn.Linear(self.dim, self.n_bins * 2)
        nn.init.zeros_(self.mag_head.bias)
        nn.init.normal_(self.mag_head.weight, std=0.01)
        nn.init.zeros_(self.phase_head.bias)
        nn.init.normal_(self.phase_head.weight, std=0.01)

    def _build_features(self, log_mel: torch.Tensor, f0_hz: Optional[torch.Tensor]) -> torch.Tensor:
        B, _, T = log_mel.shape
        safe_std = torch.where(self.mel_std < 1e-3, torch.ones_like(self.mel_std), self.mel_std)
        m_norm = (log_mel.float() - self.mel_mean[None, :, None]) / safe_std[None, :, None]
        if f0_hz is None:
            f0 = torch.zeros((B, T), device=log_mel.device, dtype=torch.float32)
        else:
            f0 = f0_hz.float()
            if f0.shape[1] != T:
                f0 = F.interpolate(f0.unsqueeze(1), size=T, mode="linear", align_corners=False).squeeze(1)
        vuv = (f0 > 40.0).float()
        log2_f0 = torch.where(vuv > 0.5, torch.log2(f0.clamp(min=40.0) / 220.0).clamp(-3.0, 3.0), torch.zeros_like(f0))
        return torch.cat([m_norm, log2_f0.unsqueeze(1), vuv.unsqueeze(1)], dim=1)

    def forward_spec(self, log_mel: torch.Tensor, f0_hz: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self._build_features(log_mel, f0_hz)
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h.transpose(1, 2))
        log_mag = self.mag_head(h).clamp(-12.0, 6.0).transpose(1, 2)  # [B, F, T]
        mag = torch.exp(log_mag)
        ri = self.phase_head(h).transpose(1, 2)  # [B, 2*F, T]
        re, im = ri.chunk(2, dim=1)
        norm = torch.sqrt(re.square() + im.square() + 1e-8)
        return torch.complex(mag * (re / norm), mag * (im / norm))

    def forward(self, log_mel: torch.Tensor, f0_hz: Optional[torch.Tensor] = None, seed: int = 1234) -> torch.Tensor:
        del seed
        spec = self.forward_spec(log_mel, f0_hz=f0_hz)
        target_len = log_mel.shape[2] * self.hop_length
        wav = _istft_matching_mel(spec, self.window.float(), self.n_fft, self.hop_length, target_len)
        return wav.clamp(-1.0, 1.0)


def _multi_res_stft_loss(pred: torch.Tensor, target: torch.Tensor, windows: Dict[int, torch.Tensor]) -> torch.Tensor:
    loss = torch.zeros((), device=pred.device, dtype=torch.float32)
    pf, tf = pred.float(), target.float()
    for n_fft, win in windows.items():
        hop = max(64, n_fft // 4)
        ps = torch.stft(pf, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True).abs()
        ts = torch.stft(tf, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True).abs()
        sc = torch.linalg.norm(ts - ps) / torch.linalg.norm(ts).clamp(min=1e-6)
        lm = F.l1_loss(torch.log(ps.clamp(min=1e-5)), torch.log(ts.clamp(min=1e-5)))
        loss = loss + 0.5 * (sc + lm)
    return loss / float(max(1, len(windows)))


def _probe_wav_48k_samples(wp: Path) -> Tuple[int, str]:
    """Return `(n_samples_at_48k, read_mode)` without decoding full audio into RAM."""
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(wp))
        if int(info.samplerate) == SAMPLE_RATE and int(info.frames) > 0:
            return int(info.frames), "sf"
    except Exception:
        pass
    try:
        import wave

        with wave.open(str(wp), "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == SAMPLE_RATE:
                return int(wf.getnframes()), "wave"
    except Exception:
        pass
    loaded = _read_entry_wav_f32({"path": str(wp)})
    if loaded is None:
        return 0, "missing"
    wav, sr = loaded
    n = int(round(len(wav) * float(SAMPLE_RATE) / float(sr))) if sr != SAMPLE_RATE and sr > 0 else len(wav)
    return n, "fallback"


def _read_wav_crop_48k(wp: Path, start_sample: int, n_samples: int, mode: str) -> np.ndarray:
    """Read a `[start_sample : start_sample + n_samples]` mono float32 crop lazily from disk."""
    if mode == "sf":
        import soundfile as sf  # type: ignore

        with sf.SoundFile(str(wp), mode="r") as f:
            f.seek(int(start_sample))
            data = f.read(int(n_samples), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if len(data) < n_samples:
            data = np.pad(data, (0, n_samples - len(data)))
        return np.ascontiguousarray(data[:n_samples], dtype=np.float32)
    if mode == "wave":
        import wave

        with wave.open(str(wp), "rb") as wf:
            wf.setpos(int(start_sample))
            raw = wf.readframes(int(n_samples))
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) * np.float32(1.0 / 32768.0)
        if len(data) < n_samples:
            data = np.pad(data, (0, n_samples - len(data)))
        return np.ascontiguousarray(data[:n_samples], dtype=np.float32)
    loaded = _read_entry_wav_f32({"path": str(wp)})
    if loaded is None:
        raise FileNotFoundError(f"Could not read WAV crop from {wp}")
    wav, sr = loaded
    if sr != SAMPLE_RATE:
        wav = resample_to_48k_np(wav, sr, SAMPLE_RATE)
    seg = wav[int(start_sample) : int(start_sample + n_samples)]
    if len(seg) < n_samples:
        seg = np.pad(seg, (0, n_samples - len(seg)))
    return np.ascontiguousarray(seg[:n_samples], dtype=np.float32)


def fit_causal_wavehax128(
    utts: Sequence[Dict[str, Any]],
    out_ckpt: Path,
    device: torch.device,
    steps: int = 600,
    batch_size: int = 8,
    crop_frames: int = 160,
    lr: float = 1e-3,
    seed: int = 42,
    dim: int = 256,
    n_blocks: int = 6,
) -> CausalWavehax128Vocoder:
    """Fit a compact strictly causal 128-mel ConvNeXt-iSTFT vocoder via lazy disk crops."""
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    mel_fn = MelSpectrogramTorch(n_mels=N_MELS_128, sr=SAMPLE_RATE, n_fft=2048, hop_length=HOP_LENGTH).to(device)
    wav_pool: List[Tuple[Path, str, np.ndarray, np.ndarray]] = []
    min_frames_needed = max(32, crop_frames // 2)
    for u in utts:
        wp_raw = str(u.get("wav_path") or "")
        if not wp_raw:
            continue
        wp = Path(wp_raw)
        if not wp.is_file():
            continue
        n_samp, mode = _probe_wav_48k_samples(wp)
        T = min(u["mel"].shape[1], len(u["f0_hz"]), n_samp // HOP_LENGTH)
        if T >= min_frames_needed and mode != "missing":
            wav_pool.append((wp, mode, u["mel"][:, :T], u["f0_hz"][:T]))
    if not wav_pool:
        raise RuntimeError("No readable training WAVs found to fit CausalWavehax128 vocoder")

    voc = CausalWavehax128Vocoder(dim=dim, n_blocks=n_blocks).to(device)
    mel_mean, mel_std, _, _ = compute_norm_stats(utts, n_mels=N_MELS_128)
    with torch.no_grad():
        voc.mel_mean.copy_(torch.from_numpy(mel_mean).to(device))
        voc.mel_std.copy_(torch.from_numpy(mel_std).to(device))

    windows = {
        nf: torch.hann_window(nf, periodic=True, device=device, dtype=torch.float32)
        for nf in (512, 1024, 2048)
    }
    opt = torch.optim.AdamW(voc.parameters(), lr=float(lr), weight_decay=1e-4)
    voc.train()
    eff_crop = max(32, min(int(crop_frames), min(m.shape[1] for _, _, m, _ in wav_pool)))
    crop_samples = eff_crop * HOP_LENGTH
    for step in range(1, max(1, int(steps)) + 1):
        b_wav = np.zeros((batch_size, crop_samples), dtype=np.float32)
        b_mel = np.zeros((batch_size, N_MELS_128, eff_crop), dtype=np.float32)
        b_f0 = np.zeros((batch_size, eff_crop), dtype=np.float32)
        for i in range(batch_size):
            wp, mode, m, f = wav_pool[int(rng.integers(0, len(wav_pool)))]
            T = m.shape[1]
            s = 0 if T <= eff_crop else int(rng.integers(0, T - eff_crop + 1))
            b_mel[i] = m[:, s : s + eff_crop]
            b_f0[i] = f[s : s + eff_crop]
            b_wav[i] = _read_wav_crop_48k(wp, s * HOP_LENGTH, crop_samples, mode)
        wt = torch.from_numpy(b_wav).to(device)
        mt = torch.from_numpy(b_mel).to(device)
        ft = torch.from_numpy(b_f0).to(device)

        cur_lr = compute_lr(step, steps, base_lr=lr, min_lr=lr * 0.05, warmup_steps=min(40, steps // 10))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        pred_wav = voc(mt, ft)
        mr_loss = _multi_res_stft_loss(pred_wav, wt, windows)
        pred_mel = mel_fn(pred_wav)[:, :, :eff_crop]
        mel_loss = F.l1_loss(pred_mel, mt)
        loss = mr_loss + 2.0 * mel_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(voc.parameters(), 5.0)
        opt.step()
        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            print(
                f"[wavehax128 {step:4d}/{steps}] loss={float(loss.item()):.4f} "
                f"mr_stft={float(mr_loss.item()):.4f} mel_l1={float(mel_loss.item()):.4f}",
                flush=True,
            )

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "causal_wavehax_128_v1",
            "n_mels": voc.n_mels,
            "sr": voc.sr,
            "hop_length": voc.hop_length,
            "n_fft": voc.n_fft,
            "dim": voc.dim,
            "n_blocks": voc.n_blocks,
            "dilations": list(voc.dilations),
            "steps": int(steps),
            "state_dict": _state_dict_for_save(voc.state_dict(), fp16=False),
        },
        out_ckpt,
    )
    print(f"[wavehax128] Saved fitted causal 128-mel vocoder -> {out_ckpt}", flush=True)
    return voc.eval()


def load_causal_wavehax128(ckpt_path: Path, device: torch.device) -> CausalWavehax128Vocoder:
    ckpt = load_checkpoint(ckpt_path, device=device)
    voc = CausalWavehax128Vocoder(
        n_mels=int(ckpt.get("n_mels", N_MELS_128)),
        sr=int(ckpt.get("sr", SAMPLE_RATE)),
        hop_length=int(ckpt.get("hop_length", HOP_LENGTH)),
        n_fft=int(ckpt.get("n_fft", 2048)),
        dim=int(ckpt.get("dim", 256)),
        n_blocks=int(ckpt.get("n_blocks", 6)),
        dilations=ckpt.get("dilations", (1, 2, 4, 1, 2, 4)),
    ).to(device)
    voc.load_state_dict(_upcast_state_dict(ckpt["state_dict"]), strict=False)
    return voc.eval()


def _load_optional_vocoder(
    vocoder_bin: str,
    device: torch.device,
    n_mels: int = N_MELS_128,
    vocoder_backend: str = "auto",
    wavehax128_ckpt: str = "",
    gl_iters: int = 48,
):
    backend = str(vocoder_backend).lower()
    if backend == "none":
        return None, "none"
    if backend == "voxvoc" or (backend == "auto" and vocoder_bin):
        if not vocoder_bin:
            raise ValueError("--vocoder-backend voxvoc requires --vocoder-bin")
        vp = Path(vocoder_bin)
        if not vp.is_file():
            raise FileNotFoundError(f"Vocoder binary not found: {vp}")
        from train_voxvoc03_128_gan import load_voxvoc02_bin  # noqa: E402

        voc = load_voxvoc02_bin(vp).to(device).eval()
        if int(voc.n_mels) != int(n_mels):
            raise ValueError(
                f"Vocoder binary {vp} has n_mels={voc.n_mels}, expected {n_mels}!"
            )
        return voc, "voxvoc03_128_bin"
    if backend == "wavehax128" or (backend == "auto" and wavehax128_ckpt):
        if not wavehax128_ckpt:
            raise ValueError("--vocoder-backend wavehax128 requires --wavehax128-ckpt or --fit-wavehax-steps")
        voc = load_causal_wavehax128(Path(wavehax128_ckpt), device=device)
        return voc, voc.backend_name
    if backend in ("griffin_lim", "auto"):
        voc = Mel128GriffinLimVocoder(n_mels=n_mels, gl_iters=gl_iters).to(device).eval()
        return voc, voc.backend_name
    raise ValueError(f"Unknown vocoder_backend: {vocoder_backend!r}")


def evaluate_and_render(
    model: SpeechFlow128Conformer,
    utts: Sequence[Dict[str, Any]],
    out_dir: Path,
    device: torch.device,
    ode_steps: int = 8,
    solver: str = "euler",
    sway_coef: float = DEFAULT_SWAY_COEF,
    vocoder_bin: str = "",
    vocoder_backend: str = "auto",
    wavehax128_ckpt: str = "",
    gl_iters: int = 48,
    pass_mel_l1: float = 0.45,
    pass_mel_cos: float = 0.90,
    seed: int = 1234,
    speaking_rate: float = 1.0,
    cfg_scale: float = 1.0,
    peak_norm: float = 0.0,
    label: str = "Seen Train",
) -> Dict[str, Any]:
    """Run Sway/MeanFlow ODE synthesis on utterances, vocode to WAV, report RTF & PASS/FAIL table."""
    model.eval()
    voc, active_voc_backend = _load_optional_vocoder(
        vocoder_bin,
        device=device,
        n_mels=model.n_mels,
        vocoder_backend=vocoder_backend,
        wavehax128_ckpt=wavehax128_ckpt,
        gl_iters=gl_iters,
    )
    mels_dir = out_dir / "mels"
    wavs_dir = out_dir / "wavs"
    mels_dir.mkdir(parents=True, exist_ok=True)
    if voc is not None:
        wavs_dir.mkdir(parents=True, exist_ok=True)

    mean_np = model.mel_mean.detach().cpu().numpy()[:, None]
    std_np = np.maximum(model.mel_std.detach().cpu().numpy()[:, None], 1e-4)
    nfe_per_step = 2 if solver in ("rk2", "midpoint") else 1
    cfg_mult = 2 if abs(float(cfg_scale) - 1.0) > 1e-6 else 1
    nfe_total = int(ode_steps) * nfe_per_step * cfg_mult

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
            if float(peak_norm) > 0.0:
                p_pred = float(np.max(np.abs(wav_pred))) if wav_pred.size else 0.0
                if p_pred > 1e-6:
                    wav_pred = wav_pred * (float(peak_norm) / p_pred)
                p_gt = float(np.max(np.abs(wav_gt))) if wav_gt.size else 0.0
                if p_gt > 1e-6:
                    wav_gt = wav_gt * (float(peak_norm) / p_gt)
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
                "total_rtf": round((synth_ms + voc_ms) / max(audio_ms, 1e-6), 4),
                "nfe": nfe_total,
                "mel_l1": round(mel_l1, 5),
                "mel_cos_raw": round(mel_cos_raw, 5),
                "mel_cos_norm": round(mel_cos_norm, 5),
                "pass": bool(passed),
                "pred_mel_npy": str(pred_mel_p),
                "gt_mel_npy": str(gt_mel_p),
                "pred_wav": pred_wav_path,
                "gt_copy_wav": gt_wav_path,
                "vocoder_backend": active_voc_backend,
            }
        )

    mean_l1 = float(np.mean([r["mel_l1"] for r in rows])) if rows else float("inf")
    mean_cos_raw = float(np.mean([r["mel_cos_raw"] for r in rows])) if rows else 0.0
    mean_cos_norm = float(np.mean([r["mel_cos_norm"] for r in rows])) if rows else 0.0
    mean_synth_ms = float(np.mean([r["synth_ms"] for r in rows])) if rows else 0.0
    mean_voc_ms = float(np.mean([r["voc_ms"] for r in rows])) if rows else 0.0
    mean_rtf = float(np.mean([r["rtf"] for r in rows])) if rows else 0.0
    mean_total_rtf = float(np.mean([r["total_rtf"] for r in rows])) if rows else 0.0
    n_pass = sum(1 for r in rows if r["pass"])
    gate_pass = (mean_l1 <= pass_mel_l1) and (mean_cos_norm >= pass_mel_cos)

    print(
        f"\n=== 128-Mel Speech Flow Gate [{label}] "
        f"(rate={speaking_rate:.2f} steps={ode_steps} {solver} nfe={nfe_total} cfg={cfg_scale:.2f} voc={active_voc_backend}) ===",
        flush=True,
    )
    print(f"{'Idx':>3}  {'UID':<22} {'Dur(s)':>6} {'RTF':>7} {'VocMs':>7} {'MelL1':>8} {'CosNorm':>8} {'CosRaw':>8} {'Status':>6}", flush=True)
    print("-" * 86, flush=True)
    for r in rows:
        st = "PASS" if r["pass"] else "FAIL"
        print(
            f"{r['idx']:>3}  {str(r['uid'])[:22]:<22} {r['pred_dur_s']:>6.2f} {r['rtf']:>7.3f} {r['voc_ms']:>7.1f} "
            f"{r['mel_l1']:>8.4f} {r['mel_cos_norm']:>8.4f} {r['mel_cos_raw']:>8.4f} {st:>6}",
            flush=True,
        )
    print("-" * 86, flush=True)
    print(
        f"OVERALL [{label}]: {n_pass}/{len(rows)} pass | mean_synth_ms={mean_synth_ms:.1f} | "
        f"mean_voc_ms={mean_voc_ms:.1f} ({active_voc_backend}) | mean_rtf={mean_rtf:.4f} | "
        f"mean_total_rtf={mean_total_rtf:.4f} | mean_mel_l1={mean_l1:.4f} (<= {pass_mel_l1:.2f}) | "
        f"mean_cos_norm={mean_cos_norm:.4f} (>= {pass_mel_cos:.2f}) | "
        f"mean_cos_raw={mean_cos_raw:.4f} | GATE={'PASS' if gate_pass else 'FAIL'}",
        flush=True,
    )
    if voc is not None:
        print(f"WAVs written to: {wavs_dir} (pred_*.wav vs gt_copy_*.wav, backend={active_voc_backend})", flush=True)
    else:
        print(f"Mel arrays written to: {mels_dir} (vocoder disabled)", flush=True)

    return {
        "label": label,
        "n_utts": len(rows),
        "n_pass": n_pass,
        "gate_pass": bool(gate_pass),
        "mean_synth_ms": round(mean_synth_ms, 2),
        "mean_voc_ms": round(mean_voc_ms, 2),
        "mean_rtf": round(mean_rtf, 5),
        "mean_total_rtf": round(mean_total_rtf, 5),
        "nfe": nfe_total,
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
        "vocoder_backend": active_voc_backend,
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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="128-mel Rectified Flow Matching Conformer multi-speaker trainer & gate"
    )
    p.add_argument("--aligned-manifest", type=str, required=True, help="JSON/JSONL manifest with aligned phoneme IDs")
    p.add_argument("--eval-manifest", type=str, default="", help="Optional held-out eval JSON/JSONL manifest")
    p.add_argument("--vocoder-bin", type=str, default="", help="Optional VOXVOC02 128-mel .bin for WAV synthesis")
    p.add_argument(
        "--vocoder-backend",
        choices=["auto", "voxvoc", "wavehax128", "griffin_lim", "none"],
        default="auto",
        help="128-mel vocoding backend (auto: voxvoc if --vocoder-bin, wavehax128 if ckpt/fit, else griffin_lim)",
    )
    p.add_argument("--wavehax128-ckpt", type=str, default="", help="Optional fitted CausalWavehax128 .pt checkpoint")
    p.add_argument("--fit-wavehax-steps", type=int, default=0, help="Fit CausalWavehax128 neural vocoder for N steps on train WAVs")
    p.add_argument("--wavehax-dim", type=int, default=256)
    p.add_argument("--wavehax-blocks", type=int, default=6)
    p.add_argument("--gl-iters", type=int, default=48, help="Fast Griffin-Lim iterations when using griffin_lim backend")
    p.add_argument("--out-dir", type=str, default="out/speech_flow_128_overfit")
    p.add_argument("--resume-ckpt", type=str, default="", help="Optional checkpoint to resume training or run --eval-only")
    p.add_argument("--eval-only", action="store_true", help="Skip training and evaluate/export from checkpoint")
    p.add_argument("--export-oof-mels", type=str, default="", help="Directory to export [128, T] .npy OOF mels + manifest.json")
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
    p.add_argument("--cfg-dropout", type=float, default=0.1, help="Conditioning dropout probability during training for CFG")
    p.add_argument(
        "--p-drop-energy",
        type=float,
        default=0.0,
        help="Per-sample probability of zeroing normalized energy channel (CT13b preset: 1.0)",
    )
    p.add_argument(
        "--p-drop-f0vuv",
        type=float,
        default=0.0,
        help="Per-sample probability of zeroing log2_f0 and vuv channels (CT13b preset: 0.25)",
    )
    p.add_argument("--cfg-scale", type=float, default=1.0, help="Inference Classifier-Free Guidance scale (1.0 = no extra pass)")
    p.add_argument("--peak-norm", type=float, default=0.0, help="Optional peak amplitude target for rendered WAVs (e.g. 0.95; 0 = disabled)")
    p.add_argument("--meanflow-weight", type=float, default=0.0, help="Weight for 2-step MeanFlow/midpoint straightening loss")
    p.add_argument("--meanflow-dt", type=float, default=0.5, help="Lookahead step span for MeanFlow/midpoint teacher")
    p.add_argument("--speaking-rate", type=float, default=1.0, help="Inference speaking rate (>1.0 = faster, zero pitch shift)")
    p.add_argument("--ckpt-fp16", action="store_true", help="Save model/EMA weights in float16 (norm buffers stay float32)")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=768)
    p.add_argument("--conv-k", type=int, default=15)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--ode-steps", type=int, default=8)
    p.add_argument("--solver", choices=["euler", "rk2", "midpoint", "meanflow_2step"], default="euler")
    p.add_argument("--sway-coef", type=float, default=DEFAULT_SWAY_COEF)
    p.add_argument("--pass-mel-l1", type=float, default=0.45)
    p.add_argument("--pass-mel-cos", type=float, default=0.90)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--save-every", type=int, default=500, help="Save atomic checkpoint every N steps (0 = end only)")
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
    if args.eval_only and not args.resume_ckpt:
        raise ValueError("--eval-only requires --resume-ckpt")
    device = resolve_device(args.device)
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
    d_model = int(resume_ckpt.get("d_model", args.d_model)) if resume_ckpt else int(args.d_model)
    n_heads = int(resume_ckpt.get("n_heads", args.n_heads)) if resume_ckpt else int(args.n_heads)
    ff_dim = int(resume_ckpt.get("ff_dim", args.ff_dim)) if resume_ckpt else int(args.ff_dim)
    conv_k = int(resume_ckpt.get("conv_k", args.conv_k)) if resume_ckpt else int(args.conv_k)
    n_layers = int(resume_ckpt.get("n_layers", args.n_layers)) if resume_ckpt else int(args.n_layers)

    print(
        f"[config] flow128 n_mels={n_mels} n_fft=2048 hop={HOP_LENGTH} sr={SAMPLE_RATE} "
        f"device={device} bf16={bool(args.bf16)} max_utts={args.max_utts} eval_utts={args.eval_utts} "
        f"steps={args.steps} ema_decay={args.ema_decay} warmup={args.warmup_steps} min_lr={args.min_lr} "
        f"ode_steps={args.ode_steps} solver={args.solver} sway_coef={args.sway_coef} "
        f"cfg_dropout={args.cfg_dropout} p_drop_e={args.p_drop_energy} p_drop_f0vuv={args.p_drop_f0vuv} cfg_scale={args.cfg_scale} "
        f"mf_weight={args.meanflow_weight} voc_backend={args.vocoder_backend} "
        f"speaking_rate={args.speaking_rate} ckpt_fp16={bool(args.ckpt_fp16)} "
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
    print(
        f"[data] Loaded {len(utts)} aligned train utterances ({total_frames} frames, "
        f"speakers={len(speakers) if speakers else 'unspecified'})",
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
        d_model=d_model,
        n_heads=n_heads,
        ff_dim=ff_dim,
        conv_k=conv_k,
        n_layers=n_layers,
    ).to(device)

    start_step = 0
    if resume_ckpt is not None:
        model.load_state_dict(_upcast_state_dict(resume_ckpt["model"]))
        ema = ModelEMA(model, decay=float(args.ema_decay))
        if "ema_model" in resume_ckpt:
            ema.load_state_dict(resume_ckpt["ema_model"])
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
        scaler = make_grad_scaler(device, bool(args.bf16))
        save_every = max(0, int(args.save_every))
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
            )
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with make_autocast_ctx(device, bool(args.bf16), allow_fp16=True):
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
                    p_drop_energy=float(args.p_drop_energy),
                    p_drop_f0vuv=float(args.p_drop_f0vuv),
                    meanflow_weight=float(args.meanflow_weight),
                    meanflow_dt=float(args.meanflow_dt),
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
            if save_every > 0 and step < total_steps and step % save_every == 0:
                save_checkpoint(
                    ckpt_path=ckpt_path,
                    model=model,
                    ema=ema,
                    step=step,
                    ema_decay=float(args.ema_decay),
                    ckpt_fp16=bool(args.ckpt_fp16),
                    opt=opt,
                )
                print(f"[ckpt] Saved periodic checkpoint at step {step} -> {ckpt_path}", flush=True)
            if step == start_step + 1 or step % max(1, int(args.log_every)) == 0 or step == total_steps:
                loss_history.append(
                    {
                        "step": int(step),
                        "total": round(lv, 6),
                        "v_mse": round(float(comps["v_mse"]), 6),
                        "v_l1": round(float(comps["v_l1"]), 6),
                        "x1_l1": round(float(comps["x1_l1"]), 6),
                        "mf_mse": round(float(comps["mf_mse"]), 6),
                        "lr": round(cur_lr, 8),
                    }
                )
                print(
                    f"[flow128 {step:5d}/{total_steps}] total={lv:.4f} v_mse={comps['v_mse']:.4f} "
                    f"v_l1={comps['v_l1']:.4f} x1_l1={comps['x1_l1']:.4f} mf={comps['mf_mse']:.4f} "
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

    # Optional on-the-fly CausalWavehax128 neural vocoder fitting
    wavehax_ckpt_str = str(args.wavehax128_ckpt)
    if int(args.fit_wavehax_steps) > 0 and not wavehax_ckpt_str:
        wh_out = out_dir / "causal_wavehax_128.pt"
        fit_causal_wavehax128(
            utts=utts,
            out_ckpt=wh_out,
            device=device,
            steps=int(args.fit_wavehax_steps),
            batch_size=min(8, max(1, len(utts))),
            lr=1e-3,
            seed=int(args.seed),
            dim=int(args.wavehax_dim),
            n_blocks=int(args.wavehax_blocks),
        )
        wavehax_ckpt_str = str(wh_out)

    # Always evaluate, synthesize WAVs, and export OOF mels from EMA shadow model
    eval_model = ema.module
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
        vocoder_backend=str(args.vocoder_backend),
        wavehax128_ckpt=wavehax_ckpt_str,
        gl_iters=int(args.gl_iters),
        pass_mel_l1=float(args.pass_mel_l1),
        pass_mel_cos=float(args.pass_mel_cos),
        seed=int(args.seed) + 1000,
        speaking_rate=float(args.speaking_rate),
        cfg_scale=float(args.cfg_scale),
        peak_norm=float(args.peak_norm),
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
            vocoder_backend=str(args.vocoder_backend),
            wavehax128_ckpt=wavehax_ckpt_str,
            gl_iters=int(args.gl_iters),
            pass_mel_l1=float(args.pass_mel_l1),
            pass_mel_cos=float(args.pass_mel_cos),
            seed=int(args.seed) + 2000,
            speaking_rate=float(args.speaking_rate),
            cfg_scale=float(args.cfg_scale),
            peak_norm=float(args.peak_norm),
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
        "ema_decay": float(args.ema_decay),
        "warmup_steps": int(args.warmup_steps),
        "min_lr": float(args.min_lr),
        "speaking_rate": float(args.speaking_rate),
        "ode_steps": int(args.ode_steps),
        "solver": str(args.solver),
        "cfg_scale": float(args.cfg_scale),
        "cfg_dropout": float(args.cfg_dropout),
        "meanflow_weight": float(args.meanflow_weight),
        "meanflow_dt": float(args.meanflow_dt),
        "vocoder_backend": eval_report["vocoder_backend"],
        "mean_voc_ms": eval_report["mean_voc_ms"],
        "mean_total_rtf": eval_report["mean_total_rtf"],
        "nfe": eval_report["nfe"],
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
    report_path = out_dir / "overfit_report.json"
    atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
    print(f"[done] Saved ckpt={ckpt_path} report={report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
