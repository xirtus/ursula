#!/usr/bin/env python3
"""
Gate 2 of Moan-Vox Neural V2: VOXFLOW2 — 22-Singer Shallow-Diffusion Conformer
Acoustic & High-Precision Pitch/Vibrato Model (~12.48 MB FP16).

Designed to feed directly into studio-transparent VOXVOC01 (vox_vocos_48k.bin),
fixing all V1 VOXFLOW1 flaws:
  - 6-layer Pre-Norm RoPE Conformer (d_model=256, n_heads=4, ff_dim=768, conv_k=15)
  - Deterministic Prosody Head (df0_st/3.0, log_energy_norm, uv_logit) with delta-F0 velocity loss
  - Deterministic Base-Mel Head with temporal-delta loss
  - 4-block Dilated Shallow-Diffusion Residual Refiner (sigma_ref=0.25, 8-step RK2 Midpoint ODE)
  - clean_studio conditioning scalar (scalars[10]) for -90 dB studio silence floor on all 22 singers
  - Built-in --add-singer fine-tuning CLI mode for adding future voicebanks in one command

Locked Binary Contract (VOXFLOW2, byte-for-byte parity with crates/vox-neural/src/flow2.rs):
  Header (64 bytes, <8s14I):
    magic = b"VOXFLOW2"
    [n_singers, n_phonemes=42, singer_dim=32, ph_dim=32, d_model=256, n_heads=4,
     ff_dim=768, conv_k=15, n_layers=6, ref_ch=192, ref_blocks=4, n_mels=80,
     sample_rate=48000, hop_length=240]
  Weights: Linear/Conv weights & Embeddings in f16 (<f2); biases, LayerNorm w/b,
           and mel_mean/mel_std in f32 (<f4).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import struct
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mel import HOP_LENGTH, N_MELS, SAMPLE_RATE, MelSpectrogram48k  # noqa: E402
from train_flow_acoustic import (  # noqa: E402
    PHONEME_TO_IDX,
    PHONEMES_42,
    discover_corpus as discover_refsynth_corpus,
    read_wav_48k_mono,
)
from train_flow_human import (  # noqa: E402
    HUMAN_CACHE_DIR,
    MODELS_DIR,
    OPEN_MANIFEST_PATH,
    SINGERS_22,
    REFSYNTH_CACHE_DIR,
    TECHNIQUE_TO_CONTROLS,
    discover_human_corpus,
    prepare_all_caches,
    read_wav_resampled_48k_mono,
    VoxFlowNet as VoxFlowV1Net,
)

# =============================================================================
# Locked VOXFLOW2 Architectural Constants
# =============================================================================
MAGIC_V2 = b"VOXFLOW2"
HEADER_FMT = "<8s14I"
HEADER_BYTES = 64
assert struct.calcsize(HEADER_FMT) == HEADER_BYTES

N_SINGERS_DEFAULT = 22
N_PHONEMES = 42
SINGER_DIM = 32
PH_DIM = 32
D_MODEL = 256
N_HEADS = 4
HEAD_DIM = D_MODEL // N_HEADS  # 64
FF_DIM = 768
CONV_K = 15
N_LAYERS = 6
DUR_CH = 128
DUR_BLOCKS = 2
REF_CH = 192
REF_DILATIONS = (1, 2, 4, 1)
REF_BLOCKS = len(REF_DILATIONS)
N_MELS_V2 = 80
T_EMB_DIM = 16
SR = SAMPLE_RATE       # 48000
HOP = HOP_LENGTH       # 240

DUR_IN_DIM = 3 * PH_DIM + SINGER_DIM + 4      # 132
COND_IN_DIM = 3 * PH_DIM + SINGER_DIM + 11    # 139
REF_IN_DIM = N_MELS_V2 + T_EMB_DIM + N_MELS_V2 + D_MODEL + 3  # 435

SIGMA_REF_TRAIN = 0.25
SIGMA_REF_INFER = 0.20
REF_ODE_STEPS = 8
ROPE_THETA = 10000.0
SIL_MEL_FLOOR = -11.512925  # ln(1e-5)
SIL_PH_IDX = PHONEME_TO_IDX["sil"]

SANITY_DIR = Path("/tmp/flow2_sanity")


def expected_voxflow2_bytes(n_singers: int = N_SINGERS_DEFAULT) -> int:
    b = HEADER_BYTES
    b += N_MELS_V2 * 4 * 2                                # mel_mean, mel_std (f32)
    b += n_singers * SINGER_DIM * 2                       # singer_emb (f16)
    b += N_PHONEMES * PH_DIM * 2                          # phoneme_emb (f16)
    # Duration net
    b += DUR_CH * DUR_IN_DIM * 3 * 2 + DUR_CH * 4         # dur_in
    b += DUR_BLOCKS * (DUR_CH * DUR_CH * 3 * 2 + DUR_CH * 4 * 3)  # dur_blocks
    b += 1 * DUR_CH * 1 * 2 + 1 * 4                       # dur_out
    # Conformer input
    b += D_MODEL * COND_IN_DIM * 2 + D_MODEL * 4          # in_proj
    b += D_MODEL * 4 * 2                                  # in_norm
    # 6 Conformer blocks
    per_layer = (
        D_MODEL * 4 * 2                                   # attn_norm
        + (3 * D_MODEL) * D_MODEL * 2 + (3 * D_MODEL) * 4 # qkv_proj
        + D_MODEL * D_MODEL * 2 + D_MODEL * 4             # out_proj
        + D_MODEL * 4 * 2                                 # conv_norm
        + (2 * D_MODEL) * D_MODEL * 2 + (2 * D_MODEL) * 4 # conv_pw1
        + D_MODEL * 1 * CONV_K * 2 + D_MODEL * 4          # conv_dw
        + D_MODEL * 4 * 2                                 # conv_ln
        + D_MODEL * D_MODEL * 2 + D_MODEL * 4             # conv_pw2
        + D_MODEL * 4 * 2                                 # ffn_norm
        + FF_DIM * D_MODEL * 2 + FF_DIM * 4               # ffn_w1
        + D_MODEL * FF_DIM * 2 + D_MODEL * 4              # ffn_w2
    )
    b += N_LAYERS * per_layer
    b += D_MODEL * 4 * 2                                  # enc_norm
    # Deterministic heads
    b += 3 * D_MODEL * 2 + 3 * 4                          # pros_head
    b += N_MELS_V2 * (D_MODEL + 3) * 2 + N_MELS_V2 * 4    # base_mel_head
    # Shallow residual refiner
    b += REF_CH * REF_IN_DIM * 1 * 2 + REF_CH * 4         # ref_in
    b += REF_BLOCKS * (REF_CH * REF_CH * 5 * 2 + REF_CH * 4 * 3)  # ref_blocks
    b += N_MELS_V2 * REF_CH * 1 * 2 + N_MELS_V2 * 4       # ref_out
    return b


# =============================================================================
# Exact RoPE & Sinusoidal Time Embedding
# =============================================================================
def build_rope_cache(seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact RoPE cos/sin tables [1, T, 1, 32] in fp32 (theta = 10000.0)."""
    half = HEAD_DIM // 2  # 32
    idx = torch.arange(half, device=device, dtype=torch.float32)
    inv_freq = ROPE_THETA ** (-2.0 * idx / float(HEAD_DIM))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = pos[:, None] * inv_freq[None, :]  # [T, 32]
    cos = torch.cos(ang)[None, :, None, :]  # [1, T, 1, 32]
    sin = torch.sin(ang)[None, :, None, :]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive pairs (x[..., 2*i], x[..., 2*i+1]) on [B, T, H, 64]."""
    orig_dtype = x.dtype
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    out = torch.stack((y0, y1), dim=-1).flatten(-2)
    return out.to(orig_dtype)


def sinusoidal_time_emb(t: torch.Tensor) -> torch.Tensor:
    """Exact sinusoidal time embedding [B, 16]: sin(2^k*pi*t), cos(2^k*pi*t), k=0..7."""
    ks = torch.arange(T_EMB_DIM // 2, device=t.device, dtype=torch.float32)
    freqs = (2.0 ** ks) * math.pi
    ang = t.float()[:, None] * freqs[None, :]
    out = torch.empty((t.shape[0], T_EMB_DIM), device=t.device, dtype=torch.float32)
    out[:, 0::2] = torch.sin(ang)
    out[:, 1::2] = torch.cos(ang)
    return out


# =============================================================================
# VOXFLOW2 Model Submodules
# =============================================================================
class DurResBlock(nn.Module):
    def __init__(self, ch: int = DUR_CH) -> None:
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(ch, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        y = F.silu(y)
        return x + y


class ConformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        ff_dim: int = FF_DIM,
        conv_k: int = CONV_K,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # 1. RoPE MHA
        self.attn_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # 2. GLU Depthwise Conv Module
        self.conv_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.conv_pw1 = nn.Linear(d_model, 2 * d_model)
        self.conv_dw = nn.Conv1d(
            d_model, d_model, kernel_size=conv_k, padding=conv_k // 2, groups=d_model
        )
        self.conv_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.conv_pw2 = nn.Linear(d_model, d_model)

        # 3. FFN Module
        self.ffn_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn_w1 = nn.Linear(d_model, ff_dim)
        self.ffn_w2 = nn.Linear(ff_dim, d_model)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        use_manual_attn: bool = False,
    ) -> torch.Tensor:
        B, T, D = h.shape

        # 1. RoPE MHA
        x = self.attn_norm(h)
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim), cos, sin).transpose(1, 2)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim), cos, sin).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if use_manual_attn:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v.float()).to(h.dtype)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, T, D)
        h = h + self.out_proj(out)

        # 2. GLU Depthwise Conv Module
        x = self.conv_norm(h)
        a, b = self.conv_pw1(x).chunk(2, dim=-1)
        u = a * torch.sigmoid(b)
        u = self.conv_dw(u.transpose(1, 2)).transpose(1, 2)
        u = F.silu(self.conv_ln(u))
        h = h + self.conv_pw2(u)

        # 3. FFN Module
        x = self.ffn_norm(h)
        x = F.gelu(self.ffn_w1(x), approximate="tanh")
        h = h + self.ffn_w2(x)
        return h


class RefResBlock(nn.Module):
    def __init__(self, ch: int = REF_CH, dilation: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, kernel_size=5, dilation=dilation, padding=2 * dilation)
        self.norm = nn.LayerNorm(ch, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        y = F.silu(y)
        return x + y


class VoxFlow2Conformer(nn.Module):
    def __init__(self, n_singers: int = N_SINGERS_DEFAULT) -> None:
        super().__init__()
        self.n_singers = n_singers

        # 1. Normalization stats
        self.register_buffer("mel_mean", torch.zeros(N_MELS_V2, dtype=torch.float32))
        self.register_buffer("mel_std", torch.ones(N_MELS_V2, dtype=torch.float32))

        # 2-3. Embeddings
        self.singer_emb = nn.Embedding(n_singers, SINGER_DIM)
        self.phoneme_emb = nn.Embedding(N_PHONEMES, PH_DIM)

        # 4-6. Elastic Duration Net
        self.dur_in = nn.Conv1d(DUR_IN_DIM, DUR_CH, kernel_size=3, padding=1)
        self.dur_blocks = nn.ModuleList([DurResBlock(DUR_CH) for _ in range(DUR_BLOCKS)])
        self.dur_out = nn.Conv1d(DUR_CH, 1, kernel_size=1)

        # 7-9. 6-Layer Pre-Norm RoPE Conformer
        self.in_proj = nn.Linear(COND_IN_DIM, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL, eps=1e-5)
        self.layers = nn.ModuleList(
            [ConformerBlock(D_MODEL, N_HEADS, FF_DIM, CONV_K) for _ in range(N_LAYERS)]
        )
        self.enc_norm = nn.LayerNorm(D_MODEL, eps=1e-5)

        # 10-11. Deterministic Prosody & Base-Mel Heads
        self.pros_head = nn.Linear(D_MODEL, 3)
        self.base_mel_head = nn.Linear(D_MODEL + 3, N_MELS_V2)

        # 12-14. Shallow Flow Residual Refiner
        self.ref_in = nn.Conv1d(REF_IN_DIM, REF_CH, kernel_size=1)
        self.ref_blocks = nn.ModuleList([RefResBlock(REF_CH, d) for d in REF_DILATIONS])
        self.ref_out = nn.Conv1d(REF_CH, N_MELS_V2, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.singer_emb.weight, std=0.04)
        nn.init.normal_(self.phoneme_emb.weight, std=0.04)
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
        # Scaled residual projections for stable deep pre-norm Conformer convergence
        res_std = 0.02 / math.sqrt(2.0 * N_LAYERS)
        for layer in self.layers:
            nn.init.trunc_normal_(layer.out_proj.weight, std=res_std)
            nn.init.trunc_normal_(layer.conv_pw2.weight, std=res_std)
            nn.init.trunc_normal_(layer.ffn_w2.weight, std=res_std)
        nn.init.zeros_(self.dur_out.weight)
        nn.init.zeros_(self.dur_out.bias)
        nn.init.normal_(self.pros_head.weight, std=0.01)
        nn.init.zeros_(self.pros_head.bias)
        nn.init.normal_(self.base_mel_head.weight, std=0.01)
        nn.init.zeros_(self.base_mel_head.bias)
        nn.init.normal_(self.ref_out.weight, std=0.005)
        nn.init.zeros_(self.ref_out.bias)

    def predict_duration(
        self,
        singer_id: torch.Tensor,
        prev_ph: torch.Tensor,
        cur_ph: torch.Tensor,
        next_ph: torch.Tensor,
        dur_scalars: torch.Tensor,
        clamp: bool = False,
    ) -> torch.Tensor:
        B, S = cur_ph.shape
        s_e = self.singer_emb(singer_id)[:, None, :].expand(B, S, SINGER_DIM)
        x = torch.cat(
            [
                self.phoneme_emb(prev_ph),
                self.phoneme_emb(cur_ph),
                self.phoneme_emb(next_ph),
                s_e,
                dur_scalars,
            ],
            dim=-1,
        ).transpose(1, 2)  # [B, 132, S]
        h = F.silu(self.dur_in(x))
        for blk in self.dur_blocks:
            h = blk(h)
        out = self.dur_out(h).squeeze(1)
        if clamp:
            out = out.clamp(-0.8, 0.8)
        return out

    def build_frame_feats(
        self,
        singer_id: torch.Tensor,
        prev_ph: torch.Tensor,
        cur_ph: torch.Tensor,
        next_ph: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble [B, T, 139] frame conditioning tensor."""
        B, T = cur_ph.shape
        s_e = self.singer_emb(singer_id)[:, None, :].expand(B, T, SINGER_DIM)
        return torch.cat(
            [
                self.phoneme_emb(prev_ph),
                self.phoneme_emb(cur_ph),
                self.phoneme_emb(next_ph),
                s_e,
                scalars,
            ],
            dim=-1,
        )

    def encode_conformer(
        self,
        frame_feats: torch.Tensor,
        use_manual_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        frame_feats: [B, T, 139]
        Returns:
          enc_h:         [B, T, 256]
          prosody:       [B, T, 3]  ([df0_st/3.0, log_energy_norm, uv_logit])
          base_mel_norm: [B, T, 80]
        """
        T = frame_feats.shape[1]
        cos, sin = build_rope_cache(T, frame_feats.device)
        h = self.in_norm(self.in_proj(frame_feats))
        for layer in self.layers:
            h = layer(h, cos, sin, use_manual_attn=use_manual_attn)
        enc_h = self.enc_norm(h)
        prosody = self.pros_head(enc_h)
        base_mel_norm = self.base_mel_head(torch.cat([enc_h, prosody], dim=-1))
        return enc_h, prosody, base_mel_norm

    def v_ref(
        self,
        r_t: torch.Tensor,
        t: torch.Tensor,
        base_mel_ch: torch.Tensor,
        enc_h_ch: torch.Tensor,
        prosody_ch: torch.Tensor,
    ) -> torch.Tensor:
        """
        Residual velocity field. All spatial tensors are channel-major [B, C, T].
        Input [B, 435, T]: [r_t(80), t_emb(16), base_mel_norm(80), enc_h(256), prosody(3)].
        """
        T = r_t.shape[2]
        t_emb = sinusoidal_time_emb(t).to(r_t.dtype)[:, :, None].expand(-1, -1, T)
        x = torch.cat([r_t, t_emb, base_mel_ch, enc_h_ch, prosody_ch], dim=1)
        h = F.silu(self.ref_in(x))
        for blk in self.ref_blocks:
            h = blk(h)
        return self.ref_out(h)

    @torch.no_grad()
    def sample_from_frame_feats(
        self,
        frame_feats: torch.Tensor,
        x0: Optional[torch.Tensor] = None,
        sigma_infer: float = SIGMA_REF_INFER,
        steps: int = REF_ODE_STEPS,
        use_manual_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-shot forward pass from frame_feats [B, T, 139].
        Returns channel-major:
          mel_refined: [B, 80, T] (denormalized log-mel)
          mel_base:    [B, 80, T] (denormalized base log-mel)
          prosody_ch:  [B, 3, T]  ([df0_st/3.0, log_energy_norm, uv_logit])
        """
        B, T, _ = frame_feats.shape
        enc_h, prosody, base_mel_norm = self.encode_conformer(
            frame_feats, use_manual_attn=use_manual_attn
        )
        enc_h_ch = enc_h.transpose(1, 2).contiguous()
        prosody_ch = prosody.transpose(1, 2).contiguous()
        base_ch = base_mel_norm.transpose(1, 2).contiguous()

        if x0 is not None:
            r = x0.clone()
        elif sigma_infer > 0.0:
            r = torch.randn((B, N_MELS_V2, T), device=frame_feats.device, dtype=frame_feats.dtype) * sigma_infer
        else:
            r = torch.zeros((B, N_MELS_V2, T), device=frame_feats.device, dtype=frame_feats.dtype)

        dt = 1.0 / float(steps)
        for step in range(steps):
            t0 = torch.full((B,), step * dt, device=frame_feats.device, dtype=torch.float32)
            t_mid = torch.full((B,), (step + 0.5) * dt, device=frame_feats.device, dtype=torch.float32)
            v1 = self.v_ref(r, t0, base_ch, enc_h_ch, prosody_ch)
            r_mid = r + (0.5 * dt) * v1
            v2 = self.v_ref(r_mid, t_mid, base_ch, enc_h_ch, prosody_ch)
            r = r + dt * v2

        m_mean = self.mel_mean[None, :, None]
        m_std = self.mel_std[None, :, None]
        mel_base = base_ch * m_std + m_mean
        mel_refined = (base_ch + r) * m_std + m_mean
        return mel_refined, mel_base, prosody_ch

    @torch.no_grad()
    def infer_chunked(
        self,
        singer_id: int,
        prev_ph: np.ndarray,
        cur_ph: np.ndarray,
        next_ph: np.ndarray,
        scalars_11: np.ndarray,
        device: torch.device,
        sigma_infer: float = SIGMA_REF_INFER,
        steps: int = REF_ODE_STEPS,
        chunk_size: int = 512,
        overlap: int = 128,
        seed: int = 12345,
        chunk_batch_size: int = 24,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        In-distribution chunked inference for arbitrary utterance lengths (up to 40,000+ frames).
        For T <= chunk_size, runs a single exact unchunked forward pass.
        Returns numpy arrays: (mel_refined [80, T], mel_base [80, T], prosody [3, T]).
        """
        T = len(cur_ph)
        g = torch.Generator(device=device)
        g.manual_seed(seed)

        if T <= chunk_size:
            sid_t = torch.tensor([singer_id], device=device, dtype=torch.long)
            p_t = torch.from_numpy(prev_ph.astype(np.int64))[None].to(device)
            c_t = torch.from_numpy(cur_ph.astype(np.int64))[None].to(device)
            n_t = torch.from_numpy(next_ph.astype(np.int64))[None].to(device)
            sc_t = torch.from_numpy(scalars_11.astype(np.float32))[None].to(device)
            ff = self.build_frame_feats(sid_t, p_t, c_t, n_t, sc_t)
            x0 = (
                torch.randn((1, N_MELS_V2, T), generator=g, device=device, dtype=torch.float32) * sigma_infer
                if sigma_infer > 0.0
                else torch.zeros((1, N_MELS_V2, T), device=device, dtype=torch.float32)
            )
            m_ref, m_base, pros = self.sample_from_frame_feats(ff, x0=x0, sigma_infer=sigma_infer, steps=steps)
            return m_ref[0].cpu().numpy(), m_base[0].cpu().numpy(), pros[0].cpu().numpy()

        # Overlapping chunks with smooth linear crossfade over overlap region
        stride = chunk_size - overlap
        starts = list(range(0, max(1, T - chunk_size + 1), stride))
        if starts[-1] + chunk_size < T:
            starts.append(T - chunk_size)

        # Pre-generate deterministic full-utterance x0 so chunk seams share identical noise!
        if sigma_infer > 0.0:
            x0_full = torch.randn((N_MELS_V2, T), generator=g, device=device, dtype=torch.float32) * sigma_infer
        else:
            x0_full = torch.zeros((N_MELS_V2, T), device=device, dtype=torch.float32)

        mel_ref_acc = np.zeros((N_MELS_V2, T), dtype=np.float64)
        mel_base_acc = np.zeros((N_MELS_V2, T), dtype=np.float64)
        pros_acc = np.zeros((3, T), dtype=np.float64)
        w_acc = np.zeros(T, dtype=np.float64)

        fade_in = np.linspace(0.0, 1.0, overlap + 2, dtype=np.float64)[1:-1]
        fade_out = fade_in[::-1]

        for b0 in range(0, len(starts), chunk_batch_size):
            batch_starts = starts[b0 : b0 + chunk_batch_size]
            B = len(batch_starts)
            p_arr = np.stack([prev_ph[s : s + chunk_size] for s in batch_starts], axis=0).astype(np.int64)
            c_arr = np.stack([cur_ph[s : s + chunk_size] for s in batch_starts], axis=0).astype(np.int64)
            n_arr = np.stack([next_ph[s : s + chunk_size] for s in batch_starts], axis=0).astype(np.int64)
            sc_arr = np.stack([scalars_11[s : s + chunk_size] for s in batch_starts], axis=0).astype(np.float32)

            sid_t = torch.full((B,), singer_id, device=device, dtype=torch.long)
            ff = self.build_frame_feats(
                sid_t,
                torch.from_numpy(p_arr).to(device),
                torch.from_numpy(c_arr).to(device),
                torch.from_numpy(n_arr).to(device),
                torch.from_numpy(sc_arr).to(device),
            )
            x0_b = torch.stack([x0_full[:, s : s + chunk_size] for s in batch_starts], dim=0)
            m_ref_b, m_base_b, pros_b = self.sample_from_frame_feats(
                ff, x0=x0_b, sigma_infer=sigma_infer, steps=steps
            )
            m_ref_np = m_ref_b.cpu().numpy()
            m_base_np = m_base_b.cpu().numpy()
            pros_np = pros_b.cpu().numpy()

            for i, s in enumerate(batch_starts):
                idx_global = b0 + i
                w = np.ones(chunk_size, dtype=np.float64)
                if idx_global > 0:
                    w[:overlap] = fade_in
                if idx_global < len(starts) - 1:
                    w[-overlap:] = fade_out
                mel_ref_acc[:, s : s + chunk_size] += m_ref_np[i] * w[None, :]
                mel_base_acc[:, s : s + chunk_size] += m_base_np[i] * w[None, :]
                pros_acc[:, s : s + chunk_size] += pros_np[i] * w[None, :]
                w_acc[s : s + chunk_size] += w

        inv_w = 1.0 / np.maximum(w_acc, 1e-8)
        return (
            (mel_ref_acc * inv_w[None, :]).astype(np.float32),
            (mel_base_acc * inv_w[None, :]).astype(np.float32),
            (pros_acc * inv_w[None, :]).astype(np.float32),
        )


# =============================================================================
# Binary Export (VOXFLOW2) & Pure-NumPy FP16 Roundtrip Verification
# =============================================================================
def _w_f16(t: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f2")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite f16 tensor of shape {arr.shape}")
    return arr.tobytes()


def _w_f32(t: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite f32 tensor of shape {arr.shape}")
    return arr.tobytes()


def export_voxflow2_bin(model: VoxFlow2Conformer, out_path: Path) -> int:
    """Export VOXFLOW2 binary matching exact sequential contract."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += struct.pack(
        HEADER_FMT,
        MAGIC_V2,
        model.n_singers,
        N_PHONEMES,
        SINGER_DIM,
        PH_DIM,
        D_MODEL,
        N_HEADS,
        FF_DIM,
        CONV_K,
        N_LAYERS,
        REF_CH,
        REF_BLOCKS,
        N_MELS_V2,
        SR,
        HOP,
    )
    assert len(buf) == HEADER_BYTES

    # 1. Stats & Embeddings
    mel_std_clamped = torch.clamp(model.mel_std, min=1e-5)
    buf += _w_f32(model.mel_mean)
    buf += _w_f32(mel_std_clamped)
    buf += _w_f16(model.singer_emb.weight)
    buf += _w_f16(model.phoneme_emb.weight)

    # 4-6. Elastic Duration Net
    buf += _w_f16(model.dur_in.weight)
    buf += _w_f32(model.dur_in.bias)
    for blk in model.dur_blocks:
        buf += _w_f16(blk.conv.weight)
        buf += _w_f32(blk.conv.bias)
        buf += _w_f32(blk.norm.weight)
        buf += _w_f32(blk.norm.bias)
    buf += _w_f16(model.dur_out.weight)
    buf += _w_f32(model.dur_out.bias)

    # 7-9. 6-Layer Pre-Norm RoPE Conformer
    buf += _w_f16(model.in_proj.weight)
    buf += _w_f32(model.in_proj.bias)
    buf += _w_f32(model.in_norm.weight)
    buf += _w_f32(model.in_norm.bias)

    for layer in model.layers:
        buf += _w_f32(layer.attn_norm.weight)
        buf += _w_f32(layer.attn_norm.bias)
        buf += _w_f16(layer.qkv_proj.weight)
        buf += _w_f32(layer.qkv_proj.bias)
        buf += _w_f16(layer.out_proj.weight)
        buf += _w_f32(layer.out_proj.bias)

        buf += _w_f32(layer.conv_norm.weight)
        buf += _w_f32(layer.conv_norm.bias)
        buf += _w_f16(layer.conv_pw1.weight)
        buf += _w_f32(layer.conv_pw1.bias)
        buf += _w_f16(layer.conv_dw.weight)
        buf += _w_f32(layer.conv_dw.bias)
        buf += _w_f32(layer.conv_ln.weight)
        buf += _w_f32(layer.conv_ln.bias)
        buf += _w_f16(layer.conv_pw2.weight)
        buf += _w_f32(layer.conv_pw2.bias)

        buf += _w_f32(layer.ffn_norm.weight)
        buf += _w_f32(layer.ffn_norm.bias)
        buf += _w_f16(layer.ffn_w1.weight)
        buf += _w_f32(layer.ffn_w1.bias)
        buf += _w_f16(layer.ffn_w2.weight)
        buf += _w_f32(layer.ffn_w2.bias)

    buf += _w_f32(model.enc_norm.weight)
    buf += _w_f32(model.enc_norm.bias)

    # 10-11. Deterministic Prosody & Base-Mel Heads
    buf += _w_f16(model.pros_head.weight)
    buf += _w_f32(model.pros_head.bias)
    buf += _w_f16(model.base_mel_head.weight)
    buf += _w_f32(model.base_mel_head.bias)

    # 12-14. Shallow Flow Residual Refiner
    buf += _w_f16(model.ref_in.weight)
    buf += _w_f32(model.ref_in.bias)
    for blk in model.ref_blocks:
        buf += _w_f16(blk.conv.weight)
        buf += _w_f32(blk.conv.bias)
        buf += _w_f32(blk.norm.weight)
        buf += _w_f32(blk.norm.bias)
    buf += _w_f16(model.ref_out.weight)
    buf += _w_f32(model.ref_out.bias)

    exp_bytes = expected_voxflow2_bytes(model.n_singers)
    assert len(buf) == exp_bytes, f"VOXFLOW2 size mismatch: {len(buf)} vs {exp_bytes}"
    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(bytes(buf))
    tmp.replace(out_path)
    return len(buf)


def load_voxflow2_bin_numpy(bin_path: Path) -> Dict[str, Any]:
    """Pure-NumPy reader of VOXFLOW2 binary, verifying exact byte count and finiteness."""
    raw = bin_path.read_bytes()
    header = struct.unpack_from(HEADER_FMT, raw, 0)
    magic = header[0]
    (
        n_singers, n_phonemes, singer_dim, ph_dim, d_model, n_heads,
        ff_dim, conv_k, n_layers, ref_ch, ref_blocks, n_mels, sr, hop,
    ) = header[1:]
    assert magic == MAGIC_V2, f"Bad magic: {magic!r}"
    assert (n_phonemes, singer_dim, ph_dim, d_model, n_heads, ff_dim, conv_k, n_layers, ref_ch, ref_blocks, n_mels, sr, hop) == (
        N_PHONEMES, SINGER_DIM, PH_DIM, D_MODEL, N_HEADS, FF_DIM, CONV_K, N_LAYERS, REF_CH, REF_BLOCKS, N_MELS_V2, SR, HOP
    ), f"Unexpected VOXFLOW2 header: {header[1:]}"
    exp_bytes = expected_voxflow2_bytes(n_singers)
    assert len(raw) == exp_bytes, f"Expected {exp_bytes} bytes, got {len(raw)}"

    pos = HEADER_BYTES

    def rf16(shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal pos
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f2", count=n, offset=pos).reshape(shape).astype(np.float32)
        pos += n * 2
        assert np.isfinite(arr).all()
        return arr

    def rf32(shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal pos
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f4", count=n, offset=pos).reshape(shape).copy()
        pos += n * 4
        assert np.isfinite(arr).all()
        return arr

    w: Dict[str, Any] = {"n_singers": n_singers, "file_bytes": len(raw)}
    w["mel_mean"] = rf32((n_mels,))
    w["mel_std"] = rf32((n_mels,))
    w["singer_emb"] = rf16((n_singers, singer_dim))
    w["phoneme_emb"] = rf16((n_phonemes, ph_dim))

    w["dur_in"] = (rf16((DUR_CH, DUR_IN_DIM, 3)), rf32((DUR_CH,)))
    w["dur_blocks"] = [
        (rf16((DUR_CH, DUR_CH, 3)), rf32((DUR_CH,)), rf32((DUR_CH,)), rf32((DUR_CH,)))
        for _ in range(DUR_BLOCKS)
    ]
    w["dur_out"] = (rf16((1, DUR_CH, 1)), rf32((1,)))

    w["in_proj"] = (rf16((d_model, COND_IN_DIM)), rf32((d_model,)))
    w["in_norm"] = (rf32((d_model,)), rf32((d_model,)))

    layers = []
    for _ in range(n_layers):
        layers.append({
            "attn_norm": (rf32((d_model,)), rf32((d_model,))),
            "qkv_proj": (rf16((3 * d_model, d_model)), rf32((3 * d_model,))),
            "out_proj": (rf16((d_model, d_model)), rf32((d_model,))),
            "conv_norm": (rf32((d_model,)), rf32((d_model,))),
            "conv_pw1": (rf16((2 * d_model, d_model)), rf32((2 * d_model,))),
            "conv_dw": (rf16((d_model, 1, conv_k)), rf32((d_model,))),
            "conv_ln": (rf32((d_model,)), rf32((d_model,))),
            "conv_pw2": (rf16((d_model, d_model)), rf32((d_model,))),
            "ffn_norm": (rf32((d_model,)), rf32((d_model,))),
            "ffn_w1": (rf16((ff_dim, d_model)), rf32((ff_dim,))),
            "ffn_w2": (rf16((d_model, ff_dim)), rf32((d_model,))),
        })
    w["layers"] = layers
    w["enc_norm"] = (rf32((d_model,)), rf32((d_model,)))

    w["pros_head"] = (rf16((3, d_model)), rf32((3,)))
    w["base_mel_head"] = (rf16((n_mels, d_model + 3)), rf32((n_mels,)))

    w["ref_in"] = (rf16((ref_ch, REF_IN_DIM, 1)), rf32((ref_ch,)))
    w["ref_blocks"] = [
        (rf16((ref_ch, ref_ch, 5)), rf32((ref_ch,)), rf32((ref_ch,)), rf32((ref_ch,)))
        for _ in range(ref_blocks)
    ]
    w["ref_out"] = (rf16((n_mels, ref_ch, 1)), rf32((n_mels,)))

    assert pos == len(raw), f"Unconsumed bytes: pos={pos} vs len={len(raw)}"
    return w


def run_voxflow2_numpy(
    w: Dict[str, Any],
    frame_feats_ch: np.ndarray,
    x0: np.ndarray,
    dur_in_ch: Optional[np.ndarray] = None,
    steps: int = REF_ODE_STEPS,
) -> Dict[str, np.ndarray]:
    """
    Pure-NumPy forward pass of VOXFLOW2 (zero PyTorch ops).
    frame_feats_ch: [139, T] f32
    x0:             [80, T] f32
    dur_in_ch:      optional [132, S] f32
    """
    def silu(x: np.ndarray) -> np.ndarray:
        return (x / (np.float32(1.0) + np.exp(-x))).astype(np.float32)

    def sigmoid(x: np.ndarray) -> np.ndarray:
        return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))).astype(np.float32)

    def gelu_tanh(x: np.ndarray) -> np.ndarray:
        c = np.float32(math.sqrt(2.0 / math.pi))
        return (np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * (x ** 3))))).astype(np.float32)

    def ln_last(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        m = x.mean(axis=-1, keepdims=True)
        v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
        return (((x - m) / np.sqrt(v + np.float32(eps))) * g + b).astype(np.float32)

    def ln_ch(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        m = x.mean(axis=0, keepdims=True)
        v = ((x - m) ** 2).mean(axis=0, keepdims=True)
        return (((x - m) / np.sqrt(v + np.float32(eps))) * g[:, None] + b[:, None]).astype(np.float32)

    def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
        return (x @ weight.T + bias).astype(np.float32)

    def conv1d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int = 1, pad: int = 0) -> np.ndarray:
        C_in, T_len = x.shape
        C_out, _, K = weight.shape
        if K == 1 and pad == 0:
            return (weight[:, :, 0] @ x + bias[:, None]).astype(np.float32)
        xp = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
        cols = np.concatenate([xp[:, k * dilation : k * dilation + T_len] for k in range(K)], axis=0)
        w2 = weight.transpose(0, 2, 1).reshape(C_out, C_in * K)
        return (w2 @ cols + bias[:, None]).astype(np.float32)

    def dw_conv1d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, pad: int) -> np.ndarray:
        # x: [C, T], weight: [C, 1, K]
        C, T_len = x.shape
        K = weight.shape[2]
        xp = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
        out = np.zeros((C, T_len), dtype=np.float32)
        for k in range(K):
            out += weight[:, 0, k][:, None] * xp[:, k : k + T_len]
        return (out + bias[:, None]).astype(np.float32)

    def t_emb_np(t_scalar: float, T_len: int) -> np.ndarray:
        ks = np.arange(T_EMB_DIM // 2, dtype=np.float32)
        ang = np.float32(t_scalar) * (np.float32(2.0) ** ks) * np.float32(np.pi)
        v = np.empty(T_EMB_DIM, dtype=np.float32)
        v[0::2] = np.sin(ang)
        v[1::2] = np.cos(ang)
        return np.repeat(v[:, None], T_len, axis=1)

    res: Dict[str, np.ndarray] = {}

    if dur_in_ch is not None:
        h_d = silu(conv1d(dur_in_ch, w["dur_in"][0], w["dur_in"][1], dilation=1, pad=1))
        for cw, cb, nw, nb in w["dur_blocks"]:
            h_d = h_d + silu(ln_ch(conv1d(h_d, cw, cb, dilation=1, pad=1), nw, nb))
        res["dur"] = np.clip(conv1d(h_d, w["dur_out"][0], w["dur_out"][1])[0], -0.8, 0.8)

    T = frame_feats_ch.shape[1]
    h = ln_last(linear(frame_feats_ch.T, w["in_proj"][0], w["in_proj"][1]), w["in_norm"][0], w["in_norm"][1])

    # Precompute RoPE tables [T, 1, 32]
    idx = np.arange(HEAD_DIM // 2, dtype=np.float32)
    inv_freq = np.float32(ROPE_THETA) ** (-2.0 * idx / np.float32(HEAD_DIM))
    ang = np.arange(T, dtype=np.float32)[:, None] * inv_freq[None, :]
    cos = np.cos(ang)[:, None, :]
    sin = np.sin(ang)[:, None, :]

    def rope(arr: np.ndarray) -> np.ndarray:
        # arr: [T, H, 64]
        x0 = arr[..., 0::2]
        x1 = arr[..., 1::2]
        out = np.empty_like(arr)
        out[..., 0::2] = x0 * cos - x1 * sin
        out[..., 1::2] = x0 * sin + x1 * cos
        return out

    scale = np.float32(1.0 / math.sqrt(HEAD_DIM))
    for ly in w["layers"]:
        # 1. RoPE MHA
        x = ln_last(h, ly["attn_norm"][0], ly["attn_norm"][1])
        qkv = linear(x, ly["qkv_proj"][0], ly["qkv_proj"][1])
        q = rope(qkv[:, :D_MODEL].reshape(T, N_HEADS, HEAD_DIM)).transpose(1, 0, 2)      # [H, T, 64]
        k = rope(qkv[:, D_MODEL : 2 * D_MODEL].reshape(T, N_HEADS, HEAD_DIM)).transpose(1, 0, 2)
        v = qkv[:, 2 * D_MODEL :].reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
        scores = np.matmul(q, k.transpose(0, 2, 1)) * scale
        scores = scores - scores.max(axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn = attn / attn.sum(axis=-1, keepdims=True)
        ctx = np.matmul(attn, v).transpose(1, 0, 2).reshape(T, D_MODEL)
        h = h + linear(ctx, ly["out_proj"][0], ly["out_proj"][1])

        # 2. GLU Depthwise Conv
        x = ln_last(h, ly["conv_norm"][0], ly["conv_norm"][1])
        pw1 = linear(x, ly["conv_pw1"][0], ly["conv_pw1"][1])
        u = pw1[:, :D_MODEL] * sigmoid(pw1[:, D_MODEL:])
        u = dw_conv1d(u.T, ly["conv_dw"][0], ly["conv_dw"][1], pad=CONV_K // 2).T
        u = silu(ln_last(u, ly["conv_ln"][0], ly["conv_ln"][1]))
        h = h + linear(u, ly["conv_pw2"][0], ly["conv_pw2"][1])

        # 3. FFN
        x = ln_last(h, ly["ffn_norm"][0], ly["ffn_norm"][1])
        x = gelu_tanh(linear(x, ly["ffn_w1"][0], ly["ffn_w1"][1]))
        h = h + linear(x, ly["ffn_w2"][0], ly["ffn_w2"][1])

    enc_h = ln_last(h, w["enc_norm"][0], w["enc_norm"][1])                 # [T, 256]
    pros = linear(enc_h, w["pros_head"][0], w["pros_head"][1])             # [T, 3]
    base_norm = linear(np.concatenate([enc_h, pros], axis=-1), w["base_mel_head"][0], w["base_mel_head"][1])

    enc_h_ch = enc_h.T
    pros_ch = pros.T
    base_ch = base_norm.T

    def v_ref_np(r_cur: np.ndarray, t_val: float) -> np.ndarray:
        te = t_emb_np(t_val, T)
        inp = np.concatenate([r_cur, te, base_ch, enc_h_ch, pros_ch], axis=0)
        hr = silu(conv1d(inp, w["ref_in"][0], w["ref_in"][1]))
        for d, (cw, cb, nw, nb) in zip(REF_DILATIONS, w["ref_blocks"]):
            hr = hr + silu(ln_ch(conv1d(hr, cw, cb, dilation=d, pad=2 * d), nw, nb))
        return conv1d(hr, w["ref_out"][0], w["ref_out"][1])

    r = x0.copy().astype(np.float32)
    dt = np.float32(1.0 / float(steps))
    for step in range(steps):
        t0 = step / float(steps)
        t_mid = (step + 0.5) / float(steps)
        v1 = v_ref_np(r, t0)
        r_mid = r + np.float32(0.5) * dt * v1
        v2 = v_ref_np(r_mid, t_mid)
        r = r + dt * v2

    mel_base = (base_ch * w["mel_std"][:, None] + w["mel_mean"][:, None]).astype(np.float32)
    mel_ref = ((base_ch + r) * w["mel_std"][:, None] + w["mel_mean"][:, None]).astype(np.float32)

    res["prosody"] = pros_ch.astype(np.float32)
    res["mel_base"] = mel_base
    res["mel_out"] = mel_ref
    return res


def quantize_model_f16_cpu(model: VoxFlow2Conformer) -> VoxFlow2Conformer:
    """Create a CPU copy of model with exact f16-roundtripped weights (matching exported binary)."""
    m = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        m.mel_std.clamp_(min=1e-5)
        m.singer_emb.weight.copy_(m.singer_emb.weight.half().float())
        m.phoneme_emb.weight.copy_(m.phoneme_emb.weight.half().float())
        for mod in m.modules():
            if isinstance(mod, (nn.Linear, nn.Conv1d)):
                mod.weight.copy_(mod.weight.half().float())
    return m


def verify_voxflow2_roundtrip(bin_path: Path, torch_model: VoxFlow2Conformer) -> Dict[str, Any]:
    """Verify exact byte count, finite weights, and <1e-3 FP16 roundtrip parity (NumPy vs PyTorch)."""
    w = load_voxflow2_bin_numpy(bin_path)
    m_f32 = copy.deepcopy(torch_model).cpu().eval()
    m_q = quantize_model_f16_cpu(torch_model)

    rng = np.random.default_rng(2026)
    test_singers = [0, 1, 12, min(20, w["n_singers"] - 1), w["n_singers"] - 1]
    test_singers = sorted(set(test_singers))

    max_dur_f16 = 0.0
    max_pros_f16 = 0.0
    max_mel_f16 = 0.0
    max_mel_f32 = 0.0
    mel_mae_f16_list = []
    mel_mae_f32_list = []

    for s_id in test_singers:
        S, T = 16, 48
        d_prev = rng.integers(0, N_PHONEMES, size=S)
        d_cur = rng.integers(0, N_PHONEMES, size=S)
        d_next = rng.integers(0, N_PHONEMES, size=S)
        d_sc = rng.uniform(-1.0, 1.0, size=(S, 4)).astype(np.float32)

        f_prev = rng.integers(0, N_PHONEMES, size=T)
        f_cur = rng.integers(0, N_PHONEMES, size=T)
        f_next = rng.integers(0, N_PHONEMES, size=T)
        f_sc = rng.uniform(-0.5, 0.5, size=(T, 11)).astype(np.float32)
        f_sc[:, 1] = 1.0
        f_sc[:, 10] = 1.0 if s_id < 8 else 0.0
        x0 = (rng.standard_normal((N_MELS_V2, T)) * SIGMA_REF_INFER).astype(np.float32)

        s_vec = w["singer_emb"][s_id]
        dur_in_ch = np.concatenate(
            [
                w["phoneme_emb"][d_prev],
                w["phoneme_emb"][d_cur],
                w["phoneme_emb"][d_next],
                np.repeat(s_vec[None, :], S, axis=0),
                d_sc,
            ],
            axis=1,
        ).T
        ff_ch = np.concatenate(
            [
                w["phoneme_emb"][f_prev],
                w["phoneme_emb"][f_cur],
                w["phoneme_emb"][f_next],
                np.repeat(s_vec[None, :], T, axis=0),
                f_sc,
            ],
            axis=1,
        ).T

        np_out = run_voxflow2_numpy(w, ff_ch, x0, dur_in_ch=dur_in_ch, steps=REF_ODE_STEPS)

        def run_pt(m: VoxFlow2Conformer):
            with torch.no_grad():
                sid = torch.tensor([s_id], dtype=torch.long)
                dur_t = m.predict_duration(
                    sid,
                    torch.from_numpy(d_prev)[None],
                    torch.from_numpy(d_cur)[None],
                    torch.from_numpy(d_next)[None],
                    torch.from_numpy(d_sc)[None],
                    clamp=True,
                )[0].numpy()
                ff_t = m.build_frame_feats(
                    sid,
                    torch.from_numpy(f_prev)[None],
                    torch.from_numpy(f_cur)[None],
                    torch.from_numpy(f_next)[None],
                    torch.from_numpy(f_sc)[None],
                )
                mel_r, _, pros_t = m.sample_from_frame_feats(
                    ff_t, x0=torch.from_numpy(x0)[None], steps=REF_ODE_STEPS, use_manual_attn=True
                )
                return dur_t, pros_t[0].numpy(), mel_r[0].numpy()

        dur_q, pros_q, mel_q = run_pt(m_q)
        _, _, mel_f32 = run_pt(m_f32)

        max_dur_f16 = max(max_dur_f16, float(np.max(np.abs(np_out["dur"] - dur_q))))
        max_pros_f16 = max(max_pros_f16, float(np.max(np.abs(np_out["prosody"] - pros_q))))
        max_mel_f16 = max(max_mel_f16, float(np.max(np.abs(np_out["mel_out"] - mel_q))))
        mel_mae_f16_list.append(float(np.mean(np.abs(np_out["mel_out"] - mel_q))))
        max_mel_f32 = max(max_mel_f32, float(np.max(np.abs(np_out["mel_out"] - mel_f32))))
        mel_mae_f32_list.append(float(np.mean(np.abs(np_out["mel_out"] - mel_f32))))

    res = {
        "file_bytes": w["file_bytes"],
        "expected_bytes": expected_voxflow2_bytes(w["n_singers"]),
        "n_singers": w["n_singers"],
        "tested_singers": test_singers,
        "dur_max_diff_vs_f16_torch": max_dur_f16,
        "pros_max_diff_vs_f16_torch": max_pros_f16,
        "mel_max_diff_vs_f16_torch": max_mel_f16,
        "mel_mae_vs_f16_torch": float(np.mean(mel_mae_f16_list)),
        "mel_max_diff_vs_f32_torch": max_mel_f32,
        "mel_mae_vs_f32_torch": float(np.mean(mel_mae_f32_list)),
        "passed_1e3_gate": (max_dur_f16 < 1e-3 and max_pros_f16 < 1e-3 and max_mel_f16 < 1e-3),
    }
    assert res["passed_1e3_gate"], f"FP16 roundtrip parity failed: {res}"
    return res


# =============================================================================
# Stratified 50% Ref Synth / 50% Real-Human Batcher with Clean-Studio Conditioning
# =============================================================================
def _erode_bool_1d(mask: np.ndarray, radius: int = 6) -> np.ndarray:
    """Keep True only where all neighbors within [-radius, +radius] are True."""
    if radius <= 0 or not mask.any():
        return mask.copy()
    k = 2 * radius + 1
    c = np.convolve(mask.astype(np.int32), np.ones(k, dtype=np.int32), mode="same")
    return c == k


class Flow2StratifiedBatcher:
    """
    Samples 50% Ref Synth (singers 0..7) / 50% Real Human (25% NUS-48E 8..19 + 25% GTSinger 20..21).
    Populates 11th scalar `clean_studio`:
      - Ref Synth: clean_studio=1.0, lightly clean-gating target sil frames with rms < 1e-4 (en <= -2.45)
      - Real Human: 75% raw (clean_studio=0.0); 25% clean-studio silence augmentation (clean_studio=1.0,
        gating only strictly eroded pure-room-silence `sil` spans so clean_studio disentangles cleanly!)
    """

    def __init__(
        self,
        items: List[Dict],
        crop_frames: int = 384,
        max_dur_len: int = 64,
        seed: int = 42,
        human_clean_aug_prob: float = 0.25,
    ) -> None:
        self.items = items
        self.crop_frames = crop_frames
        self.max_dur_len = max_dur_len
        self.rng = np.random.default_rng(seed)
        self.human_clean_aug_prob = human_clean_aug_prob

        self.by_singer: Dict[int, List[int]] = defaultdict(list)
        self.by_singer_probs: Dict[int, np.ndarray] = {}
        self.gt_by_singer_tech: Dict[int, Dict[str, List[int]]] = {20: defaultdict(list), 21: defaultdict(list)}
        self.active_indices: List[np.ndarray] = []

        for idx, it in enumerate(items):
            s = int(it["singer_id"])
            self.by_singer[s].append(idx)
            if s in (20, 21):
                self.gt_by_singer_tech[s][it.get("_technique", "Control_Group")].append(idx)
            act = np.where(it["scalars"][:, 1] > 0.5)[0]
            self.active_indices.append(act)

        for s, idxs in self.by_singer.items():
            lens = np.array([items[i]["mel"].shape[1] for i in idxs], dtype=np.float64)
            w = np.sqrt(np.maximum(lens, 1.0))
            self.by_singer_probs[s] = w / w.sum()

        self.refsynth_singers = sorted([s for s in self.by_singer if s < 8])
        self.nus_singers = sorted([s for s in self.by_singer if 8 <= s < 20])
        self.gt_singers = sorted([s for s in self.by_singer if s in (20, 21)])
        self.gt_techs = {s: sorted(self.gt_by_singer_tech[s].keys()) for s in self.gt_singers}

    def _pick_item(self) -> Tuple[int, int]:
        u = self.rng.random()
        if u < 0.50:
            # 50% Ref Synth
            s = self.refsynth_singers[int(self.rng.integers(0, len(self.refsynth_singers)))]
            idx = int(self.rng.choice(self.by_singer[s], p=self.by_singer_probs[s]))
        elif u < 0.75:
            # 25% Real Human NUS-48E
            s = self.nus_singers[int(self.rng.integers(0, len(self.nus_singers)))]
            idx = int(self.rng.choice(self.by_singer[s], p=self.by_singer_probs[s]))
        else:
            # 25% Real Human GTSinger (uniform across techniques)
            s = self.gt_singers[int(self.rng.integers(0, len(self.gt_singers)))]
            techs = self.gt_techs[s]
            tech = techs[int(self.rng.integers(0, len(techs)))]
            cands = self.gt_by_singer_tech[s][tech]
            idx = int(cands[int(self.rng.integers(0, len(cands)))])
        return s, idx

    def sample_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        T = self.crop_frames
        S_max = self.max_dur_len

        singer_ids = np.zeros(batch_size, dtype=np.int64)
        prev_ph = np.zeros((batch_size, T), dtype=np.int64)
        cur_ph = np.zeros((batch_size, T), dtype=np.int64)
        next_ph = np.zeros((batch_size, T), dtype=np.int64)
        scalars = np.zeros((batch_size, T, 11), dtype=np.float32)
        prosody = np.zeros((batch_size, 3, T), dtype=np.float32)
        mel = np.zeros((batch_size, N_MELS_V2, T), dtype=np.float32)

        dur_prev = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_cur = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_next = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_sc = np.zeros((batch_size, S_max, 4), dtype=np.float32)
        dur_tgt = np.zeros((batch_size, S_max), dtype=np.float32)
        dur_mask = np.zeros((batch_size, S_max), dtype=np.float32)

        for b in range(batch_size):
            s, idx = self._pick_item()
            it = self.items[idx]
            L = it["mel"].shape[1]
            singer_ids[b] = s

            if L <= T:
                st = 0
                ln = L
            else:
                act = self.active_indices[idx]
                if len(act) > 0 and self.rng.random() < 0.88:
                    center = int(act[self.rng.integers(0, len(act))])
                    offset = int(self.rng.integers(0, T))
                    st = int(np.clip(center - offset, 0, L - T))
                else:
                    st = int(self.rng.integers(0, L - T + 1))
                ln = T

            p_sl = it["prev_ph"][st : st + ln]
            c_sl = it["cur_ph"][st : st + ln]
            n_sl = it["next_ph"][st : st + ln]
            sc_sl = it["scalars"][st : st + ln]
            pr_sl = it["prosody"][:, st : st + ln].copy()
            me_sl = it["mel"][:, st : st + ln].copy()

            is_refsynth = s < 8
            if is_refsynth:
                clean_val = 1.0
                # Lightly clean-gate target silence frames on Ref Synth where cur_ph == sil and rms < 1e-4
                sil_gate = (c_sl == SIL_PH_IDX) & (pr_sl[1] <= -2.45)
                if sil_gate.any():
                    me_sl[:, sil_gate] = SIL_MEL_FLOOR
                    pr_sl[1, sil_gate] = -2.5
            else:
                if self.rng.random() < self.human_clean_aug_prob:
                    clean_val = 1.0
                    # Only gate strictly interior pure-silence spans (eroded 6 frames = 30ms) below -48 dB
                    pure_sil = _erode_bool_1d(c_sl == SIL_PH_IDX, radius=6) & (pr_sl[2] < 0.0) & (pr_sl[1] < -0.9)
                    if pure_sil.any():
                        me_sl[:, pure_sil] = SIL_MEL_FLOOR
                        pr_sl[1, pure_sil] = -2.5
                else:
                    clean_val = 0.0

            prev_ph[b, :ln] = p_sl
            cur_ph[b, :ln] = c_sl
            next_ph[b, :ln] = n_sl
            scalars[b, :ln, :10] = sc_sl
            scalars[b, :ln, 10] = clean_val
            prosody[b, :, :ln] = pr_sl
            mel[b, :, :ln] = me_sl

            if ln < T:
                scalars[b, ln:, 10] = clean_val
                mel[b, :, ln:] = SIL_MEL_FLOOR
                prosody[b, 1, ln:] = -2.5
                prosody[b, 2, ln:] = -1.0

            n_seg = len(it["dur_cur_ph"])
            if n_seg > 0:
                if n_seg <= S_max:
                    ds, dl = 0, n_seg
                else:
                    ds = int(self.rng.integers(0, n_seg - S_max + 1))
                    dl = S_max
                dur_prev[b, :dl] = it["dur_prev_ph"][ds : ds + dl]
                dur_cur[b, :dl] = it["dur_cur_ph"][ds : ds + dl]
                dur_next[b, :dl] = it["dur_next_ph"][ds : ds + dl]
                dur_sc[b, :dl] = it["dur_scalars"][ds : ds + dl]
                dur_tgt[b, :dl] = it["dur_target"][ds : ds + dl]
                dur_mask[b, :dl] = 1.0

        return {
            "singer_id": torch.from_numpy(singer_ids),
            "prev_ph": torch.from_numpy(prev_ph),
            "cur_ph": torch.from_numpy(cur_ph),
            "next_ph": torch.from_numpy(next_ph),
            "scalars": torch.from_numpy(scalars),
            "prosody": torch.from_numpy(prosody),
            "mel": torch.from_numpy(mel),
            "dur_prev_ph": torch.from_numpy(dur_prev),
            "dur_cur_ph": torch.from_numpy(dur_cur),
            "dur_next_ph": torch.from_numpy(dur_next),
            "dur_scalars": torch.from_numpy(dur_sc),
            "dur_target": torch.from_numpy(dur_tgt),
            "dur_mask": torch.from_numpy(dur_mask),
        }


# =============================================================================
# Multi-Split Validation (Base vs Refined sigma=0.0 vs Refined sigma=0.20)
# =============================================================================
def make_scalars_11(scalars_10: np.ndarray, clean_studio: float) -> np.ndarray:
    T = scalars_10.shape[0]
    out = np.empty((T, 11), dtype=np.float32)
    out[:, :10] = scalars_10
    out[:, 10] = clean_studio
    return out


@torch.no_grad()
def evaluate_flow2_splits(
    model: VoxFlow2Conformer,
    val_items: List[Dict],
    device: torch.device,
    sigma_infer: float = SIGMA_REF_INFER,
    compare_modes: bool = False,
    seed: int = 12345,
) -> Dict[str, Any]:
    """
    Evaluate all 36 held-out validation files across Ref Synth, NUS-48E, GTSinger, Human Combined, Overall.
    Always tracks both base_mel and refined_mel (at sigma_infer), plus HF-Mel (bins 55..80),
    F0 cents MAE, UV accuracy %, energy dB MAE, and duration log MAE.
    When compare_modes=True, also runs sigma=0.0 deterministic refiner for base vs sigma=0.0 vs sigma=0.20 table!
    """
    model.eval()

    def _empty_acc() -> Dict[str, float]:
        return {
            "n_files": 0,
            "total_frames": 0,
            "active_frames": 0,
            "base_mel_l1_sum": 0.0,
            "base_mel_act_sum": 0.0,
            "base_hf_mel_sum": 0.0,
            "ref_mel_l1_sum": 0.0,
            "ref_mel_act_sum": 0.0,
            "ref_hf_mel_sum": 0.0,
            "ref0_mel_l1_sum": 0.0,
            "ref0_hf_mel_sum": 0.0,
            "f0_cents_sum": 0.0,
            "f0_voiced_cnt": 0,
            "uv_correct": 0,
            "uv_total": 0,
            "energy_db_sum": 0.0,
            "dur_mae_sum": 0.0,
            "dur_cnt": 0,
        }

    accs = {k: _empty_acc() for k in ("overall", "refsynth", "human_combined", "nus48e", "gtsinger")}

    for idx_it, it in enumerate(val_items):
        sid = int(it["singer_id"])
        T = it["mel"].shape[1]
        clean_val = 1.0 if sid < 8 else 0.0
        sc11 = make_scalars_11(it["scalars"], clean_val)

        mel_ref, mel_base, pros_pred = model.infer_chunked(
            singer_id=sid,
            prev_ph=it["prev_ph"],
            cur_ph=it["cur_ph"],
            next_ph=it["next_ph"],
            scalars_11=sc11,
            device=device,
            sigma_infer=sigma_infer,
            steps=REF_ODE_STEPS,
            seed=seed + idx_it,
        )
        if compare_modes:
            mel_ref0, _, _ = model.infer_chunked(
                singer_id=sid,
                prev_ph=it["prev_ph"],
                cur_ph=it["cur_ph"],
                next_ph=it["next_ph"],
                scalars_11=sc11,
                device=device,
                sigma_infer=0.0,
                steps=REF_ODE_STEPS,
                seed=seed + idx_it,
            )
        else:
            mel_ref0 = None

        mel_gt = it["mel"]
        pros_gt = it["prosody"]
        act_mask = it["scalars"][:, 1] > 0.5
        n_act = int(act_mask.sum())

        err_base = np.abs(mel_base - mel_gt)
        err_ref = np.abs(mel_ref - mel_gt)

        base_s = float(err_base.mean(axis=0).sum())
        base_act_s = float(err_base[:, act_mask].mean(axis=0).sum()) if n_act > 0 else 0.0
        base_hf_s = float(err_base[55:80, :].mean(axis=0).sum())

        ref_s = float(err_ref.mean(axis=0).sum())
        ref_act_s = float(err_ref[:, act_mask].mean(axis=0).sum()) if n_act > 0 else 0.0
        ref_hf_s = float(err_ref[55:80, :].mean(axis=0).sum())

        ref0_s = 0.0
        ref0_hf_s = 0.0
        if mel_ref0 is not None:
            err_ref0 = np.abs(mel_ref0 - mel_gt)
            ref0_s = float(err_ref0.mean(axis=0).sum())
            ref0_hf_s = float(err_ref0[55:80, :].mean(axis=0).sum())

        uv_gt = pros_gt[2] > 0.0
        uv_pr = pros_pred[2] > 0.0
        uv_ok = int((uv_gt == uv_pr).sum())
        n_v = int(uv_gt.sum())
        f0_s = float((np.abs(pros_pred[0, uv_gt] - pros_gt[0, uv_gt]) * 300.0).sum()) if n_v > 0 else 0.0
        en_s = float((np.abs(pros_pred[1] - pros_gt[1]) * 20.0).sum())

        n_seg = len(it["dur_cur_ph"])
        dur_s = 0.0
        if n_seg > 0:
            sid_t = torch.tensor([sid], device=device, dtype=torch.long)
            dpred = model.predict_duration(
                sid_t,
                torch.from_numpy(it["dur_prev_ph"].astype(np.int64))[None].to(device),
                torch.from_numpy(it["dur_cur_ph"].astype(np.int64))[None].to(device),
                torch.from_numpy(it["dur_next_ph"].astype(np.int64))[None].to(device),
                torch.from_numpy(it["dur_scalars"].astype(np.float32))[None].to(device),
                clamp=True,
            )[0].cpu().numpy()
            dur_s = float(np.abs(dpred - it["dur_target"]).sum())

        src = it["_source"]
        buckets = ["overall"]
        if src == "refsynth":
            buckets.append("refsynth")
        elif src == "nus48e":
            buckets.extend(["human_combined", "nus48e"])
        elif src == "gtsinger":
            buckets.extend(["human_combined", "gtsinger"])

        for bk in buckets:
            a = accs[bk]
            a["n_files"] += 1
            a["total_frames"] += T
            a["active_frames"] += n_act
            a["base_mel_l1_sum"] += base_s
            a["base_mel_act_sum"] += base_act_s
            a["base_hf_mel_sum"] += base_hf_s
            a["ref_mel_l1_sum"] += ref_s
            a["ref_mel_act_sum"] += ref_act_s
            a["ref_hf_mel_sum"] += ref_hf_s
            a["ref0_mel_l1_sum"] += ref0_s
            a["ref0_hf_mel_sum"] += ref0_hf_s
            a["f0_cents_sum"] += f0_s
            a["f0_voiced_cnt"] += n_v
            a["uv_correct"] += uv_ok
            a["uv_total"] += T
            a["energy_db_sum"] += en_s
            a["dur_mae_sum"] += dur_s
            a["dur_cnt"] += n_seg

    out: Dict[str, Dict[str, float]] = {}
    for bk, a in accs.items():
        tf = max(a["total_frames"], 1)
        af = max(a["active_frames"], 1)
        d = {
            "n_files": int(a["n_files"]),
            "total_frames": int(a["total_frames"]),
            "base_mel_l1": a["base_mel_l1_sum"] / tf,
            "base_mel_l1_active": a["base_mel_act_sum"] / af,
            "base_hf_mel_l1": a["base_hf_mel_sum"] / tf,
            "mel_l1_e2e": a["ref_mel_l1_sum"] / tf,
            "mel_l1_e2e_active": a["ref_mel_act_sum"] / af,
            "hf_mel_l1": a["ref_hf_mel_sum"] / tf,
            "f0_cents_mae": a["f0_cents_sum"] / max(a["f0_voiced_cnt"], 1),
            "uv_acc_pct": 100.0 * a["uv_correct"] / max(a["uv_total"], 1),
            "energy_db_mae": a["energy_db_sum"] / tf,
            "dur_log_mae": a["dur_mae_sum"] / max(a["dur_cnt"], 1),
        }
        if compare_modes:
            d["ref0_mel_l1"] = a["ref0_mel_l1_sum"] / tf
            d["ref0_hf_mel_l1"] = a["ref0_hf_mel_sum"] / tf
        out[bk] = d
    return out


# =============================================================================
# Core Training Step
# =============================================================================
def compute_flow2_losses(
    model: VoxFlow2Conformer,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    mel_bin_w: torch.Tensor,
    use_bf16: bool,
    sigma_ref_train: float = SIGMA_REF_TRAIN,
    zero_r0_prob: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    singer_id = batch["singer_id"].to(device)
    prev_ph = batch["prev_ph"].to(device)
    cur_ph = batch["cur_ph"].to(device)
    next_ph = batch["next_ph"].to(device)
    scalars = batch["scalars"].to(device)      # [B, T, 11]
    pros_gt = batch["prosody"].to(device)      # [B, 3, T]
    mel_raw = batch["mel"].to(device)          # [B, 80, T]

    m_mean = model.mel_mean[None, :, None]
    m_std = model.mel_std[None, :, None].clamp(min=1e-5)
    mel_norm_gt = (mel_raw - m_mean) / m_std   # [B, 80, T]

    B, _, T = mel_norm_gt.shape
    act = scalars[:, :, 1:2].transpose(1, 2)   # [B, 1, T]
    act_halo = F.max_pool1d(act, kernel_size=21, stride=1, padding=10)

    # 1. Elastic Duration Net (fp32 — tiny & fast)
    dur_pred = model.predict_duration(
        singer_id,
        batch["dur_prev_ph"].to(device),
        batch["dur_cur_ph"].to(device),
        batch["dur_next_ph"].to(device),
        batch["dur_scalars"].to(device),
        clamp=False,
    )
    dur_tgt = batch["dur_target"].to(device)
    dur_mask = batch["dur_mask"].to(device)
    loss_dur = (F.smooth_l1_loss(dur_pred, dur_tgt, beta=0.05, reduction="none") * dur_mask).sum() / (
        dur_mask.sum() + 1e-6
    )

    # 2. 6-Layer Pre-Norm RoPE Conformer + Heads (bf16 autocast on MPS, fp32 losses)
    frame_feats = model.build_frame_feats(singer_id, prev_ph, cur_ph, next_ph, scalars)
    if use_bf16:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            enc_h, pros_pred_t, base_mel_t = model.encode_conformer(frame_feats)
    else:
        enc_h, pros_pred_t, base_mel_t = model.encode_conformer(frame_feats)

    pros_pred = pros_pred_t.float().transpose(1, 2)     # [B, 3, T]
    base_mel_ch = base_mel_t.float().transpose(1, 2)    # [B, 80, T]
    enc_h_ch = enc_h.transpose(1, 2)                    # [B, 256, T]

    # 3. Deterministic Prosody Loss (fp32)
    voiced_m = (pros_gt[:, 2, :] > 0.0).float()         # [B, T]
    unvoiced_m = 1.0 - voiced_m
    df0_err = (pros_pred[:, 0, :] - pros_gt[:, 0, :]).abs()
    loss_df0 = (df0_err * voiced_m).sum() / (voiced_m.sum() + 1e-6)
    loss_df0_uv = (pros_pred[:, 0, :].abs() * unvoiced_m).sum() / (unvoiced_m.sum() + 1e-6)

    voiced_pair = voiced_m[:, 1:] * voiced_m[:, :-1]
    pred_ddf0 = pros_pred[:, 0, 1:] - pros_pred[:, 0, :-1]
    tgt_ddf0 = pros_gt[:, 0, 1:] - pros_gt[:, 0, :-1]
    loss_ddf0 = ((pred_ddf0 - tgt_ddf0).abs() * voiced_pair).sum() / (voiced_pair.sum() + 1e-6)

    loss_energy = (pros_pred[:, 1, :] - pros_gt[:, 1, :]).abs().mean()
    loss_uv = F.binary_cross_entropy_with_logits(pros_pred[:, 2, :], voiced_m)

    # 4. Deterministic Base-Mel Loss (fp32)
    # 1.3x on active frames, 1.2x on upper bins 45..80
    act_w = 1.0 + 0.3 * act                             # [B, 1, T]
    base_w = act_w * mel_bin_w                          # [B, 80, T]
    loss_base_l1 = ((base_mel_ch - mel_norm_gt).abs() * base_w).sum() / (base_w.sum() + 1e-6)

    dt_pred = base_mel_ch[:, :, 1:] - base_mel_ch[:, :, :-1]
    dt_tgt = mel_norm_gt[:, :, 1:] - mel_norm_gt[:, :, :-1]
    dt_w = (1.0 + 0.3 * torch.maximum(act[:, :, 1:], act[:, :, :-1])) * mel_bin_w
    loss_base_dt = ((dt_pred - dt_tgt).abs() * dt_w).sum() / (dt_w.sum() + 1e-6)

    # 5. Shallow Flow Residual Refiner Loss (operates on r_tgt = mel_norm - base_mel_norm.detach())
    r_tgt = mel_norm_gt - base_mel_ch.detach()
    r_0 = torch.randn_like(r_tgt) * sigma_ref_train
    if zero_r0_prob > 0.0:
        keep_noise = (torch.rand((B, 1, 1), device=device) >= zero_r0_prob).float()
        r_0 = r_0 * keep_noise
    # Stratified uniform t in [0, 1] across batch for lower-variance gradient estimates
    t = (torch.arange(B, device=device, dtype=torch.float32) + torch.rand(B, device=device)) / float(B)
    t_3 = t[:, None, None]
    r_t = (1.0 - t_3) * r_0 + t_3 * r_tgt
    v_tgt = r_tgt - r_0

    if use_bf16:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            v_pred = model.v_ref(
                r_t, t, base_mel_ch.detach(), enc_h_ch, pros_pred.detach()
            )
    else:
        v_pred = model.v_ref(
            r_t, t, base_mel_ch.detach(), enc_h_ch, pros_pred.detach()
        )
    v_pred = v_pred.float()

    # Slightly lower weight on silent frames so silence stays dead clean while still denoising r_0 -> 0
    ref_w = (0.30 + 0.70 * act_halo) * mel_bin_w
    v_err = v_pred - v_tgt
    loss_ref_l1 = (v_err.abs() * ref_w).sum() / (ref_w.sum() + 1e-6)
    loss_ref_mse = (v_err.square() * ref_w).sum() / (ref_w.sum() + 1e-6)

    # Endpoint reconstruction + temporal-delta consistency on refined spectrogram
    r_1_hat = r_t + (1.0 - t_3) * v_pred
    loss_ref_x1 = ((r_1_hat - r_tgt).abs() * ref_w).sum() / (ref_w.sum() + 1e-6)
    mel_ref_hat = base_mel_ch.detach() + r_1_hat
    dt_ref_pred = mel_ref_hat[:, :, 1:] - mel_ref_hat[:, :, :-1]
    loss_ref_dt = ((dt_ref_pred - dt_tgt).abs() * dt_w).sum() / (dt_w.sum() + 1e-6)

    loss = (
        1.0 * loss_dur
        + 3.0 * loss_df0
        + 0.15 * loss_df0_uv
        + 2.0 * loss_ddf0
        + 1.0 * loss_energy
        + 1.5 * loss_uv
        + 2.0 * loss_base_l1
        + 1.0 * loss_base_dt
        + 1.5 * loss_ref_l1
        + 0.5 * loss_ref_mse
        + 0.8 * loss_ref_x1
        + 0.5 * loss_ref_dt
    )

    stats = {
        "total": float(loss.item()),
        "dur": float(loss_dur.item()),
        "df0": float(loss_df0.item()),
        "ddf0": float(loss_ddf0.item()),
        "en": float(loss_energy.item()),
        "uv": float(loss_uv.item()),
        "base": float(loss_base_l1.item()),
        "base_dt": float(loss_base_dt.item()),
        "ref_l1": float(loss_ref_l1.item()),
        "ref_mse": float(loss_ref_mse.item()),
    }
    return loss, stats


# =============================================================================
# Parity Fixture Dump (96-Frame Exact Deterministic Fixture for Rust flow2.rs)
# =============================================================================
def dump_flow2_parity_fixture(
    bin_path: Path,
    val_items: List[Dict],
    out_dir: Path,
    n_frames: int = 96,
    sigma_infer: float = SIGMA_REF_INFER,
) -> Dict[str, Any]:
    """
    Dump exact deterministic 96-frame parity fixture generated by Pure-NumPy FP16 VOXFLOW2
    from a real held-out validation phrase (with voiced singing + consonants/transitions).
    Files written to out_dir:
      - parity_frame_feats.bin ([139, 96] f32le)
      - parity_score_f0.bin    ([96] f32le)
      - parity_x0.bin          ([80, 96] f32le)
      - parity_mel_out.bin     ([80, 96] f32le)
      - parity_pros_out.bin    ([3, 96] f32le)
      - parity_meta.json
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    w = load_voxflow2_bin_numpy(bin_path)

    # Pick held-out chiffon_leg_1 (or first Ref Synth val item) with active singing + phrase onset
    target_it = next((it for it in val_items if it["_uid"] == "chiffon_leg_1"), val_items[0])
    sid = int(target_it["singer_id"])
    clean_val = 1.0 if sid < 8 else 0.0

    # Find an active window of length n_frames starting slightly before first voiced frame
    voiced = np.where(target_it["prosody"][2] > 0.0)[0]
    st = max(0, int(voiced[0]) - 8) if len(voiced) > 0 else 0
    if st + n_frames > target_it["mel"].shape[1]:
        st = max(0, target_it["mel"].shape[1] - n_frames)

    p_sl = target_it["prev_ph"][st : st + n_frames]
    c_sl = target_it["cur_ph"][st : st + n_frames]
    n_sl = target_it["next_ph"][st : st + n_frames]
    sc10 = target_it["scalars"][st : st + n_frames]
    sc11 = make_scalars_11(sc10, clean_val)

    # Recover exact score_f0_hz from scalars[:, 0] (log2(f0/220)) and scalars[:, 1] (note_active)
    # Note: br has note_active=1 and log2_f0=0, while pitched notes have cur_ph not in (sil, br)
    br_idx = PHONEME_TO_IDX["br"]
    is_pitched = (sc10[:, 1] > 0.5) & (c_sl != SIL_PH_IDX) & (c_sl != br_idx)
    score_f0 = np.where(is_pitched, 220.0 * (2.0 ** sc10[:, 0]), 0.0).astype(np.float32)

    s_vec = w["singer_emb"][sid]
    frame_feats_ch = np.concatenate(
        [
            w["phoneme_emb"][p_sl],
            w["phoneme_emb"][c_sl],
            w["phoneme_emb"][n_sl],
            np.repeat(s_vec[None, :], n_frames, axis=0),
            sc11,
        ],
        axis=1,
    ).T.astype(np.float32)
    assert frame_feats_ch.shape == (COND_IN_DIM, n_frames)

    rng = np.random.default_rng(424242)
    x0 = (rng.standard_normal((N_MELS_V2, n_frames)) * sigma_infer).astype(np.float32)

    # Also compute duration test sample (first 12 phonemes)
    n_d = min(12, len(target_it["dur_cur_ph"]))
    d_prev = target_it["dur_prev_ph"][:n_d]
    d_cur = target_it["dur_cur_ph"][:n_d]
    d_next = target_it["dur_next_ph"][:n_d]
    d_sc = target_it["dur_scalars"][:n_d]
    dur_in_ch = np.concatenate(
        [
            w["phoneme_emb"][d_prev],
            w["phoneme_emb"][d_cur],
            w["phoneme_emb"][d_next],
            np.repeat(s_vec[None, :], n_d, axis=0),
            d_sc,
        ],
        axis=1,
    ).T.astype(np.float32)

    np_out = run_voxflow2_numpy(w, frame_feats_ch, x0, dur_in_ch=dur_in_ch, steps=REF_ODE_STEPS)
    mel_out = np_out["mel_out"].astype(np.float32)
    pros_out = np_out["prosody"].astype(np.float32)
    mel_gt_sl = target_it["mel"][:, st : st + n_frames]

    np.ascontiguousarray(frame_feats_ch, dtype="<f4").tofile(out_dir / "parity_frame_feats.bin")
    np.ascontiguousarray(score_f0, dtype="<f4").tofile(out_dir / "parity_score_f0.bin")
    np.ascontiguousarray(x0, dtype="<f4").tofile(out_dir / "parity_x0.bin")
    np.ascontiguousarray(mel_out, dtype="<f4").tofile(out_dir / "parity_mel_out.bin")
    np.ascontiguousarray(pros_out, dtype="<f4").tofile(out_dir / "parity_pros_out.bin")

    meta = {
        "model_bin": str(bin_path),
        "uid": target_it["_uid"],
        "singer_id": sid,
        "singer_name": SINGERS_22[sid] if sid < len(SINGERS_22) else f"singer_{sid}",
        "start_frame": st,
        "n_frames": n_frames,
        "cond_in_dim": COND_IN_DIM,
        "n_mels": N_MELS_V2,
        "clean_studio": clean_val,
        "sigma_infer": sigma_infer,
        "ref_steps": REF_ODE_STEPS,
        "ode_method": "rk2_midpoint",
        "voiced_frames_gt": int((target_it["prosody"][2, st : st + n_frames] > 0.0).sum()),
        "voiced_frames_pred": int((pros_out[2] > 0.0).sum()),
        "mel_out_min": float(mel_out.min()),
        "mel_out_max": float(mel_out.max()),
        "mel_out_l1_vs_gt": float(np.mean(np.abs(mel_out - mel_gt_sl))),
        "base_mel_l1_vs_gt": float(np.mean(np.abs(np_out["mel_base"] - mel_gt_sl))),
        "dur_test_n": n_d,
        "dur_test_prev_ph": d_prev.tolist(),
        "dur_test_cur_ph": d_cur.tolist(),
        "dur_test_next_ph": d_next.tolist(),
        "dur_test_scalars": d_sc.tolist(),
        "dur_test_out": np_out["dur"].tolist(),
    }
    (out_dir / "parity_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# =============================================================================
# End-to-End Held-Out Validation Renders via VOXVOC01 (vox_vocos_48k.bin)
# + Direct Comparison vs V1 VOXFLOW1 (vox_flow_human.bin)
# =============================================================================
def measure_audio_metrics(wav: np.ndarray) -> Dict[str, float]:
    """Compute hf/rms (first-difference ratio), zcr (Hz), and silence floor_p10 (dB)."""
    n = len(wav)
    if n < 480:
        return {"hf_over_rms": 0.0, "zcr_hz": 0.0, "floor_p10_db": -120.0, "rms_db": -120.0}
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    diffs = np.diff(wav)
    hf_rms = float(np.sqrt(np.mean(diffs * diffs) + 1e-12))
    zcr_hz = float(np.sum((wav[1:] >= 0.0) != (wav[:-1] >= 0.0)) / (n / float(SR)))
    f_len = 480
    n_blk = n // f_len
    blocks = wav[: n_blk * f_len].reshape(n_blk, f_len)
    blk_rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
    blk_db = 20.0 * np.log10(blk_rms + 1e-9)
    p10 = float(np.percentile(blk_db, 10))
    return {
        "hf_over_rms": hf_rms / max(rms, 1e-9),
        "zcr_hz": zcr_hz,
        "floor_p10_db": p10,
        "rms_db": float(20.0 * np.log10(rms + 1e-9)),
    }


def prosody_to_f0_hz(prosody: np.ndarray, score_f0_hz: np.ndarray) -> np.ndarray:
    df0_st = np.clip(3.0 * prosody[0], -12.0, 12.0)
    is_v = (prosody[2] > 0.0) & (score_f0_hz > 40.0)
    f0 = np.where(is_v, np.clip(score_f0_hz * (2.0 ** (df0_st / 12.0)), 45.0, 1500.0), 0.0)
    return f0.astype(np.float32)


@torch.no_grad()
def render_e2e_vocos_sanity(
    flow2_model: VoxFlow2Conformer,
    val_items: List[Dict],
    device: torch.device,
    out_dir: Path,
    sigma_infer: float = SIGMA_REF_INFER,
) -> Dict[str, Any]:
    """
    Render 4 held-out validation reconstructions end-to-end through vox_vocos_48k.bin:
      - chiffon (Ref Synth)
      - flannel (Ref Synth)
      - gtsinger_en_alto_1 (Real Human Alto)
      - gtsinger_en_tenor_1 (Real Human Tenor)
    Compares V2 VOXFLOW2 (both natural clean_studio and clean_studio=1.0) against V1 VOXFLOW1
    and original reference WAVs on Mel-L1, HF-Mel, F0 cents, UV%, hf/rms, and floor_p10.
    """
    from train_vocos_48k import load_vox_vocos_bin  # lazy import to avoid top-level side effects

    out_dir.mkdir(parents=True, exist_ok=True)
    vocos_bin = MODELS_DIR / "vox_vocos_48k.bin"
    vocos = load_vox_vocos_bin(vocos_bin).to(device).eval()

    # Load V1 VOXFLOW1 for exact head-to-head comparison on the SAME 4 held-out clips
    v1_ckpt_path = MODELS_DIR / "vox_flow_human_ckpt.pt"
    v1_model = None
    if v1_ckpt_path.exists():
        v1_model = VoxFlowV1Net(num_singers=22).to(device).eval()
        v1_ckpt = torch.load(v1_ckpt_path, map_location="cpu", weights_only=False)
        v1_model.load_state_dict(v1_ckpt["state_dict"])

    # Map UID -> raw wav path & gain for reference audio metrics
    sv_wav_map = {j.uid: (j.wav_path, 1.0, j.max_seconds) for j in discover_refsynth_corpus() if j.is_val}
    hu_wav_map = {j.uid: (j.wav_path, j.gain, None) for j in discover_human_corpus(OPEN_MANIFEST_PATH) if j.is_val}

    val_by_uid = {it["_uid"]: it for it in val_items}
    targets = [
        ("chiffon", "chiffon_leg_1"),
        ("flannel", "flannel_leg_1"),
        ("gtsinger_en_alto_1", "gtsinger_EN-Alto-1_Vibrato_Vibrato_my_heart_will_go_on_0001"),
        ("gtsinger_en_tenor_1", "gtsinger_EN-Tenor-1_Pharyngeal_Control_Group_Enchanted_0000"),
    ]

    br_idx = PHONEME_TO_IDX["br"]
    mel_fn = MelSpectrogram48k().to(device).eval()
    results: Dict[str, Any] = {}

    for slug, uid in targets:
        it = val_by_uid[uid]
        sid = int(it["singer_id"])
        # Cap at 8.0s (1600 frames) for concise crisp listening & consistent metrics
        T = min(1600, it["mel"].shape[1])
        p_sl = it["prev_ph"][:T]
        c_sl = it["cur_ph"][:T]
        n_sl = it["next_ph"][:T]
        sc10 = it["scalars"][:T]
        mel_gt = it["mel"][:, :T]
        pros_gt = it["prosody"][:, :T]

        is_pitched = (sc10[:, 1] > 0.5) & (c_sl != SIL_PH_IDX) & (c_sl != br_idx)
        score_f0 = np.where(is_pitched, 220.0 * (2.0 ** sc10[:, 0]), 0.0).astype(np.float32)

        # Load reference wav (matching training preprocessing)
        if uid in sv_wav_map:
            wp, _, max_s = sv_wav_map[uid]
            wav_ref = read_wav_48k_mono(wp, max_seconds=max_s)[: T * HOP]
        else:
            wp, gain, _ = hu_wav_map[uid]
            wav_ref = read_wav_resampled_48k_mono(wp, gain=gain)[: T * HOP]
        sf.write(out_dir / f"{slug}_ref.wav", wav_ref, SR, subtype="PCM_16")
        ref_am = measure_audio_metrics(wav_ref)

        # --- V2 VOXFLOW2 (natural clean_studio: 1.0 Ref Synth, 0.0 Human) ---
        nat_clean = 1.0 if sid < 8 else 0.0
        sc11_nat = make_scalars_11(sc10, nat_clean)
        mel_v2, mel_v2_base, pros_v2 = flow2_model.infer_chunked(
            singer_id=sid, prev_ph=p_sl, cur_ph=c_sl, next_ph=n_sl,
            scalars_11=sc11_nat, device=device, sigma_infer=sigma_infer, seed=2026,
        )
        f0_v2 = prosody_to_f0_hz(pros_v2, score_f0)
        wav_v2 = vocos(
            torch.from_numpy(mel_v2)[None].to(device),
            torch.from_numpy(f0_v2)[None].to(device),
            deterministic_eval=True,
            clamp_output=True,
        )[0, 0].cpu().numpy()
        sf.write(out_dir / f"{slug}_flow2_vocos.wav", wav_v2, SR, subtype="PCM_16")
        v2_am = measure_audio_metrics(wav_v2)

        # Also render clean_studio=1.0 for real human singers to verify studio silence gating!
        v2_clean1_info = None
        if sid >= 8:
            sc11_c1 = make_scalars_11(sc10, 1.0)
            mel_c1, _, pros_c1 = flow2_model.infer_chunked(
                singer_id=sid, prev_ph=p_sl, cur_ph=c_sl, next_ph=n_sl,
                scalars_11=sc11_c1, device=device, sigma_infer=sigma_infer, seed=2026,
            )
            f0_c1 = prosody_to_f0_hz(pros_c1, score_f0)
            wav_c1 = vocos(
                torch.from_numpy(mel_c1)[None].to(device),
                torch.from_numpy(f0_c1)[None].to(device),
                deterministic_eval=True,
                clamp_output=True,
            )[0, 0].cpu().numpy()
            sf.write(out_dir / f"{slug}_flow2_clean1_vocos.wav", wav_c1, SR, subtype="PCM_16")
            c1_am = measure_audio_metrics(wav_c1)
            v2_clean1_info = {
                "mel_l1": float(np.mean(np.abs(mel_c1 - mel_gt))),
                "hf_mel_l1": float(np.mean(np.abs(mel_c1[55:80] - mel_gt[55:80]))),
                "hf_over_rms": c1_am["hf_over_rms"],
                "floor_p10_db": c1_am["floor_p10_db"],
                "wav_path": str(out_dir / f"{slug}_flow2_clean1_vocos.wav"),
            }

        uv_gt = pros_gt[2] > 0.0
        v2_f0_c = float(np.mean(np.abs(pros_v2[0, uv_gt] - pros_gt[0, uv_gt]) * 300.0)) if uv_gt.any() else 0.0
        v2_uv = float(100.0 * np.mean((pros_v2[2] > 0.0) == uv_gt))
        # Also measure post-vocoder waveform mel-L1 against reference
        mel_wav_v2 = mel_fn(torch.from_numpy(wav_v2)[None].to(device), safe_grad=False)[0].cpu().numpy()
        mel_wav_ref = mel_fn(torch.from_numpy(wav_ref)[None].to(device), safe_grad=False)[0].cpu().numpy()
        T_m = min(mel_wav_v2.shape[1], mel_wav_ref.shape[1])
        v2_wav_mel_l1 = float(np.mean(np.abs(mel_wav_v2[:, :T_m] - mel_wav_ref[:, :T_m])))

        # --- V1 VOXFLOW1 through same VOXVOC01 vocoder for exact apples-to-apples ---
        v1_info = None
        if v1_model is not None:
            g1 = torch.Generator(device=device)
            g1.manual_seed(2026)
            sid_t = torch.tensor([sid], device=device, dtype=torch.long)
            cond1 = v1_model.encode_cond(
                sid_t,
                torch.from_numpy(p_sl.astype(np.int64))[None].to(device),
                torch.from_numpy(c_sl.astype(np.int64))[None].to(device),
                torch.from_numpy(n_sl.astype(np.int64))[None].to(device),
                torch.from_numpy(sc10.astype(np.float32))[None].to(device),
            )
            x0_p1 = torch.randn((1, 3, T), generator=g1, device=device) * 0.5
            pros_v1 = v1_model.sample_prosody(cond1, x0=x0_p1, steps=4)[0].cpu().numpy()
            x0_m1 = torch.randn((1, 80, T), generator=g1, device=device) * 0.5
            mel_v1 = v1_model.sample_mel(
                cond1, torch.from_numpy(pros_v1)[None].to(device), x0=x0_m1, steps=6
            )[0].cpu().numpy()
            f0_v1 = prosody_to_f0_hz(pros_v1, score_f0)
            wav_v1 = vocos(
                torch.from_numpy(mel_v1)[None].to(device),
                torch.from_numpy(f0_v1)[None].to(device),
                deterministic_eval=True,
                clamp_output=True,
            )[0, 0].cpu().numpy()
            sf.write(out_dir / f"{slug}_flow1_vocos.wav", wav_v1, SR, subtype="PCM_16")
            v1_am = measure_audio_metrics(wav_v1)
            v1_info = {
                "mel_l1": float(np.mean(np.abs(mel_v1 - mel_gt))),
                "hf_mel_l1": float(np.mean(np.abs(mel_v1[55:80] - mel_gt[55:80]))),
                "f0_cents_mae": float(np.mean(np.abs(pros_v1[0, uv_gt] - pros_gt[0, uv_gt]) * 300.0)) if uv_gt.any() else 0.0,
                "uv_acc_pct": float(100.0 * np.mean((pros_v1[2] > 0.0) == uv_gt)),
                "hf_over_rms": v1_am["hf_over_rms"],
                "floor_p10_db": v1_am["floor_p10_db"],
                "wav_path": str(out_dir / f"{slug}_flow1_vocos.wav"),
            }

        results[slug] = {
            "uid": uid,
            "singer_id": sid,
            "frames": T,
            "ref": {**ref_am, "wav_path": str(out_dir / f"{slug}_ref.wav")},
            "flow2": {
                "mel_l1": float(np.mean(np.abs(mel_v2 - mel_gt))),
                "base_mel_l1": float(np.mean(np.abs(mel_v2_base - mel_gt))),
                "hf_mel_l1": float(np.mean(np.abs(mel_v2[55:80] - mel_gt[55:80]))),
                "base_hf_mel_l1": float(np.mean(np.abs(mel_v2_base[55:80] - mel_gt[55:80]))),
                "wav_mel_l1_e2e": v2_wav_mel_l1,
                "f0_cents_mae": v2_f0_c,
                "uv_acc_pct": v2_uv,
                "hf_over_rms": v2_am["hf_over_rms"],
                "floor_p10_db": v2_am["floor_p10_db"],
                "wav_path": str(out_dir / f"{slug}_flow2_vocos.wav"),
            },
            "flow2_clean1": v2_clean1_info,
            "flow1": v1_info,
        }
    return results


# =============================================================================
# --add-singer Fine-Tuning Mode (1-Command Future Voicebank Addition)
# =============================================================================
def run_add_singer(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps") if (torch.backends.mps.is_available() and not args.cpu) else torch.device("cpu")

    ckpt_path = Path(args.base_ckpt)
    assert ckpt_path.exists(), f"Base checkpoint not found: {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    singer_names: List[str] = list(ckpt.get("singer_names", SINGERS_22))
    old_n = len(singer_names)

    new_name = args.add_singer.strip()
    if new_name in singer_names:
        target_sid = singer_names.index(new_name)
        new_n = old_n
        print(f"[add-singer] Fine-tuning existing singer '{new_name}' (id={target_sid}/{new_n})", flush=True)
    else:
        target_sid = old_n
        singer_names.append(new_name)
        new_n = len(singer_names)
        print(f"[add-singer] Adding NEW singer '{new_name}' at id={target_sid} (total singers: {old_n} -> {new_n})", flush=True)

    npz_dir = Path(args.npz_dir)
    npz_files = sorted(npz_dir.glob("*.npz"))
    assert len(npz_files) > 0, f"No .npz files found in {npz_dir}"

    new_items: List[Dict] = []
    for p in npz_files:
        with np.load(p) as data:
            d = {k: data[k] for k in data.files}
        d["singer_id"] = np.int16(target_sid)
        d["_source"] = "custom_new"
        d["_technique"] = "custom"
        d["_uid"] = p.stem
        new_items.append(d)
    print(f"[add-singer] Loaded {len(new_items)} .npz files from {npz_dir}", flush=True)

    # Load model & expand singer_emb if needed
    model = VoxFlow2Conformer(n_singers=new_n)
    sd_old = ckpt["state_dict"]
    sd_new = model.state_dict()
    with torch.no_grad():
        for k, v in sd_old.items():
            if k == "singer_emb.weight":
                sd_new[k][:old_n].copy_(v)
                if new_n > old_n:
                    mean_emb = v.mean(dim=0, keepdim=True)
                    g = torch.Generator().manual_seed(args.seed + target_sid)
                    sd_new[k][old_n:].copy_(mean_emb + torch.randn((new_n - old_n, SINGER_DIM), generator=g) * 0.02)
            else:
                sd_new[k].copy_(v)
    model.load_state_dict(sd_new)
    model.to(device)

    ema_model = copy.deepcopy(model).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Optional replay from existing corpus to preserve all existing singers
    replay_batcher = None
    if not args.no_replay and REFSYNTH_CACHE_DIR.exists() and HUMAN_CACHE_DIR.exists():
        train_items, _, _, _, _ = prepare_all_caches(workers=args.workers)
        replay_batcher = Flow2StratifiedBatcher(train_items, crop_frames=args.crop_frames, seed=args.seed)
        print("[add-singer] Replay enabled (70% new singer / 30% existing 22-singer replay)", flush=True)

    rng = np.random.default_rng(args.seed)
    new_active = [np.where(it["scalars"][:, 1] > 0.5)[0] for it in new_items]

    def sample_new_batch(bs: int) -> Dict[str, torch.Tensor]:
        T = args.crop_frames
        S_max = 64
        n_rep = int(round(bs * 0.30)) if replay_batcher is not None else 0
        n_new = bs - n_rep

        sids = np.full(n_new, target_sid, dtype=np.int64)
        p_ph = np.zeros((n_new, T), dtype=np.int64)
        c_ph = np.zeros((n_new, T), dtype=np.int64)
        n_ph = np.zeros((n_new, T), dtype=np.int64)
        sc = np.zeros((n_new, T, 11), dtype=np.float32)
        pr = np.zeros((n_new, 3, T), dtype=np.float32)
        me = np.zeros((n_new, N_MELS_V2, T), dtype=np.float32)
        dp = np.zeros((n_new, S_max), dtype=np.int64)
        dc = np.zeros((n_new, S_max), dtype=np.int64)
        dn = np.zeros((n_new, S_max), dtype=np.int64)
        dsc = np.zeros((n_new, S_max, 4), dtype=np.float32)
        dt = np.zeros((n_new, S_max), dtype=np.float32)
        dm = np.zeros((n_new, S_max), dtype=np.float32)

        for b in range(n_new):
            idx = int(rng.integers(0, len(new_items)))
            it = new_items[idx]
            L = it["mel"].shape[1]
            if L <= T:
                st, ln = 0, L
            else:
                act = new_active[idx]
                if len(act) > 0 and rng.random() < 0.88:
                    center = int(act[rng.integers(0, len(act))])
                    st = int(np.clip(center - int(rng.integers(0, T)), 0, L - T))
                else:
                    st = int(rng.integers(0, L - T + 1))
                ln = T
            p_ph[b, :ln] = it["prev_ph"][st : st + ln]
            c_ph[b, :ln] = it["cur_ph"][st : st + ln]
            n_ph[b, :ln] = it["next_ph"][st : st + ln]
            sc[b, :ln, :10] = it["scalars"][st : st + ln]
            sc[b, :, 10] = args.clean_studio
            pr[b, :, :ln] = it["prosody"][:, st : st + ln]
            me[b, :, :ln] = it["mel"][:, st : st + ln]
            if ln < T:
                me[b, :, ln:] = SIL_MEL_FLOOR
                pr[b, 1, ln:] = -2.5
                pr[b, 2, ln:] = -1.0
            n_seg = len(it["dur_cur_ph"])
            if n_seg > 0:
                ds = 0 if n_seg <= S_max else int(rng.integers(0, n_seg - S_max + 1))
                dl = min(n_seg, S_max)
                dp[b, :dl] = it["dur_prev_ph"][ds : ds + dl]
                dc[b, :dl] = it["dur_cur_ph"][ds : ds + dl]
                dn[b, :dl] = it["dur_next_ph"][ds : ds + dl]
                dsc[b, :dl] = it["dur_scalars"][ds : ds + dl]
                dt[b, :dl] = it["dur_target"][ds : ds + dl]
                dm[b, :dl] = 1.0

        batch = {
            "singer_id": torch.from_numpy(sids),
            "prev_ph": torch.from_numpy(p_ph),
            "cur_ph": torch.from_numpy(c_ph),
            "next_ph": torch.from_numpy(n_ph),
            "scalars": torch.from_numpy(sc),
            "prosody": torch.from_numpy(pr),
            "mel": torch.from_numpy(me),
            "dur_prev_ph": torch.from_numpy(dp),
            "dur_cur_ph": torch.from_numpy(dc),
            "dur_next_ph": torch.from_numpy(dn),
            "dur_scalars": torch.from_numpy(dsc),
            "dur_target": torch.from_numpy(dt),
            "dur_mask": torch.from_numpy(dm),
        }
        if n_rep > 0 and replay_batcher is not None:
            rep = replay_batcher.sample_batch(n_rep)
            batch = {k: torch.cat([batch[k], rep[k]], dim=0) for k in batch}
        return batch

    # Higher LR for singer_emb, conservative LR for shared weights
    singer_params = [model.singer_emb.weight]
    other_params = [p for n, p in model.named_parameters() if n != "singer_emb.weight"]
    base_lr = args.lr if args.lr > 0 else 2e-4
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": base_lr * 0.25, "mult": 0.25},
            {"params": singer_params, "lr": base_lr * 5.0, "mult": 5.0},
        ],
        weight_decay=1e-4,
    )
    mel_bin_w = torch.ones((1, N_MELS_V2, 1), device=device, dtype=torch.float32)
    mel_bin_w[:, 45:, :] = 1.2
    use_bf16 = (device.type == "mps") and (not args.no_bf16)

    t0 = time.time()
    warmup = min(100, args.steps // 10)
    for step in range(1, args.steps + 1):
        model.train()
        if step <= warmup:
            lr_cur = base_lr * (step / max(warmup, 1))
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            lr_cur = 1e-5 + 0.5 * (base_lr - 1e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur * pg["mult"]

        batch = sample_new_batch(args.batch_size)
        loss, stats = compute_flow2_losses(model, batch, device, mel_bin_w, use_bf16=use_bf16)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        d_eff = min(0.995, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, pc in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(d_eff).add_(pc, alpha=1.0 - d_eff)

        if step % max(1, args.log_every) == 0 or step == 1 or step == args.steps:
            el = time.time() - t0
            print(
                f"[add-singer {step:4d}/{args.steps}] {el:5.1f}s | tot={stats['total']:.3f} "
                f"base={stats['base']:.3f} ref={stats['ref_l1']:.3f} df0={stats['df0']:.3f} uv={stats['uv']:.3f}",
                flush=True,
            )

    out_bin = Path(args.out_bin) if args.out_bin else (MODELS_DIR / "vox_flow2.bin")
    out_ckpt = Path(args.out_ckpt) if args.out_ckpt else (MODELS_DIR / "vox_flow2_best.pt")
    nbytes = export_voxflow2_bin(ema_model, out_bin)
    rt = verify_voxflow2_roundtrip(out_bin, ema_model)
    torch.save(
        {
            "step": args.steps,
            "n_singers": new_n,
            "singer_names": singer_names,
            "state_dict": ema_model.state_dict(),
        },
        out_ckpt,
    )
    if args.update_singer_names:
        sn_path = MODELS_DIR / "singer_names.json"
        payload = {
            "num_singers": new_n,
            "singers": singer_names,
            "id_to_name": {str(i): nm for i, nm in enumerate(singer_names)},
            "name_to_id": {nm: i for i, nm in enumerate(singer_names)},
        }
        sn_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[add-singer] Done! Exported {out_bin} ({nbytes:,} bytes, n_singers={new_n}) | "
        f"roundtrip max_mel_diff={rt['mel_max_diff_vs_f16_torch']:.2e}",
        flush=True,
    )


# =============================================================================
# Main Full 22-Singer Training Loop
# =============================================================================
def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("mps") if (torch.backends.mps.is_available() and not args.cpu) else torch.device("cpu")
    use_bf16 = (device.type == "mps") and (not args.no_bf16)
    print(
        f"[VOXFLOW2] device={device} | bf16={use_bf16} | torch={torch.__version__} | "
        f"steps={args.steps} | B={args.batch_size} | T={args.crop_frames} | lr={args.lr:.1e}",
        flush=True,
    )

    train_items, val_items, mel_mean, mel_std, corpus_stats = prepare_all_caches(workers=args.workers)
    mel_std = np.maximum(mel_std, 1e-5).astype(np.float32)

    model = VoxFlow2Conformer(n_singers=N_SINGERS_DEFAULT).to(device)
    model.mel_mean.copy_(torch.from_numpy(mel_mean).to(device))
    model.mel_std.copy_(torch.from_numpy(mel_std).to(device))

    step_offset = 0
    if args.resume:
        r_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(r_ckpt["state_dict"])
        model.to(device)
        step_offset = int(r_ckpt.get("step", 0))
        print(f"[resume] Loaded {args.resume} (prev_step={step_offset}, prev_score={r_ckpt.get('score', -1):.4f})", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    exp_bytes = expected_voxflow2_bytes(N_SINGERS_DEFAULT)
    print(
        f"[model] VoxFlow2Conformer params={n_params:,} | expected FP16 bin={exp_bytes:,} bytes ({exp_bytes/1e6:.2f} MB)",
        flush=True,
    )

    out_bin = MODELS_DIR / "vox_flow2.bin"
    out_ckpt = MODELS_DIR / "vox_flow2_best.pt"
    out_report = MODELS_DIR / "vox_flow2_report.json"

    if args.self_test:
        # 1. Verify binary export & pure-NumPy FP16 roundtrip parity
        tmp_bin = SANITY_DIR / "selftest_vox_flow2.bin"
        SANITY_DIR.mkdir(parents=True, exist_ok=True)
        nbytes = export_voxflow2_bin(model, tmp_bin)
        rt = verify_voxflow2_roundtrip(tmp_bin, model)
        print(
            f"[SelfTest] Export/Roundtrip OK: {nbytes:,} bytes | "
            f"dur_max={rt['dur_max_diff_vs_f16_torch']:.2e} pros_max={rt['pros_max_diff_vs_f16_torch']:.2e} "
            f"mel_max={rt['mel_max_diff_vs_f16_torch']:.2e}",
            flush=True,
        )
        tmp_bin.unlink(missing_ok=True)

        # 2. Benchmark MPS step speed
        batcher = Flow2StratifiedBatcher(train_items, crop_frames=args.crop_frames, seed=args.seed)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        mel_bin_w = torch.ones((1, N_MELS_V2, 1), device=device, dtype=torch.float32)
        mel_bin_w[:, 45:, :] = 1.2
        # Warmup 5 steps
        for _ in range(5):
            b = batcher.sample_batch(args.batch_size)
            loss, _ = compute_flow2_losses(model, b, device, mel_bin_w, use_bf16=use_bf16)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.time()
        n_bench = 20
        for _ in range(n_bench):
            b = batcher.sample_batch(args.batch_size)
            loss, _ = compute_flow2_losses(model, b, device, mel_bin_w, use_bf16=use_bf16)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        if device.type == "mps":
            torch.mps.synchronize()
        dt = time.time() - t0
        sps = n_bench / dt
        est_min = args.steps / sps / 60.0
        print(
            f"[SelfTest] Throughput (B={args.batch_size}, T={args.crop_frames}, bf16={use_bf16}): "
            f"{sps:.2f} step/s ({dt/n_bench*1000:.1f} ms/step) -> est {args.steps} steps = {est_min:.1f} min",
            flush=True,
        )
        # 3. Quick validation timing test
        tv0 = time.time()
        _ = evaluate_flow2_splits(model, val_items, device, sigma_infer=SIGMA_REF_INFER, compare_modes=False)
        if device.type == "mps":
            torch.mps.synchronize()
        print(f"[SelfTest] Full 36-file validation took {time.time() - tv0:.2f}s", flush=True)
        return

    ema_model = copy.deepcopy(model).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ema_params = list(ema_model.parameters())
    cur_params = list(model.parameters())

    def fast_ema_update(step: int) -> None:
        d = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_mul_(ema_params, d)
            torch._foreach_add_(ema_params, cur_params, alpha=1.0 - d)

    t_start = time.time()
    best_score = float("inf")
    best_step = 0
    best_source = "ema"
    history: List[Dict[str, Any]] = []
    last_step = 0

    if not args.eval_only:
        ref_params = [p for n, p in model.named_parameters() if n.startswith("ref_")]
        base_params = [p for n, p in model.named_parameters() if not n.startswith("ref_")]
        ref_lr_mult = args.ref_lr_mult
        optimizer = torch.optim.AdamW(
            [
                {"params": base_params, "lr": args.lr, "mult": 1.0},
                {"params": ref_params, "lr": args.lr * ref_lr_mult, "mult": ref_lr_mult},
            ],
            weight_decay=1e-4,
            betas=(0.9, 0.98),
        )
        batcher = Flow2StratifiedBatcher(train_items, crop_frames=args.crop_frames, seed=args.seed + step_offset)
        mel_bin_w = torch.ones((1, N_MELS_V2, 1), device=device, dtype=torch.float32)
        mel_bin_w[:, 45:, :] = 1.2

        prefetch = ThreadPoolExecutor(max_workers=1)
        next_fut = prefetch.submit(batcher.sample_batch, args.batch_size)

        max_steps = args.steps
        warmup_steps = min(args.warmup_steps, max_steps // 10)
        time_budget_s = args.max_minutes * 60.0
        log_t0 = time.time()

        for step in range(1, max_steps + 1):
            model.train()
            if step <= warmup_steps:
                lr_now = args.lr * (step / max(warmup_steps, 1))
            else:
                prog = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
                lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now * pg["mult"]

            batch = next_fut.result()
            if step < max_steps:
                next_fut = prefetch.submit(batcher.sample_batch, args.batch_size)

            loss, stats = compute_flow2_losses(
                model, batch, device, mel_bin_w, use_bf16=use_bf16, sigma_ref_train=args.sigma_ref_train
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            fast_ema_update(step)

            last_step = step_offset + step
            elapsed = time.time() - t_start

            if step % args.log_every == 0 or step == 1:
                if device.type == "mps":
                    torch.mps.synchronize()
                dt_log = time.time() - log_t0
                sps = (args.log_every if step > 1 else 1) / max(dt_log, 1e-6)
                print(
                    f"step {step:5d}/{max_steps} (tot {last_step}) | {elapsed/60.0:4.1f}m ({sps:4.1f} it/s) | lr={lr_now:.2e} | "
                    f"tot={stats['total']:.3f} base={stats['base']:.3f} dt={stats['base_dt']:.3f} "
                    f"ref={stats['ref_l1']:.3f} df0={stats['df0']:.3f} ddf0={stats['ddf0']:.3f} "
                    f"uv={stats['uv']:.3f} dur={stats['dur']:.3f}",
                    flush=True,
                )
                log_t0 = time.time()

            if step % args.val_every == 0 or step == max_steps or elapsed >= time_budget_s:
                eval_candidates = [("ema", ema_model)] if (step >= 500 or step_offset > 0) else [("raw", model)]
                if step == max_steps or elapsed >= time_budget_s:
                    eval_candidates = [("ema", ema_model), ("raw", model)]
                for src_tag, eval_mod in eval_candidates:
                    splits = evaluate_flow2_splits(
                        eval_mod, val_items, device, sigma_infer=args.sigma_infer, compare_modes=False
                    )
                    sv_m = splits["refsynth"]
                    hu_m = splits["human_combined"]
                    nu_m = splits["nus48e"]
                    gt_m = splits["gtsinger"]
                    # Balanced selection score across Ref Synth + Real Human + F0 precision
                    comb_score = (
                        0.40 * sv_m["mel_l1_e2e"]
                        + 0.30 * nu_m["mel_l1_e2e"]
                        + 0.30 * gt_m["mel_l1_e2e"]
                        + 0.002 * (0.5 * sv_m["f0_cents_mae"] + 0.5 * hu_m["f0_cents_mae"])
                    )
                    print(
                        f"  [VAL step {last_step:5d} ({src_tag})] score={comb_score:.4f}\n"
                        f"    Ref Synth (24): Mel={sv_m['mel_l1_e2e']:.4f} (base={sv_m['base_mel_l1']:.4f}, hf={sv_m['hf_mel_l1']:.4f}/{sv_m['base_hf_mel_l1']:.4f}) | "
                        f"F0={sv_m['f0_cents_mae']:.1f}c | UV={sv_m['uv_acc_pct']:.2f}% | Dur={sv_m['dur_log_mae']:.4f}\n"
                        f"    Human   (12): Mel={hu_m['mel_l1_e2e']:.4f} (base={hu_m['base_mel_l1']:.4f}, hf={hu_m['hf_mel_l1']:.4f}/{hu_m['base_hf_mel_l1']:.4f}) | "
                        f"F0={hu_m['f0_cents_mae']:.1f}c | UV={hu_m['uv_acc_pct']:.2f}% | Dur={hu_m['dur_log_mae']:.4f}\n"
                        f"      NUS-48E (6): Mel={nu_m['mel_l1_e2e']:.4f} (base={nu_m['base_mel_l1']:.4f}) | F0={nu_m['f0_cents_mae']:.1f}c | UV={nu_m['uv_acc_pct']:.2f}%\n"
                        f"      GTSing  (6): Mel={gt_m['mel_l1_e2e']:.4f} (base={gt_m['base_mel_l1']:.4f}) | F0={gt_m['f0_cents_mae']:.1f}c | UV={gt_m['uv_acc_pct']:.2f}%",
                        flush=True,
                    )
                    history.append({"step": last_step, "source": src_tag, "elapsed_sec": round(elapsed, 1), "score": comb_score, "splits": splits})
                    if comb_score < best_score:
                        best_score = comb_score
                        best_step = last_step
                        best_source = src_tag
                        nbytes = export_voxflow2_bin(eval_mod, out_bin)
                        torch.save(
                            {
                                "step": last_step,
                                "source": src_tag,
                                "score": comb_score,
                                "n_singers": N_SINGERS_DEFAULT,
                                "singer_names": SINGERS_22,
                                "metrics": splits,
                                "state_dict": eval_mod.state_dict(),
                            },
                            out_ckpt,
                        )
                        print(f"    -> [BEST] Saved {out_bin} ({nbytes:,} bytes) & {out_ckpt}", flush=True)

                if elapsed >= time_budget_s:
                    print(f"[budget] Reached wall-clock cap {args.max_minutes:.1f} min at step {last_step}.", flush=True)
                    break
                log_t0 = time.time()

        prefetch.shutdown(wait=False)

    train_wall_s = time.time() - t_start

    # Reload best checkpoint and run full final evaluation (base vs sigma=0.0 vs sigma=0.20)
    best_ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    ema_model.load_state_dict(best_ckpt["state_dict"])
    ema_model.to(device).eval()

    nbytes = export_voxflow2_bin(ema_model, out_bin)
    rt = verify_voxflow2_roundtrip(out_bin, ema_model)
    print(
        f"[Verify] FP16 roundtrip PASS: {nbytes:,} B | "
        f"dur={rt['dur_max_diff_vs_f16_torch']:.2e}, pros={rt['pros_max_diff_vs_f16_torch']:.2e}, "
        f"mel={rt['mel_max_diff_vs_f16_torch']:.2e} (vs f32 max={rt['mel_max_diff_vs_f32_torch']:.4f})",
        flush=True,
    )

    # Full held-out comparison: Base vs Refined(sigma=0.0) vs Refined(sigma_infer) vs Refined(0.20)
    final_splits = evaluate_flow2_splits(
        ema_model, val_items, device, sigma_infer=args.sigma_infer, compare_modes=True
    )
    splits_s20 = (
        evaluate_flow2_splits(ema_model, val_items, device, sigma_infer=0.20, compare_modes=False)
        if abs(args.sigma_infer - 0.20) > 1e-6
        else final_splits
    )

    # Dump 96-frame deterministic Rust parity fixture
    parity_meta = dump_flow2_parity_fixture(
        out_bin, val_items, SANITY_DIR, n_frames=96, sigma_infer=args.sigma_infer
    )
    print(
        f"[Parity] Dumped 96-frame fixture to {SANITY_DIR} | uid={parity_meta['uid']} "
        f"sigma={args.sigma_infer} mel_l1={parity_meta['mel_out_l1_vs_gt']:.4f} (base={parity_meta['base_mel_l1_vs_gt']:.4f})",
        flush=True,
    )

    # Render 4 held-out E2E validation reconstructions through vox_vocos_48k.bin
    e2e_vocos = render_e2e_vocos_sanity(ema_model, val_items, device, SANITY_DIR, sigma_infer=args.sigma_infer)
    print("\n=== 4 HELD-OUT E2E VOXFLOW2 + VOXVOC01 vs V1 VOXFLOW1 ===", flush=True)
    for slug, info in e2e_vocos.items():
        r = info["ref"]
        f2 = info["flow2"]
        f1 = info["flow1"]
        c1 = info["flow2_clean1"]
        line = (
            f"  [{slug:20s}] REF hf/rms={r['hf_over_rms']:.3f} fl={r['floor_p10_db']:5.1f}dB | "
            f"V2 Mel={f2['mel_l1']:.3f}(base={f2['base_mel_l1']:.3f}) HF={f2['hf_mel_l1']:.3f} "
            f"F0={f2['f0_cents_mae']:4.1f}c UV={f2['uv_acc_pct']:5.2f}% hf/rms={f2['hf_over_rms']:.3f} fl={f2['floor_p10_db']:5.1f}dB"
        )
        if c1 is not None:
            line += f" (clean1 fl={c1['floor_p10_db']:5.1f}dB)"
        if f1 is not None:
            line += (
                f" || V1 Mel={f1['mel_l1']:.3f} HF={f1['hf_mel_l1']:.3f} "
                f"F0={f1['f0_cents_mae']:4.1f}c UV={f1['uv_acc_pct']:5.2f}% hf/rms={f1['hf_over_rms']:.3f} fl={f1['floor_p10_db']:5.1f}dB"
            )
        print(line, flush=True)

    report = {
        "model": "VOXFLOW2_22SINGER_CONFORMER_SHALLOW_FLOW",
        "n_singers": N_SINGERS_DEFAULT,
        "params": n_params,
        "file_bytes": nbytes,
        "file_mb": round(nbytes / 1e6, 3),
        "best_step": int(best_ckpt["step"]),
        "best_source": best_ckpt.get("source", best_source),
        "total_steps": int(best_ckpt["step"]) if args.eval_only else last_step,
        "wall_seconds": round(train_wall_s, 2),
        "wall_minutes": round(train_wall_s / 60.0, 2),
        "model_path": str(out_bin),
        "ckpt_path": str(out_ckpt),
        "sigma_ref_train": args.sigma_ref_train,
        "sigma_infer": args.sigma_infer,
        "corpus": corpus_stats,
        "val_metrics": final_splits,
        "val_metrics_sigma020": splits_s20,
        "fp16_roundtrip": rt,
        "parity_fixture": parity_meta,
        "e2e_vocos_4clip": e2e_vocos,
        "history": history,
    }
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== FINAL VOXFLOW2 VALIDATION (Base vs Ref(0.0) vs Ref({args.sigma_infer:.2f}) vs Ref(0.20)) ===", flush=True)
    for split_k in ("refsynth", "human_combined", "nus48e", "gtsinger", "overall"):
        m = final_splits[split_k]
        m20 = splits_s20[split_k]
        print(
            f"  {split_k:15s}: Base={m['base_mel_l1']:.4f}(HF={m['base_hf_mel_l1']:.4f}) | "
            f"Ref(0.0)={m['ref0_mel_l1']:.4f}(HF={m['ref0_hf_mel_l1']:.4f}) | "
            f"Ref({args.sigma_infer:.2f})={m['mel_l1_e2e']:.4f}(HF={m['hf_mel_l1']:.4f}) | "
            f"Ref(0.20)={m20['mel_l1_e2e']:.4f}(HF={m20['hf_mel_l1']:.4f}) | "
            f"F0={m['f0_cents_mae']:.1f}c | UV={m['uv_acc_pct']:.2f}% | Dur={m['dur_log_mae']:.4f}",
            flush=True,
        )
    print(f"[Report] Wrote {out_report}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 22-singer VOXFLOW2 Conformer + Shallow-Diffusion Acoustic Model.")
    parser.add_argument("--steps", type=int, default=8000, help="Training steps.")
    parser.add_argument("--batch-size", type=int, default=12, help="Batch size.")
    parser.add_argument("--crop-frames", type=int, default=384, help="Frames per crop (384 = 1.92s).")
    parser.add_argument("--lr", type=float, default=4e-4, help="Peak learning rate.")
    parser.add_argument("--min-lr", type=float, default=1.5e-5, help="Final cosine LR.")
    parser.add_argument("--warmup-steps", type=int, default=400, help="Linear warmup steps.")
    parser.add_argument("--grad-clip", type=float, default=2.0, help="Gradient norm clip.")
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay.")
    parser.add_argument("--max-minutes", type=float, default=20.0, help="Wall-clock budget in minutes.")
    parser.add_argument("--workers", type=int, default=6, help="Cache load threads.")
    parser.add_argument("--log-every", type=int, default=200, help="Log interval.")
    parser.add_argument("--val-every", type=int, default=1000, help="Validation interval.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no-bf16", action="store_true", help="Disable bf16 autocast.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU.")
    parser.add_argument("--self-test", action="store_true", help="Run export/parity check + speed benchmark.")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate best checkpoint and regenerate exports/sanity.")
    parser.add_argument("--resume", type=str, default="", help="Resume training/polish from checkpoint .pt path.")
    parser.add_argument("--sigma-ref-train", type=float, default=0.12, help="Refiner training noise sigma.")
    parser.add_argument("--sigma-infer", type=float, default=0.10, help="Default refiner inference noise sigma.")
    parser.add_argument("--ref-lr-mult", type=float, default=1.0, help="LR multiplier for ref_* parameters.")

    # --add-singer CLI mode
    parser.add_argument("--add-singer", type=str, default="", help="Name of new/existing singer to fine-tune.")
    parser.add_argument("--npz-dir", type=str, default="", help="Directory of aligned .npz files for --add-singer.")
    parser.add_argument("--base-ckpt", type=str, default=str(MODELS_DIR / "vox_flow2_best.pt"), help="Base checkpoint for --add-singer.")
    parser.add_argument("--clean-studio", type=float, default=1.0, help="clean_studio scalar value for --add-singer clips.")
    parser.add_argument("--no-replay", action="store_true", help="Disable existing-corpus replay during --add-singer.")
    parser.add_argument("--out-bin", type=str, default="", help="Optional output .bin path for --add-singer.")
    parser.add_argument("--out-ckpt", type=str, default="", help="Optional output .pt path for --add-singer.")
    parser.add_argument("--update-singer-names", action="store_true", help="Update models/singer_names.json during --add-singer.")

    args = parser.parse_args()
    if args.add_singer:
        run_add_singer(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
