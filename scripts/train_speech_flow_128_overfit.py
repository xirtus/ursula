#!/usr/bin/env python3
"""128-Mel Rectified Flow Matching Speech Overfit & Intelligibility Gate.

Clean, self-contained PyTorch script (CUDA / MPS / CPU, zero MLX/SciPy/SoundFile deps)
that trains a RoPE Conformer Rectified Flow Matching acoustic model with F5-TTS Sway
Sampling (reusing the velocity-prediction flow design of `train_flow2_conformer.py` and
`train_voxflow3_128_reflow.py`) on up to `--max-utts` (default 20) aligned sentences:

  - Conditioned on frame-aligned `frame_phoneme_ids` + `frame_stress` + real 256-d C1
    `speaker_emb` + `f0` + `vuv` + `energy`.
  - Predicts velocity `v(x_t, t)` in normalized 128-mel space (48 kHz, n_fft=2048,
    hop=240, fmin=40, fmax=20000, HTK Slaney area-norm — exact match to VOXVOC03-128).
  - Enforces matched random-window cropping when utterances exceed `--max-crop-frames`.
  - Synthesizes predicted + GT copy-synthesis 48 kHz WAVs via `--vocoder-bin`
    (`load_voxvoc02_bin`) when provided, and always saves `pred_mel_*.npy`, `gt_mel_*.npy`,
    `overfit_report.json`, and a crisp PASS/FAIL intelligibility readiness table.

Example:
  python3 scripts/train_speech_flow_128_overfit.py \\
      --aligned-manifest data/aligned_train.jsonl \\
      --vocoder-bin models/ursula_voxvoc03_128_gold_48k.bin \\
      --max-utts 20 --steps 2000 --batch-size 4 --ode-steps 16 \\
      --out-dir out/flow128_overfit
"""

from __future__ import annotations

import argparse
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
        return (mel_raw - self.mel_mean[None, :, None]) / self.mel_std[None, :, None].clamp(min=1e-4)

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
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Rectified Flow Matching velocity loss (`x_t = (1-t)*x_0 + t*x_1`, `v_tgt = x_1 - x_0`)."""
        B = mel_raw.shape[0]
        x1 = self.normalize_mel(mel_raw.float())
        x0 = torch.randn_like(x1)
        t = sample_sway_times(B, device=x1.device, sway_coef=sway_coef)
        t3 = t.view(B, 1, 1)
        x_t = (1.0 - t3) * x0 + t3 * x1
        v_tgt = x1 - x0

        cond = self.build_cond(frame_ph, frame_st, speaker_emb, f0_hz, vuv, energy)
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

    @torch.no_grad()
    def sample_sway(
        self,
        frame_ph: torch.Tensor,
        frame_st: torch.Tensor,
        speaker_emb: torch.Tensor,
        f0_hz: torch.Tensor,
        vuv: torch.Tensor,
        energy: torch.Tensor,
        steps: int = 16,
        solver: str = "euler",
        sway_coef: float = DEFAULT_SWAY_COEF,
        seed: int = 1234,
    ) -> torch.Tensor:
        """Synthesize unnormalized 128-mel `[B, 128, T]` via Sway-sampled Euler or RK2 ODE."""
        B, T = frame_ph.shape
        device = frame_ph.device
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
            v1 = self.predict_velocity(x, t0_t, cond).float()
            if solver == "rk2":
                tm_t = torch.full((B,), 0.5 * (t0 + t1), device=device, dtype=torch.float32)
                x_mid = x + (0.5 * dt) * v1
                v2 = self.predict_velocity(x_mid, tm_t, cond).float()
                x = x + dt * v2
            else:
                x = x + dt * v1
        return self.denormalize_mel(x)


# ---------------------------------------------------------------------------
# Aligned 128-Mel Dataset Loading & Matched Window Collation
# ---------------------------------------------------------------------------
def load_aligned_utterances(
    manifest_path: Path,
    max_utts: int = 20,
    n_mels: int = N_MELS_128,
    require_speaker_emb: bool = True,
) -> List[Dict[str, Any]]:
    """Load up to `max_utts` aligned 48 kHz 128-mel utterances."""
    scan = scan_manifest_guard(manifest_path)
    entries = list(scan["train"])
    if not entries:
        raise RuntimeError(f"No train entries found in manifest: {manifest_path}")
    if max_utts > 0:
        entries = entries[: int(max_utts)]

    mel_fn = MelSpectrogramTorch(n_mels=n_mels, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    frame_dt = float(HOP_LENGTH) / float(SAMPLE_RATE)
    utts: List[Dict[str, Any]] = []

    for idx, ent in enumerate(entries):
        uid = str(ent.get("uid") or f"utt_{idx:03d}")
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


def compute_norm_stats(utts: Sequence[Dict[str, Any]], n_mels: int = N_MELS_128) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute per-bin 128-mel mean/std and scalar energy mean/std across the dataset."""
    mel_cat = np.concatenate([u["mel"] for u in utts], axis=1)
    eng_cat = np.concatenate([u["energy"] for u in utts], axis=0)
    mel_mean = mel_cat.mean(axis=1).astype(np.float32)
    mel_std = np.maximum(mel_cat.std(axis=1), 0.1).astype(np.float32)
    eng_mean = float(eng_cat.mean())
    eng_std = max(float(eng_cat.std()), 0.1)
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
    ode_steps: int = 16,
    solver: str = "euler",
    sway_coef: float = DEFAULT_SWAY_COEF,
    vocoder_bin: str = "",
    pass_mel_l1: float = 0.45,
    pass_mel_cos: float = 0.90,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Run Sway ODE synthesis on all utterances, save `.npy`/`.wav`, and print PASS/FAIL table."""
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
        uid = "".join(c if (c.isalnum() or c in "_-") else "_" for c in str(u["uid"]))
        ph_t = torch.from_numpy(u["frame_ph"])[None].to(device)
        st_t = torch.from_numpy(u["frame_st"])[None].to(device)
        sp_t = torch.from_numpy(u["speaker_emb"])[None].to(device)
        f0_t = torch.from_numpy(u["f0_hz"])[None].to(device)
        vv_t = torch.from_numpy(u["vuv"])[None].to(device)
        en_t = torch.from_numpy(u["energy"])[None].to(device)

        pred_t = model.sample_sway(
            ph_t, st_t, sp_t, f0_t, vv_t, en_t,
            steps=ode_steps, solver=solver, sway_coef=sway_coef, seed=seed + i,
        )
        pred_mel = pred_t[0].detach().cpu().numpy().astype(np.float32)
        gt_mel = u["mel"]

        mel_l1 = float(np.mean(np.abs(pred_mel - gt_mel)))
        mel_cos_raw = _safe_frame_cosine(pred_mel, gt_mel)
        mel_cos_norm = _safe_frame_cosine((pred_mel - mean_np) / std_np, (gt_mel - mean_np) / std_np)

        pred_mel_p = mels_dir / f"pred_mel_{i:02d}_{uid}.npy"
        gt_mel_p = mels_dir / f"gt_mel_{i:02d}_{uid}.npy"
        np.save(pred_mel_p, pred_mel)
        np.save(gt_mel_p, gt_mel)

        pred_wav_path = ""
        gt_wav_path = ""
        if voc is not None:
            with torch.no_grad():
                gt_mel_t = torch.from_numpy(gt_mel)[None].to(device)
                wav_pred = voc(pred_t.float(), f0_t.float(), seed=seed + i)[0].cpu().numpy()
                wav_gt = voc(gt_mel_t.float(), f0_t.float(), seed=seed + i)[0].cpu().numpy()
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
                "n_frames": int(u["n_frames"]),
                "dur_s": round(float(u["n_frames"]) * float(HOP_LENGTH) / float(SAMPLE_RATE), 3),
                "voiced_frames": int(np.sum(u["vuv"] > 0.5)),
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
    n_pass = sum(1 for r in rows if r["pass"])
    gate_pass = (mean_l1 <= pass_mel_l1) and (mean_cos_norm >= pass_mel_cos)

    print("\n=== 128-Mel Speech Flow Overfit Gate ===", flush=True)
    print(f"{'Idx':>3}  {'UID':<24} {'Dur(s)':>6} {'MelL1':>8} {'CosNorm':>8} {'CosRaw':>8} {'Status':>6}", flush=True)
    print("-" * 72, flush=True)
    for r in rows:
        st = "PASS" if r["pass"] else "FAIL"
        print(
            f"{r['idx']:>3}  {str(r['uid'])[:24]:<24} {r['dur_s']:>6.2f} "
            f"{r['mel_l1']:>8.4f} {r['mel_cos_norm']:>8.4f} {r['mel_cos_raw']:>8.4f} {st:>6}",
            flush=True,
        )
    print("-" * 72, flush=True)
    print(
        f"OVERALL: {n_pass}/{len(rows)} utts pass | mean_mel_l1={mean_l1:.4f} "
        f"(<= {pass_mel_l1:.2f}) | mean_cos_norm={mean_cos_norm:.4f} (>= {pass_mel_cos:.2f}) "
        f"| mean_cos_raw={mean_cos_raw:.4f} | GATE={'PASS' if gate_pass else 'FAIL'}",
        flush=True,
    )
    if voc is not None:
        print(f"WAVs written to: {wavs_dir} (pred_*.wav vs gt_copy_*.wav)", flush=True)
    else:
        print(f"Mel arrays written to: {mels_dir} (no --vocoder-bin supplied)", flush=True)

    return {
        "n_utts": len(rows),
        "n_pass": n_pass,
        "gate_pass": bool(gate_pass),
        "mean_mel_l1": round(mean_l1, 5),
        "mean_cos_norm": round(mean_cos_norm, 5),
        "mean_cos_raw": round(mean_cos_raw, 5),
        "pass_mel_l1": float(pass_mel_l1),
        "pass_mel_cos": float(pass_mel_cos),
        "ode_steps": int(ode_steps),
        "solver": str(solver),
        "sway_coef": float(sway_coef),
        "vocoder_bin": str(vocoder_bin),
        "utterances": rows,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="128-mel Rectified Flow Matching Conformer + 20-sentence Overfit Gate"
    )
    p.add_argument("--aligned-manifest", type=str, required=True, help="JSON/JSONL manifest with aligned phoneme IDs")
    p.add_argument("--vocoder-bin", type=str, default="", help="Optional VOXVOC02 128-mel .bin for WAV synthesis")
    p.add_argument("--out-dir", type=str, default="out/speech_flow_128_overfit")
    p.add_argument("--max-utts", type=int, default=20)
    p.add_argument("--n-mels", type=int, default=N_MELS_128, choices=[128])
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-crop-frames", type=int, default=800)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=768)
    p.add_argument("--conv-k", type=int, default=15)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--ode-steps", type=int, default=16)
    p.add_argument("--solver", choices=["euler", "rk2"], default="euler")
    p.add_argument("--sway-coef", type=float, default=DEFAULT_SWAY_COEF)
    p.add_argument("--pass-mel-l1", type=float, default=0.45)
    p.add_argument("--pass-mel-cos", type=float, default=0.90)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--bf16", action="store_true")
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
    device = resolve_device(args.device)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    require_spk = not bool(args.allow_fallback_speaker_emb)

    print(
        f"[config] flow128 n_mels={args.n_mels} n_fft=2048 hop={HOP_LENGTH} sr={SAMPLE_RATE} "
        f"device={device} bf16={bool(args.bf16)} max_utts={args.max_utts} steps={args.steps} "
        f"ode_steps={args.ode_steps} solver={args.solver} sway_coef={args.sway_coef} "
        f"require_speaker_emb={require_spk}",
        flush=True,
    )

    utts = load_aligned_utterances(
        Path(args.aligned_manifest),
        max_utts=int(args.max_utts),
        n_mels=int(args.n_mels),
        require_speaker_emb=require_spk,
    )
    mel_mean, mel_std, eng_mean, eng_std = compute_norm_stats(utts, n_mels=int(args.n_mels))
    print(f"[data] Loaded {len(utts)} aligned utterances ({sum(u['n_frames'] for u in utts)} total frames)", flush=True)

    model = SpeechFlow128Conformer(
        n_mels=int(args.n_mels),
        d_model=int(args.d_model),
        n_heads=int(args.n_heads),
        ff_dim=int(args.ff_dim),
        conv_k=int(args.conv_k),
        n_layers=int(args.n_layers),
    ).to(device)
    with torch.no_grad():
        model.mel_mean.copy_(torch.from_numpy(mel_mean).to(device))
        model.mel_std.copy_(torch.from_numpy(mel_std).to(device))
        model.energy_mean.fill_(eng_mean)
        model.energy_std.fill_(eng_std)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] SpeechFlow128Conformer params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    total_steps = max(1, int(args.steps))

    def _lr_lambda(step: int) -> float:
        p = min(1.0, max(0.0, float(step) / float(total_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    losses: List[float] = []
    model.train()
    for step in range(1, total_steps + 1):
        batch = sample_matched_batch(
            utts,
            batch_size=int(args.batch_size),
            max_crop_frames=int(args.max_crop_frames),
            rng=rng,
            n_mels=int(args.n_mels),
        )
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with make_autocast_ctx(device, bool(args.bf16)):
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
            )
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip))
        opt.step()
        sched.step()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lv = float(comps["total"])
        if not math.isfinite(lv):
            raise FloatingPointError(f"Non-finite flow loss at step {step}: {lv}")
        losses.append(lv)
        if step == 1 or step % int(args.log_every) == 0 or step == total_steps:
            print(
                f"[flow128 {step:5d}/{total_steps}] total={lv:.4f} v_mse={comps['v_mse']:.4f} "
                f"v_l1={comps['v_l1']:.4f} x1_l1={comps['x1_l1']:.4f} "
                f"grad={float(gn):.3f} ({dt_ms:.1f} ms/step)",
                flush=True,
            )

    ckpt_path = out_dir / "speech_flow_128.pt"
    torch.save(
        {
            "n_mels": int(args.n_mels),
            "d_model": int(args.d_model),
            "n_heads": int(args.n_heads),
            "ff_dim": int(args.ff_dim),
            "conv_k": int(args.conv_k),
            "n_layers": int(args.n_layers),
            "step": total_steps,
            "model": model.state_dict(),
        },
        ckpt_path,
    )

    eval_report = evaluate_and_render(
        model=model,
        utts=utts,
        out_dir=out_dir,
        device=device,
        ode_steps=int(args.ode_steps),
        solver=str(args.solver),
        sway_coef=float(args.sway_coef),
        vocoder_bin=str(args.vocoder_bin),
        pass_mel_l1=float(args.pass_mel_l1),
        pass_mel_cos=float(args.pass_mel_cos),
        seed=int(args.seed) + 1000,
    )
    report = {
        "n_mels": int(args.n_mels),
        "params": n_params,
        "steps": total_steps,
        "losses": losses,
        "ckpt_path": str(ckpt_path),
        "eval": eval_report,
    }
    report_path = out_dir / "overfit_report.json"
    atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
    print(f"[done] Saved ckpt={ckpt_path} report={report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
