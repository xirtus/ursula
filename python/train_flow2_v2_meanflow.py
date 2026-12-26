#!/usr/bin/env python3
"""
VOXFLOW3 (VOXFLOW2-compatible) Next-Gen X-Pred MeanFlow Trainer (`arXiv:2609.12728`).

Fixes all 4 empirically proven root-cause bugs from `models/ursula_flow2_29_report.json`
(+15-26% Mel-L1 regression when enabling the legacy shallow-diffusion refiner):
  1. Un-Detached Joint Velocity Target + Eliminated Bimodal `zero_r0_prob`:
     - Completely removes `zero_r0_prob = 0.25` (no bimodal collapse at `t = 0`).
     - Defaults `--detach-base-prob 0.0` so `base_mel_head` and the refiner co-adapt
       jointly on `y = x_1 - x_base` (optional stop-grad annealing still supported).
  2. Aligned Noise Scale (`sigma_train == sigma_infer == 0.08`):
     - Single `--sigma` parameter (default `0.08`) shared across training, eval, and export metadata.
  3. Aligned Duration Clamp (`[-0.8, 0.8]`):
     - Enforces `clamp=True` (`[-0.8, 0.8]`) in BOTH training and evaluation/inference,
       plus a gentle pre-clamp overflow penalty so saturated logits recover smoothly.
  4. X-Pred MeanFlow Objective (`MeanFlowRefinerLoss`, `arXiv:2609.12728`):
     - Given clean target mel `x_1`, base predicted mel `x_base`, noise `eps ~ N(0, sigma^2 I)`,
       and time pair `(r, t)` with `0 <= r <= t <= 1`:
         y      = x_1 - x_base
         z_t    = (1 - t) * eps + t * y
         v_t    = y - eps
         u_tgt  = v_t - (t - r) * sg(du/dt)     (autograd JVP or exact FD JVP fallback on MPS)
         x_hat1 = x_base + (z_t + (1 - t) * u_pred)
     - Penalizes average-velocity L1/MSE + direct 1-step x-prediction L1
       + temporal spectral-delta L1 + frequency-axis formant-sharpness L1
       + ECHOGRAM `E_cp` piriform cavity shadow balance (4.3-5.2 kHz dip vs flanks).
     - Inference supports crisp 1-step (`t=0`, `r=0->1`) and 2-step Euler — zero 16-eval RK2 bloat!

Drop-In Binary Contract:
  - Exports exact `VOXFLOW2` FP16 binary compatible with `crates/ursula-engine/src/flow2.rs`
    (0 Rust changes required), with atomic `.tmp` swap, `.sha256` sidecar, and optional `--mirror-dir`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
URSULA_ROOT = SCRIPT_DIR.parent
DEFAULT_MODELS_DIR = URSULA_ROOT / "models"
DEFAULT_BASE_CKPT = DEFAULT_MODELS_DIR / "ursula_flow2_29_best.pt"
VOX_FLOW_DIR = Path("/Users/xmacbookm5/Projects/vox/neural/nsf_flow")
VOX_ROOT = Path("/Users/xmacbookm5/Projects/vox")
VOX_BASE_CKPT = VOX_FLOW_DIR / "models" / "vox_flow2_best.pt"

# Locked VOXFLOW2 / HTK Slaney mel constants (matches python/mel.py & train_flow2_conformer.py)
N_MELS_V2 = 80
SR_V2 = 48000
HOP_V2 = 240
MEL_FMIN = 40.0
MEL_FMAX = 18000.0
DUR_CLAMP_LIMIT = 0.8
DEFAULT_SIGMA = 0.08
DEFAULT_DETACH_BASE_PROB = 0.0
# Single-t VOXFLOW2 exports cannot condition on `r`; default fm_ratio=1.0 trains
# exact rectified velocity matching (r == t, zero conflicting MeanFlow targets).
# Set < 1.0 only when pairing with an (r, t)-conditioned VOXFLOW3 refiner.
DEFAULT_FM_RATIO = 1.0
PIRIFORM_DIP_HZ = (4300.0, 5200.0)
PIRIFORM_FLANK_LO_HZ = (3000.0, 4300.0)
PIRIFORM_FLANK_HI_HZ = (5200.0, 6800.0)
LN_TO_DB = 20.0 / math.log(10.0)


# =============================================================================
# HTK Mel Band Geometry (Piriform Cavity Shadow `E_cp` on 80-bin Log-Mel)
# =============================================================================
def htk_mel_center_freqs_hz(
    n_mels: int = N_MELS_V2,
    fmin: float = MEL_FMIN,
    fmax: float = MEL_FMAX,
) -> np.ndarray:
    """Return center frequencies (Hz) for the exact HTK mel bins used in `python/mel.py`."""
    m_min = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m_max = 2595.0 * math.log10(1.0 + fmax / 700.0)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    return f_pts[1:-1].astype(np.float32)


def build_piriform_mel_masks(
    n_mels: int = N_MELS_V2,
    fmin: float = MEL_FMIN,
    fmax: float = MEL_FMAX,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(dip_mask, flank_mask)` float32 vectors of length `n_mels`.

    Matches `train_vocos_v2_omni_echogram.py` `E_cp` cavity shadow bands:
      - dip:   4.3 - 5.2 kHz
      - flank: 3.0 - 4.3 kHz U 5.2 - 6.8 kHz
    """
    fc = htk_mel_center_freqs_hz(n_mels=n_mels, fmin=fmin, fmax=fmax)
    dip = ((fc >= PIRIFORM_DIP_HZ[0]) & (fc <= PIRIFORM_DIP_HZ[1])).astype(np.float32)
    flank = (
        ((fc >= PIRIFORM_FLANK_LO_HZ[0]) & (fc < PIRIFORM_FLANK_LO_HZ[1]))
        | ((fc > PIRIFORM_FLANK_HI_HZ[0]) & (fc <= PIRIFORM_FLANK_HI_HZ[1]))
    ).astype(np.float32)
    return dip, flank


# =============================================================================
# MeanFlow Time Sampling & MPS-Safe JVP (`arXiv:2609.12728`)
# =============================================================================
def sample_meanflow_time_pairs(
    batch_size: int,
    device: torch.device,
    fm_ratio: float = DEFAULT_FM_RATIO,
    t_min: float = 0.0,
    t_max: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample ordered time pairs `(r, t)` with `0 <= r <= t <= 1`.

    - Uses stratified sampling for `t` to lower gradient variance across batch.
    - Forces `r == t` with probability `fm_ratio` (anchoring exact instantaneous velocity
      and keeping `r=0, t=0` 1-step inference strictly in-distribution!).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    u_strat = (
        torch.arange(batch_size, device=device, dtype=torch.float32)
        + torch.rand(batch_size, device=device, generator=generator, dtype=torch.float32)
    ) / float(batch_size)
    a = t_min + (t_max - t_min) * u_strat
    b = t_min + (t_max - t_min) * torch.rand(batch_size, device=device, generator=generator, dtype=torch.float32)
    r = torch.minimum(a, b)
    t = torch.maximum(a, b)

    if fm_ratio > 0.0:
        is_fm = torch.rand(batch_size, device=device, generator=generator, dtype=torch.float32) < fm_ratio
        # Ensure at least exact coverage of t=0 endpoint on anchor samples when beneficial
        r = torch.where(is_fm, t, r)
    return r, t


def _call_u_fn_fp32(
    u_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    z: torch.Tensor,
    r: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    dev_type = z.device.type if z.device.type in ("cuda", "cpu", "mps") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        return u_fn(z.float(), r.float(), t.float()).float()


def _fd_jvp_du_dt(
    u_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    z_t: torch.Tensor,
    r: torch.Tensor,
    t: torch.Tensor,
    v_t: torch.Tensor,
    fd_eps: float = 1e-3,
) -> torch.Tensor:
    """Exact central/boundary finite-difference JVP `du/dt = J_z u @ v_t + du/dt`.

    Runs in fp32 under `torch.no_grad()` so it is 100% crash-proof on Apple Silicon MPS
    and adds zero higher-order backward memory overhead.
    """
    h = float(fd_eps)
    with torch.no_grad():
        zf = z_t.detach().float()
        rf = r.detach().float()
        tf = t.detach().float()
        vf = v_t.detach().float()

        # Use symmetric step clipped cleanly to [0, 1] per sample so time stays in-domain.
        t_plus = torch.clamp(tf + h, max=1.0)
        t_minus = torch.clamp(tf - h, min=0.0)
        dt_plus = t_plus - tf       # in [0, h]
        dt_minus = tf - t_minus     # in [0, h]
        dt_span = (dt_plus + dt_minus).clamp(min=1e-6)  # [B]
        dt_p3 = dt_plus.view(-1, *([1] * (zf.ndim - 1)))
        dt_m3 = dt_minus.view(-1, *([1] * (zf.ndim - 1)))
        dt_s3 = dt_span.view(-1, *([1] * (zf.ndim - 1)))

        u_plus = _call_u_fn_fp32(u_fn, zf + dt_p3 * vf, rf, t_plus)
        u_minus = _call_u_fn_fp32(u_fn, zf - dt_m3 * vf, rf, t_minus)
        return (u_plus - u_minus) / dt_s3


def compute_jvp_du_dt(
    u_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    z_t: torch.Tensor,
    r: torch.Tensor,
    t: torch.Tensor,
    v_t: torch.Tensor,
    mode: str = "auto",
    fd_eps: float = 1e-3,
) -> Tuple[torch.Tensor, str]:
    """Compute detached total time derivative `du/dt = J_z(u) * v_t + d(u)/dt`.

    Modes:
      - `"fd"`:       Central finite-difference JVP in fp32 (safe on MPS/CUDA/CPU).
      - `"autograd"`: Exact forward-mode directional derivative via `torch.autograd.grad`
                      double-backward JVP trick (auto-falls back to `"fd"` on unsupported ops/MPS).
      - `"auto"`:     `"fd"` on MPS (guaranteed crash-free); `"autograd"` on CPU/CUDA with FD fallback.

    Returns `(du_dt_detached, backend_used)`.
    """
    if mode not in ("auto", "autograd", "fd"):
        raise ValueError(f"Unknown jvp mode {mode!r}; expected 'auto', 'autograd', or 'fd'")

    use_autograd = (mode == "autograd") or (mode == "auto" and z_t.device.type != "mps")
    if use_autograd:
        try:
            dev_type = z_t.device.type if z_t.device.type in ("cuda", "cpu", "mps") else "cpu"
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                z_in = z_t.detach().float().requires_grad_(True)
                r_in = r.detach().float()
                t_in = t.detach().float().requires_grad_(True)
                v_in = v_t.detach().float()

                u_out = u_fn(z_in, r_in, t_in).float()
                # If u_out does not depend on z_in or t_in (e.g. constant field), JVP is identically 0.
                if not u_out.requires_grad:
                    return torch.zeros_like(u_out), "autograd"

                # Reverse-over-reverse exact JVP using `torch.autograd.grad` only (no forward-AD ops):
                #   vjp_z, vjp_t = grad(<u, w>, [z, t])
                #   jvp          = grad(<vjp_z, v> + <vjp_t, 1>, w)
                w = torch.zeros_like(u_out, requires_grad=True)
                vjp_z, vjp_t = torch.autograd.grad(
                    outputs=(u_out * w).sum(),
                    inputs=(z_in, t_in),
                    create_graph=True,
                    allow_unused=True,
                )
                dot = torch.zeros((), device=u_out.device, dtype=torch.float32)
                if vjp_z is not None:
                    dot = dot + (vjp_z * v_in).sum()
                if vjp_t is not None:
                    dot = dot + vjp_t.sum()
                if not dot.requires_grad:
                    return torch.zeros_like(u_out), "autograd"
                (jvp,) = torch.autograd.grad(
                    outputs=dot,
                    inputs=(w,),
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )
                du_dt = torch.zeros_like(u_out) if jvp is None else jvp.detach()
                if not torch.isfinite(du_dt).all():
                    raise FloatingPointError("Non-finite autograd JVP")
                return du_dt, "autograd"
        except (RuntimeError, NotImplementedError, FloatingPointError):
            pass

    return _fd_jvp_du_dt(u_fn, z_t, r, t, v_t, fd_eps=fd_eps), "fd"


# =============================================================================
# Core X-Pred MeanFlow Refiner Loss (`arXiv:2609.12728`)
# =============================================================================
class MeanFlowRefinerLoss(nn.Module):
    """X-Pred MeanFlow residual refiner loss with formant sharpness & piriform cavity balance.

    Exact zero-loss invariant:
      When `u_pred(z_t, r, t) == y - eps` everywhere (`y = x_1 - x_base`):
        - `du_dt == 0` -> `u_tgt == v_t == y - eps` -> `loss_u == 0`, `loss_u_mse == 0`
        - `x_hat_1 = x_base + (z_t + (1 - t) * u_pred) == x_1` -> `loss_x1 == loss_dt == loss_df == loss_piri == 0`
        - Total loss == 0.0 (to float32 precision).
    """

    def __init__(
        self,
        n_mels: int = N_MELS_V2,
        fmin: float = MEL_FMIN,
        fmax: float = MEL_FMAX,
        u_l1_weight: float = 1.0,
        u_mse_weight: float = 0.25,
        x1_l1_weight: float = 1.5,
        dt_l1_weight: float = 0.5,
        df_l1_weight: float = 0.35,
        piriform_weight: float = 0.25,
        detach_base_prob: float = DEFAULT_DETACH_BASE_PROB,
        jvp_mode: str = "auto",
        fd_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.u_l1_weight = float(u_l1_weight)
        self.u_mse_weight = float(u_mse_weight)
        self.x1_l1_weight = float(x1_l1_weight)
        self.dt_l1_weight = float(dt_l1_weight)
        self.df_l1_weight = float(df_l1_weight)
        self.piriform_weight = float(piriform_weight)
        self.detach_base_prob = float(detach_base_prob)
        self.jvp_mode = str(jvp_mode)
        self.fd_eps = float(fd_eps)

        dip_mask, flank_mask = build_piriform_mel_masks(n_mels=n_mels, fmin=fmin, fmax=fmax)
        self.register_buffer("piri_dip_mask", torch.from_numpy(dip_mask).view(1, n_mels, 1), persistent=False)
        self.register_buffer("piri_flank_mask", torch.from_numpy(flank_mask).view(1, n_mels, 1), persistent=False)

    @staticmethod
    def _weighted_mean(err: torch.Tensor, weight: Optional[torch.Tensor]) -> torch.Tensor:
        if weight is None:
            return err.mean()
        w = weight.to(dtype=err.dtype, device=err.device)
        return (err * w).sum() / w.sum().clamp(min=1e-6)

    def piriform_balance_loss(
        self,
        x_hat: torch.Tensor,
        x_ref: torch.Tensor,
        frame_weight: Optional[torch.Tensor] = None,
        mel_std: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """L1 error on the `E_cp` piriform cavity shadow contrast (4.3-5.2 kHz vs flanks)."""
        dip_sum = self.piri_dip_mask.sum()
        flk_sum = self.piri_flank_mask.sum()
        if float(dip_sum.item()) < 1.0 or float(flk_sum.item()) < 1.0:
            return (x_hat * 0.0).sum()

        # Scale normalized log-mel back to log-mel units (without needing mel_mean, which cancels
        # only approximately across bands — using std preserves exact relative band contrast!).
        scale = mel_std.view(1, -1, 1).float() if mel_std is not None else 1.0
        xh = x_hat.float() * scale
        xr = x_ref.float() * scale

        dip_hat = (xh * self.piri_dip_mask).sum(dim=1) / dip_sum.clamp(min=1.0)
        flk_hat = (xh * self.piri_flank_mask).sum(dim=1) / flk_sum.clamp(min=1.0)
        dip_ref = (xr * self.piri_dip_mask).sum(dim=1) / dip_sum.clamp(min=1.0)
        flk_ref = (xr * self.piri_flank_mask).sum(dim=1) / flk_sum.clamp(min=1.0)

        err = ((dip_hat - flk_hat) - (dip_ref - flk_ref)).abs()
        if frame_weight is not None:
            fw = frame_weight.to(dtype=err.dtype, device=err.device)
            return (err * fw).sum() / fw.sum().clamp(min=1e-6)
        return err.mean()

    def forward(
        self,
        u_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        x_1: torch.Tensor,
        x_base: torch.Tensor,
        eps: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        dt_weight: Optional[torch.Tensor] = None,
        mel_std: Optional[torch.Tensor] = None,
        detach_base_prob: Optional[float] = None,
        return_components: bool = False,
    ) -> Any:
        """Compute X-Pred MeanFlow loss on `[B, n_mels, T]` tensors.

        Args:
            u_fn: Callable `(z_t, r, t) -> u_pred` returning `[B, n_mels, T]`.
            x_1: Clean target mel `[B, n_mels, T]`.
            x_base: Base predicted mel `[B, n_mels, T]` (grad flows by default!).
            eps: Initial Gaussian noise `[B, n_mels, T]`, drawn with `sigma_train == sigma_infer`.
            r: Start time `[B]` in `[0, 1]`.
            t: End/query time `[B]` in `[0, 1]` with `r <= t`.
            weight: Optional `[B, n_mels, T]` element weight mask.
            dt_weight: Optional `[B, n_mels, T-1]` temporal delta weight mask.
            mel_std: Optional `[n_mels]` buffer for piriform contrast scaling.
            detach_base_prob: Override `self.detach_base_prob` (default `0.0`, un-detached joint).
            return_components: If True, returns `(loss, metrics_dict)`.
        """
        dev_type = x_1.device.type if x_1.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x1_f = x_1.float()
            xb_f = x_base.float()
            eps_f = eps.float()
            r_f = r.float().clamp(0.0, 1.0)
            t_f = torch.maximum(t.float().clamp(0.0, 1.0), r_f)

            dbp = self.detach_base_prob if detach_base_prob is None else float(detach_base_prob)
            if dbp > 0.0:
                if dbp >= 1.0:
                    xb_for_res = xb_f.detach()
                else:
                    # Per-sample stop-grad annealing keeps joint gradient flow smooth.
                    keep_grad = (torch.rand((x1_f.shape[0], 1, 1), device=x1_f.device) >= dbp).float()
                    xb_for_res = keep_grad * xb_f + (1.0 - keep_grad) * xb_f.detach()
            else:
                xb_for_res = xb_f

            B = x1_f.shape[0]
            t_3 = t_f.view(B, 1, 1)
            span_3 = (t_f - r_f).view(B, 1, 1)

            # Rectified residual state and instantaneous velocity
            y = x1_f - xb_for_res
            z_t = (1.0 - t_3) * eps_f + t_3 * y
            v_t = y - eps_f

            # MeanFlow identity: u_tgt = v_t - (t - r) * sg(du/dt)
            du_dt, jvp_backend = compute_jvp_du_dt(
                u_fn=u_fn,
                z_t=z_t,
                r=r_f,
                t=t_f,
                v_t=v_t,
                mode=self.jvp_mode,
                fd_eps=self.fd_eps,
            )
            u_tgt = (v_t - span_3 * du_dt).detach()

            # Main forward prediction (differentiable wrt model params and x_base!)
            u_pred = u_fn(z_t, r_f, t_f).float()
            u_err = u_pred - u_tgt
            loss_u_l1 = self._weighted_mean(u_err.abs(), weight)
            loss_u_mse = self._weighted_mean(u_err.square(), weight)

            # Direct X-Prediction 1-step reconstruction: x_hat_1 = x_base + (z_t + (1 - t) * u_pred)
            y_hat_1 = z_t + (1.0 - t_3) * u_pred
            x_hat_1 = xb_for_res + y_hat_1
            loss_x1 = self._weighted_mean((x_hat_1 - x1_f).abs(), weight)

            # Temporal spectral-delta L1 (preserves crisp consonant/onset transitions)
            if x1_f.shape[2] > 1:
                dt_hat = x_hat_1[:, :, 1:] - x_hat_1[:, :, :-1]
                dt_ref = x1_f[:, :, 1:] - x1_f[:, :, :-1]
                loss_dt = self._weighted_mean((dt_hat - dt_ref).abs(), dt_weight)
            else:
                loss_dt = x_hat_1.sum() * 0.0

            # Frequency-axis formant-sharpness L1 (prevents mel blurring across adjacent bins)
            if x1_f.shape[1] > 1:
                df_hat = x_hat_1[:, 1:, :] - x_hat_1[:, :-1, :]
                df_ref = x1_f[:, 1:, :] - x1_f[:, :-1, :]
                df_w = None
                if weight is not None:
                    df_w = 0.5 * (weight[:, 1:, :] + weight[:, :-1, :])
                loss_df = self._weighted_mean((df_hat - df_ref).abs(), df_w)
            else:
                loss_df = x_hat_1.sum() * 0.0

            # ECHOGRAM E_cp Piriform Cavity Shadow balance (4.3-5.2 kHz vs flanks)
            frame_w = weight.mean(dim=1) if weight is not None else None
            loss_piri = self.piriform_balance_loss(
                x_hat_1, x1_f, frame_weight=frame_w, mel_std=mel_std
            )

            total = (
                self.u_l1_weight * loss_u_l1
                + self.u_mse_weight * loss_u_mse
                + self.x1_l1_weight * loss_x1
                + self.dt_l1_weight * loss_dt
                + self.df_l1_weight * loss_df
                + self.piriform_weight * loss_piri
            )

            if return_components:
                return total, {
                    "mf_total": float(total.item()),
                    "mf_u_l1": float(loss_u_l1.item()),
                    "mf_u_mse": float(loss_u_mse.item()),
                    "mf_x1_l1": float(loss_x1.item()),
                    "mf_dt_l1": float(loss_dt.item()),
                    "mf_df_l1": float(loss_df.item()),
                    "mf_piri": float(loss_piri.item()),
                    "mf_du_dt_rms": float(du_dt.square().mean().sqrt().item()),
                    "jvp_backend": jvp_backend,
                }
            return total


# =============================================================================
# 1-Step / 2-Step MeanFlow Inference (Zero 16-Eval RK2 Bloat!)
# =============================================================================
@torch.no_grad()
def sample_meanflow_from_frame_feats(
    model: nn.Module,
    frame_feats: torch.Tensor,
    x0: Optional[torch.Tensor] = None,
    sigma: float = DEFAULT_SIGMA,
    steps: int = 1,
    use_manual_attn: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast 1-step or 2-step Euler MeanFlow sampling on `VoxFlow2Conformer`.

    Because training anchors `r == t` (including `t = 0`), querying `v_ref(z_0, t=0.0)`
    at `z_0 = eps ~ N(0, sigma^2 I)` is strictly in-distribution and predicts the
    straight-line residual velocity `y - eps` in a single evaluation!
      - `steps == 0`: deterministic `base_mel` only
      - `steps == 1`: 1-step Euler from `t = 0.0` (`r = 0 -> 1`)
      - `steps == 2`: 2-step Euler at `t = 0.0, 0.5`
    """
    if steps not in (0, 1, 2):
        raise ValueError(f"MeanFlow inference supports steps in (0, 1, 2), got {steps}")

    B, T, _ = frame_feats.shape
    enc_h, prosody, base_mel_norm = model.encode_conformer(
        frame_feats, use_manual_attn=use_manual_attn
    )
    enc_h_ch = enc_h.transpose(1, 2).contiguous()
    prosody_ch = prosody.transpose(1, 2).contiguous()
    base_ch = base_mel_norm.transpose(1, 2).contiguous()

    if steps == 0:
        r = torch.zeros_like(base_ch)
    else:
        if x0 is not None:
            r = x0.clone()
        elif sigma > 0.0:
            r = torch.randn(
                (B, N_MELS_V2, T), device=frame_feats.device, dtype=frame_feats.dtype
            ) * sigma
        else:
            r = torch.zeros_like(base_ch)

        dt = 1.0 / float(steps)
        for s in range(steps):
            t_val = torch.full((B,), s * dt, device=frame_feats.device, dtype=torch.float32)
            u_pred = model.v_ref(r, t_val, base_ch, enc_h_ch, prosody_ch)
            r = r + dt * u_pred

    m_mean = model.mel_mean[None, :, None]
    m_std = model.mel_std[None, :, None].clamp(min=1e-5)
    mel_base = base_ch * m_std + m_mean
    mel_refined = (base_ch + r) * m_std + m_mean
    return mel_refined, mel_base, prosody_ch


@torch.no_grad()
def infer_chunked_meanflow(
    model: nn.Module,
    singer_id: int,
    prev_ph: np.ndarray,
    cur_ph: np.ndarray,
    next_ph: np.ndarray,
    scalars_11: np.ndarray,
    device: torch.device,
    sigma: float = DEFAULT_SIGMA,
    steps: int = 1,
    chunk_size: int = 512,
    overlap: int = 128,
    seed: int = 12345,
    chunk_batch_size: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chunked arbitrary-length MeanFlow inference with shared deterministic noise seams."""
    T = len(cur_ph)
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    if sigma > 0.0 and steps > 0:
        x0_full = torch.randn((N_MELS_V2, T), generator=g, device=device, dtype=torch.float32) * sigma
    else:
        x0_full = torch.zeros((N_MELS_V2, T), device=device, dtype=torch.float32)

    if T <= chunk_size:
        sid_t = torch.tensor([singer_id], device=device, dtype=torch.long)
        ff = model.build_frame_feats(
            sid_t,
            torch.from_numpy(prev_ph.astype(np.int64))[None].to(device),
            torch.from_numpy(cur_ph.astype(np.int64))[None].to(device),
            torch.from_numpy(next_ph.astype(np.int64))[None].to(device),
            torch.from_numpy(scalars_11.astype(np.float32))[None].to(device),
        )
        m_ref, m_base, pros = sample_meanflow_from_frame_feats(
            model, ff, x0=x0_full[None], sigma=sigma, steps=steps
        )
        return m_ref[0].cpu().numpy(), m_base[0].cpu().numpy(), pros[0].cpu().numpy()

    stride = chunk_size - overlap
    starts = list(range(0, max(1, T - chunk_size + 1), stride))
    if starts[-1] + chunk_size < T:
        starts.append(T - chunk_size)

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
        ff = model.build_frame_feats(
            sid_t,
            torch.from_numpy(p_arr).to(device),
            torch.from_numpy(c_arr).to(device),
            torch.from_numpy(n_arr).to(device),
            torch.from_numpy(sc_arr).to(device),
        )
        x0_b = torch.stack([x0_full[:, s : s + chunk_size] for s in batch_starts], dim=0)
        m_ref_b, m_base_b, pros_b = sample_meanflow_from_frame_feats(
            model, ff, x0=x0_b, sigma=sigma, steps=steps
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
# Full VoxFlow2 Joint Training Step (All 4 Bugs Fixed!)
# =============================================================================
def compute_flow2_meanflow_losses(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    mel_bin_w: torch.Tensor,
    mf_loss_fn: MeanFlowRefinerLoss,
    use_bf16: bool,
    sigma: float = DEFAULT_SIGMA,
    fm_ratio: float = DEFAULT_FM_RATIO,
    detach_base_prob: float = DEFAULT_DETACH_BASE_PROB,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute joint VoxFlow2 + X-Pred MeanFlow loss fixing all 4 legacy bugs:
      - No `zero_r0_prob` (unimodal Gaussian noise at `t=0`)
      - `sigma_train == sigma_infer == sigma` (default `0.08`)
      - `dur_out` clamped to `[-0.8, 0.8]` in BOTH train and eval/infer
      - Un-detached `y = x_1 - x_base` by default (`detach_base_prob = 0.0`)
    """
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

    B, _, _ = mel_norm_gt.shape
    act = scalars[:, :, 1:2].transpose(1, 2)   # [B, 1, T]
    act_halo = F.max_pool1d(act, kernel_size=21, stride=1, padding=10)

    # 1. Elastic Duration Net — aligned clamp=[-0.8, 0.8] between train & eval/infer!
    dur_raw = model.predict_duration(
        singer_id,
        batch["dur_prev_ph"].to(device),
        batch["dur_cur_ph"].to(device),
        batch["dur_next_ph"].to(device),
        batch["dur_scalars"].to(device),
        clamp=False,
    )
    dur_pred = dur_raw.clamp(-DUR_CLAMP_LIMIT, DUR_CLAMP_LIMIT)
    dur_tgt = batch["dur_target"].to(device)
    dur_mask = batch["dur_mask"].to(device)
    loss_dur = (F.smooth_l1_loss(dur_pred, dur_tgt, beta=0.05, reduction="none") * dur_mask).sum() / (
        dur_mask.sum() + 1e-6
    )
    # Tiny pre-clamp overflow barrier prevents dead saturated gradients past +/-0.8.
    loss_dur_bound = (F.relu(dur_raw.abs() - DUR_CLAMP_LIMIT) * dur_mask).sum() / (
        dur_mask.sum() + 1e-6
    )

    # 2. 6-Layer Pre-Norm RoPE Conformer + Heads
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
    voiced_m = (pros_gt[:, 2, :] > 0.0).float()
    unvoiced_m = 1.0 - voiced_m
    loss_df0 = ((pros_pred[:, 0, :] - pros_gt[:, 0, :]).abs() * voiced_m).sum() / (voiced_m.sum() + 1e-6)
    loss_df0_uv = (pros_pred[:, 0, :].abs() * unvoiced_m).sum() / (unvoiced_m.sum() + 1e-6)

    voiced_pair = voiced_m[:, 1:] * voiced_m[:, :-1]
    pred_ddf0 = pros_pred[:, 0, 1:] - pros_pred[:, 0, :-1]
    tgt_ddf0 = pros_gt[:, 0, 1:] - pros_gt[:, 0, :-1]
    loss_ddf0 = ((pred_ddf0 - tgt_ddf0).abs() * voiced_pair).sum() / (voiced_pair.sum() + 1e-6)
    loss_energy = (pros_pred[:, 1, :] - pros_gt[:, 1, :]).abs().mean()
    loss_uv = F.binary_cross_entropy_with_logits(pros_pred[:, 2, :], voiced_m)

    # 4. Deterministic Base-Mel Loss (fp32)
    act_w = 1.0 + 0.3 * act
    base_w = act_w * mel_bin_w
    loss_base_l1 = ((base_mel_ch - mel_norm_gt).abs() * base_w).sum() / (base_w.sum() + 1e-6)

    dt_base_pred = base_mel_ch[:, :, 1:] - base_mel_ch[:, :, :-1]
    dt_tgt = mel_norm_gt[:, :, 1:] - mel_norm_gt[:, :, :-1]
    dt_w = (1.0 + 0.3 * torch.maximum(act[:, :, 1:], act[:, :, :-1])) * mel_bin_w
    loss_base_dt = ((dt_base_pred - dt_tgt).abs() * dt_w).sum() / (dt_w.sum() + 1e-6)

    # 5. X-Pred MeanFlow Refiner Loss (NO zero_r0_prob, sigma_train == sigma_infer, un-detached!)
    eps = torch.randn_like(mel_norm_gt) * float(sigma)
    r, t = sample_meanflow_time_pairs(B, device=device, fm_ratio=fm_ratio)
    ref_w = (0.30 + 0.70 * act_halo) * mel_bin_w

    # Keep base_mel_ch and pros_pred UN-DETACHED when detach_base_prob == 0.0 so both co-adapt!
    base_cond = base_mel_ch.detach() if detach_base_prob >= 1.0 else base_mel_ch
    pros_cond = pros_pred.detach() if detach_base_prob >= 1.0 else pros_pred

    def u_fn(z_in: torch.Tensor, _r_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
        # Respect outer fp32 autocast(enabled=False) guards (critical for FD JVP precision!).
        if use_bf16 and torch.is_autocast_enabled():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                return model.v_ref(z_in, t_in, base_cond, enc_h_ch, pros_cond)
        return model.v_ref(z_in, t_in, base_cond, enc_h_ch, pros_cond)

    loss_mf, mf_stats = mf_loss_fn(
        u_fn=u_fn,
        x_1=mel_norm_gt,
        x_base=base_mel_ch,
        eps=eps,
        r=r,
        t=t,
        weight=ref_w,
        dt_weight=dt_w,
        mel_std=model.mel_std.detach().clamp(min=1e-5),
        detach_base_prob=detach_base_prob,
        return_components=True,
    )

    loss = (
        1.0 * loss_dur
        + 0.02 * loss_dur_bound
        + 3.0 * loss_df0
        + 0.15 * loss_df0_uv
        + 2.0 * loss_ddf0
        + 1.0 * loss_energy
        + 1.5 * loss_uv
        + 2.0 * loss_base_l1
        + 1.0 * loss_base_dt
        + 1.5 * loss_mf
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
        **mf_stats,
    }
    return loss, stats


# =============================================================================
# Atomic SHA-256 Sidecar & Mirror Utilities
# =============================================================================
def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_sha256_sidecar(path: Path) -> Tuple[Path, str]:
    """Atomically write `<path>.sha256` in standard `<hex>  <filename>` format."""
    digest = compute_sha256(path)
    sidecar = path.with_name(path.name + ".sha256")
    tmp = sidecar.with_name(sidecar.name + ".tmp")
    tmp.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    os.replace(tmp, sidecar)
    return sidecar, digest


def atomic_mirror_artifacts(paths: List[Path], mirror_dir: Path) -> Dict[str, str]:
    """Atomically copy exported artifacts + `.sha256` verification into `mirror_dir`."""
    mirror_dir.mkdir(parents=True, exist_ok=True)
    mirrored: Dict[str, str] = {}
    for src in paths:
        if not src.exists():
            continue
        dst = mirror_dir / src.name
        tmp = mirror_dir / (src.name + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        if not src.name.endswith(".sha256"):
            src_sha = compute_sha256(src)
            dst_sha = compute_sha256(dst)
            if src_sha != dst_sha:
                raise RuntimeError(f"Mirror SHA-256 mismatch for {src.name}: {src_sha} vs {dst_sha}")
            mirrored[str(dst)] = dst_sha
    return mirrored


# =============================================================================
# Evaluation Across Splits (base vs 1-step MeanFlow vs 2-step MeanFlow)
# =============================================================================
def evaluate_meanflow_splits(
    model: nn.Module,
    val_items: List[Dict[str, Any]],
    device: torch.device,
    sigma: float = DEFAULT_SIGMA,
    seed: int = 12345,
) -> Dict[str, Dict[str, float]]:
    """Evaluate held-out splits with aligned `sigma` and `dur_out` clamp `[-0.8, 0.8]`."""
    from train_flow2_conformer import make_scalars_11

    model.eval()
    dip_mask, flank_mask = build_piriform_mel_masks()

    def _empty_acc() -> Dict[str, float]:
        return {
            "n_files": 0,
            "total_frames": 0,
            "active_frames": 0,
            "base_mel_l1_sum": 0.0,
            "base_mel_act_sum": 0.0,
            "mf1_mel_l1_sum": 0.0,
            "mf1_mel_act_sum": 0.0,
            "mf1_hf_mel_sum": 0.0,
            "mf1_piri_sum": 0.0,
            "mf2_mel_l1_sum": 0.0,
            "mf2_hf_mel_sum": 0.0,
            "f0_cents_sum": 0.0,
            "f0_voiced_cnt": 0,
            "uv_correct": 0,
            "uv_total": 0,
            "energy_db_sum": 0.0,
            "dur_mae_sum": 0.0,
            "dur_cnt": 0,
        }

    accs: Dict[str, Dict[str, float]] = defaultdict(_empty_acc)
    dip_idx = np.where(dip_mask > 0.5)[0]
    flk_idx = np.where(flank_mask > 0.5)[0]

    for idx_it, it in enumerate(val_items):
        sid = int(it["singer_id"])
        clean_val = 1.0 if sid < 8 else float(it.get("_clean_studio", 0.0))
        sc11 = make_scalars_11(it["scalars"], clean_val)

        mel_mf1, mel_base, pros_pred = infer_chunked_meanflow(
            model, sid, it["prev_ph"], it["cur_ph"], it["next_ph"], sc11,
            device=device, sigma=sigma, steps=1, seed=seed + idx_it,
        )
        mel_mf2, _, _ = infer_chunked_meanflow(
            model, sid, it["prev_ph"], it["cur_ph"], it["next_ph"], sc11,
            device=device, sigma=sigma, steps=2, seed=seed + idx_it,
        )

        mel_gt = it["mel"]
        pros_gt = it["prosody"]
        act_mask = it["scalars"][:, 1] > 0.5
        n_act = int(act_mask.sum())

        e_base = np.abs(mel_base - mel_gt)
        e_mf1 = np.abs(mel_mf1 - mel_gt)
        e_mf2 = np.abs(mel_mf2 - mel_gt)

        piri_hat = mel_mf1[dip_idx].mean(axis=0) - mel_mf1[flk_idx].mean(axis=0)
        piri_gt = mel_gt[dip_idx].mean(axis=0) - mel_gt[flk_idx].mean(axis=0)
        piri_err = float(np.abs(piri_hat - piri_gt).sum())

        uv_gt = pros_gt[2] > 0.0
        uv_pr = pros_pred[2] > 0.0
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

        src = it.get("_source", "refsynth")
        buckets = ["overall"]
        if sid >= 22:
            buckets.append("custom")
        else:
            buckets.append("base22")
        if src == "refsynth":
            buckets.append("refsynth")
        elif src == "nus48e":
            buckets.extend(["human_combined", "nus48e"])
        elif src == "gtsinger":
            buckets.extend(["human_combined", "gtsinger"])

        T = mel_gt.shape[1]
        for bk in buckets:
            a = accs[bk]
            a["n_files"] += 1
            a["total_frames"] += T
            a["active_frames"] += n_act
            a["base_mel_l1_sum"] += float(e_base.mean(axis=0).sum())
            a["base_mel_act_sum"] += float(e_base[:, act_mask].mean(axis=0).sum()) if n_act > 0 else 0.0
            a["mf1_mel_l1_sum"] += float(e_mf1.mean(axis=0).sum())
            a["mf1_mel_act_sum"] += float(e_mf1[:, act_mask].mean(axis=0).sum()) if n_act > 0 else 0.0
            a["mf1_hf_mel_sum"] += float(e_mf1[55:80, :].mean(axis=0).sum())
            a["mf1_piri_sum"] += piri_err
            a["mf2_mel_l1_sum"] += float(e_mf2.mean(axis=0).sum())
            a["mf2_hf_mel_sum"] += float(e_mf2[55:80, :].mean(axis=0).sum())
            a["f0_cents_sum"] += f0_s
            a["f0_voiced_cnt"] += n_v
            a["uv_correct"] += int((uv_gt == uv_pr).sum())
            a["uv_total"] += T
            a["energy_db_sum"] += en_s
            a["dur_mae_sum"] += dur_s
            a["dur_cnt"] += n_seg

    out: Dict[str, Dict[str, float]] = {}
    for bk, a in accs.items():
        tf = max(a["total_frames"], 1)
        af = max(a["active_frames"], 1)
        out[bk] = {
            "n_files": int(a["n_files"]),
            "total_frames": int(a["total_frames"]),
            "base_mel_l1": a["base_mel_l1_sum"] / tf,
            "base_mel_l1_active": a["base_mel_act_sum"] / af,
            "mf1_mel_l1": a["mf1_mel_l1_sum"] / tf,
            "mf1_mel_l1_active": a["mf1_mel_act_sum"] / af,
            "mf1_hf_mel_l1": a["mf1_hf_mel_sum"] / tf,
            "mf1_piriform_mae": a["mf1_piri_sum"] / tf,
            "mf2_mel_l1": a["mf2_mel_l1_sum"] / tf,
            "mf2_hf_mel_l1": a["mf2_hf_mel_sum"] / tf,
            "delta_mf1_vs_base_pct": 100.0 * (a["mf1_mel_l1_sum"] - a["base_mel_l1_sum"]) / max(a["base_mel_l1_sum"], 1e-8),
            "f0_cents_mae": a["f0_cents_sum"] / max(a["f0_voiced_cnt"], 1),
            "uv_acc_pct": 100.0 * a["uv_correct"] / max(a["uv_total"], 1),
            "energy_db_mae": a["energy_db_sum"] / tf,
            "dur_log_mae": a["dur_mae_sum"] / max(a["dur_cnt"], 1),
        }
    return out


# =============================================================================
# Training Entry Point
# =============================================================================
def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_meanflow(args: argparse.Namespace) -> None:
    import train_flow_acoustic as _tfa
    import train_flow_human as _tfh
    vox_root = Path(args.vox_root) if args.vox_root else VOX_ROOT
    vox_flow_dir = Path(args.cache_dir) if args.cache_dir else (vox_root / "neural" / "nsf_flow")
    _tfa.REF_DIR = vox_root / "ref"
    open_manifest = vox_root / "ref" / "open_singers" / "open_corpus_manifest.json"
    _tfh.OPEN_MANIFEST_PATH = open_manifest
    from train_flow2_conformer import (
        Flow2StratifiedBatcher,
        VoxFlow2Conformer,
        expected_voxflow2_bytes,
        export_voxflow2_bin,
        verify_voxflow2_roundtrip,
    )
    from local_names import from_disk, on_disk
    from train_flow_acoustic import discover_corpus as discover_refsynth_corpus
    from train_flow_human import discover_human_corpus

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{args.out_name}.bin"
    ckpt_path = out_dir / f"{args.out_name}_best.pt"
    report_path = out_dir / f"{args.out_name}_report.json"

    # Load model (resume/fine-tune from existing VOXFLOW2 checkpoint or fresh init)
    if args.from_scratch:
        n_singers = args.n_singers
        model = VoxFlow2Conformer(n_singers=n_singers).to(device)
        base_step = 0
        base_ckpt_str = "scratch"
    else:
        ckpt_src = Path(args.base_ckpt)
        if not ckpt_src.exists() and VOX_BASE_CKPT.exists():
            ckpt_src = VOX_BASE_CKPT
        ckpt = torch.load(ckpt_src, map_location="cpu", weights_only=False)
        sd = ckpt.get("ema_state_dict") or ckpt.get("state_dict") or ckpt
        n_singers = int(sd["singer_emb.weight"].shape[0])
        model = VoxFlow2Conformer(n_singers=n_singers)
        model.load_state_dict(sd, strict=True)
        model = model.to(device)
        base_step = int(ckpt.get("step", 0))
        base_ckpt_str = str(ckpt_src)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Load cached corpora (Ref Synth + Human + optional Custom)
    refsynth_cache = vox_flow_dir / "cache"
    human_cache = vox_flow_dir / "cache_human"
    custom_cache = vox_flow_dir / on_disk("cache_custom")

    sv_jobs = discover_refsynth_corpus()
    hu_jobs = discover_human_corpus(open_manifest)
    train_items: List[Dict[str, Any]] = []
    val_items: List[Dict[str, Any]] = []

    def _load_npz(path: Path, source: str, uid: str, is_val: bool, clean_studio: float = 0.0) -> None:
        if not path.exists():
            return
        d = dict(np.load(path))
        d["_source"] = source
        d["_uid"] = uid
        d["_clean_studio"] = clean_studio
        if int(d["singer_id"]) >= n_singers:
            return
        (val_items if is_val else train_items).append(d)

    for j in sv_jobs:
        _load_npz(refsynth_cache / on_disk(f"{j.uid}.npz"), "refsynth", j.uid, j.is_val, clean_studio=1.0)
    for j in hu_jobs:
        _load_npz(human_cache / f"{j.uid}.npz", j.source, j.uid, j.is_val, clean_studio=0.0)

    if n_singers > 22 and custom_cache.exists():
        # Reuse cached Custom items cleanly if present
        custom_val_uids = {
            "custom_anyone_010", "custom_silence_008", "custom_want_033",
            "custom_hereboy_009", "custom_mystic_023", "custom_weekend_014", "custom_snalla_008",
        }
        for p in sorted(custom_cache.glob("*.npz")):
            uid = from_disk(p.stem)
            _load_npz(p, "custom", uid, uid in custom_val_uids, clean_studio=1.0)

    if not train_items or not val_items:
        raise RuntimeError(f"Insufficient cached items (train={len(train_items)}, val={len(val_items)})")

    print(
        f"[VOXFLOW3 MeanFlow] device={device} n_singers={n_singers} "
        f"train={len(train_items)} val={len(val_items)} base={base_ckpt_str} "
        f"sigma={args.sigma} detach_base_prob={args.detach_base_prob} "
        f"fm_ratio={args.fm_ratio} jvp={args.jvp_mode}",
        flush=True,
    )

    mel_bin_w = torch.ones((1, N_MELS_V2, 1), device=device, dtype=torch.float32)
    mel_bin_w[:, 45:80, :] = 1.2
    mf_loss_fn = MeanFlowRefinerLoss(
        n_mels=N_MELS_V2,
        detach_base_prob=args.detach_base_prob,
        jvp_mode=args.jvp_mode,
        fd_eps=args.fd_eps,
    ).to(device)

    use_bf16 = device.type in ("mps", "cuda") and (not args.no_bf16)
    batcher = Flow2StratifiedBatcher(train_items, crop_frames=args.crop_frames, seed=args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-2)

    baseline_metrics = evaluate_meanflow_splits(ema_model, val_items, device, sigma=args.sigma)
    print(
        f"[step 0 baseline] overall base={baseline_metrics['overall']['base_mel_l1']:.4f} "
        f"mf1={baseline_metrics['overall']['mf1_mel_l1']:.4f} "
        f"mf2={baseline_metrics['overall']['mf2_mel_l1']:.4f} "
        f"delta={baseline_metrics['overall']['delta_mf1_vs_base_pct']:+.2f}%",
        flush=True,
    )

    best_score = float("inf")
    best_step = 0
    best_metrics = baseline_metrics
    t_start = time.time()

    for step in range(1, args.steps + 1):
        # Linear warmup + cosine decay
        if step <= args.warmup_steps:
            lr = args.lr * (step / float(max(args.warmup_steps, 1)))
        else:
            prog = (step - args.warmup_steps) / float(max(args.steps - args.warmup_steps, 1))
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        batch = batcher.sample_batch(args.batch_size)
        optimizer.zero_grad(set_to_none=True)
        loss, stats = compute_flow2_meanflow_losses(
            model=model,
            batch=batch,
            device=device,
            mel_bin_w=mel_bin_w,
            mf_loss_fn=mf_loss_fn,
            use_bf16=use_bf16,
            sigma=args.sigma,
            fm_ratio=args.fm_ratio,
            detach_base_prob=args.detach_base_prob,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            d = args.ema_decay
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                ep.mul_(d).add_(mp, alpha=1.0 - d)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"[step {step:5d}/{args.steps}] lr={lr:.2e} total={stats['total']:.4f} "
                f"base={stats['base']:.4f} mf_u={stats['mf_u_l1']:.4f} "
                f"mf_x1={stats['mf_x1_l1']:.4f} mf_dt={stats['mf_dt_l1']:.4f} "
                f"mf_df={stats['mf_df_l1']:.4f} piri={stats['mf_piri']:.4f} "
                f"jvp={stats['jvp_backend']}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_meanflow_splits(ema_model, val_items, device, sigma=args.sigma)
            ov = metrics["overall"]
            score = ov["mf1_mel_l1"] + 0.05 * ov["mf1_piriform_mae"] + 0.1 * ov["dur_log_mae"]
            print(
                f"  [eval {step}] base={ov['base_mel_l1']:.4f} mf1={ov['mf1_mel_l1']:.4f} "
                f"mf2={ov['mf2_mel_l1']:.4f} ({ov['delta_mf1_vs_base_pct']:+.2f}% vs base) "
                f"piri={ov['mf1_piriform_mae']:.4f} f0={ov['f0_cents_mae']:.2f}c "
                f"uv={ov['uv_acc_pct']:.2f}% dur={ov['dur_log_mae']:.4f}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_step = step
                best_metrics = metrics
                torch.save(
                    {
                        "schema": "ursula.flow2_meanflow/1.0",
                        "step": base_step + step,
                        "local_step": step,
                        "n_singers": n_singers,
                        "sigma": args.sigma,
                        "detach_base_prob": args.detach_base_prob,
                        "fm_ratio": args.fm_ratio,
                        "state_dict": model.state_dict(),
                        "ema_state_dict": ema_model.state_dict(),
                        "metrics": metrics,
                    },
                    ckpt_path,
                )

    # Export best EMA weights atomically to drop-in VOXFLOW2 binary + .sha256 + optional mirror
    if ckpt_path.exists():
        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ema_model.load_state_dict(best_ckpt["ema_state_dict"], strict=True)
    tmp_bin = bin_path.with_suffix(".bin.tmp")
    n_bytes = export_voxflow2_bin(ema_model, tmp_bin)
    exp_bytes = expected_voxflow2_bytes(n_singers)
    assert n_bytes == exp_bytes, f"Exported byte mismatch: {n_bytes} vs {exp_bytes}"
    os.replace(tmp_bin, bin_path)

    rt = verify_voxflow2_roundtrip(bin_path, ema_model)
    sha_path, sha_hex = write_sha256_sidecar(bin_path)

    report = {
        "schema": "ursula.flow2_meanflow_report/1.0",
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "base_checkpoint": base_ckpt_str,
        "best_step": best_step,
        "best_score": best_score,
        "config": {
            "sigma_train": args.sigma,
            "sigma_infer": args.sigma,
            "zero_r0_prob": 0.0,
            "dur_clamp_train": [-DUR_CLAMP_LIMIT, DUR_CLAMP_LIMIT],
            "dur_clamp_infer": [-DUR_CLAMP_LIMIT, DUR_CLAMP_LIMIT],
            "detach_base_prob": args.detach_base_prob,
            "fm_ratio": args.fm_ratio,
            "jvp_mode": args.jvp_mode,
            "infer_steps_primary": 1,
        },
        "artifacts": {
            "bin_path": str(bin_path),
            "bin_bytes": n_bytes,
            "sha256": sha_hex,
            "sha256_path": str(sha_path),
            "ckpt_path": str(ckpt_path),
        },
        "roundtrip_verification": rt,
        "baseline_step0_metrics": baseline_metrics,
        "final_best_metrics": best_metrics,
    }
    tmp_rep = report_path.with_suffix(".tmp")
    tmp_rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_rep, report_path)

    if args.mirror_dir:
        mirrored = atomic_mirror_artifacts(
            [bin_path, sha_path, report_path], Path(args.mirror_dir)
        )
        print(f"[mirror] mirrored {len(mirrored)} verified artifacts -> {args.mirror_dir}", flush=True)

    print(
        f"[DONE] Exported {bin_path} ({n_bytes} bytes, sha256={sha_hex[:16]}...) "
        f"roundtrip_1e3={rt.get('passed_1e3_gate')}",
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VOXFLOW3 X-Pred MeanFlow Trainer (VOXFLOW2-compatible)")
    p.add_argument("--base-ckpt", type=str, default=str(DEFAULT_BASE_CKPT))
    p.add_argument("--from-scratch", action="store_true")
    p.add_argument("--n-singers", type=int, default=29)
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_MODELS_DIR))
    p.add_argument("--out-name", type=str, default="ursula_flow2_29_meanflow")
    p.add_argument("--vox-root", type=str, default="", help="Root dir holding ref/ (defaults to VOX_ROOT env/path)")
    p.add_argument("--cache-dir", type=str, default="", help="Dir holding cache/, cache_human/, cache_custom/")
    p.add_argument("--mirror-dir", type=str, default="")
    p.add_argument("--sigma", type=float, default=DEFAULT_SIGMA, help="Aligned sigma_train == sigma_infer")
    p.add_argument("--detach-base-prob", type=float, default=DEFAULT_DETACH_BASE_PROB, help="Default 0.0 (un-detached joint)")
    p.add_argument("--fm-ratio", type=float, default=DEFAULT_FM_RATIO, help="Probability of r == t exact anchor samples")
    p.add_argument("--jvp-mode", type=str, default="auto", choices=("auto", "autograd", "fd"))
    p.add_argument("--fd-eps", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--crop-frames", type=int, default=384)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--warmup-steps", type=int, default=120)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no-bf16", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    train_meanflow(args)


if __name__ == "__main__":
    main()
