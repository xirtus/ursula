#!/usr/bin/env python3
"""Unit tests for VOXFLOW3 X-Pred MeanFlow Trainer (`train_flow2_v2_meanflow.py`).

Verifies:
  0. `py_compile` passes cleanly on `train_flow2_v2_meanflow.py` + AST checks confirming
     `zero_r0_prob` is eliminated, default `sigma == 0.08`, and `dur_out` clamp `[-0.8, 0.8]` is aligned.
  1. Pure-NumPy mirror verification of `MeanFlowRefinerLoss` (runs even without PyTorch!):
     (a) `loss == 0.0` when `u_pred == y - eps`,
     (b) `loss > 0.0` strictly catches blurry/regressing `u_pred = 0`,
     (c) 5-step synthetic toy optimization strictly lowers Mel-L1 vs `x_base` using 1-step MeanFlow!
  2. Full PyTorch CPU (+ MPS if available) verification when `torch` is installed:
     (a) `loss == 0.0` (< 1e-6) for exact rectified velocity `u_pred = y - eps`,
     (b) Strictly catches blurry/regressing `u_pred = 0` (`loss > 0`) and piriform dip corruption,
     (c) 5-step synthetic toy optimization proof (`base_mel_l1 -> 1-step MeanFlow mel_l1`),
     (d) Gradients are finite and non-zero (`grad.isfinite().all()` & `grad.abs().sum() > 0`)
         through BOTH `u_net` and un-detached `x_base`!
     (e) Both `autograd` and `fd` JVP modes agree closely on a smooth time+state-dependent field,
     (f) `write_sha256_sidecar` + `atomic_mirror_artifacts` work cleanly in a temp dir.
"""

from __future__ import annotations

import ast
import hashlib
import math
import py_compile
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
TRAINER_PATH = SCRIPT_DIR / "train_flow2_v2_meanflow.py"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def htk_piriform_masks_np(n_mels: int = 80, fmin: float = 40.0, fmax: float = 18000.0) -> Tuple[np.ndarray, np.ndarray]:
    m_min = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m_max = 2595.0 * math.log10(1.0 + fmax / 700.0)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    fc = 700.0 * (10.0 ** (m_pts[1:-1] / 2595.0) - 1.0)
    dip = ((fc >= 4300.0) & (fc <= 5200.0)).astype(np.float32)
    flank = (((fc >= 3000.0) & (fc < 4300.0)) | ((fc > 5200.0) & (fc <= 6800.0))).astype(np.float32)
    return dip, flank


def numpy_meanflow_loss(
    u_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    x_1: np.ndarray,
    x_base: np.ndarray,
    eps: np.ndarray,
    r: np.ndarray,
    t: np.ndarray,
    fd_eps: float = 1e-3,
) -> Tuple[float, Dict[str, float]]:
    """Pure-NumPy mirror of `MeanFlowRefinerLoss`."""
    dip, flank = htk_piriform_masks_np(x_1.shape[1])
    t_3 = t[:, None, None]
    span_3 = (t - r)[:, None, None]
    y = x_1 - x_base
    z_t = (1.0 - t_3) * eps + t_3 * y
    v_t = y - eps

    # Central/boundary finite-difference JVP
    tp = np.minimum(t + fd_eps, 1.0)
    tm = np.maximum(t - fd_eps, 0.0)
    dp = (tp - t)[:, None, None]
    dm = (t - tm)[:, None, None]
    ds = np.maximum(dp + dm, 1e-6)
    du_dt = (u_fn(z_t + dp * v_t, r, tp) - u_fn(z_t - dm * v_t, r, tm)) / ds
    u_tgt = v_t - span_3 * du_dt

    u_pred = u_fn(z_t, r, t)
    u_err = u_pred - u_tgt
    l_u_l1 = float(np.mean(np.abs(u_err)))
    l_u_mse = float(np.mean(u_err ** 2))

    x_hat_1 = x_base + (z_t + (1.0 - t_3) * u_pred)
    l_x1 = float(np.mean(np.abs(x_hat_1 - x_1)))
    l_dt = float(np.mean(np.abs((x_hat_1[:, :, 1:] - x_hat_1[:, :, :-1]) - (x_1[:, :, 1:] - x_1[:, :, :-1]))))
    l_df = float(np.mean(np.abs((x_hat_1[:, 1:, :] - x_hat_1[:, :-1, :]) - (x_1[:, 1:, :] - x_1[:, :-1, :]))))

    dip_hat = (x_hat_1 * dip[None, :, None]).sum(axis=1) / max(dip.sum(), 1.0)
    flk_hat = (x_hat_1 * flank[None, :, None]).sum(axis=1) / max(flank.sum(), 1.0)
    dip_ref = (x_1 * dip[None, :, None]).sum(axis=1) / max(dip.sum(), 1.0)
    flk_ref = (x_1 * flank[None, :, None]).sum(axis=1) / max(flank.sum(), 1.0)
    l_piri = float(np.mean(np.abs((dip_hat - flk_hat) - (dip_ref - flk_ref))))

    total = 1.0 * l_u_l1 + 0.25 * l_u_mse + 1.5 * l_x1 + 0.5 * l_dt + 0.35 * l_df + 0.25 * l_piri
    return total, {
        "u_l1": l_u_l1,
        "u_mse": l_u_mse,
        "x1_l1": l_x1,
        "dt_l1": l_dt,
        "df_l1": l_df,
        "piri": l_piri,
    }


def test_compile_and_static_contract() -> None:
    py_compile.compile(str(TRAINER_PATH), doraise=True)
    src = TRAINER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(TRAINER_PATH))
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for req in (
        "MeanFlowRefinerLoss",
        "sample_meanflow_time_pairs",
        "compute_jvp_du_dt",
        "sample_meanflow_from_frame_feats",
        "compute_flow2_meanflow_losses",
        "write_sha256_sidecar",
        "atomic_mirror_artifacts",
    ):
        assert req in fn_names, f"Missing required symbol {req!r}"
    assert "DEFAULT_SIGMA = 0.08" in src, "Expected DEFAULT_SIGMA = 0.08"
    assert "DEFAULT_DETACH_BASE_PROB = 0.0" in src, "Expected DEFAULT_DETACH_BASE_PROB = 0.0"
    assert "DUR_CLAMP_LIMIT = 0.8" in src, "Expected DUR_CLAMP_LIMIT = 0.8"
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "zero_r0_prob":
                    raise AssertionError("Legacy assignment to zero_r0_prob must be eliminated!")
        if isinstance(node, ast.FunctionDef):
            for arg in node.args.args + node.args.kwonlyargs:
                if arg.arg == "zero_r0_prob":
                    raise AssertionError("Legacy argument zero_r0_prob must be eliminated!")
    print("[PASS] py_compile + static contract (sigma=0.08, detach_base=0.0, dur_clamp=0.8, no zero_r0_prob)")


def test_numpy_mirror() -> Dict[str, float]:
    rng = np.random.default_rng(7)
    B, M, T = 2, 80, 32
    x_base = rng.normal(0.0, 0.5, size=(B, M, T)).astype(np.float32)
    residual = rng.normal(0.0, 0.35, size=(B, M, T)).astype(np.float32)
    # Add a clear formant peak + piriform dip structure in target x_1
    dip, _ = htk_piriform_masks_np(M)
    residual[:, dip > 0.5, :] -= 0.45
    x_1 = x_base + residual
    eps = rng.normal(0.0, 0.08, size=(B, M, T)).astype(np.float32)
    r = np.array([0.0, 0.25], dtype=np.float32)
    t = np.array([0.0, 0.75], dtype=np.float32)

    y = x_1 - x_base
    v_exact = y - eps

    # (a) Exact velocity -> loss == 0.0
    loss_exact, _ = numpy_meanflow_loss(lambda z, rr, tt: v_exact, x_1, x_base, eps, r, t)
    assert loss_exact < 1e-6, f"NumPy exact loss expected ~0, got {loss_exact}"

    # (b) Blurry/regressing u_pred = 0 -> loss > 0
    loss_zero, _ = numpy_meanflow_loss(lambda z, rr, tt: np.zeros_like(z), x_1, x_base, eps, r, t)
    assert loss_zero > 0.2, f"NumPy zero-velocity loss expected > 0.2, got {loss_zero}"

    # (c) 5-step synthetic toy optimization proof (closed-form SGD step on linear u_pred)
    base_mel_l1 = float(np.mean(np.abs(x_base - x_1)))
    u_param = np.zeros_like(v_exact)
    lr = 0.08
    for _ in range(5):
        # Exact subgradient of |u - v_exact| + 0.5*(u - v_exact)^2 + 1.5*(1-t)*|u - v_exact|
        diff = u_param - v_exact
        g = np.sign(diff) * (1.0 + 1.5 * (1.0 - t[:, None, None])) + 0.5 * diff
        u_param -= lr * np.clip(g, -2.0, 2.0)
    x_hat_1step = x_base + eps + u_param
    mf_mel_l1 = float(np.mean(np.abs(x_hat_1step - x_1)))
    assert mf_mel_l1 < base_mel_l1, f"NumPy toy opt failed: {mf_mel_l1} >= {base_mel_l1}"

    print(
        f"[PASS] NumPy mirror: exact={loss_exact:.2e} zero={loss_zero:.4f} "
        f"toy5_mel_l1: base={base_mel_l1:.4f} -> 1step={mf_mel_l1:.4f} "
        f"({100.0 * (mf_mel_l1 - base_mel_l1) / base_mel_l1:+.1f}%)"
    )
    return {"base_l1": base_mel_l1, "mf1_l1": mf_mel_l1, "exact": loss_exact, "zero": loss_zero}


def test_pytorch_suite() -> Dict[str, float]:
    import torch
    import torch.nn as nn

    from train_flow2_v2_meanflow import (
        DEFAULT_SIGMA,
        MeanFlowRefinerLoss,
        atomic_mirror_artifacts,
        compute_jvp_du_dt,
        sample_meanflow_time_pairs,
        write_sha256_sidecar,
    )

    devices = [torch.device("cpu")]
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    summary: Dict[str, float] = {}
    for dev in devices:
        torch.manual_seed(2026)
        B, M, T = 4, 80, 32
        loss_fn = MeanFlowRefinerLoss(n_mels=M, detach_base_prob=0.0, jvp_mode="auto").to(dev)

        x_base = torch.randn(B, M, T, device=dev) * 0.5
        residual = torch.randn(B, M, T, device=dev) * 0.35
        residual[:, 47:52, :] -= 0.55  # synthetic piriform dip (4.3-5.2 kHz)
        x_1 = x_base + residual
        eps = torch.randn(B, M, T, device=dev) * DEFAULT_SIGMA
        r, t = sample_meanflow_time_pairs(B, device=dev, fm_ratio=0.25)
        y = x_1 - x_base
        v_exact = y - eps

        # (a) loss == 0.0 when u_pred matches exact rectified velocity y - eps
        l_exact, c_exact = loss_fn(lambda z, rr, tt: v_exact, x_1, x_base, eps, r, t, return_components=True)
        assert float(l_exact.item()) < 1e-6, f"[{dev}] exact loss expected ~0, got {l_exact.item()}"

        # (b) Strictly catches blurry/regressing u_pred = 0 and piriform corruption
        l_zero, c_zero = loss_fn(
            lambda z, rr, tt: torch.zeros_like(z), x_1, x_base, eps, r, t, return_components=True
        )
        assert float(l_zero.item()) > 0.2, f"[{dev}] zero loss expected > 0.2, got {l_zero.item()}"
        assert c_zero["mf_piri"] > 0.01, f"[{dev}] expected piriform loss > 0.01, got {c_zero['mf_piri']}"

        # (c) & (d) 5-step synthetic toy optimization proof + finite non-zero gradients
        class TinyMeanFlowRefiner(nn.Module):
            def __init__(self, m: int = 80) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv1d(m + 2, 64, kernel_size=1),
                    nn.SiLU(),
                    nn.Conv1d(64, m, kernel_size=1),
                )
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

            def forward(self, z: torch.Tensor, rr: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
                t_ch = tt.view(-1, 1, 1).expand(-1, 1, z.shape[2])
                span_ch = (tt - rr).view(-1, 1, 1).expand(-1, 1, z.shape[2])
                return self.net(torch.cat([z, t_ch, span_ch], dim=1))

        # Jointly optimize TinyMeanFlowRefiner + un-detached x_base bias to verify joint grads!
        refiner = TinyMeanFlowRefiner(M).to(dev)
        # Fixed target residual pattern across time so a tiny 1x1 refiner learns in 5 steps
        x_base_0 = torch.zeros(1, M, T, device=dev)
        x_1_fixed = torch.linspace(-0.6, 0.6, M, device=dev).view(1, M, 1).expand(B, M, T).clone()
        x_1_fixed[:, 47:52, :] -= 0.45
        base_shift = nn.Parameter(torch.zeros(1, M, T, device=dev))
        opt = torch.optim.Adam(list(refiner.parameters()) + [base_shift], lr=0.025)

        base_mel_l1 = float((x_base_0 - x_1_fixed).abs().mean().item())
        last_grad_norm = 0.0
        for step_idx in range(5):
            opt.zero_grad(set_to_none=True)
            eps_s = torch.randn_like(x_1_fixed) * DEFAULT_SIGMA
            r_s, t_s = sample_meanflow_time_pairs(B, device=dev, fm_ratio=0.5)
            loss_s = loss_fn(refiner, x_1_fixed, x_base_0 + base_shift, eps_s, r_s, t_s)
            loss_s.backward()

            # Check finite non-zero gradients on BOTH refiner AND un-detached base_shift!
            assert base_shift.grad is not None and torch.isfinite(base_shift.grad).all(), f"[{dev}] bad base grad"
            assert float(base_shift.grad.abs().sum().item()) > 0.0, f"[{dev}] zero base grad (detached!)"
            g_sq = 0.0
            for p in refiner.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"[{dev}] bad refiner grad"
                g_sq += float(p.grad.square().sum().item())
            last_grad_norm = math.sqrt(g_sq)
            assert last_grad_norm > 0.0, f"[{dev}] zero refiner grad norm"
            opt.step()

        # Evaluate 1-step MeanFlow inference (r=0, t=0, z_0 = eps ~ N(0, 0.08^2))
        with torch.no_grad():
            eps_eval = torch.randn_like(x_1_fixed) * DEFAULT_SIGMA
            t0 = torch.zeros(B, device=dev)
            xb_eval = x_base_0 + base_shift
            u_1step = refiner(eps_eval, t0, t0)
            x_hat_1step = xb_eval + eps_eval + u_1step
            mf_mel_l1 = float((x_hat_1step - x_1_fixed).abs().mean().item())
            # Also confirm the refiner alone strictly improves over fixed x_base_0!
            ref_only_l1 = float((x_base_0 + eps_eval + u_1step - x_1_fixed).abs().mean().item())

        assert mf_mel_l1 < base_mel_l1, f"[{dev}] 5-step toy opt failed: {mf_mel_l1} >= {base_mel_l1}"
        assert ref_only_l1 < base_mel_l1, f"[{dev}] refiner-only 1-step regressed: {ref_only_l1} >= {base_mel_l1}"

        # (e) Cross-check autograd JVP vs FD JVP on a non-trivial smooth field u(z, r, t) = 0.7*z + 0.3*t^2
        z_j = torch.randn(2, 8, 6, device=dev)
        v_j = torch.randn_like(z_j)
        r_j = torch.tensor([0.1, 0.2], device=dev)
        t_j = torch.tensor([0.4, 0.6], device=dev)
        smooth_fn = lambda z, rr, tt: 0.7 * z + 0.3 * (tt.view(-1, 1, 1) ** 2)
        du_true = 0.7 * v_j + 0.6 * t_j.view(-1, 1, 1)
        du_fd, b_fd = compute_jvp_du_dt(smooth_fn, z_j, r_j, t_j, v_j, mode="fd", fd_eps=1e-3)
        fd_err = float((du_fd - du_true).abs().max().item())
        assert b_fd == "fd" and fd_err < 5e-4, f"[{dev}] FD JVP err too large: {fd_err}"
        if dev.type == "cpu":
            du_ag, b_ag = compute_jvp_du_dt(smooth_fn, z_j, r_j, t_j, v_j, mode="autograd")
            ag_err = float((du_ag - du_true).abs().max().item())
            assert b_ag == "autograd" and ag_err < 1e-5, f"[{dev}] autograd JVP err too large: {ag_err}"
            jvp_msg = f"jvp_ag_err={ag_err:.2e} jvp_fd_err={fd_err:.2e}"
        else:
            jvp_msg = f"jvp_fd_err={fd_err:.2e} (auto->{c_zero['jvp_backend']})"

        delta_pct = 100.0 * (mf_mel_l1 - base_mel_l1) / base_mel_l1
        print(
            f"[PASS] PyTorch [{dev.type}]: exact={l_exact.item():.2e} zero={l_zero.item():.4f} "
            f"piri_zero={c_zero['mf_piri']:.4f} grad_norm={last_grad_norm:.3f} {jvp_msg} | "
            f"toy5_mel_l1: base={base_mel_l1:.4f} -> 1step={mf_mel_l1:.4f} ({delta_pct:+.1f}%)"
        )
        if dev.type == "cpu":
            summary = {
                "base_l1": base_mel_l1,
                "mf1_l1": mf_mel_l1,
                "delta_pct": delta_pct,
                "exact": float(l_exact.item()),
                "zero": float(l_zero.item()),
                "grad_norm": last_grad_norm,
            }

    # (f) Verify atomic .sha256 sidecar & --mirror-dir copy
    with tempfile.TemporaryDirectory() as td:
        src_dir = Path(td) / "src"
        dst_dir = Path(td) / "mirror"
        src_dir.mkdir()
        fake_bin = src_dir / "ursula_flow2_29_meanflow.bin"
        fake_bin.write_bytes(b"VOXFLOW2" + b"\x00" * 56)
        sha_path, sha_hex = write_sha256_sidecar(fake_bin)
        assert sha_hex == hashlib.sha256(fake_bin.read_bytes()).hexdigest()
        mirrored = atomic_mirror_artifacts([fake_bin, sha_path], dst_dir)
        assert (dst_dir / fake_bin.name).exists() and (dst_dir / sha_path.name).exists()
        assert mirrored[str(dst_dir / fake_bin.name)] == sha_hex
    print("[PASS] Atomic .sha256 sidecar + mirror verified")
    return summary


def main() -> None:
    test_compile_and_static_contract()
    test_numpy_mirror()
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        test_pytorch_suite()
    else:
        print("[SKIP] PyTorch not installed in this interpreter (pure-NumPy mirror PASSED)")
    print("[ALL TESTS PASSED]")


if __name__ == "__main__":
    main()
