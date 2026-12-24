#!/usr/bin/env python3
"""Unit tests for Differentiable ECHOGRAM InterHarmonicVoidLoss (`E_ih`) + trainer syntax check.

Runs full CPU PyTorch autograd + bf16 autocast tests when `torch` is installed,
and automatically falls back to an exact pure-NumPy mirror check when `torch`
is not present in the invoking interpreter.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import math
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
TRAINER_PATH = SCRIPT_DIR / "train_vocos_v2_omni_echogram.py"


def synth_test_signals(sr: int = 48000, dur_s: float = 0.64, f0_hz: float = 220.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize (living_ref, vacuum_void, white_hiss_overshoot, f0_track)."""
    rng = np.random.default_rng(1234)
    n = int(round(sr * dur_s))
    t = np.arange(n, dtype=np.float64) / sr

    # 1. Pure harmonic stack (VACUUM_VOID: zero inter-harmonic air!)
    harm = np.zeros(n, dtype=np.float64)
    max_k = int(14000.0 // f0_hz)
    for k in range(1, max_k + 1):
        amp = 0.25 / (k ** 1.15)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        harm += amp * np.sin(2.0 * math.pi * (k * f0_hz) * t + phase)
    harm = harm / max(np.max(np.abs(harm)), 1e-6) * 0.6

    # 2. Living-air pink/silky breath residual (~ -6 dB/oct slope in power)
    white = rng.standard_normal(n)
    spec_w = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    # 1 / f amplitude -> -6 dB/oct power slope above 300 Hz
    pink_filter = np.where(freqs >= 300.0, (300.0 / np.maximum(freqs, 1.0)) ** 1.0, 0.1)
    pink = np.fft.irfft(spec_w * pink_filter, n=n)
    pink = pink / max(np.std(pink), 1e-8) * 0.025

    living_ref = (harm + pink).astype(np.float32)
    vacuum_void = harm.astype(np.float32)

    # 3. WHITE_HISS_OVERSHOOT: flat white noise injected into inter-harmonic void
    hiss = rng.standard_normal(n)
    hiss = hiss / max(np.std(hiss), 1e-8) * 0.05
    white_hiss = (harm + hiss).astype(np.float32)

    # F0 track at Vocos hop=240 to also exercise F0->STFT(hop=256) frame alignment!
    n_f0 = n // 240
    f0_track = np.full(n_f0, f0_hz, dtype=np.float32)
    return living_ref, vacuum_void, white_hiss, f0_track


def numpy_eih_loss(
    y_hat: np.ndarray,
    y_ref: np.ndarray,
    f0_hz: np.ndarray,
    sr: int = 48000,
    n_fft: int = 1024,
    hop: int = 256,
) -> Tuple[float, Dict[str, float]]:
    """Exact NumPy mirror of InterHarmonicVoidLoss for environments without PyTorch."""
    win = np.hanning(n_fft + 1)[:-1].astype(np.float64)

    def stft_pwr(x: np.ndarray) -> np.ndarray:
        pad = n_fft // 2
        xp = np.pad(x.astype(np.float64), (pad, pad), mode="reflect")
        n_fr = 1 + (len(xp) - n_fft) // hop
        idx = np.arange(n_fft)[None, :] + (np.arange(n_fr) * hop)[:, None]
        spec = np.fft.rfft(xp[idx] * win[None, :], n=n_fft, axis=1)  # [T, K]
        return (spec.real ** 2 + spec.imag ** 2).T  # [K, T]

    p_hat = stft_pwr(y_hat)
    p_ref = stft_pwr(y_ref)
    n_frames = p_hat.shape[1]
    # Nearest-neighbor align f0
    f0_idx = np.clip(np.floor(np.linspace(0, len(f0_hz) - 1, n_frames)).astype(int), 0, len(f0_hz) - 1)
    f0 = f0_hz[f0_idx].astype(np.float64)[None, :]  # [1, T]

    df = sr / n_fft
    freqs = np.linspace(0.0, 0.5 * sr, n_fft // 2 + 1)[:, None]
    voiced = (f0 > 55.0).astype(np.float64)
    f0_safe = np.maximum(f0, 55.0)
    nearest_k = np.maximum(np.round(freqs / f0_safe), 1.0)
    dist_hz = np.abs(freqs - nearest_k * f0_safe)
    half_w = np.minimum(np.maximum(0.22 * f0_safe, 1.5 * df), 0.42 * f0_safe)
    trans = np.maximum(0.04 * f0_safe, 0.25 * df)
    z = np.clip((dist_hz - half_w) / trans, -40.0, 40.0)
    notch = 1.0 / (1.0 + np.exp(-z))
    band = ((freqs >= 500.0) & (freqs <= 14000.0)).astype(np.float64)
    mask = notch * band * (freqs >= 0.5 * f0_safe).astype(np.float64) * voiced

    eps = 1e-10
    l_mag = float(np.sum(mask * np.abs(0.5 * np.log(p_hat + eps) - 0.5 * np.log(p_ref + eps))) / max(np.sum(mask), 1.0))

    def flatness(p: np.ndarray, m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ws = np.sum(m, axis=0)
        valid = (ws > 4.0).astype(np.float64)
        w = m / np.maximum(ws[None, :], 1e-6)
        log_gm = np.sum(w * np.log(p + eps), axis=0)
        am = np.sum(w * p, axis=0) + eps
        return np.exp(np.clip(log_gm - np.log(am), -30.0, 0.0)), valid

    fl_h, vf = flatness(p_hat, mask)
    fl_r, _ = flatness(p_ref, mask)
    l_flat = float(np.sum(np.abs(fl_h - fl_r) * vf) / max(np.sum(vf), 1.0))

    tilt_band = ((freqs >= 1000.0) & (freqs <= 12000.0)).astype(np.float64)
    m_tilt = mask * tilt_band
    log2_f = np.log2(np.maximum(freqs, 1.0))

    def tilt(p: np.ndarray, m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ws = np.sum(m, axis=0)
        valid = (ws > 6.0).astype(np.float64)
        w = m / np.maximum(ws[None, :], 1e-6)
        y_db = 10.0 * np.log10(p + eps)
        xm = np.sum(w * log2_f, axis=0, keepdims=True)
        ym = np.sum(w * y_db, axis=0, keepdims=True)
        dx = log2_f - xm
        cov = np.sum(w * dx * (y_db - ym), axis=0)
        var = np.maximum(np.sum(w * dx * dx, axis=0), 1e-4)
        return cov / var, valid

    ti_h, vt = tilt(p_hat, m_tilt)
    ti_r, _ = tilt(p_ref, m_tilt)
    l_tilt = float(np.sum(np.abs(ti_h - ti_r) * vt) / max(np.sum(vt), 1.0))

    total = 1.0 * l_mag + 2.0 * l_flat + 0.15 * l_tilt
    return total, {"e_ih_mag": l_mag, "e_ih_flat": l_flat, "e_ih_tilt": l_tilt, "e_ih_total": total}


def run_torch_tests(living_ref: np.ndarray, vacuum_void: np.ndarray, white_hiss: np.ndarray, f0_track: np.ndarray) -> None:
    import torch

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from train_vocos_v2_omni_echogram import InterHarmonicVoidLoss

    loss_fn = InterHarmonicVoidLoss(sample_rate=48000, n_fft=1024, hop_length=256)
    t_ref = torch.from_numpy(living_ref)[None, :]
    t_vac = torch.from_numpy(vacuum_void)[None, :]
    t_hiss = torch.from_numpy(white_hiss)[None, :]
    t_f0 = torch.from_numpy(f0_track)[None, :]

    # (a) Identical signal -> ~0
    l_id, p_id = loss_fn(t_ref, t_ref, t_f0, return_components=True)
    assert l_id.item() < 1e-6, f"Expected ~0 for identical signal, got {l_id.item()}"

    # (b) Catches VACUUM_VOID (pure harmonics, zero inter-harmonic air)
    l_vac, p_vac = loss_fn(t_vac, t_ref, t_f0, return_components=True)
    assert l_vac.item() > 0.5, f"Expected strong VACUUM_VOID penalty (>0.5), got {l_vac.item():.4f}"
    assert p_vac["e_ih_mag"] > 0.5, f"Expected strong VACUUM_VOID log-mag penalty, got {p_vac}"

    # (c) Catches WHITE_HISS_OVERSHOOT (flat white noise in void)
    l_hiss, p_hiss = loss_fn(t_hiss, t_ref, t_f0, return_components=True)
    assert l_hiss.item() > 0.5, f"Expected strong WHITE_HISS_OVERSHOOT penalty (>0.5), got {l_hiss.item():.4f}"
    assert p_hiss["e_ih_flat"] > 0.05, f"Expected flatness penalty on white hiss, got {p_hiss}"
    assert p_hiss["e_ih_tilt"] > 1.5, f"Expected tilt penalty (dB/oct) on white hiss, got {p_hiss}"

    # (d) Gradients are finite and non-zero (including under bfloat16 autocast!)
    y_param = t_vac.clone().detach().requires_grad_(True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        l_grad = loss_fn(y_param, t_ref, t_f0)
    l_grad.backward()
    assert y_param.grad is not None, "Gradient is None!"
    assert torch.isfinite(y_param.grad).all(), "Non-finite gradients detected!"
    grad_norm = float(y_param.grad.norm().item())
    assert grad_norm > 1e-6, f"Gradient vanished (norm={grad_norm})"

    # Also verify unvoiced-only batch returns finite 0 with finite 0 grad (no NaN!)
    y_uv = t_ref.clone().detach().requires_grad_(True)
    l_uv = loss_fn(y_uv, t_ref, torch.zeros_like(t_f0))
    l_uv.backward()
    assert torch.isfinite(l_uv) and torch.isfinite(y_uv.grad).all(), "Unvoiced batch produced NaN!"

    print(
        f"[PASS:PyTorch {torch.__version__}] "
        f"id={l_id.item():.6f} | "
        f"vacuum={l_vac.item():.4f} (mag={p_vac['e_ih_mag']:.3f}, flat={p_vac['e_ih_flat']:.3f}, tilt={p_vac['e_ih_tilt']:.2f}) | "
        f"hiss={l_hiss.item():.4f} (mag={p_hiss['e_ih_mag']:.3f}, flat={p_hiss['e_ih_flat']:.3f}, tilt={p_hiss['e_ih_tilt']:.2f}) | "
        f"bf16_grad_norm={grad_norm:.5f}"
    )


def run_numpy_fallback(living_ref: np.ndarray, vacuum_void: np.ndarray, white_hiss: np.ndarray, f0_track: np.ndarray) -> None:
    l_id, _ = numpy_eih_loss(living_ref, living_ref, f0_track)
    l_vac, p_vac = numpy_eih_loss(vacuum_void, living_ref, f0_track)
    l_hiss, p_hiss = numpy_eih_loss(white_hiss, living_ref, f0_track)

    assert l_id < 1e-6, f"Expected ~0 for identical signal, got {l_id}"
    assert l_vac > 0.5, f"Expected strong VACUUM_VOID penalty, got {l_vac:.4f}"
    assert l_hiss > 0.5, f"Expected strong WHITE_HISS_OVERSHOOT penalty, got {l_hiss:.4f}"
    assert p_hiss["e_ih_flat"] > 0.05 and p_hiss["e_ih_tilt"] > 1.5, f"Hiss flat/tilt too weak: {p_hiss}"

    print(
        f"[PASS:NumPy-Fallback] "
        f"id={l_id:.6f} | "
        f"vacuum={l_vac:.4f} (mag={p_vac['e_ih_mag']:.3f}, flat={p_vac['e_ih_flat']:.3f}, tilt={p_vac['e_ih_tilt']:.2f}) | "
        f"hiss={l_hiss:.4f} (mag={p_hiss['e_ih_mag']:.3f}, flat={p_hiss['e_ih_flat']:.3f}, tilt={p_hiss['e_ih_tilt']:.2f})"
    )


def load_mirror_best_artifacts() -> Callable:
    """Load real `mirror_best_artifacts` from trainer (direct import or AST-extracted stdlib slice)."""
    try:
        if str(SCRIPT_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPT_DIR))
        from train_vocos_v2_omni_echogram import mirror_best_artifacts

        return mirror_best_artifacts
    except ImportError:
        src = TRAINER_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(TRAINER_PATH))
        wanted = {
            "_compute_sha256",
            "_atomic_write_text",
            "_atomic_copy_file",
            "_upload_gh_release_asset",
            "mirror_best_artifacts",
        }
        mod_ast = ast.Module(
            body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted],
            type_ignores=[],
        )
        ns: Dict[str, object] = {
            "Dict": Dict,
            "List": List,
            "Optional": Optional,
            "Path": Path,
            "hashlib": hashlib,
            "os": os,
            "shutil": shutil,
            "subprocess": subprocess,
            "threading": threading,
        }
        exec(compile(mod_ast, str(TRAINER_PATH), "exec"), ns)
        fn = ns.get("mirror_best_artifacts")
        assert callable(fn), "Failed to extract mirror_best_artifacts from trainer"
        return fn  # type: ignore[return-value]


def run_mirror_tests() -> None:
    mirror_best_artifacts = load_mirror_best_artifacts()

    with tempfile.TemporaryDirectory(prefix="ursula_mirror_test_") as td:
        root = Path(td)
        out_dir = root / "out"
        out_dir.mkdir()
        bundle = out_dir / "voxvoc02_omni_best_bundle.zip"
        metrics = out_dir / "metrics_history.json"
        payload = b"PK\x03\x04fake-voxvoc02-omni-echo-bundle-bytes-" * 128
        metrics_text = '[{"step": 1000, "composite_score": 0.42}]\n'
        bundle.write_bytes(payload)
        metrics.write_text(metrics_text, encoding="utf-8")
        expected_sha = hashlib.sha256(payload).hexdigest()

        # 1. Standalone .sha256 written even without mirror_dir
        res_local = mirror_best_artifacts(bundle_zip=bundle, metrics_path=metrics, mirror_dir=None)
        sha_file = Path(f"{bundle}.sha256")
        assert sha_file.is_file(), "Expected standalone .sha256 next to bundle"
        assert res_local["sha256"] == expected_sha, f"SHA mismatch: {res_local['sha256']} != {expected_sha}"
        assert sha_file.read_text(encoding="utf-8").strip() == f"{expected_sha}  {bundle.name}"

        # 2. Atomic mirror to temp mirror_dir (zip + metrics_history.json + .sha256, zero .tmp left)
        mirror_dir = root / "drive_mirror" / "omni_echo"
        res_ok = mirror_best_artifacts(bundle_zip=bundle, metrics_path=metrics, mirror_dir=mirror_dir)
        assert res_ok["mirrored"] is True, f"Expected mirrored=True, got {res_ok}"
        for fname in (bundle.name, metrics.name, sha_file.name):
            dst = mirror_dir / fname
            assert dst.is_file(), f"Missing mirrored file: {dst}"
        assert (mirror_dir / bundle.name).read_bytes() == payload
        assert (mirror_dir / metrics.name).read_text(encoding="utf-8") == metrics_text
        assert (mirror_dir / sha_file.name).read_text(encoding="utf-8").strip() == f"{expected_sha}  {bundle.name}"
        leftover_tmp = [p for p in list(out_dir.rglob("*.tmp")) + list(mirror_dir.rglob("*.tmp"))]
        assert not leftover_tmp, f"Found leftover .tmp files: {leftover_tmp}"

        # 3. Failing / unwritable mirror path must NOT raise and must log [MIRROR WARN]
        blocker_file = root / "not_a_directory"
        blocker_file.write_text("file-blocking-mkdir", encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res_fail = mirror_best_artifacts(
                bundle_zip=bundle,
                metrics_path=metrics,
                mirror_dir=blocker_file / "nested",
            )
        out_log = buf.getvalue()
        assert res_fail["mirrored"] is False, f"Expected mirrored=False on failing mirror, got {res_fail}"
        assert "[MIRROR WARN]" in out_log, f"Expected [MIRROR WARN] in output, got: {out_log!r}"
        assert not list(out_dir.rglob("*.tmp")), "Leftover .tmp in out_dir after failed mirror"

    print(f"[PASS:mirror_best_artifacts] sha256={expected_sha[:12]}... atomic_mirror=OK fail_graceful=OK zero_tmp=OK")


def main() -> None:
    # (e) Syntax check via py_compile on trainer
    py_compile.compile(str(TRAINER_PATH), doraise=True)
    print(f"[PASS:py_compile] {TRAINER_PATH.name} compiled cleanly")

    run_mirror_tests()

    living_ref, vacuum_void, white_hiss, f0_track = synth_test_signals()
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        run_torch_tests(living_ref, vacuum_void, white_hiss, f0_track)
    else:
        run_numpy_fallback(living_ref, vacuum_void, white_hiss, f0_track)


if __name__ == "__main__":
    main()
