#!/usr/bin/env python3
"""GPU Wave 3 Trainer: VOXVOC02-OMNI-ECHO (Unified 4-Domain 48 kHz Vocoder + E_ih + WavLM).

Trains a single unified 19.9 MB zero-dep Rust `VOXVOC02` (`H=256`, `flags=3`) vocoder
simultaneously on all 4 native 48 kHz dry domains:
  - `gtsinger`  (singing, default weight 0.35)
  - `vctk`      (dry speech, default weight 0.20)
  - `tinysol`   (14 orchestral solo instruments, default weight 0.25)
  - `guitarset` (acoustic guitar, default weight 0.20)

Training-only perceptual + negative-space supervision (0 extra bytes at Rust export!):
  1. Differentiable `InterHarmonicVoidLoss` (`E_ih`):
     - Smooth harmonic notch mask `M_ih(b, k, t) in [0, 1]` on voiced frames (`f0 > 55 Hz`),
       zeroing harmonic peaks `k * f0` within `±max(0.22 * f0, 1.5 * df)` (capped at `0.42 * f0`
       for deep bass voices so inter-harmonic valleys remain non-empty) across `500–14,000 Hz`.
     - (a) Inter-harmonic log-magnitude L1 (prevents `VACUUM_VOID`, matches room/breath/rosin air)
     - (b) Inter-harmonic spectral flatness L1 (prevents `WHITE_HISS_OVERSHOOT` & `VACUUM_VOID`)
     - (c) Inter-harmonic spectral tilt L1 in dB/oct over `1–12 kHz` (locks `-4` to `-9 dB/oct` slope)
     - Explicitly fp32-safe under `torch.amp.autocast('cuda', dtype=torch.bfloat16)`.
  2. Frozen `microsoft/wavlm-base` multi-layer perceptual feature matching (`--wavlm-weight 1.5`).
  3. Best-checkpoint auto-zip (`voxvoc02_omni_best_bundle.zip`) + per-domain A/B WAVs + plateau stop.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_vocos_v2_colab as base
import train_vocos_v2_p2 as p2

torch.set_float32_matmul_precision("high")

DEFAULT_OMNI_SOURCES = [
    "gtsinger:/content/gtsinger_en:0.35",
    "vctk:/content/vctk_48k:0.20",
    "tinysol:/content/tinysol_48k:0.25",
    "guitarset:/content/guitarset_48k:0.20",
]


def _compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(dst: Path, text: str) -> None:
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
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    try:
        with src.open("rb") as f_in, tmp.open("wb") as f_out:
            shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
            f_out.flush()
            try:
                os.fsync(f_out.fileno())
            except OSError:
                pass
        os.replace(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _upload_gh_release_rest_api(
    bundle_zip: Path,
    tag: str,
    repo: str,
    token: str,
    timeout_s: float = 90.0,
) -> bool:
    """Pure-stdlib GitHub Releases REST API uploader (works on stock Colab VMs without `gh` CLI)."""
    import urllib.error
    import urllib.parse
    import urllib.request

    api_base = f"https://api.github.com/repos/{repo}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ursula-colab-mirror/1.0",
    }

    def _req(url: str, method: str = "GET", data: Optional[bytes] = None, extra_headers: Optional[Dict[str, str]] = None) -> Dict[str, object]:
        h = dict(headers)
        if extra_headers:
            h.update(extra_headers)
        req = urllib.request.Request(url, data=data, headers=h, method=method)
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}

    try:
        try:
            rel = _req(f"{api_base}/releases/tags/{urllib.parse.quote(tag, safe='')}")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            payload = json.dumps({
                "tag_name": tag,
                "name": tag,
                "body": "Auto-mirrored VOXVOC02-OMNI-ECHO [BEST] bundle (zero-loss Colab mirror)",
                "prerelease": True,
                "draft": False,
            }).encode("utf-8")
            rel = _req(f"{api_base}/releases", method="POST", data=payload, extra_headers={"Content-Type": "application/json"})

        upload_url_tpl = str(rel.get("upload_url", ""))
        upload_base = upload_url_tpl.split("{", 1)[0]
        if not upload_base:
            raise RuntimeError("GitHub release response missing upload_url")

        existing_assets = {str(a.get("name")): int(a.get("id")) for a in (rel.get("assets") or []) if isinstance(a, dict)}
        files_to_upload = [bundle_zip]
        sha_path = Path(f"{bundle_zip}.sha256")
        if sha_path.is_file():
            files_to_upload.append(sha_path)

        for fp in files_to_upload:
            if fp.name in existing_assets:
                aid = existing_assets[fp.name]
                _req(f"{api_base}/releases/assets/{aid}", method="DELETE")
            up_url = f"{upload_base}?name={urllib.parse.quote(fp.name)}"
            ctype = "application/zip" if fp.suffix == ".zip" else "text/plain; charset=utf-8"
            raw_bytes = fp.read_bytes()
            _req(
                up_url,
                method="POST",
                data=raw_bytes,
                extra_headers={"Content-Type": ctype, "Content-Length": str(len(raw_bytes))},
            )
        print(f"[MIRROR] REST-API uploaded {[f.name for f in files_to_upload]} -> {repo}@{tag}", flush=True)
        return True
    except Exception as exc:
        print(f"[MIRROR WARN] GitHub REST API upload failed for {repo}@{tag}: {exc}", flush=True)
        return False


def _upload_gh_release_asset(
    bundle_zip: Path,
    tag: str,
    repo: str,
    timeout_s: float = 90.0,
) -> bool:
    token = (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if token:
        if _upload_gh_release_rest_api(bundle_zip, tag, repo, token, timeout_s=timeout_s):
            return True
    if shutil.which("gh") is None:
        if not token:
            print("[MIRROR WARN] Neither GH_TOKEN/GITHUB_TOKEN nor `gh` CLI available; skipping GitHub upload", flush=True)
        return False
    try:
        up = subprocess.run(
            ["gh", "release", "upload", tag, str(bundle_zip), "--repo", repo, "--clobber"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if up.returncode == 0:
            print(f"[MIRROR] Uploaded {bundle_zip.name} -> gh release {repo}@{tag}", flush=True)
            return True

        cr = subprocess.run(
            [
                "gh",
                "release",
                "create",
                tag,
                str(bundle_zip),
                "--repo",
                repo,
                "--prerelease",
                "--title",
                tag,
                "--notes",
                "Auto-mirrored VOXVOC02-OMNI-ECHO [BEST] bundle",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if cr.returncode == 0:
            print(f"[MIRROR] Created prerelease & uploaded {bundle_zip.name} -> {repo}@{tag}", flush=True)
            return True
        err = (cr.stderr or up.stderr or "").strip()
        print(f"[MIRROR WARN] gh release upload/create failed for {repo}@{tag}: {err}", flush=True)
        return False
    except subprocess.TimeoutExpired:
        print(f"[MIRROR WARN] gh release upload timed out after {timeout_s:.0f}s for {repo}@{tag}", flush=True)
        return False
    except Exception as exc:
        print(f"[MIRROR WARN] gh release upload error for {repo}@{tag}: {exc}", flush=True)
        return False


def mirror_best_artifacts(
    bundle_zip: Path,
    metrics_path: Optional[Path] = None,
    mirror_dir: Optional[Path] = None,
    gh_release_tag: Optional[str] = None,
    gh_repo: str = "xirtus/ursula",
    gh_timeout_s: float = 90.0,
    gh_async: bool = True,
) -> Dict[str, object]:
    """Write `<bundle>.sha256`, atomically mirror [BEST] artifacts, and optionally upload via `gh`.

    Never raises on transient mirror/network failures; logs `[MIRROR WARN]` so training continues.
    """
    bundle_zip = Path(bundle_zip)
    sha_path = Path(f"{bundle_zip}.sha256")
    digest: Optional[str] = None

    try:
        digest = _compute_sha256(bundle_zip)
        _atomic_write_text(sha_path, f"{digest}  {bundle_zip.name}\n")
    except Exception as exc:
        print(f"[MIRROR WARN] Failed to write {sha_path}: {exc}", flush=True)

    mirrored_ok = False
    mirrored_files: List[Path] = []
    if mirror_dir is not None:
        m_dir = Path(mirror_dir)
        sources = [bundle_zip]
        if metrics_path is not None and Path(metrics_path).is_file():
            sources.append(Path(metrics_path))
        if sha_path.is_file():
            sources.append(sha_path)
        try:
            m_dir.mkdir(parents=True, exist_ok=True)
            for src in sources:
                dst = m_dir / src.name
                _atomic_copy_file(src, dst)
                mirrored_files.append(dst)
            mirrored_ok = True
            print(
                f"[MIRROR] Atomically mirrored {len(mirrored_files)} files -> {m_dir}",
                flush=True,
            )
        except Exception as exc:
            print(f"[MIRROR WARN] Mirror to {m_dir} failed (training continues): {exc}", flush=True)

    gh_thread: Optional[threading.Thread] = None
    if gh_release_tag:
        has_token = bool((os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip())
        if not has_token and shutil.which("gh") is None:
            print("[MIRROR WARN] Neither GH_TOKEN/GITHUB_TOKEN nor `gh` CLI available; skipping GitHub release upload", flush=True)
        elif gh_async:
            gh_thread = threading.Thread(
                target=_upload_gh_release_asset,
                args=(bundle_zip, gh_release_tag, gh_repo, gh_timeout_s),
                daemon=True,
                name="gh-release-mirror",
            )
            gh_thread.start()
        else:
            _upload_gh_release_asset(bundle_zip, gh_release_tag, gh_repo, gh_timeout_s)

    return {
        "sha256": digest,
        "sha256_path": sha_path,
        "mirrored": mirrored_ok,
        "mirrored_files": mirrored_files,
        "gh_thread": gh_thread,
    }


class InterHarmonicVoidLoss(nn.Module):
    """Differentiable ECHOGRAM Channel-1 (`E_ih`) Inter-Harmonic Void Loss.

    Operates in fp32 (disabling bf16/fp16 autocast internally) so `log`/`exp`
    and weighted OLS spectral tilt never overflow or NaN. Adds 0 parameters
    to the exported Rust `VOXVOC02` binary.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        n_fft: int = 1024,
        hop_length: int = 256,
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
        piriform_weight: float = 0.08,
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
        self.piriform_weight = float(piriform_weight)
        self.eps = float(eps)

        freqs = torch.linspace(0.0, 0.5 * sample_rate, n_fft // 2 + 1, dtype=torch.float32)
        band_mask = ((freqs >= f_lo) & (freqs <= f_hi)).to(torch.float32)
        tilt_band_mask = ((freqs >= tilt_f_lo) & (freqs <= tilt_f_hi)).to(torch.float32)
        piri_dip_mask = ((freqs >= 4300.0) & (freqs <= 5200.0)).to(torch.float32)
        piri_flank_mask = (((freqs >= 3000.0) & (freqs < 4300.0)) | ((freqs > 5200.0) & (freqs <= 6800.0))).to(torch.float32)
        log2_freqs = torch.log2(freqs.clamp(min=1.0))

        self.register_buffer("window", torch.hann_window(n_fft, dtype=torch.float32), persistent=False)
        self.register_buffer("freqs", freqs.view(1, -1, 1), persistent=False)
        self.register_buffer("band_mask", band_mask.view(1, -1, 1), persistent=False)
        self.register_buffer("tilt_band_mask", tilt_band_mask.view(1, -1, 1), persistent=False)
        self.register_buffer("piri_dip_mask", piri_dip_mask.view(1, -1, 1), persistent=False)
        self.register_buffer("piri_flank_mask", piri_flank_mask.view(1, -1, 1), persistent=False)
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
            # Nearest-neighbor keeps exact 0.0 unvoiced flags without smearing edges.
            f0 = F.interpolate(f0.unsqueeze(1), size=target_frames, mode="nearest").squeeze(1)
        return f0

    def build_void_mask(self, f0_hz: torch.Tensor, target_frames: int) -> torch.Tensor:
        """Build smooth differentiable inter-harmonic notch mask `M_ih(b, k, t) in [0, 1]`."""
        f0 = self._align_f0(f0_hz, target_frames).unsqueeze(1)  # [B, 1, T]
        voiced = (f0 > self.voiced_f0_min).to(torch.float32)
        f0_safe = f0.clamp(min=self.voiced_f0_min)

        ratio = self.freqs / f0_safe  # [B, K, T]
        nearest_k = torch.round(ratio).clamp(min=1.0)
        dist_hz = (self.freqs - nearest_k * f0_safe).abs()

        # Zero harmonic peaks within ±max(0.22 * f0, 1.5 * df), capped at 0.42 * f0
        # so deep bass voices (60-150 Hz) still preserve the inter-harmonic midpoint valley.
        half_width_hz = torch.minimum(
            torch.maximum(self.tooth_frac * f0_safe, torch.full_like(f0_safe, self.tooth_min_hz)),
            0.42 * f0_safe,
        )
        transition_hz = torch.maximum(0.04 * f0_safe, torch.full_like(f0_safe, 0.25 * self.df))
        notch = torch.sigmoid((dist_hz - half_width_hz) / transition_hz)

        above_f0 = (self.freqs >= 0.5 * f0_safe).to(torch.float32)
        return notch * self.band_mask * above_f0 * voiced

    def _spectral_flatness(self, power: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w_sum = mask.sum(dim=1)  # [B, T]
        valid = (w_sum > 4.0).to(torch.float32)
        w = mask / w_sum.unsqueeze(1).clamp(min=1e-6)
        log_gm = (w * torch.log(power + self.eps)).sum(dim=1)
        am = (w * power).sum(dim=1) + self.eps
        # Jensen's inequality guarantees log_gm - log(am) <= 0, so exp never overflows.
        flat = torch.exp((log_gm - torch.log(am)).clamp(min=-30.0, max=0.0))
        return flat, valid

    def _spectral_tilt_db_per_oct(
        self, power: torch.Tensor, mask_tilt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w_sum = mask_tilt.sum(dim=1)  # [B, T]
        valid = (w_sum > 6.0).to(torch.float32)
        w = mask_tilt / w_sum.unsqueeze(1).clamp(min=1e-6)
        y_db = (10.0 / math.log(10.0)) * torch.log(power + self.eps)  # 10 * log10(P + eps)
        x = self.log2_freqs
        x_mean = (w * x).sum(dim=1, keepdim=True)
        y_mean = (w * y_db).sum(dim=1, keepdim=True)
        dx = x - x_mean
        cov_xy = (w * dx * (y_db - y_mean)).sum(dim=1)
        var_x = (w * dx.square()).sum(dim=1).clamp(min=1e-4)
        slope = cov_xy / var_x
        return slope, valid

    def forward(
        self,
        y_hat: torch.Tensor,
        y_ref: torch.Tensor,
        f0_hz: torch.Tensor,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        if y_hat.ndim == 3 and y_hat.shape[1] == 1:
            y_hat = y_hat.squeeze(1)
        if y_ref.ndim == 3 and y_ref.shape[1] == 1:
            y_ref = y_ref.squeeze(1)
        if y_hat.ndim == 1:
            y_hat = y_hat.unsqueeze(0)
        if y_ref.ndim == 1:
            y_ref = y_ref.unsqueeze(0)

        dev_type = y_hat.device.type if y_hat.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            yh = y_hat.float()
            yr = y_ref.float()
            n_min = min(yh.shape[-1], yr.shape[-1])
            yh = yh[..., :n_min]
            yr = yr[..., :n_min]

            stft_hat = torch.stft(
                yh,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
                center=True,
                return_complex=True,
            )
            stft_ref = torch.stft(
                yr,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
                center=True,
                return_complex=True,
            )
            p_hat = stft_hat.real.square() + stft_hat.imag.square()
            p_ref = stft_ref.real.square() + stft_ref.imag.square()

            mask = self.build_void_mask(f0_hz, p_hat.shape[-1]).detach()
            mask_total = mask.sum()
            if float(mask_total.item()) < 4.0:
                zero = yh.sum() * 0.0
                if return_components:
                    return zero, {"e_ih_mag": 0.0, "e_ih_flat": 0.0, "e_ih_tilt": 0.0, "e_ih_total": 0.0}
                return zero

            # (a) Inter-harmonic log-magnitude L1
            log_mag_hat = 0.5 * torch.log(p_hat + self.eps)
            log_mag_ref = 0.5 * torch.log(p_ref + self.eps)
            l_mag = (mask * (log_mag_hat - log_mag_ref).abs()).sum() / mask_total.clamp(min=1.0)

            # (b) Inter-harmonic spectral flatness L1
            flat_hat, valid_f = self._spectral_flatness(p_hat, mask)
            flat_ref, _ = self._spectral_flatness(p_ref, mask)
            l_flat = ((flat_hat - flat_ref).abs() * valid_f).sum() / valid_f.sum().clamp(min=1.0)

            # (c) Inter-harmonic spectral tilt L1 (dB/oct over 1-12 kHz)
            mask_tilt = mask * self.tilt_band_mask
            tilt_hat, valid_t = self._spectral_tilt_db_per_oct(p_hat, mask_tilt)
            tilt_ref, _ = self._spectral_tilt_db_per_oct(p_ref, mask_tilt)
            l_tilt = ((tilt_hat - tilt_ref).abs() * valid_t).sum() / valid_t.sum().clamp(min=1.0)

            # (d) Differentiable E_cp Piriform Cavity Shadow (4.3-5.2 kHz dip vs 3.0-4.3 & 5.2-6.8 kHz flanks)
            dip_hat = 10.0 * torch.log10((p_hat * self.piri_dip_mask).sum(dim=1) / self.piri_dip_mask.sum().clamp(min=1.0) + self.eps)
            flk_hat = 10.0 * torch.log10((p_hat * self.piri_flank_mask).sum(dim=1) / self.piri_flank_mask.sum().clamp(min=1.0) + self.eps)
            dip_ref = 10.0 * torch.log10((p_ref * self.piri_dip_mask).sum(dim=1) / self.piri_dip_mask.sum().clamp(min=1.0) + self.eps)
            flk_ref = 10.0 * torch.log10((p_ref * self.piri_flank_mask).sum(dim=1) / self.piri_flank_mask.sum().clamp(min=1.0) + self.eps)
            l_piri = (((dip_hat - flk_hat) - (dip_ref - flk_ref)).abs() * valid_f).sum() / valid_f.sum().clamp(min=1.0)

            total = self.mag_weight * l_mag + self.flat_weight * l_flat + self.tilt_weight * l_tilt + self.piriform_weight * l_piri

        if return_components:
            return total, {
                "e_ih_mag": float(l_mag.detach().item()),
                "e_ih_flat": float(l_flat.detach().item()),
                "e_ih_tilt": float(l_tilt.detach().item()),
                "e_cp_piriform": float(l_piri.detach().item()),
                "e_ih_total": float(total.detach().item()),
            }
        return total


class FrozenWavLMPerceptualLoss(nn.Module):
    """Multi-layer L1 feature matching on frozen `microsoft/wavlm-base` (16 kHz, layers 2,4,6,8)."""

    def __init__(
        self,
        model_id: str = "microsoft/wavlm-base",
        layers: Tuple[int, ...] = (2, 4, 6, 8),
    ) -> None:
        super().__init__()
        from transformers import WavLMModel

        self.wavlm = WavLMModel.from_pretrained(model_id)
        self.wavlm.eval()
        for p in self.wavlm.parameters():
            p.requires_grad_(False)
        self.layers = layers
        self.register_buffer(
            "lp_kernel",
            torch.tensor([0.02, 0.06, 0.12, 0.18, 0.24, 0.18, 0.12, 0.06, 0.02], dtype=torch.float32).view(1, 1, 9),
            persistent=False,
        )

    def _to_16k(self, wav_48k: torch.Tensor) -> torch.Tensor:
        x = wav_48k.float().unsqueeze(1)
        rms = torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-8)
        x = (x / rms.clamp(min=0.02)).clamp(-5.0, 5.0)
        y = F.conv1d(F.pad(x, (4, 4), mode="reflect"), self.lp_kernel, stride=3)
        return y.squeeze(1)

    def forward(self, y_hat_48k: torch.Tensor, y_real_48k: torch.Tensor) -> torch.Tensor:
        x_f = self._to_16k(y_hat_48k)
        with torch.no_grad():
            x_r = self._to_16k(y_real_48k)
            out_r = self.wavlm(x_r, output_hidden_states=True).hidden_states
            ref_feats = [out_r[i].detach() for i in self.layers]
        out_f = self.wavlm(x_f, output_hidden_states=True).hidden_states
        loss = x_f.new_tensor(0.0)
        for rf, idx in zip(ref_feats, self.layers):
            loss = loss + F.l1_loss(out_f[idx].float(), rf.float())
        return loss / len(self.layers)


def parse_omni_source(spec: str, default_max_files: int = 1600) -> Tuple[str, Path, float, int, bool]:
    """Parse `name:dir:weight[:max_files[:allow_upsample]]` (backwards-compatible with P2 format)."""
    parts = spec.split(":")
    if len(parts) < 3:
        raise ValueError(f"Expected name:dir:weight[:max_files[:allow_upsample]], got {spec!r}")
    name = parts[0].strip()
    root = Path(parts[1].strip())
    weight = float(parts[2].strip())
    max_files = default_max_files
    # TinySOL and GuitarSet releases are frequently 44.1 kHz; allow clean resampling by default.
    allow_up = name.lower() in ("tinysol", "guitarset")

    if len(parts) >= 4 and parts[3].strip():
        tok = parts[3].strip()
        low = tok.lower()
        if low in ("true", "false", "yes", "no", "up") or (len(parts) == 4 and low in ("0", "1")):
            allow_up = low in ("1", "true", "yes", "up")
        elif tok.lstrip("-").isdigit():
            max_files = int(tok)
        else:
            raise ValueError(f"Invalid 4th field in --source {spec!r}: {tok!r}")
    if len(parts) >= 5 and parts[4].strip():
        allow_up = parts[4].strip().lower() in ("1", "true", "yes", "up")
    return name, root, weight, max_files, allow_up


def sample_weighted_batch_with_sources(
    pools: List[Tuple[str, List[Dict], float]],
    batch_size: int,
    aug_prob: float,
    max_shift_st: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    valid_pools = [(n, items, w) for n, items, w in pools if items]
    tot = sum(w for _, _, w in valid_pools)
    probs = [w / tot for _, _, w in valid_pools]

    chosen_items: List[Dict] = []
    chosen_sources: List[str] = []
    for _ in range(batch_size):
        u = random.random()
        acc = 0.0
        pick_name, pick_items = valid_pools[-1][0], valid_pools[-1][1]
        for (n, items, _), p in zip(valid_pools, probs):
            acc += p
            if u <= acc:
                pick_name, pick_items = n, items
                break
        chosen_sources.append(pick_name)
        chosen_items.append(random.choice(pick_items))

    wavs, f0s = [], []
    shifts = [s for s in range(-max_shift_st, max_shift_st + 1) if s != 0]
    for item in chosen_items:
        wav = item["wav_i16"].astype(np.float32) / 32767.0
        f0 = item["f0"]
        if shifts and random.random() < aug_prob:
            st = float(random.choice(shifts))
            wav_s, f0_s = base.varispeed_resample(wav, f0, st)
            n_fr = len(wav_s) // base.HOP_LENGTH
            if n_fr >= base.VOCOS_CROP_FRAMES:
                sf_idx = random.randint(0, n_fr - base.VOCOS_CROP_FRAMES)
                seg = wav_s[sf_idx * base.HOP_LENGTH : (sf_idx + base.VOCOS_CROP_FRAMES) * base.HOP_LENGTH]
                f0_seg = f0_s[sf_idx : sf_idx + base.VOCOS_CROP_FRAMES]
                if float(np.sqrt(np.mean(seg * seg))) >= 0.01:
                    wavs.append(seg)
                    f0s.append(f0_seg)
                    continue
        sf_idx = int(random.choice(item["valid_starts"]))
        wavs.append(wav[sf_idx * base.HOP_LENGTH : (sf_idx + base.VOCOS_CROP_FRAMES) * base.HOP_LENGTH])
        f0s.append(f0[sf_idx : sf_idx + base.VOCOS_CROP_FRAMES])
    return torch.from_numpy(np.stack(wavs, axis=0)), torch.from_numpy(np.stack(f0s, axis=0)), chosen_sources


@torch.no_grad()
def evaluate_omni(
    gen: base.VocosHNMV2,
    val_items: List[Dict],
    mel_fn: base.MelSpectrogram48k,
    spec_loss_fn: base.PhaseAwareMRSTFTLoss,
    eih_loss_fn: InterHarmonicVoidLoss,
    device: torch.device,
    out_wav_dir: Path,
    wavs_per_source: int = 2,
) -> Dict:
    """Evaluate all domains separately with Mel-L1, HF-Mel-L1, MR-STFT, Phase, ZCR, and E_ih."""
    gen.eval()
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    max_frames = int(4.0 * base.SAMPLE_RATE / base.HOP_LENGTH)
    mel_l1s, hf_mel_l1s, stft_ls, phase_ls, zcr_rs = [], [], [], [], []
    eih_ls, eih_mags, eih_flats, eih_tilts = [], [], [], []
    by_src: Dict[str, List[float]] = {}
    by_src_eih: Dict[str, List[float]] = {}
    saved_per_src: Dict[str, int] = {}
    hf_start = 42  # >= ~3.5 kHz on 80-bin HTK 40..18000 Hz

    for i, item in enumerate(val_items):
        wav_np = item["wav_i16"].astype(np.float32) / 32767.0
        n_fr = min(max_frames, len(wav_np) // base.HOP_LENGTH)
        if n_fr < 40:
            continue
        wav_np = wav_np[: n_fr * base.HOP_LENGTH]
        f0_np = item["f0"][:n_fr]

        wav_t = torch.from_numpy(wav_np)[None, :].to(device)
        f0_t = torch.from_numpy(f0_np)[None, :].to(device)
        mel_t = mel_fn(wav_t, safe_grad=False)
        pred_t = gen(mel_t, f0_t, seed=42 + i)
        mel_p = mel_fn(pred_t, safe_grad=False)

        ml1 = float(F.l1_loss(mel_p, mel_t).item())
        hfl1 = float(F.l1_loss(mel_p[:, hf_start:, :], mel_t[:, hf_start:, :]).item())
        lm, _lc, lp = spec_loss_fn(pred_t, wav_t)
        l_eih, eih_parts = eih_loss_fn(pred_t, wav_t, f0_t, return_components=True)

        pred_np = pred_t[0].cpu().numpy()
        z_ref = base.zero_crossing_rate_hz(wav_np)
        z_pred = base.zero_crossing_rate_hz(pred_np)
        zr = z_pred / max(z_ref, 1.0)

        mel_l1s.append(ml1)
        hf_mel_l1s.append(hfl1)
        stft_ls.append(float(lm.item()))
        phase_ls.append(float(lp.item()))
        zcr_rs.append(zr)
        eih_ls.append(float(l_eih.item()))
        eih_mags.append(eih_parts["e_ih_mag"])
        eih_flats.append(eih_parts["e_ih_flat"])
        eih_tilts.append(eih_parts["e_ih_tilt"])

        src = item["source"]
        by_src.setdefault(src, []).append(ml1)
        by_src_eih.setdefault(src, []).append(float(l_eih.item()))

        if saved_per_src.get(src, 0) < wavs_per_source:
            saved_per_src[src] = saved_per_src.get(src, 0) + 1
            tag = f"{i:02d}_{item['name'][:30]}"
            sf.write(str(out_wav_dir / f"{tag}_ref.wav"), wav_np, base.SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(out_wav_dir / f"{tag}_voxvoc02.wav"), pred_np, base.SAMPLE_RATE, subtype="PCM_16")

    mean_mel = float(np.mean(mel_l1s))
    mean_hf = float(np.mean(hf_mel_l1s))
    mean_stft = float(np.mean(stft_ls))
    mean_phase = float(np.mean(phase_ls))
    mean_zcr = float(np.mean(zcr_rs))
    mean_eih = float(np.mean(eih_ls))
    zcr_pen = abs(math.log(max(mean_zcr, 0.1)))

    p2_composite = mean_mel + 0.35 * mean_hf + 0.25 * mean_stft + 0.20 * mean_phase + 0.35 * zcr_pen
    composite = p2_composite + 0.10 * mean_eih
    return {
        "mel_l1": round(mean_mel, 4),
        "hf_mel_l1": round(mean_hf, 4),
        "mr_stft": round(mean_stft, 4),
        "phase_if_loss": round(mean_phase, 4),
        "e_ih_loss": round(mean_eih, 4),
        "e_ih_mag": round(float(np.mean(eih_mags)), 4),
        "e_ih_flat": round(float(np.mean(eih_flats)), 4),
        "e_ih_tilt": round(float(np.mean(eih_tilts)), 4),
        "zcr_ratio": round(mean_zcr, 4),
        "zcr_ratio_max": round(float(np.max(zcr_rs)), 4),
        "by_src_mel_l1": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_src.items())},
        "by_src_e_ih_loss": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_src_eih.items())},
        "p2_composite_score": round(p2_composite, 4),
        "composite_score": round(composite, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="VOXVOC02-OMNI-ECHO unified 4-domain 48 kHz vocoder trainer")
    ap.add_argument(
        "--source",
        action="append",
        default=None,
        help="name:dir:weight[:max_files[:allow_upsample]] (repeat per domain; defaults to 4-domain OMNI mix)",
    )
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/voxvoc02_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/voxvoc02_omni_echo"))
    ap.add_argument(
        "--mirror-dir",
        type=Path,
        default=None,
        help="Optional persistent mirror dir (e.g. Drive) for atomic [BEST] bundle + metrics + .sha256 backup",
    )
    ap.add_argument(
        "--gh-release-tag",
        type=str,
        default=None,
        help="Optional GitHub release tag to upload latest [BEST] bundle via gh CLI (non-blocking, 90s timeout)",
    )
    ap.add_argument(
        "--gh-repo",
        type=str,
        default="xirtus/ursula",
        help="GitHub owner/repo for --gh-release-tag uploads (default: xirtus/ursula)",
    )
    ap.add_argument("--init-pt", type=Path, default=None, help="Warm-start from best_ema.pt (e.g. VOXVOC02-P3)")
    ap.add_argument("--init-bin", type=Path, default=None, help="Optional warm-start from VOXVOC02 .bin")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--disc-frames", type=int, default=64)
    ap.add_argument("--n-harmonics", type=int, default=256)
    ap.add_argument("--lr-g", type=float, default=8e-5)
    ap.add_argument("--lr-d", type=float, default=8e-5)
    ap.add_argument("--wavlm-weight", type=float, default=1.5)
    ap.add_argument(
        "--wavlm-vocal-only",
        action="store_true",
        help="Apply WavLM perceptual loss only to vocal samples (gtsinger/vctk) in each batch",
    )
    ap.add_argument("--eih-weight", type=float, default=0.35)
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--varispeed-prob", type=float, default=0.5)
    ap.add_argument("--varispeed-max-st", type=int, default=3)
    ap.add_argument("--mel-blur-prob", type=float, default=0.35)
    ap.add_argument("--max-per-source", type=int, default=1600)
    ap.add_argument("--val-per-source", type=int, default=6)
    ap.add_argument("--patience-evals", type=int, default=3)
    ap.add_argument("--min-delta", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--require-mirror",
        action="store_true",
        help="Fail fast before training unless at least one durable mirror (--mirror-dir writable or --gh-release-tag with token/gh) is configured",
    )
    args = ap.parse_args()

    if args.require_mirror:
        has_drive_mirror = False
        if args.mirror_dir is not None:
            try:
                args.mirror_dir.mkdir(parents=True, exist_ok=True)
                probe = args.mirror_dir / ".ursula_mirror_probe"
                probe.write_text("ok\n", encoding="utf-8")
                probe.unlink()
                has_drive_mirror = True
            except Exception as exc:
                print(f"[MIRROR WARN] --mirror-dir {args.mirror_dir} not writable: {exc}", flush=True)
        has_gh_mirror = bool(
            args.gh_release_tag
            and (
                (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
                or shutil.which("gh") is not None
            )
        )
        if not (has_drive_mirror or has_gh_mirror):
            raise RuntimeError(
                "--require-mirror set but no durable mirror is active! "
                "Pass a writable --mirror-dir (e.g. Google Drive) or --gh-release-tag with GH_TOKEN."
            )
        print(
            f"[MIRROR] Pre-flight verified: drive_mirror={has_drive_mirror} ({args.mirror_dir}) | gh_mirror={has_gh_mirror} ({args.gh_release_tag})",
            flush=True,
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    source_specs = args.source if args.source else DEFAULT_OMNI_SOURCES
    pools: List[Tuple[str, List[Dict], float]] = []
    val_items: List[Dict] = []
    for spec in source_specs:
        name, root, weight, max_files, allow_up = parse_omni_source(spec, default_max_files=args.max_per_source)
        tr, va = p2.load_source_items(name, root, args.cache_dir, allow_up, max_files, args.val_per_source, args.seed)
        if tr:
            pools.append((name, tr, weight))
            val_items.extend(va)
    if not pools:
        raise RuntimeError("No training data loaded! Check --source paths.")
    print(
        f"[OMNI-ECHO] sources={[(n, len(it), w) for n, it, w in pools]} val_total={len(val_items)} bf16={use_bf16}",
        flush=True,
    )

    mel_fn = base.MelSpectrogram48k().to(device)
    spec_loss = base.PhaseAwareMRSTFTLoss().to(device)
    eih_loss_fn = InterHarmonicVoidLoss(sample_rate=base.SAMPLE_RATE, n_fft=1024, hop_length=256).to(device)

    wavlm_loss_fn: Optional[FrozenWavLMPerceptualLoss] = None
    if args.wavlm_weight > 0.0:
        wavlm_loss_fn = FrozenWavLMPerceptualLoss().to(device)
        print(
            f"[OMNI-ECHO] Loaded frozen microsoft/wavlm-base (w={args.wavlm_weight}, vocal_only={args.wavlm_vocal_only})",
            flush=True,
        )
    print(f"[OMNI-ECHO] Enabled Differentiable E_ih InterHarmonicVoidLoss (w={args.eih_weight})", flush=True)

    flags = base.FLAG_CARRIER_COVERAGE_MASK | base.FLAG_NOISE_RESIDUAL_WEIGHT
    gen = base.VocosHNMV2(num_harmonics=args.n_harmonics, flags=flags).to(device)
    if args.init_pt is not None:
        if not args.init_pt.is_file():
            raise FileNotFoundError(f"--init-pt not found: {args.init_pt}")
        ckpt = torch.load(args.init_pt, map_location="cpu", weights_only=False)
        gen.load_state_dict(ckpt["gen"], strict=True)
        print(f"[OMNI-ECHO] Warm-started from PT {args.init_pt} (prev step={ckpt.get('step')})", flush=True)
    elif args.init_bin is not None:
        if not args.init_bin.is_file():
            raise FileNotFoundError(f"--init-bin not found: {args.init_bin}")
        gen = base.load_voxvoc_bin(args.init_bin, override_n_harmonics=args.n_harmonics, override_flags=flags).to(device)
        print(f"[OMNI-ECHO] Warm-started from BIN {args.init_bin}", flush=True)
    else:
        all_tr = [it for _, its, _ in pools for it in its]
        m_mean, m_std = base.compute_mel_stats(all_tr, mel_fn, device, max_samples=256)
        gen.mel_mean.copy_(m_mean.to(device))
        gen.mel_std.copy_(m_std.to(device))
        print("[OMNI-ECHO] Initialized mel stats from scratch", flush=True)

    ema_gen = copy.deepcopy(gen).eval()
    for p in ema_gen.parameters():
        p.requires_grad_(False)
    disc = base.CombinedDiscriminatorV2().to(device)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, args.steps), eta_min=5e-6)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_d, T_max=max(1, args.steps - args.warmup_steps), eta_min=5e-6
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle_zip = args.out_dir / "voxvoc02_omni_best_bundle.zip"
    m0 = evaluate_omni(ema_gen, val_items, mel_fn, spec_loss, eih_loss_fn, device, args.out_dir / "ab_step_00000")
    m0["step"] = 0
    history = [m0]
    best_score = m0["composite_score"]
    stale = 0
    last_gh_thread: Optional[threading.Thread] = None
    print(f"[Eval step 0] {json.dumps(m0)}", flush=True)
    (args.out_dir / "metrics_history.json").write_text(json.dumps(history, indent=2) + "\n")
    t0 = time.time()

    vocal_domains = {"gtsinger", "vctk", "vocalset"}

    for step in range(1, args.steps + 1):
        gen.train()
        wav_cpu, f0_cpu, batch_sources = sample_weighted_batch_with_sources(
            pools, args.batch_size, args.varispeed_prob, args.varispeed_max_st
        )
        wav = wav_cpu.to(device, non_blocking=True)
        f0 = f0_cpu.to(device, non_blocking=True)
        with torch.no_grad():
            mel = mel_fn(wav, safe_grad=False)
            mel_in = base.apply_mel_blur_aug(mel, prob=args.mel_blur_prob)
            alpha_ref = base.estimate_harmonicity_target(wav, f0, mel_fn.hann_window)

        gan_active = step > args.warmup_steps
        d_val, adv_val, fm_val = 0.0, 0.0, 0.0

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred, aux = gen(mel_in, f0, return_aux=True)
            mel_pred = mel_fn(pred, safe_grad=True)
            l_mel = F.l1_loss(mel_pred, mel)
            l_mag, l_cplx, l_phase = spec_loss(pred, wav)
            l_eih = eih_loss_fn(pred, wav, f0) if args.eih_weight > 0.0 else pred.new_tensor(0.0)

            if wavlm_loss_fn is not None:
                if args.wavlm_vocal_only:
                    v_idx = [i for i, s in enumerate(batch_sources) if s.lower() in vocal_domains]
                    if v_idx:
                        idx_t = torch.tensor(v_idx, device=device, dtype=torch.long)
                        l_wavlm = wavlm_loss_fn(pred.index_select(0, idx_t), wav.index_select(0, idx_t))
                    else:
                        l_wavlm = pred.new_tensor(0.0)
                else:
                    l_wavlm = wavlm_loss_fn(pred, wav)
            else:
                l_wavlm = pred.new_tensor(0.0)

            vm = aux["uv"].expand_as(aux["mix_logit"])
            l_alpha = (
                (F.binary_cross_entropy_with_logits(aux["mix_logit"], alpha_ref, reduction="none") * vm).sum()
                / vm.sum().clamp(min=1.0)
            )

        if gan_active:
            d_len = min(base.VOCOS_CROP_FRAMES, args.disc_frames) * base.HOP_LENGTH
            s0 = random.randint(0, base.VOCOS_CROP_SAMPLES - d_len)
            y_r = wav[:, s0 : s0 + d_len].unsqueeze(1)
            y_f = pred[:, s0 : s0 + d_len].unsqueeze(1)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                r_outs, _ = disc(y_r)
                f_outs, _ = disc(y_f.detach())
                l_d = base.hinge_d_loss(r_outs, f_outs)
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 10.0)
            opt_d.step()
            sched_d.step()
            d_val = float(l_d.item())

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                r_outs, r_fmaps = disc(y_r)
                f_outs, f_fmaps = disc(y_f)
                l_adv = base.hinge_g_loss(f_outs)
                l_fm = base.fm_loss(r_fmaps, f_fmaps)
            adv_val = float(l_adv.item())
            fm_val = float(l_fm.item())
        else:
            l_adv = pred.new_tensor(0.0)
            l_fm = pred.new_tensor(0.0)

        l_g = (
            45.0 * l_mel
            + 15.0 * l_mag
            + 10.0 * l_cplx
            + 12.0 * l_phase
            + 2.0 * l_alpha
            + args.eih_weight * l_eih
            + args.wavlm_weight * l_wavlm
            + (1.5 * l_adv + 3.0 * l_fm if gan_active else 0.0)
        )
        opt_g.zero_grad(set_to_none=True)
        l_g.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
        opt_g.step()
        sched_g.step()

        with torch.no_grad():
            for ep, p in zip(ema_gen.parameters(), gen.parameters()):
                ep.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)

        if step % args.log_every == 0 or step == 1:
            print(
                f"step {step:5d}/{args.steps} | mel={l_mel.item():.3f} mag={l_mag.item():.3f} "
                f"ph={l_phase.item():.3f} e_ih={l_eih.item():.3f} wavlm={l_wavlm.item():.3f} "
                f"adv={adv_val:.3f} fm={fm_val:.3f} d={d_val:.3f} | {time.time()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ab_dir = args.out_dir / f"ab_step_{step:05d}"
            m = evaluate_omni(ema_gen, val_items, mel_fn, spec_loss, eih_loss_fn, device, ab_dir)
            m["step"] = step
            history.append(m)
            (args.out_dir / "metrics_history.json").write_text(json.dumps(history, indent=2) + "\n")
            print(f"[Eval step {step}] {json.dumps(m)}", flush=True)

            if m["composite_score"] < best_score - args.min_delta:
                best_score = m["composite_score"]
                stale = 0
                base.export_voxvoc_bin(ema_gen, args.out_dir / "ursula_vocos_v2_48k.bin", magic=base.VOXVOC02_MAGIC)
                torch.save({"step": step, "gen": ema_gen.state_dict(), "metrics": m}, args.out_dir / "best_ema.pt")
                p2.write_bundle(args.out_dir, ab_dir, bundle_zip)
                print(f"[BEST] Saved OMNI-ECHO bundle @ step {step} score={best_score:.4f}", flush=True)
                mirror_res = mirror_best_artifacts(
                    bundle_zip=bundle_zip,
                    metrics_path=args.out_dir / "metrics_history.json",
                    mirror_dir=args.mirror_dir,
                    gh_release_tag=args.gh_release_tag,
                    gh_repo=args.gh_repo,
                )
                if isinstance(mirror_res.get("gh_thread"), threading.Thread):
                    last_gh_thread = mirror_res["gh_thread"]
            else:
                stale += 1
                print(
                    f"[PLATEAU] {stale}/{args.patience_evals} stale evals "
                    f"(best={best_score:.4f}, curr={m['composite_score']:.4f})",
                    flush=True,
                )
                if args.patience_evals > 0 and stale >= args.patience_evals:
                    print(f"[STOP] Plateau reached at step {step}!", flush=True)
                    break

    if last_gh_thread is not None and last_gh_thread.is_alive():
        print("[MIRROR] Waiting for final GitHub release upload to finish...", flush=True)
        last_gh_thread.join(timeout=95.0)
    print(f"[Done] OMNI-ECHO Best composite_score={best_score:.4f} -> {bundle_zip}", flush=True)


if __name__ == "__main__":
    main()
