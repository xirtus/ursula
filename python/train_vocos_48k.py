#!/usr/bin/env python3
"""Gate 1 of Moan-Vox Neural V2: Studio-transparent 48 kHz Harmonic-Plus-Noise Vocos (VOXVOC01).

Locked architecture & binary contract (byte-for-byte parity with Rust `vocos.rs`):
  - Audio/Mel contract: 48 kHz, n_fft=1024, win=1024 (periodic Hann), hop=240, 80 HTK Slaney mels
    (fmin=40, fmax=18000, reflect pad 392, center=False) from `mel.py`.
  - CarrierGen: exact differentiable/deterministic 16-harmonic + white-noise complex unit phasors
    U_harm, U_noise [B, 513, T].
  - Backbone: dim=384, hidden_dim=1152, n_blocks=10, dw_kernel=7, embed_kernel=7,
    82-ch input = [mel_norm(80), log2_f0(1), uv_frame(1)], ConvNeXt blocks with tanh-approx GELU
    and LayerScale gamma (init 1e-2).
  - HNM-iSTFT Head: Linear(384, 2052) -> [log_mag, mix_logit, p_re, p_im], harmonic phase rotation,
    alpha-blended harmonic/noise phasor, zero DC/Nyquist imag, irfft(1024) * hann -> exact OLA fold.
  - Discriminators: BOTH Multi-Period Discriminator (MPD, periods [2,3,5,7,11]) AND
    Multi-Resolution STFT Discriminator (MRD, FFTs [512,1024,2048], hops [120,240,480]).
  - Losses: 45*Mel-L1 + 15*5-scale MR-STFT([256,512,1024,2048,4096]) + (after warmup)
    2.0*FM(MPD+MRD) + 1.0*HingeAdv(MPD+MRD).
  - Corpus: 65% real human studio singing (GTSinger + NUS-48E sing/) + 35% clean Ref Synth,
    strict zero-leakage 6-clip held-out validation split.
  - Export: models/vox_vocos_48k.bin (VOXVOC01, exact 19,904,720 bytes FP16 weights + FP32 stats/biases).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import glob
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from local_names import on_disk
from mel import (
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    STFT_PAD,
    WIN_LENGTH,
    MelSpectrogram48k,
    save_mel_config,
)
import finetune_nsf_human
from finetune_nsf_human import (
    ALL_HELDOUT_CLIPS,
    HUMAN_HELDOUT_CLIPS,
    HUMAN_HELDOUT_KEYS,
    OPEN_CORPUS_MANIFEST,
    load_audio_48k_mono,
)
from train_nsf_hifigan import (
    FORBIDDEN_SUBSTRINGS,
    RMS_MIN,
    TRAIN_GLOBS as REFSYNTH_TRAIN_GLOBS,
    MultiResolutionSTFTLoss,
    extract_f0_yin,
    is_valid_crop,
    update_ema,
)

REFSYNTH_HELDOUT_CLIPS = getattr(finetune_nsf_human, on_disk("REFSYNTH_HELDOUT_CLIPS"))
REFSYNTH_HELDOUT_KEYS = getattr(finetune_nsf_human, on_disk("REFSYNTH_HELDOUT_KEYS"))

# ---------------------------------------------------------------------------
# Locked VOXVOC01 Constants
# ---------------------------------------------------------------------------
VOCOS_CROP_FRAMES = 128
VOCOS_CROP_SAMPLES = VOCOS_CROP_FRAMES * HOP_LENGTH  # 30,720 samples = 0.64s
VOCOS_DIM = 384
VOCOS_HIDDEN_DIM = 1152
VOCOS_N_BLOCKS = 10
VOCOS_DW_KERNEL = 7
VOCOS_EMBED_KERNEL = 7
VOCOS_NUM_HARMONICS = 16
VOCOS_N_BINS = N_FFT // 2 + 1  # 513
VOCOS_IN_CH = N_MELS + 2       # 82
VOCOS_OUT_CH = 4 * VOCOS_N_BINS  # 2052
EXPECTED_VOXVOC01_BYTES = 19_904_720


# ---------------------------------------------------------------------------
# 128-Frame Valid Crop Helper & Dual-Domain Dataset (65% Human / 35% Ref Synth)
# ---------------------------------------------------------------------------
def find_valid_frame_starts_128(wav: np.ndarray, stride_frames: int = 4) -> np.ndarray:
    """Return frame indices where a 128-frame (0.64s) crop passes RMS & zero-run filters."""
    n_frames = len(wav) // HOP_LENGTH
    max_start_frame = n_frames - VOCOS_CROP_FRAMES
    if max_start_frame < 0:
        return np.zeros(0, dtype=np.int32)
    valid = []
    for sf_idx in range(0, max_start_frame + 1, stride_frames):
        s0 = sf_idx * HOP_LENGTH
        seg = wav[s0 : s0 + VOCOS_CROP_SAMPLES]
        if is_valid_crop(seg):
            valid.append(sf_idx)
    return np.asarray(valid, dtype=np.int32)


def load_item_cached_128(
    wav_path: str,
    f0_cache_dir: Path,
    meta: Optional[Dict] = None,
) -> Dict:
    """Load 48 kHz mono int16 audio + cached YIN F0 + valid 128-frame crop starts."""
    wav, orig_sr = load_audio_48k_mono(wav_path)
    n_frames = len(wav) // HOP_LENGTH

    st = os.stat(wav_path)
    tag = "yin_v1" if orig_sr == SAMPLE_RATE else f"yin_v1_rs{orig_sr}to{SAMPLE_RATE}"
    key = hashlib.md5(f"{wav_path}|{st.st_size}|{int(st.st_mtime)}|{tag}".encode()).hexdigest()
    f0_path = f0_cache_dir / f"{key}.npy"
    vs128_path = f0_cache_dir / f"{key}_vs128.npy"

    f0 = None
    if f0_path.exists():
        arr = np.load(f0_path)
        if len(arr) == n_frames:
            f0 = arr.astype(np.float32)
    if f0 is None:
        f0 = extract_f0_yin(wav)
        np.save(f0_path, f0)

    valid_starts = None
    if vs128_path.exists():
        vs_arr = np.load(vs128_path)
        if len(vs_arr) == 0 or int(vs_arr.max()) <= max(0, n_frames - VOCOS_CROP_FRAMES):
            valid_starts = vs_arr.astype(np.int32)
    if valid_starts is None:
        valid_starts = find_valid_frame_starts_128(wav, stride_frames=4)
        np.save(vs128_path, valid_starts)

    wav_i16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16)
    item = {
        "path": wav_path,
        "wav_i16": wav_i16,
        "f0": f0,
        "n_frames": n_frames,
        "valid_starts": valid_starts,
        "orig_sr": orig_sr,
    }
    if meta:
        item.update(meta)
    return item


class VocosDualCorpusDataset:
    """In-memory 65% real-human / 35% Ref Synth dataset (128-frame crops) with zero-leakage held-out."""

    def __init__(
        self,
        f0_cache_dir: Path,
        human_ratio: float = 0.65,
        gtsinger_share_of_human: float = 0.35,
        num_workers: int = 8,
    ) -> None:
        self.f0_cache_dir = f0_cache_dir
        self.f0_cache_dir.mkdir(parents=True, exist_ok=True)
        self.human_ratio = human_ratio
        self.gtsinger_share_of_human = gtsinger_share_of_human
        self.num_workers = num_workers

        self.human_items: List[Dict] = []
        self.human_weights: np.ndarray = np.zeros(0, dtype=np.float64)
        self.refsynth_items: List[Dict] = []
        self.refsynth_weights: np.ndarray = np.zeros(0, dtype=np.float64)
        self.heldout: Dict[str, Dict] = {}
        self.stats: Dict = {}

        self._load_all()

    def _load_all(self) -> None:
        t0 = time.time()
        with open(OPEN_CORPUS_MANIFEST, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        human_heldout_set = set(HUMAN_HELDOUT_CLIPS.values())
        refsynth_heldout_set = set(REFSYNTH_HELDOUT_CLIPS.values())
        all_heldout_set = human_heldout_set | refsynth_heldout_set

        for name, p in ALL_HELDOUT_CLIPS.items():
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Held-out clip missing ({name}): {p}")

        human_train_specs: List[Tuple[str, Dict]] = []
        human_manifest_paths = set()
        for u in manifest["utterances"]:
            src = u["source"]
            style = u["style_technique"]
            p = u["wav_path"]
            if src == "nus48e" and style != "sing":
                continue
            if "/read/" in p:
                continue
            if src not in ("gtsinger", "nus48e"):
                continue
            human_manifest_paths.add(p)
            if p in all_heldout_set:
                continue
            human_train_specs.append(
                (
                    p,
                    {
                        "domain": "real_human",
                        "source": src,
                        "singer_id": u["singer_id"],
                        "style_technique": style,
                    },
                )
            )

        for name, p in HUMAN_HELDOUT_CLIPS.items():
            if p not in human_manifest_paths:
                raise RuntimeError(f"Human held-out clip {name} not in singing manifest: {p}")

        refsynth_all: List[str] = []
        for pat in REFSYNTH_TRAIN_GLOBS:
            refsynth_all.extend(sorted(glob.glob(pat)))
        for p in refsynth_all:
            for bad in FORBIDDEN_SUBSTRINGS:
                if bad in p:
                    raise RuntimeError(f"Forbidden file entered Ref Synth corpus: {p}")
        refsynth_train_files = [p for p in refsynth_all if p not in all_heldout_set]

        train_path_set = {p for p, _ in human_train_specs} | set(refsynth_train_files)
        overlap = train_path_set & all_heldout_set
        assert len(overlap) == 0, f"Leakage detected! Overlap: {overlap}"

        print(
            f"[Corpus] Loading {len(human_train_specs)} real-human + "
            f"{len(refsynth_train_files)} Ref Synth + {len(ALL_HELDOUT_CLIPS)} held-out WAVs "
            f"(T={VOCOS_CROP_FRAMES}, workers={self.num_workers})...",
            flush=True,
        )

        def _load_human(spec: Tuple[str, Dict]) -> Dict:
            p, meta = spec
            return load_item_cached_128(p, self.f0_cache_dir, meta=meta)

        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            loaded_human = list(pool.map(_load_human, human_train_specs))

        human_total_sec = 0.0
        human_total_crops = 0
        gtsinger_sec = 0.0
        nus_sec = 0.0
        for item in loaded_human:
            dur_s = item["n_frames"] * HOP_LENGTH / SAMPLE_RATE
            human_total_sec += dur_s
            if item["source"] == "gtsinger":
                gtsinger_sec += dur_s
            else:
                nus_sec += dur_s
            if len(item["valid_starts"]) > 0:
                self.human_items.append(item)
                human_total_crops += len(item["valid_starts"])

        by_singer: Dict[str, List[int]] = {}
        for idx, it in enumerate(self.human_items):
            by_singer.setdefault(it["singer_id"], []).append(idx)

        gt_singers = sorted(s for s in by_singer if s.startswith("gtsinger_"))
        nus_singers = sorted(s for s in by_singer if s.startswith("nus48e_"))

        h_weights = np.zeros(len(self.human_items), dtype=np.float64)
        if gt_singers:
            per_gt_singer = self.gtsinger_share_of_human / float(len(gt_singers))
            for s in gt_singers:
                idxs = by_singer[s]
                c = np.array([len(self.human_items[i]["valid_starts"]) for i in idxs], dtype=np.float64)
                c = c / c.sum()
                for i, w in zip(idxs, c):
                    h_weights[i] = per_gt_singer * w

        if nus_singers:
            nus_share = 1.0 - (self.gtsinger_share_of_human if gt_singers else 0.0)
            singer_totals = np.array(
                [sum(len(self.human_items[i]["valid_starts"]) for i in by_singer[s]) for s in nus_singers],
                dtype=np.float64,
            )
            singer_w = np.sqrt(singer_totals)
            singer_w /= singer_w.sum()
            for s, sw in zip(nus_singers, singer_w):
                idxs = by_singer[s]
                c = np.array([len(self.human_items[i]["valid_starts"]) for i in idxs], dtype=np.float64)
                c = c / c.sum()
                for i, w in zip(idxs, c):
                    h_weights[i] = nus_share * sw * w

        h_weights /= h_weights.sum()
        self.human_weights = h_weights

        def _load_sv(p: str) -> Dict:
            return load_item_cached_128(p, self.f0_cache_dir, meta={"domain": "refsynth", "source": "refsynth"})

        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            loaded_sv = list(pool.map(_load_sv, refsynth_train_files))

        sv_total_sec = 0.0
        sv_total_crops = 0
        for item in loaded_sv:
            sv_total_sec += item["n_frames"] * HOP_LENGTH / SAMPLE_RATE
            if len(item["valid_starts"]) > 0:
                self.refsynth_items.append(item)
                sv_total_crops += len(item["valid_starts"])

        sv_counts = np.array([len(it["valid_starts"]) for it in self.refsynth_items], dtype=np.float64)
        self.refsynth_weights = np.sqrt(sv_counts)
        self.refsynth_weights /= self.refsynth_weights.sum()

        for name, p in ALL_HELDOUT_CLIPS.items():
            dom = "real_human" if name in HUMAN_HELDOUT_CLIPS else "refsynth"
            self.heldout[name] = load_item_cached_128(p, self.f0_cache_dir, meta={"domain": dom})

        self.stats = {
            "crop_frames": VOCOS_CROP_FRAMES,
            "crop_samples": VOCOS_CROP_SAMPLES,
            "human_train_files": len(self.human_items),
            "human_train_minutes": round(human_total_sec / 60.0, 2),
            "human_gtsinger_minutes": round(gtsinger_sec / 60.0, 2),
            "human_nus48e_sing_minutes": round(nus_sec / 60.0, 2),
            "human_valid_windows": human_total_crops,
            "human_singers": len(by_singer),
            "refsynth_train_files": len(self.refsynth_items),
            "refsynth_train_minutes": round(sv_total_sec / 60.0, 2),
            "refsynth_valid_windows": sv_total_crops,
            "human_sampling_ratio": self.human_ratio,
            "gtsinger_share_of_human": self.gtsinger_share_of_human,
            "heldout_human": list(HUMAN_HELDOUT_KEYS),
            "heldout_refsynth": list(REFSYNTH_HELDOUT_KEYS),
            "zero_leakage_verified": True,
            "load_time_sec": round(time.time() - t0, 2),
        }
        print(
            f"[Corpus] Ready in {time.time() - t0:.1f}s | "
            f"Human={len(self.human_items)} files ({human_total_sec/60.0:.1f}m, {human_total_crops} wins) | "
            f"Ref Synth={len(self.refsynth_items)} files ({sv_total_sec/60.0:.1f}m, {sv_total_crops} wins) | "
            f"Held-out={list(self.heldout.keys())}",
            flush=True,
        )

    @staticmethod
    def _sample_crop_from_item(it: Dict) -> Tuple[np.ndarray, np.ndarray]:
        vs = it["valid_starts"]
        wav_i16 = it["wav_i16"]
        f0_arr = it["f0"]
        max_sf = it["n_frames"] - VOCOS_CROP_FRAMES

        sf_idx = int(vs[np.random.randint(0, len(vs))])
        seg = None
        for _ in range(4):
            jitter = np.random.randint(-2, 3)
            cand = max(0, min(max_sf, sf_idx + jitter))
            s0 = cand * HOP_LENGTH
            c_seg = wav_i16[s0 : s0 + VOCOS_CROP_SAMPLES].astype(np.float32) * (1.0 / 32768.0)
            if is_valid_crop(c_seg):
                seg = c_seg
                sf_idx = cand
                break
        if seg is None:
            s0 = sf_idx * HOP_LENGTH
            seg = wav_i16[s0 : s0 + VOCOS_CROP_SAMPLES].astype(np.float32) * (1.0 / 32768.0)
        return seg, f0_arr[sf_idx : sf_idx + VOCOS_CROP_FRAMES]

    def sample_batch(self, batch_size: int, step: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Return (wav[B, 30720], f0[B, 128], n_human) with exact 65%/35% balance."""
        n_human = int(math.floor(step * batch_size * self.human_ratio + 1e-9)) - int(
            math.floor((step - 1) * batch_size * self.human_ratio + 1e-9)
        )
        n_human = max(0, min(batch_size, n_human))
        n_refsynth = batch_size - n_human

        wavs = np.empty((batch_size, VOCOS_CROP_SAMPLES), dtype=np.float32)
        f0s = np.empty((batch_size, VOCOS_CROP_FRAMES), dtype=np.float32)

        idx = 0
        if n_human > 0:
            chosen_h = np.random.choice(len(self.human_items), size=n_human, p=self.human_weights)
            for ci in chosen_h:
                seg, f0 = self._sample_crop_from_item(self.human_items[int(ci)])
                wavs[idx] = seg
                f0s[idx] = f0
                idx += 1

        if n_refsynth > 0:
            chosen_s = np.random.choice(len(self.refsynth_items), size=n_refsynth, p=self.refsynth_weights)
            for ci in chosen_s:
                seg, f0 = self._sample_crop_from_item(self.refsynth_items[int(ci)])
                wavs[idx] = seg
                f0s[idx] = f0
                idx += 1

        return torch.from_numpy(wavs), torch.from_numpy(f0s), n_human


@torch.no_grad()
def compute_corpus_mel_stats(
    dataset: VocosDualCorpusDataset,
    mel_fn: MelSpectrogram48k,
    device: torch.device,
    num_batches: int = 128,
    batch_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-bin [80] corpus mel_mean and mel_std over 2,048 balanced training crops."""
    sum_x = torch.zeros(N_MELS, dtype=torch.float64)
    sum_x2 = torch.zeros(N_MELS, dtype=torch.float64)
    total_frames = 0
    for step in range(1, num_batches + 1):
        wav_cpu, _, _ = dataset.sample_batch(batch_size, step)
        mel = mel_fn(wav_cpu.to(device), safe_grad=False).cpu().to(torch.float64)  # [B, 80, T]
        sum_x += mel.sum(dim=(0, 2))
        sum_x2 += (mel * mel).sum(dim=(0, 2))
        total_frames += mel.shape[0] * mel.shape[2]
    mean = sum_x / float(total_frames)
    var = torch.clamp(sum_x2 / float(total_frames) - mean * mean, min=1e-6)
    std = torch.sqrt(var)
    return mean.to(torch.float32), std.to(torch.float32)


# ---------------------------------------------------------------------------
# Exact Locked VOXVOC01 Generator: CarrierGen + ConvNeXt Backbone + HNM-iSTFT
# ---------------------------------------------------------------------------
class CarrierGen(nn.Module):
    """Exact deterministic / differentiable complex Harmonic-Plus-Noise carrier (VOXVOC01)."""

    def __init__(self, num_harmonics: int = VOCOS_NUM_HARMONICS) -> None:
        super().__init__()
        self.num_harmonics = num_harmonics
        self.register_buffer(
            "hann_window",
            torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float32),
            persistent=False,
        )

    @torch.no_grad()
    def forward(
        self,
        f0_hz: torch.Tensor,
        deterministic_eval: bool = False,
        explicit_noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            f0_hz: [B, T] fundamental frequency in Hz (0.0 on unvoiced frames)
            deterministic_eval: seed white noise reproducibly on CPU when True
            explicit_noise: optional [B, T * 240] float32 white noise for exact Rust parity tests
        Returns:
            U_harm, U_noise: complex64 unit phasors [B, 513, T]
        """
        if f0_hz.ndim == 3:
            f0_hz = f0_hz.squeeze(1)
        B, T = f0_hz.shape
        L = T * HOP_LENGTH
        device = f0_hz.device

        f0_up = F.interpolate(
            f0_hz.unsqueeze(1), scale_factor=HOP_LENGTH, mode="linear", align_corners=False
        ).squeeze(1)  # [B, L]
        uv_up = (f0_up > 40.0).float()

        # Exact float64 cumulative phase (MPS lacks float64 so do cumsum in f64 on CPU -> bit-exact with Rust)
        if device.type == "mps":
            f0_up_f64 = f0_up.detach().cpu().to(torch.float64)
            cycles = torch.cumsum(f0_up_f64 / float(SAMPLE_RATE), dim=-1)
            phi = (2.0 * math.pi * torch.remainder(cycles, 1.0)).to(torch.float32).to(device)
        else:
            cycles = torch.cumsum(f0_up.to(torch.float64) / float(SAMPLE_RATE), dim=-1)
            phi = (2.0 * math.pi * torch.remainder(cycles, 1.0)).to(torch.float32)

        s_harm = torch.zeros_like(phi)
        for h in range(1, self.num_harmonics + 1):
            amp = 1.0 / math.sqrt(float(h))
            nyq_mask = (float(h) * f0_up < 22000.0).float()
            s_harm.add_(torch.sin(float(h) * phi) * nyq_mask, alpha=amp)
        s_harm.mul_(uv_up)

        if explicit_noise is not None:
            s_noise = explicit_noise.to(device=device, dtype=torch.float32)
            assert s_noise.shape == (B, L), f"explicit_noise shape {s_noise.shape} != {(B, L)}"
        elif deterministic_eval:
            g = torch.Generator(device="cpu").manual_seed(12345)
            s_noise = torch.randn((B, L), generator=g, dtype=torch.float32).to(device)
        else:
            s_noise = torch.randn_like(s_harm)

        cat = torch.cat([s_harm, s_noise], dim=0)  # [2B, L]
        cat_pad = F.pad(cat.unsqueeze(1), (STFT_PAD, STFT_PAD), mode="reflect").squeeze(1)  # [2B, L+784]
        S = torch.stft(
            cat_pad,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window=self.hann_window,
            center=False,
            return_complex=True,
        )  # [2B, 513, T]
        U = S / (S.abs() + 1e-6)
        return U[:B], U[B:]


class ConvNeXtBlock(nn.Module):
    """1D ConvNeXt block with LayerScale gamma (VOXVOC01 exact spec)."""

    def __init__(
        self,
        dim: int = VOCOS_DIM,
        hidden_dim: int = VOCOS_HIDDEN_DIM,
        kernel_size: int = VOCOS_DW_KERNEL,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.pwconv2 = nn.Linear(hidden_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        res = x
        h = self.dwconv(x).transpose(1, 2)  # [B, T, C]
        h = self.norm(h)
        h = self.pwconv2(F.gelu(self.pwconv1(h), approximate="tanh"))
        return res + (self.gamma * h).transpose(1, 2)


class VocosHNM(nn.Module):
    """48 kHz Harmonic-Plus-Noise Vocos Vocoder matching VOXVOC01 binary layout."""

    def __init__(
        self,
        n_mels: int = N_MELS,
        dim: int = VOCOS_DIM,
        hidden_dim: int = VOCOS_HIDDEN_DIM,
        n_blocks: int = VOCOS_N_BLOCKS,
        dw_kernel: int = VOCOS_DW_KERNEL,
        embed_kernel: int = VOCOS_EMBED_KERNEL,
        num_harmonics: int = VOCOS_NUM_HARMONICS,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dw_kernel = dw_kernel
        self.embed_kernel = embed_kernel
        self.num_harmonics = num_harmonics

        self.register_buffer("mel_mean", torch.zeros(n_mels, dtype=torch.float32))
        self.register_buffer("mel_std", torch.ones(n_mels, dtype=torch.float32))

        self.carrier = CarrierGen(num_harmonics=num_harmonics)
        self.embed_conv = nn.Conv1d(n_mels + 2, dim, kernel_size=embed_kernel, padding=embed_kernel // 2)
        self.embed_norm = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList(
            [ConvNeXtBlock(dim=dim, hidden_dim=hidden_dim, kernel_size=dw_kernel) for _ in range(n_blocks)]
        )
        self.final_norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, VOCOS_OUT_CH)

        self.register_buffer(
            "hann_window",
            torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float32),
            persistent=False,
        )
        im_mask = torch.ones(1, VOCOS_N_BINS, 1, dtype=torch.float32)
        im_mask[0, 0, 0] = 0.0
        im_mask[0, VOCOS_N_BINS - 1, 0] = 0.0
        self.register_buffer("im_mask", im_mask, persistent=False)
        self._ola_env_cache: Dict[Tuple[int, str], torch.Tensor] = {}

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.embed_conv.weight, std=0.02)
        nn.init.zeros_(self.embed_conv.bias)
        for blk in self.blocks:
            nn.init.trunc_normal_(blk.dwconv.weight, std=0.02)
            nn.init.zeros_(blk.dwconv.bias)
            nn.init.trunc_normal_(blk.pwconv1.weight, std=0.02)
            nn.init.zeros_(blk.pwconv1.bias)
            nn.init.trunc_normal_(blk.pwconv2.weight, std=0.02)
            nn.init.zeros_(blk.pwconv2.bias)
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        with torch.no_grad():
            self.head.bias.zero_()
            # Safe, clean starting point at step 0:
            # log_mag ~ -4.5 (mag ~ 0.011), mix_logit = 0.0 (alpha = 0.5), p_re = 1.0, p_im = 0.0 (zero phase rot)
            self.head.bias[0:VOCOS_N_BINS].fill_(-4.5)
            self.head.bias[VOCOS_N_BINS : 2 * VOCOS_N_BINS].zero_()
            self.head.bias[2 * VOCOS_N_BINS : 3 * VOCOS_N_BINS].fill_(1.0)
            self.head.bias[3 * VOCOS_N_BINS : 4 * VOCOS_N_BINS].zero_()

    def _get_ola_env(self, T: int, device: torch.device) -> torch.Tensor:
        key = (T, str(device))
        env = self._ola_env_cache.get(key)
        if env is None:
            L_pad = T * HOP_LENGTH + 2 * STFT_PAD
            win_sq = (self.hann_window * self.hann_window).view(1, WIN_LENGTH, 1).expand(1, WIN_LENGTH, T)
            env = (
                F.fold(win_sq, output_size=(1, L_pad), kernel_size=(1, WIN_LENGTH), stride=(1, HOP_LENGTH))
                .squeeze(1)
                .squeeze(1)
                .clamp(min=1e-8)
            )
            self._ola_env_cache[key] = env
        return env

    def forward(
        self,
        mel: torch.Tensor,
        f0_hz: torch.Tensor,
        deterministic_eval: bool = False,
        explicit_noise: Optional[torch.Tensor] = None,
        use_bf16_backbone: bool = False,
        clamp_output: Optional[bool] = None,
    ) -> torch.Tensor:
        """
        Args:
            mel: [B, 80, T]
            f0_hz: [B, T] or [B, 1, T]
        Returns:
            wav: [B, 1, T * 240]
        """
        if f0_hz.ndim == 3:
            f0_2d = f0_hz.squeeze(1)
            f0_3d = f0_hz
        else:
            f0_2d = f0_hz
            f0_3d = f0_hz.unsqueeze(1)

        B, _, T = mel.shape
        L = T * HOP_LENGTH
        L_pad = L + 2 * STFT_PAD

        # 1. Exact HNM complex unit phasor carrier (float32 / f64 phase)
        U_harm, U_noise = self.carrier(
            f0_2d, deterministic_eval=deterministic_eval, explicit_noise=explicit_noise
        )

        # 2. Exact parity-locked input normalization & F0 features
        mel_norm = (mel - self.mel_mean[None, :, None]) / torch.clamp(self.mel_std[None, :, None], min=1e-5)
        uv_frame = (f0_3d > 40.0).float()  # [B, 1, T]
        log2_f0 = uv_frame * torch.clamp(torch.log2(torch.clamp(f0_3d, min=40.0) / 220.0), -3.0, 3.0)
        x_in = torch.cat([mel_norm, log2_f0, uv_frame], dim=1)  # [B, 82, T]

        # 3. ConvNeXt backbone (+ optional MPS bfloat16 autocast during training only)
        if use_bf16_backbone and mel.device.type == "mps":
            with torch.autocast("mps", dtype=torch.bfloat16):
                x = self.embed_norm(self.embed_conv(x_in).transpose(1, 2)).transpose(1, 2)
                for blk in self.blocks:
                    x = blk(x)
                out = self.head(self.final_norm(x.transpose(1, 2))).transpose(1, 2)
            out = out.float()
        else:
            x = self.embed_norm(self.embed_conv(x_in).transpose(1, 2)).transpose(1, 2)
            for blk in self.blocks:
                x = blk(x)
            out = self.head(self.final_norm(x.transpose(1, 2))).transpose(1, 2)

        # 4. Exact HNM-iSTFT Head (float32)
        log_mag, mix_logit, p_re, p_im = torch.split(out, VOCOS_N_BINS, dim=1)
        mag = torch.exp(torch.clamp(log_mag, -11.5, 5.0))
        alpha = torch.sigmoid(mix_logit) * uv_frame

        p_norm = torch.sqrt(p_re * p_re + p_im * p_im + 1e-8)
        pr = p_re / p_norm
        pi = p_im / p_norm

        uh_rot_re = U_harm.real * pr - U_harm.imag * pi
        uh_rot_im = U_harm.real * pi + U_harm.imag * pr

        w_h = torch.sqrt(alpha + 1e-8)
        w_n = torch.sqrt(1.0 - alpha + 1e-8)

        Z_re = mag * (w_h * uh_rot_re + w_n * U_noise.real)
        Z_im = mag * (w_h * uh_rot_im + w_n * U_noise.imag) * self.im_mask

        frames = torch.fft.irfft(torch.complex(Z_re, Z_im), n=N_FFT, dim=1) * self.hann_window[None, :, None]
        ola = (
            F.fold(frames, output_size=(1, L_pad), kernel_size=(1, WIN_LENGTH), stride=(1, HOP_LENGTH))
            .squeeze(1)
            .squeeze(1)
        )
        wav = (ola / self._get_ola_env(T, mel.device))[:, STFT_PAD : STFT_PAD + L]

        do_clamp = (not self.training) if clamp_output is None else clamp_output
        if do_clamp:
            wav = torch.clamp(wav, -0.999, 0.999)
        return wav.unsqueeze(1)


# ---------------------------------------------------------------------------
# STFT -> iSTFT Exact Identity Self-Test (< 1e-6)
# ---------------------------------------------------------------------------
def verify_stft_istft_identity(device: torch.device) -> float:
    """Verify exact STFT -> iSTFT OLA identity error < 1e-6 before training starts."""
    T = 128
    L = T * HOP_LENGTH
    L_pad = L + 2 * STFT_PAD
    win = torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float32, device=device)
    g = torch.Generator(device="cpu").manual_seed(777)
    x = ((torch.rand((2, L), generator=g) * 2.0 - 1.0) * 0.8).to(device)
    x_pad = F.pad(x.unsqueeze(1), (STFT_PAD, STFT_PAD), mode="reflect").squeeze(1)
    S = torch.stft(
        x_pad, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, window=win, center=False, return_complex=True
    )
    assert S.shape == (2, VOCOS_N_BINS, T), f"Unexpected STFT shape: {S.shape}"
    frames = torch.fft.irfft(S, n=N_FFT, dim=1) * win[None, :, None]
    ola = F.fold(frames, output_size=(1, L_pad), kernel_size=(1, WIN_LENGTH), stride=(1, HOP_LENGTH)).squeeze(1).squeeze(1)
    win_sq = (win * win).view(1, WIN_LENGTH, 1).expand(1, WIN_LENGTH, T)
    env = F.fold(win_sq, output_size=(1, L_pad), kernel_size=(1, WIN_LENGTH), stride=(1, HOP_LENGTH)).squeeze(1).squeeze(1).clamp(min=1e-8)
    x_rec = (ola / env)[:, STFT_PAD : STFT_PAD + L]
    max_err = float((x_rec - x).abs().max().item())
    assert max_err < 1e-6, f"STFT->iSTFT identity error {max_err:.3e} >= 1e-6 on {device}!"
    return max_err


# ---------------------------------------------------------------------------
# Exact VOXVOC01 Binary Export & Round-Trip Loader
# ---------------------------------------------------------------------------
def export_vox_vocos_bin(model: VocosHNM, out_path: Path) -> Dict:
    """Export exact VOXVOC01 binary (64-byte header + f16 weights + f32 biases/LN/gamma/stats)."""
    m = copy.deepcopy(model).cpu().eval()
    header = struct.pack(
        "<8s14I",
        b"VOXVOC01",
        m.n_mels,
        m.dim,
        m.hidden_dim,
        m.n_blocks,
        m.dw_kernel,
        m.embed_kernel,
        N_FFT,
        HOP_LENGTH,
        SAMPLE_RATE,
        m.num_harmonics,
        VOCOS_IN_CH,
        VOCOS_OUT_CH,
        0,
        0,
    )
    assert len(header) == 64, f"Header size {len(header)} != 64"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_f16 = 0
    n_f32 = 0

    def _w_f16(f, t: torch.Tensor) -> None:
        nonlocal n_f16
        arr = t.detach().contiguous().numpy().astype("<f2")
        f.write(arr.tobytes())
        n_f16 += arr.size

    def _w_f32(f, t: torch.Tensor) -> None:
        nonlocal n_f32
        arr = t.detach().contiguous().numpy().astype("<f4")
        f.write(arr.tobytes())
        n_f32 += arr.size

    with open(out_path, "wb") as f:
        f.write(header)
        # 1. mel stats
        _w_f32(f, m.mel_mean)
        _w_f32(f, m.mel_std)
        # 2. embed_conv
        _w_f16(f, m.embed_conv.weight)
        _w_f32(f, m.embed_conv.bias)
        # 3. embed_norm
        _w_f32(f, m.embed_norm.weight)
        _w_f32(f, m.embed_norm.bias)
        # 4. 10 ConvNeXt blocks
        for blk in m.blocks:
            _w_f16(f, blk.dwconv.weight)
            _w_f32(f, blk.dwconv.bias)
            _w_f32(f, blk.norm.weight)
            _w_f32(f, blk.norm.bias)
            _w_f16(f, blk.pwconv1.weight)
            _w_f32(f, blk.pwconv1.bias)
            _w_f16(f, blk.pwconv2.weight)
            _w_f32(f, blk.pwconv2.bias)
            _w_f32(f, blk.gamma)
        # 5. final_norm
        _w_f32(f, m.final_norm.weight)
        _w_f32(f, m.final_norm.bias)
        # 6. head
        _w_f16(f, m.head.weight)
        _w_f32(f, m.head.bias)

    file_size = out_path.stat().st_size
    expected = 64 + n_f16 * 2 + n_f32 * 4
    assert file_size == expected == EXPECTED_VOXVOC01_BYTES, (
        f"VOXVOC01 size mismatch: got {file_size}, calc {expected}, expected {EXPECTED_VOXVOC01_BYTES}"
    )
    return {
        "path": str(out_path),
        "file_size_bytes": file_size,
        "file_size_mb": round(file_size / (1024.0 * 1024.0), 3),
        "header_bytes": 64,
        "f16_elements": n_f16,
        "f32_elements": n_f32,
        "total_params": n_f16 + n_f32 - 2 * N_MELS,
    }


def load_vox_vocos_bin(bin_path: Path) -> VocosHNM:
    """Round-trip load VOXVOC01 binary into a fresh VocosHNM for exact verification."""
    data = bin_path.read_bytes()
    fields = struct.unpack("<8s14I", data[:64])
    magic = fields[0]
    assert magic == b"VOXVOC01", f"Bad magic: {magic!r}"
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
        _r0,
        _r1,
    ) = fields[1:]
    assert (n_fft, hop, sr, in_ch, out_ch) == (N_FFT, HOP_LENGTH, SAMPLE_RATE, VOCOS_IN_CH, VOCOS_OUT_CH)

    model = VocosHNM(
        n_mels=n_mels,
        dim=dim,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dw_kernel=dw_k,
        embed_kernel=emb_k,
        num_harmonics=n_harm,
    )
    offset = 64

    def _r_f16(t: torch.Tensor) -> None:
        nonlocal offset
        n = t.numel()
        arr = np.frombuffer(data, dtype="<f2", count=n, offset=offset).astype(np.float32).reshape(t.shape)
        offset += n * 2
        t.copy_(torch.from_numpy(arr.copy()))

    def _r_f32(t: torch.Tensor) -> None:
        nonlocal offset
        n = t.numel()
        arr = np.frombuffer(data, dtype="<f4", count=n, offset=offset).astype(np.float32).reshape(t.shape)
        offset += n * 4
        t.copy_(torch.from_numpy(arr.copy()))

    with torch.no_grad():
        _r_f32(model.mel_mean)
        _r_f32(model.mel_std)
        _r_f16(model.embed_conv.weight)
        _r_f32(model.embed_conv.bias)
        _r_f32(model.embed_norm.weight)
        _r_f32(model.embed_norm.bias)
        for blk in model.blocks:
            _r_f16(blk.dwconv.weight)
            _r_f32(blk.dwconv.bias)
            _r_f32(blk.norm.weight)
            _r_f32(blk.norm.bias)
            _r_f16(blk.pwconv1.weight)
            _r_f32(blk.pwconv1.bias)
            _r_f16(blk.pwconv2.weight)
            _r_f32(blk.pwconv2.bias)
            _r_f32(blk.gamma)
        _r_f32(model.final_norm.weight)
        _r_f32(model.final_norm.bias)
        _r_f16(model.head.weight)
        _r_f32(model.head.bias)

    assert offset == len(data), f"Unread bytes: {len(data) - offset}"
    return model.eval()


# ---------------------------------------------------------------------------
# Discriminators: MPD ([2,3,5,7,11]) + MRD ([512,1024,2048]) with Hinge + FM
# ---------------------------------------------------------------------------
class DiscriminatorP(nn.Module):
    """Fast 1D-batched period discriminator with weight_norm (MPS-friendly)."""

    def __init__(
        self,
        period: int,
        channels: Tuple[int, ...] = (16, 32, 64, 64, 64),
        kernel_size: int = 5,
        stride: int = 3,
    ) -> None:
        super().__init__()
        self.period = period
        p_pad = (kernel_size - 1) // 2
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(1, channels[0], kernel_size, stride, padding=p_pad)),
                weight_norm(nn.Conv1d(channels[0], channels[1], kernel_size, stride, padding=p_pad)),
                weight_norm(nn.Conv1d(channels[1], channels[2], kernel_size, stride, padding=p_pad)),
                weight_norm(nn.Conv1d(channels[2], channels[3], kernel_size, stride, padding=p_pad)),
                weight_norm(nn.Conv1d(channels[3], channels[4], kernel_size, 1, padding=p_pad)),
            ]
        )
        self.conv_post = weight_norm(nn.Conv1d(channels[4], 1, 3, 1, padding=1))

    def forward(self, y: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # y: [B, L]
        x = y.unsqueeze(1)
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), mode="reflect")
            t = t + n_pad
        x = (
            x.view(b, c, t // self.period, self.period)
            .permute(0, 3, 1, 2)
            .reshape(b * self.period, c, t // self.period)
        )
        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.view(b, -1), fmap


class DiscriminatorR(nn.Module):
    """Multi-Resolution STFT Log-Magnitude 2D Discriminator (kills metallic reverb)."""

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        channels: Tuple[int, ...] = (16, 24, 32, 32),
        stride0: Tuple[int, int] = (2, 2),
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer(
            "window", torch.hann_window(n_fft, periodic=True, dtype=torch.float32), persistent=False
        )
        k0 = (5, 3) if stride0[0] == 4 else (3, 3)
        p0 = (2, 1) if stride0[0] == 4 else (1, 1)
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, channels[0], k0, stride=stride0, padding=p0)),
                weight_norm(nn.Conv2d(channels[0], channels[1], (3, 3), stride=(2, 2), padding=(1, 1))),
                weight_norm(nn.Conv2d(channels[1], channels[2], (3, 3), stride=(2, 2), padding=(1, 1))),
                weight_norm(nn.Conv2d(channels[2], channels[3], (3, 3), stride=(2, 1), padding=(1, 1))),
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(channels[3], 1, (3, 3), stride=(1, 1), padding=(1, 1)))

    def forward(self, y: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # y: [B, L]
        with torch.autocast(y.device.type, enabled=False):
            S = torch.stft(
                y.float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
                center=True,
                return_complex=True,
            )
            mag = torch.sqrt(S.real.square() + S.imag.square() + 1e-12)
            x = torch.log(mag + 1e-5).unsqueeze(1)  # [B, 1, F, T]

        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class CombinedMPDMRD(nn.Module):
    """Unified MPD ([2,3,5,7,11]) + MRD ([512,1024,2048]) with Hinge loss + Feature Matching."""

    def __init__(self) -> None:
        super().__init__()
        self.mpd = nn.ModuleList([DiscriminatorP(p) for p in (2, 3, 5, 7, 11)])
        self.mrd = nn.ModuleList(
            [
                DiscriminatorR(512, 120, stride0=(2, 2)),
                DiscriminatorR(1024, 240, stride0=(4, 2)),
                DiscriminatorR(2048, 480, stride0=(4, 2)),
            ]
        )

    def set_requires_grad(self, flag: bool) -> None:
        for p in self.parameters():
            p.requires_grad_(flag)

    def forward_fused_d(
        self,
        y_real: torch.Tensor,
        y_fake_detached: torch.Tensor,
        use_bf16: bool = True,
    ) -> Tuple[torch.Tensor, List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        """Hinge D loss: relu(1 - d_real) + relu(1 + d_fake), returning detached real feature maps."""
        bs = y_real.shape[0]
        cat = torch.cat([y_real, y_fake_detached], dim=0)
        fmap_mpd_r: List[List[torch.Tensor]] = []
        fmap_mrd_r: List[List[torch.Tensor]] = []

        use_amp = use_bf16 and (y_real.device.type == "mps")
        with torch.autocast("mps", dtype=torch.bfloat16, enabled=use_amp):
            loss_d = y_real.new_zeros((), dtype=torch.float32)
            for d in self.mpd:
                o, fm = d(cat)
                dr, dg = o[:bs].float(), o[bs:].float()
                loss_d = loss_d + F.relu(1.0 - dr).mean() + F.relu(1.0 + dg).mean()
                bp = bs * d.period
                fmap_mpd_r.append([f[:bp].detach().float() for f in fm])

            for d in self.mrd:
                o, fm = d(cat)
                dr, dg = o[:bs].float(), o[bs:].float()
                loss_d = loss_d + F.relu(1.0 - dr).mean() + F.relu(1.0 + dg).mean()
                fmap_mrd_r.append([f[:bs].detach().float() for f in fm])

        return loss_d, fmap_mpd_r, fmap_mrd_r

    def forward_g(
        self,
        y_fake: torch.Tensor,
        fmap_mpd_r: List[List[torch.Tensor]],
        fmap_mrd_r: List[List[torch.Tensor]],
        use_bf16: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hinge G loss (-d_fake) + Feature Matching L1 across MPD + MRD."""
        use_amp = use_bf16 and (y_fake.device.type == "mps")
        with torch.autocast("mps", dtype=torch.bfloat16, enabled=use_amp):
            loss_adv = y_fake.new_zeros((), dtype=torch.float32)
            loss_fm = y_fake.new_zeros((), dtype=torch.float32)
            for d, fr in zip(self.mpd, fmap_mpd_r):
                dg, fg = d(y_fake)
                loss_adv = loss_adv + (-dg.float()).mean()
                lscale = 2.0 / float(len(fg))
                for rl, gl in zip(fr, fg):
                    loss_fm = loss_fm + lscale * F.l1_loss(gl.float(), rl)

            for d, fr in zip(self.mrd, fmap_mrd_r):
                dg, fg = d(y_fake)
                loss_adv = loss_adv + (-dg.float()).mean()
                lscale = 2.0 / float(len(fg))
                for rl, gl in zip(fr, fg):
                    loss_fm = loss_fm + lscale * F.l1_loss(gl.float(), rl)

        return loss_adv, loss_fm


# ---------------------------------------------------------------------------
# Held-Out Evaluation (Exact same 6 clips & spans as vox_nsf_human.bin!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_vocos_heldout(
    model: VocosHNM,
    mel_fn: MelSpectrogram48k,
    mr_stft_4: MultiResolutionSTFTLoss,
    mr_stft_5: MultiResolutionSTFTLoss,
    heldout: Dict[str, Dict],
    device: torch.device,
    human_ratio: float = 0.65,
    save_wav_dir: Optional[Path] = None,
) -> Dict:
    """Evaluate all 6 held-out clips on the exact same highest-energy 8s spans as vox_nsf_human.bin."""
    model.eval()
    per: Dict[str, Dict] = {}

    if save_wav_dir is not None:
        save_wav_dir.mkdir(parents=True, exist_ok=True)

    for name, item in heldout.items():
        wav_full = item["wav_i16"].astype(np.float32) * (1.0 / 32768.0)
        f0_full = item["f0"]
        n_frames = item["n_frames"]

        span_frames = min(1600, n_frames)
        best_start = 0
        best_e = -1.0
        for sf_idx in range(0, max(1, n_frames - span_frames + 1), 200):
            seg = wav_full[sf_idx * HOP_LENGTH : (sf_idx + span_frames) * HOP_LENGTH]
            e = float(np.mean(seg * seg))
            if e > best_e:
                best_e = e
                best_start = sf_idx

        seg_wav = wav_full[best_start * HOP_LENGTH : (best_start + span_frames) * HOP_LENGTH]
        seg_f0 = f0_full[best_start : best_start + span_frames]

        wav_t = torch.from_numpy(seg_wav).unsqueeze(0).to(device)  # [1, L]
        f0_t = torch.from_numpy(seg_f0).unsqueeze(0).to(device)    # [1, T]
        mel_gt = mel_fn(wav_t, safe_grad=False)                    # [1, 80, T]

        wav_pred = model(mel_gt, f0_t, deterministic_eval=True, clamp_output=True).squeeze(1)  # [1, L]
        mel_pred = mel_fn(wav_pred, safe_grad=False)

        mel_l1 = float(F.l1_loss(mel_pred, mel_gt).item())
        hf_mel_l1 = float(F.l1_loss(mel_pred[:, 50:, :], mel_gt[:, 50:, :]).item())
        mr4 = float(mr_stft_4(wav_pred, wav_t).item())
        mr5 = float(mr_stft_5(wav_pred, wav_t).item())

        frame_wav = wav_t.view(1, span_frames, HOP_LENGTH)
        frame_rms = torch.sqrt((frame_wav * frame_wav).mean(dim=-1) + 1e-12)
        act_mask = frame_rms > RMS_MIN
        if act_mask.any():
            m_err = torch.abs(mel_pred - mel_gt).mean(dim=1)
            mel_l1_active = float(m_err[act_mask].mean().item())
        else:
            mel_l1_active = mel_l1

        entry = {
            "source_wav": item["path"],
            "span_start_sec": round(best_start * HOP_LENGTH / SAMPLE_RATE, 2),
            "span_dur_sec": round(span_frames * HOP_LENGTH / SAMPLE_RATE, 2),
            "mel_l1": round(mel_l1, 5),
            "mel_l1_active": round(mel_l1_active, 5),
            "hf_mel_l1_3p5_18k": round(hf_mel_l1, 5),
            "mr_stft": round(mr4, 5),
            "mr_stft_5scale": round(mr5, 5),
            "voiced_frac": round(float(np.mean(seg_f0 > 40.0)), 4),
            "domain": item.get("domain", "unknown"),
        }

        if save_wav_dir is not None:
            pred_np = wav_pred.squeeze(0).cpu().numpy()
            out_pred = save_wav_dir / f"{name}_copysyn.wav"
            out_ref = save_wav_dir / f"{name}_ref.wav"
            sf.write(out_pred, pred_np, SAMPLE_RATE, subtype="PCM_16")
            sf.write(out_ref, seg_wav, SAMPLE_RATE, subtype="PCM_16")
            entry["copysyn_wav"] = str(out_pred)
            entry["ref_wav"] = str(out_ref)

        per[name] = entry

    def _agg(keys: Tuple[str, ...]) -> Dict:
        return {
            "mean_mel_l1": round(float(np.mean([per[k]["mel_l1"] for k in keys])), 5),
            "mean_mel_l1_active": round(float(np.mean([per[k]["mel_l1_active"] for k in keys])), 5),
            "mean_hf_mel_l1": round(float(np.mean([per[k]["hf_mel_l1_3p5_18k"] for k in keys])), 5),
            "mean_mr_stft": round(float(np.mean([per[k]["mr_stft"] for k in keys])), 5),
            "mean_mr_stft_5scale": round(float(np.mean([per[k]["mr_stft_5scale"] for k in keys])), 5),
            "clips": list(keys),
        }

    human_agg = _agg(HUMAN_HELDOUT_KEYS)
    gtsinger_agg = _agg(("gtsinger_en_alto_1", "gtsinger_en_tenor_1"))
    refsynth_agg = _agg(REFSYNTH_HELDOUT_KEYS)
    all_keys = HUMAN_HELDOUT_KEYS + REFSYNTH_HELDOUT_KEYS

    w_mel = human_ratio * human_agg["mean_mel_l1"] + (1.0 - human_ratio) * refsynth_agg["mean_mel_l1"]
    w_stft = human_ratio * human_agg["mean_mr_stft"] + (1.0 - human_ratio) * refsynth_agg["mean_mr_stft"]
    w_stft5 = human_ratio * human_agg["mean_mr_stft_5scale"] + (1.0 - human_ratio) * refsynth_agg["mean_mr_stft_5scale"]

    return {
        "mean_mel_l1": round(float(np.mean([per[k]["mel_l1"] for k in all_keys])), 5),
        "mean_hf_mel_l1": round(float(np.mean([per[k]["hf_mel_l1_3p5_18k"] for k in all_keys])), 5),
        "mean_mr_stft": round(float(np.mean([per[k]["mr_stft"] for k in all_keys])), 5),
        "mean_mr_stft_5scale": round(float(np.mean([per[k]["mr_stft_5scale"] for k in all_keys])), 5),
        "weighted_mel_l1": round(float(w_mel), 5),
        "weighted_mr_stft": round(float(w_stft), 5),
        "weighted_mr_stft_5scale": round(float(w_stft5), 5),
        "selection_score": round(float(w_stft + 2.0 * w_mel), 5),
        "real_human": human_agg,
        "gtsinger_only": gtsinger_agg,
        "refsynth": refsynth_agg,
        "per_singer": per,
    }


# ---------------------------------------------------------------------------
# Deterministic 64-Frame Rust Parity Fixture Export
# ---------------------------------------------------------------------------
@torch.no_grad()
def dump_parity_fixture(
    bin_model_cpu: VocosHNM,
    heldout_item: Dict,
    out_dir: Path,
    n_frames: int = 64,
) -> Dict:
    """Dump deterministic 64-frame f32 LE parity fixture for Rust `vocos.rs` verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mel_fn_cpu = MelSpectrogram48k().cpu()

    wav_full = heldout_item["wav_i16"].astype(np.float32) * (1.0 / 32768.0)
    f0_full = heldout_item["f0"]
    # Pick a 64-frame slice containing both voiced & unvoiced transitions if available
    start_f = min(400, max(0, heldout_item["n_frames"] - n_frames))
    seg_wav = wav_full[start_f * HOP_LENGTH : (start_f + n_frames) * HOP_LENGTH]
    seg_f0 = f0_full[start_f : start_f + n_frames].astype(np.float32)

    mel = mel_fn_cpu(torch.from_numpy(seg_wav).unsqueeze(0), safe_grad=False)  # [1, 80, 64]
    f0_t = torch.from_numpy(seg_f0).unsqueeze(0)  # [1, 64]

    L = n_frames * HOP_LENGTH
    g = torch.Generator(device="cpu").manual_seed(20260401)
    noise = torch.randn((1, L), generator=g, dtype=torch.float32)

    bin_model_cpu = bin_model_cpu.cpu().eval()
    py_out = bin_model_cpu(
        mel, f0_t, deterministic_eval=True, explicit_noise=noise, use_bf16_backbone=False, clamp_output=True
    ).squeeze(0).squeeze(0)  # [L]

    mel_np = mel.squeeze(0).contiguous().numpy().astype("<f4")    # [80, 64]
    f0_np = seg_f0.astype("<f4")                                  # [64]
    noise_np = noise.squeeze(0).contiguous().numpy().astype("<f4")  # [15360]
    out_np = py_out.contiguous().numpy().astype("<f4")            # [15360]

    p_mel = out_dir / "parity_test_mel.bin"
    p_f0 = out_dir / "parity_test_f0.bin"
    p_noise = out_dir / "parity_test_noise.bin"
    p_out = out_dir / "parity_test_py_out.bin"
    p_meta = out_dir / "parity_test_meta.json"

    p_mel.write_bytes(mel_np.tobytes())
    p_f0.write_bytes(f0_np.tobytes())
    p_noise.write_bytes(noise_np.tobytes())
    p_out.write_bytes(out_np.tobytes())

    meta = {
        "n_frames": n_frames,
        "n_samples": L,
        "mel_path": str(p_mel),
        "mel_shape": list(mel_np.shape),
        "mel_layout": "row-major [80, 64] f32le",
        "f0_path": str(p_f0),
        "f0_shape": list(f0_np.shape),
        "noise_path": str(p_noise),
        "noise_shape": list(noise_np.shape),
        "py_out_path": str(p_out),
        "py_out_shape": list(out_np.shape),
        "py_out_rms": round(float(np.sqrt(np.mean(out_np * out_np))), 6),
        "py_out_peak": round(float(np.max(np.abs(out_np))), 6),
        "voiced_frames": int(np.sum(f0_np > 40.0)),
    }
    p_meta.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


# ---------------------------------------------------------------------------
# Main Training Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Train 48 kHz HNM Vocos (VOXVOC01) with MPD + MRD on M5 MPS")
    parser.add_argument("--steps", type=int, default=12000, help="Target total steps (warmup + GAN)")
    parser.add_argument("--max-steps", type=int, default=15000, help="Extended steps if under wall-clock budget")
    parser.add_argument("--warmup-steps", type=int, default=2000, help="Spectral-only warmup steps")
    parser.add_argument("--gan-ramp-steps", type=int, default=500, help="Linear ramp for G adv+FM weight after warmup")
    parser.add_argument("--batch-size", type=int, default=16, help="Generator batch size (T=128 frames = 0.64s)")
    parser.add_argument("--disc-batch", type=int, default=8, help="Stratified sub-batch size for MPD+MRD per step")
    parser.add_argument("--disc-frames", type=int, default=64, help="Contiguous frames per clip for MPD+MRD (0.32s)")
    parser.add_argument("--lr-g", type=float, default=3e-4, help="Generator initial LR")
    parser.add_argument("--lr-g-min", type=float, default=1e-5, help="Generator cosine min LR")
    parser.add_argument("--lr-d", type=float, default=2e-4, help="Discriminator initial LR")
    parser.add_argument("--lr-d-min", type=float, default=1e-5, help="Discriminator cosine min LR")
    parser.add_argument("--grad-clip", type=float, default=5.0, help="Gradient clipping norm")
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay")
    parser.add_argument("--eval-every", type=int, default=1000, help="Held-out validation interval")
    parser.add_argument("--human-ratio", type=float, default=0.65, help="Real human sampling ratio")
    parser.add_argument("--gtsinger-share", type=float, default=0.35, help="GTSinger share inside human bucket")
    parser.add_argument("--max-minutes", type=float, default=40.0, help="Hard wall-clock safety cap in minutes")
    parser.add_argument("--extend-budget-minutes", type=float, default=14.0, help="If under this time at --steps, extend up to --max-steps")
    parser.add_argument("--no-bf16", action="store_true", help="Disable MPS bfloat16 autocast")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--selftest-only", action="store_true", help="Run STFT identity, binary export roundtrip, and 50-step speed test then exit")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "mps")
    print(f"[Init] Device: {device} | PyTorch {torch.__version__} | bf16_amp={use_bf16}", flush=True)

    # 1. Verify exact STFT -> iSTFT identity (< 1e-6) on CPU and target device BEFORE training
    cpu_err = verify_stft_istft_identity(torch.device("cpu"))
    dev_err = verify_stft_istft_identity(device)
    print(f"[SelfTest] STFT->iSTFT identity max err: cpu={cpu_err:.3e}, {device.type}={dev_err:.3e} (< 1e-6 PASS)", flush=True)

    models_dir = SCRIPT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    mel_cfg_path = models_dir / "mel_config.json"
    if not mel_cfg_path.exists():
        save_mel_config(mel_cfg_path)

    # 2. Load 65% real-human / 35% Ref Synth corpus (zero-leakage held-out)
    dataset = VocosDualCorpusDataset(
        f0_cache_dir=SCRIPT_DIR / "cache" / "f0_v1",
        human_ratio=args.human_ratio,
        gtsinger_share_of_human=args.gtsinger_share,
    )

    mel_fn = MelSpectrogram48k().to(device)
    mr_stft_5 = MultiResolutionSTFTLoss(fft_sizes=(256, 512, 1024, 2048, 4096)).to(device)
    mr_stft_4 = MultiResolutionSTFTLoss(fft_sizes=(256, 512, 1024, 2048)).to(device)

    gen = VocosHNM().to(device)
    disc = CombinedMPDMRD().to(device)

    # 3. Compute corpus mel_mean / mel_std ONCE on training set and lock into buffers
    t_stat = time.time()
    mel_mean, mel_std = compute_corpus_mel_stats(dataset, mel_fn, device, num_batches=128, batch_size=16)
    with torch.no_grad():
        gen.mel_mean.copy_(mel_mean.to(device))
        gen.mel_std.copy_(mel_std.to(device))
    print(
        f"[Stats] Corpus mel_mean in [{mel_mean.min().item():.3f}, {mel_mean.max().item():.3f}], "
        f"mel_std in [{mel_std.min().item():.3f}, {mel_std.max().item():.3f}] ({time.time() - t_stat:.1f}s)",
        flush=True,
    )

    n_params_g = sum(p.numel() for p in gen.parameters())
    n_params_mpd = sum(p.numel() for p in disc.mpd.parameters())
    n_params_mrd = sum(p.numel() for p in disc.mrd.parameters())
    print(
        f"[Model] VocosHNM params={n_params_g:,} | MPD params={n_params_mpd:,} | MRD params={n_params_mrd:,}",
        flush=True,
    )

    # Verify VOXVOC01 binary export & roundtrip at init
    sanity_dir = Path("/tmp/vocos_sanity")
    sanity_dir.mkdir(parents=True, exist_ok=True)
    if args.selftest_only:
        tmp_bin = sanity_dir / "_selftest_vocos.bin"
        info = export_vox_vocos_bin(gen, tmp_bin)
        loaded = load_vox_vocos_bin(tmp_bin).to(device)
        with torch.no_grad():
            tm = torch.randn(1, 80, 64, device=device) * 2.0 - 5.0
            tf = torch.full((1, 64), 261.63, device=device)
            o1 = gen(tm, tf, deterministic_eval=True, clamp_output=True)
            o2 = loaded(tm, tf, deterministic_eval=True, clamp_output=True)
            diff = float((o1 - o2).abs().max().item())
        tmp_bin.unlink(missing_ok=True)
        print(f"[SelfTest] Export size={info['file_size_bytes']:,} B EXACT | FP16 roundtrip max_diff={diff:.6f}", flush=True)

    ema_gen = copy.deepcopy(gen).to(device)
    ema_gen.eval()
    for p in ema_gen.parameters():
        p.requires_grad_(False)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)

    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, args.steps), eta_min=args.lr_g_min)
    gan_total_steps = max(1, args.steps - args.warmup_steps)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=gan_total_steps, eta_min=args.lr_d_min)

    ema_params = list(ema_gen.parameters())
    gen_params = list(gen.parameters())

    def fast_ema_update() -> None:
        with torch.no_grad():
            torch._foreach_mul_(ema_params, args.ema_decay)
            torch._foreach_add_(ema_params, gen_params, alpha=1.0 - args.ema_decay)

    if args.selftest_only:
        # Benchmark 20 warmup steps + 20 GAN steps
        for phase, is_gan in [("warmup", False), ("gan", True)]:
            if device.type == "mps":
                torch.mps.synchronize()
            t0 = time.time()
            n_it = 20
            for s in range(1, n_it + 1):
                wav_cpu, f0_cpu, n_h = dataset.sample_batch(args.batch_size, s)
                wav_real = wav_cpu.to(device)
                f0 = f0_cpu.to(device)
                with torch.no_grad():
                    mel_real = mel_fn(wav_real, safe_grad=False)
                wav_fake = gen(mel_real, f0, use_bf16_backbone=use_bf16, clamp_output=False).squeeze(1)

                if is_gan:
                    # Stratified sub-batch + random 64-frame window for MPD+MRD
                    d_len = args.disc_frames * HOP_LENGTH
                    st_f = random.randint(0, VOCOS_CROP_FRAMES - args.disc_frames)
                    st_s = st_f * HOP_LENGTH
                    if args.disc_batch < args.batch_size:
                        n_dh = min(n_h, int(round(args.disc_batch * args.human_ratio)))
                        n_ds = min(args.batch_size - n_h, args.disc_batch - n_dh)
                        idx_h = torch.randperm(n_h)[:n_dh]
                        idx_s = torch.randperm(args.batch_size - n_h)[:n_ds] + n_h
                        d_idx = torch.cat([idx_h, idx_s]).to(device)
                        yr_d = wav_real[d_idx, st_s : st_s + d_len]
                        yf_d = wav_fake[d_idx, st_s : st_s + d_len]
                    else:
                        yr_d = wav_real[:, st_s : st_s + d_len]
                        yf_d = wav_fake[:, st_s : st_s + d_len]

                    disc.set_requires_grad(True)
                    opt_d.zero_grad(set_to_none=True)
                    loss_d, fmp_r, fmr_r = disc.forward_fused_d(yr_d, yf_d.detach(), use_bf16=use_bf16)
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), args.grad_clip)
                    opt_d.step()
                    disc.set_requires_grad(False)

                opt_g.zero_grad(set_to_none=True)
                mel_fake = mel_fn(wav_fake, safe_grad=True)
                loss_mel = F.l1_loss(mel_fake, mel_real)
                loss_mr = mr_stft_5(wav_fake, wav_real)
                loss_g = 45.0 * loss_mel + 15.0 * loss_mr
                if is_gan:
                    l_adv, l_fm = disc.forward_g(yf_d, fmp_r, fmr_r, use_bf16=use_bf16)
                    loss_g = loss_g + 1.0 * l_adv + 2.0 * l_fm
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(), args.grad_clip)
                opt_g.step()
                fast_ema_update()
            if device.type == "mps":
                torch.mps.synchronize()
            dt = time.time() - t0
            sps = n_it / dt
            print(f"[SelfTest] {phase:6s} (B={args.batch_size}, dB={args.disc_batch}, dT={args.disc_frames}): {sps:.2f} step/s ({dt/n_it*1000:.1f} ms/step)", flush=True)
        return

    # -----------------------------------------------------------------------
    # Full Training Loop (2,000 spectral warmup + 10,000+ MPD+MRD GAN steps)
    # -----------------------------------------------------------------------
    best_gan_score = float("inf")
    best_gan_state: Optional[Dict] = None
    best_gan_source = "none"
    best_gan_step = 0

    best_any_score = float("inf")
    best_any_state: Optional[Dict] = None
    best_any_source = "none"
    best_any_step = 0

    history: List[Dict] = []
    train_t0 = time.time()
    log_t0 = time.time()
    total_human_drawn = 0
    total_samples_drawn = 0

    target_steps = args.steps
    last_step = 0
    d_len = args.disc_frames * HOP_LENGTH

    print(
        f"[Train] Starting VocosHNM (VOXVOC01): steps={target_steps} (warmup={args.warmup_steps}), "
        f"B={args.batch_size}, T={VOCOS_CROP_FRAMES}, dB={args.disc_batch}, dT={args.disc_frames}, "
        f"lr_g={args.lr_g:.1e}->{args.lr_g_min:.1e}, lr_d={args.lr_d:.1e}->{args.lr_d_min:.1e}, "
        f"grad_clip={args.grad_clip}, ema={args.ema_decay}",
        flush=True,
    )

    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_batch_fut = prefetch_pool.submit(dataset.sample_batch, args.batch_size, 1)

    step = 0
    while step < target_steps:
        step += 1
        last_step = step
        is_gan = step > args.warmup_steps

        gen.train()
        disc.train()

        wav_cpu, f0_cpu, n_h = next_batch_fut.result()
        if step < args.max_steps:
            next_batch_fut = prefetch_pool.submit(dataset.sample_batch, args.batch_size, step + 1)
        total_human_drawn += n_h
        total_samples_drawn += args.batch_size

        wav_real = wav_cpu.to(device)
        f0 = f0_cpu.to(device)
        with torch.no_grad():
            mel_real = mel_fn(wav_real, safe_grad=False)

        wav_fake = gen(mel_real, f0, use_bf16_backbone=use_bf16, clamp_output=False).squeeze(1)

        loss_d_val = 0.0
        loss_adv_val = 0.0
        loss_fm_val = 0.0

        if is_gan:
            st_f = random.randint(0, VOCOS_CROP_FRAMES - args.disc_frames)
            st_s = st_f * HOP_LENGTH
            if args.disc_batch < args.batch_size:
                n_dh = min(n_h, int(round(args.disc_batch * args.human_ratio)))
                n_ds = min(args.batch_size - n_h, args.disc_batch - n_dh)
                idx_h = torch.randperm(n_h)[:n_dh]
                idx_s = torch.randperm(args.batch_size - n_h)[:n_ds] + n_h
                d_idx = torch.cat([idx_h, idx_s]).to(device)
                yr_d = wav_real[d_idx, st_s : st_s + d_len]
                yf_d = wav_fake[d_idx, st_s : st_s + d_len]
            else:
                yr_d = wav_real[:, st_s : st_s + d_len]
                yf_d = wav_fake[:, st_s : st_s + d_len]

            # 1. Discriminator update (MPD + MRD Hinge loss)
            disc.set_requires_grad(True)
            opt_d.zero_grad(set_to_none=True)
            loss_d, fmp_r, fmr_r = disc.forward_fused_d(yr_d, yf_d.detach(), use_bf16=use_bf16)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), args.grad_clip)
            opt_d.step()
            if step <= args.steps:
                sched_d.step()
            loss_d_val = float(loss_d.item())
            disc.set_requires_grad(False)

        # 2. Generator update: 45*Mel-L1 + 15*5-scale MR-STFT + (GAN) 1.0*HingeAdv + 2.0*FM
        opt_g.zero_grad(set_to_none=True)
        mel_fake = mel_fn(wav_fake, safe_grad=True)
        loss_mel = F.l1_loss(mel_fake, mel_real)
        loss_mr = mr_stft_5(wav_fake, wav_real)
        loss_g = 45.0 * loss_mel + 15.0 * loss_mr

        if is_gan:
            gan_scale = min(1.0, float(step - args.warmup_steps) / float(max(1, args.gan_ramp_steps)))
            loss_adv, loss_fm = disc.forward_g(yf_d, fmp_r, fmr_r, use_bf16=use_bf16)
            loss_g = loss_g + gan_scale * (1.0 * loss_adv + 2.0 * loss_fm)
            loss_adv_val = float(loss_adv.item())
            loss_fm_val = float(loss_fm.item())

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), args.grad_clip)
        opt_g.step()
        if step <= args.steps:
            sched_g.step()

        fast_ema_update()

        if step % 200 == 0 or step == args.warmup_steps:
            if device.type == "mps":
                torch.mps.synchronize()
            dt = time.time() - log_t0
            elapsed = time.time() - train_t0
            sps = 200.0 / max(dt, 1e-6) if step % 200 == 0 else (step % 200) / max(dt, 1e-6)
            phase_tag = "GAN" if is_gan else "WRM"
            print(
                f"  [{phase_tag}] step {step:5d}/{target_steps} | "
                f"mel={loss_mel.item():.4f} mr5={loss_mr.item():.4f} "
                f"adv={loss_adv_val:+.3f} fm={loss_fm_val:.3f} d={loss_d_val:.3f} | "
                f"lr_g={opt_g.param_groups[0]['lr']:.1e} | {sps:.2f} step/s ({elapsed/60.0:.1f}m)",
                flush=True,
            )
            log_t0 = time.time()

        # Periodic held-out evaluation every 1,000 steps (and at final step)
        if step % args.eval_every == 0 or step == target_steps:
            val_raw = evaluate_vocos_heldout(
                gen, mel_fn, mr_stft_4, mr_stft_5, dataset.heldout, device, human_ratio=args.human_ratio
            )
            val_ema = evaluate_vocos_heldout(
                ema_gen, mel_fn, mr_stft_4, mr_stft_5, dataset.heldout, device, human_ratio=args.human_ratio
            )
            print(
                f"  [VAL step {step:5d}] "
                f"RAW H(mel={val_raw['real_human']['mean_mel_l1']:.4f} hf={val_raw['real_human']['mean_hf_mel_l1']:.4f} stft={val_raw['real_human']['mean_mr_stft']:.4f}) "
                f"S(mel={val_raw['refsynth']['mean_mel_l1']:.4f} stft={val_raw['refsynth']['mean_mr_stft']:.4f}) | "
                f"EMA H(mel={val_ema['real_human']['mean_mel_l1']:.4f} hf={val_ema['real_human']['mean_hf_mel_l1']:.4f} stft={val_ema['real_human']['mean_mr_stft']:.4f}) "
                f"S(mel={val_ema['refsynth']['mean_mel_l1']:.4f} stft={val_ema['refsynth']['mean_mr_stft']:.4f})",
                flush=True,
            )
            history.append(
                {
                    "step": step,
                    "phase": "gan" if is_gan else "warmup",
                    "elapsed_sec": round(time.time() - train_t0, 1),
                    "raw": val_raw,
                    "ema": val_ema,
                }
            )

            if val_ema["selection_score"] <= val_raw["selection_score"]:
                cand_score, cand_src, cand_mod = val_ema["selection_score"], "ema", ema_gen
            else:
                cand_score, cand_src, cand_mod = val_raw["selection_score"], "raw", gen

            if cand_score < best_any_score:
                best_any_score = cand_score
                best_any_source = cand_src
                best_any_step = step
                best_any_state = copy.deepcopy(cand_mod.state_dict())

            # Require mature GAN training (step >= warmup + 2000) for primary GAN checkpoint
            if step >= args.warmup_steps + 2000 and cand_score < best_gan_score:
                best_gan_score = cand_score
                best_gan_source = cand_src
                best_gan_step = step
                best_gan_state = copy.deepcopy(cand_mod.state_dict())
                print(
                    f"    -> New best GAN ({best_gan_source} @ step {best_gan_step}): "
                    f"score={best_gan_score:.5f} (w_stft={min(val_ema['weighted_mr_stft'], val_raw['weighted_mr_stft']):.4f})",
                    flush=True,
                )
                # Save incremental checkpoint so progress is safe on disk
                torch.save(
                    {
                        "state_dict": best_gan_state,
                        "step": best_gan_step,
                        "source": best_gan_source,
                        "score": best_gan_score,
                    },
                    models_dir / "vox_vocos_48k_best.pt",
                )

            # Check if we finished args.steps under extend_budget_minutes and can run up to max_steps
            elapsed_min = (time.time() - train_t0) / 60.0
            if step == target_steps and target_steps < args.max_steps and elapsed_min < args.extend_budget_minutes:
                target_steps = min(args.max_steps, target_steps + 1000)
                print(
                    f"[Train] Elapsed {elapsed_min:.1f}m < {args.extend_budget_minutes:.1f}m -> extending target to {target_steps} steps!",
                    flush=True,
                )

            log_t0 = time.time()

        # Hard wall-clock safety cap (only after completing at least warmup + 4000 GAN steps or max_minutes)
        elapsed_min = (time.time() - train_t0) / 60.0
        if elapsed_min >= args.max_minutes:
            print(f"[Train] Reached hard wall-clock cap ({elapsed_min:.1f}m) at step {step}; stopping cleanly.", flush=True)
            break

    prefetch_pool.shutdown(wait=False)
    train_elapsed = time.time() - train_t0

    # Final validation if stopped mid-interval
    if last_step % args.eval_every != 0:
        val_raw = evaluate_vocos_heldout(
            gen, mel_fn, mr_stft_4, mr_stft_5, dataset.heldout, device, human_ratio=args.human_ratio
        )
        val_ema = evaluate_vocos_heldout(
            ema_gen, mel_fn, mr_stft_4, mr_stft_5, dataset.heldout, device, human_ratio=args.human_ratio
        )
        history.append(
            {
                "step": last_step,
                "phase": "gan" if last_step > args.warmup_steps else "warmup",
                "elapsed_sec": round(train_elapsed, 1),
                "raw": val_raw,
                "ema": val_ema,
            }
        )
        if val_ema["selection_score"] <= val_raw["selection_score"]:
            cand_score, cand_src, cand_mod = val_ema["selection_score"], "ema", ema_gen
        else:
            cand_score, cand_src, cand_mod = val_raw["selection_score"], "raw", gen
        if last_step >= args.warmup_steps + 2000 and cand_score < best_gan_score:
            best_gan_score, best_gan_source, best_gan_step = cand_score, cand_src, last_step
            best_gan_state = copy.deepcopy(cand_mod.state_dict())

    if best_gan_state is not None:
        final_state, final_src, final_step = best_gan_state, best_gan_source, best_gan_step
    else:
        final_state, final_src, final_step = best_any_state, best_any_source, best_any_step

    export_gen = VocosHNM().to(device)
    export_gen.load_state_dict(final_state)
    export_gen.eval()

    ckpt_out = models_dir / "vox_vocos_48k_best.pt"
    torch.save(
        {
            "state_dict": final_state,
            "disc_state_dict": disc.state_dict(),
            "steps_completed": last_step,
            "best_step": final_step,
            "source": final_src,
            "corpus_stats": dataset.stats,
        },
        ckpt_out,
    )

    # Export exact VOXVOC01 binary
    bin_path = models_dir / "vox_vocos_48k.bin"
    bin_info = export_vox_vocos_bin(export_gen, bin_path)
    print(
        f"[Export] Wrote {bin_path} ({bin_info['file_size_bytes']:,} bytes = {bin_info['file_size_mb']:.2f} MiB, "
        f"{bin_info['total_params']:,} params)",
        flush=True,
    )

    # FP16 round-trip verify
    loaded_bin_cpu = load_vox_vocos_bin(bin_path)
    loaded_bin_dev = copy.deepcopy(loaded_bin_cpu).to(device)
    with torch.no_grad():
        test_mel = torch.randn(1, 80, 64, device=device) * 2.0 - 5.0
        test_f0 = torch.full((1, 64), 261.63, device=device)
        out_fp32 = export_gen(test_mel, test_f0, deterministic_eval=True, clamp_output=True)
        out_fp16 = loaded_bin_dev(test_mel, test_f0, deterministic_eval=True, clamp_output=True)
        fp16_max_diff = float((out_fp32 - out_fp16).abs().max().item())
        fp16_mae = float((out_fp32 - out_fp16).abs().mean().item())
    print(f"[Verify] VOXVOC01 FP16 round-trip max_diff={fp16_max_diff:.6f}, mae={fp16_mae:.6f}", flush=True)

    # Dump deterministic 64-frame parity fixture from loaded FP16 binary on CPU
    parity_meta = dump_parity_fixture(
        loaded_bin_cpu,
        dataset.heldout["gtsinger_en_alto_1"],
        sanity_dir,
        n_frames=64,
    )
    print(
        f"[Parity] Dumped 64-frame fixture to {sanity_dir} | "
        f"rms={parity_meta['py_out_rms']:.4f}, peak={parity_meta['py_out_peak']:.4f}, "
        f"voiced={parity_meta['voiced_frames']}/64",
        flush=True,
    )

    # Evaluate ACTUAL exported FP16 VOXVOC01 binary on all 6 held-out clips & write WAV pairs!
    val_bin = evaluate_vocos_heldout(
        loaded_bin_dev,
        mel_fn,
        mr_stft_4,
        mr_stft_5,
        dataset.heldout,
        device,
        human_ratio=args.human_ratio,
        save_wav_dir=sanity_dir,
    )

    # Load previous NSF-HiFiGAN baseline summary for before-vs-after comparison
    nsf_baseline = None
    nsf_summary_path = models_dir / "nsf_human_summary.json"
    if nsf_summary_path.exists():
        nsf_json = json.loads(nsf_summary_path.read_text())
        nsf_baseline = nsf_json.get("validation_exported_bin")

    print("\n================ FINAL EXPORTED VOXVOC01 (vox_vocos_48k.bin) ================", flush=True)
    print(
        f"  Selected: {final_src} @ step {final_step}/{last_step} | Wall time: {train_elapsed/60.0:.2f} min | "
        f"Size: {bin_info['file_size_bytes']:,} B ({bin_info['file_size_mb']:.2f} MiB)",
        flush=True,
    )
    print(
        f"  Overall (6 clips)    : Mel-L1={val_bin['mean_mel_l1']:.4f} | HF-Mel={val_bin['mean_hf_mel_l1']:.4f} | "
        f"MR-STFT(4)={val_bin['mean_mr_stft']:.4f} | MR-STFT(5)={val_bin['mean_mr_stft_5scale']:.4f}",
        flush=True,
    )
    print(
        f"  Real Human (3 clips) : Mel-L1={val_bin['real_human']['mean_mel_l1']:.4f} | HF-Mel={val_bin['real_human']['mean_hf_mel_l1']:.4f} | "
        f"MR-STFT(4)={val_bin['real_human']['mean_mr_stft']:.4f} | MR-STFT(5)={val_bin['real_human']['mean_mr_stft_5scale']:.4f}",
        flush=True,
    )
    print(
        f"  Ref Synth   (3 clips) : Mel-L1={val_bin['refsynth']['mean_mel_l1']:.4f} | HF-Mel={val_bin['refsynth']['mean_hf_mel_l1']:.4f} | "
        f"MR-STFT(4)={val_bin['refsynth']['mean_mr_stft']:.4f} | MR-STFT(5)={val_bin['refsynth']['mean_mr_stft_5scale']:.4f}",
        flush=True,
    )
    for k, v in val_bin["per_singer"].items():
        print(
            f"  - {k:20s}: mel={v['mel_l1']:.4f} (act={v['mel_l1_active']:.4f}, hf={v['hf_mel_l1_3p5_18k']:.4f}) "
            f"stft4={v['mr_stft']:.4f} stft5={v['mr_stft_5scale']:.4f} | {v['copysyn_wav']}",
            flush=True,
        )

    summary = {
        "model": "Harmonic-Plus-Noise Vocos 48 kHz (VOXVOC01)",
        "device": str(device),
        "bf16_amp": use_bf16,
        "stft_istft_identity_err": {"cpu": cpu_err, device.type: dev_err},
        "steps_completed": last_step,
        "warmup_steps": args.warmup_steps,
        "selected_weights": final_src,
        "selected_step": final_step,
        "batch_size": args.batch_size,
        "crop_frames": VOCOS_CROP_FRAMES,
        "disc_batch": args.disc_batch,
        "disc_frames": args.disc_frames,
        "lr_g_schedule": f"cosine {args.lr_g} -> {args.lr_g_min}",
        "lr_d_schedule": f"cosine {args.lr_d} -> {args.lr_d_min}",
        "grad_clip": args.grad_clip,
        "ema_decay": args.ema_decay,
        "discriminators": {
            "mpd_periods": [2, 3, 5, 7, 11],
            "mrd_ffts": [512, 1024, 2048],
            "mrd_hops": [120, 240, 480],
            "adv_loss": "hinge",
        },
        "loss_weights": {
            "mel_l1": 45.0,
            "mr_stft_5scale": 15.0,
            "mr_stft_ffts": [256, 512, 1024, 2048, 4096],
            "feature_matching": 2.0,
            "hinge_adv": 1.0,
        },
        "observed_human_batch_fraction": round(total_human_drawn / max(1, total_samples_drawn), 5),
        "training_time_sec": round(train_elapsed, 2),
        "training_time_min": round(train_elapsed / 60.0, 2),
        "corpus": dataset.stats,
        "binary": bin_info,
        "roundtrip_fp16_vs_fp32": {
            "max_abs_diff": round(fp16_max_diff, 6),
            "mean_abs_diff": round(fp16_mae, 6),
        },
        "parity_fixture": parity_meta,
        "sanity_wav_dir": str(sanity_dir),
        "checkpoint_path": str(ckpt_out),
        "baseline_vox_nsf_human": nsf_baseline,
        "validation_exported_bin": val_bin,
        "training_history": history,
    }
    summary_path = models_dir / "vocos_48k_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[Done] Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
