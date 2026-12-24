#!/usr/bin/env python3
"""Local Apple Silicon MPS / CUDA / CPU Rank-16 Neural LoRA Trainer for Ursula VOXVOC02.

Fine-tunes compact FP16 Rank-r LoRA adapters (`A` Kaiming-init, `B` zero-init) over frozen
`VOXVOC02` ConvNeXt `pwconv1` / `pwconv2` layers from 1-5 minutes of dry target voice audio
(or even a single WAV), optimizing:
  - 48 kHz 80-bin HTK Slaney Mel-L1
  - 5-scale Phase-Aware MR-STFT (magnitude SC + log-mag L1 + complex L1 + IF phase)
  - Differentiable ECHOGRAM `InterHarmonicVoidLoss` (`E_ih`: log-mag + flatness + tilt + piriform)

Exports:
  1. Standalone self-verifying `.lora.bin` (`URSLORA1` header + FP16 `A`/`B` tensors + SHA-256 footer).
  2. Optional attachment into an existing `URSHELL1` `.shell` file (`lora_blocks`) with exact
     canonical Rust-compatible JSON serialization & recomputed `integrity_sha256` so
     `ursula inspect-shell` validates `"valid": true`.

Self-contained:
  - Pure-NumPy + stdlib `URSLORA1` packer/unpacker and `URSHELL1` SHA-256 tools work even
    without `torch` or `soundfile` installed.
  - Full training runs on Apple Silicon `mps`, NVIDIA `cuda`, or `cpu` (auto-selected).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import struct
import time
import wave
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

try:
    import soundfile as sf  # type: ignore
except ImportError:
    sf = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


# ---------------------------------------------------------------------------
# Locked VOXVOC02 / URSLORA1 / URSHELL1 Constants
# ---------------------------------------------------------------------------
SAMPLE_RATE = 48000
N_FFT = 1024
WIN_LENGTH = 1024
HOP_LENGTH = 240
N_MELS = 80
FMIN = 40.0
FMAX = 18000.0
STFT_PAD = (N_FFT - HOP_LENGTH) // 2  # 392
LOG_CLAMP_MIN = 1e-5

VOCOS_DIM = 384
VOCOS_HIDDEN_DIM = 1152
VOCOS_N_BLOCKS = 10
VOCOS_DW_KERNEL = 7
VOCOS_EMBED_KERNEL = 7
VOCOS_N_BINS = N_FFT // 2 + 1  # 513
VOCOS_IN_CH = N_MELS + 2       # 82
VOCOS_OUT_CH = 4 * VOCOS_N_BINS  # 2052
VOCOS_LN_EPS = 1e-6
VOCOS_CROP_FRAMES = 128
VOCOS_CROP_SAMPLES = VOCOS_CROP_FRAMES * HOP_LENGTH  # 30,720 = 0.64 s

VOXVOC01_MAGIC = b"VOXVOC01"
VOXVOC02_MAGIC = b"VOXVOC02"
FLAG_CARRIER_COVERAGE_MASK = 1 << 0
FLAG_NOISE_RESIDUAL_WEIGHT = 1 << 1
HARMONIC_LEAKAGE_FLOOR_RATIO = 1e-3
DEFAULT_COVERAGE_FADE_HZ = 500.0
NYQUIST_GUARD_HZ = 22000.0

URSLORA1_MAGIC = b"URSLORA1"
URSLORA1_VERSION = 1
URSLORA1_HEADER_FMT = "<8sIIfIIIII"  # 40 bytes
URSLORA1_HEADER_SIZE = struct.calcsize(URSLORA1_HEADER_FMT)
URSLORA1_RECORD_FMT = "<IIII"  # 16 bytes: block_idx, layer_id, in_features, out_features
URSLORA1_RECORD_SIZE = struct.calcsize(URSLORA1_RECORD_FMT)
URSLORA1_FOOTER_SIZE = 32  # raw SHA-256

LAYER_PWCONV1 = 0
LAYER_PWCONV2 = 1
LAYER_ID_TO_NAME = {LAYER_PWCONV1: "pwconv1", LAYER_PWCONV2: "pwconv2"}
LAYER_NAME_TO_ID = {"pwconv1": LAYER_PWCONV1, "pwconv2": LAYER_PWCONV2}

SHELL_SCHEMA_V1 = "ursula/shell/v1"
SHELL_FORMAT_URSHELL1 = "URSHELL1"


# ---------------------------------------------------------------------------
# Pure-NumPy / Stdlib URSLORA1 Binary Container & Payload Budget Helpers
# ---------------------------------------------------------------------------
@dataclass
class LoRAAdapterRecord:
    """Single FP16 LoRA adapter record for a VOXVOC02 ConvNeXt linear layer."""

    block_idx: int
    layer_id: int  # 0 = pwconv1, 1 = pwconv2
    in_features: int
    out_features: int
    lora_a: np.ndarray  # [rank, in_features] float16
    lora_b: np.ndarray  # [out_features, rank] float16

    @property
    def layer_name(self) -> str:
        return LAYER_ID_TO_NAME.get(self.layer_id, f"layer_{self.layer_id}")


def compute_lora_param_count(
    n_blocks: int = VOCOS_N_BLOCKS,
    dim: int = VOCOS_DIM,
    hidden_dim: int = VOCOS_HIDDEN_DIM,
    rank: int = 16,
    layers_per_block: int = 2,
) -> int:
    """Exact trainable parameter count across ConvNeXt pwconv1/pwconv2 LoRA adapters."""
    # Each pwconv1 (dim -> hidden_dim) or pwconv2 (hidden_dim -> dim) has rank * (dim + hidden_dim) params.
    return int(n_blocks) * int(layers_per_block) * (int(dim) + int(hidden_dim)) * int(rank)


def compute_urslora1_size_bytes(
    n_blocks: int = VOCOS_N_BLOCKS,
    dim: int = VOCOS_DIM,
    hidden_dim: int = VOCOS_HIDDEN_DIM,
    rank: int = 16,
    layers_per_block: int = 2,
) -> int:
    """Exact byte size of an uncompressed URSLORA1 FP16 binary container."""
    n_adapters = int(n_blocks) * int(layers_per_block)
    n_params = compute_lora_param_count(n_blocks, dim, hidden_dim, rank, layers_per_block)
    return URSLORA1_HEADER_SIZE + n_adapters * URSLORA1_RECORD_SIZE + n_params * 2 + URSLORA1_FOOTER_SIZE


def pack_urslora1_bytes(
    records: Sequence[LoRAAdapterRecord],
    rank: int,
    alpha: float,
    dim: int = VOCOS_DIM,
    hidden_dim: int = VOCOS_HIDDEN_DIM,
    n_blocks: int = VOCOS_N_BLOCKS,
    flags: int = 0,
) -> bytes:
    """Pack FP16 LoRA adapter records into a self-verifying `URSLORA1` binary blob."""
    if rank <= 0:
        raise ValueError(f"rank must be > 0, got {rank}")
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {alpha}")

    chunks: List[bytes] = []
    header = struct.pack(
        URSLORA1_HEADER_FMT,
        URSLORA1_MAGIC,
        URSLORA1_VERSION,
        int(rank),
        float(alpha),
        int(dim),
        int(hidden_dim),
        int(n_blocks),
        len(records),
        int(flags),
    )
    chunks.append(header)

    for rec in records:
        a = np.ascontiguousarray(rec.lora_a, dtype="<f2")
        b = np.ascontiguousarray(rec.lora_b, dtype="<f2")
        if a.shape != (rank, rec.in_features):
            raise ValueError(
                f"block {rec.block_idx} {rec.layer_name} A shape {a.shape} != {(rank, rec.in_features)}"
            )
        if b.shape != (rec.out_features, rank):
            raise ValueError(
                f"block {rec.block_idx} {rec.layer_name} B shape {b.shape} != {(rec.out_features, rank)}"
            )
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError(f"non-finite LoRA weight in block {rec.block_idx} {rec.layer_name}")
        chunks.append(
            struct.pack(
                URSLORA1_RECORD_FMT,
                int(rec.block_idx),
                int(rec.layer_id),
                int(rec.in_features),
                int(rec.out_features),
            )
        )
        chunks.append(a.tobytes())
        chunks.append(b.tobytes())

    body = b"".join(chunks)
    digest = hashlib.sha256(body).digest()
    return body + digest


def unpack_urslora1_bytes(data: bytes) -> Tuple[Dict[str, Any], List[LoRAAdapterRecord]]:
    """Unpack and SHA-256 verify a `URSLORA1` binary blob into metadata + adapter records."""
    min_len = URSLORA1_HEADER_SIZE + URSLORA1_FOOTER_SIZE
    if len(data) < min_len:
        raise ValueError(f"URSLORA1 payload too short: {len(data)} < {min_len}")

    body = data[:-URSLORA1_FOOTER_SIZE]
    expected_digest = data[-URSLORA1_FOOTER_SIZE:]
    actual_digest = hashlib.sha256(body).digest()
    if actual_digest != expected_digest:
        raise ValueError("URSLORA1 SHA-256 integrity mismatch")

    magic, version, rank, alpha, dim, hidden_dim, n_blocks, n_adapters, flags = struct.unpack_from(
        URSLORA1_HEADER_FMT, body, 0
    )
    if magic != URSLORA1_MAGIC:
        raise ValueError(f"invalid URSLORA1 magic: {magic!r}")
    if version != URSLORA1_VERSION:
        raise ValueError(f"unsupported URSLORA1 version: {version}")
    if rank == 0:
        raise ValueError("invalid URSLORA1 rank == 0")

    cur = URSLORA1_HEADER_SIZE
    records: List[LoRAAdapterRecord] = []
    for _ in range(n_adapters):
        if cur + URSLORA1_RECORD_SIZE > len(body):
            raise ValueError("truncated URSLORA1 record header")
        block_idx, layer_id, in_features, out_features = struct.unpack_from(URSLORA1_RECORD_FMT, body, cur)
        cur += URSLORA1_RECORD_SIZE
        n_a = rank * in_features
        n_b = out_features * rank
        need = (n_a + n_b) * 2
        if cur + need > len(body):
            raise ValueError("truncated URSLORA1 tensor payload")
        a = np.frombuffer(body, dtype="<f2", count=n_a, offset=cur).reshape(rank, in_features).copy()
        cur += n_a * 2
        b = np.frombuffer(body, dtype="<f2", count=n_b, offset=cur).reshape(out_features, rank).copy()
        cur += n_b * 2
        records.append(
            LoRAAdapterRecord(
                block_idx=block_idx,
                layer_id=layer_id,
                in_features=in_features,
                out_features=out_features,
                lora_a=a,
                lora_b=b,
            )
        )

    if cur != len(body):
        raise ValueError(f"trailing bytes in URSLORA1 payload: {len(body) - cur}")

    meta = {
        "magic": magic.decode("ascii"),
        "version": version,
        "rank": rank,
        "alpha": float(alpha),
        "dim": dim,
        "hidden_dim": hidden_dim,
        "n_blocks": n_blocks,
        "n_adapters": n_adapters,
        "flags": flags,
        "sha256": actual_digest.hex(),
        "size_bytes": len(data),
    }
    return meta, records


# ---------------------------------------------------------------------------
# Exact Rust-Compatible Canonical JSON & URSHELL1 SHA-256 Sealing
# (Matches `crates/ursula-engine/src/json.rs` & `shell.rs` byte-for-byte!)
# ---------------------------------------------------------------------------
def _rust_escape_string(s: str) -> str:
    out = ['"']
    for ch in s:
        code = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif code == 0x08:
            out.append("\\b")
        elif code == 0x0C:
            out.append("\\f")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20:
            out.append(f"\\u00{code:02x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _rust_format_number(n: int | float) -> str:
    if isinstance(n, bool):
        return "true" if n else "false"
    if isinstance(n, int):
        return str(n)
    f = float(n)
    if not math.isfinite(f):
        return "null"
    if f == 0.0:
        return "0"
    if f.is_integer() and abs(f) <= 9_007_199_254_740_992.0:
        return str(int(f))
    return repr(f)


def rust_json_dumps(value: Any, indent: Optional[int] = None, _level: int = 0) -> str:
    """Deterministic sorted-key JSON serializer matching `crates/ursula-engine/src/json.rs`."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _rust_format_number(value)
    if isinstance(value, str):
        return _rust_escape_string(value)
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        if indent is None:
            return "[" + ",".join(rust_json_dumps(v, None, _level + 1) for v in value) + "]"
        pad_in = " " * ((_level + 1) * indent)
        pad_out = " " * (_level * indent)
        inner = ",\n".join(pad_in + rust_json_dumps(v, indent, _level + 1) for v in value)
        return f"[\n{inner}\n{pad_out}]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = sorted(value.items(), key=lambda kv: kv[0])
        if indent is None:
            return (
                "{"
                + ",".join(
                    f"{_rust_escape_string(k)}:{rust_json_dumps(v, None, _level + 1)}"
                    for k, v in items
                )
                + "}"
            )
        pad_in = " " * ((_level + 1) * indent)
        pad_out = " " * (_level * indent)
        inner = ",\n".join(
            f"{pad_in}{_rust_escape_string(k)}: {rust_json_dumps(v, indent, _level + 1)}"
            for k, v in items
        )
        return f"{{\n{inner}\n{pad_out}}}"
    raise TypeError(f"Unsupported JSON value type: {type(value)!r}")


def compute_urshell_integrity_sha256(shell_obj: Dict[str, Any]) -> str:
    """Compute exact `URSHELL1` canonical SHA-256 (all root keys except `integrity_sha256`)."""
    payload = {k: v for k, v in shell_obj.items() if k != "integrity_sha256"}
    canonical = rust_json_dumps(payload, indent=None)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def encode_urslora1_block_entry(lora_bytes: bytes) -> str:
    """Encode a verified `URSLORA1` binary blob into a self-describing `lora_blocks` string."""
    meta, _ = unpack_urslora1_bytes(lora_bytes)
    b64 = base64.b64encode(lora_bytes).decode("ascii")
    return f"urslora1:r{meta['rank']}:a{meta['alpha']:g}:sha256:{meta['sha256'][:16]}:b64:{b64}"


def decode_urslora1_block_entry(entry: str) -> bytes:
    """Decode and SHA-256 verify a `URSLORA1` entry from `URSHELL1.lora_blocks`."""
    marker = ":b64:"
    if not entry.startswith("urslora1:") or marker not in entry:
        raise ValueError("not an embedded urslora1 base64 block entry")
    b64_part = entry.split(marker, 1)[1]
    raw = base64.b64decode(b64_part.encode("ascii"), validate=True)
    # Verify internal URSLORA1 SHA-256
    unpack_urslora1_bytes(raw)
    return raw


def attach_lora_to_urshell(
    shell_path: Path,
    lora_bytes: bytes,
    out_shell_path: Optional[Path] = None,
    replace_existing: bool = True,
) -> Dict[str, Any]:
    """Attach a `URSLORA1` base64 block to an existing `URSHELL1` `.shell` and reseal SHA-256."""
    raw_text = shell_path.read_text(encoding="utf-8")
    shell_obj = json.loads(raw_text)
    if not isinstance(shell_obj, dict):
        raise ValueError("URSHELL1 root must be a JSON object")
    if shell_obj.get("schema") != SHELL_SCHEMA_V1 or shell_obj.get("format") != SHELL_FORMAT_URSHELL1:
        raise ValueError(
            f"unsupported shell schema/format: {shell_obj.get('schema')!r} / {shell_obj.get('format')!r}"
        )

    existing_sha = shell_obj.get("integrity_sha256")
    computed_before = compute_urshell_integrity_sha256(shell_obj)
    if existing_sha != computed_before:
        raise ValueError(
            f"input shell integrity_sha256 mismatch: expected {existing_sha}, computed {computed_before}"
        )

    entry = encode_urslora1_block_entry(lora_bytes)
    blocks = list(shell_obj.get("lora_blocks") or [])
    if replace_existing:
        blocks = [b for b in blocks if not (isinstance(b, str) and b.startswith("urslora1:"))]
    blocks.append(entry)
    shell_obj["lora_blocks"] = blocks

    new_sha = compute_urshell_integrity_sha256(shell_obj)
    shell_obj["integrity_sha256"] = new_sha

    dst = out_shell_path if out_shell_path is not None else shell_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(rust_json_dumps(shell_obj, indent=2) + "\n", encoding="utf-8")
    return {
        "shell_path": str(dst),
        "integrity_sha256": new_sha,
        "lora_blocks_count": len(blocks),
        "lora_bytes": len(lora_bytes),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy / Stdlib Audio & F0 Helpers (Zero Hard `soundfile` Dependency)
# ---------------------------------------------------------------------------
def _resample_linear_np(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(wav) == 0:
        return wav.astype(np.float32, copy=False)
    n_out = max(1, int(round(len(wav) * float(target_sr) / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, len(wav), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    return np.interp(x_new, x_old, wav.astype(np.float64)).astype(np.float32)


def load_wav_48k_mono(path: Path) -> Tuple[np.ndarray, int]:
    """Load WAV (mono or stereo) as float32 at 48 kHz using `soundfile` or stdlib `wave`."""
    if sf is not None:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        wav = np.asarray(wav, dtype=np.float32)
    else:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        if sw == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            vals = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
            data = vals.astype(np.float32) / 8388608.0
        elif sw == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width {sw} bytes in {path}")
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)
        wav = data.astype(np.float32)

    if sr != SAMPLE_RATE:
        wav = _resample_linear_np(wav, sr, SAMPLE_RATE)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 0.999:
        wav = wav * (0.99 / peak)
    return wav, sr


def extract_f0_yin_fast(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop: int = HOP_LENGTH,
    win: int = 2048,
    fmin: float = 55.0,
    fmax: float = 1200.0,
    threshold: float = 0.15,
) -> np.ndarray:
    """FFT-accelerated YIN pitch tracker matching `train_vocos_v2_colab.py`."""
    n_frames = len(wav) // hop
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    tau_min = max(2, int(sr / fmax))
    half_len = win // 2
    tau_max = min(half_len - 2, int(sr / fmin))
    b_len = half_len + tau_max + 2
    pad = b_len // 2
    x = np.pad(wav.astype(np.float32), (pad, pad), mode="constant")
    n_fft = 1 << int(math.ceil(math.log2(half_len + b_len)))
    taus = np.arange(0, tau_max + 2)
    f0_out = np.zeros(n_frames, dtype=np.float32)

    for t in range(n_frames):
        s0 = t * hop
        b = x[s0 : s0 + b_len]
        if len(b) < b_len:
            continue
        a = b[:half_len]
        e0 = float(np.dot(a, a))
        if e0 < 1e-5 * half_len:
            continue
        fa = np.fft.rfft(a, n=n_fft)
        fb = np.fft.rfft(b, n=n_fft)
        r_ab = np.fft.irfft(np.conj(fa) * fb, n=n_fft)[: tau_max + 2]
        csum = np.concatenate(([0.0], np.cumsum(b.astype(np.float64) ** 2)))
        e1 = csum[taus + half_len] - csum[taus]
        d = np.maximum(0.0, e0 + e1 - 2.0 * r_ab)
        d[0] = 0.0
        cmndf = np.ones_like(d)
        run_sum = np.cumsum(d[1:])
        cmndf[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(run_sum, 1e-12)

        sub = cmndf[tau_min : tau_max + 1]
        hits = np.where(sub < threshold)[0]
        if len(hits) > 0:
            tau = int(hits[0]) + tau_min
            while tau + 1 <= tau_max and cmndf[tau + 1] < cmndf[tau]:
                tau += 1
        else:
            tau = int(np.argmin(sub)) + tau_min
            if cmndf[tau] > 0.42:
                continue

        if 1 <= tau < len(cmndf) - 1:
            y0, y1, y2 = float(cmndf[tau - 1]), float(cmndf[tau]), float(cmndf[tau + 1])
            den = y0 - 2.0 * y1 + y2
            tau_f = tau + 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else float(tau)
        else:
            tau_f = float(tau)
        hz = sr / max(tau_f, 1.0)
        if fmin <= hz <= fmax:
            f0_out[t] = float(hz)
    return f0_out


def build_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    m_min = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m_max = 2595.0 * math.log10(1.0 + fmax / 700.0)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fr = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        lower = (fft_freqs - fl) / (fc - fl)
        upper = (fr - fft_freqs) / (fr - fc)
        fb[m] = np.maximum(0.0, np.minimum(lower, upper)) * (2.0 / (fr - fl))
    return fb.astype(np.float32)


# ---------------------------------------------------------------------------
# PyTorch VOXVOC02 + Rank-16 LoRALinear + Losses (MPS / CUDA / CPU)
# ---------------------------------------------------------------------------
def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for VOXVOC02 LoRA training (install `torch`).")


def select_device(preferred: str = "auto") -> "torch.device":
    """Auto-select Apple Silicon MPS -> CUDA -> CPU (or honor explicit override)."""
    _require_torch()
    pref = preferred.strip().lower()
    if pref == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if pref == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Requested device 'mps' is not available on this host")
        return torch.device("mps")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device 'cuda' is not available on this host")
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device {preferred!r}; expected 'auto', 'mps', 'cuda', or 'cpu'")


if torch is not None:

    def _safe_stft(
        x: torch.Tensor,
        n_fft: int,
        hop_length: int,
        win_length: int,
        window: torch.Tensor,
        center: bool = True,
    ) -> torch.Tensor:
        """MPS-safe complex STFT helper (runs natively on CUDA/CPU; falls back cleanly if MPS complex STFT fails)."""
        try:
            return torch.stft(
                x,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=center,
                return_complex=True,
            )
        except (NotImplementedError, RuntimeError):
            out = torch.stft(
                x.cpu(),
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window.cpu(),
                center=center,
                return_complex=True,
            )
            return out.to(x.device)

    class MelSpectrogram48k(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mel_basis", torch.from_numpy(build_mel_filterbank()), persistent=False)
            self.register_buffer(
                "hann_window", torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float32), persistent=False
            )

        def forward(self, wav: torch.Tensor, safe_grad: bool = True) -> torch.Tensor:
            if wav.ndim == 3:
                wav = wav.squeeze(1)
            elif wav.ndim == 1:
                wav = wav.unsqueeze(0)
            y_pad = F.pad(wav.unsqueeze(1), (STFT_PAD, STFT_PAD), mode="reflect").squeeze(1)
            stft = _safe_stft(y_pad, N_FFT, HOP_LENGTH, WIN_LENGTH, self.hann_window, center=False)
            if safe_grad:
                mag = torch.sqrt(stft.real.square() + stft.imag.square() + 1e-12)
            else:
                mag = torch.abs(stft)
            mel = torch.matmul(self.mel_basis, mag)
            return torch.log(torch.clamp(mel, min=LOG_CLAMP_MIN))

    def raised_cosine_coverage_mask(
        freqs_hz: torch.Tensor, f_cov: torch.Tensor, fade_hz: float = DEFAULT_COVERAGE_FADE_HZ
    ) -> torch.Tensor:
        f = freqs_hz.view(1, -1, 1)
        f_lo = f_cov - fade_hz
        t = torch.clamp((f_cov - f) / max(fade_hz, 1.0), 0.0, 1.0)
        mask = 0.5 - 0.5 * torch.cos(math.pi * t)
        mask = torch.where(f >= f_cov, torch.zeros_like(mask), mask)
        mask = torch.where(f <= f_lo, torch.ones_like(mask), mask)
        mask = torch.where(f_cov <= 0.0, torch.zeros_like(mask), mask)
        return mask

    class CarrierGenV2(nn.Module):
        def __init__(
            self,
            num_harmonics: int = 256,
            flags: int = FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
        ) -> None:
            super().__init__()
            self.num_harmonics = int(num_harmonics)
            self.flags = int(flags)
            self.register_buffer(
                "hann_window", torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float32), persistent=False
            )
            inv_sqrt = 1.0 / torch.sqrt(torch.arange(1, self.num_harmonics + 1, dtype=torch.float32))
            self.register_buffer("inv_sqrt_h", inv_sqrt, persistent=False)
            self.register_buffer("h_idx", torch.arange(1, self.num_harmonics + 1, dtype=torch.float32), persistent=False)
            freqs = torch.linspace(0.0, SAMPLE_RATE / 2.0, VOCOS_N_BINS, dtype=torch.float32)
            self.register_buffer("bin_freqs", freqs, persistent=False)

        @torch.no_grad()
        def _harmonic_wave_exact(self, f0_hz: torch.Tensor) -> torch.Tensor:
            B, T = f0_hz.shape
            L = T * HOP_LENGTH
            device = f0_hz.device
            f0_up = F.interpolate(f0_hz.unsqueeze(1).float(), size=L, mode="linear", align_corners=False).squeeze(1)
            # MPS does not support float64; accumulate phase in float64 on CPU if on MPS.
            if device.type == "mps":
                cycles = torch.cumsum(f0_up.cpu().to(torch.float64) / float(SAMPLE_RATE), dim=1)
                phi = (2.0 * math.pi * (cycles % 1.0)).to(torch.float32).to(device)
            else:
                cycles = torch.cumsum(f0_up.to(torch.float64) / float(SAMPLE_RATE), dim=1)
                phi = (2.0 * math.pi * (cycles % 1.0)).to(torch.float32)
            voiced = (f0_up > 40.0).to(torch.float32)

            out = torch.zeros((B, L), device=device, dtype=torch.float32)
            block = 32
            for h0 in range(0, self.num_harmonics, block):
                h1 = min(self.num_harmonics, h0 + block)
                h_vec = self.h_idx[h0:h1].view(1, 1, -1)
                amp_vec = self.inv_sqrt_h[h0:h1].view(1, 1, -1)
                f_h = f0_up.unsqueeze(-1) * h_vec
                mask = (f_h < NYQUIST_GUARD_HZ).to(torch.float32)
                out += (torch.sin(phi.unsqueeze(-1) * h_vec) * (amp_vec * mask)).sum(dim=-1)
            return out * voiced

        def _stft_unit_phasor(self, x: torch.Tensor, leakage_floor_ratio: Optional[float]) -> torch.Tensor:
            y_pad = F.pad(x.unsqueeze(1), (STFT_PAD, STFT_PAD), mode="reflect").squeeze(1)
            S = _safe_stft(y_pad, N_FFT, HOP_LENGTH, WIN_LENGTH, self.hann_window, center=False)
            mag = torch.sqrt(S.real.square() + S.imag.square() + 1e-12)
            if leakage_floor_ratio is not None:
                max_mag = mag.amax(dim=1, keepdim=True)
                floor = torch.clamp(max_mag * leakage_floor_ratio, min=1e-6)
            else:
                floor = 1e-6
            return S / (mag + floor)

        @torch.no_grad()
        def forward(self, f0_hz: torch.Tensor, seed: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
            B, T = f0_hz.shape
            L = T * HOP_LENGTH
            s_harm = self._harmonic_wave_exact(f0_hz)
            if seed is not None:
                g = torch.Generator(device="cpu")
                g.manual_seed(int(seed))
                s_noise = torch.randn((B, L), generator=g, dtype=torch.float32).to(f0_hz.device)
            else:
                s_noise = torch.randn((B, L), device=f0_hz.device, dtype=torch.float32)
            use_leak_floor = (self.flags & FLAG_CARRIER_COVERAGE_MASK) != 0
            u_harm = self._stft_unit_phasor(s_harm, HARMONIC_LEAKAGE_FLOOR_RATIO if use_leak_floor else None)
            u_noise = self._stft_unit_phasor(s_noise, None)
            return u_harm, u_noise

    class ConvNeXtBlock1d(nn.Module):
        def __init__(self, dim: int, hidden_dim: int, dw_kernel: int = 7, layer_scale_init: float = 1e-2) -> None:
            super().__init__()
            self.dwconv = nn.Conv1d(dim, dim, kernel_size=dw_kernel, padding=dw_kernel // 2, groups=dim)
            self.norm = nn.LayerNorm(dim, eps=VOCOS_LN_EPS)
            self.pwconv1: nn.Module = nn.Linear(dim, hidden_dim)
            self.pwconv2: nn.Module = nn.Linear(hidden_dim, dim)
            self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            residual = x
            x = self.dwconv(x)
            x = x.transpose(1, 2)
            x = self.norm(x)
            x = self.pwconv1(x)
            x = F.gelu(x, approximate="tanh")
            x = self.pwconv2(x)
            x = self.gamma * x
            x = x.transpose(1, 2)
            return residual + x

    class VocosHNMV2(nn.Module):
        """VOXVOC02-compatible 48 kHz HNM-Vocos generator (byte-exact with Rust `vocos.rs`)."""

        def __init__(
            self,
            n_mels: int = N_MELS,
            dim: int = VOCOS_DIM,
            hidden_dim: int = VOCOS_HIDDEN_DIM,
            n_blocks: int = VOCOS_N_BLOCKS,
            dw_kernel: int = VOCOS_DW_KERNEL,
            embed_kernel: int = VOCOS_EMBED_KERNEL,
            num_harmonics: int = 256,
            flags: int = FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
        ) -> None:
            super().__init__()
            self.n_mels = n_mels
            self.dim = dim
            self.hidden_dim = hidden_dim
            self.n_blocks = n_blocks
            self.dw_kernel = dw_kernel
            self.embed_kernel = embed_kernel
            self.num_harmonics = num_harmonics
            self.flags = flags

            self.register_buffer("mel_mean", torch.zeros(n_mels, dtype=torch.float32))
            self.register_buffer("mel_std", torch.ones(n_mels, dtype=torch.float32))
            self.register_buffer(
                "hann_window", torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float32), persistent=False
            )
            self.carrier = CarrierGenV2(num_harmonics=num_harmonics, flags=flags)

            self.embed_conv = nn.Conv1d(VOCOS_IN_CH, dim, kernel_size=embed_kernel, padding=embed_kernel // 2)
            self.embed_norm = nn.LayerNorm(dim, eps=VOCOS_LN_EPS)
            self.blocks = nn.ModuleList([ConvNeXtBlock1d(dim, hidden_dim, dw_kernel) for _ in range(n_blocks)])
            self.final_norm = nn.LayerNorm(dim, eps=VOCOS_LN_EPS)
            self.head = nn.Linear(dim, VOCOS_OUT_CH)

        def forward(self, mel: torch.Tensor, f0_hz: torch.Tensor, seed: Optional[int] = None) -> torch.Tensor:
            B, _, T = mel.shape
            mel_norm = (mel - self.mel_mean.view(1, -1, 1)) / self.mel_std.view(1, -1, 1).clamp(min=1e-4)
            uv = (f0_hz > 40.0).to(mel.dtype)
            log2_f0 = torch.where(
                f0_hz > 40.0,
                torch.log2(f0_hz.clamp(min=20.0) / 220.0).clamp(-3.0, 3.0),
                torch.zeros_like(f0_hz),
            )
            x = torch.cat([mel_norm, log2_f0.unsqueeze(1), uv.unsqueeze(1)], dim=1)
            x = self.embed_conv(x)
            x = self.embed_norm(x.transpose(1, 2)).transpose(1, 2)
            for blk in self.blocks:
                x = blk(x)
            x = self.final_norm(x.transpose(1, 2))
            head_out = self.head(x).transpose(1, 2)  # [B, 2052, T]

            log_mag, mix_logit, p_re, p_im = torch.chunk(head_out.float(), 4, dim=1)
            mag = torch.exp(log_mag.clamp(-11.5, 5.0))
            uv_f = uv.float().unsqueeze(1)
            alpha = torch.sigmoid(mix_logit) * uv_f

            inv_p = torch.rsqrt(p_re.square() + p_im.square() + 1e-8)
            p_vt = torch.complex(p_re * inv_p, p_im * inv_p)

            u_harm, u_noise = self.carrier(f0_hz.float(), seed=seed)
            uh_rot = u_harm * p_vt

            if (self.flags & FLAG_NOISE_RESIDUAL_WEIGHT) != 0:
                f_cov = torch.where(
                    uv_f > 0.0,
                    torch.clamp(float(self.num_harmonics) * f0_hz.float().unsqueeze(1), max=NYQUIST_GUARD_HZ),
                    torch.zeros_like(uv_f),
                )
                mask = raised_cosine_coverage_mask(self.carrier.bin_freqs, f_cov, DEFAULT_COVERAGE_FADE_HZ)
                a_eff = alpha * mask
            else:
                a_eff = alpha

            w_h = torch.sqrt(a_eff + 1e-8)
            w_n = torch.sqrt(1.0 - a_eff + 1e-8)
            Z = mag * (w_h * uh_rot + w_n * u_noise)
            bin_idx = torch.arange(VOCOS_N_BINS, device=Z.device).view(1, -1, 1)
            Z = torch.complex(Z.real, Z.imag.masked_fill(bin_idx.eq(0) | bin_idx.eq(N_FFT // 2), 0.0))

            frames = torch.fft.irfft(Z, n=N_FFT, dim=1) * self.hann_window.view(1, -1, 1)
            L = T * HOP_LENGTH
            pad_L = L + 2 * STFT_PAD
            wav_pad = F.fold(
                frames, output_size=(1, pad_L), kernel_size=(1, N_FFT), stride=(1, HOP_LENGTH)
            ).squeeze(1).squeeze(1)
            win_sq = self.hann_window.square().view(1, N_FFT, 1).expand(B, N_FFT, T)
            env = F.fold(
                win_sq, output_size=(1, pad_L), kernel_size=(1, N_FFT), stride=(1, HOP_LENGTH)
            ).squeeze(1).squeeze(1)
            return (wav_pad[:, STFT_PAD : STFT_PAD + L] / env[:, STFT_PAD : STFT_PAD + L].clamp(min=1e-8)).clamp(
                -0.999, 0.999
            )

    def load_voxvoc_bin(
        bin_path: Path,
        override_n_harmonics: Optional[int] = None,
        override_flags: Optional[int] = None,
    ) -> VocosHNMV2:
        data = bin_path.read_bytes()
        hdr = struct.unpack_from("<8s14I", data, 0)
        magic = hdr[0]
        if magic not in (VOXVOC01_MAGIC, VOXVOC02_MAGIC):
            raise ValueError(f"Bad VOXVOC magic: {magic!r}")
        n_mels, dim, hidden_dim, n_blocks, dw_k, emb_k, n_fft, hop, sr, n_harm, in_ch, out_ch, flags, _ = hdr[1:]
        if (n_fft, hop, sr, in_ch, out_ch) != (N_FFT, HOP_LENGTH, SAMPLE_RATE, VOCOS_IN_CH, VOCOS_OUT_CH):
            raise ValueError("Incompatible VOXVOC STFT/channel contract")

        m = VocosHNMV2(
            n_mels=n_mels,
            dim=dim,
            hidden_dim=hidden_dim,
            n_blocks=n_blocks,
            dw_kernel=dw_k,
            embed_kernel=emb_k,
            num_harmonics=override_n_harmonics if override_n_harmonics is not None else n_harm,
            flags=override_flags if override_flags is not None else flags,
        )
        cur = 64

        def _r16(shape: Tuple[int, ...]) -> torch.Tensor:
            nonlocal cur
            n = int(np.prod(shape))
            arr = np.frombuffer(data, dtype="<f2", count=n, offset=cur).astype(np.float32).copy()
            cur += n * 2
            return torch.from_numpy(arr.reshape(shape))

        def _r32(shape: Tuple[int, ...]) -> torch.Tensor:
            nonlocal cur
            n = int(np.prod(shape))
            arr = np.frombuffer(data, dtype="<f4", count=n, offset=cur).copy()
            cur += n * 4
            return torch.from_numpy(arr.reshape(shape))

        with torch.no_grad():
            m.mel_mean.copy_(_r32((n_mels,)))
            m.mel_std.copy_(_r32((n_mels,)))
            m.embed_conv.weight.copy_(_r16((dim, in_ch, emb_k)))
            m.embed_conv.bias.copy_(_r32((dim,)))
            m.embed_norm.weight.copy_(_r32((dim,)))
            m.embed_norm.bias.copy_(_r32((dim,)))
            for blk in m.blocks:
                blk.dwconv.weight.copy_(_r16((dim, 1, dw_k)))
                blk.dwconv.bias.copy_(_r32((dim,)))
                blk.norm.weight.copy_(_r32((dim,)))
                blk.norm.bias.copy_(_r32((dim,)))
                assert isinstance(blk.pwconv1, nn.Linear) and isinstance(blk.pwconv2, nn.Linear)
                blk.pwconv1.weight.copy_(_r16((hidden_dim, dim)))
                blk.pwconv1.bias.copy_(_r32((hidden_dim,)))
                blk.pwconv2.weight.copy_(_r16((dim, hidden_dim)))
                blk.pwconv2.bias.copy_(_r32((dim,)))
                blk.gamma.copy_(_r32((dim,)))
            m.final_norm.weight.copy_(_r32((dim,)))
            m.final_norm.bias.copy_(_r32((dim,)))
            m.head.weight.copy_(_r16((out_ch, dim)))
            m.head.bias.copy_(_r32((out_ch,)))
        if cur != len(data):
            raise ValueError(f"Trailing bytes in VOXVOC binary: {cur} != {len(data)}")
        return m

    # -----------------------------------------------------------------------
    # LoRALinear Wrapper Over Frozen VOXVOC02 ConvNeXt pw1 / pw2
    # -----------------------------------------------------------------------
    class LoRALinear(nn.Module):
        """Rank-r LoRA adapter wrapping a frozen `nn.Linear` with bit-exact zero-init parity."""

        def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0) -> None:
            super().__init__()
            if rank <= 0:
                raise ValueError(f"LoRA rank must be > 0, got {rank}")
            if not math.isfinite(alpha) or alpha <= 0.0:
                raise ValueError(f"LoRA alpha must be finite and > 0, got {alpha}")
            self.base = base
            self.in_features = int(base.in_features)
            self.out_features = int(base.out_features)
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(self.rank)

            # Freeze 100% of base weights.
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)

            device = base.weight.device
            dtype = base.weight.dtype
            self.lora_a = nn.Parameter(torch.empty((self.rank, self.in_features), device=device, dtype=dtype))
            self.lora_b = nn.Parameter(torch.zeros((self.out_features, self.rank), device=device, dtype=dtype))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
            return base_out + delta

        def export_fp16_pair(self) -> Tuple[np.ndarray, np.ndarray]:
            a_np = self.lora_a.detach().cpu().numpy().astype("<f2")
            b_np = self.lora_b.detach().cpu().numpy().astype("<f2")
            return a_np, b_np

        @torch.no_grad()
        def load_fp16_pair(self, lora_a: np.ndarray, lora_b: np.ndarray) -> None:
            self.lora_a.copy_(torch.from_numpy(lora_a.astype(np.float32)).to(self.lora_a.device, self.lora_a.dtype))
            self.lora_b.copy_(torch.from_numpy(lora_b.astype(np.float32)).to(self.lora_b.device, self.lora_b.dtype))

    def attach_lora_to_voxvoc02(
        model: VocosHNMV2,
        rank: int = 16,
        alpha: float = 16.0,
        block_indices: Optional[Sequence[int]] = None,
    ) -> List[Tuple[int, int, LoRALinear]]:
        """Freeze 100% of `VOXVOC02` base parameters and wrap ConvNeXt `pwconv1`/`pwconv2` with `LoRALinear`."""
        for p in model.parameters():
            p.requires_grad_(False)

        indices = list(range(len(model.blocks))) if block_indices is None else [int(i) for i in block_indices]
        adapters: List[Tuple[int, int, LoRALinear]] = []
        for idx in indices:
            if idx < 0 or idx >= len(model.blocks):
                raise IndexError(f"block_idx {idx} out of range [0, {len(model.blocks)})")
            blk = model.blocks[idx]
            if not isinstance(blk.pwconv1, nn.Linear) or not isinstance(blk.pwconv2, nn.Linear):
                raise RuntimeError(f"Block {idx} pwconv1/pwconv2 already wrapped or not nn.Linear")
            blk.pwconv1 = LoRALinear(blk.pwconv1, rank=rank, alpha=alpha)
            blk.pwconv2 = LoRALinear(blk.pwconv2, rank=rank, alpha=alpha)
            adapters.append((idx, LAYER_PWCONV1, blk.pwconv1))
            adapters.append((idx, LAYER_PWCONV2, blk.pwconv2))
        return adapters

    def extract_urslora1_records(model: VocosHNMV2) -> Tuple[int, float, List[LoRAAdapterRecord]]:
        """Extract FP16 `URSLORA1` records from all `LoRALinear` layers attached to `model`."""
        records: List[LoRAAdapterRecord] = []
        rank: Optional[int] = None
        alpha: Optional[float] = None
        for idx, blk in enumerate(model.blocks):
            for layer_id, mod in ((LAYER_PWCONV1, blk.pwconv1), (LAYER_PWCONV2, blk.pwconv2)):
                if isinstance(mod, LoRALinear):
                    if rank is None:
                        rank = mod.rank
                        alpha = mod.alpha
                    a_f16, b_f16 = mod.export_fp16_pair()
                    records.append(
                        LoRAAdapterRecord(
                            block_idx=idx,
                            layer_id=layer_id,
                            in_features=mod.in_features,
                            out_features=mod.out_features,
                            lora_a=a_f16,
                            lora_b=b_f16,
                        )
                    )
        if not records or rank is None or alpha is None:
            raise ValueError("No LoRALinear adapters attached to VocosHNMV2")
        return rank, alpha, records

    def export_urslora1(model: VocosHNMV2, out_path: Optional[Path] = None) -> bytes:
        """Pack attached `LoRALinear` weights into `URSLORA1` bytes and optionally write `.lora.bin`."""
        rank, alpha, records = extract_urslora1_records(model)
        blob = pack_urslora1_bytes(
            records=records,
            rank=rank,
            alpha=alpha,
            dim=model.dim,
            hidden_dim=model.hidden_dim,
            n_blocks=model.n_blocks,
        )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(blob)
        return blob

    def load_urslora1_into_model(model: VocosHNMV2, data: bytes) -> Dict[str, Any]:
        """Unpack `URSLORA1` bytes, attach `LoRALinear` if needed, and load FP16 weights."""
        meta, records = unpack_urslora1_bytes(data)
        needed_blocks = sorted({r.block_idx for r in records})
        # Check if already wrapped; if not, attach.
        if not any(isinstance(model.blocks[i].pwconv1, LoRALinear) for i in needed_blocks):
            attach_lora_to_voxvoc02(model, rank=meta["rank"], alpha=meta["alpha"], block_indices=needed_blocks)
        for rec in records:
            blk = model.blocks[rec.block_idx]
            mod = blk.pwconv1 if rec.layer_id == LAYER_PWCONV1 else blk.pwconv2
            if not isinstance(mod, LoRALinear):
                raise RuntimeError(f"Expected LoRALinear at block {rec.block_idx} {rec.layer_name}")
            mod.load_fp16_pair(rec.lora_a, rec.lora_b)
        return meta

    # -----------------------------------------------------------------------
    # Losses: Phase-Aware MR-STFT + ECHOGRAM InterHarmonicVoidLoss (E_ih)
    # -----------------------------------------------------------------------
    class PhaseAwareMRSTFTLoss(nn.Module):
        def __init__(self, ffts: Tuple[int, ...] = (256, 512, 1024, 2048, 4096)) -> None:
            super().__init__()
            self.ffts = ffts
            for n in ffts:
                self.register_buffer(f"win_{n}", torch.hann_window(n, periodic=True), persistent=False)

        def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            l_mag = y_hat.new_tensor(0.0)
            l_cplx = y_hat.new_tensor(0.0)
            l_phase = y_hat.new_tensor(0.0)
            for n in self.ffts:
                hop = max(64, n // 4)
                w = getattr(self, f"win_{n}")
                Sr = _safe_stft(y, n, hop, n, w, center=True)
                Sf = _safe_stft(y_hat, n, hop, n, w, center=True)
                mag_r = torch.sqrt(Sr.real.square() + Sr.imag.square() + 1e-10)
                mag_f = torch.sqrt(Sf.real.square() + Sf.imag.square() + 1e-10)

                sc = torch.norm(mag_r - mag_f, p="fro", dim=(-2, -1)) / torch.norm(
                    mag_r, p="fro", dim=(-2, -1)
                ).clamp(min=1e-6)
                log_l1 = F.l1_loss(torch.log(mag_r.clamp(min=1e-5)), torch.log(mag_f.clamp(min=1e-5)))
                l_mag = l_mag + sc.mean() + log_l1

                c_r = torch.pow(mag_r.clamp(min=1e-7), -0.7)
                c_f = torch.pow(mag_f.clamp(min=1e-7), -0.7)
                l_cplx = l_cplx + F.l1_loss(Sr.real * c_r, Sf.real * c_f) + F.l1_loss(Sr.imag * c_r, Sf.imag * c_f)

                if Sr.shape[-1] >= 2:
                    dr = Sr[..., 1:] * torch.conj(Sr[..., :-1])
                    df = Sf[..., 1:] * torch.conj(Sf[..., :-1])
                    dr_n = dr / torch.sqrt(dr.real.square() + dr.imag.square() + 1e-12)
                    df_n = df / torch.sqrt(df.real.square() + df.imag.square() + 1e-12)
                    cos_sim = (dr_n.real * df_n.real + dr_n.imag * df_n.imag).clamp(-1.0, 1.0)
                    wt = torch.clamp(torch.log1p(mag_r[..., 1:] * 50.0), min=0.0)
                    l_phase = l_phase + ((1.0 - cos_sim) * wt).sum() / wt.sum().clamp(min=1e-6)

            inv_n = 1.0 / len(self.ffts)
            return l_mag * inv_n, l_cplx * inv_n, l_phase * inv_n

    class InterHarmonicVoidLoss(nn.Module):
        """Differentiable ECHOGRAM Channel-1 (`E_ih`) loss matching `train_vocos_v2_omni_echogram.py`."""

        def __init__(
            self,
            sample_rate: int = SAMPLE_RATE,
            n_fft: int = N_FFT,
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
            piri_flank_mask = (((freqs >= 3000.0) & (freqs < 4300.0)) | ((freqs > 5200.0) & (freqs <= 6800.0))).to(
                torch.float32
            )
            log2_freqs = torch.log2(freqs.clamp(min=1.0))

            self.register_buffer("window", torch.hann_window(n_fft, dtype=torch.float32), persistent=False)
            self.register_buffer("freqs", freqs.view(1, -1, 1), persistent=False)
            self.register_buffer("band_mask", band_mask.view(1, -1, 1), persistent=False)
            self.register_buffer("tilt_band_mask", tilt_band_mask.view(1, -1, 1), persistent=False)
            self.register_buffer("piri_dip_mask", piri_dip_mask.view(1, -1, 1), persistent=False)
            self.register_buffer("piri_flank_mask", piri_flank_mask.view(1, -1, 1), persistent=False)
            self.register_buffer("log2_freqs", log2_freqs.view(1, -1, 1), persistent=False)

        def build_void_mask(self, f0_hz: torch.Tensor, target_frames: int) -> torch.Tensor:
            f0 = f0_hz.float()
            if f0.ndim == 1:
                f0 = f0.unsqueeze(0)
            if f0.shape[-1] != target_frames:
                f0 = F.interpolate(f0.unsqueeze(1), size=target_frames, mode="nearest").squeeze(1)
            f0 = f0.unsqueeze(1)
            voiced = (f0 > self.voiced_f0_min).to(torch.float32)
            f0_safe = f0.clamp(min=self.voiced_f0_min)
            nearest_k = torch.round(self.freqs / f0_safe).clamp(min=1.0)
            dist_hz = (self.freqs - nearest_k * f0_safe).abs()
            half_width_hz = torch.minimum(
                torch.maximum(self.tooth_frac * f0_safe, torch.full_like(f0_safe, self.tooth_min_hz)),
                0.42 * f0_safe,
            )
            transition_hz = torch.maximum(0.04 * f0_safe, torch.full_like(f0_safe, 0.25 * self.df))
            notch = torch.sigmoid((dist_hz - half_width_hz) / transition_hz)
            above_f0 = (self.freqs >= 0.5 * f0_safe).to(torch.float32)
            return notch * self.band_mask * above_f0 * voiced

        def _spectral_flatness(self, power: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            w_sum = mask.sum(dim=1)
            valid = (w_sum > 4.0).to(torch.float32)
            w = mask / w_sum.unsqueeze(1).clamp(min=1e-6)
            log_gm = (w * torch.log(power + self.eps)).sum(dim=1)
            am = (w * power).sum(dim=1) + self.eps
            flat = torch.exp((log_gm - torch.log(am)).clamp(min=-30.0, max=0.0))
            return flat, valid

        def _spectral_tilt_db_per_oct(
            self, power: torch.Tensor, mask_tilt: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            w_sum = mask_tilt.sum(dim=1)
            valid = (w_sum > 6.0).to(torch.float32)
            w = mask_tilt / w_sum.unsqueeze(1).clamp(min=1e-6)
            y_db = (10.0 / math.log(10.0)) * torch.log(power + self.eps)
            x = self.log2_freqs
            dx = x - (w * x).sum(dim=1, keepdim=True)
            cov_xy = (w * dx * (y_db - (w * y_db).sum(dim=1, keepdim=True))).sum(dim=1)
            var_x = (w * dx.square()).sum(dim=1).clamp(min=1e-4)
            return cov_xy / var_x, valid

        def forward(self, y_hat: torch.Tensor, y_ref: torch.Tensor, f0_hz: torch.Tensor) -> torch.Tensor:
            yh = y_hat.float()
            yr = y_ref.float()
            n_min = min(yh.shape[-1], yr.shape[-1])
            yh, yr = yh[..., :n_min], yr[..., :n_min]

            stft_hat = _safe_stft(yh, self.n_fft, self.hop_length, self.n_fft, self.window, center=True)
            stft_ref = _safe_stft(yr, self.n_fft, self.hop_length, self.n_fft, self.window, center=True)
            p_hat = stft_hat.real.square() + stft_hat.imag.square()
            p_ref = stft_ref.real.square() + stft_ref.imag.square()

            mask = self.build_void_mask(f0_hz, p_hat.shape[-1]).detach()
            mask_total = mask.sum()
            if float(mask_total.item()) < 4.0:
                return yh.sum() * 0.0

            l_mag = (mask * (0.5 * torch.log(p_hat + self.eps) - 0.5 * torch.log(p_ref + self.eps)).abs()).sum() / mask_total.clamp(min=1.0)
            flat_hat, valid_f = self._spectral_flatness(p_hat, mask)
            flat_ref, _ = self._spectral_flatness(p_ref, mask)
            l_flat = ((flat_hat - flat_ref).abs() * valid_f).sum() / valid_f.sum().clamp(min=1.0)

            mask_tilt = mask * self.tilt_band_mask
            tilt_hat, valid_t = self._spectral_tilt_db_per_oct(p_hat, mask_tilt)
            tilt_ref, _ = self._spectral_tilt_db_per_oct(p_ref, mask_tilt)
            l_tilt = ((tilt_hat - tilt_ref).abs() * valid_t).sum() / valid_t.sum().clamp(min=1.0)

            dip_hat = 10.0 * torch.log10((p_hat * self.piri_dip_mask).sum(dim=1) / self.piri_dip_mask.sum().clamp(min=1.0) + self.eps)
            flk_hat = 10.0 * torch.log10((p_hat * self.piri_flank_mask).sum(dim=1) / self.piri_flank_mask.sum().clamp(min=1.0) + self.eps)
            dip_ref = 10.0 * torch.log10((p_ref * self.piri_dip_mask).sum(dim=1) / self.piri_dip_mask.sum().clamp(min=1.0) + self.eps)
            flk_ref = 10.0 * torch.log10((p_ref * self.piri_flank_mask).sum(dim=1) / self.piri_flank_mask.sum().clamp(min=1.0) + self.eps)
            l_piri = (((dip_hat - flk_hat) - (dip_ref - flk_ref)).abs() * valid_f).sum() / valid_f.sum().clamp(min=1.0)

            return self.mag_weight * l_mag + self.flat_weight * l_flat + self.tilt_weight * l_tilt + self.piriform_weight * l_piri


# ---------------------------------------------------------------------------
# Single-WAV / Directory Dataset & Training Loop
# ---------------------------------------------------------------------------
def collect_wav_clips(audio_paths: Sequence[Path], crop_frames: int = VOCOS_CROP_FRAMES) -> List[Dict[str, Any]]:
    """Collect 48 kHz mono WAVs (single WAV or directories) and extract YIN F0."""
    wav_files: List[Path] = []
    for p in audio_paths:
        if p.is_file() and p.suffix.lower() == ".wav":
            wav_files.append(p)
        elif p.is_dir():
            wav_files.extend(sorted(p.rglob("*.wav")))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in {[str(p) for p in audio_paths]}")

    crop_samples = crop_frames * HOP_LENGTH
    clips: List[Dict[str, Any]] = []
    for p in wav_files:
        wav, orig_sr = load_wav_48k_mono(p)
        if len(wav) < crop_samples:
            # Pad short single-WAV clips cleanly so even <0.64s clips work.
            wav = np.pad(wav, (0, crop_samples - len(wav)), mode="reflect")
        f0 = extract_f0_yin_fast(wav)
        n_frames = min(len(wav) // HOP_LENGTH, len(f0))
        wav = wav[: n_frames * HOP_LENGTH]
        f0 = f0[:n_frames]
        max_start = max(0, n_frames - crop_frames)
        valid_starts = [
            sf_idx
            for sf_idx in range(0, max_start + 1, max(1, crop_frames // 8))
            if float(np.sqrt(np.mean(wav[sf_idx * HOP_LENGTH : (sf_idx + crop_frames) * HOP_LENGTH] ** 2))) >= 0.005
        ]
        if not valid_starts:
            valid_starts = [0]
        clips.append({"path": str(p), "wav": wav, "f0": f0, "valid_starts": valid_starts, "orig_sr": orig_sr})
    return clips


def train_urshell_lora(
    audio_paths: Sequence[Path],
    out_lora_path: Path,
    base_bin: Optional[Path] = None,
    shell_path: Optional[Path] = None,
    out_shell_path: Optional[Path] = None,
    rank: int = 16,
    alpha: float = 16.0,
    block_indices: Optional[Sequence[int]] = None,
    steps: int = 300,
    batch_size: int = 4,
    crop_frames: int = VOCOS_CROP_FRAMES,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    eih_weight: float = 0.5,
    device_str: str = "auto",
    seed: int = 42,
    log_every: int = 50,
) -> Dict[str, Any]:
    """Fine-tune Rank-r FP16 LoRA over frozen `VOXVOC02` and export `.lora.bin` (+ optional `.shell`)."""
    _require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = select_device(device_str)
    clips = collect_wav_clips(audio_paths, crop_frames=crop_frames)
    total_sec = sum(len(c["wav"]) for c in clips) / float(SAMPLE_RATE)
    print(f"[LoRA] Device={device} | clips={len(clips)} ({total_sec:.1f}s) | rank={rank} alpha={alpha}", flush=True)

    flags = FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT
    if base_bin is not None and base_bin.exists():
        model = load_voxvoc_bin(base_bin, override_flags=flags).to(device)
    else:
        model = VocosHNMV2(num_harmonics=256, flags=flags).to(device)

    adapters = attach_lora_to_voxvoc02(model, rank=rank, alpha=alpha, block_indices=block_indices)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[LoRA] Frozen base={n_total - n_trainable:,} | Trainable LoRA={n_trainable:,} "
        f"({len(adapters)} layers, FP16={(n_trainable * 2) / 1024.0:.1f} KiB)",
        flush=True,
    )

    mel_fn = MelSpectrogram48k().to(device)
    spec_loss_fn = PhaseAwareMRSTFTLoss().to(device)
    eih_loss_fn = InterHarmonicVoidLoss().to(device)

    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.85, 0.99), weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    crop_samples = crop_frames * HOP_LENGTH
    t0 = time.time()
    last_loss = 0.0

    model.train()
    for step in range(1, steps + 1):
        wavs, f0s = [], []
        for _ in range(batch_size):
            c = random.choice(clips)
            sf_idx = random.choice(c["valid_starts"])
            wavs.append(c["wav"][sf_idx * HOP_LENGTH : sf_idx * HOP_LENGTH + crop_samples])
            f0s.append(c["f0"][sf_idx : sf_idx + crop_frames])
        wav = torch.from_numpy(np.stack(wavs, axis=0)).to(device)
        f0 = torch.from_numpy(np.stack(f0s, axis=0)).to(device)

        with torch.no_grad():
            mel = mel_fn(wav, safe_grad=False)

        pred = model(mel, f0)
        mel_pred = mel_fn(pred, safe_grad=True)
        l_mel = F.l1_loss(mel_pred, mel)
        l_mag, l_cplx, l_phase = spec_loss_fn(pred, wav)
        l_eih = eih_loss_fn(pred, wav, f0)
        loss = 45.0 * l_mel + 15.0 * l_mag + 5.0 * l_cplx + 5.0 * l_phase + eih_weight * l_eih

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 5.0)
        opt.step()
        sched.step()
        last_loss = float(loss.detach().item())

        if step == 1 or step % log_every == 0 or step == steps:
            dt = time.time() - t0
            print(
                f"step {step:4d}/{steps} | total={last_loss:.3f} mel={l_mel.item():.3f} "
                f"mag={l_mag.item():.3f} ph={l_phase.item():.3f} e_ih={l_eih.item():.3f} | {dt:.1f}s",
                flush=True,
            )

    lora_bytes = export_urslora1(model, out_lora_path)
    meta, _ = unpack_urslora1_bytes(lora_bytes)
    result: Dict[str, Any] = {
        "device": str(device),
        "lora_path": str(out_lora_path),
        "lora_size_bytes": len(lora_bytes),
        "lora_size_kb": round(len(lora_bytes) / 1024.0, 2),
        "trainable_params": n_trainable,
        "rank": rank,
        "alpha": alpha,
        "n_adapters": len(adapters),
        "final_loss": round(last_loss, 4),
        "sha256": meta["sha256"],
    }

    if shell_path is not None:
        shell_res = attach_lora_to_urshell(shell_path, lora_bytes, out_shell_path=out_shell_path)
        result["shell"] = shell_res
        print(
            f"[LoRA] Attached URSLORA1 into {shell_res['shell_path']} "
            f"(sha256={shell_res['integrity_sha256'][:16]}...)",
            flush=True,
        )

    print(
        f"[LoRA] Saved {out_lora_path} ({len(lora_bytes):,} B = {len(lora_bytes) / 1024.0:.2f} KiB)",
        flush=True,
    )
    return result


def parse_block_indices(spec: Optional[str]) -> Optional[List[int]]:
    if not spec or spec.strip().lower() == "all":
        return None
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            out.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Local Apple Silicon MPS / CUDA / CPU Rank-16 Neural LoRA Trainer for VOXVOC02 + URSHELL1"
    )
    ap.add_argument("--audio", type=Path, nargs="+", required=True, help="Target dry WAV file(s) or directory")
    ap.add_argument("--out-lora", type=Path, required=True, help="Output standalone URSLORA1 .lora.bin path")
    ap.add_argument("--base-bin", type=Path, default=None, help="Frozen base VOXVOC02 .bin path")
    ap.add_argument("--shell", type=Path, default=None, help="Existing URSHELL1 .shell file to attach LoRA into")
    ap.add_argument("--out-shell", type=Path, default=None, help="Output .shell path (defaults to in-place update)")
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank r (default: 16)")
    ap.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha scaling (default: 16.0)")
    ap.add_argument(
        "--blocks",
        type=str,
        default="all",
        help="ConvNeXt block indices to adapt (e.g. 'all', '8,9', or '6-9'; default: all)",
    )
    ap.add_argument("--steps", type=int, default=300, help="Optimization steps (default: 300)")
    ap.add_argument("--batch-size", type=int, default=4, help="Batch size (default: 4)")
    ap.add_argument("--crop-frames", type=int, default=VOCOS_CROP_FRAMES, help="Frames per crop (default: 128)")
    ap.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate (default: 3e-4)")
    ap.add_argument("--eih-weight", type=float, default=0.5, help="ECHOGRAM E_ih loss weight (default: 0.5)")
    ap.add_argument("--device", type=str, default="auto", help="Device: auto (mps->cuda->cpu), mps, cuda, cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    train_urshell_lora(
        audio_paths=args.audio,
        out_lora_path=args.out_lora,
        base_bin=args.base_bin,
        shell_path=args.shell,
        out_shell_path=args.out_shell,
        rank=args.rank,
        alpha=args.alpha,
        block_indices=parse_block_indices(args.blocks),
        steps=args.steps,
        batch_size=args.batch_size,
        crop_frames=args.crop_frames,
        lr=args.lr,
        eih_weight=args.eih_weight,
        device_str=args.device,
        seed=args.seed,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
