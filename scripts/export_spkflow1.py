#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Export a SpeechFlow128Conformer checkpoint (.pt) to the verified SPKFLOW1 binary contract.

Matches `crates/ursula-engine/src/speech_flow.rs` byte-for-byte:
- 56-byte little-endian header (`<8s12I`):
  magic `b"SPKFLOW1"`, `[vocab_size, n_stress, speaker_dim, d_model, n_heads, ff_dim,
  conv_k, n_layers, n_mels, sample_rate, hop_length, flags]` (`flags == 0`)
- Locked constants: `t_emb_dim=32`, `ph_dim=32`, `st_dim=8`, `spk_proj_dim=64`,
  `in_dim = n_mels + 139`
- Ordered payload tensors (`16 + 22 * n_layers`, row-major C-contiguous, LE):
  1. `mel_mean [n_mels]` (f32), `mel_std [n_mels]` (f32),
     `energy_mean [1]` (f32), `energy_std [1]` (f32)
  2. `phoneme_emb.weight [vocab_size, 32]` (f16)
  3. `stress_emb.weight [n_stress, 8]` (f16)
  4. `speaker_proj.weight [64, speaker_dim]` (f16), `speaker_proj.bias [64]` (f32)
  5. `in_proj.weight [d_model, n_mels + 139]` (f16), `in_proj.bias [d_model]` (f32),
     `in_norm.weight [d_model]` (f32), `in_norm.bias [d_model]` (f32)
  6. For `i` in `0..n_layers` (`22` tensors per block):
     `attn_norm.{w,b}` (f32), `qkv_proj.{w(f16),b(f32)}`, `out_proj.{w(f16),b(f32)}`,
     `conv_norm.{w,b}` (f32), `conv_pw1.{w(f16),b(f32)}`,
     `conv_dw.{w [d_model, 1, conv_k] -> [d_model, conv_k](f16),b(f32)}`,
     `conv_ln.{w,b}` (f32), `conv_pw2.{w(f16),b(f32)}`,
     `ffn_norm.{w,b}` (f32), `ffn_w1.{w(f16),b(f32)}`, `ffn_w2.{w(f16),b(f32)}`
  7. `enc_norm.{w,b}` (f32)
  8. `out_proj.weight [n_mels, d_model]` (f16), `out_proj.bias [n_mels]` (f32)
- Trailing 32-byte SHA-256 footer over all payload bytes (`header + tensors`).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

SPKFLOW1_MAGIC = b"SPKFLOW1"
SPKFLOW1_HEADER_FMT = "<8s12I"
SPKFLOW1_HEADER_BYTES = 56
SPKFLOW1_SHA256_BYTES = 32
SPKFLOW1_FLAGS_NONE = 0

SPKFLOW1_T_EMB_DIM = 32
SPKFLOW1_PH_DIM = 32
SPKFLOW1_ST_DIM = 8
SPKFLOW1_SPK_PROJ_DIM = 64
SPKFLOW1_COND_SCALARS = 3

# Match defensive bounds in crates/ursula-engine/src/speech_flow.rs
MAX_VOCAB_SIZE = 4096
MAX_N_STRESS = 64
MAX_SPEAKER_DIM = 4096
MAX_D_MODEL = 4096
MAX_N_HEADS = 128
MAX_FF_DIM = 16384
MAX_CONV_K = 127
MAX_N_LAYERS = 64
MAX_N_MELS = 1024
MAX_SAMPLE_RATE = 384000
MAX_HOP_LENGTH = 8192


def _to_numpy(tensor: Any, name: str) -> np.ndarray:
    if isinstance(tensor, np.ndarray):
        arr = tensor
    elif hasattr(tensor, "detach"):
        arr = tensor.detach().cpu().float().numpy()
    else:
        arr = np.asarray(tensor)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _require_tensor(state_dict: Mapping[str, Any], key: str) -> np.ndarray:
    if key not in state_dict:
        raise KeyError(f"Missing required SPKFLOW1 state_dict tensor: {key!r}")
    return _to_numpy(state_dict[key], key)


def _encode_array(arr: np.ndarray, *, shape: Tuple[int, ...], as_f16: bool, name: str) -> bytes:
    if tuple(arr.shape) != shape:
        raise ValueError(f"SPKFLOW1 tensor {name!r} shape mismatch: got {tuple(arr.shape)}, expected {shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"SPKFLOW1 tensor {name!r} contains non-finite values before export")
    if as_f16:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            cast = np.ascontiguousarray(arr, dtype="<f2")
        if not np.all(np.isfinite(cast)):
            raise ValueError(f"SPKFLOW1 tensor {name!r} overflowed to non-finite float16 during export")
        return cast.tobytes()
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def _validate_header_fields(
    *,
    vocab_size: int,
    n_stress: int,
    speaker_dim: int,
    d_model: int,
    n_heads: int,
    ff_dim: int,
    conv_k: int,
    n_layers: int,
    n_mels: int,
    sample_rate: int,
    hop_length: int,
    flags: int,
) -> None:
    bounds = [
        ("vocab_size", vocab_size, MAX_VOCAB_SIZE),
        ("n_stress", n_stress, MAX_N_STRESS),
        ("speaker_dim", speaker_dim, MAX_SPEAKER_DIM),
        ("d_model", d_model, MAX_D_MODEL),
        ("n_heads", n_heads, MAX_N_HEADS),
        ("ff_dim", ff_dim, MAX_FF_DIM),
        ("conv_k", conv_k, MAX_CONV_K),
        ("n_layers", n_layers, MAX_N_LAYERS),
        ("n_mels", n_mels, MAX_N_MELS),
        ("sample_rate", sample_rate, MAX_SAMPLE_RATE),
        ("hop_length", hop_length, MAX_HOP_LENGTH),
    ]
    for name, val, max_val in bounds:
        if val <= 0 or val > max_val:
            raise ValueError(f"SPKFLOW1 invalid {name}={val} (expected 1..={max_val})")
    if flags != SPKFLOW1_FLAGS_NONE:
        raise ValueError(f"SPKFLOW1 unsupported flags={flags} (expected {SPKFLOW1_FLAGS_NONE})")
    if d_model % n_heads != 0:
        raise ValueError(f"SPKFLOW1 invalid: d_model ({d_model}) % n_heads ({n_heads}) != 0")
    head_dim = d_model // n_heads
    if head_dim % 2 != 0:
        raise ValueError(f"SPKFLOW1 invalid: head_dim ({head_dim}) must be even for RoPE")
    if conv_k % 2 != 1:
        raise ValueError(f"SPKFLOW1 invalid: conv_k ({conv_k}) must be odd for symmetric padding")


def _infer_n_layers(state_dict: Mapping[str, Any]) -> int:
    indices = []
    for key in state_dict:
        if key.startswith("blocks.") and key.endswith(".attn_norm.weight"):
            parts = key.split(".")
            if len(parts) == 4 and parts[1].isdigit():
                indices.append(int(parts[1]))
    if not indices:
        raise ValueError("SPKFLOW1 state_dict contains no blocks.*.attn_norm.weight tensors")
    n_layers = max(indices) + 1
    if sorted(indices) != list(range(n_layers)):
        raise ValueError(f"SPKFLOW1 block indices are not contiguous 0..{n_layers - 1}: {sorted(indices)}")
    return n_layers


def expected_spkflow1_file_bytes(
    *,
    vocab_size: int,
    n_stress: int,
    speaker_dim: int,
    d_model: int,
    ff_dim: int,
    conv_k: int,
    n_layers: int,
    n_mels: int,
    f16_weights: bool = True,
) -> int:
    in_dim = n_mels + SPKFLOW1_T_EMB_DIM + SPKFLOW1_PH_DIM + SPKFLOW1_ST_DIM + SPKFLOW1_SPK_PROJ_DIM + SPKFLOW1_COND_SCALARS
    n_w = (
        vocab_size * SPKFLOW1_PH_DIM
        + n_stress * SPKFLOW1_ST_DIM
        + SPKFLOW1_SPK_PROJ_DIM * speaker_dim
        + d_model * in_dim
        + n_layers * (3 * d_model * d_model + d_model * d_model + 2 * d_model * d_model + d_model * conv_k + d_model * d_model + ff_dim * d_model + d_model * ff_dim)
        + n_mels * d_model
    )
    n_f = (
        2 * n_mels + 2
        + SPKFLOW1_SPK_PROJ_DIM + 3 * d_model
        + n_layers * (17 * d_model + ff_dim)
        + 2 * d_model + n_mels
    )
    w_bytes = n_w * (2 if f16_weights else 4)
    return SPKFLOW1_HEADER_BYTES + w_bytes + n_f * 4 + SPKFLOW1_SHA256_BYTES


def export_spkflow1_bytes(
    state_dict: Mapping[str, Any],
    *,
    n_heads: Optional[int] = None,
    sample_rate: int = 48_000,
    hop_length: int = 240,
    flags: int = SPKFLOW1_FLAGS_NONE,
    f16_weights: bool = True,
    ckpt_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[bytes, str, Dict[str, int]]:
    """Serialize a `SpeechFlow128Conformer` state_dict into exact `SPKFLOW1` bytes.

    Returns `(binary_bytes, payload_sha256_hex, header_dict)`.
    """
    meta = ckpt_meta or {}
    mel_mean = _require_tensor(state_dict, "mel_mean")
    mel_std = _require_tensor(state_dict, "mel_std")
    energy_mean = _require_tensor(state_dict, "energy_mean").reshape(1)
    energy_std = _require_tensor(state_dict, "energy_std").reshape(1)

    ph_w = _require_tensor(state_dict, "phoneme_emb.weight")
    st_w = _require_tensor(state_dict, "stress_emb.weight")
    spk_w = _require_tensor(state_dict, "speaker_proj.weight")
    in_w = _require_tensor(state_dict, "in_proj.weight")
    n_layers = int(meta.get("n_layers") or _infer_n_layers(state_dict))
    blk0_dw = _require_tensor(state_dict, "blocks.0.conv_dw.weight")
    blk0_ff1 = _require_tensor(state_dict, "blocks.0.ffn_w1.weight")

    n_mels = int(mel_mean.shape[0])
    vocab_size, ph_dim = int(ph_w.shape[0]), int(ph_w.shape[1])
    n_stress, st_dim = int(st_w.shape[0]), int(st_w.shape[1])
    spk_proj_dim, speaker_dim = int(spk_w.shape[0]), int(spk_w.shape[1])
    d_model, in_dim = int(in_w.shape[0]), int(in_w.shape[1])
    ff_dim = int(blk0_ff1.shape[0])
    if blk0_dw.ndim == 3 and blk0_dw.shape[1] == 1:
        conv_k = int(blk0_dw.shape[2])
    elif blk0_dw.ndim == 2:
        conv_k = int(blk0_dw.shape[1])
    else:
        raise ValueError(f"Unexpected blocks.0.conv_dw.weight shape: {tuple(blk0_dw.shape)}")
    resolved_heads = int(n_heads if n_heads is not None else meta.get("n_heads", 4))

    if ph_dim != SPKFLOW1_PH_DIM:
        raise ValueError(f"SPKFLOW1 requires ph_dim={SPKFLOW1_PH_DIM}, got {ph_dim}")
    if st_dim != SPKFLOW1_ST_DIM:
        raise ValueError(f"SPKFLOW1 requires st_dim={SPKFLOW1_ST_DIM}, got {st_dim}")
    if spk_proj_dim != SPKFLOW1_SPK_PROJ_DIM:
        raise ValueError(f"SPKFLOW1 requires spk_proj_dim={SPKFLOW1_SPK_PROJ_DIM}, got {spk_proj_dim}")
    expected_in_dim = n_mels + SPKFLOW1_T_EMB_DIM + ph_dim + st_dim + spk_proj_dim + SPKFLOW1_COND_SCALARS
    if in_dim != expected_in_dim:
        raise ValueError(f"SPKFLOW1 in_proj input dim mismatch: got {in_dim}, expected {expected_in_dim}")

    _validate_header_fields(
        vocab_size=vocab_size,
        n_stress=n_stress,
        speaker_dim=speaker_dim,
        d_model=d_model,
        n_heads=resolved_heads,
        ff_dim=ff_dim,
        conv_k=conv_k,
        n_layers=n_layers,
        n_mels=n_mels,
        sample_rate=int(sample_rate),
        hop_length=int(hop_length),
        flags=int(flags),
    )

    header_bytes = struct.pack(
        SPKFLOW1_HEADER_FMT,
        SPKFLOW1_MAGIC,
        vocab_size,
        n_stress,
        speaker_dim,
        d_model,
        resolved_heads,
        ff_dim,
        conv_k,
        n_layers,
        n_mels,
        int(sample_rate),
        int(hop_length),
        int(flags),
    )
    assert len(header_bytes) == SPKFLOW1_HEADER_BYTES

    chunks = [header_bytes]

    # 1. Normalization statistics (always f32)
    chunks.append(_encode_array(mel_mean, shape=(n_mels,), as_f16=False, name="mel_mean"))
    chunks.append(_encode_array(mel_std, shape=(n_mels,), as_f16=False, name="mel_std"))
    chunks.append(_encode_array(energy_mean, shape=(1,), as_f16=False, name="energy_mean"))
    chunks.append(_encode_array(energy_std, shape=(1,), as_f16=False, name="energy_std"))

    # 2-3. Token embeddings
    chunks.append(_encode_array(ph_w, shape=(vocab_size, ph_dim), as_f16=f16_weights, name="phoneme_emb.weight"))
    chunks.append(_encode_array(st_w, shape=(n_stress, st_dim), as_f16=f16_weights, name="stress_emb.weight"))

    # 4. Speaker projection
    chunks.append(_encode_array(spk_w, shape=(spk_proj_dim, speaker_dim), as_f16=f16_weights, name="speaker_proj.weight"))
    chunks.append(_encode_array(_require_tensor(state_dict, "speaker_proj.bias"), shape=(spk_proj_dim,), as_f16=False, name="speaker_proj.bias"))

    # 5. Input projection & norm
    chunks.append(_encode_array(in_w, shape=(d_model, in_dim), as_f16=f16_weights, name="in_proj.weight"))
    chunks.append(_encode_array(_require_tensor(state_dict, "in_proj.bias"), shape=(d_model,), as_f16=False, name="in_proj.bias"))
    chunks.append(_encode_array(_require_tensor(state_dict, "in_norm.weight"), shape=(d_model,), as_f16=False, name="in_norm.weight"))
    chunks.append(_encode_array(_require_tensor(state_dict, "in_norm.bias"), shape=(d_model,), as_f16=False, name="in_norm.bias"))

    # 6. Conformer blocks (22 tensors each)
    for i in range(n_layers):
        p = f"blocks.{i}"
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.attn_norm.weight"), shape=(d_model,), as_f16=False, name=f"{p}.attn_norm.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.attn_norm.bias"), shape=(d_model,), as_f16=False, name=f"{p}.attn_norm.bias"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.qkv_proj.weight"), shape=(3 * d_model, d_model), as_f16=f16_weights, name=f"{p}.qkv_proj.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.qkv_proj.bias"), shape=(3 * d_model,), as_f16=False, name=f"{p}.qkv_proj.bias"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.out_proj.weight"), shape=(d_model, d_model), as_f16=f16_weights, name=f"{p}.out_proj.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.out_proj.bias"), shape=(d_model,), as_f16=False, name=f"{p}.out_proj.bias"))

        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.conv_norm.weight"), shape=(d_model,), as_f16=False, name=f"{p}.conv_norm.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.conv_norm.bias"), shape=(d_model,), as_f16=False, name=f"{p}.conv_norm.bias"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.conv_pw1.weight"), shape=(2 * d_model, d_model), as_f16=f16_weights, name=f"{p}.conv_pw1.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.conv_pw1.bias"), shape=(2 * d_model,), as_f16=False, name=f"{p}.conv_pw1.bias"))
        dw_w = _require_tensor(state_dict, f"{p}.conv_dw.weight")
        if dw_w.ndim == 3 and dw_w.shape[1] == 1:
            dw_w = dw_w.reshape(d_model, conv_k)
        chunks.append(_encode_array(dw_w, shape=(d_model, conv_k), as_f16=f16_weights, name=f"{p}.conv_dw.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.conv_dw.bias"), shape=(d_model,), as_f16=False, name=f"{p}.conv_dw.bias"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.conv_ln.weight"), shape=(d_model,), as_f16=False, name=f"{p}.conv_ln.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.conv_ln.bias"), shape=(d_model,), as_f16=False, name=f"{p}.conv_ln.bias"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.conv_pw2.weight"), shape=(d_model, d_model), as_f16=f16_weights, name=f"{p}.conv_pw2.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.conv_pw2.bias"), shape=(d_model,), as_f16=False, name=f"{p}.conv_pw2.bias"))

        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.ffn_norm.weight"), shape=(d_model,), as_f16=False, name=f"{p}.ffn_norm.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.ffn_norm.bias"), shape=(d_model,), as_f16=False, name=f"{p}.ffn_norm.bias"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.ffn_w1.weight"), shape=(ff_dim, d_model), as_f16=f16_weights, name=f"{p}.ffn_w1.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.ffn_w1.bias"), shape=(ff_dim,), as_f16=False, name=f"{p}.ffn_w1.bias"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.ffn_w2.weight"), shape=(d_model, ff_dim), as_f16=f16_weights, name=f"{p}.ffn_w2.weight"))
        chunks.append(_encode_array(_require_tensor(state_dict, f"{p}.ffn_w2.bias"), shape=(d_model,), as_f16=False, name=f"{p}.ffn_w2.bias"))

    # 7-8. Output norm & velocity head
    chunks.append(_encode_array(_require_tensor(state_dict, "enc_norm.weight"), shape=(d_model,), as_f16=False, name="enc_norm.weight"))
    chunks.append(_encode_array(_require_tensor(state_dict, "enc_norm.bias"), shape=(d_model,), as_f16=False, name="enc_norm.bias"))
    chunks.append(_encode_array(_require_tensor(state_dict, "out_proj.weight"), shape=(n_mels, d_model), as_f16=f16_weights, name="out_proj.weight"))
    chunks.append(_encode_array(_require_tensor(state_dict, "out_proj.bias"), shape=(n_mels,), as_f16=False, name="out_proj.bias"))

    payload = b"".join(chunks)
    digest = hashlib.sha256(payload).digest()
    full = payload + digest

    expected_len = expected_spkflow1_file_bytes(
        vocab_size=vocab_size,
        n_stress=n_stress,
        speaker_dim=speaker_dim,
        d_model=d_model,
        ff_dim=ff_dim,
        conv_k=conv_k,
        n_layers=n_layers,
        n_mels=n_mels,
        f16_weights=f16_weights,
    )
    if len(full) != expected_len:
        raise AssertionError(f"SPKFLOW1 internal byte-count mismatch: {len(full)} != {expected_len}")

    hdr_info = {
        "vocab_size": vocab_size,
        "n_stress": n_stress,
        "speaker_dim": speaker_dim,
        "d_model": d_model,
        "n_heads": resolved_heads,
        "ff_dim": ff_dim,
        "conv_k": conv_k,
        "n_layers": n_layers,
        "n_mels": n_mels,
        "sample_rate": int(sample_rate),
        "hop_length": int(hop_length),
        "flags": int(flags),
    }
    return full, digest.hex(), hdr_info


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def export_checkpoint_to_spkflow1(
    ckpt_path: Path,
    out_path: Path,
    *,
    use_raw: bool = False,
    sample_rate: int = 48_000,
    hop_length: int = 240,
    f16_weights: bool = True,
    write_sha256: bool = True,
) -> Dict[str, Any]:
    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Expected dict checkpoint at {ckpt_path}, got {type(ckpt).__name__}")
    if use_raw or "ema_model" not in ckpt:
        if "model" not in ckpt:
            raise KeyError(f"Checkpoint {ckpt_path} has neither 'ema_model' nor 'model'")
        source_key = "model"
    else:
        source_key = "ema_model"
    state_dict = ckpt[source_key]
    blob, payload_sha, hdr = export_spkflow1_bytes(
        state_dict,
        n_heads=int(ckpt["n_heads"]) if "n_heads" in ckpt else None,
        sample_rate=sample_rate,
        hop_length=hop_length,
        f16_weights=f16_weights,
        ckpt_meta=ckpt,
    )
    _atomic_write_bytes(out_path, blob)
    file_sha = hashlib.sha256(blob).hexdigest()
    if write_sha256:
        sidecar = Path(f"{out_path}.sha256")
        _atomic_write_bytes(sidecar, f"{file_sha}  {out_path.name}\n".encode("utf-8"))
    return {
        "out_path": str(out_path),
        "source_key": source_key,
        "bytes": len(blob),
        "payload_sha256": payload_sha,
        "file_sha256": file_sha,
        "header": hdr,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export SpeechFlow128Conformer .pt checkpoint to SPKFLOW1 .bin")
    p.add_argument("--ckpt", required=True, type=Path, help="Input speech_flow_128.pt checkpoint")
    p.add_argument("--out", required=True, type=Path, help="Output SPKFLOW1 .bin path")
    p.add_argument("--use-raw", action="store_true", help="Export 'model' instead of 'ema_model'")
    p.add_argument("--sample-rate", type=int, default=48_000)
    p.add_argument("--hop-length", type=int, default=240)
    p.add_argument("--fp32-weights", action="store_true", help="Write fp32 weights (debug only; default f16)")
    p.add_argument("--no-sha256", action="store_true", help="Skip writing <out>.sha256 sidecar")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    info = export_checkpoint_to_spkflow1(
        args.ckpt,
        args.out,
        use_raw=bool(args.use_raw),
        sample_rate=int(args.sample_rate),
        hop_length=int(args.hop_length),
        f16_weights=not bool(args.fp32_weights),
        write_sha256=not bool(args.no_sha256),
    )
    print(
        f"[export_spkflow1] Wrote {info['out_path']} ({info['bytes']} bytes, source={info['source_key']}, "
        f"payload_sha256={info['payload_sha256'][:16]}..., file_sha256={info['file_sha256'][:16]}...)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
