#!/usr/bin/env python3
"""Stdlib-first post-Colab verification and audition harness for Ursula Voice Matrix artifacts.

Verifies downloaded Colab artifacts in `--models-dir` (default `~/Downloads/ursula_voice_matrix`):
  1. Constant-time SHA-256 `.sha256` sidecar checks (`OK` / `BAD_HASH` / `MISSING`)
     for every expected artifact without crashing when optional artifacts are absent.
  2. Exact binary magic, header bounds, payload/file byte sizes, and embedded
     SHA-256 footers directly in Python:
       - `URSSPK01` (`<8s4I`, trailing 32-byte SHA-256 footer, default 3,269,176 B)
       - `VOXSPK01` (`<8s10I`, trailing 32-byte SHA-256 footer, default 5,000,608 B)
       - `VOXVOC02` (`<8s14I`, header flags/n_mels/n_fft/sample_rate + exact byte size
         + optional `.sha256` sidecar)
       - `oracle_matrix_v1.json` (JSON validity + summary extraction + optional sidecar)
  3. Optional `--rust-check` invoking `ursula` CLI (or `cargo run --release` only when
     `--build-rust` is passed) to smoke-test `voice-dna` and `npc`.
  4. Built-in `--self-test` synthesizing valid and 1-bit-tampered `URSSPK01`,
     `VOXSPK01`, and `VOXVOC02` binaries in a temp directory.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Defaults & Exact Binary Contracts (matching crates/ursula-engine/src/*.rs)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = "~/Downloads/ursula_voice_matrix"
DEFAULT_OUT_DIR = "docs/amok/ursula-colab-cinema-amok/assets"

SHA256_FOOTER_BYTES = 32
HASH_CHUNK_BYTES = 1024 * 1024

# URSSPK01 (crates/ursula-engine/src/voice_dna.rs)
URSSPK01_MAGIC = b"URSSPK01"
URSSPK01_HEADER_FMT = "<8s4I"
URSSPK01_HEADER_BYTES = struct.calcsize(URSSPK01_HEADER_FMT)  # 24
URSSPK01_SCALE = 4
URSSPK01_DILATIONS = (2, 3, 4)
URSSPK01_ASP_HIDDEN = 128
URSSPK01_DEFAULT_DIMS = (80, 256, 512, 256)
URSSPK01_DEFAULT_BYTES = 3_269_176
URSSPK01_MAX_N_MELS = 1024
URSSPK01_MAX_CHANNELS = 4096
URSSPK01_MAX_MFA_DIM = 8192
URSSPK01_MAX_EMB_DIM = 4096

# VOXSPK01 (crates/ursula-engine/src/speech_prosody.rs)
VOXSPK01_MAGIC = b"VOXSPK01"
VOXSPK01_HEADER_FMT = "<8s10I"
VOXSPK01_HEADER_BYTES = struct.calcsize(VOXSPK01_HEADER_FMT)  # 48
VOXSPK01_DILATIONS = (1, 2, 4, 1, 2, 4)
VOXSPK01_DEFAULT_DIMS = (42, 4, 6, 8, 256, 256, 768, 6, 7, 80)
VOXSPK01_DEFAULT_BYTES = 5_000_608
VOXSPK01_MAX_VOCAB_SIZE = 4096
VOXSPK01_MAX_N_STRESS = 64
VOXSPK01_MAX_N_SENTENCE_KINDS = 64
VOXSPK01_MAX_EMOTION_DIM = 256
VOXSPK01_MAX_SPEAKER_DIM = 4096
VOXSPK01_MAX_DIM = 4096
VOXSPK01_MAX_HIDDEN_DIM = 16384
VOXSPK01_MAX_N_BLOCKS = 64
VOXSPK01_MAX_DW_KERNEL = 63
VOXSPK01_MAX_N_MELS = 1024

# VOXVOC02 (crates/ursula-engine/src/vocos.rs)
VOXVOC01_MAGIC = b"VOXVOC01"
VOXVOC02_MAGIC = b"VOXVOC02"
VOXVOC_HEADER_FMT = "<8s14I"
VOXVOC_HEADER_BYTES = struct.calcsize(VOXVOC_HEADER_FMT)  # 64
VOXVOC_MAX_BLOCKS = 256
VOXVOC_FLAG_BITS: Tuple[Tuple[int, str], ...] = (
    (1 << 0, "FLAG_CARRIER_COVERAGE_MASK"),
    (1 << 1, "FLAG_NOISE_RESIDUAL_WEIGHT"),
    (1 << 2, "FLAG_LF_CARRIER"),
    (1 << 3, "FLAG_PHASE_MOD_NOISE"),
    (1 << 4, "FLAG_MICRO_JITTER"),
)
VOXVOC02_DEFAULT_80_BYTES = 19_904_720
VOXVOC02_DEFAULT_128_BYTES = 21_744_208

EXPECTED_ARTIFACTS: Tuple[Tuple[str, str, bool], ...] = (
    ("ursula_ecapa_tiny.bin", "ursspk01", False),
    ("ursula_voxvoc03_uni_48k.bin", "voxvoc02", False),
    ("ursula_voxspeech_prosody.bin", "voxspk01", False),
    ("oracle_matrix_v1.json", "oracle_json", True),
)


# ---------------------------------------------------------------------------
# Constant-Time SHA-256 Helpers
# ---------------------------------------------------------------------------


def sha256_file_hex(path: Path) -> str:
    """Compute lowercase hex SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_sidecar(sidecar_path: Path) -> Tuple[Optional[str], Optional[str]]:
    """Parse a `.sha256` sidecar (`<hex>  <name>` or bare `<hex>`).

    Returns `(expected_hex_lower, error_message)`.
    """
    try:
        text = sidecar_path.read_text(encoding="utf-8", errors="strict").strip()
    except OSError as exc:
        return None, f"failed to read sidecar: {exc}"
    except UnicodeDecodeError as exc:
        return None, f"sidecar is not valid UTF-8: {exc}"

    if not text:
        return None, "sidecar is empty"

    first_line = text.splitlines()[0].strip()
    parts = first_line.split()
    digest = parts[0].strip().lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return None, f"invalid SHA-256 hex digest in sidecar: {digest!r}"
    return digest, None


def verify_sha256_sidecar(artifact_path: Path) -> Dict[str, Any]:
    """Verify `<artifact_path>.sha256` using constant-time digest comparison."""
    sidecar_path = Path(f"{artifact_path}.sha256")
    if not artifact_path.is_file():
        return {
            "sidecar_path": str(sidecar_path),
            "sidecar_present": sidecar_path.is_file(),
            "sidecar_status": "ORPHAN" if sidecar_path.is_file() else "MISSING",
            "expected_sha256": None,
            "actual_sha256": None,
            "error": None,
        }

    actual_hex = sha256_file_hex(artifact_path)
    if not sidecar_path.is_file():
        return {
            "sidecar_path": str(sidecar_path),
            "sidecar_present": False,
            "sidecar_status": "MISSING",
            "expected_sha256": None,
            "actual_sha256": actual_hex,
            "error": None,
        }

    expected_hex, parse_err = parse_sha256_sidecar(sidecar_path)
    if parse_err is not None or expected_hex is None:
        return {
            "sidecar_path": str(sidecar_path),
            "sidecar_present": True,
            "sidecar_status": "BAD_HASH",
            "expected_sha256": None,
            "actual_sha256": actual_hex,
            "error": parse_err,
        }

    ok = hmac.compare_digest(actual_hex, expected_hex)
    return {
        "sidecar_path": str(sidecar_path),
        "sidecar_present": True,
        "sidecar_status": "OK" if ok else "BAD_HASH",
        "expected_sha256": expected_hex,
        "actual_sha256": actual_hex,
        "error": None if ok else "sidecar SHA-256 mismatch",
    }


def _ct_eq_digest_bytes(actual: bytes, expected: bytes) -> bool:
    return hmac.compare_digest(actual, expected)


# ---------------------------------------------------------------------------
# Exact Size Formulas Matching Rust Loaders
# ---------------------------------------------------------------------------


def ursspk01_expected_bytes(n_mels: int, channels: int, mfa_dim: int, emb_dim: int) -> Tuple[int, int]:
    """Return `(expected_payload_bytes, expected_file_bytes)` for `URSSPK01`."""
    if not (1 <= n_mels <= URSSPK01_MAX_N_MELS):
        raise ValueError(f"invalid URSSPK01 n_mels: {n_mels}")
    if not (1 <= channels <= URSSPK01_MAX_CHANNELS) or channels % URSSPK01_SCALE != 0:
        raise ValueError(
            f"invalid URSSPK01 channels (must be 1..={URSSPK01_MAX_CHANNELS} and divisible by {URSSPK01_SCALE}): {channels}"
        )
    if not (1 <= mfa_dim <= URSSPK01_MAX_MFA_DIM):
        raise ValueError(f"invalid URSSPK01 mfa_dim: {mfa_dim}")
    if not (1 <= emb_dim <= URSSPK01_MAX_EMB_DIM):
        raise ValueError(f"invalid URSSPK01 emb_dim: {emb_dim}")

    width = channels // URSSPK01_SCALE
    se_dim = max(16, channels // 4)
    asp = URSSPK01_ASP_HIDDEN
    n_blocks = len(URSSPK01_DILATIONS)

    n = 0
    # stem + stem_norm
    n += channels * n_mels * 5 + channels * 3
    # SE-Res2 blocks
    br_scalars = width * width * 3 + width * 3
    blk_scalars = (
        (channels * channels + channels * 3)
        + (URSSPK01_SCALE - 1) * br_scalars
        + (channels * channels + channels * 3)
        + (se_dim * channels + se_dim)
        + (channels * se_dim + channels)
    )
    n += n_blocks * blk_scalars
    # mfa + mfa_norm
    n += mfa_dim * channels * n_blocks + mfa_dim * 3
    # asp_fc1, asp_fc2, pool_norm, proj
    n += (asp * mfa_dim * 3 + asp) + (mfa_dim * asp + mfa_dim) + (mfa_dim * 4) + (emb_dim * mfa_dim * 2 + emb_dim)

    payload_bytes = URSSPK01_HEADER_BYTES + 2 * n
    file_bytes = payload_bytes + SHA256_FOOTER_BYTES
    return payload_bytes, file_bytes


def voxspk01_expected_bytes(
    vocab_size: int,
    n_stress: int,
    n_sentence_kinds: int,
    emotion_dim: int,
    speaker_dim: int,
    dim: int,
    hidden_dim: int,
    n_blocks: int,
    dw_kernel: int,
    n_mels: int,
) -> Tuple[int, int]:
    """Return `(expected_payload_bytes, expected_file_bytes)` for `VOXSPK01`."""
    checks = (
        ("vocab_size", vocab_size, VOXSPK01_MAX_VOCAB_SIZE),
        ("n_stress", n_stress, VOXSPK01_MAX_N_STRESS),
        ("n_sentence_kinds", n_sentence_kinds, VOXSPK01_MAX_N_SENTENCE_KINDS),
        ("emotion_dim", emotion_dim, VOXSPK01_MAX_EMOTION_DIM),
        ("speaker_dim", speaker_dim, VOXSPK01_MAX_SPEAKER_DIM),
        ("dim", dim, VOXSPK01_MAX_DIM),
        ("hidden_dim", hidden_dim, VOXSPK01_MAX_HIDDEN_DIM),
        ("n_blocks", n_blocks, VOXSPK01_MAX_N_BLOCKS),
        ("dw_kernel", dw_kernel, VOXSPK01_MAX_DW_KERNEL),
        ("n_mels", n_mels, VOXSPK01_MAX_N_MELS),
    )
    for name, val, limit in checks:
        if not (1 <= val <= limit):
            raise ValueError(f"invalid VOXSPK01 {name}: {val} (expected 1..={limit})")

    n_f16 = (
        vocab_size * dim
        + n_stress * dim
        + n_sentence_kinds * dim
        + dim * emotion_dim
        + dim * speaker_dim
        + n_blocks * (dim * dw_kernel + hidden_dim * dim + dim * hidden_dim)
        + 4 * dim
        + n_mels * dim
    )
    n_f32 = 4 * dim + n_blocks * (5 * dim + hidden_dim) + 2 * dim + 4 + n_mels
    payload_bytes = VOXSPK01_HEADER_BYTES + 2 * n_f16 + 4 * n_f32
    file_bytes = payload_bytes + SHA256_FOOTER_BYTES
    return payload_bytes, file_bytes


def voxspk01_receptive_field_frames(n_blocks: int, dw_kernel: int) -> int:
    rf = 1
    km1 = max(0, dw_kernel - 1)
    for i in range(n_blocks):
        rf += km1 * VOXSPK01_DILATIONS[i % len(VOXSPK01_DILATIONS)]
    return rf


def voxvoc02_expected_bytes(
    n_mels: int,
    dim: int,
    hidden_dim: int,
    n_blocks: int,
    dw_kernel: int,
    embed_kernel: int,
    n_fft: int,
    hop_length: int,
    sample_rate: int,
    in_channels: int,
    head_out_dim: int,
) -> int:
    """Validate `VOXVOC02` header invariants and return exact total file bytes."""
    if n_mels <= 0:
        raise ValueError(f"VOXVOC02 invalid n_mels: {n_mels}")
    if n_fft < 2 or (n_fft & (n_fft - 1)) != 0:
        raise ValueError(f"VOXVOC02 n_fft={n_fft} must be a power of two >= 2")
    if hop_length == 0 or hop_length > n_fft or (n_fft - hop_length) % 2 != 0:
        raise ValueError(
            f"VOXVOC02 invalid hop_length={hop_length} for n_fft={n_fft}"
        )
    if in_channels != n_mels + 2:
        raise ValueError(f"VOXVOC02 in_channels={in_channels} != n_mels({n_mels}) + 2")
    expected_head = 4 * (n_fft // 2 + 1)
    if head_out_dim != expected_head:
        raise ValueError(
            f"VOXVOC02 head_out_dim={head_out_dim} != 4 * (n_fft/2 + 1) = {expected_head}"
        )
    if dim == 0 or hidden_dim == 0 or dw_kernel == 0 or embed_kernel == 0 or sample_rate == 0:
        raise ValueError(
            f"VOXVOC02 invalid zero dimension: dim={dim} hidden_dim={hidden_dim} "
            f"dw_kernel={dw_kernel} embed_kernel={embed_kernel} sr={sample_rate}"
        )
    if n_blocks > VOXVOC_MAX_BLOCKS:
        raise ValueError(
            f"VOXVOC02 n_blocks={n_blocks} exceeds safety cap {VOXVOC_MAX_BLOCKS}"
        )

    n_f16 = (
        dim * in_channels * embed_kernel
        + n_blocks * (dim * dw_kernel + hidden_dim * dim + dim * hidden_dim)
        + head_out_dim * dim
    )
    n_f32 = (
        2 * n_mels
        + dim
        + 2 * dim
        + n_blocks * (dim + 2 * dim + hidden_dim + dim + dim)
        + 2 * dim
        + head_out_dim
    )
    return VOXVOC_HEADER_BYTES + 2 * n_f16 + 4 * n_f32


def decode_voxvoc_flags(flags: int) -> List[str]:
    names = [name for bit, name in VOXVOC_FLAG_BITS if (flags & bit) != 0]
    known_mask = 0
    for bit, _ in VOXVOC_FLAG_BITS:
        known_mask |= bit
    unknown = flags & ~known_mask
    if unknown:
        names.append(f"UNKNOWN_BITS(0x{unknown:x})")
    return names


# ---------------------------------------------------------------------------
# Binary & JSON Inspectors
# ---------------------------------------------------------------------------


def verify_ursspk01_file(path: Path) -> Dict[str, Any]:
    data = path.read_bytes()
    size = len(data)
    result: Dict[str, Any] = {
        "format": "URSSPK01",
        "actual_file_bytes": size,
        "footer_status": None,
        "header": None,
        "expected_file_bytes": None,
        "default_dims_match": False,
        "error": None,
        "status": "BAD_FORMAT",
    }
    min_bytes = URSSPK01_HEADER_BYTES + SHA256_FOOTER_BYTES
    if size < min_bytes:
        result["error"] = f"URSSPK01 binary too short ({size} B < minimum {min_bytes} B)"
        return result

    payload = data[:-SHA256_FOOTER_BYTES]
    expected_footer = data[-SHA256_FOOTER_BYTES:]
    actual_footer = hashlib.sha256(payload).digest()
    footer_ok = _ct_eq_digest_bytes(actual_footer, expected_footer)
    result["footer_status"] = "OK" if footer_ok else "BAD_HASH"
    result["footer_sha256_expected"] = expected_footer.hex()
    result["footer_sha256_actual"] = actual_footer.hex()
    if not footer_ok:
        result["status"] = "BAD_HASH"
        result["error"] = "URSSPK01 SHA-256 footer mismatch"
        return result

    magic, n_mels, channels, mfa_dim, emb_dim = struct.unpack_from(URSSPK01_HEADER_FMT, payload, 0)
    if magic != URSSPK01_MAGIC:
        result["error"] = f"invalid URSSPK01 magic: {magic!r}"
        return result

    header = {
        "magic": magic.decode("ascii", errors="replace"),
        "n_mels": n_mels,
        "channels": channels,
        "mfa_dim": mfa_dim,
        "emb_dim": emb_dim,
    }
    result["header"] = header
    try:
        expected_payload, expected_file = ursspk01_expected_bytes(n_mels, channels, mfa_dim, emb_dim)
    except ValueError as exc:
        result["error"] = str(exc)
        return result

    result["expected_payload_bytes"] = expected_payload
    result["expected_file_bytes"] = expected_file
    result["default_dims_match"] = (
        (n_mels, channels, mfa_dim, emb_dim) == URSSPK01_DEFAULT_DIMS
        and expected_file == URSSPK01_DEFAULT_BYTES
    )
    if len(payload) != expected_payload:
        result["error"] = (
            f"URSSPK01 payload length mismatch: got {len(payload)} B, expected {expected_payload} B"
        )
        return result

    result["status"] = "OK"
    return result


def verify_voxspk01_file(path: Path) -> Dict[str, Any]:
    data = path.read_bytes()
    size = len(data)
    result: Dict[str, Any] = {
        "format": "VOXSPK01",
        "actual_file_bytes": size,
        "footer_status": None,
        "header": None,
        "expected_file_bytes": None,
        "default_dims_match": False,
        "error": None,
        "status": "BAD_FORMAT",
    }
    min_bytes = VOXSPK01_HEADER_BYTES + SHA256_FOOTER_BYTES
    if size < min_bytes:
        result["error"] = f"VOXSPK01 binary too short ({size} B < minimum {min_bytes} B)"
        return result

    payload = data[:-SHA256_FOOTER_BYTES]
    expected_footer = data[-SHA256_FOOTER_BYTES:]
    actual_footer = hashlib.sha256(payload).digest()
    footer_ok = _ct_eq_digest_bytes(actual_footer, expected_footer)
    result["footer_status"] = "OK" if footer_ok else "BAD_HASH"
    result["footer_sha256_expected"] = expected_footer.hex()
    result["footer_sha256_actual"] = actual_footer.hex()
    if not footer_ok:
        result["status"] = "BAD_HASH"
        result["error"] = "VOXSPK01 SHA-256 footer mismatch"
        return result

    unpacked = struct.unpack_from(VOXSPK01_HEADER_FMT, payload, 0)
    magic = unpacked[0]
    if magic != VOXSPK01_MAGIC:
        result["error"] = f"invalid VOXSPK01 magic: {magic!r}"
        return result

    (
        _,
        vocab_size,
        n_stress,
        n_sentence_kinds,
        emotion_dim,
        speaker_dim,
        dim,
        hidden_dim,
        n_blocks,
        dw_kernel,
        n_mels,
    ) = unpacked
    header = {
        "magic": magic.decode("ascii", errors="replace"),
        "vocab_size": vocab_size,
        "n_stress": n_stress,
        "n_sentence_kinds": n_sentence_kinds,
        "emotion_dim": emotion_dim,
        "speaker_dim": speaker_dim,
        "dim": dim,
        "hidden_dim": hidden_dim,
        "n_blocks": n_blocks,
        "dw_kernel": dw_kernel,
        "n_mels": n_mels,
        "receptive_field_frames": voxspk01_receptive_field_frames(n_blocks, dw_kernel),
    }
    result["header"] = header
    try:
        expected_payload, expected_file = voxspk01_expected_bytes(
            vocab_size,
            n_stress,
            n_sentence_kinds,
            emotion_dim,
            speaker_dim,
            dim,
            hidden_dim,
            n_blocks,
            dw_kernel,
            n_mels,
        )
    except ValueError as exc:
        result["error"] = str(exc)
        return result

    result["expected_payload_bytes"] = expected_payload
    result["expected_file_bytes"] = expected_file
    result["default_dims_match"] = (
        (
            vocab_size,
            n_stress,
            n_sentence_kinds,
            emotion_dim,
            speaker_dim,
            dim,
            hidden_dim,
            n_blocks,
            dw_kernel,
            n_mels,
        )
        == VOXSPK01_DEFAULT_DIMS
        and expected_file == VOXSPK01_DEFAULT_BYTES
    )
    if len(payload) != expected_payload:
        result["error"] = (
            f"VOXSPK01 payload length mismatch: got {len(payload)} B, expected {expected_payload} B"
        )
        return result

    result["status"] = "OK"
    return result


def verify_voxvoc02_file(path: Path) -> Dict[str, Any]:
    size = path.stat().st_size
    result: Dict[str, Any] = {
        "format": "VOXVOC02",
        "actual_file_bytes": size,
        "footer_status": None,
        "header": None,
        "expected_file_bytes": None,
        "error": None,
        "status": "BAD_FORMAT",
    }
    if size < VOXVOC_HEADER_BYTES:
        result["error"] = f"VOXVOC02 binary too short ({size} B < header {VOXVOC_HEADER_BYTES} B)"
        return result

    with path.open("rb") as fh:
        raw_hdr = fh.read(VOXVOC_HEADER_BYTES)

    unpacked = struct.unpack(VOXVOC_HEADER_FMT, raw_hdr)
    magic = unpacked[0]
    if magic != VOXVOC02_MAGIC:
        result["error"] = f"invalid VOXVOC02 magic: {magic!r} (expected {VOXVOC02_MAGIC!r})"
        return result

    (
        _,
        n_mels,
        dim,
        hidden_dim,
        n_blocks,
        dw_kernel,
        embed_kernel,
        n_fft,
        hop_length,
        sample_rate,
        n_harmonics,
        in_channels,
        head_out_dim,
        flags,
        reserved,
    ) = unpacked
    header = {
        "magic": magic.decode("ascii", errors="replace"),
        "n_mels": n_mels,
        "dim": dim,
        "hidden_dim": hidden_dim,
        "n_blocks": n_blocks,
        "dw_kernel": dw_kernel,
        "embed_kernel": embed_kernel,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "sample_rate": sample_rate,
        "n_harmonics": n_harmonics,
        "in_channels": in_channels,
        "head_out_dim": head_out_dim,
        "flags": flags,
        "flag_names": decode_voxvoc_flags(flags),
        "reserved": reserved,
    }
    result["header"] = header
    try:
        expected_file = voxvoc02_expected_bytes(
            n_mels=n_mels,
            dim=dim,
            hidden_dim=hidden_dim,
            n_blocks=n_blocks,
            dw_kernel=dw_kernel,
            embed_kernel=embed_kernel,
            n_fft=n_fft,
            hop_length=hop_length,
            sample_rate=sample_rate,
            in_channels=in_channels,
            head_out_dim=head_out_dim,
        )
    except ValueError as exc:
        result["error"] = str(exc)
        return result

    result["expected_file_bytes"] = expected_file
    if size != expected_file:
        result["error"] = f"VOXVOC02 file length mismatch: got {size} B, expected {expected_file} B"
        return result

    result["status"] = "OK"
    return result


def verify_oracle_json_file(path: Path) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "format": "ORACLE_JSON",
        "actual_file_bytes": path.stat().st_size,
        "footer_status": None,
        "schema_version": None,
        "summary": None,
        "error": None,
        "status": "BAD_FORMAT",
    }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        result["error"] = f"invalid oracle JSON: {exc}"
        return result

    if not isinstance(payload, dict):
        result["error"] = f"oracle JSON root must be an object, got {type(payload).__name__}"
        return result

    result["schema_version"] = payload.get("schema_version")
    if isinstance(payload.get("summary"), dict):
        result["summary"] = payload["summary"]
    result["top_level_keys"] = sorted(payload.keys())
    result["status"] = "OK"
    return result


_FORMAT_VERIFIERS: Dict[str, Callable[[Path], Dict[str, Any]]] = {
    "ursspk01": verify_ursspk01_file,
    "voxspk01": verify_voxspk01_file,
    "voxvoc02": verify_voxvoc02_file,
    "oracle_json": verify_oracle_json_file,
}


def verify_artifact(path: Path, kind: str, optional: bool = False) -> Dict[str, Any]:
    """Verify a single trained artifact: existence, `.sha256` sidecar, and binary/JSON format."""
    sidecar = verify_sha256_sidecar(path)
    entry: Dict[str, Any] = {
        "name": path.name,
        "path": str(path),
        "kind": kind,
        "optional": optional,
        "exists": path.is_file(),
        "sidecar_status": sidecar["sidecar_status"],
        "sidecar_present": sidecar["sidecar_present"],
        "sidecar_error": sidecar["error"],
        "sha256": sidecar["actual_sha256"],
        "expected_sha256": sidecar["expected_sha256"],
        "format_check": None,
        "status": "MISSING",
        "error": None,
    }
    if not path.is_file():
        return entry

    fmt_res = _FORMAT_VERIFIERS[kind](path)
    entry["format_check"] = fmt_res

    if sidecar["sidecar_status"] == "BAD_HASH":
        entry["status"] = "BAD_HASH"
        entry["error"] = sidecar["error"] or "sidecar SHA-256 mismatch"
    elif fmt_res["status"] == "BAD_HASH":
        entry["status"] = "BAD_HASH"
        entry["error"] = fmt_res["error"]
    elif fmt_res["status"] != "OK":
        entry["status"] = "BAD_FORMAT"
        entry["error"] = fmt_res["error"]
    else:
        entry["status"] = "OK"

    return entry


def verify_models_dir(models_dir: Path) -> Dict[str, Any]:
    """Verify all expected trained artifacts inside `models_dir`."""
    artifacts: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, int] = {"OK": 0, "MISSING": 0, "BAD_HASH": 0, "BAD_FORMAT": 0}
    for name, kind, optional in EXPECTED_ARTIFACTS:
        rec = verify_artifact(models_dir / name, kind, optional=optional)
        artifacts[name] = rec
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1

    has_corruption = counts["BAD_HASH"] > 0 or counts["BAD_FORMAT"] > 0
    return {
        "models_dir": str(models_dir),
        "models_dir_exists": models_dir.is_dir(),
        "counts": counts,
        "all_present_and_ok": counts["OK"] == len(EXPECTED_ARTIFACTS),
        "has_corruption": has_corruption,
        "artifacts": artifacts,
    }


# ---------------------------------------------------------------------------
# Optional Rust CLI Smoke Check (`voice-dna` + `npc`)
# ---------------------------------------------------------------------------


def _write_test_sine_wav(path: Path, sample_rate: int = 48000, duration_s: float = 0.25) -> None:
    n_samples = int(sample_rate * duration_s)
    frames = bytearray()
    for i in range(n_samples):
        t = i / sample_rate
        env = min(1.0, i / 480.0, (n_samples - 1 - i) / 480.0)
        sample = env * (0.45 * math.sin(2.0 * math.pi * 220.0 * t) + 0.15 * math.sin(2.0 * math.pi * 440.0 * t))
        val = max(-32767, min(32767, int(round(sample * 32767.0))))
        frames += struct.pack("<h", val)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def _resolve_ursula_cmd(
    ursula_bin: Optional[str],
    build_rust: bool,
    repo_root: Path = REPO_ROOT,
) -> Tuple[Optional[List[str]], Optional[str]]:
    if ursula_bin:
        p = Path(ursula_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return [str(p)], None
        return None, f"--ursula-bin is not an executable file: {p}"

    which = shutil.which("ursula")
    if which:
        return [which], None

    candidates = [
        repo_root / "crates" / "ursula-engine" / "target" / "release" / "ursula",
        repo_root / "target" / "release" / "ursula",
        repo_root / "dist" / "UrsulaGlass.app" / "Contents" / "MacOS" / "ursula",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return [str(cand)], None

    if build_rust:
        manifest = repo_root / "crates" / "ursula-engine" / "Cargo.toml"
        if manifest.is_file() and shutil.which("cargo"):
            return ["cargo", "run", "--release", "--quiet", "--manifest-path", str(manifest), "--"], None
        return None, f"cargo or Cargo.toml not found for --build-rust ({manifest})"

    return None, "ursula binary not found; pass --ursula-bin or --build-rust"


def _find_rust_flow2_and_vocoder(
    models_dir: Path,
    matrix_result: Dict[str, Any],
    repo_root: Path = REPO_ROOT,
) -> Tuple[Optional[Path], Optional[Path]]:
    flow_candidates = [
        models_dir / "ursula_flow2_reflow_gold.bin",
        repo_root / "models" / "ursula_flow2_reflow_gold.bin",
        repo_root / "models" / "ursula_flow2_synthv_99.bin",
        repo_root / "models" / "ursula_flow2_29.bin",
    ]
    flow_path = next((p for p in flow_candidates if p.is_file()), None)

    voc_path: Optional[Path] = None
    uni = matrix_result.get("artifacts", {}).get("ursula_voxvoc03_uni_48k.bin", {})
    if uni.get("status") == "OK":
        hdr = (uni.get("format_check") or {}).get("header") or {}
        if hdr.get("n_mels") == 80:
            cand = Path(uni["path"])
            if cand.is_file():
                voc_path = cand

    if voc_path is None:
        voc_candidates = [
            repo_root / "models" / "ursula_voxvoc03_80_clean_gan_48k.bin",
            repo_root / "models" / "ursula_voxvoc03_80_gold_48k.bin",
            repo_root / "models" / "ursula_vocos_v2_48k.bin",
        ]
        voc_path = next((p for p in voc_candidates if p.is_file()), None)

    return flow_path, voc_path


def run_rust_check(
    models_dir: Path,
    matrix_result: Dict[str, Any],
    out_dir: Optional[Path],
    ursula_bin: Optional[str] = None,
    build_rust: bool = False,
    self_test_passed: Optional[bool] = None,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Run optional `ursula` CLI smoke checks for `voice-dna`, `npc`, and self-test status."""
    base_cmd, err = _resolve_ursula_cmd(ursula_bin, build_rust=build_rust, repo_root=repo_root)
    report: Dict[str, Any] = {
        "requested": True,
        "command": base_cmd,
        "build_rust": build_rust,
        "status": "SKIPPED",
        "error": err,
        "checks": {
            "help": {"status": "SKIPPED"},
            "voice_dna": {"status": "SKIPPED"},
            "npc": {"status": "SKIPPED"},
            "self_test": {
                "status": "OK" if self_test_passed is True else ("FAILED" if self_test_passed is False else "SKIPPED")
            },
        },
    }
    if base_cmd is None:
        return report

    def _exec(subargs: Sequence[str], timeout_s: int = 180) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*base_cmd, *subargs],
            cwd=str(repo_root),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )

    # 1. --help check confirms voice-dna and npc commands are wired.
    try:
        help_res = _exec(["--help"], timeout_s=300 if build_rust else 30)
    except (OSError, subprocess.SubprocessError) as exc:
        report["status"] = "FAILED"
        report["error"] = f"failed invoking ursula --help: {exc}"
        report["checks"]["help"] = {"status": "FAILED", "error": str(exc)}
        return report

    if help_res.returncode != 0 or "voice-dna" not in help_res.stdout or "npc" not in help_res.stdout:
        report["status"] = "FAILED"
        report["error"] = "ursula --help did not expose voice-dna and npc subcommands"
        report["checks"]["help"] = {
            "status": "FAILED",
            "returncode": help_res.returncode,
            "stderr": help_res.stderr.strip()[:500],
        }
        return report
    report["checks"]["help"] = {"status": "OK", "returncode": 0}

    with tempfile.TemporaryDirectory(prefix="ursula_s5_rust_") as td:
        tmp = Path(td)
        wav_in = tmp / "ref.wav"
        dna_out = tmp / "ref.dna"
        _write_test_sine_wav(wav_in)

        # 2. voice-dna check
        dna_res = _exec(["voice-dna", str(wav_in), str(dna_out), "--name", "s5_smoke", "--json"])
        dna_ok = False
        dna_detail: Dict[str, Any] = {"returncode": dna_res.returncode}
        if dna_res.returncode == 0 and dna_out.is_file() and dna_out.read_bytes()[:8] == b"URSDNA1\0":
            try:
                parsed = json.loads(dna_res.stdout)
                dna_ok = bool(parsed.get("ok"))
                dna_detail["bytes"] = parsed.get("bytes")
                dna_detail["ms"] = parsed.get("ms")
            except json.JSONDecodeError:
                dna_detail["error"] = "voice-dna --json emitted invalid JSON"
        else:
            dna_detail["error"] = (dna_res.stderr or dna_res.stdout).strip()[:500]
        dna_detail["status"] = "OK" if dna_ok else "FAILED"
        report["checks"]["voice_dna"] = dna_detail

        # 3. npc check (only when compatible flow2 + vocoder exist)
        flow_path, voc_path = _find_rust_flow2_and_vocoder(models_dir, matrix_result, repo_root=repo_root)
        if flow_path is None or voc_path is None:
            report["checks"]["npc"] = {
                "status": "SKIPPED",
                "reason": "missing compatible flow2 or 80-mel vocoder model",
                "flow2_path": str(flow_path) if flow_path else None,
                "vocoder_path": str(voc_path) if voc_path else None,
            }
        else:
            npc_wav = (out_dir / "ursula_matrix_audition_npc.wav") if out_dir is not None else (tmp / "npc.wav")
            npc_wav.parent.mkdir(parents=True, exist_ok=True)
            npc_cmd = [
                "npc",
                str(flow_path),
                str(voc_path),
                "0",
                "Welcome to the harbor, traveler.",
                str(npc_wav),
                "--json",
            ]
            if dna_ok:
                npc_cmd.extend(["--dna", str(dna_out)])
            npc_res = _exec(npc_cmd)
            npc_ok = npc_res.returncode == 0 and npc_wav.is_file() and npc_wav.stat().st_size > 44
            npc_detail: Dict[str, Any] = {
                "status": "OK" if npc_ok else "FAILED",
                "returncode": npc_res.returncode,
                "flow2_path": str(flow_path),
                "vocoder_path": str(voc_path),
                "out_wav": str(npc_wav) if npc_ok else None,
            }
            if npc_ok:
                npc_detail["wav_bytes"] = npc_wav.stat().st_size
            else:
                npc_detail["error"] = (npc_res.stderr or npc_res.stdout).strip()[:500]
            report["checks"]["npc"] = npc_detail

    failed = any(c.get("status") == "FAILED" for c in report["checks"].values())
    report["status"] = "FAILED" if failed else "OK"
    report["error"] = None if not failed else "one or more rust checks failed"
    return report


# ---------------------------------------------------------------------------
# Synthetic Artifact Builders & Built-in `--self-test`
# ---------------------------------------------------------------------------


def _write_sidecar(path: Path) -> str:
    digest = sha256_file_hex(path)
    Path(f"{path}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def build_synthetic_ursspk01(
    path: Path,
    dims: Tuple[int, int, int, int] = (16, 8, 16, 8),
    write_sidecar: bool = True,
) -> Path:
    n_mels, channels, mfa_dim, emb_dim = dims
    expected_payload, _ = ursspk01_expected_bytes(n_mels, channels, mfa_dim, emb_dim)
    hdr = struct.pack(URSSPK01_HEADER_FMT, URSSPK01_MAGIC, n_mels, channels, mfa_dim, emb_dim)
    body_len = expected_payload - len(hdr)
    body = bytes((i * 17) & 0xFF for i in range(body_len))
    payload = hdr + body
    footer = hashlib.sha256(payload).digest()
    path.write_bytes(payload + footer)
    if write_sidecar:
        _write_sidecar(path)
    return path


def build_synthetic_voxspk01(
    path: Path,
    dims: Tuple[int, int, int, int, int, int, int, int, int, int] = (8, 2, 3, 4, 8, 8, 16, 2, 3, 16),
    write_sidecar: bool = True,
) -> Path:
    expected_payload, _ = voxspk01_expected_bytes(*dims)
    hdr = struct.pack(VOXSPK01_HEADER_FMT, VOXSPK01_MAGIC, *dims)
    body_len = expected_payload - len(hdr)
    body = bytes((i * 31) & 0xFF for i in range(body_len))
    payload = hdr + body
    footer = hashlib.sha256(payload).digest()
    path.write_bytes(payload + footer)
    if write_sidecar:
        _write_sidecar(path)
    return path


def build_synthetic_voxvoc02(
    path: Path,
    n_mels: int = 16,
    dim: int = 8,
    hidden_dim: int = 16,
    n_blocks: int = 2,
    dw_kernel: int = 3,
    embed_kernel: int = 3,
    n_fft: int = 64,
    hop_length: int = 16,
    sample_rate: int = 48000,
    n_harmonics: int = 4,
    flags: int = 31,
    reserved: int = 0,
    write_sidecar: bool = True,
) -> Path:
    in_channels = n_mels + 2
    head_out_dim = 4 * (n_fft // 2 + 1)
    expected_total = voxvoc02_expected_bytes(
        n_mels=n_mels,
        dim=dim,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dw_kernel=dw_kernel,
        embed_kernel=embed_kernel,
        n_fft=n_fft,
        hop_length=hop_length,
        sample_rate=sample_rate,
        in_channels=in_channels,
        head_out_dim=head_out_dim,
    )
    hdr = struct.pack(
        VOXVOC_HEADER_FMT,
        VOXVOC02_MAGIC,
        n_mels,
        dim,
        hidden_dim,
        n_blocks,
        dw_kernel,
        embed_kernel,
        n_fft,
        hop_length,
        sample_rate,
        n_harmonics,
        in_channels,
        head_out_dim,
        flags,
        reserved,
    )
    body = bytes((i * 13) & 0xFF for i in range(expected_total - len(hdr)))
    path.write_bytes(hdr + body)
    if write_sidecar:
        _write_sidecar(path)
    return path


def _flip_one_bit(path: Path, offset: int) -> None:
    raw = bytearray(path.read_bytes())
    raw[offset] ^= 0x01
    path.write_bytes(bytes(raw))


def run_self_test() -> Dict[str, Any]:
    """Run synthetic valid + 1-bit-tampered verification checks in a temp directory."""
    cases: List[Dict[str, Any]] = []

    def _record(name: str, passed: bool, detail: str = "") -> None:
        cases.append({"case": name, "passed": passed, "detail": detail})

    # 1. Exact default-dimension byte contracts
    _, u_def = ursspk01_expected_bytes(*URSSPK01_DEFAULT_DIMS)
    _record(
        "default_bytes_ursspk01",
        u_def == URSSPK01_DEFAULT_BYTES,
        f"computed={u_def} expected={URSSPK01_DEFAULT_BYTES}",
    )
    _, s_def = voxspk01_expected_bytes(*VOXSPK01_DEFAULT_DIMS)
    _record(
        "default_bytes_voxspk01",
        s_def == VOXSPK01_DEFAULT_BYTES,
        f"computed={s_def} expected={VOXSPK01_DEFAULT_BYTES}",
    )
    v80_def = voxvoc02_expected_bytes(80, 384, 1152, 10, 7, 7, 1024, 240, 48000, 82, 2052)
    _record(
        "default_bytes_voxvoc02_80",
        v80_def == VOXVOC02_DEFAULT_80_BYTES,
        f"computed={v80_def} expected={VOXVOC02_DEFAULT_80_BYTES}",
    )
    v128_def = voxvoc02_expected_bytes(128, 384, 1152, 10, 7, 7, 2048, 240, 48000, 130, 4100)
    _record(
        "default_bytes_voxvoc02_128",
        v128_def == VOXVOC02_DEFAULT_128_BYTES,
        f"computed={v128_def} expected={VOXVOC02_DEFAULT_128_BYTES}",
    )

    with tempfile.TemporaryDirectory(prefix="ursula_s5_selftest_") as td:
        tmp = Path(td)

        # 2. Valid synthetic URSSPK01 / VOXSPK01 / VOXVOC02
        u_ok = build_synthetic_ursspk01(tmp / "u_ok.bin")
        r = verify_artifact(u_ok, "ursspk01")
        _record("ursspk01_valid", r["status"] == "OK" and r["sidecar_status"] == "OK", str(r["status"]))

        s_ok = build_synthetic_voxspk01(tmp / "s_ok.bin")
        r = verify_artifact(s_ok, "voxspk01")
        _record("voxspk01_valid", r["status"] == "OK" and r["sidecar_status"] == "OK", str(r["status"]))

        v_ok = build_synthetic_voxvoc02(tmp / "v_ok.bin", write_sidecar=True)
        r = verify_artifact(v_ok, "voxvoc02")
        _record("voxvoc02_valid_with_sidecar", r["status"] == "OK" and r["sidecar_status"] == "OK", str(r["status"]))

        v_noside = build_synthetic_voxvoc02(tmp / "v_noside.bin", write_sidecar=False)
        r = verify_artifact(v_noside, "voxvoc02")
        _record(
            "voxvoc02_valid_no_sidecar",
            r["status"] == "OK" and r["sidecar_status"] == "MISSING",
            f"{r['status']}/{r['sidecar_status']}",
        )

        # 3. 1-bit flip tampering checks (must fail!)
        u_bad = build_synthetic_ursspk01(tmp / "u_bad.bin", write_sidecar=False)
        _flip_one_bit(u_bad, URSSPK01_HEADER_BYTES + 3)
        r = verify_artifact(u_bad, "ursspk01")
        _record("ursspk01_1bit_payload_flip_fails", r["status"] == "BAD_HASH", str(r["status"]))

        u_bad_ftr = build_synthetic_ursspk01(tmp / "u_bad_ftr.bin", write_sidecar=False)
        _flip_one_bit(u_bad_ftr, -5)
        r = verify_artifact(u_bad_ftr, "ursspk01")
        _record("ursspk01_1bit_footer_flip_fails", r["status"] == "BAD_HASH", str(r["status"]))

        s_bad = build_synthetic_voxspk01(tmp / "s_bad.bin", write_sidecar=False)
        _flip_one_bit(s_bad, VOXSPK01_HEADER_BYTES + 2)
        r = verify_artifact(s_bad, "voxspk01")
        _record("voxspk01_1bit_payload_flip_fails", r["status"] == "BAD_HASH", str(r["status"]))

        s_bad_ftr = build_synthetic_voxspk01(tmp / "s_bad_ftr.bin", write_sidecar=False)
        _flip_one_bit(s_bad_ftr, -1)
        r = verify_artifact(s_bad_ftr, "voxspk01")
        _record("voxspk01_1bit_footer_flip_fails", r["status"] == "BAD_HASH", str(r["status"]))

        v_bad_side = build_synthetic_voxvoc02(tmp / "v_bad_side.bin", write_sidecar=True)
        _flip_one_bit(v_bad_side, VOXVOC_HEADER_BYTES + 7)
        r = verify_artifact(v_bad_side, "voxvoc02")
        _record("voxvoc02_1bit_sidecar_flip_fails", r["status"] == "BAD_HASH", str(r["status"]))

        v_bad_magic = build_synthetic_voxvoc02(tmp / "v_bad_magic.bin", write_sidecar=False)
        _flip_one_bit(v_bad_magic, 0)
        r = verify_artifact(v_bad_magic, "voxvoc02")
        _record("voxvoc02_1bit_magic_flip_fails", r["status"] == "BAD_FORMAT", str(r["status"]))

        # 4. Missing optional artifact cleanly reports MISSING
        r = verify_artifact(tmp / "does_not_exist.bin", "ursspk01", optional=True)
        _record("missing_artifact_reported", r["status"] == "MISSING" and not r["exists"], str(r["status"]))

    passed_all = all(c["passed"] for c in cases)
    return {
        "passed": passed_all,
        "total": len(cases),
        "failed": sum(1 for c in cases if not c["passed"]),
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify downloaded Ursula Colab voice-matrix binaries, SHA-256 sidecars, and optional Rust CLI smoke checks."
    )
    parser.add_argument(
        "--models-dir",
        default=DEFAULT_MODELS_DIR,
        help=f"Directory containing downloaded Colab artifacts (default: {DEFAULT_MODELS_DIR}).",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"Directory for optional audition WAVs and report assets (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write the structured JSON verification report.",
    )
    parser.add_argument(
        "--rust-check",
        action="store_true",
        help="Invoke `ursula` CLI to verify `voice-dna` and `npc` load cleanly.",
    )
    parser.add_argument(
        "--build-rust",
        action="store_true",
        help="Allow `cargo run --release` fallback if no prebuilt `ursula` binary is found.",
    )
    parser.add_argument(
        "--ursula-bin",
        default=None,
        help="Explicit path to prebuilt `ursula` CLI binary for --rust-check.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any expected artifact is MISSING.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic valid/1-bit-tampered tests in a temp directory.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    models_dir = Path(args.models_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()

    report: Dict[str, Any] = {
        "schema_version": "ursula.verify_trained_matrix_local.v1",
        "models_dir": str(models_dir),
        "out_dir": str(out_dir),
        "self_test": None,
        "matrix": None,
        "rust_check": None,
        "ok": True,
    }

    if args.self_test:
        st = run_self_test()
        report["self_test"] = st
        if not st["passed"]:
            report["ok"] = False

    if not args.self_test or args.rust_check:
        matrix = verify_models_dir(models_dir)
        report["matrix"] = matrix
        if matrix["has_corruption"]:
            report["ok"] = False
        if args.strict and matrix["counts"].get("MISSING", 0) > 0:
            report["ok"] = False

        if args.rust_check:
            st_passed = report["self_test"]["passed"] if report["self_test"] is not None else None
            rc = run_rust_check(
                models_dir=models_dir,
                matrix_result=matrix,
                out_dir=out_dir,
                ursula_bin=args.ursula_bin,
                build_rust=args.build_rust,
                self_test_passed=st_passed,
            )
            report["rust_check"] = rc
            if rc["status"] == "FAILED":
                report["ok"] = False

    json_text = json.dumps(report, indent=2)
    if args.out_json:
        out_json_path = Path(args.out_json).expanduser()
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json_text + "\n", encoding="utf-8")

    print(json_text)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
