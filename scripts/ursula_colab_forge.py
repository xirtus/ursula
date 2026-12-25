#!/usr/bin/env python3
"""Ursula Colab -> Rust -> GitHub Release Factory Forge.

Pure Python standard-library automation script that validates and packages a
Colab vocoder training bundle end-to-end:
  1. Streams and verifies SHA-256 of <bundle.zip> (exit 1 on mismatch).
  2. Safely extracts *.bin, metrics_history.json, and ab_step_*/*.wav with
     strict zip-slip and symlink rejection.
  3. Inspects VOXVOC01 / VOXVOC02 64-byte binary headers (<8s14I).
  4. Runs pure-Rust `ursula sing` E2E smoke test (and compares against baseline
     models/ursula_vocos_48k.bin if present), measuring wall ms, RTF, peak dBFS,
     RMS dBFS, and ZCR Hz.
  5. Computes ZCR/peak/RMS stats across all ab_step_*/*_{ref,voxvoc02}.wav pairs.
  6. Emits clean JSON (--json) or a human-readable summary table.
  7. Optionally creates a GitHub Release via `gh release create` while
     preserving any --license-note verbatim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

VOXVOC01_MAGIC = b"VOXVOC01"
VOXVOC02_MAGIC = b"VOXVOC02"
VOXVOC_HEADER_BYTES = 64
VOXVOC_HEADER_STRUCT = struct.Struct("<8s14I")

FLAG_NAMES = {
    1 << 0: "FLAG_CARRIER_COVERAGE_MASK",
    1 << 1: "FLAG_NOISE_RESIDUAL_WEIGHT",
}

DEFAULT_LYRICS = "la ah oh ee oo"
DEFAULT_MIDI = "60,62,64,65,67"
DEFAULT_URSULA_BIN = "crates/ursula-engine/target/release/ursula"
DEFAULT_FLOW_BIN = "models/ursula_flow2_22.bin"
DEFAULT_BASELINE_VOCODER = "models/ursula_vocos_48k.bin"
DEFAULT_REPO = "xirtus/ursula"
_DEFAULT_SIBLING_PMS_ROOT = Path(__file__).resolve().parent.parent.parent / "pms-education"
DEFAULT_PMS_ROOT = os.environ.get("PMS_ROOT") or str(_DEFAULT_SIBLING_PMS_ROOT)
DEFAULT_ECHOGRAM_MAX_PAIRS = 8
DEFAULT_ECHOGRAM_TIMEOUT_S = 180
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
RTF_RE = re.compile(r"RTF=([0-9]+(?:\.[0-9]+)?)x")
AB_REF_RE = re.compile(r"^(.+)_ref\.wav$", re.IGNORECASE)
STEP_NUM_RE = re.compile(r"(\d+)$")
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")

_ECHOGRAM_JEPA_BATCH_SCRIPT = r"""
import json, math, sys, time
from pathlib import Path

payload = json.loads(sys.stdin.read())
pairs = payload.get("pairs", [])

from tools.jepa_opt.echogram import analyze_with_void_score

jepa_model = None
jepa_available = False
jepa_error = None
try:
    from tools.jepa_opt.jepa_model import get_default_model
    jepa_model = get_default_model()
    jepa_available = True
except Exception as exc:
    jepa_error = str(exc)

t0_all = time.perf_counter()
results = []
for item in pairs:
    ref_p = Path(item["ref_path"])
    cand_p = Path(item["cand_path"])
    entry = {
        "step_dir": item["step_dir"],
        "step_label": item["step_label"],
        "stem": item["stem"],
        "ref_file": item["ref_file"],
        "cand_file": item["cand_file"],
    }
    try:
        metrics, vs = analyze_with_void_score(cand_p, ref_p)
        v_score = round(float(vs["score"]), 2)
        issues = list(vs.get("reasons", []))
        if issues or v_score < 60.0:
            status = "FAIL"
        elif v_score < 80.0:
            status = "WARN"
        else:
            status = "CLEAN"

        penalties = vs.get("penalties", {})
        piriform_pen = float(penalties.get("missing_piriform_shadow", 0.0))
        e_cp_score = round(max(0.0, min(100.0, 100.0 * (1.0 - piriform_pen / 6.0))), 2)
        eres_pen = float(penalties.get("e_res_mae", 0.0))
        e_res_score = round(max(0.0, min(100.0, 100.0 * (1.0 - eres_pen / 25.0))), 2)

        entry.update({
            "void_score": v_score,
            "status": status,
            "issues": issues,
            "e_ih_tilt_diff": round(float(vs.get("tilt_delta_db_per_oct", 0.0)), 2),
            "e_cp_score": e_cp_score,
            "e_gap_clicks": int(metrics.get("e_gap", {}).get("pop_event_count", 0)),
            "e_res_score": e_res_score,
            "e_res_ref_mae_db": round(float(vs.get("e_res_ref_mae_db", 0.0)), 2),
            "piriform_dip_db": round(float(vs.get("piriform_dip_4p3_5p2k_db", 0.0)), 2),
            "jepa_distance": None,
            "jepa_similarity": None,
        })

        if jepa_model is not None:
            js = jepa_model.score_pair(
                ref_p,
                cand_p,
                engine="vox",
                instrument="vocoder",
                include_anomalies=False,
            )
            dist = float(js.composite_energy)
            if not math.isfinite(dist):
                dist = 0.0
            sim = math.exp(-max(0.0, dist))
            entry["jepa_distance"] = round(dist, 4)
            entry["jepa_similarity"] = round(sim, 4)
            entry["jepa_latent_l2"] = round(float(js.latent_l2), 4)
            entry["jepa_mel_l1_db"] = round(float(js.mel_l1_db), 3)
            entry["jepa_phase_err"] = round(float(js.phase_coherence_err), 4)
    except Exception as exc:
        entry.update({
            "void_score": None,
            "status": "FAIL",
            "issues": ["WAV_ERROR"],
            "e_ih_tilt_diff": None,
            "e_cp_score": None,
            "e_gap_clicks": None,
            "e_res_score": None,
            "jepa_distance": None,
            "jepa_similarity": None,
            "error": str(exc),
        })
    results.append(entry)

out = {
    "jepa_available": jepa_available,
    "jepa_error": jepa_error,
    "compute_ms": round((time.perf_counter() - t0_all) * 1000.0, 1),
    "pairs": results,
}
print(json.dumps(out))
"""


class ForgeError(RuntimeError):
    """Domain error mapped to exit code 1."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_bundle_sha256(bundle_path: Path, expected_sha256: str | None) -> dict[str, Any]:
    if not bundle_path.is_file():
        raise ForgeError(f"bundle not found: {bundle_path}")
    actual = sha256_file(bundle_path)
    expected_norm: str | None = None
    verified: bool | None = None
    if expected_sha256 is not None:
        expected_norm = expected_sha256.strip().lower()
        if not SHA256_RE.match(expected_norm):
            raise ForgeError(f"invalid --expected-sha256 hex digest: {expected_sha256!r}")
        if actual != expected_norm:
            raise ForgeError(
                f"SHA-256 mismatch for {bundle_path.name}: expected {expected_norm}, got {actual}"
            )
        verified = True
    return {
        "path": str(bundle_path.resolve()),
        "name": bundle_path.name,
        "byte_size": bundle_path.stat().st_size,
        "sha256": actual,
        "expected_sha256": expected_norm,
        "sha256_verified": verified,
    }


def _validate_zip_member_path(raw_name: str, extract_root: Path) -> Path:
    if "\x00" in raw_name:
        raise ForgeError(f"zip-slip rejected (NUL byte in entry name): {raw_name!r}")
    if "\\" in raw_name:
        raise ForgeError(f"zip-slip rejected (backslash in entry name): {raw_name!r}")
    if raw_name.startswith("/") or WINDOWS_DRIVE_RE.match(raw_name):
        raise ForgeError(f"zip-slip rejected (absolute path): {raw_name!r}")
    posix = PurePosixPath(raw_name)
    if posix.is_absolute():
        raise ForgeError(f"zip-slip rejected (absolute posix path): {raw_name!r}")
    if any(part == ".." for part in posix.parts):
        raise ForgeError(f"zip-slip rejected (parent traversal): {raw_name!r}")
    clean_parts = [p for p in posix.parts if p not in ("", ".")]
    target = extract_root.joinpath(*clean_parts).resolve()
    root_resolved = extract_root.resolve()
    if target != root_resolved and not target.is_relative_to(root_resolved):
        raise ForgeError(f"zip-slip rejected (escapes extraction root): {raw_name!r}")
    return target


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return mode == 0o120000


def _should_extract(raw_name: str) -> bool:
    posix = PurePosixPath(raw_name)
    parts = [p for p in posix.parts if p not in ("", ".")]
    if not parts:
        return False
    name = parts[-1]
    lower = name.lower()
    if lower.endswith(".bin"):
        return True
    if lower == "metrics_history.json":
        return True
    if lower.endswith(".wav") and len(parts) >= 2 and parts[-2].startswith("ab_step_"):
        return True
    return False


def safe_extract_bundle(bundle_path: Path, extract_dir: Path) -> dict[str, list[Path]]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, list[Path]] = {
        "bins": [],
        "metrics_history": [],
        "ab_wavs": [],
    }
    try:
        zf = zipfile.ZipFile(bundle_path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise ForgeError(f"failed to open zip bundle {bundle_path}: {exc}") from exc

    with zf:
        infos = zf.infolist()
        # Validate every entry up front so traversal attempts fail even on non-selected names.
        validated: list[tuple[zipfile.ZipInfo, Path]] = []
        for info in infos:
            target = _validate_zip_member_path(info.filename, extract_dir)
            if _is_symlink(info):
                raise ForgeError(f"zip-slip rejected (symlink entry): {info.filename!r}")
            validated.append((info, target))

        seen_targets: set[Path] = set()
        for info, target in validated:
            if info.is_dir() or not _should_extract(info.filename):
                continue
            if target in seen_targets:
                raise ForgeError(f"duplicate extracted entry path in zip: {info.filename!r}")
            seen_targets.add(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            lower = target.name.lower()
            if lower.endswith(".bin"):
                extracted["bins"].append(target)
            elif lower == "metrics_history.json":
                extracted["metrics_history"].append(target)
            elif lower.endswith(".wav"):
                extracted["ab_wavs"].append(target)

    for key in extracted:
        extracted[key].sort()
    return extracted


def decode_flag_names(flags: int) -> list[str]:
    names: list[str] = []
    for bit in range(32):
        mask = 1 << bit
        if flags & mask:
            names.append(FLAG_NAMES.get(mask, f"UNKNOWN_BIT_{bit}"))
    return names


def inspect_vocoder_header(bin_path: Path) -> dict[str, Any]:
    byte_size = bin_path.stat().st_size
    if byte_size < VOXVOC_HEADER_BYTES:
        raise ForgeError(
            f"vocoder binary too small ({byte_size} B < {VOXVOC_HEADER_BYTES} B): {bin_path}"
        )
    with bin_path.open("rb") as f:
        hdr = f.read(VOXVOC_HEADER_BYTES)
    (
        magic_raw,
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
    ) = VOXVOC_HEADER_STRUCT.unpack(hdr)

    if magic_raw not in (VOXVOC01_MAGIC, VOXVOC02_MAGIC):
        raise ForgeError(
            f"unsupported vocoder magic {magic_raw!r} in {bin_path} (expected VOXVOC01 or VOXVOC02)"
        )
    if n_fft < 2 or (n_fft & (n_fft - 1)) != 0:
        raise ForgeError(f"invalid n_fft={n_fft} in {bin_path} (must be power of two >= 2)")
    if hop_length == 0 or hop_length > n_fft or (n_fft - hop_length) % 2 != 0:
        raise ForgeError(f"invalid hop_length={hop_length} for n_fft={n_fft} in {bin_path}")
    if in_channels != n_mels + 2:
        raise ForgeError(f"invalid in_channels={in_channels} != n_mels({n_mels}) + 2 in {bin_path}")
    expected_head = 4 * (n_fft // 2 + 1)
    if head_out_dim != expected_head:
        raise ForgeError(
            f"invalid head_out_dim={head_out_dim} != 4*(n_fft/2+1)={expected_head} in {bin_path}"
        )
    if dim == 0 or hidden_dim == 0 or dw_kernel == 0 or embed_kernel == 0 or sample_rate == 0:
        raise ForgeError(f"invalid zero dimension in header of {bin_path}")

    return {
        "path": str(bin_path),
        "file_name": bin_path.name,
        "magic": magic_raw.decode("ascii"),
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
        "flag_names": decode_flag_names(flags),
        "reserved": reserved,
        "byte_size": byte_size,
        "sha256": sha256_file(bin_path),
    }


def _read_wav_ieee_or_extensible(wav_path: Path) -> tuple[list[float], int, int, int]:
    """Fallback RIFF/WAVE reader for IEEE float32 or WAVE_FORMAT_EXTENSIBLE."""
    data = wav_path.read_bytes()
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ForgeError(f"not a valid RIFF/WAVE file: {wav_path}")
    pos = 12
    audio_fmt: int | None = None
    channels = 0
    sample_rate = 0
    bits = 0
    pcm_bytes: bytes | None = None
    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        pos += 8
        if pos + chunk_size > len(data):
            raise ForgeError(f"truncated WAV chunk {chunk_id!r} in {wav_path}")
        payload = data[pos : pos + chunk_size]
        pos += chunk_size + (chunk_size & 1)
        if chunk_id == b"fmt " and chunk_size >= 16:
            audio_fmt, channels, sample_rate, _byte_rate, _block_align, bits = struct.unpack_from(
                "<HHIIHH", payload, 0
            )
            if audio_fmt == 0xFFFE and chunk_size >= 40:
                audio_fmt = struct.unpack_from("<H", payload, 24)[0]
        elif chunk_id == b"data":
            pcm_bytes = payload
    if audio_fmt is None or pcm_bytes is None or channels <= 0 or sample_rate <= 0:
        raise ForgeError(f"incomplete WAV headers in {wav_path}")
    samples = _decode_samples(pcm_bytes, audio_fmt, channels, bits, wav_path)
    return samples, sample_rate, channels, bits


def _decode_samples(
    raw: bytes, audio_fmt: int, channels: int, bits: int, wav_path: Path
) -> list[float]:
    sample_bytes = bits // 8
    frame_bytes = channels * sample_bytes
    if frame_bytes <= 0:
        raise ForgeError(f"invalid WAV frame geometry ({channels}ch, {bits}b) in {wav_path}")
    n_frames = len(raw) // frame_bytes
    mono: list[float] = []
    inv_ch = 1.0 / float(channels)

    if audio_fmt == 3 and bits == 32:
        vals = struct.unpack(f"<{n_frames * channels}f", raw[: n_frames * frame_bytes])
        for i in range(0, len(vals), channels):
            s = sum(vals[i : i + channels]) * inv_ch
            mono.append(s if math.isfinite(s) else 0.0)
        return mono

    if audio_fmt == 1 and bits == 8:
        for i in range(0, n_frames * channels, channels):
            s = sum((raw[i + c] - 128) / 128.0 for c in range(channels)) * inv_ch
            mono.append(s)
        return mono

    if audio_fmt == 1 and bits == 16:
        vals = struct.unpack(f"<{n_frames * channels}h", raw[: n_frames * frame_bytes])
        scale = 1.0 / 32768.0
        for i in range(0, len(vals), channels):
            mono.append(sum(vals[i : i + channels]) * scale * inv_ch)
        return mono

    if audio_fmt == 1 and bits == 24:
        scale = 1.0 / 8388608.0
        for fi in range(n_frames):
            base = fi * frame_bytes
            acc = 0.0
            for c in range(channels):
                off = base + c * 3
                v = raw[off] | (raw[off + 1] << 8) | (raw[off + 2] << 16)
                if v & 0x800000:
                    v -= 0x1000000
                acc += v * scale
            mono.append(acc * inv_ch)
        return mono

    if audio_fmt == 1 and bits == 32:
        vals = struct.unpack(f"<{n_frames * channels}i", raw[: n_frames * frame_bytes])
        scale = 1.0 / 2147483648.0
        for i in range(0, len(vals), channels):
            mono.append(sum(vals[i : i + channels]) * scale * inv_ch)
        return mono

    raise ForgeError(f"unsupported WAV format tag={audio_fmt} bits={bits} in {wav_path}")


def read_wav_mono(wav_path: Path) -> tuple[list[float], int, int, int]:
    try:
        with wave.open(str(wav_path), "rb") as w:
            channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            sample_rate = w.getframerate()
            n_frames = w.getnframes()
            raw = w.readframes(n_frames)
        samples = _decode_samples(raw, 1, channels, sampwidth * 8, wav_path)
        return samples, sample_rate, channels, sampwidth * 8
    except wave.Error:
        return _read_wav_ieee_or_extensible(wav_path)


def compute_wav_metrics(wav_path: Path) -> dict[str, Any]:
    samples, sample_rate, channels, bit_depth = read_wav_mono(wav_path)
    n = len(samples)
    duration_s = n / float(sample_rate) if sample_rate > 0 else 0.0
    if n == 0:
        return {
            "path": str(wav_path),
            "sample_rate": sample_rate,
            "channels": channels,
            "bit_depth": bit_depth,
            "n_frames": 0,
            "duration_s": 0.0,
            "peak": 0.0,
            "peak_dbfs": -240.0,
            "rms": 0.0,
            "rms_dbfs": -240.0,
            "zcr_hz": 0.0,
            "clipped_samples": 0,
        }

    peak = 0.0
    sum_sq = 0.0
    clipped = 0
    crossings = 0
    prev_neg = math.isfinite(samples[0]) and samples[0] < 0.0
    for idx, s in enumerate(samples):
        a = abs(s)
        if a > peak:
            peak = a
        if a >= 0.999:
            clipped += 1
        sum_sq += s * s
        if idx > 0:
            neg = math.isfinite(s) and s < 0.0
            if neg != prev_neg:
                crossings += 1
            prev_neg = neg

    rms = math.sqrt(sum_sq / float(n))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    # Matches crates/ursula-engine/src/verify.rs::compute_zcr_hz (full-cycle Hz).
    zcr_hz = (
        0.5 * float(sample_rate) * float(crossings) / float(n - 1)
        if n >= 2 and sample_rate > 0
        else 0.0
    )

    return {
        "path": str(wav_path),
        "sample_rate": sample_rate,
        "channels": channels,
        "bit_depth": bit_depth,
        "n_frames": n,
        "duration_s": round(duration_s, 4),
        "peak": round(peak, 6),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms": round(rms, 6),
        "rms_dbfs": round(rms_dbfs, 2),
        "zcr_hz": round(zcr_hz, 2),
        "clipped_samples": clipped,
    }


def collect_ab_pair_paths(ab_wavs: list[Path], extract_dir: Path) -> list[dict[str, Any]]:
    by_dir: dict[Path, dict[str, Path]] = {}
    for wav in ab_wavs:
        by_dir.setdefault(wav.parent, {})[wav.name] = wav

    found: list[dict[str, Any]] = []
    for parent in sorted(by_dir):
        files = by_dir[parent]
        step_dir = parent.name
        rel_dir = str(parent.relative_to(extract_dir))
        for name in sorted(files):
            m = AB_REF_RE.match(name)
            if not m:
                continue
            stem = m.group(1)
            cand_path = files.get(f"{stem}_voxvoc02.wav") or files.get(f"{stem}_voxvoc01.wav")
            if cand_path is None:
                continue
            ref_path = files[name]
            found.append(
                {
                    "step_dir": rel_dir,
                    "step_label": step_dir,
                    "stem": stem,
                    "ref_file": ref_path.name,
                    "cand_file": cand_path.name,
                    "ref_path": ref_path,
                    "cand_path": cand_path,
                }
            )
    return found


def _step_sort_key(step_label: str) -> tuple[int, str]:
    m = STEP_NUM_RE.search(step_label)
    return (int(m.group(1)) if m else -1, step_label)


def select_echogram_pairs(pair_paths: list[dict[str, Any]], max_pairs: int) -> list[dict[str, Any]]:
    if max_pairs <= 0 or not pair_paths:
        return []
    # Prioritize latest ab_step_* descending, then natural stem order ascending within a step.
    by_step: dict[str, list[dict[str, Any]]] = {}
    for item in pair_paths:
        by_step.setdefault(item["step_label"], []).append(item)
    ordered_steps = sorted(by_step.keys(), key=_step_sort_key, reverse=True)
    selected: list[dict[str, Any]] = []
    for step_label in ordered_steps:
        for item in sorted(by_step[step_label], key=lambda x: x["stem"]):
            selected.append(item)
            if len(selected) >= max_pairs:
                return selected
    return selected


def _empty_echogram_report(
    *,
    available: bool,
    reason: str | None,
    pms_root: Path | None,
    pairs_total: int = 0,
    jepa_available: bool = False,
) -> dict[str, Any]:
    return {
        "available": available,
        "reason": reason,
        "pms_root": str(pms_root) if pms_root is not None else None,
        "jepa_available": jepa_available,
        "pairs_total": pairs_total,
        "pairs_evaluated": 0,
        "pairs_errored": 0,
        "mean_void_score": None,
        "min_void_score": None,
        "clean_count": 0,
        "warn_count": 0,
        "fail_count": 0,
        "vacuum_void_count": 0,
        "white_hiss_count": 0,
        "mean_jepa_score": None,
        "mean_jepa_similarity": None,
        "compute_ms": 0.0,
        "pairs": [],
    }


def _build_pms_python_cmd(script: str) -> list[str]:
    uv = shutil.which("uv")
    if uv:
        return [uv, "run", "--with", "numpy", "--with", "scipy", "python3", "-c", script]
    return [sys.executable or "python3", "-c", script]


def run_echogram_jepa_audit(
    ab_wavs: list[Path],
    extract_dir: Path,
    *,
    pms_root: Path | None,
    enabled: bool = True,
    max_pairs: int = DEFAULT_ECHOGRAM_MAX_PAIRS,
    timeout_s: int = DEFAULT_ECHOGRAM_TIMEOUT_S,
) -> dict[str, Any]:
    pair_paths = collect_ab_pair_paths(ab_wavs, extract_dir)
    total_pairs = len(pair_paths)

    if not enabled:
        return _empty_echogram_report(
            available=False,
            reason="--no-echogram set",
            pms_root=pms_root,
            pairs_total=total_pairs,
        )

    if pms_root is None or not (pms_root / "tools" / "jepa_opt" / "echogram.py").is_file():
        return _empty_echogram_report(
            available=False,
            reason=f"pms-education not found at {pms_root}",
            pms_root=pms_root,
            pairs_total=total_pairs,
        )

    selected = select_echogram_pairs(pair_paths, max_pairs)
    if not selected:
        return _empty_echogram_report(
            available=True,
            reason="no ab_step_* pairs found" if total_pairs == 0 else "echogram_max_pairs <= 0",
            pms_root=pms_root,
            pairs_total=total_pairs,
        )

    batch_payload = {
        "pairs": [
            {
                "step_dir": item["step_dir"],
                "step_label": item["step_label"],
                "stem": item["stem"],
                "ref_file": item["ref_file"],
                "cand_file": item["cand_file"],
                "ref_path": str(item["ref_path"].resolve()),
                "cand_path": str(item["cand_path"].resolve()),
            }
            for item in selected
        ]
    }
    cmd = _build_pms_python_cmd(_ECHOGRAM_JEPA_BATCH_SCRIPT)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(batch_payload),
            capture_output=True,
            text=True,
            cwd=str(pms_root),
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _empty_echogram_report(
            available=False,
            reason=f"ECHOGRAM/JEPA batch timed out after {timeout_s}s",
            pms_root=pms_root,
            pairs_total=total_pairs,
        )
    except OSError as exc:
        return _empty_echogram_report(
            available=False,
            reason=f"failed to invoke ECHOGRAM/JEPA subprocess: {exc}",
            pms_root=pms_root,
            pairs_total=total_pairs,
        )

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        tail = " | ".join(detail[-3:]) if detail else f"exit {proc.returncode}"
        return _empty_echogram_report(
            available=False,
            reason=f"ECHOGRAM/JEPA subprocess failed (exit {proc.returncode}): {tail}",
            pms_root=pms_root,
            pairs_total=total_pairs,
        )

    stdout_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not stdout_lines:
        return _empty_echogram_report(
            available=False,
            reason="ECHOGRAM/JEPA subprocess produced empty output",
            pms_root=pms_root,
            pairs_total=total_pairs,
        )

    try:
        parsed = json.loads(stdout_lines[-1])
    except json.JSONDecodeError as exc:
        return _empty_echogram_report(
            available=False,
            reason=f"failed to parse ECHOGRAM/JEPA JSON output: {exc}",
            pms_root=pms_root,
            pairs_total=total_pairs,
        )

    pairs_out = parsed.get("pairs", [])
    void_scores = [p["void_score"] for p in pairs_out if isinstance(p.get("void_score"), (int, float))]
    jepa_dists = [p["jepa_distance"] for p in pairs_out if isinstance(p.get("jepa_distance"), (int, float))]
    jepa_sims = [p["jepa_similarity"] for p in pairs_out if isinstance(p.get("jepa_similarity"), (int, float))]

    clean_count = sum(1 for p in pairs_out if p.get("status") == "CLEAN")
    warn_count = sum(1 for p in pairs_out if p.get("status") == "WARN")
    fail_count = sum(1 for p in pairs_out if p.get("status") == "FAIL")
    errored_count = sum(1 for p in pairs_out if p.get("error"))
    vacuum_count = sum(1 for p in pairs_out if "VACUUM_VOID" in (p.get("issues") or []))
    white_hiss_count = sum(1 for p in pairs_out if "WHITE_HISS_OVERSHOOT" in (p.get("issues") or []))

    return {
        "available": True,
        "reason": None,
        "pms_root": str(pms_root),
        "jepa_available": bool(parsed.get("jepa_available", False)),
        "jepa_error": parsed.get("jepa_error"),
        "pairs_total": total_pairs,
        "pairs_evaluated": len(pairs_out),
        "pairs_errored": errored_count,
        "mean_void_score": round(sum(void_scores) / len(void_scores), 2) if void_scores else None,
        "min_void_score": round(min(void_scores), 2) if void_scores else None,
        "clean_count": clean_count,
        "warn_count": warn_count,
        "fail_count": fail_count,
        "vacuum_void_count": vacuum_count,
        "white_hiss_count": white_hiss_count,
        "mean_jepa_score": round(sum(jepa_dists) / len(jepa_dists), 4) if jepa_dists else None,
        "mean_jepa_similarity": round(sum(jepa_sims) / len(jepa_sims), 4) if jepa_sims else None,
        "compute_ms": float(parsed.get("compute_ms", wall_ms)),
        "wall_ms": wall_ms,
        "pairs": pairs_out,
    }


def summarize_ab_pairs(ab_wavs: list[Path], extract_dir: Path) -> dict[str, Any]:
    pair_paths = collect_ab_pair_paths(ab_wavs, extract_dir)
    pairs: list[dict[str, Any]] = []
    step_ratios: dict[str, list[float]] = {}
    for item in pair_paths:
        ref_path = item["ref_path"]
        cand_path = item["cand_path"]
        ref_m = compute_wav_metrics(ref_path)
        cand_m = compute_wav_metrics(cand_path)
        zcr_ratio = (
            round(cand_m["zcr_hz"] / ref_m["zcr_hz"], 4)
            if ref_m["zcr_hz"] > 0.0
            else None
        )
        rel_dir = item["step_dir"]
        if zcr_ratio is not None:
            step_ratios.setdefault(rel_dir, []).append(zcr_ratio)
        pairs.append(
            {
                "step_dir": rel_dir,
                "stem": item["stem"],
                "ref_file": item["ref_file"],
                "cand_file": item["cand_file"],
                "ref": {
                    "duration_s": ref_m["duration_s"],
                    "sample_rate": ref_m["sample_rate"],
                    "peak_dbfs": ref_m["peak_dbfs"],
                    "rms_dbfs": ref_m["rms_dbfs"],
                    "zcr_hz": ref_m["zcr_hz"],
                },
                "voxvoc02": {
                    "duration_s": cand_m["duration_s"],
                    "sample_rate": cand_m["sample_rate"],
                    "peak_dbfs": cand_m["peak_dbfs"],
                    "rms_dbfs": cand_m["rms_dbfs"],
                    "zcr_hz": cand_m["zcr_hz"],
                },
                "zcr_ratio": zcr_ratio,
                "peak_dbfs_delta": round(cand_m["peak_dbfs"] - ref_m["peak_dbfs"], 2),
                "rms_dbfs_delta": round(cand_m["rms_dbfs"] - ref_m["rms_dbfs"], 2),
                "step_label": item["step_label"],
            }
        )

    ratios = [p["zcr_ratio"] for p in pairs if p["zcr_ratio"] is not None]
    peak_deltas = [p["peak_dbfs_delta"] for p in pairs]
    rms_deltas = [p["rms_dbfs_delta"] for p in pairs]
    by_step = {
        k: {
            "pair_count": len(v),
            "mean_zcr_ratio": round(sum(v) / len(v), 4),
            "max_zcr_ratio": round(max(v), 4),
        }
        for k, v in sorted(step_ratios.items())
    }
    return {
        "pair_count": len(pairs),
        "mean_zcr_ratio": round(sum(ratios) / len(ratios), 4) if ratios else None,
        "min_zcr_ratio": round(min(ratios), 4) if ratios else None,
        "max_zcr_ratio": round(max(ratios), 4) if ratios else None,
        "mean_peak_dbfs_delta": round(sum(peak_deltas) / len(peak_deltas), 2) if peak_deltas else None,
        "mean_rms_dbfs_delta": round(sum(rms_deltas) / len(rms_deltas), 2) if rms_deltas else None,
        "by_step": by_step,
        "pairs": pairs,
    }


def summarize_metrics_history(metrics_path: Path | None) -> dict[str, Any] | None:
    if metrics_path is None or not metrics_path.is_file():
        return None
    try:
        entries = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ForgeError(f"failed to parse {metrics_path}: {exc}") from exc
    if not isinstance(entries, list) or not entries:
        return {"path": str(metrics_path), "entry_count": 0, "entries": []}

    first = entries[0]
    last = entries[-1]
    scored = [e for e in entries if isinstance(e, dict) and isinstance(e.get("composite_score"), (int, float))]
    best = min(scored, key=lambda e: e["composite_score"]) if scored else last

    deltas: dict[str, Any] = {}
    if isinstance(first, dict) and isinstance(best, dict):
        for key in ("mel_l1", "hf_mel_l1", "mr_stft", "phase_if_loss", "zcr_ratio", "composite_score"):
            a, b = first.get(key), best.get(key)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                pct = ((b - a) / a * 100.0) if a != 0 else None
                deltas[key] = {
                    "start": round(float(a), 4),
                    "best": round(float(b), 4),
                    "delta": round(float(b - a), 4),
                    "pct": round(pct, 2) if pct is not None else None,
                }
        src_a = first.get("by_src_mel_l1")
        src_b = best.get("by_src_mel_l1")
        if isinstance(src_a, dict) and isinstance(src_b, dict):
            by_src: dict[str, Any] = {}
            for src in sorted(set(src_a) & set(src_b)):
                va, vb = src_a[src], src_b[src]
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    pct = ((vb - va) / va * 100.0) if va != 0 else None
                    by_src[src] = {
                        "start": round(float(va), 4),
                        "best": round(float(vb), 4),
                        "delta": round(float(vb - va), 4),
                        "pct": round(pct, 2) if pct is not None else None,
                    }
            if by_src:
                deltas["by_src_mel_l1"] = by_src

    return {
        "path": str(metrics_path),
        "entry_count": len(entries),
        "initial_step": first.get("step") if isinstance(first, dict) else None,
        "best_step": best.get("step") if isinstance(best, dict) else None,
        "final_step": last.get("step") if isinstance(last, dict) else None,
        "initial": first,
        "best": best,
        "final": last,
        "deltas_initial_to_best": deltas,
    }


def resolve_repo_path(raw: str, repo_root: Path) -> Path:
    p = Path(raw)
    if p.exists() or p.is_absolute():
        return p.resolve()
    alt = repo_root / p
    if alt.exists():
        return alt.resolve()
    return p


def run_ursula_sing(
    ursula_bin: Path,
    flow_bin: Path,
    vocoder_bin: Path,
    singer: str,
    lyrics: str,
    midi: str,
    out_wav: Path,
) -> dict[str, Any]:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ursula_bin),
        "sing",
        str(flow_bin),
        str(vocoder_bin),
        singer,
        lyrics,
        midi,
        str(out_wav),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ForgeError(f"`ursula sing` failed (exit {proc.returncode}): {detail}")
    if not out_wav.is_file():
        raise ForgeError(f"`ursula sing` succeeded but did not produce WAV: {out_wav}")

    stdout = proc.stdout.strip()
    m_rtf = RTF_RE.search(stdout)
    rust_rtf = float(m_rtf.group(1)) if m_rtf else None
    metrics = compute_wav_metrics(out_wav)
    wall_rtf = (wall_ms / 1000.0) / metrics["duration_s"] if metrics["duration_s"] > 0.0 else None

    return {
        "command": cmd,
        "vocoder_path": str(vocoder_bin),
        "wav_path": str(out_wav),
        "wav_byte_size": out_wav.stat().st_size,
        "wall_ms": round(wall_ms, 2),
        "wall_rtf": round(wall_rtf, 4) if wall_rtf is not None else None,
        "rust_rtf": round(rust_rtf, 4) if rust_rtf is not None else None,
        "stdout": stdout,
        "metrics": metrics,
    }


def compute_baseline_delta(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    cm, bm = cand["metrics"], base["metrics"]
    return {
        "zcr_hz_ratio": round(cm["zcr_hz"] / bm["zcr_hz"], 4) if bm["zcr_hz"] > 0.0 else None,
        "zcr_hz_delta": round(cm["zcr_hz"] - bm["zcr_hz"], 2),
        "peak_dbfs_delta": round(cm["peak_dbfs"] - bm["peak_dbfs"], 2),
        "rms_dbfs_delta": round(cm["rms_dbfs"] - bm["rms_dbfs"], 2),
        "wall_ms_delta": round(cand["wall_ms"] - base["wall_ms"], 2),
        "rust_rtf_delta": (
            round(cand["rust_rtf"] - base["rust_rtf"], 4)
            if cand["rust_rtf"] is not None and base["rust_rtf"] is not None
            else None
        ),
    }


def render_release_notes(report: dict[str, Any], license_note: str | None) -> str:
    b = report["bundle"]
    v = report["vocoder_header"]
    ab = report["ab_pairs"]
    e2e = report.get("rust_e2e")
    mh = report.get("metrics_history")
    ej = report.get("echogram_jepa")

    lines = [
        f"Verified `{v['magic']}` vocoder bundle processed by `scripts/ursula_colab_forge.py`.",
        "",
        "### Model Header",
        f"- **File:** `{v['file_name']}` ({v['byte_size']:,} B, SHA-256 `{v['sha256']}`)",
        f"- **Magic:** `{v['magic']}` | **Flags:** `{v['flags']}` ({', '.join(v['flag_names']) or 'none'})",
        f"- **Geometry:** `n_mels={v['n_mels']}`, `sample_rate={v['sample_rate']} Hz`, `n_harmonics={v['n_harmonics']}`, `n_fft={v['n_fft']}`, `hop={v['hop_length']}`",
        f"- **Bundle:** `{b['name']}` ({b['byte_size']:,} B, SHA-256 `{b['sha256']}`)",
    ]

    if mh and mh.get("deltas_initial_to_best"):
        lines.extend(["", f"### Convergence (`step {mh['initial_step']} -> {mh['best_step']}` best)"])
        for k in ("mel_l1", "hf_mel_l1", "mr_stft", "phase_if_loss", "zcr_ratio", "composite_score"):
            d = mh["deltas_initial_to_best"].get(k)
            if d:
                pct = f" ({d['pct']:+.1f}%)" if d.get("pct") is not None else ""
                lines.append(f"- **{k}:** `{d['start']:.4f}` -> `{d['best']:.4f}`{pct}")
        for src, d in mh["deltas_initial_to_best"].get("by_src_mel_l1", {}).items():
            pct = f" ({d['pct']:+.1f}%)" if d.get("pct") is not None else ""
            lines.append(f"- **{src} mel_l1:** `{d['start']:.4f}` -> `{d['best']:.4f}`{pct}")

    if ab["pair_count"] > 0:
        lines.extend(
            [
                "",
                "### AB Bundle WAV Stats",
                f"- **Pairs:** {ab['pair_count']} | **Mean `zcr_ratio`:** `{ab['mean_zcr_ratio']}` | **Max `zcr_ratio`:** `{ab['max_zcr_ratio']}`",
                f"- **Mean peak delta:** `{ab['mean_peak_dbfs_delta']:+.2f} dB` | **Mean RMS delta:** `{ab['mean_rms_dbfs_delta']:+.2f} dB`",
            ]
        )

    if ej and ej.get("available") and ej.get("pairs_evaluated", 0) > 0:
        jepa_txt = (
            f" | **Mean JEPA dist:** `{ej['mean_jepa_score']:.4f}` (sim `{ej['mean_jepa_similarity']:.4f}`)"
            if ej.get("mean_jepa_score") is not None
            else ""
        )
        lines.extend(
            [
                "",
                "### ECHOGRAM + SomaAudioJepa Audit",
                f"- **Pairs:** {ej['pairs_evaluated']}/{ej['pairs_total']} | **Mean VoidScore:** `{ej['mean_void_score']}` | **Min VoidScore:** `{ej['min_void_score']}`{jepa_txt}",
                f"- **Statuses:** CLEAN `{ej['clean_count']}`, WARN `{ej['warn_count']}`, FAIL `{ej['fail_count']}` | **VACUUM_VOID:** `{ej['vacuum_void_count']}` | **WHITE_HISS:** `{ej['white_hiss_count']}`",
            ]
        )

    if e2e is not None:
        em = e2e["metrics"]
        lines.extend(
            [
                "",
                f"### Pure-Rust E2E Smoke Test (`singer={report['config']['singer']}`)",
                f"- **Candidate (`{v['magic']}`):** wall `{e2e['wall_ms']:.1f} ms`, rust RTF `{e2e['rust_rtf']}x`, wall RTF `{e2e['wall_rtf']}x`, peak `{em['peak_dbfs']:.2f} dBFS`, RMS `{em['rms_dbfs']:.2f} dBFS`, ZCR `{em['zcr_hz']:.1f} Hz`",
            ]
        )
        base = report.get("baseline_e2e")
        delta = report.get("baseline_delta")
        if base and delta:
            bm = base["metrics"]
            lines.append(
                f"- **Baseline (`{report['baseline_header']['magic']}`):** wall `{base['wall_ms']:.1f} ms`, rust RTF `{base['rust_rtf']}x`, peak `{bm['peak_dbfs']:.2f} dBFS`, RMS `{bm['rms_dbfs']:.2f} dBFS`, ZCR `{bm['zcr_hz']:.1f} Hz`"
            )
            lines.append(
                f"- **Candidate vs Baseline:** ZCR ratio `{delta['zcr_hz_ratio']}x`, peak `{delta['peak_dbfs_delta']:+.2f} dB`, RMS `{delta['rms_dbfs_delta']:+.2f} dB`, wall `{delta['wall_ms_delta']:+.1f} ms`"
            )

    if license_note:
        lines.extend(["", license_note.strip()])

    return "\n".join(lines) + "\n"


def create_github_release(
    *,
    tag: str,
    title: str,
    repo: str,
    prerelease: bool,
    notes_path: Path,
    assets: list[Path],
) -> dict[str, Any]:
    gh = shutil.which("gh")
    if not gh:
        raise ForgeError("`gh` CLI not found on PATH; cannot create GitHub release")
    cmd = [
        gh,
        "release",
        "create",
        tag,
        *[str(a) for a in assets],
        "--repo",
        repo,
        "--title",
        title,
        "--notes-file",
        str(notes_path),
    ]
    if prerelease:
        cmd.append("--prerelease")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ForgeError(f"`gh release create` failed (exit {proc.returncode}): {detail}")
    return {
        "created": True,
        "tag": tag,
        "title": title,
        "repo": repo,
        "prerelease": prerelease,
        "url": proc.stdout.strip(),
        "assets": [str(a) for a in assets],
        "notes_file": str(notes_path),
    }


def format_human_table(report: dict[str, Any]) -> str:
    b = report["bundle"]
    v = report["vocoder_header"]
    ab = report["ab_pairs"]
    e2e = report.get("rust_e2e")
    mh = report.get("metrics_history")
    ej = report.get("echogram_jepa")

    lines = [
        "=== Ursula Colab Forge Report ===",
        f"Out Dir      : {report['out_dir']}",
        f"Bundle       : {b['name']} ({b['byte_size']:,} B)",
        f"SHA-256      : {b['sha256']} (verified: {b['sha256_verified']})",
        "",
        "--- Vocoder Header ---",
        f"File         : {v['file_name']} ({v['byte_size']:,} B)",
        f"Magic/Flags  : {v['magic']}  flags={v['flags']} [{', '.join(v['flag_names']) or 'none'}]",
        f"Params       : n_mels={v['n_mels']}  sr={v['sample_rate']} Hz  n_harmonics={v['n_harmonics']}  n_fft={v['n_fft']}  hop={v['hop_length']}",
    ]

    if mh and mh.get("deltas_initial_to_best"):
        lines.extend(["", f"--- Metrics History (step {mh['initial_step']} -> {mh['best_step']} best, {mh['entry_count']} entries) ---"])
        lines.append(f"{'Metric':<18} {'Start':>10} {'Best':>10} {'Delta':>10} {'%':>9}")
        for k in ("mel_l1", "hf_mel_l1", "mr_stft", "phase_if_loss", "zcr_ratio", "composite_score"):
            d = mh["deltas_initial_to_best"].get(k)
            if d:
                pct_s = f"{d['pct']:+.1f}%" if d.get("pct") is not None else "n/a"
                lines.append(f"{k:<18} {d['start']:>10.4f} {d['best']:>10.4f} {d['delta']:>+10.4f} {pct_s:>9}")

    lines.extend(["", f"--- AB WAV Pairs ({ab['pair_count']} pairs) ---"])
    if ab["pair_count"] > 0:
        lines.append(
            f"Summary      : mean_zcr_ratio={ab['mean_zcr_ratio']}  max_zcr_ratio={ab['max_zcr_ratio']}  "
            f"mean_peak_dB={ab['mean_peak_dbfs_delta']:+.2f}  mean_rms_dB={ab['mean_rms_dbfs_delta']:+.2f}"
        )
        lines.append(f"{'Stem':<28} {'Ref ZCR':>9} {'V2 ZCR':>9} {'Ratio':>8} {'dPeak':>8} {'dRMS':>8}")
        for p in ab["pairs"]:
            ratio_s = f"{p['zcr_ratio']:.4f}" if p["zcr_ratio"] is not None else "n/a"
            lines.append(
                f"{p['stem']:<28} {p['ref']['zcr_hz']:>9.1f} {p['voxvoc02']['zcr_hz']:>9.1f} "
                f"{ratio_s:>8} {p['peak_dbfs_delta']:>+8.2f} {p['rms_dbfs_delta']:>+8.2f}"
            )
    else:
        lines.append("No ab_step_*/*_{ref,voxvoc02}.wav pairs found.")

    lines.extend(["", "--- ECHOGRAM + SomaAudioJepa Audit ---"])
    if not ej or not ej.get("available"):
        reason = ej.get("reason") if ej else "not run"
        lines.append(f"Skipped      : {reason}")
    elif ej.get("pairs_evaluated", 0) == 0:
        lines.append(f"Evaluated    : 0 pairs ({ej.get('reason') or 'none'})")
    else:
        mean_vs = f"{ej['mean_void_score']:.2f}" if ej.get("mean_void_score") is not None else "n/a"
        min_vs = f"{ej['min_void_score']:.2f}" if ej.get("min_void_score") is not None else "n/a"
        mean_jepa = f"{ej['mean_jepa_score']:.4f}" if ej.get("mean_jepa_score") is not None else "n/a"
        lines.append(
            f"Summary      : pairs={ej['pairs_evaluated']}/{ej['pairs_total']}  "
            f"mean_void={mean_vs}  min_void={min_vs}  clean={ej['clean_count']}  "
            f"vacuum_void={ej['vacuum_void_count']}  white_hiss={ej['white_hiss_count']}  "
            f"mean_jepa={mean_jepa}"
        )
        lines.append(
            f"{'Stem':<24} {'Void':>6} {'Status':<6} {'TiltD':>7} {'ECP':>6} {'Clk':>4} "
            f"{'ERes':>6} {'JEPA_D':>7} {'JEPA_S':>7} Issues"
        )
        for p in ej.get("pairs", []):
            vs_s = f"{p['void_score']:6.2f}" if isinstance(p.get("void_score"), (int, float)) else "   n/a"
            tilt_s = f"{p['e_ih_tilt_diff']:+7.2f}" if isinstance(p.get("e_ih_tilt_diff"), (int, float)) else "    n/a"
            ecp_s = f"{p['e_cp_score']:6.1f}" if isinstance(p.get("e_cp_score"), (int, float)) else "   n/a"
            clk_s = f"{p['e_gap_clicks']:4d}" if isinstance(p.get("e_gap_clicks"), int) else " n/a"
            eres_s = f"{p['e_res_score']:6.1f}" if isinstance(p.get("e_res_score"), (int, float)) else "   n/a"
            jd_s = f"{p['jepa_distance']:7.4f}" if isinstance(p.get("jepa_distance"), (int, float)) else "    n/a"
            js_s = f"{p['jepa_similarity']:7.4f}" if isinstance(p.get("jepa_similarity"), (int, float)) else "    n/a"
            issues_s = ",".join(p.get("issues") or []) or "-"
            lines.append(
                f"{p['stem'][:24]:<24} {vs_s} {p.get('status', '?'):<6} {tilt_s} {ecp_s} {clk_s} "
                f"{eres_s} {jd_s} {js_s} {issues_s}"
            )

    lines.extend(["", f"--- Rust E2E Smoke Test (singer={report['config']['singer']}) ---"])
    if e2e is None:
        lines.append("Skipped      : --skip-rust set")
    else:
        em = e2e["metrics"]
        lines.append(f"{'Run':<14} {'Magic':<10} {'Wall ms':>9} {'RustRTF':>8} {'Peak dB':>9} {'RMS dB':>9} {'ZCR Hz':>9}")
        lines.append(
            f"{'candidate':<14} {v['magic']:<10} {e2e['wall_ms']:>9.1f} "
            f"{str(e2e['rust_rtf']) + 'x' if e2e['rust_rtf'] is not None else 'n/a':>8} "
            f"{em['peak_dbfs']:>9.2f} {em['rms_dbfs']:>9.2f} {em['zcr_hz']:>9.1f}"
        )
        base = report.get("baseline_e2e")
        delta = report.get("baseline_delta")
        if base and delta:
            bm = base["metrics"]
            bh = report["baseline_header"]
            lines.append(
                f"{'baseline':<14} {bh['magic']:<10} {base['wall_ms']:>9.1f} "
                f"{str(base['rust_rtf']) + 'x' if base['rust_rtf'] is not None else 'n/a':>8} "
                f"{bm['peak_dbfs']:>9.2f} {bm['rms_dbfs']:>9.2f} {bm['zcr_hz']:>9.1f}"
            )
            lines.append(
                f"Delta        : zcr_ratio={delta['zcr_hz_ratio']}x  dPeak={delta['peak_dbfs_delta']:+.2f} dB  "
                f"dRMS={delta['rms_dbfs_delta']:+.2f} dB  dWall={delta['wall_ms_delta']:+.1f} ms"
            )

    rel = report["release"]
    lines.extend(["", "--- Release ---"])
    if rel.get("created"):
        lines.append(f"Published    : {rel['url']}")
    else:
        lines.append(f"Skipped      : {rel.get('reason', 'not requested')}")
    if report["config"].get("license_note"):
        lines.append(f"License Note : {report['config']['license_note']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verify Colab vocoder bundle, run pure-Rust E2E smoke test, compute AB stats + ECHOGRAM/SomaAudioJepa audit, and optionally publish GitHub release."
    )
    p.add_argument("--bundle", required=True, help="Path to downloaded bundle .zip archive")
    p.add_argument("--expected-sha256", default=None, help="Expected hex SHA-256 of bundle.zip")
    p.add_argument("--ursula-bin", default=DEFAULT_URSULA_BIN, help="Path to release ursula binary")
    p.add_argument("--flow-bin", default=DEFAULT_FLOW_BIN, help="Path to VOXFLOW acoustic .bin")
    p.add_argument(
        "--baseline-vocoder",
        default=DEFAULT_BASELINE_VOCODER,
        help="Optional baseline vocoder .bin for comparison (skipped if absent)",
    )
    p.add_argument("--singer", default="alto", help="Singer name or ID for E2E smoke test")
    p.add_argument("--lyrics", default=DEFAULT_LYRICS, help="Lyrics for E2E `ursula sing` test")
    p.add_argument("--midi", default=DEFAULT_MIDI, help="Comma-separated MIDI notes for E2E test")
    p.add_argument("--out-dir", default=None, help="Extraction & artifact output directory")
    p.add_argument("--release-tag", default=None, help="GitHub release tag to publish")
    p.add_argument("--release-title", default=None, help="GitHub release title")
    p.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repository (owner/name)")
    p.add_argument("--prerelease", action="store_true", help="Mark GitHub release as prerelease")
    p.add_argument(
        "--license-note",
        default=None,
        help="License/NC/research notice appended verbatim to generated release notes",
    )
    p.add_argument("--no-release", action="store_true", help="Skip GitHub release creation")
    p.add_argument(
        "--skip-rust",
        action="store_true",
        help="Skip pure-Rust `ursula sing` E2E smoke test",
    )
    p.add_argument(
        "--pms-root",
        default=DEFAULT_PMS_ROOT,
        help="Path to local pms-education repo for ECHOGRAM + SomaAudioJepa audit",
    )
    p.add_argument(
        "--no-echogram",
        action="store_true",
        help="Disable ECHOGRAM + SomaAudioJepa audit",
    )
    p.add_argument(
        "--echogram-max-pairs",
        type=int,
        default=DEFAULT_ECHOGRAM_MAX_PAIRS,
        help="Max ab_step_* (ref, cand) pairs to audit (prioritizing latest step)",
    )
    p.add_argument(
        "--echogram-timeout",
        type=int,
        default=DEFAULT_ECHOGRAM_TIMEOUT_S,
        help="Timeout in seconds for the ECHOGRAM + SomaAudioJepa batch subprocess",
    )
    p.add_argument(
        "--min-void-score",
        type=float,
        default=None,
        help="Optional quality gate: fail if mean_void_score < threshold",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON report only on stdout")
    return p


def run_forge(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    bundle_path = Path(args.bundle).expanduser()
    bundle_info = verify_bundle_sha256(bundle_path, args.expected_sha256)

    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else Path(tempfile.mkdtemp(prefix="ursula_forge_")).resolve()
    )
    extract_dir = out_dir / "extracted"
    extracted = safe_extract_bundle(bundle_path, extract_dir)

    if not extracted["bins"]:
        raise ForgeError(f"no *.bin vocoder file found inside {bundle_path}")

    vocoder_headers = [inspect_vocoder_header(p) for p in extracted["bins"]]
    cand_header = vocoder_headers[0]
    cand_bin = Path(cand_header["path"])

    skip_rust = bool(getattr(args, "skip_rust", False))
    ursula_bin = resolve_repo_path(args.ursula_bin, repo_root)
    flow_bin = resolve_repo_path(args.flow_bin, repo_root)
    cand_wav: Path | None = None
    cand_e2e: dict[str, Any] | None = None
    baseline_header: dict[str, Any] | None = None
    baseline_e2e: dict[str, Any] | None = None
    baseline_delta: dict[str, Any] | None = None

    if not skip_rust:
        if not ursula_bin.is_file():
            raise ForgeError(f"ursula binary not found: {ursula_bin}")
        if not flow_bin.is_file():
            raise ForgeError(f"flow model binary not found: {flow_bin}")

        cand_wav = out_dir / f"rust_e2e_{args.singer}_{cand_header['magic'].lower()}.wav"
        cand_e2e = run_ursula_sing(
            ursula_bin, flow_bin, cand_bin, args.singer, args.lyrics, args.midi, cand_wav
        )

        if args.baseline_vocoder:
            baseline_path = resolve_repo_path(args.baseline_vocoder, repo_root)
            if baseline_path.is_file() and baseline_path.resolve() != cand_bin.resolve():
                baseline_header = inspect_vocoder_header(baseline_path)
                base_wav = out_dir / f"rust_e2e_{args.singer}_baseline_{baseline_header['magic'].lower()}.wav"
                baseline_e2e = run_ursula_sing(
                    ursula_bin, flow_bin, baseline_path, args.singer, args.lyrics, args.midi, base_wav
                )
                baseline_delta = compute_baseline_delta(cand_e2e, baseline_e2e)

    ab_pairs = summarize_ab_pairs(extracted["ab_wavs"], extract_dir)
    metrics_path = extracted["metrics_history"][0] if extracted["metrics_history"] else None
    metrics_history = summarize_metrics_history(metrics_path)

    pms_root_raw = getattr(args, "pms_root", DEFAULT_PMS_ROOT)
    pms_root = Path(pms_root_raw).expanduser().resolve() if pms_root_raw else None
    echogram_jepa = run_echogram_jepa_audit(
        extracted["ab_wavs"],
        extract_dir,
        pms_root=pms_root,
        enabled=not bool(getattr(args, "no_echogram", False)),
        max_pairs=int(getattr(args, "echogram_max_pairs", DEFAULT_ECHOGRAM_MAX_PAIRS)),
        timeout_s=int(getattr(args, "echogram_timeout", DEFAULT_ECHOGRAM_TIMEOUT_S)),
    )

    min_void_score = getattr(args, "min_void_score", None)
    if min_void_score is not None:
        if not echogram_jepa.get("available"):
            raise ForgeError(
                f"--min-void-score={min_void_score:.2f} gate failed: "
                f"ECHOGRAM unavailable ({echogram_jepa.get('reason')})"
            )
        mean_vs = echogram_jepa.get("mean_void_score")
        if mean_vs is None:
            raise ForgeError(
                f"--min-void-score={min_void_score:.2f} gate failed: no valid ECHOGRAM void scores computed"
            )
        if mean_vs < min_void_score:
            raise ForgeError(
                f"--min-void-score gate failed: mean_void_score={mean_vs:.2f} < {min_void_score:.2f}"
            )

    report: dict[str, Any] = {
        "ok": True,
        "out_dir": str(out_dir),
        "config": {
            "ursula_bin": str(ursula_bin),
            "flow_bin": str(flow_bin),
            "skip_rust": skip_rust,
            "singer": args.singer,
            "lyrics": args.lyrics,
            "midi": args.midi,
            "repo": args.repo,
            "license_note": args.license_note,
            "pms_root": str(pms_root) if pms_root is not None else None,
            "echogram_enabled": not bool(getattr(args, "no_echogram", False)),
            "echogram_max_pairs": int(getattr(args, "echogram_max_pairs", DEFAULT_ECHOGRAM_MAX_PAIRS)),
            "min_void_score": min_void_score,
        },
        "bundle": bundle_info,
        "extracted": {
            "bins": [str(p) for p in extracted["bins"]],
            "metrics_history": [str(p) for p in extracted["metrics_history"]],
            "ab_wav_count": len(extracted["ab_wavs"]),
        },
        "vocoder_header": cand_header,
        "all_vocoder_headers": vocoder_headers,
        "metrics_history": metrics_history,
        "ab_pairs": ab_pairs,
        "echogram_jepa": echogram_jepa,
        "rust_e2e": cand_e2e,
        "baseline_header": baseline_header,
        "baseline_e2e": baseline_e2e,
        "baseline_delta": baseline_delta,
        "release": {"created": False, "reason": "no --release-tag specified"},
    }

    notes_text = render_release_notes(report, args.license_note)
    notes_path = out_dir / "release_notes.md"
    notes_path.write_text(notes_text, encoding="utf-8")
    report["release_notes_path"] = str(notes_path)

    if args.no_release:
        report["release"] = {"created": False, "reason": "--no-release set"}
    elif args.release_tag:
        assets: list[Path] = [bundle_path.resolve()]
        if cand_wav is not None and cand_wav.is_file():
            assets.append(cand_wav)
        if metrics_path is not None and metrics_path.is_file():
            assets.append(metrics_path)
        release_title = args.release_title or args.release_tag
        report["release"] = create_github_release(
            tag=args.release_tag,
            title=release_title,
            repo=args.repo,
            prerelease=args.prerelease,
            notes_path=notes_path,
            assets=assets,
        )

    return report


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_forge(args)
    except ForgeError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_human_table(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
