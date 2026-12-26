#!/usr/bin/env python3
"""Render a standalone dark-glass HTML review for the Ursula Cinema Matrix.

Zero third-party dependencies (Python stdlib only) and zero external CDNs.
Supports:
  - Binary header, exact size, SHA-256 footer + sidecar, and VOXSPK01 causality checks
  - Inline SVG bar charts for source/channel/firewall distribution (--fetch-summary)
  - Inline SVG training loss curves from *_report.json inside --models-dir
  - Perceptual oracle summary and audit tables (--oracle-json)
  - Native <audio> players for any *.wav files found in assets/
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import math
import os
import struct
import sys
import urllib.parse
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Locked Ursula binary format constants
# ---------------------------------------------------------------------------
SHA256_FOOTER_BYTES = 32
HASH_CHUNK_BYTES = 1024 * 1024

URSSPK01_MAGIC = b"URSSPK01"
URSSPK01_HEADER_FMT = "<8s4I"
URSSPK01_HEADER_BYTES = struct.calcsize(URSSPK01_HEADER_FMT)  # 24
URSSPK01_DEFAULT_DIMS = (80, 256, 512, 256)
URSSPK01_DEFAULT_BYTES = 3_269_176
URSSPK01_SCALE = 4

VOXSPK01_MAGIC = b"VOXSPK01"
VOXSPK01_HEADER_FMT = "<8s10I"
VOXSPK01_HEADER_BYTES = struct.calcsize(VOXSPK01_HEADER_FMT)  # 48
VOXSPK01_DEFAULT_DIMS = (42, 4, 6, 8, 256, 256, 768, 6, 7, 80)
VOXSPK01_DEFAULT_BYTES = 5_000_608
VOXSPK_DILATIONS_PATTERN = (1, 2, 4)

VOXVOC01_MAGIC = b"VOXVOC01"
VOXVOC02_MAGIC = b"VOXVOC02"
VOXVOC_HEADER_FMT = "<8s14I"
VOXVOC_HEADER_BYTES = struct.calcsize(VOXVOC_HEADER_FMT)  # 64
VOXVOC02_DEFAULT_80_BYTES = 19_904_720
VOXVOC02_DEFAULT_128_BYTES = 21_744_208

VOXVOC_FLAG_BITS: Tuple[Tuple[int, str], ...] = (
    (1 << 0, "CARRIER_COVERAGE_MASK"),
    (1 << 1, "NOISE_RESIDUAL_WEIGHT"),
    (1 << 2, "LF_CARRIER"),
    (1 << 3, "PHASE_MOD_NOISE"),
    (1 << 4, "MICRO_JITTER"),
)

PRIORITY_MODEL_NAMES = (
    "ursula_ecapa_tiny.bin",
    "ursula_voxvoc03_uni_48k.bin",
    "ursula_voxspeech_prosody.bin",
)

CHART_PALETTE = (
    "#38bdf8",  # cyan
    "#34d399",  # emerald
    "#a78bfa",  # violet
    "#fbbf24",  # amber
    "#fb7185",  # rose
    "#60a5fa",  # blue
    "#2dd4bf",  # teal
    "#f472b6",  # pink
)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_bytes(n: int) -> str:
    if n >= 1024 ** 3:
        return f"{n / (1024 ** 3):.2f} GiB"
    if n >= 1024 ** 2:
        return f"{n / (1024 ** 2):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _fmt_num(val: Any, digits: int = 4) -> str:
    if isinstance(val, bool) or val is None:
        return "—"
    if isinstance(val, (int, float)):
        if not math.isfinite(val):
            return str(val)
        if isinstance(val, int) or abs(val - round(val)) < 1e-9 and abs(val) >= 100:
            return f"{int(round(val)):,}"
        return f"{val:.{digits}f}".rstrip("0").rstrip(".") or "0"
    return _esc(val)


def _fmt_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "—"
    if seconds >= 3600:
        return f"{seconds / 3600.0:.2f} h"
    if seconds >= 60:
        return f"{seconds / 60.0:.1f} m"
    return f"{seconds:.2f} s"


def _badge(label: str, tone: str = "neutral") -> str:
    return f'<span class="badge badge-{_esc(tone)}">{_esc(label)}</span>'


# ---------------------------------------------------------------------------
# Binary inspection & SHA-256 verification
# ---------------------------------------------------------------------------
def _read_sidecar_hash(bin_path: Path) -> Tuple[Optional[str], Optional[Path]]:
    for cand in (
        Path(str(bin_path) + ".sha256"),
        bin_path.with_suffix(".sha256"),
    ):
        if cand.is_file():
            try:
                text = cand.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                return None, cand
            if not text:
                return None, cand
            first_line = text.splitlines()[0].strip()
            token = first_line.split()[0].lower()
            if len(token) == 64 and all(c in "0123456789abcdef" for c in token):
                return token, cand
            return None, cand
    return None, None


def _hash_file_and_footer(path: Path) -> Tuple[str, Optional[str], Optional[str], int]:
    """Return (file_sha256_hex, payload_sha256_hex, footer_hex, size_bytes)."""
    size = path.stat().st_size
    full_h = hashlib.sha256()
    payload_h = hashlib.sha256() if size > SHA256_FOOTER_BYTES else None
    remaining_payload = max(0, size - SHA256_FOOTER_BYTES)
    footer_bytes = b""

    with path.open("rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            full_h.update(chunk)
            if payload_h is not None:
                if remaining_payload >= len(chunk):
                    payload_h.update(chunk)
                    remaining_payload -= len(chunk)
                elif remaining_payload > 0:
                    payload_h.update(chunk[:remaining_payload])
                    footer_bytes += chunk[remaining_payload:]
                    remaining_payload = 0
                else:
                    footer_bytes += chunk

    if payload_h is not None and len(footer_bytes) == SHA256_FOOTER_BYTES:
        return full_h.hexdigest(), payload_h.hexdigest(), footer_bytes.hex(), size
    return full_h.hexdigest(), None, None, size


def _expected_ursspk01_bytes(n_mels: int, channels: int, mfa_dim: int, emb_dim: int) -> int:
    """Compute exact URSSPK01 byte size matching EcapaTinyTorch export."""
    if min(n_mels, channels, mfa_dim, emb_dim) <= 0:
        return -1
    branch_ch = channels // URSSPK01_SCALE
    if branch_ch <= 0 or channels % URSSPK01_SCALE != 0:
        return -1
    n_f16 = 0
    # stem + stem_norm
    n_f16 += channels * n_mels * 5 + channels + channels * 2
    # 3 SE-Res2Blocks
    for _ in range(3):
        n_f16 += channels * channels + channels + channels * 2  # pw1 + norm1
        for _b in range(URSSPK01_SCALE - 1):
            n_f16 += branch_ch * branch_ch * 3 + branch_ch + branch_ch * 2
        n_f16 += channels * channels + channels + channels * 2  # pw2 + norm2
        se_hidden = max(16, channels // 4)
        n_f16 += se_hidden * channels + se_hidden  # se1
        n_f16 += channels * se_hidden + channels  # se2
    # mfa + mfa_norm
    n_f16 += mfa_dim * (channels * 3) + mfa_dim + mfa_dim * 2
    # asp_fc1 + asp_fc2 + pool_norm + proj
    asp_hidden = 128
    n_f16 += asp_hidden * (mfa_dim * 3) + asp_hidden
    n_f16 += mfa_dim * asp_hidden + mfa_dim
    n_f16 += (mfa_dim * 2) * 2
    n_f16 += emb_dim * (mfa_dim * 2) + emb_dim
    return URSSPK01_HEADER_BYTES + n_f16 * 2 + SHA256_FOOTER_BYTES


def _expected_voxspk01_bytes(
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
) -> int:
    """Compute exact VOXSPK01 byte size matching VoxSpeechProsodyTorch export."""
    if min(
        vocab_size, n_stress, n_sentence_kinds, emotion_dim,
        speaker_dim, dim, hidden_dim, n_blocks, dw_kernel, n_mels,
    ) <= 0:
        return -1
    n_f16 = 0
    n_f32 = 0
    n_f16 += vocab_size * dim + n_stress * dim + n_sentence_kinds * dim
    n_f16 += dim * emotion_dim
    n_f32 += dim
    n_f16 += dim * speaker_dim
    n_f32 += dim
    n_f32 += dim * 2  # in_norm
    for _ in range(n_blocks):
        n_f16 += dim * dw_kernel
        n_f32 += dim
        n_f32 += dim * 2  # norm
        n_f16 += hidden_dim * dim
        n_f32 += hidden_dim
        n_f16 += dim * hidden_dim
        n_f32 += dim
        n_f32 += dim  # gamma
    n_f32 += dim * 2  # final_norm
    n_f16 += 4 * dim
    n_f32 += 4
    n_f16 += n_mels * dim
    n_f32 += n_mels
    return VOXSPK01_HEADER_BYTES + n_f16 * 2 + n_f32 * 4 + SHA256_FOOTER_BYTES


def _voxspk01_receptive_field_frames(n_blocks: int, dw_kernel: int) -> int:
    dilations = [VOXSPK_DILATIONS_PATTERN[i % len(VOXSPK_DILATIONS_PATTERN)] for i in range(n_blocks)]
    return 1 + sum((dw_kernel - 1) * d for d in dilations)


def inspect_model_binary(path: Path, report_index: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    full_sha, payload_sha, footer_hex, size = _hash_file_and_footer(path)
    sidecar_hex, sidecar_path = _read_sidecar_hash(path)

    footer_ok: Optional[bool] = None
    if payload_sha is not None and footer_hex is not None:
        footer_ok = payload_sha == footer_hex
    sidecar_ok: Optional[bool] = None
    if sidecar_hex is not None:
        sidecar_ok = sidecar_hex == full_sha

    magic = b""
    try:
        with path.open("rb") as fh:
            header_buf = fh.read(max(URSSPK01_HEADER_BYTES, VOXSPK01_HEADER_BYTES, VOXVOC_HEADER_BYTES))
            magic = header_buf[:8]
    except OSError as exc:
        return {
            "name": path.name,
            "path": str(path),
            "size": size,
            "error": str(exc),
            "magic": "ERR",
            "status": "FAIL",
        }

    magic_str = magic.decode("ascii", errors="replace").strip("\x00")
    expected_size: Optional[int] = None
    size_exact: Optional[bool] = None
    details: Dict[str, Any] = {}
    causality: Dict[str, Any] = {"applicable": False}

    if magic == URSSPK01_MAGIC and len(header_buf) >= URSSPK01_HEADER_BYTES:
        _, n_mels, ch, mfa_dim, emb_dim = struct.unpack_from(URSSPK01_HEADER_FMT, header_buf, 0)
        expected_size = _expected_ursspk01_bytes(n_mels, ch, mfa_dim, emb_dim)
        if expected_size > 0:
            size_exact = size == expected_size
        details = {
            "dims": f"mels={n_mels}, ch={ch}, mfa={mfa_dim}, emb={emb_dim}",
            "default_match": (n_mels, ch, mfa_dim, emb_dim) == URSSPK01_DEFAULT_DIMS,
        }
    elif magic == VOXSPK01_MAGIC and len(header_buf) >= VOXSPK01_HEADER_BYTES:
        hdr = struct.unpack_from(VOXSPK01_HEADER_FMT, header_buf, 0)
        (
            vocab, n_stress, n_sk, emo_d, spk_d,
            dim, hid, n_blk, dw_k, n_mels,
        ) = hdr[1:]
        expected_size = _expected_voxspk01_bytes(
            vocab, n_stress, n_sk, emo_d, spk_d, dim, hid, n_blk, dw_k, n_mels,
        )
        if expected_size > 0:
            size_exact = size == expected_size
        rf_frames = _voxspk01_receptive_field_frames(n_blk, dw_k)
        causality = {
            "applicable": True,
            "mode": "Left-padded causal ConvNeXt",
            "receptive_field_frames": rf_frames,
            "receptive_field_ms": rf_frames * 5.0,
            "causal_leak": None,
        }
        details = {
            "dims": (
                f"vocab={vocab}, dim={dim}, hid={hid}, blk={n_blk}, "
                f"k={dw_k}, mels={n_mels}, spk={spk_d}"
            ),
            "vocab_ok": vocab == 42,
            "default_match": hdr[1:] == VOXSPK01_DEFAULT_DIMS,
        }
    elif magic in (VOXVOC01_MAGIC, VOXVOC02_MAGIC) and len(header_buf) >= VOXVOC_HEADER_BYTES:
        hdr = struct.unpack_from(VOXVOC_HEADER_FMT, header_buf, 0)
        sr, hop, n_fft, n_mels = hdr[1], hdr[2], hdr[3], hdr[4]
        flags = hdr[14]
        decoded_flags = [name for bit, name in VOXVOC_FLAG_BITS if flags & bit]
        if n_mels == 80 and sr == 48000 and hop == 240:
            expected_size = VOXVOC02_DEFAULT_80_BYTES
            size_exact = size == expected_size
        elif n_mels == 128 and sr == 48000 and hop == 240:
            expected_size = VOXVOC02_DEFAULT_128_BYTES
            size_exact = size == expected_size
        details = {
            "dims": f"sr={sr}, hop={hop}, n_fft={n_fft}, mels={n_mels}",
            "flags": decoded_flags or ["none"],
        }
    else:
        details = {"dims": "unrecognized or legacy format"}

    # Link matching *_report.json metadata (e.g. causal_leak, best_step)
    stem = path.stem
    report = report_index.get(stem) or report_index.get(path.name)
    if report:
        if causality.get("applicable"):
            leak = _find_numeric_field(report, ("causal_leak", "max_causal_leak", "causality_leak"))
            if leak is not None:
                causality["causal_leak"] = leak

    # Overall artifact status
    checks_failed = (footer_ok is False) or (sidecar_ok is False) or (size_exact is False)
    if causality.get("applicable") and causality.get("causal_leak") not in (None, 0, 0.0):
        try:
            if float(causality["causal_leak"]) > 1e-6:
                checks_failed = True
        except (TypeError, ValueError):
            pass

    if checks_failed:
        status = "FAIL"
    elif (magic in (URSSPK01_MAGIC, VOXSPK01_MAGIC, VOXVOC01_MAGIC, VOXVOC02_MAGIC)) and (
        footer_ok is True or sidecar_ok is True
    ):
        status = "PASS"
    else:
        status = "WARN"

    return {
        "name": path.name,
        "path": str(path),
        "magic": magic_str,
        "size": size,
        "expected_size": expected_size,
        "size_exact": size_exact,
        "full_sha256": full_sha,
        "footer_ok": footer_ok,
        "sidecar_ok": sidecar_ok,
        "sidecar_path": str(sidecar_path) if sidecar_path else None,
        "details": details,
        "causality": causality,
        "has_report": report is not None,
        "status": status,
    }


def _find_numeric_field(obj: Any, keys: Sequence[str]) -> Optional[float]:
    if not isinstance(obj, dict):
        return None
    for k in keys:
        if k in obj and isinstance(obj[k], (int, float)) and not isinstance(obj[k], bool):
            return float(obj[k])
    for v in obj.values():
        if isinstance(v, dict):
            found = _find_numeric_field(v, keys)
            if found is not None:
                return found
    return None


# ---------------------------------------------------------------------------
# Fetch summary / manifest parsing
# ---------------------------------------------------------------------------
def load_fetch_summary(path: Optional[Path]) -> Dict[str, Any]:
    empty: Dict[str, Any] = {
        "available": False,
        "source_path": str(path) if path else None,
        "profile": None,
        "total_clips": 0,
        "total_duration_s": 0.0,
        "by_source": [],
        "by_channel": [],
        "by_role": {},
        "rejects": {},
        "note": None,
    }
    if path is None or not path.is_file():
        if path is not None:
            empty["note"] = f"Fetch summary not found: {path}"
        return empty

    try:
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        empty["note"] = f"Failed to read fetch summary: {exc}"
        return empty

    if not raw:
        empty["note"] = "Fetch summary file is empty."
        return empty

    # Detect JSON vs JSONL manifest
    if path.suffix.lower() == ".jsonl" or (not raw.startswith("{") and not raw.startswith("[")):
        return _parse_manifest_jsonl(path, raw)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return _parse_manifest_jsonl(path, raw)

    if isinstance(data, list):
        return _aggregate_records(path, data)
    if not isinstance(data, dict):
        empty["note"] = "Unsupported fetch summary JSON structure."
        return empty

    out = dict(empty)
    out["available"] = True
    out["profile"] = data.get("profile")

    # Source breakdown (supports dict of counts, dict of objects, or list of objects)
    by_source: List[Dict[str, Any]] = []
    src_obj = data.get("by_source") or data.get("sources") or data.get("source_counts")
    if isinstance(src_obj, dict):
        for name, val in src_obj.items():
            if isinstance(val, (int, float)):
                by_source.append({"label": str(name), "count": int(val), "duration_s": 0.0, "role": "unknown"})
            elif isinstance(val, dict):
                cnt = val.get("count") or val.get("segments") or val.get("clips") or val.get("added") or 0
                dur = val.get("duration_s") or val.get("total_duration_s") or (
                    float(val.get("hours", 0.0)) * 3600.0
                )
                role = str(val.get("acoustic_role") or val.get("role") or "unknown")
                by_source.append({"label": str(name), "count": int(cnt), "duration_s": float(dur or 0.0), "role": role})
    elif isinstance(src_obj, list):
        for item in src_obj:
            if isinstance(item, dict):
                lbl = str(item.get("key") or item.get("name") or item.get("source") or "unknown")
                cnt = item.get("count") or item.get("segments") or item.get("clips") or item.get("max_clips") or 0
                dur = item.get("duration_s") or item.get("total_duration_s") or (
                    float(item.get("hours", 0.0)) * 3600.0
                )
                role = str(item.get("acoustic_role") or item.get("role") or "unknown")
                by_source.append({"label": lbl, "count": int(cnt), "duration_s": float(dur or 0.0), "role": role})

    # Channel / acoustic-role breakdown
    by_channel: List[Dict[str, Any]] = []
    ch_obj = data.get("by_channel") or data.get("channels") or data.get("channel_counts")
    if isinstance(ch_obj, dict):
        for name, val in ch_obj.items():
            if isinstance(val, (int, float)):
                by_channel.append({"label": str(name), "count": int(val), "duration_s": 0.0, "role": str(name)})
            elif isinstance(val, dict):
                cnt = val.get("count") or val.get("segments") or val.get("clips") or 0
                dur = val.get("duration_s") or (float(val.get("hours", 0.0)) * 3600.0)
                by_channel.append({"label": str(name), "count": int(cnt), "duration_s": float(dur or 0.0), "role": str(name)})
    elif isinstance(ch_obj, list):
        for item in ch_obj:
            if isinstance(item, dict):
                lbl = str(item.get("channel") or item.get("name") or "unknown")
                cnt = item.get("count") or item.get("segments") or item.get("clips") or 0
                dur = item.get("duration_s") or 0.0
                by_channel.append({"label": lbl, "count": int(cnt), "duration_s": float(dur or 0.0), "role": lbl})

    by_role: Dict[str, int] = {}
    role_obj = data.get("by_role") or data.get("roles") or data.get("acoustic_roles")
    if isinstance(role_obj, dict):
        for k, v in role_obj.items():
            if isinstance(v, (int, float)):
                by_role[str(k)] = int(v)
            elif isinstance(v, dict):
                by_role[str(k)] = int(v.get("count") or v.get("segments") or v.get("clips") or 0)
    elif by_source:
        role_counter: Counter[str] = Counter()
        for row in by_source:
            if row["role"] != "unknown":
                role_counter[row["role"]] += row["count"]
        by_role = dict(role_counter)

    if not by_channel and by_role:
        for role_name, cnt in sorted(by_role.items()):
            by_channel.append({
                "label": "raw_wavs_clean" if role_name == "clean" else (
                    "raw_wavs_acting" if role_name == "acting" else role_name
                ),
                "count": cnt,
                "duration_s": 0.0,
                "role": role_name,
            })

    total_clips = int(
        data.get("total_clips")
        or data.get("total_segments")
        or data.get("total_added")
        or sum(r["count"] for r in by_source)
        or sum(r["count"] for r in by_channel)
    )
    total_dur = float(
        data.get("total_duration_s")
        or (float(data.get("total_hours", 0.0)) * 3600.0 if data.get("total_hours") is not None else 0.0)
        or sum(r["duration_s"] for r in by_source)
    )

    rejects = data.get("rejects") if isinstance(data.get("rejects"), dict) else {}

    out["total_clips"] = total_clips
    out["total_duration_s"] = total_dur
    out["by_source"] = sorted(by_source, key=lambda r: r["count"], reverse=True)
    out["by_channel"] = sorted(by_channel, key=lambda r: r["count"], reverse=True)
    out["by_role"] = by_role
    out["rejects"] = {str(k): int(v) for k, v in rejects.items() if isinstance(v, (int, float))}
    return out


def _parse_manifest_jsonl(path: Path, raw: str) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return _aggregate_records(path, records)


def _aggregate_records(path: Path, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    src_counts: Counter[str] = Counter()
    src_durs: defaultdict[str, float] = defaultdict(float)
    src_roles: Dict[str, str] = {}
    ch_counts: Counter[str] = Counter()
    ch_durs: defaultdict[str, float] = defaultdict(float)
    role_counts: Counter[str] = Counter()
    total_dur = 0.0

    for rec in records:
        src = str(rec.get("source") or rec.get("source_key") or rec.get("dataset") or "unknown")
        role = str(rec.get("acoustic_role") or rec.get("role") or "unknown")
        ch = str(rec.get("channel") or rec.get("tier") or (
            "raw_wavs_clean" if role == "clean" else (
                "raw_wavs_acting" if role == "acting" else "unspecified"
            )
        ))
        dur = float(rec.get("duration_s") or rec.get("dur_s") or rec.get("duration") or 0.0)
        if not math.isfinite(dur) or dur < 0:
            dur = 0.0
        src_counts[src] += 1
        src_durs[src] += dur
        if role != "unknown":
            src_roles[src] = role
            role_counts[role] += 1
        ch_counts[ch] += 1
        ch_durs[ch] += dur
        total_dur += dur

    by_source = [
        {"label": k, "count": v, "duration_s": round(src_durs[k], 2), "role": src_roles.get(k, "unknown")}
        for k, v in src_counts.most_common()
    ]
    by_channel = [
        {
            "label": k,
            "count": v,
            "duration_s": round(ch_durs[k], 2),
            "role": "clean" if "clean" in k.lower() else ("acting" if "acting" in k.lower() else k),
        }
        for k, v in ch_counts.most_common()
    ]
    return {
        "available": bool(records),
        "source_path": str(path),
        "profile": "manifest.jsonl",
        "total_clips": len(records),
        "total_duration_s": round(total_dur, 2),
        "by_source": by_source,
        "by_channel": by_channel,
        "by_role": dict(role_counts),
        "rejects": {},
        "note": None if records else "No valid JSONL records found.",
    }


# ---------------------------------------------------------------------------
# Training reports (*_report.json) discovery & loss curve extraction
# ---------------------------------------------------------------------------
LOSS_KEY_PRIORITY = (
    "val_total", "total", "loss", "val_loss", "train_loss", "g_total", "d_loss",
    "reflow_total", "val_mr_stft", "val_mel", "val_hf_air", "val_piri", "val_ih",
    "mr_stft", "mel", "l_vel", "l_x1", "base_mel_l1", "composite_score", "f0_cents_mae",
)


def load_training_reports(models_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    reports: List[Dict[str, Any]] = []
    index: Dict[str, Dict[str, Any]] = {}
    if not models_dir.is_dir():
        return reports, index

    for rp in sorted(models_dir.glob("*_report.json")):
        try:
            data = json.loads(rp.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        stem = rp.name[:-len("_report.json")]
        index[stem] = data
        series, source_key = _extract_loss_series(data)
        reports.append({
            "name": rp.name,
            "stem": stem,
            "trainer": data.get("trainer") or data.get("schema") or "unknown",
            "device": data.get("device"),
            "steps_completed": data.get("steps_completed") or data.get("best_step") or data.get("best_local_step"),
            "best_step": data.get("best_step") or data.get("best_local_step"),
            "best_score": data.get("best_val_total") or data.get("best_composite_score") or data.get("best_score"),
            "elapsed_s": data.get("elapsed_s") if data.get("elapsed_s") is not None else (
                float(data["elapsed_minutes"]) * 60.0 if isinstance(data.get("elapsed_minutes"), (int, float)) else None
            ),
            "mean_ms_per_step": data.get("mean_ms_per_step") or data.get("avg_step_ms"),
            "causal_leak": _find_numeric_field(data, ("causal_leak", "max_causal_leak", "causality_leak")),
            "source_key": source_key,
            "series": series,
            "raw": data,
        })
    return reports, index


def _extract_loss_series(data: Dict[str, Any]) -> Tuple[Dict[str, List[Tuple[float, float]]], Optional[str]]:
    for key in ("val_history", "history", "train_history", "loss_curve", "losses"):
        arr = data.get(key)
        if not isinstance(arr, list) or not arr:
            continue
        # List of floats
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in arr):
            pts = [(float(i + 1), float(v)) for i, v in enumerate(arr) if math.isfinite(float(v))]
            return ({"loss": pts} if pts else {}), key
        # List of dicts
        if any(isinstance(x, dict) for x in arr):
            candidate_keys: List[str] = []
            seen: set[str] = set()
            for preferred in LOSS_KEY_PRIORITY:
                if any(
                    isinstance(row, dict)
                    and isinstance(row.get(preferred), (int, float))
                    and not isinstance(row.get(preferred), bool)
                    and math.isfinite(float(row[preferred]))
                    for row in arr
                ):
                    candidate_keys.append(preferred)
                    seen.add(preferred)
            if not candidate_keys:
                for row in arr:
                    if not isinstance(row, dict):
                        continue
                    for k, v in row.items():
                        if k in seen or k in ("step", "epoch", "lr", "n_files", "total_frames", "ms_per_step"):
                            continue
                        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                            candidate_keys.append(k)
                            seen.add(k)
            # Keep up to 5 most informative series so SVGs stay crisp
            picked = candidate_keys[:5]
            series: Dict[str, List[Tuple[float, float]]] = {}
            for k in picked:
                pts: List[Tuple[float, float]] = []
                for idx, row in enumerate(arr):
                    if not isinstance(row, dict):
                        continue
                    val = row.get(k)
                    if not isinstance(val, (int, float)) or isinstance(val, bool):
                        continue
                    fv = float(val)
                    if not math.isfinite(fv):
                        continue
                    step = row.get("step", row.get("epoch", idx + 1))
                    if not isinstance(step, (int, float)) or isinstance(step, bool):
                        step = idx + 1
                    pts.append((float(step), fv))
                if pts:
                    series[k] = pts
            return series, key
    return {}, None


# ---------------------------------------------------------------------------
# Oracle JSON & WAV asset discovery
# ---------------------------------------------------------------------------
def load_oracle_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _probe_wav_meta(wav_path: Path) -> Dict[str, Any]:
    size = wav_path.stat().st_size
    info: Dict[str, Any] = {
        "channels": None,
        "sample_rate": None,
        "bit_depth": None,
        "format": "WAV",
        "duration_s": None,
        "size": size,
    }
    try:
        with wave.open(str(wav_path), "rb") as wf:
            ch = wf.getnchannels()
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            nf = wf.getnframes()
            info.update({
                "channels": ch,
                "sample_rate": sr,
                "bit_depth": sw * 8,
                "format": f"PCM{sw * 8}",
                "duration_s": (nf / sr) if sr > 0 else None,
            })
            return info
    except (wave.Error, OSError):
        pass

    # Fallback lightweight RIFF/WAVE parser for IEEE float32 / PCM24
    try:
        with wav_path.open("rb") as fh:
            hdr = fh.read(12)
            if len(hdr) < 12 or hdr[:4] != b"RIFF" or hdr[8:12] != b"WAVE":
                return info
            audio_fmt = ch = sr = bits = byte_rate = data_size = None
            while True:
                chdr = fh.read(8)
                if len(chdr) < 8:
                    break
                cid, csize = struct.unpack("<4sI", chdr)
                if cid == b"fmt " and csize >= 16:
                    fmt_data = fh.read(csize)
                    audio_fmt, ch, sr, byte_rate, _align, bits = struct.unpack_from("<HHIIHH", fmt_data, 0)
                elif cid == b"data":
                    data_size = csize
                    break
                else:
                    fh.seek(csize + (csize & 1), os.SEEK_CUR)
            if sr and ch and bits:
                fmt_label = "F32" if audio_fmt == 3 else (f"PCM{bits}" if audio_fmt == 1 else f"FMT{audio_fmt}")
                dur = (data_size / byte_rate) if (data_size and byte_rate) else None
                info.update({
                    "channels": ch,
                    "sample_rate": sr,
                    "bit_depth": bits,
                    "format": fmt_label,
                    "duration_s": dur,
                })
    except (OSError, struct.error):
        pass
    return info


def discover_wav_assets(out_html: Path, models_dir: Path, assets_dir: Optional[Path]) -> Tuple[List[Dict[str, Any]], Optional[Path]]:
    candidates: List[Path] = []
    if assets_dir is not None:
        candidates.append(assets_dir)
    else:
        candidates.extend([
            out_html.resolve().parent / "assets",
            models_dir.resolve().parent / "assets",
        ])

    chosen: Optional[Path] = None
    for cand in candidates:
        if cand.is_dir():
            chosen = cand
            break
    if chosen is None:
        return [], None

    wavs: List[Dict[str, Any]] = []
    out_dir = out_html.resolve().parent
    for wp in sorted(chosen.rglob("*.wav")):
        if not wp.is_file():
            continue
        rel = os.path.relpath(wp.resolve(), out_dir)
        rel_posix = rel.replace(os.sep, "/")
        src_url = "/".join(urllib.parse.quote(part) for part in rel_posix.split("/"))
        meta = _probe_wav_meta(wp)
        wavs.append({
            "name": wp.name,
            "rel_path": rel_posix,
            "src_url": src_url,
            **meta,
        })
    return wavs, chosen


# ---------------------------------------------------------------------------
# Inline SVG Chart Generators (Zero External Libraries)
# ---------------------------------------------------------------------------
def render_svg_hbar_chart(
    rows: Sequence[Dict[str, Any]],
    title: str,
    value_key: str = "count",
    max_rows: int = 16,
) -> str:
    if not rows:
        return f'<div class="empty-state">No distribution data available for {_esc(title)}.</div>'

    shown = list(rows[:max_rows])
    max_val = max(float(r.get(value_key, 0.0)) for r in shown) or 1.0
    row_h = 28
    pad_top = 12
    pad_bottom = 26
    label_w = 210
    bar_max_w = 360
    right_w = 130
    width = label_w + bar_max_w + right_w
    height = pad_top + len(shown) * row_h + pad_bottom

    lines: List[str] = [
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
    ]
    # Vertical grid ticks
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = label_w + frac * bar_max_w
        lines.append(
            f'<line x1="{x:.1f}" y1="{pad_top - 4}" x2="{x:.1f}" y2="{height - pad_bottom + 2}" '
            f'stroke="rgba(148,163,184,0.16)" stroke-dasharray="3,4" />'
        )
        tick_val = int(round(max_val * frac))
        lines.append(
            f'<text x="{x:.1f}" y="{height - 8}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="10" font-family="ui-monospace,SFMono-Regular,monospace">{tick_val:,}</text>'
        )

    for idx, row in enumerate(shown):
        y = pad_top + idx * row_h
        lbl = str(row.get("label", "unknown"))
        if len(lbl) > 28:
            lbl = lbl[:25] + "..."
        val = float(row.get(value_key, 0.0))
        bw = max(2.0 if val > 0 else 0.0, (val / max_val) * bar_max_w)
        role = str(row.get("role", "unknown")).lower()
        if "clean" in role:
            color = "#34d399"
        elif "acting" in role:
            color = "#a78bfa"
        else:
            color = CHART_PALETTE[idx % len(CHART_PALETTE)]
        dur = float(row.get("duration_s", 0.0) or 0.0)
        suffix = f"{int(round(val)):,}"
        if dur > 0:
            suffix += f" ({_fmt_duration(dur)})"
        tip = f"{row.get('label', 'unknown')}: {int(round(val)):,} clips | role={role}"
        if dur > 0:
            tip += f" | {_fmt_duration(dur)}"

        lines.append(f"<g><title>{_esc(tip)}</title>")
        lines.append(
            f'<text x="{label_w - 10}" y="{y + 16}" text-anchor="end" '
            f'fill="#e2e8f0" font-size="11.5" font-family="ui-monospace,SFMono-Regular,monospace">{_esc(lbl)}</text>'
        )
        lines.append(
            f'<rect x="{label_w}" y="{y + 4}" width="{bar_max_w}" height="16" rx="4" '
            f'fill="rgba(15,23,42,0.55)" />'
        )
        lines.append(
            f'<rect x="{label_w}" y="{y + 4}" width="{bw:.1f}" height="16" rx="4" '
            f'fill="{color}" fill-opacity="0.88" />'
        )
        lines.append(
            f'<text x="{label_w + bar_max_w + 8}" y="{y + 16}" '
            f'fill="#cbd5e1" font-size="11" font-family="ui-monospace,SFMono-Regular,monospace">{_esc(suffix)}</text>'
        )
        lines.append("</g>")

    lines.append("</svg>")
    return "\n".join(lines)


def render_svg_loss_curve(
    series: Dict[str, List[Tuple[float, float]]],
    title: str,
) -> str:
    if not series:
        return '<div class="empty-state">No numeric loss curve series found in report JSON.</div>'

    width, height = 640, 220
    pad_l, pad_r, pad_t, pad_b = 58, 18, 16, 32
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = [x for pts in series.values() for x, _ in pts]
    all_y = [y for pts in series.values() for _, y in pts]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    if abs(max_x - min_x) < 1e-9:
        min_x -= 1.0
        max_x += 1.0
    if abs(max_y - min_y) < 1e-9:
        delta = max(0.1, abs(min_y) * 0.1)
        min_y -= delta
        max_y += delta
    else:
        margin = (max_y - min_y) * 0.08
        min_y -= margin
        max_y += margin

    def sx(x: float) -> float:
        return pad_l + ((x - min_x) / (max_x - min_x)) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - min_y) / (max_y - min_y)) * plot_h

    parts: List[str] = [
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="6" fill="rgba(15,23,42,0.55)" stroke="rgba(148,163,184,0.18)" />',
    ]

    for i in range(5):
        frac = i / 4.0
        yv = min_y + (max_y - min_y) * frac
        yy = sy(yv)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
            f'stroke="rgba(148,163,184,0.14)" stroke-dasharray="3,4" />'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            f'font-size="10" font-family="ui-monospace,SFMono-Regular,monospace">{_fmt_num(yv, 3)}</text>'
        )

    for frac in (0.0, 0.5, 1.0):
        xv = min_x + (max_x - min_x) * frac
        xx = sx(xv)
        parts.append(
            f'<text x="{xx:.1f}" y="{height - 10}" text-anchor="middle" fill="#94a3b8" '
            f'font-size="10" font-family="ui-monospace,SFMono-Regular,monospace">{int(round(xv)):,}</text>'
        )

    legend_items: List[str] = []
    for idx, (label, pts) in enumerate(series.items()):
        color = CHART_PALETTE[idx % len(CHART_PALETTE)]
        ordered = sorted(pts, key=lambda p: p[0])
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in ordered)
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.1" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{poly}" />'
        )
        for x, y in ordered:
            parts.append(
                f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.8" fill="{color}">'
                f'<title>{_esc(label)} @ step {int(round(x))}: {_fmt_num(y, 5)}</title></circle>'
            )
        last_y = ordered[-1][1]
        legend_items.append(
            f'<span class="legend-item"><i style="background:{color}"></i>'
            f'{_esc(label)}: <strong>{_fmt_num(last_y, 4)}</strong></span>'
        )

    parts.append("</svg>")
    legend_html = f'<div class="legend">{"".join(legend_items)}</div>'
    return "\n".join(parts) + legend_html


# ---------------------------------------------------------------------------
# HTML Rendering
# ---------------------------------------------------------------------------
CSS = """
:root {
  color-scheme: dark;
  --bg-0: #050811;
  --bg-1: #0b1222;
  --glass: rgba(15, 23, 42, 0.62);
  --glass-strong: rgba(17, 27, 48, 0.78);
  --border: rgba(148, 163, 184, 0.18);
  --text: #e2e8f0;
  --muted: #94a3b8;
  --cyan: #38bdf8;
  --emerald: #34d399;
  --amber: #fbbf24;
  --rose: #fb7185;
  --violet: #a78bfa;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  min-height: 100vh;
  font-family: var(--sans);
  color: var(--text);
  background:
    radial-gradient(900px 520px at 10% -5%, rgba(56, 189, 248, 0.16), transparent 60%),
    radial-gradient(760px 480px at 90% 8%, rgba(167, 139, 250, 0.14), transparent 58%),
    radial-gradient(640px 420px at 50% 100%, rgba(52, 211, 153, 0.10), transparent 65%),
    linear-gradient(180deg, var(--bg-0), var(--bg-1));
  line-height: 1.5;
}
.container {
  max-width: 1280px;
  margin: 0 auto;
  padding: 28px 22px 60px;
}
.glass {
  background: var(--glass);
  border: 1px solid var(--border);
  border-radius: 16px;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 18px 42px rgba(0, 0, 0, 0.36);
}
header.hero {
  padding: 26px 28px;
  margin-bottom: 22px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 18px;
  background: linear-gradient(135deg, rgba(15, 23, 42, 0.84), rgba(17, 27, 48, 0.66));
}
.hero h1 {
  margin: 0 0 6px;
  font-size: clamp(1.4rem, 2.5vw, 2rem);
  letter-spacing: -0.02em;
}
.hero .subtitle {
  margin: 0;
  color: var(--muted);
  font-size: 0.92rem;
}
.mono { font-family: var(--mono); }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 14px;
  margin-bottom: 22px;
}
.kpi {
  padding: 16px 18px;
}
.kpi .label {
  color: var(--muted);
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}
.kpi .value {
  margin-top: 6px;
  font-size: 1.45rem;
  font-weight: 700;
  font-family: var(--mono);
}
.kpi .hint {
  margin-top: 4px;
  font-size: 0.78rem;
  color: var(--muted);
}
section.panel {
  padding: 20px 22px;
  margin-bottom: 20px;
}
section.panel h2 {
  margin: 0 0 14px;
  font-size: 1.08rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}
.grid-2 {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 16px;
}
.subcard {
  background: var(--glass-strong);
  border: 1px solid rgba(148, 163, 184, 0.14);
  border-radius: 12px;
  padding: 14px 16px;
}
.subcard h3 {
  margin: 0 0 10px;
  font-size: 0.93rem;
  color: #f1f5f9;
}
.table-wrap {
  overflow-x: auto;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.84rem;
}
th, td {
  text-align: left;
  padding: 10px 10px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.12);
  vertical-align: top;
}
th {
  color: var(--muted);
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  white-space: nowrap;
}
tr:last-child td { border-bottom: none; }
.badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  font-family: var(--mono);
  letter-spacing: 0.03em;
  border: 1px solid transparent;
  white-space: nowrap;
}
.badge-pass { background: rgba(52, 211, 153, 0.14); color: #6ee7b7; border-color: rgba(52, 211, 153, 0.36); }
.badge-warn { background: rgba(251, 191, 36, 0.14); color: #fde68a; border-color: rgba(251, 191, 36, 0.36); }
.badge-fail { background: rgba(251, 113, 133, 0.16); color: #fda4af; border-color: rgba(251, 113, 133, 0.42); }
.badge-info { background: rgba(56, 189, 248, 0.14); color: #7dd3fc; border-color: rgba(56, 189, 248, 0.34); }
.badge-neutral { background: rgba(148, 163, 184, 0.12); color: #cbd5e1; border-color: rgba(148, 163, 184, 0.25); }
.badge-stack { display: flex; flex-wrap: wrap; gap: 5px; }
.chart-svg { width: 100%; height: auto; display: block; }
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 16px;
  margin-top: 8px;
  font-size: 0.78rem;
  color: var(--muted);
  font-family: var(--mono);
}
.legend-item { display: inline-flex; align-items: center; gap: 6px; }
.legend-item i { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
.meta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
}
.audio-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 14px;
}
.audio-card {
  background: var(--glass-strong);
  border: 1px solid rgba(148, 163, 184, 0.15);
  border-radius: 12px;
  padding: 12px 14px;
}
.audio-card .title {
  font-family: var(--mono);
  font-size: 0.83rem;
  word-break: break-all;
  margin-bottom: 4px;
}
.audio-card .meta {
  color: var(--muted);
  font-size: 0.75rem;
  font-family: var(--mono);
  margin-bottom: 8px;
}
audio {
  width: 100%;
  height: 36px;
  border-radius: 8px;
}
.empty-state {
  padding: 18px;
  border: 1px dashed rgba(148, 163, 184, 0.28);
  border-radius: 10px;
  color: var(--muted);
  font-size: 0.86rem;
  text-align: center;
}
footer {
  margin-top: 26px;
  text-align: center;
  color: var(--muted);
  font-size: 0.78rem;
  font-family: var(--mono);
}
@media print {
  body { background: #0b1222; }
  .glass { backdrop-filter: none; box-shadow: none; }
}
"""


def build_html_report(
    models_dir: Path,
    model_rows: List[Dict[str, Any]],
    fetch_summary: Dict[str, Any],
    reports: List[Dict[str, Any]],
    oracle: Optional[Dict[str, Any]],
    wavs: List[Dict[str, Any]],
    assets_dir: Optional[Path],
) -> str:
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n_models = len(model_rows)
    n_fail = sum(1 for m in model_rows if m.get("status") == "FAIL")
    n_pass = sum(1 for m in model_rows if m.get("status") == "PASS")
    n_sha_ok = sum(
        1 for m in model_rows
        if m.get("footer_ok") is True or m.get("sidecar_ok") is True
    )
    n_size_exact = sum(1 for m in model_rows if m.get("size_exact") is True)
    n_size_checked = sum(1 for m in model_rows if m.get("size_exact") is not None)
    voxspk_rows = [m for m in model_rows if m.get("causality", {}).get("applicable")]
    causal_label = "N/A"
    causal_tone = "neutral"
    if voxspk_rows:
        r0 = voxspk_rows[0]["causality"]
        leak = r0.get("causal_leak")
        if leak is not None:
            try:
                causal_label = f"leak={float(leak):.4g}"
                causal_tone = "pass" if float(leak) <= 1e-6 else "fail"
            except (TypeError, ValueError):
                causal_label = _esc(leak)
                causal_tone = "warn"
        else:
            causal_label = f"RF={r0.get('receptive_field_frames')}f"
            causal_tone = "info"

    oracle_ok = oracle.get("overall_ok") if isinstance(oracle, dict) else None
    if n_fail > 0 or oracle_ok is False:
        overall_badge = _badge("GATE: FAIL", "fail")
    elif n_models > 0 and n_pass == n_models and (oracle_ok is True or oracle is None):
        overall_badge = _badge("GATE: PASS", "pass")
    else:
        overall_badge = _badge("GATE: REVIEW", "warn")

    # Model table rows
    if model_rows:
        m_trs: List[str] = []
        for m in model_rows:
            badges: List[str] = []
            if m.get("footer_ok") is True:
                badges.append(_badge("FOOTER OK", "pass"))
            elif m.get("footer_ok") is False:
                badges.append(_badge("FOOTER FAIL", "fail"))
            else:
                badges.append(_badge("NO FOOTER", "neutral"))
            if m.get("sidecar_ok") is True:
                badges.append(_badge("SIDECAR OK", "pass"))
            elif m.get("sidecar_ok") is False:
                badges.append(_badge("SIDECAR FAIL", "fail"))
            else:
                badges.append(_badge("NO SIDECAR", "neutral"))

            sz_exact = m.get("size_exact")
            if sz_exact is True:
                sz_badge = _badge("EXACT", "pass")
            elif sz_exact is False:
                sz_badge = _badge(f"EXP {m['expected_size']:,}", "fail")
            else:
                sz_badge = _badge("CUSTOM", "neutral")

            c_info = m.get("causality", {})
            if c_info.get("applicable"):
                rf_txt = f"{c_info.get('receptive_field_frames')}f ({c_info.get('receptive_field_ms', 0):.0f} ms)"
                leak = c_info.get("causal_leak")
                if leak is not None:
                    try:
                        c_badge = _badge(f"leak={float(leak):.3g}", "pass" if float(leak) <= 1e-6 else "fail")
                    except (TypeError, ValueError):
                        c_badge = _badge(str(leak), "warn")
                else:
                    c_badge = _badge("left-pad causal", "info")
                caus_html = f'{c_badge}<div class="mono" style="font-size:0.74rem;color:var(--muted);margin-top:3px">{_esc(rf_txt)}</div>'
            else:
                caus_html = '<span style="color:var(--muted)">—</span>'

            det = m.get("details", {})
            det_html = f'<div class="mono" style="font-size:0.77rem">{_esc(det.get("dims", ""))}</div>'
            if "flags" in det:
                det_html += (
                    '<div style="margin-top:4px" class="badge-stack">'
                    + "".join(_badge(f, "info") for f in det["flags"])
                    + "</div>"
                )
            sha = m.get("full_sha256", "")
            sha_short = f"{sha[:12]}…{sha[-8:]}" if len(sha) >= 20 else sha
            st_tone = "pass" if m["status"] == "PASS" else ("fail" if m["status"] == "FAIL" else "warn")
            m_trs.append(
                f"<tr>"
                f"<td><strong class=\"mono\">{_esc(m['name'])}</strong><div style=\"margin-top:4px\">{_badge(m['magic'], 'info')}</div></td>"
                f"<td>{_badge(m['status'], st_tone)}</td>"
                f"<td class=\"mono\">{m['size']:,} B<div style=\"color:var(--muted);font-size:0.74rem\">{_fmt_bytes(m['size'])}</div><div style=\"margin-top:3px\">{sz_badge}</div></td>"
                f"<td><div class=\"badge-stack\">{''.join(badges)}</div><div class=\"mono\" style=\"font-size:0.72rem;color:var(--muted);margin-top:4px\" title=\"{_esc(sha)}\">{_esc(sha_short)}</div></td>"
                f"<td>{caus_html}</td>"
                f"<td>{det_html}</td>"
                f"</tr>"
            )
        models_html = (
            '<div class="table-wrap"><table>'
            "<thead><tr><th>Binary</th><th>Status</th><th>Size Check</th><th>SHA-256 Verification</th><th>Causality</th><th>Header Details</th></tr></thead>"
            f"<tbody>{''.join(m_trs)}</tbody></table></div>"
        )
    else:
        models_html = f'<div class="empty-state">No <code>.bin</code> model artifacts found in <code>{_esc(models_dir)}</code>.</div>'

    # Fetch distribution panel
    if fetch_summary.get("available"):
        src_svg = render_svg_hbar_chart(fetch_summary.get("by_source", []), "Source Distribution")
        ch_svg = render_svg_hbar_chart(fetch_summary.get("by_channel", []), "Channel / Firewall Distribution")
        meta_badges: List[str] = []
        if fetch_summary.get("profile"):
            meta_badges.append(_badge(f"profile={fetch_summary['profile']}", "info"))
        meta_badges.append(_badge(f"clips={fetch_summary['total_clips']:,}", "neutral"))
        if fetch_summary.get("total_duration_s", 0) > 0:
            meta_badges.append(_badge(f"dur={_fmt_duration(fetch_summary['total_duration_s'])}", "pass"))
        roles = fetch_summary.get("by_role", {})
        if "clean" in roles:
            meta_badges.append(_badge(f"clean={roles['clean']:,}", "pass"))
        if "acting" in roles:
            meta_badges.append(_badge(f"acting={roles['acting']:,}", "info"))
        rejects = fetch_summary.get("rejects", {})
        rej_html = ""
        if rejects:
            rej_html = (
                '<div class="meta-row" style="margin-top:12px">'
                + "".join(_badge(f"rej:{k}={v:,}", "warn") for k, v in sorted(rejects.items()))
                + "</div>"
            )
        fetch_html = (
            f'<div class="meta-row">{"".join(meta_badges)}</div>'
            '<div class="grid-2">'
            f'<div class="subcard"><h3>By Source <span style="color:var(--muted);font-weight:400">(green=clean, violet=acting)</span></h3>{src_svg}</div>'
            f'<div class="subcard"><h3>By Channel / Acoustic Firewall Tier</h3>{ch_svg}</div>'
            f"</div>{rej_html}"
        )
    else:
        note = fetch_summary.get("note") or "Pass --fetch-summary <summary.json|speech_manifest.jsonl> to render source/channel charts."
        fetch_html = f'<div class="empty-state">{_esc(note)}</div>'

    # Training loss curves panel
    if reports:
        cards: List[str] = []
        for rep in reports:
            pills: List[str] = [_badge(str(rep["trainer"]), "info")]
            if rep.get("device"):
                pills.append(_badge(str(rep["device"]), "neutral"))
            if rep.get("steps_completed") is not None:
                pills.append(_badge(f"steps={rep['steps_completed']}", "neutral"))
            if rep.get("best_step") is not None:
                pills.append(_badge(f"best@{rep['best_step']}", "pass"))
            if rep.get("best_score") is not None:
                pills.append(_badge(f"score={_fmt_num(rep['best_score'], 4)}", "pass"))
            if rep.get("elapsed_s") is not None:
                pills.append(_badge(f"time={_fmt_duration(float(rep['elapsed_s']))}", "neutral"))
            if rep.get("causal_leak") is not None:
                lk = float(rep["causal_leak"])
                pills.append(_badge(f"causal_leak={lk:.3g}", "pass" if lk <= 1e-6 else "fail"))
            chart = render_svg_loss_curve(rep["series"], rep["name"])
            cards.append(
                f'<div class="subcard">'
                f'<h3 class="mono">{_esc(rep["name"])}</h3>'
                f'<div class="meta-row">{"".join(pills)}</div>'
                f"{chart}</div>"
            )
        reports_html = f'<div class="grid-2">{"".join(cards)}</div>'
    else:
        reports_html = '<div class="empty-state">No <code>*_report.json</code> files found in models directory.</div>'

    # Oracle panel
    if oracle:
        o_sum = oracle.get("summary") if isinstance(oracle.get("summary"), dict) else {}
        o_badge = _badge("ORACLE PASS", "pass") if oracle.get("overall_ok") else _badge("ORACLE FAIL", "fail")
        o_pills = [
            o_badge,
            _badge(f"wavs={o_sum.get('wavs_passed', 0)}/{o_sum.get('wavs_total', 0)}", "info"),
            _badge(f"dnas={o_sum.get('dnas_passed', 0)}/{o_sum.get('dnas_total', 0)}", "info"),
            _badge(f"scripts={o_sum.get('script_checks_passed', 0)}/{o_sum.get('script_checks_total', 0)}", "info"),
            _badge(
                f"dna_collapse={o_sum.get('dna_collapse_detected', False)}",
                "fail" if o_sum.get("dna_collapse_detected") else "pass",
            ),
            _badge(f"acc_sing={o_sum.get('accidental_sing_total', 0)}", "pass" if not o_sum.get("accidental_sing_total") else "fail"),
            _badge(f"worst_hf={_fmt_num(o_sum.get('worst_hf_hiss_ratio_mean'), 4)}", "neutral"),
            _badge(f"worst_jump={_fmt_num(o_sum.get('worst_timbre_jump_db'), 2)} dB", "neutral"),
        ]
        if o_sum.get("bench_ok") is not None:
            o_pills.append(_badge(f"bench_ok={o_sum['bench_ok']}", "pass" if o_sum["bench_ok"] else "fail"))

        extra_tables: List[str] = []
        audio_audits = oracle.get("audio_audits")
        if isinstance(audio_audits, list) and audio_audits:
            rows = []
            for a in audio_audits:
                if not isinstance(a, dict):
                    continue
                ok = bool(a.get("ok"))
                cont = a.get("continuity") if isinstance(a.get("continuity"), dict) else {}
                rows.append(
                    f"<tr><td class=\"mono\">{_esc(a.get('file') or a.get('name') or 'wav')}</td>"
                    f"<td>{_badge('PASS' if ok else 'FAIL', 'pass' if ok else 'fail')}</td>"
                    f"<td class=\"mono\">{_fmt_num(cont.get('timbre_jump_db'), 3)} dB</td>"
                    f"<td class=\"mono\">{_fmt_num(a.get('hf_hiss_ratio_mean') or cont.get('hf_hiss_ratio_mean'), 4)}</td></tr>"
                )
            extra_tables.append(
                '<div class="subcard"><h3>Audio Audits</h3><div class="table-wrap"><table>'
                '<thead><tr><th>WAV</th><th>Result</th><th>Timbre Jump</th><th>HF Hiss Ratio</th></tr></thead>'
                f"<tbody>{''.join(rows)}</tbody></table></div></div>"
            )
        dna_audits = oracle.get("dna_audits")
        if isinstance(dna_audits, list) and dna_audits:
            rows = []
            for d in dna_audits:
                if not isinstance(d, dict):
                    continue
                ok = bool(d.get("ok"))
                rows.append(
                    f"<tr><td class=\"mono\">{_esc(d.get('file') or d.get('name') or 'dna')}</td>"
                    f"<td>{_badge('PASS' if ok else 'FAIL', 'pass' if ok else 'fail')}</td>"
                    f"<td class=\"mono\">{_esc(d.get('detail') or d.get('reason') or '—')}</td></tr>"
                )
            extra_tables.append(
                '<div class="subcard"><h3>DNA Identity Audits</h3><div class="table-wrap"><table>'
                '<thead><tr><th>DNA</th><th>Result</th><th>Detail</th></tr></thead>'
                f"<tbody>{''.join(rows)}</tbody></table></div></div>"
            )
        grid_extra = f'<div class="grid-2" style="margin-top:12px">{"".join(extra_tables)}</div>' if extra_tables else ""
        oracle_html = f'<div class="meta-row">{"".join(o_pills)}</div>{grid_extra}'
    else:
        oracle_html = '<div class="empty-state">Pass --oracle-json &lt;oracle_matrix_v1.json&gt; to display perceptual &amp; continuity audit results.</div>'

    # Audio gallery
    if wavs:
        a_cards: List[str] = []
        for w in wavs:
            meta_parts = [w.get("format", "WAV")]
            if w.get("sample_rate"):
                meta_parts.append(f"{w['sample_rate']:,} Hz")
            if w.get("channels"):
                meta_parts.append(f"{w['channels']} ch")
            if w.get("duration_s") is not None:
                meta_parts.append(_fmt_duration(float(w["duration_s"])))
            meta_parts.append(_fmt_bytes(int(w["size"])))
            a_cards.append(
                f'<div class="audio-card">'
                f'<div class="title">{_esc(w["name"])}</div>'
                f'<div class="meta">{" · ".join(_esc(p) for p in meta_parts)}</div>'
                f'<audio controls preload="metadata" src="{_esc(w["src_url"])}"></audio>'
                f'<div style="margin-top:5px;font-size:0.7rem;color:var(--muted)" class="mono">{_esc(w["rel_path"])}</div>'
                f"</div>"
            )
        audio_header_note = f"{len(wavs)} WAV file(s) from {assets_dir}"
        audio_html = f'<div class="audio-grid">{"".join(a_cards)}</div>'
    else:
        audio_header_note = "No assets/*.wav found"
        audio_html = '<div class="empty-state">No <code>.wav</code> files detected in <code>assets/</code>. Drop audition renders into <code>assets/</code> and re-run to embed players.</div>'

    fetch_kpi = f"{fetch_summary['total_clips']:,}" if fetch_summary.get("available") else "—"
    fetch_hint = _fmt_duration(fetch_summary["total_duration_s"]) if fetch_summary.get("total_duration_s", 0) > 0 else (
        fetch_summary.get("profile") or "no fetch summary"
    )
    oracle_kpi = "PASS" if oracle_ok is True else ("FAIL" if oracle_ok is False else "—")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ursula Cinema Matrix Review</title>
<style>{CSS}</style>
</head>
<body>
<div class="container">
  <header class="hero glass">
    <div>
      <h1>Ursula Cinema Matrix — Standalone Review</h1>
      <p class="subtitle">Zero-CDN dark-glass audit · models dir: <span class="mono">{_esc(models_dir)}</span> · generated {_esc(now_utc)}</p>
    </div>
    <div>{overall_badge}</div>
  </header>

  <div class="kpi-grid">
    <div class="kpi glass">
      <div class="label">Models Scanned</div>
      <div class="value">{n_models}</div>
      <div class="hint">{n_pass} passed · {n_fail} failed</div>
    </div>
    <div class="kpi glass">
      <div class="label">SHA-256 Verified</div>
      <div class="value">{n_sha_ok}/{n_models}</div>
      <div class="hint">footer or .sha256 sidecar</div>
    </div>
    <div class="kpi glass">
      <div class="label">Exact Binary Size</div>
      <div class="value">{n_size_exact}/{n_size_checked or n_models}</div>
      <div class="hint">locked URSSPK01/VOXSPK01/VOXVOC02</div>
    </div>
    <div class="kpi glass">
      <div class="label">VOXSPK01 Causality</div>
      <div class="value">{_badge(causal_label, causal_tone)}</div>
      <div class="hint">left-padded ConvNeXt</div>
    </div>
    <div class="kpi glass">
      <div class="label">Fetch Corpus</div>
      <div class="value">{_esc(fetch_kpi)}</div>
      <div class="hint">{_esc(fetch_hint)}</div>
    </div>
    <div class="kpi glass">
      <div class="label">Oracle Gate</div>
      <div class="value">{_esc(oracle_kpi)}</div>
      <div class="hint">{len(wavs)} WAV audition asset(s)</div>
    </div>
  </div>

  <section class="panel glass">
    <h2><span>1. Binary Integrity, SHA-256 &amp; Causality Checks</span>{_badge(f"{n_models} artifacts", "info")}</h2>
    {models_html}
  </section>

  <section class="panel glass">
    <h2><span>2. Corpus Source &amp; Channel Distribution</span>{_badge("Acoustic Firewall", "pass")}</h2>
    {fetch_html}
  </section>

  <section class="panel glass">
    <h2><span>3. Training Loss Curves</span>{_badge(f"{len(reports)} report(s)", "info")}</h2>
    {reports_html}
  </section>

  <section class="panel glass">
    <h2><span>4. Perceptual Oracle Audit</span></h2>
    {oracle_html}
  </section>

  <section class="panel glass">
    <h2><span>5. Audio Audition Gallery (<code>assets/</code>)</span>{_badge(audio_header_note, "neutral")}</h2>
    {audio_html}
  </section>

  <footer>Generated by scripts/render_cinema_matrix_report.py · stdlib Python only · zero external CDNs</footer>
</div>
</body>
</html>
"""


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a standalone dark-glass HTML review for the Ursula Cinema Matrix."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory containing Ursula *.bin models, *.sha256 sidecars, and *_report.json files.",
    )
    parser.add_argument(
        "--fetch-summary",
        type=Path,
        default=None,
        help="Optional path to fetch summary JSON or speech_manifest.jsonl.",
    )
    parser.add_argument(
        "--oracle-json",
        type=Path,
        default=None,
        help="Optional path to matrix_eval_oracle.py output JSON.",
    )
    parser.add_argument(
        "--out-html",
        type=Path,
        required=True,
        help="Output path for the standalone HTML report.",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=None,
        help="Optional explicit directory to scan for *.wav audition files (defaults to assets/).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    models_dir: Path = args.models_dir
    out_html: Path = args.out_html

    reports, report_index = load_training_reports(models_dir)

    bin_paths: List[Path] = []
    if models_dir.is_dir():
        found = sorted(p for p in models_dir.glob("*.bin") if p.is_file())
        priority_set = {name: i for i, name in enumerate(PRIORITY_MODEL_NAMES)}
        found.sort(key=lambda p: (priority_set.get(p.name, 999), p.name))
        bin_paths = found

    model_rows = [inspect_model_binary(p, report_index) for p in bin_paths]
    fetch_summary = load_fetch_summary(args.fetch_summary)
    oracle = load_oracle_json(args.oracle_json)
    wavs, chosen_assets = discover_wav_assets(out_html, models_dir, args.assets_dir)

    doc = build_html_report(
        models_dir=models_dir,
        model_rows=model_rows,
        fetch_summary=fetch_summary,
        reports=reports,
        oracle=oracle,
        wavs=wavs,
        assets_dir=chosen_assets,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    print(
        f"[REPORT] Wrote {out_html} "
        f"(models={len(model_rows)}, reports={len(reports)}, wavs={len(wavs)}, "
        f"fetch_clips={fetch_summary.get('total_clips', 0)}, oracle={'yes' if oracle else 'no'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
