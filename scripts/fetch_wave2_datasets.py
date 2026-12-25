#!/usr/bin/env python3
"""
Wave 2 Dataset Factory & Standalone Dryness Gate for Ursula (`ursula/dataset_manifest/v2`).

Pure-Python-stdlib CLI (lazy-imports `huggingface_hub`, `pyarrow`, and `soundfile` only inside
download functions so `--dry-run`, `--inspect`, and unit tests run with zero external deps!).

Verified corpora from `docs/moonshots/ursula-10yr-peak/DEEPREACH_DATA_AND_MODELS.md`:
  - `ptdb_tug`  : `gilkeyio/ptdb-tug` (HF mirror, 48 kHz / 16-bit, ODbL v1.0, simultaneous EGG)
  - `vctk`      : `sanchit-gandhi/vctk` (HF parquet, 48 kHz dry speech, CC BY 4.0)
  - `gtsinger`  : `AaronZ345/GTSinger` (HF direct `English/` WAVs, 48 kHz dry singing, CC BY-NC-SA 4.0)*
  - `tinysol`   : `dronefreak/TinySOL` (HF parquet, 44.1 kHz, 14 orchestral solos, CC BY 4.0)
  - `guitarset` : `taohu/guitarset` (HF parquet, 44.1 kHz, acoustic guitar, CC BY 4.0)
  - `eg_ipt`    : Zenodo record `15205643` (96 kHz / 24-bit, CC BY 4.0, optional `--include-zenodo`)

*License hygiene note: Per `PHASE2_DATA_DISTILL_BRIEF.md`, GTSinger is upstream `CC BY-NC-SA 4.0`
so it is tagged `license_tier="research"` (`commercial_safe=False`). Pass `--license-tier commercial`
to exclude research-only corpora when building commercial-clean checkpoints.
"""

from __future__ import annotations

import argparse
import array
import io
import json
import math
import os
import shutil
import socket
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

MANIFEST_SCHEMA = "ursula/dataset_manifest/v2"
DEFAULT_SOURCES = ("gtsinger", "vctk", "ptdb_tug", "tinysol", "guitarset")
DEFAULT_MIN_SR = 44100
DEFAULT_FLOOR_P10_DB_MAX = -45.0
DEFAULT_CLIP_THRESHOLD = 0.999
DEFAULT_SILENCE_RMS_DB_MIN = -60.0
ZENODO_TIMEOUT_RC = 28


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    backend: str  # "hf_direct_wav" | "hf_parquet" | "zenodo_record"
    repo_or_url: str
    license: str
    license_tier: str  # "commercial" | "research"
    commercial_safe: bool
    native_sr: int
    bit_depth: int
    modality: str
    default_max_files: int
    est_avg_duration_s: float
    license_note: str
    subdir_filter: Optional[str] = None
    zenodo_record_id: Optional[str] = None


DATASET_REGISTRY: Dict[str, DatasetSpec] = {
    "ptdb_tug": DatasetSpec(
        name="ptdb_tug",
        backend="hf_parquet",
        repo_or_url="gilkeyio/ptdb-tug",
        license="ODbL v1.0 / DbCL",
        license_tier="commercial",
        commercial_safe=True,
        native_sr=48000,
        bit_depth=16,
        modality="speech+egg",
        default_max_files=1600,
        est_avg_duration_s=4.5,
        license_note="Commercial-safe w/ attribution + share-alike DB; verify TIMIT text terms before redistributing transcripts.",
    ),
    "vctk": DatasetSpec(
        name="vctk",
        backend="hf_parquet",
        repo_or_url="sanchit-gandhi/vctk",
        license="CC BY 4.0",
        license_tier="commercial",
        commercial_safe=True,
        native_sr=48000,
        bit_depth=16,
        modality="speech",
        default_max_files=1200,
        est_avg_duration_s=3.5,
        license_note="Commercial-safe w/ attribution (dry studio 48 kHz speech).",
    ),
    "gtsinger": DatasetSpec(
        name="gtsinger",
        backend="hf_direct_wav",
        repo_or_url="AaronZ345/GTSinger",
        license="CC BY-NC-SA 4.0",
        license_tier="research",
        commercial_safe=False,
        native_sr=48000,
        bit_depth=24,
        modality="singing",
        default_max_files=1600,
        est_avg_duration_s=6.0,
        license_note="Upstream GTSinger is CC BY-NC-SA 4.0 (research-only; exclude via --license-tier commercial for commercial ship).",
        subdir_filter="english",
    ),
    "tinysol": DatasetSpec(
        name="tinysol",
        backend="hf_parquet",
        repo_or_url="dronefreak/TinySOL",
        license="CC BY 4.0",
        license_tier="commercial",
        commercial_safe=True,
        native_sr=44100,
        bit_depth=16,
        modality="instrument_orchestral",
        default_max_files=1200,
        est_avg_duration_s=3.0,
        license_note="Commercial-safe w/ attribution (14 orchestral solo instruments, ordinario).",
    ),
    "guitarset": DatasetSpec(
        name="guitarset",
        backend="hf_parquet",
        repo_or_url="taohu/guitarset",
        license="CC BY 4.0",
        license_tier="commercial",
        commercial_safe=True,
        native_sr=44100,
        bit_depth=16,
        modality="instrument_guitar",
        default_max_files=600,
        est_avg_duration_s=28.0,
        license_note="Commercial-safe w/ attribution (acoustic steel-string guitar; code MIT).",
    ),
    "eg_ipt": DatasetSpec(
        name="eg_ipt",
        backend="zenodo_record",
        repo_or_url="https://zenodo.org/records/15205643",
        license="CC BY 4.0",
        license_tier="commercial",
        commercial_safe=True,
        native_sr=96000,
        bit_depth=24,
        modality="instrument_electric_guitar_di",
        default_max_files=1200,
        est_avg_duration_s=2.0,
        license_note="Commercial-safe w/ attribution (19 EG techniques, DI + close + room mics; optional Zenodo pull).",
        zenodo_record_id="15205643",
    ),
}


# =============================================================================
# Pure-Python RIFF/WAVE Header Parser & Dryness Gate
# =============================================================================
def _read_wav_header_and_mono_samples(
    path: Path,
    max_seconds: float = 30.0,
) -> Tuple[Dict[str, Any], List[float]]:
    """Parse RIFF/WAVE header (PCM 8/16/24/32-bit, float32, WAVE_FORMAT_EXTENSIBLE)
    and decode up to `max_seconds` to normalized mono floats in [-1.0, 1.0]."""
    with path.open("rb") as f:
        riff = f.read(12)
        if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"Not a RIFF/WAVE file: {path}")

        fmt_tag: Optional[int] = None
        channels = 0
        sample_rate = 0
        bits_per_sample = 0
        block_align = 0
        subfmt_guid: Optional[bytes] = None
        data_offset: Optional[int] = None
        data_size = 0

        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            chunk_id, chunk_size = struct.unpack("<4sI", hdr)
            chunk_start = f.tell()
            if chunk_id == b"fmt ":
                fmt_bytes = f.read(chunk_size)
                if len(fmt_bytes) < 16:
                    raise ValueError(f"Truncated fmt chunk in {path}")
                (
                    fmt_tag,
                    channels,
                    sample_rate,
                    _byte_rate,
                    block_align,
                    bits_per_sample,
                ) = struct.unpack_from("<HHIIHH", fmt_bytes, 0)
                if fmt_tag == 0xFFFE and len(fmt_bytes) >= 40:
                    subfmt_guid = fmt_bytes[24:40]
            elif chunk_id == b"data":
                data_offset = chunk_start
                data_size = chunk_size
                break
            # Chunks are word-aligned (padded to even byte boundary)
            next_pos = chunk_start + chunk_size + (chunk_size & 1)
            f.seek(next_pos)

        if fmt_tag is None or data_offset is None or channels <= 0 or sample_rate <= 0:
            raise ValueError(f"Missing required fmt/data chunk in {path}")

        # Resolve WAVE_FORMAT_EXTENSIBLE subformat GUID
        effective_tag = fmt_tag
        if fmt_tag == 0xFFFE and subfmt_guid is not None:
            pcm_guid = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
            flt_guid = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
            if subfmt_guid == pcm_guid:
                effective_tag = 1
            elif subfmt_guid == flt_guid:
                effective_tag = 3
            else:
                raise ValueError(f"Unsupported WAVE_FORMAT_EXTENSIBLE subformat in {path}")

        bytes_per_sample = bits_per_sample // 8
        if block_align <= 0:
            block_align = channels * bytes_per_sample
        total_frames = data_size // block_align if block_align > 0 else 0
        duration_s = total_frames / float(sample_rate)

        frames_to_read = min(total_frames, max(1, int(sample_rate * max_seconds))) if total_frames > 0 else 0
        f.seek(data_offset)
        raw = f.read(frames_to_read * block_align)

    meta = {
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "bit_depth": int(bits_per_sample),
        "format_tag": int(effective_tag),
        "total_frames": int(total_frames),
        "duration_s": round(duration_s, 6),
    }

    if not raw or frames_to_read == 0:
        return meta, []

    mono: List[float] = []
    if effective_tag == 1 and bits_per_sample == 16:
        samples = array.array("h")
        samples.frombytes(raw[: (len(raw) // 2) * 2])
        if sys.byteorder != "little":
            samples.byteswap()
        inv = 1.0 / 32768.0
        if channels == 1:
            mono = [s * inv for s in samples]
        else:
            mono = [
                (sum(samples[i : i + channels]) / channels) * inv
                for i in range(0, len(samples) - channels + 1, channels)
            ]
    elif effective_tag == 1 and bits_per_sample == 24:
        inv = 1.0 / 8388608.0
        step = 3 * channels
        n_full = len(raw) // step
        for fi in range(n_full):
            acc = 0.0
            base = fi * step
            for ch in range(channels):
                off = base + ch * 3
                val = raw[off] | (raw[off + 1] << 8) | (raw[off + 2] << 16)
                if val & 0x800000:
                    val -= 0x1000000
                acc += val * inv
            mono.append(acc / channels)
    elif effective_tag == 1 and bits_per_sample == 32:
        samples = array.array("i")
        samples.frombytes(raw[: (len(raw) // 4) * 4])
        if sys.byteorder != "little":
            samples.byteswap()
        inv = 1.0 / 2147483648.0
        if channels == 1:
            mono = [s * inv for s in samples]
        else:
            mono = [
                (sum(samples[i : i + channels]) / channels) * inv
                for i in range(0, len(samples) - channels + 1, channels)
            ]
    elif effective_tag == 1 and bits_per_sample == 8:
        inv = 1.0 / 128.0
        if channels == 1:
            mono = [(b - 128) * inv for b in raw]
        else:
            n_full = len(raw) // channels
            mono = [
                (sum((raw[fi * channels + ch] - 128) for ch in range(channels)) / channels) * inv
                for fi in range(n_full)
            ]
    elif effective_tag == 3 and bits_per_sample == 32:
        samples = array.array("f")
        samples.frombytes(raw[: (len(raw) // 4) * 4])
        if sys.byteorder != "little":
            samples.byteswap()
        if channels == 1:
            mono = list(samples)
        else:
            mono = [
                sum(samples[i : i + channels]) / channels
                for i in range(0, len(samples) - channels + 1, channels)
            ]
    else:
        raise ValueError(
            f"Unsupported WAV encoding (tag={effective_tag}, bits={bits_per_sample}) in {path}"
        )

    return meta, mono


def _amp_to_db(amp: float, floor_db: float = -120.0) -> float:
    if amp <= 0.0:
        return floor_db
    return max(floor_db, 20.0 * math.log10(amp))


def inspect_wav_dryness(
    path: str | Path,
    min_sr: int = DEFAULT_MIN_SR,
    floor_p10_db_max: float = DEFAULT_FLOOR_P10_DB_MAX,
    clip_threshold: float = DEFAULT_CLIP_THRESHOLD,
    silence_rms_db_min: float = DEFAULT_SILENCE_RMS_DB_MIN,
    min_duration_s: float = 0.1,
    frame_ms: float = 20.0,
) -> Dict[str, Any]:
    """Pure-Python WAV header + RMS/peak/clip/noise-floor dryness checker.

    Returns a JSON-serializable dict with `accepted: bool`, `reasons: list[str]`,
    and exact acoustic stats (`sample_rate`, `channels`, `bit_depth`, `duration_s`,
    `peak`, `rms_db`, `floor_p10_db`, `clip_count`, `silence_ratio`).
    """
    wav_path = Path(path)
    meta, mono = _read_wav_header_and_mono_samples(wav_path)
    sr = meta["sample_rate"]
    duration_s = meta["duration_s"]

    reasons: List[str] = []
    if sr < min_sr:
        reasons.append(f"low_sr:{sr}<{min_sr}")
    if duration_s < min_duration_s:
        reasons.append(f"too_short:{duration_s:.3f}<{min_duration_s:.3f}")

    if not mono:
        reasons.append("silent:empty")
        return {
            "path": str(wav_path),
            **meta,
            "peak": 0.0,
            "rms_db": -120.0,
            "floor_p10_db": -120.0,
            "clip_count": 0,
            "silence_ratio": 1.0,
            "accepted": False,
            "reasons": reasons,
        }

    peak = 0.0
    sum_sq = 0.0
    clip_count = 0
    for s in mono:
        a = abs(s)
        if a > peak:
            peak = a
        if a >= clip_threshold:
            clip_count += 1
        sum_sq += s * s

    rms = math.sqrt(sum_sq / len(mono))
    rms_db = _amp_to_db(rms)

    frame_len = max(1, int(sr * (frame_ms / 1000.0)))
    frame_dbs: List[float] = []
    silent_frames = 0
    for start in range(0, len(mono), frame_len):
        chunk = mono[start : start + frame_len]
        if not chunk:
            continue
        c_rms = math.sqrt(sum(x * x for x in chunk) / len(chunk))
        c_db = _amp_to_db(c_rms)
        frame_dbs.append(c_db)
        if c_db <= silence_rms_db_min:
            silent_frames += 1

    frame_dbs.sort()
    p10_idx = int(0.10 * (len(frame_dbs) - 1)) if len(frame_dbs) > 1 else 0
    floor_p10_db = frame_dbs[p10_idx] if frame_dbs else -120.0
    silence_ratio = (silent_frames / len(frame_dbs)) if frame_dbs else 1.0

    if clip_count > 0:
        reasons.append(f"clipped:count={clip_count},peak={peak:.4f}")
    if rms_db <= silence_rms_db_min or peak < 1e-4:
        reasons.append(f"silent:rms_db={rms_db:.2f},peak={peak:.5f}")
    if floor_p10_db > floor_p10_db_max:
        reasons.append(f"noisy_floor:p10_db={floor_p10_db:.2f}>{floor_p10_db_max:.2f}")

    return {
        "path": str(wav_path),
        **meta,
        "peak": round(peak, 6),
        "rms_db": round(rms_db, 3),
        "floor_p10_db": round(floor_p10_db, 3),
        "clip_count": int(clip_count),
        "silence_ratio": round(silence_ratio, 4),
        "accepted": len(reasons) == 0,
        "reasons": reasons,
    }


def inspect_folder(
    folder: Path,
    min_sr: int = DEFAULT_MIN_SR,
    floor_p10_db_max: float = DEFAULT_FLOOR_P10_DB_MAX,
    clip_threshold: float = DEFAULT_CLIP_THRESHOLD,
    min_duration_s: float = 0.1,
    max_files: int = 0,
) -> Dict[str, Any]:
    """Run `inspect_wav_dryness` over all `*.wav` files under `folder`."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Inspect folder does not exist: {folder}")

    wavs = sorted(folder.rglob("*.wav"))
    if max_files > 0:
        wavs = wavs[:max_files]

    accepted = 0
    rejected = 0
    reject_counts: Dict[str, int] = {}
    total_duration_s = 0.0
    results: List[Dict[str, Any]] = []

    for wp in wavs:
        try:
            res = inspect_wav_dryness(
                wp,
                min_sr=min_sr,
                floor_p10_db_max=floor_p10_db_max,
                clip_threshold=clip_threshold,
                min_duration_s=min_duration_s,
            )
        except Exception as exc:
            res = {
                "path": str(wp),
                "accepted": False,
                "reasons": [f"parse_error:{exc}"],
                "duration_s": 0.0,
            }
        results.append(res)
        if res["accepted"]:
            accepted += 1
            total_duration_s += float(res.get("duration_s", 0.0))
        else:
            rejected += 1
            for r in res.get("reasons", []):
                tag = r.split(":", 1)[0]
                reject_counts[tag] = reject_counts.get(tag, 0) + 1

    return {
        "schema": "ursula/dryness_audit/v1",
        "folder": str(folder),
        "thresholds": {
            "min_sr": min_sr,
            "floor_p10_db_max": floor_p10_db_max,
            "clip_threshold": clip_threshold,
            "min_duration_s": min_duration_s,
        },
        "total_scanned": len(wavs),
        "accepted": accepted,
        "rejected": rejected,
        "accepted_duration_s": round(total_duration_s, 3),
        "reject_reason_counts": reject_counts,
        "files": results,
    }


# =============================================================================
# Lazy-Imported HF Downloaders & Timeout-Safe Zenodo Fetcher
# =============================================================================
def _download_hf_parquet(spec: DatasetSpec, out_dir: Path, max_files: int) -> Dict[str, Any]:
    """Download WAVs from a Hugging Face parquet dataset (lazy imports only)."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.wav"))
    if len(existing) >= max_files:
        return {"status": "cached", "file_count": len(existing), "out_dir": str(out_dir)}

    api = HfApi()
    parquets = [f for f in api.list_repo_files(spec.repo_or_url, repo_type="dataset") if f.endswith(".parquet")]
    written = len(existing)
    for pf in parquets:
        if written >= max_files:
            break
        local_pf = hf_hub_download(repo_id=spec.repo_or_url, filename=pf, repo_type="dataset")
        table = pq.read_table(local_pf)
        audio_col = next((c for c in table.column_names if "audio" in c.lower()), None)
        if audio_col is None:
            continue
        for row in table[audio_col].to_pylist():
            if written >= max_files:
                break
            raw = row.get("bytes") if isinstance(row, dict) else None
            if not raw:
                continue
            try:
                wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if len(wav) < int(sr * 0.5):
                    continue
                sf.write(out_dir / f"{spec.name}_{written:05d}.wav", wav, sr)
                written += 1
            except Exception:
                continue
    return {"status": "downloaded", "file_count": written, "out_dir": str(out_dir)}


def _download_hf_direct_wavs(spec: DatasetSpec, out_dir: Path, max_files: int) -> Dict[str, Any]:
    """Download direct WAVs (or zipped WAVs) from a Hugging Face dataset (lazy imports only)."""
    from huggingface_hub import HfApi, hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.rglob("*.wav"))
    if len(existing) >= max_files:
        return {"status": "cached", "file_count": len(existing), "out_dir": str(out_dir)}

    api = HfApi()
    all_files = api.list_repo_files(spec.repo_or_url, repo_type="dataset")
    sub = (spec.subdir_filter or "").lower()
    matched_wavs = [f for f in all_files if (not sub or sub in f.lower()) and f.lower().endswith(".wav")]
    written = len(existing)

    if matched_wavs:
        selected = matched_wavs[: max(0, max_files - written)]

        def _dl(idx_f: Tuple[int, str]) -> int:
            idx, fname = idx_f
            try:
                p = hf_hub_download(repo_id=spec.repo_or_url, filename=fname, repo_type="dataset")
                dst = out_dir / f"{spec.name}_{idx:05d}.wav"
                shutil.copy2(p, dst)
                return 1
            except Exception:
                return 0

        with ThreadPoolExecutor(max_workers=8) as ex:
            written += sum(ex.map(_dl, enumerate(selected, start=written)))
    else:
        zips = [f for f in all_files if (not sub or sub in f.lower()) and f.lower().endswith(".zip")]
        for zname in zips:
            if written >= max_files:
                break
            zpath = hf_hub_download(repo_id=spec.repo_or_url, filename=zname, repo_type="dataset")
            with zipfile.ZipFile(zpath) as zf:
                for member in zf.namelist():
                    if written >= max_files:
                        break
                    if member.lower().endswith(".wav") and "__MACOSX" not in member:
                        dst = out_dir / f"{spec.name}_{written:05d}.wav"
                        dst.write_bytes(zf.read(member))
                        written += 1

    return {"status": "downloaded", "file_count": written, "out_dir": str(out_dir)}


def fetch_zenodo_record(
    spec: DatasetSpec,
    out_dir: Path,
    max_files: int,
    timeout_s: int = 45,
    opener: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Fetch Zenodo record metadata + WAV/ZIP preview with strict timeout.

    On timeout (`TimeoutError`, `socket.timeout`, `URLError` wrapping timeout, or `rc=28`
    semantics), skips non-fatally and returns `status="skipped_timeout"` with `rc=28`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    record_id = spec.zenodo_record_id or spec.repo_or_url.rstrip("/").split("/")[-1]
    api_url = f"https://zenodo.org/api/records/{record_id}"
    _open = opener or urllib.request.urlopen

    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "ursula-wave2-fetcher/2.0"})
        with _open(req, timeout=timeout_s) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
    except (TimeoutError, socket.timeout) as exc:
        return {
            "status": "skipped_timeout",
            "rc": ZENODO_TIMEOUT_RC,
            "error": str(exc),
            "file_count": 0,
            "out_dir": str(out_dir),
        }
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)) or "timed out" in str(exc).lower():
            return {
                "status": "skipped_timeout",
                "rc": ZENODO_TIMEOUT_RC,
                "error": str(exc),
                "file_count": 0,
                "out_dir": str(out_dir),
            }
        return {
            "status": "skipped_error",
            "rc": 1,
            "error": str(exc),
            "file_count": 0,
            "out_dir": str(out_dir),
        }
    except Exception as exc:
        if "timed out" in str(exc).lower() or "rc=28" in str(exc).lower():
            return {
                "status": "skipped_timeout",
                "rc": ZENODO_TIMEOUT_RC,
                "error": str(exc),
                "file_count": 0,
                "out_dir": str(out_dir),
            }
        return {
            "status": "skipped_error",
            "rc": 1,
            "error": str(exc),
            "file_count": 0,
            "out_dir": str(out_dir),
        }

    files = meta.get("files", [])
    written = 0
    wav_files = [f for f in files if str(f.get("key", "")).lower().endswith(".wav") and (f.get("links") or {}).get("self")]
    zip_files = [f for f in files if str(f.get("key", "")).lower().endswith(".zip") and (f.get("links") or {}).get("self")]
    for fobj in wav_files:
        if written >= max_files:
            break
        link = (fobj.get("links") or {}).get("self")
        if not link:
            continue
        dst = out_dir / f"{spec.name}_{written:05d}.wav"
        if dst.exists():
            written += 1
            continue
        try:
            with _open(link, timeout=timeout_s) as dl_resp:
                tmp = dst.with_suffix(".wav.tmp")
                tmp.write_bytes(dl_resp.read())
                os.replace(tmp, dst)
                written += 1
        except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
            return {
                "status": "skipped_timeout" if written == 0 else "partial_timeout",
                "rc": ZENODO_TIMEOUT_RC,
                "error": str(exc),
                "file_count": written,
                "out_dir": str(out_dir),
            }

    if written == 0 and zip_files:
        import io
        import zipfile
        for fobj in zip_files:
            if written >= max_files:
                break
            link = (fobj.get("links") or {}).get("self")
            if not link:
                continue
            try:
                with _open(link, timeout=timeout_s) as dl_resp:
                    zbytes = dl_resp.read()
                with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                    for member in zf.namelist():
                        if written >= max_files:
                            break
                        if not member.lower().endswith(".wav") or "__MACOSX" in member:
                            continue
                        dst = out_dir / f"{spec.name}_{written:05d}.wav"
                        if dst.exists():
                            written += 1
                            continue
                        tmp = dst.with_suffix(".wav.tmp")
                        tmp.write_bytes(zf.read(member))
                        os.replace(tmp, dst)
                        written += 1
            except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
                return {
                    "status": "skipped_timeout" if written == 0 else "partial_timeout",
                    "rc": ZENODO_TIMEOUT_RC,
                    "error": str(exc),
                    "file_count": written,
                    "out_dir": str(out_dir),
                }
            except Exception as exc:
                if written == 0:
                    return {
                        "status": "skipped_error",
                        "rc": 1,
                        "error": str(exc),
                        "file_count": 0,
                        "out_dir": str(out_dir),
                    }
                break

    return {
        "status": "downloaded" if written > 0 else "metadata_only",
        "rc": 0,
        "file_count": written,
        "available_files": len(files),
        "out_dir": str(out_dir),
    }


# =============================================================================
# Manifest Builder & CLI
# =============================================================================
def resolve_sources(
    sources_csv: str,
    include_zenodo: bool,
    license_tier: str,
) -> List[DatasetSpec]:
    names = [s.strip().lower() for s in sources_csv.split(",") if s.strip()]
    if include_zenodo and "eg_ipt" not in names:
        names.append("eg_ipt")

    selected: List[DatasetSpec] = []
    seen = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        if name not in DATASET_REGISTRY:
            raise ValueError(f"Unknown dataset source {name!r}; known: {', '.join(sorted(DATASET_REGISTRY))}")
        spec = DATASET_REGISTRY[name]
        if license_tier == "commercial" and not spec.commercial_safe:
            continue
        selected.append(spec)
    return selected


def build_manifest(
    specs: List[DatasetSpec],
    out_root: Path,
    max_per_source: int,
    min_sr: int,
    floor_p10_db_max: float,
    clip_threshold: float,
    dry_run: bool,
    include_zenodo: bool,
    zenodo_timeout_s: int,
    license_tier: str,
) -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    total_files_est = 0
    total_duration_est_s = 0.0
    commercial_names: List[str] = []
    research_names: List[str] = []

    for spec in specs:
        cap = max_per_source if max_per_source > 0 else spec.default_max_files
        out_dir = out_root / spec.name
        sr_ok = spec.native_sr >= min_sr

        if dry_run:
            action = {
                "status": "planned" if sr_ok else "skipped_low_sr",
                "file_count": cap if sr_ok else 0,
                "out_dir": str(out_dir),
            }
        elif not sr_ok:
            action = {
                "status": "skipped_low_sr",
                "file_count": 0,
                "out_dir": str(out_dir),
            }
        elif spec.backend == "hf_parquet":
            action = _download_hf_parquet(spec, out_dir, cap)
        elif spec.backend == "hf_direct_wav":
            action = _download_hf_direct_wavs(spec, out_dir, cap)
        elif spec.backend == "zenodo_record":
            if include_zenodo:
                action = fetch_zenodo_record(spec, out_dir, cap, timeout_s=zenodo_timeout_s)
            else:
                action = {"status": "skipped_disabled", "file_count": 0, "out_dir": str(out_dir)}
        else:
            raise ValueError(f"Unsupported backend: {spec.backend}")

        fc = int(action.get("file_count", 0))
        dur_est = round(fc * spec.est_avg_duration_s, 1)
        total_files_est += fc
        total_duration_est_s += dur_est
        if spec.commercial_safe:
            commercial_names.append(spec.name)
        else:
            research_names.append(spec.name)

        entries.append(
            {
                "name": spec.name,
                "backend": spec.backend,
                "source": spec.repo_or_url,
                "license": spec.license,
                "license_tier": spec.license_tier,
                "commercial_safe": spec.commercial_safe,
                "license_note": spec.license_note,
                "native_sr": spec.native_sr,
                "bit_depth": spec.bit_depth,
                "modality": spec.modality,
                "max_files": cap,
                "file_count": fc,
                "estimated_duration_s": dur_est,
                "estimated_duration_min": round(dur_est / 60.0, 2),
                "status": action.get("status", "unknown"),
                "out_dir": action.get("out_dir", str(out_dir)),
                **({k: v for k, v in action.items() if k in ("rc", "error", "available_files")}),
            }
        )

    return {
        "schema": MANIFEST_SCHEMA,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_run": bool(dry_run),
        "out_root": str(out_root),
        "license_tier_filter": license_tier,
        "include_zenodo": bool(include_zenodo),
        "dryness_gate": {
            "min_sr": int(min_sr),
            "floor_p10_db_max": float(floor_p10_db_max),
            "clip_count_max": 0,
            "clip_threshold": float(clip_threshold),
            "silence_rms_db_min": float(DEFAULT_SILENCE_RMS_DB_MIN),
        },
        "summary": {
            "total_sources": len(entries),
            "commercial_sources": commercial_names,
            "research_sources": research_names,
            "all_commercial_safe": len(research_names) == 0,
            "total_file_count": total_files_est,
            "total_estimated_duration_s": round(total_duration_est_s, 1),
            "total_estimated_hours": round(total_duration_est_s / 3600.0, 3),
        },
        "sources": entries,
    }


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ursula Wave 2 commercial-safe dataset factory & standalone WAV dryness checker."
    )
    p.add_argument("--out-root", type=str, default="/content/wave2_datasets", help="Output directory for fetched corpora")
    p.add_argument(
        "--sources",
        type=str,
        default=",".join(DEFAULT_SOURCES),
        help="Comma-separated sources (default: gtsinger,vctk,ptdb_tug,tinysol,guitarset)",
    )
    p.add_argument(
        "--license-tier",
        choices=("all", "commercial"),
        default="all",
        help="Use 'commercial' to strictly exclude NC/research-only sources (e.g. GTSinger)",
    )
    p.add_argument("--max-per-source", type=int, default=0, help="Override per-source file cap (0 = source default)")
    p.add_argument("--include-zenodo", action="store_true", help="Include optional Zenodo EG-IPT (96 kHz, CC BY 4.0) with strict timeout")
    p.add_argument("--zenodo-timeout", type=int, default=45, help="Strict timeout in seconds for Zenodo API/downloads")
    p.add_argument("--min-sr", type=int, default=DEFAULT_MIN_SR, help="Minimum accepted sample rate (default: 44100)")
    p.add_argument("--floor-p10-db-max", type=float, default=DEFAULT_FLOOR_P10_DB_MAX, help="Max 10th-percentile frame RMS dBFS")
    p.add_argument("--clip-threshold", type=float, default=DEFAULT_CLIP_THRESHOLD, help="Abs sample threshold counted as clipping")
    p.add_argument("--dry-run", action="store_true", help="Emit manifest without downloading any audio")
    p.add_argument("--inspect", type=str, default="", help="Standalone dryness audit on a folder of WAVs")
    p.add_argument("--manifest-out", type=str, default="", help="Path to write JSON manifest / dryness report")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.inspect:
        report = inspect_folder(
            Path(args.inspect),
            min_sr=args.min_sr,
            floor_p10_db_max=args.floor_p10_db_max,
            clip_threshold=args.clip_threshold,
            max_files=args.max_per_source,
        )
        if args.manifest_out:
            _atomic_write_json(Path(args.manifest_out), report)
        else:
            print(json.dumps(report, indent=2))
        return 0

    specs = resolve_sources(args.sources, include_zenodo=args.include_zenodo, license_tier=args.license_tier)
    manifest = build_manifest(
        specs=specs,
        out_root=Path(args.out_root),
        max_per_source=args.max_per_source,
        min_sr=args.min_sr,
        floor_p10_db_max=args.floor_p10_db_max,
        clip_threshold=args.clip_threshold,
        dry_run=args.dry_run,
        include_zenodo=args.include_zenodo,
        zenodo_timeout_s=args.zenodo_timeout,
        license_tier=args.license_tier,
    )

    if args.manifest_out:
        _atomic_write_json(Path(args.manifest_out), manifest)
    else:
        print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
