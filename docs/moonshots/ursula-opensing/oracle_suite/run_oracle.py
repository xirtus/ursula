#!/usr/bin/env python3
"""Black-box oracle test harness for the `ursula-opensing` Bunraku Moonshot.

100% Python standard library — zero pip dependencies.
Tests ANY compliant CLI binary in `opensing`, `ursula`, or `auto` mode against:
  1. `.osing` archive pack / validate / tamper / path-traversal / unpack round-trip
  2. `.oscore` YAML & JSON render, time-signature bar/beat math, 1.0 s preroll,
     `derive_from` stereo doubles, and deterministic `--seed`
  3. `verify --json` detection of in-range pass, below/above range, silence,
     detuned pitch error, and clipping risk (with real synthesized WAV fixtures)
  4. Ursula Phase 0 quality metrics (48 kHz PCM, peak/RMS, ZCR Hz/ratio, HNR by
     band, spectral tilt, 7-band relative energy, 22 vs 29 routing, refine_steps)

Usage:
  python3 oracle_suite/run_oracle.py --mode auto --bin /path/to/binary
  python3 oracle_suite/run_oracle.py --mode opensing --bin opensing --strict
  python3 oracle_suite/run_oracle.py --mode ursula --bin .../target/release/ursula
"""

from __future__ import annotations

import argparse
import cmath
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
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SUITE_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = SUITE_DIR / "fixtures"
DEFAULT_URSULA_ROOT = SUITE_DIR.parents[3]
DEFAULT_URSULA_BIN = DEFAULT_URSULA_ROOT / "crates" / "ursula-engine" / "target" / "release" / "ursula"
DEFAULT_URSULA_MODELS = DEFAULT_URSULA_ROOT / "models"

BINARY_EXTS = {".onnx", ".png", ".jpg", ".jpeg", ".webp", ".wav", ".flac", ".bin", ".safetensors"}
BANDS_HZ = [
    ("<200", 0.0, 200.0),
    ("200-1k", 200.0, 1000.0),
    ("1-3k", 1000.0, 3000.0),
    ("3-6k", 3000.0, 6000.0),
    ("6-10k", 6000.0, 10000.0),
    ("10-16k", 10000.0, 16000.0),
    (">16k", 16000.0, 24000.0),
]
HNR_BANDS_HZ = [
    ("200-1k", 200.0, 1000.0),
    ("1-3k", 1000.0, 3000.0),
    ("3-6k", 3000.0, 6000.0),
    ("6-10k", 6000.0, 10000.0),
]


# =============================================================================
# Pure-stdlib WAV I/O & Signal Analysis
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# NIST CAVP SHA-256 vectors + exact 55/56/63/64/65-byte block-boundary cases.
NIST_SHA256_VECTORS: List[Tuple[str, bytes, Optional[str]]] = [
    ("empty", b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("abc", b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    ("len55", b"a" * 55, None),
    (
        "nist_448bit_len56",
        b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    ),
    ("len63", b"b" * 63, None),
    ("len64", b"c" * 64, None),
    ("len65", b"d" * 65, None),
    (
        "nist_896bit_len112",
        b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
    ),
]


def deflate_raw(data: bytes, level: int = 6) -> bytes:
    comp = zlib.compressobj(level=level, method=zlib.DEFLATED, wbits=-15)
    return comp.compress(data) + comp.flush()


def build_zip_raw(entries: List[Tuple[str, int, int, int, bytes]]) -> bytes:
    """Build a valid ZIP byte buffer from raw entry tuples.

    Each tuple is (name, method, uncomp_size, crc32_val, comp_data), enabling exact
    tests for BTYPE=2 dynamic Huffman, zip-bomb declared/lied sizes, and corrupt CRC.
    """
    local_parts: List[bytes] = []
    cd_parts: List[bytes] = []
    offset = 0
    for name, method, uncomp_size, crc_val, comp_data in entries:
        nb = name.encode("utf-8")
        lfh = struct.pack(
            "<4sHHHHHIIIHH",
            b"PK\x03\x04",
            20,
            0,
            method,
            0,
            0,
            crc_val & 0xFFFFFFFF,
            len(comp_data),
            uncomp_size & 0xFFFFFFFF,
            len(nb),
            0,
        )
        local_parts.append(lfh + nb + comp_data)
        cdh = struct.pack(
            "<4sHHHHHHIIIHHHHHII",
            b"PK\x01\x02",
            20,
            20,
            0,
            method,
            0,
            0,
            crc_val & 0xFFFFFFFF,
            len(comp_data),
            uncomp_size & 0xFFFFFFFF,
            len(nb),
            0,
            0,
            0,
            0,
            0,
            offset,
        )
        cd_parts.append(cdh + nb)
        offset += len(lfh) + len(nb) + len(comp_data)
    cd_blob = b"".join(cd_parts)
    eocd = struct.pack(
        "<4sHHHHIIH",
        b"PK\x05\x06",
        0,
        0,
        len(entries),
        len(entries),
        len(cd_blob),
        offset,
        0,
    )
    return b"".join(local_parts) + cd_blob + eocd


def make_osing_zip_entries(
    members: Dict[str, bytes],
    *,
    force_deflate_level: int = 6,
    uppercase_sums_keys: Optional[set] = None,
    raw_sums_override: Optional[bytes] = None,
    manifest_extra: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Tuple[str, int, int, int, bytes]], Dict[str, str]]:
    """Build deterministic .osing ZIP raw entries with recomputed opensing.json stats."""
    all_members = dict(members)
    if "opensing.json" in all_members:
        try:
            manifest = json.loads(all_members["opensing.json"].decode("utf-8"))
            if manifest_extra:
                manifest.update(manifest_extra)
            names_no_sums = [k for k in all_members if k != "SHA256SUMS.json"]
            manifest["format"] = "opensing/v1"
            manifest["stats"] = {
                "files": len(names_no_sums),
                "models": sum(1 for k in names_no_sums if k.startswith("model/")),
                "artAssets": sum(1 for k in names_no_sums if k.startswith("art/")),
                "languages": len(manifest.get("languages") or []),
                "modes": len(manifest.get("modes") or []),
            }
            all_members["opensing.json"] = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass

    sums: Dict[str, str] = {}
    for k in sorted(all_members):
        if k == "SHA256SUMS.json":
            continue
        dig = sha256_bytes(all_members[k])
        if uppercase_sums_keys and k in uppercase_sums_keys:
            dig = dig.upper()
        sums[k] = dig

    sums_bytes = (
        raw_sums_override
        if raw_sums_override is not None
        else (json.dumps(sums, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )

    entries: List[Tuple[str, int, int, int, bytes]] = []
    for name in sorted(k for k in all_members if k != "SHA256SUMS.json"):
        data = all_members[name]
        ext = Path(name).suffix.lower()
        if ext in BINARY_EXTS:
            entries.append((name, zipfile.ZIP_STORED, len(data), zlib.crc32(data) & 0xFFFFFFFF, data))
        else:
            comp = deflate_raw(data, level=force_deflate_level)
            entries.append((name, zipfile.ZIP_DEFLATED, len(data), zlib.crc32(data) & 0xFFFFFFFF, comp))
    sums_comp = deflate_raw(sums_bytes, level=force_deflate_level)
    entries.append(("SHA256SUMS.json", zipfile.ZIP_DEFLATED, len(sums_bytes), zlib.crc32(sums_bytes) & 0xFFFFFFFF, sums_comp))
    return entries, sums


def encode_npy_v1(dtype_descr: str, raw_data: bytes, shape: Tuple[int, ...]) -> bytes:
    """Minimal pure-stdlib NumPy .npy v1.0 encoder."""
    shape_str = f"({shape[0]},)" if len(shape) == 1 else str(shape)
    header = f"{{'descr': '{dtype_descr}', 'fortran_order': False, 'shape': {shape_str}, }}".encode("latin1")
    preamble_len = 10 + len(header) + 1  # magic(6)+ver(2)+hlen(2)+header+'\n'
    pad = (64 - (preamble_len % 64)) % 64
    header_padded = header + (b" " * pad) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_padded)) + header_padded + raw_data


def write_npz_stored(path: Path, arrays: Dict[str, bytes]) -> None:
    """Write an uncompressed (ZIP_STORED) .npz archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for key, npy_bytes in arrays.items():
            zf.writestr(f"{key}.npy", npy_bytes)


def write_wav_pcm16(path: Path, samples: List[float], sr: int = 48000, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = bytearray(len(samples) * 2)
    for i, s in enumerate(samples):
        v = max(-1.0, min(1.0, s))
        ival = int(round(v * 32767.0))
        ival = max(-32768, min(32767, ival))
        struct.pack_into("<h", pcm, i * 2, ival)
    block_align = channels * 2
    byte_rate = sr * block_align
    data_bytes = len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_bytes,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sr,
        byte_rate,
        block_align,
        16,
        b"data",
        data_bytes,
    )
    path.write_bytes(header + pcm)


def read_wav_info(path: Path) -> Tuple[int, int, int, int, List[float]]:
    """Return (sample_rate, channels, bits_per_sample, audio_format, mono_samples)."""
    raw = path.read_bytes()
    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF/WAVE file: {path}")
    pos = 12
    audio_fmt = 0
    channels = 0
    sr = 0
    bps = 0
    data_bytes = b""
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = struct.unpack_from("<I", raw, pos + 4)[0]
        pos += 8
        chunk = raw[pos : pos + csize]
        pos += csize + (csize & 1)
        if cid == b"fmt ":
            audio_fmt, channels, sr, _br, _ba, bps = struct.unpack_from("<HHIIHH", chunk, 0)
        elif cid == b"data":
            data_bytes = chunk
    if channels == 0 or sr == 0 or bps == 0:
        raise ValueError(f"Incomplete WAV fmt chunk: {path}")
    bytes_per_samp = bps // 8
    frame_bytes = channels * bytes_per_samp
    n_frames = len(data_bytes) // frame_bytes
    mono: List[float] = []
    if audio_fmt == 1 and bps == 16:
        vals = struct.unpack_from(f"<{n_frames * channels}h", data_bytes, 0)
        inv = 1.0 / 32768.0
        for i in range(0, len(vals), channels):
            mono.append(sum(vals[i : i + channels]) * inv / channels)
    elif audio_fmt == 1 and bps == 24:
        for f_idx in range(n_frames):
            acc = 0.0
            base = f_idx * frame_bytes
            for c in range(channels):
                off = base + c * 3
                b0, b1, b2 = data_bytes[off], data_bytes[off + 1], data_bytes[off + 2]
                v = b0 | (b1 << 8) | (b2 << 16)
                if v & 0x800000:
                    v -= 0x1000000
                acc += v / 8388608.0
            mono.append(acc / channels)
    elif audio_fmt == 3 and bps == 32:
        vals = struct.unpack_from(f"<{n_frames * channels}f", data_bytes, 0)
        for i in range(0, len(vals), channels):
            mono.append(sum(vals[i : i + channels]) / channels)
    elif audio_fmt == 1 and bps == 32:
        vals = struct.unpack_from(f"<{n_frames * channels}i", data_bytes, 0)
        inv = 1.0 / 2147483648.0
        for i in range(0, len(vals), channels):
            mono.append(sum(vals[i : i + channels]) * inv / channels)
    else:
        raise ValueError(f"Unsupported WAV format={audio_fmt} bps={bps}")
    return sr, channels, bps, audio_fmt, mono


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def synth_tone_segment(n_samples: int, sr: int, freq_hz: float, amp: float = 0.5) -> List[float]:
    if n_samples <= 0 or amp <= 0.0:
        return [0.0] * max(0, n_samples)
    out = []
    fade = min(int(0.015 * sr), n_samples // 4)
    w1 = 2.0 * math.pi * freq_hz / sr
    for i in range(n_samples):
        env = 1.0
        if fade > 0:
            if i < fade:
                env = i / fade
            elif i >= n_samples - fade:
                env = (n_samples - 1 - i) / fade
        # Slight 2nd & 3rd harmonic for realistic vocal-like test signal
        sig = 0.78 * math.sin(w1 * i) + 0.16 * math.sin(2.0 * w1 * i) + 0.06 * math.sin(3.0 * w1 * i)
        out.append(amp * env * sig)
    return out


def synth_sine_segment(n_samples: int, sr: int, freq_hz: float, amp: float = 0.995) -> List[float]:
    """Pure sine whose peak actually reaches `amp` (used for real clipping checks)."""
    if n_samples <= 0 or amp <= 0.0:
        return [0.0] * max(0, n_samples)
    out = []
    fade = min(int(0.015 * sr), n_samples // 4)
    w1 = 2.0 * math.pi * freq_hz / sr
    for i in range(n_samples):
        env = 1.0
        if fade > 0:
            if i < fade:
                env = i / fade
            elif i >= n_samples - fade:
                env = (n_samples - 1 - i) / fade
        out.append(amp * env * math.sin(w1 * i))
    return out


def rms_dbfs(seg: List[float]) -> float:
    if not seg:
        return -240.0
    ms = sum(x * x for x in seg) / len(seg)
    return 20.0 * math.log10(max(math.sqrt(ms), 1e-12))


def peak_dbfs(seg: List[float]) -> float:
    if not seg:
        return -240.0
    pk = max(abs(x) for x in seg)
    return 20.0 * math.log10(max(pk, 1e-12))


def zcr_hz(seg: List[float], sr: int) -> float:
    if len(seg) < 2:
        return 0.0
    crossings = 0
    prev = seg[0]
    for x in seg[1:]:
        if (prev >= 0.0 and x < 0.0) or (prev < 0.0 and x >= 0.0):
            crossings += 1
        prev = x
    return 0.5 * sr * crossings / (len(seg) - 1)


def fft_radix2(buf: List[complex], inverse: bool = False) -> List[complex]:
    n = len(buf)
    a = list(buf)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    sign = 1.0 if inverse else -1.0
    length = 2
    while length <= n:
        half = length >> 1
        step = sign * 2.0 * math.pi / length
        wlen = cmath.rect(1.0, step)
        for start in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * w
                a[start + k] = u + v
                a[start + k + half] = u - v
                w *= wlen
        length <<= 1
    if inverse:
        inv_n = 1.0 / n
        a = [x * inv_n for x in a]
    return a


def estimate_hnr_db(seg: List[float], sr: int, fmin: float = 65.0, fmax: float = 1100.0) -> Optional[float]:
    if len(seg) < 512:
        return None
    n = len(seg)
    mean = sum(seg) / n
    centered = [x - mean for x in seg]
    fft_n = 1 << (2 * n - 1).bit_length()
    spec = fft_radix2([complex(x, 0.0) for x in centered] + [0.0j] * (fft_n - n))
    pwr = [complex(z.real * z.real + z.imag * z.imag, 0.0) for z in spec]
    acf = fft_radix2(pwr, inverse=True)
    r0 = acf[0].real
    if r0 < 1e-10:
        return None
    min_lag = max(1, int(sr / fmax))
    max_lag = min(n - 1, int(sr / fmin))
    if max_lag <= min_lag:
        return None
    best = max(acf[min_lag:max_lag], key=lambda z: z.real).real / r0
    best = max(1e-6, min(0.9999, best))
    return round(10.0 * math.log10(best / (1.0 - best)), 2)


def compute_audio_quality(
    samples: List[float], sr: int, ref_samples: Optional[List[float]] = None
) -> Dict[str, Any]:
    dur = len(samples) / sr if sr > 0 else 0.0
    pk_db = peak_dbfs(samples)
    rm_db = rms_dbfs(samples)
    zcr = zcr_hz(samples, sr)
    zcr_ratio = None
    if ref_samples:
        ref_z = zcr_hz(ref_samples, sr)
        if ref_z > 0:
            zcr_ratio = round(zcr / ref_z, 3)

    # Frame-averaged power spectrum (pure-Python radix-2 FFT)
    win_n = 1024 if len(samples) < 4096 else 2048
    hann = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (win_n - 1)) for i in range(win_n)]
    n_bins = win_n // 2 + 1
    avg_pwr = [0.0] * n_bins
    # Choose up to 16 active frames evenly across signal
    max_start = max(0, len(samples) - win_n)
    starts: List[int] = []
    if max_start == 0:
        starts = [0]
    else:
        step = max(win_n // 2, max_start // 24)
        for s in range(0, max_start + 1, step):
            seg = samples[s : s + win_n]
            if rms_dbfs(seg) > -48.0:
                starts.append(s)
        if len(starts) > 16:
            stride = len(starts) / 16.0
            starts = [starts[int(i * stride)] for i in range(16)]
        if not starts:
            starts = [max_start // 2]

    for s in starts:
        seg = samples[s : s + win_n]
        if len(seg) < win_n:
            seg = seg + [0.0] * (win_n - len(seg))
        frame = [complex(seg[i] * hann[i], 0.0) for i in range(win_n)]
        spec = fft_radix2(frame)
        for k in range(n_bins):
            z = spec[k]
            avg_pwr[k] += z.real * z.real + z.imag * z.imag
    inv_f = 1.0 / max(1, len(starts))
    avg_pwr = [p * inv_f for p in avg_pwr]
    total_pwr = max(sum(avg_pwr), 1e-18)

    band_energy_db: Dict[str, float] = {}
    tilt_xs: List[float] = []
    tilt_ys: List[float] = []
    for name, lo, hi in BANDS_HZ:
        hi_eff = min(hi, sr * 0.5)
        if lo >= hi_eff:
            continue
        k_lo = int(math.floor(lo * win_n / sr))
        k_hi = min(n_bins, int(math.ceil(hi_eff * win_n / sr)))
        bp = sum(avg_pwr[k_lo:k_hi])
        rel_db = 10.0 * math.log10(max(bp / total_pwr, 1e-12))
        band_energy_db[name] = round(rel_db, 2)
        if lo >= 200.0 and hi_eff <= 16000.0 and bp > 0:
            center = math.sqrt(lo * hi_eff)
            tilt_xs.append(math.log2(center))
            tilt_ys.append(rel_db)

    tilt = None
    if len(tilt_xs) >= 2:
        mx = sum(tilt_xs) / len(tilt_xs)
        my = sum(tilt_ys) / len(tilt_ys)
        denom = sum((x - mx) ** 2 for x in tilt_xs)
        if denom > 1e-12:
            tilt = round(sum((x - mx) * (y - my) for x, y in zip(tilt_xs, tilt_ys)) / denom, 2)

    # Broadband + per-band HNR using FFT bandpass on center active frame
    mid_s = starts[len(starts) // 2]
    mid_seg = samples[mid_s : mid_s + win_n]
    if len(mid_seg) < win_n:
        mid_seg = mid_seg + [0.0] * (win_n - len(mid_seg))
    hnr_broad = estimate_hnr_db(mid_seg, sr)
    hnr_by_band: Dict[str, Optional[float]] = {}
    mid_spec = fft_radix2([complex(mid_seg[i] * hann[i], 0.0) for i in range(win_n)])
    for name, lo, hi in HNR_BANDS_HZ:
        masked = [0.0j] * win_n
        k_lo = max(1, int(math.floor(lo * win_n / sr)))
        k_hi = min(win_n // 2, int(math.ceil(hi * win_n / sr)))
        for k in range(k_lo, k_hi + 1):
            masked[k] = mid_spec[k]
            if k < win_n // 2:
                masked[win_n - k] = mid_spec[win_n - k]
        band_sig = [z.real for z in fft_radix2(masked, inverse=True)]
        hnr_by_band[name] = estimate_hnr_db(band_sig, sr)

    return {
        "sample_rate": sr,
        "num_samples": len(samples),
        "duration_sec": round(dur, 4),
        "peak_dbfs": round(pk_db, 2),
        "rms_dbfs": round(rm_db, 2),
        "zcr_hz": round(zcr, 1),
        "zcr_ratio_vs_ref": zcr_ratio,
        "spectral_tilt_db_per_oct": tilt,
        "hnr_db_broadband": hnr_broad,
        "hnr_db_by_band": hnr_by_band,
        "band_energy_db": band_energy_db,
    }


# =============================================================================
# Test Runner Infrastructure
# =============================================================================

class OracleRunner:
    def __init__(self, binary: Optional[Path], mode: str, models_dir: Path, ref_wav: Optional[Path]):
        self.binary = binary
        self.mode = mode
        self.models_dir = models_dir
        self.ref_wav = ref_wav
        self.results: List[Dict[str, Any]] = []
        self.caps: Dict[str, bool] = self._probe_capabilities()

    def _run_cmd(self, args: List[str], timeout: float = 60.0) -> Tuple[int, str, str, float]:
        assert self.binary is not None
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(self.binary), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return proc.returncode, proc.stdout, proc.stderr, round(dt_ms, 2)

    def _probe_capabilities(self) -> Dict[str, bool]:
        caps = {
            "has_pack": False,
            "has_validate": False,
            "has_unpack": False,
            "has_render": False,
            "has_verify": False,
            "has_play_note": False,
            "has_ursula_sing": False,
            "has_sing_take": False,
        }
        if not self.binary or not self.binary.exists():
            return caps
        try:
            _rc, out, err, _dt = self._run_cmd(["--help"], timeout=10.0)
            help_text = (out + "\n" + err).lower()
            if self.mode == "opensing":
                for k in ("pack", "validate", "unpack", "render", "verify"):
                    caps[f"has_{k}"] = True
            elif self.mode == "ursula":
                caps["has_play_note"] = bool(re.search(r"^\s*(?:vox-neural|ursula)\s+play-note(?:\s|$)", help_text, re.M))
                caps["has_ursula_sing"] = bool(re.search(r"^\s*(?:vox-neural|ursula)\s+sing(?:\s|$)", help_text, re.M))
                caps["has_sing_take"] = bool(re.search(r"^\s*(?:vox-neural|ursula)\s+sing-take(?:\s|$)", help_text, re.M))
                for k in ("pack", "validate", "unpack", "render", "verify"):
                    caps[f"has_{k}"] = bool(re.search(rf"^\s*(?:vox-neural|ursula|opensing)\s+{k}(?:\s|$)", help_text, re.M))
            else:  # auto
                for k in ("pack", "validate", "unpack", "render", "verify"):
                    caps[f"has_{k}"] = bool(
                        re.search(rf"^\s*(?:vox-neural|ursula|opensing)\s+{k}(?:\s|$)", help_text, re.M)
                        or re.search(rf"\{{{k},|,{k}[,}}]", help_text)
                    )
                caps["has_play_note"] = bool(re.search(r"^\s*(?:vox-neural|ursula)\s+play-note(?:\s|$)", help_text, re.M))
                caps["has_ursula_sing"] = bool(re.search(r"^\s*(?:vox-neural|ursula)\s+sing(?:\s|$)", help_text, re.M))
                caps["has_sing_take"] = bool(re.search(r"^\s*(?:vox-neural|ursula)\s+sing-take(?:\s|$)", help_text, re.M))
        except (OSError, subprocess.SubprocessError):
            pass
        return caps

    def record(self, name: str, status: str, detail: str = "", metrics: Optional[Dict[str, Any]] = None) -> None:
        self.results.append(
            {
                "test": name,
                "status": status,  # PASS | FAIL | SKIP_UNSUPPORTED
                "detail": detail,
                "metrics": metrics or {},
            }
        )

    def parse_json(self, text: str) -> Dict[str, Any]:
        return json.loads(text.strip())

    # -------------------------------------------------------------------------
    # Suite 1: .osing Archive Format
    # -------------------------------------------------------------------------
    def run_archive_suite(self, tmp: Path) -> None:
        if not (self.caps["has_pack"] and self.caps["has_validate"] and self.caps["has_unpack"]):
            for name in (
                "archive_pack_validate_roundtrip",
                "archive_binary_stored_rule",
                "archive_tamper_byte_flip",
                "archive_tamper_stats_mismatch",
                "archive_missing_required",
                "archive_path_traversal_rejection",
                "archive_sha256_cavp_and_diff",
                "archive_deflate_dynamic_huffman",
                "archive_zip_bomb_rejection",
                "archive_corrupt_crc_and_truncated",
                "archive_uppercase_sha256_rejection",
                "archive_non_utf8_json_rejection",
            ):
                self.record(name, "SKIP_UNSUPPORTED", f"Binary does not expose pack/validate/unpack (caps={self.caps})")
            return

        src_voice = FIXTURES_DIR / "demo-voice"
        packed = tmp / "oracle-demo.osing"

        # 1a. Pack + validate + unpack round-trip
        rc, out, err, dt = self._run_cmd(["pack", str(src_voice), str(packed), "--json"])
        if rc != 0:
            self.record("archive_pack_validate_roundtrip", "FAIL", f"pack exited {rc}: {out} {err}")
            return
        pjson = self.parse_json(out)
        assert_ok = (
            pjson.get("ok") is True
            and packed.is_file()
            and pjson.get("stats", {}).get("files") == 3
            and pjson.get("stats", {}).get("models") == 1
        )
        if not assert_ok:
            self.record("archive_pack_validate_roundtrip", "FAIL", f"Unexpected pack JSON: {pjson}")
            return

        rc_v, out_v, err_v, dt_v = self._run_cmd(["validate", str(packed), "--json"])
        vjson = self.parse_json(out_v) if out_v.strip() else {}
        if rc_v != 0 or not vjson.get("ok"):
            self.record("archive_pack_validate_roundtrip", "FAIL", f"validate failed rc={rc_v}: {out_v} {err_v}")
            return

        # Verify SHA256SUMS exactness & JSON compression
        with zipfile.ZipFile(packed, "r") as zf:
            names = set(zf.namelist())
            non_sums = sorted(n for n in names if n != "SHA256SUMS.json")
            sums = json.loads(zf.read("SHA256SUMS.json").decode("utf-8"))
            if sorted(sums.keys()) != non_sums:
                self.record("archive_pack_validate_roundtrip", "FAIL", "SHA256SUMS keys mismatch")
                return
            for m in non_sums:
                actual = sha256_bytes(zf.read(m))
                if actual != sums[m]:
                    self.record("archive_pack_validate_roundtrip", "FAIL", f"SHA-256 mismatch on {m}")
                    return
                info = zf.getinfo(m)
                if m.endswith(".json") and info.compress_type != zipfile.ZIP_DEFLATED:
                    self.record("archive_pack_validate_roundtrip", "FAIL", f"{m} should be ZIP_DEFLATED")
                    return

        unpacked = tmp / "unpacked"
        rc_u, out_u, err_u, _ = self._run_cmd(["unpack", str(packed), str(unpacked), "--json"])
        if rc_u != 0 or not (unpacked / "opensing.json").is_file() or not (unpacked / "model" / "profile.json").is_file():
            self.record("archive_pack_validate_roundtrip", "FAIL", f"unpack failed rc={rc_u}: {out_u} {err_u}")
            return
        self.record(
            "archive_pack_validate_roundtrip",
            "PASS",
            "pack/validate/SHA256SUMS/unpack round-trip exact",
            {"pack_ms": dt, "validate_ms": dt_v},
        )

        # 1b. Binary ZIP_STORED rule
        bin_src = tmp / "bin-voice"
        shutil.copytree(src_voice, bin_src)
        (bin_src / "art").mkdir(exist_ok=True)
        (bin_src / "art" / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
        bin_arc = tmp / "bin-voice.osing"
        rc_b, out_b, err_b, _ = self._run_cmd(["pack", str(bin_src), str(bin_arc), "--json"])
        if rc_b != 0:
            self.record("archive_binary_stored_rule", "FAIL", f"pack failed: {out_b} {err_b}")
        else:
            with zipfile.ZipFile(bin_arc, "r") as zf:
                info = zf.getinfo("art/icon.png")
                if info.compress_type == zipfile.ZIP_STORED:
                    self.record("archive_binary_stored_rule", "PASS", "art/icon.png stored with ZIP_STORED (0)")
                else:
                    self.record(
                        "archive_binary_stored_rule",
                        "FAIL",
                        f"art/icon.png used compress_type={info.compress_type}, expected 0",
                    )

        # 1c. Tamper detection: 1-byte flip in voice.json
        tampered = tmp / "tampered.osing"
        with zipfile.ZipFile(packed, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "voice.json":
                    data = data.replace(b"48000", b"44100")
                zout.writestr(item, data)
        rc_t, out_t, _err_t, _ = self._run_cmd(["validate", str(tampered), "--json"])
        if rc_t == 1 and not json.loads(out_t).get("ok", True):
            self.record("archive_tamper_byte_flip", "PASS", "Rejected tampered voice.json (rc=1)")
        else:
            self.record("archive_tamper_byte_flip", "FAIL", f"Expected rc=1 ok=false, got rc={rc_t}: {out_t}")

        # 1d. Stats mismatch with valid checksums
        bad_stats = tmp / "bad_stats.osing"
        with zipfile.ZipFile(packed, "r") as zin:
            entries = {n: zin.read(n) for n in zin.namelist() if n != "SHA256SUMS.json"}
        manifest = json.loads(entries["opensing.json"].decode("utf-8"))
        manifest["stats"]["files"] += 99
        entries["opensing.json"] = json.dumps(manifest, indent=2).encode("utf-8")
        sums = {k: sha256_bytes(v) for k, v in sorted(entries.items())}
        with zipfile.ZipFile(bad_stats, "w") as zout:
            for k, v in sorted(entries.items()):
                zout.writestr(k, v, compress_type=zipfile.ZIP_DEFLATED)
            zout.writestr("SHA256SUMS.json", json.dumps(sums, indent=2).encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        rc_s, out_s, _err_s, _ = self._run_cmd(["validate", str(bad_stats), "--json"])
        if rc_s == 1 and not json.loads(out_s).get("ok", True):
            self.record("archive_tamper_stats_mismatch", "PASS", "Rejected manifest stats mismatch (rc=1)")
        else:
            self.record("archive_tamper_stats_mismatch", "FAIL", f"Expected rc=1 ok=false, got rc={rc_s}: {out_s}")

        # 1e. Missing required file (voice.json)
        missing = tmp / "missing.osing"
        with zipfile.ZipFile(packed, "r") as zin, zipfile.ZipFile(missing, "w") as zout:
            for item in zin.infolist():
                if item.filename != "voice.json":
                    zout.writestr(item, zin.read(item.filename))
        rc_m, out_m, _err_m, _ = self._run_cmd(["validate", str(missing), "--json"])
        if rc_m == 1 and not json.loads(out_m).get("ok", True):
            self.record("archive_missing_required", "PASS", "Rejected archive missing voice.json (rc=1)")
        else:
            self.record("archive_missing_required", "FAIL", f"Expected rc=1 ok=false, got rc={rc_m}: {out_m}")

        # 1f. Path traversal + duplicate rejection
        bad_paths = [
            ("dotdot", "../evil.txt"),
            ("abs", "/etc/evil.txt"),
            ("backslash", "sub\\evil.txt"),
        ]
        failed_cases = []
        for label, bad_name in bad_paths:
            mal = tmp / f"mal_{label}.osing"
            with zipfile.ZipFile(packed, "r") as zin, zipfile.ZipFile(mal, "w") as zout:
                for item in zin.infolist():
                    zout.writestr(item, zin.read(item.filename))
                zout.writestr(bad_name, b"boom")
            rc_x, out_x, _err_x, _ = self._run_cmd(["validate", str(mal), "--json"])
            if rc_x == 0:
                failed_cases.append(f"validate accepted {bad_name}")
            out_dir = tmp / f"mal_out_{label}"
            rc_xu, _out_xu, _err_xu, _ = self._run_cmd(["unpack", str(mal), str(out_dir), "--json"])
            if rc_xu == 0:
                failed_cases.append(f"unpack accepted {bad_name}")
            if (tmp / "evil.txt").exists():
                failed_cases.append(f"zip-slip wrote outside out_dir for {bad_name}")
        # Duplicate member
        dup = tmp / "mal_dup.osing"
        with zipfile.ZipFile(packed, "r") as zin, zipfile.ZipFile(dup, "w") as zout:
            for item in zin.infolist():
                zout.writestr(item, zin.read(item.filename))
            zout.writestr("voice.json", b"{}")
        rc_d, _out_d, _err_d, _ = self._run_cmd(["validate", str(dup), "--json"])
        if rc_d == 0:
            failed_cases.append("validate accepted duplicate voice.json")

        if not failed_cases:
            self.record("archive_path_traversal_rejection", "PASS", "Rejected ../, /, \\, and duplicate entries")
        else:
            self.record("archive_path_traversal_rejection", "FAIL", "; ".join(failed_cases))

        # Helper base members from demo-voice
        base_members: Dict[str, bytes] = {
            "opensing.json": (src_voice / "opensing.json").read_bytes(),
            "voice.json": (src_voice / "voice.json").read_bytes(),
            "model/profile.json": (src_voice / "model" / "profile.json").read_bytes(),
        }

        # 1g. NIST CAVP SHA-256 vectors + 55/56/63/64/65-byte boundaries + differential pack/validate/tamper
        cavp_errs: List[str] = []
        cavp_src = tmp / "cavp-voice"
        shutil.copytree(src_voice, cavp_src)
        (cavp_src / "g2p").mkdir(exist_ok=True)
        cavp_members = dict(base_members)
        for label, payload, nist_hex in NIST_SHA256_VECTORS:
            py_hex = sha256_bytes(payload)
            if nist_hex is not None and py_hex != nist_hex:
                cavp_errs.append(f"python hashlib mismatch on {label}")
            rel = f"g2p/{label}.txt"
            (cavp_src / rel).write_bytes(payload)
            cavp_members[rel] = payload

        # Differential check via `ursula pack`
        cavp_packed = tmp / "cavp_packed.osing"
        rc_cp, out_cp, err_cp, _ = self._run_cmd(["pack", str(cavp_src), str(cavp_packed), "--json"])
        if rc_cp != 0:
            cavp_errs.append(f"pack failed rc={rc_cp}: {out_cp} {err_cp}")
        else:
            with zipfile.ZipFile(cavp_packed, "r") as zf:
                sums_rust = json.loads(zf.read("SHA256SUMS.json").decode("utf-8"))
            for label, payload, nist_hex in NIST_SHA256_VECTORS:
                rel = f"g2p/{label}.txt"
                exp = nist_hex or sha256_bytes(payload)
                got = sums_rust.get(rel)
                if got != exp:
                    cavp_errs.append(f"pack SHA256 mismatch {label}: got={got} exp={exp}")

        # Differential check via `ursula validate` on crafted archive
        cavp_entries, _cavp_sums = make_osing_zip_entries(cavp_members)
        cavp_arc = tmp / "cavp_craft.osing"
        cavp_arc.write_bytes(build_zip_raw(cavp_entries))
        rc_cv, out_cv, err_cv, _ = self._run_cmd(["validate", str(cavp_arc), "--json"])
        cvj = self.parse_json(out_cv) if out_cv.strip() else {}
        if rc_cv != 0 or not cvj.get("ok"):
            cavp_errs.append(f"validate valid CAVP failed rc={rc_cv}: {out_cv} {err_cv}")

        # Single-byte tamper on every vector (55/56/63/64/65-byte boundaries + empty->1B + abc + 112B)
        for label, payload, _nist_hex in NIST_SHA256_VECTORS:
            rel = f"g2p/{label}.txt"
            tampered_payload = b"\x01" if len(payload) == 0 else (bytes([payload[0] ^ 0x01]) + payload[1:])
            t_members = dict(cavp_members)
            t_members[rel] = tampered_payload
            t_entries = []
            for name, method, usz, crcv, cdata in cavp_entries:
                if name == rel:
                    t_comp = deflate_raw(tampered_payload, level=6)
                    t_entries.append((name, zipfile.ZIP_DEFLATED, len(tampered_payload), zlib.crc32(tampered_payload) & 0xFFFFFFFF, t_comp))
                else:
                    t_entries.append((name, method, usz, crcv, cdata))
            t_arc = tmp / f"cavp_tamper_{label}.osing"
            t_arc.write_bytes(build_zip_raw(t_entries))
            rc_ct, out_ct, _err_ct, _ = self._run_cmd(["validate", str(t_arc), "--json"])
            ctj = self.parse_json(out_ct) if out_ct.strip() else {}
            if rc_ct != 1 or ctj.get("ok", True):
                cavp_errs.append(f"tamper {label} not rejected: rc={rc_ct} out={out_ct}")

        if not cavp_errs:
            self.record(
                "archive_sha256_cavp_and_diff",
                "PASS",
                f"All {len(NIST_SHA256_VECTORS)} NIST CAVP + boundary vectors matched pack/validate and rejected 1-byte tampers",
                {"vectors": len(NIST_SHA256_VECTORS)},
            )
        else:
            self.record("archive_sha256_cavp_and_diff", "FAIL", "; ".join(cavp_errs))

        # 1h. Dynamic-Huffman ZIP_DEFLATED (BTYPE=2) JSON member validated & unpacked
        rich_dict = {f"word_{i:03d}_{chr(97 + (i % 26))}{chr(122 - (i * 7 % 26))}": [["AA", "IH", "UW", "EH", "OW"][i % 5], ["K", "T", "S", "M", "L", "R"][i % 6]] for i in range(260)}
        rich_bytes = (json.dumps(rich_dict, indent=2) + "\n").encode("utf-8")
        rich_comp = deflate_raw(rich_bytes, level=6)
        btype = (rich_comp[0] >> 1) & 0x3
        if btype != 2:
            self.record("archive_deflate_dynamic_huffman", "FAIL", f"Test generator did not emit BTYPE=2 (got btype={btype})")
        else:
            dyn_members = dict(base_members)
            dyn_members["g2p/en.json"] = rich_bytes
            dyn_entries, _ = make_osing_zip_entries(dyn_members, force_deflate_level=6)
            dyn_arc = tmp / "dyn_huffman.osing"
            dyn_arc.write_bytes(build_zip_raw(dyn_entries))
            rc_dv, out_dv, err_dv, _ = self._run_cmd(["validate", str(dyn_arc), "--json"])
            dvj = self.parse_json(out_dv) if out_dv.strip() else {}
            dyn_out = tmp / "dyn_unpacked"
            rc_du, out_du, err_du, _ = self._run_cmd(["unpack", str(dyn_arc), str(dyn_out), "--json"])
            extracted = dyn_out / "g2p" / "en.json"
            if rc_dv == 0 and dvj.get("ok") is True and rc_du == 0 and extracted.is_file() and extracted.read_bytes() == rich_bytes:
                self.record(
                    "archive_deflate_dynamic_huffman",
                    "PASS",
                    f"BTYPE=2 dynamic-Huffman g2p/en.json ({len(rich_bytes)}B -> {len(rich_comp)}B) validated and unpacked bit-identically",
                    {"btype": btype, "raw_bytes": len(rich_bytes), "deflated_bytes": len(rich_comp)},
                )
            else:
                self.record(
                    "archive_deflate_dynamic_huffman",
                    "FAIL",
                    f"val_rc={rc_dv} val_out={out_dv} {err_dv}; unp_rc={rc_du} unp_out={out_du} {err_du}",
                )

        # 1i. Zip-bomb size cap rejection (declared oversized header + lied header streaming inflate > 256 MiB)
        bomb_size = 257 * 1024 * 1024
        bcomp = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-15)
        zero_mb = b"\x00" * (1024 * 1024)
        bomb_chunks: List[bytes] = []
        bomb_crc = 0
        for _ in range(257):
            bomb_chunks.append(bcomp.compress(zero_mb))
            bomb_crc = zlib.crc32(zero_mb, bomb_crc) & 0xFFFFFFFF
        bomb_chunks.append(bcomp.flush())
        bomb_deflated = b"".join(bomb_chunks)

        bomb_errs: List[str] = []
        base_entries, _ = make_osing_zip_entries(base_members)
        for label, header_uncomp in (("declared_257mb", bomb_size), ("lied_header_64b", 64)):
            b_entries = list(base_entries[:-1])  # before SHA256SUMS.json
            b_entries.append(("g2p/bomb.json", zipfile.ZIP_DEFLATED, header_uncomp, bomb_crc, bomb_deflated))
            b_entries.append(base_entries[-1])
            bomb_arc = tmp / f"bomb_{label}.osing"
            bomb_arc.write_bytes(build_zip_raw(b_entries))
            rc_bv, out_bv, _err_bv, _ = self._run_cmd(["validate", str(bomb_arc), "--json"], timeout=30.0)
            bvj = self.parse_json(out_bv) if out_bv.strip() else {}
            if rc_bv != 1 or bvj.get("ok", True):
                bomb_errs.append(f"validate {label}: expected rc=1 ok=false, got rc={rc_bv} out={out_bv}")
            rc_bu, out_bu, _err_bu, _ = self._run_cmd(["unpack", str(bomb_arc), str(tmp / f"bomb_out_{label}"), "--json"], timeout=30.0)
            if rc_bu != 1:
                bomb_errs.append(f"unpack {label}: expected rc=1, got rc={rc_bu} out={out_bu}")

        if not bomb_errs:
            self.record(
                "archive_zip_bomb_rejection",
                "PASS",
                f"Rejected declared-257MiB and lied-header-64B bombs (compressed={len(bomb_deflated)}B)",
                {"bomb_compressed_bytes": len(bomb_deflated), "bomb_expanded_bytes": bomb_size},
            )
        else:
            self.record("archive_zip_bomb_rejection", "FAIL", "; ".join(bomb_errs))

        # 1j. Corrupt CRC-32 + truncated ZIP rejection
        crc_trunc_errs: List[str] = []
        valid_bytes = build_zip_raw(base_entries)
        bad_crc_entries = [
            (n, m, usz, (crcv ^ 0xA5A5A5A5) & 0xFFFFFFFF if n == "voice.json" else crcv, cd)
            for (n, m, usz, crcv, cd) in base_entries
        ]
        bad_crc_arc = tmp / "corrupt_crc.osing"
        bad_crc_arc.write_bytes(build_zip_raw(bad_crc_entries))
        rc_crv, out_crv, _err_crv, _ = self._run_cmd(["validate", str(bad_crc_arc), "--json"])
        crvj = self.parse_json(out_crv) if out_crv.strip() else {}
        if rc_crv != 1 or crvj.get("ok", True):
            crc_trunc_errs.append(f"corrupt_crc validate rc={rc_crv} out={out_crv}")
        rc_cru, _out_cru, _err_cru, _ = self._run_cmd(["unpack", str(bad_crc_arc), str(tmp / "crc_out"), "--json"])
        if rc_cru != 1:
            crc_trunc_errs.append(f"corrupt_crc unpack rc={rc_cru}")

        for cut in (10, len(valid_bytes) // 3, max(1, len(valid_bytes) - 30), max(1, len(valid_bytes) - 4)):
            tr_arc = tmp / f"trunc_{cut}.osing"
            tr_arc.write_bytes(valid_bytes[:cut])
            rc_tv, out_tv, _err_tv, _ = self._run_cmd(["validate", str(tr_arc), "--json"])
            tvj = self.parse_json(out_tv) if out_tv.strip() else {}
            if rc_tv != 1 or tvj.get("ok", True):
                crc_trunc_errs.append(f"trunc({cut}) validate rc={rc_tv} out={out_tv}")
            rc_tu, _out_tu, _err_tu, _ = self._run_cmd(["unpack", str(tr_arc), str(tmp / f"trunc_out_{cut}"), "--json"])
            if rc_tu != 1:
                crc_trunc_errs.append(f"trunc({cut}) unpack rc={rc_tu}")

        if not crc_trunc_errs:
            self.record("archive_corrupt_crc_and_truncated", "PASS", "Rejected corrupt CRC-32 and 4 truncated ZIP cut points in validate+unpack")
        else:
            self.record("archive_corrupt_crc_and_truncated", "FAIL", "; ".join(crc_trunc_errs))

        # 1k. Uppercase SHA-256 hex in SHA256SUMS.json rejection
        up_entries, _ = make_osing_zip_entries(base_members, uppercase_sums_keys={"voice.json"})
        up_arc = tmp / "upper_sha.osing"
        up_arc.write_bytes(build_zip_raw(up_entries))
        rc_up, out_up, _err_up, _ = self._run_cmd(["validate", str(up_arc), "--json"])
        upj = self.parse_json(out_up) if out_up.strip() else {}
        if rc_up == 1 and upj.get("ok") is False:
            self.record("archive_uppercase_sha256_rejection", "PASS", f"Rejected uppercase SHA-256 hex (rc=1): {upj.get('errors', [])[:1]}")
        else:
            self.record("archive_uppercase_sha256_rejection", "FAIL", f"Expected rc=1 ok=false, got rc={rc_up} out={out_up}")

        # 1l. Non-UTF-8 JSON members inside .osing (voice.json and SHA256SUMS.json)
        nutf8_errs: List[str] = []
        bad_voice_members = dict(base_members)
        bad_voice_members["voice.json"] = b'{"backend": "\xff\xfe"}'
        nv_entries, _ = make_osing_zip_entries(bad_voice_members)
        nv_arc = tmp / "nonutf8_voice.osing"
        nv_arc.write_bytes(build_zip_raw(nv_entries))
        rc_nv, out_nv, _err_nv, _ = self._run_cmd(["validate", str(nv_arc), "--json"])
        try:
            nvj = self.parse_json(out_nv)
            if rc_nv != 1 or nvj.get("ok") is not False:
                nutf8_errs.append(f"non-UTF8 voice.json rc={rc_nv} out={out_nv}")
        except json.JSONDecodeError:
            nutf8_errs.append(f"non-UTF8 voice.json invalid JSON stdout: rc={rc_nv} out={out_nv!r}")

        ns_entries, _ = make_osing_zip_entries(base_members, raw_sums_override=b'{\xff\xfe}')
        ns_arc = tmp / "nonutf8_sums.osing"
        ns_arc.write_bytes(build_zip_raw(ns_entries))
        rc_ns, out_ns, _err_ns, _ = self._run_cmd(["validate", str(ns_arc), "--json"])
        try:
            nsj = self.parse_json(out_ns)
            if rc_ns != 1 or nsj.get("ok") is not False:
                nutf8_errs.append(f"non-UTF8 SHA256SUMS.json rc={rc_ns} out={out_ns}")
        except json.JSONDecodeError:
            nutf8_errs.append(f"non-UTF8 SHA256SUMS.json invalid JSON stdout: rc={rc_ns} out={out_ns!r}")

        if not nutf8_errs:
            self.record("archive_non_utf8_json_rejection", "PASS", "Rejected non-UTF-8 voice.json and SHA256SUMS.json with structured JSON error")
        else:
            self.record("archive_non_utf8_json_rejection", "FAIL", "; ".join(nutf8_errs))

    # -------------------------------------------------------------------------
    # Suite 2: .oscore Rendering & Timing
    # -------------------------------------------------------------------------
    def run_score_suite(self, tmp: Path) -> None:
        if not (self.caps["has_pack"] and self.caps["has_render"]):
            for name in (
                "score_render_yaml_bilingual",
                "score_render_json_and_double",
                "score_time_signature_bar_math",
                "score_deterministic_seed",
                "score_malformed_yaml_and_non_utf8_json",
                "score_empty_notes_rejection",
                "score_derive_from_cycle_rejection",
                "backend_neural_onnx_clean_error",
            ):
                self.record(name, "SKIP_UNSUPPORTED", f"Binary does not expose pack/render (caps={self.caps})")
            return

        voice = tmp / "score-voice.osing"
        rc_p, out_p, err_p, _ = self._run_cmd(["pack", str(FIXTURES_DIR / "demo-voice"), str(voice), "--json"])
        if rc_p != 0:
            self.record("score_render_yaml_bilingual", "FAIL", f"pack failed: {out_p} {err_p}")
            return

        # 2a. YAML bilingual + derived doubles + 1.0 s preroll
        out_dir = tmp / "ren_yaml"
        rc, out, err, dt = self._run_cmd(
            ["render", str(FIXTURES_DIR / "demo_score.oscore"), "--voice", str(voice), "--out", str(out_dir), "--seed", "42", "--json"]
        )
        if rc != 0:
            self.record("score_render_yaml_bilingual", "FAIL", f"render failed rc={rc}: {out} {err}")
        else:
            rj = self.parse_json(out)
            lead_wav = out_dir / "lead.wav"
            mix_wav = out_dir / "mix.wav"
            problems = []
            if not rj.get("ok"):
                problems.append("ok != true")
            if rj.get("preroll_sec") != 1.0:
                problems.append(f"preroll_sec={rj.get('preroll_sec')} != 1.0")
            if len(rj.get("stems", [])) != 3:
                problems.append(f"expected 3 stems, got {len(rj.get('stems', []))}")
            if not mix_wav.is_file():
                problems.append("missing mix.wav")
            else:
                sr_m, ch_m, _b, _f, _mono = read_wav_info(mix_wav)
                if ch_m != 2:
                    problems.append(f"mix.wav channels={ch_m}, expected 2")
                if sr_m != 48000:
                    problems.append(f"mix.wav sr={sr_m}, expected 48000")
            if lead_wav.is_file():
                sr_l, _ch, _b, _f, mono = read_wav_info(lead_wav)
                pre_db = rms_dbfs(mono[: int(0.85 * sr_l)])
                act_db = rms_dbfs(mono[int(1.05 * sr_l) : int(1.45 * sr_l)])
                if pre_db > -60.0:
                    problems.append(f"preroll not silent: {pre_db:.1f} dBFS")
                if act_db < -40.0:
                    problems.append(f"first note silent after 1.0s preroll: {act_db:.1f} dBFS")
            else:
                problems.append("missing lead.wav")
            if problems:
                self.record("score_render_yaml_bilingual", "FAIL", "; ".join(problems))
            else:
                self.record("score_render_yaml_bilingual", "PASS", "3 stems + stereo mix + 1.0s preroll verified", {"render_ms": dt})

        # 2b. JSON score + derived double delay_ms check
        out_j = tmp / "ren_json"
        rc_j, out_js, err_js, _ = self._run_cmd(
            ["render", str(FIXTURES_DIR / "demo_score.json"), "--voice", str(voice), "--out", str(out_j), "--seed", "42", "--json"]
        )
        if rc_j != 0:
            self.record("score_render_json_and_double", "FAIL", f"JSON render failed: {out_js} {err_js}")
        else:
            sr_l, _, _, _, lead_m = read_wav_info(out_j / "lead.wav")
            sr_d, _, _, _, dbl_m = read_wav_info(out_j / "double_l.wav")
            expected_extra = round(0.010 * sr_l)
            actual_extra = len(dbl_m) - len(lead_m)
            if sr_l == sr_d and abs(actual_extra - expected_extra) <= 2:
                self.record("score_render_json_and_double", "PASS", f"JSON rendered; double_l delayed by {actual_extra} samples (~10ms)")
            else:
                self.record("score_render_json_and_double", "FAIL", f"Expected +{expected_extra} samples delay, got +{actual_extra}")

        # 2c. Time signatures 3/4 and 6/8 bar 2 beat 1 -> beat 4.0 -> 3.0 s (incl 1.0 s preroll)
        ts_errs = []
        for ts_name in ("time_sig_3_4.oscore", "time_sig_6_8.oscore"):
            td = tmp / f"ren_{ts_name}"
            rc_ts, out_ts, err_ts, _ = self._run_cmd(
                ["render", str(FIXTURES_DIR / ts_name), "--voice", str(voice), "--out", str(td), "--json"]
            )
            if rc_ts != 0:
                ts_errs.append(f"{ts_name}: render rc={rc_ts}: {out_ts} {err_ts}")
                continue
            sr_t, _, _, _, mono_t = read_wav_info(td / "lead.wav")
            before_db = rms_dbfs(mono_t[: int(2.7 * sr_t)])
            at_note_db = rms_dbfs(mono_t[int(3.05 * sr_t) : int(3.40 * sr_t)])
            if before_db > -55.0:
                ts_errs.append(f"{ts_name}: unexpected energy before 2.7s ({before_db:.1f} dBFS)")
            if at_note_db < -40.0:
                ts_errs.append(f"{ts_name}: note missing at 3.0s ({at_note_db:.1f} dBFS)")
        if ts_errs:
            self.record("score_time_signature_bar_math", "FAIL", "; ".join(ts_errs))
        else:
            self.record("score_time_signature_bar_math", "PASS", "3/4 and 6/8 bar 2 beat 1 both align at 3.0s (1.0s preroll + 2.0s)")

        # 2d. Deterministic --seed
        s1 = tmp / "seed_42_a"
        s2 = tmp / "seed_42_b"
        s3 = tmp / "seed_99"
        self._run_cmd(["render", str(FIXTURES_DIR / "demo_score.oscore"), "--voice", str(voice), "--out", str(s1), "--seed", "42"])
        self._run_cmd(["render", str(FIXTURES_DIR / "demo_score.oscore"), "--voice", str(voice), "--out", str(s2), "--seed", "42"])
        self._run_cmd(["render", str(FIXTURES_DIR / "demo_score.oscore"), "--voice", str(voice), "--out", str(s3), "--seed", "99"])
        if not ((s1 / "lead.wav").is_file() and (s2 / "lead.wav").is_file() and (s3 / "lead.wav").is_file()):
            self.record("score_deterministic_seed", "FAIL", "Missing seed render outputs")
        else:
            h1, h2, h3 = sha256_file(s1 / "lead.wav"), sha256_file(s2 / "lead.wav"), sha256_file(s3 / "lead.wav")
            if h1 == h2 and h1 != h3:
                self.record("score_deterministic_seed", "PASS", "Same seed bit-identical; different seed produces distinct take")
            elif h1 != h2:
                self.record("score_deterministic_seed", "FAIL", f"Non-deterministic render for seed=42: {h1[:12]} != {h2[:12]}")
            else:
                self.record("score_deterministic_seed", "FAIL", "Different seeds produced identical bytes")

        # 2e. Malformed YAML and non-UTF-8 .oscore JSON clean error (exit 1 + valid JSON)
        mal_errs: List[str] = []
        bad_yaml = tmp / "bad_syntax.oscore"
        bad_yaml.write_text("format: opensing/score/v1\ntracks:\n  - name: [unclosed\n", encoding="utf-8")
        rc_by, out_by, err_by, _ = self._run_cmd(
            ["render", str(bad_yaml), "--voice", str(voice), "--out", str(tmp / "out_by"), "--json"]
        )
        try:
            byj = self.parse_json(out_by)
            if rc_by != 1 or byj.get("ok") is not False or not byj.get("error"):
                mal_errs.append(f"malformed YAML rc={rc_by} out={out_by} err={err_by}")
        except json.JSONDecodeError:
            mal_errs.append(f"malformed YAML non-JSON stdout rc={rc_by} out={out_by!r} err={err_by!r}")

        bad_utf8_json = tmp / "bad_utf8.json"
        bad_utf8_json.write_bytes(b'{"format": "opensing/score/v1", "title": "\xff\xfe", "tracks": []}')
        rc_bu, out_bu, err_bu, _ = self._run_cmd(
            ["render", str(bad_utf8_json), "--voice", str(voice), "--out", str(tmp / "out_bu"), "--json"]
        )
        try:
            buj = self.parse_json(out_bu)
            if rc_bu != 1 or buj.get("ok") is not False or not buj.get("error"):
                mal_errs.append(f"non-UTF8 JSON rc={rc_bu} out={out_bu} err={err_bu}")
        except json.JSONDecodeError:
            mal_errs.append(f"non-UTF8 JSON non-JSON stdout rc={rc_bu} out={out_bu!r} err={err_bu!r}")

        if not mal_errs:
            self.record("score_malformed_yaml_and_non_utf8_json", "PASS", "Malformed YAML and non-UTF-8 .oscore JSON returned rc=1 with structured JSON error")
        else:
            self.record("score_malformed_yaml_and_non_utf8_json", "FAIL", "; ".join(mal_errs))

        # 2f. Empty track.notes rejection (exit 1)
        empty_errs: List[str] = []
        empty_cases = [
            ("empty_notes_arr", {"format": "opensing/score/v1", "tracks": [{"name": "lead", "phrases": [{"bar": 1, "notes": []}]}]}),
            ("empty_phrases_arr", {"format": "opensing/score/v1", "tracks": [{"name": "lead", "phrases": []}]}),
        ]
        for label, payload in empty_cases:
            ep = tmp / f"{label}.json"
            ep.write_text(json.dumps(payload), encoding="utf-8")
            rc_em, out_em, err_em, _ = self._run_cmd(
                ["render", str(ep), "--voice", str(voice), "--out", str(tmp / f"out_{label}"), "--json"]
            )
            try:
                emj = self.parse_json(out_em)
                if rc_em != 1 or emj.get("ok") is not False:
                    empty_errs.append(f"{label}: expected rc=1 ok=false, got rc={rc_em} ok={emj.get('ok')} out={out_em[:200]}")
            except json.JSONDecodeError:
                empty_errs.append(f"{label}: non-JSON stdout rc={rc_em} out={out_em!r} err={err_em!r}")

        if not empty_errs:
            self.record("score_empty_notes_rejection", "PASS", "Rejected empty track.notes / empty phrases with rc=1 and JSON error")
        else:
            self.record("score_empty_notes_rejection", "FAIL", "; ".join(empty_errs))

        # 2g. derive_from cycle rejection (self-cycle and 2-node cycle)
        cyc_errs: List[str] = []
        cycle_cases = [
            (
                "self_cycle",
                {
                    "format": "opensing/score/v1",
                    "tracks": [{"name": "a", "derive_from": "a"}],
                },
            ),
            (
                "two_node_cycle",
                {
                    "format": "opensing/score/v1",
                    "tracks": [
                        {"name": "a", "derive_from": "b"},
                        {"name": "b", "derive_from": "a"},
                    ],
                },
            ),
        ]
        for label, payload in cycle_cases:
            cp = tmp / f"{label}.json"
            cp.write_text(json.dumps(payload), encoding="utf-8")
            rc_cy, out_cy, err_cy, _ = self._run_cmd(
                ["render", str(cp), "--voice", str(voice), "--out", str(tmp / f"out_{label}"), "--json"]
            )
            try:
                cyj = self.parse_json(out_cy)
                if rc_cy != 1 or cyj.get("ok") is not False or not cyj.get("error"):
                    cyc_errs.append(f"{label}: expected rc=1 ok=false, got rc={rc_cy} out={out_cy}")
            except json.JSONDecodeError:
                cyc_errs.append(f"{label}: non-JSON stdout rc={rc_cy} out={out_cy!r} err={err_cy!r}")

        if not cyc_errs:
            self.record("score_derive_from_cycle_rejection", "PASS", "Rejected self-cycle and 2-node derive_from cycle with rc=1 JSON error")
        else:
            self.record("score_derive_from_cycle_rejection", "FAIL", "; ".join(cyc_errs))

        # 2h. neural-onnx backend clean structured JSON error (exit 1)
        onnx_members: Dict[str, bytes] = {
            "opensing.json": json.dumps(
                {
                    "format": "opensing/v1",
                    "id": "onnx-dummy",
                    "name": "ONNX Dummy",
                    "languages": ["en"],
                    "range": ["G3", "A5"],
                    "modes": ["bright"],
                    "license": "MIT",
                    "backend": "neural-onnx",
                }
            ).encode("utf-8"),
            "voice.json": json.dumps(
                {
                    "backend": "neural-onnx",
                    "sampleRate": 44100,
                    "hopSize": 512,
                    "numMels": 128,
                }
            ).encode("utf-8"),
            "model/variance.onnx": b"ONNXDUMMY0",
            "model/acoustic.onnx": b"ONNXDUMMY1",
            "model/vocoder.onnx": b"ONNXDUMMY2",
        }
        onnx_entries, _ = make_osing_zip_entries(onnx_members)
        onnx_arc = tmp / "dummy_onnx.osing"
        onnx_arc.write_bytes(build_zip_raw(onnx_entries))

        onnx_errs: List[str] = []
        rc_or, out_or, err_or, _ = self._run_cmd(
            ["render", str(FIXTURES_DIR / "demo_score.json"), "--voice", str(onnx_arc), "--out", str(tmp / "out_onnx"), "--json"]
        )
        try:
            orj = self.parse_json(out_or)
            if rc_or != 1 or orj.get("ok") is not False or "neural-onnx" not in str(orj.get("error", "")).lower():
                onnx_errs.append(f"render neural-onnx: rc={rc_or} out={out_or} err={err_or}")
        except json.JSONDecodeError:
            onnx_errs.append(f"render neural-onnx non-JSON stdout: rc={rc_or} out={out_or!r} err={err_or!r}")

        if self.caps["has_sing_take"]:
            dummy_npz = tmp / "dummy_take.npz"
            write_npz_stored(
                dummy_npz,
                {
                    "ph_ids": encode_npy_v1("<i8", struct.pack("<4q", 2, 2, 2, 2), (4,)),
                    "semis": encode_npy_v1("<f4", struct.pack("<4f", 64.0, 64.0, 64.0, 64.0), (4,)),
                },
            )
            rc_ot, out_ot, err_ot, _ = self._run_cmd(
                ["sing-take", str(dummy_npz), "--voice", str(onnx_arc), "--out", str(tmp / "onnx_take.wav"), "--json"]
            )
            try:
                otj = self.parse_json(out_ot)
                if rc_ot != 1 or otj.get("ok") is not False or "neural-onnx" not in str(otj.get("error", "")).lower():
                    onnx_errs.append(f"sing-take neural-onnx: rc={rc_ot} out={out_ot} err={err_ot}")
            except json.JSONDecodeError:
                onnx_errs.append(f"sing-take neural-onnx non-JSON stdout: rc={rc_ot} out={out_ot!r} err={err_ot!r}")

        if not onnx_errs:
            self.record("backend_neural_onnx_clean_error", "PASS", "neural-onnx rejected cleanly with rc=1 structured JSON error (render + sing-take)")
        else:
            self.record("backend_neural_onnx_clean_error", "FAIL", "; ".join(onnx_errs))

    # -------------------------------------------------------------------------
    # Suite 3: verify --json QA Checks (real synthesized WAV fixtures)
    # -------------------------------------------------------------------------
    def run_verify_suite(self, tmp: Path) -> None:
        if not (self.caps["has_verify"] and self.caps["has_pack"]):
            for name in (
                "verify_clean_pass",
                "verify_edge_cases_detection",
                "verify_clipping_detection",
                "verify_bass_below_110hz",
            ):
                self.record(name, "SKIP_UNSUPPORTED", f"Binary does not expose pack/verify (caps={self.caps})")
            return

        voice = tmp / "verify-voice.osing"
        rc_p, out_p, err_p, _ = self._run_cmd(["pack", str(FIXTURES_DIR / "demo-voice"), str(voice), "--json"])
        if rc_p != 0:
            self.record("verify_clean_pass", "FAIL", f"pack failed: {out_p} {err_p}")
            return

        sr = 48000
        beat_n = int(0.5 * sr)  # 120 BPM = 0.5 s / beat
        preroll = [0.0] * sr

        # 3a. Clean in-range 4-note fixture for demo_score.json
        clean_samples = (
            preroll
            + synth_tone_segment(beat_n, sr, midi_to_hz(69), 0.45)  # A4
            + synth_tone_segment(beat_n, sr, midi_to_hz(72), 0.45)  # C5
            + synth_tone_segment(beat_n, sr, midi_to_hz(76), 0.45)  # E5
            + synth_tone_segment(beat_n, sr, midi_to_hz(67), 0.45)  # G4
            + [0.0] * int(0.2 * sr)
        )
        clean_wav = tmp / "clean_lead.wav"
        write_wav_pcm16(clean_wav, clean_samples, sr)
        rc, out, err, dt = self._run_cmd(
            ["verify", str(FIXTURES_DIR / "demo_score.json"), str(clean_wav), "--track", "lead", "--voice", str(voice), "--json"]
        )
        vj = self.parse_json(out) if out.strip() else {}
        mean_err = vj.get("mean_abs_pitch_error_cents")
        if rc == 0 and vj.get("ok") is True and vj.get("issue_count") == 0 and mean_err is not None and mean_err < 10.0:
            self.record(
                "verify_clean_pass",
                "PASS",
                f"mean_abs_pitch_error_cents={mean_err}",
                {"verify_ms": dt, "mean_abs_cents": mean_err},
            )
        else:
            self.record("verify_clean_pass", "FAIL", f"rc={rc} out={out} err={err}")

        # 3b. Edge-case detection: below range, above range, silent, detuned +120 cents
        detuned_hz = midi_to_hz(67) * (2.0 ** (120.0 / 1200.0))  # G4 + 120c
        edge_samples = (
            preroll
            + synth_tone_segment(beat_n, sr, midi_to_hz(69), 0.45)  # A4 in range
            + synth_tone_segment(beat_n, sr, midi_to_hz(48), 0.45)  # C3 below G3
            + synth_tone_segment(beat_n, sr, midi_to_hz(84), 0.45)  # C6 above A5
            + [0.0] * beat_n                                        # E4 silent
            + synth_tone_segment(beat_n, sr, detuned_hz, 0.45)      # G4 +120c
            + [0.0] * int(0.2 * sr)
        )
        edge_wav = tmp / "edge_lead.wav"
        write_wav_pcm16(edge_wav, edge_samples, sr)
        rc_e, out_e, err_e, _ = self._run_cmd(
            ["verify", str(FIXTURES_DIR / "verify_edge_cases.json"), str(edge_wav), "--track", "lead", "--voice", str(voice), "--json"]
        )
        ve = self.parse_json(out_e) if out_e.strip() else {}
        codes = [iss.get("code", "") for iss in ve.get("issues", [])]
        missing = []
        if "below_voicebank_range" not in codes:
            missing.append("below_voicebank_range")
        if "above_voicebank_range" not in codes:
            missing.append("above_voicebank_range")
        if "silent_or_dropped" not in codes:
            missing.append("silent_or_dropped")
        if not any(c.startswith("pitch_error_") for c in codes):
            missing.append("pitch_error_*_cents")
        if rc_e == 1 and ve.get("ok") is False and not missing:
            self.record("verify_edge_cases_detection", "PASS", f"Detected all edge issues: {codes}")
        else:
            self.record("verify_edge_cases_detection", "FAIL", f"rc={rc_e} missing={missing} codes={codes} err={err_e}")

        # 3c. Clipping risk (real clipping peak >= -0.1 dBFS / linear 0.99+)
        clip_samples = (
            preroll
            + synth_sine_segment(beat_n, sr, midi_to_hz(69), 0.995)
            + synth_tone_segment(beat_n, sr, midi_to_hz(72), 0.45)
            + synth_tone_segment(beat_n, sr, midi_to_hz(76), 0.45)
            + synth_tone_segment(beat_n, sr, midi_to_hz(67), 0.45)
            + [0.0] * int(0.2 * sr)
        )
        gen_peak_db = peak_dbfs(clip_samples)
        clip_wav = tmp / "clip_lead.wav"
        write_wav_pcm16(clip_wav, clip_samples, sr)
        rc_c, out_c, _err_c, _ = self._run_cmd(
            ["verify", str(FIXTURES_DIR / "demo_score.json"), str(clip_wav), "--track", "lead", "--voice", str(voice), "--json"]
        )
        vc = self.parse_json(out_c) if out_c.strip() else {}
        clip_codes = [iss.get("code", "") for iss in vc.get("issues", [])]
        if gen_peak_db >= -0.1 and rc_c == 1 and "clipping_risk" in clip_codes:
            self.record(
                "verify_clipping_detection",
                "PASS",
                f"Detected clipping_risk at peak={vc.get('peak_dbfs')} dBFS (fixture={gen_peak_db:.2f} dBFS)",
                {"fixture_peak_dbfs": round(gen_peak_db, 2), "reported_peak_dbfs": vc.get("peak_dbfs")},
            )
        else:
            self.record(
                "verify_clipping_detection",
                "FAIL",
                f"rc={rc_c} fixture_peak={gen_peak_db:.2f} dBFS reported_peak={vc.get('peak_dbfs')} codes={clip_codes}",
            )

        # 3d. Bass <110 Hz pitch verification (C2=65.4 Hz, F2=87.3 Hz, G2=98.0 Hz)
        bass_voice_dir = tmp / "bass-voice"
        shutil.copytree(FIXTURES_DIR / "demo-voice", bass_voice_dir)
        bass_manifest = json.loads((bass_voice_dir / "opensing.json").read_text(encoding="utf-8"))
        bass_manifest["id"] = "oracle-bass"
        bass_manifest["range"] = ["C2", "C4"]
        bass_manifest["sweetSpot"] = ["E2", "G3"]
        (bass_voice_dir / "opensing.json").write_text(json.dumps(bass_manifest, indent=2) + "\n", encoding="utf-8")
        bass_voice = tmp / "bass-voice.osing"
        rc_bp, out_bp, err_bp, _ = self._run_cmd(["pack", str(bass_voice_dir), str(bass_voice), "--json"])
        if rc_bp != 0:
            self.record("verify_bass_below_110hz", "FAIL", f"bass pack failed: {out_bp} {err_bp}")
        else:
            bass_score = {
                "format": "opensing/score/v1",
                "title": "Bass Below 110 Hz",
                "bpm": 120,
                "time_signature": "4/4",
                "defaults": {"mode": "deadpan", "auto_pitch": False},
                "tracks": [
                    {
                        "name": "lead",
                        "phrases": [
                            {
                                "bar": 1,
                                "lang": "en",
                                "notes": [
                                    [0.0, 2.0, "C2", "low"],
                                    [2.0, 2.0, "F2", "mid"],
                                    [4.0, 2.0, "G2", "top"],
                                ],
                            }
                        ],
                    }
                ],
            }
            bass_score_path = tmp / "bass_score.json"
            bass_score_path.write_text(json.dumps(bass_score, indent=2), encoding="utf-8")
            note_n = int(1.0 * sr)  # 2 beats at 120 BPM = 1.0 s -> middle 50% = 0.5 s (>32 cycles at C2)
            bass_samples = (
                preroll
                + synth_tone_segment(note_n, sr, midi_to_hz(36), 0.5)  # C2 ~65.41 Hz
                + synth_tone_segment(note_n, sr, midi_to_hz(41), 0.5)  # F2 ~87.31 Hz
                + synth_tone_segment(note_n, sr, midi_to_hz(43), 0.5)  # G2 ~98.00 Hz
                + [0.0] * int(0.2 * sr)
            )
            bass_wav = tmp / "bass_lead.wav"
            write_wav_pcm16(bass_wav, bass_samples, sr)
            rc_bv, out_bv, err_bv, dt_bv = self._run_cmd(
                ["verify", str(bass_score_path), str(bass_wav), "--track", "lead", "--voice", str(bass_voice), "--json"]
            )
            vb = self.parse_json(out_bv) if out_bv.strip() else {}
            b_mean = vb.get("mean_abs_pitch_error_cents")
            b_notes = vb.get("notes", [])
            b_errs = []
            if rc_bv != 0 or vb.get("ok") is not True or vb.get("issue_count") != 0:
                b_errs.append(f"rc={rc_bv} ok={vb.get('ok')} issues={vb.get('issues')}")
            if b_mean is None or b_mean >= 15.0:
                b_errs.append(f"mean_abs_pitch_error_cents={b_mean}")
            if len(b_notes) != 3:
                b_errs.append(f"expected 3 notes checked, got {len(b_notes)}")
            else:
                for label, target_hz, nobj in zip(("C2", "F2", "G2"), (midi_to_hz(36), midi_to_hz(41), midi_to_hz(43)), b_notes):
                    mf0 = nobj.get("measured_f0_hz")
                    if mf0 is None:
                        b_errs.append(f"{label} measured_f0_hz=None")
                    else:
                        cents = abs(1200.0 * math.log2(mf0 / target_hz))
                        if cents > 15.0:
                            b_errs.append(f"{label} got {mf0:.2f}Hz ({cents:.1f}c from {target_hz:.2f}Hz)")
            if not b_errs:
                self.record(
                    "verify_bass_below_110hz",
                    "PASS",
                    f"C2/F2/G2 verified; mean_abs_cents={b_mean}",
                    {
                        "verify_ms": dt_bv,
                        "mean_abs_cents": b_mean,
                        "measured_hz": [n.get("measured_f0_hz") for n in b_notes],
                    },
                )
            else:
                self.record("verify_bass_below_110hz", "FAIL", "; ".join(b_errs) + (f" err={err_bv}" if err_bv else ""))

    # -------------------------------------------------------------------------
    # Suite 4: Ursula Phase 0 Quality Metrics & 22/29 Routing
    # -------------------------------------------------------------------------
    def run_ursula_quality_suite(self, tmp: Path) -> None:
        m22 = self.models_dir / "ursula_flow2_22.bin"
        m29 = self.models_dir / "ursula_flow2_29.bin"
        voc = self.models_dir / "ursula_vocos_48k.bin"
        voices_json = self.models_dir / "voices.json"

        # 4a. Model headers & voices.json routing metadata check
        if not (m22.is_file() and m29.is_file() and voc.is_file() and voices_json.is_file()):
            self.record("ursula_models_and_routing", "SKIP_UNSUPPORTED", f"Models not found in {self.models_dir}")
        else:
            h22 = struct.unpack("<8s14I", m22.read_bytes()[:64])
            h29 = struct.unpack("<8s14I", m29.read_bytes()[:64])
            hvoc = struct.unpack("<8s14I", voc.read_bytes()[:64])
            vj = json.loads(voices_json.read_text(encoding="utf-8"))
            issues = []
            if h22[0] != b"VOXFLOW2" or h22[1] != 22 or h22[13] != 48000 or h22[14] != 240:
                issues.append(f"bad flow2_22 header: {h22}")
            if h29[0] != b"VOXFLOW2" or h29[1] != 29 or h29[13] != 48000 or h29[14] != 240:
                issues.append(f"bad flow2_29 header: {h29}")
            if hvoc[0] != b"VOXVOC01" or hvoc[9] != 48000 or hvoc[8] != 240 or hvoc[1] != 80:
                issues.append(f"bad vocos header: {hvoc}")
            if len(vj.get("voices", [])) != 29:
                issues.append(f"voices.json count={len(vj.get('voices', []))} != 29")
            # Also check VOXFLOW1 / VOXNSF01 retro headers when present
            retro_dir = self.models_dir / "retro_vocalizer"
            retro_flow = retro_dir / "vox_flow_human.bin"
            retro_nsf = retro_dir / "vox_nsf_human.bin"
            retro_ok = False
            if retro_flow.is_file() and retro_nsf.is_file():
                hf1 = struct.unpack("<8s10I", retro_flow.read_bytes()[:48])
                hnsf = struct.unpack("<8s5I4I4I2I3I", retro_nsf.read_bytes()[:80])
                if hf1[0] != b"VOXFLOW1" or hf1[9] != 48000 or hf1[10] != 240:
                    issues.append(f"bad vox_flow_human header: {hf1}")
                elif hnsf[0] != b"VOXNSF01" or hnsf[4] != 48000 or hnsf[5] != 240:
                    issues.append(f"bad vox_nsf_human header: {hnsf}")
                else:
                    retro_ok = True

            # Flipped Gate 3 routing check: MUST route 0..=21 -> ursula_flow2_22.bin, 22..=28 -> ursula_flow2_29.bin
            server_py = self.models_dir.parent / "studio" / "ursula_server.py"
            routing_note = "server_missing"
            refine_default = None
            if not server_py.is_file():
                issues.append("studio/ursula_server.py missing")
            else:
                stxt = server_py.read_text(encoding="utf-8")
                if "active = m29 if m29 is not None else m22" in stxt:
                    issues.append("studio_defaults_to_29_for_all regression still present")
                m_ref = re.search(r"DEFAULT_REFINE_STEPS\s*=\s*(\d+)", stxt)
                if m_ref:
                    refine_default = int(m_ref.group(1))
                # Runtime check directly against studio/ursula_server.py build_voices_response()
                probe_code = (
                    f"import importlib.util, json; "
                    f"s = importlib.util.spec_from_file_location('us', {str(server_py)!r}); "
                    f"m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                    f"vr = m.build_voices_response(); "
                    f"bad = [v['id'] for v in vr['voices'] if (v['id'] <= 21 and v['flow_model'] != 'ursula_flow2_22.bin') or (v['id'] >= 22 and v['flow_model'] != 'ursula_flow2_29.bin')]; "
                    f"print(json.dumps({{'active': vr.get('active_flow_model'), 'count': len(vr['voices']), 'bad': bad}}))"
                )
                rproc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, timeout=15.0)
                if rproc.returncode != 0:
                    issues.append(f"studio routing probe failed: {rproc.stderr.strip()}")
                else:
                    rpj = json.loads(rproc.stdout.strip())
                    if rpj.get("active") != "ursula_flow2_22.bin" or rpj.get("count") != 29 or rpj.get("bad"):
                        issues.append(f"studio routing mismatch: {rpj}")
                    else:
                        routing_note = "verified_0_21_to_22_and_22_28_to_29"

            if issues:
                self.record("ursula_models_and_routing", "FAIL", "; ".join(issues))
            else:
                self.record(
                    "ursula_models_and_routing",
                    "PASS",
                    f"Headers valid (VOXFLOW2 22/29 + VOXVOC01{' + VOXFLOW1/VOXNSF01' if retro_ok else ''} 48kHz); routing={routing_note}",
                    {
                        "flow2_22_bytes": m22.stat().st_size,
                        "flow2_29_bytes": m29.stat().st_size,
                        "vocos_bytes": voc.stat().st_size,
                        "vocos_n_harmonics": hvoc[10],
                        "retro_headers_verified": retro_ok,
                        "studio_refine_steps_default": refine_default,
                        "studio_routing": routing_note,
                    },
                )

        # 4b. Live Ursula play-note render + Phase 0 metrics + determinism
        if not self.caps["has_play_note"] or not (m22.is_file() and voc.is_file()):
            self.record("ursula_play_note_48k_quality", "SKIP_UNSUPPORTED", "ursula play-note or models unavailable")
            self.record("ursula_custom_29_render_quality", "SKIP_UNSUPPORTED", "ursula play-note or models unavailable")
            self.record("ursula_legacy_sing_double_and_formats", "SKIP_UNSUPPORTED", "ursula play-note or models unavailable")
            self.record("ursula_sing_take_npz_and_flag_dispatch", "SKIP_UNSUPPORTED", "ursula models unavailable")
            return

        ref_samples = None
        if self.ref_wav and self.ref_wav.is_file():
            _rsr, _rch, _rb, _rf, ref_samples = read_wav_info(self.ref_wav)

        out_a = tmp / "ursula_nat_a.wav"
        out_b = tmp / "ursula_nat_b.wav"
        args_nat = [
            "play-note", str(m22), str(voc), "chiffon", "aa", "64", "1.5",
            str(out_a), "--refine-steps", "0", "--clean-studio", "1.0", "--seed", "42",
        ]
        rc_a, _oa, err_a, dt_a = self._run_cmd(args_nat, timeout=120.0)
        args_nat_b = list(args_nat)
        args_nat_b[7] = str(out_b)
        rc_b, _ob, err_b, _dt_b = self._run_cmd(args_nat_b, timeout=120.0)
        if rc_a != 0 or rc_b != 0 or not out_a.is_file() or not out_b.is_file():
            self.record("ursula_play_note_48k_quality", "FAIL", f"play-note failed rc_a={rc_a} err={err_a} err_b={err_b}")
        else:
            sr_a, ch_a, bps_a, fmt_a, samp_a = read_wav_info(out_a)
            det = sha256_file(out_a) == sha256_file(out_b)
            q = compute_audio_quality(samp_a, sr_a, ref_samples)
            q["channels"] = ch_a
            q["bits_per_sample"] = bps_a
            q["audio_format"] = fmt_a
            q["deterministic_seed"] = det
            q["render_ms"] = dt_a
            q["refine_steps"] = 0
            q["model"] = "ursula_flow2_22.bin"
            q["singer"] = "chiffon"
            problems = []
            if sr_a != 48000:
                problems.append(f"sr={sr_a} != 48000")
            if fmt_a != 1 or bps_a != 16:
                problems.append(f"unexpected format={fmt_a} bps={bps_a}")
            if q["rms_dbfs"] < -45.0:
                problems.append(f"output nearly silent ({q['rms_dbfs']} dBFS)")
            if q["peak_dbfs"] > -0.05:
                problems.append(f"clipping ({q['peak_dbfs']} dBFS)")
            if not det:
                problems.append("non-deterministic output for identical seed=42")
            self.record(
                "ursula_play_note_48k_quality",
                "FAIL" if problems else "PASS",
                "; ".join(problems) if problems else "48 kHz PCM16 deterministic render + Phase 0 metrics captured",
                q,
            )

        # 4c. 29-voice Custom routing render (singer ID 23 custom_silence)
        out_custom = tmp / "ursula_custom23.wav"
        rc_s, _os, err_s, dt_s = self._run_cmd(
            [
                "play-note", str(m29), str(voc), "custom_silence", "aa", "64", "1.2",
                str(out_custom), "--refine-steps", "0", "--clean-studio", "1.0", "--seed", "42",
            ],
            timeout=120.0,
        )
        if rc_s != 0 or not out_custom.is_file():
            self.record("ursula_custom_29_render_quality", "FAIL", f"custom_silence render failed rc={rc_s}: {err_s}")
        else:
            sr_s, _ch_s, _bps_s, _fmt_s, samp_s = read_wav_info(out_custom)
            qs = compute_audio_quality(samp_s, sr_s)
            qs["render_ms"] = dt_s
            qs["refine_steps"] = 0
            qs["model"] = "ursula_flow2_29.bin"
            qs["singer"] = "custom_silence"
            ok_s = sr_s == 48000 and qs["rms_dbfs"] > -45.0 and qs["peak_dbfs"] <= -0.05
            self.record(
                "ursula_custom_29_render_quality",
                "PASS" if ok_s else "FAIL",
                f"sr={sr_s} rms={qs['rms_dbfs']} peak={qs['peak_dbfs']} zcr={qs['zcr_hz']} Hz",
                qs,
            )

        # 4d. Legacy `ursula sing` + `--double-track` + `--wav-format pcm24|f32` round-trip
        leg_errs: List[str] = []
        leg_mono = tmp / "legacy_sing_mono.wav"
        leg_dbl = tmp / "legacy_sing_double.wav"
        leg_p24 = tmp / "legacy_sing_pcm24.wav"
        leg_f32 = tmp / "legacy_sing_f32.wav"
        base_sing = ["sing", str(m22), str(voc), "chiffon", "la oh", "64,67"]

        rc_lm, _olm, err_lm, dt_lm = self._run_cmd(base_sing + [str(leg_mono), "--refine-steps", "0", "--seed", "42"], timeout=120.0)
        if rc_lm != 0 or not leg_mono.is_file():
            leg_errs.append(f"mono rc={rc_lm} err={err_lm}")
        else:
            sr_m, ch_m, bps_m, fmt_m, samp_m = read_wav_info(leg_mono)
            if sr_m != 48000 or ch_m != 1 or fmt_m != 1 or bps_m != 16 or rms_dbfs(samp_m) < -45.0 or peak_dbfs(samp_m) > -0.05:
                leg_errs.append(f"mono bad wav: sr={sr_m} ch={ch_m} fmt={fmt_m} bps={bps_m} rms={rms_dbfs(samp_m):.1f} peak={peak_dbfs(samp_m):.2f}")

        rc_ld, _old, err_ld, _ = self._run_cmd(base_sing + [str(leg_dbl), "--refine-steps", "0", "--seed", "42", "--double-track"], timeout=120.0)
        if rc_ld != 0 or not leg_dbl.is_file():
            leg_errs.append(f"double-track rc={rc_ld} err={err_ld}")
        else:
            sr_d, ch_d, bps_d, fmt_d, _ = read_wav_info(leg_dbl)
            if sr_d != 48000 or ch_d != 2 or fmt_d != 1 or bps_d != 16:
                leg_errs.append(f"double-track bad wav: sr={sr_d} ch={ch_d} fmt={fmt_d} bps={bps_d}")
            else:
                # Confirm stereo L and R channels are distinct (two retake seeds)
                raw_d = leg_dbl.read_bytes()
                pos = 12
                data_d = b""
                while pos + 8 <= len(raw_d):
                    cid, csz = raw_d[pos : pos + 4], struct.unpack_from("<I", raw_d, pos + 4)[0]
                    pos += 8
                    if cid == b"data":
                        data_d = raw_d[pos : pos + csz]
                        break
                    pos += csz + (csz & 1)
                vals_d = struct.unpack_from(f"<{len(data_d) // 2}h", data_d, 0)
                left = [v / 32768.0 for v in vals_d[0::2]]
                right = [v / 32768.0 for v in vals_d[1::2]]
                if rms_dbfs(left) < -45.0 or rms_dbfs(right) < -45.0 or left == right:
                    leg_errs.append(f"double-track L/R invalid: rmsL={rms_dbfs(left):.1f} rmsR={rms_dbfs(right):.1f} identical={left == right}")

        for label, wfmt, exp_fmt, exp_bps, out_p in (
            ("pcm24", "pcm24", 1, 24, leg_p24),
            ("f32", "f32", 3, 32, leg_f32),
        ):
            rc_wf, _owf, err_wf, _ = self._run_cmd(base_sing + [str(out_p), "--refine-steps", "0", "--seed", "42", "--wav-format", wfmt], timeout=120.0)
            if rc_wf != 0 or not out_p.is_file():
                leg_errs.append(f"{label} rc={rc_wf} err={err_wf}")
            else:
                sr_w, ch_w, bps_w, fmt_w, samp_w = read_wav_info(out_p)
                if sr_w != 48000 or ch_w != 1 or fmt_w != exp_fmt or bps_w != exp_bps or rms_dbfs(samp_w) < -45.0 or peak_dbfs(samp_w) > -0.05:
                    leg_errs.append(f"{label} bad wav: sr={sr_w} ch={ch_w} fmt={fmt_w} bps={bps_w} rms={rms_dbfs(samp_w):.1f} peak={peak_dbfs(samp_w):.2f}")

        if not leg_errs:
            self.record(
                "ursula_legacy_sing_double_and_formats",
                "PASS",
                "Legacy sing mono PCM16, stereo --double-track (distinct L/R), pcm24, and f32 all verified",
                {"mono_render_ms": dt_lm},
            )
        else:
            self.record("ursula_legacy_sing_double_and_formats", "FAIL", "; ".join(leg_errs))

        # 4e. `sing-take` with real uncompressed .npz + flag-disambiguated `sing --voice`
        if not (self.caps["has_sing_take"] and self.caps["has_pack"]):
            self.record("ursula_sing_take_npz_and_flag_dispatch", "SKIP_UNSUPPORTED", "sing-take or pack unavailable")
            return

        hnm_dir = tmp / "hnm-voice"
        (hnm_dir / "model").mkdir(parents=True, exist_ok=True)
        (hnm_dir / "opensing.json").write_text(
            json.dumps(
                {
                    "format": "opensing/v1",
                    "id": "ursula-nat",
                    "name": "Ursula Chiffon",
                    "languages": ["en"],
                    "range": ["E3", "E5"],
                    "modes": ["bright"],
                    "license": "MIT",
                    "backend": "ursula-hnm",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (hnm_dir / "voice.json").write_text(
            json.dumps(
                {
                    "backend": "ursula-hnm",
                    "sampleRate": 48000,
                    "hopSize": 240,
                    "numMels": 80,
                    "phonemeCount": 42,
                    "singerId": 0,
                    "singerSlug": "chiffon",
                    "recommendedCleanStudio": 1.0,
                    "recommendedRefineSteps": 0,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        shutil.copy2(m22, hnm_dir / "model" / "acoustic.bin")
        shutil.copy2(voc, hnm_dir / "model" / "vocoder.bin")
        hnm_arc = tmp / "ursula-nat.osing"
        rc_hp, out_hp, err_hp, _ = self._run_cmd(["pack", str(hnm_dir), str(hnm_arc), "--json"], timeout=60.0)
        if rc_hp != 0:
            self.record("ursula_sing_take_npz_and_flag_dispatch", "FAIL", f"pack ursula-hnm failed: {out_hp} {err_hp}")
            return

        n_frames = 100  # 0.5 s at 48 kHz / 240 hop
        ph_ids = [0] * 5 + [2] * (n_frames - 10) + [0] * 5  # sil -> aa (2) -> sil
        semis = [0.0] * 5 + [64.0] * (n_frames - 10) + [0.0] * 5
        loud = [0.0] * 5 + [0.75] * (n_frames - 10) + [0.0] * 5
        take_npz = tmp / "oracle_take.npz"
        write_npz_stored(
            take_npz,
            {
                "ph_ids": encode_npy_v1("<i8", struct.pack(f"<{n_frames}q", *ph_ids), (n_frames,)),
                "semis": encode_npy_v1("<f4", struct.pack(f"<{n_frames}f", *semis), (n_frames,)),
                "loud": encode_npy_v1("<f4", struct.pack(f"<{n_frames}f", *loud), (n_frames,)),
            },
        )
        take_a = tmp / "take_sing_take.wav"
        take_b = tmp / "take_sing_flag.wav"
        st_errs: List[str] = []
        rc_ta, out_ta, err_ta, dt_ta = self._run_cmd(
            ["sing-take", str(take_npz), "--voice", str(hnm_arc), "--out", str(take_a), "--seed", "42", "--json"],
            timeout=120.0,
        )
        rc_tb, out_tb, err_tb, dt_tb = self._run_cmd(
            ["sing", str(take_npz), "--voice", str(hnm_arc), "--out", str(take_b), "--seed", "42", "--json"],
            timeout=120.0,
        )
        if rc_ta != 0 or not take_a.is_file():
            st_errs.append(f"sing-take rc={rc_ta} out={out_ta} err={err_ta}")
        else:
            taj = self.parse_json(out_ta)
            if not taj.get("ok"):
                st_errs.append(f"sing-take ok!=true: {taj}")
        if rc_tb != 0 or not take_b.is_file():
            st_errs.append(f"sing --voice rc={rc_tb} out={out_tb} err={err_tb}")
        else:
            tbj = self.parse_json(out_tb)
            if not tbj.get("ok"):
                st_errs.append(f"sing --voice ok!=true: {tbj}")
        if take_a.is_file() and take_b.is_file():
            sr_ta, ch_ta, bps_ta, fmt_ta, samp_ta = read_wav_info(take_a)
            sha_a = sha256_file(take_a)
            sha_b = sha256_file(take_b)
            if sr_ta != 48000 or ch_ta != 1 or fmt_ta != 1 or bps_ta != 16:
                st_errs.append(f"bad wav format: sr={sr_ta} ch={ch_ta} fmt={fmt_ta} bps={bps_ta}")
            if rms_dbfs(samp_ta) < -45.0 or peak_dbfs(samp_ta) > -0.05:
                st_errs.append(f"bad audio level: rms={rms_dbfs(samp_ta):.1f} peak={peak_dbfs(samp_ta):.2f}")
            if sha_a != sha_b:
                st_errs.append(f"sing-take vs sing --voice mismatch: {sha_a[:12]} != {sha_b[:12]}")

        if not st_errs:
            self.record(
                "ursula_sing_take_npz_and_flag_dispatch",
                "PASS",
                f"Real uncompressed .npz rendered via sing-take and sing --voice with bit-identical 48kHz output ({n_frames} frames)",
                {"sing_take_ms": dt_ta, "sing_flag_ms": dt_tb, "frames": n_frames},
            )
        else:
            self.record("ursula_sing_take_npz_and_flag_dispatch", "FAIL", "; ".join(st_errs))


def main() -> int:
    ap = argparse.ArgumentParser(description="ursula-opensing black-box oracle harness (stdlib only)")
    ap.add_argument("--mode", choices=["auto", "opensing", "ursula"], default="auto")
    ap.add_argument("--bin", dest="binary", default=None, help="Path to opensing or ursula binary")
    ap.add_argument("--ursula-models", default=str(DEFAULT_URSULA_MODELS))
    ap.add_argument("--suite", choices=["all", "archive", "score", "verify", "ursula_quality"], default="all")
    ap.add_argument("--ref-wav", default=None, help="Optional reference WAV for ZCR ratio comparison")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any test is SKIP_UNSUPPORTED")
    args = ap.parse_args()

    binary: Optional[Path] = Path(args.binary).resolve() if args.binary else None
    if binary is None:
        if args.mode == "opensing":
            found = shutil.which("opensing")
            binary = Path(found) if found else None
        elif args.mode in ("ursula", "auto"):
            if DEFAULT_URSULA_BIN.is_file():
                binary = DEFAULT_URSULA_BIN
            else:
                found = shutil.which("opensing")
                binary = Path(found) if found else None

    runner = OracleRunner(
        binary=binary,
        mode=args.mode,
        models_dir=Path(args.ursula_models).resolve(),
        ref_wav=Path(args.ref_wav).resolve() if args.ref_wav else None,
    )

    with tempfile.TemporaryDirectory(prefix="ursula_oracle_") as td:
        tmp = Path(td)
        if args.suite in ("all", "archive"):
            runner.run_archive_suite(tmp)
        if args.suite in ("all", "score"):
            runner.run_score_suite(tmp)
        if args.suite in ("all", "verify"):
            runner.run_verify_suite(tmp)
        if args.suite in ("all", "ursula_quality"):
            runner.run_ursula_quality_suite(tmp)

    passed = sum(1 for r in runner.results if r["status"] == "PASS")
    failed = sum(1 for r in runner.results if r["status"] == "FAIL")
    skipped = sum(1 for r in runner.results if r["status"] == "SKIP_UNSUPPORTED")
    ok = failed == 0 and (not args.strict or skipped == 0)

    report = {
        "ok": ok,
        "mode": args.mode,
        "binary": str(binary) if binary else None,
        "capabilities": runner.caps,
        "summary": {
            "total": len(runner.results),
            "passed": passed,
            "failed": failed,
            "skipped_unsupported": skipped,
        },
        "results": runner.results,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
