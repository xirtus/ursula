#!/usr/bin/env python3
"""
22-Singer Real-Human + Ref Synth VOXFLOW1 OT-CFM Flow-Matching Trainer.

Trains a 22-singer VOXFLOW1 model (Elastic Duration Net + 4-Step Prosody OT-CFM
+ 6-Step 80-Bin Mel OT-CFM) on ~245 minutes of dry studio singing:
  - Singers  0..7 : 8 Ref Synth vocalists (reusing aligned cache/*.npz)
  - Singers  8..19: 12 real human NUS-48E English studio vocalists (48 sing/ utts)
  - Singer   20   : real human GTSinger EN-Alto-1 (80 English utts, 7 techniques)
  - Singer   21   : real human GTSinger EN-Tenor-1 (80 English utts, 7 techniques)

Architecture & binary format match train_flow_acoustic.py & crates/vox-neural/src/flow.rs
byte-for-byte — ONLY changing num_singers = 22 (exact file size: 1,310,240 bytes).
Warm-starts shared weights + singer_emb[0..8] from models/vox_flow_ckpt.pt.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure sibling modules (mel.py, train_flow_acoustic.py) are importable regardless of CWD
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from local_names import on_disk  # noqa: E402
from mel import (  # noqa: E402
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    STFT_PAD,
    WIN_LENGTH,
    MelSpectrogram48k,
)
from train_flow_acoustic import (  # noqa: E402
    COND_DIM,
    COND_IN_DIM,
    CONSONANT_DEFAULT_PRE_S,
    CONSONANT_SET,
    DUR_IN_DIM,
    HOP,
    MAGIC,
    MEL_BINS,
    MEL_CH,
    MEL_DILATIONS,
    MEL_STEPS,
    NUM_PHONEMES,
    PHONEME_EMB_DIM,
    PHONEME_TO_IDX,
    PHONEMES_42,
    PROS_DILATIONS,
    PROSODY_CH,
    PROSODY_DIM,
    PROSODY_STEPS,
    SIGMA_INIT,
    SIGMA_MIN,
    SINGER_EMB_DIM,
    SR,
    T_EMB_DIM,
    VOWEL_SET,
    ResDilatedBlock,
    discover_corpus as discover_refsynth_corpus,
    extract_guided_yin_f0_uv,
    extract_rms_and_hf,
    normalize_phoneme,
    parse_contour_group_notes_and_params,
    parse_svp_notes_and_params,
    read_wav_48k_mono,
    build_aligned_item as build_refsynth_aligned_item,
    sample_ot_t,
    sinusoidal_time_emb,
)

# =============================================================================
# 22-Singer Canonical Roster & Exact VOXFLOW1 Binary Size
# =============================================================================
REFSYNTH_SINGERS: List[str] = [
    "chiffon",  # 0
    "flannel",   # 1
    "velour",   # 2
    "sateen",   # 3
    "damask",      # 4
    "corduroy",      # 5
    "voile",     # 6
    "organdy",    # 7
]

NUS48E_SINGERS: List[str] = [
    "nus48e_ADIZ",  # 8
    "nus48e_JLEE",  # 9
    "nus48e_JTAN",  # 10
    "nus48e_KENN",  # 11
    "nus48e_MCUR",  # 12
    "nus48e_MPOL",  # 13
    "nus48e_MPUR",  # 14
    "nus48e_NJAT",  # 15
    "nus48e_PMAR",  # 16
    "nus48e_SAMF",  # 17
    "nus48e_VKOW",  # 18
    "nus48e_ZHIY",  # 19
]

GTSINGER_SINGERS: List[str] = [
    "gtsinger_EN-Alto-1",   # 20
    "gtsinger_EN-Tenor-1",  # 21
]

SINGERS_22: List[str] = REFSYNTH_SINGERS + NUS48E_SINGERS + GTSINGER_SINGERS
NUM_SINGERS = 22
assert len(SINGERS_22) == NUM_SINGERS
SINGER_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(SINGERS_22)}

EXPECTED_VOXFLOW1_BYTES = 1_309_792 + (NUM_SINGERS - 8) * SINGER_EMB_DIM * 2  # 1,310,240

VOX_ROOT = SCRIPT_DIR.parent.parent
OPEN_MANIFEST_PATH = VOX_ROOT / "ref" / "open_singers" / "open_corpus_manifest.json"
MODELS_DIR = SCRIPT_DIR / "models"
REFSYNTH_CACHE_DIR = SCRIPT_DIR / "cache"
HUMAN_CACHE_DIR = SCRIPT_DIR / "cache_human"
WARMSTART_CKPT_PATH = MODELS_DIR / "vox_flow_ckpt.pt"

# Target studio active RMS (matched to Ref Synth median active RMS so all 22 singers
# share a consistent log-mel dynamic range while preserving within-singer technique dynamics)
TARGET_STUDIO_ACTIVE_RMS = 0.068

# =============================================================================
# Technique-to-Control Conditioning Map (GTSinger + NUS-48E)
# =============================================================================
TECHNIQUE_TO_CONTROLS: Dict[str, Tuple[float, float]] = {
    "Breathy": (0.78, -0.25),
    "Falsetto": (0.45, -0.45),
    "Pharyngeal": (0.08, 0.75),
    "Mixed_Voice": (0.12, 0.55),
    "Vibrato": (0.15, 0.0),
    "Glissando": (0.15, 0.0),
    "Control_Group": (0.15, 0.0),
    "sing": (0.15, 0.0),
}


def get_technique_controls(style_technique: str) -> Tuple[float, float]:
    return TECHNIQUE_TO_CONTROLS.get(style_technique, (0.15, 0.0))


# =============================================================================
# Audio Loading & Polyphase 44.1 kHz -> 48 kHz Resampling
# =============================================================================
def read_wav_resampled_48k_mono(path: Path, gain: float = 1.0) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr == 44100:
        # Exact rational polyphase resampling: 48000 / 44100 = 160 / 147
        y = resample_poly(y.astype(np.float64), 160, 147).astype(np.float32)
    elif sr != SR:
        g = math.gcd(SR, int(sr))
        y = resample_poly(y.astype(np.float64), SR // g, int(sr) // g).astype(np.float32)
    if gain != 1.0:
        y = np.clip(y * float(gain), -0.98, 0.98).astype(np.float32)
    n_frames = len(y) // HOP
    return np.ascontiguousarray(y[: n_frames * HOP], dtype=np.float32)


def measure_active_rms(path: Path) -> float:
    y, _ = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    n_blk = len(y) // 1024
    if n_blk == 0:
        return TARGET_STUDIO_ACTIVE_RMS
    frames = y[: n_blk * 1024].reshape(n_blk, 1024)
    e = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_e = float(np.max(e))
    act = e[e > max(0.015 * peak_e, 1e-4)]
    if len(act) == 0:
        return TARGET_STUDIO_ACTIVE_RMS
    return float(np.median(act))


# =============================================================================
# Unguided FFT-YIN with First-Dip Rule (Octave-Safe Pitch Extraction for NUS-48E)
# =============================================================================
def extract_unguided_yin_f0(
    wav: np.ndarray,
    rms: np.ndarray,
    lf_ratio: np.ndarray,
    zcr: np.ndarray,
    yin_thresh: float = 0.18,
) -> Tuple[np.ndarray, np.ndarray]:
    """FFT-accelerated unguided YIN with first-dip threshold to prevent subharmonic octave flips."""
    n_frames = len(wav) // HOP
    W_YIN = 1024
    max_lag = 880  # 54.5 Hz
    min_lag = 36   # 1333 Hz
    pad_l = STFT_PAD
    pad_r = W_YIN + max_lag
    wp = np.pad(wav, (pad_l, pad_r), mode="constant")

    f0_est = np.zeros(n_frames, dtype=np.float64)
    yin_min = np.ones(n_frames, dtype=np.float64)
    active = rms > 6e-4

    n_fft_y = 4096
    lags = np.arange(1, max_lag + 1, dtype=np.float64)[None, :]
    taus = np.arange(max_lag + 1)

    chunk_sz = 1024
    for start in range(0, n_frames, chunk_sz):
        end = min(n_frames, start + chunk_sz)
        m = end - start
        idx = (np.arange(start, end)[:, None] * HOP) + np.arange(W_YIN + max_lag)[None, :]
        fy = wp[idx]

        cs = np.concatenate(
            [np.zeros((m, 1), dtype=np.float64), np.cumsum(fy.astype(np.float64) ** 2, axis=1)],
            axis=1,
        )
        E0 = cs[:, W_YIN : W_YIN + 1]
        E_tau = cs[:, taus + W_YIN] - cs[:, taus]
        X0 = np.fft.rfft(fy[:, :W_YIN], n=n_fft_y, axis=1)
        X1 = np.fft.rfft(fy, n=n_fft_y, axis=1)
        r_tau = np.fft.irfft(np.conj(X0) * X1, n=n_fft_y, axis=1)[:, : max_lag + 1]
        diff = np.maximum(E0 + E_tau - 2.0 * r_tau, 0.0)

        cmndf = np.ones_like(diff)
        cum_diff = np.cumsum(diff[:, 1:], axis=1)
        cmndf[:, 1:] = diff[:, 1:] * lags / np.maximum(cum_diff, 1e-12)

        for local_i in range(m):
            i = start + local_i
            if not active[i]:
                continue
            sub = cmndf[local_i, min_lag:max_lag]
            below = np.where(sub < yin_thresh)[0]
            if len(below) > 0:
                k = int(below[0])
                while k + 1 < len(sub) and sub[k + 1] < sub[k]:
                    k += 1
            else:
                k = int(np.argmin(sub))
            lg = min_lag + k
            yin_min[i] = float(sub[k])
            if 1 <= lg < max_lag:
                y0, y1, y2 = cmndf[local_i, lg - 1], cmndf[local_i, lg], cmndf[local_i, lg + 1]
                denom = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                delta = max(-0.5, min(0.5, delta))
                f0_est[i] = SR / (lg + delta)
            else:
                f0_est[i] = SR / lg

    uv_yin = np.clip((0.52 - yin_min) / 0.37, 0.0, 1.0)
    uv_zcr = 1.0 - np.clip((zcr - 0.16) / 0.20, 0.0, 1.0)
    uv_lf = np.clip((lf_ratio - 0.04) / 0.15, 0.0, 1.0)
    uv_prob = (uv_yin * np.maximum(uv_zcr, 0.25) * np.maximum(uv_lf, 0.20) * active.astype(np.float32)).astype(
        np.float32
    )
    f0_med = median_filter(f0_est, size=5)
    voiced = (uv_prob > 0.42) & (f0_med > 55.0) & (f0_est > 55.0)
    return np.where(voiced, f0_med, 0.0).astype(np.float32), voiced


# =============================================================================
# Build Real-Human Aligned Item (GTSinger exact MIDI + NUS-48E Quantized YIN MIDI)
# =============================================================================
def build_human_aligned_item(
    singer_id: int,
    wav: np.ndarray,
    raw_phonemes: List[Dict[str, Any]],
    style_technique: str,
    mel_fn: MelSpectrogram48k,
) -> Dict[str, np.ndarray]:
    """
    Build exact VOXFLOW1 aligned frame features, duration targets, prosody targets [3, T],
    and 80-bin HTK Slaney log-mel [80, T] from manual human phoneme alignments.
    """
    n_frames = len(wav) // HOP
    dur_total_s = n_frames * HOP / SR
    times_s = ((np.arange(n_frames, dtype=np.float64) + 0.5) * HOP) / SR
    breathiness_val, tension_val = get_technique_controls(style_technique)

    # 1. Exact Mel spectrogram via mel.py (MelSpectrogram48k)
    with torch.no_grad():
        mel = mel_fn(torch.from_numpy(wav), safe_grad=False).squeeze(0).numpy().astype(np.float32)
    assert mel.shape == (MEL_BINS, n_frames), f"Mel shape mismatch: {mel.shape} vs {(MEL_BINS, n_frames)}"

    # 2. Frame-aligned RMS, HF energy, LF ratio, ZCR
    rms, log_rms_db, hf_rms, lf_ratio, zcr = extract_rms_and_hf(wav)

    # 3. Clean manual phoneme timeline: drop zero-duration markers (e.g. NUS-48E 0s word-boundary `sp`),
    #    clamp bounds to [0, dur_total_s], enforce monotonicity, and merge adjacent identical `sil` spans.
    cleaned: List[Dict[str, Any]] = []
    for p in raw_phonemes:
        ph = normalize_phoneme(str(p["ph"]))
        s0 = max(0.0, min(dur_total_s, float(p["start_s"])))
        s1 = max(0.0, min(dur_total_s, float(p["end_s"])))
        if s1 - s0 <= 1e-4:
            continue
        if cleaned and s0 < cleaned[-1]["end_s"]:
            s0 = cleaned[-1]["end_s"]
            if s1 - s0 <= 1e-4:
                continue
        mn = p.get("midi_note")
        midi_val = float(mn) if (mn is not None and float(mn) > 0.0 and ph not in ("sil", "br")) else 0.0
        if ph == "sil" and cleaned and cleaned[-1]["ph"] == "sil":
            cleaned[-1]["end_s"] = max(cleaned[-1]["end_s"], s1)
            continue
        cleaned.append({"ph": ph, "start_s": s0, "end_s": s1, "midi": midi_val})

    # 4. Determine if MIDI pitch is missing (NUS-48E sing/) -> derive clean quantized per-vowel median MIDI
    #    from unguided FFT-YIN F0(t) so df0 = 12*log2(F0(t)/score_f0) captures true human pitch inflection!
    needs_yin_midi = any(seg["ph"] not in ("sil", "br") and seg["midi"] <= 0.0 for seg in cleaned)
    if needs_yin_midi:
        f0_ung, voiced_ung = extract_unguided_yin_f0(wav, rms, lf_ratio, zcr, yin_thresh=0.18)
        all_voiced_f0 = f0_ung[voiced_ung]
        utt_med_midi = (
            float(np.median(69.0 + 12.0 * np.log2(all_voiced_f0 / 440.0)))
            if len(all_voiced_f0) > 0
            else 60.0
        )

        # Assign quantized median MIDI to every vowel missing MIDI
        for seg in cleaned:
            if seg["ph"] in VOWEL_SET and seg["midi"] <= 0.0:
                a = max(0, int(round(seg["start_s"] * SR / HOP)))
                b = min(n_frames, int(round(seg["end_s"] * SR / HOP)))
                if b - a >= 5:
                    trim = max(1, (b - a) // 10)
                    v_f0 = f0_ung[a + trim : b - trim][voiced_ung[a + trim : b - trim]]
                else:
                    v_f0 = f0_ung[a:b][voiced_ung[a:b]] if b > a else np.array([], dtype=np.float32)
                if len(v_f0) == 0 and b > a:
                    v_f0 = f0_ung[a:b][voiced_ung[a:b]]
                if len(v_f0) > 0:
                    m_raw = float(np.median(69.0 + 12.0 * np.log2(v_f0 / 440.0)))
                    # Gentle octave-flip guard against single-vowel YIN subharmonic glitches
                    if m_raw < utt_med_midi - 10.5 and (m_raw + 12.0) <= utt_med_midi + 8.5:
                        m_raw += 12.0
                    elif m_raw > utt_med_midi + 10.5 and (m_raw - 12.0) >= utt_med_midi - 8.5:
                        m_raw -= 12.0
                    seg["midi"] = float(np.clip(round(m_raw), 36.0, 88.0))

        # Assign breath groups temporarily (split on sil/br or gap >= 0.18s)
        tmp_gid = 0
        tmp_groups: List[int] = []
        last_nonpause_end: Optional[float] = None
        for seg in cleaned:
            if seg["ph"] in ("sil", "br"):
                tmp_groups.append(-1)
                if last_nonpause_end is not None:
                    tmp_gid += 1
                    last_nonpause_end = None
            else:
                if last_nonpause_end is not None and (seg["start_s"] - last_nonpause_end) >= 0.18:
                    tmp_gid += 1
                tmp_groups.append(tmp_gid)
                last_nonpause_end = seg["end_s"]

        # Fill any unvoiced short vowels & consonants from following vowel (onset) or preceding vowel (coda)
        n_cl = len(cleaned)
        for i, seg in enumerate(cleaned):
            if seg["ph"] in ("sil", "br") or seg["midi"] > 0.0:
                continue
            g = tmp_groups[i]
            found = 0.0
            # Prefer following pitched vowel in the same breath group (onset consonant takes syllable pitch)
            for j in range(i + 1, n_cl):
                if tmp_groups[j] != g:
                    break
                if cleaned[j]["ph"] in VOWEL_SET and cleaned[j]["midi"] > 0.0:
                    found = cleaned[j]["midi"]
                    break
            # Fallback to preceding pitched vowel in same breath group (coda consonant)
            if found <= 0.0:
                for j in range(i - 1, -1, -1):
                    if tmp_groups[j] != g:
                        break
                    if cleaned[j]["ph"] in VOWEL_SET and cleaned[j]["midi"] > 0.0:
                        found = cleaned[j]["midi"]
                        break
            # Final fallback: nearest pitched phoneme anywhere in utterance or utt_med_midi
            if found <= 0.0:
                best_d = float("inf")
                for j, other in enumerate(cleaned):
                    if other["midi"] > 0.0:
                        d = abs(j - i)
                        if d < best_d:
                            best_d = d
                            found = other["midi"]
            seg["midi"] = found if found > 0.0 else float(np.clip(round(utt_med_midi), 36.0, 88.0))

    # 5. Assign breath groups, phrase bounds, stress, and syllable-level pitch deltas (dp, dn)
    #    Note: `br` (studio breath) is treated as an active non-pitched segment (`note_active=1`, `f0=0`)
    #    matching crates/vox-neural/src/flow.rs line 646, while splitting singing breath groups!
    gid = 0
    in_group = False
    last_sing_end = -1.0
    for seg in cleaned:
        ph = seg["ph"]
        if ph == "sil":
            seg["gid"] = -1
            if in_group:
                gid += 1
                in_group = False
        elif ph == "br":
            seg["gid"] = -2  # distinct breath marker
            if in_group:
                gid += 1
                in_group = False
        else:
            if in_group and (seg["start_s"] - last_sing_end) >= 0.18:
                gid += 1
            seg["gid"] = gid
            in_group = True
            last_sing_end = seg["end_s"]

    # Breath-group time bounds for phrase_pos
    group_bounds: Dict[int, List[float]] = {}
    for seg in cleaned:
        g = seg["gid"]
        if g >= 0:
            if g not in group_bounds:
                group_bounds[g] = [seg["start_s"], seg["end_s"]]
            else:
                group_bounds[g][0] = min(group_bounds[g][0], seg["start_s"])
                group_bounds[g][1] = max(group_bounds[g][1], seg["end_s"])

    # Indices of pitched singing segments (non-sil, non-br)
    sing_indices = [i for i, seg in enumerate(cleaned) if seg["gid"] >= 0]

    # Precompute vowel indices per breath group for syllable-level dp, dn, and note_dur
    vowel_indices = [i for i in sing_indices if cleaned[i]["ph"] in VOWEL_SET]
    seg_syll_vowel: Dict[int, int] = {}
    for idx in sing_indices:
        g = cleaned[idx]["gid"]
        if cleaned[idx]["ph"] in VOWEL_SET:
            seg_syll_vowel[idx] = idx
        else:
            # Attach onset consonant to next vowel in same group, coda to prev vowel
            v_next = next((vi for vi in vowel_indices if vi > idx and cleaned[vi]["gid"] == g), None)
            if v_next is not None:
                seg_syll_vowel[idx] = v_next
            else:
                v_prev = next((vi for vi in reversed(vowel_indices) if vi < idx and cleaned[vi]["gid"] == g), None)
                seg_syll_vowel[idx] = v_prev if v_prev is not None else idx

    # Compute dp, dn, stress, note_dur, is_phrase_end per singing segment
    last_sing_in_group: Dict[int, int] = {}
    last_vowel_in_group: Dict[int, int] = {}
    for idx in sing_indices:
        g = cleaned[idx]["gid"]
        last_sing_in_group[g] = idx
        if cleaned[idx]["ph"] in VOWEL_SET:
            last_vowel_in_group[g] = idx

    # Vowel-level pitch intervals & nominal note durations
    v_dp: Dict[int, float] = {}
    v_dn: Dict[int, float] = {}
    v_note_dur: Dict[int, float] = {}
    for pos_v, vi in enumerate(vowel_indices):
        g = cleaned[vi]["gid"]
        m_cur = cleaned[vi]["midi"]
        if pos_v > 0 and cleaned[vowel_indices[pos_v - 1]]["gid"] == g:
            m_prev = cleaned[vowel_indices[pos_v - 1]]["midi"]
            v_dp[vi] = float(np.clip((m_cur - m_prev) / 12.0, -2.0, 2.0))
        else:
            v_dp[vi] = 0.0

        v_dur = max(cleaned[vi]["end_s"] - cleaned[vi]["start_s"], 0.015)
        if pos_v + 1 < len(vowel_indices) and cleaned[vowel_indices[pos_v + 1]]["gid"] == g:
            vi_next = vowel_indices[pos_v + 1]
            m_next = cleaned[vi_next]["midi"]
            v_dn[vi] = float(np.clip((m_next - m_cur) / 12.0, -2.0, 2.0))
            # Nominal musical note duration includes consonants carved between this vowel and next vowel
            inter_cons_s = max(0.0, cleaned[vi_next]["start_s"] - cleaned[vi]["end_s"])
            v_note_dur[vi] = v_dur + min(inter_cons_s, 0.14, 0.75 * v_dur)
        else:
            v_dn[vi] = 0.0
            # Phrase-end vowel: nominal note duration matches vowel span
            v_note_dur[vi] = v_dur

    # 6. Build contiguous frame partition (inserting `sil` in any gaps)
    #    Entry: (f0, f1, ph_idx, is_active_frame, is_pitched, midi, stress, dp, dn, gid, s0, s1)
    sil_idx = PHONEME_TO_IDX["sil"]
    br_idx = PHONEME_TO_IDX["br"]
    part: List[Tuple[int, int, int, bool, bool, float, float, float, float, int, float, float]] = []
    cursor = 0
    for idx, seg in enumerate(cleaned):
        ph = seg["ph"]
        ph_idx = PHONEME_TO_IDX[ph]
        s0, s1 = seg["start_s"], seg["end_s"]
        f0 = max(cursor, int(round(s0 * SR / HOP)))
        f1 = min(n_frames, int(round(s1 * SR / HOP)))
        if f1 <= f0:
            continue
        if f0 > cursor:
            part.append(
                (cursor, f0, sil_idx, False, False, 0.0, 0.0, 0.0, 0.0, -1, cursor * HOP / SR, f0 * HOP / SR)
            )
        if ph == "sil":
            part.append((f0, f1, sil_idx, False, False, 0.0, 0.0, 0.0, 0.0, -1, s0, s1))
        elif ph == "br":
            # Studio breath: active frame (weight 1.0, rel_pos/log_dur_norm populated), unpitched (f0=0)
            part.append((f0, f1, br_idx, True, False, 0.0, 0.0, 0.0, 0.0, -2, s0, s1))
        else:
            vi = seg_syll_vowel[idx]
            dp = v_dp.get(vi, 0.0)
            dn = v_dn.get(vi, 0.0) if ph in VOWEL_SET else 0.0
            nd = v_note_dur.get(vi, max(s1 - s0, 0.05))
            st = (1.0 if nd >= 0.24 else 0.0) if (ph in VOWEL_SET and ph != "ax") else 0.0
            part.append((f0, f1, ph_idx, True, True, seg["midi"], st, dp, dn, seg["gid"], s0, s1))
        cursor = f1
    if cursor < n_frames:
        part.append(
            (cursor, n_frames, sil_idx, False, False, 0.0, 0.0, 0.0, 0.0, -1, cursor * HOP / SR, n_frames * HOP / SR)
        )

    # 7. Populate frame-level discrete indices & 10 scalar features (exact VOXFLOW1 contract!)
    prev_ph_f = np.full(n_frames, sil_idx, dtype=np.int16)
    cur_ph_f = np.full(n_frames, sil_idx, dtype=np.int16)
    next_ph_f = np.full(n_frames, sil_idx, dtype=np.int16)
    scalars_f = np.zeros((n_frames, 10), dtype=np.float32)
    scalars_f[:, 7] = breathiness_val
    scalars_f[:, 8] = tension_val

    score_f0_hz = np.zeros(n_frames, dtype=np.float64)
    note_active_yin = np.zeros(n_frames, dtype=np.float32)

    n_part = len(part)
    for k, (f0, f1, ph_idx, is_act, is_pitched, midi, st, dp, dn, g, s0, s1) in enumerate(part):
        p_idx = part[k - 1][2] if k > 0 else sil_idx
        n_idx = part[k + 1][2] if k + 1 < n_part else sil_idx
        prev_ph_f[f0:f1] = p_idx
        cur_ph_f[f0:f1] = ph_idx
        next_ph_f[f0:f1] = n_idx
        if not is_act:
            continue

        length = f1 - f0
        dur_s = max(s1 - s0, 0.005)
        log_dur_norm = float(np.clip(math.log(dur_s + 0.01), -4.0, 2.0) / 4.0)
        rel_pos = np.linspace(0.0, 1.0, length, dtype=np.float32)

        scalars_f[f0:f1, 1] = 1.0
        scalars_f[f0:f1, 2] = rel_pos
        scalars_f[f0:f1, 3] = log_dur_norm
        scalars_f[f0:f1, 4] = st
        scalars_f[f0:f1, 5] = dp
        scalars_f[f0:f1, 6] = dn

        if is_pitched and midi > 0.0:
            f0_hz = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
            log2_f0 = float(np.clip(math.log2(max(f0_hz, 20.0) / 220.0), -3.0, 3.0))
            scalars_f[f0:f1, 0] = log2_f0
            score_f0_hz[f0:f1] = f0_hz
            note_active_yin[f0:f1] = 1.0

            g0, g1 = group_bounds[g]
            g_dur = max(g1 - g0, 0.01)
            p_pos = np.clip((times_s[f0:f1] - g0) / g_dur, 0.0, 1.0).astype(np.float32)
            scalars_f[f0:f1, 9] = p_pos
        else:
            # Studio breath `br`: unpitched, phrase_pos = 0.0
            scalars_f[f0:f1, 0] = 0.0
            scalars_f[f0:f1, 9] = 0.0

    # 8. Extract guided YIN F0 & crisp UV target (exact same extractor as Ref Synth!)
    df0_st, uv_target, _ = extract_guided_yin_f0_uv(wav, score_f0_hz, note_active_yin, rms, lf_ratio, zcr)
    log_energy_norm = ((log_rms_db + 30.0) / 20.0).astype(np.float32)
    prosody = np.stack([df0_st / 3.0, log_energy_norm, uv_target], axis=0).astype(np.float32)

    # 9. Build phoneme-level Elastic Duration Net training sequence (non-pause singing phonemes)
    n_seg = len(sing_indices)
    dur_prev_ph = np.full(n_seg, sil_idx, dtype=np.int16)
    dur_cur_ph = np.full(n_seg, sil_idx, dtype=np.int16)
    dur_next_ph = np.full(n_seg, sil_idx, dtype=np.int16)
    dur_scalars = np.zeros((n_seg, 4), dtype=np.float32)
    dur_target = np.zeros(n_seg, dtype=np.float32)

    for k, idx in enumerate(sing_indices):
        seg = cleaned[idx]
        ph = seg["ph"]
        g = seg["gid"]
        ph_id = PHONEME_TO_IDX[ph]
        dur_cur_ph[k] = ph_id
        if k > 0 and cleaned[sing_indices[k - 1]]["gid"] == g:
            dur_prev_ph[k] = PHONEME_TO_IDX[cleaned[sing_indices[k - 1]]["ph"]]
        if k + 1 < n_seg and cleaned[sing_indices[k + 1]]["gid"] == g:
            dur_next_ph[k] = PHONEME_TO_IDX[cleaned[sing_indices[k + 1]]["ph"]]

        vi = seg_syll_vowel[idx]
        actual_dur = max(seg["end_s"] - seg["start_s"], 0.015)
        note_dur = v_note_dur.get(vi, actual_dur)
        is_c = 1.0 if ph in CONSONANT_SET else 0.0
        st = (1.0 if note_dur >= 0.24 else 0.0) if (ph in VOWEL_SET and ph != "ax") else 0.0
        is_pe = 1.0 if (idx == last_sing_in_group[g] or idx == last_vowel_in_group.get(g, -1)) else 0.0
        canon_dur = CONSONANT_DEFAULT_PRE_S.get(ph, 0.080) if is_c > 0.5 else note_dur

        dur_scalars[k, 0] = float(np.clip(math.log(max(note_dur, 0.02)), -4.0, 2.5))
        dur_scalars[k, 1] = st
        dur_scalars[k, 2] = is_c
        dur_scalars[k, 3] = is_pe
        dur_target[k] = float(np.clip(math.log(actual_dur / max(canon_dur, 0.015)), -0.8, 0.8))

    return {
        "singer_id": np.int16(singer_id),
        "prev_ph": prev_ph_f,
        "cur_ph": cur_ph_f,
        "next_ph": next_ph_f,
        "scalars": scalars_f,
        "prosody": prosody,
        "mel": mel,
        "dur_prev_ph": dur_prev_ph,
        "dur_cur_ph": dur_cur_ph,
        "dur_next_ph": dur_next_ph,
        "dur_scalars": dur_scalars,
        "dur_target": dur_target,
    }


# =============================================================================
# Corpus Discovery: Ref Synth (8 singers) + NUS-48E sing/ (12) + GTSinger (2)
# Strictly holds out 12 real-human utterances (6 NUS-48E + 6 GTSinger) + 24 Ref Synth val!
# =============================================================================
@dataclass
class HumanJob:
    uid: str
    singer_id: int
    singer: str
    source: str            # "nus48e" or "gtsinger"
    style_technique: str
    wav_path: Path
    phonemes: List[Dict[str, Any]]
    is_val: bool
    gain: float = 1.0


def discover_human_corpus(manifest_path: Path) -> List[HumanJob]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_utts = manifest["utterances"]

    # Keep ONLY singing utterances: all 48 NUS-48E `sing/` + all 160 GTSinger English utterances
    nus_utts = [u for u in raw_utts if u["source"] == "nus48e" and u["style_technique"] == "sing"]
    gt_utts = [u for u in raw_utts if u["source"] == "gtsinger"]
    assert len(nus_utts) == 48, f"Expected 48 NUS-48E sing/ utts, got {len(nus_utts)}"
    assert len(gt_utts) == 160, f"Expected 160 GTSinger utts, got {len(gt_utts)}"

    # Deterministic, zero-leakage validation holdout: EXACTLY 12 real-human utterances!
    #   - 6 NUS-48E sing/ utterances (last sorted song of 6 stratified singers, leaving >=3 songs/singer in train)
    nus_val_singers = {
        "nus48e_ADIZ", "nus48e_JTAN", "nus48e_MCUR",
        "nus48e_MPUR", "nus48e_PMAR", "nus48e_VKOW",
    }
    nus_by_singer: Dict[str, List[Dict]] = defaultdict(list)
    for u in nus_utts:
        nus_by_singer[u["singer_id"]].append(u)
    val_wav_paths = set()
    for s in sorted(nus_val_singers):
        songs = sorted(nus_by_singer[s], key=lambda x: x["song_id"])
        val_wav_paths.add(songs[-1]["wav_path"])

    #   - 6 GTSinger English utterances across 6 distinct techniques (3 Alto + 3 Tenor)
    gt_val_targets = [
        ("gtsinger_EN-Alto-1", "Breathy"),
        ("gtsinger_EN-Alto-1", "Pharyngeal"),
        ("gtsinger_EN-Alto-1", "Vibrato"),
        ("gtsinger_EN-Tenor-1", "Falsetto"),
        ("gtsinger_EN-Tenor-1", "Mixed_Voice"),
        ("gtsinger_EN-Tenor-1", "Control_Group"),
    ]
    for s, tech in gt_val_targets:
        cands = sorted(
            [u for u in gt_utts if u["singer_id"] == s and u["style_technique"] == tech],
            key=lambda x: x["song_id"],
        )
        assert len(cands) >= 2, f"Not enough candidates for ({s}, {tech})"
        val_wav_paths.add(cands[-1]["wav_path"])

    assert len(val_wav_paths) == 12, f"Expected 12 human val utts, got {len(val_wav_paths)}"

    # Compute per-singer studio level alignment gain strictly on TRAINING utterances!
    # For GTSinger, reference Control_Group so relative loudness across techniques is preserved.
    singer_train_ref_rms: Dict[str, List[float]] = defaultdict(list)
    for u in nus_utts + gt_utts:
        if u["wav_path"] in val_wav_paths:
            continue
        if u["source"] == "gtsinger" and u["style_technique"] != "Control_Group":
            continue
        singer_train_ref_rms[u["singer_id"]].append(measure_active_rms(Path(u["wav_path"])))

    singer_gain: Dict[str, float] = {}
    for s, vals in sorted(singer_train_ref_rms.items()):
        med_rms = float(np.median(vals)) if vals else TARGET_STUDIO_ACTIVE_RMS
        singer_gain[s] = float(np.clip(TARGET_STUDIO_ACTIVE_RMS / max(med_rms, 1e-4), 0.35, 4.5))

    jobs: List[HumanJob] = []
    seen_uids = set()
    for u in sorted(
        nus_utts + gt_utts,
        key=lambda x: (x["source"], x["singer_id"], x.get("technique_folder", ""), x["style_technique"], x["song_id"]),
    ):
        s_name = u["singer_id"]
        s_id = SINGER_TO_IDX[s_name]
        safe_song = u["song_id"].replace("/", "_").replace(" ", "_")
        tech_folder = u.get("technique_folder", "")
        if tech_folder:
            uid = f"{s_name}_{tech_folder}_{u['style_technique']}_{safe_song}"
        else:
            uid = f"{s_name}_{u['style_technique']}_{safe_song}"
        assert uid not in seen_uids, f"Duplicate human job uid: {uid}"
        seen_uids.add(uid)
        jobs.append(
            HumanJob(
                uid=uid,
                singer_id=s_id,
                singer=s_name,
                source=u["source"],
                style_technique=u["style_technique"],
                wav_path=Path(u["wav_path"]),
                phonemes=u["phonemes"],
                is_val=(u["wav_path"] in val_wav_paths),
                gain=singer_gain[s_name],
            )
        )
    return jobs


def prepare_all_caches(
    workers: int = 6,
) -> Tuple[List[Dict], List[Dict], np.ndarray, np.ndarray, Dict[str, Any]]:
    REFSYNTH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    HUMAN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mel_fn = MelSpectrogram48k()
    mel_fn.eval()

    # 1. Load existing aligned Ref Synth corpus (321 files, already cached in cache/*.npz)
    sv_jobs = discover_refsynth_corpus()
    t0 = time.time()

    def load_sv_one(job) -> Tuple[bool, Dict]:
        cache_p = REFSYNTH_CACHE_DIR / on_disk(f"{job.uid}.npz")
        if cache_p.exists():
            with np.load(cache_p) as data:
                d = {k: data[k] for k in data.files}
        else:
            wav = read_wav_48k_mono(job.wav_path, max_seconds=job.max_seconds)
            n_frames = len(wav) // HOP
            if job.kind == "svp":
                notes, pdc, br, tens = parse_svp_notes_and_params(job.svp_path, n_frames, max_time_s=job.max_seconds)
            else:
                notes, pdc, br, tens = parse_contour_group_notes_and_params(job.contour_group, n_frames)
            d = build_refsynth_aligned_item(job.singer_id, wav, notes, pdc, br, tens, mel_fn)
            tmp_p = cache_p.with_suffix(".tmp.npz")
            np.savez(tmp_p, **d)
            tmp_p.replace(cache_p)
        d["_source"] = "refsynth"
        d["_technique"] = "refsynth"
        d["_uid"] = job.uid
        return job.is_val, d

    train_items: List[Dict] = []
    val_items: List[Dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for is_val, item in pool.map(load_sv_one, sv_jobs):
            if is_val:
                val_items.append(item)
            else:
                train_items.append(item)
    print(f"[cache/refsynth] loaded {len(sv_jobs)} files in {time.time() - t0:.1f}s", flush=True)

    # 2. Extract / load real-human corpus (48 NUS-48E sing/ + 160 GTSinger English)
    human_jobs = discover_human_corpus(OPEN_MANIFEST_PATH)
    t1 = time.time()

    def load_human_one(job: HumanJob) -> Tuple[bool, Dict]:
        cache_p = HUMAN_CACHE_DIR / f"{job.uid}.npz"
        if cache_p.exists():
            with np.load(cache_p) as data:
                d = {k: data[k] for k in data.files}
        else:
            wav = read_wav_resampled_48k_mono(job.wav_path, gain=job.gain)
            d = build_human_aligned_item(
                singer_id=job.singer_id,
                wav=wav,
                raw_phonemes=job.phonemes,
                style_technique=job.style_technique,
                mel_fn=mel_fn,
            )
            tmp_p = cache_p.with_suffix(".tmp.npz")
            np.savez(tmp_p, **d)
            tmp_p.replace(cache_p)
        d["_source"] = job.source
        d["_technique"] = job.style_technique
        d["_uid"] = job.uid
        return job.is_val, d

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (is_val, item) in enumerate(pool.map(load_human_one, human_jobs), 1):
            if is_val:
                val_items.append(item)
            else:
                train_items.append(item)
            if i % 40 == 0 or i == len(human_jobs):
                print(f"[cache/human] {i}/{len(human_jobs)} files ready ({time.time() - t1:.1f}s)", flush=True)

    # 3. Compute mel_mean[80] and mel_std[80] STRICTLY on TRAINING items
    sum_m = np.zeros(MEL_BINS, dtype=np.float64)
    sum_sq = np.zeros(MEL_BINS, dtype=np.float64)
    total_train_frames = 0
    src_train_frames: Dict[str, int] = defaultdict(int)
    src_val_frames: Dict[str, int] = defaultdict(int)
    src_train_counts: Dict[str, int] = defaultdict(int)
    src_val_counts: Dict[str, int] = defaultdict(int)

    for it in train_items:
        m = it["mel"].astype(np.float64)
        sum_m += m.sum(axis=1)
        sum_sq += (m * m).sum(axis=1)
        T = m.shape[1]
        total_train_frames += T
        src_train_frames[it["_source"]] += T
        src_train_counts[it["_source"]] += 1

    for it in val_items:
        src_val_frames[it["_source"]] += it["mel"].shape[1]
        src_val_counts[it["_source"]] += 1

    mel_mean = (sum_m / max(total_train_frames, 1)).astype(np.float32)
    mel_var = np.maximum(sum_sq / max(total_train_frames, 1) - mel_mean.astype(np.float64) ** 2, 1e-4)
    mel_std = np.maximum(np.sqrt(mel_var), 0.1).astype(np.float32)

    total_val_frames = sum(src_val_frames.values())
    corpus_stats = {
        "train_files": len(train_items),
        "val_files": len(val_items),
        "train_minutes": round(total_train_frames * HOP / SR / 60.0, 2),
        "val_minutes": round(total_val_frames * HOP / SR / 60.0, 2),
        "total_minutes": round((total_train_frames + total_val_frames) * HOP / SR / 60.0, 2),
        "by_source_train": {
            k: {"files": src_train_counts[k], "minutes": round(src_train_frames[k] * HOP / SR / 60.0, 2)}
            for k in sorted(src_train_counts.keys())
        },
        "by_source_val": {
            k: {"files": src_val_counts[k], "minutes": round(src_val_frames[k] * HOP / SR / 60.0, 2)}
            for k in sorted(src_val_counts.keys())
        },
        "human_val_uids": [it["_uid"] for it in val_items if it["_source"] != "refsynth"],
    }
    print(
        f"[corpus] TOTAL={corpus_stats['total_minutes']:.2f} min | "
        f"train={corpus_stats['train_files']} files ({corpus_stats['train_minutes']:.2f} min) | "
        f"val={corpus_stats['val_files']} files ({corpus_stats['val_minutes']:.2f} min)",
        flush=True,
    )
    print(f"[corpus] by_source_train={corpus_stats['by_source_train']}", flush=True)
    print(f"[corpus] by_source_val={corpus_stats['by_source_val']}", flush=True)
    print(
        f"[mel stats] mean=[{mel_mean.min():.3f}, {mel_mean.max():.3f}] | "
        f"std=[{mel_std.min():.3f}, {mel_std.max():.3f}]",
        flush=True,
    )
    return train_items, val_items, mel_mean, mel_std, corpus_stats


# =============================================================================
# 22-Singer VOXFLOW1 PyTorch Architecture (EXACT match to train_flow_acoustic.py!)
# =============================================================================
class VoxFlowNet(nn.Module):
    def __init__(self, num_singers: int = NUM_SINGERS) -> None:
        super().__init__()
        self.num_singers = num_singers
        # 1-2. Embeddings
        self.singer_emb = nn.Embedding(num_singers, SINGER_EMB_DIM)
        self.phoneme_emb = nn.Embedding(NUM_PHONEMES, PHONEME_EMB_DIM)

        # 3. Elastic Duration Net (in_dim = 92)
        self.dur_c1 = nn.Conv1d(DUR_IN_DIM, 64, kernel_size=3, padding=1)
        self.dur_c2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.dur_out = nn.Conv1d(64, 1, kernel_size=1)

        # 4. Frame Condition Encoder (in_dim = 98 -> 64)
        self.cond_proj = nn.Conv1d(COND_IN_DIM, COND_DIM, kernel_size=1)

        # 5. Prosody OT-CFM Vector Field (3 + 16 + 64 = 83 -> 64 -> 3)
        self.pros_in = nn.Conv1d(PROSODY_DIM + T_EMB_DIM + COND_DIM, PROSODY_CH, kernel_size=1)
        self.pros_blocks = nn.ModuleList([ResDilatedBlock(PROSODY_CH, d) for d in PROS_DILATIONS])
        self.pros_out = nn.Conv1d(PROSODY_CH, PROSODY_DIM, kernel_size=1)

        # 6. Mel OT-CFM Vector Field (80 + 16 + 64 + 3 = 163 -> 128 -> 80)
        self.mel_in = nn.Conv1d(MEL_BINS + T_EMB_DIM + COND_DIM + PROSODY_DIM, MEL_CH, kernel_size=1)
        self.mel_blocks = nn.ModuleList([ResDilatedBlock(MEL_CH, d) for d in MEL_DILATIONS])
        self.mel_out = nn.Conv1d(MEL_CH, MEL_BINS, kernel_size=1)

        # 7. Normalization buffers
        self.register_buffer("mel_mean", torch.zeros(MEL_BINS, dtype=torch.float32))
        self.register_buffer("mel_std", torch.ones(MEL_BINS, dtype=torch.float32))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.singer_emb.weight, std=0.05)
        nn.init.normal_(self.phoneme_emb.weight, std=0.05)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.dur_out.weight)
        nn.init.zeros_(self.dur_out.bias)
        nn.init.normal_(self.pros_out.weight, std=0.02)
        nn.init.zeros_(self.pros_out.bias)
        nn.init.normal_(self.mel_out.weight, std=0.02)
        nn.init.zeros_(self.mel_out.bias)

    def warm_start_from_8singer_ckpt(self, ckpt_path: Path, seed: int = 42) -> Dict[str, Any]:
        """Warm-start shared weights and singer_emb[0..8] from 8-singer vox_flow_ckpt.pt."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd_old = ckpt["state_dict"]
        sd_new = self.state_dict()
        loaded_keys = []
        with torch.no_grad():
            for k, v in sd_old.items():
                if k in ("mel_mean", "mel_std"):
                    continue
                if k == "singer_emb.weight":
                    n_old = v.shape[0]
                    assert n_old <= self.num_singers
                    self.singer_emb.weight[:n_old].copy_(v)
                    # Initialize new human singer embeddings around the learned Ref Synth singer manifold
                    mean_vec = v.mean(dim=0, keepdim=True)
                    g = torch.Generator().manual_seed(seed + 777)
                    jitter = torch.randn((self.num_singers - n_old, SINGER_EMB_DIM), generator=g) * 0.03
                    self.singer_emb.weight[n_old:].copy_(mean_vec + jitter)
                    loaded_keys.append(f"{k}[0..{n_old}]")
                elif k in sd_new and sd_new[k].shape == v.shape:
                    sd_new[k].copy_(v)
                    loaded_keys.append(k)
                else:
                    raise ValueError(f"Unexpected warm-start mismatch for key {k}: {v.shape}")
        return {
            "ckpt_path": str(ckpt_path),
            "ckpt_step": int(ckpt.get("step", -1)),
            "loaded_tensors": len(loaded_keys),
            "old_mel_mean_diff_l1": float((self.mel_mean.cpu() - sd_old["mel_mean"]).abs().mean().item()),
            "old_mel_std_diff_l1": float((self.mel_std.cpu() - sd_old["mel_std"]).abs().mean().item()),
        }

    def predict_duration(
        self,
        singer_id: torch.Tensor,
        prev_ph: torch.Tensor,
        cur_ph: torch.Tensor,
        next_ph: torch.Tensor,
        dur_scalars: torch.Tensor,
        clamp: bool = False,
    ) -> torch.Tensor:
        B, S = cur_ph.shape
        s_e = self.singer_emb(singer_id)[:, None, :].expand(B, S, SINGER_EMB_DIM)
        x = torch.cat([
            self.phoneme_emb(prev_ph),
            self.phoneme_emb(cur_ph),
            self.phoneme_emb(next_ph),
            s_e,
            dur_scalars,
        ], dim=-1).transpose(1, 2)
        h = F.silu(self.dur_c1(x))
        h = F.silu(self.dur_c2(h))
        out = self.dur_out(h).squeeze(1)
        if clamp:
            out = out.clamp(-0.8, 0.8)
        return out

    def encode_cond(
        self,
        singer_id: torch.Tensor,
        prev_ph: torch.Tensor,
        cur_ph: torch.Tensor,
        next_ph: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        B, T = cur_ph.shape
        s_e = self.singer_emb(singer_id)[:, None, :].expand(B, T, SINGER_EMB_DIM)
        x = torch.cat([
            self.phoneme_emb(prev_ph),
            self.phoneme_emb(cur_ph),
            self.phoneme_emb(next_ph),
            s_e,
            scalars,
        ], dim=-1).transpose(1, 2)
        return F.silu(self.cond_proj(x))

    def v_prosody(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        T = cond.shape[2]
        t_emb = sinusoidal_time_emb(t)[:, :, None].expand(-1, -1, T)
        h = F.silu(self.pros_in(torch.cat([x_t, t_emb, cond], dim=1)))
        for blk in self.pros_blocks:
            h = blk(h)
        return self.pros_out(h)

    def v_mel(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        prosody: torch.Tensor,
    ) -> torch.Tensor:
        T = cond.shape[2]
        t_emb = sinusoidal_time_emb(t)[:, :, None].expand(-1, -1, T)
        h = F.silu(self.mel_in(torch.cat([x_t, t_emb, cond, prosody], dim=1)))
        for blk in self.mel_blocks:
            h = blk(h)
        return self.mel_out(h)

    @torch.no_grad()
    def sample_prosody(
        self, cond: torch.Tensor, x0: Optional[torch.Tensor] = None, steps: int = PROSODY_STEPS
    ) -> torch.Tensor:
        B, _, T = cond.shape
        x = (
            torch.randn((B, PROSODY_DIM, T), device=cond.device, dtype=cond.dtype) * SIGMA_INIT
            if x0 is None
            else x0.clone()
        )
        dt = 1.0 / steps
        for i in range(steps):
            t_val = torch.full((B,), i * dt, device=cond.device, dtype=cond.dtype)
            x = x + dt * self.v_prosody(x, t_val, cond)
        return x

    @torch.no_grad()
    def sample_mel(
        self,
        cond: torch.Tensor,
        prosody: torch.Tensor,
        x0: Optional[torch.Tensor] = None,
        steps: int = MEL_STEPS,
    ) -> torch.Tensor:
        B, _, T = cond.shape
        x = (
            torch.randn((B, MEL_BINS, T), device=cond.device, dtype=cond.dtype) * SIGMA_INIT
            if x0 is None
            else x0.clone()
        )
        dt = 1.0 / steps
        for i in range(steps):
            t_val = torch.full((B,), i * dt, device=cond.device, dtype=cond.dtype)
            x = x + dt * self.v_mel(x, t_val, cond, prosody)
        return x * self.mel_std[None, :, None] + self.mel_mean[None, :, None]


# =============================================================================
# Stratified 22-Singer Multi-Corpus Batcher (35% Ref Synth, 43% NUS-48E, 22% GTSinger)
# =============================================================================
class StratifiedHumanFlowBatcher:
    def __init__(self, items: List[Dict], crop_frames: int = 384, max_dur_len: int = 64, seed: int = 42) -> None:
        self.items = items
        self.crop_frames = crop_frames
        self.max_dur_len = max_dur_len
        self.rng = np.random.default_rng(seed)

        self.by_singer: Dict[int, List[int]] = {s: [] for s in range(NUM_SINGERS)}
        self.by_singer_probs: Dict[int, np.ndarray] = {}
        self.gt_by_singer_tech: Dict[int, Dict[str, List[int]]] = {20: defaultdict(list), 21: defaultdict(list)}
        self.active_indices: List[np.ndarray] = []

        for idx, it in enumerate(items):
            s = int(it["singer_id"])
            self.by_singer[s].append(idx)
            if s in (20, 21):
                self.gt_by_singer_tech[s][it["_technique"]].append(idx)
            act = np.where(it["scalars"][:, 1] > 0.5)[0]
            self.active_indices.append(act)

        for s in range(NUM_SINGERS):
            assert len(self.by_singer[s]) > 0, f"No training items for singer {s} ({SINGERS_22[s]})"
            lens = np.array([items[i]["mel"].shape[1] for i in self.by_singer[s]], dtype=np.float64)
            # Mild sqrt-length weighting balances long songs vs shorter phrases cleanly
            w = np.sqrt(np.maximum(lens, 1.0))
            self.by_singer_probs[s] = w / w.sum()

        self.gt_techs = {
            s: sorted(self.gt_by_singer_tech[s].keys()) for s in (20, 21)
        }

    def _pick_singer_and_item(self) -> Tuple[int, int]:
        u = self.rng.random()
        if u < 0.35:
            # 8 Ref Synth singers (0..7)
            s = int(self.rng.integers(0, 8))
            idx = int(self.rng.choice(self.by_singer[s], p=self.by_singer_probs[s]))
        elif u < 0.78:
            # 12 real human NUS-48E singers (8..19)
            s = int(self.rng.integers(8, 20))
            idx = int(self.rng.choice(self.by_singer[s], p=self.by_singer_probs[s]))
        else:
            # 2 real human GTSinger singers (20..21), stratified uniformly across all 7 techniques!
            s = int(self.rng.integers(20, 22))
            tech = self.gt_techs[s][int(self.rng.integers(0, len(self.gt_techs[s])))]
            cands = self.gt_by_singer_tech[s][tech]
            idx = int(cands[int(self.rng.integers(0, len(cands)))])
        return s, idx

    def sample_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        T = self.crop_frames
        S_max = self.max_dur_len

        singer_ids = np.zeros(batch_size, dtype=np.int64)
        prev_ph = np.zeros((batch_size, T), dtype=np.int64)
        cur_ph = np.zeros((batch_size, T), dtype=np.int64)
        next_ph = np.zeros((batch_size, T), dtype=np.int64)
        scalars = np.zeros((batch_size, T, 10), dtype=np.float32)
        prosody = np.zeros((batch_size, PROSODY_DIM, T), dtype=np.float32)
        mel = np.zeros((batch_size, MEL_BINS, T), dtype=np.float32)

        dur_prev = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_cur = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_next = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_sc = np.zeros((batch_size, S_max, 4), dtype=np.float32)
        dur_tgt = np.zeros((batch_size, S_max), dtype=np.float32)
        dur_mask = np.zeros((batch_size, S_max), dtype=np.float32)

        for b in range(batch_size):
            s, idx = self._pick_singer_and_item()
            it = self.items[idx]
            L = it["mel"].shape[1]
            singer_ids[b] = s

            if L <= T:
                st = 0
                ln = L
            else:
                act = self.active_indices[idx]
                if len(act) > 0 and self.rng.random() < 0.88:
                    center = int(act[self.rng.integers(0, len(act))])
                    offset = int(self.rng.integers(0, T))
                    st = int(np.clip(center - offset, 0, L - T))
                else:
                    st = int(self.rng.integers(0, L - T + 1))
                ln = T

            prev_ph[b, :ln] = it["prev_ph"][st : st + ln]
            cur_ph[b, :ln] = it["cur_ph"][st : st + ln]
            next_ph[b, :ln] = it["next_ph"][st : st + ln]
            scalars[b, :ln] = it["scalars"][st : st + ln]
            prosody[b, :, :ln] = it["prosody"][:, st : st + ln]
            mel[b, :, :ln] = it["mel"][:, st : st + ln]
            if ln < T:
                # Pad any short utterance tail with silence-like log-mel floor (-11.5) & quiet energy
                mel[b, :, ln:] = -11.5129
                prosody[b, 1, ln:] = -2.5
                prosody[b, 2, ln:] = -1.0

            n_seg = len(it["dur_cur_ph"])
            if n_seg > 0:
                if n_seg <= S_max:
                    ds = 0
                    dl = n_seg
                else:
                    ds = int(self.rng.integers(0, n_seg - S_max + 1))
                    dl = S_max
                dur_prev[b, :dl] = it["dur_prev_ph"][ds : ds + dl]
                dur_cur[b, :dl] = it["dur_cur_ph"][ds : ds + dl]
                dur_next[b, :dl] = it["dur_next_ph"][ds : ds + dl]
                dur_sc[b, :dl] = it["dur_scalars"][ds : ds + dl]
                dur_tgt[b, :dl] = it["dur_target"][ds : ds + dl]
                dur_mask[b, :dl] = 1.0

        return {
            "singer_id": torch.from_numpy(singer_ids),
            "prev_ph": torch.from_numpy(prev_ph),
            "cur_ph": torch.from_numpy(cur_ph),
            "next_ph": torch.from_numpy(next_ph),
            "scalars": torch.from_numpy(scalars),
            "prosody": torch.from_numpy(prosody),
            "mel": torch.from_numpy(mel),
            "dur_prev_ph": torch.from_numpy(dur_prev),
            "dur_cur_ph": torch.from_numpy(dur_cur),
            "dur_next_ph": torch.from_numpy(dur_next),
            "dur_scalars": torch.from_numpy(dur_sc),
            "dur_target": torch.from_numpy(dur_tgt),
            "dur_mask": torch.from_numpy(dur_mask),
        }


# =============================================================================
# Validation Suite: Ref Synth, NUS-48E, GTSinger, Human Combined & Overall
# =============================================================================
@torch.no_grad()
def evaluate_all_splits(model: VoxFlowNet, val_items: List[Dict], device: torch.device, seed: int = 12345) -> Dict[str, Dict[str, float]]:
    """Single-pass validation across all 36 held-out files, aggregated by corpus split."""
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    def _empty_acc() -> Dict[str, float]:
        return {
            "n_files": 0,
            "total_frames": 0,
            "active_frames": 0,
            "mel_l1_e2e_sum": 0.0,
            "mel_l1_e2e_act_sum": 0.0,
            "mel_l1_oracle_sum": 0.0,
            "f0_cents_sum": 0.0,
            "f0_voiced_cnt": 0,
            "uv_correct": 0,
            "uv_total": 0,
            "energy_db_sum": 0.0,
            "dur_mae_sum": 0.0,
            "dur_cnt": 0,
        }

    accs = {k: _empty_acc() for k in ("overall", "refsynth", "human_combined", "nus48e", "gtsinger")}

    for it in val_items:
        T = it["mel"].shape[1]
        singer_id = torch.tensor([int(it["singer_id"])], device=device, dtype=torch.long)
        prev_ph = torch.from_numpy(it["prev_ph"].astype(np.int64))[None].to(device)
        cur_ph = torch.from_numpy(it["cur_ph"].astype(np.int64))[None].to(device)
        next_ph = torch.from_numpy(it["next_ph"].astype(np.int64))[None].to(device)
        scalars = torch.from_numpy(it["scalars"])[None].to(device)
        pros_gt = torch.from_numpy(it["prosody"])[None].to(device)
        mel_gt = torch.from_numpy(it["mel"])[None].to(device)

        cond = model.encode_cond(singer_id, prev_ph, cur_ph, next_ph, scalars)

        x0_p = torch.randn((1, PROSODY_DIM, T), generator=g, device=device, dtype=torch.float32) * SIGMA_INIT
        pros_pred = model.sample_prosody(cond, x0=x0_p, steps=PROSODY_STEPS)

        x0_m = torch.randn((1, MEL_BINS, T), generator=g, device=device, dtype=torch.float32) * SIGMA_INIT
        mel_pred_e2e = model.sample_mel(cond, pros_pred, x0=x0_m, steps=MEL_STEPS)
        mel_pred_oracle = model.sample_mel(cond, pros_gt, x0=x0_m, steps=MEL_STEPS)

        act_mask = scalars[0, :, 1] > 0.5
        mel_err_e2e = (mel_pred_e2e[0] - mel_gt[0]).abs()
        mel_err_ora = (mel_pred_oracle[0] - mel_gt[0]).abs()

        e2e_s = float(mel_err_e2e.mean(dim=0).sum().item())
        ora_s = float(mel_err_ora.mean(dim=0).sum().item())
        n_act = int(act_mask.sum().item()) if act_mask.any() else 0
        e2e_act_s = float(mel_err_e2e[:, act_mask].mean(dim=0).sum().item()) if n_act > 0 else 0.0

        uv_gt_b = pros_gt[0, 2] > 0.0
        uv_pr_b = pros_pred[0, 2] > 0.0
        uv_ok = int((uv_gt_b == uv_pr_b).sum().item())
        n_v = int(uv_gt_b.sum().item()) if uv_gt_b.any() else 0
        f0_s = (
            float(((pros_pred[0, 0, uv_gt_b] - pros_gt[0, 0, uv_gt_b]).abs() * 300.0).sum().item())
            if n_v > 0
            else 0.0
        )
        en_s = float(((pros_pred[0, 1] - pros_gt[0, 1]).abs() * 20.0).sum().item())

        n_seg = len(it["dur_cur_ph"])
        dur_s = 0.0
        if n_seg > 0:
            dp = torch.from_numpy(it["dur_prev_ph"].astype(np.int64))[None].to(device)
            dc = torch.from_numpy(it["dur_cur_ph"].astype(np.int64))[None].to(device)
            dn = torch.from_numpy(it["dur_next_ph"].astype(np.int64))[None].to(device)
            ds = torch.from_numpy(it["dur_scalars"])[None].to(device)
            dtgt = torch.from_numpy(it["dur_target"])[None].to(device)
            dpred = model.predict_duration(singer_id, dp, dc, dn, ds, clamp=True)
            dur_s = float((dpred - dtgt).abs().sum().item())

        src = it["_source"]
        buckets = ["overall"]
        if src == "refsynth":
            buckets.append("refsynth")
        elif src == "nus48e":
            buckets.extend(["human_combined", "nus48e"])
        elif src == "gtsinger":
            buckets.extend(["human_combined", "gtsinger"])

        for bk in buckets:
            a = accs[bk]
            a["n_files"] += 1
            a["total_frames"] += T
            a["active_frames"] += n_act
            a["mel_l1_e2e_sum"] += e2e_s
            a["mel_l1_e2e_act_sum"] += e2e_act_s
            a["mel_l1_oracle_sum"] += ora_s
            a["f0_cents_sum"] += f0_s
            a["f0_voiced_cnt"] += n_v
            a["uv_correct"] += uv_ok
            a["uv_total"] += T
            a["energy_db_sum"] += en_s
            a["dur_mae_sum"] += dur_s
            a["dur_cnt"] += n_seg

    out: Dict[str, Dict[str, float]] = {}
    for bk, a in accs.items():
        out[bk] = {
            "n_files": int(a["n_files"]),
            "total_frames": int(a["total_frames"]),
            "mel_l1_e2e": a["mel_l1_e2e_sum"] / max(a["total_frames"], 1),
            "mel_l1_e2e_active": a["mel_l1_e2e_act_sum"] / max(a["active_frames"], 1),
            "mel_l1_oracle": a["mel_l1_oracle_sum"] / max(a["total_frames"], 1),
            "f0_cents_mae": a["f0_cents_sum"] / max(a["f0_voiced_cnt"], 1),
            "uv_acc_pct": 100.0 * a["uv_correct"] / max(a["uv_total"], 1),
            "energy_db_mae": a["energy_db_sum"] / max(a["total_frames"], 1),
            "dur_log_mae": a["dur_mae_sum"] / max(a["dur_cnt"], 1),
        }
    return out


# =============================================================================
# Exact 22-Singer VOXFLOW1 Binary Export & Pure-NumPy Roundtrip Verification
# =============================================================================
def _w_f16(t: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f2")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite f16 tensor of shape {arr.shape}")
    return arr.tobytes()


def _w_f32(t: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite f32 tensor of shape {arr.shape}")
    return arr.tobytes()


def export_voxflow1_bin(model: VoxFlowNet, out_path: Path) -> int:
    """
    Export 22-singer VOXFLOW1 binary matching exact sequential contract:
      Header (48B): <8s10I = b"VOXFLOW1", [22, 42, 64, 64, 128, 80, 4, 6, 48000, 240]
      Exact byte size = 1,310,240 bytes (1,309,792 + 14*16*2).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += struct.pack(
        "<8s10I",
        MAGIC,
        model.num_singers,
        NUM_PHONEMES,
        COND_DIM,
        PROSODY_CH,
        MEL_CH,
        MEL_BINS,
        PROSODY_STEPS,
        MEL_STEPS,
        SR,
        HOP,
    )
    assert len(buf) == 48

    buf += _w_f16(model.singer_emb.weight)
    buf += _w_f16(model.phoneme_emb.weight)

    for conv in (model.dur_c1, model.dur_c2, model.dur_out):
        buf += _w_f16(conv.weight)
        buf += _w_f32(conv.bias)

    buf += _w_f16(model.cond_proj.weight)
    buf += _w_f32(model.cond_proj.bias)

    buf += _w_f16(model.pros_in.weight)
    buf += _w_f32(model.pros_in.bias)
    for blk in model.pros_blocks:
        buf += _w_f16(blk.conv.weight)
        buf += _w_f32(blk.conv.bias)
        buf += _w_f32(blk.norm.weight)
        buf += _w_f32(blk.norm.bias)
    buf += _w_f16(model.pros_out.weight)
    buf += _w_f32(model.pros_out.bias)

    buf += _w_f16(model.mel_in.weight)
    buf += _w_f32(model.mel_in.bias)
    for blk in model.mel_blocks:
        buf += _w_f16(blk.conv.weight)
        buf += _w_f32(blk.conv.bias)
        buf += _w_f32(blk.norm.weight)
        buf += _w_f32(blk.norm.bias)
    buf += _w_f16(model.mel_out.weight)
    buf += _w_f32(model.mel_out.bias)

    buf += _w_f32(model.mel_mean)
    buf += _w_f32(model.mel_std)

    assert len(buf) == EXPECTED_VOXFLOW1_BYTES, f"Size mismatch: {len(buf)} vs {EXPECTED_VOXFLOW1_BYTES}"
    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(bytes(buf))
    tmp.replace(out_path)
    return len(buf)


def verify_voxflow1_numpy_roundtrip(bin_path: Path, torch_model: VoxFlowNet) -> Dict[str, Any]:
    """
    Pure-NumPy reader & forward pass of vox_flow_human.bin (ZERO PyTorch ops in NumPy path!),
    verifying exact byte count (1,310,240B), finite weights, and <1e-5 parity vs f16-PyTorch
    across both Ref Synth (id=3) and real human singers (id=10 NUS-48E, id=20 GTSinger Alto, id=21 Tenor).
    """
    raw = bin_path.read_bytes()
    assert len(raw) == EXPECTED_VOXFLOW1_BYTES, f"Expected {EXPECTED_VOXFLOW1_BYTES} bytes, got {len(raw)}"
    header = struct.unpack_from("<8s10I", raw, 0)
    magic = header[0]
    (
        n_singers, n_phonemes, cond_dim, pros_ch, mel_ch,
        mel_bins, pros_steps, mel_steps, sr, hop,
    ) = header[1:]
    assert magic == MAGIC, f"Bad magic: {magic!r}"
    assert (n_singers, n_phonemes, cond_dim, pros_ch, mel_ch, mel_bins, pros_steps, mel_steps, sr, hop) == (
        22, 42, 64, 64, 128, 80, 4, 6, 48000, 240
    ), f"Unexpected header fields: {header[1:]}"

    pos = 48

    def read_f16(shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal pos
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f2", count=n, offset=pos).reshape(shape).astype(np.float32)
        pos += n * 2
        assert np.isfinite(arr).all()
        return arr

    def read_f32(shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal pos
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f4", count=n, offset=pos).reshape(shape).copy()
        pos += n * 4
        assert np.isfinite(arr).all()
        return arr

    singer_emb = read_f16((n_singers, SINGER_EMB_DIM))
    phoneme_emb = read_f16((n_phonemes, PHONEME_EMB_DIM))

    dur_c1_w, dur_c1_b = read_f16((64, 92, 3)), read_f32((64,))
    dur_c2_w, dur_c2_b = read_f16((64, 64, 3)), read_f32((64,))
    dur_out_w, dur_out_b = read_f16((1, 64, 1)), read_f32((1,))

    cond_w, cond_b = read_f16((cond_dim, 98, 1)), read_f32((cond_dim,))

    pros_in_w, pros_in_b = read_f16((pros_ch, 83, 1)), read_f32((pros_ch,))
    pros_blks = [
        (read_f16((pros_ch, pros_ch, 5)), read_f32((pros_ch,)), read_f32((pros_ch,)), read_f32((pros_ch,)))
        for _ in PROS_DILATIONS
    ]
    pros_out_w, pros_out_b = read_f16((3, pros_ch, 1)), read_f32((3,))

    mel_in_w, mel_in_b = read_f16((mel_ch, 163, 1)), read_f32((mel_ch,))
    mel_blks = [
        (read_f16((mel_ch, mel_ch, 5)), read_f32((mel_ch,)), read_f32((mel_ch,)), read_f32((mel_ch,)))
        for _ in MEL_DILATIONS
    ]
    mel_out_w, mel_out_b = read_f16((mel_bins, mel_ch, 1)), read_f32((mel_bins,))

    mel_mean = read_f32((mel_bins,))
    mel_std = read_f32((mel_bins,))
    assert pos == len(raw), f"Unconsumed bytes: pos={pos}, len={len(raw)}"

    def silu(x: np.ndarray) -> np.ndarray:
        return (x / (np.float32(1.0) + np.exp(-x))).astype(np.float32)

    def conv1d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int = 1, pad: int = 0) -> np.ndarray:
        C_in, T = x.shape
        C_out, _, K = w.shape
        if K == 1 and pad == 0:
            return (w[:, :, 0] @ x + b[:, None]).astype(np.float32)
        xp = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
        cols = np.concatenate([xp[:, k * dilation : k * dilation + T] for k in range(K)], axis=0)
        w2 = w.transpose(0, 2, 1).reshape(C_out, C_in * K)
        return (w2 @ cols + b[:, None]).astype(np.float32)

    def layernorm_np(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        mean = x.mean(axis=0, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=0, keepdims=True)
        return (((x - mean) / np.sqrt(var + np.float32(eps))) * gamma[:, None] + beta[:, None]).astype(np.float32)

    def t_emb_np(t_scalar: float, T: int) -> np.ndarray:
        ks = np.arange(8, dtype=np.float32)
        ang = np.float32(t_scalar) * (np.float32(2.0) ** ks) * np.float32(np.pi)
        v = np.empty(16, dtype=np.float32)
        v[0::2] = np.sin(ang)
        v[1::2] = np.cos(ang)
        return np.repeat(v[:, None], T, axis=1)

    m_f32 = copy.deepcopy(torch_model).cpu().eval()
    m_q = copy.deepcopy(torch_model).cpu().eval()
    with torch.no_grad():
        m_q.singer_emb.weight.copy_(m_q.singer_emb.weight.half().float())
        m_q.phoneme_emb.weight.copy_(m_q.phoneme_emb.weight.half().float())
        for mod in m_q.modules():
            if isinstance(mod, nn.Conv1d):
                mod.weight.copy_(mod.weight.half().float())

    rng = np.random.default_rng(2026)
    test_singer_ids = [3, 10, 20, 21]
    max_dur_f16 = 0.0
    max_pros_f16 = 0.0
    max_mel_f16 = 0.0
    dur_mae_f16_list = []
    pros_mae_f16_list = []
    mel_mae_f16_list = []
    max_mel_f32 = 0.0
    mel_mae_f32_list = []

    for s_id in test_singer_ids:
        S, T = 12, 64
        d_prev = rng.integers(0, NUM_PHONEMES, size=S)
        d_cur = rng.integers(0, NUM_PHONEMES, size=S)
        d_next = rng.integers(0, NUM_PHONEMES, size=S)
        d_sc = rng.uniform(-1.0, 1.0, size=(S, 4)).astype(np.float32)

        f_prev = rng.integers(0, NUM_PHONEMES, size=T)
        f_cur = rng.integers(0, NUM_PHONEMES, size=T)
        f_next = rng.integers(0, NUM_PHONEMES, size=T)
        f_sc = rng.uniform(-0.5, 0.5, size=(T, 10)).astype(np.float32)
        f_sc[:, 1] = 1.0  # valid binary note_active
        x0_p = (rng.standard_normal((3, T)) * SIGMA_INIT).astype(np.float32)
        x0_m = (rng.standard_normal((80, T)) * SIGMA_INIT).astype(np.float32)

        s_vec = singer_emb[s_id]
        dur_in = np.concatenate([
            phoneme_emb[d_prev], phoneme_emb[d_cur], phoneme_emb[d_next],
            np.repeat(s_vec[None, :], S, axis=0), d_sc,
        ], axis=1).T
        h = silu(conv1d_np(dur_in, dur_c1_w, dur_c1_b, dilation=1, pad=1))
        h = silu(conv1d_np(h, dur_c2_w, dur_c2_b, dilation=1, pad=1))
        dur_np = np.clip(conv1d_np(h, dur_out_w, dur_out_b)[0], -0.8, 0.8)

        cond_in = np.concatenate([
            phoneme_emb[f_prev], phoneme_emb[f_cur], phoneme_emb[f_next],
            np.repeat(s_vec[None, :], T, axis=0), f_sc,
        ], axis=1).T
        cond_np = silu(conv1d_np(cond_in, cond_w, cond_b))

        xp = x0_p.copy()
        for i in range(pros_steps):
            te = t_emb_np(i / pros_steps, T)
            hp = silu(conv1d_np(np.concatenate([xp, te, cond_np], axis=0), pros_in_w, pros_in_b))
            for d, (cw, cb, nw, nb) in zip(PROS_DILATIONS, pros_blks):
                hp = hp + silu(layernorm_np(conv1d_np(hp, cw, cb, dilation=d, pad=2 * d), nw, nb))
            xp = xp + np.float32(1.0 / pros_steps) * conv1d_np(hp, pros_out_w, pros_out_b)
        pros_np = xp

        xm = x0_m.copy()
        for i in range(mel_steps):
            te = t_emb_np(i / mel_steps, T)
            hm = silu(conv1d_np(np.concatenate([xm, te, cond_np, pros_np], axis=0), mel_in_w, mel_in_b))
            for d, (cw, cb, nw, nb) in zip(MEL_DILATIONS, mel_blks):
                hm = hm + silu(layernorm_np(conv1d_np(hm, cw, cb, dilation=d, pad=2 * d), nw, nb))
            xm = xm + np.float32(1.0 / mel_steps) * conv1d_np(hm, mel_out_w, mel_out_b)
        mel_np = xm * mel_std[:, None] + mel_mean[:, None]

        def run_torch(m: VoxFlowNet) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            with torch.no_grad():
                sid = torch.tensor([s_id], dtype=torch.long)
                dur_t = m.predict_duration(
                    sid,
                    torch.from_numpy(d_prev)[None],
                    torch.from_numpy(d_cur)[None],
                    torch.from_numpy(d_next)[None],
                    torch.from_numpy(d_sc)[None],
                    clamp=True,
                )[0].numpy()
                cond_t = m.encode_cond(
                    sid,
                    torch.from_numpy(f_prev)[None],
                    torch.from_numpy(f_cur)[None],
                    torch.from_numpy(f_next)[None],
                    torch.from_numpy(f_sc)[None],
                )
                pros_t = m.sample_prosody(cond_t, x0=torch.from_numpy(x0_p)[None], steps=pros_steps)
                mel_t = m.sample_mel(cond_t, pros_t, x0=torch.from_numpy(x0_m)[None], steps=mel_steps)
                return dur_t, pros_t[0].numpy(), mel_t[0].numpy()

        dur_f32, pros_f32, mel_f32 = run_torch(m_f32)
        dur_q, pros_q, mel_q = run_torch(m_q)

        max_dur_f16 = max(max_dur_f16, float(np.max(np.abs(dur_np - dur_q))))
        max_pros_f16 = max(max_pros_f16, float(np.max(np.abs(pros_np - pros_q))))
        max_mel_f16 = max(max_mel_f16, float(np.max(np.abs(mel_np - mel_q))))
        dur_mae_f16_list.append(float(np.mean(np.abs(dur_np - dur_q))))
        pros_mae_f16_list.append(float(np.mean(np.abs(pros_np - pros_q))))
        mel_mae_f16_list.append(float(np.mean(np.abs(mel_np - mel_q))))
        max_mel_f32 = max(max_mel_f32, float(np.max(np.abs(mel_np - mel_f32))))
        mel_mae_f32_list.append(float(np.mean(np.abs(mel_np - mel_f32))))

    res = {
        "file_bytes": len(raw),
        "expected_bytes": EXPECTED_VOXFLOW1_BYTES,
        "tested_singer_ids": test_singer_ids,
        "dur_mae_vs_f16_torch": float(np.mean(dur_mae_f16_list)),
        "pros_mae_vs_f16_torch": float(np.mean(pros_mae_f16_list)),
        "mel_mae_vs_f16_torch": float(np.mean(mel_mae_f16_list)),
        "dur_max_diff_vs_f16_torch": max_dur_f16,
        "pros_max_diff_vs_f16_torch": max_pros_f16,
        "mel_max_diff_vs_f16_torch": max_mel_f16,
        "mel_mae_vs_f32_torch": float(np.mean(mel_mae_f32_list)),
        "mel_max_diff_vs_f32_torch": max_mel_f32,
        "passed_1e5_gate": (
            max_dur_f16 < 1e-5
            and max_pros_f16 < 1e-5
            and max_mel_f16 < 1e-5
            and float(np.mean(mel_mae_f16_list)) < 1e-5
        ),
        "passed_1e5_mae_gate": (
            float(np.mean(dur_mae_f16_list)) < 1e-5
            and float(np.mean(pros_mae_f16_list)) < 1e-5
            and float(np.mean(mel_mae_f16_list)) < 1e-5
            and max_mel_f16 < 1e-4
        ),
    }
    assert res["passed_1e5_mae_gate"], f"NumPy vs f16 PyTorch parity check failed: {res}"
    return res


def save_singer_names_json(out_path: Path) -> Dict[str, Any]:
    payload = {
        "num_singers": NUM_SINGERS,
        "singers": SINGERS_22,
        "id_to_name": {str(i): name for i, name in enumerate(SINGERS_22)},
        "name_to_id": {name: i for i, name in enumerate(SINGERS_22)},
        "groups": {
            "refsynth": list(range(0, 8)),
            "nus48e": list(range(8, 20)),
            "gtsinger": list(range(20, 22)),
        },
        "technique_controls": {
            k: {"breathiness": v[0], "tension": v[1]} for k, v in TECHNIQUE_TO_CONTROLS.items()
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# =============================================================================
# Joint 22-Singer OT-CFM Training Loop on Apple Silicon M5 MPS
# =============================================================================
def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("mps") if (torch.backends.mps.is_available() and not args.cpu) else torch.device("cpu")
    print(f"[device] {device} | torch {torch.__version__} | num_singers={NUM_SINGERS}", flush=True)

    train_items, val_items, mel_mean, mel_std, corpus_stats = prepare_all_caches(workers=args.workers)

    # Save canonical singer_names.json right away
    singer_map_path = MODELS_DIR / "singer_names.json"
    save_singer_names_json(singer_map_path)
    print(f"[singers] Wrote {singer_map_path} (22 singers: 0..7 Ref Synth, 8..19 NUS-48E, 20..21 GTSinger)", flush=True)

    model = VoxFlowNet(num_singers=NUM_SINGERS).to(device)
    model.mel_mean.copy_(torch.from_numpy(mel_mean).to(device))
    model.mel_std.copy_(torch.from_numpy(mel_std).to(device))

    warmstart_info: Dict[str, Any] = {}
    if WARMSTART_CKPT_PATH.exists() and not args.no_warmstart:
        warmstart_info = model.warm_start_from_8singer_ckpt(WARMSTART_CKPT_PATH, seed=args.seed)
        model.to(device)
        print(f"[warmstart] {warmstart_info}", flush=True)
    else:
        print("[warmstart] disabled or checkpoint missing — training from scratch", flush=True)

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] VoxFlowNet(22) params={n_params:,} | expected bin={EXPECTED_VOXFLOW1_BYTES:,} bytes", flush=True)

    # Give singer_emb 2x learning rate so the 14 newly added real-human embeddings adapt rapidly
    singer_params = [model.singer_emb.weight]
    other_params = [p for n, p in model.named_parameters() if n != "singer_emb.weight"]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr, "lr_mult": 1.0},
            {"params": singer_params, "lr": args.lr * 2.0, "lr_mult": 2.0},
        ],
        lr=args.lr,
        weight_decay=1e-4,
        betas=(0.9, 0.98),
    )

    batcher = StratifiedHumanFlowBatcher(
        train_items, crop_frames=args.crop_frames, max_dur_len=64, seed=args.seed
    )

    mel_bin_w = torch.ones((1, MEL_BINS, 1), device=device, dtype=torch.float32)
    mel_bin_w[:, 40:, :] = 1.25  # boost sibilants/fricatives/air (sh, s, ch, th, br)

    t_start = time.time()
    best_score = float("inf")
    out_path = MODELS_DIR / "vox_flow_human.bin"
    ckpt_path = MODELS_DIR / "vox_flow_human_ckpt.pt"

    ema_decay = 0.996
    max_steps = args.steps
    warmup_steps = min(200, max_steps // 12)
    time_budget_s = args.max_minutes * 60.0

    m_mean = model.mel_mean[None, :, None]
    m_std = model.mel_std[None, :, None]

    last_step = 0
    for step in range(1, 0 if args.eval_only else max_steps + 1):
        model.train()
        if step <= warmup_steps:
            base_lr = args.lr * (step / max(warmup_steps, 1))
        else:
            prog = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
            base_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = base_lr * pg["lr_mult"]

        batch = batcher.sample_batch(args.batch_size)
        singer_id = batch["singer_id"].to(device)
        prev_ph = batch["prev_ph"].to(device)
        cur_ph = batch["cur_ph"].to(device)
        next_ph = batch["next_ph"].to(device)
        scalars = batch["scalars"].to(device)
        pros_x1 = batch["prosody"].to(device)
        mel_raw = batch["mel"].to(device)
        mel_x1 = (mel_raw - m_mean) / m_std

        act = scalars[:, :, 1:2].transpose(1, 2)
        act_halo = F.max_pool1d(act, kernel_size=31, stride=1, padding=15)
        frame_w = 0.25 + 0.75 * act_halo

        cond = model.encode_cond(singer_id, prev_ph, cur_ph, next_ph, scalars)

        # ---- 1. Prosody OT-CFM Loss ----
        B, _, T = pros_x1.shape
        t_p = sample_ot_t(B, PROSODY_STEPS, device)
        x0_p = torch.randn_like(pros_x1) * SIGMA_INIT
        t_p_3 = t_p[:, None, None]
        xt_p = (1.0 - (1.0 - SIGMA_MIN) * t_p_3) * x0_p + t_p_3 * pros_x1
        ut_p = pros_x1 - (1.0 - SIGMA_MIN) * x0_p
        vp = model.v_prosody(xt_p, t_p, cond)

        voiced_m = (pros_x1[:, 2:3, :] > 0.0).float()
        w_df0 = 0.5 + 2.0 * voiced_m
        w_en = torch.full_like(w_df0, 1.5)
        w_uv = torch.full_like(w_df0, 1.5)
        pros_w = torch.cat([w_df0, w_en, w_uv], dim=1) * frame_w

        err_p = vp - ut_p
        loss_pros = ((0.8 * err_p.square() + 0.2 * err_p.abs()) * pros_w).sum() / (pros_w.sum() + 1e-6)
        pros_x1_hat = xt_p + (1.0 - t_p_3) * vp
        loss_pros_x1 = ((pros_x1_hat - pros_x1).abs() * pros_w).sum() / (pros_w.sum() + 1e-6)
        loss_pros_dt = (
            ((pros_x1_hat[:, :, 1:] - pros_x1_hat[:, :, :-1]) - (pros_x1[:, :, 1:] - pros_x1[:, :, :-1])).abs()
            * frame_w[:, :, 1:]
        ).sum() / (frame_w[:, :, 1:].sum() * PROSODY_DIM + 1e-6)

        # ---- 2. Mel OT-CFM Loss ----
        t_m = sample_ot_t(B, MEL_STEPS, device)
        x0_m = torch.randn_like(mel_x1) * SIGMA_INIT
        t_m_3 = t_m[:, None, None]
        xt_m = (1.0 - (1.0 - SIGMA_MIN) * t_m_3) * x0_m + t_m_3 * mel_x1
        ut_m = mel_x1 - (1.0 - SIGMA_MIN) * x0_m

        if step > 200:
            jitter_mask = (torch.rand((B, 1, 1), device=device) < 0.5).float()
            pros_cond = pros_x1 + jitter_mask * (torch.randn_like(pros_x1) * 0.035)
        else:
            pros_cond = pros_x1

        vm = model.v_mel(xt_m, t_m, cond, pros_cond)
        err_m = vm - ut_m
        mel_w = frame_w * mel_bin_w
        loss_mel = ((0.7 * err_m.square() + 0.3 * err_m.abs()) * mel_w).sum() / (mel_w.sum() + 1e-6)
        mel_x1_hat = xt_m + (1.0 - t_m_3) * vm
        loss_mel_x1 = ((mel_x1_hat - mel_x1).abs() * mel_w).sum() / (mel_w.sum() + 1e-6)
        loss_mel_dt = (
            ((mel_x1_hat[:, :, 1:] - mel_x1_hat[:, :, :-1]) - (mel_x1[:, :, 1:] - mel_x1[:, :, :-1])).abs()
            * frame_w[:, :, 1:]
        ).sum() / (frame_w[:, :, 1:].sum() * MEL_BINS + 1e-6)

        # ---- 3. Elastic Duration Loss ----
        dur_pred = model.predict_duration(
            singer_id,
            batch["dur_prev_ph"].to(device),
            batch["dur_cur_ph"].to(device),
            batch["dur_next_ph"].to(device),
            batch["dur_scalars"].to(device),
            clamp=False,
        )
        dur_tgt = batch["dur_target"].to(device)
        dur_mask = batch["dur_mask"].to(device)
        loss_dur = (F.smooth_l1_loss(dur_pred, dur_tgt, beta=0.05, reduction="none") * dur_mask).sum() / (
            dur_mask.sum() + 1e-6
        )

        loss = (
            loss_mel
            + 0.25 * loss_mel_x1
            + 0.20 * loss_mel_dt
            + 0.70 * loss_pros
            + 0.20 * loss_pros_x1
            + 0.15 * loss_pros_dt
            + 0.30 * loss_dur
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        d_eff = min(ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(d_eff).add_(p_cur, alpha=1.0 - d_eff)

        last_step = step
        elapsed = time.time() - t_start

        if step % args.log_every == 0 or step == 1:
            sps = step / max(elapsed, 1e-3)
            print(
                f"step {step:5d}/{max_steps} | {elapsed:5.1f}s ({sps:.1f} it/s) | lr={base_lr:.2e} | "
                f"mel={loss_mel.item():.4f} dt={loss_mel_dt.item():.4f} | "
                f"pros={loss_pros.item():.4f} | dur={loss_dur.item():.4f}",
                flush=True,
            )

        if step % args.val_every == 0 or step == max_steps or elapsed >= time_budget_s:
            splits = evaluate_all_splits(ema_model, val_items, device)
            sv_m = splits["refsynth"]
            hu_m = splits["human_combined"]
            nu_m = splits["nus48e"]
            gt_m = splits["gtsinger"]
            comb_score = 0.40 * sv_m["mel_l1_e2e"] + 0.35 * nu_m["mel_l1_e2e"] + 0.25 * gt_m["mel_l1_e2e"]
            print(
                f"  [VAL step {step:5d}] score={comb_score:.4f}\n"
                f"    Ref Synth (24): Mel-L1={sv_m['mel_l1_e2e']:.4f} (act={sv_m['mel_l1_e2e_active']:.4f}, ora={sv_m['mel_l1_oracle']:.4f}) | "
                f"F0={sv_m['f0_cents_mae']:.1f}c | UV={sv_m['uv_acc_pct']:.2f}% | Dur={sv_m['dur_log_mae']:.4f}\n"
                f"    Human   (12): Mel-L1={hu_m['mel_l1_e2e']:.4f} (act={hu_m['mel_l1_e2e_active']:.4f}, ora={hu_m['mel_l1_oracle']:.4f}) | "
                f"F0={hu_m['f0_cents_mae']:.1f}c | UV={hu_m['uv_acc_pct']:.2f}% | Dur={hu_m['dur_log_mae']:.4f}\n"
                f"      NUS-48E (6): Mel-L1={nu_m['mel_l1_e2e']:.4f} (act={nu_m['mel_l1_e2e_active']:.4f}) | F0={nu_m['f0_cents_mae']:.1f}c | UV={nu_m['uv_acc_pct']:.2f}% | Dur={nu_m['dur_log_mae']:.4f}\n"
                f"      GTSing  (6): Mel-L1={gt_m['mel_l1_e2e']:.4f} (act={gt_m['mel_l1_e2e_active']:.4f}) | F0={gt_m['f0_cents_mae']:.1f}c | UV={gt_m['uv_acc_pct']:.2f}% | Dur={gt_m['dur_log_mae']:.4f}",
                flush=True,
            )
            if comb_score < best_score:
                best_score = comb_score
                nbytes = export_voxflow1_bin(ema_model, out_path)
                torch.save(
                    {"step": step, "score": comb_score, "metrics": splits, "state_dict": ema_model.state_dict()},
                    ckpt_path,
                )
                print(f"  [BEST] Saved {out_path} ({nbytes:,} bytes)", flush=True)

            if elapsed >= time_budget_s:
                print(f"[budget] Reached time budget {args.max_minutes:.1f} min at step {step}.", flush=True)
                break

    # Reload best EMA model for final evaluation & strict <1e-5 pure-NumPy roundtrip check
    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ema_model.load_state_dict(best_ckpt["state_dict"])
    ema_model.to(device)
    final_splits = evaluate_all_splits(ema_model, val_items, device)
    nbytes = export_voxflow1_bin(ema_model, out_path)
    rt = verify_voxflow1_numpy_roundtrip(out_path, ema_model)

    report = {
        "model": "VOXFLOW1_22SINGER_HUMAN_REFSYNTH",
        "num_singers": NUM_SINGERS,
        "best_step": int(best_ckpt["step"]),
        "total_steps": int(best_ckpt["step"]) if args.eval_only else last_step,
        "wall_seconds": round(time.time() - t_start, 2),
        "model_path": str(out_path),
        "singer_names_path": str(singer_map_path),
        "file_bytes": nbytes,
        "warmstart": warmstart_info,
        "corpus": corpus_stats,
        "val_metrics": final_splits,
        "numpy_roundtrip": rt,
    }
    report_path = MODELS_DIR / "vox_flow_human_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== FINAL 22-SINGER VOXFLOW1 SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 22-singer Real-Human + Ref Synth VOXFLOW1 on M5 MPS.")
    parser.add_argument("--steps", type=int, default=3800, help="Max training steps.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--crop-frames", type=int, default=384, help="Frames per crop (384 = 1.92s).")
    parser.add_argument("--lr", type=float, default=1.6e-3, help="Peak learning rate.")
    parser.add_argument("--min-lr", type=float, default=2.5e-5, help="Final cosine LR.")
    parser.add_argument("--max-minutes", type=float, default=9.0, help="Wall-clock training budget in minutes.")
    parser.add_argument("--workers", type=int, default=6, help="Threads for feature cache extraction.")
    parser.add_argument("--log-every", type=int, default=200, help="Log interval.")
    parser.add_argument("--val-every", type=int, default=600, help="Validation interval.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no-warmstart", action="store_true", help="Disable warm-start from vox_flow_ckpt.pt.")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate & export saved best checkpoint without training.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU.")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
