#!/usr/bin/env python3
"""
Expand Ursula's VOXFLOW2 Conformer Acoustic & Prosody Model from 22 -> 29 Singers on M5 MPS.

Adds all 7 preprocessed Custom character voices (IDs 22..28):
  22: custom_anyone   (EN, warm deep baritone/tenor)
  23: custom_silence  (EN, crisp bright pop female / SH-S-CH sibilance specialist)
  24: custom_want     (EN, expressive dynamic indie vocal)
  25: custom_hereboy  (EN, intimate clear alto/mezzo)
  26: custom_mystic   (EN, resonant theatrical low-mid character)
  27: custom_weekend  (SV, crisp Swedish modern pop vocal)
  28: custom_snalla   (SV, expressive Swedish airy soprano/mezzo)

Strict Isolation:
  - Reads read-only from /Users/xmacbookm5/Projects/vox/neural/nsf_flow/{models,cache,cache_human,cache_custom}
  - Writes ONLY inside /Users/xmacbookm5/Projects/ursula/models/:
      - ursula_flow2_29.bin         (exact VOXFLOW2 FP16 binary, n_singers=29)
      - ursula_flow2_29_best.pt     (PyTorch checkpoint with EMA weights & metrics)
      - ursula_flow2_29_report.json (detailed baseline vs 29-singer held-out report)
      - voices.json                 (29-singer voicebank catalog metadata)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

import numpy as np
import torch
import torch.nn as nn

URSULA_PY_DIR = Path(__file__).resolve().parent
URSULA_ROOT = URSULA_PY_DIR.parent
URSULA_MODELS_DIR = URSULA_ROOT / "models"

VOX_FLOW_DIR = Path("/Users/xmacbookm5/Projects/vox/neural/nsf_flow")
VOX_ROOT = Path("/Users/xmacbookm5/Projects/vox")
BASE_CKPT_DEFAULT = VOX_FLOW_DIR / "models" / "vox_flow2_best.pt"
REFSYNTH_CACHE_DIR = VOX_FLOW_DIR / "cache"
HUMAN_CACHE_DIR = VOX_FLOW_DIR / "cache_human"
CUSTOM_CACHE_DIR = VOX_FLOW_DIR / on_disk("cache_custom")
OPEN_MANIFEST_PATH = VOX_ROOT / "ref" / "open_singers" / "open_corpus_manifest.json"

if str(URSULA_PY_DIR) not in sys.path:
    sys.path.insert(0, str(URSULA_PY_DIR))

from local_names import from_disk, on_disk  # noqa: E402
from train_flow2_conformer import (  # noqa: E402
    N_MELS_V2,
    REF_ODE_STEPS,
    SIL_MEL_FLOOR,
    SIL_PH_IDX,
    SINGER_DIM,
    VoxFlow2Conformer,
    _erode_bool_1d,
    compute_flow2_losses,
    expected_voxflow2_bytes,
    export_voxflow2_bin,
    make_scalars_11,
    verify_voxflow2_roundtrip,
)
import train_flow_acoustic as _tfa  # noqa: E402
_tfa.REF_DIR = VOX_ROOT / "ref"
from train_flow_acoustic import discover_corpus as discover_refsynth_corpus  # noqa: E402
from train_flow_human import SINGERS_22, discover_human_corpus  # noqa: E402


# =============================================================================
# Canonical 29-Singer Roster (Matches crates/ursula-engine/src/flow.rs 1:1)
# =============================================================================
CUSTOM_SINGERS_7: List[str] = [
    "custom_anyone",   # 22
    "custom_silence",  # 23
    "custom_want",     # 24
    "custom_hereboy",  # 25
    "custom_mystic",   # 26
    "custom_weekend",  # 27
    "custom_snalla",   # 28
]

SINGERS_29: List[str] = list(SINGERS_22) + list(CUSTOM_SINGERS_7)
assert len(SINGERS_29) == 29

# Clean-studio conditioning profiles for Custom voices:
# Clean stems -> clean_studio=1.0 (with strictly eroded pure-silence gating)
# Slightly atmospheric stems -> 50% clean_studio=0.5 raw + 50% clean_studio=1.0 silence-gated
CLEAN_CUSTOM_IDS = {23, 25, 27, 28}  # custom_silence, custom_hereboy, custom_weekend, custom_snalla
ATMO_CUSTOM_IDS = {22, 24, 26}       # custom_anyone, custom_want, custom_mystic

VOICE_CATALOG_META: Dict[str, Dict[str, Any]] = {
    "chiffon":           {"display": "Chiffon",          "category": "refsynth",  "lang": "en", "midi_range": [57, 74], "desc": "Crisp pop soprano"},
    "flannel":            {"display": "Flannel",           "category": "refsynth",  "lang": "en", "midi_range": [48, 66], "desc": "Warm pop/rock tenor"},
    "velour":            {"display": "Velour",           "category": "refsynth",  "lang": "en", "midi_range": [48, 65], "desc": "Smooth R&B/rap baritenor"},
    "sateen":            {"display": "Sateen",           "category": "refsynth",  "lang": "en", "midi_range": [56, 72], "desc": "Bright modern mezzo"},
    "damask":               {"display": "Damask",              "category": "refsynth",  "lang": "en", "midi_range": [52, 69], "desc": "Expressive tenor"},
    "corduroy":               {"display": "Corduroy",              "category": "refsynth",  "lang": "en", "midi_range": [47, 65], "desc": "Rich pop tenor"},
    "voile":              {"display": "Voile",             "category": "refsynth",  "lang": "en", "midi_range": [55, 72], "desc": "Clear indie mezzo"},
    "organdy":             {"display": "Organdy",            "category": "refsynth",  "lang": "en", "midi_range": [57, 76], "desc": "Powerhouse soprano"},
    "nus48e_ADIZ":         {"display": "NUS-48E ADIZ",       "category": "nus48e",   "lang": "en", "midi_range": [55, 70], "desc": "Real human dry studio female vocalist (ADIZ)"},
    "nus48e_JLEE":         {"display": "NUS-48E JLEE",       "category": "nus48e",   "lang": "en", "midi_range": [54, 69], "desc": "Real human dry studio female vocalist (JLEE)"},
    "nus48e_JTAN":         {"display": "NUS-48E JTAN",       "category": "nus48e",   "lang": "en", "midi_range": [48, 64], "desc": "Real human dry studio male vocalist (JTAN)"},
    "nus48e_KENN":         {"display": "NUS-48E KENN",       "category": "nus48e",   "lang": "en", "midi_range": [47, 63], "desc": "Real human dry studio male vocalist (KENN)"},
    "nus48e_MCUR":         {"display": "NUS-48E MCUR",       "category": "nus48e",   "lang": "en", "midi_range": [55, 70], "desc": "Real human dry studio female vocalist (MCUR)"},
    "nus48e_MPOL":         {"display": "NUS-48E MPOL",       "category": "nus48e",   "lang": "en", "midi_range": [55, 70], "desc": "Real human dry studio female vocalist (MPOL)"},
    "nus48e_MPUR":         {"display": "NUS-48E MPUR",       "category": "nus48e",   "lang": "en", "midi_range": [48, 64], "desc": "Real human dry studio male vocalist (MPUR)"},
    "nus48e_NJAT":         {"display": "NUS-48E NJAT",       "category": "nus48e",   "lang": "en", "midi_range": [54, 69], "desc": "Real human dry studio female vocalist (NJAT)"},
    "nus48e_PMAR":         {"display": "NUS-48E PMAR",       "category": "nus48e",   "lang": "en", "midi_range": [48, 64], "desc": "Real human dry studio male vocalist (PMAR)"},
    "nus48e_SAMF":         {"display": "NUS-48E SAMF",       "category": "nus48e",   "lang": "en", "midi_range": [47, 63], "desc": "Real human dry studio male vocalist (SAMF)"},
    "nus48e_VKOW":         {"display": "NUS-48E VKOW",       "category": "nus48e",   "lang": "en", "midi_range": [55, 70], "desc": "Real human dry studio female vocalist (VKOW)"},
    "nus48e_ZHIY":         {"display": "NUS-48E ZHIY",       "category": "nus48e",   "lang": "en", "midi_range": [54, 69], "desc": "Real human dry studio female vocalist (ZHIY)"},
    "gtsinger_EN-Alto-1":  {"display": "GTSinger EN-Alto-1", "category": "gtsinger", "lang": "en", "midi_range": [56, 72], "desc": "Real human multi-technique studio alto (7 techniques)"},
    "gtsinger_EN-Tenor-1": {"display": "GTSinger EN-Tenor-1","category": "gtsinger", "lang": "en", "midi_range": [48, 67], "desc": "Real human multi-technique studio tenor (7 techniques)"},
    "custom_anyone":         {"display": "Custom Anyone",        "category": "custom",     "lang": "en", "midi_range": [46, 57], "desc": "Deep warm English baritone character voice"},
    "custom_silence":        {"display": "Custom Silence",       "category": "custom",     "lang": "en", "midi_range": [60, 71], "desc": "Crisp English pop female with hyper-clear SH/S/CH sibilance"},
    "custom_want":           {"display": "Custom Want",          "category": "custom",     "lang": "en", "midi_range": [50, 66], "desc": "Expressive dynamic English indie vocal"},
    "custom_hereboy":        {"display": "Custom Here Boy",      "category": "custom",     "lang": "en", "midi_range": [59, 70], "desc": "Intimate clean English alto/mezzo character"},
    "custom_mystic":         {"display": "Custom Mystic",        "category": "custom",     "lang": "en", "midi_range": [53, 63], "desc": "Resonant theatrical English low-mid character"},
    "custom_weekend":        {"display": "Custom Weekend (SV)",  "category": "custom",     "lang": "sv", "midi_range": [59, 68], "desc": "Crisp Swedish modern pop character voice"},
    "custom_snalla":         {"display": "Custom Snalla (SV)",   "category": "custom",     "lang": "sv", "midi_range": [61, 72], "desc": "Airy expressive Swedish soprano/mezzo character voice"},
}


# =============================================================================
# Fast Read-Only Corpus Loaders (Base 22 + Custom 7)
# =============================================================================
def load_base_22_caches(workers: int = 8) -> Tuple[List[Dict], List[Dict]]:
    """Load precomputed 22-singer .npz caches from vox/neural/nsf_flow/ (strictly read-only)."""
    t0 = time.time()
    sv_jobs = discover_refsynth_corpus()
    hu_jobs = discover_human_corpus(OPEN_MANIFEST_PATH)

    def _load_sv(job) -> Tuple[bool, Dict]:
        p = REFSYNTH_CACHE_DIR / on_disk(f"{job.uid}.npz")
        if not p.exists():
            raise FileNotFoundError(f"Missing Ref Synth cache: {p}")
        with np.load(p) as data:
            d = {k: data[k] for k in data.files}
        d["_source"] = "refsynth"
        d["_technique"] = "refsynth"
        d["_uid"] = job.uid
        return job.is_val, d

    def _load_hu(job) -> Tuple[bool, Dict]:
        p = HUMAN_CACHE_DIR / f"{job.uid}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing Human cache: {p}")
        with np.load(p) as data:
            d = {k: data[k] for k in data.files}
        d["_source"] = job.source
        d["_technique"] = job.style_technique
        d["_uid"] = job.uid
        return job.is_val, d

    train_base: List[Dict] = []
    val_base: List[Dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for is_val, d in pool.map(_load_sv, sv_jobs):
            (val_base if is_val else train_base).append(d)
        for is_val, d in pool.map(_load_hu, hu_jobs):
            (val_base if is_val else train_base).append(d)

    print(
        f"[load/base22] train={len(train_base)} val={len(val_base)} "
        f"(Ref Synth={len(sv_jobs)}, Human={len(hu_jobs)}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return train_base, val_base


def load_custom_7_caches() -> Tuple[List[Dict], List[Dict], Dict[str, Any]]:
    """
    Load all 149 aligned Custom .npz phrases from cache_custom/<slug>/ and hold out
    1 representative phrase per Custom singer (7 val, 142 train).
    """
    t0 = time.time()
    train_custom: List[Dict] = []
    val_custom: List[Dict] = []
    summary: Dict[str, Any] = {}

    for offset, slug in enumerate(CUSTOM_SINGERS_7):
        sid = 22 + offset
        sdir = CUSTOM_CACHE_DIR / on_disk(slug)
        files = sorted(sdir.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz files found for {slug} in {sdir}")

        items: List[Dict] = []
        for p in files:
            with np.load(p) as data:
                d = {k: data[k] for k in data.files}
            d["singer_id"] = np.int16(sid)
            d["_source"] = "custom"
            d["_technique"] = "custom"
            d["_uid"] = from_disk(p.stem)
            d["_slug"] = slug
            items.append(d)

        # Pick 1 representative held-out phrase:
        # Filter to phrases >= 5.0s (1000 frames) with healthy voiced ratio >= 0.40,
        # and choose the one closest to the singer's median duration.
        lengths = np.array([it["mel"].shape[1] for it in items], dtype=np.float64)
        med_len = float(np.median(lengths))
        cands = [
            i for i, it in enumerate(items)
            if it["mel"].shape[1] >= 1000 and float((it["prosody"][2] > 0.0).mean()) >= 0.40
        ]
        if not cands:
            cands = list(range(len(items)))
        val_idx = min(cands, key=lambda i: abs(items[i]["mel"].shape[1] - med_len))

        for i, it in enumerate(items):
            if i == val_idx:
                val_custom.append(it)
            else:
                train_custom.append(it)

        tot_s = float(lengths.sum() * 240.0 / 48000.0)
        summary[slug] = {
            "singer_id": sid,
            "n_total": len(items),
            "n_train": len(items) - 1,
            "n_val": 1,
            "val_uid": items[val_idx]["_uid"],
            "val_frames": int(items[val_idx]["mel"].shape[1]),
            "total_seconds": round(tot_s, 1),
            "clean_profile": "clean_1.0" if sid in CLEAN_CUSTOM_IDS else "hybrid_0.5_1.0",
        }

    print(
        f"[load/custom7] total={len(train_custom) + len(val_custom)} "
        f"(train={len(train_custom)}, val={len(val_custom)}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    for slug, info in summary.items():
        print(
            f"  [{info['singer_id']}] {slug:14s}: {info['n_train']:2d} train / 1 val ({info['val_uid']}, "
            f"{info['val_frames']} fr) · {info['total_seconds']:5.1f}s · {info['clean_profile']}",
            flush=True,
        )
    return train_custom, val_custom, summary


# =============================================================================
# 55% Custom-7 / 45% Base-22 Replay Stratified Batcher
# =============================================================================
class Ursula29Batcher:
    """
    Samples 55% Custom 7-character voices (uniform across singers 22..28) +
            45% 22-singer base replay (50% Ref Synth, 25% NUS-48E, 25% GTSinger).

    Clean-studio scalar (scalars[:, 10]):
      - Ref Synth (0..7):           clean_studio = 1.0 (light sil floor gate)
      - Clean Custom (23,25,27,28):  80% clean_studio = 1.0 (strictly eroded pure-sil gate)
                                   20% clean_studio = 0.0 (raw, teaches clean_studio contrast)
      - Atmo Custom (22,24,26):      50% clean_studio = 0.5 (raw natural timbre)
                                   50% clean_studio = 1.0 (strictly eroded pure-sil gate so
                                       studio inference at --clean-studio 1.0 has silent floor!)
      - NUS-48E / GTSinger (8..21): 75% clean_studio = 0.0 raw, 25% clean_studio = 1.0 sil-gated
    """

    def __init__(
        self,
        train_base: List[Dict],
        train_custom: List[Dict],
        custom_prob: float = 0.55,
        crop_frames: int = 384,
        max_dur_len: int = 64,
        seed: int = 42,
    ) -> None:
        self.items = list(train_base) + list(train_custom)
        self.custom_prob = custom_prob
        self.crop_frames = crop_frames
        self.max_dur_len = max_dur_len
        self.rng = np.random.default_rng(seed)

        self.by_singer: Dict[int, List[int]] = defaultdict(list)
        self.by_singer_probs: Dict[int, np.ndarray] = {}
        self.gt_by_singer_tech: Dict[int, Dict[str, List[int]]] = {20: defaultdict(list), 21: defaultdict(list)}
        self.active_indices: List[np.ndarray] = []

        for idx, it in enumerate(self.items):
            s = int(it["singer_id"])
            self.by_singer[s].append(idx)
            if s in (20, 21):
                self.gt_by_singer_tech[s][it.get("_technique", "Control_Group")].append(idx)
            act = np.where(it["scalars"][:, 1] > 0.5)[0]
            self.active_indices.append(act)

        for s, idxs in self.by_singer.items():
            lens = np.array([self.items[i]["mel"].shape[1] for i in idxs], dtype=np.float64)
            w = np.sqrt(np.maximum(lens, 1.0))
            self.by_singer_probs[s] = w / w.sum()

        self.refsynth_singers = sorted([s for s in self.by_singer if s < 8])
        self.nus_singers = sorted([s for s in self.by_singer if 8 <= s < 20])
        self.gt_singers = sorted([s for s in self.by_singer if s in (20, 21)])
        self.custom_singers = sorted([s for s in self.by_singer if s >= 22])
        self.gt_techs = {s: sorted(self.gt_by_singer_tech[s].keys()) for s in self.gt_singers}
        assert len(self.custom_singers) == 7, f"Expected 7 Custom singers, got {self.custom_singers}"

    def _pick_item(self) -> Tuple[int, int]:
        if self.rng.random() < self.custom_prob:
            # Uniform across the 7 Custom character voices
            s = self.custom_singers[int(self.rng.integers(0, len(self.custom_singers)))]
            idx = int(self.rng.choice(self.by_singer[s], p=self.by_singer_probs[s]))
            return s, idx

        # 45% Base 22-singer replay (50% Ref Synth / 25% NUS-48E / 25% GTSinger)
        u = self.rng.random()
        if u < 0.50:
            s = self.refsynth_singers[int(self.rng.integers(0, len(self.refsynth_singers)))]
            idx = int(self.rng.choice(self.by_singer[s], p=self.by_singer_probs[s]))
        elif u < 0.75:
            s = self.nus_singers[int(self.rng.integers(0, len(self.nus_singers)))]
            idx = int(self.rng.choice(self.by_singer[s], p=self.by_singer_probs[s]))
        else:
            s = self.gt_singers[int(self.rng.integers(0, len(self.gt_singers)))]
            techs = self.gt_techs[s]
            tech = techs[int(self.rng.integers(0, len(techs)))]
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
        scalars = np.zeros((batch_size, T, 11), dtype=np.float32)
        prosody = np.zeros((batch_size, 3, T), dtype=np.float32)
        mel = np.zeros((batch_size, N_MELS_V2, T), dtype=np.float32)

        dur_prev = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_cur = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_next = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_sc = np.zeros((batch_size, S_max, 4), dtype=np.float32)
        dur_tgt = np.zeros((batch_size, S_max), dtype=np.float32)
        dur_mask = np.zeros((batch_size, S_max), dtype=np.float32)

        for b in range(batch_size):
            s, idx = self._pick_item()
            it = self.items[idx]
            L = it["mel"].shape[1]
            singer_ids[b] = s

            if L <= T:
                st, ln = 0, L
            else:
                act = self.active_indices[idx]
                if len(act) > 0 and self.rng.random() < 0.88:
                    center = int(act[self.rng.integers(0, len(act))])
                    offset = int(self.rng.integers(0, T))
                    st = int(np.clip(center - offset, 0, L - T))
                else:
                    st = int(self.rng.integers(0, L - T + 1))
                ln = T

            p_sl = it["prev_ph"][st : st + ln]
            c_sl = it["cur_ph"][st : st + ln]
            n_sl = it["next_ph"][st : st + ln]
            sc_sl = it["scalars"][st : st + ln]
            pr_sl = it["prosody"][:, st : st + ln].copy()
            me_sl = it["mel"][:, st : st + ln].copy()

            if s < 8:
                # Ref Synth
                clean_val = 1.0
                sil_gate = (c_sl == SIL_PH_IDX) & (pr_sl[1] <= -2.45)
                if sil_gate.any():
                    me_sl[:, sil_gate] = SIL_MEL_FLOOR
                    pr_sl[1, sil_gate] = -2.5
            elif s in CLEAN_CUSTOM_IDS:
                # Clean Custom voices: predominantly clean_studio=1.0 with eroded silence gating
                if self.rng.random() < 0.80:
                    clean_val = 1.0
                    pure_sil = _erode_bool_1d(c_sl == SIL_PH_IDX, radius=6) & (pr_sl[2] < 0.0) & (pr_sl[1] < -0.9)
                    if pure_sil.any():
                        me_sl[:, pure_sil] = SIL_MEL_FLOOR
                        pr_sl[1, pure_sil] = -2.5
                else:
                    clean_val = 0.0
            elif s in ATMO_CUSTOM_IDS:
                # Slightly atmospheric Custom voices: 50% raw at 0.5, 50% clean-gated at 1.0
                if self.rng.random() < 0.50:
                    clean_val = 1.0
                    pure_sil = _erode_bool_1d(c_sl == SIL_PH_IDX, radius=6) & (pr_sl[2] < 0.0) & (pr_sl[1] < -0.9)
                    if pure_sil.any():
                        me_sl[:, pure_sil] = SIL_MEL_FLOOR
                        pr_sl[1, pure_sil] = -2.5
                else:
                    clean_val = 0.5
            else:
                # Open-room real human (NUS-48E / GTSinger)
                if self.rng.random() < 0.25:
                    clean_val = 1.0
                    pure_sil = _erode_bool_1d(c_sl == SIL_PH_IDX, radius=6) & (pr_sl[2] < 0.0) & (pr_sl[1] < -0.9)
                    if pure_sil.any():
                        me_sl[:, pure_sil] = SIL_MEL_FLOOR
                        pr_sl[1, pure_sil] = -2.5
                else:
                    clean_val = 0.0

            prev_ph[b, :ln] = p_sl
            cur_ph[b, :ln] = c_sl
            next_ph[b, :ln] = n_sl
            scalars[b, :ln, :10] = sc_sl
            scalars[b, :ln, 10] = clean_val
            prosody[b, :, :ln] = pr_sl
            mel[b, :, :ln] = me_sl

            if ln < T:
                scalars[b, ln:, 10] = clean_val
                mel[b, :, ln:] = SIL_MEL_FLOOR
                prosody[b, 1, ln:] = -2.5
                prosody[b, 2, ln:] = -1.0

            n_seg = len(it["dur_cur_ph"])
            if n_seg > 0:
                if n_seg <= S_max:
                    ds, dl = 0, n_seg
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
# 29-Singer Held-Out Evaluation (Custom-7 + Ref Synth + Real Human + Per-Custom)
# =============================================================================
@torch.no_grad()
def evaluate_ursula_29(
    model: VoxFlow2Conformer,
    val_base: List[Dict],
    val_custom: List[Dict],
    device: torch.device,
    sigma_infer: float = 0.08,
    seed: int = 12345,
) -> Dict[str, Any]:
    """
    Evaluate held-out validation splits:
      - custom7 (7 held-out Custom phrases, 1 per character) + per-singer breakdown
      - refsynth (24 held-out Ref Synth phrases)
      - human_combined (12 held-out Real Human: 6 NUS-48E + 6 GTSinger)
      - nus48e (6), gtsinger (6)
      - base22_overall (all 36 base-22 held-out files)
      - all29_overall (all 43 held-out files)
    """
    model.eval()

    def _empty_acc() -> Dict[str, float]:
        return {
            "n_files": 0,
            "total_frames": 0,
            "active_frames": 0,
            "base_mel_l1_sum": 0.0,
            "base_mel_act_sum": 0.0,
            "base_hf_mel_sum": 0.0,
            "ref_mel_l1_sum": 0.0,
            "ref_mel_act_sum": 0.0,
            "ref_hf_mel_sum": 0.0,
            "f0_cents_sum": 0.0,
            "f0_voiced_cnt": 0,
            "uv_correct": 0,
            "uv_total": 0,
            "energy_db_sum": 0.0,
            "dur_mae_sum": 0.0,
            "dur_cnt": 0,
        }

    buckets_all = ("all29_overall", "base22_overall", "custom7", "refsynth", "human_combined", "nus48e", "gtsinger")
    accs = {k: _empty_acc() for k in buckets_all}
    custom_per_singer: Dict[str, Dict[str, Any]] = {}

    all_val = list(val_base) + list(val_custom)
    for idx_it, it in enumerate(all_val):
        sid = int(it["singer_id"])
        T = it["mel"].shape[1]
        if sid < 8:
            clean_val = 1.0
        elif sid in CLEAN_CUSTOM_IDS:
            clean_val = 1.0
        elif sid in ATMO_CUSTOM_IDS:
            clean_val = 0.5
        else:
            clean_val = 0.0
        sc11 = make_scalars_11(it["scalars"], clean_val)

        mel_ref, mel_base, pros_pred = model.infer_chunked(
            singer_id=sid,
            prev_ph=it["prev_ph"],
            cur_ph=it["cur_ph"],
            next_ph=it["next_ph"],
            scalars_11=sc11,
            device=device,
            sigma_infer=sigma_infer,
            steps=REF_ODE_STEPS,
            seed=seed + idx_it,
        )

        mel_gt = it["mel"]
        pros_gt = it["prosody"]
        act_mask = it["scalars"][:, 1] > 0.5
        n_act = int(act_mask.sum())

        err_base = np.abs(mel_base - mel_gt)
        err_ref = np.abs(mel_ref - mel_gt)

        base_s = float(err_base.mean(axis=0).sum())
        base_act_s = float(err_base[:, act_mask].mean(axis=0).sum()) if n_act > 0 else 0.0
        base_hf_s = float(err_base[55:80, :].mean(axis=0).sum())

        ref_s = float(err_ref.mean(axis=0).sum())
        ref_act_s = float(err_ref[:, act_mask].mean(axis=0).sum()) if n_act > 0 else 0.0
        ref_hf_s = float(err_ref[55:80, :].mean(axis=0).sum())

        uv_gt = pros_gt[2] > 0.0
        uv_pr = pros_pred[2] > 0.0
        uv_ok = int((uv_gt == uv_pr).sum())
        n_v = int(uv_gt.sum())
        f0_s = float((np.abs(pros_pred[0, uv_gt] - pros_gt[0, uv_gt]) * 300.0).sum()) if n_v > 0 else 0.0
        en_s = float((np.abs(pros_pred[1] - pros_gt[1]) * 20.0).sum())

        n_seg = len(it["dur_cur_ph"])
        dur_s = 0.0
        if n_seg > 0:
            sid_t = torch.tensor([sid], device=device, dtype=torch.long)
            dpred = model.predict_duration(
                sid_t,
                torch.from_numpy(it["dur_prev_ph"].astype(np.int64))[None].to(device),
                torch.from_numpy(it["dur_cur_ph"].astype(np.int64))[None].to(device),
                torch.from_numpy(it["dur_next_ph"].astype(np.int64))[None].to(device),
                torch.from_numpy(it["dur_scalars"].astype(np.float32))[None].to(device),
                clamp=True,
            )[0].cpu().numpy()
            dur_s = float(np.abs(dpred - it["dur_target"]).sum())

        src = it["_source"]
        bks = ["all29_overall"]
        if src == "custom":
            bks.append("custom7")
            slug = it["_slug"]
            custom_per_singer[slug] = {
                "singer_id": sid,
                "uid": it["_uid"],
                "frames": T,
                "base_mel_l1": round(base_s / max(T, 1), 4),
                "base_mel_l1_active": round(base_act_s / max(n_act, 1), 4),
                "mel_l1_e2e": round(ref_s / max(T, 1), 4),
                "hf_mel_l1": round(ref_hf_s / max(T, 1), 4),
                "f0_cents_mae": round(f0_s / max(n_v, 1), 2),
                "uv_acc_pct": round(100.0 * uv_ok / max(T, 1), 2),
                "energy_db_mae": round(en_s / max(T, 1), 2),
                "dur_log_mae": round(dur_s / max(n_seg, 1), 4),
            }
        elif src == "refsynth":
            bks.extend(["base22_overall", "refsynth"])
        elif src == "nus48e":
            bks.extend(["base22_overall", "human_combined", "nus48e"])
        elif src == "gtsinger":
            bks.extend(["base22_overall", "human_combined", "gtsinger"])

        for bk in bks:
            a = accs[bk]
            a["n_files"] += 1
            a["total_frames"] += T
            a["active_frames"] += n_act
            a["base_mel_l1_sum"] += base_s
            a["base_mel_act_sum"] += base_act_s
            a["base_hf_mel_sum"] += base_hf_s
            a["ref_mel_l1_sum"] += ref_s
            a["ref_mel_act_sum"] += ref_act_s
            a["ref_hf_mel_sum"] += ref_hf_s
            a["f0_cents_sum"] += f0_s
            a["f0_voiced_cnt"] += n_v
            a["uv_correct"] += uv_ok
            a["uv_total"] += T
            a["energy_db_sum"] += en_s
            a["dur_mae_sum"] += dur_s
            a["dur_cnt"] += n_seg

    out: Dict[str, Any] = {}
    for bk, a in accs.items():
        tf = max(a["total_frames"], 1)
        af = max(a["active_frames"], 1)
        out[bk] = {
            "n_files": int(a["n_files"]),
            "total_frames": int(a["total_frames"]),
            "base_mel_l1": a["base_mel_l1_sum"] / tf,
            "base_mel_l1_active": a["base_mel_act_sum"] / af,
            "base_hf_mel_l1": a["base_hf_mel_sum"] / tf,
            "mel_l1_e2e": a["ref_mel_l1_sum"] / tf,
            "mel_l1_e2e_active": a["ref_mel_act_sum"] / af,
            "hf_mel_l1": a["ref_hf_mel_sum"] / tf,
            "f0_cents_mae": a["f0_cents_sum"] / max(a["f0_voiced_cnt"], 1),
            "uv_acc_pct": 100.0 * a["uv_correct"] / max(a["uv_total"], 1),
            "energy_db_mae": a["energy_db_sum"] / tf,
            "dur_log_mae": a["dur_mae_sum"] / max(a["dur_cnt"], 1),
        }
    out["custom_per_singer"] = custom_per_singer
    return out


def format_split_line(name: str, m: Dict[str, Any]) -> str:
    return (
        f"  {name:15s} ({m['n_files']:2d}f): "
        f"base_mel={m['base_mel_l1']:.4f} (act={m['base_mel_l1_active']:.4f}) | "
        f"ref_mel={m['mel_l1_e2e']:.4f} | hf={m['hf_mel_l1']:.4f} | "
        f"f0={m['f0_cents_mae']:5.1f}c | uv={m['uv_acc_pct']:5.2f}% | "
        f"en={m['energy_db_mae']:.2f}dB | dur={m['dur_log_mae']:.4f}"
    )


def build_voices_json(custom_summary: Dict[str, Any], metrics: Dict[str, Any]) -> Dict[str, Any]:
    voices = []
    for sid, slug in enumerate(SINGERS_29):
        meta = VOICE_CATALOG_META[slug]
        entry: Dict[str, Any] = {
            "id": sid,
            "slug": slug,
            "display_name": meta["display"],
            "category": meta["category"],
            "language": meta["lang"],
            "midi_range": meta["midi_range"],
            "recommended_clean_studio": 1.0,
            "description": meta["desc"],
        }
        if slug in custom_summary:
            entry["corpus_phrases"] = custom_summary[slug]["n_total"]
            entry["corpus_seconds"] = custom_summary[slug]["total_seconds"]
        if slug in metrics.get("custom_per_singer", {}):
            entry["val_metrics"] = metrics["custom_per_singer"][slug]
        voices.append(entry)
    return {
        "schema": "ursula.voices/1.0",
        "model_file": "ursula_flow2_29.bin",
        "vocoder_file": "ursula_vocos_48k.bin",
        "n_singers": len(voices),
        "sample_rate": 48000,
        "hop_length": 240,
        "voices": voices,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Expand Ursula VOXFLOW2 from 22 -> 29 singers on M5 MPS")
    ap.add_argument("--base-ckpt", type=Path, default=BASE_CKPT_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=URSULA_MODELS_DIR)
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--crop-frames", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--min-lr", type=float, default=2.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=120)
    ap.add_argument("--new-emb-lr-mult", type=float, default=3.0)
    ap.add_argument("--custom-prob", type=float, default=0.55)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--sigma-ref-train", type=float, default=0.12)
    ap.add_argument("--sigma-infer", type=float, default=0.08)
    ap.add_argument("--val-every", type=int, default=550)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps") if (torch.backends.mps.is_available() and not args.cpu) else torch.device("cpu")
    use_bf16 = device.type == "mps"
    print(f"[ursula-29] device={device} bf16={use_bf16} steps={args.steps} B={args.batch_size} T={args.crop_frames}", flush=True)
    print(f"[ursula-29] base_ckpt={args.base_ckpt}", flush=True)

    # 1. Load datasets (read-only)
    train_base, val_base = load_base_22_caches(workers=args.workers)
    train_custom, val_custom, custom_summary = load_custom_7_caches()

    # 2. Load 22-singer VOXFLOW2 checkpoint and expand singer_emb [22, 32] -> [29, 32]
    assert args.base_ckpt.exists(), f"Base checkpoint not found: {args.base_ckpt}"
    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    base_step = int(ckpt.get("step", 0))
    old_names = list(ckpt.get("singer_names", SINGERS_22))
    old_n = len(old_names)
    assert old_n == 22, f"Expected 22 base singers, got {old_n}"
    assert old_names == SINGERS_22, "Base singer roster mismatch!"
    print(f"[ursula-29] Loaded base ckpt step={base_step} ({old_n} singers) -> expanding to 29 singers", flush=True)

    model = VoxFlow2Conformer(n_singers=29)
    sd_old = ckpt["state_dict"]
    sd_new = model.state_dict()
    with torch.no_grad():
        for k, v in sd_old.items():
            if k == "singer_emb.weight":
                sd_new[k][:22].copy_(v)
                mean_emb = v.mean(dim=0, keepdim=True)  # [1, 32]
                g = torch.Generator().manual_seed(args.seed + 2929)
                jitter = torch.randn((7, SINGER_DIM), generator=g, dtype=v.dtype) * 0.02
                sd_new[k][22:29].copy_(mean_emb + jitter)
            else:
                sd_new[k].copy_(v)
    model.load_state_dict(sd_new)
    model.to(device)

    ema_model = copy.deepcopy(model).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # 3. Step-0 baseline evaluation (before expansion fine-tuning)
    print("\n[eval @ step 0 (before expansion)]", flush=True)
    baseline_metrics = evaluate_ursula_29(model, val_base, val_custom, device, sigma_infer=args.sigma_infer)
    for k in ("custom7", "refsynth", "human_combined", "gtsinger", "nus48e", "base22_overall"):
        print(format_split_line(k, baseline_metrics[k]), flush=True)

    # 4. Optimizer with exact 3x higher LR on singer_emb[22:29] and 1x LR on singer_emb[0:22] & base params
    # AdamW updates each element independently, so running singer_emb.weight in a 3x LR group
    # and scaling the per-step delta of rows [0:22] by (1 / 3) gives exact 1x AdamW steps on [0:22]
    # and exact 3x AdamW steps on [22:29] with zero weight decay on embeddings!
    emb_params = [model.singer_emb.weight]
    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if name == "singer_emb.weight":
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name or "phoneme_emb" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "lr": args.lr, "weight_decay": 1e-4, "lr_mult": 1.0},
            {"params": no_decay_params, "lr": args.lr, "weight_decay": 0.0, "lr_mult": 1.0},
            {"params": emb_params, "lr": args.lr * args.new_emb_lr_mult, "weight_decay": 0.0, "lr_mult": args.new_emb_lr_mult},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    mel_bin_w = torch.ones((1, N_MELS_V2, 1), device=device, dtype=torch.float32)
    mel_bin_w[:, 45:, :] = 1.2

    batcher = Ursula29Batcher(
        train_base=train_base,
        train_custom=train_custom,
        custom_prob=args.custom_prob,
        crop_frames=args.crop_frames,
        seed=args.seed,
    )

    def lr_at_step(step: int) -> float:
        if step <= args.warmup_steps:
            return args.lr * float(step) / float(max(args.warmup_steps, 1))
        prog = float(step - args.warmup_steps) / float(max(args.steps - args.warmup_steps, 1))
        prog = min(max(prog, 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    def selection_score(m: Dict[str, Any]) -> float:
        # Composite score balancing Custom-7 convergence (55%) + Base-22 preservation (45%)
        # Focuses on base_mel_l1 + ref_mel_l1 + f0/uv quality
        custom_term = 0.60 * m["custom7"]["base_mel_l1"] + 0.40 * m["custom7"]["mel_l1_e2e"] + 0.002 * m["custom7"]["f0_cents_mae"]
        base_term = 0.60 * m["base22_overall"]["base_mel_l1"] + 0.40 * m["base22_overall"]["mel_l1_e2e"] + 0.002 * m["base22_overall"]["f0_cents_mae"]
        return 0.55 * custom_term + 0.45 * base_term

    best_score = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_metrics: Optional[Dict[str, Any]] = None
    best_step = 0
    best_source = "ema"

    running = defaultdict(float)
    n_log = 0
    t_log = time.time()
    inv_mult = 1.0 / float(args.new_emb_lr_mult)

    print(
        f"\n[train] Starting {args.steps} steps (55% Custom-7 / 45% Base-22, lr={args.lr:.1e}->{args.min_lr:.1e}, "
        f"new_emb={args.new_emb_lr_mult:.1f}x, ema={args.ema_decay}, sigma_ref={args.sigma_ref_train})",
        flush=True,
    )

    for step in range(1, args.steps + 1):
        model.train()
        cur_lr = lr_at_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr * pg["lr_mult"]

        batch = batcher.sample_batch(args.batch_size)
        optimizer.zero_grad(set_to_none=True)

        loss, stats = compute_flow2_losses(
            model=model,
            batch=batch,
            device=device,
            mel_bin_w=mel_bin_w,
            use_bf16=use_bf16,
            sigma_ref_train=args.sigma_ref_train,
            zero_r0_prob=0.25,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)

        # Save pre-step base singer embeddings [0:22] to apply exact 1x step size while [22:29] get 3x
        with torch.no_grad():
            base_emb_prev = model.singer_emb.weight[:22].detach().clone()
        optimizer.step()
        with torch.no_grad():
            model.singer_emb.weight[:22].copy_(
                base_emb_prev + inv_mult * (model.singer_emb.weight[:22] - base_emb_prev)
            )

        # EMA update: 0.999 on all base weights (protects 22 base singers),
        # warmed-up fast EMA on newly initialized singer_emb[22:29] so they don't lag behind!
        with torch.no_grad():
            d_base = args.ema_decay
            d_new = min(0.992, 1.0 - 1.0 / float(step + 2))
            for (name, p_ema), (_, p_cur) in zip(ema_model.named_parameters(), model.named_parameters()):
                if name == "singer_emb.weight":
                    p_ema[:22].mul_(d_base).add_(p_cur[:22], alpha=1.0 - d_base)
                    p_ema[22:29].mul_(d_new).add_(p_cur[22:29], alpha=1.0 - d_new)
                else:
                    p_ema.mul_(d_base).add_(p_cur, alpha=1.0 - d_base)

        for k, v in stats.items():
            running[k] += v
        n_log += 1

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t_log
            sps = n_log / max(dt, 1e-6)
            eta_min = (args.steps - step) / max(sps, 1e-6) / 60.0
            print(
                f"step {step:4d}/{args.steps} | lr={cur_lr:.2e} | "
                f"tot={running['total']/n_log:.3f} base={running['base']/n_log:.3f} "
                f"ref={running['ref_l1']/n_log:.3f} df0={running['df0']/n_log:.3f} "
                f"uv={running['uv']/n_log:.3f} dur={running['dur']/n_log:.3f} | "
                f"{sps:.2f} st/s | ETA {eta_min:.1f}m",
                flush=True,
            )
            running.clear()
            n_log = 0
            t_log = time.time()

        if step % args.val_every == 0 or step == args.steps:
            t_ev = time.time()
            # Evaluate EMA (and also raw model at final step to pick the strictly stronger weights)
            eval_candidates = [("ema", ema_model)]
            if step == args.steps or step == args.val_every:
                eval_candidates.append(("raw", model))

            for src_tag, m_eval in eval_candidates:
                met = evaluate_ursula_29(m_eval, val_base, val_custom, device, sigma_infer=args.sigma_infer)
                sc = selection_score(met)
                print(f"\n[val @ step {step} ({src_tag}) | score={sc:.4f} | {time.time() - t_ev:.1f}s]", flush=True)
                for k in ("custom7", "refsynth", "human_combined", "gtsinger", "nus48e", "base22_overall"):
                    print(format_split_line(k, met[k]), flush=True)
                if sc < best_score:
                    best_score = sc
                    best_state = {k: v.detach().cpu().clone() for k, v in m_eval.state_dict().items()}
                    best_metrics = met
                    best_step = step
                    best_source = src_tag
                    print(f"  *** NEW BEST ({src_tag} @ step {step}, score={sc:.4f}) ***", flush=True)

    # 5. Load best model, export VOXFLOW2 (n_singers=29) binary, verify <1e-3 FP16 parity, write artifacts
    assert best_state is not None and best_metrics is not None
    best_model = VoxFlow2Conformer(n_singers=29)
    best_model.load_state_dict(best_state)
    best_model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = args.out_dir / "ursula_flow2_29.bin"
    ckpt_out_path = args.out_dir / "ursula_flow2_29_best.pt"
    report_path = args.out_dir / "ursula_flow2_29_report.json"
    voices_path = args.out_dir / "voices.json"

    n_bytes = export_voxflow2_bin(best_model, bin_path)
    exp_bytes = expected_voxflow2_bytes(29)
    assert n_bytes == exp_bytes, f"Byte size mismatch: {n_bytes} vs {exp_bytes}"
    print(f"\n[export] Wrote {bin_path} ({n_bytes:,} bytes, n_singers=29)", flush=True)

    rt = verify_voxflow2_roundtrip(bin_path, best_model)
    print(
        f"[verify] Pure-NumPy FP16 roundtrip PASSED (<1e-3 gate): "
        f"dur_max={rt['dur_max_diff_vs_f16_torch']:.2e}, "
        f"pros_max={rt['pros_max_diff_vs_f16_torch']:.2e}, "
        f"mel_max={rt['mel_max_diff_vs_f16_torch']:.2e}, "
        f"mel_mae_vs_f32={rt['mel_mae_vs_f32_torch']:.4f}",
        flush=True,
    )

    torch.save(
        {
            "step": best_step,
            "base_step": base_step,
            "source": best_source,
            "score": best_score,
            "n_singers": 29,
            "singer_names": SINGERS_29,
            "metrics": best_metrics,
            "baseline_metrics": baseline_metrics,
            "state_dict": best_state,
        },
        ckpt_out_path,
    )
    print(f"[export] Wrote {ckpt_out_path}", flush=True)

    # Print per-singer Custom table
    print("\n[custom7 per-singer held-out results]", flush=True)
    for slug in CUSTOM_SINGERS_7:
        sm = best_metrics["custom_per_singer"][slug]
        b0 = baseline_metrics["custom_per_singer"][slug]
        print(
            f"  [{sm['singer_id']}] {slug:14s} ({sm['uid']:20s}): "
            f"base_mel {b0['base_mel_l1']:.3f} -> {sm['base_mel_l1']:.3f} | "
            f"ref_mel {b0['mel_l1_e2e']:.3f} -> {sm['mel_l1_e2e']:.3f} | "
            f"f0 {b0['f0_cents_mae']:5.1f}c -> {sm['f0_cents_mae']:5.1f}c | "
            f"uv {b0['uv_acc_pct']:5.1f}% -> {sm['uv_acc_pct']:5.1f}%",
            flush=True,
        )

    elapsed_min = (time.time() - t_start) / 60.0
    report = {
        "schema": "ursula.flow2_29_report/1.0",
        "elapsed_minutes": round(elapsed_min, 2),
        "base_checkpoint": str(args.base_ckpt),
        "base_step": base_step,
        "expansion_steps": args.steps,
        "best_step": best_step,
        "best_source": best_source,
        "best_score": best_score,
        "config": {
            "batch_size": args.batch_size,
            "crop_frames": args.crop_frames,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "warmup_steps": args.warmup_steps,
            "new_emb_lr_mult": args.new_emb_lr_mult,
            "custom_prob": args.custom_prob,
            "ema_decay": args.ema_decay,
            "sigma_ref_train": args.sigma_ref_train,
            "sigma_infer": args.sigma_infer,
        },
        "artifacts": {
            "bin_path": str(bin_path),
            "bin_bytes": n_bytes,
            "ckpt_path": str(ckpt_out_path),
            "voices_json": str(voices_path),
        },
        "roundtrip_verification": rt,
        "custom_corpus_summary": custom_summary,
        "baseline_step0_metrics": baseline_metrics,
        "final_best_metrics": best_metrics,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[export] Wrote {report_path}", flush=True)

    voices_doc = build_voices_json(custom_summary, best_metrics)
    voices_path.write_text(json.dumps(voices_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[export] Wrote {voices_path}", flush=True)
    print(f"\n[DONE] Ursula 29-singer expansion completed in {elapsed_min:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
