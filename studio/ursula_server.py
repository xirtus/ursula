#!/usr/bin/env python3
"""Ursula Studio — Zero-Dependency Pure-Python Synthesis Server.

Serves the interactive Ursula Studio web app (`/Users/xmacbookm5/Projects/ursula/studio/`)
and bridges live synthesis requests directly to the compiled pure-Rust `ursula` binary
(`VOXFLOW2` RoPE Conformer + `VOXVOC01` 48 kHz HNM-Vocos / `VOXNSF01` Retro Vocalizer).

100% Python standard library — ZERO pip dependencies.

Usage:
    python3 /Users/xmacbookm5/Projects/ursula/studio/ursula_server.py --port 8787
"""

from __future__ import annotations

import argparse
import array
import base64
import binascii
import hashlib
import http.server
import json
import mimetypes
import os
import re
import socketserver
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# Paths & Constants
# =============================================================================
STUDIO_DIR = Path(__file__).resolve().parent
URSULA_ROOT = STUDIO_DIR.parent
MODELS_DIR = URSULA_ROOT / "models"
VOICES_JSON_PATH = MODELS_DIR / "voices.json"
PRESETS_VAULT_PATH = MODELS_DIR / "presets" / "ursula_presets_v1.json"
RENDERS_DIR = STUDIO_DIR / "renders"
SHELLS_DIR = STUDIO_DIR / "shells"
URSULA_BIN = URSULA_ROOT / "crates" / "ursula-engine" / "target" / "release" / "ursula"

FLOW2_29_PATH = MODELS_DIR / "ursula_flow2_29.bin"
FLOW2_22_PATH = MODELS_DIR / "ursula_flow2_22.bin"
VOCOS_V2_PATH = MODELS_DIR / "ursula_vocos_v2_48k.bin"
VOCOS_48K_PATH = MODELS_DIR / "ursula_vocos_48k.bin"
VOCOS_PATH = VOCOS_48K_PATH
RETRO_NSF_PATH = MODELS_DIR / "retro_vocalizer" / "vox_nsf_human.bin"
RETRO_FLOW_PATH = MODELS_DIR / "retro_vocalizer" / "vox_flow_human.bin"

MAX_CACHED_RENDERS = 240
RENDER_TIMEOUT_S = 120
MAX_CLONE_WAV_BYTES = 15 * 1024 * 1024  # 15 MiB decoded WAV cap
SHELL_ID_RE = re.compile(r"^[a-z0-9_-]{1,64}$")

# Explicit synthesis policy defaults (TOP_NOTCH_QUALITY_PLAN.md §2.6, Phase 1 §4).
# Controlled MIDI 64 note probes showed refine_steps=8 raises spectral centroid
# and lowers HNR proxy (19.5 -> 15.3-17.8 dB) relative to base_mel (refine_steps=0).
# Keep 0 as the explicit Studio default until a blind listening gate promotes >0.
DEFAULT_REFINE_STEPS = 0
DEFAULT_REFINE_SIGMA = 0.08  # Aligned with Rust CLI Flow2Params::default()
DEFAULT_WAV_FORMAT = "pcm16"
ALLOWED_WAV_FORMATS: Tuple[str, ...] = ("pcm16", "pcm24", "f32")
DEFAULT_PHYSICS_PRESET = "neutral"
PHYSICS_PRESETS: Tuple[str, ...] = ("neutral", "vocal_silk", "operatic_ring", "breathy_intimate")

# Per-voice model routing allowlist (TOP_NOTCH_QUALITY_PLAN.md Phase 1 §1).
# Base voices (0..=21) route to ursula_flow2_22.bin to avoid the measured
# regression in ursula_flow2_29.bin; Suno Custom voices (22..=28) route to
# ursula_flow2_29.bin and are marked preview=True.
BASE_22_MAX_SINGER_ID = 21
ALLOWED_FLOW_MODELS: Dict[str, Path] = {
    "flow2_22": FLOW2_22_PATH,
    "flow2_29": FLOW2_29_PATH,
}
FLOW_MODEL_ALIASES: Dict[str, str] = {
    "flow2_22": "flow2_22",
    "ursula_flow2_22": "flow2_22",
    "ursula_flow2_22.bin": "flow2_22",
    "22": "flow2_22",
    "base": "flow2_22",
    "flow2_29": "flow2_29",
    "ursula_flow2_29": "flow2_29",
    "ursula_flow2_29.bin": "flow2_29",
    "29": "flow2_29",
    "expansion": "flow2_29",
    "suno": "flow2_29",
}

_CLI_FLAGS_CACHE: Optional[Tuple[int, int, Dict[str, bool]]] = None

VALID_PHONEMES_42 = {
    "sil", "br", "aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy",
    "uh", "uw", "ax", "b", "ch", "d", "dh", "f", "g", "hh", "h", "jh", "k", "l", "m", "n", "ng",
    "p", "r", "s", "sh", "t", "th", "v", "w", "y", "z", "zh",
}

# Lightweight Swedish lexicon for Lyric-Step / Swedish singing convenience
SWEDISH_WORD_MAP: Dict[str, str] = {
    "snälla": "s n eh l aa",
    "skynda": "sh uw n d aa",
    "inte": "iy n t eh",
    "fredag": "f r eh d aa g",
    "kväll": "k v eh l",
    "staden": "s t aa d eh n",
    "vaknar": "v aa k n aa r",
    "jag": "y aa g",
    "står": "s t ao r",
    "hjärtat": "y eh r t aa t",
    "drömmar": "d r er m aa r",
    "stjärna": "sh eh r n aa",
    "musik": "m uw s iy k",
    "dansar": "d aa n s aa r",
    "frihet": "f r iy hh eh t",
    "luften": "l uw f t eh n",
    "känn": "sh eh n",
    "låt": "l ao t",
    "mig": "m eh y",
    "förstå": "f er sh t ao",
    "sol": "s ow l",
    "kaffe": "k aa f eh",
    "vänner": "v eh n er",
    "ler": "l eh r",
    "röst": "r er s t",
    "andas": "aa n d aa s",
    "landa": "l aa n d aa",
}

# =============================================================================
# Canonical 29-Voice Roster — Synced Directly from models/voices.json
# =============================================================================
_NOTE_NAMES_SHARP: Tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
)

_VOICE_ACCENTS: Dict[int, str] = {
    0: "#22d3ee", 1: "#38bdf8", 2: "#818cf8", 3: "#c084fc",
    4: "#2dd4bf", 5: "#60a5fa", 6: "#a855f7", 7: "#34d399",
    8: "#10b981", 9: "#14b8a6", 10: "#06b6d4", 11: "#0ea5e9",
    12: "#34d399", 13: "#22d3ee", 14: "#38bdf8", 15: "#2dd4bf",
    16: "#10b981", 17: "#06b6d4", 18: "#0ea5e9", 19: "#34d399",
    20: "#10b981", 21: "#14b8a6",
    22: "#a855f7", 23: "#c084fc", 24: "#e879f9", 25: "#f472b6",
    26: "#8b5cf6", 27: "#22d3ee", 28: "#a855f7",
}

_VOICE_DEFAULT_MIDI_HINTS: Dict[int, int] = {
    0: 64, 1: 57, 2: 55, 3: 62, 4: 57, 5: 59, 6: 60, 7: 67,
    8: 64, 9: 62, 10: 57, 11: 51, 12: 62, 13: 64, 14: 55, 15: 62,
    16: 56, 17: 55, 18: 62, 19: 62, 20: 62, 21: 60,
    22: 52, 23: 66, 24: 59, 25: 64, 26: 58, 27: 64, 28: 66,
}

_CATEGORY_TO_GROUP: Dict[str, Tuple[str, str]] = {
    "synthv2": ("SynthV 2", "synthv2"),
    "nus48e": ("Real Human Studio", "human"),
    "gtsinger": ("Real Human Studio", "human"),
    "suno": ("Suno Custom Characters", "suno"),
}


def _midi_to_note_label(midi: int) -> str:
    note = _NOTE_NAMES_SHARP[midi % 12]
    octave = (midi // 12) - 1
    return f"{note}{octave}"


def load_synced_voice_roster(voices_json_path: Path = VOICES_JSON_PATH) -> List[Dict[str, Any]]:
    """Build VOICE_ROSTER directly from models/voices.json so there is zero metadata drift."""
    with voices_json_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    raw_voices = manifest.get("voices")
    if not isinstance(raw_voices, list) or not raw_voices:
        raise ValueError(f"Invalid voices manifest: {voices_json_path}")

    roster: List[Dict[str, Any]] = []
    for entry in sorted(raw_voices, key=lambda v: int(v["id"])):
        vid = int(entry["id"])
        category = str(entry.get("category", "synthv2"))
        group_label, group_id = _CATEGORY_TO_GROUP.get(category, ("Voices", category))
        midi_range = entry.get("midi_range")
        if not isinstance(midi_range, list) or len(midi_range) != 2:
            raise ValueError(f"Invalid midi_range for voice id={vid} in {voices_json_path}")
        midi_lo = int(midi_range[0])
        midi_hi = int(midi_range[1])
        mid = (midi_lo + midi_hi) // 2
        hint = _VOICE_DEFAULT_MIDI_HINTS.get(vid, mid)
        default_midi = max(midi_lo, min(midi_hi, hint))
        lang = str(entry["language"])
        desc = str(entry["description"])

        item: Dict[str, Any] = {
            "id": vid,
            "slug": str(entry["slug"]),
            "display_name": str(entry["display_name"]),
            "group": group_label,
            "group_id": group_id,
            "category": category,
            "voice_type": desc,
            "lang": lang,
            "language": lang,
            "midi_lo": midi_lo,
            "midi_hi": midi_hi,
            "range_label": f"{_midi_to_note_label(midi_lo)}–{_midi_to_note_label(midi_hi)}",
            "default_midi": default_midi,
            "recommended_clean_studio": float(entry.get("recommended_clean_studio", 1.0)),
            "accent": _VOICE_ACCENTS.get(vid, "#22d3ee"),
            "description": desc,
            "tagline": desc,
        }
        for extra_key in ("corpus_phrases", "corpus_seconds", "val_metrics"):
            if extra_key in entry:
                item[extra_key] = entry[extra_key]
        roster.append(item)
    return roster


VOICE_ROSTER: List[Dict[str, Any]] = load_synced_voice_roster()

SLUG_TO_ID: Dict[str, int] = {v["slug"].lower(): v["id"] for v in VOICE_ROSTER}
ALIAS_TO_ID: Dict[str, int] = {
    "natalie": 0, "hayden": 1, "ritchy": 2, "sheena": 3, "moxu": 4, "nyl": 6,
    "adiz": 8, "jlee": 9, "jtan": 10, "kenn": 11, "mcur": 12, "mpol": 13,
    "mpur": 14, "njat": 15, "pmar": 16, "samf": 17, "vkow": 18, "zhiy": 19,
    "en_alto_1": 20, "alto": 20, "en_tenor_1": 21, "tenor": 21,
    "anyone": 22, "silence": 23, "want": 24, "hereboy": 25, "mystic": 26,
    "weekend": 27, "snalla": 28, "skynda": 28,
}

# =============================================================================
# Curated Musical Phrase Presets (Featuring 8 Song-Swap Presets + Studio Drills)
# =============================================================================
PRESETS: List[Dict[str, Any]] = [
    # --- Song-Swap Presets (Sing ANY song with ANY of the 29 voices!) ---
    {
        "id": "swap_singing_in_silence",
        "name": "Song-Swap · Singing in Silence (SH / S / CH Drill)",
        "short_label": "Singing in Silence",
        "category": "Song-Swap Presets",
        "song_swap": True,
        "lang": "en",
        "lyrics": "sharp sparks shift sheets catch ing sta tic in my chest",
        "midi_csv": "64,67,69,67,64,62,64,67,64,62,60",
        "phonemes_score": "",
        "tempo": 106,
        "breath": 0.18,
        "tension": 0.18,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "suno_silence",
        "notes": "High-density /ʃ/, /s/, and /tʃ/ phonetic drill from Singing in Silence.",
    },
    {
        "id": "swap_snalla_skynda",
        "name": "Song-Swap · Snälla Skynda Inte (Swedish Chorus)",
        "short_label": "Snälla Skynda (SV)",
        "category": "Song-Swap Presets",
        "song_swap": True,
        "lang": "sv",
        "lyrics": "Snälla skynda inte jag är nästan klar",
        "midi_csv": "67,64,67,69,67,64,62,64,67,65,64",
        "phonemes_score": (
            "br 0 0.14; s n eh l 67 0.24; aa 64 0.22; sh uw n 67 0.26; d aa 69 0.24; "
            "iy n 67 0.22; t eh 64 0.34; y aa g 62 0.20; eh r 64 0.20; "
            "n eh s 67 0.24; t aa n 65 0.22; k l aa r 64 0.48; sil 0 0.15"
        ),
        "tempo": 94,
        "breath": 0.34,
        "tension": -0.05,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "suno_snalla",
        "notes": "Swedish dream-pop chorus with exact verified ARPAbet phoneme score.",
    },
    {
        "id": "swap_weekend_sv",
        "name": "Song-Swap · Weekend — Fredag Kväll (Swedish Chorus)",
        "short_label": "Weekend (SV)",
        "category": "Song-Swap Presets",
        "song_swap": True,
        "lang": "sv",
        "lyrics": "Fredag kväll lampor tänds staden vaknar dansar loss",
        "midi_csv": "62,64,67,69,67,64,67,69,71,69,67,64,62",
        "phonemes_score": (
            "br 0 0.12; f r eh 62 0.22; d aa g 64 0.22; k v eh l 67 0.30; "
            "l aa m 69 0.22; p ow r 67 0.22; t eh n d s 64 0.32; "
            "s t aa 67 0.22; d eh n 69 0.20; v aa k 71 0.24; n aa r 69 0.26; "
            "d aa n 67 0.22; s aa r 64 0.22; l ao s 62 0.44; sil 0 0.14"
        ),
        "tempo": 114,
        "breath": 0.18,
        "tension": 0.22,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "suno_weekend",
        "notes": "Upbeat Swedish pop chorus with exact verified ARPAbet phoneme score.",
    },
    {
        "id": "swap_want_chorus",
        "name": "Song-Swap · Want (Chorus)",
        "short_label": "Want",
        "category": "Song-Swap Presets",
        "song_swap": True,
        "lang": "en",
        "lyrics": "want to lose con trol some where re al to night",
        "midi_csv": "62,64,67,64,69,67,64,62,64,62,60",
        "phonemes_score": "",
        "tempo": 102,
        "breath": 0.32,
        "tension": 0.15,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "suno_want",
        "notes": "Nocturnal velvet pop chorus from Want.",
    },
    {
        "id": "swap_anyone_i_become",
        "name": "Song-Swap · Anyone I Become (Chorus)",
        "short_label": "Anyone I Become",
        "category": "Song-Swap Presets",
        "song_swap": True,
        "lang": "en",
        "lyrics": "a ny one i be come i will learn to drive",
        "midi_csv": "60,62,64,67,64,67,69,67,64,62,64",
        "phonemes_score": "",
        "tempo": 98,
        "breath": 0.28,
        "tension": 0.05,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "suno_anyone",
        "notes": "Confessional indie chorus from Anyone I Become.",
    },
    {
        "id": "swap_mystic_mormon",
        "name": "Song-Swap · Mystic Mormon (Chorus)",
        "short_label": "Mystic Mormon",
        "category": "Song-Swap Presets",
        "song_swap": True,
        "lang": "en",
        "lyrics": "mys tic mor mon in the tem ple spi rit falls",
        "midi_csv": "55,57,60,59,57,55,57,55,53,55,52",
        "phonemes_score": "",
        "tempo": 104,
        "breath": 0.16,
        "tension": 0.25,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "suno_mystic",
        "notes": "Cinematic narrative baritone chorus from Mystic Mormon.",
    },
    {
        "id": "swap_here_boy",
        "name": "Song-Swap · Here Boy (Hook)",
        "short_label": "Here Boy",
        "category": "Song-Swap Presets",
        "song_swap": True,
        "lang": "en",
        "lyrics": "here boy read the signs drop the hints like con fet ti",
        "midi_csv": "57,60,62,60,64,62,60,62,60,57,60,57",
        "phonemes_score": "",
        "tempo": 112,
        "breath": 0.14,
        "tension": 0.35,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "suno_hereboy",
        "notes": "Punchy alt-rock hook from Here Boy.",
    },
    {
        "id": "swap_codex_show_me_the_sea",
        "name": "Song-Swap · Show Me the Sea (Codex Signature)",
        "short_label": "Show Me the Sea",
        "category": "Song-Swap Presets",
        "song_swap": True,
        "lang": "en",
        "lyrics": "show me the sea where the shi ning wa ters glow",
        "midi_csv": "64,67,69,71,69,67,64,62,64,67,64",
        "phonemes_score": "",
        "tempo": 102,
        "breath": 0.22,
        "tension": 0.15,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "natalie_2",
        "notes": "Codex signature oceanic benchmark phrase.",
    },
    # --- Studio Benchmark & Expressive Drills ---
    {
        "id": "codex_shining_sea",
        "name": "She Sees the Shining Sea (Codex Benchmark)",
        "category": "Codex Benchmark",
        "lang": "en",
        "lyrics": "she sees the shi ning sea so sweet",
        "midi_csv": "64,67,69,67,64,62,64,67",
        "phonemes_score": "",
        "tempo": 104,
        "breath": 0.22,
        "tension": 0.10,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "natalie_2",
        "notes": "Canonical A/B sibilant + legato reference melody.",
    },
    {
        "id": "sibilant_seashells",
        "name": "She Sells Seashells (SH / S Drill)",
        "category": "Sibilant Stress Drill",
        "lang": "en",
        "lyrics": "she sells sea shells by the shi ning sea",
        "midi_csv": "64,67,69,67,64,62,64,67,64",
        "phonemes_score": "",
        "tempo": 108,
        "breath": 0.18,
        "tension": 0.15,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "gtsinger_EN-Alto-1",
        "notes": "Tests 2–4 kHz /ʃ/ vs 4–10 kHz /s/ spectral separation.",
    },
    {
        "id": "sibilant_sharp_shears",
        "name": "Choose Six Sharp Shears (CH / S / SH Drill)",
        "category": "Sibilant Stress Drill",
        "lang": "en",
        "lyrics": "choose six sharp shears catch such fresh fish",
        "midi_csv": "60,62,64,67,65,64,62,60",
        "phonemes_score": "",
        "tempo": 106,
        "breath": 0.15,
        "tension": 0.20,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "ritchy_2",
        "notes": "Affricate stop closures (/tʃ/) and high-density fricative clusters.",
    },
    {
        "id": "belt_silver_light",
        "name": "Show Me the Silver Light (Power Belt)",
        "category": "Belting",
        "lang": "en",
        "lyrics": "show me the sil ver light so high",
        "midi_csv": "62,65,69,72,70,69,67,72",
        "phonemes_score": "",
        "tempo": 98,
        "breath": 0.05,
        "tension": 0.85,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "solaria",
        "notes": "High-tension upper-mix belt (CC11 +0.85, low breath).",
    },
    {
        "id": "breath_soft_shadows",
        "name": "Soft Silver Shadows Shift (Breathy Whisper)",
        "category": "Breathy Whisper",
        "lang": "en",
        "lyrics": "soft sil ver sha dows shift smooth ly",
        "midi_csv": "62,64,62,60,59,60,62,60",
        "phonemes_score": "",
        "tempo": 84,
        "breath": 0.88,
        "tension": -0.45,
        "clean_studio": 1.0,
        "refine_steps": DEFAULT_REFINE_STEPS,
        "refine_sigma": DEFAULT_REFINE_SIGMA,
        "recommended_singer": "natalie_2",
        "notes": "Intimate close-mic whisper air (CC2 0.88, relaxed glottis).",
    },
]


# =============================================================================
# Model Inspection & Helpers
# =============================================================================
def inspect_flow2_header(path: Path) -> Optional[Dict[str, Any]]:
    """Read VOXFLOW2 64-byte header safely. Returns None if missing or incomplete."""
    try:
        if not path.is_file():
            return None
        size = path.stat().st_size
        if size < 1_000_000:
            return None
        with path.open("rb") as f:
            raw = f.read(64)
        if len(raw) < 64:
            return None
        magic, *vals = struct.unpack("<8s14I", raw)
        if magic != b"VOXFLOW2":
            return None
        return {
            "path": str(path),
            "filename": path.name,
            "magic": "VOXFLOW2",
            "n_singers": int(vals[0]),
            "n_phonemes": int(vals[1]),
            "singer_dim": int(vals[2]),
            "d_model": int(vals[4]),
            "n_mels": int(vals[11]),
            "sample_rate": int(vals[12]),
            "hop_length": int(vals[13]),
            "file_bytes": size,
            "file_mb": round(size / 1_000_000.0, 2),
            "mtime_ns": path.stat().st_mtime_ns,
        }
    except OSError:
        return None


def inspect_vocoder(path: Path, expected_magic: bytes) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "path": str(path),
        "filename": path.name,
        "available": False,
        "magic": expected_magic.decode("ascii", errors="ignore"),
        "file_mb": 0.0,
    }
    try:
        if path.is_file() and path.stat().st_size > 1024:
            with path.open("rb") as f:
                m = f.read(8)
            if m == expected_magic:
                size = path.stat().st_size
                info["available"] = True
                info["file_bytes"] = size
                info["file_mb"] = round(size / 1_000_000.0, 2)
                info["mtime_ns"] = path.stat().st_mtime_ns
    except OSError:
        pass
    return info


# =============================================================================
# Preset Vault (models/presets/ursula_presets_v1.json) & Prompt-to-Sliders
# =============================================================================
_PRESET_VAULT_CACHE: Optional[Tuple[int, int, Dict[str, Any]]] = None

_MODE_PRIORITY: Dict[str, int] = {"bright": 1, "soft": 2, "power": 3, "deadpan": 4}
_ZERO_OVERRIDE_BASELINES: Dict[str, float] = {"vibrato_rate_hz": 5.3}

_QUALIFIER_SCALES: Dict[str, Optional[float]] = {
    "touch of": 0.5,
    "hint of": 0.5,
    "slightly": 0.5,
    "subtle": 0.5,
    "very": 1.5,
    "super": 1.5,
    "ultra": 1.5,
    "heavy": 1.5,
    "extra": 1.5,
    "less": -0.6,
    "reduce": -0.6,
    "no": None,       # None = hard override to neutral/0.0
    "zero": None,
    "without": None,
}
_QUALIFIER_STOPWORDS = {"a", "an", "the", "of", "bit", "little", "with", "and", "more"}

# Canonical phrase table mirroring docs/moonshots/ursula-worldclass-vst/PRESETS_AND_VST_SPEC.md §3.2
_PROMPT_RULES: Dict[str, Dict[str, Any]] = {}


def _reg_rule(
    phrases: Tuple[str, ...],
    *,
    deltas: Optional[Dict[str, float]] = None,
    overrides: Optional[Dict[str, float]] = None,
    mode: Optional[str] = None,
    mode_if_unset: Optional[str] = None,
    voice_id: Optional[int] = None,
    vocoder: Optional[str] = None,
) -> None:
    spec: Dict[str, Any] = {
        "deltas": dict(deltas or {}),
        "overrides": dict(overrides or {}),
        "mode": mode,
        "mode_if_unset": mode_if_unset,
        "voice_id": voice_id,
        "vocoder": vocoder,
    }
    for p in phrases:
        _PROMPT_RULES[p] = spec


_reg_rule(("warm", "warmer", "cozy", "rounded", "analog"),
          deltas={"chest_weight": 0.25, "brightness": -0.20, "tension": -0.05})
_reg_rule(("smoky", "raspy", "husky", "gritty"),
          deltas={"fry": 0.15, "brightness": -0.10, "breath": 0.10, "chest_weight": 0.10})
_reg_rule(("breathy", "airy"),
          deltas={"breath": 0.30, "air": 0.20, "tension": -0.15}, mode_if_unset="soft")
_reg_rule(("whisper", "intimate", "close", "close-mic", "close mic", "asmr"),
          deltas={"breath": 0.45, "tension": -0.35, "air": 0.25, "vibrato_depth": -0.25, "gain_db": 1.5},
          mode="soft")
_reg_rule(("bright", "brighter", "crisp", "crispy", "sparkly", "present"),
          deltas={"brightness": 0.30, "air": 0.25, "chest_weight": -0.10}, mode_if_unset="bright")
_reg_rule(("dark", "darker", "moody", "noir", "deep"),
          deltas={"brightness": -0.35, "chest_weight": 0.30, "formant_shift_st": -0.8, "air": -0.15})
_reg_rule(("glass", "glassy", "crystalline", "shimmer", "ethereal"),
          deltas={"air": 0.40, "brightness": 0.30, "chest_weight": -0.30, "double_width": 0.15})
_reg_rule(("velvet", "silky", "lush", "smooth"),
          deltas={"brightness": -0.10, "chest_weight": 0.15, "breath": 0.12, "tension": -0.10})
_reg_rule(("powerful", "power", "belt", "belting", "stadium", "arena", "anthem"),
          deltas={"tension": 0.50, "chest_weight": 0.25, "breath": -0.15, "brightness": 0.20},
          mode="power")
_reg_rule(("opera", "operatic", "classical", "ring"),
          deltas={"tension": 0.45, "vibrato_depth": 0.80, "vibrato_rate_hz": 0.5, "chest_weight": 0.30, "breath": -0.12},
          mode="power")
_reg_rule(("soul", "soulful", "r&b", "rnb"),
          deltas={"chest_weight": 0.25, "scoop": 0.35, "vibrato_depth": 0.25, "brightness": -0.12})
_reg_rule(("deadpan", "robot", "robotic", "tuned", "rap", "chant", "straight"),
          overrides={"vibrato_depth": 0.0, "scoop": 0.0, "flip": 0.0}, mode="deadpan")
_reg_rule(("zero vibrato", "no vibrato", "without vibrato", "flat"),
          overrides={"vibrato_depth": 0.0})
_reg_rule(("no scoop", "zero scoop", "without scoop"), overrides={"scoop": 0.0})
_reg_rule(("no flip", "zero flip", "without flip"), overrides={"flip": 0.0})
_reg_rule(("no fry", "zero fry", "without fry"), overrides={"fry": 0.0})
_reg_rule(("no breath", "zero breath", "without breath"), overrides={"breath": 0.0})
_reg_rule(("no air", "zero air", "without air"), overrides={"air": 0.0})
_reg_rule(("no double", "zero double", "without double"), overrides={"double_width": 0.0})
_reg_rule(("wide", "double", "double tracked", "double-tracked", "chorus", "choir", "ensemble"),
          deltas={"double_width": 0.75})
_reg_rule(("mono", "dry", "centered"), overrides={"double_width": 0.0})
_reg_rule(("bigger", "older", "masculine", "heavier", "chest"),
          deltas={"formant_shift_st": -1.5, "chest_weight": 0.25})
_reg_rule(("smaller", "younger", "cute", "anime", "j-pop", "jpop", "hyperpop"),
          deltas={"formant_shift_st": 1.8, "brightness": 0.30, "chest_weight": -0.25, "flip": 0.30})
_reg_rule(("retro", "vintage", "lofi", "lo-fi", "vocalizer", "nsf"),
          deltas={"brightness": -0.25, "air": -0.20}, vocoder="retro")
_reg_rule(("swedish", "nordic", "sv"), voice_id=28)
_reg_rule(("alto",), voice_id=20)
_reg_rule(("soprano",), voice_id=0)
_reg_rule(("tenor",), voice_id=1)
_reg_rule(("baritone",), voice_id=22)
_reg_rule(("bass",), voice_id=11)

_PROMPT_RULE_TOKENS: List[Tuple[Tuple[str, ...], str]] = sorted(
    ((tuple(phrase.split()), phrase) for phrase in _PROMPT_RULES),
    key=lambda pair: (-len(pair[0]), -len(pair[1])),
)


def load_presets_vault(path: Path = PRESETS_VAULT_PATH) -> Dict[str, Any]:
    """Load and cache models/presets/ursula_presets_v1.json by (mtime_ns, size)."""
    global _PRESET_VAULT_CACHE
    st = path.stat()
    key = (st.st_mtime_ns, st.st_size)
    if _PRESET_VAULT_CACHE is not None and _PRESET_VAULT_CACHE[:2] == key:
        return _PRESET_VAULT_CACHE[2]
    with path.open("r", encoding="utf-8") as f:
        vault = json.load(f)
    if not isinstance(vault, dict) or not isinstance(vault.get("presets"), list):
        raise ValueError(f"Invalid presets vault: {path}")
    _PRESET_VAULT_CACHE = (key[0], key[1], vault)
    return vault


def _clamp_slider_map(sliders: Dict[str, Any], registry: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, spec in registry.items():
        if "enum" in spec:
            allowed = list(spec["enum"])
            val = sliders.get(name, spec["default"])
            out[name] = val if val in allowed else spec["default"]
            continue
        default_val = DEFAULT_REFINE_SIGMA if name == "refine_sigma" else spec["default"]
        raw = sliders.get(name, default_val)
        lo = float(spec["min"])
        hi = float(spec["max"])
        if spec.get("taper") == "linear_int":
            out[name] = clamp_int(round(float(raw)) if isinstance(raw, (int, float)) else raw, int(lo), int(hi), int(default_val))
        else:
            out[name] = round(clamp_float(raw, lo, hi, float(default_val)), 4)
    return out


def _baseline_sliders(registry: Dict[str, Any]) -> Dict[str, Any]:
    base: Dict[str, Any] = {}
    for name, spec in registry.items():
        if name == "refine_sigma":
            base[name] = DEFAULT_REFINE_SIGMA
        else:
            base[name] = spec["default"]
    return _clamp_slider_map(base, registry)


def _find_preset_entry(vault: Dict[str, Any], preset_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if preset_id is None:
        return None
    if not isinstance(preset_id, str):
        raise ValueError(f"Invalid preset_id '{preset_id}'. Expected a string preset identifier.")
    pid = preset_id.strip()
    if not pid:
        return None
    for entry in vault.get("presets", []):
        if entry.get("id") == pid:
            return entry
    raise ValueError(f"Unknown preset_id '{pid}'.")


def compile_prompt_to_sliders(
    prompt: Any,
    preset_id: Any = None,
    lock_voice: bool = False,
) -> Dict[str, Any]:
    """Deterministically compile a natural-language prompt into clamped Ursula slider values."""
    if prompt is None:
        prompt_text = ""
    elif isinstance(prompt, str):
        prompt_text = prompt
    else:
        raise ValueError("Field 'prompt' must be a string.")

    vault = load_presets_vault()
    registry = vault["slider_registry"]
    preset_entry = _find_preset_entry(vault, preset_id if preset_id is not None else None)
    resolved_preset_id = preset_entry["id"] if preset_entry is not None else None

    if preset_entry is not None:
        base_sliders = _clamp_slider_map(dict(preset_entry.get("sliders", {})), registry)
    else:
        base_sliders = _baseline_sliders(registry)

    sliders: Dict[str, Any] = dict(base_sliders)
    deltas_acc: Dict[str, float] = {}
    overrides: Dict[str, float] = {}
    matched_rules: List[Dict[str, Any]] = []
    unmatched_tokens: List[str] = []

    explicit_modes: List[str] = []
    fallback_modes: List[str] = []
    voice_id_change: Optional[int] = None
    vocoder_change: Optional[str] = None

    # Normalize: lowercase, strip punctuation except +/-/&, collapse whitespace
    norm = re.sub(r"[^a-z0-9+\-&\s]", " ", prompt_text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    tokens = norm.split() if norm else []

    def _consume_qualifier(idx: int) -> Tuple[Optional[str], float, bool]:
        """Inspect 1..2 tokens preceding idx for qualifier scale (returns label, scale, hard_zero)."""
        if idx <= 0:
            return None, 1.0, False
        if idx >= 2:
            two = f"{tokens[idx - 2]} {tokens[idx - 1]}"
            if two in _QUALIFIER_SCALES:
                sc = _QUALIFIER_SCALES[two]
                return two, (0.0 if sc is None else sc), (sc is None)
        one = tokens[idx - 1]
        if one in _QUALIFIER_SCALES:
            sc = _QUALIFIER_SCALES[one]
            return one, (0.0 if sc is None else sc), (sc is None)
        return None, 1.0, False

    def _token_used_as_qualifier(idx: int, consumed: set[int]) -> bool:
        return idx in consumed

    consumed_qual_indices: set[int] = set()
    i = 0
    while i < len(tokens):
        matched_phrase: Optional[str] = None
        matched_len = 0
        for pat_toks, phrase in _PROMPT_RULE_TOKENS:
            plen = len(pat_toks)
            if i + plen <= len(tokens) and tuple(tokens[i : i + plen]) == pat_toks:
                matched_phrase = phrase
                matched_len = plen
                break
        if matched_phrase is None:
            i += 1
            continue

        rule = _PROMPT_RULES[matched_phrase]
        qual_label, scale, hard_zero = _consume_qualifier(i)
        if qual_label is not None:
            q_len = len(qual_label.split())
            for qi in range(i - q_len, i):
                consumed_qual_indices.add(qi)

        applied_deltas: Dict[str, float] = {}
        applied_overrides: Dict[str, float] = {}
        if hard_zero:
            for sname in rule["deltas"]:
                target = _ZERO_OVERRIDE_BASELINES.get(sname, 0.0)
                overrides[sname] = target
                applied_overrides[sname] = target
            for sname, val in rule["overrides"].items():
                overrides[sname] = val
                applied_overrides[sname] = val
        else:
            for sname, dval in rule["deltas"].items():
                scaled = round(dval * scale, 4)
                deltas_acc[sname] = round(deltas_acc.get(sname, 0.0) + scaled, 4)
                applied_deltas[sname] = scaled
            for sname, val in rule["overrides"].items():
                overrides[sname] = val
                applied_overrides[sname] = val

        r_mode = rule["mode"]
        r_mode_fb = rule["mode_if_unset"]
        if not hard_zero:
            if r_mode:
                explicit_modes.append(r_mode)
            elif r_mode_fb:
                fallback_modes.append(r_mode_fb)

        r_voice = rule["voice_id"] if (not lock_voice and not hard_zero) else None
        if r_voice is not None:
            voice_id_change = r_voice
        r_voc = rule["vocoder"] if not hard_zero else None
        if r_voc is not None:
            vocoder_change = r_voc

        matched_rules.append({
            "phrase": matched_phrase,
            "qualifier": qual_label,
            "scale": 0.0 if hard_zero else scale,
            "deltas": applied_deltas,
            "overrides": applied_overrides,
            "mode": r_mode or r_mode_fb if not hard_zero else None,
            "voice_id": r_voice,
            "vocoder": r_voc,
        })
        i += matched_len

    # Identify unmatched tokens honestly (skipping matched spans, qualifiers, and stopwords)
    matched_indices: set[int] = set()
    j = 0
    while j < len(tokens):
        hit_len = 0
        for pat_toks, _phrase in _PROMPT_RULE_TOKENS:
            plen = len(pat_toks)
            if j + plen <= len(tokens) and tuple(tokens[j : j + plen]) == pat_toks:
                hit_len = plen
                break
        if hit_len:
            matched_indices.update(range(j, j + hit_len))
            j += hit_len
        else:
            j += 1
    for idx, tok in enumerate(tokens):
        if idx in matched_indices or _token_used_as_qualifier(idx, consumed_qual_indices):
            continue
        if tok in _QUALIFIER_STOPWORDS:
            continue
        unmatched_tokens.append(tok)

    # Apply additive deltas then explicit overrides, and clamp strictly to registry bounds
    for sname, dval in deltas_acc.items():
        sliders[sname] = float(sliders[sname]) + dval
    for sname, oval in overrides.items():
        sliders[sname] = oval

    mode_change: Optional[str] = None
    if explicit_modes:
        best_mode = explicit_modes[0]
        for m in explicit_modes[1:]:
            if _MODE_PRIORITY.get(m, 0) >= _MODE_PRIORITY.get(best_mode, 0):
                best_mode = m
        mode_change = best_mode
    elif fallback_modes:
        mode_change = fallback_modes[-1]

    if mode_change is not None:
        sliders["mode"] = mode_change

    sliders = _clamp_slider_map(sliders, registry)
    effective_deltas: Dict[str, float] = {}
    for name, spec in registry.items():
        if "enum" in spec:
            continue
        diff = round(float(sliders[name]) - float(base_sliders[name]), 4)
        if abs(diff) > 1e-9:
            effective_deltas[name] = diff

    return {
        "ok": True,
        "prompt": prompt_text,
        "preset_id": resolved_preset_id,
        "sliders": sliders,
        "deltas": effective_deltas,
        "matched_rules": matched_rules,
        "mode_change": mode_change,
        "voice_id_change": voice_id_change,
        "vocoder_change": vocoder_change,
        "unmatched_tokens": unmatched_tokens,
    }


def resolve_synthesis_controls(
    payload: Dict[str, Any],
    default_breath: float,
) -> Dict[str, Any]:
    """Resolve optional preset_id + prompt defaults and explicit payload overrides."""
    raw_pid = payload.get("preset_id")
    raw_prompt = payload.get("prompt")
    has_preset = isinstance(raw_pid, str) and bool(raw_pid.strip())
    if raw_pid is not None and not isinstance(raw_pid, str):
        raise ValueError(f"Invalid preset_id '{raw_pid}'. Expected a string.")
    if raw_prompt is not None and not isinstance(raw_prompt, str):
        raise ValueError("Field 'prompt' must be a string.")
    has_prompt = isinstance(raw_prompt, str) and bool(raw_prompt.strip())
    lock_voice = bool(payload.get("lock_voice", False))

    vault = load_presets_vault()
    registry = vault["slider_registry"]
    preset_entry = _find_preset_entry(vault, raw_pid if has_preset else None)
    compiled = compile_prompt_to_sliders(
        raw_prompt if has_prompt else "",
        preset_id=preset_entry["id"] if preset_entry is not None else None,
        lock_voice=lock_voice,
    )
    sliders: Dict[str, Any] = dict(compiled["sliders"])

    # Determine voice_id / vocoder defaults from preset then prompt hint
    default_singer: Any = 0
    default_vocoder = "studio"
    if preset_entry is not None:
        default_singer = preset_entry["voice_id"]
        default_vocoder = str(preset_entry.get("vocoder", "studio"))
    if compiled["voice_id_change"] is not None:
        default_singer = compiled["voice_id_change"]
    if compiled["vocoder_change"] is not None:
        default_vocoder = compiled["vocoder_change"]

    raw_singer = payload.get("singer")
    singer_arg = default_singer if (raw_singer is None or (isinstance(raw_singer, str) and not raw_singer.strip())) else raw_singer
    raw_voc = payload.get("vocoder")
    vocoder_arg = default_vocoder if (raw_voc is None or (isinstance(raw_voc, str) and not raw_voc.strip())) else raw_voc

    use_slider_defaults = has_preset or has_prompt
    breath_src = payload["breath"] if ("breath" in payload and payload["breath"] is not None) else (
        sliders["breath"] if use_slider_defaults else default_breath
    )
    tension_src = payload["tension"] if ("tension" in payload and payload["tension"] is not None) else sliders["tension"]
    clean_src = payload["clean_studio"] if ("clean_studio" in payload and payload["clean_studio"] is not None) else sliders["clean_studio"]
    steps_src = payload["refine_steps"] if ("refine_steps" in payload and payload["refine_steps"] is not None) else sliders["refine_steps"]
    sigma_src = payload["refine_sigma"] if ("refine_sigma" in payload and payload["refine_sigma"] is not None) else (
        sliders["refine_sigma"] if use_slider_defaults else DEFAULT_REFINE_SIGMA
    )
    if "double_track" in payload and payload["double_track"] is not None:
        double_track = bool(payload["double_track"])
    elif use_slider_defaults:
        double_track = float(sliders["double_width"]) > 0.0
    else:
        double_track = False

    breath = clamp_float(breath_src, 0.0, 1.0, default_breath)
    tension = clamp_float(tension_src, -1.0, 1.0, 0.0)
    clean_studio = clamp_float(clean_src, 0.0, 1.0, 1.0)
    refine_steps = clamp_int(steps_src, 0, 32, DEFAULT_REFINE_STEPS)
    refine_sigma = clamp_float(sigma_src, 0.0, 1.0, DEFAULT_REFINE_SIGMA)

    sliders["breath"] = round(breath, 4)
    sliders["tension"] = round(tension, 4)
    sliders["clean_studio"] = round(clean_studio, 4)
    sliders["refine_steps"] = refine_steps
    sliders["refine_sigma"] = round(refine_sigma, 4)
    sliders = _clamp_slider_map(sliders, registry)

    return {
        "preset_id": compiled["preset_id"],
        "prompt": raw_prompt.strip() if has_prompt else None,
        "sliders": sliders,
        "matched_rules": compiled["matched_rules"],
        "singer_arg": singer_arg,
        "vocoder_arg": vocoder_arg,
        "breath": breath,
        "tension": tension,
        "clean_studio": clean_studio,
        "refine_steps": refine_steps,
        "refine_sigma": refine_sigma,
        "double_track": double_track,
    }


def build_presets_response() -> Dict[str, Any]:
    """Serve models/presets/ursula_presets_v1.json enriched with live routing & availability."""
    vault = load_presets_vault()
    models = detect_active_models()
    vocoders = models["vocoders"]
    cli_flags = get_cli_supported_flags()

    enriched_presets: List[Dict[str, Any]] = []
    for raw in vault.get("presets", []):
        item = dict(raw)
        vid = int(item["voice_id"])
        voc_mode = str(item.get("vocoder", "studio")).strip().lower()
        voc_info = vocoders["retro_lofi"] if voc_mode in ("retro", "retro_lofi", "nsf", "lofi") else vocoders["studio_48k"]
        voc_ok = bool(voc_info.get("available"))
        try:
            route = resolve_flow_model(vid, models)
            flow_ok = True
            flow_model = route["model_used"]
            model_key = route["model_key"]
            preview = bool(route["preview"] or item.get("preview", False))
            model_note = route["model_note"]
        except (ValueError, FileNotFoundError) as exc:
            flow_ok = False
            flow_model = None
            model_key = None
            preview = bool(item.get("preview", False) or vid > BASE_22_MAX_SINGER_ID)
            model_note = str(exc)

        available = flow_ok and voc_ok
        item["available"] = available
        item["flow_model"] = flow_model
        item["model_key"] = model_key
        item["model_matches_spec"] = (flow_model == item.get("model_file"))
        item["preview"] = preview
        item["model_note"] = model_note
        item["vocoder_available"] = voc_ok
        item["routing_status"] = ("preview" if preview else "ready") if available else "unavailable"
        enriched_presets.append(item)

    routing_policy = dict(vault.get("routing_policy", {}))
    routing_policy["spec_default_refine_sigma"] = routing_policy.get("default_refine_sigma")
    routing_policy["default_refine_sigma"] = DEFAULT_REFINE_SIGMA
    routing_policy["wav_format_cli_supported"] = cli_flags["wav_format"]
    routing_policy["preset_cli_supported"] = cli_flags["preset"]
    routing_policy["prompt_cli_supported"] = cli_flags["prompt"]
    routing_policy["shell_cli_supported"] = cli_flags["shell"]
    routing_policy["physics_cli_supported"] = cli_flags["physics"]
    routing_policy["default_physics_preset"] = DEFAULT_PHYSICS_PRESET
    routing_policy["physics_presets"] = list(PHYSICS_PRESETS)

    return {
        "ok": True,
        "schema": vault.get("schema", "ursula/presets/v1"),
        "version": vault.get("version", "1.0.0"),
        "generated_from": vault.get("generated_from"),
        "routing_policy": routing_policy,
        "routing_status": {
            "active_flow_model": models["active_flow"]["filename"],
            "has_flow2_22": models["has_flow2_22"],
            "has_flow2_29": models["has_flow2_29"],
            "binary_available": models["binary_available"],
            "vocoders": vocoders,
            "wav_format_cli_supported": cli_flags["wav_format"],
            "preset_cli_supported": cli_flags["preset"],
            "prompt_cli_supported": cli_flags["prompt"],
            "shell_cli_supported": cli_flags["shell"],
            "physics_cli_supported": cli_flags["physics"],
        },
        "slider_registry": vault.get("slider_registry", {}),
        "total_presets": len(enriched_presets),
        "presets": enriched_presets,
        "phrase_presets": PRESETS,
    }


def get_cli_supported_flags() -> Dict[str, bool]:
    """Detect optional flags (--wav-format, --preset, --prompt, --shell, --physics) advertised by the ursula binary."""
    global _CLI_FLAGS_CACHE
    empty = {"wav_format": False, "preset": False, "prompt": False, "shell": False, "physics": False}
    try:
        st = URSULA_BIN.stat()
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return empty
    if _CLI_FLAGS_CACHE is not None and _CLI_FLAGS_CACHE[:2] == key:
        return dict(_CLI_FLAGS_CACHE[2])
    flags = dict(empty)
    try:
        proc = subprocess.run(
            [str(URSULA_BIN), "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            check=False,
        )
        help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        flags["wav_format"] = bool(re.search(r"(?:^|\s)--wav-format(?:\s|$|=)", help_text))
        flags["preset"] = bool(re.search(r"(?:^|\s)--preset(?:\s|$|=)", help_text))
        flags["prompt"] = bool(re.search(r"(?:^|\s)--prompt(?:\s|$|=)", help_text))
        has_shell = bool(re.search(r"(?:^|\s)--shell(?:\s|$|=)", help_text))
        has_physics = bool(re.search(r"(?:^|\s)--physics(?:\s|$|=)", help_text))
        if not has_shell or not has_physics:
            proc_sing = subprocess.run(
                [str(URSULA_BIN), "sing", "--help"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
                check=False,
            )
            sing_help = (proc_sing.stdout or "") + "\n" + (proc_sing.stderr or "")
            if not has_shell:
                has_shell = bool(re.search(r"(?:^|\s)--shell(?:\s|$|=)", sing_help))
            if not has_physics:
                has_physics = bool(re.search(r"(?:^|\s)--physics(?:\s|$|=)", sing_help))
        flags["shell"] = has_shell
        flags["physics"] = has_physics
    except (OSError, subprocess.SubprocessError):
        flags = dict(empty)
    _CLI_FLAGS_CACHE = (key[0], key[1], flags)
    return dict(flags)


def supports_wav_format_flag() -> bool:
    """Detect whether the compiled ursula binary advertises --wav-format."""
    return get_cli_supported_flags()["wav_format"]


def resolve_wav_format(
    wav_format_req: Any,
    cli_supported: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate optional wav_format (pcm16|pcm24|f32) and gate --wav-format on CLI support."""
    if wav_format_req is None or (isinstance(wav_format_req, str) and not wav_format_req.strip()):
        requested = DEFAULT_WAV_FORMAT
    elif isinstance(wav_format_req, (bool, dict, list)):
        raise ValueError(
            f"Invalid wav_format '{wav_format_req}'. Allowed: {', '.join(ALLOWED_WAV_FORMATS)}."
        )
    else:
        requested = str(wav_format_req).strip().lower()
    if requested not in ALLOWED_WAV_FORMATS:
        raise ValueError(
            f"Unknown wav_format '{wav_format_req}'. Allowed: {', '.join(ALLOWED_WAV_FORMATS)}."
        )
    if cli_supported is None:
        cli_supported = supports_wav_format_flag()
    if requested != DEFAULT_WAV_FORMAT and not cli_supported:
        return {
            "wav_format": DEFAULT_WAV_FORMAT,
            "wav_format_requested": requested,
            "cli_flag": None,
            "wav_format_fallback": True,
        }
    return {
        "wav_format": requested,
        "wav_format_requested": requested,
        "cli_flag": ["--wav-format", requested] if cli_supported else None,
        "wav_format_fallback": False,
    }


def resolve_physics_preset(
    physics_req: Any,
    cli_supported: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate optional physics sculpt preset and gate --physics on CLI support."""
    if physics_req is None or (isinstance(physics_req, str) and not physics_req.strip()):
        preset = DEFAULT_PHYSICS_PRESET
    elif not isinstance(physics_req, str):
        raise ValueError(
            f"Invalid physics preset '{physics_req}'. Allowed: {', '.join(PHYSICS_PRESETS)}."
        )
    else:
        preset = physics_req.strip().lower()
    if preset not in PHYSICS_PRESETS:
        raise ValueError(
            f"Unknown physics preset '{physics_req}'. Allowed: {', '.join(PHYSICS_PRESETS)}."
        )
    if cli_supported is None:
        cli_supported = get_cli_supported_flags()["physics"]
    pass_cli = bool(preset != "neutral" and cli_supported)
    return {
        "physics": preset,
        "cli_flag": ["--physics", preset] if pass_cli else None,
        "physics_cli_passed": pass_cli,
    }


def detect_active_models() -> Dict[str, Any]:
    """Inspect available VOXFLOW2 models, preferring ursula_flow2_22.bin as the base default."""
    m29 = inspect_flow2_header(FLOW2_29_PATH)
    m22 = inspect_flow2_header(FLOW2_22_PATH)
    active = m22 if m22 is not None else m29
    if active is None:
        raise FileNotFoundError(
            f"No valid VOXFLOW2 model found in {MODELS_DIR} "
            f"(expected {FLOW2_22_PATH.name} or {FLOW2_29_PATH.name})"
        )
    default_flow_key = "flow2_22" if m22 is not None else "flow2_29"
    n_singers_available = max((m["n_singers"] for m in (m22, m29) if m is not None), default=0)
    voc_studio_v2 = inspect_vocoder(VOCOS_V2_PATH, b"VOXVOC02")
    voc_studio_v2["label"] = "VOXVOC02-P2 48 kHz H=256"
    voc_studio_v1 = inspect_vocoder(VOCOS_48K_PATH, b"VOXVOC01")
    voc_studio_v1["label"] = "VOXVOC01 Legacy 48 kHz"
    voc_studio_default = voc_studio_v2 if voc_studio_v2["available"] else voc_studio_v1
    voc_retro = inspect_vocoder(RETRO_NSF_PATH, b"VOXNSF01")
    voc_retro["label"] = "VOXNSF01 Retro 1MB"
    cli_flags = get_cli_supported_flags()
    return {
        "active_flow": active,
        "default_flow_key": default_flow_key,
        "flow_models": {
            "flow2_22": m22,
            "flow2_29": m29,
        },
        "n_singers_available": n_singers_available,
        "has_flow2_29": m29 is not None,
        "has_flow2_22": m22 is not None,
        "vocoders": {
            "studio_v2": voc_studio_v2,
            "studio_48k": voc_studio_default,
            "studio_v1": voc_studio_v1,
            "retro_lofi": voc_retro,
        },
        "default_vocoder": "studio_v2" if voc_studio_v2["available"] else "studio_v1",
        "wav_format_cli_supported": cli_flags["wav_format"],
        "preset_cli_supported": cli_flags["preset"],
        "prompt_cli_supported": cli_flags["prompt"],
        "shell_cli_supported": cli_flags["shell"],
        "physics_cli_supported": cli_flags["physics"],
        "binary_available": URSULA_BIN.is_file() and os.access(URSULA_BIN, os.X_OK),
        "ab_room_available": (STUDIO_DIR / "ursula_ab.html").is_file(),
    }


def resolve_flow_model(
    sid: int,
    models: Dict[str, Any],
    model_req: Any = None,
) -> Dict[str, Any]:
    """Route singer IDs to the right VOXFLOW2 model with strict allowlist overrides.

    Policy:
      - Singer IDs 0..=21 -> ursula_flow2_22.bin (fallback to m29 only if m22 is missing).
      - Singer IDs 22..=28 -> ursula_flow2_29.bin (flagged preview=True).
      - Explicit override accepts only allowlisted model names (never arbitrary paths).
    """
    flow_models: Dict[str, Optional[Dict[str, Any]]] = models.get("flow_models") or {}
    m22 = flow_models.get("flow2_22")
    m29 = flow_models.get("flow2_29")

    if isinstance(model_req, (bool, dict, list)):
        raise ValueError(
            f"Invalid model override '{model_req}'. Allowed: auto, flow2_22, flow2_29."
        )
    raw_req = "" if model_req is None else str(model_req).strip().lower()
    override_used = False

    if raw_req in ("", "auto", "default"):
        if sid <= BASE_22_MAX_SINGER_ID:
            if m22 is not None:
                key, info = "flow2_22", m22
                note = ""
            elif m29 is not None:
                key, info = "flow2_29", m29
                note = (
                    "fallback: ursula_flow2_22.bin missing; using ursula_flow2_29.bin "
                    "(measured base-22 regression)"
                )
            else:
                raise FileNotFoundError(
                    f"No valid VOXFLOW2 model found for singer id={sid} in {MODELS_DIR}."
                )
        else:
            if m29 is not None:
                key, info = "flow2_29", m29
                note = "preview: Suno Custom expansion checkpoint (ursula_flow2_29.bin)"
            else:
                raise ValueError(
                    f"Voice id={sid} requires ursula_flow2_29.bin, which is not available."
                )
    else:
        if "/" in raw_req or "\\" in raw_req or ".." in raw_req or "\x00" in raw_req:
            raise ValueError(
                f"Invalid model override '{model_req}'. Arbitrary paths are not allowed; "
                "use 'auto', 'flow2_22', or 'flow2_29'."
            )
        canonical = FLOW_MODEL_ALIASES.get(raw_req)
        if canonical is None:
            raise ValueError(
                f"Unknown model override '{model_req}'. Allowed: auto, flow2_22, flow2_29."
            )
        info = flow_models.get(canonical)
        if info is None:
            raise FileNotFoundError(
                f"Requested model '{canonical}' ({ALLOWED_FLOW_MODELS[canonical].name}) is not available."
            )
        key = canonical
        override_used = True
        if key == "flow2_29" and sid <= BASE_22_MAX_SINGER_ID:
            note = (
                "override: ursula_flow2_29.bin selected for base-22 voice "
                "(measured regression vs ursula_flow2_22.bin)"
            )
        elif key == "flow2_29":
            note = "preview: Suno Custom expansion checkpoint (ursula_flow2_29.bin)"
        else:
            note = "override: ursula_flow2_22.bin"

    model_path = info.get("path")
    if model_path:
        try:
            Path(model_path).resolve().relative_to(MODELS_DIR.resolve())
        except Exception as exc:
            raise ValueError(
                f"Model path '{model_path}' is outside allowed models directory."
            ) from exc

    n_singers = int(info.get("n_singers", 0))
    if sid < 0 or sid >= n_singers:
        raise ValueError(
            f"Voice id={sid} is not supported by {info['filename']} (has {n_singers} voices)."
        )

    is_preview = (sid > BASE_22_MAX_SINGER_ID) or (key == "flow2_29")
    return {
        "model_key": key,
        "model_used": info["filename"],
        "flow_info": info,
        "override": override_used,
        "preview": is_preview,
        "model_note": note,
    }


def resolve_singer(singer_raw: Any) -> Tuple[int, Dict[str, Any]]:
    if isinstance(singer_raw, int):
        sid = singer_raw
    else:
        s = str(singer_raw or "0").strip().lower()
        if s.isdigit():
            sid = int(s)
        elif s in SLUG_TO_ID:
            sid = SLUG_TO_ID[s]
        else:
            norm = s.replace("-", "_")
            if norm in SLUG_TO_ID:
                sid = SLUG_TO_ID[norm]
            elif norm in ALIAS_TO_ID:
                sid = ALIAS_TO_ID[norm]
            else:
                raise ValueError(f"Unknown singer '{singer_raw}'")
    if not (0 <= sid < len(VOICE_ROSTER)):
        raise ValueError(f"Singer ID {sid} out of range (0..{len(VOICE_ROSTER) - 1})")
    return sid, VOICE_ROSTER[sid]


def clamp_float(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        x = float(val)
        if x != x:  # NaN
            return default
        return max(lo, min(hi, x))
    except (TypeError, ValueError):
        return default


def clamp_int(val: Any, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def parse_rust_stdout(stdout: str) -> Dict[str, Any]:
    """Parse duration_s, rtf, frames, sample_rate, engine from ursula stdout."""
    out: Dict[str, Any] = {}
    m_eng = re.search(r"\[([A-Z0-9_+]+\+[A-Z0-9_+]+)\]", stdout)
    if m_eng:
        out["engine"] = m_eng.group(1)
    m_dur = re.search(r"\(([0-9.]+)s\s*@\s*(\d+)\s*Hz,\s*(\d+)\s*frames,\s*RTF=([0-9.]+)x\)", stdout)
    if m_dur:
        out["duration_s"] = float(m_dur.group(1))
        out["sample_rate"] = int(m_dur.group(2))
        out["n_frames"] = int(m_dur.group(3))
        out["rtf"] = float(m_dur.group(4))
    return out


def _parse_riff_wav_meta(wav_path: Path) -> Dict[str, Any]:
    """Minimal stdlib RIFF/WAVE header parser supporting PCM16, PCM24, and IEEE float32."""
    file_size = wav_path.stat().st_size
    fmt_tag = 1
    nch = 1
    sr = 48000
    bits = 16
    block_align = 2
    data_size = 0
    with wav_path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[0:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError(f"Invalid WAV file: {wav_path}")
        while True:
            ch_hdr = f.read(8)
            if len(ch_hdr) < 8:
                break
            cid = ch_hdr[0:4]
            csz = struct.unpack("<I", ch_hdr[4:8])[0]
            if cid == b"fmt " and csz >= 16:
                body = f.read(csz)
                if len(body) >= 16:
                    fmt_tag, nch, sr, _byte_rate, block_align, bits = struct.unpack_from(
                        "<HHIIHH", body, 0
                    )
                if csz & 1:
                    f.seek(1, os.SEEK_CUR)
            elif cid == b"data":
                data_size = csz
                break
            else:
                f.seek(csz + (csz & 1), os.SEEK_CUR)
    nframes = data_size // block_align if block_align > 0 else 0
    dur_s = nframes / float(sr) if sr > 0 else 0.0
    wav_fmt = "f32" if (fmt_tag == 3 and bits == 32) else ("pcm24" if bits == 24 else "pcm16")
    return {
        "duration_s": round(dur_s, 3),
        "sample_rate": sr,
        "channels": nch,
        "n_samples": nframes,
        "file_bytes": file_size,
        "peak_linear": 0.0,
        "wav_format": wav_fmt,
    }


def inspect_and_gentle_normalize_wav(wav_path: Path) -> Dict[str, Any]:
    """Read WAV header stats; gently normalize only PCM16 renders if very quiet (< -14 dBFS)."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes) if sw == 2 else b""
    except wave.Error:
        return _parse_riff_wav_meta(wav_path)

    dur_s = nframes / float(sr) if sr > 0 else 0.0
    peak_norm = 0.0
    wav_fmt = "pcm24" if sw == 3 else ("f32" if sw == 4 else "pcm16")

    if sw == 2 and nframes > 0:
        samples = array.array("h")
        samples.frombytes(raw)
        if sys.byteorder == "big":
            samples.byteswap()
        peak = max((abs(x) for x in samples), default=0)
        peak_norm = peak / 32768.0
        # Gently boost very quiet studio renders (e.g. breathy whisper) up to -2.5 dBFS (~0.75)
        # without ever over-amplifying silence (peak > 0.015).
        if 0.015 < peak_norm < 0.22:
            gain = min(4.0, 0.72 / peak_norm)
            scaled = array.array("h", (max(-32767, min(32767, int(round(x * gain)))) for x in samples))
            if sys.byteorder == "big":
                scaled.byteswap()
            tmp = wav_path.with_suffix(".norm.wav")
            with wave.open(str(tmp), "wb") as out_wf:
                out_wf.setnchannels(nch)
                out_wf.setsampwidth(2)
                out_wf.setframerate(sr)
                out_wf.writeframes(scaled.tobytes())
            tmp.replace(wav_path)
            peak_norm = min(0.99, peak_norm * gain)

    return {
        "duration_s": round(dur_s, 3),
        "sample_rate": sr,
        "channels": nch,
        "n_samples": nframes,
        "file_bytes": wav_path.stat().st_size,
        "peak_linear": round(peak_norm, 4),
        "wav_format": wav_fmt,
    }


def prune_renders_dir() -> None:
    try:
        RENDERS_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted(RENDERS_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[MAX_CACHED_RENDERS:]:
            try:
                old.unlink()
            except OSError:
                pass
    except OSError:
        pass


def select_vocoder(models: Dict[str, Any], vocoder_req: str) -> Tuple[str, Dict[str, Any]]:
    mode = str(vocoder_req or "studio_v2").strip().lower()
    vocoders = models["vocoders"]
    if mode in ("retro", "retro_lofi", "nsf", "lofi", "voxnsf01"):
        v = vocoders["retro_lofi"]
        if not v["available"]:
            raise FileNotFoundError("Retro Vocalizer model (vox_nsf_human.bin) is not available.")
        return "retro", v
    if mode in ("studio_v1", "voxvoc01", "legacy", "v1"):
        v = vocoders.get("studio_v1") or vocoders["studio_48k"]
        if not v["available"]:
            raise FileNotFoundError("Legacy Studio 48k HNM-Vocos model (ursula_vocos_48k.bin) is not available.")
        return "studio_v1", v
    # Default / studio / studio_v2 / voxvoc02: prefer VOXVOC02-P2, fall back cleanly to VOXVOC01
    v2 = vocoders.get("studio_v2")
    if v2 and v2.get("available"):
        return "studio_v2", v2
    v1 = vocoders.get("studio_v1") or vocoders.get("studio_48k")
    if v1 and v1.get("available"):
        return "studio_v1", v1
    raise FileNotFoundError(
        "Studio 48k HNM-Vocos model (ursula_vocos_v2_48k.bin or ursula_vocos_48k.bin) is not available."
    )


def validate_shell_id(shell_id_raw: Any) -> Optional[str]:
    """Validate optional shell_id against [a-z0-9_-]+ to prevent path traversal."""
    if shell_id_raw is None:
        return None
    if not isinstance(shell_id_raw, str):
        raise ValueError("Invalid shell_id: must be a string matching [a-z0-9_-]+.")
    sid = shell_id_raw.strip()
    if not sid:
        return None
    if not SHELL_ID_RE.match(sid):
        raise ValueError(
            f"Invalid shell_id '{shell_id_raw}': only lowercase [a-z0-9_-] characters are allowed."
        )
    return sid


def resolve_shell_path(shell_id_raw: Any, must_exist: bool = True) -> Optional[Tuple[str, Path]]:
    """Resolve a validated shell_id strictly inside STUDIO_DIR/shells/."""
    sid = validate_shell_id(shell_id_raw)
    if sid is None:
        return None
    SHELLS_DIR.mkdir(parents=True, exist_ok=True)
    candidate = (SHELLS_DIR / f"{sid}.shell").resolve()
    try:
        candidate.relative_to(SHELLS_DIR.resolve())
    except Exception as exc:
        raise ValueError(f"Shell path for '{sid}' escaped allowed shells directory.") from exc
    if must_exist and not candidate.is_file():
        raise FileNotFoundError(f"Cloned voice shell '{sid}' not found.")
    return sid, candidate


def sanitize_shell_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "_", (name or "").strip().lower()).strip("_-")
    if not slug:
        slug = f"voice_{int(time.time())}"
    return slug[:48]


def list_saved_shells() -> Dict[str, Any]:
    """List saved .shell files in STUDIO_DIR/shells."""
    SHELLS_DIR.mkdir(parents=True, exist_ok=True)
    shells: List[Dict[str, Any]] = []
    for p in sorted(SHELLS_DIR.glob("*.shell"), key=lambda x: x.stat().st_mtime, reverse=True):
        if not p.is_file():
            continue
        stem = p.stem
        if not SHELL_ID_RE.match(stem):
            continue
        st = p.stat()
        display_name = stem
        try:
            if st.st_size <= 1_048_576:
                raw = p.read_bytes()
                if raw.lstrip().startswith(b"{"):
                    meta = json.loads(raw.decode("utf-8", errors="ignore"))
                    if isinstance(meta, dict) and isinstance(meta.get("name"), str) and meta["name"].strip():
                        display_name = meta["name"].strip()
        except Exception:
            pass
        shells.append({
            "shell_id": stem,
            "name": display_name,
            "filename": p.name,
            "file_bytes": st.st_size,
            "mtime": int(st.st_mtime),
        })
    return {
        "ok": True,
        "shells": shells,
        "shell_cli_supported": get_cli_supported_flags()["shell"],
    }


def run_clone_shell_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Accept {name, wav_base64}, decode WAV (<= 15 MB), and invoke ursula clone-shell."""
    models = detect_active_models()
    if not models["binary_available"]:
        raise RuntimeError(f"Pure-Rust binary not found at {URSULA_BIN}")

    wav_b64 = payload.get("wav_base64")
    if not isinstance(wav_b64, str) or not wav_b64.strip():
        raise ValueError("Field 'wav_base64' must be a non-empty base64 string.")
    b64_clean = wav_b64.strip()
    if "," in b64_clean and b64_clean.lower().startswith("data:"):
        b64_clean = b64_clean.split(",", 1)[1].strip()
    # Quick upper-bound check before allocating full decoded buffer
    if len(b64_clean) > int(MAX_CLONE_WAV_BYTES * 1.4) + 1024:
        raise ValueError("Decoded WAV exceeds 15 MB limit.")
    try:
        wav_bytes = base64.b64decode(b64_clean, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 WAV payload: {exc}") from exc

    if not wav_bytes:
        raise ValueError("Decoded WAV payload is empty.")
    if len(wav_bytes) > MAX_CLONE_WAV_BYTES:
        raise ValueError(
            f"Decoded WAV size ({len(wav_bytes)} bytes) exceeds 15 MB cap ({MAX_CLONE_WAV_BYTES} bytes)."
        )
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise ValueError("Uploaded file is not a valid RIFF/WAVE (.wav) file.")

    raw_name = str(payload.get("name") or "").strip()
    slug = sanitize_shell_slug(raw_name)
    display_name = raw_name or slug

    SHELLS_DIR.mkdir(parents=True, exist_ok=True)
    out_shell = (SHELLS_DIR / f"{slug}.shell").resolve()
    try:
        out_shell.relative_to(SHELLS_DIR.resolve())
    except Exception as exc:
        raise ValueError("Resolved shell output path escaped shells directory.") from exc

    with tempfile.TemporaryDirectory(prefix="ursula_clone_") as td:
        tmp_wav = Path(td) / "source.wav"
        tmp_wav.write_bytes(wav_bytes)
        cmd = [
            str(URSULA_BIN), "clone-shell",
            str(tmp_wav),
            "--out", str(out_shell),
            "--name", display_name,
            "--json",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=RENDER_TIMEOUT_S,
            check=False,
        )
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))

    if proc.returncode != 0 or not out_shell.is_file():
        err_msg = (proc.stderr or proc.stdout or f"ursula clone-shell exited with code {proc.returncode}").strip()
        raise RuntimeError(f"Voice shell cloning failed: {err_msg}")

    parsed_shell: Dict[str, Any] = {}
    stdout_str = (proc.stdout or "").strip()
    if stdout_str:
        try:
            obj = json.loads(stdout_str)
            if isinstance(obj, dict):
                parsed_shell = obj
        except json.JSONDecodeError:
            # Try last JSON line if CLI printed log lines before JSON
            for line in reversed(stdout_str.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            parsed_shell = obj
                            break
                    except json.JSONDecodeError:
                        pass

    res: Dict[str, Any] = dict(parsed_shell)
    res.update({
        "ok": True,
        "shell_id": slug,
        "name": display_name,
        "shell_path": str(out_shell),
        "file_bytes": out_shell.stat().st_size,
        "elapsed_ms": elapsed_ms,
        "shell_cli_supported": models["shell_cli_supported"],
    })
    return res


def is_valid_phoneme_seq(text: str) -> bool:
    toks = [t.strip().lower().rstrip("012") for t in text.strip().split() if t.strip()]
    return bool(toks) and all(t in VALID_PHONEMES_42 for t in toks)


# =============================================================================
# Core Synthesis Runners
# =============================================================================
def run_sing_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    models = detect_active_models()
    if not models["binary_available"]:
        raise RuntimeError(f"Pure-Rust binary not found at {URSULA_BIN}")

    controls = resolve_synthesis_controls(payload, default_breath=0.20)
    sid, voice = resolve_singer(controls["singer_arg"])
    model_req = payload.get("model") if "model" in payload else payload.get("flow_model")
    route = resolve_flow_model(sid, models, model_req)
    active_flow = route["flow_info"]

    voc_mode, voc_info = select_vocoder(models, controls["vocoder_arg"])
    wav_fmt_info = resolve_wav_format(
        payload.get("wav_format"),
        cli_supported=models["wav_format_cli_supported"],
    )
    physics_info = resolve_physics_preset(
        payload.get("physics"),
        cli_supported=models["physics_cli_supported"],
    )
    physics_preset = physics_info["physics"]
    pass_physics_cli = physics_info["physics_cli_passed"]

    lyrics = str(payload.get("lyrics", "")).strip()
    midi_csv = str(payload.get("midi_csv", "")).strip()
    phonemes_score = str(payload.get("phonemes_score", "")).strip()

    if not phonemes_score and (not lyrics or not midi_csv):
        raise ValueError("Provide either 'phonemes_score' OR both 'lyrics' and 'midi_csv'.")

    tempo = clamp_float(payload.get("tempo", 104.0), 40.0, 220.0, 104.0)
    breath = controls["breath"]
    tension = controls["tension"]
    clean_studio = controls["clean_studio"]
    refine_steps = controls["refine_steps"]
    refine_sigma = controls["refine_sigma"]
    seed = clamp_int(payload.get("seed", 42), 0, 2**63 - 1, 42)
    double_track = controls["double_track"]
    nocache = bool(payload.get("nocache", False))
    preset_id = controls["preset_id"]
    prompt_text = controls["prompt"]
    shell_resolved = resolve_shell_path(payload.get("shell_id"), must_exist=True)
    shell_id = shell_resolved[0] if shell_resolved is not None else None
    shell_path = shell_resolved[1] if shell_resolved is not None else None
    pass_preset_cli = bool(preset_id and models["preset_cli_supported"])
    pass_prompt_cli = bool(prompt_text and models["prompt_cli_supported"])
    pass_shell_cli = bool(shell_path is not None and models["shell_cli_supported"])

    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    cache_dict: Dict[str, Any] = {
        "op": "sing",
        "flow": active_flow["filename"],
        "flow_mtime": active_flow["mtime_ns"],
        "voc": voc_info["filename"],
        "wav_format": wav_fmt_info["wav_format"],
        "sid": sid,
        "lyrics": lyrics,
        "midi_csv": midi_csv,
        "phonemes_score": phonemes_score,
        "tempo": round(tempo, 2),
        "breath": round(breath, 3),
        "tension": round(tension, 3),
        "clean_studio": round(clean_studio, 3),
        "refine_steps": refine_steps,
        "refine_sigma": round(refine_sigma, 3),
        "seed": seed,
        "double_track": double_track,
    }
    if pass_preset_cli:
        cache_dict["preset"] = preset_id
    if pass_prompt_cli:
        cache_dict["prompt"] = prompt_text
    if pass_shell_cli and shell_path is not None:
        cache_dict["shell_id"] = shell_id
        cache_dict["shell_mtime"] = shell_path.stat().st_mtime_ns
    if pass_physics_cli:
        cache_dict["physics"] = physics_preset
    cache_spec = json.dumps(cache_dict, sort_keys=True)
    h = hashlib.sha256(cache_spec.encode("utf-8")).hexdigest()[:16]
    out_wav = RENDERS_DIR / f"sing_{voice['slug']}_{h}.wav"

    engine_tag = f"{active_flow['magic']}+{voc_info['magic']}"
    if out_wav.is_file() and out_wav.stat().st_size > 44 and not nocache:
        wav_meta = inspect_and_gentle_normalize_wav(out_wav)
        return {
            "ok": True,
            "audio_url": f"/renders/{out_wav.name}",
            "duration_s": wav_meta["duration_s"],
            "rtf": 0.0,
            "elapsed_ms": 1,
            "engine": engine_tag,
            "flow_model": active_flow["filename"],
            "model_used": route["model_used"],
            "model_key": route["model_key"],
            "model_override": route["override"],
            "preview": route["preview"],
            "model_note": route["model_note"],
            "preset_id": preset_id,
            "prompt": prompt_text,
            "shell_id": shell_id,
            "physics": physics_preset,
            "sliders": controls["sliders"],
            "matched_rules": controls["matched_rules"],
            "preset_cli_passed": pass_preset_cli,
            "prompt_cli_passed": pass_prompt_cli,
            "shell_cli_passed": pass_shell_cli,
            "physics_cli_passed": pass_physics_cli,
            "refine_steps": refine_steps,
            "refine_sigma": round(refine_sigma, 3),
            "wav_format": wav_fmt_info["wav_format"],
            "wav_format_requested": wav_fmt_info["wav_format_requested"],
            "wav_format_fallback": wav_fmt_info["wav_format_fallback"],
            "vocoder": voc_mode,
            "singer": voice["slug"],
            "singer_name": voice["display_name"],
            "singer_id": sid,
            "sample_rate": wav_meta["sample_rate"],
            "channels": wav_meta["channels"],
            "file_bytes": wav_meta["file_bytes"],
            "double_track": double_track,
            "cached": True,
        }

    cmd: List[str] = [str(URSULA_BIN), "sing", active_flow["path"], voc_info["path"], str(sid)]
    if phonemes_score:
        cmd.extend([str(out_wav), "--phonemes-score", phonemes_score])
    else:
        cmd.extend([lyrics, midi_csv, str(out_wav)])

    cmd.extend([
        "--tempo", f"{tempo:.2f}",
        "--breath", f"{breath:.3f}",
        "--tension", f"{tension:.3f}",
        "--clean-studio", f"{clean_studio:.3f}",
        "--refine-steps", str(refine_steps),
        "--refine-sigma", f"{refine_sigma:.3f}",
        "--seed", str(seed),
    ])
    if wav_fmt_info["cli_flag"]:
        cmd.extend(wav_fmt_info["cli_flag"])
    if pass_preset_cli:
        cmd.extend(["--preset", str(preset_id)])
    if pass_prompt_cli:
        cmd.extend(["--prompt", str(prompt_text)])
    if pass_shell_cli and shell_path is not None:
        cmd.extend(["--shell", str(shell_path)])
    if physics_info["cli_flag"]:
        cmd.extend(physics_info["cli_flag"])
    if double_track:
        cmd.append("--double-track")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=RENDER_TIMEOUT_S,
        check=False,
    )
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))

    if proc.returncode != 0 or not out_wav.is_file():
        err_msg = (proc.stderr or proc.stdout or f"ursula exited with code {proc.returncode}").strip()
        raise RuntimeError(f"Synthesis failed: {err_msg}")

    parsed = parse_rust_stdout(proc.stdout)
    wav_meta = inspect_and_gentle_normalize_wav(out_wav)
    dur_s = parsed.get("duration_s", wav_meta["duration_s"])
    rtf = parsed.get("rtf", round((elapsed_ms / 1000.0) / max(dur_s, 1e-4), 3))

    prune_renders_dir()
    return {
        "ok": True,
        "audio_url": f"/renders/{out_wav.name}",
        "duration_s": round(float(dur_s), 3),
        "rtf": round(float(rtf), 3),
        "elapsed_ms": elapsed_ms,
        "engine": parsed.get("engine", engine_tag),
        "flow_model": active_flow["filename"],
        "model_used": route["model_used"],
        "model_key": route["model_key"],
        "model_override": route["override"],
        "preview": route["preview"],
        "model_note": route["model_note"],
        "preset_id": preset_id,
        "prompt": prompt_text,
        "shell_id": shell_id,
        "physics": physics_preset,
        "sliders": controls["sliders"],
        "matched_rules": controls["matched_rules"],
        "preset_cli_passed": pass_preset_cli,
        "prompt_cli_passed": pass_prompt_cli,
        "shell_cli_passed": pass_shell_cli,
        "physics_cli_passed": pass_physics_cli,
        "refine_steps": refine_steps,
        "refine_sigma": round(refine_sigma, 3),
        "wav_format": wav_fmt_info["wav_format"],
        "wav_format_requested": wav_fmt_info["wav_format_requested"],
        "wav_format_fallback": wav_fmt_info["wav_format_fallback"],
        "vocoder": voc_mode,
        "singer": voice["slug"],
        "singer_name": voice["display_name"],
        "singer_id": sid,
        "sample_rate": wav_meta["sample_rate"],
        "channels": wav_meta["channels"],
        "file_bytes": wav_meta["file_bytes"],
        "double_track": double_track,
        "cached": False,
        "stdout": proc.stdout.strip(),
    }


def run_play_note_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    models = detect_active_models()
    if not models["binary_available"]:
        raise RuntimeError(f"Pure-Rust binary not found at {URSULA_BIN}")

    controls = resolve_synthesis_controls(payload, default_breath=0.18)
    sid, voice = resolve_singer(controls["singer_arg"])
    model_req = payload.get("model") if "model" in payload else payload.get("flow_model")
    route = resolve_flow_model(sid, models, model_req)
    active_flow = route["flow_info"]

    voc_mode, voc_info = select_vocoder(models, controls["vocoder_arg"])
    wav_fmt_info = resolve_wav_format(
        payload.get("wav_format"),
        cli_supported=models["wav_format_cli_supported"],
    )
    physics_info = resolve_physics_preset(
        payload.get("physics"),
        cli_supported=models["physics_cli_supported"],
    )
    physics_preset = physics_info["physics"]
    pass_physics_cli = physics_info["physics_cli_passed"]

    phoneme_raw = str(payload.get("phoneme", "aa")).strip() or "aa"
    lyric_word = str(payload.get("word", "")).strip()
    mode = str(payload.get("mode", "phoneme")).strip().lower()
    midi = clamp_int(payload.get("midi", voice["default_midi"]), 36, 96, voice["default_midi"])
    duration_s = clamp_float(payload.get("duration_s", 0.75), 0.15, 5.0, 0.75)
    breath = controls["breath"]
    tension = controls["tension"]
    clean_studio = controls["clean_studio"]
    refine_steps = clamp_int(controls["refine_steps"], 0, 16, DEFAULT_REFINE_STEPS)
    refine_sigma = controls["refine_sigma"]
    seed = clamp_int(payload.get("seed", 42), 0, 2**63 - 1, 42)
    double_track = controls["double_track"]
    preset_id = controls["preset_id"]
    prompt_text = controls["prompt"]
    shell_resolved = resolve_shell_path(payload.get("shell_id"), must_exist=True)
    shell_id = shell_resolved[0] if shell_resolved is not None else None
    shell_path = shell_resolved[1] if shell_resolved is not None else None
    pass_preset_cli = bool(preset_id and models["preset_cli_supported"])
    pass_prompt_cli = bool(prompt_text and models["prompt_cli_supported"])
    pass_shell_cli = bool(shell_path is not None and models["shell_cli_supported"])
    controls["sliders"]["refine_steps"] = refine_steps

    # Decide whether to use `play-note` directly (ARPAbet phonemes) or single-word `sing` (Lyric-Step)
    use_lyric_sing = False
    resolved_ph = phoneme_raw
    if mode == "lyric" or lyric_word:
        word = (lyric_word or phoneme_raw).strip()
        w_clean = re.sub(r"[^a-zA-ZåäöÅÄÖ'-]", "", word).lower()
        if w_clean in SWEDISH_WORD_MAP:
            resolved_ph = SWEDISH_WORD_MAP[w_clean]
            use_lyric_sing = False
        elif w_clean:
            use_lyric_sing = True
            lyric_word = w_clean
    elif not is_valid_phoneme_seq(phoneme_raw):
        w_clean = re.sub(r"[^a-zA-ZåäöÅÄÖ'-]", "", phoneme_raw).lower()
        if w_clean in SWEDISH_WORD_MAP:
            resolved_ph = SWEDISH_WORD_MAP[w_clean]
        elif w_clean:
            use_lyric_sing = True
            lyric_word = w_clean
        else:
            resolved_ph = "aa"

    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    cache_dict: Dict[str, Any] = {
        "op": "play-note",
        "flow": active_flow["filename"],
        "flow_mtime": active_flow["mtime_ns"],
        "voc": voc_info["filename"],
        "wav_format": wav_fmt_info["wav_format"],
        "sid": sid,
        "use_lyric_sing": use_lyric_sing,
        "phoneme": resolved_ph,
        "lyric_word": lyric_word,
        "midi": midi,
        "duration_s": round(duration_s, 2),
        "breath": round(breath, 3),
        "tension": round(tension, 3),
        "clean_studio": round(clean_studio, 3),
        "refine_steps": refine_steps,
        "refine_sigma": round(refine_sigma, 3),
        "seed": seed,
        "double_track": double_track,
    }
    if pass_preset_cli:
        cache_dict["preset"] = preset_id
    if pass_prompt_cli:
        cache_dict["prompt"] = prompt_text
    if pass_shell_cli and shell_path is not None:
        cache_dict["shell_id"] = shell_id
        cache_dict["shell_mtime"] = shell_path.stat().st_mtime_ns
    if pass_physics_cli:
        cache_dict["physics"] = physics_preset
    cache_spec = json.dumps(cache_dict, sort_keys=True)
    h = hashlib.sha256(cache_spec.encode("utf-8")).hexdigest()[:16]
    out_wav = RENDERS_DIR / f"note_{voice['slug']}_m{midi}_{h}.wav"

    engine_tag = f"{active_flow['magic']}+{voc_info['magic']}"
    if out_wav.is_file() and out_wav.stat().st_size > 44:
        wav_meta = inspect_and_gentle_normalize_wav(out_wav)
        return {
            "ok": True,
            "audio_url": f"/renders/{out_wav.name}",
            "duration_s": wav_meta["duration_s"],
            "rtf": 0.0,
            "elapsed_ms": 1,
            "engine": engine_tag,
            "flow_model": active_flow["filename"],
            "model_used": route["model_used"],
            "model_key": route["model_key"],
            "model_override": route["override"],
            "preview": route["preview"],
            "model_note": route["model_note"],
            "preset_id": preset_id,
            "prompt": prompt_text,
            "shell_id": shell_id,
            "physics": physics_preset,
            "sliders": controls["sliders"],
            "matched_rules": controls["matched_rules"],
            "preset_cli_passed": pass_preset_cli,
            "prompt_cli_passed": pass_prompt_cli,
            "shell_cli_passed": pass_shell_cli,
            "physics_cli_passed": pass_physics_cli,
            "refine_steps": refine_steps,
            "refine_sigma": round(refine_sigma, 3),
            "wav_format": wav_fmt_info["wav_format"],
            "wav_format_requested": wav_fmt_info["wav_format_requested"],
            "wav_format_fallback": wav_fmt_info["wav_format_fallback"],
            "vocoder": voc_mode,
            "singer": voice["slug"],
            "singer_name": voice["display_name"],
            "singer_id": sid,
            "midi": midi,
            "phoneme": lyric_word if use_lyric_sing else resolved_ph,
            "sample_rate": wav_meta["sample_rate"],
            "channels": wav_meta["channels"],
            "file_bytes": wav_meta["file_bytes"],
            "double_track": double_track,
            "cached": True,
        }

    if use_lyric_sing:
        # Sing the single syllable/word at the exact played MIDI note
        tempo_bpm = clamp_float(60.0 / max(duration_s, 0.25), 55.0, 210.0, 105.0)
        cmd = [
            str(URSULA_BIN), "sing",
            active_flow["path"], voc_info["path"], str(sid),
            lyric_word, str(midi), str(out_wav),
            "--tempo", f"{tempo_bpm:.2f}",
            "--breath", f"{breath:.3f}",
            "--tension", f"{tension:.3f}",
            "--clean-studio", f"{clean_studio:.3f}",
            "--refine-steps", str(refine_steps),
            "--refine-sigma", f"{refine_sigma:.3f}",
            "--seed", str(seed),
        ]
    else:
        cmd = [
            str(URSULA_BIN), "play-note",
            active_flow["path"], voc_info["path"], str(sid),
            resolved_ph, str(midi), f"{duration_s:.3f}", str(out_wav),
            "--breath", f"{breath:.3f}",
            "--tension", f"{tension:.3f}",
            "--clean-studio", f"{clean_studio:.3f}",
            "--refine-steps", str(refine_steps),
            "--refine-sigma", f"{refine_sigma:.3f}",
            "--seed", str(seed),
        ]
    if wav_fmt_info["cli_flag"]:
        cmd.extend(wav_fmt_info["cli_flag"])
    if pass_preset_cli:
        cmd.extend(["--preset", str(preset_id)])
    if pass_prompt_cli:
        cmd.extend(["--prompt", str(prompt_text)])
    if pass_shell_cli and shell_path is not None:
        cmd.extend(["--shell", str(shell_path)])
    if physics_info["cli_flag"]:
        cmd.extend(physics_info["cli_flag"])
    if double_track:
        cmd.append("--double-track")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=RENDER_TIMEOUT_S,
        check=False,
    )
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))

    if proc.returncode != 0 or not out_wav.is_file():
        err_msg = (proc.stderr or proc.stdout or f"ursula exited with code {proc.returncode}").strip()
        raise RuntimeError(f"Play-note failed: {err_msg}")

    parsed = parse_rust_stdout(proc.stdout)
    wav_meta = inspect_and_gentle_normalize_wav(out_wav)
    dur_s = parsed.get("duration_s", wav_meta["duration_s"])
    rtf = parsed.get("rtf", round((elapsed_ms / 1000.0) / max(dur_s, 1e-4), 3))

    prune_renders_dir()
    return {
        "ok": True,
        "audio_url": f"/renders/{out_wav.name}",
        "duration_s": round(float(dur_s), 3),
        "rtf": round(float(rtf), 3),
        "elapsed_ms": elapsed_ms,
        "engine": parsed.get("engine", engine_tag),
        "flow_model": active_flow["filename"],
        "model_used": route["model_used"],
        "model_key": route["model_key"],
        "model_override": route["override"],
        "preview": route["preview"],
        "model_note": route["model_note"],
        "preset_id": preset_id,
        "prompt": prompt_text,
        "shell_id": shell_id,
        "physics": physics_preset,
        "sliders": controls["sliders"],
        "matched_rules": controls["matched_rules"],
        "preset_cli_passed": pass_preset_cli,
        "prompt_cli_passed": pass_prompt_cli,
        "shell_cli_passed": pass_shell_cli,
        "physics_cli_passed": pass_physics_cli,
        "refine_steps": refine_steps,
        "refine_sigma": round(refine_sigma, 3),
        "wav_format": wav_fmt_info["wav_format"],
        "wav_format_requested": wav_fmt_info["wav_format_requested"],
        "wav_format_fallback": wav_fmt_info["wav_format_fallback"],
        "vocoder": voc_mode,
        "singer": voice["slug"],
        "singer_name": voice["display_name"],
        "singer_id": sid,
        "midi": midi,
        "phoneme": lyric_word if use_lyric_sing else resolved_ph,
        "sample_rate": wav_meta["sample_rate"],
        "channels": wav_meta["channels"],
        "file_bytes": wav_meta["file_bytes"],
        "double_track": double_track,
        "cached": False,
    }


def build_voices_response() -> Dict[str, Any]:
    models = detect_active_models()
    active_flow = models["active_flow"]
    n_singers = models["n_singers_available"]

    voices = []
    for v in VOICE_ROSTER:
        item = dict(v)
        try:
            route = resolve_flow_model(v["id"], models)
            item["available"] = True
            item["flow_model"] = route["model_used"]
            item["model_key"] = route["model_key"]
            item["preview"] = route["preview"]
            item["model_note"] = route["model_note"]
        except (ValueError, FileNotFoundError):
            item["available"] = False
            item["flow_model"] = None
            item["model_key"] = None
            item["preview"] = v["id"] > BASE_22_MAX_SINGER_ID
            item["model_note"] = "unavailable: required VOXFLOW2 checkpoint missing"
        voices.append(item)

    groups = [
        {
            "id": "synthv2",
            "label": "SynthV 2",
            "range": "0..7",
            "voices": [v for v in voices if v["group_id"] == "synthv2"],
        },
        {
            "id": "human",
            "label": "Real Human Studio",
            "range": "8..21",
            "voices": [v for v in voices if v["group_id"] == "human"],
        },
        {
            "id": "suno",
            "label": "Suno Custom Characters",
            "range": "22..28",
            "voices": [v for v in voices if v["group_id"] == "suno"],
        },
    ]

    return {
        "ok": True,
        "active_flow_model": active_flow["filename"],
        "active_flow_info": active_flow,
        "flow_models": models["flow_models"],
        "routing_policy": {
            "base_0_21": models["flow_models"]["flow2_22"]["filename"]
            if models["flow_models"]["flow2_22"] is not None
            else active_flow["filename"],
            "suno_22_28": models["flow_models"]["flow2_29"]["filename"]
            if models["flow_models"]["flow2_29"] is not None
            else None,
            "default_refine_steps": DEFAULT_REFINE_STEPS,
            "default_refine_sigma": DEFAULT_REFINE_SIGMA,
            "default_wav_format": DEFAULT_WAV_FORMAT,
            "allowed_wav_formats": list(ALLOWED_WAV_FORMATS),
            "wav_format_cli_supported": models["wav_format_cli_supported"],
            "preset_cli_supported": models["preset_cli_supported"],
            "prompt_cli_supported": models["prompt_cli_supported"],
            "shell_cli_supported": models["shell_cli_supported"],
            "physics_cli_supported": models["physics_cli_supported"],
            "default_physics_preset": DEFAULT_PHYSICS_PRESET,
            "physics_presets": list(PHYSICS_PRESETS),
            "default_vocoder": models["default_vocoder"],
        },
        "n_singers": n_singers,
        "total_roster": len(VOICE_ROSTER),
        "suno_unlocked": models["has_flow2_29"],
        "vocoders": models["vocoders"],
        "default_vocoder": models["default_vocoder"],
        "binary_available": models["binary_available"],
        "ab_room_available": models["ab_room_available"],
        "groups": groups,
        "voices": voices,
    }


# =============================================================================
# HTTP Request Handler (Threading + Byte-Range Audio Streaming)
# =============================================================================
class UrsulaStudioHandler(http.server.BaseHTTPRequestHandler):
    server_version = "UrsulaStudio/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        ts = time.strftime("%H:%M:%S")
        sys.stderr.write(f"[{ts}] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, data: Dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _serve_file(self, file_path: Path, head_only: bool = False) -> None:
        try:
            resolved = file_path.resolve()
            resolved.relative_to(STUDIO_DIR.resolve())
        except Exception:
            self.send_error(403, "Forbidden")
            return

        if not resolved.is_file():
            self.send_error(404, "Not Found")
            return

        ctype, _ = mimetypes.guess_type(str(resolved))
        if resolved.suffix.lower() == ".wav":
            ctype = "audio/wav"
        elif resolved.suffix.lower() == ".html":
            ctype = "text/html; charset=utf-8"
        elif resolved.suffix.lower() == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif resolved.suffix.lower() == ".css":
            ctype = "text/css; charset=utf-8"
        elif not ctype:
            ctype = "application/octet-stream"

        file_size = resolved.stat().st_size
        range_hdr = self.headers.get("Range")

        if range_hdr and range_hdr.startswith("bytes="):
            m = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
            if m:
                start = int(m.group(1)) if m.group(1) else 0
                end = int(m.group(2)) if m.group(2) else file_size - 1
                end = min(end, file_size - 1)
                if start <= end < file_size:
                    length = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                    self.send_header("Content-Length", str(length))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    if not head_only:
                        with resolved.open("rb") as f:
                            f.seek(start)
                            remaining = length
                            while remaining > 0:
                                chunk = f.read(min(65536, remaining))
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                remaining -= len(chunk)
                    return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(file_size))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if not head_only:
            with resolved.open("rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_HEAD(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(parsed.path)
        if path in ("/", "/index.html"):
            self._serve_file(STUDIO_DIR / "index.html", head_only=True)
        elif not path.startswith("/api/"):
            rel = path.lstrip("/")
            self._serve_file(STUDIO_DIR / rel, head_only=True)
        else:
            self.send_response(200)
            self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(parsed.path)

        try:
            if path == "/api/voices":
                self._send_json(build_voices_response())
                return
            if path == "/api/presets":
                self._send_json(build_presets_response())
                return
            if path == "/api/shells":
                self._send_json(list_saved_shells())
                return
            if path == "/api/health":
                models = detect_active_models()
                self._send_json({
                    "ok": True,
                    "active_flow_model": models["active_flow"]["filename"],
                    "default_vocoder": models["default_vocoder"],
                    "n_singers": models["n_singers_available"],
                    "has_flow2_22": models["has_flow2_22"],
                    "has_flow2_29": models["has_flow2_29"],
                    "default_refine_steps": DEFAULT_REFINE_STEPS,
                    "default_refine_sigma": DEFAULT_REFINE_SIGMA,
                    "default_wav_format": DEFAULT_WAV_FORMAT,
                    "default_physics_preset": DEFAULT_PHYSICS_PRESET,
                    "physics_presets": list(PHYSICS_PRESETS),
                    "wav_format_cli_supported": models["wav_format_cli_supported"],
                    "preset_cli_supported": models["preset_cli_supported"],
                    "prompt_cli_supported": models["prompt_cli_supported"],
                    "shell_cli_supported": models["shell_cli_supported"],
                    "physics_cli_supported": models["physics_cli_supported"],
                    "vocoders": models["vocoders"],
                    "binary_available": models["binary_available"],
                    "ab_room_available": models["ab_room_available"],
                })
                return
            if path in ("/", "/index.html"):
                self._serve_file(STUDIO_DIR / "index.html")
                return

            rel = path.lstrip("/")
            target = STUDIO_DIR / rel
            if target.is_file():
                self._serve_file(target)
                return

            self.send_error(404, f"Not found: {path}")
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(parsed.path)

        try:
            clen = int(self.headers.get("Content-Length", "0"))
            max_body = 24_000_000 if path == "/api/clone-shell" else 2_000_000
            if clen > max_body:
                self._send_json({"ok": False, "error": "Payload too large"}, status=413)
                return
            raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")

            if path == "/api/prompt-to-sliders":
                res = compile_prompt_to_sliders(
                    payload.get("prompt", ""),
                    preset_id=payload.get("preset_id"),
                    lock_voice=bool(payload.get("lock_voice", False)),
                )
                self._send_json(res, status=200)
                return
            if path == "/api/clone-shell":
                res = run_clone_shell_request(payload)
                self._send_json(res, status=200)
                return
            if path == "/api/sing":
                res = run_sing_request(payload)
                self._send_json(res, status=200)
                return
            if path == "/api/play-note":
                res = run_play_note_request(payload)
                self._send_json(res, status=200)
                return

            self._send_json({"ok": False, "error": f"Unknown API endpoint: {path}"}, status=404)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)
        except FileNotFoundError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=503)
        except subprocess.TimeoutExpired:
            self._send_json({"ok": False, "error": "Synthesis timed out."}, status=504)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=500)


class ReusableThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _self_test() -> None:
    """Pure-Python unit self-check for per-voice routing, overrides, wav_format, and WAV parsing."""
    import tempfile

    def _expect_error(exc_type: type[BaseException], fn: Any, label: str) -> None:
        try:
            fn()
        except exc_type:
            return
        raise AssertionError(f"Expected {exc_type.__name__} for {label}")

    mock_models: Dict[str, Any] = {
        "flow_models": {
            "flow2_22": {
                "filename": "ursula_flow2_22.bin",
                "path": str(FLOW2_22_PATH),
                "n_singers": 22,
            },
            "flow2_29": {
                "filename": "ursula_flow2_29.bin",
                "path": str(FLOW2_29_PATH),
                "n_singers": 29,
            },
        }
    }

    for sid in range(0, 22):
        r = resolve_flow_model(sid, mock_models)
        assert r["model_used"] == "ursula_flow2_22.bin", (sid, r)
        assert r["override"] is False and r["preview"] is False, (sid, r)

    for sid in range(22, 29):
        r = resolve_flow_model(sid, mock_models)
        assert r["model_used"] == "ursula_flow2_29.bin", (sid, r)
        assert r["override"] is False and r["preview"] is True, (sid, r)

    # Explicit overrides
    r_ovr29 = resolve_flow_model(0, mock_models, "flow2_29")
    assert r_ovr29["model_used"] == "ursula_flow2_29.bin" and r_ovr29["override"] is True
    assert r_ovr29["preview"] is True
    r_ovr22 = resolve_flow_model(5, mock_models, "ursula_flow2_22.bin")
    assert r_ovr22["model_used"] == "ursula_flow2_22.bin" and r_ovr22["override"] is True
    r_auto = resolve_flow_model(5, mock_models, "auto")
    assert r_auto["model_used"] == "ursula_flow2_22.bin" and r_auto["override"] is False

    # Missing m22 fallback & missing m29 error
    only_m29 = {"flow_models": {"flow2_22": None, "flow2_29": mock_models["flow_models"]["flow2_29"]}}
    r_fb = resolve_flow_model(3, only_m29)
    assert r_fb["model_used"] == "ursula_flow2_29.bin" and r_fb["preview"] is True
    assert "fallback" in r_fb["model_note"]
    only_m22 = {"flow_models": {"flow2_22": mock_models["flow_models"]["flow2_22"], "flow2_29": None}}
    _expect_error(ValueError, lambda: resolve_flow_model(22, only_m22), "sid 22 without m29")

    # Unsafe / invalid overrides & incompatible singer ID
    _expect_error(ValueError, lambda: resolve_flow_model(22, mock_models, "flow2_22"), "sid 22 on m22")
    for bad in ("unknown", "../ursula_flow2_22.bin", "/etc/passwd", "a\\b", "flow2_99", True):
        _expect_error(ValueError, lambda b=bad: resolve_flow_model(0, mock_models, b), f"bad={bad!r}")

    evil_models = {
        "flow_models": {
            "flow2_22": {"filename": "ursula_flow2_22.bin", "path": "/tmp/evil.bin", "n_singers": 22},
            "flow2_29": None,
        }
    }
    _expect_error(ValueError, lambda: resolve_flow_model(0, evil_models), "path outside MODELS_DIR")

    # wav_format gating
    assert resolve_wav_format(None, cli_supported=False)["wav_format"] == "pcm16"
    wf_fb = resolve_wav_format("pcm24", cli_supported=False)
    assert wf_fb["wav_format"] == "pcm16" and wf_fb["wav_format_fallback"] is True and wf_fb["cli_flag"] is None
    wf_ok = resolve_wav_format("f32", cli_supported=True)
    assert wf_ok["wav_format"] == "f32" and wf_ok["cli_flag"] == ["--wav-format", "f32"]
    _expect_error(ValueError, lambda: resolve_wav_format("mp3", cli_supported=True), "invalid wav_format")

    # Verify live IEEE float32 WAV header parsing without crashing wave.open
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_f32.wav"
        data_bytes = struct.pack("<4f", 0.0, 0.25, -0.25, 0.0)
        fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 1, 48000, 48000 * 4, 4, 32)
        data_chunk = struct.pack("<4sI", b"data", len(data_bytes)) + data_bytes
        p.write_bytes(struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE") + fmt_chunk + data_chunk)
        meta = inspect_and_gentle_normalize_wav(p)
        assert meta["wav_format"] == "f32" and meta["sample_rate"] == 48000 and meta["n_samples"] == 4

    # 1. Verify DEFAULT_REFINE_STEPS and DEFAULT_REFINE_SIGMA defaults
    assert DEFAULT_REFINE_STEPS == 0, DEFAULT_REFINE_STEPS
    assert DEFAULT_REFINE_SIGMA == 0.08, DEFAULT_REFINE_SIGMA

    # 1b. Verify Physics Sculpt preset allowlist & CLI flag gating
    assert PHYSICS_PRESETS == ("neutral", "vocal_silk", "operatic_ring", "breathy_intimate"), PHYSICS_PRESETS
    assert resolve_physics_preset(None, cli_supported=True) == {
        "physics": "neutral", "cli_flag": None, "physics_cli_passed": False,
    }
    assert resolve_physics_preset("", cli_supported=True)["physics"] == "neutral"
    for pp in PHYSICS_PRESETS:
        pr_on = resolve_physics_preset(pp, cli_supported=True)
        assert pr_on["physics"] == pp
        if pp == "neutral":
            assert pr_on["cli_flag"] is None and pr_on["physics_cli_passed"] is False
        else:
            assert pr_on["cli_flag"] == ["--physics", pp] and pr_on["physics_cli_passed"] is True
        pr_off = resolve_physics_preset(pp, cli_supported=False)
        assert pr_off["physics"] == pp and pr_off["cli_flag"] is None and pr_off["physics_cli_passed"] is False
    for bad_pp in ("unknown", "silk", "operatic", "../vocal_silk", "neutral\x00", True, 123, ["vocal_silk"]):
        _expect_error(ValueError, lambda b=bad_pp: resolve_physics_preset(b, cli_supported=True), f"bad physics={bad_pp!r}")

    # 2. Verify VOICE_ROSTER matches models/voices.json with ZERO drift across all 29 IDs
    with VOICES_JSON_PATH.open("r", encoding="utf-8") as vf:
        voices_manifest = json.load(vf)
    manifest_voices = sorted(voices_manifest["voices"], key=lambda x: int(x["id"]))
    assert len(manifest_voices) == 29 and len(VOICE_ROSTER) == 29, (len(manifest_voices), len(VOICE_ROSTER))
    for r, m in zip(VOICE_ROSTER, manifest_voices):
        assert r["id"] == int(m["id"]), (r, m)
        assert r["slug"] == m["slug"], (r, m)
        assert r["display_name"] == m["display_name"], (r, m)
        assert r["lang"] == m["language"] and r["language"] == m["language"], (r, m)
        assert [r["midi_lo"], r["midi_hi"]] == m["midi_range"], (r, m)
        assert r["midi_lo"] <= r["default_midi"] <= r["midi_hi"], r
        assert r["tagline"] == m["description"] and r["description"] == m["description"], (r, m)
        assert r["voice_type"] == m["description"], (r, m)
        assert r["category"] == m["category"], (r, m)
        assert SLUG_TO_ID[m["slug"].lower()] == int(m["id"])

    # 3. Verify /api/presets serves all 18 presets with live routing metadata
    pr = build_presets_response()
    assert pr["ok"] is True and pr["schema"] == "ursula/presets/v1", pr.get("schema")
    assert len(pr["presets"]) == 18 and pr["total_presets"] == 18, len(pr["presets"])
    assert pr["routing_policy"]["default_refine_sigma"] == 0.08, pr["routing_policy"]
    assert len(pr["phrase_presets"]) == len(PRESETS)
    seen_pids = set()
    for p in pr["presets"]:
        assert p["id"] not in seen_pids
        seen_pids.add(p["id"])
        assert isinstance(p["available"], bool)
        assert p["routing_status"] in ("ready", "preview", "unavailable"), p
        if p["voice_id"] <= BASE_22_MAX_SINGER_ID:
            assert p["flow_model"] == "ursula_flow2_22.bin" and p["preview"] is False, p
        else:
            assert p["flow_model"] == "ursula_flow2_29.bin" and p["preview"] is True, p

    # 4. Verify prompt-to-sliders determinism, spec worked example, qualifiers, and clamping
    p1 = compile_prompt_to_sliders("warmer smoky breathy alto")
    p2 = compile_prompt_to_sliders("warmer smoky breathy alto")
    assert p1 == p2, "prompt-to-sliders must be deterministic"
    assert p1["preset_id"] is None
    assert p1["sliders"]["chest_weight"] == 0.35, p1["sliders"]
    assert p1["sliders"]["brightness"] == -0.3, p1["sliders"]
    assert p1["sliders"]["breath"] == 0.6, p1["sliders"]
    assert p1["sliders"]["air"] == 0.45, p1["sliders"]
    assert p1["sliders"]["tension"] == -0.2, p1["sliders"]
    assert p1["sliders"]["fry"] == 0.15, p1["sliders"]
    assert p1["sliders"]["mode"] == "soft" and p1["mode_change"] == "soft", p1
    assert p1["voice_id_change"] == 20 and len(p1["matched_rules"]) == 4, p1

    # Lock voice & qualifiers & zero overrides
    p_lock = compile_prompt_to_sliders("warmer alto xylophone", preset_id="01_pop_lead_silk", lock_voice=True)
    assert p_lock["preset_id"] == "01_pop_lead_silk"
    assert p_lock["voice_id_change"] is None
    assert p_lock["unmatched_tokens"] == ["xylophone"], p_lock["unmatched_tokens"]
    p_half = compile_prompt_to_sliders("slightly warm")
    assert p_half["sliders"]["chest_weight"] == 0.125 and p_half["sliders"]["brightness"] == -0.1, p_half
    p_very = compile_prompt_to_sliders("very bright")
    assert p_very["sliders"]["brightness"] == 0.45 and p_very["sliders"]["air"] == 0.625, p_very
    p_less = compile_prompt_to_sliders("less breathy")
    assert p_less["sliders"]["breath"] == 0.02 and p_less["sliders"]["air"] == 0.13, p_less
    p_zero = compile_prompt_to_sliders("zero vibrato no fry")
    assert p_zero["sliders"]["vibrato_depth"] == 0.0 and p_zero["sliders"]["fry"] == 0.0, p_zero
    _expect_error(ValueError, lambda: compile_prompt_to_sliders("warm", preset_id="missing_preset"), "bad preset_id")
    _expect_error(ValueError, lambda: compile_prompt_to_sliders(123), "non-string prompt")

    # Clamping stress check across slider_registry min/max
    registry = load_presets_vault()["slider_registry"]
    for stress in ("ultra " + "whisper " * 12, "super " + "dark " * 12, "very " + "bright " * 12):
        ps = compile_prompt_to_sliders(stress)
        for sname, spec in registry.items():
            if "enum" in spec:
                assert ps["sliders"][sname] in spec["enum"]
            else:
                assert spec["min"] <= ps["sliders"][sname] <= spec["max"], (stress, sname, ps["sliders"][sname])

    # 5. Verify preset/prompt control resolution precedence for /api/sing & /api/play-note
    ctrl = resolve_synthesis_controls(
        {"preset_id": "04_smoky_baritone", "prompt": "slightly breathy", "tension": 0.4},
        default_breath=0.20,
    )
    assert ctrl["preset_id"] == "04_smoky_baritone" and ctrl["singer_arg"] == 22
    assert ctrl["breath"] == 0.57, ctrl["breath"]
    assert ctrl["tension"] == 0.4 and ctrl["sliders"]["tension"] == 0.4, ctrl
    ctrl_dt = resolve_synthesis_controls({"preset_id": "17_double_tracked_radio_lead"}, default_breath=0.20)
    assert ctrl_dt["double_track"] is True and ctrl_dt["singer_arg"] == 27
    ctrl_dt_off = resolve_synthesis_controls(
        {"preset_id": "17_double_tracked_radio_lead", "double_track": False},
        default_breath=0.20,
    )
    assert ctrl_dt_off["double_track"] is False

    # 6. Verify VOXVOC02-P2 / VOXVOC01 / VOXNSF01 vocoder routing & fallback
    mock_voc_all: Dict[str, Any] = {
        "vocoders": {
            "studio_v2": {"filename": "ursula_vocos_v2_48k.bin", "magic": "VOXVOC02", "available": True},
            "studio_48k": {"filename": "ursula_vocos_v2_48k.bin", "magic": "VOXVOC02", "available": True},
            "studio_v1": {"filename": "ursula_vocos_48k.bin", "magic": "VOXVOC01", "available": True},
            "retro_lofi": {"filename": "vox_nsf_human.bin", "magic": "VOXNSF01", "available": True},
        }
    }
    for req in ("", "studio", "studio_v2", "voxvoc02"):
        mode, info = select_vocoder(mock_voc_all, req)
        assert mode == "studio_v2" and info["magic"] == "VOXVOC02", (req, mode, info)
    for req in ("studio_v1", "voxvoc01", "legacy"):
        mode, info = select_vocoder(mock_voc_all, req)
        assert mode == "studio_v1" and info["magic"] == "VOXVOC01", (req, mode, info)
    for req in ("retro", "lofi", "nsf"):
        mode, info = select_vocoder(mock_voc_all, req)
        assert mode == "retro" and info["magic"] == "VOXNSF01", (req, mode, info)

    # Clean fallback to VOXVOC01 when studio_v2 is absent
    mock_voc_v1_only: Dict[str, Any] = {
        "vocoders": {
            "studio_v2": {"filename": "ursula_vocos_v2_48k.bin", "magic": "VOXVOC02", "available": False},
            "studio_48k": {"filename": "ursula_vocos_48k.bin", "magic": "VOXVOC01", "available": True},
            "studio_v1": {"filename": "ursula_vocos_48k.bin", "magic": "VOXVOC01", "available": True},
            "retro_lofi": {"filename": "vox_nsf_human.bin", "magic": "VOXNSF01", "available": True},
        }
    }
    mode_fb, info_fb = select_vocoder(mock_voc_v1_only, "studio_v2")
    assert mode_fb == "studio_v1" and info_fb["magic"] == "VOXVOC01", (mode_fb, info_fb)

    # 7. Verify shell_id validation & path-traversal rejection
    assert validate_shell_id(None) is None
    assert validate_shell_id("") is None
    assert validate_shell_id("my_voice-01") == "my_voice-01"
    for bad_sid in (
        "../etc/passwd",
        "..",
        ".hidden",
        "foo/bar",
        "foo\\bar",
        "voice.shell",
        "UpperCase",
        "has space",
        "null\x00byte",
        123,
    ):
        _expect_error(ValueError, lambda b=bad_sid: validate_shell_id(b), f"bad shell_id={bad_sid!r}")
        _expect_error(ValueError, lambda b=bad_sid: resolve_shell_path(b, must_exist=False), f"resolve bad shell_id={bad_sid!r}")

    # Real disk check via build_voices_response & detect_active_models
    vr = build_voices_response()
    assert vr["ok"] is True
    assert vr["active_flow_model"] == "ursula_flow2_22.bin", vr["active_flow_model"]
    assert vr["n_singers"] == 29, vr["n_singers"]
    assert "studio_v2" in vr["vocoders"] and "studio_v1" in vr["vocoders"], vr["vocoders"]
    if VOCOS_V2_PATH.is_file():
        assert vr["vocoders"]["studio_v2"]["available"] is True, vr["vocoders"]["studio_v2"]
        assert vr["vocoders"]["studio_48k"]["magic"] == "VOXVOC02", vr["vocoders"]["studio_48k"]
    for v in vr["voices"]:
        if v["id"] <= BASE_22_MAX_SINGER_ID:
            assert v["flow_model"] == "ursula_flow2_22.bin" and v["preview"] is False, v
        else:
            assert v["flow_model"] == "ursula_flow2_29.bin" and v["preview"] is True, v
    shells_resp = list_saved_shells()
    assert shells_resp["ok"] is True and isinstance(shells_resp["shells"], list)
    print(
        f"SELF-TEST PASS: 0..21->ursula_flow2_22.bin, 22..28->ursula_flow2_29.bin (preview), "
        f"voices_json_sync=29/29, presets=18/18, prompt_compiler=ok(deterministic+clamped), "
        f"vocoder_routing=ok(default={vr['default_vocoder']}), shell_id_guard=ok, physics_allowlist=ok, "
        f"overrides/allowlist/wav_format/f32-hdr ok, "
        f"DEFAULT_REFINE_STEPS={DEFAULT_REFINE_STEPS}, DEFAULT_REFINE_SIGMA={DEFAULT_REFINE_SIGMA}, "
        f"cli_flags={{wav_format:{vr['routing_policy']['wav_format_cli_supported']},"
        f"preset:{vr['routing_policy']['preset_cli_supported']},"
        f"prompt:{vr['routing_policy']['prompt_cli_supported']},"
        f"shell:{vr['routing_policy']['shell_cli_supported']},"
        f"physics:{vr['routing_policy']['physics_cli_supported']}}}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ursula Studio — Zero-Dep Pure-Rust Synthesis Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    parser.add_argument("--self-test", action="store_true", help="Run routing/policy self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    models = detect_active_models()
    m22 = models["flow_models"]["flow2_22"]
    m29 = models["flow_models"]["flow2_29"]
    m22_desc = (
        f"{m22['filename']} ({m22['n_singers']} singers, {m22['file_mb']} MB)"
        if m22
        else "missing (fallback to m29)"
    )
    m29_desc = (
        f"{m29['filename']} ({m29['n_singers']} singers, {m29['file_mb']} MB, preview)"
        if m29
        else "missing"
    )
    print(
        f"Ursula Studio Server listening on http://{args.host}:{args.port}\n"
        f"  Flow2 0..21 : {m22_desc}\n"
        f"  Flow2 22..28: {m29_desc}\n"
        f"  Defaults    : refine_steps={DEFAULT_REFINE_STEPS}, refine_sigma={DEFAULT_REFINE_SIGMA}, "
        f"wav_format={DEFAULT_WAV_FORMAT} (wav_flag={models['wav_format_cli_supported']}, "
        f"preset_flag={models['preset_cli_supported']}, prompt_flag={models['prompt_cli_supported']}, "
        f"shell_flag={models['shell_cli_supported']}, physics_flag={models['physics_cli_supported']})\n"
        f"  Vocoders    : VOXVOC02-P2={models['vocoders']['studio_v2']['available']} | "
        f"VOXVOC01={models['vocoders']['studio_v1']['available']} | "
        f"Retro 1MB={models['vocoders']['retro_lofi']['available']}\n"
        f"  Rust Engine : {URSULA_BIN} (ready={models['binary_available']})",
        flush=True,
    )

    httpd = ReusableThreadingHTTPServer((args.host, args.port), UrsulaStudioHandler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Ursula Studio Server...", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
