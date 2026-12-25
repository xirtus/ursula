#!/usr/bin/env python3
"""Ursula Studio — Zero-Dependency Pure-Python Synthesis Server.

Serves the interactive Ursula Studio web app (`studio/`)
and bridges live synthesis requests directly to the resident pure-Rust `libursula_engine.dylib`
C-ABI engine (0 ms model reload, in-RAM PCM + physics sculpting) with automatic fallback to
the compiled pure-Rust `ursula` CLI binary for non-PCM16 / custom-carrier / retro modes
(`VOXFLOW2` RoPE Conformer + `VOXVOC02-OMNI-SUPER-v2` / `VOXVOC01` 48 kHz HNM-Vocos / `VOXNSF01` Retro Vocalizer).

100% Python standard library (`ctypes` + `threading` only) — ZERO pip dependencies.

Usage:
    python3 studio/ursula_server.py --port 8787
"""

from __future__ import annotations

import argparse
import array
import atexit
import base64
import binascii
import ctypes
import hashlib
import http.server
import json
import math
import mimetypes
import os
import re
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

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
URSULA_DYLIB_DEFAULT = URSULA_ROOT / "crates" / "ursula-engine" / "target" / "release" / "libursula_engine.dylib"

# C-ABI status codes (crates/ursula-engine/include/ursula_ffi.h)
URSULA_OK = 0
URSULA_ERR_NULL_PTR = -1
URSULA_ERR_INVALID_UTF8 = -2
URSULA_ERR_INVALID_ARG = -3
URSULA_ERR_MODEL_LOAD = -4
URSULA_ERR_SYNTH = -5
URSULA_ERR_IO = -6
URSULA_ERR_BUFFER_TOO_SMALL = -7
URSULA_ERR_PANIC = -99
FFI_MAX_CACHED_HANDLES = 3

# Synthesis mode constants for UrsulaSynthOptions.mode
URSULA_MODE_SING_LYRICS = 0
URSULA_MODE_SING_PHONEMES = 1
URSULA_MODE_PLAY_NOTE = 2

# Allowed explicit language hints (matching Rust ffi.rs parse_optional_lang)
LANG_ALIASES: Dict[str, Optional[str]] = {
    "": None,
    "auto": None,
    "en": "en",
    "eng": "en",
    "english": "en",
    "ja": "ja",
    "jp": "ja",
    "japanese": "ja",
    "sv": "sv",
    "se": "sv",
    "swedish": "sv",
}

_QUALITY_CACHE_LOCK = threading.Lock()
_QUALITY_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
MAX_QUALITY_CACHE_ENTRIES = 256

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
MAX_SVC_WAV_BYTES = 18 * 1024 * 1024  # 18 MiB decoded WAV cap (fits 24 MB HTTP body cap)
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
DEFAULT_CARRIER_MODE = "default"
ALLOWED_CARRIER_MODES: Tuple[str, ...] = ("default", "flat", "lf", "brass", "bowed", "reed")

# Canonical vocoder display branding (single source of truth for API + Studio UI)
VOCODER_V2_LABEL = "VOXVOC02-OMNI-SUPER-v2 · 93.7/100 · 8/8 CLEAN"
VOCODER_V1_LABEL = "VOXVOC01 Legacy 48 kHz"
VOCODER_RETRO_LABEL = "VOXNSF01 Retro 1MB"

# Strict local-origin CORS allowlist (never allow arbitrary external origins)
_LOCAL_CORS_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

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
# Resident Pure-Rust C-ABI FFI Bridge (ctypes stdlib only, 0 ms model reload)
# =============================================================================
class UrsulaPcmBuffer(ctypes.Structure):
    """Exact mirror of `UrsulaPcmBuffer` in `crates/ursula-engine/include/ursula_ffi.h`."""

    _fields_ = [
        ("samples", ctypes.POINTER(ctypes.c_float)),
        ("sample_count", ctypes.c_size_t),
        ("sample_rate", ctypes.c_uint32),
        ("channels", ctypes.c_uint32),
    ]


class UrsulaSynthOptions(ctypes.Structure):
    """Exact 160-byte mirror of `UrsulaSynthOptions` in `crates/ursula-engine/include/ursula_ffi.h`."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),      # 0
        ("mode", ctypes.c_uint32),             # 8: 0=sing, 1=phonemes_score, 2=play_note
        ("singer_id", ctypes.c_uint32),        # 12
        ("lyrics", ctypes.c_char_p),           # 16
        ("midi_csv", ctypes.c_char_p),         # 24
        ("phonemes_score", ctypes.c_char_p),   # 32
        ("vowel", ctypes.c_char_p),            # 40
        ("lang", ctypes.c_char_p),             # 48
        ("tempo", ctypes.c_float),             # 56
        ("midi_note", ctypes.c_float),         # 60
        ("dur_sec", ctypes.c_float),           # 64
        ("breath", ctypes.c_float),            # 68
        ("tension", ctypes.c_float),           # 72
        ("clean_studio", ctypes.c_float),      # 76
        ("chest", ctypes.c_float),             # 80
        ("air", ctypes.c_float),               # 84
        ("brightness", ctypes.c_float),        # 88
        ("fry", ctypes.c_float),               # 92
        ("seed", ctypes.c_uint64),             # 96
        ("double_track", ctypes.c_int32),      # 104
        ("refine_steps", ctypes.c_int32),      # 108
        ("phase_mod_noise", ctypes.c_int32),   # 112
        ("_pad0", ctypes.c_int32),             # 116
        ("carrier_mode", ctypes.c_char_p),     # 120
        ("physics_preset", ctypes.c_char_p),   # 128
        ("shell_path", ctypes.c_char_p),       # 136
        ("preset_id", ctypes.c_char_p),        # 144
        ("prompt", ctypes.c_char_p),           # 152
    ]


def _extract_quality_summary(ver: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized Studio acoustic quality telemetry from `ursula_verify_pcm_json`."""
    return {
        "echogram_status": str(ver.get("echogram_status", "UNVOICED")),
        "echogram_void_score": round(float(ver.get("echogram_void_score", 0.0)), 2),
        "echogram_e_ih_db": round(float(ver.get("echogram_e_ih_db", -120.0)), 2),
        "peak_dbfs": round(float(ver.get("peak_dbfs", -120.0)), 2),
        "rms_dbfs": round(float(ver.get("rms_dbfs", -120.0)), 2),
        "median_f0_hz": round(float(ver.get("median_f0_hz", 0.0)), 2),
        "clipped_samples": int(ver.get("clipped_samples", 0)),
    }


def _cache_quality_summary(filename: str, quality: Optional[Dict[str, Any]]) -> None:
    if not quality:
        return
    with _QUALITY_CACHE_LOCK:
        _QUALITY_CACHE[filename] = dict(quality)
        _QUALITY_CACHE.move_to_end(filename)
        while len(_QUALITY_CACHE) > MAX_QUALITY_CACHE_ENTRIES:
            _QUALITY_CACHE.popitem(last=False)


def _get_cached_quality_summary(filename: str) -> Optional[Dict[str, Any]]:
    with _QUALITY_CACHE_LOCK:
        q = _QUALITY_CACHE.get(filename)
        if q is not None:
            _QUALITY_CACHE.move_to_end(filename)
            return dict(q)
    return None


def pcm_buffer_to_wav_bytes(
    samples_ptr: Any,
    sample_count: int,
    sample_rate: int,
    channels: int,
    *,
    gentle_normalize: bool = False,
    ffi: Optional["ResidentUrsulaFFI"] = None,
    use_rust_wav16: bool = True,
) -> bytes:
    """Encode an interleaved f32 PCM C buffer directly into a 44-byte RIFF/WAVE PCM16 buffer in RAM.

    When `libursula_engine.dylib` exports `ursula_pcm_to_wav16`, calls the zero-copy pure-Rust FFI
    encoder directly (<0.3 ms vs ~13.5 ms Python sample loop), falling back to stdlib Python only
    on older dylibs that lack the symbol.
    """
    sr = int(sample_rate)
    ch = int(channels)
    count = int(sample_count)
    if sr <= 0:
        raise ValueError(f"Invalid sample_rate: {sr}")
    if ch not in (1, 2):
        raise ValueError(f"Invalid channels: {ch} (expected 1 or 2)")
    if count < 0:
        raise ValueError(f"Invalid sample_count: {count}")

    if count == 0 or not samples_ptr:
        data_bytes = b""
    else:
        if use_rust_wav16:
            target_ffi = ffi if ffi is not None else _RESIDENT_FFI_SINGLETON
            if target_ffi is not None and target_ffi.has_pcm_to_wav16:
                return target_ffi.pcm_to_wav16_bytes(samples_ptr, count, sr, ch)

        raw_f32 = ctypes.string_at(samples_ptr, count * 4)
        f_arr = array.array("f")
        f_arr.frombytes(raw_f32)
        if ch == 2 and (len(f_arr) & 1):
            f_arr.pop()

        gain = 1.0
        if gentle_normalize and len(f_arr) > 0:
            lo = min(f_arr)
            hi = max(f_arr)
            peak = max(abs(lo), abs(hi))
            if math.isfinite(peak) and 0.015 < peak < 0.22:
                gain = min(4.0, 0.72 / peak)

        scale = 32767.0 * gain
        inv_gain = 1.0 / gain
        neg_inv_gain = -inv_gain
        _round = round
        pcm16 = array.array(
            "h",
            (
                (32767 if s >= inv_gain else (-32767 if s <= neg_inv_gain else int(_round(s * scale))))
                if (-1e9 < s < 1e9)
                else 0
                for s in f_arr
            ),
        )
        if sys.byteorder == "big":
            pcm16.byteswap()
        data_bytes = pcm16.tobytes()

    data_size = len(data_bytes)
    byte_rate = sr * ch * 2
    block_align = ch * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        ch,
        sr,
        byte_rate,
        block_align,
        16,
        b"data",
        data_size,
    )
    return header + data_bytes


class _EngineSlot:
    """Refcounted handle entry so LRU eviction never destroys an in-flight handle."""

    __slots__ = ("key", "mtimes", "handle", "refcount", "evicted")

    def __init__(self, key: Tuple[str, str], mtimes: Tuple[int, int], handle: int) -> None:
        self.key = key
        self.mtimes = mtimes
        self.handle: Optional[int] = handle
        self.refcount: int = 1  # 1 reference owned by the LRU cache
        self.evicted: bool = False


def _resolve_dylib_path(override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override)
    env_val = os.environ.get("URSULA_DYLIB", "").strip()
    if env_val:
        return Path(env_val)
    if URSULA_DYLIB_DEFAULT.is_file():
        return URSULA_DYLIB_DEFAULT
    so_fallback = URSULA_DYLIB_DEFAULT.with_suffix(".so")
    if so_fallback.is_file():
        return so_fallback
    return URSULA_DYLIB_DEFAULT


def _encode_optional_cstr(value: Optional[str]) -> Optional[bytes]:
    if value is None:
        return None
    s = str(value)
    return s.encode("utf-8") if s else None


class ResidentUrsulaFFI:
    """Thread-safe resident ctypes bridge to `libursula_engine.dylib` with bounded LRU-3 handle cache."""

    def __init__(
        self,
        dylib_path: Optional[Path] = None,
        *,
        max_handles: int = FFI_MAX_CACHED_HANDLES,
    ) -> None:
        self._dylib_path = _resolve_dylib_path(dylib_path)
        self._max_handles = max(1, int(max_handles))
        self._lock = threading.Lock()
        self._handles: "OrderedDict[Tuple[str, str], _EngineSlot]" = OrderedDict()
        self._lib: Optional[ctypes.CDLL] = None
        self._version: Optional[str] = None
        self._available = False
        self._has_synthesize_v2 = False
        self._has_synthesize_v2_morph = False
        self._has_pcm_to_wav16 = False
        self._has_svc_pcm = False
        self._has_verify_pcm_json = False
        self._default_sliders_cache: Optional[Dict[str, Any]] = None

        if self._dylib_path.is_file():
            self._load_library(self._dylib_path)

    def _load_library(self, path: Path) -> None:
        lib = ctypes.CDLL(str(path))
        c_float_p = ctypes.POINTER(ctypes.c_float)
        c_pcm_p = ctypes.POINTER(UrsulaPcmBuffer)

        # Exact C-ABI signatures from crates/ursula-engine/include/ursula_ffi.h
        lib.ursula_version.argtypes = []
        lib.ursula_version.restype = ctypes.c_char_p

        lib.ursula_engine_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.ursula_engine_create.restype = ctypes.c_void_p

        lib.ursula_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.ursula_engine_destroy.restype = None

        lib.ursula_engine_sing_pcm.argtypes = [
            ctypes.c_void_p,   # handle
            ctypes.c_uint32,   # singer_id
            ctypes.c_char_p,   # lyrics
            ctypes.c_char_p,   # midi_csv
            ctypes.c_float,    # tempo
            ctypes.c_float,    # breath
            ctypes.c_float,    # tension
            ctypes.c_float,    # clean_studio
            ctypes.c_float,    # chest
            ctypes.c_float,    # air
            ctypes.c_float,    # brightness
            ctypes.c_float,    # fry
            ctypes.c_uint64,   # seed
            ctypes.c_int32,    # double_track
            ctypes.c_int32,    # refine_steps
            ctypes.c_char_p,   # shell_path
            ctypes.c_char_p,   # preset_id
            ctypes.c_char_p,   # prompt
            c_pcm_p,           # out_pcm
            ctypes.c_char_p,   # err_buf
            ctypes.c_size_t,   # err_cap
        ]
        lib.ursula_engine_sing_pcm.restype = ctypes.c_int32

        lib.ursula_engine_play_note_pcm.argtypes = [
            ctypes.c_void_p,   # handle
            ctypes.c_uint32,   # singer_id
            ctypes.c_char_p,   # vowel_ph
            ctypes.c_float,    # midi
            ctypes.c_float,    # dur_s
            ctypes.c_float,    # breath
            ctypes.c_float,    # tension
            ctypes.c_float,    # clean_studio
            ctypes.c_float,    # chest
            ctypes.c_float,    # air
            ctypes.c_float,    # brightness
            ctypes.c_float,    # fry
            ctypes.c_uint64,   # seed
            ctypes.c_int32,    # double_track
            ctypes.c_int32,    # refine_steps
            ctypes.c_char_p,   # shell_path
            ctypes.c_char_p,   # preset_id
            ctypes.c_char_p,   # prompt
            c_pcm_p,           # out_pcm
            ctypes.c_char_p,   # err_buf
            ctypes.c_size_t,   # err_cap
        ]
        lib.ursula_engine_play_note_pcm.restype = ctypes.c_int32

        lib.ursula_engine_free_pcm.argtypes = [c_pcm_p]
        lib.ursula_engine_free_pcm.restype = None

        lib.ursula_physics_sculpt_pcm.argtypes = [
            c_float_p,         # samples
            ctypes.c_size_t,   # sample_count
            ctypes.c_uint32,   # sample_rate
            ctypes.c_uint32,   # channels
            ctypes.c_char_p,   # preset_name
            ctypes.c_char_p,   # err_buf
            ctypes.c_size_t,   # err_cap
        ]
        lib.ursula_physics_sculpt_pcm.restype = ctypes.c_int32

        lib.ursula_clone_shell_json.argtypes = [
            ctypes.c_char_p,   # wav_path
            ctypes.c_char_p,   # name
            ctypes.c_char_p,   # out_shell_path
            ctypes.c_char_p,   # out_json_buf
            ctypes.c_size_t,   # out_json_cap
        ]
        lib.ursula_clone_shell_json.restype = ctypes.c_int32

        lib.ursula_prompt_to_sliders_json.argtypes = [
            ctypes.c_char_p,   # prompt
            ctypes.c_char_p,   # out_json_buf
            ctypes.c_size_t,   # out_json_cap
        ]
        lib.ursula_prompt_to_sliders_json.restype = ctypes.c_int32

        # Stage-8 v2 synthesis + in-RAM ECHOGRAM verifier (graceful fallback on older dylibs)
        synth_v2 = getattr(lib, "ursula_engine_synthesize_pcm_v2", None)
        if synth_v2 is not None:
            synth_v2.argtypes = [
                ctypes.c_void_p,                        # handle
                ctypes.POINTER(UrsulaSynthOptions),     # opts
                c_pcm_p,                                # out_pcm
                ctypes.c_char_p,                        # err_buf
                ctypes.c_size_t,                        # err_cap
            ]
            synth_v2.restype = ctypes.c_int32
            self._has_synthesize_v2 = True

        verify_pcm = getattr(lib, "ursula_verify_pcm_json", None)
        if verify_pcm is not None:
            verify_pcm.argtypes = [
                c_float_p,          # samples
                ctypes.c_size_t,    # sample_count
                ctypes.c_uint32,    # sample_rate
                ctypes.c_uint32,    # channels
                ctypes.c_char_p,    # out_json_buf
                ctypes.c_size_t,    # out_json_cap
            ]
            verify_pcm.restype = ctypes.c_int32
            self._has_verify_pcm_json = True

        # Stage-8 additive FFI symbols (gracefully optional via getattr for forward/backward ABI compat)
        synth_v2_morph = getattr(lib, "ursula_engine_synthesize_pcm_v2_morph", None)
        if synth_v2_morph is not None:
            synth_v2_morph.argtypes = [
                ctypes.c_void_p,                        # handle
                ctypes.POINTER(UrsulaSynthOptions),     # opts_ptr
                ctypes.c_int32,                         # has_vowel_xy
                ctypes.c_float,                         # vx0
                ctypes.c_float,                         # vy0
                ctypes.c_int32,                         # has_vowel_xy_end
                ctypes.c_float,                         # vx1
                ctypes.c_float,                         # vy1
                ctypes.c_float,                         # vowel_xy_mix
                ctypes.c_float,                         # pb0
                ctypes.c_float,                         # pb1
                c_pcm_p,                                # out_pcm
                ctypes.c_char_p,                        # err_buf
                ctypes.c_size_t,                        # err_cap
            ]
            synth_v2_morph.restype = ctypes.c_int32
            self._has_synthesize_v2_morph = True

        pcm_to_wav16 = getattr(lib, "ursula_pcm_to_wav16", None)
        if pcm_to_wav16 is not None:
            pcm_to_wav16.argtypes = [
                c_float_p,                          # samples
                ctypes.c_size_t,                    # sample_count
                ctypes.c_uint32,                    # sample_rate
                ctypes.c_uint32,                    # channels
                ctypes.c_void_p,                    # out_bytes
                ctypes.c_size_t,                    # out_cap
                ctypes.POINTER(ctypes.c_size_t),    # out_written
            ]
            pcm_to_wav16.restype = ctypes.c_int32
            self._has_pcm_to_wav16 = True

        svc_pcm = getattr(lib, "ursula_svc_pcm", None)
        if svc_pcm is not None:
            svc_pcm.argtypes = [
                ctypes.c_void_p,    # handle
                c_float_p,          # input_samples
                ctypes.c_size_t,    # input_count
                ctypes.c_uint32,    # input_sr
                ctypes.c_float,     # pitch_shift_st
                ctypes.c_float,     # formant_shift_st
                ctypes.c_char_p,    # carrier_mode
                ctypes.c_int32,     # phase_mod_noise
                ctypes.c_char_p,    # physics_preset
                ctypes.c_char_p,    # shell_path
                ctypes.c_char_p,    # prompt
                ctypes.c_uint64,    # seed
                c_pcm_p,            # out_pcm
                ctypes.c_char_p,    # err_buf
                ctypes.c_size_t,    # err_cap
            ]
            svc_pcm.restype = ctypes.c_int32
            self._has_svc_pcm = True

        raw_ver = lib.ursula_version()
        if not raw_ver:
            raise RuntimeError(f"ursula_version() returned NULL from {path}")
        self._lib = lib
        self._version = raw_ver.decode("utf-8", errors="replace")
        self._available = True

    @property
    def available(self) -> bool:
        return self._available

    @property
    def has_synthesize_v2(self) -> bool:
        return self._available and self._has_synthesize_v2

    @property
    def has_synthesize_v2_morph(self) -> bool:
        return self._available and self._has_synthesize_v2_morph

    @property
    def has_pcm_to_wav16(self) -> bool:
        return self._available and self._has_pcm_to_wav16

    @property
    def has_svc_pcm(self) -> bool:
        return self._available and self._has_svc_pcm

    @property
    def has_verify_pcm_json(self) -> bool:
        return self._available and self._has_verify_pcm_json

    def pcm_to_wav16_bytes(
        self,
        samples_ptr: Any,
        sample_count: int,
        sample_rate: int,
        channels: int,
    ) -> bytes:
        """Encode interleaved f32 PCM to 44-byte RIFF/WAVE PCM16 bytes in Rust (<0.3 ms)."""
        if not self.has_pcm_to_wav16 or self._lib is None:
            raise RuntimeError("Resident libursula_engine.dylib does not export ursula_pcm_to_wav16.")
        sr = int(sample_rate)
        ch = int(channels)
        usable = int(sample_count)
        if ch == 2 and (usable & 1):
            usable -= 1
        out_cap = 44 + max(0, usable) * 2 + 64
        out_buf = ctypes.create_string_buffer(out_cap)
        out_written = ctypes.c_size_t(0)
        rc = self._lib.ursula_pcm_to_wav16(
            samples_ptr,
            usable,
            sr,
            ch,
            out_buf,
            out_cap,
            ctypes.byref(out_written),
        )
        if rc == URSULA_ERR_BUFFER_TOO_SMALL and out_written.value > out_cap:
            out_cap = int(out_written.value) + 64
            out_buf = ctypes.create_string_buffer(out_cap)
            out_written = ctypes.c_size_t(0)
            rc = self._lib.ursula_pcm_to_wav16(
                samples_ptr,
                usable,
                sr,
                ch,
                out_buf,
                out_cap,
                ctypes.byref(out_written),
            )
        if rc != URSULA_OK:
            raise RuntimeError(f"ursula_pcm_to_wav16 failed (rc={rc})")
        written = int(out_written.value)
        if written < 44 or written > out_cap:
            raise RuntimeError(f"ursula_pcm_to_wav16 returned invalid byte count: {written}")
        return out_buf.raw[:written]

    @property
    def version(self) -> Optional[str]:
        return self._version

    @property
    def dylib_path(self) -> Path:
        return self._dylib_path

    def cached_handle_count(self) -> int:
        with self._lock:
            return len(self._handles)

    def _destroy_handle_unlocked(self, handle: Optional[int]) -> None:
        if handle and self._lib is not None:
            self._lib.ursula_engine_destroy(ctypes.c_void_p(handle))

    def _release_slot(self, slot: _EngineSlot) -> None:
        handle_to_destroy: Optional[int] = None
        with self._lock:
            slot.refcount -= 1
            if slot.refcount <= 0 and slot.evicted and slot.handle is not None:
                handle_to_destroy = slot.handle
                slot.handle = None
        self._destroy_handle_unlocked(handle_to_destroy)

    @contextmanager
    def borrow_engine(
        self,
        flow_path: str,
        vocoder_path: str,
    ) -> Iterator[Tuple[int, float, bool]]:
        """Acquire a refcounted resident UrsulaEngineHandle (0 ms reload on LRU-3 hit)."""
        if not self._available or self._lib is None:
            raise RuntimeError(f"Resident libursula_engine.dylib is not loaded ({self._dylib_path})")

        f_str = str(Path(flow_path).resolve())
        v_str = str(Path(vocoder_path).resolve())
        key = (f_str, v_str)
        try:
            mtimes = (os.stat(f_str).st_mtime_ns, os.stat(v_str).st_mtime_ns)
        except OSError as exc:
            raise FileNotFoundError(f"Model file unavailable: {exc}") from exc

        evicted_handles: List[int] = []
        slot: Optional[_EngineSlot] = None
        load_ms = 0.0
        cache_hit = False

        with self._lock:
            existing = self._handles.get(key)
            if existing is not None and existing.mtimes == mtimes and existing.handle is not None:
                self._handles.move_to_end(key)
                existing.refcount += 1
                slot = existing
                cache_hit = True
            else:
                if existing is not None:
                    self._handles.pop(key, None)
                    existing.evicted = True
                    existing.refcount -= 1
                    if existing.refcount <= 0 and existing.handle is not None:
                        evicted_handles.append(existing.handle)
                        existing.handle = None

                err_buf = ctypes.create_string_buffer(1024)
                t0 = time.perf_counter()
                raw_handle = self._lib.ursula_engine_create(
                    f_str.encode("utf-8"),
                    v_str.encode("utf-8"),
                    err_buf,
                    len(err_buf),
                )
                load_ms = (time.perf_counter() - t0) * 1000.0
                if not raw_handle:
                    msg = err_buf.value.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"ursula_engine_create failed: {msg or 'unknown error'}")

                while len(self._handles) >= self._max_handles:
                    _, oldest = self._handles.popitem(last=False)
                    oldest.evicted = True
                    oldest.refcount -= 1
                    if oldest.refcount <= 0 and oldest.handle is not None:
                        evicted_handles.append(oldest.handle)
                        oldest.handle = None

                slot = _EngineSlot(key, mtimes, int(raw_handle))
                slot.refcount += 1  # caller reference (in addition to cache reference)
                self._handles[key] = slot

        for h in evicted_handles:
            self._destroy_handle_unlocked(h)

        assert slot is not None and slot.handle is not None
        try:
            yield slot.handle, load_ms, cache_hit
        finally:
            self._release_slot(slot)

    def verify_pcm_json(
        self,
        samples_ptr: Any,
        sample_count: int,
        sample_rate: int,
        channels: int,
    ) -> Dict[str, Any]:
        """Run pure-Rust in-RAM ECHOGRAM + F0 + peak/RMS/clip verifier on an f32 PCM buffer."""
        if not self.has_verify_pcm_json or self._lib is None:
            raise RuntimeError("Resident libursula_engine.dylib does not export ursula_verify_pcm_json.")
        cap = 4096
        while cap <= 262_144:
            buf = ctypes.create_string_buffer(cap)
            rc = self._lib.ursula_verify_pcm_json(
                samples_ptr,
                int(sample_count),
                int(sample_rate),
                int(channels),
                buf,
                cap,
            )
            if rc == URSULA_ERR_BUFFER_TOO_SMALL:
                cap *= 2
                continue
            raw_json = buf.value.decode("utf-8", errors="replace")
            if rc != URSULA_OK:
                raise RuntimeError(f"ursula_verify_pcm_json failed (rc={rc}): {raw_json}")
            parsed = json.loads(raw_json)
            if not isinstance(parsed, dict):
                raise RuntimeError("ursula_verify_pcm_json returned non-object JSON")
            return parsed
        raise RuntimeError("ursula_verify_pcm_json output exceeded 256 KiB cap")

    def verify_wav_file(self, wav_path: Path) -> Optional[Dict[str, Any]]:
        """Best-effort ECHOGRAM quality check for a PCM16 WAV on disk (used for cache/CLI fallback)."""
        if not self.has_verify_pcm_json or self._lib is None:
            return None
        try:
            with wave.open(str(wav_path), "rb") as wf:
                if wf.getsampwidth() != 2:
                    return None
                nch = wf.getnchannels()
                sr = wf.getframerate()
                nframes = wf.getnframes()
                if nframes <= 0 or nch not in (1, 2):
                    return None
                raw = wf.readframes(nframes)
            pcm16 = array.array("h")
            pcm16.frombytes(raw)
            if sys.byteorder == "big":
                pcm16.byteswap()
            inv = 1.0 / 32768.0
            f_arr = (ctypes.c_float * len(pcm16))(*(s * inv for s in pcm16))
            ver = self.verify_pcm_json(f_arr, len(pcm16), sr, nch)
            return _extract_quality_summary(ver) if ver.get("ok") else None
        except Exception:
            return None

    def _finish_pcm_buffer(
        self,
        pcm: UrsulaPcmBuffer,
        physics_preset: str,
        *,
        apply_physics: bool = True,
        gentle_normalize: bool,
        load_ms: float,
        cache_hit: bool,
    ) -> Dict[str, Any]:
        assert self._lib is not None
        if apply_physics and physics_preset and physics_preset != "neutral" and pcm.sample_count > 0:
            err_buf = ctypes.create_string_buffer(512)
            rc_phys = self._lib.ursula_physics_sculpt_pcm(
                pcm.samples,
                pcm.sample_count,
                pcm.sample_rate,
                pcm.channels,
                physics_preset.encode("utf-8"),
                err_buf,
                len(err_buf),
            )
            if rc_phys != URSULA_OK:
                msg = err_buf.value.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"ursula_physics_sculpt_pcm('{physics_preset}') failed (rc={rc_phys}): {msg}"
                )

        sr = int(pcm.sample_rate)
        ch = int(pcm.channels)
        sc = int(pcm.sample_count)
        n_frames = sc // ch if ch > 0 else 0

        quality: Optional[Dict[str, Any]] = None
        if self.has_verify_pcm_json and sc > 0 and pcm.samples:
            ver = self.verify_pcm_json(pcm.samples, sc, sr, ch)
            if ver.get("ok"):
                quality = _extract_quality_summary(ver)

        wav_bytes = pcm_buffer_to_wav_bytes(
            pcm.samples, sc, sr, ch, gentle_normalize=gentle_normalize, ffi=self,
        )
        return {
            "wav_bytes": wav_bytes,
            "sample_rate": sr,
            "channels": ch,
            "sample_count": sc,
            "n_frames": n_frames,
            "duration_s": round(n_frames / float(sr), 3) if sr > 0 else 0.0,
            "file_bytes": len(wav_bytes),
            "model_load_ms": round(load_ms, 2),
            "handle_cache_hit": bool(cache_hit),
            "quality": quality,
        }

    def synthesize_pcm_v2(
        self,
        *,
        flow_path: str,
        vocoder_path: str,
        mode: int,
        singer_id: int,
        lyrics: Optional[str] = None,
        midi_csv: Optional[str] = None,
        phonemes_score: Optional[str] = None,
        vowel: Optional[str] = None,
        lang: Optional[str] = None,
        tempo: float = 104.0,
        midi_note: float = 60.0,
        dur_sec: float = 0.75,
        breath: float = 0.20,
        tension: float = 0.0,
        clean_studio: float = 1.0,
        chest: float = 0.0,
        air: float = 0.25,
        brightness: float = 0.0,
        fry: float = 0.0,
        seed: int = 42,
        double_track: bool = False,
        refine_steps: int = 0,
        phase_mod_noise: bool = False,
        carrier_mode: Optional[str] = DEFAULT_CARRIER_MODE,
        physics_preset: Optional[str] = DEFAULT_PHYSICS_PRESET,
        shell_path: Optional[str] = None,
        preset_id: Optional[str] = None,
        prompt: Optional[str] = None,
        vowel_xy: Optional[List[float]] = None,
        vowel_xy_end: Optional[List[float]] = None,
        vowel_xy_mix: float = 1.0,
        pb0: float = 0.0,
        pb1: float = 0.0,
        gentle_normalize: bool = True,
    ) -> Dict[str, Any]:
        """Run unified v2 / v2_morph in-RAM synthesis (lyrics/phonemes/note + carrier/phase_mod/lang/physics/morph) at 0 ms warm reload."""
        wants_morph = (
            vowel_xy is not None
            or vowel_xy_end is not None
            or abs(float(pb0)) > 1e-6
            or abs(float(pb1)) > 1e-6
        )
        if wants_morph:
            if not self.has_synthesize_v2_morph:
                raise RuntimeError(
                    "Resident libursula_engine.dylib does not export ursula_engine_synthesize_pcm_v2_morph."
                )
        elif not self.has_synthesize_v2:
            raise RuntimeError("Resident libursula_engine.dylib does not export ursula_engine_synthesize_pcm_v2.")
        with self.borrow_engine(flow_path, vocoder_path) as (handle, load_ms, cache_hit):
            assert self._lib is not None
            # Keep encoded bytes alive across the C call so ctypes pointers remain valid
            b_lyrics = _encode_optional_cstr(lyrics)
            b_midi = _encode_optional_cstr(midi_csv)
            b_phonemes = _encode_optional_cstr(phonemes_score)
            b_vowel = _encode_optional_cstr(vowel)
            b_lang = _encode_optional_cstr(lang)
            b_carrier = _encode_optional_cstr(carrier_mode)
            b_physics = _encode_optional_cstr(physics_preset)
            b_shell = _encode_optional_cstr(shell_path)
            b_preset = _encode_optional_cstr(preset_id)
            b_prompt = _encode_optional_cstr(prompt)

            opts = UrsulaSynthOptions(
                struct_size=ctypes.sizeof(UrsulaSynthOptions),
                mode=int(mode),
                singer_id=int(singer_id),
                lyrics=b_lyrics,
                midi_csv=b_midi,
                phonemes_score=b_phonemes,
                vowel=b_vowel,
                lang=b_lang,
                tempo=float(tempo),
                midi_note=float(midi_note),
                dur_sec=float(dur_sec),
                breath=float(breath),
                tension=float(tension),
                clean_studio=float(clean_studio),
                chest=float(chest),
                air=float(air),
                brightness=float(brightness),
                fry=float(fry),
                seed=int(seed),
                double_track=1 if double_track else 0,
                refine_steps=int(refine_steps),
                phase_mod_noise=1 if phase_mod_noise else 0,
                _pad0=0,
                carrier_mode=b_carrier,
                physics_preset=b_physics,
                shell_path=b_shell,
                preset_id=b_preset,
                prompt=b_prompt,
            )

            pcm = UrsulaPcmBuffer()
            err_buf = ctypes.create_string_buffer(1024)
            try:
                if wants_morph:
                    has_vxy = 1 if vowel_xy is not None else 0
                    vx0 = float(vowel_xy[0]) if vowel_xy is not None else 0.0
                    vy0 = float(vowel_xy[1]) if vowel_xy is not None else 0.0
                    has_vxy_end = 1 if vowel_xy_end is not None else 0
                    vx1 = float(vowel_xy_end[0]) if vowel_xy_end is not None else vx0
                    vy1 = float(vowel_xy_end[1]) if vowel_xy_end is not None else vy0
                    mix = max(0.0, min(1.0, float(vowel_xy_mix)))
                    rc = self._lib.ursula_engine_synthesize_pcm_v2_morph(
                        ctypes.c_void_p(handle),
                        ctypes.byref(opts),
                        has_vxy,
                        vx0,
                        vy0,
                        has_vxy_end,
                        vx1,
                        vy1,
                        mix,
                        float(pb0),
                        float(pb1),
                        ctypes.byref(pcm),
                        err_buf,
                        len(err_buf),
                    )
                    if rc != URSULA_OK:
                        msg = err_buf.value.decode("utf-8", errors="replace").strip()
                        raise RuntimeError(f"ursula_engine_synthesize_pcm_v2_morph failed (rc={rc}): {msg}")
                else:
                    rc = self._lib.ursula_engine_synthesize_pcm_v2(
                        ctypes.c_void_p(handle),
                        ctypes.byref(opts),
                        ctypes.byref(pcm),
                        err_buf,
                        len(err_buf),
                    )
                    if rc != URSULA_OK:
                        msg = err_buf.value.decode("utf-8", errors="replace").strip()
                        raise RuntimeError(f"ursula_engine_synthesize_pcm_v2 failed (rc={rc}): {msg}")
                return self._finish_pcm_buffer(
                    pcm,
                    physics_preset or DEFAULT_PHYSICS_PRESET,
                    apply_physics=False,
                    gentle_normalize=gentle_normalize,
                    load_ms=load_ms,
                    cache_hit=cache_hit,
                )
            finally:
                self._lib.ursula_engine_free_pcm(ctypes.byref(pcm))

    def svc_pcm(
        self,
        *,
        flow_path: str,
        vocoder_path: str,
        input_samples: array.array,
        input_sr: int,
        pitch_shift_st: float = 0.0,
        formant_shift_st: float = 0.0,
        carrier_mode: Optional[str] = DEFAULT_CARRIER_MODE,
        phase_mod_noise: bool = False,
        physics_preset: Optional[str] = DEFAULT_PHYSICS_PRESET,
        shell_path: Optional[str] = None,
        prompt: Optional[str] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Run zero-disk in-RAM Singing Voice / Hum-to-Instrument Conversion via `ursula_svc_pcm`."""
        if not self.has_svc_pcm:
            raise RuntimeError("Resident libursula_engine.dylib does not export ursula_svc_pcm.")
        n_samples = len(input_samples)
        if n_samples <= 0:
            raise ValueError("Input audio contains 0 samples.")
        c_in = (ctypes.c_float * n_samples).from_buffer(input_samples)
        with self.borrow_engine(flow_path, vocoder_path) as (handle, load_ms, cache_hit):
            assert self._lib is not None
            b_carrier = _encode_optional_cstr(carrier_mode)
            b_physics = _encode_optional_cstr(physics_preset)
            b_shell = _encode_optional_cstr(shell_path)
            b_prompt = _encode_optional_cstr(prompt)
            pcm = UrsulaPcmBuffer()
            err_buf = ctypes.create_string_buffer(1024)
            try:
                rc = self._lib.ursula_svc_pcm(
                    ctypes.c_void_p(handle),
                    c_in,
                    n_samples,
                    int(input_sr),
                    float(pitch_shift_st),
                    float(formant_shift_st),
                    b_carrier,
                    1 if phase_mod_noise else 0,
                    b_physics,
                    b_shell,
                    b_prompt,
                    int(seed),
                    ctypes.byref(pcm),
                    err_buf,
                    len(err_buf),
                )
                if rc != URSULA_OK:
                    msg = err_buf.value.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"ursula_svc_pcm failed (rc={rc}): {msg}")
                return self._finish_pcm_buffer(
                    pcm,
                    physics_preset or DEFAULT_PHYSICS_PRESET,
                    apply_physics=False,
                    gentle_normalize=False,
                    load_ms=load_ms,
                    cache_hit=cache_hit,
                )
            finally:
                self._lib.ursula_engine_free_pcm(ctypes.byref(pcm))

    def sing_pcm(
        self,
        *,
        flow_path: str,
        vocoder_path: str,
        singer_id: int,
        lyrics: str,
        midi_csv: str,
        tempo: float,
        breath: float,
        tension: float,
        clean_studio: float,
        chest: float,
        air: float,
        brightness: float,
        fry: float,
        seed: int,
        double_track: bool,
        refine_steps: int,
        shell_path: Optional[str] = None,
        preset_id: Optional[str] = None,
        prompt: Optional[str] = None,
        physics_preset: str = DEFAULT_PHYSICS_PRESET,
        gentle_normalize: bool = True,
    ) -> Dict[str, Any]:
        """Run in-RAM singing synthesis + optional physics sculpt via resident FFI (0 ms reload)."""
        with self.borrow_engine(flow_path, vocoder_path) as (handle, load_ms, cache_hit):
            assert self._lib is not None
            pcm = UrsulaPcmBuffer()
            err_buf = ctypes.create_string_buffer(1024)
            try:
                rc = self._lib.ursula_engine_sing_pcm(
                    ctypes.c_void_p(handle),
                    int(singer_id),
                    lyrics.encode("utf-8"),
                    midi_csv.encode("utf-8"),
                    float(tempo),
                    float(breath),
                    float(tension),
                    float(clean_studio),
                    float(chest),
                    float(air),
                    float(brightness),
                    float(fry),
                    int(seed),
                    1 if double_track else 0,
                    int(refine_steps),
                    _encode_optional_cstr(shell_path),
                    _encode_optional_cstr(preset_id),
                    _encode_optional_cstr(prompt),
                    ctypes.byref(pcm),
                    err_buf,
                    len(err_buf),
                )
                if rc != URSULA_OK:
                    msg = err_buf.value.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"ursula_engine_sing_pcm failed (rc={rc}): {msg}")
                return self._finish_pcm_buffer(
                    pcm,
                    physics_preset,
                    gentle_normalize=gentle_normalize,
                    load_ms=load_ms,
                    cache_hit=cache_hit,
                )
            finally:
                self._lib.ursula_engine_free_pcm(ctypes.byref(pcm))

    def play_note_pcm(
        self,
        *,
        flow_path: str,
        vocoder_path: str,
        singer_id: int,
        vowel_ph: str,
        midi: float,
        dur_s: float,
        breath: float,
        tension: float,
        clean_studio: float,
        chest: float,
        air: float,
        brightness: float,
        fry: float,
        seed: int,
        double_track: bool,
        refine_steps: int,
        shell_path: Optional[str] = None,
        preset_id: Optional[str] = None,
        prompt: Optional[str] = None,
        physics_preset: str = DEFAULT_PHYSICS_PRESET,
        gentle_normalize: bool = True,
    ) -> Dict[str, Any]:
        """Run in-RAM single-note audition + optional physics sculpt via resident FFI (0 ms reload)."""
        with self.borrow_engine(flow_path, vocoder_path) as (handle, load_ms, cache_hit):
            assert self._lib is not None
            pcm = UrsulaPcmBuffer()
            err_buf = ctypes.create_string_buffer(1024)
            try:
                rc = self._lib.ursula_engine_play_note_pcm(
                    ctypes.c_void_p(handle),
                    int(singer_id),
                    _encode_optional_cstr(vowel_ph),
                    float(midi),
                    float(dur_s),
                    float(breath),
                    float(tension),
                    float(clean_studio),
                    float(chest),
                    float(air),
                    float(brightness),
                    float(fry),
                    int(seed),
                    1 if double_track else 0,
                    int(refine_steps),
                    _encode_optional_cstr(shell_path),
                    _encode_optional_cstr(preset_id),
                    _encode_optional_cstr(prompt),
                    ctypes.byref(pcm),
                    err_buf,
                    len(err_buf),
                )
                if rc != URSULA_OK:
                    msg = err_buf.value.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"ursula_engine_play_note_pcm failed (rc={rc}): {msg}")
                return self._finish_pcm_buffer(
                    pcm,
                    physics_preset,
                    gentle_normalize=gentle_normalize,
                    load_ms=load_ms,
                    cache_hit=cache_hit,
                )
            finally:
                self._lib.ursula_engine_free_pcm(ctypes.byref(pcm))

    def prompt_to_sliders_json(self, prompt: str) -> Dict[str, Any]:
        """Call `ursula_prompt_to_sliders_json` in resident FFI with automatic buffer growth."""
        if not self._available or self._lib is None:
            raise RuntimeError("Resident libursula_engine.dylib is not loaded.")
        prompt_bytes = prompt.encode("utf-8")
        cap = 16384
        while cap <= 1_048_576:
            buf = ctypes.create_string_buffer(cap)
            rc = self._lib.ursula_prompt_to_sliders_json(prompt_bytes, buf, cap)
            if rc == URSULA_ERR_BUFFER_TOO_SMALL:
                cap *= 2
                continue
            raw_json = buf.value.decode("utf-8", errors="replace")
            if rc != URSULA_OK:
                raise RuntimeError(f"ursula_prompt_to_sliders_json failed (rc={rc}): {raw_json}")
            parsed = json.loads(raw_json)
            if not isinstance(parsed, dict):
                raise RuntimeError("ursula_prompt_to_sliders_json returned non-object JSON")
            return parsed
        raise RuntimeError("ursula_prompt_to_sliders_json output exceeded 1 MiB cap")

    def default_sliders(self) -> Dict[str, Any]:
        """Return cached baseline slider map reported by Rust `ursula_prompt_to_sliders_json(\"\")`."""
        if self._default_sliders_cache is not None:
            return dict(self._default_sliders_cache)
        rep = self.prompt_to_sliders_json("")
        sliders = dict(rep.get("sliders") or {})
        self._default_sliders_cache = sliders
        return dict(sliders)

    def clone_shell_json(
        self,
        wav_path: str,
        name: Optional[str],
        out_shell_path: Optional[str],
    ) -> Dict[str, Any]:
        """Call `ursula_clone_shell_json` directly in resident FFI (zero fork/exec)."""
        if not self._available or self._lib is None:
            raise RuntimeError("Resident libursula_engine.dylib is not loaded.")
        wav_bytes = str(wav_path).encode("utf-8")
        name_bytes = _encode_optional_cstr(name)
        out_bytes = _encode_optional_cstr(out_shell_path)
        cap = 262_144
        while cap <= 4_194_304:
            buf = ctypes.create_string_buffer(cap)
            rc = self._lib.ursula_clone_shell_json(wav_bytes, name_bytes, out_bytes, buf, cap)
            if rc == URSULA_ERR_BUFFER_TOO_SMALL:
                cap *= 2
                continue
            raw_json = buf.value.decode("utf-8", errors="replace")
            if rc != URSULA_OK:
                err_msg = raw_json
                try:
                    err_obj = json.loads(raw_json)
                    if isinstance(err_obj, dict) and err_obj.get("error"):
                        err_msg = str(err_obj["error"])
                except json.JSONDecodeError:
                    pass
                raise RuntimeError(f"Voice shell cloning failed (rc={rc}): {err_msg}")
            parsed = json.loads(raw_json)
            if not isinstance(parsed, dict):
                raise RuntimeError("ursula_clone_shell_json returned non-object JSON")
            return parsed
        raise RuntimeError("ursula_clone_shell_json output exceeded 4 MiB cap")

    def close(self) -> None:
        """Destroy all cached engine handles cleanly (safe to call multiple times)."""
        handles_to_destroy: List[int] = []
        with self._lock:
            while self._handles:
                _, slot = self._handles.popitem(last=False)
                slot.evicted = True
                slot.refcount -= 1
                if slot.refcount <= 0 and slot.handle is not None:
                    handles_to_destroy.append(slot.handle)
                    slot.handle = None
        for h in handles_to_destroy:
            self._destroy_handle_unlocked(h)


_RESIDENT_FFI_LOCK = threading.Lock()
_RESIDENT_FFI_SINGLETON: Optional[ResidentUrsulaFFI] = None


def get_resident_ffi() -> ResidentUrsulaFFI:
    """Return the process-wide thread-safe ResidentUrsulaFFI singleton (with atexit cleanup)."""
    global _RESIDENT_FFI_SINGLETON
    if _RESIDENT_FFI_SINGLETON is not None:
        return _RESIDENT_FFI_SINGLETON
    with _RESIDENT_FFI_LOCK:
        if _RESIDENT_FFI_SINGLETON is None:
            inst = ResidentUrsulaFFI()
            atexit.register(inst.close)
            _RESIDENT_FFI_SINGLETON = inst
        return _RESIDENT_FFI_SINGLETON


# =============================================================================
# Preset Vault (models/presets/ursula_presets_v1.json) & Prompt-to-Sliders
# =============================================================================
_PRESET_VAULT_CACHE: Optional[Tuple[int, int, Dict[str, Any]]] = None

# Lightweight voice/vocoder routing hints not encoded in Rust SliderState
_PROMPT_VOICE_HINTS: Dict[str, int] = {
    "swedish": 28,
    "nordic": 28,
    "sv": 28,
    "alto": 20,
    "soprano": 0,
    "tenor": 1,
    "baritone": 22,
    "bass": 11,
}
_PROMPT_VOCODER_HINTS: Dict[str, str] = {
    "retro": "retro",
    "vintage": "retro",
    "lofi": "retro",
    "lo-fi": "retro",
    "vocalizer": "retro",
    "nsf": "retro",
}
_NEGATION_QUALIFIERS = frozenset({"no", "zero", "without"})
_BRIGHT_MODE_PHRASES = frozenset({"bright", "brighter", "crisp", "crispy", "sparkly", "present"})
_ZERO_DOUBLE_PHRASES = frozenset({"mono", "dry", "centered"})
_DEADPAN_PHRASES = frozenset({"deadpan", "robot", "robotic", "tuned", "rap", "chant"})
_QUALIFIER_STOPWORDS = frozenset({
    "a", "an", "the", "of", "bit", "little", "with", "and", "more",
    "touch", "hint", "slightly", "subtle", "very", "super", "ultra",
    "heavy", "extra", "less", "reduce", "no", "zero", "without",
})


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


def _extract_prompt_hints(
    tokens: List[str],
    lock_voice: bool,
) -> Tuple[Optional[int], Optional[str], List[str]]:
    """Extract optional voice_id and vocoder hints from normalized prompt tokens."""
    voice_id_change: Optional[int] = None
    vocoder_change: Optional[str] = None
    matched_voice_tokens: List[str] = []
    for idx, tok in enumerate(tokens):
        negated = idx > 0 and tokens[idx - 1] in _NEGATION_QUALIFIERS
        if not negated and tok in _PROMPT_VOICE_HINTS:
            if not lock_voice:
                voice_id_change = _PROMPT_VOICE_HINTS[tok]
                matched_voice_tokens.append(tok)
        if not negated and tok in _PROMPT_VOCODER_HINTS:
            vocoder_change = _PROMPT_VOCODER_HINTS[tok]
    return voice_id_change, vocoder_change, matched_voice_tokens


def _infer_mode_change(
    ffi_mode: str,
    ffi_matched: List[str],
) -> Optional[str]:
    if ffi_mode != "bright":
        return ffi_mode
    for rule_str in ffi_matched:
        parts = rule_str.split()
        if parts and parts[0] in _NEGATION_QUALIFIERS:
            continue
        if parts and parts[-1] in _BRIGHT_MODE_PHRASES:
            return "bright"
    return None


def compile_prompt_to_sliders(
    prompt: Any,
    preset_id: Any = None,
    lock_voice: bool = False,
) -> Dict[str, Any]:
    """Deterministically compile a natural-language prompt via Rust `ursula_prompt_to_sliders_json`."""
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

    norm = re.sub(r"[^a-z0-9+\-&\s]", " ", prompt_text.lower())
    tokens = norm.split() if norm.strip() else []
    voice_id_change, vocoder_change, matched_voice_tokens = _extract_prompt_hints(tokens, lock_voice)

    ffi = get_resident_ffi()
    mode_change: Optional[str] = None
    matched_rules: List[str] = []
    sliders: Dict[str, Any] = dict(base_sliders)
    backend = "python_fallback"

    if ffi.available:
        backend = "resident_ffi"
        rep = ffi.prompt_to_sliders_json(prompt_text)
        ffi_sliders = dict(rep.get("sliders") or {})
        ffi_matched = [str(r) for r in (rep.get("matched_rules") or [])]
        rust_defaults = ffi.default_sliders()
        mode_change = _infer_mode_change(str(ffi_sliders.get("mode", "bright")), ffi_matched)

        if preset_entry is None:
            sliders = dict(ffi_sliders)
            # Align unchanged default refine_sigma (Rust 0.1 -> Studio 0.08 policy default)
            if abs(float(sliders.get("refine_sigma", DEFAULT_REFINE_SIGMA)) - float(rust_defaults.get("refine_sigma", 0.1))) < 1e-6:
                sliders["refine_sigma"] = DEFAULT_REFINE_SIGMA
        else:
            has_zero_rule = any(
                (r.split()[0] in _NEGATION_QUALIFIERS)
                or (r in _DEADPAN_PHRASES)
                or (r in ("flat", "straight"))
                for r in ffi_matched
                if r.strip()
            )
            has_zero_double = any(
                (r in _ZERO_DOUBLE_PHRASES)
                or (r.split()[0] in _NEGATION_QUALIFIERS and r.split()[-1] in ("double", "wide", "chorus", "choir", "ensemble"))
                for r in ffi_matched
                if r.strip()
            )
            for name, spec in registry.items():
                if "enum" in spec:
                    continue
                if name == "refine_sigma":
                    continue
                cur_ffi = float(ffi_sliders.get(name, rust_defaults.get(name, 0.0)))
                def_ffi = float(rust_defaults.get(name, 0.0))
                if name == "double_width" and has_zero_double and cur_ffi == 0.0:
                    sliders[name] = 0.0
                elif has_zero_rule and cur_ffi == 0.0 and def_ffi > 0.0:
                    sliders[name] = 0.0
                else:
                    sliders[name] = float(base_sliders[name]) + (cur_ffi - def_ffi)
            if mode_change is not None:
                sliders["mode"] = mode_change

        matched_rules = list(ffi_matched)
        for vtok in matched_voice_tokens:
            if vtok not in matched_rules:
                matched_rules.append(vtok)
    else:
        matched_rules = list(matched_voice_tokens)

    sliders = _clamp_slider_map(sliders, registry)

    covered_tokens: set[str] = set(_PROMPT_VOICE_HINTS.keys()) | set(_PROMPT_VOCODER_HINTS.keys())
    for r in matched_rules:
        covered_tokens.update(r.lower().split())
    unmatched_tokens = [
        tok for tok in tokens
        if tok not in covered_tokens and tok not in _QUALIFIER_STOPWORDS
    ]

    effective_deltas: Dict[str, float] = {}
    for name, spec in registry.items():
        if "enum" in spec:
            continue
        diff = round(float(sliders[name]) - float(base_sliders[name]), 4)
        if abs(diff) > 1e-9:
            effective_deltas[name] = diff

    return {
        "ok": True,
        "backend": backend,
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
    breath_explicit = "breath" in payload and payload["breath"] is not None
    tension_explicit = "tension" in payload and payload["tension"] is not None
    clean_explicit = "clean_studio" in payload and payload["clean_studio"] is not None
    breath_src = payload["breath"] if breath_explicit else (
        sliders["breath"] if use_slider_defaults else default_breath
    )
    tension_src = payload["tension"] if tension_explicit else sliders["tension"]
    clean_src = payload["clean_studio"] if clean_explicit else sliders["clean_studio"]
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

    # Extended 4 vocal timbre sliders (--chest, --air, --brightness, --fry)
    chest_explicit = ("chest" in payload and payload["chest"] is not None) or (
        "chest_weight" in payload and payload["chest_weight"] is not None
    )
    air_explicit = "air" in payload and payload["air"] is not None
    brightness_explicit = "brightness" in payload and payload["brightness"] is not None
    fry_explicit = "fry" in payload and payload["fry"] is not None

    chest_src = (
        payload["chest"] if ("chest" in payload and payload["chest"] is not None)
        else (
            payload["chest_weight"] if ("chest_weight" in payload and payload["chest_weight"] is not None)
            else sliders.get("chest_weight", 0.0)
        )
    )
    air_src = payload["air"] if air_explicit else sliders.get("air", 0.25)
    brightness_src = payload["brightness"] if brightness_explicit else sliders.get("brightness", 0.0)
    fry_src = payload["fry"] if fry_explicit else sliders.get("fry", 0.0)

    chest = clamp_float(chest_src, -1.0, 1.0, 0.0)
    air = clamp_float(air_src, 0.0, 1.0, 0.25)
    brightness = clamp_float(brightness_src, -1.0, 1.0, 0.0)
    fry = clamp_float(fry_src, 0.0, 1.0, 0.0)

    sliders["breath"] = round(breath, 4)
    sliders["tension"] = round(tension, 4)
    sliders["chest_weight"] = round(chest, 4)
    sliders["air"] = round(air, 4)
    sliders["brightness"] = round(brightness, 4)
    sliders["fry"] = round(fry, 4)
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
        "chest": chest,
        "air": air,
        "brightness": brightness,
        "fry": fry,
        "extended_sliders_explicit": {
            "chest": chest_explicit,
            "air": air_explicit,
            "brightness": brightness_explicit,
            "fry": fry_explicit,
        },
        "core_sliders_explicit": {
            "breath": breath_explicit,
            "tension": tension_explicit,
            "clean_studio": clean_explicit,
        },
        "prompt_deltas": dict(compiled.get("deltas") or {}),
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
    routing_policy["carrier_cli_supported"] = cli_flags["carrier"]
    routing_policy["phase_mod_noise_cli_supported"] = cli_flags["phase_mod_noise"]
    routing_policy["vowel_xy_cli_supported"] = cli_flags["vowel_xy"]
    routing_policy["default_physics_preset"] = DEFAULT_PHYSICS_PRESET
    routing_policy["physics_presets"] = list(PHYSICS_PRESETS)
    routing_policy["default_carrier"] = DEFAULT_CARRIER_MODE
    routing_policy["allowed_carriers"] = list(ALLOWED_CARRIER_MODES)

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
            "carrier_cli_supported": cli_flags["carrier"],
            "phase_mod_noise_cli_supported": cli_flags["phase_mod_noise"],
            "vowel_xy_cli_supported": cli_flags["vowel_xy"],
        },
        "slider_registry": vault.get("slider_registry", {}),
        "total_presets": len(enriched_presets),
        "presets": enriched_presets,
        "phrase_presets": PRESETS,
    }


def get_cli_supported_flags() -> Dict[str, bool]:
    """Detect optional flags (--wav-format, --preset, --prompt, --shell, --physics, --carrier, --phase-mod-noise, --vowel-xy) advertised by the ursula binary."""
    global _CLI_FLAGS_CACHE
    empty = {
        "wav_format": False,
        "preset": False,
        "prompt": False,
        "shell": False,
        "physics": False,
        "carrier": False,
        "phase_mod_noise": False,
        "vowel_xy": False,
    }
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
        has_carrier = bool(re.search(r"(?:^|\s)--carrier(?:\s|$|=)", help_text))
        has_pmn = bool(re.search(r"(?:^|\s)--phase-mod-noise(?:\s|$|=)", help_text))
        has_vowel_xy = bool(re.search(r"(?:^|\s)--vowel-xy(?:\s|$|=)", help_text))
        if not (has_shell and has_physics and has_carrier and has_pmn and has_vowel_xy):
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
            if not has_carrier:
                has_carrier = bool(re.search(r"(?:^|\s)--carrier(?:\s|$|=)", sing_help))
            if not has_pmn:
                has_pmn = bool(re.search(r"(?:^|\s)--phase-mod-noise(?:\s|$|=)", sing_help))
            if not has_vowel_xy:
                has_vowel_xy = bool(re.search(r"(?:^|\s)--vowel-xy(?:\s|$|=)", sing_help))
        flags["shell"] = has_shell
        flags["physics"] = has_physics
        flags["carrier"] = has_carrier
        flags["phase_mod_noise"] = has_pmn
        flags["vowel_xy"] = has_vowel_xy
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


def resolve_carrier_mode(
    carrier_req: Any,
    cli_supported: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate optional carrier mode (default|flat|lf|brass|bowed|reed) and gate --carrier on CLI support."""
    if carrier_req is None or (isinstance(carrier_req, str) and not carrier_req.strip()):
        carrier = DEFAULT_CARRIER_MODE
    elif not isinstance(carrier_req, str):
        raise ValueError(
            f"Invalid carrier '{carrier_req}'. Allowed: {', '.join(ALLOWED_CARRIER_MODES)}."
        )
    else:
        carrier = carrier_req.strip().lower()
    if carrier not in ALLOWED_CARRIER_MODES:
        raise ValueError(
            f"Unknown carrier '{carrier_req}'. Allowed: {', '.join(ALLOWED_CARRIER_MODES)}."
        )
    if cli_supported is None:
        cli_supported = get_cli_supported_flags()["carrier"]
    pass_cli = bool(carrier != DEFAULT_CARRIER_MODE and cli_supported)
    return {
        "carrier": carrier,
        "cli_flag": ["--carrier", carrier] if pass_cli else None,
        "carrier_cli_passed": pass_cli,
    }


def resolve_phase_mod_noise(
    pmn_req: Any,
    cli_supported: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate optional boolean phase_mod_noise and gate --phase-mod-noise on CLI support."""
    if pmn_req is None:
        enabled = False
    elif isinstance(pmn_req, bool):
        enabled = pmn_req
    else:
        raise ValueError("Invalid phase_mod_noise: expected boolean true or false.")
    if cli_supported is None:
        cli_supported = get_cli_supported_flags()["phase_mod_noise"]
    pass_cli = bool(enabled and cli_supported)
    return {
        "phase_mod_noise": enabled,
        "cli_flag": ["--phase-mod-noise"] if pass_cli else None,
        "phase_mod_noise_cli_passed": pass_cli,
    }


def resolve_vowel_xy(
    vowel_xy_req: Any,
    cli_supported: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate optional continuous 2D vowel morph coordinate [x, y] in [0, 1]^2 and gate --vowel-xy on CLI support."""
    if vowel_xy_req is None:
        return {
            "vowel_xy": None,
            "cli_flag": None,
            "vowel_xy_cli_passed": False,
        }
    if not isinstance(vowel_xy_req, (list, tuple)) or len(vowel_xy_req) != 2:
        raise ValueError("Invalid vowel_xy: expected a 2-element array [x, y] of finite numbers in [0, 1].")
    coords: List[float] = []
    for raw in vowel_xy_req:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError("Invalid vowel_xy: coordinates x and y must be finite numbers in [0, 1].")
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError("Invalid vowel_xy: coordinates x and y must be finite numbers in [0, 1].")
        coords.append(round(max(0.0, min(1.0, val)), 4))
    if cli_supported is None:
        cli_supported = get_cli_supported_flags()["vowel_xy"]
    pass_cli = bool(cli_supported)
    return {
        "vowel_xy": coords,
        "cli_flag": ["--vowel-xy", f"{coords[0]:.4f},{coords[1]:.4f}"] if pass_cli else None,
        "vowel_xy_cli_passed": pass_cli,
    }


def resolve_lang(lang_req: Any) -> Optional[str]:
    """Validate optional explicit language hint (auto|en|ja|sv)."""
    if lang_req is None:
        return None
    if not isinstance(lang_req, str):
        raise ValueError(f"Invalid lang '{lang_req}'. Allowed: auto, en, ja, sv.")
    key = lang_req.strip().lower()
    if key not in LANG_ALIASES:
        raise ValueError(f"Unknown lang '{lang_req}'. Allowed: auto, en, ja, sv.")
    return LANG_ALIASES[key]


def build_extended_slider_cli_flags(
    controls: Dict[str, Any],
    *,
    has_shell: bool = False,
) -> List[str]:
    """Build --chest/--air/--brightness/--fry CLI flags cleanly for /api/sing and /api/play-note.

    Explicit payload overrides are always forwarded (preserving user intent even alongside --shell).
    When no --shell is active and a preset/prompt modified a slider from default, forward it too.
    """
    explicit = controls.get("extended_sliders_explicit") or {}
    from_preset_or_prompt = bool(controls.get("preset_id") or controls.get("prompt")) and not has_shell
    flags: List[str] = []
    specs = (
        ("chest", "--chest", 0.0),
        ("air", "--air", 0.25),
        ("brightness", "--brightness", 0.0),
        ("fry", "--fry", 0.0),
    )
    for key, cli_name, default_val in specs:
        val = float(controls.get(key, default_val))
        if explicit.get(key) or (from_preset_or_prompt and abs(val - default_val) > 1e-6):
            flags.extend([cli_name, f"{val:.3f}"])
    return flags


def validate_cors_origin(origin: Optional[str]) -> Optional[str]:
    """Strict local-origin CORS allowlist: permits ONLY http(s) on localhost, 127.0.0.1, or [::1]."""
    if origin is None or not isinstance(origin, str):
        return None
    cleaned = origin.strip()
    if not cleaned or any(ch in cleaned for ch in ("\r", "\n", " ", "\t", "\x00")):
        return None
    try:
        parsed = urllib.parse.urlsplit(cleaned)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.path != "" or parsed.query != "" or parsed.fragment != "":
        return None
    host = (parsed.hostname or "").lower()
    if host not in _LOCAL_CORS_HOSTS:
        return None
    try:
        _ = parsed.port
    except ValueError:
        return None
    return cleaned


def is_post_origin_allowed(origin: Optional[str]) -> bool:
    """Allow POST requests with no Origin header (local CLI) or an allowlisted local origin."""
    if origin is None:
        return True
    return validate_cors_origin(origin) is not None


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
    voc_studio_v2["label"] = VOCODER_V2_LABEL
    voc_studio_v1 = inspect_vocoder(VOCOS_48K_PATH, b"VOXVOC01")
    voc_studio_v1["label"] = VOCODER_V1_LABEL
    voc_studio_default = voc_studio_v2 if voc_studio_v2["available"] else voc_studio_v1
    voc_retro = inspect_vocoder(RETRO_NSF_PATH, b"VOXNSF01")
    voc_retro["label"] = VOCODER_RETRO_LABEL
    cli_flags = get_cli_supported_flags()
    ffi = get_resident_ffi()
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
        "carrier_cli_supported": cli_flags["carrier"],
        "phase_mod_noise_cli_supported": cli_flags["phase_mod_noise"],
        "vowel_xy_cli_supported": cli_flags["vowel_xy"],
        "binary_available": URSULA_BIN.is_file() and os.access(URSULA_BIN, os.X_OK),
        "ffi_available": ffi.available,
        "ffi_v2_available": ffi.has_synthesize_v2,
        "ffi_v2_morph_available": ffi.has_synthesize_v2_morph,
        "ffi_pcm_to_wav16_available": ffi.has_pcm_to_wav16,
        "ffi_svc_pcm_available": ffi.has_svc_pcm,
        "ffi_verify_available": ffi.has_verify_pcm_json,
        "ffi_version": ffi.version,
        "ffi_dylib_path": str(ffi.dylib_path),
        "ffi_cached_handles": ffi.cached_handle_count(),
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
    # Default / studio / studio_v2 / voxvoc02: prefer VOXVOC02-OMNI-SUPER-v2, fall back cleanly to VOXVOC01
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
    """Accept {name, wav_base64}, decode WAV (<= 15 MB), and clone via resident FFI (or CLI fallback)."""
    models = detect_active_models()
    ffi = get_resident_ffi()
    if not ffi.available and not models["binary_available"]:
        raise RuntimeError(
            f"Neither resident libursula_engine.dylib ({ffi.dylib_path}) nor CLI binary ({URSULA_BIN}) is available."
        )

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

    parsed_shell: Dict[str, Any] = {}
    backend = "cli_subprocess"
    with tempfile.TemporaryDirectory(prefix="ursula_clone_") as td:
        tmp_wav = Path(td) / "source.wav"
        tmp_wav.write_bytes(wav_bytes)
        t0 = time.perf_counter()
        if ffi.available:
            backend = "resident_ffi"
            parsed_shell = ffi.clone_shell_json(str(tmp_wav), display_name, str(out_shell))
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
            if not out_shell.is_file():
                raise RuntimeError("Voice shell cloning failed: output .shell file was not written.")
        else:
            cmd = [
                str(URSULA_BIN), "clone-shell",
                str(tmp_wav),
                "--out", str(out_shell),
                "--name", display_name,
                "--json",
            ]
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

            stdout_str = (proc.stdout or "").strip()
            if stdout_str:
                try:
                    obj = json.loads(stdout_str)
                    if isinstance(obj, dict):
                        parsed_shell = obj
                except json.JSONDecodeError:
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
        "backend": backend,
        "shell_id": slug,
        "name": display_name,
        "shell_path": str(out_shell),
        "file_bytes": out_shell.stat().st_size,
        "elapsed_ms": elapsed_ms,
        "shell_cli_supported": models["shell_cli_supported"] or ffi.available,
    })
    return res


def _decode_wav_bytes_to_mono_f32(wav_bytes: bytes) -> Tuple[array.array, int]:
    """Pure-stdlib RIFF/WAVE decoder (PCM16, PCM24, IEEE f32) returning mono `array('f')` + sample_rate."""
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise ValueError("Input audio is not a valid RIFF/WAVE (.wav) file.")
    fmt_tag: Optional[int] = None
    nch = 0
    sr = 0
    bits = 0
    data_chunk: Optional[bytes] = None
    pos = 12
    total = len(wav_bytes)
    while pos + 8 <= total:
        cid = wav_bytes[pos:pos + 4]
        csz = struct.unpack_from("<I", wav_bytes, pos + 4)[0]
        pos += 8
        end = min(total, pos + csz)
        if cid == b"fmt " and (end - pos) >= 16:
            fmt_tag, nch, sr, _byte_rate, _block_align, bits = struct.unpack_from("<HHIIHH", wav_bytes, pos)
            if fmt_tag == 0xFFFE and (end - pos) >= 40:
                subfmt = struct.unpack_from("<H", wav_bytes, pos + 24)[0]
                fmt_tag = subfmt
        elif cid == b"data":
            data_chunk = wav_bytes[pos:end]
            break
        pos += csz + (csz & 1)

    if fmt_tag is None or data_chunk is None:
        raise ValueError("WAV file is missing required 'fmt ' or 'data' chunk.")
    if nch < 1 or nch > 8:
        raise ValueError(f"Unsupported WAV channel count: {nch} (expected 1..8).")
    if sr < 8000 or sr > 192000:
        raise ValueError(f"Unsupported WAV sample rate: {sr} Hz (expected 8000..192000).")

    mono = array.array("f")
    if fmt_tag == 1 and bits == 16:
        frame_bytes = nch * 2
        n_frames = len(data_chunk) // frame_bytes
        if n_frames <= 0:
            raise ValueError("WAV data chunk contains 0 audio frames.")
        s16 = array.array("h")
        s16.frombytes(data_chunk[:n_frames * frame_bytes])
        if sys.byteorder == "big":
            s16.byteswap()
        inv = 1.0 / 32768.0
        if nch == 1:
            mono.extend(s * inv for s in s16)
        else:
            inv_ch = inv / float(nch)
            for i in range(0, len(s16), nch):
                mono.append(sum(s16[i:i + nch]) * inv_ch)
    elif fmt_tag == 1 and bits == 24:
        frame_bytes = nch * 3
        n_frames = len(data_chunk) // frame_bytes
        if n_frames <= 0:
            raise ValueError("WAV data chunk contains 0 audio frames.")
        inv = 1.0 / 8388608.0
        inv_ch = inv / float(nch)
        mv = memoryview(data_chunk)
        for fi in range(n_frames):
            acc = 0
            base = fi * frame_bytes
            for c in range(nch):
                o = base + c * 3
                val = mv[o] | (mv[o + 1] << 8) | (mv[o + 2] << 16)
                if val & 0x800000:
                    val -= 0x1000000
                acc += val
            mono.append(acc * inv_ch)
    elif fmt_tag == 3 and bits == 32:
        frame_bytes = nch * 4
        n_frames = len(data_chunk) // frame_bytes
        if n_frames <= 0:
            raise ValueError("WAV data chunk contains 0 audio frames.")
        f32 = array.array("f")
        f32.frombytes(data_chunk[:n_frames * frame_bytes])
        if sys.byteorder == "big":
            f32.byteswap()
        if nch == 1:
            mono.extend((s if math.isfinite(s) else 0.0) for s in f32)
        else:
            inv_ch = 1.0 / float(nch)
            for i in range(0, len(f32), nch):
                acc = 0.0
                for s in f32[i:i + nch]:
                    if math.isfinite(s):
                        acc += s
                mono.append(acc * inv_ch)
    else:
        raise ValueError(
            f"Unsupported WAV encoding (format_tag={fmt_tag}, bits_per_sample={bits}); "
            "supported: PCM16, PCM24, IEEE float32."
        )
    if sys.byteorder == "big":
        mono.byteswap()
    return mono, int(sr)


def run_svc_request(
    payload: Dict[str, Any],
    *,
    raw_wav_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Run Singing Voice / Hum-to-Sing / Hum-to-Instrument Conversion via resident FFI or `ursula svc` CLI."""
    models = detect_active_models()
    ffi = get_resident_ffi()

    if raw_wav_bytes is not None:
        wav_bytes = raw_wav_bytes
    else:
        wav_b64 = payload.get("wav_base64")
        if not isinstance(wav_b64, str) or not wav_b64.strip():
            raise ValueError("Provide raw RIFF/WAVE bytes or JSON field 'wav_base64'.")
        b64_clean = wav_b64.strip()
        if "," in b64_clean and b64_clean.lower().startswith("data:"):
            b64_clean = b64_clean.split(",", 1)[1].strip()
        if len(b64_clean) > int(MAX_SVC_WAV_BYTES * 1.4) + 1024:
            raise ValueError("Decoded WAV exceeds 18 MB limit.")
        try:
            wav_bytes = base64.b64decode(b64_clean, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 WAV payload: {exc}") from exc

    if not wav_bytes:
        raise ValueError("Input WAV payload is empty.")
    if len(wav_bytes) > MAX_SVC_WAV_BYTES:
        raise ValueError(
            f"Input WAV size ({len(wav_bytes)} bytes) exceeds 18 MB cap ({MAX_SVC_WAV_BYTES} bytes)."
        )
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise ValueError("Uploaded file is not a valid RIFF/WAVE (.wav) file.")

    voc_req = payload.get("vocoder") or "studio_v2"
    voc_mode, voc_info = select_vocoder(models, str(voc_req))
    if voc_mode == "retro":
        raise ValueError("SVC requires HNM-Vocos 48 kHz vocoder ('studio_v2' or 'studio_v1'), not 'retro'.")

    wav_fmt_info = resolve_wav_format(
        payload.get("wav_format"),
        cli_supported=models["wav_format_cli_supported"],
    )
    physics_info = resolve_physics_preset(
        payload.get("physics"),
        cli_supported=models["physics_cli_supported"],
    )
    carrier_req = payload.get("carrier") if "carrier" in payload else payload.get("carrier_mode")
    carrier_info = resolve_carrier_mode(
        carrier_req,
        cli_supported=models["carrier_cli_supported"],
    )
    pmn_info = resolve_phase_mod_noise(
        payload.get("phase_mod_noise"),
        cli_supported=models["phase_mod_noise_cli_supported"],
    )

    pitch_shift_st = clamp_float(payload.get("pitch_shift_st", 0.0), -24.0, 24.0, 0.0)
    formant_shift_st = clamp_float(payload.get("formant_shift_st", 0.0), -12.0, 12.0, 0.0)
    seed = clamp_int(payload.get("seed", 42), 0, 2**63 - 1, 42)
    nocache = bool(payload.get("nocache", False))

    raw_prompt = payload.get("prompt")
    if raw_prompt is not None and not isinstance(raw_prompt, str):
        raise ValueError("Field 'prompt' must be a string.")
    prompt_text = raw_prompt.strip() if isinstance(raw_prompt, str) and raw_prompt.strip() else None

    shell_req = payload.get("shell_id") if payload.get("shell_id") is not None else payload.get("shell")
    shell_resolved = resolve_shell_path(shell_req, must_exist=True)
    shell_id = shell_resolved[0] if shell_resolved is not None else None
    shell_path = shell_resolved[1] if shell_resolved is not None else None

    use_ffi_svc = bool(ffi.has_svc_pcm and wav_fmt_info["wav_format"] == "pcm16")
    if not use_ffi_svc and not models["binary_available"]:
        raise RuntimeError(
            f"Neither resident ursula_svc_pcm ({ffi.dylib_path}) nor CLI binary ({URSULA_BIN}) is available."
        )

    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    in_sha = hashlib.sha256(wav_bytes).hexdigest()[:24]
    cache_dict: Dict[str, Any] = {
        "op": "svc",
        "in_sha": in_sha,
        "voc": voc_info["filename"],
        "wav_format": wav_fmt_info["wav_format"],
        "pitch_shift_st": round(pitch_shift_st, 3),
        "formant_shift_st": round(formant_shift_st, 3),
        "carrier": carrier_info["carrier"],
        "phase_mod_noise": pmn_info["phase_mod_noise"],
        "physics": physics_info["physics"],
        "seed": seed,
    }
    if prompt_text:
        cache_dict["prompt"] = prompt_text
    if shell_path is not None:
        cache_dict["shell_id"] = shell_id
        cache_dict["shell_mtime"] = shell_path.stat().st_mtime_ns
    h = hashlib.sha256(json.dumps(cache_dict, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    out_wav = RENDERS_DIR / f"svc_{h}.wav"

    if out_wav.is_file() and out_wav.stat().st_size > 44 and not nocache:
        wav_meta = inspect_and_gentle_normalize_wav(out_wav)
        cached_quality = _get_cached_quality_summary(out_wav.name)
        if cached_quality is None and ffi.has_verify_pcm_json:
            cached_quality = ffi.verify_wav_file(out_wav)
            _cache_quality_summary(out_wav.name, cached_quality)
        return {
            "ok": True,
            "backend": "disk_cache",
            "audio_url": f"/renders/{out_wav.name}",
            "duration_s": wav_meta["duration_s"],
            "elapsed_ms": 1,
            "engine": f"SVC+{voc_info['magic']}",
            "vocoder": voc_mode,
            "pitch_shift_st": round(pitch_shift_st, 3),
            "formant_shift_st": round(formant_shift_st, 3),
            "carrier": carrier_info["carrier"],
            "phase_mod_noise": pmn_info["phase_mod_noise"],
            "physics": physics_info["physics"],
            "shell_id": shell_id,
            "prompt": prompt_text,
            "seed": seed,
            "wav_format": wav_fmt_info["wav_format"],
            "sample_rate": wav_meta["sample_rate"],
            "channels": wav_meta["channels"],
            "file_bytes": wav_meta["file_bytes"],
            "quality": cached_quality,
            "cached": True,
        }

    if use_ffi_svc:
        mono_in, in_sr = _decode_wav_bytes_to_mono_f32(wav_bytes)
        t0 = time.perf_counter()
        ffi_res = ffi.svc_pcm(
            flow_path=models["active_flow"]["path"],
            vocoder_path=voc_info["path"],
            input_samples=mono_in,
            input_sr=in_sr,
            pitch_shift_st=pitch_shift_st,
            formant_shift_st=formant_shift_st,
            carrier_mode=carrier_info["carrier"],
            phase_mod_noise=pmn_info["phase_mod_noise"],
            physics_preset=physics_info["physics"],
            shell_path=str(shell_path) if shell_path is not None else None,
            prompt=prompt_text,
            seed=seed,
        )
        _atomic_write_bytes(out_wav, ffi_res["wav_bytes"])
        _cache_quality_summary(out_wav.name, ffi_res.get("quality"))
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
        prune_renders_dir()
        return {
            "ok": True,
            "backend": "resident_ffi",
            "model_load_ms": ffi_res["model_load_ms"],
            "handle_cache_hit": ffi_res["handle_cache_hit"],
            "audio_url": f"/renders/{out_wav.name}",
            "duration_s": round(float(ffi_res["duration_s"]), 3),
            "elapsed_ms": elapsed_ms,
            "engine": f"SVC+{voc_info['magic']}",
            "vocoder": voc_mode,
            "pitch_shift_st": round(pitch_shift_st, 3),
            "formant_shift_st": round(formant_shift_st, 3),
            "carrier": carrier_info["carrier"],
            "phase_mod_noise": pmn_info["phase_mod_noise"],
            "physics": physics_info["physics"],
            "shell_id": shell_id,
            "prompt": prompt_text,
            "seed": seed,
            "wav_format": wav_fmt_info["wav_format"],
            "sample_rate": ffi_res["sample_rate"],
            "channels": ffi_res["channels"],
            "file_bytes": ffi_res["file_bytes"],
            "quality": ffi_res.get("quality"),
            "cached": False,
        }

    # CLI fallback: `ursula svc <in.wav> <vocoder.bin> <out.wav> ... --json`
    cli_meta: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="ursula_svc_") as td:
        tmp_in = Path(td) / "input.wav"
        tmp_out = Path(td) / "output.wav"
        tmp_in.write_bytes(wav_bytes)
        cmd: List[str] = [
            str(URSULA_BIN), "svc",
            str(tmp_in),
            voc_info["path"],
            str(tmp_out),
            "--pitch-shift", f"{pitch_shift_st:.3f}",
            "--formant-shift", f"{formant_shift_st:.3f}",
            "--seed", str(seed),
            "--json",
        ]
        if carrier_info["carrier"] != DEFAULT_CARRIER_MODE:
            cmd.extend(["--carrier", carrier_info["carrier"]])
        if pmn_info["phase_mod_noise"]:
            cmd.append("--phase-mod-noise")
        if physics_info["physics"] != DEFAULT_PHYSICS_PRESET:
            cmd.extend(["--physics", physics_info["physics"]])
        if shell_path is not None:
            cmd.extend(["--shell", str(shell_path)])
        if prompt_text:
            cmd.extend(["--prompt", prompt_text])
        if wav_fmt_info["cli_flag"]:
            cmd.extend(wav_fmt_info["cli_flag"])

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
        if proc.returncode != 0 or not tmp_out.is_file():
            err_msg = (proc.stderr or proc.stdout or f"ursula svc exited with code {proc.returncode}").strip()
            raise RuntimeError(f"SVC failed: {err_msg}")
        _atomic_write_bytes(out_wav, tmp_out.read_bytes())
        stdout_str = (proc.stdout or "").strip()
        if stdout_str:
            for line in reversed(stdout_str.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            cli_meta = obj
                            break
                    except json.JSONDecodeError:
                        pass

    wav_meta = inspect_and_gentle_normalize_wav(out_wav)
    cli_quality = ffi.verify_wav_file(out_wav) if ffi.has_verify_pcm_json else None
    _cache_quality_summary(out_wav.name, cli_quality)
    prune_renders_dir()
    res: Dict[str, Any] = {
        "ok": True,
        "backend": "cli_subprocess",
        "audio_url": f"/renders/{out_wav.name}",
        "duration_s": wav_meta["duration_s"],
        "elapsed_ms": elapsed_ms,
        "engine": f"SVC+{voc_info['magic']}",
        "vocoder": voc_mode,
        "pitch_shift_st": round(pitch_shift_st, 3),
        "formant_shift_st": round(formant_shift_st, 3),
        "carrier": carrier_info["carrier"],
        "phase_mod_noise": pmn_info["phase_mod_noise"],
        "physics": physics_info["physics"],
        "shell_id": shell_id,
        "prompt": prompt_text,
        "seed": seed,
        "wav_format": wav_fmt_info["wav_format"],
        "sample_rate": wav_meta["sample_rate"],
        "channels": wav_meta["channels"],
        "file_bytes": wav_meta["file_bytes"],
        "quality": cli_quality,
        "cached": False,
    }
    for k in ("median_src_f0_hz", "median_dst_f0_hz"):
        if k in cli_meta:
            res[k] = cli_meta[k]
    return res


def is_valid_phoneme_seq(text: str) -> bool:
    toks = [t.strip().lower().rstrip("012") for t in text.strip().split() if t.strip()]
    return bool(toks) and all(t in VALID_PHONEMES_42 for t in toks)


def append_optional_cli_flags(
    cmd: List[str],
    *,
    extended_slider_flags: List[str],
    wav_fmt_info: Dict[str, Any],
    preset_id: Optional[str],
    pass_preset_cli: bool,
    prompt_text: Optional[str],
    pass_prompt_cli: bool,
    shell_path: Optional[Path],
    pass_shell_cli: bool,
    physics_info: Dict[str, Any],
    carrier_info: Dict[str, Any],
    pmn_info: Dict[str, Any],
    double_track: bool,
    vowel_xy_info: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Single authoritative CLI flag builder shared by /api/sing and /api/play-note."""
    if extended_slider_flags:
        cmd.extend(extended_slider_flags)
    if wav_fmt_info["cli_flag"]:
        cmd.extend(wav_fmt_info["cli_flag"])
    if pass_preset_cli and preset_id:
        cmd.extend(["--preset", str(preset_id)])
    if pass_prompt_cli and prompt_text:
        cmd.extend(["--prompt", str(prompt_text)])
    if pass_shell_cli and shell_path is not None:
        cmd.extend(["--shell", str(shell_path)])
    if physics_info["cli_flag"]:
        cmd.extend(physics_info["cli_flag"])
    if carrier_info["cli_flag"]:
        cmd.extend(carrier_info["cli_flag"])
    if pmn_info["cli_flag"]:
        cmd.extend(pmn_info["cli_flag"])
    if vowel_xy_info and vowel_xy_info.get("cli_flag"):
        cmd.extend(vowel_xy_info["cli_flag"])
    if double_track:
        cmd.append("--double-track")
    return cmd


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Write WAV bytes atomically so concurrent HTTP range readers never observe partial files."""
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _read_shell_sliders(shell_path: Optional[Path]) -> Dict[str, float]:
    """Read optional calibrated sliders from a JSON .shell file so FFI calls preserve shell timbre."""
    if shell_path is None:
        return {}
    try:
        raw = shell_path.read_bytes()
        if not raw.lstrip().startswith(b"{"):
            return {}
        obj = json.loads(raw.decode("utf-8", errors="ignore"))
        sl = obj.get("sliders") if isinstance(obj, dict) else None
        if not isinstance(sl, dict):
            return {}
        out: Dict[str, float] = {}
        for dst, keys in (
            ("breath", ("breath",)),
            ("tension", ("tension",)),
            ("clean_studio", ("clean_studio",)),
            ("chest", ("chest", "chest_weight")),
            ("air", ("air",)),
            ("brightness", ("brightness",)),
            ("fry", ("fry",)),
        ):
            for k in keys:
                if k in sl and isinstance(sl[k], (int, float)) and math.isfinite(float(sl[k])):
                    out[dst] = float(sl[k])
                    break
        return out
    except Exception:
        return {}


def _resolve_ffi_slider_args(
    controls: Dict[str, Any],
    shell_path: Optional[Path],
    preset_id: Optional[str],
    prompt_text: Optional[str],
) -> Tuple[float, float, float, float, float, float, float, Optional[str]]:
    """Compute the 7 float sliders + optional prompt passed to `ursula_engine_*_pcm`.

    Inside `ffi.rs`, `prompt` is compiled AFTER applying the 7 float args. Passing pre-prompt
    base values when `prompt_text` is active prevents double-applying prompt deltas while still
    preserving all 17 Rust prompt sliders (formant_shift_st, vibrato, scoop, flip, gain_db, mode).
    """
    core_exp = controls.get("core_sliders_explicit") or {}
    ext_exp = controls.get("extended_sliders_explicit") or {}
    shell_sl = _read_shell_sliders(shell_path) if (shell_path is not None and not preset_id) else {}
    p_deltas = controls.get("prompt_deltas") or {}

    bounds = {
        "breath": (0.0, 1.0),
        "tension": (-1.0, 1.0),
        "clean_studio": (0.0, 1.0),
        "chest": (-1.0, 1.0),
        "air": (0.0, 1.0),
        "brightness": (-1.0, 1.0),
        "fry": (0.0, 1.0),
    }
    delta_key_map = {
        "breath": "breath",
        "tension": "tension",
        "clean_studio": "clean_studio",
        "chest": "chest_weight",
        "air": "air",
        "brightness": "brightness",
        "fry": "fry",
    }

    vals: Dict[str, float] = {}
    for key, (lo, hi) in bounds.items():
        is_explicit = bool(core_exp.get(key) or ext_exp.get(key))
        if not is_explicit and key in shell_sl:
            base_v = shell_sl[key]
        else:
            base_v = float(controls[key])
            if prompt_text:
                d = float(p_deltas.get(delta_key_map[key], 0.0))
                if abs(d) > 1e-9:
                    candidate = base_v - d
                    if lo <= candidate <= hi:
                        base_v = candidate
        vals[key] = max(lo, min(hi, base_v))

    return (
        vals["breath"],
        vals["tension"],
        vals["clean_studio"],
        vals["chest"],
        vals["air"],
        vals["brightness"],
        vals["fry"],
        prompt_text,
    )


def _is_ffi_synthesis_eligible(
    ffi: ResidentUrsulaFFI,
    *,
    voc_mode: str,
    wav_format: str,
    carrier: str,
    phase_mod_noise: bool,
    phonemes_score: str,
    lang: Optional[str] = None,
    refine_steps: int,
    refine_sigma: float,
    vowel_xy_cli_passed: bool = False,
) -> bool:
    """Return True when the request is 100% supported by resident in-RAM FFI.

    With Stage-8 `ursula_engine_synthesize_pcm_v2` (+ `ursula_engine_synthesize_pcm_v2_morph`),
    ALL `pcm16` non-retro requests (including custom carriers, `phase_mod_noise`, `phonemes_score`,
    `lang`, `physics`, and `vowel_xy` when v2_morph is exported) run in RAM at 0.0 ms warm reload.
    Only `pcm24`/`f32`/`retro`, custom refine_sigma, or `--vowel-xy` on pre-morph dylibs fall back
    to the `ursula` CLI. Older v1-only dylibs gracefully fall back for v2-only options.
    """
    if not ffi.available:
        return False
    if vowel_xy_cli_passed and not ffi.has_synthesize_v2_morph:
        return False
    if voc_mode == "retro":
        return False
    if wav_format != "pcm16":
        return False
    if refine_steps > 0 and abs(refine_sigma - DEFAULT_REFINE_SIGMA) > 1e-4:
        return False
    if ffi.has_synthesize_v2:
        return True
    if carrier != DEFAULT_CARRIER_MODE:
        return False
    if phase_mod_noise:
        return False
    if phonemes_score:
        return False
    if lang:
        return False
    return True


# =============================================================================
# Core Synthesis Runners
# =============================================================================
def run_sing_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    models = detect_active_models()
    ffi = get_resident_ffi()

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
    carrier_req = payload.get("carrier") if "carrier" in payload else payload.get("carrier_mode")
    carrier_info = resolve_carrier_mode(
        carrier_req,
        cli_supported=models["carrier_cli_supported"],
    )
    pmn_info = resolve_phase_mod_noise(
        payload.get("phase_mod_noise"),
        cli_supported=models["phase_mod_noise_cli_supported"],
    )
    vowel_xy_info = resolve_vowel_xy(
        payload.get("vowel_xy"),
        cli_supported=models["vowel_xy_cli_supported"],
    )
    vowel_xy_end_info = resolve_vowel_xy(
        payload.get("vowel_xy_end"),
        cli_supported=models["vowel_xy_cli_supported"],
    )
    vowel_xy_mix = clamp_float(payload.get("vowel_xy_mix", 1.0), 0.0, 1.0, 1.0)
    pb0 = clamp_float(payload.get("pitch_bend_start", 0.0), -24.0, 24.0, 0.0)
    pb1 = clamp_float(payload.get("pitch_bend_end", pb0), -24.0, 24.0, pb0)

    lyrics = str(payload.get("lyrics", "")).strip()
    midi_csv = str(payload.get("midi_csv", "")).strip()
    phonemes_score = str(payload.get("phonemes_score", "")).strip()
    lang = resolve_lang(payload.get("lang"))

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

    use_ffi = _is_ffi_synthesis_eligible(
        ffi,
        voc_mode=voc_mode,
        wav_format=wav_fmt_info["wav_format"],
        carrier=carrier_info["carrier"],
        phase_mod_noise=pmn_info["phase_mod_noise"],
        phonemes_score=phonemes_score,
        lang=lang,
        refine_steps=refine_steps,
        refine_sigma=refine_sigma,
        vowel_xy_cli_passed=vowel_xy_info["vowel_xy_cli_passed"],
    )
    if not use_ffi and not models["binary_available"]:
        raise RuntimeError(f"Pure-Rust binary not found at {URSULA_BIN}")

    use_ffi_v2 = bool(use_ffi and ffi.has_synthesize_v2)
    use_ffi_v2_morph = bool(
        use_ffi
        and ffi.has_synthesize_v2_morph
        and (
            vowel_xy_info["vowel_xy"] is not None
            or vowel_xy_end_info["vowel_xy"] is not None
            or abs(pb0) > 1e-6
            or abs(pb1) > 1e-6
        )
    )
    pass_vowel_xy_eff = bool(
        vowel_xy_info["vowel_xy"] is not None
        and (use_ffi_v2_morph or vowel_xy_info["vowel_xy_cli_passed"])
    )
    pass_preset_cli = bool(preset_id and (use_ffi or models["preset_cli_supported"]))
    pass_prompt_cli = bool(prompt_text and (use_ffi or models["prompt_cli_supported"]))
    pass_shell_cli = bool(shell_path is not None and (use_ffi or models["shell_cli_supported"]))
    pass_physics_eff = bool(physics_preset != "neutral" and (use_ffi or pass_physics_cli))
    pass_carrier_eff = bool(
        carrier_info["carrier"] != DEFAULT_CARRIER_MODE
        and (use_ffi_v2 or carrier_info["carrier_cli_passed"])
    )
    pass_pmn_eff = bool(
        pmn_info["phase_mod_noise"]
        and (use_ffi_v2 or pmn_info["phase_mod_noise_cli_passed"])
    )
    extended_slider_flags = build_extended_slider_cli_flags(
        controls, has_shell=(shell_path is not None),
    )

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
    if lang:
        cache_dict["lang"] = lang
    if extended_slider_flags:
        cache_dict["extended_sliders"] = extended_slider_flags
    if pass_preset_cli:
        cache_dict["preset"] = preset_id
    if pass_prompt_cli:
        cache_dict["prompt"] = prompt_text
    if pass_shell_cli and shell_path is not None:
        cache_dict["shell_id"] = shell_id
        cache_dict["shell_mtime"] = shell_path.stat().st_mtime_ns
    if pass_physics_eff:
        cache_dict["physics"] = physics_preset
    if pass_carrier_eff:
        cache_dict["carrier"] = carrier_info["carrier"]
    if pass_pmn_eff:
        cache_dict["phase_mod_noise"] = True
    if pass_vowel_xy_eff and vowel_xy_info["vowel_xy"] is not None:
        cache_dict["vowel_xy"] = vowel_xy_info["vowel_xy"]
    if use_ffi_v2_morph:
        if vowel_xy_end_info["vowel_xy"] is not None:
            cache_dict["vowel_xy_end"] = vowel_xy_end_info["vowel_xy"]
        if abs(vowel_xy_mix - 1.0) > 1e-6:
            cache_dict["vowel_xy_mix"] = round(vowel_xy_mix, 4)
        if abs(pb0) > 1e-6 or abs(pb1) > 1e-6:
            cache_dict["pb"] = [round(pb0, 3), round(pb1, 3)]
    cache_spec = json.dumps(cache_dict, sort_keys=True)
    h = hashlib.sha256(cache_spec.encode("utf-8")).hexdigest()[:16]
    out_wav = RENDERS_DIR / f"sing_{voice['slug']}_{h}.wav"

    engine_tag = f"{active_flow['magic']}+{voc_info['magic']}"
    if out_wav.is_file() and out_wav.stat().st_size > 44 and not nocache:
        wav_meta = inspect_and_gentle_normalize_wav(out_wav)
        cached_quality = _get_cached_quality_summary(out_wav.name)
        if cached_quality is None and ffi.has_verify_pcm_json:
            cached_quality = ffi.verify_wav_file(out_wav)
            _cache_quality_summary(out_wav.name, cached_quality)
        return {
            "ok": True,
            "backend": "disk_cache",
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
            "lang": lang,
            "physics": physics_preset,
            "carrier": carrier_info["carrier"],
            "carrier_cli_passed": pass_carrier_eff,
            "phase_mod_noise": pmn_info["phase_mod_noise"],
            "phase_mod_noise_cli_passed": pass_pmn_eff,
            "vowel_xy": vowel_xy_info["vowel_xy"],
            "vowel_xy_cli_passed": pass_vowel_xy_eff,
            "sliders": controls["sliders"],
            "matched_rules": controls["matched_rules"],
            "preset_cli_passed": pass_preset_cli,
            "prompt_cli_passed": pass_prompt_cli,
            "shell_cli_passed": pass_shell_cli,
            "physics_cli_passed": pass_physics_eff,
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
            "quality": cached_quality,
            "cached": True,
        }

    if use_ffi:
        fb, ft, fc, fch, fai, fbr, ffr, fprompt = _resolve_ffi_slider_args(
            controls, shell_path, preset_id, prompt_text,
        )
        t0 = time.perf_counter()
        if use_ffi_v2:
            ffi_res = ffi.synthesize_pcm_v2(
                flow_path=active_flow["path"],
                vocoder_path=voc_info["path"],
                mode=URSULA_MODE_SING_PHONEMES if phonemes_score else URSULA_MODE_SING_LYRICS,
                singer_id=sid,
                lyrics=None if phonemes_score else lyrics,
                midi_csv=None if phonemes_score else midi_csv,
                phonemes_score=phonemes_score or None,
                lang=lang,
                tempo=tempo,
                breath=fb,
                tension=ft,
                clean_studio=fc,
                chest=fch,
                air=fai,
                brightness=fbr,
                fry=ffr,
                seed=seed,
                double_track=double_track,
                refine_steps=refine_steps,
                phase_mod_noise=pmn_info["phase_mod_noise"],
                carrier_mode=carrier_info["carrier"],
                physics_preset=physics_preset,
                shell_path=str(shell_path) if shell_path is not None else None,
                preset_id=preset_id,
                prompt=fprompt,
                vowel_xy=vowel_xy_info["vowel_xy"] if use_ffi_v2_morph else None,
                vowel_xy_end=vowel_xy_end_info["vowel_xy"] if use_ffi_v2_morph else None,
                vowel_xy_mix=vowel_xy_mix,
                pb0=pb0 if use_ffi_v2_morph else 0.0,
                pb1=pb1 if use_ffi_v2_morph else 0.0,
                gentle_normalize=True,
            )
        else:
            ffi_res = ffi.sing_pcm(
                flow_path=active_flow["path"],
                vocoder_path=voc_info["path"],
                singer_id=sid,
                lyrics=lyrics,
                midi_csv=midi_csv,
                tempo=tempo,
                breath=fb,
                tension=ft,
                clean_studio=fc,
                chest=fch,
                air=fai,
                brightness=fbr,
                fry=ffr,
                seed=seed,
                double_track=double_track,
                refine_steps=refine_steps,
                shell_path=str(shell_path) if shell_path is not None else None,
                preset_id=preset_id,
                prompt=fprompt,
                physics_preset=physics_preset,
                gentle_normalize=True,
            )
        _atomic_write_bytes(out_wav, ffi_res["wav_bytes"])
        _cache_quality_summary(out_wav.name, ffi_res.get("quality"))
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
        dur_s = float(ffi_res["duration_s"])
        rtf = round((elapsed_ms / 1000.0) / max(dur_s, 1e-4), 3)
        prune_renders_dir()
        return {
            "ok": True,
            "backend": "resident_ffi",
            "ffi_abi": "v2_morph" if use_ffi_v2_morph else ("v2" if use_ffi_v2 else "v1"),
            "model_load_ms": ffi_res["model_load_ms"],
            "handle_cache_hit": ffi_res["handle_cache_hit"],
            "audio_url": f"/renders/{out_wav.name}",
            "duration_s": round(dur_s, 3),
            "rtf": round(float(rtf), 3),
            "elapsed_ms": elapsed_ms,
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
            "lang": lang,
            "physics": physics_preset,
            "carrier": carrier_info["carrier"],
            "carrier_cli_passed": pass_carrier_eff,
            "phase_mod_noise": pmn_info["phase_mod_noise"],
            "phase_mod_noise_cli_passed": pass_pmn_eff,
            "vowel_xy": vowel_xy_info["vowel_xy"],
            "vowel_xy_cli_passed": pass_vowel_xy_eff,
            "sliders": controls["sliders"],
            "matched_rules": controls["matched_rules"],
            "preset_cli_passed": pass_preset_cli,
            "prompt_cli_passed": pass_prompt_cli,
            "shell_cli_passed": pass_shell_cli,
            "physics_cli_passed": pass_physics_eff,
            "refine_steps": refine_steps,
            "refine_sigma": round(refine_sigma, 3),
            "wav_format": wav_fmt_info["wav_format"],
            "wav_format_requested": wav_fmt_info["wav_format_requested"],
            "wav_format_fallback": wav_fmt_info["wav_format_fallback"],
            "vocoder": voc_mode,
            "singer": voice["slug"],
            "singer_name": voice["display_name"],
            "singer_id": sid,
            "sample_rate": ffi_res["sample_rate"],
            "channels": ffi_res["channels"],
            "file_bytes": ffi_res["file_bytes"],
            "double_track": double_track,
            "quality": ffi_res.get("quality"),
            "cached": False,
        }

    cmd: List[str] = [str(URSULA_BIN), "sing", active_flow["path"], voc_info["path"], str(sid)]
    if phonemes_score:
        cmd.extend([str(out_wav), "--phonemes-score", phonemes_score])
    else:
        cmd.extend([lyrics, midi_csv, str(out_wav)])
        if lang:
            cmd.extend(["--lang", lang])

    cmd.extend([
        "--tempo", f"{tempo:.2f}",
        "--breath", f"{breath:.3f}",
        "--tension", f"{tension:.3f}",
        "--clean-studio", f"{clean_studio:.3f}",
        "--refine-steps", str(refine_steps),
        "--refine-sigma", f"{refine_sigma:.3f}",
        "--seed", str(seed),
    ])
    append_optional_cli_flags(
        cmd,
        extended_slider_flags=extended_slider_flags,
        wav_fmt_info=wav_fmt_info,
        preset_id=preset_id,
        pass_preset_cli=pass_preset_cli,
        prompt_text=prompt_text,
        pass_prompt_cli=pass_prompt_cli,
        shell_path=shell_path,
        pass_shell_cli=pass_shell_cli,
        physics_info=physics_info,
        carrier_info=carrier_info,
        pmn_info=pmn_info,
        double_track=double_track,
        vowel_xy_info=vowel_xy_info,
    )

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
    cli_quality = ffi.verify_wav_file(out_wav) if ffi.has_verify_pcm_json else None
    _cache_quality_summary(out_wav.name, cli_quality)
    dur_s = parsed.get("duration_s", wav_meta["duration_s"])
    rtf = parsed.get("rtf", round((elapsed_ms / 1000.0) / max(dur_s, 1e-4), 3))

    prune_renders_dir()
    return {
        "ok": True,
        "backend": "cli_subprocess",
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
        "lang": lang,
        "physics": physics_preset,
        "carrier": carrier_info["carrier"],
        "carrier_cli_passed": carrier_info["carrier_cli_passed"],
        "phase_mod_noise": pmn_info["phase_mod_noise"],
        "phase_mod_noise_cli_passed": pmn_info["phase_mod_noise_cli_passed"],
        "vowel_xy": vowel_xy_info["vowel_xy"],
        "vowel_xy_cli_passed": vowel_xy_info["vowel_xy_cli_passed"],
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
        "quality": cli_quality,
        "cached": False,
        "stdout": proc.stdout.strip(),
    }


def run_play_note_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    models = detect_active_models()
    ffi = get_resident_ffi()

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
    carrier_req = payload.get("carrier") if "carrier" in payload else payload.get("carrier_mode")
    carrier_info = resolve_carrier_mode(
        carrier_req,
        cli_supported=models["carrier_cli_supported"],
    )
    pmn_info = resolve_phase_mod_noise(
        payload.get("phase_mod_noise"),
        cli_supported=models["phase_mod_noise_cli_supported"],
    )
    vowel_xy_info = resolve_vowel_xy(
        payload.get("vowel_xy"),
        cli_supported=models["vowel_xy_cli_supported"],
    )
    vowel_xy_end_info = resolve_vowel_xy(
        payload.get("vowel_xy_end"),
        cli_supported=models["vowel_xy_cli_supported"],
    )
    vowel_xy_mix = clamp_float(payload.get("vowel_xy_mix", 1.0), 0.0, 1.0, 1.0)
    pb0 = clamp_float(payload.get("pitch_bend_start", 0.0), -24.0, 24.0, 0.0)
    pb1 = clamp_float(payload.get("pitch_bend_end", pb0), -24.0, 24.0, pb0)

    phoneme_raw = str(payload.get("phoneme", "aa")).strip() or "aa"
    lyric_word = str(payload.get("word", "")).strip()
    mode = str(payload.get("mode", "phoneme")).strip().lower()
    lang = resolve_lang(payload.get("lang"))
    midi = clamp_int(payload.get("midi", voice["default_midi"]), 36, 96, voice["default_midi"])
    duration_s = clamp_float(payload.get("duration_s", 0.75), 0.15, 5.0, 0.75)
    breath = controls["breath"]
    tension = controls["tension"]
    clean_studio = controls["clean_studio"]
    refine_steps = clamp_int(controls["refine_steps"], 0, 16, DEFAULT_REFINE_STEPS)
    refine_sigma = controls["refine_sigma"]
    seed = clamp_int(payload.get("seed", 42), 0, 2**63 - 1, 42)
    double_track = controls["double_track"]
    nocache = bool(payload.get("nocache", False))
    preset_id = controls["preset_id"]
    prompt_text = controls["prompt"]
    shell_resolved = resolve_shell_path(payload.get("shell_id"), must_exist=True)
    shell_id = shell_resolved[0] if shell_resolved is not None else None
    shell_path = shell_resolved[1] if shell_resolved is not None else None

    use_ffi = _is_ffi_synthesis_eligible(
        ffi,
        voc_mode=voc_mode,
        wav_format=wav_fmt_info["wav_format"],
        carrier=carrier_info["carrier"],
        phase_mod_noise=pmn_info["phase_mod_noise"],
        phonemes_score="",
        lang=lang,
        refine_steps=refine_steps,
        refine_sigma=refine_sigma,
        vowel_xy_cli_passed=vowel_xy_info["vowel_xy_cli_passed"],
    )
    if not use_ffi and not models["binary_available"]:
        raise RuntimeError(f"Pure-Rust binary not found at {URSULA_BIN}")

    use_ffi_v2 = bool(use_ffi and ffi.has_synthesize_v2)
    use_ffi_v2_morph = bool(
        use_ffi
        and ffi.has_synthesize_v2_morph
        and (
            vowel_xy_info["vowel_xy"] is not None
            or vowel_xy_end_info["vowel_xy"] is not None
            or abs(pb0) > 1e-6
            or abs(pb1) > 1e-6
        )
    )
    pass_vowel_xy_eff = bool(
        vowel_xy_info["vowel_xy"] is not None
        and (use_ffi_v2_morph or vowel_xy_info["vowel_xy_cli_passed"])
    )
    pass_preset_cli = bool(preset_id and (use_ffi or models["preset_cli_supported"]))
    pass_prompt_cli = bool(prompt_text and (use_ffi or models["prompt_cli_supported"]))
    pass_shell_cli = bool(shell_path is not None and (use_ffi or models["shell_cli_supported"]))
    pass_physics_eff = bool(physics_preset != "neutral" and (use_ffi or pass_physics_cli))
    pass_carrier_eff = bool(
        carrier_info["carrier"] != DEFAULT_CARRIER_MODE
        and (use_ffi_v2 or carrier_info["carrier_cli_passed"])
    )
    pass_pmn_eff = bool(
        pmn_info["phase_mod_noise"]
        and (use_ffi_v2 or pmn_info["phase_mod_noise_cli_passed"])
    )
    extended_slider_flags = build_extended_slider_cli_flags(
        controls, has_shell=(shell_path is not None),
    )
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
    if lang:
        cache_dict["lang"] = lang
    if extended_slider_flags:
        cache_dict["extended_sliders"] = extended_slider_flags
    if pass_preset_cli:
        cache_dict["preset"] = preset_id
    if pass_prompt_cli:
        cache_dict["prompt"] = prompt_text
    if pass_shell_cli and shell_path is not None:
        cache_dict["shell_id"] = shell_id
        cache_dict["shell_mtime"] = shell_path.stat().st_mtime_ns
    if pass_physics_eff:
        cache_dict["physics"] = physics_preset
    if pass_carrier_eff:
        cache_dict["carrier"] = carrier_info["carrier"]
    if pass_pmn_eff:
        cache_dict["phase_mod_noise"] = True
    if pass_vowel_xy_eff and vowel_xy_info["vowel_xy"] is not None:
        cache_dict["vowel_xy"] = vowel_xy_info["vowel_xy"]
    if use_ffi_v2_morph:
        if vowel_xy_end_info["vowel_xy"] is not None:
            cache_dict["vowel_xy_end"] = vowel_xy_end_info["vowel_xy"]
        if abs(vowel_xy_mix - 1.0) > 1e-6:
            cache_dict["vowel_xy_mix"] = round(vowel_xy_mix, 4)
        if abs(pb0) > 1e-6 or abs(pb1) > 1e-6:
            cache_dict["pb"] = [round(pb0, 3), round(pb1, 3)]
    cache_spec = json.dumps(cache_dict, sort_keys=True)
    h = hashlib.sha256(cache_spec.encode("utf-8")).hexdigest()[:16]
    out_wav = RENDERS_DIR / f"note_{voice['slug']}_m{midi}_{h}.wav"

    engine_tag = f"{active_flow['magic']}+{voc_info['magic']}"
    if out_wav.is_file() and out_wav.stat().st_size > 44 and not nocache:
        wav_meta = inspect_and_gentle_normalize_wav(out_wav)
        cached_quality = _get_cached_quality_summary(out_wav.name)
        if cached_quality is None and ffi.has_verify_pcm_json:
            cached_quality = ffi.verify_wav_file(out_wav)
            _cache_quality_summary(out_wav.name, cached_quality)
        return {
            "ok": True,
            "backend": "disk_cache",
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
            "lang": lang,
            "physics": physics_preset,
            "carrier": carrier_info["carrier"],
            "carrier_cli_passed": pass_carrier_eff,
            "phase_mod_noise": pmn_info["phase_mod_noise"],
            "phase_mod_noise_cli_passed": pass_pmn_eff,
            "vowel_xy": vowel_xy_info["vowel_xy"],
            "vowel_xy_cli_passed": pass_vowel_xy_eff,
            "sliders": controls["sliders"],
            "matched_rules": controls["matched_rules"],
            "preset_cli_passed": pass_preset_cli,
            "prompt_cli_passed": pass_prompt_cli,
            "shell_cli_passed": pass_shell_cli,
            "physics_cli_passed": pass_physics_eff,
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
            "quality": cached_quality,
            "cached": True,
        }

    if use_ffi:
        fb, ft, fc, fch, fai, fbr, ffr, fprompt = _resolve_ffi_slider_args(
            controls, shell_path, preset_id, prompt_text,
        )
        t0 = time.perf_counter()
        if use_ffi_v2:
            if use_lyric_sing:
                tempo_bpm = clamp_float(60.0 / max(duration_s, 0.25), 55.0, 210.0, 105.0)
                ffi_res = ffi.synthesize_pcm_v2(
                    flow_path=active_flow["path"],
                    vocoder_path=voc_info["path"],
                    mode=URSULA_MODE_SING_LYRICS,
                    singer_id=sid,
                    lyrics=lyric_word,
                    midi_csv=str(midi),
                    lang=lang,
                    tempo=tempo_bpm,
                    breath=fb,
                    tension=ft,
                    clean_studio=fc,
                    chest=fch,
                    air=fai,
                    brightness=fbr,
                    fry=ffr,
                    seed=seed,
                    double_track=double_track,
                    refine_steps=refine_steps,
                    phase_mod_noise=pmn_info["phase_mod_noise"],
                    carrier_mode=carrier_info["carrier"],
                    physics_preset=physics_preset,
                    shell_path=str(shell_path) if shell_path is not None else None,
                    preset_id=preset_id,
                    prompt=fprompt,
                    vowel_xy=vowel_xy_info["vowel_xy"] if use_ffi_v2_morph else None,
                    vowel_xy_end=vowel_xy_end_info["vowel_xy"] if use_ffi_v2_morph else None,
                    vowel_xy_mix=vowel_xy_mix,
                    pb0=pb0 if use_ffi_v2_morph else 0.0,
                    pb1=pb1 if use_ffi_v2_morph else 0.0,
                    gentle_normalize=True,
                )
            else:
                ffi_res = ffi.synthesize_pcm_v2(
                    flow_path=active_flow["path"],
                    vocoder_path=voc_info["path"],
                    mode=URSULA_MODE_PLAY_NOTE,
                    singer_id=sid,
                    vowel=resolved_ph,
                    lang=lang,
                    midi_note=float(midi),
                    dur_sec=float(duration_s),
                    breath=fb,
                    tension=ft,
                    clean_studio=fc,
                    chest=fch,
                    air=fai,
                    brightness=fbr,
                    fry=ffr,
                    seed=seed,
                    double_track=double_track,
                    refine_steps=refine_steps,
                    phase_mod_noise=pmn_info["phase_mod_noise"],
                    carrier_mode=carrier_info["carrier"],
                    physics_preset=physics_preset,
                    shell_path=str(shell_path) if shell_path is not None else None,
                    preset_id=preset_id,
                    prompt=fprompt,
                    vowel_xy=vowel_xy_info["vowel_xy"] if use_ffi_v2_morph else None,
                    vowel_xy_end=vowel_xy_end_info["vowel_xy"] if use_ffi_v2_morph else None,
                    vowel_xy_mix=vowel_xy_mix,
                    pb0=pb0 if use_ffi_v2_morph else 0.0,
                    pb1=pb1 if use_ffi_v2_morph else 0.0,
                    gentle_normalize=True,
                )
        elif use_lyric_sing:
            tempo_bpm = clamp_float(60.0 / max(duration_s, 0.25), 55.0, 210.0, 105.0)
            ffi_res = ffi.sing_pcm(
                flow_path=active_flow["path"],
                vocoder_path=voc_info["path"],
                singer_id=sid,
                lyrics=lyric_word,
                midi_csv=str(midi),
                tempo=tempo_bpm,
                breath=fb,
                tension=ft,
                clean_studio=fc,
                chest=fch,
                air=fai,
                brightness=fbr,
                fry=ffr,
                seed=seed,
                double_track=double_track,
                refine_steps=refine_steps,
                shell_path=str(shell_path) if shell_path is not None else None,
                preset_id=preset_id,
                prompt=fprompt,
                physics_preset=physics_preset,
                gentle_normalize=True,
            )
        else:
            ffi_res = ffi.play_note_pcm(
                flow_path=active_flow["path"],
                vocoder_path=voc_info["path"],
                singer_id=sid,
                vowel_ph=resolved_ph,
                midi=float(midi),
                dur_s=float(duration_s),
                breath=fb,
                tension=ft,
                clean_studio=fc,
                chest=fch,
                air=fai,
                brightness=fbr,
                fry=ffr,
                seed=seed,
                double_track=double_track,
                refine_steps=refine_steps,
                shell_path=str(shell_path) if shell_path is not None else None,
                preset_id=preset_id,
                prompt=fprompt,
                physics_preset=physics_preset,
                gentle_normalize=True,
            )
        _atomic_write_bytes(out_wav, ffi_res["wav_bytes"])
        _cache_quality_summary(out_wav.name, ffi_res.get("quality"))
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
        dur_s = float(ffi_res["duration_s"])
        rtf = round((elapsed_ms / 1000.0) / max(dur_s, 1e-4), 3)
        prune_renders_dir()
        return {
            "ok": True,
            "backend": "resident_ffi",
            "ffi_abi": "v2_morph" if use_ffi_v2_morph else ("v2" if use_ffi_v2 else "v1"),
            "model_load_ms": ffi_res["model_load_ms"],
            "handle_cache_hit": ffi_res["handle_cache_hit"],
            "audio_url": f"/renders/{out_wav.name}",
            "duration_s": round(dur_s, 3),
            "rtf": round(float(rtf), 3),
            "elapsed_ms": elapsed_ms,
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
            "lang": lang,
            "physics": physics_preset,
            "carrier": carrier_info["carrier"],
            "carrier_cli_passed": pass_carrier_eff,
            "phase_mod_noise": pmn_info["phase_mod_noise"],
            "phase_mod_noise_cli_passed": pass_pmn_eff,
            "vowel_xy": vowel_xy_info["vowel_xy"],
            "vowel_xy_cli_passed": pass_vowel_xy_eff,
            "sliders": controls["sliders"],
            "matched_rules": controls["matched_rules"],
            "preset_cli_passed": pass_preset_cli,
            "prompt_cli_passed": pass_prompt_cli,
            "shell_cli_passed": pass_shell_cli,
            "physics_cli_passed": pass_physics_eff,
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
            "sample_rate": ffi_res["sample_rate"],
            "channels": ffi_res["channels"],
            "file_bytes": ffi_res["file_bytes"],
            "double_track": double_track,
            "quality": ffi_res.get("quality"),
            "cached": False,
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
        if lang:
            cmd.extend(["--lang", lang])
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
    append_optional_cli_flags(
        cmd,
        extended_slider_flags=extended_slider_flags,
        wav_fmt_info=wav_fmt_info,
        preset_id=preset_id,
        pass_preset_cli=pass_preset_cli,
        prompt_text=prompt_text,
        pass_prompt_cli=pass_prompt_cli,
        shell_path=shell_path,
        pass_shell_cli=pass_shell_cli,
        physics_info=physics_info,
        carrier_info=carrier_info,
        pmn_info=pmn_info,
        double_track=double_track,
        vowel_xy_info=vowel_xy_info,
    )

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
    cli_quality = ffi.verify_wav_file(out_wav) if ffi.has_verify_pcm_json else None
    _cache_quality_summary(out_wav.name, cli_quality)
    dur_s = parsed.get("duration_s", wav_meta["duration_s"])
    rtf = parsed.get("rtf", round((elapsed_ms / 1000.0) / max(dur_s, 1e-4), 3))

    prune_renders_dir()
    return {
        "ok": True,
        "backend": "cli_subprocess",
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
        "lang": lang,
        "physics": physics_preset,
        "carrier": carrier_info["carrier"],
        "carrier_cli_passed": carrier_info["carrier_cli_passed"],
        "phase_mod_noise": pmn_info["phase_mod_noise"],
        "phase_mod_noise_cli_passed": pmn_info["phase_mod_noise_cli_passed"],
        "vowel_xy": vowel_xy_info["vowel_xy"],
        "vowel_xy_cli_passed": vowel_xy_info["vowel_xy_cli_passed"],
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
        "quality": cli_quality,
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
            "carrier_cli_supported": models["carrier_cli_supported"],
            "phase_mod_noise_cli_supported": models["phase_mod_noise_cli_supported"],
            "vowel_xy_cli_supported": models["vowel_xy_cli_supported"],
            "default_physics_preset": DEFAULT_PHYSICS_PRESET,
            "physics_presets": list(PHYSICS_PRESETS),
            "default_carrier": DEFAULT_CARRIER_MODE,
            "allowed_carriers": list(ALLOWED_CARRIER_MODES),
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
        allowed_origin = validate_cors_origin(self.headers.get("Origin"))
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if allowed_origin is not None:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Vary", "Origin")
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
        origin = self.headers.get("Origin")
        allowed_origin = validate_cors_origin(origin)
        if origin is not None and allowed_origin is None:
            self._send_json(
                {"ok": False, "error": f"CORS origin '{origin}' is not allowed."},
                status=403,
            )
            return
        self.send_response(204)
        if allowed_origin is not None:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Vary", "Origin")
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
                    "default_carrier": DEFAULT_CARRIER_MODE,
                    "allowed_carriers": list(ALLOWED_CARRIER_MODES),
                    "wav_format_cli_supported": models["wav_format_cli_supported"],
                    "preset_cli_supported": models["preset_cli_supported"],
                    "prompt_cli_supported": models["prompt_cli_supported"],
                    "shell_cli_supported": models["shell_cli_supported"],
                    "physics_cli_supported": models["physics_cli_supported"],
                    "carrier_cli_supported": models["carrier_cli_supported"],
                    "phase_mod_noise_cli_supported": models["phase_mod_noise_cli_supported"],
                    "vowel_xy_cli_supported": models["vowel_xy_cli_supported"],
                    "vocoders": models["vocoders"],
                    "binary_available": models["binary_available"],
                    "ffi_available": models["ffi_available"],
                    "ffi_v2_available": models["ffi_v2_available"],
                    "ffi_v2_morph_available": models["ffi_v2_morph_available"],
                    "ffi_pcm_to_wav16_available": models["ffi_pcm_to_wav16_available"],
                    "ffi_svc_pcm_available": models["ffi_svc_pcm_available"],
                    "ffi_verify_available": models["ffi_verify_available"],
                    "ffi_version": models["ffi_version"],
                    "ffi_cached_handles": models["ffi_cached_handles"],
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
        origin = self.headers.get("Origin")
        if not is_post_origin_allowed(origin):
            self._send_json(
                {"ok": False, "error": f"Cross-origin POST rejected for Origin '{origin}'."},
                status=403,
            )
            return

        parsed = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(parsed.path)

        try:
            clen = int(self.headers.get("Content-Length", "0"))
            max_body = 24_000_000 if path in ("/api/clone-shell", "/api/svc") else 2_000_000
            if clen > max_body:
                self._send_json({"ok": False, "error": "Payload too large"}, status=413)
                return
            raw_body = self.rfile.read(clen) if clen > 0 else b"{}"

            if path == "/api/svc":
                ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                is_raw_wav = (
                    ctype.startswith("audio/")
                    or ctype == "application/octet-stream"
                    or (len(raw_body) >= 4 and raw_body[:4] == b"RIFF")
                )
                if is_raw_wav:
                    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)

                    def _q(name: str) -> Optional[str]:
                        vals = qs.get(name)
                        return vals[0] if vals else None

                    svc_payload: Dict[str, Any] = {}
                    for k in ("pitch_shift_st", "formant_shift_st", "carrier", "carrier_mode", "physics", "shell", "shell_id", "prompt", "seed", "vocoder", "wav_format"):
                        v = _q(k)
                        if v is not None:
                            svc_payload[k] = v
                    pmn_q = _q("phase_mod_noise")
                    if pmn_q is not None:
                        pmn_l = pmn_q.strip().lower()
                        if pmn_l in ("1", "true", "yes", "on"):
                            svc_payload["phase_mod_noise"] = True
                        elif pmn_l in ("0", "false", "no", "off"):
                            svc_payload["phase_mod_noise"] = False
                        else:
                            raise ValueError("Invalid phase_mod_noise query param: expected true or false.")
                    nc_q = _q("nocache")
                    if nc_q is not None and nc_q.strip().lower() in ("1", "true", "yes"):
                        svc_payload["nocache"] = True
                    res = run_svc_request(svc_payload, raw_wav_bytes=raw_body)
                else:
                    payload = json.loads(raw_body.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("Request body must be a JSON object.")
                    res = run_svc_request(payload)
                self._send_json(res, status=200)
                return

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

    # 6. Verify VOXVOC02-OMNI-SUPER-v2 / VOXVOC01 / VOXNSF01 vocoder routing & fallback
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

    # 8. Verify 4 extended sliders (--chest, --air, --brightness, --fry) forwarding & clamping
    ctrl_ext = resolve_synthesis_controls(
        {"chest": 0.42, "air": 0.75, "brightness": -0.35, "fry": 0.20},
        default_breath=0.20,
    )
    ext_flags = build_extended_slider_cli_flags(ctrl_ext, has_shell=False)
    assert ext_flags == [
        "--chest", "0.420",
        "--air", "0.750",
        "--brightness", "-0.350",
        "--fry", "0.200",
    ], ext_flags
    # Verify chest_weight alias and clamping bounds
    ctrl_ext_alias = resolve_synthesis_controls(
        {"chest_weight": -2.5, "air": 1.8, "brightness": 3.0, "fry": -0.5},
        default_breath=0.18,
    )
    ext_flags_alias = build_extended_slider_cli_flags(ctrl_ext_alias, has_shell=False)
    assert ext_flags_alias == [
        "--chest", "-1.000",
        "--air", "1.000",
        "--brightness", "1.000",
        "--fry", "0.000",
    ], ext_flags_alias
    # Verify append_optional_cli_flags emits all 4 sliders + carrier + phase_mod_noise on both sing & play-note paths
    sing_cmd: List[str] = ["ursula", "sing"]
    append_optional_cli_flags(
        sing_cmd,
        extended_slider_flags=ext_flags,
        wav_fmt_info=resolve_wav_format("pcm16", cli_supported=True),
        preset_id=None,
        pass_preset_cli=False,
        prompt_text=None,
        pass_prompt_cli=False,
        shell_path=None,
        pass_shell_cli=False,
        physics_info=resolve_physics_preset("vocal_silk", cli_supported=True),
        carrier_info=resolve_carrier_mode("bowed", cli_supported=True),
        pmn_info=resolve_phase_mod_noise(True, cli_supported=True),
        double_track=False,
    )
    for expected_flag in ("--chest", "--air", "--brightness", "--fry", "--carrier", "bowed", "--phase-mod-noise"):
        assert expected_flag in sing_cmd, (expected_flag, sing_cmd)
    # Plain shell render without explicit extended overrides must NOT clobber shell sliders
    ctrl_shell_only = resolve_synthesis_controls({"singer": 0}, default_breath=0.20)
    assert build_extended_slider_cli_flags(ctrl_shell_only, has_shell=True) == []

    # 9. Verify carrier & phase_mod_noise allowlists + --help capability gating
    assert ALLOWED_CARRIER_MODES == ("default", "flat", "lf", "brass", "bowed", "reed"), ALLOWED_CARRIER_MODES
    assert resolve_carrier_mode(None, cli_supported=True) == {
        "carrier": "default", "cli_flag": None, "carrier_cli_passed": False,
    }
    for cm in ALLOWED_CARRIER_MODES:
        c_on = resolve_carrier_mode(cm, cli_supported=True)
        assert c_on["carrier"] == cm
        if cm == "default":
            assert c_on["cli_flag"] is None and c_on["carrier_cli_passed"] is False
        else:
            assert c_on["cli_flag"] == ["--carrier", cm] and c_on["carrier_cli_passed"] is True
        c_off = resolve_carrier_mode(cm, cli_supported=False)
        assert c_off["carrier"] == cm and c_off["cli_flag"] is None and c_off["carrier_cli_passed"] is False
    for bad_cm in ("sine", "piano", "../lf", "brass\x00", True, 42, ["lf"]):
        _expect_error(ValueError, lambda b=bad_cm: resolve_carrier_mode(b, cli_supported=True), f"bad carrier={bad_cm!r}")
    assert resolve_phase_mod_noise(None, cli_supported=True) == {
        "phase_mod_noise": False, "cli_flag": None, "phase_mod_noise_cli_passed": False,
    }
    assert resolve_phase_mod_noise(True, cli_supported=True) == {
        "phase_mod_noise": True, "cli_flag": ["--phase-mod-noise"], "phase_mod_noise_cli_passed": True,
    }
    assert resolve_phase_mod_noise(True, cli_supported=False) == {
        "phase_mod_noise": True, "cli_flag": None, "phase_mod_noise_cli_passed": False,
    }
    for bad_pmn in ("true", 1, ["yes"], {}):
        _expect_error(ValueError, lambda b=bad_pmn: resolve_phase_mod_noise(b, cli_supported=True), f"bad pmn={bad_pmn!r}")

    # 9b. Verify continuous vowel_xy validation, clamping, CLI flag gating, and FFI routing gate
    assert resolve_vowel_xy(None, cli_supported=True) == {
        "vowel_xy": None, "cli_flag": None, "vowel_xy_cli_passed": False,
    }
    vxy_on = resolve_vowel_xy([0.42, 0.78], cli_supported=True)
    assert vxy_on == {
        "vowel_xy": [0.42, 0.78],
        "cli_flag": ["--vowel-xy", "0.4200,0.7800"],
        "vowel_xy_cli_passed": True,
    }, vxy_on
    vxy_off = resolve_vowel_xy([0.42, 0.78], cli_supported=False)
    assert vxy_off == {
        "vowel_xy": [0.42, 0.78],
        "cli_flag": None,
        "vowel_xy_cli_passed": False,
    }, vxy_off
    vxy_clamp = resolve_vowel_xy([-0.25, 1.75], cli_supported=True)
    assert vxy_clamp["vowel_xy"] == [0.0, 1.0] and vxy_clamp["cli_flag"] == ["--vowel-xy", "0.0000,1.0000"], vxy_clamp
    for bad_vxy in ("0.5,0.5", [0.5], [0.1, 0.2, 0.3], [True, 0.5], [0.5, float("nan")], [float("inf"), 0.0], {"x": 0.5}):
        _expect_error(ValueError, lambda b=bad_vxy: resolve_vowel_xy(b, cli_supported=True), f"bad vowel_xy={bad_vxy!r}")
    vxy_cmd: List[str] = ["ursula", "play-note"]
    append_optional_cli_flags(
        vxy_cmd,
        extended_slider_flags=[],
        wav_fmt_info=resolve_wav_format("pcm16", cli_supported=False),
        preset_id=None,
        pass_preset_cli=False,
        prompt_text=None,
        pass_prompt_cli=False,
        shell_path=None,
        pass_shell_cli=False,
        physics_info=resolve_physics_preset("neutral", cli_supported=False),
        carrier_info=resolve_carrier_mode("default", cli_supported=False),
        pmn_info=resolve_phase_mod_noise(False, cli_supported=False),
        double_track=False,
        vowel_xy_info=vxy_on,
    )
    assert "--vowel-xy" in vxy_cmd and "0.4200,0.7800" in vxy_cmd, vxy_cmd

    # 10. Verify strict local-origin CORS allowlist & cross-origin POST rejection
    for good_origin in (
        "http://127.0.0.1:8787",
        "http://localhost:8787",
        "http://[::1]:8787",
        "http://127.0.0.1",
        "https://localhost:8443",
    ):
        assert validate_cors_origin(good_origin) == good_origin, good_origin
        assert is_post_origin_allowed(good_origin) is True, good_origin
    assert is_post_origin_allowed(None) is True  # CLI / same-host requests without Origin header
    for evil_origin in (
        "https://evil.example",
        "http://evil.example:8787",
        "http://127.0.0.1.evil.example",
        "http://localhost.evil.example",
        "http://127.0.0.1:8787/path",
        "http://user@127.0.0.1:8787",
        "null",
        "file://",
        "*",
        "http://127.0.0.1:8787\r\nX-Injected: 1",
    ):
        assert validate_cors_origin(evil_origin) is None, evil_origin
        assert is_post_origin_allowed(evil_origin) is False, evil_origin

    # 11. Verify ResidentUrsulaFFI v2 (160-byte UrsulaSynthOptions, dylib load, verify_pcm_json, live cold+warm 0 ms reload, cleanup)
    assert ctypes.sizeof(UrsulaSynthOptions) == 160, (
        f"Expected sizeof(UrsulaSynthOptions) == 160, got {ctypes.sizeof(UrsulaSynthOptions)}"
    )
    assert resolve_lang(None) is None and resolve_lang("auto") is None
    assert resolve_lang("sv") == "sv" and resolve_lang("JA") == "ja" and resolve_lang("en") == "en"
    _expect_error(ValueError, lambda: resolve_lang("klingon"), "bad lang")

    missing_ffi = ResidentUrsulaFFI(dylib_path=Path("/nonexistent/libursula_engine.dylib"))
    assert missing_ffi.available is False and missing_ffi.version is None
    assert missing_ffi.has_synthesize_v2 is False and missing_ffi.has_verify_pcm_json is False
    assert missing_ffi.cached_handle_count() == 0

    # Verify pcm_buffer_to_wav_bytes exact 44-byte RIFF/WAVE PCM16 header + NaN/Inf/empty safety
    empty_wav = pcm_buffer_to_wav_bytes(None, 0, 48000, 1)
    assert len(empty_wav) == 44 and empty_wav[:4] == b"RIFF" and empty_wav[8:12] == b"WAVE"
    sample_arr = (ctypes.c_float * 4)(0.0, 0.5, -1.5, float("nan"))
    sample_wav = pcm_buffer_to_wav_bytes(sample_arr, 4, 48000, 1)
    assert len(sample_wav) == 44 + 8 and sample_wav[:4] == b"RIFF" and sample_wav[8:12] == b"WAVE"
    pcm_vals = struct.unpack("<4h", sample_wav[44:])
    assert pcm_vals[0] == 0 and abs(pcm_vals[1] - 16384) <= 1 and pcm_vals[2] == -32767 and pcm_vals[3] == 0, pcm_vals

    ffi_test = ResidentUrsulaFFI(max_handles=3)
    assert ffi_test.available is True, f"Expected libursula_engine.dylib at {ffi_test.dylib_path}"
    assert ffi_test.version == "0.2.0", f"Expected ursula_version == '0.2.0', got {ffi_test.version!r}"
    assert ffi_test.has_synthesize_v2 is True, "Expected ursula_engine_synthesize_pcm_v2 in libursula_engine.dylib"
    assert ffi_test.has_verify_pcm_json is True, "Expected ursula_verify_pcm_json in libursula_engine.dylib"

    # Verify prompt_to_sliders via resident FFI is authoritative, deterministic, and clamped
    fp1 = ffi_test.prompt_to_sliders_json("warmer smoky breathy")
    fp2 = ffi_test.prompt_to_sliders_json("warmer smoky breathy")
    assert fp1 == fp2 and fp1.get("ok") is True, fp1
    assert compile_prompt_to_sliders("warmer smoky breathy")["backend"] == "resident_ffi"
    for sname, spec in registry.items():
        if "enum" in spec:
            assert fp1["sliders"][sname] in spec["enum"]
        else:
            assert spec["min"] <= fp1["sliders"][sname] <= spec["max"], (sname, fp1["sliders"][sname])

    # Verify live cold + warm synthesize_pcm_v2 (carrier="brass", phase_mod_noise=True, physics="operatic_ring")
    active_models = detect_active_models()
    test_flow_path = active_models["active_flow"]["path"]
    test_voc_path = active_models["vocoders"]["studio_48k"]["path"]
    t_cold0 = time.perf_counter()
    cold_res = ffi_test.synthesize_pcm_v2(
        flow_path=test_flow_path,
        vocoder_path=test_voc_path,
        mode=URSULA_MODE_PLAY_NOTE,
        singer_id=0,
        vowel="aa",
        midi_note=64.0,
        dur_sec=0.35,
        breath=0.18,
        tension=0.0,
        clean_studio=1.0,
        chest=0.0,
        air=0.25,
        brightness=0.0,
        fry=0.0,
        seed=42,
        double_track=False,
        refine_steps=0,
        phase_mod_noise=True,
        carrier_mode="brass",
        physics_preset="operatic_ring",
    )
    cold_total_ms = (time.perf_counter() - t_cold0) * 1000.0
    assert cold_res["handle_cache_hit"] is False and cold_res["model_load_ms"] > 0.0, cold_res
    assert ffi_test.cached_handle_count() == 1
    cold_wav = cold_res["wav_bytes"]
    assert len(cold_wav) > 44 and cold_wav[:4] == b"RIFF" and cold_wav[8:12] == b"WAVE"
    assert struct.unpack_from("<HHIIHH", cold_wav, 20) == (1, 1, 48000, 96000, 2, 16)

    t_warm0 = time.perf_counter()
    warm_res = ffi_test.synthesize_pcm_v2(
        flow_path=test_flow_path,
        vocoder_path=test_voc_path,
        mode=URSULA_MODE_PLAY_NOTE,
        singer_id=0,
        vowel="aa",
        midi_note=64.0,
        dur_sec=0.35,
        breath=0.18,
        tension=0.0,
        clean_studio=1.0,
        chest=0.0,
        air=0.25,
        brightness=0.0,
        fry=0.0,
        seed=43,
        double_track=False,
        refine_steps=0,
        phase_mod_noise=True,
        carrier_mode="brass",
        physics_preset="operatic_ring",
    )
    warm_total_ms = (time.perf_counter() - t_warm0) * 1000.0
    assert warm_res["handle_cache_hit"] is True and warm_res["model_load_ms"] == 0.0, warm_res
    assert ffi_test.cached_handle_count() == 1
    warm_wav = warm_res["wav_bytes"]
    assert len(warm_wav) > 44 and warm_wav[:4] == b"RIFF" and warm_wav[8:12] == b"WAVE"
    assert struct.unpack_from("<HHIIHH", warm_wav, 20) == (1, 1, 48000, 96000, 2, 16)

    # Verify live ECHOGRAM quality telemetry attached directly from in-RAM verify_pcm_json
    allowed_echo_statuses = {"CLEAN", "VACUUM_VOID", "WHITE_HISS_OVERSHOOT", "UNVOICED"}
    q_warm = warm_res.get("quality")
    assert isinstance(q_warm, dict), f"Missing quality dict from synthesize_pcm_v2: {warm_res}"
    assert q_warm["echogram_status"] in allowed_echo_statuses, q_warm
    assert math.isfinite(q_warm["echogram_void_score"]) and math.isfinite(q_warm["peak_dbfs"]), q_warm
    assert math.isfinite(q_warm["rms_dbfs"]) and math.isfinite(q_warm["median_f0_hz"]), q_warm

    # Direct live ursula_verify_pcm_json check on synthesized PCM samples
    pcm_s16 = array.array("h")
    pcm_s16.frombytes(warm_wav[44:])
    if sys.byteorder == "big":
        pcm_s16.byteswap()
    verify_arr = (ctypes.c_float * len(pcm_s16))(*(s / 32768.0 for s in pcm_s16))
    ver_live = ffi_test.verify_pcm_json(verify_arr, len(pcm_s16), 48000, 1)
    assert ver_live.get("ok") is True, ver_live
    assert ver_live.get("echogram_status") in allowed_echo_statuses, ver_live
    assert math.isfinite(float(ver_live["echogram_void_score"])), ver_live
    assert math.isfinite(float(ver_live["peak_dbfs"])), ver_live

    # Verify clean handle destruction on close() (idempotent)
    ffi_test.close()
    assert ffi_test.cached_handle_count() == 0
    ffi_test.close()

    # Verify FFI v2 eligibility routing gate (ALL pcm16 non-retro modes route through resident_ffi v2;
    # CLI fallback ONLY for retro / pcm24 / f32)
    live_ffi = get_resident_ffi()
    assert _is_ffi_synthesis_eligible(
        live_ffi, voc_mode="studio_v2", wav_format="pcm16", carrier="default",
        phase_mod_noise=False, phonemes_score="", lang=None, refine_steps=0, refine_sigma=0.08,
    ) is True
    assert _is_ffi_synthesis_eligible(
        live_ffi, voc_mode="studio_v2", wav_format="pcm16", carrier="brass",
        phase_mod_noise=True, phonemes_score="aa 64 0.4", lang="sv", refine_steps=0, refine_sigma=0.08,
    ) is True
    assert _is_ffi_synthesis_eligible(
        live_ffi, voc_mode="studio_v2", wav_format="pcm16", carrier="bowed",
        phase_mod_noise=False, phonemes_score="", lang=None, refine_steps=0, refine_sigma=0.08,
    ) is True
    assert _is_ffi_synthesis_eligible(
        live_ffi, voc_mode="studio_v2", wav_format="pcm24", carrier="default",
        phase_mod_noise=False, phonemes_score="", lang=None, refine_steps=0, refine_sigma=0.08,
    ) is False
    assert _is_ffi_synthesis_eligible(
        live_ffi, voc_mode="studio_v2", wav_format="f32", carrier="default",
        phase_mod_noise=False, phonemes_score="", lang=None, refine_steps=0, refine_sigma=0.08,
    ) is False
    assert _is_ffi_synthesis_eligible(
        live_ffi, voc_mode="retro", wav_format="pcm16", carrier="default",
        phase_mod_noise=False, phonemes_score="", lang=None, refine_steps=0, refine_sigma=0.08,
    ) is False
    assert _is_ffi_synthesis_eligible(
        live_ffi, voc_mode="studio_v2", wav_format="pcm16", carrier="default",
        phase_mod_noise=False, phonemes_score="", lang=None, refine_steps=0, refine_sigma=0.08,
        vowel_xy_cli_passed=True,
    ) is live_ffi.has_synthesize_v2_morph
    assert _is_ffi_synthesis_eligible(
        live_ffi, voc_mode="studio_v2", wav_format="pcm16", carrier="default",
        phase_mod_noise=False, phonemes_score="", lang=None, refine_steps=0, refine_sigma=0.08,
        vowel_xy_cli_passed=False,
    ) is True

    # 12. Blocker #1 hard regression assertions: default /api/sing and /api/play-note (without vowel_xy)
    # MUST execute via resident_ffi with 0.0 ms warm model_load_ms (never kicked to CLI subprocess!).
    sing_cold = run_sing_request({
        "singer": 0,
        "lyrics": "show me the sea",
        "midi_csv": "64,67,69,67",
        "tempo": 116,
        "seed": 42,
        "nocache": True,
    })
    assert sing_cold["ok"] is True and sing_cold["backend"] == "resident_ffi", sing_cold
    assert sing_cold["vowel_xy"] is None and sing_cold["vowel_xy_cli_passed"] is False, sing_cold
    assert isinstance(sing_cold.get("quality"), dict), sing_cold

    sing_warm = run_sing_request({
        "singer": 0,
        "lyrics": "show me the sea",
        "midi_csv": "64,67,69,67",
        "tempo": 116,
        "seed": 43,
        "nocache": True,
    })
    assert sing_warm["ok"] is True and sing_warm["backend"] == "resident_ffi", sing_warm
    assert sing_warm["model_load_ms"] == 0.0 and sing_warm["handle_cache_hit"] is True, sing_warm
    assert sing_warm["vowel_xy"] is None and sing_warm["vowel_xy_cli_passed"] is False, sing_warm

    note_warm = run_play_note_request({
        "singer": 0,
        "mode": "phoneme",
        "phoneme": "aa",
        "midi": 64,
        "duration_s": 0.35,
        "seed": 44,
        "nocache": True,
    })
    assert note_warm["ok"] is True and note_warm["backend"] == "resident_ffi", note_warm
    assert note_warm["model_load_ms"] == 0.0 and note_warm["handle_cache_hit"] is True, note_warm
    assert note_warm["vowel_xy"] is None and note_warm["vowel_xy_cli_passed"] is False, note_warm

    # If Stage-8 ursula_engine_synthesize_pcm_v2_morph is present, verify vowel_xy ALSO stays resident_ffi @ 0.0 ms!
    if live_ffi.has_synthesize_v2_morph:
        note_morph = run_play_note_request({
            "singer": 0,
            "mode": "phoneme",
            "phoneme": "aa",
            "midi": 64,
            "duration_s": 0.35,
            "vowel_xy": [0.75, 0.25],
            "seed": 45,
            "nocache": True,
        })
        assert note_morph["ok"] is True and note_morph["backend"] == "resident_ffi", note_morph
        assert note_morph["ffi_abi"] == "v2_morph" and note_morph["model_load_ms"] == 0.0, note_morph

    # 13. Verify _decode_wav_bytes_to_mono_f32 (PCM16 + f32) & POST /api/svc (base64 + raw WAV + guards)
    dec_mono, dec_sr = _decode_wav_bytes_to_mono_f32(warm_wav)
    assert dec_sr == 48000 and len(dec_mono) > 1000, (dec_sr, len(dec_mono))
    f32_data = struct.pack("<4f", 0.0, 0.5, -0.5, 0.25)
    f32_fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 2, 48000, 48000 * 8, 8, 32)
    f32_wav = struct.pack("<4sI4s", b"RIFF", 4 + len(f32_fmt) + 8 + len(f32_data), b"WAVE") + f32_fmt + struct.pack("<4sI", b"data", len(f32_data)) + f32_data
    dec_f32, dec_f32_sr = _decode_wav_bytes_to_mono_f32(f32_wav)
    assert dec_f32_sr == 48000 and len(dec_f32) == 2 and abs(dec_f32[0] - 0.25) < 1e-5, (dec_f32_sr, list(dec_f32))

    _expect_error(ValueError, lambda: run_svc_request({}), "svc missing input")
    _expect_error(ValueError, lambda: run_svc_request({"wav_base64": "not-base64!!!"}), "svc bad base64")
    _expect_error(ValueError, lambda: run_svc_request({}, raw_wav_bytes=b"NOT_A_WAV" * 10), "svc non-wav")
    _expect_error(ValueError, lambda: run_svc_request({"vocoder": "retro"}, raw_wav_bytes=warm_wav), "svc retro rejected")
    _expect_error(ValueError, lambda: run_svc_request({"shell": "../etc/passwd"}, raw_wav_bytes=warm_wav), "svc bad shell")

    svc_raw_res = run_svc_request(
        {"pitch_shift_st": 2.0, "formant_shift_st": 0.5, "carrier": "default", "seed": 42, "nocache": True},
        raw_wav_bytes=warm_wav,
    )
    assert svc_raw_res["ok"] is True and svc_raw_res["backend"] in ("resident_ffi", "cli_subprocess"), svc_raw_res
    assert svc_raw_res["audio_url"].startswith("/renders/svc_") and svc_raw_res["file_bytes"] > 44, svc_raw_res
    assert isinstance(svc_raw_res.get("quality"), dict), svc_raw_res
    if live_ffi.has_svc_pcm:
        assert svc_raw_res["backend"] == "resident_ffi" and svc_raw_res["model_load_ms"] == 0.0, svc_raw_res

    svc_b64_res = run_svc_request({
        "wav_base64": base64.b64encode(warm_wav).decode("ascii"),
        "pitch_shift_st": 2.0,
        "formant_shift_st": 0.5,
        "carrier": "default",
        "seed": 42,
    })
    assert svc_b64_res["ok"] is True and svc_b64_res["audio_url"] == svc_raw_res["audio_url"], svc_b64_res

    # Real disk check via build_voices_response & detect_active_models
    vr = build_voices_response()
    assert vr["ok"] is True
    assert vr["active_flow_model"] == "ursula_flow2_22.bin", vr["active_flow_model"]
    assert vr["n_singers"] == 29, vr["n_singers"]
    assert "studio_v2" in vr["vocoders"] and "studio_v1" in vr["vocoders"], vr["vocoders"]
    if VOCOS_V2_PATH.is_file():
        assert vr["vocoders"]["studio_v2"]["available"] is True, vr["vocoders"]["studio_v2"]
        assert vr["vocoders"]["studio_48k"]["magic"] == "VOXVOC02", vr["vocoders"]["studio_48k"]
        assert vr["vocoders"]["studio_v2"]["label"] == VOCODER_V2_LABEL, vr["vocoders"]["studio_v2"]
        assert "VOXVOC02-OMNI-SUPER-v2" in vr["vocoders"]["studio_v2"]["label"]
        assert "93.7/100" in vr["vocoders"]["studio_v2"]["label"]
        assert "8/8 CLEAN" in vr["vocoders"]["studio_v2"]["label"]
    # Cross-check studio/index.html vocoder branding + Blocker #1 vowel_xy gating + /api/svc UI hook
    index_html_path = STUDIO_DIR / "index.html"
    if index_html_path.is_file():
        html_src = index_html_path.read_text(encoding="utf-8")
        assert VOCODER_V2_LABEL in html_src, f"studio/index.html missing canonical label {VOCODER_V2_LABEL!r}"
        assert "VOXVOC02-P2" not in html_src, "stale VOXVOC02-P2 branding still present in studio/index.html"
        assert "vowelXyEnabled: false" in html_src, "studio/index.html missing default vowelXyEnabled: false"
        assert 'id="btnVowelXyMorph"' in html_src, "studio/index.html missing #btnVowelXyMorph toggle pill"
        assert not re.search(r"^\s*vowel_xy:\s*getClampedVowelXY\(\),", html_src, re.M), (
            "unconditional vowel_xy: getClampedVowelXY() sabotage still present in studio/index.html!"
        )
        assert "/api/svc" in html_src, "studio/index.html missing /api/svc UI hook"
    for v in vr["voices"]:
        if v["id"] <= BASE_22_MAX_SINGER_ID:
            assert v["flow_model"] == "ursula_flow2_22.bin" and v["preview"] is False, v
        else:
            assert v["flow_model"] == "ursula_flow2_29.bin" and v["preview"] is True, v
    shells_resp = list_saved_shells()
    assert shells_resp["ok"] is True and isinstance(shells_resp["shells"], list)
    print(
        f"SELF-TEST PASS: 0..21->ursula_flow2_22.bin, 22..28->ursula_flow2_29.bin (preview), "
        f"voices_json_sync=29/29, presets=18/18, prompt_compiler=ok(resident_ffi+clamped), "
        f"resident_ffi=ok(v{ffi_test.version},abi=v2,opts={ctypes.sizeof(UrsulaSynthOptions)}B,"
        f"v2_morph={live_ffi.has_synthesize_v2_morph},wav16={live_ffi.has_pcm_to_wav16},svc_pcm={live_ffi.has_svc_pcm},"
        f"cold={cold_total_ms:.1f}ms[load={cold_res['model_load_ms']:.1f}ms],"
        f"warm={warm_total_ms:.1f}ms[load=0.0ms],wav={len(warm_wav)}B,"
        f"verify={q_warm['echogram_status']}/{q_warm['echogram_void_score']:.1f}/peak={q_warm['peak_dbfs']:.1f}dBFS,cleanup=0), "
        f"default_sing_ffi=ok(warm_load=0.0ms), default_note_ffi=ok(warm_load=0.0ms), "
        f"svc_api=ok(backend={svc_raw_res['backend']},elapsed={svc_raw_res['elapsed_ms']}ms,"
        f"verify={svc_raw_res['quality']['echogram_status']}), "
        f"vocoder_routing=ok(default={vr['default_vocoder']},label={VOCODER_V2_LABEL}), "
        f"extended_sliders=4/4, carrier_allowlist=6/6, cors_local_only=ok, "
        f"shell_id_guard=ok, physics_allowlist=ok, overrides/allowlist/wav_format/f32-hdr ok, "
        f"DEFAULT_REFINE_STEPS={DEFAULT_REFINE_STEPS}, DEFAULT_REFINE_SIGMA={DEFAULT_REFINE_SIGMA}, "
        f"cli_flags={{wav_format:{vr['routing_policy']['wav_format_cli_supported']},"
        f"preset:{vr['routing_policy']['preset_cli_supported']},"
        f"prompt:{vr['routing_policy']['prompt_cli_supported']},"
        f"shell:{vr['routing_policy']['shell_cli_supported']},"
        f"physics:{vr['routing_policy']['physics_cli_supported']},"
        f"carrier:{vr['routing_policy']['carrier_cli_supported']},"
        f"phase_mod_noise:{vr['routing_policy']['phase_mod_noise_cli_supported']},"
        f"vowel_xy:{vr['routing_policy']['vowel_xy_cli_supported']}}}",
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
        f"  Vocoders    : {VOCODER_V2_LABEL}={models['vocoders']['studio_v2']['available']} | "
        f"VOXVOC01={models['vocoders']['studio_v1']['available']} | "
        f"Retro 1MB={models['vocoders']['retro_lofi']['available']}\n"
        f"  Resident FFI: {models['ffi_dylib_path']} (ready={models['ffi_available']}, version={models['ffi_version']})\n"
        f"  CLI Fallback: {URSULA_BIN} (ready={models['binary_available']})",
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
