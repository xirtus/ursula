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
RENDERS_DIR = STUDIO_DIR / "renders"
URSULA_BIN = URSULA_ROOT / "crates" / "ursula-engine" / "target" / "release" / "ursula"

FLOW2_29_PATH = MODELS_DIR / "ursula_flow2_29.bin"
FLOW2_22_PATH = MODELS_DIR / "ursula_flow2_22.bin"
VOCOS_48K_PATH = MODELS_DIR / "ursula_vocos_48k.bin"
RETRO_NSF_PATH = MODELS_DIR / "retro_vocalizer" / "vox_nsf_human.bin"
RETRO_FLOW_PATH = MODELS_DIR / "retro_vocalizer" / "vox_flow_human.bin"

MAX_CACHED_RENDERS = 240
RENDER_TIMEOUT_S = 120

# Explicit synthesis policy defaults (TOP_NOTCH_QUALITY_PLAN.md §2.6, Phase 1 §4).
# Controlled MIDI 64 note probes showed refine_steps=8 raises spectral centroid
# and lowers HNR proxy (19.5 -> 15.3-17.8 dB) relative to base_mel (refine_steps=0).
# Keep 0 as the explicit Studio default until a blind listening gate promotes >0.
DEFAULT_REFINE_STEPS = 0
DEFAULT_REFINE_SIGMA = 0.10
DEFAULT_WAV_FORMAT = "pcm16"
ALLOWED_WAV_FORMATS: Tuple[str, ...] = ("pcm16", "pcm24", "f32")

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

_WAV_FORMAT_FLAG_CACHE: Optional[Tuple[int, int, bool]] = None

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
# Canonical 29-Voice Roster (0..7 SynthV 2, 8..21 Real Human, 22..28 Suno)
# =============================================================================
VOICE_ROSTER: List[Dict[str, Any]] = [
    # --- SynthV 2 (0..7) ---
    {
        "id": 0, "slug": "natalie_2", "display_name": "Natalie II",
        "group": "SynthV 2", "group_id": "synthv2",
        "voice_type": "Warm Pop Soprano", "lang": "en",
        "midi_lo": 55, "midi_hi": 79, "range_label": "G3–G5", "default_midi": 64,
        "accent": "#22d3ee", "tagline": "Silky modern pop lead with luminous upper air",
    },
    {
        "id": 1, "slug": "hayden_2", "display_name": "Hayden II",
        "group": "SynthV 2", "group_id": "synthv2",
        "voice_type": "Modern Pop Tenor", "lang": "en",
        "midi_lo": 48, "midi_hi": 72, "range_label": "C3–C5", "default_midi": 57,
        "accent": "#38bdf8", "tagline": "Focused chest resonance and clean falsetto lift",
    },
    {
        "id": 2, "slug": "ritchy_2", "display_name": "Ritchy II",
        "group": "SynthV 2", "group_id": "synthv2",
        "voice_type": "Crisp Rap / Baritone", "lang": "en",
        "midi_lo": 47, "midi_hi": 69, "range_label": "B2–A4", "default_midi": 55,
        "accent": "#818cf8", "tagline": "Tight consonant transients and rhythmic punch",
    },
    {
        "id": 3, "slug": "sheena_2", "display_name": "Sheena II",
        "group": "SynthV 2", "group_id": "synthv2",
        "voice_type": "Bright Soul Alto", "lang": "en",
        "midi_lo": 53, "midi_hi": 77, "range_label": "F3–F5", "default_midi": 62,
        "accent": "#c084fc", "tagline": "Expressive soul midrange with agile phrasing",
    },
    {
        "id": 4, "slug": "mo_xu", "display_name": "Mo Xu",
        "group": "SynthV 2", "group_id": "synthv2",
        "voice_type": "Lyric Studio Tenor", "lang": "en",
        "midi_lo": 48, "midi_hi": 71, "range_label": "C3–B4", "default_midi": 57,
        "accent": "#2dd4bf", "tagline": "Velvet smooth legato and delicate upper mix",
    },
    {
        "id": 5, "slug": "kevin", "display_name": "Kevin",
        "group": "SynthV 2", "group_id": "synthv2",
        "voice_type": "Power Rock Tenor", "lang": "en",
        "midi_lo": 48, "midi_hi": 72, "range_label": "C3–C5", "default_midi": 59,
        "accent": "#60a5fa", "tagline": "High-drive stadium belt with rich harmonic core",
    },
    {
        "id": 6, "slug": "nyl_ii", "display_name": "NYL II",
        "group": "SynthV 2", "group_id": "synthv2",
        "voice_type": "Electro-Pop Tenor", "lang": "en",
        "midi_lo": 50, "midi_hi": 72, "range_label": "D3–C5", "default_midi": 60,
        "accent": "#a855f7", "tagline": "Glassy synth-wave sheen and crisp sibilance",
    },
    {
        "id": 7, "slug": "solaria", "display_name": "Solaria",
        "group": "SynthV 2", "group_id": "synthv2",
        "voice_type": "Powerhouse Soprano", "lang": "en",
        "midi_lo": 55, "midi_hi": 81, "range_label": "G3–A5", "default_midi": 67,
        "accent": "#34d399", "tagline": "Soaring theatrical belt and crystalline overtones",
    },
    # --- Real Human Studio (8..21) ---
    {
        "id": 8, "slug": "nus48e_ADIZ", "display_name": "ADIZ",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Soprano", "lang": "en",
        "midi_lo": 55, "midi_hi": 79, "range_label": "G3–G5", "default_midi": 64,
        "accent": "#10b981", "tagline": "NUS-48E dry studio soprano · natural breath detail",
    },
    {
        "id": 9, "slug": "nus48e_JLEE", "display_name": "JLEE",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Lyric Soprano", "lang": "en",
        "midi_lo": 55, "midi_hi": 79, "range_label": "G3–G5", "default_midi": 65,
        "accent": "#14b8a6", "tagline": "NUS-48E dry studio soprano · pure acoustic timbre",
    },
    {
        "id": 10, "slug": "nus48e_JTAN", "display_name": "JTAN",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Tenor", "lang": "en",
        "midi_lo": 48, "midi_hi": 69, "range_label": "C3–A4", "default_midi": 57,
        "accent": "#06b6d4", "tagline": "NUS-48E real human tenor · intimate close-mic",
    },
    {
        "id": 11, "slug": "nus48e_KENN", "display_name": "KENN",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Baritone", "lang": "en",
        "midi_lo": 45, "midi_hi": 67, "range_label": "A2–G4", "default_midi": 53,
        "accent": "#0ea5e9", "tagline": "NUS-48E warm human baritone · grounded chest",
    },
    {
        "id": 12, "slug": "nus48e_MCUR", "display_name": "MCUR",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Alto", "lang": "en",
        "midi_lo": 53, "midi_hi": 76, "range_label": "F3–E5", "default_midi": 62,
        "accent": "#34d399", "tagline": "NUS-48E human alto · woody acoustic midrange",
    },
    {
        "id": 13, "slug": "nus48e_MPOL", "display_name": "MPOL",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Soprano", "lang": "en",
        "midi_lo": 55, "midi_hi": 79, "range_label": "G3–G5", "default_midi": 64,
        "accent": "#22d3ee", "tagline": "NUS-48E human soprano · bright studio clarity",
    },
    {
        "id": 14, "slug": "nus48e_MPUR", "display_name": "MPUR",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Baritone", "lang": "en",
        "midi_lo": 47, "midi_hi": 69, "range_label": "B2–A4", "default_midi": 55,
        "accent": "#38bdf8", "tagline": "NUS-48E human baritone · smooth low resonance",
    },
    {
        "id": 15, "slug": "nus48e_NJAT", "display_name": "NJAT",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Alto", "lang": "en",
        "midi_lo": 53, "midi_hi": 77, "range_label": "F3–F5", "default_midi": 62,
        "accent": "#2dd4bf", "tagline": "NUS-48E human alto · velvety close condenser",
    },
    {
        "id": 16, "slug": "nus48e_PMAR", "display_name": "PMAR",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Soprano", "lang": "en",
        "midi_lo": 55, "midi_hi": 79, "range_label": "G3–G5", "default_midi": 64,
        "accent": "#10b981", "tagline": "NUS-48E human soprano · gentle organic vibrato",
    },
    {
        "id": 17, "slug": "nus48e_SAMF", "display_name": "SAMF",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Tenor", "lang": "en",
        "midi_lo": 48, "midi_hi": 69, "range_label": "C3–A4", "default_midi": 57,
        "accent": "#06b6d4", "tagline": "NUS-48E human tenor · clear articulated delivery",
    },
    {
        "id": 18, "slug": "nus48e_VKOW", "display_name": "VKOW",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Baritone", "lang": "en",
        "midi_lo": 45, "midi_hi": 67, "range_label": "A2–G4", "default_midi": 53,
        "accent": "#0ea5e9", "tagline": "NUS-48E human baritone · rich acoustic presence",
    },
    {
        "id": 19, "slug": "nus48e_ZHIY", "display_name": "ZHIY",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "Human Studio Alto", "lang": "en",
        "midi_lo": 53, "midi_hi": 76, "range_label": "F3–E5", "default_midi": 62,
        "accent": "#34d399", "tagline": "NUS-48E human alto · soft expressive phrasing",
    },
    {
        "id": 20, "slug": "gtsinger_EN-Alto-1", "display_name": "EN-Alto-1",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "GTSinger Pro Alto", "lang": "en",
        "midi_lo": 53, "midi_hi": 79, "range_label": "F3–G5", "default_midi": 64,
        "accent": "#10b981", "tagline": "GTSinger multi-technique alto · breathy, vibrato & belt",
    },
    {
        "id": 21, "slug": "gtsinger_EN-Tenor-1", "display_name": "EN-Tenor-1",
        "group": "Real Human Studio", "group_id": "human",
        "voice_type": "GTSinger Pro Tenor", "lang": "en",
        "midi_lo": 48, "midi_hi": 72, "range_label": "C3–C5", "default_midi": 57,
        "accent": "#14b8a6", "tagline": "GTSinger multi-technique tenor · falsetto, mix & control",
    },
    # --- Suno Custom Characters (22..28) ---
    {
        "id": 22, "slug": "suno_anyone", "display_name": "Anyone",
        "group": "Suno Custom Characters", "group_id": "suno",
        "voice_type": "Indie Confessional Alto", "lang": "en",
        "midi_lo": 53, "midi_hi": 77, "range_label": "F3–F5", "default_midi": 62,
        "accent": "#a855f7", "tagline": "Suno Custom · intimate modern indie character",
    },
    {
        "id": 23, "slug": "suno_silence", "display_name": "Silence",
        "group": "Suno Custom Characters", "group_id": "suno",
        "voice_type": "Crisp Phonetic Soprano", "lang": "en",
        "midi_lo": 55, "midi_hi": 79, "range_label": "G3–G5", "default_midi": 64,
        "accent": "#c084fc", "tagline": "Suno Custom · surgical SH/S/CH articulation clarity",
    },
    {
        "id": 24, "slug": "suno_want", "display_name": "Want",
        "group": "Suno Custom Characters", "group_id": "suno",
        "voice_type": "Velvet Pop Mezzo", "lang": "en",
        "midi_lo": 53, "midi_hi": 79, "range_label": "F3–G5", "default_midi": 64,
        "accent": "#e879f9", "tagline": "Suno Custom · sultry nocturnal pop lead",
    },
    {
        "id": 25, "slug": "suno_hereboy", "display_name": "Here Boy",
        "group": "Suno Custom Characters", "group_id": "suno",
        "voice_type": "Gritty Alt-Rock Tenor", "lang": "en",
        "midi_lo": 48, "midi_hi": 71, "range_label": "C3–B4", "default_midi": 57,
        "accent": "#f472b6", "tagline": "Suno Custom · textured alt-rock grit and edge",
    },
    {
        "id": 26, "slug": "suno_mystic", "display_name": "Mystic",
        "group": "Suno Custom Characters", "group_id": "suno",
        "voice_type": "Narrative Baritone", "lang": "en",
        "midi_lo": 47, "midi_hi": 69, "range_label": "B2–A4", "default_midi": 55,
        "accent": "#8b5cf6", "tagline": "Suno Custom · storytelling resonant baritone",
    },
    {
        "id": 27, "slug": "suno_weekend", "display_name": "Weekend (SV)",
        "group": "Suno Custom Characters", "group_id": "suno",
        "voice_type": "Nordic Pop Soprano", "lang": "sv",
        "midi_lo": 55, "midi_hi": 79, "range_label": "G3–G5", "default_midi": 65,
        "accent": "#22d3ee", "tagline": "Suno Custom · upbeat Swedish pop vocal character",
    },
    {
        "id": 28, "slug": "suno_snalla", "display_name": "Snälla (SV)",
        "group": "Suno Custom Characters", "group_id": "suno",
        "voice_type": "Swedish Dream-Pop Alto", "lang": "sv",
        "midi_lo": 53, "midi_hi": 77, "range_label": "F3–F5", "default_midi": 64,
        "accent": "#a855f7", "tagline": "Suno Custom · tender Swedish indie ballad voice",
    },
]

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


def supports_wav_format_flag() -> bool:
    """Detect whether the compiled ursula binary advertises --wav-format."""
    global _WAV_FORMAT_FLAG_CACHE
    try:
        st = URSULA_BIN.stat()
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return False
    if _WAV_FORMAT_FLAG_CACHE is not None and _WAV_FORMAT_FLAG_CACHE[:2] == key:
        return _WAV_FORMAT_FLAG_CACHE[2]
    supported = False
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
        supported = "--wav-format" in help_text
    except (OSError, subprocess.SubprocessError):
        supported = False
    _WAV_FORMAT_FLAG_CACHE = (key[0], key[1], supported)
    return supported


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
    voc_studio = inspect_vocoder(VOCOS_48K_PATH, b"VOXVOC01")
    voc_retro = inspect_vocoder(RETRO_NSF_PATH, b"VOXNSF01")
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
            "studio_48k": voc_studio,
            "retro_lofi": voc_retro,
        },
        "wav_format_cli_supported": supports_wav_format_flag(),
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
    mode = str(vocoder_req or "studio").strip().lower()
    if mode in ("retro", "retro_lofi", "nsf", "lofi"):
        v = models["vocoders"]["retro_lofi"]
        if not v["available"]:
            raise FileNotFoundError("Retro Vocalizer model (vox_nsf_human.bin) is not available.")
        return "retro", v
    v = models["vocoders"]["studio_48k"]
    if not v["available"]:
        raise FileNotFoundError("Studio 48k HNM-Vocos model (ursula_vocos_48k.bin) is not available.")
    return "studio", v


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

    sid, voice = resolve_singer(payload.get("singer", 0))
    model_req = payload.get("model") if "model" in payload else payload.get("flow_model")
    route = resolve_flow_model(sid, models, model_req)
    active_flow = route["flow_info"]

    voc_mode, voc_info = select_vocoder(models, payload.get("vocoder", "studio"))
    wav_fmt_info = resolve_wav_format(
        payload.get("wav_format"),
        cli_supported=models["wav_format_cli_supported"],
    )

    lyrics = str(payload.get("lyrics", "")).strip()
    midi_csv = str(payload.get("midi_csv", "")).strip()
    phonemes_score = str(payload.get("phonemes_score", "")).strip()

    if not phonemes_score and (not lyrics or not midi_csv):
        raise ValueError("Provide either 'phonemes_score' OR both 'lyrics' and 'midi_csv'.")

    tempo = clamp_float(payload.get("tempo", 104.0), 40.0, 220.0, 104.0)
    breath = clamp_float(payload.get("breath", 0.20), 0.0, 1.0, 0.20)
    tension = clamp_float(payload.get("tension", 0.0), -1.0, 1.0, 0.0)
    clean_studio = clamp_float(payload.get("clean_studio", 1.0), 0.0, 1.0, 1.0)
    refine_steps = clamp_int(
        payload.get("refine_steps", DEFAULT_REFINE_STEPS), 0, 32, DEFAULT_REFINE_STEPS
    )
    refine_sigma = clamp_float(
        payload.get("refine_sigma", DEFAULT_REFINE_SIGMA), 0.0, 1.0, DEFAULT_REFINE_SIGMA
    )
    seed = clamp_int(payload.get("seed", 42), 0, 2**63 - 1, 42)
    double_track = bool(payload.get("double_track", False))
    nocache = bool(payload.get("nocache", False))

    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    cache_spec = json.dumps(
        {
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
        },
        sort_keys=True,
    )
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

    sid, voice = resolve_singer(payload.get("singer", 0))
    model_req = payload.get("model") if "model" in payload else payload.get("flow_model")
    route = resolve_flow_model(sid, models, model_req)
    active_flow = route["flow_info"]

    voc_mode, voc_info = select_vocoder(models, payload.get("vocoder", "studio"))
    wav_fmt_info = resolve_wav_format(
        payload.get("wav_format"),
        cli_supported=models["wav_format_cli_supported"],
    )

    phoneme_raw = str(payload.get("phoneme", "aa")).strip() or "aa"
    lyric_word = str(payload.get("word", "")).strip()
    mode = str(payload.get("mode", "phoneme")).strip().lower()
    midi = clamp_int(payload.get("midi", voice["default_midi"]), 36, 96, voice["default_midi"])
    duration_s = clamp_float(payload.get("duration_s", 0.75), 0.15, 5.0, 0.75)
    breath = clamp_float(payload.get("breath", 0.18), 0.0, 1.0, 0.18)
    tension = clamp_float(payload.get("tension", 0.0), -1.0, 1.0, 0.0)
    clean_studio = clamp_float(payload.get("clean_studio", 1.0), 0.0, 1.0, 1.0)
    refine_steps = clamp_int(
        payload.get("refine_steps", DEFAULT_REFINE_STEPS), 0, 16, DEFAULT_REFINE_STEPS
    )
    refine_sigma = clamp_float(
        payload.get("refine_sigma", DEFAULT_REFINE_SIGMA), 0.0, 1.0, DEFAULT_REFINE_SIGMA
    )
    seed = clamp_int(payload.get("seed", 42), 0, 2**63 - 1, 42)
    double_track = bool(payload.get("double_track", False))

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
    cache_spec = json.dumps(
        {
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
        },
        sort_keys=True,
    )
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
        },
        "n_singers": n_singers,
        "total_roster": len(VOICE_ROSTER),
        "suno_unlocked": models["has_flow2_29"],
        "vocoders": models["vocoders"],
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
                self._send_json({"ok": True, "presets": PRESETS})
                return
            if path == "/api/health":
                models = detect_active_models()
                self._send_json({
                    "ok": True,
                    "active_flow_model": models["active_flow"]["filename"],
                    "n_singers": models["n_singers_available"],
                    "has_flow2_22": models["has_flow2_22"],
                    "has_flow2_29": models["has_flow2_29"],
                    "default_refine_steps": DEFAULT_REFINE_STEPS,
                    "default_refine_sigma": DEFAULT_REFINE_SIGMA,
                    "default_wav_format": DEFAULT_WAV_FORMAT,
                    "wav_format_cli_supported": models["wav_format_cli_supported"],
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
            if clen > 2_000_000:
                self._send_json({"ok": False, "error": "Payload too large"}, status=413)
                return
            raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")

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

    # Real disk check via build_voices_response
    vr = build_voices_response()
    assert vr["ok"] is True
    assert vr["active_flow_model"] == "ursula_flow2_22.bin", vr["active_flow_model"]
    assert vr["n_singers"] == 29, vr["n_singers"]
    for v in vr["voices"]:
        if v["id"] <= BASE_22_MAX_SINGER_ID:
            assert v["flow_model"] == "ursula_flow2_22.bin" and v["preview"] is False, v
        else:
            assert v["flow_model"] == "ursula_flow2_29.bin" and v["preview"] is True, v
    print(
        f"SELF-TEST PASS: 0..21->ursula_flow2_22.bin, 22..28->ursula_flow2_29.bin (preview), "
        f"overrides/allowlist/wav_format/f32-hdr ok, "
        f"DEFAULT_REFINE_STEPS={DEFAULT_REFINE_STEPS}, DEFAULT_REFINE_SIGMA={DEFAULT_REFINE_SIGMA}, "
        f"cli_wav_format={vr['routing_policy']['wav_format_cli_supported']}",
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
        f"wav_format={DEFAULT_WAV_FORMAT} (cli_flag={models['wav_format_cli_supported']})\n"
        f"  Vocoders    : Studio 48k={models['vocoders']['studio_48k']['available']} | "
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
