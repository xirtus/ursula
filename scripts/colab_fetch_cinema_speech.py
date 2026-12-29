#!/usr/bin/env python3
"""Colab A100 Real-Data Fetcher & Acoustic Dialogue Cleaner for Ursula.

Fetches speech, expressive acting, cinema, TV, classic radio drama, audiobook,
and non-verbal vocalization corpora, cleans/segments them to 48 kHz mono PCM16
WAV, and enforces a strict two-directory acoustic firewall under ``--out-root``:

  - ``<out-root>/raw_wavs_clean/``   (C2 VOXVOC03-UNI 48 kHz clean vocoder)
  - ``<out-root>/raw_wavs_acting/``  (C1/C3 cinema, radio drama, books, acting)
  - ``<out-root>/speech_manifest.jsonl``

Stdlib-only at import time: ``huggingface_hub``, ``datasets``, ``soundfile``,
``pyarrow``, and ``numpy`` are lazy-imported only inside live downloaders so
``--dry-run``, ``--self-test``, and unit tests run anywhere with zero extra deps.
"""

from __future__ import annotations

import argparse
import array
import cmath
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Callable, Iterable, Sequence
import urllib.error
import urllib.parse
import urllib.request
import wave
import zipfile

TARGET_SAMPLE_RATE = 48000
EXCLUDE_SUBSTRINGS: tuple[str, ...] = ("-fresh-", "_fresh_", "._", "studio/renders/")

VALID_CHANNEL_TAGS: frozenset[str] = frozenset(
    {"studio", "audiobook", "cinema", "radio_drama", "nonverbal"}
)
VALID_LICENSE_TIERS: frozenset[str] = frozenset({"PUBLIC_OK", "RESEARCH_LOCAL_ONLY"})
VALID_ACOUSTIC_ROLES: frozenset[str] = frozenset({"clean", "acting"})
VALID_SPLITS: frozenset[str] = frozenset({"train", "val", "test_heldout"})

MANIFEST_REQUIRED_FIELDS: tuple[str, ...] = (
    "path",
    "speaker_id",
    "source_dataset",
    "channel_tag",
    "emotion",
    "nonverbal_tags",
    "text",
    "duration_s",
    "snr_db",
    "hf_ratio",
    "native_sr_hz",
    "license_tier",
    "acoustic_role",
    "split",
)

# Priority order for upstream transcript extraction across HF datasets.
TEXT_FIELD_CANDIDATES: tuple[str, ...] = (
    "text",
    "text_normalized",
    "text_original",
    "normalized_text",
    "spoken_text",
    "transcription",
    "transcript",
    "sentence",
    "utterance",
    "caption",
    "statement",
)

# Exact RAVDESS standard statement text mapping (statement codes 01 / 02).
RAVDESS_STATEMENT_MAP: dict[str, str] = {
    "1": "Kids are talking by the door.",
    "01": "Kids are talking by the door.",
    "2": "Dogs are sitting by the door.",
    "02": "Dogs are sitting by the door.",
}

_NUMERIC_OR_PUNCT_ONLY_RE = re.compile(r"^[^a-zA-Z]+$")
_SHOW_TITLE_SEP_RE = re.compile(r"\s+[—–]\s+|\s+--\s+")
_PLACEHOLDER_STEM_RE = re.compile(
    r"^(?:track|clip|seg|segment|ep|episode|part|file|audio|sample|take|row|utt|utterance|wav|item)[\s_-]*\d+(?:[\s_-]+\d+)*$",
    re.IGNORECASE,
)
_EMOTION_STEM_RE = re.compile(
    r"^(?:neutral|amused|anger|angry|disgust|disgusted|sleepy|sleepiness|happy|sad|fear|fearful|surprised|surprise|calm|whisper|laugh)"
    r"[\s_-]+\d+(?:[\s_-]+\d+)*$",
    re.IGNORECASE,
)
_ARCHIVE_SHOW_SOURCES: frozenset[str] = frozenset({"archive_otr", "archive_noir"})

# Acoustic firewall thresholds
MIN_SEG_S = 2.0
MAX_SEG_S = 12.0
MAX_CLIP_RATIO = 0.005
MIN_RMS = 0.01
MIN_SNR_CLEAN_DB = 16.0
MIN_SNR_ACTING_DB = 10.0
DEFAULT_HIGHPASS_HZ = 65.0
DEFAULT_MIN_HF_RATIO_CLEAN = 0.0005
DEFAULT_MIN_HF_RATIO_ACTING = 0.0

USER_AGENT = "UrsulaCinemaSpeechFetcher/1.0 (https://github.com/ursula-voice)"
ARCHIVE_ITEM_TIMEOUT_S = 25.0
_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_AUDIO_EXTS = frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".aac"})
_EMOTION_TOKENS = (
    "angry",
    "sad",
    "happy",
    "fear",
    "fearful",
    "disgust",
    "disgusted",
    "surprise",
    "surprised",
    "whisper",
    "shout",
    "amused",
    "sleepy",
    "calm",
    "neutral",
    "excited",
    "bored",
    "confused",
)
_NONVERBAL_TOKENS = (
    "sigh",
    "laugh",
    "chuckle",
    "gasp",
    "cough",
    "pant",
    "hum",
    "breath",
    "groan",
    "sniff",
    "throat_clear",
    "cry",
    "yawn",
    "sneeze",
)


@dataclass(frozen=True)
class SourceSpec:
    """Dataset source specification with acoustic firewall & license metadata."""

    key: str
    backend: str  # "hf_datasets" | "hf_tar" | "hf_zip" | "hf_repo_files" | "archive_org"
    repo_id: str
    acoustic_role: str  # "clean" | "acting"
    channel_tag: str  # "studio" | "audiobook" | "cinema" | "radio_drama" | "nonverbal"
    license_tier: str  # "PUBLIC_OK" | "RESEARCH_LOCAL_ONLY"
    license_spdx: str
    highpass_hz: float
    quick_cap: int
    cinema_cap: int
    full_cap: int
    split_hint: str = "train"
    config: str | None = None
    subdir_filter: str | None = None
    archive_query: str = ""
    fallback_repos: tuple[str, ...] = ()
    notes: str = ""
    default_native_sr_hz: int = TARGET_SAMPLE_RATE

    def cap_for_profile(self, profile: str) -> int:
        if profile == "quick":
            return self.quick_cap
        if profile == "full":
            return self.full_cap
        return self.cinema_cap

    def target_subdir(self) -> str:
        return "raw_wavs_clean" if self.acoustic_role == "clean" else "raw_wavs_acting"

    def to_plan_dict(self, profile: str, cap_override: int = 0) -> dict[str, Any]:
        cap = cap_override if cap_override > 0 else self.cap_for_profile(profile)
        return {
            "key": self.key,
            "backend": self.backend,
            "repo_id": self.repo_id,
            "acoustic_role": self.acoustic_role,
            "target_dir": self.target_subdir(),
            "channel_tag": self.channel_tag,
            "license_tier": self.license_tier,
            "license_spdx": self.license_spdx,
            "highpass_hz": self.highpass_hz,
            "max_clips": cap,
            "notes": self.notes,
        }


SOURCE_REGISTRY: dict[str, SourceSpec] = {
    # ------------------------------------------------------------------
    # CLEAN FIREWALL (raw_wavs_clean -> C2 VOXVOC03-UNI 48 kHz vocoder)
    # ------------------------------------------------------------------
    "vctk": SourceSpec(
        key="vctk",
        backend="hf_datasets",
        repo_id="sanchit-gandhi/vctk",
        acoustic_role="clean",
        channel_tag="studio",
        license_tier="PUBLIC_OK",
        license_spdx="CC-BY-4.0",
        highpass_hz=0.0,
        quick_cap=400,
        cinema_cap=1600,
        full_cap=6000,
        default_native_sr_hz=48000,
        notes="48 kHz dry multi-speaker studio speech (110 speakers, accents).",
    ),
    "expresso": SourceSpec(
        key="expresso",
        backend="hf_datasets",
        repo_id="ylacombe/expresso",
        acoustic_role="clean",
        channel_tag="studio",
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        highpass_hz=0.0,
        quick_cap=400,
        cinema_cap=1500,
        full_cap=4000,
        default_native_sr_hz=48000,
        notes="48 kHz dry read + improvised expressive acting.",
    ),
    "libritts_r": SourceSpec(
        key="libritts_r",
        backend="hf_datasets",
        repo_id="parler-tts/libritts_r_filtered",
        config="clean",
        acoustic_role="clean",
        channel_tag="audiobook",
        license_tier="PUBLIC_OK",
        license_spdx="CC-BY-4.0",
        highpass_hz=0.0,
        quick_cap=400,
        cinema_cap=2000,
        full_cap=8000,
        split_hint="train.clean.100",
        fallback_repos=("mythicinmemory/libritts_r_filtered",),
        default_native_sr_hz=24000,
        notes="Restored LibriTTS-R clean-100 audiobook speech (7.6 GB) first; use 24kHz high-band mask >12kHz.",
    ),
    "ravdess": SourceSpec(
        key="ravdess",
        backend="hf_datasets",
        repo_id="xbgoose/ravdess",
        acoustic_role="clean",
        channel_tag="studio",
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-SA-4.0",
        highpass_hz=0.0,
        quick_cap=300,
        cinema_cap=1200,
        full_cap=2500,
        default_native_sr_hz=48000,
        notes="48 kHz studio emotional speech (24 actors, 8 emotions).",
    ),
    "lj_speech": SourceSpec(
        key="lj_speech",
        backend="hf_datasets",
        repo_id="MikhailT/lj-speech",
        acoustic_role="clean",
        channel_tag="audiobook",
        license_tier="PUBLIC_OK",
        license_spdx="CC0-1.0",
        highpass_hz=0.0,
        quick_cap=300,
        cinema_cap=1200,
        full_cap=4000,
        split_hint="full",
        default_native_sr_hz=22050,
        notes=(
            "Public-domain crisp single-speaker audiobook narration via non-script parquet mirror "
            "(keithito/lj_speech ships lj_speech.py rejected by datasets>=4; "
            "direct tarball: https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2)."
        ),
    ),
    "gtsinger": SourceSpec(
        key="gtsinger",
        backend="hf_repo_files",
        repo_id="GTSinger/GTSinger",
        acoustic_role="clean",
        channel_tag="studio",
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-SA-4.0",
        highpass_hz=0.0,
        quick_cap=200,
        cinema_cap=1000,
        full_cap=3000,
        subdir_filter="english",
        fallback_repos=("AaronZ345/GTSinger",),
        default_native_sr_hz=48000,
        notes="48 kHz dry singing technique corpus (English subset).",
    ),
    # ------------------------------------------------------------------
    # ACTING / CINEMA / RADIO / NONVERBAL FIREWALL (raw_wavs_acting -> C1/C3)
    # ------------------------------------------------------------------
    "nonverbal_tts": SourceSpec(
        key="nonverbal_tts",
        backend="hf_datasets",
        repo_id="deepvk/NonverbalTTS",
        acoustic_role="acting",
        channel_tag="nonverbal",
        license_tier="PUBLIC_OK",
        license_spdx="Apache-2.0",
        highpass_hz=65.0,
        quick_cap=350,
        cinema_cap=1400,
        full_cap=4000,
        default_native_sr_hz=24000,
        notes="Non-verbal vocalizations (laughs, sighs, coughs, gasps, breaths).",
    ),
    "emovdb": SourceSpec(
        key="emovdb",
        backend="hf_repo_files",
        repo_id="niobures/EmoV-DB",
        acoustic_role="acting",
        channel_tag="studio",
        license_tier="PUBLIC_OK",
        license_spdx="CC-BY-4.0",
        highpass_hz=0.0,
        quick_cap=300,
        cinema_cap=1200,
        full_cap=3500,
        subdir_filter="emov_db/",
        default_native_sr_hz=16000,
        notes=(
            "Emotional voice acting (amused, angry, disgusted, sleepy, neutral) via raw WAVs in "
            "niobures/EmoV-DB (Abhinay45/EmovDB only contains alignment scripts, no audio files; "
            "parquet alt: CLAPv2/EmoV_DB)."
        ),
    ),
    "voice_acting_pipeline": SourceSpec(
        key="voice_acting_pipeline",
        backend="hf_tar",
        repo_id="TTS-AGI/voice-acting-pipeline-output",
        acoustic_role="acting",
        channel_tag="cinema",
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="Apache-2.0-SYNTHETIC",
        highpass_hz=65.0,
        quick_cap=0,
        cinema_cap=0,
        full_cap=0,
        subdir_filter="emotion",
        default_native_sr_hz=24000,
        notes="SYNTHETIC (echo-tts/chatterbox-vc) — excluded from real-human default profiles! Pass --sources voice_acting_pipeline explicitly only for synthetic tests. Set HF_TOKEN for faster shard downloads.",
    ),
    "story_tts": SourceSpec(
        key="story_tts",
        backend="hf_zip",
        repo_id="Arsenal/StoryTTS",
        acoustic_role="acting",
        channel_tag="audiobook",
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        highpass_hz=65.0,
        quick_cap=0,
        cinema_cap=0,
        full_cap=0,
        default_native_sr_hz=24000,
        notes=(
            "Mandarin StoryTTS (non-English) — excluded from default English profiles; pass --sources story_tts explicitly for Mandarin. "
            "Ships StoryTTS.zip (5.47 GB) + transcript (hf_zip backend with zip-slip protection)."
        ),
    ),
    "iscslp_movie_en1": SourceSpec(
        key="iscslp_movie_en1",
        backend="hf_repo_files",
        repo_id="HKUSTAudio/ISCSLP2026-CoT-TTS",
        acoustic_role="acting",
        channel_tag="cinema",
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="RESEARCH-ONLY",
        highpass_hz=65.0,
        quick_cap=150,
        cinema_cap=600,
        full_cap=2000,
        subdir_filter="movie-en1",
        default_native_sr_hz=24000,
        notes="ISCSLP 2026 CoT-TTS movie-en1 dramatic cinema dialogue sample.",
    ),
    "expressive_speech": SourceSpec(
        key="expressive_speech",
        backend="hf_datasets",
        repo_id="FreedomIntelligence/ExpressiveSpeech",
        acoustic_role="acting",
        channel_tag="cinema",
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        highpass_hz=65.0,
        quick_cap=250,
        cinema_cap=1200,
        full_cap=4000,
        default_native_sr_hz=24000,
        notes="Annotated expressive speech with rich acting prosody.",
    ),
    "archive_otr": SourceSpec(
        key="archive_otr",
        backend="archive_org",
        repo_id="archive.org/otr",
        acoustic_role="acting",
        channel_tag="radio_drama",
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="Archival-Verify-PD",
        highpass_hz=65.0,
        quick_cap=120,
        cinema_cap=600,
        full_cap=2500,
        archive_query='collection:(oldtimeradio) AND mediatype:(audio) AND language:(eng OR English)',
        default_native_sr_hz=16000,
        notes="Archive.org classic Old Time Radio dramas (Suspense, X Minus One, Shadow) — requires per-recording public-domain verification.",
    ),
    "archive_noir": SourceSpec(
        key="archive_noir",
        backend="archive_org",
        repo_id="archive.org/film-noir",
        acoustic_role="acting",
        channel_tag="cinema",
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="Archival-Verify-PD",
        highpass_hz=65.0,
        quick_cap=80,
        cinema_cap=400,
        full_cap=1500,
        archive_query='(subject:"film noir" OR title:"film noir" OR subject:"radio noir") AND mediatype:(audio OR movies) AND licenseurl:(*publicdomain* OR *zero*)',
        default_native_sr_hz=16000,
        notes="Archive.org film noir dialogue audio tracks — requires per-recording public-domain verification.",
    ),
    "archive_librivox": SourceSpec(
        key="archive_librivox",
        backend="archive_org",
        repo_id="archive.org/librivox-dramatic",
        acoustic_role="acting",
        channel_tag="audiobook",
        license_tier="PUBLIC_OK",
        license_spdx="PublicDomain",
        highpass_hz=65.0,
        quick_cap=120,
        cinema_cap=600,
        full_cap=2500,
        archive_query='collection:(librivoxaudio) AND (subject:"dramatic" OR title:"dramatic reading") AND mediatype:(audio)',
        default_native_sr_hz=22050,
        notes="Archive.org LibriVox public-domain dramatic readings & plays.",
    ),
}

PROFILE_BUDGET_LABEL: dict[str, str] = {
    "quick": "30-60 min A100 budget (fast smoke + core voice matrix)",
    "cinema": "2-3 hr A100 budget (balanced studio + cinema + acting + OTR)",
    "full": "Max corpus harvest (all sources at full clip caps)",
}

PROFILE_MAX_CLIPS_PER_SPEAKER: dict[str, int] = {
    "quick": 12,
    "cinema": 20,
    "full": 0,
}


def resolve_max_clips_per_speaker(profile: str, override: int = -1) -> int:
    """Resolve effective per-speaker cap (0 = unlimited; <0 = profile default)."""
    if override >= 0:
        return int(override)
    return int(PROFILE_MAX_CLIPS_PER_SPEAKER.get(profile, 0))


def interleave_by_speaker(items: Sequence[Any], speaker_key: Callable[[Any], str]) -> list[Any]:
    """Deterministically round-robin interleave items grouped by speaker key."""
    buckets: dict[str, list[Any]] = {}
    order: list[str] = []
    for item in items:
        key = str(speaker_key(item) or "unk")
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(item)
    out: list[Any] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for round_idx in range(max_len):
        for key in order:
            bucket = buckets[key]
            if round_idx < len(bucket):
                out.append(bucket[round_idx])
    return out


def split_records_disjoint_speakers(
    records: Sequence[dict[str, Any]],
    *,
    eval_speakers: int = 1,
    min_train_clips: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split manifest records into speaker-disjoint `(train, eval)` lists.

    Deterministic (sorts speakers alphabetically after clip-count preference).
    Raises ``ValueError`` when fewer than 2 speakers exist so callers never
    silently report same-speaker eval as held-out generalization.
    """
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        spk = sanitize_token(str(rec.get("speaker_id") or ""), "spk_unk")
        by_spk.setdefault(spk, []).append(rec)
    if len(by_spk) < 2:
        raise ValueError(
            f"Need >= 2 distinct speakers for disjoint eval split, got {len(by_spk)}"
        )
    ranked = sorted(by_spk.items(), key=lambda kv: (len(kv[1]), kv[0]))
    held_spks: set[str] = set()
    total = len(records)
    held_count = 0
    for spk, items in ranked:
        if len(held_spks) >= max(1, int(eval_speakers)):
            break
        if total - held_count - len(items) < max(1, int(min_train_clips)):
            continue
        held_spks.add(spk)
        held_count += len(items)
    if not held_spks:
        raise ValueError("Cannot hold out a full speaker without dropping below min_train_clips")
    train_recs = [r for r in records if sanitize_token(str(r.get("speaker_id") or ""), "spk_unk") not in held_spks]
    eval_recs = [r for r in records if sanitize_token(str(r.get("speaker_id") or ""), "spk_unk") in held_spks]
    return train_recs, eval_recs

ARCHIVE_SELECTED_KEYWORDS: tuple[str, ...] = (
    "drama",
    "noir",
    "suspense",
    "mystery",
    "theater",
    "theatre",
    "play",
    "reading",
    "story",
    "chapter",
    "episode",
)

EMOTION_TAR_KEYWORDS: tuple[str, ...] = (
    "angry",
    "sad",
    "happy",
    "fear",
    "whisper",
    "shout",
    "surprise",
    "disgust",
    "excited",
    "calm",
    "neutral",
    "emotion",
)


# ---------------------------------------------------------------------------
# Hygiene, Naming & Split Helpers
# ---------------------------------------------------------------------------
def is_excluded_path(path: str | os.PathLike[str]) -> bool:
    """Return True if path hits the Ursula held-out / junk exclusion firewall."""
    norm = str(path).replace("\\", "/").lower()
    return any(tok in norm for tok in EXCLUDE_SUBSTRINGS)


def _make_deadline(per_source_timeout: float) -> float | None:
    """Return a monotonic deadline for ``per_source_timeout > 0``, else ``None``."""
    return time.monotonic() + float(per_source_timeout) if per_source_timeout and per_source_timeout > 0.0 else None


def _deadline_exceeded(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _effective_timeout(base_timeout_s: float, deadline: float | None) -> float:
    if deadline is None:
        return base_timeout_s
    remaining = deadline - time.monotonic()
    return max(1.0, min(base_timeout_s, remaining))


def is_safe_zip_member(info: zipfile.ZipInfo) -> tuple[bool, str]:
    """Validate a zip entry against zip-slip traversal, absolute paths, symlinks, and exclusions."""
    if info.is_dir():
        return False, "dir"
    name = info.filename
    if not name or "\x00" in name:
        return False, "unsafe_path"
    norm = name.replace("\\", "/")
    posix = PurePosixPath(norm)
    win = PureWindowsPath(name)
    if norm.startswith("/") or posix.is_absolute() or win.is_absolute() or bool(win.drive):
        return False, "unsafe_path"
    if ".." in posix.parts:
        return False, "unsafe_path"
    # Refuse Unix symlinks embedded in zip archives (S_IFLNK = 0o120000).
    mode = (info.external_attr >> 16) & 0o170000
    if mode == 0o120000:
        return False, "unsafe_symlink"
    if is_excluded_path(norm):
        return False, "excluded_path"
    if Path(norm).suffix.lower() not in _AUDIO_EXTS:
        return False, "non_audio"
    return True, "ok"


def sanitize_token(raw: str, fallback: str = "unk") -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", str(raw or "").strip()).strip("_-")
    return cleaned[:64] if cleaned else fallback


def assign_split(key: str, val_ratio: float = 0.05, test_ratio: float = 0.02) -> str:
    """Deterministic hash split into train / val / test_heldout."""
    digest = hashlib.sha256(key.encode("utf-8", errors="ignore")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(1 << 32)
    if bucket < test_ratio:
        return "test_heldout"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


def infer_emotion_and_nonverbals(text: str, relpath: str = "") -> tuple[str, list[str]]:
    blob = f"{text} {relpath}".lower()
    emotion = "neutral"
    for tok in _EMOTION_TOKENS:
        if re.search(rf"(?<![a-z]){re.escape(tok)}(?![a-z])", blob):
            emotion = tok
            break
    tags: list[str] = []
    for tok in _NONVERBAL_TOKENS:
        if re.search(rf"(?<![a-z]){re.escape(tok)}(?![a-z])", blob) or f"[{tok}]" in blob or f"<{tok}>" in blob:
            tags.append(tok)
    return emotion, tags


def _coerce_positive_sr(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        sr = int(val)
    except (TypeError, ValueError):
        return None
    return sr if sr > 0 else None


def _extract_row_text(row: dict[str, Any]) -> str:
    """Extract the first non-empty transcript string from a dataset row.

    Checks ``TEXT_FIELD_CANDIDATES`` in order, ignoring empty/whitespace values,
    and maps RAVDESS numeric ``statement`` codes (``01``/``1``, ``02``/``2``) to
    their exact standard spoken sentences.
    """
    for field in TEXT_FIELD_CANDIDATES:
        if field not in row:
            continue
        val = row[field]
        if val is None or isinstance(val, bool):
            continue
        raw = " ".join(str(val).split())
        if not raw:
            continue
        if field == "statement":
            mapped = RAVDESS_STATEMENT_MAP.get(raw)
            if mapped is not None:
                return mapped
        return raw
    return ""


def needs_whisper_transcript(
    text: str,
    source_dataset: str = "",
    *,
    transcript_source: str = "",
) -> bool:
    """Return True when a manifest transcript is missing, numeric, or a placeholder."""
    if transcript_source == "whisper":
        return False
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return True
    if _NUMERIC_OR_PUNCT_ONLY_RE.match(cleaned):
        return True
    if _SHOW_TITLE_SEP_RE.search(cleaned):
        return True
    if _PLACEHOLDER_STEM_RE.match(cleaned):
        return True
    if _EMOTION_STEM_RE.match(cleaned):
        return True
    if source_dataset.strip().lower() in _ARCHIVE_SHOW_SOURCES:
        return True
    return False


def build_manifest_record(
    *,
    path: str | Path,
    speaker_id: str,
    source_dataset: str,
    channel_tag: str,
    emotion: str,
    nonverbal_tags: Sequence[str],
    text: str,
    duration_s: float,
    snr_db: float,
    hf_ratio: float,
    license_tier: str,
    acoustic_role: str,
    split: str,
    native_sr_hz: int | None = None,
    transcript_source: str | None = None,
) -> dict[str, Any]:
    """Construct and validate a single JSONL manifest record."""
    if channel_tag not in VALID_CHANNEL_TAGS:
        raise ValueError(f"Invalid channel_tag: {channel_tag!r}")
    if license_tier not in VALID_LICENSE_TIERS:
        raise ValueError(f"Invalid license_tier: {license_tier!r}")
    if acoustic_role not in VALID_ACOUSTIC_ROLES:
        raise ValueError(f"Invalid acoustic_role: {acoustic_role!r}")
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split: {split!r}")
    path_str = str(path)
    if is_excluded_path(path_str):
        raise ValueError(f"Excluded path refused from manifest: {path_str}")
    clean_source = sanitize_token(source_dataset, "unknown")
    if native_sr_hz is not None:
        if isinstance(native_sr_hz, bool) or not isinstance(native_sr_hz, int) or native_sr_hz <= 0:
            raise ValueError(f"Invalid native_sr_hz: {native_sr_hz!r}")
        resolved_sr = native_sr_hz
    else:
        spec = SOURCE_REGISTRY.get(clean_source)
        resolved_sr = spec.default_native_sr_hz if spec is not None else TARGET_SAMPLE_RATE
    rec: dict[str, Any] = {
        "path": path_str,
        "speaker_id": sanitize_token(speaker_id, "spk_unk"),
        "source_dataset": clean_source,
        "channel_tag": channel_tag,
        "emotion": sanitize_token(emotion, "neutral").lower(),
        "nonverbal_tags": [sanitize_token(t, "tag").lower() for t in nonverbal_tags if str(t).strip()],
        "text": " ".join(str(text or "").split()),
        "duration_s": round(float(duration_s), 4),
        "snr_db": round(float(snr_db), 3),
        "hf_ratio": round(float(hf_ratio), 6),
        "native_sr_hz": int(resolved_sr),
        "license_tier": license_tier,
        "acoustic_role": acoustic_role,
        "split": split,
    }
    if transcript_source and str(transcript_source).strip():
        rec["transcript_source"] = sanitize_token(str(transcript_source), "upstream").lower()
    return rec


def validate_manifest_record(rec: dict[str, Any]) -> list[str]:
    """Validate schema & firewall invariants on a manifest record."""
    errors: list[str] = []
    for field in MANIFEST_REQUIRED_FIELDS:
        if field not in rec:
            errors.append(f"missing required field {field!r}")
    if errors:
        return errors
    if is_excluded_path(rec["path"]):
        errors.append(f"excluded path leaked into manifest: {rec['path']}")
    if rec["channel_tag"] not in VALID_CHANNEL_TAGS:
        errors.append(f"invalid channel_tag: {rec['channel_tag']!r}")
    if rec["license_tier"] not in VALID_LICENSE_TIERS:
        errors.append(f"invalid license_tier: {rec['license_tier']!r}")
    if rec["acoustic_role"] not in VALID_ACOUSTIC_ROLES:
        errors.append(f"invalid acoustic_role: {rec['acoustic_role']!r}")
    if rec["split"] not in VALID_SPLITS:
        errors.append(f"invalid split: {rec['split']!r}")
    if not isinstance(rec["nonverbal_tags"], list):
        errors.append("nonverbal_tags must be a list")
    sr = rec["native_sr_hz"]
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        errors.append(f"invalid native_sr_hz: {sr!r}")
    if rec["acoustic_role"] == "clean" and float(rec["snr_db"]) < MIN_SNR_CLEAN_DB:
        errors.append(f"clean firewall breach: snr_db={rec['snr_db']} < {MIN_SNR_CLEAN_DB}")
    if rec["acoustic_role"] == "acting" and float(rec["snr_db"]) < MIN_SNR_ACTING_DB:
        errors.append(f"acting firewall breach: snr_db={rec['snr_db']} < {MIN_SNR_ACTING_DB}")
    if float(rec["duration_s"]) < MIN_SEG_S - 1e-3 or float(rec["duration_s"]) > MAX_SEG_S + 1e-3:
        errors.append(f"duration out of [{MIN_SEG_S}, {MAX_SEG_S}]s: {rec['duration_s']}")
    return errors


# ---------------------------------------------------------------------------
# Vectorized Audio Primitives (NumPy/SciPy/SoundFile fast paths + stdlib fallback)
# ---------------------------------------------------------------------------
def _apply_highpass_1st_order_np(arr: Any, sr: int, cutoff_hz: float) -> Any:
    """Exact vectorized 1st-order RC high-pass filter matching the scalar recurrence."""
    import numpy as np  # type: ignore

    x = np.asarray(arr, dtype=np.float64)
    if cutoff_hz <= 0.0 or sr <= 0 or x.size == 0:
        return x.astype(np.float32, copy=False)
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / float(sr)
    alpha = rc / (rc + dt)
    dx = np.empty_like(x)
    dx[0] = 0.0
    if x.size > 1:
        dx[1:] = x[1:] - x[:-1]
    try:
        from scipy.signal import lfilter  # type: ignore

        y = lfilter([alpha], [1.0, -alpha], dx)
        return y.astype(np.float32, copy=False)
    except ImportError:
        pass
    # Exact block-wise FFT recurrence using only non-negative powers of alpha in (0, 1].
    n = x.size
    blk = 4096
    n_fft = 1 << int(math.ceil(math.log2(2 * blk)))
    h = alpha * (alpha ** np.arange(blk, dtype=np.float64))
    h_fft = np.fft.rfft(h, n=n_fft)
    decay = alpha ** np.arange(1, blk + 1, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    prev_y = 0.0
    for off in range(0, n, blk):
        end = min(n, off + blk)
        m = end - off
        chunk = dx[off:end]
        conv = np.fft.irfft(np.fft.rfft(chunk, n=n_fft) * h_fft, n=n_fft)[:m]
        if prev_y != 0.0:
            conv += decay[:m] * prev_y
        y[off:end] = conv
        prev_y = float(conv[-1])
    return y.astype(np.float32, copy=False)


def _apply_highpass_1st_order(samples: Sequence[float], sr: int, cutoff_hz: float) -> list[float]:
    """Gentle 1st-order RC high-pass filter for 50/60 Hz hum & rumble removal."""
    if cutoff_hz <= 0.0 or sr <= 0 or len(samples) == 0:
        return list(samples)
    try:
        import numpy as np  # type: ignore

        return _apply_highpass_1st_order_np(np.asarray(samples, dtype=np.float64), sr, cutoff_hz).astype(np.float64).tolist()
    except ImportError:
        pass
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / float(sr)
    alpha = rc / (rc + dt)
    out = [0.0] * len(samples)
    prev_x = samples[0]
    prev_y = 0.0
    for i, x in enumerate(samples):
        y = alpha * (prev_y + x - prev_x)
        out[i] = y
        prev_x = x
        prev_y = y
    return out


def _resample_linear_np(arr: Any, src_sr: int, dst_sr: int) -> Any:
    """Vectorized linear resampler matching ``_resample_linear`` index positions."""
    import numpy as np  # type: ignore

    x = np.asarray(arr, dtype=np.float64)
    if src_sr == dst_sr or src_sr <= 0 or x.size == 0:
        return x.astype(np.float32, copy=False)
    out_len = max(1, int(round(x.size * float(dst_sr) / float(src_sr))))
    if x.size == 1:
        return np.full(out_len, float(x[0]), dtype=np.float32)
    ratio = float(x.size - 1) / float(max(out_len - 1, 1))
    pos = np.arange(out_len, dtype=np.float64) * ratio
    xp = np.arange(x.size, dtype=np.float64)
    return np.interp(pos, xp, x).astype(np.float32, copy=False)


def _resample_linear(samples: Sequence[float], src_sr: int, dst_sr: int) -> list[float]:
    if src_sr == dst_sr or src_sr <= 0 or len(samples) == 0:
        return list(samples)
    try:
        import numpy as np  # type: ignore

        return _resample_linear_np(np.asarray(samples, dtype=np.float64), src_sr, dst_sr).astype(np.float64).tolist()
    except ImportError:
        pass
    out_len = max(1, int(round(len(samples) * float(dst_sr) / float(src_sr))))
    if len(samples) == 1:
        return [samples[0]] * out_len
    ratio = float(len(samples) - 1) / float(max(out_len - 1, 1))
    out: list[float] = []
    for i in range(out_len):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        if idx + 1 < len(samples):
            out.append(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac)
        else:
            out.append(samples[idx])
    return out


def _read_wav_mono_f32_np(path: Path) -> tuple[Any, int]:
    """Read PCM WAV (8/16/24/32-bit or float32) into mono float32 ndarray (or list fallback)."""
    with path.open("rb") as f:
        riff = f.read(12)
        if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"Not a RIFF/WAVE file: {path}")
        fmt_tag = 1
        channels = 1
        sr = TARGET_SAMPLE_RATE
        bits = 16
        block_align = 2
        subfmt: bytes | None = None
        data = b""
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            cid, csize = struct.unpack("<4sI", hdr)
            payload = f.read(csize)
            if csize & 1:
                f.read(1)
            if cid == b"fmt " and len(payload) >= 16:
                fmt_tag, channels, sr, _br, block_align, bits = struct.unpack("<HHIIHH", payload[:16])
                if fmt_tag == 0xFFFE and len(payload) >= 40:
                    subfmt = payload[24:40]
            elif cid == b"data":
                data = payload
    is_float = fmt_tag == 3 or (
        subfmt is not None and subfmt == b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    )
    if channels <= 0 or block_align <= 0 or not data:
        try:
            import numpy as np  # type: ignore

            return np.zeros(0, dtype=np.float32), sr
        except ImportError:
            return [], sr
    n_frames = len(data) // block_align
    try:
        import numpy as np  # type: ignore

        if is_float and bits == 32:
            arr = np.frombuffer(data, dtype="<f4", count=n_frames * channels).reshape(n_frames, channels)
            mono_np = arr.mean(axis=1) if channels > 1 else arr[:, 0]
            return np.ascontiguousarray(mono_np, dtype=np.float32), sr
        if bits == 16:
            arr = np.frombuffer(data, dtype="<i2", count=n_frames * channels).reshape(n_frames, channels)
            mono_np = arr.mean(axis=1, dtype=np.float32) if channels > 1 else arr[:, 0].astype(np.float32)
            return np.ascontiguousarray(mono_np * np.float32(1.0 / 32768.0), dtype=np.float32), sr
        if bits == 8:
            arr = np.frombuffer(data, dtype=np.uint8, count=n_frames * channels).reshape(n_frames, channels)
            mono_np = arr.mean(axis=1, dtype=np.float32) if channels > 1 else arr[:, 0].astype(np.float32)
            return np.ascontiguousarray((mono_np - 128.0) * np.float32(1.0 / 128.0), dtype=np.float32), sr
        if bits == 24:
            raw = np.frombuffer(data, dtype=np.uint8, count=n_frames * channels * 3).reshape(n_frames, channels, 3)
            vals = raw[:, :, 0].astype(np.int32) | (raw[:, :, 1].astype(np.int32) << 8) | (raw[:, :, 2].astype(np.int32) << 16)
            vals = np.where(vals & 0x800000, vals - 0x1000000, vals)
            mono_np = vals.mean(axis=1, dtype=np.float32) if channels > 1 else vals[:, 0].astype(np.float32)
            return np.ascontiguousarray(mono_np * np.float32(1.0 / 8388608.0), dtype=np.float32), sr
        if bits == 32:
            arr = np.frombuffer(data, dtype="<i4", count=n_frames * channels).reshape(n_frames, channels)
            mono_np = arr.mean(axis=1, dtype=np.float64) if channels > 1 else arr[:, 0].astype(np.float64)
            return np.ascontiguousarray(mono_np * (1.0 / 2147483648.0), dtype=np.float32), sr
        raise ValueError(f"Unsupported WAV format (tag={fmt_tag}, bits={bits}): {path}")
    except ImportError:
        pass

    mono = [0.0] * n_frames
    if is_float and bits == 32:
        vals = array.array("f")
        vals.frombytes(data[: n_frames * channels * 4])
        if sys.byteorder != "little":
            vals.byteswap()
        for i in range(n_frames):
            base = i * channels
            mono[i] = sum(vals[base : base + channels]) / channels
    elif bits == 16:
        vals = array.array("h")
        vals.frombytes(data[: n_frames * channels * 2])
        if sys.byteorder != "little":
            vals.byteswap()
        inv = 1.0 / 32768.0
        for i in range(n_frames):
            base = i * channels
            mono[i] = (sum(vals[base : base + channels]) / channels) * inv
    elif bits == 8:
        for i in range(n_frames):
            base = i * channels
            mono[i] = (sum(data[base : base + channels]) / channels - 128.0) / 128.0
    elif bits == 24:
        stride = channels * 3
        inv = 1.0 / 8388608.0
        for i in range(n_frames):
            acc = 0.0
            base = i * stride
            for ch in range(channels):
                off = base + ch * 3
                b0, b1, b2 = data[off], data[off + 1], data[off + 2]
                v = b0 | (b1 << 8) | (b2 << 16)
                if v & 0x800000:
                    v -= 0x1000000
                acc += v
            mono[i] = (acc / channels) * inv
    elif bits == 32:
        vals = array.array("i")
        vals.frombytes(data[: n_frames * channels * 4])
        if sys.byteorder != "little":
            vals.byteswap()
        inv = 1.0 / 2147483648.0
        for i in range(n_frames):
            base = i * channels
            mono[i] = (sum(vals[base : base + channels]) / channels) * inv
    else:
        raise ValueError(f"Unsupported WAV format (tag={fmt_tag}, bits={bits}): {path}")
    return mono, sr


def read_wav_mono_f32(path: Path) -> tuple[list[float], int]:
    """Read a PCM WAV (8/16/24/32-bit or float32) into mono floats in [-1.0, 1.0]."""
    samples, sr = _read_wav_mono_f32_np(path)
    return samples if isinstance(samples, list) else samples.tolist(), sr


def write_wav_pcm16(path: Path, samples: Sequence[float], sr: int = TARGET_SAMPLE_RATE) -> None:
    """Write mono float samples in [-1.0, 1.0] atomically as PCM16 WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(samples, dtype=np.float64).reshape(-1)
        pcm_bytes = np.clip(np.rint(arr * 32767.0), -32768.0, 32767.0).astype("<i2").tobytes()
    except ImportError:
        pcm = array.array("h", (max(-32768, min(32767, int(round(x * 32767.0)))) for x in samples))
        if sys.byteorder != "little":
            pcm.byteswap()
        pcm_bytes = pcm.tobytes()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm_bytes)
    tmp.replace(path)


def _fft_radix2(buf: list[complex]) -> list[complex]:
    """Compact iterative radix-2 Cooley-Tukey FFT (stdlib fallback)."""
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
    length = 2
    while length <= n:
        half = length >> 1
        wlen = cmath.exp(-2j * math.pi / length)
        for i in range(0, n, length):
            w = 1.0 + 0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1
    return a


def estimate_hf_ratio(samples: Sequence[float], sr: int = TARGET_SAMPLE_RATE, hf_hz: float = 4000.0) -> float:
    """Estimate fraction of spectral power in ``[hf_hz, sr/2)`` across up to 8 frames."""
    n = len(samples)
    fft_n = 1024
    if n < fft_n or sr <= 0:
        return 0.0
    n_frames = min(8, max(1, n // fft_n))
    step = max(1, (n - fft_n) // max(n_frames - 1, 1)) if n_frames > 1 else fft_n
    start_bin = max(1, int(math.floor(hf_hz * fft_n / float(sr))))
    nyquist_bin = fft_n // 2
    hann = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / float(fft_n - 1)) for i in range(fft_n)]

    try:
        import numpy as np  # type: ignore

        arr = np.asarray(samples, dtype=np.float32)
        win = np.asarray(hann, dtype=np.float32)
        offs = np.arange(n_frames, dtype=np.int64) * step
        idx = offs[:, None] + np.arange(fft_n, dtype=np.int64)[None, :]
        segs = arr[idx] * win[None, :]
        spec = np.fft.rfft(segs, axis=1)
        pwr = spec.real * spec.real + spec.imag * spec.imag
        tot_e = float(pwr[:, 1 : nyquist_bin + 1].sum())
        hf_e = float(pwr[:, start_bin : nyquist_bin + 1].sum())
        return hf_e / tot_e if tot_e > 1e-12 else 0.0
    except ImportError:
        pass

    hf_e = 0.0
    tot_e = 0.0
    for fi in range(n_frames):
        off = fi * step
        seg = samples[off : off + fft_n]
        if len(seg) < fft_n:
            break
        spec = _fft_radix2([complex(seg[i] * hann[i], 0.0) for i in range(fft_n)])
        for b in range(1, nyquist_bin + 1):
            p = spec[b].real * spec[b].real + spec[b].imag * spec[b].imag
            tot_e += p
            if b >= start_bin:
                hf_e += p
    return hf_e / tot_e if tot_e > 1e-12 else 0.0


def compute_audio_metrics(
    samples: Sequence[float],
    sr: int = TARGET_SAMPLE_RATE,
    *,
    ref_noise_floor: float | None = None,
) -> dict[str, float]:
    """Compute RMS, clipping ratio, percentile SNR estimate, and HF energy ratio.

    When ``ref_noise_floor`` is provided (e.g., from the un-trimmed parent
    recording prior to VAD slicing), SNR compares segment ``p90`` speech energy
    against the recording's background noise floor rather than intra-syllable
    dips of an already-trimmed utterance.
    """
    n = len(samples)
    if n == 0:
        return {"duration_s": 0.0, "rms": 0.0, "clip_ratio": 0.0, "snr_est_db": 0.0, "hf_ratio": 0.0, "noise_floor": 0.0}
    frame_len = max(1, int(sr * 0.025))
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(samples, dtype=np.float64)
        rms = float(math.sqrt(float(np.dot(arr, arr)) / float(n)))
        clip_ratio = float(np.count_nonzero(np.abs(arr) >= 0.999)) / float(n)
        n_f = n // frame_len
        if n_f > 0:
            frames = arr[: n_f * frame_len].reshape(n_f, frame_len)
            frame_rms = np.sort(np.sqrt(np.mean(frames * frames, axis=1)))
        else:
            frame_rms = np.asarray([rms], dtype=np.float64)
        last_i = len(frame_rms) - 1
        p10 = float(frame_rms[max(0, min(last_i, int(0.10 * last_i)))])
        p90 = float(frame_rms[max(0, min(last_i, int(0.90 * last_i)))])
    except ImportError:
        sq_sum = 0.0
        clips = 0
        for x in samples:
            ax = abs(x)
            sq_sum += x * x
            if ax >= 0.999:
                clips += 1
        rms = math.sqrt(sq_sum / float(n))
        clip_ratio = clips / float(n)

        frame_rms_list: list[float] = []
        for off in range(0, n - frame_len + 1, frame_len):
            fsq = 0.0
            for x in samples[off : off + frame_len]:
                fsq += x * x
            frame_rms_list.append(math.sqrt(fsq / float(frame_len)))
        if not frame_rms_list:
            frame_rms_list = [rms]
        frame_rms_list.sort()
        last_i = len(frame_rms_list) - 1
        p10 = frame_rms_list[max(0, min(last_i, int(0.10 * last_i)))]
        p90 = frame_rms_list[max(0, min(last_i, int(0.90 * last_i)))]
    noise_floor = ref_noise_floor if ref_noise_floor is not None else p10
    # Speech has dynamic peaks vs background noise floor; constant noise/music beds score ~0-4 dB.
    snr_est_db = 20.0 * math.log10(max(p90, 1e-7) / max(noise_floor, 1e-6))
    snr_est_db = max(0.0, min(80.0, snr_est_db))

    hf_ratio = estimate_hf_ratio(samples, sr=sr, hf_hz=4000.0)
    return {
        "duration_s": n / float(max(sr, 1)),
        "rms": rms,
        "clip_ratio": clip_ratio,
        "snr_est_db": snr_est_db,
        "hf_ratio": hf_ratio,
        "noise_floor": noise_floor,
    }


def segment_by_rms_vad(
    samples: Sequence[float],
    sr: int = TARGET_SAMPLE_RATE,
    *,
    min_seg_s: float = MIN_SEG_S,
    max_seg_s: float = MAX_SEG_S,
    frame_ms: float = 50.0,
    hangover_s: float = 0.35,
    pad_s: float = 0.10,
) -> list[tuple[int, int]]:
    """Split long recordings into ``[min_seg_s, max_seg_s]`` active-speech sample spans."""
    n = len(samples)
    if n == 0 or sr <= 0:
        return []
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    n_frames = max(1, n // frame_len)
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(samples, dtype=np.float64)
        if n >= frame_len:
            frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
            energies = np.sqrt(np.mean(frames * frames, axis=1)).tolist()
        else:
            energies = [float(math.sqrt(float(np.mean(arr * arr))))]
    except ImportError:
        energies = []
        for i in range(n_frames):
            off = i * frame_len
            chunk = samples[off : off + frame_len]
            sq = sum(x * x for x in chunk)
            energies.append(math.sqrt(sq / float(max(len(chunk), 1))))

    sorted_e = sorted(energies)
    noise_floor = sorted_e[max(0, min(len(sorted_e) - 1, int(0.15 * (len(sorted_e) - 1))))]
    peak_e = sorted_e[max(0, min(len(sorted_e) - 1, int(0.90 * (len(sorted_e) - 1))))]
    # Adaptive threshold sits above background hum/bed while preserving soft utterances.
    thresh = max(MIN_RMS * 0.8, noise_floor * 2.5)
    if peak_e < thresh:
        return []

    active = [e >= thresh for e in energies]
    hang_frames = max(1, int(round(hangover_s * 1000.0 / frame_ms)))
    # Close short intra-utterance silence gaps.
    spans_f: list[list[int]] = []
    i = 0
    while i < n_frames:
        if not active[i]:
            i += 1
            continue
        start = i
        while i < n_frames and active[i]:
            i += 1
        end = i
        if spans_f and start - spans_f[-1][1] <= hang_frames:
            spans_f[-1][1] = end
        else:
            spans_f.append([start, end])

    min_samples = int(round(min_seg_s * sr))
    max_samples = int(round(max_seg_s * sr))
    pad_samples = int(round(pad_s * sr))

    out: list[tuple[int, int]] = []
    for sf, ef in spans_f:
        s0 = max(0, sf * frame_len - pad_samples)
        e0 = min(n, ef * frame_len + pad_samples)
        span_len = e0 - s0
        if span_len < min_samples:
            continue
        if span_len <= max_samples:
            out.append((s0, e0))
            continue
        # Sub-split long monologues cleanly at local energy minima near max_seg_s.
        cur = s0
        while e0 - cur > max_samples:
            target = cur + max_samples
            search_lo = max(cur + min_samples, target - int(1.5 * sr))
            lo_f = max(0, search_lo // frame_len)
            hi_f = min(n_frames - 1, target // frame_len)
            if hi_f >= lo_f:
                best_f = min(range(lo_f, hi_f + 1), key=lambda fi: energies[fi])
                cut = min(e0, max(cur + min_samples, best_f * frame_len))
            else:
                cut = target
            out.append((cur, cut))
            cur = cut
        if e0 - cur >= min_samples:
            out.append((cur, e0))
    return out


def _probe_audio_native_sr_hz(src_path: Path, default_sr: int = 0) -> int:
    """Best-effort native sample rate probe before resampling to 48 kHz."""
    if src_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(src_path), "rb") as wf:
                sr = int(wf.getframerate())
                if sr > 0:
                    return sr
        except Exception:
            try:
                _samples, sr = read_wav_mono_f32(src_path)
                if sr > 0:
                    return int(sr)
            except Exception:
                pass
    if src_path.is_file():
        try:
            import soundfile as sf  # type: ignore

            sr = int(sf.info(str(src_path)).samplerate)
            if sr > 0:
                return sr
        except Exception:
            pass
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin and src_path.is_file():
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=sample_rate",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(src_path),
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                lines = proc.stdout.strip().splitlines()
                if lines and lines[0].strip().isdigit() and int(lines[0].strip()) > 0:
                    return int(lines[0].strip())
        except Exception:
            pass
    return int(default_sr) if default_sr and default_sr > 0 else 0


def decode_to_48k_mono_wav(
    src_path: Path,
    dst_wav: Path,
    *,
    highpass_hz: float = 0.0,
    prefer_ffmpeg: bool = True,
) -> bool:
    """Convert any audio/video file to 48 kHz mono PCM16 WAV (soundfile/torchaudio fast path, ffmpeg fallback)."""
    suffix = src_path.suffix.lower()
    if suffix in (".wav", ".flac", ".ogg"):
        try:
            import numpy as np  # type: ignore
            import soundfile as sf  # type: ignore

            wav_np, sr = sf.read(str(src_path), dtype="float32", always_2d=True)
            if wav_np.shape[0] > 0 and sr > 0:
                mono = wav_np.mean(axis=1, dtype=np.float32) if wav_np.shape[1] > 1 else wav_np[:, 0]
                if sr != TARGET_SAMPLE_RATE:
                    try:
                        import torch  # type: ignore
                        import torchaudio.functional as AF  # type: ignore

                        mono = AF.resample(torch.from_numpy(np.ascontiguousarray(mono)), int(sr), TARGET_SAMPLE_RATE).numpy()
                    except ImportError:
                        mono = _resample_linear_np(mono, int(sr), TARGET_SAMPLE_RATE)
                if highpass_hz > 0.0:
                    mono = _apply_highpass_1st_order_np(mono, TARGET_SAMPLE_RATE, highpass_hz)
                write_wav_pcm16(dst_wav, mono, TARGET_SAMPLE_RATE)
                return dst_wav.is_file() and dst_wav.stat().st_size > 44
        except Exception:
            pass
    ffmpeg_bin = shutil.which("ffmpeg") if prefer_ffmpeg else None
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(src_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SAMPLE_RATE),
        ]
        if highpass_hz > 0.0:
            cmd.extend(["-af", f"highpass=f={highpass_hz:.1f}"])
        cmd.extend(["-c:a", "pcm_s16le", str(dst_wav)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 44:
            return True
    if suffix == ".wav":
        samples, sr = _read_wav_mono_f32_np(src_path)
        if len(samples) == 0:
            return False
        if isinstance(samples, list):
            if sr != TARGET_SAMPLE_RATE:
                samples = _resample_linear(samples, sr, TARGET_SAMPLE_RATE)
            if highpass_hz > 0.0:
                samples = _apply_highpass_1st_order(samples, TARGET_SAMPLE_RATE, highpass_hz)
        else:
            if sr != TARGET_SAMPLE_RATE:
                samples = _resample_linear_np(samples, sr, TARGET_SAMPLE_RATE)
            if highpass_hz > 0.0:
                samples = _apply_highpass_1st_order_np(samples, TARGET_SAMPLE_RATE, highpass_hz)
        write_wav_pcm16(dst_wav, samples, TARGET_SAMPLE_RATE)
        return True
    return False


def evaluate_segment_firewall(
    samples: Sequence[float],
    sr: int,
    *,
    acoustic_role: str,
    min_seg_s: float = MIN_SEG_S,
    max_seg_s: float = MAX_SEG_S,
    max_clip_ratio: float = MAX_CLIP_RATIO,
    min_rms: float = MIN_RMS,
    min_snr_db: float | None = None,
    min_hf_ratio: float | None = None,
    ref_noise_floor: float | None = None,
) -> tuple[bool, str, dict[str, float]]:
    """Apply the acoustic dialogue firewall to a single candidate segment."""
    metrics = compute_audio_metrics(samples, sr=sr, ref_noise_floor=ref_noise_floor)
    dur = metrics["duration_s"]
    if dur < min_seg_s - 1e-3 or dur > max_seg_s + 1e-3:
        return False, f"duration_out_of_range({dur:.2f}s)", metrics
    if metrics["clip_ratio"] > max_clip_ratio:
        return False, f"clipped({metrics['clip_ratio']:.4f}>{max_clip_ratio})", metrics
    if metrics["rms"] < min_rms:
        return False, f"silent(rms={metrics['rms']:.4f}<{min_rms})", metrics
    snr_floor = min_snr_db if min_snr_db is not None else (
        MIN_SNR_CLEAN_DB if acoustic_role == "clean" else MIN_SNR_ACTING_DB
    )
    if metrics["snr_est_db"] < snr_floor:
        return False, f"low_snr_or_bed({metrics['snr_est_db']:.1f}dB<{snr_floor:.1f}dB)", metrics
    hf_floor = min_hf_ratio if min_hf_ratio is not None else (
        DEFAULT_MIN_HF_RATIO_CLEAN if acoustic_role == "clean" else DEFAULT_MIN_HF_RATIO_ACTING
    )
    if hf_floor > 0.0 and metrics["hf_ratio"] < hf_floor:
        return False, f"ultra_narrowband(hf_ratio={metrics['hf_ratio']:.6f}<{hf_floor})", metrics
    return True, "ok", metrics


def clean_and_segment_audio(
    src_path: str | Path,
    out_dir: str | Path,
    stem: str,
    *,
    acoustic_role: str = "acting",
    highpass_hz: float = 0.0,
    min_seg_s: float = MIN_SEG_S,
    max_seg_s: float = MAX_SEG_S,
    max_clip_ratio: float = MAX_CLIP_RATIO,
    min_rms: float = MIN_RMS,
    min_snr_db: float | None = None,
    min_hf_ratio: float | None = None,
    max_segments: int = 0,
    prefer_ffmpeg: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Decode, high-pass, VAD-segment, and firewall-filter one audio/video file.

    Returns ``(accepted_segments, rejection_counts)`` where each accepted item
    holds ``path`` and acoustic metrics ready for ``build_manifest_record``.
    """
    src = Path(src_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rejects: dict[str, int] = {}

    if is_excluded_path(src):
        rejects["excluded_path"] = 1
        return [], rejects

    safe_stem = sanitize_token(stem, "clip")
    with tempfile.TemporaryDirectory(prefix="ursula_clean_") as td:
        norm_wav = Path(td) / "norm48k.wav"
        ok = decode_to_48k_mono_wav(
            src,
            norm_wav,
            highpass_hz=highpass_hz,
            prefer_ffmpeg=prefer_ffmpeg,
        )
        if not ok:
            rejects["decode_failed"] = 1
            return [], rejects
        samples, sr = _read_wav_mono_f32_np(norm_wav)

    if len(samples) == 0:
        rejects["empty_audio"] = 1
        return [], rejects

    total_dur = len(samples) / float(sr)
    # Estimate recording-level noise floor before VAD trims silent pauses so clean
    # segmented utterances measure SNR against the true ambient floor.
    parent_noise_floor = compute_audio_metrics(samples, sr=sr)["noise_floor"]
    # Short dry utterances inside [min_seg_s, max_seg_s] are evaluated directly as well as VAD-split.
    spans = segment_by_rms_vad(
        samples,
        sr,
        min_seg_s=min_seg_s,
        max_seg_s=max_seg_s,
    )
    if not spans and min_seg_s <= total_dur <= max_seg_s:
        spans = [(0, len(samples))]
    if not spans:
        # Diagnose why no span survived (silent vs constant noise/music bed vs too short).
        ok_whole, reason, _m = evaluate_segment_firewall(
            samples[: min(len(samples), int(max_seg_s * sr))],
            sr,
            acoustic_role=acoustic_role,
            min_seg_s=min_seg_s,
            max_seg_s=max_seg_s,
            max_clip_ratio=max_clip_ratio,
            min_rms=min_rms,
            min_snr_db=min_snr_db,
            min_hf_ratio=min_hf_ratio,
            ref_noise_floor=parent_noise_floor,
        )
        key = reason.split("(", 1)[0] if not ok_whole else "no_vad_speech"
        rejects[key] = rejects.get(key, 0) + 1
        return [], rejects

    accepted: list[dict[str, Any]] = []
    for idx, (s0, e0) in enumerate(spans):
        if max_segments > 0 and len(accepted) >= max_segments:
            break
        seg = samples[s0:e0]
        passed, reason, metrics = evaluate_segment_firewall(
            seg,
            sr,
            acoustic_role=acoustic_role,
            min_seg_s=min_seg_s,
            max_seg_s=max_seg_s,
            max_clip_ratio=max_clip_ratio,
            min_rms=min_rms,
            min_snr_db=min_snr_db,
            min_hf_ratio=min_hf_ratio,
            ref_noise_floor=parent_noise_floor,
        )
        if not passed:
            key = reason.split("(", 1)[0]
            rejects[key] = rejects.get(key, 0) + 1
            continue
        dst = out / f"{safe_stem}_s{idx:03d}.wav"
        if is_excluded_path(dst):
            rejects["excluded_path"] = rejects.get("excluded_path", 0) + 1
            continue
        write_wav_pcm16(dst, seg, TARGET_SAMPLE_RATE)
        accepted.append(
            {
                "path": str(dst.resolve()),
                "duration_s": metrics["duration_s"],
                "snr_db": metrics["snr_est_db"],
                "hf_ratio": metrics["hf_ratio"],
                "rms": metrics["rms"],
                "clip_ratio": metrics["clip_ratio"],
            }
        )
    return accepted, rejects


# ---------------------------------------------------------------------------
# Manifest Resume & Appending
# ---------------------------------------------------------------------------
def load_existing_manifest(manifest_path: Path) -> tuple[set[str], dict[str, int]]:
    seen_paths: set[str] = set()
    counts_by_source: dict[str, int] = {}
    if not manifest_path.is_file():
        return seen_paths, counts_by_source
    for raw in manifest_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        p = str(rec.get("path", ""))
        if p:
            seen_paths.add(p)
        src = str(rec.get("source_dataset", ""))
        if src:
            counts_by_source[src] = counts_by_source.get(src, 0) + 1
    return seen_paths, counts_by_source


def load_existing_speaker_counts(manifest_path: Path) -> dict[str, int]:
    """Return existing clip counts keyed by ``(source_dataset, speaker_id)`` string."""
    counts: dict[str, int] = {}
    if not manifest_path.is_file():
        return counts
    for raw in manifest_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        spk = sanitize_token(str(rec.get("speaker_id") or ""), "")
        if spk:
            counts[spk] = counts.get(spk, 0) + 1
    return counts


def append_manifest_record(manifest_path: Path, rec: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Archive.org Public JSON API Client (stdlib only)
# ---------------------------------------------------------------------------
def _http_get_json(url: str, timeout_s: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_download(
    url: str,
    dst: Path,
    max_bytes: int = 120 * 1024 * 1024,
    timeout_s: float = ARCHIVE_ITEM_TIMEOUT_S,
    *,
    deadline: float | None = None,
) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, dst.open("wb") as f:
        while True:
            if _deadline_exceeded(deadline):
                return False
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                return False
            f.write(chunk)
    return total > 1024


def fetch_archive_org_source(
    spec: SourceSpec,
    out_dir: Path,
    manifest_path: Path,
    *,
    max_clips: int,
    highpass_hz: float,
    seen_paths: set[str],
    existing_count: int,
    min_hf_ratio: float | None = None,
    per_source_timeout: float = 0.0,
) -> tuple[int, dict[str, int]]:
    """Fetch classic radio drama / noir / LibriVox dramatic readings via Archive.org JSON API."""
    added = 0
    rejects: dict[str, int] = {}
    need = max(0, max_clips - existing_count)
    if need <= 0:
        return 0, rejects

    deadline = _make_deadline(per_source_timeout)
    if _deadline_exceeded(deadline):
        rejects["source_timeout"] = 1
        return 0, rejects

    params = urllib.parse.urlencode(
        {
            "q": spec.archive_query,
            "fl[]": ["identifier", "title", "creator", "licenseurl"],
            "rows": 25,
            "page": 1,
            "output": "json",
        },
        doseq=True,
    )
    search_url = f"https://archive.org/advancedsearch.php?{params}"
    try:
        search_doc = _http_get_json(search_url, timeout_s=_effective_timeout(ARCHIVE_ITEM_TIMEOUT_S, deadline))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        print(f"[FETCH][WARN] Archive.org search failed for {spec.key}: {exc}", file=sys.stderr)
        return 0, {"network_error": 1}

    docs = search_doc.get("response", {}).get("docs", [])
    timed_out = False
    with tempfile.TemporaryDirectory(prefix=f"ursula_{spec.key}_") as td:
        tmp_dir = Path(td)
        for item in docs:
            if added >= need:
                break
            if _deadline_exceeded(deadline):
                timed_out = True
                break
            ident = str(item.get("identifier", "")).strip()
            if not ident:
                continue
            meta_url = f"https://archive.org/metadata/{urllib.parse.quote(ident)}"
            try:
                meta = _http_get_json(meta_url, timeout_s=_effective_timeout(ARCHIVE_ITEM_TIMEOUT_S, deadline))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                continue
            title = str(item.get("title") or ident)
            files = meta.get("files") or []
            audio_candidates = [
                fi
                for fi in files
                if isinstance(fi, dict)
                and Path(str(fi.get("name", ""))).suffix.lower() in {".mp3", ".ogg", ".flac", ".wav"}
                and not is_excluded_path(str(fi.get("name", "")))
            ]
            # Prefer smaller clean mono/drama tracks first to fill A100 quickly.
            audio_candidates.sort(key=lambda fi: int(fi.get("size") or 0))
            for fi in audio_candidates[:3]:
                if added >= need:
                    break
                if _deadline_exceeded(deadline):
                    timed_out = True
                    break
                name = str(fi["name"])
                dl_url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(name)}"
                local_src = tmp_dir / f"{sanitize_token(ident)}_{sanitize_token(Path(name).stem)}{Path(name).suffix.lower()}"
                try:
                    ok_dl = _http_download(
                        dl_url,
                        local_src,
                        timeout_s=_effective_timeout(ARCHIVE_ITEM_TIMEOUT_S, deadline),
                        deadline=deadline,
                    )
                except (urllib.error.URLError, TimeoutError, OSError):
                    continue
                if not ok_dl:
                    if _deadline_exceeded(deadline):
                        timed_out = True
                        break
                    continue
                native_sr = _probe_audio_native_sr_hz(local_src, default_sr=spec.default_native_sr_hz) or spec.default_native_sr_hz
                segs, rej = clean_and_segment_audio(
                    local_src,
                    out_dir / spec.key,
                    f"{spec.key}_{ident}_{Path(name).stem}",
                    acoustic_role=spec.acoustic_role,
                    highpass_hz=highpass_hz,
                    min_hf_ratio=min_hf_ratio,
                    max_segments=min(20, need - added),
                )
                for k, v in rej.items():
                    rejects[k] = rejects.get(k, 0) + v
                for seg in segs:
                    if seg["path"] in seen_paths:
                        continue
                    emotion, nvt = infer_emotion_and_nonverbals(title, name)
                    rec = build_manifest_record(
                        path=seg["path"],
                        speaker_id=f"{spec.key}_{sanitize_token(ident, 'show')}",
                        source_dataset=spec.key,
                        channel_tag=spec.channel_tag,
                        emotion=emotion,
                        nonverbal_tags=nvt,
                        text=f"{title} — {Path(name).stem}",
                        duration_s=seg["duration_s"],
                        snr_db=seg["snr_db"],
                        hf_ratio=seg["hf_ratio"],
                        native_sr_hz=native_sr,
                        license_tier=spec.license_tier,
                        acoustic_role=spec.acoustic_role,
                        split=assign_split(f"{spec.key}_{sanitize_token(ident, 'show')}"),
                    )
                    append_manifest_record(manifest_path, rec)
                    seen_paths.add(seg["path"])
                    added += 1
                    if added >= need:
                        break
            if timed_out:
                break
    if timed_out:
        rejects["source_timeout"] = rejects.get("source_timeout", 0) + 1
        print(
            f"[FETCH][WARN] Source {spec.key} hit --per-source-timeout={per_source_timeout:.1f}s; "
            f"stopping cleanly with +{added} segments.",
            file=sys.stderr,
        )
    return added, rejects


# ---------------------------------------------------------------------------
# Lazy Hugging Face Downloaders (zero third-party imports at module import time)
# ---------------------------------------------------------------------------
def _extract_hf_row_audio(audio_obj: Any, tmp_path: Path) -> bool:
    """Write a HF datasets audio dict/object to ``tmp_path`` for ffmpeg/VAD cleaning."""
    if isinstance(audio_obj, dict):
        raw_bytes = audio_obj.get("bytes")
        if raw_bytes:
            tmp_path.write_bytes(raw_bytes)
            return True
        src_p = audio_obj.get("path")
        if src_p and Path(src_p).is_file():
            shutil.copyfile(src_p, tmp_path)
            return True
        arr = audio_obj.get("array")
        sr = int(audio_obj.get("sampling_rate") or TARGET_SAMPLE_RATE)
        if arr is not None:
            try:
                import numpy as np  # type: ignore

                a = np.asarray(arr, dtype=np.float32)
                if a.ndim > 1:
                    a = a.mean(axis=-1 if a.shape[-1] <= 8 else 0)
                write_wav_pcm16(tmp_path, a.tolist(), sr)
                return True
            except Exception:
                return False
    return False


def _save_and_record_source_file(
    *,
    src_path: Path,
    out_dir: Path,
    manifest_path: Path,
    spec: SourceSpec,
    stem: str,
    speaker_id: str,
    text: str,
    highpass_hz: float,
    seen_paths: set[str],
    remaining: int,
    min_hf_ratio: float | None = None,
    native_sr_hz: int | None = None,
) -> tuple[int, dict[str, int]]:
    resolved_sr = (
        _coerce_positive_sr(native_sr_hz)
        or _probe_audio_native_sr_hz(src_path, default_sr=spec.default_native_sr_hz)
        or spec.default_native_sr_hz
    )
    segs, rejects = clean_and_segment_audio(
        src_path,
        out_dir / spec.key,
        stem,
        acoustic_role=spec.acoustic_role,
        highpass_hz=highpass_hz,
        min_hf_ratio=min_hf_ratio,
        max_segments=min(8, remaining),
    )
    added = 0
    is_multi_seg = len(segs) > 1
    for seg in segs:
        if seg["path"] in seen_paths:
            continue
        emotion, nvt = infer_emotion_and_nonverbals(text, stem)
        # Never copy a full-utterance transcript onto VAD sub-segments; clear so
        # `--transcribe-missing` fills accurate per-slice text instead of misaligning CTC.
        seg_text = "" if is_multi_seg else text
        rec = build_manifest_record(
            path=seg["path"],
            speaker_id=speaker_id,
            source_dataset=spec.key,
            channel_tag=spec.channel_tag,
            emotion=emotion,
            nonverbal_tags=nvt,
            text=seg_text,
            duration_s=seg["duration_s"],
            snr_db=seg["snr_db"],
            hf_ratio=seg["hf_ratio"],
            native_sr_hz=resolved_sr,
            license_tier=spec.license_tier,
            acoustic_role=spec.acoustic_role,
            split=assign_split(sanitize_token(speaker_id, "spk_unk")),
        )
        append_manifest_record(manifest_path, rec)
        seen_paths.add(seg["path"])
        added += 1
        if added >= remaining:
            break
    return added, rejects


def fetch_hf_datasets_source(
    spec: SourceSpec,
    out_dir: Path,
    manifest_path: Path,
    *,
    max_clips: int,
    highpass_hz: float,
    seen_paths: set[str],
    existing_count: int,
    min_hf_ratio: float | None = None,
    per_source_timeout: float = 0.0,
    max_clips_per_speaker: int = 0,
    existing_speaker_counts: dict[str, int] | None = None,
) -> tuple[int, dict[str, int]]:
    from datasets import Audio, load_dataset  # type: ignore

    need = max(0, max_clips - existing_count)
    if need <= 0:
        return 0, {}
    deadline = _make_deadline(per_source_timeout)
    added = 0
    rejects: dict[str, int] = {}
    if _deadline_exceeded(deadline):
        rejects["source_timeout"] = 1
        return 0, rejects
    repos = (spec.repo_id,) + spec.fallback_repos
    ds = None
    last_err: Exception | None = None
    for repo in repos:
        if _deadline_exceeded(deadline):
            rejects["source_timeout"] = 1
            return 0, rejects
        try:
            kwargs: dict[str, Any] = {"split": spec.split_hint, "streaming": True}
            if spec.config:
                ds = load_dataset(repo, spec.config, **kwargs)
            else:
                ds = load_dataset(repo, **kwargs)
            break
        except Exception as exc:
            last_err = exc
            # Fallback to default train split if specialized split name unavailable.
            try:
                if spec.config:
                    ds = load_dataset(repo, spec.config, split="train", streaming=True)
                else:
                    ds = load_dataset(repo, split="train", streaming=True)
                break
            except Exception as exc2:
                last_err = exc2
    if ds is None:
        print(f"[FETCH][WARN] Could not load {spec.key} ({spec.repo_id}): {last_err}", file=sys.stderr)
        return 0, {"hf_load_failed": 1}

    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception:
        pass

    timed_out = False
    spk_counts: dict[str, int] = dict(existing_speaker_counts or {})
    spk_cap = max(0, int(max_clips_per_speaker))
    with tempfile.TemporaryDirectory(prefix=f"ursula_{spec.key}_") as td:
        tmp_dir = Path(td)
        for idx, row in enumerate(ds):
            if added >= need:
                break
            if _deadline_exceeded(deadline):
                timed_out = True
                break
            if not isinstance(row, dict):
                continue
            spk = str(row.get("speaker_id") or row.get("speaker") or row.get("actor") or f"{spec.key}_spk")
            full_spk = sanitize_token(f"{spec.key}_{spk}", f"{spec.key}_spk")
            rem = need - added
            if spk_cap > 0:
                spk_rem = spk_cap - spk_counts.get(full_spk, 0)
                if spk_rem <= 0:
                    rejects["speaker_cap"] = rejects.get("speaker_cap", 0) + 1
                    continue
                rem = min(rem, spk_rem)
            audio_obj = row.get("audio") or row.get("wav") or row.get("file")
            if not audio_obj:
                continue
            ext = ".wav"
            if isinstance(audio_obj, dict) and audio_obj.get("path"):
                cand_ext = Path(str(audio_obj["path"])).suffix.lower()
                if cand_ext in _AUDIO_EXTS:
                    ext = cand_ext
            tmp_src = tmp_dir / f"row_{idx:06d}{ext}"
            if not _extract_hf_row_audio(audio_obj, tmp_src):
                rejects["missing_audio"] = rejects.get("missing_audio", 0) + 1
                continue
            row_sr = _coerce_positive_sr(audio_obj.get("sampling_rate")) if isinstance(audio_obj, dict) else None
            text = _extract_row_text(row)
            n_add, rej = _save_and_record_source_file(
                src_path=tmp_src,
                out_dir=out_dir,
                manifest_path=manifest_path,
                spec=spec,
                stem=f"{spec.key}_{sanitize_token(spk)}_{idx:06d}",
                speaker_id=full_spk,
                text=text,
                highpass_hz=highpass_hz,
                seen_paths=seen_paths,
                remaining=rem,
                min_hf_ratio=min_hf_ratio,
                native_sr_hz=row_sr,
            )
            added += n_add
            if n_add > 0:
                spk_counts[full_spk] = spk_counts.get(full_spk, 0) + n_add
            for k, v in rej.items():
                rejects[k] = rejects.get(k, 0) + v
    if timed_out:
        rejects["source_timeout"] = rejects.get("source_timeout", 0) + 1
        print(
            f"[FETCH][WARN] Source {spec.key} hit --per-source-timeout={per_source_timeout:.1f}s; "
            f"stopping cleanly with +{added} segments.",
            file=sys.stderr,
        )
    return added, rejects


def fetch_hf_tar_source(
    spec: SourceSpec,
    out_dir: Path,
    manifest_path: Path,
    *,
    max_clips: int,
    highpass_hz: float,
    seen_paths: set[str],
    existing_count: int,
    min_hf_ratio: float | None = None,
    per_source_timeout: float = 0.0,
) -> tuple[int, dict[str, int]]:
    """Download selected emotion ``.tar`` / ``.tar.gz`` shards from Hugging Face."""
    from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore

    need = max(0, max_clips - existing_count)
    if need <= 0:
        return 0, {}
    deadline = _make_deadline(per_source_timeout)
    added = 0
    rejects: dict[str, int] = {}
    if _deadline_exceeded(deadline):
        rejects["source_timeout"] = 1
        return 0, rejects
    try:
        files = list_repo_files(spec.repo_id, repo_type="dataset")
    except Exception as exc:
        print(f"[FETCH][WARN] list_repo_files failed for {spec.repo_id}: {exc}", file=sys.stderr)
        return 0, {"hf_list_failed": 1}

    tar_files = [
        f
        for f in files
        if f.lower().endswith((".tar", ".tar.gz", ".tgz"))
        and not is_excluded_path(f)
        and any(kw in f.lower() for kw in EMOTION_TAR_KEYWORDS)
    ]
    if not tar_files:
        tar_files = [f for f in files if f.lower().endswith((".tar", ".tar.gz", ".tgz")) and not is_excluded_path(f)]

    timed_out = False
    with tempfile.TemporaryDirectory(prefix=f"ursula_{spec.key}_") as td:
        tmp_dir = Path(td)
        for tar_rel in tar_files[:8]:
            if added >= need:
                break
            if _deadline_exceeded(deadline):
                timed_out = True
                break
            try:
                tar_path = Path(hf_hub_download(repo_id=spec.repo_id, filename=tar_rel, repo_type="dataset"))
            except Exception:
                rejects["tar_download_failed"] = rejects.get("tar_download_failed", 0) + 1
                continue
            try:
                with tarfile.open(tar_path, "r:*") as tf:
                    members = [m for m in tf.getmembers() if m.isfile() and Path(m.name).suffix.lower() in _AUDIO_EXTS]
                    for mi, member in enumerate(members):
                        if added >= need:
                            break
                        if _deadline_exceeded(deadline):
                            timed_out = True
                            break
                        if is_excluded_path(member.name):
                            continue
                        extracted = tf.extractfile(member)
                        if extracted is None:
                            continue
                        tmp_src = tmp_dir / f"t_{mi:05d}{Path(member.name).suffix.lower()}"
                        tmp_src.write_bytes(extracted.read())
                        n_add, rej = _save_and_record_source_file(
                            src_path=tmp_src,
                            out_dir=out_dir,
                            manifest_path=manifest_path,
                            spec=spec,
                            stem=f"{spec.key}_{Path(tar_rel).stem}_{Path(member.name).stem}",
                            speaker_id=f"{spec.key}_{Path(tar_rel).stem}",
                            text=Path(member.name).stem.replace("_", " "),
                            highpass_hz=highpass_hz,
                            seen_paths=seen_paths,
                            remaining=need - added,
                            min_hf_ratio=min_hf_ratio,
                        )
                        added += n_add
                        for k, v in rej.items():
                            rejects[k] = rejects.get(k, 0) + v
            except tarfile.TarError:
                rejects["tar_corrupt"] = rejects.get("tar_corrupt", 0) + 1
            if timed_out:
                break
    if timed_out:
        rejects["source_timeout"] = rejects.get("source_timeout", 0) + 1
        print(
            f"[FETCH][WARN] Source {spec.key} hit --per-source-timeout={per_source_timeout:.1f}s; "
            f"stopping cleanly with +{added} segments.",
            file=sys.stderr,
        )
    return added, rejects


def fetch_hf_zip_source(
    spec: SourceSpec,
    out_dir: Path,
    manifest_path: Path,
    *,
    max_clips: int,
    highpass_hz: float,
    seen_paths: set[str],
    existing_count: int,
    min_hf_ratio: float | None = None,
    per_source_timeout: float = 0.0,
) -> tuple[int, dict[str, int]]:
    """Download ``.zip`` archives from Hugging Face and safely extract audio members."""
    from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore

    need = max(0, max_clips - existing_count)
    if need <= 0:
        return 0, {}
    deadline = _make_deadline(per_source_timeout)
    added = 0
    rejects: dict[str, int] = {}
    if _deadline_exceeded(deadline):
        rejects["source_timeout"] = 1
        return 0, rejects

    repos = (spec.repo_id,) + spec.fallback_repos
    chosen_repo = None
    files: list[str] = []
    for repo in repos:
        if _deadline_exceeded(deadline):
            rejects["source_timeout"] = 1
            return 0, rejects
        try:
            files = list_repo_files(repo, repo_type="dataset")
            chosen_repo = repo
            break
        except Exception:
            continue
    if chosen_repo is None:
        print(f"[FETCH][WARN] Could not list files for {spec.key} ({spec.repo_id})", file=sys.stderr)
        return 0, {"hf_list_failed": 1}

    filt = (spec.subdir_filter or "").lower()
    zip_files = [
        f
        for f in files
        if f.lower().endswith(".zip")
        and not is_excluded_path(f)
        and (not filt or filt in f.lower())
    ]

    timed_out = False
    with tempfile.TemporaryDirectory(prefix=f"ursula_{spec.key}_") as td:
        tmp_dir = Path(td)
        for zip_rel in zip_files[:4]:
            if added >= need:
                break
            if _deadline_exceeded(deadline):
                timed_out = True
                break
            try:
                zip_path = Path(hf_hub_download(repo_id=chosen_repo, filename=zip_rel, repo_type="dataset"))
            except Exception:
                rejects["zip_download_failed"] = rejects.get("zip_download_failed", 0) + 1
                continue
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for mi, info in enumerate(zf.infolist()):
                        if added >= need:
                            break
                        if _deadline_exceeded(deadline):
                            timed_out = True
                            break
                        safe, reason = is_safe_zip_member(info)
                        if not safe:
                            if reason not in ("dir", "non_audio"):
                                rejects[reason] = rejects.get(reason, 0) + 1
                            continue
                        norm_name = info.filename.replace("\\", "/")
                        ext = Path(norm_name).suffix.lower()
                        # Never join archive member paths onto disk — extract strictly to a flat temp name.
                        tmp_src = tmp_dir / f"z_{mi:05d}{ext}"
                        with zf.open(info, "r") as src_f, tmp_src.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                        spk_hint = Path(norm_name).parent.name or Path(zip_rel).stem
                        n_add, rej = _save_and_record_source_file(
                            src_path=tmp_src,
                            out_dir=out_dir,
                            manifest_path=manifest_path,
                            spec=spec,
                            stem=f"{spec.key}_{sanitize_token(Path(zip_rel).stem)}_{sanitize_token(Path(norm_name).stem)}_{mi:05d}",
                            speaker_id=f"{spec.key}_{spk_hint}",
                            text=Path(norm_name).stem.replace("_", " "),
                            highpass_hz=highpass_hz,
                            seen_paths=seen_paths,
                            remaining=need - added,
                            min_hf_ratio=min_hf_ratio,
                        )
                        added += n_add
                        for k, v in rej.items():
                            rejects[k] = rejects.get(k, 0) + v
            except (zipfile.BadZipFile, OSError):
                rejects["zip_corrupt"] = rejects.get("zip_corrupt", 0) + 1
            if timed_out:
                break
    if timed_out:
        rejects["source_timeout"] = rejects.get("source_timeout", 0) + 1
        print(
            f"[FETCH][WARN] Source {spec.key} hit --per-source-timeout={per_source_timeout:.1f}s; "
            f"stopping cleanly with +{added} segments.",
            file=sys.stderr,
        )
    return added, rejects


def fetch_hf_repo_files_source(
    spec: SourceSpec,
    out_dir: Path,
    manifest_path: Path,
    *,
    max_clips: int,
    highpass_hz: float,
    seen_paths: set[str],
    existing_count: int,
    min_hf_ratio: float | None = None,
    per_source_timeout: float = 0.0,
    max_clips_per_speaker: int = 0,
    existing_speaker_counts: dict[str, int] | None = None,
) -> tuple[int, dict[str, int]]:
    """Fetch individual audio files matching ``subdir_filter`` from a HF dataset repo."""
    from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore

    need = max(0, max_clips - existing_count)
    if need <= 0:
        return 0, {}
    deadline = _make_deadline(per_source_timeout)
    added = 0
    rejects: dict[str, int] = {}
    if _deadline_exceeded(deadline):
        rejects["source_timeout"] = 1
        return 0, rejects
    repos = (spec.repo_id,) + spec.fallback_repos
    chosen_repo = None
    files: list[str] = []
    for repo in repos:
        if _deadline_exceeded(deadline):
            rejects["source_timeout"] = 1
            return 0, rejects
        try:
            files = list_repo_files(repo, repo_type="dataset")
            chosen_repo = repo
            break
        except Exception:
            continue
    if chosen_repo is None:
        print(f"[FETCH][WARN] Could not list files for {spec.key} ({spec.repo_id})", file=sys.stderr)
        return 0, {"hf_list_failed": 1}

    filt = (spec.subdir_filter or "").lower()
    candidates = interleave_by_speaker(
        [
            f
            for f in files
            if Path(f).suffix.lower() in _AUDIO_EXTS
            and not is_excluded_path(f)
            and (not filt or filt in f.lower())
        ],
        lambda rel: Path(rel).parent.name or spec.key,
    )
    timed_out = False
    spk_counts: dict[str, int] = dict(existing_speaker_counts or {})
    spk_cap = max(0, int(max_clips_per_speaker))
    for idx, rel in enumerate(candidates):
        if added >= need:
            break
        if _deadline_exceeded(deadline):
            timed_out = True
            break
        spk_hint = Path(rel).parent.name or spec.key
        full_spk = sanitize_token(f"{spec.key}_{spk_hint}", f"{spec.key}_spk")
        rem = need - added
        if spk_cap > 0:
            spk_rem = spk_cap - spk_counts.get(full_spk, 0)
            if spk_rem <= 0:
                rejects["speaker_cap"] = rejects.get("speaker_cap", 0) + 1
                continue
            rem = min(rem, spk_rem)
        try:
            local = Path(hf_hub_download(repo_id=chosen_repo, filename=rel, repo_type="dataset"))
        except Exception:
            rejects["file_download_failed"] = rejects.get("file_download_failed", 0) + 1
            continue
        n_add, rej = _save_and_record_source_file(
            src_path=local,
            out_dir=out_dir,
            manifest_path=manifest_path,
            spec=spec,
            stem=f"{spec.key}_{sanitize_token(spk_hint)}_{idx:05d}",
            speaker_id=full_spk,
            text=Path(rel).stem.replace("_", " "),
            highpass_hz=highpass_hz,
            seen_paths=seen_paths,
            remaining=rem,
            min_hf_ratio=min_hf_ratio,
        )
        added += n_add
        if n_add > 0:
            spk_counts[full_spk] = spk_counts.get(full_spk, 0) + n_add
        for k, v in rej.items():
            rejects[k] = rejects.get(k, 0) + v
    if timed_out:
        rejects["source_timeout"] = rejects.get("source_timeout", 0) + 1
        print(
            f"[FETCH][WARN] Source {spec.key} hit --per-source-timeout={per_source_timeout:.1f}s; "
            f"stopping cleanly with +{added} segments.",
            file=sys.stderr,
        )
    return added, rejects


# ---------------------------------------------------------------------------
# Lazy Whisper Transcription Pass (fills empty/numeric/placeholder transcripts)
# ---------------------------------------------------------------------------
def _load_whisper_transcriber(model_name: str) -> tuple[str | None, Callable[[str], str] | None]:
    """Lazy-load ``faster_whisper`` or ``transformers`` Whisper ASR pipeline.

    Returns ``(backend_name, transcribe_fn)``, or ``(None, None)`` with a clear
    warning if neither library is installed.
    """
    english_only = model_name.endswith(".en")
    cuda_available = False
    try:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False

    try:
        from faster_whisper import WhisperModel  # type: ignore

        device = "cuda" if cuda_available else "cpu"
        compute_type = "float16" if cuda_available else "int8"
        try:
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
        except Exception:
            model = WhisperModel(model_name, device="cpu", compute_type="int8")

        def _tx_faster(audio_path: str) -> str:
            kwargs: dict[str, Any] = {"beam_size": 1, "vad_filter": False}
            if english_only:
                kwargs["language"] = "en"
            segments, _info = model.transcribe(audio_path, **kwargs)
            return " ".join(str(seg.text or "").strip() for seg in segments if str(seg.text or "").strip())

        return "faster_whisper", _tx_faster
    except ImportError:
        pass
    except Exception as exc:
        print(f"[WHISPER][WARN] faster_whisper failed to load ({model_name}): {exc}", file=sys.stderr)

    try:
        from transformers import pipeline  # type: ignore

        hf_model = model_name if "/" in model_name else f"openai/whisper-{model_name}"
        device_idx = 0 if cuda_available else -1
        pipe = pipeline("automatic-speech-recognition", model=hf_model, device=device_idx)

        def _tx_transformers(audio_path: str) -> str:
            out = pipe(audio_path)
            if isinstance(out, dict):
                return " ".join(str(out.get("text") or "").split())
            return " ".join(str(out or "").split())

        return "transformers", _tx_transformers
    except ImportError:
        pass
    except Exception as exc:
        print(f"[WHISPER][WARN] transformers ASR pipeline failed to load ({model_name}): {exc}", file=sys.stderr)

    print(
        "[WHISPER][WARN] Neither faster_whisper nor transformers is installed; "
        "skipping --transcribe-missing pass. Install one with: pip install faster-whisper",
        file=sys.stderr,
    )
    return None, None


def transcribe_missing_manifest(
    manifest_path: str | Path,
    *,
    model_name: str = "small.en",
    transcriber: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Fill missing/numeric/placeholder transcripts in a manifest JSONL with Whisper."""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        print(f"[WHISPER][WARN] Manifest not found: {mpath}", file=sys.stderr)
        return {"backend": None, "model": model_name, "needed": 0, "updated": 0, "skipped_missing": 0, "failed": 0}

    records: list[dict[str, Any]] = []
    for raw in mpath.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            records.append(rec)

    pending_indices = [
        i
        for i, rec in enumerate(records)
        if needs_whisper_transcript(
            str(rec.get("text", "")),
            str(rec.get("source_dataset", "")),
            transcript_source=str(rec.get("transcript_source", "")),
        )
    ]
    if not pending_indices:
        print(f"[WHISPER] No rows require transcription in {mpath} ({len(records)} rows checked).")
        return {"backend": None, "model": model_name, "needed": 0, "updated": 0, "skipped_missing": 0, "failed": 0}

    if transcriber is not None:
        backend, tx_fn = "injected", transcriber
    else:
        backend, tx_fn = _load_whisper_transcriber(model_name)
    if tx_fn is None:
        return {
            "backend": None,
            "model": model_name,
            "needed": len(pending_indices),
            "updated": 0,
            "skipped_missing": 0,
            "failed": 0,
        }

    updated = 0
    skipped_missing = 0
    failed = 0
    for idx in pending_indices:
        rec = records[idx]
        audio_path = str(rec.get("path", ""))
        if not audio_path or not Path(audio_path).is_file():
            skipped_missing += 1
            continue
        try:
            tx = " ".join(str(tx_fn(audio_path) or "").split())
        except Exception:
            failed += 1
            continue
        if not tx:
            failed += 1
            continue
        rec["text"] = tx
        rec["transcript_source"] = "whisper"
        emo, nvt = infer_emotion_and_nonverbals(tx, audio_path)
        if str(rec.get("emotion", "neutral")) == "neutral" and emo != "neutral":
            rec["emotion"] = emo
        if nvt:
            existing_tags = list(rec.get("nonverbal_tags") or [])
            for tag in nvt:
                if tag not in existing_tags:
                    existing_tags.append(tag)
            rec["nonverbal_tags"] = existing_tags
        updated += 1

    if updated > 0:
        tmp = mpath.with_suffix(mpath.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(mpath)

    print(
        f"[WHISPER] backend={backend} model={model_name} needed={len(pending_indices)} "
        f"updated={updated} skipped_missing={skipped_missing} failed={failed}"
    )
    return {
        "backend": backend,
        "model": model_name,
        "needed": len(pending_indices),
        "updated": updated,
        "skipped_missing": skipped_missing,
        "failed": failed,
    }


# ---------------------------------------------------------------------------
# Planning & Public-Only Guard
# ---------------------------------------------------------------------------
def resolve_selected_sources(
    *,
    sources_csv: str = "",
    skip_archive: bool = False,
    public_only: bool = False,
) -> tuple[list[SourceSpec], list[str]]:
    """Resolve active SourceSpecs and enforce ``--public-only`` firewall."""
    skipped_notes: list[str] = []
    explicit = bool(sources_csv.strip())
    if explicit:
        keys = [k.strip() for k in sources_csv.split(",") if k.strip()]
        unknown = [k for k in keys if k not in SOURCE_REGISTRY]
        if unknown:
            raise ValueError(f"Unknown source(s): {', '.join(unknown)}")
        specs = [SOURCE_REGISTRY[k] for k in keys]
    else:
        specs = list(SOURCE_REGISTRY.values())

    selected: list[SourceSpec] = []
    for spec in specs:
        if skip_archive and spec.backend == "archive_org":
            skipped_notes.append(f"skip-archive: {spec.key}")
            continue
        if public_only and spec.license_tier != "PUBLIC_OK":
            if explicit:
                raise PermissionError(
                    f"REFUSED: --public-only forbids RESEARCH_LOCAL_ONLY source '{spec.key}' ({spec.repo_id})"
                )
            skipped_notes.append(f"public-only refused: {spec.key} ({spec.license_tier})")
            continue
        selected.append(spec)
    return selected, skipped_notes


# ---------------------------------------------------------------------------
# Offline Synthetic Self-Test (VAD + Acoustic Firewall + Schema Verification)
# ---------------------------------------------------------------------------
def _synth_speech_like_signal(
    sr: int,
    utterances: Sequence[tuple[float, float]],
    total_s: float,
    *,
    amp: float = 0.35,
    noise_amp: float = 0.002,
    hum_amp: float = 0.0,
    hf_amp: float = 0.06,
) -> list[float]:
    """Deterministic speech-like harmonic+sibilant bursts with silence gaps."""
    n = int(round(total_s * sr))
    out = [0.0] * n
    # Simple deterministic LCG noise for broadband sibilants / quiet noise floor.
    seed = 123456789
    def _rand_sym() -> float:
        nonlocal seed
        seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
        return (seed / 2147483648.0) - 1.0

    for i in range(n):
        t = i / float(sr)
        val = noise_amp * _rand_sym()
        if hum_amp > 0.0:
            val += hum_amp * math.sin(2.0 * math.pi * 60.0 * t)
        for u0, u1 in utterances:
            if u0 <= t < u1:
                env = 0.5 - 0.5 * math.cos(2.0 * math.pi * min(1.0, (t - u0) / 0.05) * 0.5)
                if t > u1 - 0.05:
                    env = 0.5 - 0.5 * math.cos(2.0 * math.pi * max(0.0, (u1 - t) / 0.05) * 0.5)
                # Modulate syllables at ~4 Hz so frame dynamics mimic real speech.
                syll = 0.35 + 0.65 * abs(math.sin(2.0 * math.pi * 2.5 * (t - u0)))
                f0 = 180.0 + 35.0 * math.sin(2.0 * math.pi * 1.2 * t)
                harm = (
                    0.55 * math.sin(2.0 * math.pi * f0 * t)
                    + 0.30 * math.sin(2.0 * math.pi * 2.0 * f0 * t)
                    + 0.15 * math.sin(2.0 * math.pi * 5.0 * f0 * t)
                    + hf_amp * math.sin(2.0 * math.pi * 6200.0 * t)
                )
                val += amp * env * syll * harm
                break
        out[i] = max(-1.0, min(1.0, val))
    return out


def run_self_test() -> int:
    """Run offline synthetic VAD, firewall, hum-filter, and JSONL schema verification."""
    with tempfile.TemporaryDirectory(prefix="ursula_fetch_selftest_") as td:
        root = Path(td)
        clean_dir = root / "raw_wavs_clean"
        acting_dir = root / "raw_wavs_acting"
        manifest = root / "speech_manifest.jsonl"

        # 1. Good 11 s dialogue with two distinct speech bursts (must split into 2 segments).
        good_wav = root / "good_radio.wav"
        sig_good = _synth_speech_like_signal(
            TARGET_SAMPLE_RATE,
            [(0.5, 3.8), (5.0, 8.6)],
            total_s=9.5,
            amp=0.45,
            noise_amp=0.001,
            hum_amp=0.04,
            hf_amp=0.12,
        )
        write_wav_pcm16(good_wav, sig_good, TARGET_SAMPLE_RATE)
        segs_good, _rej = clean_and_segment_audio(
            good_wav,
            clean_dir / "selftest",
            "selftest_good",
            acoustic_role="clean",
            highpass_hz=65.0,
            prefer_ffmpeg=False,
        )
        assert len(segs_good) == 2, f"Expected 2 VAD segments, got {len(segs_good)}"
        for seg in segs_good:
            rec = build_manifest_record(
                path=seg["path"],
                speaker_id="spk_01",
                source_dataset="selftest",
                channel_tag="studio",
                emotion="neutral",
                nonverbal_tags=[],
                text="Self test dialogue line.",
                duration_s=seg["duration_s"],
                snr_db=seg["snr_db"],
                hf_ratio=seg["hf_ratio"],
                license_tier="PUBLIC_OK",
                acoustic_role="clean",
                split=assign_split(seg["path"]),
            )
            errs = validate_manifest_record(rec)
            assert not errs, f"Manifest schema validation failed: {errs}"
            append_manifest_record(manifest, rec)

        # 2. Clipped audio must be rejected.
        clip_wav = root / "clipped.wav"
        write_wav_pcm16(clip_wav, [1.0 if (i % 40) < 20 else -1.0 for i in range(TARGET_SAMPLE_RATE * 3)], TARGET_SAMPLE_RATE)
        segs_clip, rej_clip = clean_and_segment_audio(clip_wav, acting_dir, "clipped", acoustic_role="acting", prefer_ffmpeg=False)
        assert not segs_clip, f"Clipped audio should be rejected, got {segs_clip}"
        assert "clipped" in rej_clip, f"Expected clipped reject reason, got {rej_clip}"

        # 3. Silent audio must be rejected.
        sil_wav = root / "silent.wav"
        write_wav_pcm16(sil_wav, [0.001 * math.sin(i * 0.1) for i in range(TARGET_SAMPLE_RATE * 3)], TARGET_SAMPLE_RATE)
        segs_sil, rej_sil = clean_and_segment_audio(sil_wav, acting_dir, "silent", acoustic_role="acting", prefer_ffmpeg=False)
        assert not segs_sil, f"Silent audio should be rejected, got {segs_sil}"
        assert "silent" in rej_sil, f"Expected silent reject reason, got {rej_sil}"

        # 4. Constant music/noise bed (low SNR dynamic range) must be rejected.
        bed_wav = root / "music_bed.wav"
        sig_bed = [0.22 * math.sin(2.0 * math.pi * 220.0 * i / TARGET_SAMPLE_RATE) + 0.15 * math.sin(2.0 * math.pi * 554.0 * i / TARGET_SAMPLE_RATE) for i in range(TARGET_SAMPLE_RATE * 4)]
        write_wav_pcm16(bed_wav, sig_bed, TARGET_SAMPLE_RATE)
        segs_bed, _rej_bed = clean_and_segment_audio(bed_wav, acting_dir, "music_bed", acoustic_role="acting", prefer_ffmpeg=False)
        assert not segs_bed, f"Constant music bed should be rejected, got {segs_bed}"

        # 5. Held-out `-fresh-` file must be rejected by firewall.
        fresh_wav = root / "actor-fresh-holdout.wav"
        write_wav_pcm16(fresh_wav, sig_good, TARGET_SAMPLE_RATE)
        segs_fresh, rej_fresh = clean_and_segment_audio(fresh_wav, acting_dir, "fresh", acoustic_role="acting", prefer_ffmpeg=False)
        assert not segs_fresh and rej_fresh.get("excluded_path") == 1

        # 6. Verify manifest lines parse & match contract.
        lines = manifest.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        print(f"[SELF-TEST] PASS: 2 clean segments exported, clipped/silent/music_bed/fresh rejected, manifest={len(lines)} lines")
    return 0


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Fetch and acoustically clean cinema, acting, radio drama, and studio speech corpora for Ursula.",
    )
    ap.add_argument("--out-root", type=Path, default=Path("/content/ursula_matrix"), help="Output root directory")
    ap.add_argument("--profile", choices=("quick", "cinema", "full"), default="cinema", help="Harvest budget profile")
    ap.add_argument("--max-clips-per-source", type=int, default=0, help="Override per-source clip cap (>0)")
    ap.add_argument(
        "--max-clips-per-speaker",
        type=int,
        default=-1,
        help="Cap clips per speaker (0 = unlimited; default: 12 quick, 20 cinema, 0 full)",
    )
    ap.add_argument("--sources", type=str, default="", help="Optional comma-separated subset of source keys")
    ap.add_argument("--skip-archive", action="store_true", help="Skip Archive.org classic radio/noir/LibriVox pulls")
    ap.add_argument("--public-only", action="store_true", help="Refuse RESEARCH_LOCAL_ONLY sources strictly")
    ap.add_argument("--no-highpass", action="store_true", help="Disable 65 Hz high-pass hum filter on cinema/radio")
    ap.add_argument("--min-hf-ratio", type=float, default=-1.0, help="Override minimum 4-20 kHz HF energy ratio (>=0)")
    ap.add_argument(
        "--per-source-timeout",
        type=float,
        default=0.0,
        help="Optional per-source wall-clock deadline in seconds (0 = unlimited)",
    )
    ap.add_argument(
        "--whisper-model",
        type=str,
        default="small.en",
        help="Whisper model name for --transcribe-missing (e.g. small.en, base.en, openai/whisper-small.en)",
    )
    ap.add_argument(
        "--transcribe-missing",
        action="store_true",
        help="Fill empty, numeric-only, or placeholder transcripts via lazy Whisper pass",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional explicit manifest JSONL path (with --transcribe-missing, runs transcription pass only)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print planned corpus firewall & caps; zero downloads")
    ap.add_argument("--self-test", action="store_true", help="Run offline synthetic VAD & acoustic firewall test")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.transcribe_missing and args.manifest is not None and not args.dry_run:
        transcribe_missing_manifest(args.manifest.resolve(), model_name=args.whisper_model)
        return 0

    try:
        selected, skipped = resolve_selected_sources(
            sources_csv=args.sources,
            skip_archive=args.skip_archive,
            public_only=args.public_only,
        )
    except PermissionError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"[FETCH] ERROR: {exc}", file=sys.stderr)
        return 2

    out_root = args.out_root.resolve()
    clean_dir = out_root / "raw_wavs_clean"
    acting_dir = out_root / "raw_wavs_acting"
    manifest_path = args.manifest.resolve() if args.manifest is not None else out_root / "speech_manifest.jsonl"
    min_hf_override = args.min_hf_ratio if args.min_hf_ratio >= 0.0 else None
    max_per_speaker = resolve_max_clips_per_speaker(args.profile, args.max_clips_per_speaker)

    plan = [s.to_plan_dict(args.profile, args.max_clips_per_source) for s in selected]
    if args.dry_run:
        print(f"[FETCH][DRY-RUN] Profile: {args.profile} — {PROFILE_BUDGET_LABEL[args.profile]}")
        print(f"[FETCH][DRY-RUN] Out root: {out_root}")
        print(f"[FETCH][DRY-RUN] Clean firewall dir (C2 VOXVOC03-UNI): {clean_dir}")
        print(f"[FETCH][DRY-RUN] Acting firewall dir (C1/C3 cinema/radio/acting): {acting_dir}")
        print(f"[FETCH][DRY-RUN] Manifest JSONL: {manifest_path}")
        print(f"[FETCH][DRY-RUN] Public-only guard: {'ENABLED' if args.public_only else 'disabled'}")
        print(f"[FETCH][DRY-RUN] Max clips per speaker: {max_per_speaker if max_per_speaker > 0 else 'unlimited'}")
        print(f"[FETCH][DRY-RUN] Skip Archive.org: {'YES' if args.skip_archive else 'no'}")
        print(
            f"[FETCH][DRY-RUN] Per-source timeout: "
            f"{f'{args.per_source_timeout:.1f}s' if args.per_source_timeout > 0 else 'unlimited'}"
        )
        print(
            f"[FETCH][DRY-RUN] Whisper transcribe-missing: "
            f"{f'ENABLED (model={args.whisper_model})' if args.transcribe_missing else 'disabled'}"
        )
        print(f"[FETCH][DRY-RUN] Excluded substrings: {', '.join(EXCLUDE_SUBSTRINGS)}")
        print(f"[FETCH][DRY-RUN] Acoustic floors: clean>={MIN_SNR_CLEAN_DB:.1f}dB, acting>={MIN_SNR_ACTING_DB:.1f}dB, clip<={MAX_CLIP_RATIO}, rms>={MIN_RMS}, seg={MIN_SEG_S}-{MAX_SEG_S}s")
        for note in skipped:
            print(f"  [SKIP] {note}")
        print(json.dumps({"profile": args.profile, "sources": plan}, indent=2))
        return 0

    clean_dir.mkdir(parents=True, exist_ok=True)
    acting_dir.mkdir(parents=True, exist_ok=True)
    seen_paths, counts_by_source = load_existing_manifest(manifest_path)
    counts_by_speaker = load_existing_speaker_counts(manifest_path)

    total_added = 0
    for spec in selected:
        cap = args.max_clips_per_source if args.max_clips_per_source > 0 else spec.cap_for_profile(args.profile)
        existing = counts_by_source.get(spec.key, 0)
        target_dir = clean_dir if spec.acoustic_role == "clean" else acting_dir
        hp_hz = 0.0 if args.no_highpass else spec.highpass_hz
        print(
            f"[FETCH] Source={spec.key} role={spec.acoustic_role} -> {target_dir.name}/ "
            f"(existing={existing}, cap={cap}, per_spk={max_per_speaker if max_per_speaker > 0 else 'all'}, "
            f"license={spec.license_tier}, hp={hp_hz:.0f}Hz)"
        )
        if existing >= cap:
            print(f"[FETCH]   Resume skip: already have {existing}/{cap}")
            continue
        if spec.backend == "archive_org":
            added, rej = fetch_archive_org_source(
                spec,
                target_dir,
                manifest_path,
                max_clips=cap,
                highpass_hz=hp_hz,
                seen_paths=seen_paths,
                existing_count=existing,
                min_hf_ratio=min_hf_override,
                per_source_timeout=args.per_source_timeout,
            )
        elif spec.backend == "hf_datasets":
            added, rej = fetch_hf_datasets_source(
                spec,
                target_dir,
                manifest_path,
                max_clips=cap,
                highpass_hz=hp_hz,
                seen_paths=seen_paths,
                existing_count=existing,
                min_hf_ratio=min_hf_override,
                per_source_timeout=args.per_source_timeout,
                max_clips_per_speaker=max_per_speaker,
                existing_speaker_counts=counts_by_speaker,
            )
        elif spec.backend == "hf_tar":
            added, rej = fetch_hf_tar_source(
                spec,
                target_dir,
                manifest_path,
                max_clips=cap,
                highpass_hz=hp_hz,
                seen_paths=seen_paths,
                existing_count=existing,
                min_hf_ratio=min_hf_override,
                per_source_timeout=args.per_source_timeout,
            )
        elif spec.backend == "hf_zip":
            added, rej = fetch_hf_zip_source(
                spec,
                target_dir,
                manifest_path,
                max_clips=cap,
                highpass_hz=hp_hz,
                seen_paths=seen_paths,
                existing_count=existing,
                min_hf_ratio=min_hf_override,
                per_source_timeout=args.per_source_timeout,
            )
        elif spec.backend == "hf_repo_files":
            added, rej = fetch_hf_repo_files_source(
                spec,
                target_dir,
                manifest_path,
                max_clips=cap,
                highpass_hz=hp_hz,
                seen_paths=seen_paths,
                existing_count=existing,
                min_hf_ratio=min_hf_override,
                per_source_timeout=args.per_source_timeout,
                max_clips_per_speaker=max_per_speaker,
                existing_speaker_counts=counts_by_speaker,
            )
        else:
            added, rej = 0, {"unknown_backend": 1}
        total_added += added
        print(f"[FETCH]   Done {spec.key}: +{added} segments (rejects={rej})")

    if args.transcribe_missing:
        transcribe_missing_manifest(manifest_path, model_name=args.whisper_model)

    print(f"[FETCH] COMPLETE: +{total_added} new segments, manifest={manifest_path}", flush=True)
    # Streaming HF/pyarrow threads can hang interpreter shutdown after all rows
    # and manifest writes are complete. Flush stdio and exit immediately.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
