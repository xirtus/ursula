#!/usr/bin/env python3
"""Ursula Voice Matrix corpus registry, hygiene guards, and WebDataset packer.

Implements the frozen contract in:
    docs/megawaves/ursula-voice-matrix-data-colab/SHARD_SCHEMA.json

Runtime uses Python 3 stdlib only by default; optional numpy/scipy/datasets/
internetarchive packages are never required for schema validation, local WAV
normalization (linear resampler fallback), WebDataset .tar packing, or manifest
verification.
"""

from __future__ import annotations

import argparse
import array
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import stat
import struct
import sys
import tarfile
from typing import Any, Iterable, Sequence
import wave

SCHEMA_VERSION = "ursula.voice_matrix.shard/1.0"
CANONICAL_SAMPLE_RATE = 48000
CANONICAL_CHANNELS = 1
EXCLUDE_SUBSTRINGS: tuple[str, ...] = ("-fresh-", "_fresh_", "._", "studio/renders/")
MIN_DURATION_S = 0.35
MAX_DURATION_S = 20.0
MIN_DNSMOS = 2.8
MAX_PEAK_CLIP_RATIO = 0.005

DEFAULT_VAL_RATIO = 0.05
DEFAULT_TEST_RATIO = 0.02

DEFAULT_SCHEMA_PATH = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "megawaves"
    / "ursula-voice-matrix-data-colab"
    / "SHARD_SCHEMA.json"
)

REQUIRED_FIELDS: tuple[str, ...] = (
    "uid",
    "source_dataset",
    "license_tier",
    "license_spdx",
    "mode",
    "speaker_id",
    "wav_relpath",
    "sample_rate",
    "duration_s",
    "text",
    "split",
    "sha256",
)

VALID_LICENSE_TIERS: frozenset[str] = frozenset({"PUBLIC_OK", "RESEARCH_LOCAL_ONLY"})
VALID_ACOUSTIC_ROLES: frozenset[str] = frozenset({"vocoder_clean", "prosody_acting", "speaker_timbre"})
VALID_MODES: frozenset[str] = frozenset({"speak", "sing", "nonverbal", "dialogue_mixed"})
VALID_SPLITS: frozenset[str] = frozenset({"train", "val", "test_heldout"})
VALID_GENDER_HINTS: frozenset[str] = frozenset({"female", "male", "neutral", "unknown"})
VALID_EMOTIONS: frozenset[str] = frozenset(
    {
        "neutral",
        "happy",
        "sad",
        "angry",
        "fearful",
        "surprised",
        "disgusted",
        "calm",
        "amused",
        "sleepy",
        "tired",
        "whisper",
        "shout",
        "confused",
        "bored",
        "injured",
        "drunk",
    }
)
VALID_NONVERBAL_TAGS: frozenset[str] = frozenset(
    {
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
    }
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_CLIP_THRESHOLD = 0.999


@dataclass(frozen=True)
class DatasetSpec:
    """Verified training/eval source entry for the Ursula Voice Matrix."""

    key: str
    repo_id: str
    source_type: str  # huggingface | archive_org | local_dir
    tier: int
    license_tier: str  # PUBLIC_OK | RESEARCH_LOCAL_ONLY
    license_spdx: str
    mode: str  # speak | sing | nonverbal | dialogue_mixed
    sample_rate: int
    control_axes: tuple[str, ...]
    data_format: str = "audiofolder"
    query: str = ""
    notes: str = ""
    acoustic_role: str = "prosody_acting"  # vocoder_clean | prosody_acting | speaker_timbre

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "repo_id": self.repo_id,
            "source_type": self.source_type,
            "tier": self.tier,
            "license_tier": self.license_tier,
            "license_spdx": self.license_spdx,
            "mode": self.mode,
            "sample_rate": self.sample_rate,
            "acoustic_role": self.acoustic_role,
            "control_axes": list(self.control_axes),
            "data_format": self.data_format,
            "query": self.query,
            "notes": self.notes,
        }


# Acoustic firewall policy:
# - vocoder_clean: dry studio / high-SNR singing corpora eligible for C2 (VOXVOC03-UNI 48 kHz clean vocoder).
# - prosody_acting: raw cinema, TV drama, radio drama, audiobooks, and wild/expressive dialogue MUST stay
#   out of C2 (VOXVOC03-UNI) to prevent film reverb/room/bed leakage into the clean vocoder; route them to
#   C3 (VOXSPK01 acting/cadence/drama) and C1 (URSSPK01 timbre) instead.
DATASET_REGISTRY: dict[str, DatasetSpec] = {
    # --- Tier 1: Dry Studio Speech & Expressive Acting ---
    "expresso": DatasetSpec(
        key="expresso",
        repo_id="ylacombe/expresso",
        source_type="huggingface",
        tier=1,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="dialogue_mixed",
        sample_rate=48000,
        acoustic_role="vocoder_clean",
        control_axes=("emotion", "acting_style", "whisper", "dialogue_turn", "nonverbal_tags"),
        notes="48 kHz read + improvised expressive acting (verify upstream CC-BY-NC-4.0 card).",
    ),
    "vctk": DatasetSpec(
        key="vctk",
        repo_id="sanchit-gandhi/vctk",
        source_type="huggingface",
        tier=1,
        license_tier="PUBLIC_OK",
        license_spdx="CC-BY-4.0",
        mode="speak",
        sample_rate=48000,
        acoustic_role="vocoder_clean",
        control_axes=("speaker_identity", "accent", "consonant_clarity"),
        notes="110 speakers with regional accents (live ungated sanchit-gandhi/vctk mirror); clean zero-shot cloning base.",
    ),
    "libritts_r": DatasetSpec(
        key="libritts_r",
        repo_id="parler-tts/libritts_r_filtered",
        source_type="huggingface",
        tier=1,
        license_tier="PUBLIC_OK",
        license_spdx="CC-BY-4.0",
        mode="speak",
        sample_rate=24000,
        acoustic_role="vocoder_clean",
        control_axes=("speaker_identity", "age_timbre", "prosody"),
        notes="Restored LibriTTS-R (~585 hrs, 2,400+ speakers, live ungated parler-tts mirror) for ECAPA-Tiny URSSPK01.",
    ),
    "daps": DatasetSpec(
        key="daps",
        repo_id="daps",
        source_type="huggingface",
        tier=1,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="speak",
        sample_rate=48000,
        acoustic_role="vocoder_clean",
        control_axes=("studio_clean", "mic_channel_robustness", "speaker_identity"),
        notes="Clean studio paired with consumer mic environments for live SVC robustness.",
    ),
    # --- Tier 2: Non-Verbal Vocalizations, Emotions & Acting ---
    "nonverbal_tts": DatasetSpec(
        key="nonverbal_tts",
        repo_id="deepvk/NonverbalTTS",
        source_type="huggingface",
        tier=2,
        license_tier="PUBLIC_OK",
        license_spdx="Apache-2.0",
        mode="nonverbal",
        sample_rate=24000,
        acoustic_role="prosody_acting",
        control_axes=("nonverbal_tags", "emotion", "breath"),
        notes="Real human breathing, laughter, sighing, coughing, throat clearing (verified Apache-2.0, ungated). Keep out of C2 clean vocoder; route to C3/C1.",
    ),
    "nvs38k": DatasetSpec(
        key="nvs38k",
        repo_id="nonverbalspeech/nonverbalspeech38k",
        source_type="huggingface",
        tier=2,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="nonverbal",
        sample_rate=24000,
        acoustic_role="prosody_acting",
        control_axes=("nonverbal_tags", "inline_markup"),
        notes="38k clips with inline non-verbal tags matching npc_markup.rs.",
    ),
    "vocalsound": DatasetSpec(
        key="vocalsound",
        repo_id="gijs/speech-utterances",
        source_type="huggingface",
        tier=2,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-SA-4.0",
        mode="nonverbal",
        sample_rate=16000,
        acoustic_role="prosody_acting",
        control_axes=("nonverbal_tags", "combat_idle_fxg"),
        notes="Compact high-SNR laugh/cough/sigh/groan/sniff vocalization bank.",
    ),
    "ravdess": DatasetSpec(
        key="ravdess",
        repo_id="xbgoose/ravdess",
        source_type="huggingface",
        tier=2,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-SA-4.0",
        mode="dialogue_mixed",
        sample_rate=48000,
        acoustic_role="vocoder_clean",
        control_axes=("emotion", "intensity", "speak_sing_bridge", "speaker_identity"),
        notes="Same 24 actors performing both speech AND emotional song across 7 emotions.",
    ),
    "crema_d": DatasetSpec(
        key="crema_d",
        repo_id="myleslinder/crema-d",
        source_type="huggingface",
        tier=2,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="ODC-By-1.0",
        mode="speak",
        sample_rate=16000,
        acoustic_role="prosody_acting",
        control_axes=("emotion", "intensity", "speaker_diversity"),
        notes="7,442 clips across 91 actors; verify mirror card before public redistribution.",
    ),
    "esd": DatasetSpec(
        key="esd",
        repo_id="jspaulsen/esd",
        source_type="huggingface",
        tier=2,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="speak",
        sample_rate=16000,
        acoustic_role="prosody_acting",
        control_axes=("emotion", "parallel_emotion_delta", "speaker_identity"),
        notes="Parallel Neutral/Angry/Happy/Sad/Surprise (EN + ZH) for disentangled emotion control.",
    ),
    "emov_db": DatasetSpec(
        key="emov_db",
        repo_id="Abhinay45/EmovDB",
        source_type="huggingface",
        tier=2,
        license_tier="PUBLIC_OK",
        license_spdx="MIT",
        mode="speak",
        sample_rate=16000,
        acoustic_role="prosody_acting",
        control_axes=("emotion", "amused", "sleepy", "angry", "disgusted"),
        notes="Multi-actor expressive states for tavern/guard dialogue (verified MIT, ungated).",
    ),
    "movie_en_cot_tts": DatasetSpec(
        key="movie_en_cot_tts",
        repo_id="HKUSTAudio/ISCSLP2026-CoT-TTS",
        source_type="huggingface",
        tier=2,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="Other-Verify",
        mode="dialogue_mixed",
        sample_rate=24000,
        acoustic_role="prosody_acting",
        control_axes=("acting_style", "dialogue_turn", "prosody", "cot_mos"),
        notes="English movie/TV dialogue (movie-en1/, movie-en2/) with CoT MOS labels; gated=False. Firewall: raw cinema audio MUST stay out of C2 (VOXVOC03-UNI 48 kHz clean vocoder); use for C3 (VOXSPK01 acting/cadence/drama) and C1 (URSSPK01 timbre).",
    ),
    "expressive_speech": DatasetSpec(
        key="expressive_speech",
        repo_id="FreedomIntelligence/ExpressiveSpeech",
        source_type="huggingface",
        tier=2,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="dialogue_mixed",
        sample_rate=24000,
        acoustic_role="prosody_acting",
        control_axes=("emotion", "acting_style", "dialogue_turn", "prosody"),
        notes="ExpressiveSpeech.tar.gz (7.7 GB, Expresso+M3ED+IEMOCAP). Firewall: mixed dialogue MUST stay out of C2 (VOXVOC03-UNI 48 kHz clean vocoder); route to C3 (VOXSPK01) and C1 (URSSPK01).",
    ),
    "voice_acting_pipeline": DatasetSpec(
        key="voice_acting_pipeline",
        repo_id="TTS-AGI/voice-acting-pipeline-output",
        source_type="huggingface",
        tier=2,
        license_tier="PUBLIC_OK",
        license_spdx="Apache-2.0",
        mode="dialogue_mixed",
        sample_rate=24000,
        acoustic_role="prosody_acting",
        control_axes=("emotion", "acting_style", "character_archetype", "prosody"),
        notes="1,000+ emotion-named .tar shards; gated=False (verified Apache-2.0). Firewall: keep out of C2 (VOXVOC03-UNI 48 kHz clean vocoder); route to C3 (VOXSPK01) and C1 (URSSPK01).",
    ),
    # --- Tier 3: Public Domain, Cinema, Radio Drama & Archive.org ---
    "ljspeech": DatasetSpec(
        key="ljspeech",
        repo_id="keithito/lj_speech",
        source_type="huggingface",
        tier=3,
        license_tier="PUBLIC_OK",
        license_spdx="CC0-1.0",
        mode="speak",
        sample_rate=22050,
        acoustic_role="vocoder_clean",
        control_axes=("alignment_anchor", "prosody"),
        notes="LibriVox-derived public domain single-speaker clean sanity check.",
    ),
    "story_tts": DatasetSpec(
        key="story_tts",
        repo_id="Arsenal/StoryTTS",
        source_type="huggingface",
        tier=3,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="dialogue_mixed",
        sample_rate=24000,
        acoustic_role="prosody_acting",
        control_axes=("narrative_prosody", "pacing", "character_archetype", "acting_style"),
        notes="StoryTTS.zip (5.4 GB, 61 hrs storytelling/audiobook delivery). Firewall: keep out of C2 (VOXVOC03-UNI 48 kHz clean vocoder); route to C3 (VOXSPK01) and C1 (URSSPK01).",
    ),
    "libritts_r_desc": DatasetSpec(
        key="libritts_r_desc",
        repo_id="parler-tts/libritts_r_filtered-speaker-descriptions",
        source_type="huggingface",
        tier=3,
        license_tier="PUBLIC_OK",
        license_spdx="CC-BY-4.0",
        mode="speak",
        sample_rate=24000,
        acoustic_role="vocoder_clean",
        control_axes=("speaker_identity", "prompt_description", "age_timbre", "prosody"),
        notes="Natural-language speaker descriptions for prompt-to-voice control (paired with parler-tts/libritts_r_filtered).",
    ),
    "librivox_drama": DatasetSpec(
        key="librivox_drama",
        repo_id="archive.org/librivox-dramatic-reading",
        source_type="archive_org",
        tier=3,
        license_tier="PUBLIC_OK",
        license_spdx="Public-Domain",
        mode="dialogue_mixed",
        sample_rate=22050,
        acoustic_role="prosody_acting",
        control_axes=("character_archetype", "theatrical_acting", "pacing"),
        data_format="archive_audio",
        query="collection:librivoxaudio dramatic reading",
        notes="Multi-voice plays and theatrical monologues in the Public Domain. Firewall: keep out of C2 (VOXVOC03-UNI 48 kHz clean vocoder); route to C3 (VOXSPK01) and C1 (URSSPK01).",
    ),
    "librivox_dialect": DatasetSpec(
        key="librivox_dialect",
        repo_id="archive.org/librivox-dialect-accent",
        source_type="archive_org",
        tier=3,
        license_tier="PUBLIC_OK",
        license_spdx="Public-Domain",
        mode="speak",
        sample_rate=22050,
        acoustic_role="prosody_acting",
        control_axes=("accent", "dialect", "character_archetype"),
        data_format="archive_audio",
        query="librivox dialect and accent collection",
        notes="Public domain old-world accents and dialect character voices. Firewall: keep out of C2 (VOXVOC03-UNI); route to C3 (VOXSPK01) and C1 (URSSPK01).",
    ),
    "librivox_hf": DatasetSpec(
        key="librivox_hf",
        repo_id="pykeio/librivox-tracks",
        source_type="huggingface",
        tier=3,
        license_tier="PUBLIC_OK",
        license_spdx="Public-Domain",
        mode="speak",
        sample_rate=24000,
        acoustic_role="prosody_acting",
        control_axes=("speaker_identity", "narrative_prosody", "accent"),
        notes="Pre-indexed HF LibriVox metadata and speaker IDs. Firewall: keep out of C2 (VOXVOC03-UNI); route to C3 (VOXSPK01) and C1 (URSSPK01).",
    ),
    "otr_drama": DatasetSpec(
        key="otr_drama",
        repo_id="archive.org/old-time-radio-drama",
        source_type="archive_org",
        tier=3,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="Archival-Verify-PD",
        mode="dialogue_mixed",
        sample_rate=16000,
        acoustic_role="prosody_acting",
        control_axes=("vintage_cadence", "suspense_whisper", "radio_callout"),
        data_format="archive_audio",
        query='subject:"old time radio" drama',
        notes="RESEARCH_LOCAL_ONLY until per-broadcast PD check. Firewall: raw radio drama MUST stay out of C2 (VOXVOC03-UNI 48 kHz clean vocoder); enriches C3 (VOXSPK01 acting/cadence/drama) and C1 (URSSPK01 timbre).",
    ),
    "otrr_welles": DatasetSpec(
        key="otrr_welles",
        repo_id="archive.org/126_Orson_Welles_Radio_Shows",
        source_type="archive_org",
        tier=3,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="Archival-Verify-PD",
        mode="dialogue_mixed",
        sample_rate=16000,
        acoustic_role="prosody_acting",
        control_axes=("vintage_cadence", "theatrical_acting", "suspense_whisper", "radio_callout"),
        data_format="archive_audio",
        query="collection:otrr OR identifier:126_Orson_Welles_Radio_Shows",
        notes="Orson Welles / OTRR archival radio drama. Firewall: raw radio drama MUST stay out of C2 (VOXVOC03-UNI 48 kHz clean vocoder); enriches C3 (VOXSPK01 acting/cadence/drama) and C1 (URSSPK01 timbre).",
    ),
    "cinema_noir": DatasetSpec(
        key="cinema_noir",
        repo_id="archive.org/cinema-collection-film-noir",
        source_type="archive_org",
        tier=3,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="Archival-Verify-PD",
        mode="dialogue_mixed",
        sample_rate=16000,
        acoustic_role="prosody_acting",
        control_axes=("vintage_cadence", "dialogue_turn", "theatrical_acting", "noir_prosody"),
        data_format="archive_audio",
        query="collection:cinema-collection-film-noir",
        notes="Classic film noir cinema dialogue collection. Firewall: raw cinema audio MUST stay out of C2 (VOXVOC03-UNI 48 kHz clean vocoder); enriches C3 (VOXSPK01 acting/cadence/drama) and C1 (URSSPK01 timbre).",
    ),
    # --- Tier 4: Singing, Wild Diversity & Offline Teachers ---
    "gtsinger": DatasetSpec(
        key="gtsinger",
        repo_id="GTSinger/GTSinger",
        source_type="huggingface",
        tier=4,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-SA-4.0",
        mode="sing",
        sample_rate=48000,
        acoustic_role="vocoder_clean",
        control_axes=("singing_technique", "vibrato", "falsetto", "breathy", "notes_midi"),
        notes="Score-aligned multi-language singing techniques for VOXFLOW3 + VOXVOC03-UNI.",
    ),
    "vocalset": DatasetSpec(
        key="vocalset",
        repo_id="vocalset",
        source_type="huggingface",
        tier=4,
        license_tier="PUBLIC_OK",
        license_spdx="CC-BY-4.0",
        mode="sing",
        sample_rate=44100,
        acoustic_role="vocoder_clean",
        control_axes=("vowel_purity", "singing_technique", "vocal_range"),
        notes="A cappella solo singing techniques (Zenodo upstream CC-BY-4.0).",
    ),
    "opensinger": DatasetSpec(
        key="opensinger",
        repo_id="opensinger",
        source_type="huggingface",
        tier=4,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="sing",
        sample_rate=24000,
        acoustic_role="vocoder_clean",
        control_axes=("solo_singing", "timbre_continuity", "vocal_range"),
        notes="Clean solo singing corpus across male and female ranges.",
    ),
    "m4singer": DatasetSpec(
        key="m4singer",
        repo_id="m4singer",
        source_type="huggingface",
        tier=4,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="sing",
        sample_rate=44100,
        acoustic_role="vocoder_clean",
        control_axes=("satb_range", "notes_midi", "alignment"),
        notes="Multi-style score-aligned SATB solo singing corpus.",
    ),
    "synthv_48k": DatasetSpec(
        key="synthv_48k",
        repo_id="data/synthv_48k_studio",
        source_type="local_dir",
        tier=4,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="Proprietary-SynthV-Local",
        mode="sing",
        sample_rate=48000,
        acoustic_role="vocoder_clean",
        control_axes=("studio_singing", "notes_midi", "expression_curve"),
        data_format="local_wav",
        notes="Local 48 kHz studio singing capture (600 .svp = 6.01 hrs; never redistribute).",
    ),
    "soulx_eval": DatasetSpec(
        key="soulx_eval",
        repo_id="Soul-AILab/SoulX-Singer-Eval-Dataset",
        source_type="huggingface",
        tier=4,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="sing",
        sample_rate=44100,
        acoustic_role="vocoder_clean",
        control_axes=("singing_eval", "expressive_solo"),
        notes="Expressive solo vocal evaluation benchmark (verify upstream license card).",
    ),
    "humaneness_singing": DatasetSpec(
        key="humaneness_singing",
        repo_id="laion/Humaneness-Singing-Voice-0.1-Alpha",
        source_type="huggingface",
        tier=4,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="sing",
        sample_rate=44100,
        acoustic_role="vocoder_clean",
        control_axes=("vocal_humaneness", "expressive_solo", "timbre"),
        notes="Expressive singing realism fine-tuning/eval corpus (verify upstream card).",
    ),
    "emilia": DatasetSpec(
        key="emilia",
        repo_id="amphion/Emilia-Dataset",
        source_type="huggingface",
        tier=4,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="CC-BY-NC-4.0",
        mode="dialogue_mixed",
        sample_rate=24000,
        acoustic_role="prosody_acting",
        control_axes=("spontaneous_prosody", "laughter", "breathiness", "speaker_diversity"),
        data_format="webdataset",
        notes="Stream 100-300 hr curated EN/JA/ZH WebDataset slice with DNSMOS >= 3.2 filter. Firewall: wild dialogue stays out of C2 (VOXVOC03-UNI); route to C3/C1.",
    ),
    "pocket_teacher": DatasetSpec(
        key="pocket_teacher",
        repo_id="kyutai/pocket-tts",
        source_type="local_dir",
        tier=4,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="Teacher-Synthetic-Verify",
        mode="dialogue_mixed",
        sample_rate=24000,
        acoustic_role="prosody_acting",
        control_axes=("rpg_bark", "emotion", "nonverbal_tags", "acting_style"),
        data_format="local_wav",
        notes="Offline Kyutai Pocket TTS teacher barks generated on Colab A100.",
    ),
    "moss_teacher": DatasetSpec(
        key="moss_teacher",
        repo_id="OpenMOSS-Team/MOSS-TTS-Realtime",
        source_type="local_dir",
        tier=4,
        license_tier="RESEARCH_LOCAL_ONLY",
        license_spdx="Teacher-Synthetic-Verify",
        mode="dialogue_mixed",
        sample_rate=24000,
        acoustic_role="prosody_acting",
        control_axes=("rpg_bark", "whisper", "shout", "emotion", "nonverbal_tags"),
        data_format="local_wav",
        notes="Offline MOSS-TTS-Realtime teacher barks generated on Colab A100.",
    ),
}


def load_shard_schema(path: Path | None = None) -> dict[str, Any]:
    """Load SHARD_SCHEMA.json from disk, falling back to embedded defaults."""
    target = path if path is not None else DEFAULT_SCHEMA_PATH
    if target.is_file():
        with target.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return {
        "schema_version": SCHEMA_VERSION,
        "required": list(REQUIRED_FIELDS),
        "enums": {
            "license_tier": sorted(VALID_LICENSE_TIERS),
            "mode": sorted(VALID_MODES),
            "split": sorted(VALID_SPLITS),
            "emotion": sorted(VALID_EMOTIONS),
            "nonverbal_tags": sorted(VALID_NONVERBAL_TAGS),
        },
        "guards": {
            "canonical_sample_rate": CANONICAL_SAMPLE_RATE,
            "canonical_channels": CANONICAL_CHANNELS,
            "exclude_substrings": list(EXCLUDE_SUBSTRINGS),
            "min_duration_s": MIN_DURATION_S,
            "max_duration_s": MAX_DURATION_S,
            "min_dnsmos": MIN_DNSMOS,
            "max_peak_clip_ratio": MAX_PEAK_CLIP_RATIO,
        },
    }


def list_datasets(
    *,
    public_only: bool = False,
    tiers: Sequence[int] | None = None,
    acoustic_role: str = "all",
) -> list[DatasetSpec]:
    """Return registry entries filtered by license tier, dataset tier, and acoustic role."""
    if acoustic_role != "all" and acoustic_role not in VALID_ACOUSTIC_ROLES:
        raise ValueError(
            f"Invalid acoustic_role {acoustic_role!r}; expected 'all' or one of {sorted(VALID_ACOUSTIC_ROLES)}"
        )
    allowed_tiers = set(tiers) if tiers else None
    out: list[DatasetSpec] = []
    for spec in DATASET_REGISTRY.values():
        if public_only and spec.license_tier != "PUBLIC_OK":
            continue
        if allowed_tiers is not None and spec.tier not in allowed_tiers:
            continue
        if acoustic_role != "all" and spec.acoustic_role != acoustic_role:
            continue
        out.append(spec)
    return sorted(out, key=lambda s: (s.tier, s.key))


def is_excluded_path(
    path: str | os.PathLike[str],
    exclude_substrings: Sequence[str] = EXCLUDE_SUBSTRINGS,
) -> tuple[bool, str | None]:
    """Check whether a path violates any hard exclusion substring guard."""
    normalized = str(path).replace("\\", "/")
    for needle in exclude_substrings:
        if needle in normalized:
            return True, needle
    return False, None


def sha256_bytes(data: bytes) -> str:
    """Return lowercase 64-char SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def deterministic_split(
    sha256_hex: str,
    *,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> str:
    """Assign deterministic train/val/test_heldout split keyed by SHA-256."""
    if not _SHA256_RE.match(sha256_hex):
        raise ValueError(f"Expected 64-char lowercase hex sha256, got {sha256_hex!r}")
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError(f"Invalid split ratios: val={val_ratio}, test={test_ratio}")
    bucket = int(sha256_hex[:16], 16) / float(1 << 64)
    if bucket < test_ratio:
        return "test_heldout"
    if bucket < (test_ratio + val_ratio):
        return "val"
    return "train"


def sanitize_token(raw: str, fallback: str = "spk0") -> str:
    """Convert an arbitrary identifier into a compact safe UID token."""
    cleaned = _SAFE_TOKEN_RE.sub("_", raw.strip()).strip("_-")
    if not cleaned:
        return fallback
    return cleaned[:32]


def _read_wav_pcm_or_float(wav_path: Path) -> tuple[list[float], int]:
    """Read PCM (8/16/24/32-bit) or IEEE float32 WAV into mono float [-1, 1]."""
    raw = wav_path.read_bytes()
    if len(raw) < 12 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a RIFF/WAVE file: {wav_path}")

    # Inspect fmt + data chunks directly so IEEE float32 (tag=3) works in stdlib.
    audio_format = None
    channels = 0
    sample_rate = 0
    bits_per_sample = 0
    data_bytes = b""

    offset = 12
    total = len(raw)
    while offset + 8 <= total:
        chunk_id = raw[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", raw, offset + 4)[0]
        chunk_start = offset + 8
        chunk_end = chunk_start + chunk_size
        if chunk_end > total:
            raise ValueError(f"Truncated WAV chunk {chunk_id!r} in {wav_path}")
        if chunk_id == b"fmt " and chunk_size >= 16:
            audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", raw, chunk_start
            )
        elif chunk_id == b"data":
            data_bytes = raw[chunk_start:chunk_end]
        offset = chunk_end + (chunk_size & 1)

    if audio_format is None or channels <= 0 or sample_rate <= 0:
        raise ValueError(f"Missing/invalid fmt chunk in {wav_path}")

    # Support WAVE_FORMAT_EXTENSIBLE (0xFFFE) only when PCM/float subformat.
    if audio_format == 0xFFFE:
        if bits_per_sample in (8, 16, 24, 32):
            audio_format = 1

    if audio_format == 1:
        if bits_per_sample == 8:
            samples_all = [(b - 128) / 128.0 for b in data_bytes]
        elif bits_per_sample == 16:
            count = len(data_bytes) // 2
            arr = array.array("h")
            arr.frombytes(data_bytes[: count * 2])
            if sys.byteorder != "little":
                arr.byteswap()
            samples_all = [s / 32768.0 for s in arr]
        elif bits_per_sample == 24:
            samples_all = []
            limit = len(data_bytes) - (len(data_bytes) % 3)
            for i in range(0, limit, 3):
                val = data_bytes[i] | (data_bytes[i + 1] << 8) | (data_bytes[i + 2] << 16)
                if val & 0x800000:
                    val -= 0x1000000
                samples_all.append(val / 8388608.0)
        elif bits_per_sample == 32:
            count = len(data_bytes) // 4
            arr = array.array("i")
            arr.frombytes(data_bytes[: count * 4])
            if sys.byteorder != "little":
                arr.byteswap()
            samples_all = [s / 2147483648.0 for s in arr]
        else:
            raise ValueError(f"Unsupported PCM bit depth {bits_per_sample} in {wav_path}")
    elif audio_format == 3 and bits_per_sample == 32:
        count = len(data_bytes) // 4
        arr = array.array("f")
        arr.frombytes(data_bytes[: count * 4])
        if sys.byteorder != "little":
            arr.byteswap()
        samples_all = [float(s) for s in arr]
    else:
        raise ValueError(
            f"Unsupported WAV format tag={audio_format}, bits={bits_per_sample} in {wav_path}"
        )

    if channels == 1:
        mono = samples_all
    else:
        frames = len(samples_all) // channels
        inv = 1.0 / float(channels)
        mono = [
            sum(samples_all[f * channels : (f + 1) * channels]) * inv
            for f in range(frames)
        ]
    return mono, sample_rate


def resample_mono_linear(
    samples: Sequence[float],
    src_sr: int,
    dst_sr: int = CANONICAL_SAMPLE_RATE,
) -> list[float]:
    """Pure-Python linear resampler fallback (zero scipy/numpy dependency)."""
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Sample rates must be positive: {src_sr} -> {dst_sr}")
    if src_sr == dst_sr or not samples:
        return list(samples)
    n_in = len(samples)
    n_out = max(1, int(round(n_in * float(dst_sr) / float(src_sr))))
    if n_in == 1:
        return [float(samples[0])] * n_out
    ratio = float(n_in - 1) / float(n_out - 1) if n_out > 1 else 0.0
    out: list[float] = []
    last_idx = n_in - 1
    for i in range(n_out):
        pos = i * ratio
        idx = int(pos)
        if idx >= last_idx:
            out.append(float(samples[last_idx]))
        else:
            frac = pos - idx
            s0 = float(samples[idx])
            s1 = float(samples[idx + 1])
            out.append(s0 + (s1 - s0) * frac)
    return out


def resample_mono(
    samples: Sequence[float],
    src_sr: int,
    dst_sr: int = CANONICAL_SAMPLE_RATE,
    *,
    prefer_scipy: bool = False,
) -> list[float]:
    """Resample mono audio to dst_sr, optionally using scipy when requested."""
    if src_sr == dst_sr or not samples:
        return list(samples)
    if prefer_scipy:
        try:
            from math import gcd
            import numpy as np  # type: ignore
            from scipy.signal import resample_poly  # type: ignore

            g = gcd(src_sr, dst_sr)
            up = dst_sr // g
            down = src_sr // g
            arr = np.asarray(samples, dtype=np.float32)
            y = resample_poly(arr, up, down)
            return [float(v) for v in y]
        except Exception:
            pass
    return resample_mono_linear(samples, src_sr, dst_sr)


def encode_pcm16_wav_bytes(
    samples: Sequence[float],
    sample_rate: int = CANONICAL_SAMPLE_RATE,
) -> bytes:
    """Encode mono float samples in [-1, 1] to canonical PCM16 RIFF/WAVE bytes."""
    pcm = array.array("h")
    for s in samples:
        if not math.isfinite(s):
            raise ValueError("Cannot encode non-finite PCM sample")
        clamped = -1.0 if s < -1.0 else (1.0 if s > 1.0 else s)
        val = int(round(clamped * 32767.0))
        if val > 32767:
            val = 32767
        elif val < -32768:
            val = -32768
        pcm.append(val)
    if sys.byteorder != "little":
        pcm.byteswap()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CANONICAL_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def compute_clip_quality(
    samples: Sequence[float],
    sample_rate: int = CANONICAL_SAMPLE_RATE,
    *,
    dnsmos: float | None = None,
    min_duration_s: float = MIN_DURATION_S,
    max_duration_s: float = MAX_DURATION_S,
    max_peak_clip_ratio: float = MAX_PEAK_CLIP_RATIO,
    min_dnsmos: float = MIN_DNSMOS,
) -> dict[str, Any]:
    """Evaluate clip duration, finiteness, clipping ratio, and optional DNSMOS."""
    n = len(samples)
    duration_s = float(n) / float(sample_rate) if sample_rate > 0 else 0.0
    reasons: list[str] = []

    if sample_rate <= 0:
        reasons.append("invalid_sample_rate")
    if n == 0:
        reasons.append("empty_audio")
        return {
            "sample_rate": sample_rate,
            "num_samples": 0,
            "duration_s": 0.0,
            "all_finite": True,
            "peak": 0.0,
            "rms": 0.0,
            "peak_clip_ratio": 0.0,
            "dnsmos": dnsmos,
            "passed": False,
            "reasons": reasons,
        }

    all_finite = True
    clipped = 0
    peak = 0.0
    sq_sum = 0.0
    for x in samples:
        if not math.isfinite(x):
            all_finite = False
            continue
        ax = abs(x)
        if ax > peak:
            peak = ax
        if ax >= _CLIP_THRESHOLD:
            clipped += 1
        sq_sum += x * x

    peak_clip_ratio = float(clipped) / float(n)
    rms = math.sqrt(sq_sum / float(n)) if all_finite else float("nan")

    if not all_finite:
        reasons.append("non_finite")
    if duration_s < min_duration_s:
        reasons.append("too_short")
    if duration_s > max_duration_s:
        reasons.append("too_long")
    if peak_clip_ratio > max_peak_clip_ratio:
        reasons.append("clipped")
    if dnsmos is not None:
        if not isinstance(dnsmos, (int, float)) or isinstance(dnsmos, bool) or not math.isfinite(dnsmos):
            reasons.append("invalid_dnsmos")
        elif float(dnsmos) < min_dnsmos:
            reasons.append("low_dnsmos")

    return {
        "sample_rate": sample_rate,
        "num_samples": n,
        "duration_s": round(duration_s, 6),
        "all_finite": all_finite,
        "peak": round(peak, 6) if math.isfinite(peak) else None,
        "rms": round(rms, 6) if math.isfinite(rms) else None,
        "peak_clip_ratio": round(peak_clip_ratio, 6),
        "dnsmos": dnsmos,
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }


def validate_shard_record(
    record: dict[str, Any],
    *,
    schema: dict[str, Any] | None = None,
    public_only: bool = False,
    allow_unknown_source: bool = False,
) -> list[str]:
    """Validate one shard JSON record against SHARD_SCHEMA.json.

    Returns a list of error strings (empty list means valid).
    """
    sch = schema if schema is not None else load_shard_schema()
    required = sch.get("required", REQUIRED_FIELDS)
    enums = sch.get("enums", {})
    guards = sch.get("guards", {})

    license_tiers = set(enums.get("license_tier", VALID_LICENSE_TIERS))
    modes = set(enums.get("mode", VALID_MODES))
    splits = set(enums.get("split", VALID_SPLITS))
    emotions = set(enums.get("emotion", VALID_EMOTIONS))
    nonverbal_tags_enum = set(enums.get("nonverbal_tags", VALID_NONVERBAL_TAGS))

    canonical_sr = int(guards.get("canonical_sample_rate", CANONICAL_SAMPLE_RATE))
    min_dur = float(guards.get("min_duration_s", MIN_DURATION_S))
    max_dur = float(guards.get("max_duration_s", MAX_DURATION_S))
    min_dnsmos = float(guards.get("min_dnsmos", MIN_DNSMOS))
    exclude_substrings = guards.get("exclude_substrings", EXCLUDE_SUBSTRINGS)

    errors: list[str] = []
    if not isinstance(record, dict):
        return ["record must be a JSON object"]

    for field in required:
        if field not in record:
            errors.append(f"missing required field: {field}")
        elif record[field] is None:
            errors.append(f"required field is null: {field}")

    if errors:
        return errors

    for str_field in ("uid", "source_dataset", "license_tier", "license_spdx", "mode", "speaker_id", "wav_relpath", "text", "split", "sha256"):
        if not isinstance(record[str_field], str):
            errors.append(f"{str_field} must be a string")

    if errors:
        return errors

    if not record["uid"].strip():
        errors.append("uid must be non-empty")

    src = record["source_dataset"]
    if not allow_unknown_source and src not in DATASET_REGISTRY:
        errors.append(f"unknown source_dataset: {src}")

    if record["license_tier"] not in license_tiers:
        errors.append(f"invalid license_tier: {record['license_tier']}")
    if public_only and record["license_tier"] != "PUBLIC_OK":
        errors.append(f"license_tier {record['license_tier']} rejected by --public-only")

    if not record["license_spdx"].strip():
        errors.append("license_spdx must be non-empty")

    if record["mode"] not in modes:
        errors.append(f"invalid mode: {record['mode']}")

    if not record["speaker_id"].startswith(f"{src}:") or len(record["speaker_id"]) <= len(src) + 1:
        errors.append(f"speaker_id must have format '{src}:<raw_id>', got {record['speaker_id']!r}")

    excluded, hit = is_excluded_path(record["wav_relpath"], exclude_substrings)
    if excluded:
        errors.append(f"wav_relpath contains excluded substring {hit!r}: {record['wav_relpath']}")

    sr = record["sample_rate"]
    if isinstance(sr, bool) or not isinstance(sr, int) or sr != canonical_sr:
        errors.append(f"sample_rate must be {canonical_sr}, got {sr!r}")

    dur = record["duration_s"]
    if isinstance(dur, bool) or not isinstance(dur, (int, float)) or not math.isfinite(dur):
        errors.append(f"duration_s must be finite number, got {dur!r}")
    elif float(dur) < min_dur or float(dur) > max_dur:
        errors.append(f"duration_s {dur} out of [{min_dur}, {max_dur}]")

    if record["split"] not in splits:
        errors.append(f"invalid split: {record['split']}")

    if not _SHA256_RE.match(record["sha256"]):
        errors.append(f"sha256 must be 64-char lowercase hex, got {record['sha256']!r}")

    # Optional fields.
    if "gender_hint" in record and record["gender_hint"] is not None:
        if record["gender_hint"] not in VALID_GENDER_HINTS:
            errors.append(f"invalid gender_hint: {record['gender_hint']!r}")

    if "emotion" in record and record["emotion"] is not None:
        if record["emotion"] not in emotions:
            errors.append(f"invalid emotion: {record['emotion']!r}")

    if "nonverbal_tags" in record and record["nonverbal_tags"] is not None:
        tags = record["nonverbal_tags"]
        if not isinstance(tags, list) or any(t not in nonverbal_tags_enum for t in tags):
            errors.append(f"invalid nonverbal_tags: {tags!r}")

    if "dnsmos" in record and record["dnsmos"] is not None:
        d = record["dnsmos"]
        if isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d):
            errors.append(f"dnsmos must be finite number, got {d!r}")
        elif float(d) < min_dnsmos:
            errors.append(f"dnsmos {d} below min_dnsmos {min_dnsmos}")

    for opt_num in ("speaking_rate_syl_s", "f0_median_hz", "utmos"):
        if opt_num in record and record[opt_num] is not None:
            v = record[opt_num]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                errors.append(f"{opt_num} must be finite number, got {v!r}")

    if "phonemes" in record and record["phonemes"] is not None:
        ph = record["phonemes"]
        if not isinstance(ph, list) or any(not isinstance(p, str) for p in ph):
            errors.append("phonemes must be a list of strings")

    if "notes_midi" in record and record["notes_midi"] is not None:
        notes = record["notes_midi"]
        if not isinstance(notes, list) or any(isinstance(n, bool) or not isinstance(n, int) for n in notes):
            errors.append("notes_midi must be a list of integers")
        elif notes and record["mode"] != "sing":
            errors.append("notes_midi is only allowed when mode == 'sing'")

    return errors


def _load_sidecar_metadata(wav_path: Path) -> dict[str, Any]:
    """Read optional <stem>.json and/or <stem>.txt sidecar metadata."""
    meta: dict[str, Any] = {}
    json_sidecar = wav_path.with_suffix(".json")
    if json_sidecar.is_file():
        data = json.loads(json_sidecar.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            meta.update(data)
    if "text" not in meta or meta["text"] is None:
        txt_sidecar = wav_path.with_suffix(".txt")
        if txt_sidecar.is_file():
            meta["text"] = txt_sidecar.read_text(encoding="utf-8").strip()
    return meta


def _load_manifest_jsonl(manifest_jsonl: Path) -> list[dict[str, Any]]:
    """Load JSONL manifest entries (e.g., from generate_rpg_teacher_barks.py)."""
    mpath = Path(manifest_jsonl)
    if not mpath.is_file():
        raise FileNotFoundError(f"manifest JSONL does not exist: {mpath}")
    entries: list[dict[str, Any]] = []
    with mpath.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {mpath}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object in {mpath}:{line_no}")
            wav_rel = obj.get("wav_relpath")
            if not isinstance(wav_rel, str) or not wav_rel.strip():
                raise ValueError(f"Missing/invalid wav_relpath in {mpath}:{line_no}")
            entries.append(obj)
    return entries


def _add_bytes_to_tar(tf: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    tf.addfile(info, io.BytesIO(payload))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _flush_shard(
    out_dir: Path,
    prefix: str,
    shard_index: int,
    entries: list[tuple[str, bytes, dict[str, Any]]],
) -> dict[str, Any]:
    filename = f"{prefix}_{shard_index:05d}.tar"
    final_path = out_dir / filename
    tmp_path = out_dir / f"{filename}.tmp"
    shard_duration = 0.0
    with tarfile.open(tmp_path, "w") as tf:
        for uid, wav_bytes, record in entries:
            _add_bytes_to_tar(tf, f"{uid}.wav", wav_bytes)
            rec_bytes = (json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            _add_bytes_to_tar(tf, f"{uid}.json", rec_bytes)
            shard_duration += float(record["duration_s"])
    os.replace(tmp_path, final_path)
    return {
        "filename": filename,
        "sha256": sha256_file(final_path),
        "bytes": final_path.stat().st_size,
        "clip_count": len(entries),
        "duration_s": round(shard_duration, 6),
        "uids_sample": [uid for uid, _, _ in entries[:5]],
    }


def _scan_existing_shards(manifest_path: Path) -> tuple[int, set[str], list[dict[str, Any]], Counter[str], Counter[str], Counter[str]]:
    """Load prior manifest state for resumable shard packing."""
    if not manifest_path.is_file():
        return 0, set(), [], Counter(), Counter(), Counter()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards: list[dict[str, Any]] = list(manifest.get("shards", []))
    seen_sha: set[str] = set()
    mode_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    for sh in shards:
        shard_path = manifest_path.parent / sh["filename"]
        if not shard_path.is_file():
            continue
        with tarfile.open(shard_path, "r") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith(".json"):
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    rec = json.loads(fh.read().decode("utf-8"))
                    seen_sha.add(rec["sha256"])
                    mode_counts[rec["mode"]] += 1
                    split_counts[rec["split"]] += 1
                    license_counts[rec["license_tier"]] += 1
    return len(shards), seen_sha, shards, mode_counts, split_counts, license_counts


def pack_local_dir_to_shards(
    wav_dir: Path,
    source_key: str,
    out_dir: Path,
    *,
    shard_size: int = 10000,
    prefix: str | None = None,
    public_only: bool = False,
    resume: bool = False,
    prefer_scipy: bool = False,
    schema_path: Path | None = None,
    manifest_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Pack a local directory of WAVs + optional sidecars into WebDataset .tar shards."""
    if source_key not in DATASET_REGISTRY:
        raise KeyError(f"Unknown source dataset key: {source_key!r}")
    if shard_size <= 0:
        raise ValueError(f"shard_size must be positive, got {shard_size}")

    spec = DATASET_REGISTRY[source_key]
    if public_only and spec.license_tier != "PUBLIC_OK":
        raise PermissionError(
            f"Source {source_key!r} has license_tier={spec.license_tier!r} "
            f"({spec.license_spdx}); rejected by --public-only"
        )

    schema = load_shard_schema(schema_path)
    guards = schema.get("guards", {})
    exclude_substrings = tuple(guards.get("exclude_substrings", EXCLUDE_SUBSTRINGS))
    canonical_sr = int(guards.get("canonical_sample_rate", CANONICAL_SAMPLE_RATE))
    min_dur = float(guards.get("min_duration_s", MIN_DURATION_S))
    max_dur = float(guards.get("max_duration_s", MAX_DURATION_S))
    max_clip_ratio = float(guards.get("max_peak_clip_ratio", MAX_PEAK_CLIP_RATIO))
    min_dnsmos = float(guards.get("min_dnsmos", MIN_DNSMOS))

    wav_root = Path(wav_dir)
    if not wav_root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {wav_root}")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    shard_prefix = sanitize_token(prefix if prefix else source_key, fallback=source_key)
    manifest_path = out_root / "manifest.json"

    if resume:
        (
            next_shard_idx,
            seen_sha,
            shards,
            mode_counts,
            split_counts,
            license_counts,
        ) = _scan_existing_shards(manifest_path)
    else:
        next_shard_idx = 0
        seen_sha = set()
        shards = []
        mode_counts = Counter()
        split_counts = Counter()
        license_counts = Counter()

    excluded_counts: Counter[str] = Counter()
    seen_uids: set[str] = set()
    buffer: list[tuple[str, bytes, dict[str, Any]]] = []

    work_items: list[tuple[str, Path, dict[str, Any] | None]] = []
    if manifest_jsonl is not None:
        wav_root_resolved = wav_root.resolve()
        for entry in _load_manifest_jsonl(manifest_jsonl):
            raw_rel = entry["wav_relpath"].replace("\\", "/").strip()
            excluded, _ = is_excluded_path(raw_rel, exclude_substrings)
            if excluded:
                excluded_counts["excluded_path"] += 1
                continue
            src_override = entry.get("source_dataset")
            if src_override is not None and src_override != source_key:
                excluded_counts["source_mismatch"] += 1
                continue
            rel_path = Path(raw_rel)
            if rel_path.is_absolute():
                excluded_counts["excluded_path"] += 1
                continue
            resolved_wav = (wav_root_resolved / rel_path).resolve()
            try:
                rel_norm = resolved_wav.relative_to(wav_root_resolved).as_posix()
            except ValueError:
                excluded_counts["excluded_path"] += 1
                continue
            work_items.append((rel_norm, resolved_wav, entry))
    else:
        for root, dirs, files in os.walk(wav_root):
            dirs.sort()
            files.sort()
            root_path = Path(root)
            for fname in files:
                if not fname.lower().endswith(".wav"):
                    continue
                wav_path = root_path / fname
                rel_str = wav_path.relative_to(wav_root).as_posix()
                work_items.append((rel_str, wav_path, None))

    for rel_str, wav_path, manifest_entry in work_items:
        # Check both absolute path and relative path for exclusions such as studio/renders/.
        excluded, _ = is_excluded_path(rel_str, exclude_substrings)
        if not excluded:
            excluded, _ = is_excluded_path(str(wav_path), exclude_substrings)
        if excluded:
            excluded_counts["excluded_path"] += 1
            continue

        if manifest_entry is not None and not wav_path.is_file():
            excluded_counts["missing_wav"] += 1
            continue

        try:
            mono, src_sr = _read_wav_pcm_or_float(wav_path)
        except Exception:
            excluded_counts["decode_error"] += 1
            continue

        # Validate raw finiteness before resampling.
        if any(not math.isfinite(s) for s in mono):
            excluded_counts["non_finite"] += 1
            continue

        try:
            canonical = resample_mono(mono, src_sr, canonical_sr, prefer_scipy=prefer_scipy)
        except Exception:
            excluded_counts["resample_error"] += 1
            continue

        sidecar = _load_sidecar_metadata(wav_path)
        if manifest_entry is not None:
            sidecar.update(manifest_entry)
        dnsmos = sidecar.get("dnsmos")
        quality = compute_clip_quality(
            canonical,
            canonical_sr,
            dnsmos=dnsmos,
            min_duration_s=min_dur,
            max_duration_s=max_dur,
            max_peak_clip_ratio=max_clip_ratio,
            min_dnsmos=min_dnsmos,
        )
        if not quality["passed"]:
            for reason in quality["reasons"]:
                excluded_counts[reason] += 1
            continue

        try:
            wav_bytes = encode_pcm16_wav_bytes(canonical, canonical_sr)
        except Exception:
            excluded_counts["encode_error"] += 1
            continue

        digest = sha256_bytes(wav_bytes)
        if digest in seen_sha:
            excluded_counts["duplicate_sha256"] += 1
            continue

        raw_spk = sidecar.get("speaker_id")
        if isinstance(raw_spk, str) and raw_spk.strip():
            raw_spk_str = raw_spk.strip()
            if raw_spk_str.startswith(f"{source_key}:"):
                speaker_id = raw_spk_str
                spk_tok = sanitize_token(raw_spk_str.split(":", 1)[1])
            else:
                spk_tok = sanitize_token(raw_spk_str)
                speaker_id = f"{source_key}:{spk_tok}"
        else:
            parent_name = wav_path.parent.name if wav_path.parent != wav_root else "spk0"
            spk_tok = sanitize_token(parent_name)
            speaker_id = f"{source_key}:{spk_tok}"

        uid = f"{source_key}_{spk_tok}_{digest[:8]}"
        if uid in seen_uids:
            suffix = 1
            while f"{uid}_{suffix}" in seen_uids:
                suffix += 1
            uid = f"{uid}_{suffix}"

        raw_split = sidecar.get("split")
        split_value = raw_split if raw_split is not None else deterministic_split(digest)

        record: dict[str, Any] = {
            "uid": uid,
            "source_dataset": source_key,
            "license_tier": sidecar.get("license_tier", spec.license_tier),
            "license_spdx": sidecar.get("license_spdx", spec.license_spdx),
            "mode": sidecar.get("mode", spec.mode),
            "speaker_id": speaker_id,
            "wav_relpath": f"{uid}.wav",
            "sample_rate": canonical_sr,
            "duration_s": round(quality["duration_s"], 6),
            "text": str(sidecar.get("text", "")),
            "split": split_value,
            "sha256": digest,
        }

        for opt_key in (
            "gender_hint",
            "accent",
            "emotion",
            "nonverbal_tags",
            "speaking_rate_syl_s",
            "f0_median_hz",
            "dnsmos",
            "utmos",
            "phonemes",
            "notes_midi",
        ):
            if opt_key in sidecar and sidecar[opt_key] is not None:
                record[opt_key] = sidecar[opt_key]

        rec_errors = validate_shard_record(record, schema=schema, public_only=public_only)
        if rec_errors:
            excluded_counts["schema_error"] += 1
            continue

        seen_sha.add(digest)
        seen_uids.add(uid)
        mode_counts[record["mode"]] += 1
        split_counts[record["split"]] += 1
        license_counts[record["license_tier"]] += 1
        buffer.append((uid, wav_bytes, record))

        if len(buffer) >= shard_size:
            shards.append(_flush_shard(out_root, shard_prefix, next_shard_idx, buffer))
            next_shard_idx += 1
            buffer = []

    if buffer:
        shards.append(_flush_shard(out_root, shard_prefix, next_shard_idx, buffer))
        next_shard_idx += 1

    total_clips = sum(int(sh["clip_count"]) for sh in shards)
    total_duration_s = round(sum(float(sh["duration_s"]) for sh in shards), 6)
    manifest: dict[str, Any] = {
        "schema_version": schema.get("schema_version", SCHEMA_VERSION),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": source_key,
        "license_tier": spec.license_tier,
        "license_spdx": spec.license_spdx,
        "public_only": public_only,
        "shard_prefix": shard_prefix,
        "shard_size": shard_size,
        "shard_count": len(shards),
        "clip_count": total_clips,
        "total_duration_s": total_duration_s,
        "total_hours": round(total_duration_s / 3600.0, 6),
        "license_breakdown": dict(sorted(license_counts.items())),
        "mode_breakdown": dict(sorted(mode_counts.items())),
        "split_breakdown": dict(sorted(split_counts.items())),
        "excluded_counts": dict(sorted(excluded_counts.items())),
        "total_excluded": sum(excluded_counts.values()),
        "shards": shards,
    }
    if manifest_jsonl is not None:
        manifest["manifest_jsonl"] = str(manifest_jsonl)
    _atomic_write_json(manifest_path, manifest)
    return manifest


def _validate_canonical_wav_header(wav_bytes: bytes, canonical_sr: int = CANONICAL_SAMPLE_RATE) -> str | None:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getnchannels() != CANONICAL_CHANNELS:
                return f"expected {CANONICAL_CHANNELS} channel, got {wf.getnchannels()}"
            if wf.getsampwidth() != 2:
                return f"expected 16-bit PCM (sampwidth=2), got {wf.getsampwidth()}"
            if wf.getframerate() != canonical_sr:
                return f"expected {canonical_sr} Hz, got {wf.getframerate()}"
    except Exception as exc:
        return f"invalid WAV container: {exc}"
    return None


def verify_manifest(
    manifest_path: Path,
    *,
    public_only: bool | None = None,
    schema_path: Path | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Verify shard SHA-256 digests, paired tar entries, WAV headers, and JSON schema."""
    mpath = Path(manifest_path)
    errors: list[str] = []
    if not mpath.is_file():
        return False, {"manifest": str(mpath), "errors": [f"manifest not found: {mpath}"]}

    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, {"manifest": str(mpath), "errors": [f"invalid manifest JSON: {exc}"]}

    if not isinstance(manifest, dict):
        return False, {"manifest": str(mpath), "errors": ["manifest root must be a JSON object"]}

    schema = load_shard_schema(schema_path)
    expected_version = schema.get("schema_version", SCHEMA_VERSION)
    if manifest.get("schema_version") != expected_version:
        errors.append(
            f"schema_version mismatch: expected {expected_version!r}, got {manifest.get('schema_version')!r}"
        )

    enforce_public = bool(manifest.get("public_only", False)) if public_only is None else public_only
    canonical_sr = int(schema.get("guards", {}).get("canonical_sample_rate", CANONICAL_SAMPLE_RATE))

    shards = manifest.get("shards")
    if not isinstance(shards, list):
        return False, {"manifest": str(mpath), "errors": errors + ["manifest.shards must be a list"]}

    manifest_dir = mpath.parent.resolve()
    verified_clips = 0
    verified_shards = 0

    for sh in shards:
        fname = sh.get("filename")
        expected_sha = sh.get("sha256")
        if not isinstance(fname, str) or not fname or "/" in fname or "\\" in fname or fname.startswith(".."):
            errors.append(f"invalid shard filename: {fname!r}")
            continue
        shard_path = (manifest_dir / fname).resolve()
        if shard_path.parent != manifest_dir or not shard_path.is_file():
            errors.append(f"missing shard file: {fname}")
            continue

        actual_sha = sha256_file(shard_path)
        if actual_sha != expected_sha:
            errors.append(f"shard SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}")
            continue

        wav_members: dict[str, bytes] = {}
        json_members: dict[str, bytes] = {}
        dup_members: list[str] = []
        try:
            with tarfile.open(shard_path, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    data = fh.read()
                    if member.name.endswith(".wav"):
                        uid = member.name[:-4]
                        if uid in wav_members:
                            dup_members.append(member.name)
                        wav_members[uid] = data
                    elif member.name.endswith(".json"):
                        uid = member.name[:-5]
                        if uid in json_members:
                            dup_members.append(member.name)
                        json_members[uid] = data
                    else:
                        errors.append(f"unexpected member {member.name!r} in {fname}")
        except Exception as exc:
            errors.append(f"failed reading shard {fname}: {exc}")
            continue

        if dup_members:
            errors.append(f"duplicate members in {fname}: {dup_members[:5]}")

        wav_uids = set(wav_members.keys())
        json_uids = set(json_members.keys())
        if wav_uids != json_uids:
            only_wav = sorted(wav_uids - json_uids)[:5]
            only_json = sorted(json_uids - wav_uids)[:5]
            errors.append(f"unpaired members in {fname}: only_wav={only_wav}, only_json={only_json}")
            continue

        shard_ok = True
        for uid in sorted(wav_uids):
            wav_bytes = wav_members[uid]
            try:
                rec = json.loads(json_members[uid].decode("utf-8"))
            except Exception as exc:
                errors.append(f"{fname}:{uid}.json invalid JSON: {exc}")
                shard_ok = False
                continue

            rec_errs = validate_shard_record(rec, schema=schema, public_only=enforce_public)
            if rec_errs:
                errors.append(f"{fname}:{uid}.json schema errors: {rec_errs}")
                shard_ok = False
                continue

            if rec["uid"] != uid:
                errors.append(f"{fname}:{uid}.json uid mismatch: {rec['uid']!r}")
                shard_ok = False
            if rec["wav_relpath"] != f"{uid}.wav":
                errors.append(f"{fname}:{uid}.json wav_relpath mismatch: {rec['wav_relpath']!r}")
                shard_ok = False

            hdr_err = _validate_canonical_wav_header(wav_bytes, canonical_sr)
            if hdr_err:
                errors.append(f"{fname}:{uid}.wav {hdr_err}")
                shard_ok = False

            wav_sha = sha256_bytes(wav_bytes)
            if wav_sha != rec["sha256"]:
                errors.append(
                    f"{fname}:{uid}.wav SHA-256 mismatch: expected {rec['sha256']}, got {wav_sha}"
                )
                shard_ok = False

        if len(wav_uids) != int(sh.get("clip_count", -1)):
            errors.append(
                f"{fname} clip_count mismatch: manifest={sh.get('clip_count')}, actual={len(wav_uids)}"
            )
            shard_ok = False

        if shard_ok:
            verified_shards += 1
            verified_clips += len(wav_uids)

    expected_total = int(manifest.get("clip_count", -1))
    if verified_clips != expected_total:
        errors.append(f"total clip_count mismatch: manifest={expected_total}, verified={verified_clips}")
    if len(shards) != int(manifest.get("shard_count", -1)):
        errors.append(f"shard_count mismatch: manifest={manifest.get('shard_count')}, actual={len(shards)}")

    report = {
        "manifest": str(mpath),
        "ok": len(errors) == 0,
        "verified_shards": verified_shards,
        "verified_clips": verified_clips,
        "expected_clips": expected_total,
        "public_only": enforce_public,
        "errors": errors,
    }
    return len(errors) == 0, report


def build_fetch_commands(
    *,
    tiers: Sequence[int] = (1, 2, 3, 4),
    public_only: bool = False,
    acoustic_role: str = "all",
    out_dir: str = "/content/matrix_raw",
) -> list[str]:
    """Emit exact runnable shell commands for Colab CPU prep (stage C0)."""
    specs = list_datasets(public_only=public_only, tiers=tiers, acoustic_role=acoustic_role)
    out_root = out_dir.rstrip("/") or "/content/matrix_raw"
    lines: list[str] = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# Ursula Voice Matrix C0 fetch script (tiers={list(tiers)}, public_only={public_only}, acoustic_role={acoustic_role})",
        f"OUT_DIR={shlex.quote(out_root)}",
        'mkdir -p "$OUT_DIR"',
        "",
    ]

    for spec in specs:
        dest = f"{out_root}/{spec.key}"
        lines.append(
            f"# [Tier {spec.tier}] {spec.key} | {spec.license_tier} ({spec.license_spdx}) | role={spec.acoustic_role} | mode={spec.mode} | {spec.sample_rate} Hz"
        )
        if spec.source_type == "huggingface":
            if spec.data_format == "webdataset":
                lines.append(
                    f"huggingface-cli download {shlex.quote(spec.repo_id)} --repo-type dataset "
                    f"--include 'EN/*.tar' --local-dir {shlex.quote(dest)}"
                )
            else:
                lines.append(
                    f"huggingface-cli download {shlex.quote(spec.repo_id)} --repo-type dataset "
                    f"--local-dir {shlex.quote(dest)}"
                )
        elif spec.source_type == "archive_org":
            q = shlex.quote(spec.query or spec.repo_id)
            lines.append(
                f"ia download --search={q} --glob='*.wav|*.flac|*.mp3' --destdir={shlex.quote(dest)}"
            )
        else:
            lines.append(
                f"# Local source {spec.repo_id!r}: stage WAVs into {dest} then run:"
            )
            lines.append(
                f"# python3 scripts/build_voice_matrix_corpus.py --pack-local {shlex.quote(dest)} "
                f"--source {shlex.quote(spec.key)} --out-dir {shlex.quote(out_root + '_shards/' + spec.key)}"
            )
        lines.append("")
    return lines


def build_fetch_script(
    *,
    tiers: Sequence[int] = (1, 2, 3, 4),
    public_only: bool = False,
    acoustic_role: str = "all",
    out_dir: str = "/content/matrix_raw",
    shard_size: int = 10000,
) -> str:
    """Build a safe, resumable C0 bash script that fetches, packs, and verifies datasets."""
    specs = list_datasets(public_only=public_only, tiers=tiers, acoustic_role=acoustic_role)
    out_root = out_dir.rstrip("/") or "/content/matrix_raw"
    public_flag = "1" if public_only else "0"

    lines: list[str] = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"# Ursula Voice Matrix C0 fetch+pack+verify script (tiers={list(tiers)}, public_only={public_only}, acoustic_role={acoustic_role})",
        f'OUT_DIR="${{OUT_DIR:-{out_root}}}"',
        'SHARDS_DIR="${SHARDS_DIR:-${OUT_DIR}_shards}"',
        'REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"',
        'PACKER="${PACKER:-$REPO_ROOT/scripts/build_voice_matrix_corpus.py}"',
        f'SHARD_SIZE="${{SHARD_SIZE:-{shard_size}}}"',
        f"PUBLIC_ONLY={public_flag}",
        "",
        'mkdir -p "$OUT_DIR" "$SHARDS_DIR"',
        "",
        "is_fresh_path() {",
        '  case "$1" in',
        "    *-fresh-*|*_fresh_*|*/._*|*/studio/renders/*) return 0 ;;",
        "    *) return 1 ;;",
        "  esac",
        "}",
        "",
        "require_cmd() {",
        '  if ! command -v "$1" >/dev/null 2>&1; then',
        '    echo "[error] missing required command: $1" >&2',
        "    exit 1",
        "  fi",
        "}",
        "",
        "pack_and_verify() {",
        '  local key="$1"',
        '  local license_tier="$2"',
        '  local dest="$OUT_DIR/$key"',
        '  local shard_out="$SHARDS_DIR/$key"',
        '  local done_stamp="$shard_out/.fetch_done"',
        "",
        '  if is_fresh_path "$dest"; then',
        '    echo "[skip] excluded fresh/render path: $dest"',
        "    return 0",
        "  fi",
        '  if [[ "$PUBLIC_ONLY" -eq 1 && "$license_tier" != "PUBLIC_OK" ]]; then',
        '    echo "[error] $key ($license_tier) blocked by --public-only" >&2',
        "    exit 1",
        "  fi",
        '  if [[ -f "$done_stamp" && -f "$shard_out/manifest.json" ]]; then',
        '    echo "[resume] $key already packed and verified; skipping"',
        "    return 0",
        "  fi",
        '  if [[ ! -d "$dest" ]]; then',
        '    echo "[skip] $key: directory not staged at $dest"',
        "    return 0",
        "  fi",
        "",
        "  local has_wav",
        '  has_wav="$(find "$dest" -type f -iname "*.wav" -not -path "*-fresh-*" -not -path "*_fresh_*" -not -name "._*" -print -quit)"',
        '  if [[ ! -f "$dest/manifest.jsonl" && -z "$has_wav" ]]; then',
        '    echo "[skip] $key: no manifest.jsonl or .wav files in $dest"',
        "    return 0",
        "  fi",
        "",
        '  mkdir -p "$shard_out"',
        '  local pack_args=(--pack-local "$dest" --source "$key" --out-dir "$shard_out" --shard-size "$SHARD_SIZE" --resume)',
        '  local verify_args=(--verify-manifest "$shard_out/manifest.json")',
        '  if [[ -f "$dest/manifest.jsonl" ]]; then',
        '    pack_args+=(--manifest-jsonl "$dest/manifest.jsonl")',
        "  fi",
        '  if [[ "$PUBLIC_ONLY" -eq 1 ]]; then',
        "    pack_args+=(--public-only)",
        "    verify_args+=(--public-only)",
        "  fi",
        "",
        '  echo "[pack] $key -> $shard_out"',
        '  python3 "$PACKER" "${pack_args[@]}"',
        '  echo "[verify] $key"',
        '  python3 "$PACKER" "${verify_args[@]}"',
        '  touch "$done_stamp"',
        "}",
        "",
        "fetch_hf() {",
        '  local key="$1"',
        '  local repo_id="$2"',
        '  local license_tier="$3"',
        '  local data_format="$4"',
        '  local dest="$OUT_DIR/$key"',
        '  local dl_stamp="$dest/.download_done"',
        "",
        '  if is_fresh_path "$dest"; then',
        '    echo "[skip] excluded fresh/render path: $dest"',
        "    return 0",
        "  fi",
        '  if [[ "$PUBLIC_ONLY" -eq 1 && "$license_tier" != "PUBLIC_OK" ]]; then',
        '    echo "[error] $key ($license_tier) blocked by --public-only" >&2',
        "    exit 1",
        "  fi",
        '  if [[ ! -f "$dl_stamp" ]]; then',
        "    require_cmd huggingface-cli",
        '    mkdir -p "$dest"',
        '    local dl_args=("$repo_id" --repo-type dataset --local-dir "$dest" --exclude "*-fresh-*" --exclude "*_fresh_*" --exclude "._*")',
        '    if [[ "$data_format" == "webdataset" ]]; then',
        '      dl_args+=(--include "EN/*.tar")',
        "    fi",
        '    echo "[fetch:hf] $key ($repo_id)"',
        '    huggingface-cli download "${dl_args[@]}"',
        '    touch "$dl_stamp"',
        "  else",
        '    echo "[resume] $key already downloaded; skipping fetch"',
        "  fi",
        '  pack_and_verify "$key" "$license_tier"',
        "}",
        "",
        "fetch_archive() {",
        '  local key="$1"',
        '  local query="$2"',
        '  local license_tier="$3"',
        '  local dest="$OUT_DIR/$key"',
        '  local dl_stamp="$dest/.download_done"',
        "",
        '  if is_fresh_path "$dest"; then',
        '    echo "[skip] excluded fresh/render path: $dest"',
        "    return 0",
        "  fi",
        '  if [[ "$PUBLIC_ONLY" -eq 1 && "$license_tier" != "PUBLIC_OK" ]]; then',
        '    echo "[error] $key ($license_tier) blocked by --public-only" >&2',
        "    exit 1",
        "  fi",
        '  if [[ ! -f "$dl_stamp" ]]; then',
        "    require_cmd ia",
        '    mkdir -p "$dest"',
        '    echo "[fetch:ia] $key"',
        '    ia download --search="$query" --glob="*.wav|*.flac|*.mp3" --destdir="$dest"',
        '    touch "$dl_stamp"',
        "  else",
        '    echo "[resume] $key already downloaded; skipping fetch"',
        "  fi",
        '  pack_and_verify "$key" "$license_tier"',
        "}",
        "",
    ]

    for spec in specs:
        lines.append(
            f"# [Tier {spec.tier}] {spec.key} | {spec.license_tier} ({spec.license_spdx}) | role={spec.acoustic_role} | mode={spec.mode} | {spec.sample_rate} Hz"
        )
        if spec.source_type == "huggingface":
            lines.append(
                f"fetch_hf {shlex.quote(spec.key)} {shlex.quote(spec.repo_id)} "
                f"{shlex.quote(spec.license_tier)} {shlex.quote(spec.data_format)}"
            )
        elif spec.source_type == "archive_org":
            lines.append(
                f"fetch_archive {shlex.quote(spec.key)} {shlex.quote(spec.query or spec.repo_id)} "
                f"{shlex.quote(spec.license_tier)}"
            )
        else:
            lines.append(
                f"pack_and_verify {shlex.quote(spec.key)} {shlex.quote(spec.license_tier)}"
            )
        lines.append("")

    lines.append('echo "[done] C0 fetch/pack/verify complete for shards in $SHARDS_DIR"')
    return "\n".join(lines) + "\n"


def emit_fetch_script(
    script_path: Path,
    *,
    tiers: Sequence[int] = (1, 2, 3, 4),
    public_only: bool = False,
    acoustic_role: str = "all",
    out_dir: str = "/content/matrix_raw",
    shard_size: int = 10000,
) -> Path:
    """Write an executable C0 fetch+pack+verify bash script atomically."""
    dest = Path(script_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = build_fetch_script(
        tiers=tiers,
        public_only=public_only,
        acoustic_role=acoustic_role,
        out_dir=out_dir,
        shard_size=shard_size,
    )
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.chmod(tmp, 0o755)
    os.replace(tmp, dest)
    return dest


def _parse_tiers(raw: str | None) -> list[int]:
    if not raw:
        return [1, 2, 3, 4]
    tiers: list[int] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        t = int(p)
        if t not in (1, 2, 3, 4):
            raise ValueError(f"Tier must be in 1..4, got {t}")
        tiers.append(t)
    return tiers or [1, 2, 3, 4]


def _format_dataset_table(specs: Sequence[DatasetSpec]) -> str:
    header = f"{'KEY':<22} {'TIER':<4} {'TYPE':<12} {'LICENSE_TIER':<20} {'SPDX':<24} {'ROLE':<15} {'MODE':<15} {'SR':>6}  REPO"
    sep = "-" * len(header)
    rows = [header, sep]
    for s in specs:
        rows.append(
            f"{s.key:<22} {s.tier:<4} {s.source_type:<12} {s.license_tier:<20} "
            f"{s.license_spdx:<24} {s.acoustic_role:<15} {s.mode:<15} {s.sample_rate:>6}  {s.repo_id}"
        )
    rows.append(f"\nTotal datasets: {len(specs)}")
    return "\n".join(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ursula Voice Matrix corpus registry, hygiene guards, and WebDataset packer.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--list-datasets",
        action="store_true",
        help="List verified Voice Matrix datasets and license tiers.",
    )
    mode.add_argument(
        "--print-fetch-commands",
        action="store_true",
        help="Emit runnable huggingface-cli / ia download commands for Colab C0 prep.",
    )
    mode.add_argument(
        "--emit-fetch-script",
        type=Path,
        metavar="SCRIPT_SH",
        help="Write an executable, resumable C0 bash script that fetches, packs, and verifies datasets.",
    )
    mode.add_argument(
        "--pack-local",
        type=Path,
        metavar="WAV_DIR",
        help="Pack a local directory of WAVs (+ optional .txt/.json sidecars) into WebDataset .tar shards.",
    )
    mode.add_argument(
        "--verify-manifest",
        type=Path,
        metavar="MANIFEST_JSON",
        help="Verify every shard SHA-256 and JSON record in manifest.json against SHARD_SCHEMA.json.",
    )

    parser.add_argument("--public-only", action="store_true", help="Drop/reject RESEARCH_LOCAL_ONLY sources.")
    parser.add_argument(
        "--acoustic-role",
        choices=("vocoder_clean", "prosody_acting", "all"),
        default="all",
        help="Filter --list-datasets / --print-fetch-commands / --emit-fetch-script by acoustic firewall role (default: all).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output (for --list-datasets / --verify-manifest).")
    parser.add_argument("--tier", type=str, default="1,2,3,4", help="Comma-separated dataset tiers (1,2,3,4).")
    parser.add_argument("--out-dir", type=str, default="/content/matrix_raw", help="Output directory for fetch commands or shards.")
    parser.add_argument("--source", type=str, help="Dataset registry key (required with --pack-local).")
    parser.add_argument(
        "--manifest-jsonl",
        type=Path,
        default=None,
        metavar="MANIFEST_JSONL",
        help="Optional JSONL manifest (e.g., teacher_barks/manifest.jsonl) supplying wav_relpath and metadata for --pack-local.",
    )
    parser.add_argument("--shard-size", type=int, default=10000, help="Maximum clips per .tar shard.")
    parser.add_argument("--prefix", type=str, default=None, help="Shard filename prefix (defaults to --source).")
    parser.add_argument("--resume", action="store_true", help="Resume packing from an existing manifest.json.")
    parser.add_argument("--prefer-scipy", action="store_true", help="Use scipy.signal.resample_poly when installed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        tiers = _parse_tiers(args.tier)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.manifest_jsonl is not None and args.pack_local is None:
        print("error: --manifest-jsonl is only valid with --pack-local", file=sys.stderr)
        return 2

    if args.list_datasets:
        specs = list_datasets(
            public_only=args.public_only,
            tiers=tiers,
            acoustic_role=args.acoustic_role,
        )
        if args.json:
            print(json.dumps([s.to_dict() for s in specs], indent=2))
        else:
            print(_format_dataset_table(specs))
        return 0

    if args.print_fetch_commands:
        lines = build_fetch_commands(
            tiers=tiers,
            public_only=args.public_only,
            acoustic_role=args.acoustic_role,
            out_dir=args.out_dir,
        )
        print("\n".join(lines))
        return 0

    if args.emit_fetch_script is not None:
        out_path = emit_fetch_script(
            args.emit_fetch_script,
            tiers=tiers,
            public_only=args.public_only,
            acoustic_role=args.acoustic_role,
            out_dir=args.out_dir,
            shard_size=args.shard_size,
        )
        print(str(out_path))
        return 0

    if args.pack_local is not None:
        if not args.source:
            print("error: --source is required with --pack-local", file=sys.stderr)
            return 2
        try:
            manifest = pack_local_dir_to_shards(
                args.pack_local,
                args.source,
                Path(args.out_dir),
                shard_size=args.shard_size,
                prefix=args.prefix,
                public_only=args.public_only,
                resume=args.resume,
                prefer_scipy=args.prefer_scipy,
                manifest_jsonl=args.manifest_jsonl,
            )
        except (KeyError, PermissionError, FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(manifest, indent=2))
        return 0

    if args.verify_manifest is not None:
        ok, report = verify_manifest(
            args.verify_manifest,
            public_only=True if args.public_only else None,
        )
        if args.json or not ok:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"OK: {report['verified_shards']} shard(s), "
                f"{report['verified_clips']} clip(s) verified against {SCHEMA_VERSION}"
            )
        return 0 if ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
