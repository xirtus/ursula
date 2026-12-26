#!/usr/bin/env python3
"""
Ursula 29-Singer Studio A/B, Live-Note & Cross-Lingual Song-Swap Audition Room Builder.

Pure Python standard library ONLY (zero pip dependencies).
Renders every clip natively via the zero-dependency Pure-Rust `ursula` binary using:
  - Ursula Studio:    models/ursula_flow2_29.bin (VOXFLOW2, 29 singers) + models/ursula_vocos_48k.bin (VOXVOC01)
  - Retro Vocalizer:  models/retro_vocalizer/vox_flow_human.bin (VOXFLOW1) + vox_nsf_human.bin (VOXNSF01)

Sections generated in ursula_ab.html:
  1. Base-Mel (--refine-steps 0) vs. Shallow Flow (--refine-steps 8 --refine-sigma 0.08)
  2. Exact Codex Benchmark Phrases (--phonemes-score: "show me the sea", "show me the way", "so we may see")
  3. All 7 Brand-New Custom Character Voices (22..28, EN & SV, Mono Lead + Stereo Double-Track)
  4. Real Human Studio Singers (EN-Alto-1, EN-Tenor-1, NUS-48E ADIZ, KENN) + GTSinger Technique Sweep
  5. Live Playable Vocal Instrument (`ursula play-note`) + Retro Vocalizer (`VOXNSF01`) Showcase
  6. Cross-Singer & Cross-Lingual Song-Swap Showcase ("Singing Each Other's Songs", EN <-> SV)

Writes & mirrors to:
  - /Users/xmacbookm5/Projects/ursula/studio/ursula_ab.html + studio/ab_clips/ursula_*.wav
  - /Users/xmacbookm5/Projects/pms-education/docs/pms-studio/ursula_ab.html + ab_clips/ursula_*.wav
"""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import struct
import subprocess
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


URSULA_ROOT = Path("/Users/xmacbookm5/Projects/ursula")
URSULA_BIN = URSULA_ROOT / "crates" / "ursula-engine" / "target" / "release" / "ursula"
FLOW2_29_BIN = URSULA_ROOT / "models" / "ursula_flow2_29.bin"
VOCOS_48K_BIN = URSULA_ROOT / "models" / "ursula_vocos_48k.bin"
RETRO_FLOW_BIN = URSULA_ROOT / "models" / "retro_vocalizer" / "vox_flow_human.bin"
RETRO_NSF_BIN = URSULA_ROOT / "models" / "retro_vocalizer" / "vox_nsf_human.bin"
REPORT_JSON = URSULA_ROOT / "models" / "ursula_flow2_29_report.json"

STUDIO_DIR = URSULA_ROOT / "studio"
STUDIO_CLIPS_DIR = STUDIO_DIR / "ab_clips"
STUDIO_HTML = STUDIO_DIR / "ursula_ab.html"

PMS_STUDIO_DIR = Path("/Users/xmacbookm5/Projects/pms-education/docs/pms-studio")
PMS_CLIPS_DIR = PMS_STUDIO_DIR / "ab_clips"
PMS_HTML = PMS_STUDIO_DIR / "ursula_ab.html"


# =============================================================================
# Pure-Stdlib 48 kHz WAV Acoustic Analyzer (hf/rms, ZCR, floor_p10, RMS, Peak)
# =============================================================================
def analyze_wav(wav_path: Path) -> Dict[str, Any]:
    """Compute hf/rms, ZCR (Hz), floor_p10 (dB), RMS (dB), Peak (dB) using only stdlib."""
    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sw != 2 or nframes < 16:
        return {
            "channels": nch,
            "sr": sr,
            "dur_s": round(nframes / max(sr, 1), 2),
            "hf_over_rms": 0.0,
            "zcr_hz": 0.0,
            "floor_p10_db": -120.0,
            "rms_db": -120.0,
            "peak_db": -120.0,
        }

    total_samples = nframes * nch
    ints = struct.unpack(f"<{total_samples}h", raw)
    inv = 1.0 / 32768.0
    if nch == 1:
        mono = [x * inv for x in ints]
    else:
        # Average channels for mono measurement (also avoids stereo phase distortion in ZCR)
        mono = [(ints[i] + ints[i + 1]) * (0.5 * inv) for i in range(0, total_samples, nch)]

    n = len(mono)
    sq_sum = 0.0
    diff_sq_sum = 0.0
    peak = 0.0
    zc = 0
    prev = mono[0]
    sq_sum += prev * prev
    if abs(prev) > peak:
        peak = abs(prev)

    for i in range(1, n):
        cur = mono[i]
        sq_sum += cur * cur
        d = cur - prev
        diff_sq_sum += d * d
        a = cur if cur >= 0.0 else -cur
        if a > peak:
            peak = a
        if (cur >= 0.0) != (prev >= 0.0):
            zc += 1
        prev = cur

    rms = math.sqrt(sq_sum / n + 1e-12)
    hf_rms = math.sqrt(diff_sq_sum / max(n - 1, 1) + 1e-12)
    hf_over_rms = hf_rms / max(rms, 1e-9)
    zcr_hz = zc / (n / float(sr))

    # 10 ms frame RMS percentile (p10) for studio silence floor
    blk = max(1, sr // 100)  # 480 samples @ 48 kHz
    n_blk = n // blk
    blk_dbs: List[float] = []
    for b in range(n_blk):
        s0 = b * blk
        bsq = 0.0
        for x in mono[s0 : s0 + blk]:
            bsq += x * x
        brms = math.sqrt(bsq / blk + 1e-12)
        blk_dbs.append(20.0 * math.log10(brms + 1e-9))
    blk_dbs.sort()
    p10_idx = min(len(blk_dbs) - 1, max(0, int(0.10 * len(blk_dbs)))) if blk_dbs else 0
    floor_p10 = blk_dbs[p10_idx] if blk_dbs else -120.0

    return {
        "channels": nch,
        "sr": sr,
        "dur_s": round(n / float(sr), 2),
        "hf_over_rms": round(hf_over_rms, 4),
        "zcr_hz": round(zcr_hz, 1),
        "floor_p10_db": round(floor_p10, 1),
        "rms_db": round(20.0 * math.log10(rms + 1e-9), 1),
        "peak_db": round(20.0 * math.log10(peak + 1e-9), 1),
    }


# =============================================================================
# Phoneme-Score Transpose Helper
# =============================================================================
def transpose_phonemes_score(spec: str, semitones: int) -> str:
    """Shift all pitched MIDI notes (> 0) in a --phonemes-score string by `semitones`."""
    if semitones == 0:
        return spec
    out_parts: List[str] = []
    for raw in spec.split(";"):
        toks = raw.strip().split()
        if len(toks) < 3:
            continue
        midi_val = float(toks[-2])
        if midi_val > 0.0:
            new_midi = midi_val + semitones
            toks[-2] = f"{new_midi:.0f}" if abs(new_midi - round(new_midi)) < 1e-3 else f"{new_midi:.1f}"
        out_parts.append(" ".join(toks))
    return "; ".join(out_parts)


def transpose_midi_csv(midi_csv: str, semitones: int) -> str:
    if semitones == 0:
        return midi_csv
    vals = [int(round(float(x.strip()) + semitones)) for x in midi_csv.split(",") if x.strip()]
    return ",".join(str(v) for v in vals)


# =============================================================================
# Render Task Spec & Parallel Rust Execution
# =============================================================================
@dataclass
class ClipSpec:
    clip_id: str          # filename stem (will be prefixed with ursula_ -> ursula_<clip_id>.wav)
    mode: str             # "sing_lyrics", "sing_ph", "play_note"
    singer: str
    flow_bin: Path = FLOW2_29_BIN
    vocoder_bin: Path = VOCOS_48K_BIN
    lyrics: str = ""
    midi_csv: str = ""
    phonemes_score: str = ""
    vowel_ph: str = ""
    midi_note: float = 64.0
    dur_s: float = 2.0
    double_track: bool = False
    breath: float = 0.18
    tension: float = 0.0
    tempo: float = 96.0
    clean_studio: float = 1.0
    refine_steps: int = 0
    refine_sigma: float = 0.08
    seed: int = 42
    # UI metadata
    slot_label: str = ""
    slot_cls: str = "new"  # "ref", "old", "new", "stereo", "sw"
    extra_note: str = ""

    @property
    def filename(self) -> str:
        return f"ursula_{self.clip_id}.wav"


@dataclass
class CardSpec:
    section: int
    title: str
    tag: str
    subtitle: str
    clips: List[ClipSpec] = field(default_factory=list)
    cols: int = 2


def run_ursula_clip(spec: ClipSpec, out_dir: Path) -> Tuple[str, Dict[str, Any]]:
    out_wav = out_dir / spec.filename
    is_flow2 = spec.flow_bin.name != "vox_flow_human.bin"

    if spec.mode == "play_note":
        cmd = [
            str(URSULA_BIN),
            "play-note",
            str(spec.flow_bin),
            str(spec.vocoder_bin),
            spec.singer,
            spec.vowel_ph,
            str(spec.midi_note),
            str(spec.dur_s),
            str(out_wav),
            "--breath", f"{spec.breath:.2f}",
            "--tension", f"{spec.tension:.2f}",
            "--seed", str(spec.seed),
        ]
        if is_flow2:
            cmd += [
                "--clean-studio", f"{spec.clean_studio:.2f}",
                "--refine-steps", str(spec.refine_steps),
                "--refine-sigma", f"{spec.refine_sigma:.3f}",
            ]
        if spec.double_track:
            cmd.append("--double-track")
    elif spec.mode == "sing_ph":
        cmd = [
            str(URSULA_BIN),
            "sing",
            str(spec.flow_bin),
            str(spec.vocoder_bin),
            spec.singer,
            str(out_wav),
            "--phonemes-score", spec.phonemes_score,
            "--breath", f"{spec.breath:.2f}",
            "--tension", f"{spec.tension:.2f}",
            "--seed", str(spec.seed),
        ]
        if is_flow2:
            cmd += [
                "--clean-studio", f"{spec.clean_studio:.2f}",
                "--refine-steps", str(spec.refine_steps),
                "--refine-sigma", f"{spec.refine_sigma:.3f}",
            ]
        if spec.double_track:
            cmd.append("--double-track")
    elif spec.mode == "sing_lyrics":
        cmd = [
            str(URSULA_BIN),
            "sing",
            str(spec.flow_bin),
            str(spec.vocoder_bin),
            spec.singer,
            spec.lyrics,
            spec.midi_csv,
            str(out_wav),
            "--breath", f"{spec.breath:.2f}",
            "--tension", f"{spec.tension:.2f}",
            "--tempo", f"{spec.tempo:.1f}",
            "--seed", str(spec.seed),
        ]
        if is_flow2:
            cmd += [
                "--clean-studio", f"{spec.clean_studio:.2f}",
                "--refine-steps", str(spec.refine_steps),
                "--refine-sigma", f"{spec.refine_sigma:.3f}",
            ]
        if spec.double_track:
            cmd.append("--double-track")
    else:
        raise ValueError(f"Unknown ClipSpec mode: {spec.mode}")

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0 or not out_wav.exists():
        raise RuntimeError(
            f"ursula failed for {spec.clip_id} (rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    metrics = analyze_wav(out_wav)
    metrics["render_s"] = round(dt, 2)
    metrics["filename"] = spec.filename
    metrics["singer"] = spec.singer
    metrics["is_retro"] = not is_flow2
    return spec.clip_id, metrics


# =============================================================================
# Build All 6 Sections of the Ursula 29-Singer Audition Room
# =============================================================================
def build_cards() -> List[CardSpec]:
    cards: List[CardSpec] = []

    # -------------------------------------------------------------------------
    # SECTION 1: Base-Mel (--refine-steps 0) vs Shallow Flow (--refine-steps 8 --refine-sigma 0.08)
    # -------------------------------------------------------------------------
    s1_score_nat = (
        "sil 0 0.24; sh ow 64 0.48; m iy 67 0.42; dh ax 65 0.28; s iy 69 0.72; "
        "sil 0 0.14; ae n d 67 0.30; l eh t 69 0.38; dh ax 67 0.26; l ay t 71 0.85; sil 0 0.34"
    )
    s1_score_alto = transpose_phonemes_score(s1_score_nat, -3)

    cards.append(CardSpec(
        section=1,
        title="Chiffon (Ref Synth Pop Soprano) — Base-Mel vs. Shallow Flow (σ=0.08)",
        tag="clean-studio 1.0 · Pure-Rust",
        subtitle='Phrase: "show me the sea, and let the light" (--phonemes-score, MIDI 64→71)',
        cols=3,
        clips=[
            ClipSpec(
                clip_id="s1_chiffon_base_mono", mode="sing_ph", singer="chiffon",
                phonemes_score=s1_score_nat, refine_steps=0, refine_sigma=0.0, clean_studio=1.0,
                slot_label="A · Base-Mel (--refine-steps 0) · Mono", slot_cls="new",
            ),
            ClipSpec(
                clip_id="s1_chiffon_flow08_mono", mode="sing_ph", singer="chiffon",
                phonemes_score=s1_score_nat, refine_steps=8, refine_sigma=0.08, clean_studio=1.0,
                slot_label="B · Shallow Flow (8 steps, σ=0.08) · Mono", slot_cls="ref",
            ),
            ClipSpec(
                clip_id="s1_chiffon_base_stereo", mode="sing_ph", singer="chiffon",
                phonemes_score=s1_score_nat, refine_steps=0, refine_sigma=0.0, clean_studio=1.0,
                double_track=True,
                slot_label="C · Base-Mel + Stereo Double-Track", slot_cls="stereo",
            ),
        ],
    ))

    cards.append(CardSpec(
        section=1,
        title="GTSinger EN-Alto-1 (Real Human Studio Alto) — Base-Mel vs. Shallow Flow (σ=0.08)",
        tag="clean-studio 1.0 · Real Human",
        subtitle='Phrase: "show me the sea, and let the light" (--phonemes-score, MIDI 61→68)',
        cols=3,
        clips=[
            ClipSpec(
                clip_id="s1_alto_base_mono", mode="sing_ph", singer="gtsinger_EN-Alto-1",
                phonemes_score=s1_score_alto, refine_steps=0, refine_sigma=0.0, clean_studio=1.0,
                slot_label="A · Base-Mel (--refine-steps 0) · Mono", slot_cls="new",
            ),
            ClipSpec(
                clip_id="s1_alto_flow08_mono", mode="sing_ph", singer="gtsinger_EN-Alto-1",
                phonemes_score=s1_score_alto, refine_steps=8, refine_sigma=0.08, clean_studio=1.0,
                slot_label="B · Shallow Flow (8 steps, σ=0.08) · Mono", slot_cls="ref",
            ),
            ClipSpec(
                clip_id="s1_alto_flow08_stereo", mode="sing_ph", singer="gtsinger_EN-Alto-1",
                phonemes_score=s1_score_alto, refine_steps=8, refine_sigma=0.08, clean_studio=1.0,
                double_track=True,
                slot_label="C · Shallow Flow (σ=0.08) + Stereo Double-Track", slot_cls="stereo",
            ),
        ],
    ))

    # -------------------------------------------------------------------------
    # SECTION 2: Exact Codex Benchmark Phrases (--phonemes-score)
    # "show me the sea", "show me the way", "so we may see"
    # across Chiffon, Organdy, EN-Alto-1, and custom_silence (Mono + Stereo!)
    # -------------------------------------------------------------------------
    codex_phrases = [
        ("sea", "show me the sea",
         "sil 0 0.24; sh ow 64 0.50; m iy 67 0.44; dh ax 65 0.28; s iy 69 0.88; sil 0 0.34"),
        ("way", "show me the way",
         "sil 0 0.24; sh ow 62 0.50; m iy 66 0.44; dh ax 64 0.28; w ey 69 0.88; sil 0 0.34"),
        ("sosee", "so we may see",
         "sil 0 0.24; s ow 64 0.48; w iy 67 0.44; m ey 69 0.48; s iy 71 0.88; sil 0 0.34"),
    ]
    codex_singers = [
        ("chiffon", "Chiffon", 0),
        ("organdy", "Organdy", 0),
        ("gtsinger_EN-Alto-1", "EN-Alto-1", -2),
        ("custom_silence", "Custom Silence", -1),
    ]
    for p_slug, p_text, p_score in codex_phrases:
        mono_clips = []
        stereo_clips = []
        for s_slug, s_disp, shift in codex_singers:
            sc = transpose_phonemes_score(p_score, shift)
            mono_clips.append(ClipSpec(
                clip_id=f"s2_{p_slug}_{s_slug.lower().replace('-', '_')}_mono",
                mode="sing_ph", singer=s_slug, phonemes_score=sc,
                refine_steps=0, clean_studio=1.0, double_track=False,
                slot_label=f"{s_disp} · Mono", slot_cls="new",
            ))
            stereo_clips.append(ClipSpec(
                clip_id=f"s2_{p_slug}_{s_slug.lower().replace('-', '_')}_stereo",
                mode="sing_ph", singer=s_slug, phonemes_score=sc,
                refine_steps=0, clean_studio=1.0, double_track=True,
                slot_label=f"{s_disp} · Stereo Double-Track", slot_cls="stereo",
            ))
        cards.append(CardSpec(
            section=2,
            title=f'Codex Benchmark: "{p_text}" (--phonemes-score)',
            tag="refine-steps 0 · clean-studio 1.0 · Mono + Stereo",
            subtitle=f"Score: {p_score}",
            cols=4,
            clips=mono_clips + stereo_clips,
        ))

    # -------------------------------------------------------------------------
    # SECTION 3: All 7 Brand-New Custom Character Voices (22..28) — Fresh EN & SV Lyrics
    # -------------------------------------------------------------------------
    custom_showcases = [
        (
            22, "custom_anyone", "Custom Anyone (EN · Deep Warm Baritone)",
            "sing_lyrics",
            "hold the light when the night is long and shadows fall",
            "50,52,54,52,50,52,55,54,52,50,48",
            "", 94.0, 0.16, 0.05,
            "Fresh English baritone phrase (MIDI 48–55)",
        ),
        (
            23, "custom_silence", "Custom Silence (EN · Crisp Sibilance SH/S/CH Specialist)",
            "sing_ph", "", "",
            "sil 0 0.24; sh iy 64 0.34; sh ih f t s 67 0.44; s ih l 65 0.30; v er 64 0.28; "
            "sh eh l z 69 0.56; sil 0 0.12; k ae ch 67 0.36; ih ng 65 0.26; sh aa r p 69 0.46; "
            "s p aa r k s 71 0.52; ih n 69 0.24; s ay 67 0.38; l ax n s 64 0.72; sil 0 0.34",
            96.0, 0.14, 0.05,
            'SH/S/CH sibilance drill: "she shifts silver shells, catching sharp sparks in silence" (MIDI 64–71)',
        ),
        (
            24, "custom_want", "Custom Want (EN · Expressive Dynamic Indie Vocal)",
            "sing_lyrics",
            "keep moving slow until the morning breaks the golden sky",
            "57,59,60,62,59,57,55,57,60,62,64",
            "", 94.0, 0.20, 0.0,
            "Fresh English dynamic indie phrase (MIDI 55–64)",
        ),
        (
            25, "custom_hereboy", "Custom Here Boy (EN · Intimate Clear Alto/Mezzo)",
            "sing_lyrics",
            "stay close beside me as the quiet river runs away",
            "62,64,66,67,66,64,62,64,67,69,67",
            "", 92.0, 0.22, -0.05,
            "Fresh English intimate alto phrase (MIDI 62–69)",
        ),
        (
            26, "custom_mystic", "Custom Mystic (EN · Resonant Theatrical Low-Mid)",
            "sing_lyrics",
            "echoes of tomorrow rise inside the ancient crystal hall",
            "55,57,59,60,59,57,55,57,60,62,59",
            "", 92.0, 0.15, 0.15,
            "Fresh English theatrical low-mid phrase (MIDI 55–62)",
        ),
        (
            27, "custom_weekend", "Custom Weekend (SV · Crisp Swedish Modern Pop)",
            "sing_ph", "", "",
            "sil 0 0.24; eh n 60 0.28; n uw 62 0.38; hh eh l y 64 0.48; iy 62 0.24; "
            "s t aa 64 0.40; d eh n 62 0.32; sil 0 0.12; y uw 65 0.38; s eh t 64 0.34; "
            "v aa k 67 0.42; n aa r 65 0.36; n uw 64 0.78; sil 0 0.34",
            98.0, 0.16, 0.0,
            'Fresh Swedish pop phrase: "en ny helg i staden, ljuset vaknar nu" (MIDI 60–67)',
        ),
        (
            28, "custom_snalla", "Custom Snalla (SV · Airy Expressive Swedish Soprano/Mezzo)",
            "sing_ph", "", "",
            "sil 0 0.24; s t aa 64 0.38; n ah 66 0.28; k v aa r 69 0.50; hh uw s 67 0.34; "
            "m eh y 66 0.48; sil 0 0.12; n eh r 64 0.32; n aa t 67 0.40; eh n 66 0.26; "
            "b l iy r 69 0.44; t ih l 67 0.28; d aa g 71 0.84; sil 0 0.34",
            94.0, 0.22, -0.05,
            'Fresh Swedish lyric: "stanna kvar hos mig, nar natten blir till dag" (MIDI 64–71)',
        ),
    ]
    for sid, slug, disp, mode, lyr, mcsv, phsc, tempo, br, ten, sub in custom_showcases:
        cards.append(CardSpec(
            section=3,
            title=f"[{sid}] {disp}",
            tag="VOXFLOW2 29-Singer + VOXVOC01 · clean-studio 1.0",
            subtitle=sub,
            cols=2,
            clips=[
                ClipSpec(
                    clip_id=f"s3_{slug}_mono", mode=mode, singer=slug,
                    lyrics=lyr, midi_csv=mcsv, phonemes_score=phsc,
                    tempo=tempo, breath=br, tension=ten,
                    refine_steps=0, clean_studio=1.0, double_track=False,
                    slot_label="Mono Lead (Studio Dry)", slot_cls="new",
                ),
                ClipSpec(
                    clip_id=f"s3_{slug}_stereo", mode=mode, singer=slug,
                    lyrics=lyr, midi_csv=mcsv, phonemes_score=phsc,
                    tempo=tempo, breath=br, tension=ten,
                    refine_steps=0, clean_studio=1.0, double_track=True,
                    slot_label="Stereo Double-Track (Dual-Seed AI Retake)", slot_cls="stereo",
                ),
            ],
        ))

    # -------------------------------------------------------------------------
    # SECTION 4: Real Human Studio Singers + GTSinger Technique Sweep
    # -------------------------------------------------------------------------
    human_singers = [
        ("gtsinger_EN-Alto-1", "GTSinger EN-Alto-1 (Real Human Alto)", "60,62,64,67,65,64,62,64,67,69"),
        ("gtsinger_EN-Tenor-1", "GTSinger EN-Tenor-1 (Real Human Tenor)", "52,55,57,60,59,57,55,57,60,62"),
        ("nus48e_ADIZ", "NUS-48E ADIZ (Real Human Female)", "60,62,64,67,65,64,62,64,67,69"),
        ("nus48e_KENN", "NUS-48E KENN (Real Human Male)", "50,52,55,57,55,53,52,55,57,59"),
    ]
    human_lyr = "stars are shining softly over quiet silver waves tonight"
    for s_slug, s_disp, mcsv in human_singers:
        clean_id = s_slug.lower().replace("-", "_")
        cards.append(CardSpec(
            section=4,
            title=f"{s_disp} — Dry Studio Synthesis",
            tag="Real Human Voicebank · clean-studio 1.0",
            subtitle=f'"{human_lyr}" (MIDI {mcsv})',
            cols=2,
            clips=[
                ClipSpec(
                    clip_id=f"s4_{clean_id}_mono", mode="sing_lyrics", singer=s_slug,
                    lyrics=human_lyr, midi_csv=mcsv, tempo=94.0,
                    refine_steps=0, clean_studio=1.0, double_track=False,
                    slot_label="Mono Lead (clean-studio 1.0)", slot_cls="new",
                ),
                ClipSpec(
                    clip_id=f"s4_{clean_id}_stereo", mode="sing_lyrics", singer=s_slug,
                    lyrics=human_lyr, midi_csv=mcsv, tempo=94.0,
                    refine_steps=0, clean_studio=1.0, double_track=True,
                    slot_label="Stereo Double-Track", slot_cls="stereo",
                ),
            ],
        ))

    # GTSinger Technique Sweep: Breathy -> Clear -> Pharyngeal Belt
    tech_lyr = "rise above the storm and feel the fire burn inside"
    for s_slug, s_disp, mcsv in [
        ("gtsinger_EN-Alto-1", "GTSinger EN-Alto-1", "60,62,64,67,69,67,65,67,69,71"),
        ("gtsinger_EN-Tenor-1", "GTSinger EN-Tenor-1", "53,55,57,60,62,60,58,60,62,64"),
    ]:
        cid = s_slug.lower().replace("-", "_")
        cards.append(CardSpec(
            section=4,
            title=f"GTSinger Technique Sweep — {s_disp} (Breathy → Clear → Pharyngeal Belt)",
            tag="Breath & Tension Control Sweep",
            subtitle=f'Same score & seed across 3 vocal techniques: "{tech_lyr}"',
            cols=3,
            clips=[
                ClipSpec(
                    clip_id=f"s4_tech_{cid}_breathy", mode="sing_lyrics", singer=s_slug,
                    lyrics=tech_lyr, midi_csv=mcsv, tempo=92.0,
                    breath=0.80, tension=-0.30, refine_steps=0, clean_studio=1.0,
                    slot_label="A · Breathy (breath=0.80, tension=-0.30)", slot_cls="ref",
                ),
                ClipSpec(
                    clip_id=f"s4_tech_{cid}_clear", mode="sing_lyrics", singer=s_slug,
                    lyrics=tech_lyr, midi_csv=mcsv, tempo=92.0,
                    breath=0.15, tension=0.00, refine_steps=0, clean_studio=1.0,
                    slot_label="B · Clear Studio (breath=0.15, tension=0.00)", slot_cls="new",
                ),
                ClipSpec(
                    clip_id=f"s4_tech_{cid}_pharyngeal", mode="sing_lyrics", singer=s_slug,
                    lyrics=tech_lyr, midi_csv=mcsv, tempo=92.0,
                    breath=0.06, tension=0.80, refine_steps=0, clean_studio=1.0,
                    slot_label="C · Pharyngeal Belt (breath=0.06, tension=+0.80)", slot_cls="old",
                ),
            ],
        ))

    # -------------------------------------------------------------------------
    # SECTION 5: Live Playable Vocal Instrument (`ursula play-note`) + Retro Vocalizer (`VOXNSF01`)
    # -------------------------------------------------------------------------
    play_voices = [
        ("custom_silence", "Custom Silence (MIDI 65 · F4)", 65.0),
        ("gtsinger_EN-Alto-1", "GTSinger EN-Alto-1 (MIDI 64 · E4)", 64.0),
        ("chiffon", "Chiffon (MIDI 67 · G4)", 67.0),
    ]
    for s_slug, s_disp, midi_n in play_voices:
        cid = s_slug.lower().replace("-", "_")
        pn_clips = []
        for ph_code, ph_lbl in [("aa", "Sustained /aa/"), ("iy", "Sustained /iy/"), ("uw", "Sustained /uw/"), ("sh aa", "Onset /sh aa/")]:
            ph_id = ph_code.replace(" ", "_")
            pn_clips.append(ClipSpec(
                clip_id=f"s5_pn_{cid}_{ph_id}", mode="play_note", singer=s_slug,
                vowel_ph=ph_code, midi_note=midi_n, dur_s=2.0,
                refine_steps=0, clean_studio=1.0,
                slot_label=f"{ph_lbl} · 2.0s", slot_cls="new",
            ))
        cards.append(CardSpec(
            section=5,
            title=f"Live Playable Note (`ursula play-note`) — {s_disp}",
            tag="Real-Time Sustained Vocal Synth",
            subtitle="Direct vowel & consonant-onset sustained notes rendered natively in pure Rust",
            cols=4,
            clips=pn_clips,
        ))

    # Side-by-side Ursula Studio (VOXFLOW2 + VOXVOC01) vs Retro Vocalizer (VOXFLOW1 + VOXNSF01)
    retro_lyr = "show me the way across the silver ocean light"
    cards.append(CardSpec(
        section=5,
        title="Ursula Studio (VOXFLOW2 + VOXVOC01) vs. Retro Vocalizer (VOXFLOW1 + VOXNSF01)",
        tag="Generational Leap A/B",
        subtitle=f'Exact same lyrics & MIDI rendered through both engines: "{retro_lyr}"',
        cols=4,
        clips=[
            ClipSpec(
                clip_id="s5_retro_chiffon_nsf", mode="sing_lyrics", singer="chiffon",
                flow_bin=RETRO_FLOW_BIN, vocoder_bin=RETRO_NSF_BIN,
                lyrics=retro_lyr, midi_csv="64,65,67,69,67,65,64,67,69", tempo=94.0,
                slot_label="Chiffon · Retro VOXNSF01 (1.0 MB)", slot_cls="old",
            ),
            ClipSpec(
                clip_id="s5_studio_chiffon_vocos", mode="sing_lyrics", singer="chiffon",
                flow_bin=FLOW2_29_BIN, vocoder_bin=VOCOS_48K_BIN,
                lyrics=retro_lyr, midi_csv="64,65,67,69,67,65,64,67,69", tempo=94.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="Chiffon · Ursula Studio VOXVOC01", slot_cls="new",
            ),
            ClipSpec(
                clip_id="s5_retro_alto_nsf", mode="sing_lyrics", singer="gtsinger_EN-Alto-1",
                flow_bin=RETRO_FLOW_BIN, vocoder_bin=RETRO_NSF_BIN,
                lyrics=retro_lyr, midi_csv="61,62,64,66,64,62,61,64,66", tempo=94.0,
                slot_label="EN-Alto-1 · Retro VOXNSF01 (1.0 MB)", slot_cls="old",
            ),
            ClipSpec(
                clip_id="s5_studio_alto_vocos", mode="sing_lyrics", singer="gtsinger_EN-Alto-1",
                flow_bin=FLOW2_29_BIN, vocoder_bin=VOCOS_48K_BIN,
                lyrics=retro_lyr, midi_csv="61,62,64,66,64,62,61,64,66", tempo=94.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="EN-Alto-1 · Ursula Studio VOXVOC01", slot_cls="new",
            ),
        ],
    ))

    # -------------------------------------------------------------------------
    # SECTION 6: Cross-Singer & Cross-Lingual Song-Swap Showcase ("Singing Each Other's Songs")
    # -------------------------------------------------------------------------
    # Song A: custom_silence's SH/S/CH calibration verse
    song_a_ph = (
        "sil 0 0.22; sh iy 64 0.34; sh ih f t s 67 0.44; s ao f t 65 0.42; "
        "sh ae 67 0.32; d ow z 64 0.42; sil 0 0.10; "
        "ax 62 0.20; k r ao s 65 0.42; s ih k s 67 0.42; s ih l 69 0.32; v er 67 0.28; "
        "sh iy t s 69 0.78; sil 0 0.32"
    )
    cards.append(CardSpec(
        section=6,
        title="Song A — `custom_silence`'s SH/S/CH Calibration Verse (Cross-Singer & SV→EN)",
        tag="Cross-Lingual Disentanglement",
        subtitle='Lyrics: "she shifts soft shadows across six silver sheets" (--phonemes-score)',
        cols=4,
        clips=[
            ClipSpec(
                clip_id="s6_songA_custom_snalla", mode="sing_ph", singer="custom_snalla",
                phonemes_score=transpose_phonemes_score(song_a_ph, 1),
                refine_steps=0, clean_studio=1.0,
                slot_label="Custom Snalla (Swedish Voice → English!)", slot_cls="sw",
            ),
            ClipSpec(
                clip_id="s6_songA_custom_mystic", mode="sing_ph", singer="custom_mystic",
                phonemes_score=transpose_phonemes_score(song_a_ph, -7),
                refine_steps=0, clean_studio=1.0,
                slot_label="Custom Mystic (Theatrical Low-Mid)", slot_cls="new",
            ),
            ClipSpec(
                clip_id="s6_songA_en_alto_1", mode="sing_ph", singer="gtsinger_EN-Alto-1",
                phonemes_score=transpose_phonemes_score(song_a_ph, -2),
                refine_steps=0, clean_studio=1.0,
                slot_label="GTSinger EN-Alto-1 (Real Human)", slot_cls="ref",
            ),
            ClipSpec(
                clip_id="s6_songA_chiffon", mode="sing_ph", singer="chiffon",
                phonemes_score=song_a_ph,
                refine_steps=0, clean_studio=1.0,
                slot_label="Chiffon (Ref Synth Soprano)", slot_cls="stereo",
            ),
        ],
    ))

    # Song B: custom_snalla's Swedish chorus ("snalla skynda inte jag ar nastan klar")
    song_b_ph = (
        "sil 0 0.22; s n eh 66 0.38; l ah 64 0.30; "
        "sh uw n 67 0.40; d ah 66 0.28; "
        "ih n 69 0.36; t eh 67 0.36; sil 0 0.12; "
        "y aa g 64 0.36; eh r 66 0.30; "
        "n eh s 67 0.38; t ah n 69 0.32; "
        "k l aa r 71 0.84; sil 0 0.32"
    )
    cards.append(CardSpec(
        section=6,
        title="Song B — `custom_snalla`'s Swedish Chorus (EN→SV Zero-Shot Cross-Lingual!)",
        tag="English Voices Singing Swedish!",
        subtitle='Lyrics: "snalla skynda inte jag ar nastan klar" (--phonemes-score: s n eh l ah / sh uw n d ah / ih n t eh / y aa g / eh r / n eh s t ah n / k l aa r)',
        cols=4,
        clips=[
            ClipSpec(
                clip_id="s6_songB_custom_want", mode="sing_ph", singer="custom_want",
                phonemes_score=transpose_phonemes_score(song_b_ph, -7),
                refine_steps=0, clean_studio=1.0,
                slot_label="Custom Want (English Voice → Swedish!)", slot_cls="sw",
            ),
            ClipSpec(
                clip_id="s6_songB_custom_silence", mode="sing_ph", singer="custom_silence",
                phonemes_score=transpose_phonemes_score(song_b_ph, -1),
                refine_steps=0, clean_studio=1.0,
                slot_label="Custom Silence (English Voice → Swedish!)", slot_cls="sw",
            ),
            ClipSpec(
                clip_id="s6_songB_organdy", mode="sing_ph", singer="organdy",
                phonemes_score=song_b_ph,
                refine_steps=0, clean_studio=1.0,
                slot_label="Organdy (Ref Synth → Swedish!)", slot_cls="stereo",
            ),
            ClipSpec(
                clip_id="s6_songB_custom_snalla", mode="sing_ph", singer="custom_snalla",
                phonemes_score=song_b_ph,
                refine_steps=0, clean_studio=1.0,
                slot_label="Custom Snalla (Original Swedish Voice)", slot_cls="new",
            ),
        ],
    ))

    # Song C: custom_want's chorus
    song_c_lyr = "i like going slow and once i am there i do not let go"
    song_c_midi = "57,59,60,62,64,62,60,59,60,62,60,59,57,59,60"
    cards.append(CardSpec(
        section=6,
        title="Song C — `custom_want`'s Chorus (Real Human + Custom + Ref Synth Swap)",
        tag="Zero-Sample Song Swap",
        subtitle=f'Lyrics: "{song_c_lyr}"',
        cols=3,
        clips=[
            ClipSpec(
                clip_id="s6_songC_en_tenor_1", mode="sing_lyrics", singer="gtsinger_EN-Tenor-1",
                lyrics=song_c_lyr, midi_csv=transpose_midi_csv(song_c_midi, -2), tempo=98.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="GTSinger EN-Tenor-1 (Real Human Tenor)", slot_cls="ref",
            ),
            ClipSpec(
                clip_id="s6_songC_custom_hereboy", mode="sing_lyrics", singer="custom_hereboy",
                lyrics=song_c_lyr, midi_csv=transpose_midi_csv(song_c_midi, +5), tempo=98.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="Custom Here Boy (Intimate Alto)", slot_cls="new",
            ),
            ClipSpec(
                clip_id="s6_songC_flannel", mode="sing_lyrics", singer="flannel",
                lyrics=song_c_lyr, midi_csv=transpose_midi_csv(song_c_midi, -2), tempo=98.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="Flannel (Ref Synth Pop/Rock Tenor)", slot_cls="stereo",
            ),
        ],
    ))

    # Song D: custom_anyone's chorus
    song_d_lyr = "anything that i am anything i become i can be anyone"
    song_d_midi = "62,64,66,64,62,64,67,66,64,62,64,66,67,66,64"
    cards.append(CardSpec(
        section=6,
        title="Song D — `custom_anyone`'s Chorus (Swedish→English + Real Human Swap)",
        tag="SV→EN & NUS-48E Real Human",
        subtitle=f'Lyrics: "{song_d_lyr}"',
        cols=3,
        clips=[
            ClipSpec(
                clip_id="s6_songD_custom_weekend", mode="sing_lyrics", singer="custom_weekend",
                lyrics=song_d_lyr, midi_csv=song_d_midi, tempo=98.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="Custom Weekend (Swedish Voice → English!)", slot_cls="sw",
            ),
            ClipSpec(
                clip_id="s6_songD_custom_hereboy", mode="sing_lyrics", singer="custom_hereboy",
                lyrics=song_d_lyr, midi_csv=transpose_midi_csv(song_d_midi, +2), tempo=98.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="Custom Here Boy (English Alto)", slot_cls="new",
            ),
            ClipSpec(
                clip_id="s6_songD_adiz", mode="sing_lyrics", singer="nus48e_ADIZ",
                lyrics=song_d_lyr, midi_csv=song_d_midi, tempo=98.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="NUS-48E ADIZ (Real Human Studio)", slot_cls="ref",
            ),
        ],
    ))

    # Song E: custom_mystic's chorus
    song_e_lyr = "living in the present and walking in the future stepping in the future"
    song_e_midi = "50,52,53,55,53,52,50,52,53,55,57,55,53,55,57,55"
    cards.append(CardSpec(
        section=6,
        title="Song E — `custom_mystic`'s Chorus (Baritone / R&B / NUS-48E Male Swap)",
        tag="Low-Mid Male Voice Swap",
        subtitle=f'Lyrics: "{song_e_lyr}"',
        cols=3,
        clips=[
            ClipSpec(
                clip_id="s6_songE_custom_anyone", mode="sing_lyrics", singer="custom_anyone",
                lyrics=song_e_lyr, midi_csv=transpose_midi_csv(song_e_midi, -2), tempo=102.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="Custom Anyone (Deep Baritone)", slot_cls="new",
            ),
            ClipSpec(
                clip_id="s6_songE_velour", mode="sing_lyrics", singer="velour",
                lyrics=song_e_lyr, midi_csv=transpose_midi_csv(song_e_midi, +3), tempo=102.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="Velour (Ref Synth R&B Baritenor)", slot_cls="stereo",
            ),
            ClipSpec(
                clip_id="s6_songE_kenn", mode="sing_lyrics", singer="nus48e_KENN",
                lyrics=song_e_lyr, midi_csv=transpose_midi_csv(song_e_midi, +2), tempo=102.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="NUS-48E KENN (Real Human Male)", slot_cls="ref",
            ),
        ],
    ))

    # Song F: custom_hereboy's hook
    song_f_lyr = "if you would only see me i am right here boy"
    song_f_midi = "64,66,67,69,67,66,64,62,64,67,69,67"
    cards.append(CardSpec(
        section=6,
        title="Song F — `custom_hereboy`'s Hook (Pop Sibilance / Soprano / Real Human Swap)",
        tag="Hook Timbre Comparison",
        subtitle=f'Lyrics: "{song_f_lyr}"',
        cols=3,
        clips=[
            ClipSpec(
                clip_id="s6_songF_custom_silence", mode="sing_lyrics", singer="custom_silence",
                lyrics=song_f_lyr, midi_csv=song_f_midi, tempo=94.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="Custom Silence (Crisp Pop Female)", slot_cls="new",
            ),
            ClipSpec(
                clip_id="s6_songF_chiffon", mode="sing_lyrics", singer="chiffon",
                lyrics=song_f_lyr, midi_csv=transpose_midi_csv(song_f_midi, +1), tempo=94.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="Chiffon (Ref Synth Pop Soprano)", slot_cls="stereo",
            ),
            ClipSpec(
                clip_id="s6_songF_en_alto_1", mode="sing_lyrics", singer="gtsinger_EN-Alto-1",
                lyrics=song_f_lyr, midi_csv=transpose_midi_csv(song_f_midi, -2), tempo=94.0,
                refine_steps=0, clean_studio=1.0,
                slot_label="GTSinger EN-Alto-1 (Real Human Alto)", slot_cls="ref",
            ),
        ],
    ))

    return cards


# =============================================================================
# HTML Generator
# =============================================================================
SECTION_HEADERS = {
    1: ("Section 1 · Base-Mel vs. Shallow Flow (σ=0.08)",
        "Compare deterministic Base-Mel (--refine-steps 0) against 8-step RK2 Shallow Flow (--refine-steps 8 --refine-sigma 0.08) on both Ref Synth and Real Human voices."),
    2: ("Section 2 · Exact Codex Benchmark Phrases (--phonemes-score)",
        'Exact phonetic scores ("show me the sea", "show me the way", "so we may see") across Chiffon, Organdy, Real Human EN-Alto-1, and Custom Silence in both Mono and Stereo Double-Track.'),
    3: ("Section 3 · All 7 Brand-New Custom Character Voices (IDs 22..28)",
        "Fresh English & Swedish lyrics rendered natively by pure-Rust VOXFLOW2 (29 singers) + VOXVOC01 with dead-silent studio floors (--clean-studio 1.0) in Mono Lead and Stereo Dual-Seed Retake."),
    4: ("Section 4 · Real Human Studio Singers & GTSinger Technique Sweep",
        "Zero-forgetting verification on Real Human singers (GTSinger EN-Alto-1, EN-Tenor-1, NUS-48E ADIZ, KENN) plus continuous Breathy → Clear → Pharyngeal Belt control sweeps."),
    5: ("Section 5 · Live Playable Vocal Instrument (`ursula play-note`) & Retro Vocalizer Showcase",
        "Direct real-time sustained notes (/aa/, /iy/, /uw/, /sh aa/) plus an apples-to-apples leap from 1.0 MB Retro Vocalizer (VOXFLOW1 + VOXNSF01) to Ursula Studio (VOXFLOW2 + VOXVOC01)."),
    6: ("Section 6 · Cross-Singer & Cross-Lingual Song-Swap Showcase (\"Singing Each Other's Songs\")",
        "Zero-sample timbre, lyric, and language disentanglement: Swedish voices singing English, English & Ref Synth voices singing Swedish (\"snalla skynda inte jag ar nastan klar\"), and real humans performing Custom hooks."),
}


def render_html(
    cards: List[CardSpec],
    clip_metrics: Dict[str, Dict[str, Any]],
    report: Optional[Dict[str, Any]],
    cache_bust: int,
) -> str:
    # Summarize acoustic verification across all Studio (VOXFLOW2+VOXVOC01) clips
    studio_ms = [m for m in clip_metrics.values() if not m.get("is_retro")]
    med_hf = sorted(m["hf_over_rms"] for m in studio_ms)[len(studio_ms) // 2] if studio_ms else 0.0
    max_hf = max((m["hf_over_rms"] for m in studio_ms), default=0.0)
    med_zcr = sorted(m["zcr_hz"] for m in studio_ms)[len(studio_ms) // 2] if studio_ms else 0.0
    med_floor = sorted(m["floor_p10_db"] for m in studio_ms)[len(studio_ms) // 2] if studio_ms else -100.0
    min_floor = min((m["floor_p10_db"] for m in studio_ms), default=-100.0)

    pills = [
        '<span class="pill green">29 Singers · Pure-Rust Zero-Dep Engine</span>',
        f'<span class="pill">VOXFLOW2 29-Singer ({FLOW2_29_BIN.stat().st_size / 1e6:.2f} MB FP16) + VOXVOC01 48 kHz</span>',
        f'<span class="pill green">{len(clip_metrics)} Native Rust Clips · Median hf/rms {med_hf:.3f} (max {max_hf:.3f})</span>',
        f'<span class="pill green">Median Studio Floor p10: {med_floor:.1f} dB (min {min_floor:.1f} dB) · Median ZCR {med_zcr:.0f} Hz</span>',
    ]

    metrics_banner = ""
    if report and "final_best_metrics" in report:
        fm = report["final_best_metrics"]
        bm = report.get("baseline_step0_metrics", {})
        s7 = fm["custom7"]
        sv = fm["refsynth"]
        hu = fm["human_combined"]
        s7_0 = bm.get("custom7", {})
        pills.append(
            f'<span class="pill purple">Custom-7 Held-Out Base-Mel: {s7_0.get("base_mel_l1", 0):.3f} → {s7["base_mel_l1"]:.3f} · F0 {s7["f0_cents_mae"]:.1f}c · UV {s7["uv_acc_pct"]:.1f}%</span>'
        )
        pills.append(
            f'<span class="pill green">Base-22 Preserved · Ref Synth {sv["base_mel_l1"]:.3f} · Human {hu["base_mel_l1"]:.3f}</span>'
        )

        # Compact per-singer Custom-7 convergence table
        rows_html = []
        for slug, sm in fm.get("custom_per_singer", {}).items():
            b0 = s7_0_p = bm.get("custom_per_singer", {}).get(slug, {})
            rows_html.append(
                f"<tr><td><code>[{sm['singer_id']}] {html.escape(slug)}</code></td>"
                f"<td>{b0.get('base_mel_l1', 0):.3f} → <b>{sm['base_mel_l1']:.3f}</b></td>"
                f"<td>{b0.get('mel_l1_e2e', 0):.3f} → <b>{sm['mel_l1_e2e']:.3f}</b></td>"
                f"<td>{b0.get('f0_cents_mae', 0):.1f}c → <b>{sm['f0_cents_mae']:.1f}c</b></td>"
                f"<td>{b0.get('uv_acc_pct', 0):.1f}% → <b>{sm['uv_acc_pct']:.1f}%</b></td></tr>"
            )
        metrics_banner = f"""
<details class="metrics-box">
  <summary>Held-Out 29-Singer Convergence &amp; Zero-Forgetting Report (Step 0 → Step {report.get('best_step', 2200)}, {report.get('best_source', 'ema')})</summary>
  <div class="mgrid">
    <div class="mcard"><b>Custom-7 Held-Out (7 voices)</b><div>Base-Mel L1: {s7_0.get('base_mel_l1', 0):.4f} → <span class="hi">{s7['base_mel_l1']:.4f}</span></div><div>F0 MAE: {s7_0.get('f0_cents_mae', 0):.1f}c → <span class="hi">{s7['f0_cents_mae']:.1f}c</span> · UV: <span class="hi">{s7['uv_acc_pct']:.2f}%</span></div></div>
    <div class="mcard"><b>Ref Synth Held-Out (24 files)</b><div>Base-Mel L1: {bm.get('refsynth', {}).get('base_mel_l1', 0):.4f} → <span class="hi">{sv['base_mel_l1']:.4f}</span></div><div>F0 MAE: <span class="hi">{sv['f0_cents_mae']:.1f}c</span> · UV: <span class="hi">{sv['uv_acc_pct']:.2f}%</span></div></div>
    <div class="mcard"><b>Real Human Held-Out (12 files)</b><div>Base-Mel L1: {bm.get('human_combined', {}).get('base_mel_l1', 0):.4f} → <span class="hi">{hu['base_mel_l1']:.4f}</span></div><div>F0 MAE: <span class="hi">{hu['f0_cents_mae']:.1f}c</span> · UV: <span class="hi">{hu['uv_acc_pct']:.2f}%</span></div></div>
  </div>
  <table class="mtable">
    <thead><tr><th>Custom Voice</th><th>Base-Mel L1</th><th>Refined Mel L1 (σ=0.08)</th><th>F0 Cents MAE</th><th>UV Acc</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</details>
"""

    sections_html: List[str] = []
    for sec_num in (1, 2, 3, 4, 5, 6):
        sec_title, sec_desc = SECTION_HEADERS[sec_num]
        sec_cards = [c for c in cards if c.section == sec_num]
        card_blocks: List[str] = []
        for card in sec_cards:
            slot_blocks: List[str] = []
            for cl in card.clips:
                m = clip_metrics[cl.clip_id]
                ch_tag = "STEREO" if m["channels"] == 2 else "MONO"
                meta_txt = (
                    f"{ch_tag} · {m['dur_s']:.2f}s · hf/rms {m['hf_over_rms']:.3f} · "
                    f"ZCR {m['zcr_hz']:.0f} Hz · p10 {m['floor_p10_db']:.1f} dB"
                )
                slot_blocks.append(
                    f'<div class="slot {cl.slot_cls}">'
                    f'<div class="lbl">{html.escape(cl.slot_label)}</div>'
                    f'<audio controls preload="none" src="ab_clips/{html.escape(cl.filename)}?v={cache_bust}"></audio>'
                    f'<div class="smeta">{html.escape(meta_txt)}</div>'
                    f'</div>'
                )
            card_blocks.append(
                f'<div class="card">'
                f'<div class="title"><span>{html.escape(card.title)}</span>'
                f'<span class="tag">{html.escape(card.tag)}</span></div>'
                f'<div class="meta">{html.escape(card.subtitle)}</div>'
                f'<div class="slots cols-{card.cols}">{"".join(slot_blocks)}</div>'
                f'</div>'
            )
        sections_html.append(
            f'<section id="sec-{sec_num}">'
            f'<h2>{html.escape(sec_title)}</h2>'
            f'<p class="sec-desc">{html.escape(sec_desc)}</p>'
            f'<div class="grid">{"".join(card_blocks)}</div>'
            f'</section>'
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>URSULA · 29-Singer Neural Vocal Studio A/B &amp; Song-Swap Audition Room</title>
<style>
  :root {{
    --bg:#070a11; --card:#101726; --border:rgba(160,185,225,0.16);
    --text:#e8effc; --dim:#8a9bb8;
    --ref:#38bdf8; --old:#f59e0b; --new:#10b981; --stereo:#a78bfa; --sw:#f472b6;
  }}
  * {{ box-sizing:border-box; }}
  body {{
    margin:0; padding:26px 20px 80px;
    background:radial-gradient(ellipse 85% 45% at 50% 0%, #13223b 0%, #070a11 65%, #04060a 100%);
    color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","Inter",sans-serif;
    max-width:1320px; margin-inline:auto;
  }}
  h1 {{
    margin:0 0 8px; font-size:26px; letter-spacing:-0.01em;
    background:linear-gradient(90deg,#ffffff,#38bdf8 40%,#34d399 72%,#f472b6 100%);
    -webkit-background-clip:text; background-clip:text; color:transparent;
  }}
  h2 {{
    margin:34px 0 6px; font-size:13.5px; text-transform:uppercase; letter-spacing:0.11em;
    color:#7dd3fc; border-bottom:1px solid var(--border); padding-bottom:6px;
  }}
  .lead {{ color:var(--dim); margin:0 0 16px; font-size:14px; line-height:1.55; }}
  .sec-desc {{ color:var(--dim); margin:0 0 14px; font-size:13px; line-height:1.5; }}
  .nav {{ display:flex; gap:16px; margin-bottom:14px; font-size:13px; flex-wrap:wrap; align-items:center; }}
  .nav a {{ color:var(--ref); text-decoration:none; font-weight:600; }}
  .nav a:hover {{ text-decoration:underline; }}
  .jumps {{ display:flex; gap:8px; flex-wrap:wrap; margin:10px 0 18px; }}
  .jumps a {{
    font-size:11.5px; padding:4px 10px; border-radius:8px; text-decoration:none;
    background:rgba(255,255,255,0.05); border:1px solid var(--border); color:#cbd5e1;
  }}
  .jumps a:hover {{ border-color:var(--ref); color:#fff; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; }}
  .pill {{
    font-size:11.5px; font-family:ui-monospace,Menlo,monospace; padding:4px 10px; border-radius:999px;
    background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.28); color:#bae6fd;
  }}
  .pill.green {{ background:rgba(16,185,129,0.15); border-color:rgba(16,185,129,0.38); color:#a7f3d0; }}
  .pill.purple {{ background:rgba(167,139,250,0.16); border-color:rgba(167,139,250,0.40); color:#ddd6fe; }}
  .metrics-box {{
    background:rgba(13,22,38,0.85); border:1px solid var(--border); border-radius:12px;
    padding:12px 16px; margin-bottom:20px;
  }}
  .metrics-box summary {{ cursor:pointer; font-weight:600; font-size:13px; color:#a7f3d0; }}
  .mgrid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin:12px 0; }}
  .mcard {{ background:#090e17; border:1px solid var(--border); border-radius:8px; padding:10px 12px; font-size:12px; line-height:1.5; }}
  .mcard .hi {{ color:#34d399; font-weight:700; font-family:ui-monospace,Menlo,monospace; }}
  .mtable {{ width:100%; border-collapse:collapse; font-size:12px; font-family:ui-monospace,Menlo,monospace; margin-top:8px; }}
  .mtable th, .mtable td {{ text-align:left; padding:5px 8px; border-bottom:1px solid rgba(160,185,225,0.10); }}
  .mtable th {{ color:#7dd3fc; font-weight:600; }}
  .grid {{ display:grid; grid-template-columns:1fr; gap:14px; }}
  .card {{
    background:linear-gradient(180deg,rgba(20,33,52,0.78),rgba(8,12,21,0.95));
    border:1px solid var(--border); border-radius:12px; padding:14px 16px;
  }}
  .title {{
    font-weight:700; font-size:15px; margin-bottom:4px;
    display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;
  }}
  .tag {{
    font-size:11px; font-family:ui-monospace,Menlo,monospace; color:#a7f3d0;
    background:rgba(16,185,129,0.16); padding:2px 9px; border-radius:999px;
  }}
  .meta {{ font-size:12px; font-family:ui-monospace,Menlo,monospace; color:#93c5fd; margin-bottom:10px; }}
  .slots {{ display:grid; gap:10px; }}
  .slots.cols-2 {{ grid-template-columns:repeat(2,1fr); }}
  .slots.cols-3 {{ grid-template-columns:repeat(3,1fr); }}
  .slots.cols-4 {{ grid-template-columns:repeat(4,1fr); }}
  @media (max-width:960px) {{
    .slots.cols-4 {{ grid-template-columns:repeat(2,1fr); }}
    .slots.cols-3, .mgrid {{ grid-template-columns:1fr; }}
  }}
  @media (max-width:620px) {{
    .slots.cols-2, .slots.cols-4 {{ grid-template-columns:1fr; }}
  }}
  .slot {{
    background:#090e17; border:1px solid rgba(160,185,225,0.14); border-radius:8px; padding:9px 10px;
  }}
  .slot.ref .lbl {{ color:var(--ref); }}
  .slot.old .lbl {{ color:var(--old); }}
  .slot.new .lbl {{ color:var(--new); }}
  .slot.stereo .lbl {{ color:var(--stereo); }}
  .slot.sw .lbl {{ color:var(--sw); }}
  .lbl {{ font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:6px; }}
  .smeta {{ font-size:10.5px; font-family:ui-monospace,Menlo,monospace; color:var(--dim); margin-top:5px; }}
  audio {{ width:100%; height:32px; }}
</style>
</head>
<body>
<div class="nav">
  <a href="vocal_studio.html">✦ VRIL Vocal Studio</a>
  <a href="vox_vocos_gate1_ab.html">← Gate 1 Vocoder A/B</a>
  <a href="/">← PMS Studio</a>
</div>
<h1>URSULA · 29-SINGER NEURAL VOCAL STUDIO &amp; CROSS-LINGUAL SONG-SWAP ROOM</h1>
<div class="pills">{''.join(pills)}</div>
<p class="lead">Every clip below is synthesized natively at <b>48 kHz</b> by our zero-dependency Pure-Rust <code>ursula</code> engine running <b><code>ursula_flow2_29.bin</code></b> (6-Layer RoPE Conformer <code>VOXFLOW2</code>, 29 singers: 8 Ref Synth + 12 NUS-48E + 2 GTSinger + 7 Custom English/Swedish character voices) into <b><code>ursula_vocos_48k.bin</code></b> (<code>VOXVOC01</code> HNM-Vocos).</p>

<div class="jumps">
  <a href="#sec-1">1 · Base-Mel vs Shallow Flow</a>
  <a href="#sec-2">2 · Codex Benchmarks</a>
  <a href="#sec-3">3 · 7 Custom Character Voices</a>
  <a href="#sec-4">4 · Real Humans &amp; Technique Sweep</a>
  <a href="#sec-5">5 · Live Play-Note &amp; Retro A/B</a>
  <a href="#sec-6">6 · Cross-Lingual Song-Swap</a>
</div>

{metrics_banner}
{''.join(sections_html)}

<script>
document.addEventListener('play', e => {{
  document.querySelectorAll('audio').forEach(a => {{
    if (a !== e.target) {{ a.pause(); a.currentTime = 0; }}
  }});
}}, true);
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Ursula 29-singer Studio A/B & Song-Swap Audition Room")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-mirror", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    for p in (URSULA_BIN, FLOW2_29_BIN, VOCOS_48K_BIN, RETRO_FLOW_BIN, RETRO_NSF_BIN):
        if not p.exists():
            raise FileNotFoundError(f"Required asset missing: {p}")

    STUDIO_CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    cards = build_cards()
    all_clips: List[ClipSpec] = []
    seen_ids = set()
    for c in cards:
        for cl in c.clips:
            if cl.clip_id in seen_ids:
                raise ValueError(f"Duplicate clip_id: {cl.clip_id}")
            seen_ids.add(cl.clip_id)
            all_clips.append(cl)

    print(f"[ursula-ab] Rendering {len(all_clips)} clips via Pure-Rust `ursula` ({args.workers} workers)...", flush=True)

    clip_metrics: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_ursula_clip, cl, STUDIO_CLIPS_DIR): cl for cl in all_clips}
        done = 0
        for fut in as_completed(futs):
            cid, met = fut.result()
            clip_metrics[cid] = met
            done += 1
            if done % 15 == 0 or done == len(all_clips):
                print(f"  rendered {done:3d}/{len(all_clips)} ({cid}: {met['dur_s']:.2f}s, hf/rms={met['hf_over_rms']:.3f}, p10={met['floor_p10_db']:.1f} dB)", flush=True)

    report = json.loads(REPORT_JSON.read_text(encoding="utf-8")) if REPORT_JSON.exists() else None
    cache_bust = int(time.time())
    html_out = render_html(cards, clip_metrics, report, cache_bust)

    STUDIO_HTML.write_text(html_out, encoding="utf-8")
    print(f"[ursula-ab] Wrote {STUDIO_HTML}", flush=True)

    # Write verification JSON summary inside ursula/studio/
    studio_ms = [m for m in clip_metrics.values() if not m.get("is_retro")]
    retro_ms = [m for m in clip_metrics.values() if m.get("is_retro")]
    hf_vals = sorted(m["hf_over_rms"] for m in studio_ms)
    zcr_vals = sorted(m["zcr_hz"] for m in studio_ms)
    p10_vals = sorted(m["floor_p10_db"] for m in studio_ms)
    summary = {
        "n_clips_total": len(clip_metrics),
        "n_studio_clips": len(studio_ms),
        "n_retro_clips": len(retro_ms),
        "studio_hf_over_rms_median": hf_vals[len(hf_vals) // 2],
        "studio_hf_over_rms_max": max(hf_vals),
        "studio_zcr_hz_median": zcr_vals[len(zcr_vals) // 2],
        "studio_floor_p10_db_median": p10_vals[len(p10_vals) // 2],
        "studio_floor_p10_db_min": min(p10_vals),
        "studio_floor_p10_db_max": max(p10_vals),
        "retro_hf_over_rms_mean": round(sum(m["hf_over_rms"] for m in retro_ms) / max(len(retro_ms), 1), 4),
        "clips": clip_metrics,
    }
    (STUDIO_DIR / "ursula_ab_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Mirror to /Users/xmacbookm5/Projects/pms-education/docs/pms-studio/
    if not args.skip_mirror:
        PMS_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        for cl in all_clips:
            shutil.copy2(STUDIO_CLIPS_DIR / cl.filename, PMS_CLIPS_DIR / cl.filename)
        shutil.copy2(STUDIO_HTML, PMS_HTML)
        print(f"[ursula-ab] Mirrored {len(all_clips)} clips + HTML -> {PMS_HTML}", flush=True)

    print(
        f"\n[VERIFY] {len(studio_ms)} Studio clips | "
        f"hf/rms median={summary['studio_hf_over_rms_median']:.4f} max={summary['studio_hf_over_rms_max']:.4f} | "
        f"ZCR median={summary['studio_zcr_hz_median']:.1f} Hz | "
        f"floor_p10 median={summary['studio_floor_p10_db_median']:.1f} dB "
        f"(range [{summary['studio_floor_p10_db_min']:.1f}, {summary['studio_floor_p10_db_max']:.1f}] dB) | "
        f"elapsed {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
