#!/usr/bin/env python3
"""
Ingest & preprocess open dry human studio singing corpora into a unified
42-phoneme ARPAbet manifest for VOXFLOW / NSF-HiFiGAN training.

Currently supports:
  1. NUS-48E (`guey-khala-mari/NUS-48E`):
     12 real English studio singers, `sing/` and `read/` WAVs with manual `.txt`
     phoneme alignments (`start_s end_s phoneme`).
  2. GTSinger English subset (`GTSinger/GTSinger`):
     Dry studio English singers with 48 kHz mono `.wav` + `.json` manual
     phoneme/note alignments and explicit vocal technique labels
     (`Breathy`, `Falsetto`, `Glissando`, `Mixed_Voice`, `Pharyngeal`,
     `Vibrato`, `Control_Group`).

Writes `/Users/xmacbookm5/Projects/vox/ref/open_singers/open_corpus_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import soundfile as sf

PHONEMES_42: List[str] = [
    "sil", "br",
    "aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw", "ax",
    "b", "ch", "d", "dh", "f", "g", "hh", "jh", "k", "l", "m", "n", "ng", "p", "r", "s", "sh", "t",
    "th", "v", "w", "y", "z", "zh",
]
assert len(PHONEMES_42) == 42
PHONEME_SET = set(PHONEMES_42)

KEY_REPORT_PHONEMES: List[str] = ["sh", "s", "ch", "jh", "th", "dh", "z", "zh", "br"]

PHONEME_ALIASES: Dict[str, str] = {
    "": "sil",
    "<sp>": "sil",
    "sp": "sil",
    "pau": "sil",
    "cl": "sil",
    "sil": "sil",
    "q": "sil",
    "<ap>": "br",
    "ap": "br",
    "br": "br",
    "breath": "br",
    "h": "hh",
    "dx": "d",
    "axr": "er",
    "ix": "ih",
    "ux": "uw",
    "nx": "n",
    "el": "l",
    "em": "m",
    "en": "n",
    "wh": "w",
}

GTSINGER_GROUP_TO_TECHNIQUE: Dict[str, str] = {
    "Breathy_Group": "Breathy",
    "Falsetto_Group": "Falsetto",
    "Glissando_Group": "Glissando",
    "Mixed_Voice_Group": "Mixed_Voice",
    "Pharyngeal_Group": "Pharyngeal",
    "Vibrato_Group": "Vibrato",
    "Control_Group": "Control_Group",
    "Paired_Speech_Group": "Paired_Speech",
}


def map_phoneme(raw_tok: str) -> str:
    """Map raw NUS-48E / GTSinger / ARPAbet token strictly into PHONEMES_42."""
    tok = raw_tok.strip().lower()
    if tok in PHONEME_ALIASES:
        return PHONEME_ALIASES[tok]
    stripped = tok.rstrip("0123456789")
    if stripped in PHONEME_SET:
        return stripped
    if stripped in PHONEME_ALIASES:
        return PHONEME_ALIASES[stripped]
    raise ValueError(f"Unmapped phoneme token: {raw_tok!r}")


def parse_nus48e_txt(txt_path: Path, duration_s: float) -> List[Dict[str, Any]]:
    """Parse a NUS-48E manual alignment `.txt` file (`start end ph`)."""
    phonemes: List[Dict[str, Any]] = []
    for lineno, raw_line in enumerate(txt_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(f"Malformed NUS-48E line {txt_path}:{lineno}: {line!r}")
        start_s = max(0.0, float(parts[0]))
        end_s = min(duration_s, float(parts[1])) if duration_s > 0 else float(parts[1])
        if end_s < start_s:
            end_s = start_s
        ph = map_phoneme(parts[2])
        phonemes.append({
            "ph": ph,
            "start_s": round(start_s, 6),
            "end_s": round(end_s, 6),
            "midi_note": None,
        })
    return phonemes


def _resolve_gtsinger_midi_note(
    ph_start: float,
    ph_end: float,
    notes: List[Any],
    note_starts: List[Any],
    note_ends: List[Any],
) -> Optional[int]:
    """Assign the best-overlapping MIDI note (> 0) to a GTSinger phoneme span."""
    if not notes:
        return None
    if len(notes) == 1:
        n = int(round(float(notes[0])))
        return n if n > 0 else None

    ph_mid = 0.5 * (ph_start + ph_end)
    best_note: Optional[int] = None
    best_overlap = -1.0
    best_dist = float("inf")

    for n_raw, ns_raw, ne_raw in zip(notes, note_starts, note_ends):
        n = int(round(float(n_raw)))
        ns = float(ns_raw)
        ne = float(ne_raw)
        overlap = max(0.0, min(ph_end, ne) - max(ph_start, ns))
        dist = abs(ph_mid - 0.5 * (ns + ne))
        if overlap > best_overlap + 1e-9 or (abs(overlap - best_overlap) <= 1e-9 and dist < best_dist):
            best_overlap = overlap
            best_dist = dist
            best_note = n if n > 0 else None

    return best_note


def parse_gtsinger_json(json_path: Path, duration_s: float) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Parse a GTSinger manual `.json` alignment into flat phoneme spans."""
    words = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(words, list):
        raise ValueError(f"Expected list in GTSinger JSON: {json_path}")

    phonemes: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {}

    for w in words:
        if not meta and w.get("word") not in ("<SP>", "<AP>"):
            for k in ("singing_method", "pace", "range", "emotion"):
                if k in w:
                    meta[k] = w[k]

        phs = w.get("ph", [])
        ph_starts = w.get("ph_start", [])
        ph_ends = w.get("ph_end", [])
        notes = w.get("note", [])
        note_starts = w.get("note_start", [])
        note_ends = w.get("note_end", [])

        if not (len(phs) == len(ph_starts) == len(ph_ends)):
            raise ValueError(f"Length mismatch in {json_path}: word={w.get('word')!r}")

        for raw_ph, s_raw, e_raw in zip(phs, ph_starts, ph_ends):
            start_s = max(0.0, float(s_raw))
            end_s = min(duration_s, float(e_raw)) if duration_s > 0 else float(e_raw)
            if end_s < start_s:
                end_s = start_s
            ph = map_phoneme(str(raw_ph))
            if ph in ("sil", "br"):
                midi_note = None
            else:
                midi_note = _resolve_gtsinger_midi_note(start_s, end_s, notes, note_starts, note_ends)
            phonemes.append({
                "ph": ph,
                "start_s": round(start_s, 6),
                "end_s": round(end_s, 6),
                "midi_note": midi_note,
            })

    return phonemes, meta


def ingest_nus48e(nus_root: Path) -> List[Dict[str, Any]]:
    """Ingest all manual `corpus/<SINGER>/{sing,read}/*.{wav,txt}` entries."""
    corpus_dir = nus_root / "corpus"
    if not corpus_dir.exists():
        raise FileNotFoundError(f"NUS-48E corpus directory not found: {corpus_dir}")

    entries: List[Dict[str, Any]] = []
    for wav_path in sorted(corpus_dir.rglob("*.wav")):
        txt_path = wav_path.with_suffix(".txt")
        if not txt_path.exists():
            raise FileNotFoundError(f"Missing NUS-48E alignment txt for {wav_path}")

        rel = wav_path.relative_to(corpus_dir)
        # corpus/<SINGER>/<sing|read>/<song_id>.wav
        singer_code, style, filename = rel.parts[0], rel.parts[1], rel.stem
        info = sf.info(str(wav_path))
        duration_s = float(info.duration)
        phonemes = parse_nus48e_txt(txt_path, duration_s)

        entries.append({
            "wav_path": str(wav_path.resolve()),
            "singer_id": f"nus48e_{singer_code}",
            "source": "nus48e",
            "style_technique": style,  # "sing" or "read"
            "song_id": filename,
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "duration_s": round(duration_s, 6),
            "phonemes": phonemes,
        })
    return entries


def ingest_gtsinger(gtsinger_root: Path) -> List[Dict[str, Any]]:
    """Ingest all downloaded GTSinger English `*.{wav,json}` entries."""
    english_dir = gtsinger_root / "English"
    if not english_dir.exists():
        raise FileNotFoundError(f"GTSinger English directory not found: {english_dir}")

    entries: List[Dict[str, Any]] = []
    for wav_path in sorted(english_dir.rglob("*.wav")):
        json_path = wav_path.with_suffix(".json")
        if not json_path.exists():
            raise FileNotFoundError(f"Missing GTSinger JSON alignment for {wav_path}")

        rel = wav_path.relative_to(english_dir)
        # English/<singer>/<tech_folder>/<song>/<group>/<utt>.wav
        singer_name = rel.parts[0]
        tech_folder = rel.parts[1]
        song_name = rel.parts[2]
        group_name = rel.parts[3]
        style_technique = GTSINGER_GROUP_TO_TECHNIQUE.get(group_name, group_name)

        info = sf.info(str(wav_path))
        duration_s = float(info.duration)
        phonemes, meta = parse_gtsinger_json(json_path, duration_s)

        entry: Dict[str, Any] = {
            "wav_path": str(wav_path.resolve()),
            "singer_id": f"gtsinger_{singer_name}",
            "source": "gtsinger",
            "style_technique": style_technique,
            "technique_folder": tech_folder,
            "song_id": f"{song_name}/{wav_path.stem}",
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "duration_s": round(duration_s, 6),
            "phonemes": phonemes,
        }
        if meta:
            entry["metadata"] = meta
        entries.append(entry)
    return entries


def build_summary(utterances: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute corpus-wide statistics, duration totals, and phoneme counts."""
    total_dur_s = 0.0
    singing_dur_s = 0.0
    read_dur_s = 0.0
    singers = sorted({u["singer_id"] for u in utterances})

    by_source: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"utterances": 0, "singers": set(), "duration_s": 0.0, "phonemes": 0}
    )
    by_style: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"utterances": 0, "duration_s": 0.0, "phonemes": 0}
    )
    ph_counts: Counter[str] = Counter()
    singing_ph_counts: Counter[str] = Counter()

    for u in utterances:
        dur = float(u["duration_s"])
        style = u["style_technique"]
        src = u["source"]
        is_singing = style not in ("read", "Paired_Speech")

        total_dur_s += dur
        if is_singing:
            singing_dur_s += dur
        else:
            read_dur_s += dur

        by_source[src]["utterances"] += 1
        by_source[src]["singers"].add(u["singer_id"])
        by_source[src]["duration_s"] += dur
        by_source[src]["phonemes"] += len(u["phonemes"])

        style_key = f"{src}:{style}"
        by_style[style_key]["utterances"] += 1
        by_style[style_key]["duration_s"] += dur
        by_style[style_key]["phonemes"] += len(u["phonemes"])

        for p in u["phonemes"]:
            ph = p["ph"]
            assert ph in PHONEME_SET, f"Invalid phoneme {ph!r}"
            ph_counts[ph] += 1
            if is_singing:
                singing_ph_counts[ph] += 1

    by_source_out = {
        src: {
            "utterances": d["utterances"],
            "singer_count": len(d["singers"]),
            "singers": sorted(d["singers"]),
            "duration_s": round(d["duration_s"], 3),
            "duration_min": round(d["duration_s"] / 60.0, 3),
            "phoneme_instances": d["phonemes"],
        }
        for src, d in sorted(by_source.items())
    }
    by_style_out = {
        k: {
            "utterances": d["utterances"],
            "duration_s": round(d["duration_s"], 3),
            "duration_min": round(d["duration_s"] / 60.0, 3),
            "phoneme_instances": d["phonemes"],
        }
        for k, d in sorted(by_style.items())
    }

    full_ph_counts = {ph: int(ph_counts[ph]) for ph in PHONEMES_42}
    full_singing_ph_counts = {ph: int(singing_ph_counts[ph]) for ph in PHONEMES_42}

    return {
        "total_utterances": len(utterances),
        "total_singers": len(singers),
        "singers": singers,
        "total_duration_s": round(total_dur_s, 3),
        "total_duration_min": round(total_dur_s / 60.0, 3),
        "singing_duration_s": round(singing_dur_s, 3),
        "singing_duration_min": round(singing_dur_s / 60.0, 3),
        "read_duration_s": round(read_dur_s, 3),
        "read_duration_min": round(read_dur_s / 60.0, 3),
        "total_phoneme_instances": int(sum(ph_counts.values())),
        "non_silence_phoneme_instances": int(sum(v for k, v in ph_counts.items() if k != "sil")),
        "singing_total_phoneme_instances": int(sum(singing_ph_counts.values())),
        "singing_non_silence_phoneme_instances": int(sum(v for k, v in singing_ph_counts.items() if k != "sil")),
        "by_source": by_source_out,
        "by_style_technique": by_style_out,
        "key_phoneme_counts": {ph: int(ph_counts[ph]) for ph in KEY_REPORT_PHONEMES},
        "key_phoneme_counts_singing_only": {ph: int(singing_ph_counts[ph]) for ph in KEY_REPORT_PHONEMES},
        "phoneme_counts": full_ph_counts,
        "singing_phoneme_counts": full_singing_ph_counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest NUS-48E + GTSinger English open singing corpora.")
    parser.add_argument(
        "--open-singers-dir",
        type=Path,
        default=Path("/Users/xmacbookm5/Projects/vox/ref/open_singers"),
        help="Root directory containing `nus48e/` and `gtsinger/`.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/Users/xmacbookm5/Projects/vox/ref/open_singers/open_corpus_manifest.json"),
        help="Output JSON manifest path.",
    )
    args = parser.parse_args()

    nus_entries = ingest_nus48e(args.open_singers_dir / "nus48e")
    gt_entries = ingest_gtsinger(args.open_singers_dir / "gtsinger")
    utterances = nus_entries + gt_entries

    summary = build_summary(utterances)
    manifest = {
        "schema_version": "vox.open_corpus_manifest/1.0",
        "phoneme_inventory": PHONEMES_42,
        "summary": summary,
        "utterances": utterances,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=" * 72)
    print("OPEN DRY HUMAN SINGING CORPUS INGESTION COMPLETE")
    print("=" * 72)
    print(f"Manifest written: {args.output}")
    print(f"Total utterances: {summary['total_utterances']} ({len(nus_entries)} NUS-48E + {len(gt_entries)} GTSinger)")
    print(f"Total singers:    {summary['total_singers']} ({', '.join(summary['singers'])})")
    print(f"Total duration:   {summary['total_duration_min']:.2f} min ({summary['total_duration_s']:.1f} s)")
    print(f"  Singing only:   {summary['singing_duration_min']:.2f} min ({summary['singing_duration_s']:.1f} s)")
    print(f"  Read (NUS-48E): {summary['read_duration_min']:.2f} min ({summary['read_duration_s']:.1f} s)")
    print("\nBreakdown by source:")
    for src, stats in summary["by_source"].items():
        print(
            f"  {src:10s}: {stats['utterances']:3d} utts | {stats['singer_count']:2d} singers | "
            f"{stats['duration_min']:6.2f} min | {stats['phoneme_instances']:6d} phonemes"
        )
    print("\nBreakdown by style / technique:")
    for style_key, stats in summary["by_style_technique"].items():
        print(
            f"  {style_key:26s}: {stats['utterances']:3d} utts | "
            f"{stats['duration_min']:6.2f} min | {stats['phoneme_instances']:6d} phonemes"
        )
    print(f"\nTotal phoneme instances (all):          {summary['total_phoneme_instances']} (non-sil: {summary['non_silence_phoneme_instances']})")
    print(f"Total phoneme instances (singing only): {summary['singing_total_phoneme_instances']} (non-sil: {summary['singing_non_silence_phoneme_instances']})")
    print("\nKey phoneme counts (ALL utterances / SINGING-only):")
    for ph in KEY_REPORT_PHONEMES:
        print(f"  {ph:4s}: {summary['key_phoneme_counts'][ph]:5d} all  |  {summary['key_phoneme_counts_singing_only'][ph]:5d} singing-only")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
