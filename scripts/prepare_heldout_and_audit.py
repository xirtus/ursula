#!/usr/bin/env python3
"""Audit speech manifests and produce deterministic, leak-free held-out splits.

Stdlib-only utility enforcing Ursula talking-voice hygiene:
1. Explicit ``mode`` tagging (``"spoken"`` | ``"sung"``) and non-empty ``speaker_id``.
2. Preserves or infers ``native_sr_hz`` so ``train_voxvoc03_128_gan.py`` knows which
   clips require 12-24 kHz HF loss masking.
3. Strict leak-free held-out split:
   - Holds out complete speakers (``test_heldout_speaker``), preferring clean
     spoken multi-clip speakers while never leaving ``train`` empty.
   - From remaining records, holds out unique normalized sentences
     (``test_heldout_sentence``) with honest warnings if fewer exist.
   - Assigns remaining records to ``train`` (or ``val`` via ``--val-ratio``).
   - Verifies zero speaker overlap between ``test_heldout_speaker`` and
     ``train``/``val``/``test_heldout_sentence``, and zero normalized-sentence
     overlap between ``test_heldout_sentence`` and ``train``/``val``.
4. Optional synthetic/AI source quarantine (``--quarantine-synthetic`` with
   configurable ``--synthetic-sources`` denylist, empty by default until verified).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any

SCHEMA_VERSION = 1

SUNG_SOURCES: frozenset[str] = frozenset(
    {
        "gtsinger",
        "vocalset",
        "opensinger",
        "m4singer",
        "synthv_48k",
        "soulx_eval",
        "humaneness_singing",
    }
)

# Original native sample rates aligned with colab_fetch_cinema_speech.py and
# build_voice_matrix_corpus.py (including alias keys across both scripts).
SOURCE_NATIVE_SR_HZ: dict[str, int] = {
    # 48 kHz studio / singing
    "vctk": 48000,
    "expresso": 48000,
    "ravdess": 48000,
    "daps": 48000,
    "gtsinger": 48000,
    "synthv_48k": 48000,
    # 44.1 kHz singing
    "vocalset": 44100,
    "m4singer": 44100,
    "soulx_eval": 44100,
    "humaneness_singing": 44100,
    # 24 kHz audiobook / acting / wild / singing / offline teacher
    "libritts_r": 24000,
    "libritts_r_desc": 24000,
    "nonverbal_tts": 24000,
    "nvs38k": 24000,
    "movie_en_cot_tts": 24000,
    "iscslp_movie_en1": 24000,
    "expressive_speech": 24000,
    "voice_acting_pipeline": 24000,
    "story_tts": 24000,
    "librivox_hf": 24000,
    "opensinger": 24000,
    "emilia": 24000,
    "pocket_teacher": 24000,
    "moss_teacher": 24000,
    # 22.05 kHz public domain audiobook / drama
    "lj_speech": 22050,
    "ljspeech": 22050,
    "librivox_drama": 22050,
    "librivox_dialect": 22050,
    "archive_librivox": 22050,
    # 16 kHz archival radio/noir/acting/nonverbal
    "archive_otr": 16000,
    "archive_noir": 16000,
    "otr_drama": 16000,
    "otrr_welles": 16000,
    "cinema_noir": 16000,
    "vocalsound": 16000,
    "crema_d": 16000,
    "esd": 16000,
    "emov_db": 16000,
    "emovdb": 16000,
}

# Default synthetic denylist stays empty until sources are explicitly verified.
DEFAULT_SYNTHETIC_SOURCES: frozenset[str] = frozenset()

CLEAN_ACOUSTIC_ROLES: frozenset[str] = frozenset({"clean", "vocoder_clean"})

SPLIT_TRAIN = "train"
SPLIT_VAL = "val"
SPLIT_HELDOUT_SPEAKER = "test_heldout_speaker"
SPLIT_HELDOUT_SENTENCE = "test_heldout_sentence"
SPLIT_QUARANTINE = "quarantine_synthetic"
ACTIVE_SPLITS: frozenset[str] = frozenset(
    {SPLIT_TRAIN, SPLIT_VAL, SPLIT_HELDOUT_SPEAKER, SPLIT_HELDOUT_SENTENCE}
)

_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s']+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_source_key(record: dict[str, Any]) -> str:
    raw = record.get("source_dataset")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = record.get("source")
    if not isinstance(raw, str) or not raw.strip():
        return "unknown"
    return raw.strip().lower()


def require_speaker_id(record: dict[str, Any], line_no: int | None = None) -> str:
    raw = record.get("speaker_id")
    if not isinstance(raw, str) or not raw.strip():
        loc = f" at line {line_no}" if line_no is not None else ""
        raise ValueError(f"Missing or empty speaker_id{loc}: {raw!r}")
    return raw.strip()


def infer_mode(record: dict[str, Any], source_key: str) -> str:
    """Tag record mode strictly as ``'sung'`` or ``'spoken'``."""
    channel_tag = str(record.get("channel_tag") or "").strip().lower()
    if source_key in SUNG_SOURCES or channel_tag == "sing":
        return "sung"
    return "spoken"


def _as_positive_int(value: Any, field_name: str, line_no: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        loc = f" at line {line_no}" if line_no is not None else ""
        raise ValueError(f"Invalid {field_name}{loc}: expected positive int, got {value!r}")
    return value


def resolve_native_sr_hz(
    record: dict[str, Any],
    source_key: str,
    line_no: int | None = None,
) -> tuple[int | None, str]:
    """Preserve explicit ``native_sr_hz`` or infer from source registry/metadata.

    Returns ``(native_sr_hz, origin)`` where ``origin`` is one of
    ``'preserved'``, ``'inferred_source'``, ``'inferred_metadata'``, or ``'unknown'``.
    """
    if "native_sr_hz" in record and record["native_sr_hz"] is not None:
        return _as_positive_int(record["native_sr_hz"], "native_sr_hz", line_no), "preserved"
    if source_key in SOURCE_NATIVE_SR_HZ:
        return SOURCE_NATIVE_SR_HZ[source_key], "inferred_source"
    for fallback_key in ("orig_sr_hz", "sample_rate"):
        val = record.get(fallback_key)
        if val is not None:
            return _as_positive_int(val, fallback_key, line_no), "inferred_metadata"
    return None, "unknown"


def normalize_sentence(text: Any) -> str:
    """Normalize text for leak-free held-out sentence matching."""
    lowered = str(text or "").casefold()
    cleaned = _NON_ALNUM_SPACE_RE.sub(" ", lowered)
    tokens = [tok.strip("'") for tok in _WHITESPACE_RE.split(cleaned)]
    return " ".join(tok for tok in tokens if tok)


def parse_synthetic_sources(raw_values: list[str] | str | None) -> frozenset[str]:
    if not raw_values:
        return DEFAULT_SYNTHETIC_SOURCES
    items = [raw_values] if isinstance(raw_values, str) else list(raw_values)
    out: set[str] = set()
    for entry in items:
        for tok in str(entry).split(","):
            key = tok.strip().lower()
            if key:
                out.add(key)
    return frozenset(out)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}, got {type(obj).__name__}")
            records.append(obj)
    return records


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    payload = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)
    _atomic_write_text(path, payload)


def write_json(path: Path, data: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _speaker_preference_tier(recs: list[dict[str, Any]]) -> int:
    clip_count = len(recs)
    all_spoken = all(r["mode"] == "spoken" for r in recs)
    has_spoken = any(r["mode"] == "spoken" for r in recs)
    all_clean = all(str(r.get("acoustic_role") or "").strip().lower() in CLEAN_ACOUSTIC_ROLES for r in recs)
    if all_spoken and all_clean and clip_count >= 2:
        return 0
    if all_spoken and clip_count >= 2:
        return 1
    if has_spoken and clip_count >= 2:
        return 2
    if clip_count >= 2:
        return 3
    if has_spoken:
        return 4
    return 5


def audit_and_split(
    raw_records: list[dict[str, Any]],
    *,
    holdout_speakers: int = 5,
    holdout_sentences: int = 50,
    val_ratio: float = 0.0,
    seed: int = 42,
    quarantine_synthetic: bool = False,
    synthetic_sources: frozenset[str] = DEFAULT_SYNTHETIC_SOURCES,
    input_manifest: str = "",
    out_manifest: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enrich manifest records, assign leak-free splits, and build audit report."""
    if holdout_speakers < 0:
        raise ValueError(f"holdout_speakers must be >= 0, got {holdout_speakers}")
    if holdout_sentences < 0:
        raise ValueError(f"holdout_sentences must be >= 0, got {holdout_sentences}")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")

    warnings: list[str] = []
    out_records: list[dict[str, Any]] = []
    active_indices: list[int] = []
    norm_sentences: list[str] = []
    source_keys: list[str] = []

    sr_counts: Counter[str] = Counter()
    sr_origin_counts: Counter[str] = Counter()
    unknown_sr_sources: Counter[str] = Counter()
    mask_12_24k_count = 0
    below_48k_count = 0

    flagged_not_quarantined: Counter[str] = Counter()
    quarantined_by_source: Counter[str] = Counter()

    for idx, src_rec in enumerate(raw_records):
        line_no = idx + 1
        rec = dict(src_rec)
        speaker_id = require_speaker_id(rec, line_no=line_no)
        source_key = normalize_source_key(rec)
        mode = infer_mode(rec, source_key)
        native_sr_hz, sr_origin = resolve_native_sr_hz(rec, source_key, line_no=line_no)
        norm_sent = normalize_sentence(rec.get("text"))

        rec["speaker_id"] = speaker_id
        rec["mode"] = mode
        rec["native_sr_hz"] = native_sr_hz

        sr_origin_counts[sr_origin] += 1
        if native_sr_hz is None:
            sr_counts["unknown"] += 1
            unknown_sr_sources[source_key] += 1
        else:
            sr_counts[str(native_sr_hz)] += 1
            if native_sr_hz <= 24000:
                mask_12_24k_count += 1
            if native_sr_hz < 48000:
                below_48k_count += 1

        in_denylist = source_key in synthetic_sources
        if in_denylist and quarantine_synthetic:
            rec["quarantined"] = True
            rec["quarantine_reason"] = "synthetic_source"
            rec["split"] = SPLIT_QUARANTINE
            quarantined_by_source[source_key] += 1
        else:
            rec["quarantined"] = False
            rec.pop("quarantine_reason", None)
            if in_denylist:
                rec["synthetic_source_flagged"] = True
                flagged_not_quarantined[source_key] += 1
            else:
                rec.pop("synthetic_source_flagged", None)
            active_indices.append(idx)

        out_records.append(rec)
        norm_sentences.append(norm_sent)
        source_keys.append(source_key)

    if unknown_sr_sources:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(unknown_sr_sources.items()))
        warnings.append(f"native_sr_hz could not be inferred for {sum(unknown_sr_sources.values())} clip(s): {detail}")
    if flagged_not_quarantined:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(flagged_not_quarantined.items()))
        warnings.append(
            f"Synthetic denylist matched {sum(flagged_not_quarantined.values())} clip(s) "
            f"but --quarantine-synthetic is off: {detail}"
        )

    rng = random.Random(seed)

    # 1. Held-out complete speakers (never leaving train empty).
    by_speaker: dict[str, list[int]] = defaultdict(list)
    for idx in active_indices:
        by_speaker[out_records[idx]["speaker_id"]].append(idx)

    tiered_speakers: dict[int, list[str]] = defaultdict(list)
    for spk, idxs in by_speaker.items():
        tier = _speaker_preference_tier([out_records[i] for i in idxs])
        tiered_speakers[tier].append(spk)

    ordered_speakers: list[str] = []
    for tier in sorted(tiered_speakers):
        bucket = sorted(tiered_speakers[tier])
        rng.shuffle(bucket)
        ordered_speakers.extend(bucket)

    selected_speakers: list[str] = []
    heldout_spk_indices: set[int] = set()
    remaining_active_count = len(active_indices)
    max_speakers = max(0, len(by_speaker) - 1) if len(by_speaker) > 0 else 0

    for spk in ordered_speakers:
        if len(selected_speakers) >= holdout_speakers or len(selected_speakers) >= max_speakers:
            break
        spk_idxs = by_speaker[spk]
        if remaining_active_count - len(spk_idxs) < 1:
            continue
        selected_speakers.append(spk)
        heldout_spk_indices.update(spk_idxs)
        remaining_active_count -= len(spk_idxs)

    for idx in heldout_spk_indices:
        out_records[idx]["split"] = SPLIT_HELDOUT_SPEAKER

    if holdout_speakers > 0 and len(selected_speakers) < holdout_speakers:
        warnings.append(
            f"Requested {holdout_speakers} held-out speaker(s), selected {len(selected_speakers)} "
            f"(available={len(by_speaker)}, keeping train non-empty)."
        )

    # 2. Held-out unique normalized sentences from remaining active records.
    remaining_after_spk = [i for i in active_indices if i not in heldout_spk_indices]
    by_sentence: dict[str, list[int]] = defaultdict(list)
    for idx in remaining_after_spk:
        ns = norm_sentences[idx]
        if ns:
            by_sentence[ns].append(idx)

    candidate_sentences = sorted(by_sentence)
    rng.shuffle(candidate_sentences)

    selected_sentences: list[str] = []
    heldout_sent_indices: set[int] = set()
    remaining_for_train_val = len(remaining_after_spk)

    for ns in candidate_sentences:
        if len(selected_sentences) >= holdout_sentences:
            break
        sent_idxs = by_sentence[ns]
        if remaining_for_train_val - len(sent_idxs) < 1:
            continue
        selected_sentences.append(ns)
        heldout_sent_indices.update(sent_idxs)
        remaining_for_train_val -= len(sent_idxs)

    for idx in heldout_sent_indices:
        out_records[idx]["split"] = SPLIT_HELDOUT_SENTENCE

    if holdout_sentences > 0 and len(selected_sentences) < holdout_sentences:
        warnings.append(
            f"Requested {holdout_sentences} held-out sentence(s), selected {len(selected_sentences)} "
            f"(unique non-empty sentences available after speaker holdout={len(by_sentence)}, "
            f"keeping train non-empty)."
        )

    # 3. Assign remaining active records to train / val.
    train_pool = [i for i in remaining_after_spk if i not in heldout_sent_indices]
    val_indices: set[int] = set()
    if val_ratio > 0.0 and len(train_pool) >= 2:
        n_val = int(round(len(train_pool) * val_ratio))
        n_val = max(0, min(n_val, len(train_pool) - 1))
        shuffled_pool = list(train_pool)
        rng.shuffle(shuffled_pool)
        val_indices = set(shuffled_pool[:n_val])

    for idx in train_pool:
        out_records[idx]["split"] = SPLIT_VAL if idx in val_indices else SPLIT_TRAIN

    # 4. Strict zero-leakage invariant verification.
    spk_heldout_set = {out_records[i]["speaker_id"] for i in range(len(out_records)) if out_records[i]["split"] == SPLIT_HELDOUT_SPEAKER}
    spk_train_set = {out_records[i]["speaker_id"] for i in range(len(out_records)) if out_records[i]["split"] == SPLIT_TRAIN}
    spk_val_set = {out_records[i]["speaker_id"] for i in range(len(out_records)) if out_records[i]["split"] == SPLIT_VAL}
    spk_sent_set = {out_records[i]["speaker_id"] for i in range(len(out_records)) if out_records[i]["split"] == SPLIT_HELDOUT_SENTENCE}

    sent_heldout_set = {norm_sentences[i] for i in range(len(out_records)) if out_records[i]["split"] == SPLIT_HELDOUT_SENTENCE and norm_sentences[i]}
    sent_train_set = {norm_sentences[i] for i in range(len(out_records)) if out_records[i]["split"] == SPLIT_TRAIN and norm_sentences[i]}
    sent_val_set = {norm_sentences[i] for i in range(len(out_records)) if out_records[i]["split"] == SPLIT_VAL and norm_sentences[i]}

    overlap_spk_train = len(spk_heldout_set & spk_train_set)
    overlap_spk_val = len(spk_heldout_set & spk_val_set)
    overlap_spk_sent = len(spk_heldout_set & spk_sent_set)
    overlap_sent_train = len(sent_heldout_set & sent_train_set)
    overlap_sent_val = len(sent_heldout_set & sent_val_set)
    quarantined_in_active = sum(1 for r in out_records if r["quarantined"] and r["split"] in ACTIVE_SPLITS)

    if overlap_spk_train or overlap_spk_val or overlap_spk_sent:
        raise AssertionError(
            "Speaker leakage detected: "
            f"heldout&train={overlap_spk_train}, heldout&val={overlap_spk_val}, "
            f"heldout&sentence={overlap_spk_sent}"
        )
    if overlap_sent_train or overlap_sent_val:
        raise AssertionError(
            "Sentence leakage detected: "
            f"heldout&train={overlap_sent_train}, heldout&val={overlap_sent_val}"
        )
    if quarantined_in_active:
        raise AssertionError(f"Quarantined records leaked into active splits: {quarantined_in_active}")
    train_count = sum(1 for r in out_records if r["split"] == SPLIT_TRAIN)
    if active_indices and train_count < 1:
        raise AssertionError("Split left train empty despite active records being present")

    # 5. Summary counts & audit report.
    counts_by_source: Counter[str] = Counter()
    counts_by_mode: Counter[str] = Counter()
    counts_by_split: Counter[str] = Counter()
    counts_by_source_mode: dict[str, Counter[str]] = defaultdict(Counter)
    counts_by_source_split: dict[str, Counter[str]] = defaultdict(Counter)
    total_duration_s = 0.0

    for idx, rec in enumerate(out_records):
        src = source_keys[idx]
        mode = rec["mode"]
        split = rec["split"]
        counts_by_source[src] += 1
        counts_by_mode[mode] += 1
        counts_by_split[split] += 1
        counts_by_source_mode[src][mode] += 1
        counts_by_source_split[src][split] += 1
        dur = rec.get("duration_s")
        if isinstance(dur, (int, float)) and not isinstance(dur, bool):
            total_duration_s += float(dur)

    unique_norm_sentences = {ns for ns in norm_sentences if ns}
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "input_manifest": input_manifest,
        "out_manifest": out_manifest,
        "seed": seed,
        "requested": {
            "holdout_speakers": holdout_speakers,
            "holdout_sentences": holdout_sentences,
            "val_ratio": val_ratio,
            "quarantine_synthetic": quarantine_synthetic,
            "synthetic_sources": sorted(synthetic_sources),
        },
        "totals": {
            "input_records": len(raw_records),
            "output_records": len(out_records),
            "active_records": len(active_indices),
            "quarantined_records": sum(quarantined_by_source.values()),
            "unique_speakers": len({r["speaker_id"] for r in out_records}),
            "unique_normalized_sentences": len(unique_norm_sentences),
            "total_duration_s": round(total_duration_s, 3),
        },
        "counts_by_source": dict(sorted(counts_by_source.items())),
        "counts_by_mode": dict(sorted(counts_by_mode.items())),
        "counts_by_split": dict(sorted(counts_by_split.items())),
        "counts_by_source_mode": {
            src: dict(sorted(cnt.items())) for src, cnt in sorted(counts_by_source_mode.items())
        },
        "counts_by_source_split": {
            src: dict(sorted(cnt.items())) for src, cnt in sorted(counts_by_source_split.items())
        },
        "native_sr_hz": {
            "counts": dict(sorted(sr_counts.items())),
            "preserved_count": sr_origin_counts["preserved"],
            "inferred_source_count": sr_origin_counts["inferred_source"],
            "inferred_metadata_count": sr_origin_counts["inferred_metadata"],
            "unknown_count": sr_origin_counts["unknown"],
            "mask_12_24k_count": mask_12_24k_count,
            "below_48k_count": below_48k_count,
        },
        "heldout": {
            "speaker_count": len(selected_speakers),
            "speakers": sorted(selected_speakers),
            "speaker_clip_count": len(heldout_spk_indices),
            "sentence_count": len(selected_sentences),
            "sentences_sample": sorted(selected_sentences)[:10],
            "sentence_clip_count": len(heldout_sent_indices),
        },
        "synthetic_quarantine": {
            "enabled": quarantine_synthetic,
            "denylist": sorted(synthetic_sources),
            "quarantined_count": sum(quarantined_by_source.values()),
            "flagged_not_quarantined_count": sum(flagged_not_quarantined.values()),
            "by_source": dict(sorted(quarantined_by_source.items())),
        },
        "leakage_audit": {
            "passed": True,
            "speaker_overlap_heldout_vs_train": overlap_spk_train,
            "speaker_overlap_heldout_vs_val": overlap_spk_val,
            "speaker_overlap_heldout_vs_sentence": overlap_spk_sent,
            "sentence_overlap_heldout_vs_train": overlap_sent_train,
            "sentence_overlap_heldout_vs_val": overlap_sent_val,
            "quarantined_in_active_splits": quarantined_in_active,
        },
        "warnings": warnings,
    }
    return out_records, report


def format_summary(report: dict[str, Any]) -> str:
    totals = report["totals"]
    lines = [
        f"Audited {totals['input_records']} records "
        f"(active={totals['active_records']}, quarantined={totals['quarantined_records']}, "
        f"speakers={totals['unique_speakers']}, unique_sentences={totals['unique_normalized_sentences']})",
        f"By mode:   {report['counts_by_mode']}",
        f"By split:  {report['counts_by_split']}",
        f"By source: {report['counts_by_source']}",
        f"native_sr_hz: {report['native_sr_hz']['counts']} "
        f"(mask_12_24k={report['native_sr_hz']['mask_12_24k_count']}, "
        f"below_48k={report['native_sr_hz']['below_48k_count']}, "
        f"unknown={report['native_sr_hz']['unknown_count']})",
        f"Held-out: {report['heldout']['speaker_count']} speakers ({report['heldout']['speaker_clip_count']} clips), "
        f"{report['heldout']['sentence_count']} sentences ({report['heldout']['sentence_clip_count']} clips)",
        f"Leakage audit: passed={report['leakage_audit']['passed']}",
    ]
    for warning in report["warnings"]:
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit speech_manifest.jsonl and emit deterministic leak-free held-out splits."
    )
    parser.add_argument("--manifest", required=True, type=Path, help="Input speech_manifest.jsonl path.")
    parser.add_argument("--out-manifest", required=True, type=Path, help="Output audited JSONL manifest path.")
    parser.add_argument("--out-report", required=True, type=Path, help="Output JSON audit report path.")
    parser.add_argument("--holdout-speakers", type=int, default=5, help="Number of complete speakers to hold out.")
    parser.add_argument(
        "--holdout-sentences",
        type=int,
        default=50,
        help="Number of unique normalized sentences to hold out from remaining records.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.0,
        help="Fraction of remaining post-holdout records assigned to 'val' (default: 0.0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument(
        "--quarantine-synthetic",
        action="store_true",
        help="Quarantine records whose source is in --synthetic-sources into split='quarantine_synthetic'.",
    )
    parser.add_argument(
        "--synthetic-sources",
        action="append",
        default=[],
        help="Comma-separated or repeatable denylist of synthetic/AI source keys (default: empty).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    synthetic_sources = parse_synthetic_sources(args.synthetic_sources)
    raw_records = load_jsonl(args.manifest)
    out_records, report = audit_and_split(
        raw_records,
        holdout_speakers=args.holdout_speakers,
        holdout_sentences=args.holdout_sentences,
        val_ratio=args.val_ratio,
        seed=args.seed,
        quarantine_synthetic=args.quarantine_synthetic,
        synthetic_sources=synthetic_sources,
        input_manifest=str(args.manifest),
        out_manifest=str(args.out_manifest),
    )
    write_jsonl(args.out_manifest, out_records)
    write_json(args.out_report, report)
    print(format_summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
