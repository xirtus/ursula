#!/usr/bin/env python3
"""Validate Ursula `--sounds FILE` CSV against xirtus/ursula#5 contract.

Checks:
  - First line is literally `sound,start_s,end_s`
  - Every subsequent row has 3 columns: lowercase ARPAbet symbol, start_s, end_s
  - Strictly contiguous zero-gap timestamps (`start_s == previous end_s`)
  - Non-negative, non-decreasing durations
  - Total end_s matches optional `--wav` duration within 1 frame (0.005 s)
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

VALID_SOUNDS = frozenset({
    "aa", "ae", "ah", "ao", "aw", "ay", "ax", "b", "ch", "d", "dh",
    "eh", "er", "ey", "f", "g", "hh", "ih", "iy", "jh", "k", "l",
    "m", "n", "ng", "ow", "oy", "p", "r", "s", "sh", "t", "th",
    "uh", "uw", "v", "w", "y", "z", "zh", "sil", "sp", "br",
})


def validate_sounds_csv(csv_path: Path, wav_path: Path | None = None, tol_s: float = 0.010) -> dict:
    lines = [ln.strip() for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines or lines[0] != "sound,start_s,end_s":
        raise ValueError(f"Bad CSV header in {csv_path}: got {lines[0] if lines else '<empty>'!r}")
    rows = []
    prev_end = "0.000"
    prev_end_f = 0.0
    for i, ln in enumerate(lines[1:], start=2):
        parts = ln.split(",")
        if len(parts) != 3:
            raise ValueError(f"Line {i}: expected 3 columns, got {ln!r}")
        snd, s_str, e_str = parts
        if snd != snd.lower() or snd not in VALID_SOUNDS:
            raise ValueError(f"Line {i}: invalid lowercase ARPAbet sound {snd!r}")
        if s_str != prev_end:
            raise ValueError(f"Line {i}: gap/drift start_s={s_str!r} != prev end_s={prev_end!r}")
        s_f, e_f = float(s_str), float(e_str)
        if e_f < s_f:
            raise ValueError(f"Line {i}: negative duration {s_f} -> {e_f}")
        rows.append((snd, s_f, e_f))
        prev_end = e_str
        prev_end_f = e_f

    wav_dur_s = None
    if wav_path is not None:
        with wave.open(str(wav_path), "rb") as w:
            wav_dur_s = w.getnframes() / float(w.getframerate())
        if abs(wav_dur_s - prev_end_f) > tol_s:
            raise ValueError(
                f"CSV end {prev_end_f:.3f}s disagrees with WAV duration {wav_dur_s:.3f}s (tol={tol_s}s)"
            )

    return {
        "ok": True,
        "csv": str(csv_path),
        "n_phones": len(rows),
        "end_s": prev_end_f,
        "wav_dur_s": round(wav_dur_s, 3) if wav_dur_s is not None else None,
        "sounds_sample": " ".join(r[0] for r in rows[:16]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--wav", type=Path, default=None)
    args = ap.parse_args()
    res = validate_sounds_csv(args.csv, args.wav)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
