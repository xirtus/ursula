#!/usr/bin/env python3
"""A cast of talking voices for a game: pick them, let them speak, and check them.

    npc_voices.py cast  --manifest aligned.jsonl --out cast/ --count 48
    npc_voices.py say   --cast cast/npc_voices.json --prosody-bin P --flow-ckpt F --out takes/
    npc_voices.py check --cast cast/npc_voices.json --takes takes/ --speaker-bin S --out report.json

`cast` takes people only from sources whose licence allows a game that is sold, spreads
them from deep to high, and picks the ones that sound least alike. `say` has every voice
read lines no one recorded. `check` listens back: are the words understood, is it still
the same person, is the sound clean. A voice that fails is named in the report; nothing
is dropped from it.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, SCRIPT_DIR.parent / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# What each source asks of a game that is sold. Anything not listed here is refused.
SOURCES: Dict[str, Tuple[str, str]] = {
    "vctk": ("CC BY 4.0", "CSTR VCTK Corpus, University of Edinburgh (Yamagishi, Veaux, MacDonald)"),
    "libritts_r": ("CC BY 4.0", "LibriTTS-R, Google (Koizumi et al.), from LibriVox recordings"),
    "emovdb": ("CC BY 4.0", "EmoV-DB (Adigwe et al.)"),
    "lj_speech": ("Public domain", "The LJ Speech Dataset (Keith Ito, Linda Johnson)"),
    "practice": ("Practice only", "Made by a speech program on this machine, not for a game"),
}

# Lines for the check. Nobody recorded them, and they use sounds from all over English.
LINES = (
    "You held up the diner last night. Keep your distance.",
    "Good evening, officer. I did not see anything unusual.",
    "Somebody stole my brother's car from the garage.",
    "Put the gun down, please. Nobody has to get hurt.",
    "Are you following me? Leave me alone or I will call the police.",
    "I thought she was joking, but the whole kitchen was on fire.",
    "The butcher sold me a huge fish for three dollars.",
    "Enough. Take the money and walk away.",
)

KINDS = {"?": 1, "!": 2}


def _load(path: Path) -> List[Dict[str, Any]]:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    for r in rows:
        r.setdefault("_manifest_dir", str(Path(path).parent))
    return rows


def _trainer():
    import train_ursula_uni_speech_cuda as t

    return t


# --------------------------------------------------------------------------- split and join
def cmd_split(a: argparse.Namespace) -> int:
    rows = [x for x in a.manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("part-*.jsonl"):
        old.unlink()
    for i in range(min(a.parts, len(rows))):
        (a.out / f"part-{i:02d}.jsonl").write_text("\n".join(rows[i :: a.parts]) + "\n", encoding="utf-8")
    print(f"[split] {len(rows)} clips")
    return 0 if rows else 1


def cmd_join(a: argparse.Namespace) -> int:
    rows = [r for p in sorted(a.parts.glob("done-part-*.jsonl")) for r in _load(p)]
    sets = {"train": [], "val": []}
    for r in rows:
        sets["train" if r.get("split", "train") == "train" else "val"].append(r)
    for name, part in sets.items():
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part), encoding="utf-8")
    print(f"[join] {len(sets['train'])} clips to learn from, {len(sets['val'])} held back")
    return 0 if sets["train"] and sets["val"] else 1


# --------------------------------------------------------------------------- cast
def summarize_speakers(rows: Sequence[Dict[str, Any]], min_clips: int, probe: int = 6) -> List[Dict[str, Any]]:
    t = _trainer()
    by: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        src = str(r.get("source_dataset") or "")
        if src in SOURCES and r.get("license_tier", "PUBLIC_OK") == "PUBLIC_OK":
            by.setdefault((src, str(r["speaker_id"])), []).append(r)
    out = []
    for (src, spk), clips in sorted(by.items()):
        if len(clips) < min_clips:
            continue
        e = np.asarray([c["speaker_emb"] for c in clips], dtype=np.float64)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        mean = e.mean(axis=0)
        mean /= np.linalg.norm(mean)
        near = e @ mean
        f0: List[float] = []
        for i in np.argsort(-near)[:probe]:
            wav, sr = t._read_entry_wav_f32(clips[int(i)])
            if sr != t.SAMPLE_RATE:
                wav = t.resample_to_48k_np(wav, sr, t.SAMPLE_RATE)
            f = t.extract_f0_yin_fast(wav)
            f0.extend(f[f > 40.0].tolist())
        if len(f0) < 100:
            continue
        ref = next(
            (int(i) for i in np.argsort(-near) if 2.0 <= float(clips[int(i)].get("duration_s") or 3.0) <= 10.0),
            int(np.argmax(near)),
        )
        out.append(
            {
                "source": src,
                "speaker_id": spk,
                "clips": len(clips),
                "f0_hz": round(float(np.median(f0)), 1),
                "f0_range_semitones": round(12 * math.log2(np.percentile(f0, 90) / np.percentile(f0, 10)), 1),
                "steady": round(float(near.mean()), 3),
                "reference_clip": str(clips[ref].get("path") or clips[ref].get("wav_path")),
                "speaker_emb": mean.astype(np.float32),
            }
        )
    return out


def pick_cast(people: Sequence[Dict[str, Any]], count: int, min_steady: float = 0.5) -> List[int]:
    """Half from the deeper voices and half from the higher ones, each time the person who
    is least like everybody already chosen."""
    ok = [i for i, p in enumerate(people) if p["steady"] >= min_steady]
    if not ok:
        return []
    split = float(np.median([math.log2(people[i]["f0_hz"]) for i in ok]))
    halves = [
        [i for i in ok if math.log2(people[i]["f0_hz"]) <= split],
        [i for i in ok if math.log2(people[i]["f0_hz"]) > split],
    ]
    emb = np.stack([p["speaker_emb"] for p in people]).astype(np.float64)
    lf0 = np.asarray([math.log2(p["f0_hz"]) for p in people])

    def far(a: int, b: int) -> float:
        return float(1.0 - emb[a] @ emb[b]) + 0.5 * min(1.0, abs(lf0[a] - lf0[b]))

    chosen: List[int] = []
    turn = 0
    while len(chosen) < count and any(halves):
        pool = halves[turn % 2] or halves[(turn + 1) % 2]
        turn += 1
        best = max(
            pool,
            key=lambda i: (min((far(i, j) for j in chosen), default=people[i]["steady"]), people[i]["clips"], -i),
        )
        pool.remove(best)
        chosen.append(best)
    return chosen


def cmd_cast(a: argparse.Namespace) -> int:
    people = summarize_speakers(_load(a.manifest), a.min_clips)
    idx = pick_cast(people, a.count, a.min_steady)
    voices = []
    for n, i in enumerate(sorted(idx, key=lambda i: people[i]["f0_hz"])):
        p = dict(people[i])
        p["speaker_emb"] = [round(float(x), 6) for x in p["speaker_emb"]]
        pitch = "deep" if p["f0_hz"] < 120 else "middle" if p["f0_hz"] < 175 else "high" if p["f0_hz"] < 215 else "very high"
        voices.append({"id": n, "slug": f"npc-{n + 1:02d}", "pitch": pitch, "licence": SOURCES[p["source"]][0], **p})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "npc_voices.json").write_text(json.dumps({"schema": "ursula.npc_voices/1", "voices": voices}, indent=1))
    used = sorted({v["source"] for v in voices})
    credit = ["# Credits for the game's talking voices", ""]
    for s in used:
        n = sum(v["source"] == s for v in voices)
        credit.append(f"- {SOURCES[s][1]}. Licence: {SOURCES[s][0]}. {n} voices learned from it; changed by training.")
    (a.out / "CREDITS.md").write_text("\n".join(credit) + "\n", encoding="utf-8")
    print(f"[cast] {len(voices)} voices of {len(people)} people with {a.min_clips}+ clips -> {a.out}")
    if len(voices) < a.count:
        print(f"[cast] wanted {a.count}: not enough different people in the manifest")
        return 1
    return 0


# --------------------------------------------------------------------------- say
def line_to_sounds(text: str) -> Tuple[np.ndarray, np.ndarray, int]:
    t = _trainer()
    ph, st = [t._SIL_ID], [0]
    for tok in re.findall(r"[A-Za-z'\u2019]+|[.,;:?!]", text):
        if tok in ".,;:?!":
            ph.append(t._SIL_ID)
            st.append(0)
            continue
        for pid, s in t._word_to_arpabet_stress(tok):
            ph.append(pid)
            st.append(s)
    if ph[-1] != t._SIL_ID:
        ph.append(t._SIL_ID)
        st.append(0)
    return np.asarray(ph, dtype=np.int64), np.asarray(st, dtype=np.int64), KINDS.get(text.strip()[-1:], 0)


def spread_over_frames(ph, st, dur_s, lf0, vuv, energy, f0_ref: Optional[float], dt: float = 0.005) -> Dict[str, np.ndarray]:
    """One row per sound becomes one row per 5 ms, with pitch and loudness gliding between sounds."""
    n = np.maximum(3, np.round(np.clip(dur_s, 0.015, 0.6) / dt).astype(int))
    ends = np.cumsum(n)
    mid = ends - n / 2.0
    x = np.arange(int(ends[-1])) + 0.5
    v = np.asarray(vuv) > 0.5
    f0 = np.zeros(len(x), dtype=np.float32)
    if v.any():
        lf = np.asarray(lf0, dtype=np.float64)
        if f0_ref:
            lf = lf + np.clip(math.log(f0_ref) - float(np.median(lf[v])), -0.7, 0.7)
        f0 = np.exp(np.interp(x, mid[v], lf[v])).clip(60.0, 500.0).astype(np.float32)
    vf = np.repeat(v, n)
    return {
        "frame_ph": np.repeat(ph, n),
        "frame_st": np.repeat(st, n),
        "f0_hz": np.where(vf, f0, 0.0).astype(np.float32),
        "vuv": vf.astype(np.float32),
        "energy": np.interp(x, mid, energy).astype(np.float32),
    }


def sound_times(frame_ph: np.ndarray, dt: float = 0.005) -> str:
    """When each sound of a take is heard, as `sound,start_s,end_s`: a game moves the mouth by it."""
    names = {i: n.lower() for n, i in _trainer()._ARPABET_TO_ID.items()}
    ph = np.asarray(frame_ph)
    cuts = [0, *(np.flatnonzero(np.diff(ph)) + 1).tolist(), len(ph)]
    rows = [f"{names[int(ph[a])]},{a * dt:.3f},{b * dt:.3f}" for a, b in zip(cuts, cuts[1:]) if b > a]
    return "\n".join(["sound,start_s,end_s", *rows]) + "\n"


def some_voices(voices: Sequence[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    """`count` of them, from the deepest to the highest at even steps (0: all)."""
    if count <= 0 or count >= len(voices):
        return list(voices)
    by_pitch = sorted(voices, key=lambda v: float(v["f0_hz"]))
    if count == 1:
        return [by_pitch[len(by_pitch) // 2]]
    return [by_pitch[round(i * (len(by_pitch) - 1) / (count - 1))] for i in range(count)]


def limit_peak(wav: np.ndarray, max_peak: float = 0.95) -> np.ndarray:
    """Scale down only when abs peak exceeds max_peak (0 or negative disables)."""
    arr = np.asarray(wav, dtype=np.float32)
    if max_peak <= 0.0 or arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if not np.isfinite(peak) or peak <= max_peak:
        return arr
    return (arr * (float(max_peak) / peak)).astype(np.float32, copy=False)


def resolve_say_conditioning(
    fr: Dict[str, np.ndarray],
    *,
    energy_mean: float,
    zero_f0ve: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(f0_hz, vuv, energy)` for flow inference; `--zero-f0ve` drops noisy prosody."""
    if not zero_f0ve:
        return fr["f0_hz"], fr["vuv"], fr["energy"]
    t_len = len(fr["frame_ph"])
    zeros = np.zeros(t_len, dtype=np.float32)
    return zeros, zeros.copy(), np.full(t_len, float(energy_mean), dtype=np.float32)


def cmd_say(a: argparse.Namespace) -> int:
    import torch

    import train_speech_flow_128_overfit as flow

    t = _trainer()
    dev = t.resolve_device(a.device)
    pros = t.load_voxspk01_bin(a.prosody_bin, device=dev).eval()
    ck = flow.load_checkpoint(a.flow_ckpt, device=dev)
    dims = {k: int(ck[k]) for k in ("n_mels", "d_model", "n_heads", "ff_dim", "conv_k", "n_layers") if k in ck}
    model = flow.SpeechFlow128Conformer(**dims).to(dev).eval()
    model.load_state_dict(flow._upcast_state_dict(ck.get("ema_model") or ck["model"]))
    voc, _ = flow._load_optional_vocoder(
        str(a.vocoder_bin or ""), device=dev, n_mels=model.n_mels, wavehax128_ckpt=str(a.wavehax_ckpt or "")
    )
    lines = a.lines.read_text(encoding="utf-8").splitlines() if a.lines else list(LINES)
    lines = [x.strip() for x in lines if x.strip()]
    voices = some_voices(json.loads(a.cast.read_text())["voices"], a.voices)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "lines.json").write_text(json.dumps(lines, indent=1), encoding="utf-8")
    # For a game that gives each of its people one of these (`FP_VOICES` in Foreplay).
    who = [{"slug": v["slug"], "f0_hz": v["f0_hz"]} for v in voices]
    (a.out / "voices.json").write_text(json.dumps(who, indent=1), encoding="utf-8")

    def T(x, dtype=None):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=dev)[None]

    for v in voices:
        (a.out / v["slug"]).mkdir(exist_ok=True)
        emb = T(v["speaker_emb"], torch.float32)
        for k, text in enumerate(lines):
            ph, st, kind = line_to_sounds(text)
            em = t._emotion_to_vec(a.emotion)
            with torch.no_grad():
                o = pros(T(ph), T(st), torch.tensor([kind], device=dev), T(em, torch.float32), emb, return_logits=True)
                o = {q: o[q][0].float().cpu().numpy() for q in ("duration_s", "log_f0", "vuv_logit", "energy")}
                fr = spread_over_frames(ph, st, o["duration_s"], o["log_f0"], 1 / (1 + np.exp(-o["vuv_logit"])), o["energy"], v["f0_hz"])
                f0_in, vuv_in, e_in = resolve_say_conditioning(
                    fr, energy_mean=float(model.energy_mean.item()), zero_f0ve=bool(a.zero_f0ve)
                )
                mel = model.sample_sway(
                    T(fr["frame_ph"]), T(fr["frame_st"]), emb, T(f0_in), T(vuv_in), T(e_in),
                    steps=a.ode_steps, seed=1234 + k, cfg_scale=a.cfg_scale,
                )
                wav = voc(mel.float(), T(f0_in).float(), seed=k)[0].cpu().numpy()
            wav = limit_peak(wav, a.peak_limit)
            t.write_wav_pcm16(a.out / v["slug"] / f"{k:02d}.wav", wav, sr=t.SAMPLE_RATE)
            (a.out / v["slug"] / f"{k:02d}.csv").write_text(sound_times(fr["frame_ph"]), encoding="utf-8")
    print(f"[say] {len(voices)} voices x {len(lines)} lines -> {a.out}")
    return 0


# --------------------------------------------------------------------------- check
def words_of(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.lower().replace("\u2019", "'").replace("'", ""))


def word_errors(want: str, got: str) -> Tuple[int, int]:
    r, h = words_of(want), words_of(got)
    row = list(range(len(h) + 1))
    for i, x in enumerate(r):
        nxt = [i + 1]
        for j, y in enumerate(h):
            nxt.append(min(row[j + 1] + 1, nxt[j] + 1, row[j] + (x != y)))
        row = nxt
    return row[-1], len(r)


def sound_faults(wav: np.ndarray, sr: int) -> List[str]:
    if len(wav) < sr // 5 or not np.isfinite(wav).all():
        return ["empty or broken"]
    out = []
    if float(np.mean(np.abs(wav) >= 0.999)) > 1e-4:
        out.append("clipped")
    hop = sr // 50
    lvl = np.sqrt(np.mean(wav[: len(wav) // hop * hop].reshape(-1, hop) ** 2, axis=1) + 1e-12)
    if lvl.max() < 0.01:
        out.append("too quiet")
    quiet = lvl < lvl.max() * 0.01
    run = best = 0
    for q in quiet:
        run = run + 1 if q else 0
        best = max(best, run)
    if best * 0.02 > 1.2:
        out.append("long gap")
    return out


def _load_whisper_16k(path: Path) -> np.ndarray:
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = AF.resample(torch.from_numpy(wav), sr, 16000).numpy()
    return np.ascontiguousarray(wav, dtype=np.float32)


def _whisper(model_name: str, device: str) -> Callable[[Path], str]:
    from faster_whisper import WhisperModel  # type: ignore

    m = WhisperModel(model_name, device=device, compute_type="int8" if device == "cpu" else "float16")
    return lambda p: " ".join(s.text for s in m.transcribe(_load_whisper_16k(p), language="en", beam_size=5)[0])


def judge(
    voices: Sequence[Dict[str, Any]],
    lines: Sequence[str],
    takes: Path,
    hear: Callable[[Path], str],
    embed: Callable[[np.ndarray], Sequence[float]],
    max_wer: float,
) -> Dict[str, Any]:
    t = _trainer()
    cast = np.asarray([v["speaker_emb"] for v in voices], dtype=np.float64)
    cast /= np.linalg.norm(cast, axis=1, keepdims=True)
    rows = []
    for i, v in enumerate(voices):
        wrong = total = 0
        faults: List[str] = []
        embs, heard = [], []
        for k, text in enumerate(lines):
            p = Path(takes) / v["slug"] / f"{k:02d}.wav"
            if not p.is_file():
                faults.append(f"line {k + 1}: missing")
                total += len(words_of(text))
                wrong += len(words_of(text))
                continue
            wav, sr = t._read_entry_wav_f32({"path": str(p)})
            faults += [f"line {k + 1}: {f}" for f in sound_faults(wav, sr)]
            got = hear(p)
            e, n = word_errors(text, got)
            wrong += e
            total += n
            heard.append(got.strip())
            embs.append(np.asarray(embed(wav), dtype=np.float64))
        own = other = None
        like = ""
        if embs:
            m = np.mean(embs, axis=0)
            sims = cast @ (m / np.linalg.norm(m))
            own = float(sims[i])
            rest = np.delete(sims, i)
            other = float(rest.max()) if len(rest) else -1.0
            if other >= own:
                like = voices[int(np.flatnonzero(sims == other)[0])]["slug"]
                faults.append(f"sounds more like {like}")
        wer = wrong / max(1, total)
        if wer > max_wer:
            faults.insert(0, f"{round(100 * wer)}% of the words not understood")
        rows.append(
            {"slug": v["slug"], "ok": not faults, "words_wrong": round(wer, 4), "like_itself": own,
             "like_nearest_other": other, "faults": faults, "heard": heard}
        )
    good = sum(r["ok"] for r in rows)
    return {
        "schema": "ursula.npc_voices_check/1",
        "voices": len(rows),
        "good": good,
        "words_wrong": round(float(np.mean([r["words_wrong"] for r in rows])), 4) if rows else 1.0,
        "max_words_wrong": max_wer,
        "rows": rows,
    }


def cmd_check(a: argparse.Namespace) -> int:
    from align_and_embed_corpus import C1SpeakerEmbedder

    voices = json.loads(a.cast.read_text())["voices"]
    lines = json.loads((a.takes / "lines.json").read_text())
    dev = _trainer().resolve_device(a.device)
    rep = judge(voices, lines, a.takes, _whisper(a.whisper, dev.type if dev.type == "cuda" else "cpu"),
                C1SpeakerEmbedder(a.speaker_bin, device=a.device).embed_wav_48k, a.max_words_wrong)
    a.out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for r in rep["rows"]:
        print(f"{'good' if r['ok'] else 'FIX ':4} {r['slug']}  words wrong {100 * r['words_wrong']:5.1f}%  {'; '.join(r['faults'][:3])}")
    print(f"[check] {rep['good']} of {rep['voices']} voices are ready; {100 * rep['words_wrong']:.1f}% of words misheard overall")
    return 0 if rep["good"] == rep["voices"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("split")
    x.add_argument("--manifest", type=Path, required=True)
    x.add_argument("--parts", type=int, required=True)
    x.add_argument("--out", type=Path, required=True)
    x.set_defaults(fn=cmd_split)
    j = sub.add_parser("join")
    j.add_argument("--parts", type=Path, required=True)
    j.add_argument("--out", type=Path, required=True)
    j.set_defaults(fn=cmd_join)
    c = sub.add_parser("cast")
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--count", type=int, default=48)
    c.add_argument("--min-clips", type=int, default=12)
    c.add_argument("--min-steady", type=float, default=0.5)
    c.set_defaults(fn=cmd_cast)
    s = sub.add_parser("say")
    s.add_argument("--cast", type=Path, required=True)
    s.add_argument("--prosody-bin", type=Path, required=True)
    s.add_argument("--flow-ckpt", type=Path, required=True)
    s.add_argument("--vocoder-bin", type=Path)
    s.add_argument("--wavehax-ckpt", type=Path)
    s.add_argument("--lines", type=Path)
    s.add_argument("--voices", type=int, default=0, help="only this many voices, evenly from deep to high (0: all)")
    s.add_argument("--emotion", default="neutral")
    s.add_argument("--ode-steps", type=int, default=32, help="ODE steps (CT10c/CT11/CT13b best: 32)")
    s.add_argument(
        "--cfg-scale",
        type=float,
        default=3.0,
        help="CFG scale (CT13b --zero-f0ve best: 3.0; CT10c/CT11 legacy best: 6.0)",
    )
    s.add_argument(
        "--zero-f0ve",
        action="store_true",
        help="zero f0/vuv and fill energy=flow.energy_mean (CT13b: 48/48 pass, 2.64%% WER with cfg=3.0)",
    )
    s.add_argument(
        "--peak-limit",
        type=float,
        default=0.95,
        help="scale down only when abs peak exceeds this (0 disables)",
    )
    s.add_argument("--device", default="auto")
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(fn=cmd_say)
    k = sub.add_parser("check")
    k.add_argument("--cast", type=Path, required=True)
    k.add_argument("--takes", type=Path, required=True)
    k.add_argument("--speaker-bin", type=Path, required=True)
    k.add_argument("--whisper", default="medium.en")
    k.add_argument("--max-words-wrong", type=float, default=0.10)
    k.add_argument("--device", default="auto")
    k.add_argument("--out", type=Path, required=True)
    k.set_defaults(fn=cmd_check)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
