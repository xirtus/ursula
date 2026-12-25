#!/usr/bin/env python3
"""Train the performer (`URSPERF1`): how a score is sung, and the tone that goes with it.

`VOXFLOW2` is trained with an averaging loss, so it sings the mean of all takes and every held
note comes out as one steady slab. This script adds the two networks described in
`crates/ursula-engine/src/perform.rs`:

* take: flow matching over [pitch offset, loudness], conditioned on the frozen VOXFLOW2 trunk;
* tone: the VOXFLOW2 trunk with the take as two more inputs, first with L1, then against a
  multi-window mel discriminator so that the tone moves as much as in a recording.

The notes in the GTSinger files are automatic and often 2 or 3 semitones off, so `prepare`
transcribes the score again from the pitch that was sung.

    python train_performer.py prepare <GTSinger/English> <work dir> --base models/ursula_flow2_29.bin
    python train_performer.py take    <work dir> --minutes 25
    python train_performer.py tone    <work dir> --minutes 4  --base models/ursula_flow2_29.bin
    python train_performer.py tone    <work dir> --minutes 25 --base ... --adversarial 0.5
    python train_performer.py export  <work dir> <out.bin> --base models/ursula_flow2_29.bin

Data licence: GTSinger is CC BY-NC-SA 4.0, so weights trained on it are for non-commercial use.
"""
import argparse
import copy
import json
import pickle
import struct
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

import ingest_open_corpus as corpus
import train_flow_human as human
from train_flow2_conformer import (
    SIL_PH_IDX,
    VoxFlow2Conformer,
    _w_f16,
    _w_f32,
    load_voxflow2_bin_numpy,
    make_scalars_11,
    sinusoidal_time_emb,
)
from train_flow_acoustic import VOWEL_SET

SINGERS = {"EN-Alto-1": 20, "EN-Tenor-1": 21}
HELD_OUT = {"edelweiss", "somewhere over the rainbow", "Stay"}
FPS = 200
DILATIONS = (1, 2, 4, 8, 16, 32, 1, 4, 16, 2)
CHANNELS = 160
SCALE = (3.5, 2.4)  # pitch offset / 3 st and loudness, to about unit variance
COND = 256 + 3 + 11 + 2
NOISE = 8  # white-noise inputs of the tone trunk: material for breath and grain
LOG_SILENCE = -11.512925
ARRAYS = {
    "mel": ((80,), "f2"),
    "enc": ((256,), "f2"),
    "base_pros": ((3,), "f4"),
    "pros": ((3,), "f4"),
    "scalars": ((11,), "f4"),
    "phonemes": ((3,), "i2"),
    "style": ((2,), "i1"),
}


# ---------------------------------------------------------------- score transcription

UNVOICED = {"p", "t", "k", "s", "sh", "f", "hh", "th", "ch"}
PAUSES = ("sil", "br")
CHANGE_COST, CHANGE_COST_AT_VOWEL = 16.0, 6.0


def track_pitch(wav):
    """Pitch in MIDI per 5 ms frame, NaN where unvoiced."""
    import parselmouth

    p = parselmouth.Sound(wav.astype("f8"), 48000).to_pitch_ac(
        time_step=0.005, pitch_floor=70, pitch_ceiling=1100, octave_jump_cost=0.6, voicing_threshold=0.4
    )
    n = len(wav) // 240
    t = (np.arange(n) + 0.5) * 0.005
    f = np.array(p.selected_array["frequency"])
    i = np.clip(np.round((t - p.xs()[0]) / 0.005).astype(int), 0, len(f) - 1)
    return np.where(f[i] > 0, 69 + 12 * np.log2(np.maximum(f[i], 1) / 440), np.nan)


def span(ph, n):
    return int(round(ph["start_s"] * FPS)), min(n, int(round(ph["end_s"] * FPS)))


def note_path(phonemes, pitch):
    """Whole-semitone notes per frame (Viterbi; note changes are cheap where a vowel starts)."""
    n = len(pitch)
    use, onset = np.zeros(n, bool), np.zeros(n, bool)
    for q in phonemes:
        a, b = span(q, n)
        if q["ph"] in VOWEL_SET:
            use[a:b] = True
            onset[max(0, a - 2) : a + 4] = True
        elif q["ph"] not in UNVOICED and q["ph"] not in PAUSES:
            use[a:b] = True
    use &= ~np.isnan(pitch)
    if use.sum() < 20:
        return None, 0.0
    s = np.where(use, pitch, np.nan)
    mid = np.nanmedian(s)
    s = np.where(np.abs(s - mid) > 11, s - 12 * np.round((s - mid) / 12), s)  # octave slips
    z = np.exp(2j * np.pi * s[use]).mean()
    tuning = np.angle(z) / (2 * np.pi) if abs(z) > 0.15 else 0.0
    keys = np.arange(int(np.nanmin(s)) - 1, int(np.nanmax(s)) + 3)
    x = np.where(use, s - tuning, 0)
    cost, back = np.zeros(len(keys)), np.zeros((n, len(keys)), "i2")
    for t in range(n):
        j = cost.argmin()
        change = cost[j] + (CHANGE_COST_AT_VOWEL if onset[t] else CHANGE_COST)
        back[t] = np.where(cost <= change, np.arange(len(keys)), j)
        cost = np.minimum(cost, change)
        if use[t]:
            cost = cost + np.minimum(np.abs(x[t] - keys), 1.5)
        cost -= cost.min()
    path, k = np.zeros(n, int), cost.argmin()
    for t in range(n - 1, -1, -1):
        path[t] = k
        k = back[t, k]
    return keys[path].astype(float), tuning


def transcribe(phonemes, pitch, min_note=16):
    """Replace the notes of `phonemes` by the sung ones; a vowel over two notes is split."""
    n = len(pitch)
    path, tuning = note_path(phonemes, pitch)
    if path is None:
        return phonemes
    out = []
    for q in phonemes:
        a, b = span(q, n)
        if q["ph"] in PAUSES or b <= a or q["ph"] not in VOWEL_SET:
            out.append(dict(q))
            continue
        cuts = [a] + [t for t in range(a + 1, b) if path[t] != path[t - 1]] + [b]
        notes = []
        for i, j in zip(cuts[:-1], cuts[1:]):
            if notes and (j - i < min_note or notes[-1][2] == path[i]):
                notes[-1][1] = j
            else:
                notes.append([i, j, path[i]])
        if len(notes) > 1 and notes[0][1] - notes[0][0] < min_note:
            notes[1][0] = notes[0][0]
            notes.pop(0)
        for x, (i, j, v) in enumerate(notes):
            out.append(
                dict(
                    ph=q["ph"],
                    start_s=q["start_s"] if x == 0 else i / FPS,
                    end_s=q["end_s"] if x == len(notes) - 1 else j / FPS,
                    midi_note=v + tuning,
                )
            )

    def vowel_note(indices):
        for k in indices:
            if out[k]["ph"] in PAUSES:
                return None
            if out[k]["ph"] in VOWEL_SET:
                return out[k]["midi_note"]
        return None

    # A consonant takes the note of the vowel it leads to, else of the vowel before it.
    for i, q in enumerate(out):
        if q["ph"] not in VOWEL_SET and q["ph"] not in PAUSES:
            v = vowel_note(range(i + 1, len(out)))
            v = vowel_note(range(i - 1, -1, -1)) if v is None else v
            q["midi_note"] = float(np.median(path) + tuning) if v is None else v
    return out


def vibrato_frames(phonemes, pitch):
    """1 on held vowels whose pitch swings 4 to 8 times a second."""
    out = np.zeros(len(pitch), "f4")
    k = np.hanning(43) / np.hanning(43).sum()
    hz = np.fft.rfftfreq(1024, 1 / FPS)
    band = (hz > 4) & (hz < 8)
    for q in phonemes:
        a, b = span(q, len(pitch))
        if q["ph"] not in VOWEL_SET or b - a < 70:
            continue
        y = pitch[a + 20 : b]
        ok = ~np.isnan(y)
        if ok.mean() < 0.9:
            continue
        y = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
        d = y - np.convolve(np.pad(y, 21, "edge"), k, "valid")
        power = np.abs(np.fft.rfft(d * np.hanning(len(d)), 1024)) ** 2
        if d.std() > 0.14 and power[band].sum() > 0.55 * power.sum():
            out[a:b] = 1
    return out


# ---------------------------------------------------------------- prepare

def prepare_one(job):
    wav_path, singer, song, group, gain = job
    try:
        meta_path = Path(wav_path).with_suffix(".json")
        phonemes, _ = corpus.parse_gtsinger_json(meta_path, sf.info(wav_path).duration)
        wav = human.read_wav_resampled_48k_mono(Path(wav_path), gain)
        pitch = track_pitch(wav)
        phonemes = transcribe(phonemes, pitch)
        technique = corpus.GTSINGER_GROUP_TO_TECHNIQUE.get(group, group)
        item = human.build_human_aligned_item(
            singer_id=SINGERS[singer],
            wav=wav,
            raw_phonemes=phonemes,
            style_technique=technique,
            mel_fn=human.MelSpectrogram48k(),
        )
        n = item["mel"].shape[1]

        def fit(x, fill):
            return np.pad(x, (0, max(0, n - len(x))), constant_values=fill)[:n].astype("f4")

        slide = np.zeros(n, "f4")
        for word in json.loads(meta_path.read_text()):
            for a, b, x in zip(word["ph_start"], word["ph_end"], word["glissando"]):
                if x == "1":
                    slide[int(a * FPS) : int(b * FPS)] = 1
        item["style"] = np.stack([fit(vibrato_frames(phonemes, pitch), 0), slide], 1)
        item["pitch"] = fit(pitch, np.nan)
        item["info"] = dict(sid=SINGERS[singer], song=song, wav=wav_path)
        return item
    except Exception as e:  # one broken file must not stop the run; it is counted and named
        return f"{wav_path}: {e!r}"


def prepare(args):
    jobs = []
    for singer in SINGERS:
        wavs = sorted((args.corpus / singer).rglob("*.wav"))
        plain = [w for w in wavs if w.parts[-2] == "Control_Group"][::5]
        gain = human.TARGET_STUDIO_ACTIVE_RMS / np.median([human.measure_active_rms(w) for w in plain])
        jobs += [(str(w), singer, w.parts[-3], w.parts[-2], gain) for w in wavs if "Speech" not in w.parts[-2]]
    with Pool(args.threads) as pool:
        items = pool.map(prepare_one, jobs, chunksize=8)
    bad = [i for i in items if isinstance(i, str)]
    items = [i for i in items if not isinstance(i, str) and i["mel"].shape[1] >= 100]
    print(f"{len(items)} phrases, {len(bad)} unreadable", *bad[:5], sep="\n")

    args.work.mkdir(parents=True, exist_ok=True)
    ends = np.cumsum([0] + [i["mel"].shape[1] for i in items])
    out = {
        k: np.lib.format.open_memmap(args.work / f"{k}.npy", "w+", dtype, (int(ends[-1]),) + shape)
        for k, (shape, dtype) in ARRAYS.items()
    }
    model, meta = load_voxflow2(args.base), []
    torch.set_num_threads(args.threads)
    for item, a, b in zip(items, ends[:-1], ends[1:]):
        meta.append(dict(item["info"], a=int(a), b=int(b)))
        n, sc = int(b - a), make_scalars_11(item["scalars"], 1.0)
        ids = np.stack([item[k] for k in ("prev_ph", "cur_ph", "next_ph")], 1)
        start = 0
        while True:
            end, skip = min(n, start + 1024), 50 if start else 0
            t = torch.from_numpy(ids[None, start:end].astype("i8"))
            with torch.inference_mode():
                feats = model.build_frame_feats(
                    torch.tensor([item["info"]["sid"]]), t[..., 0], t[..., 1], t[..., 2],
                    torch.from_numpy(sc[None, start:end]),
                )
                enc, pros, _ = model.encode_conformer(feats)
            out["enc"][a + start + skip : a + end] = enc[0, skip:].numpy()
            out["base_pros"][a + start + skip : a + end] = pros[0, skip:].numpy()
            if end == n:
                break
            start = end - 100
        pros, voiced = item["prosody"].T.copy(), item["prosody"][2] > 0
        offset = item["pitch"] - (sc[:, 0] * 12 + 57)
        good = (np.abs(np.nan_to_num(offset, nan=99)) < 6) & (sc[:, 0] != 0)
        pros[good, 0] = np.clip(offset[good], -4, 4) / 3
        if voiced.any():
            pros[:, 0] = np.interp(np.arange(n), np.flatnonzero(voiced), pros[voiced, 0])
        out["mel"][a:b], out["pros"][a:b], out["scalars"][a:b] = item["mel"].T, pros, sc
        out["phonemes"][a:b], out["style"][a:b] = ids, item["style"]
    (args.work / "meta.pkl").write_bytes(pickle.dumps(meta))


# ---------------------------------------------------------------- networks

def load_voxflow2(path):
    """VOXFLOW2 `.bin` as a torch model."""
    w = load_voxflow2_bin_numpy(Path(path))
    m = VoxFlow2Conformer(w["n_singers"])

    def put(mod, t):
        mod.weight.data.copy_(torch.from_numpy(np.ascontiguousarray(t[0])).view_as(mod.weight))
        mod.bias.data.copy_(torch.from_numpy(np.ascontiguousarray(t[1])))

    m.mel_mean.copy_(torch.from_numpy(w["mel_mean"]))
    m.mel_std.copy_(torch.from_numpy(w["mel_std"]))
    m.singer_emb.weight.data.copy_(torch.from_numpy(w["singer_emb"]))
    m.phoneme_emb.weight.data.copy_(torch.from_numpy(w["phoneme_emb"]))
    for k in ("dur_in", "dur_out", "in_proj", "in_norm", "enc_norm", "pros_head", "base_mel_head", "ref_in", "ref_out"):
        put(getattr(m, k), w[k])
    for layer, lw in zip(m.layers, w["layers"]):
        for k, t in lw.items():
            put(getattr(layer, k), t)
    for blocks, bw in ((m.dur_blocks, w["dur_blocks"]), (m.ref_blocks, w["ref_blocks"])):
        for block, b in zip(blocks, bw):
            put(block.conv, b[:2])
            put(block.norm, b[2:])
    return m.eval()


class ResBlock(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 5, dilation=dilation, padding=2 * dilation)
        self.norm = nn.LayerNorm(ch)

    def forward(self, x):
        return x + F.silu(self.norm(self.conv(x).transpose(1, 2)).transpose(1, 2))


class Take(nn.Module):
    """Velocity field of the take: x [B, 2, T], t [B], cond [B, COND, T] -> [B, 2, T]."""

    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(2 + 16 + COND, CHANNELS, 1)
        self.blocks = nn.ModuleList([ResBlock(CHANNELS, d) for d in DILATIONS])
        self.output = nn.Conv1d(CHANNELS, 2, 1)
        nn.init.normal_(self.output.weight, std=0.005)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, t, cond):
        te = sinusoidal_time_emb(t)[:, :, None].expand(-1, -1, x.shape[2])
        h = F.silu(self.input(torch.cat([x, te, cond], 1)))
        for b in self.blocks:
            h = b(h)
        return self.output(h)


class Tone(nn.Module):
    """VOXFLOW2 trunk that also hears the take. Starts out identical to the base voice."""

    def __init__(self, base):
        super().__init__()
        self.m = load_voxflow2(base)
        old, new = self.m.in_proj, nn.Linear(self.m.in_proj.in_features + 2 + NOISE, self.m.in_proj.out_features)
        new.weight.data.zero_()
        new.weight.data[:, : old.in_features] = old.weight.data
        new.bias.data.copy_(old.bias.data)
        self.m.in_proj = new
        self.m.ref_in = self.m.ref_blocks = self.m.ref_out = None
        for part in (self.m.dur_in, self.m.dur_blocks, self.m.dur_out):
            part.requires_grad_(False)

    def forward(self, sid, ids, scalars, take):
        feats = self.m.build_frame_feats(sid, ids[..., 0], ids[..., 1], ids[..., 2], scalars)
        _, pros, mel = self.m.encode_conformer(torch.cat([feats, take, torch.randn(*take.shape[:2], NOISE)], -1))
        return pros, mel


class WindowJudge(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        sizes = (1, ch, ch * 2, ch * 3)
        self.layers = nn.ModuleList(
            [nn.utils.spectral_norm(nn.Conv2d(a, b, 4, 2, 1)) for a, b in zip(sizes[:-1], sizes[1:])]
        )
        self.output = nn.Conv2d(sizes[-1], 1, 3, 1, 1)

    def forward(self, x):
        feats, x = [], x[:, None]
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.2)
            feats.append(x)
        return self.output(x), feats


class Judge(nn.Module):
    """Tells recorded mels from made ones over 0.16, 0.48 and 1.28 seconds."""

    WINDOWS = (32, 96, 256)

    def __init__(self):
        super().__init__()
        self.parts = nn.ModuleList([WindowJudge() for _ in self.WINDOWS])

    def forward(self, x, starts):
        return [p(x[:, a : a + w].transpose(1, 2)) for p, w, a in zip(self.parts, self.WINDOWS, starts)]


# ---------------------------------------------------------------- training

def open_work(work):
    arrays = {k: np.load(work / f"{k}.npy", mmap_mode="r") for k in ARRAYS}
    meta = pickle.loads((work / "meta.pkl").read_bytes())
    train = [m for m in meta if m["song"] not in HELD_OUT]
    p = np.array([m["b"] - m["a"] for m in train], float)
    return arrays, meta, train, p / p.sum()


def average(avg, net, step, cap):
    d = min(cap, (1 + step) / (10 + step))
    with torch.no_grad():
        for a, b in zip(avg.parameters(), net.parameters()):
            a.lerp_(b, 1 - d)


def train_take(args):
    data, _, train, p = open_work(args.work)
    path = args.work / "take.pt"
    net = Take()
    avg = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=0.01)
    step = 0
    if path.exists():
        s = torch.load(path)
        net.load_state_dict(s["net"])
        avg.load_state_dict(s["avg"])
        opt.load_state_dict(s["opt"])
        step = s["step"]
        for g in opt.param_groups:
            g["lr"] = args.lr
    rng, B, T = np.random.default_rng(step), 16, 400
    begin, losses = time.time(), []
    while time.time() - begin < args.minutes * 60:
        cond, y, w = np.zeros((B, T, COND), "f4"), np.zeros((B, T, 2), "f4"), np.zeros((B, T), "f4")
        for i, k in enumerate(rng.choice(len(train), B, p=p)):
            m = train[k]
            a = m["a"] + int(rng.integers(0, max(1, m["b"] - m["a"] - T)))
            b = min(m["b"], a + T)
            base = data["base_pros"][a:b]
            cond[i, : b - a] = np.concatenate([data["enc"][a:b], base, data["scalars"][a:b], data["style"][a:b]], 1)
            y[i, : b - a] = (data["pros"][a:b, :2] - base[:, :2]) * SCALE
            w[i, : b - a] = 1
        cond = torch.from_numpy(cond).transpose(1, 2)
        y = torch.from_numpy(y).transpose(1, 2).clamp(-6, 6)
        w = torch.from_numpy(w)[:, None]
        t = (torch.arange(B) + torch.rand(B)) / B
        x, tt = torch.randn_like(y), t[:, None, None]
        v = net((1 - tt) * x + tt * y, t, cond)
        loss = ((v - (y - x)) ** 2 * w).sum() / w.sum() / 2
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        average(avg, net, step, 0.999)
        losses.append(loss.item())
        if step % 200 == 0:
            print(step, round(float(np.mean(losses[-200:])), 4), flush=True)
    torch.save(dict(net=net.state_dict(), avg=avg.state_dict(), opt=opt.state_dict(), step=step), path)


def heard_take(pros):
    """The two curves the tone trunk hears; must match `perform_score` in perform.rs."""
    return np.stack([pros[:, 0], gaussian_filter1d(pros[:, 1], 4)], 1).astype("f4")


def tone_crop(data, m, T, rng, augment):
    a = m["a"] + int(rng.integers(0, max(1, m["b"] - m["a"] - T)))
    b = min(m["b"], a + T)
    n = b - a
    mel, sc = np.full((T, 80), LOG_SILENCE, "f4"), np.zeros((T, 11), "f4")
    ids, pros = np.full((T, 3), SIL_PH_IDX, "i8"), np.tile(np.array([0, -2.5, -1], "f4"), (T, 1))
    mel[:n], sc[:n], ids[:n], pros[:n] = (data[k][a:b] for k in ("mel", "scalars", "phonemes", "pros"))
    clean = float(rng.random() < 0.5)
    if clean:  # the "clean studio" switch: true silence between phrases
        quiet = (ids[:, 1] == SIL_PH_IDX) & (pros[:, 2] < 0) & (pros[:, 1] < -0.9)
        quiet = np.convolve(quiet, np.ones(13), "same") > 12.5
        mel[quiet] = LOG_SILENCE
        pros[quiet, 1] = -2.5
    sc[:, 10] = clean
    take = heard_take(pros)
    if augment:
        take[:, 1] += gaussian_filter1d(rng.normal(size=T), 12) * 0.25
    return ids, sc, take, pros, mel


def train_tone(args):
    data, meta, train, p = open_work(args.work)
    held = [m for m in meta if m["song"] in HELD_OUT]
    path = args.work / "tone.pt"
    net, judge = Tone(args.base), Judge()
    avg = copy.deepcopy(net)
    og = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    oj = torch.optim.AdamW(judge.parameters(), args.lr, betas=(0.8, 0.99))
    step = 0
    if path.exists():
        s = torch.load(path)
        for k, part in (("net", net), ("avg", avg), ("judge", judge), ("og", og), ("oj", oj)):
            part.load_state_dict(s[k])
        step = s["step"]
    rng, B, T = np.random.default_rng(step), 8, 256
    mean, std = net.m.mel_mean, net.m.mel_std.clamp(min=1e-5)

    def batch(items, r, augment=True):
        rows = [tone_crop(data, m, T, r, augment) for m in items]
        sid = torch.tensor([m["sid"] for m in items])
        return [sid] + [torch.from_numpy(np.stack(c)) for c in zip(*rows)]

    checks = []
    for k in range(4):
        r = np.random.default_rng(k)
        checks.append(batch([held[i] for i in r.integers(0, len(held), B)], r, False))

    begin, log = time.time(), []
    while time.time() - begin < args.minutes * 60:
        sid, ids, sc, take, target, mel = batch([train[k] for k in rng.choice(len(train), B, p=p)], rng)
        y = (mel - mean) / std
        pros, x = net(sid, ids, sc, take)
        l1 = ((x - y).abs() * (0.3 + sc[..., 1:2])).mean()
        slope = ((x[:, 1:] - x[:, :-1]) - (y[:, 1:] - y[:, :-1])).abs().mean()
        voiced = F.binary_cross_entropy_with_logits(pros[..., 2], (target[..., 2] > 0).float())
        still = 0.1 if args.adversarial > 0 else 0.5  # this term alone would freeze the tone
        loss = l1 + still * slope + 0.3 * voiced + 0.1 * (pros[..., :2] - target[..., :2]).abs().mean()
        if args.adversarial > 0:
            starts = [int(rng.integers(0, T - w + 1)) for w in Judge.WINDOWS]
            real = y.clamp(-4, 4)
            lj = sum(
                ((r[0] - 1) ** 2).mean() + (f[0] ** 2).mean()
                for r, f in zip(judge(real, starts), judge(x.detach(), starts))
            )
            oj.zero_grad()
            lj.backward()
            oj.step()
            r, f = judge(real, starts), judge(x, starts)
            fool = sum(((k[0] - 1) ** 2).mean() for k in f)
            match = sum((u.detach() - v).abs().mean() for a, b in zip(r, f) for u, v in zip(a[1], b[1]))
            loss = loss + args.adversarial * (fool + match)
        og.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        og.step()
        step += 1
        average(avg, net, step, 0.998)
        with torch.no_grad():
            moves = (x[:, 1:] - x[:, :-1]).abs().mean() / (y[:, 1:] - y[:, :-1]).abs().mean()
        log.append((l1.item(), moves.item()))
        if step % 200 == 0:
            with torch.no_grad():
                v = np.mean([(avg(*c[:4])[1] - (c[5] - mean) / std).abs().mean().item() for c in checks])
            a, b = np.mean(log[-200:], 0)
            print(f"{step} L1 {a:.3f} movement against real {b:.3f} held-out L1 {v:.4f}", flush=True)
    state = {k: q.state_dict() for k, q in (("net", net), ("avg", avg), ("judge", judge), ("og", og), ("oj", oj))}
    torch.save(dict(state, step=step), path)


# ---------------------------------------------------------------- export

def export(args):
    take, tone = Take(), Tone(args.base)
    take.load_state_dict(torch.load(args.work / "take.pt")["avg"])
    tone.load_state_dict(torch.load(args.work / "tone.pt")["avg"])
    m = tone.m
    out = bytearray(Path(args.base).read_bytes())
    out += b"URSPERF1" + struct.pack(f"<{3 + len(DILATIONS)}I2f", CHANNELS, len(DILATIONS), NOISE, *DILATIONS, *SCALE)

    def layer(*mods):
        for mod in mods:
            weight = _w_f32 if isinstance(mod, nn.LayerNorm) else _w_f16
            out.extend(weight(mod.weight) + _w_f32(mod.bias))

    layer(take.input)
    for b in take.blocks:
        layer(b.conv, b.norm)
    layer(take.output)
    out += _w_f16(m.singer_emb.weight) + _w_f16(m.phoneme_emb.weight)
    layer(m.in_proj, m.in_norm)
    for c in m.layers:
        layer(c.attn_norm, c.qkv_proj, c.out_proj, c.conv_norm, c.conv_pw1, c.conv_dw, c.conv_ln, c.conv_pw2)
        layer(c.ffn_norm, c.ffn_w1, c.ffn_w2)
    layer(m.enc_norm, m.pros_head, m.base_mel_head)
    args.out.write_bytes(out)
    print(f"{args.out}: {len(out)} bytes")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    steps = {}
    for name, fn in (("prepare", prepare), ("take", train_take), ("tone", train_tone), ("export", export)):
        s = steps[name] = sub.add_parser(name)
        s.set_defaults(fn=fn)
        if name == "prepare":
            s.add_argument("corpus", type=Path)
        s.add_argument("work", type=Path)
        s.add_argument("--threads", type=int, default=4)
        if name != "take":
            s.add_argument("--base", type=Path, required=True)
    steps["export"].add_argument("out", type=Path)
    for name in ("take", "tone"):
        steps[name].add_argument("--minutes", type=float, default=20)
        steps[name].add_argument("--lr", type=float, default=2e-4)
    steps["tone"].add_argument("--adversarial", type=float, default=0.0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    args.fn(args)


if __name__ == "__main__":
    main()
