#!/usr/bin/env python3
"""VOXVOC02 Phase 2 Multi-Domain Escalation Trainer (imports train_vocos_v2_colab.py).

Adds:
  1. Warm-start from `.pt` checkpoint (`--init-pt`) or `.bin` (`--init-bin`)
  2. Weighted multi-corpus balanced sampling (`--source name:dir:weight:allow_upsample`)
     e.g., GTSinger 48kHz singing (60%) + VocalSet techniques (20%) + VCTK 48kHz dry speech (20%)
  3. Fixed stratified validation split across sources + High-Band Mel-L1 (3.5-18 kHz) metric
  4. Auto-writes `<out-dir>/voxvoc02_best_bundle.zip` on EVERY new best composite_score
  5. Honest plateau detection (`--patience-evals` & `--min-delta`)
  6. TF32/BF16 A100 tuning + configurable batch size (e.g., 32)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_vocos_v2_colab as base

torch.set_float32_matmul_precision("high")


def parse_source(spec: str) -> Tuple[str, Path, float, bool]:
    parts = spec.split(":")
    if len(parts) < 3:
        raise ValueError(f"Expected name:dir:weight[:allow_upsample], got {spec!r}")
    name = parts[0]
    path = Path(parts[1])
    weight = float(parts[2])
    allow_up = len(parts) >= 4 and parts[3].lower() in ("1", "true", "yes", "up")
    return name, path, weight, allow_up


def load_source_items(
    name: str,
    root: Path,
    cache_dir: Path,
    allow_upsample: bool,
    max_files: int,
    val_count: int,
    seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    if not root.exists():
        print(f"[Warn] Source {name} path missing: {root}", flush=True)
        return [], []
    wavs = sorted(list(root.rglob("*.wav")) + list(root.rglob("*.flac")))
    rng = random.Random(seed)
    if max_files > 0 and len(wavs) > max_files:
        # Even stride for singer/technique diversity
        step = max(1, len(wavs) // max_files)
        wavs = wavs[::step][:max_files]
    cache_dir.mkdir(parents=True, exist_ok=True)
    items: List[Dict] = []
    skipped = 0
    for idx, p in enumerate(wavs):
        try:
            wav, orig_sr = base.load_wav_48k_mono(p, allow_upsample=allow_upsample)
        except Exception:
            skipped += 1
            continue
        if len(wav) < base.VOCOS_CROP_SAMPLES + base.HOP_LENGTH:
            skipped += 1
            continue
        st = p.stat()
        key = hashlib.md5(f"{p}|{st.st_size}|{int(st.st_mtime)}|yin_v2_clamp".encode()).hexdigest()
        f0_p = cache_dir / f"{key}.npy"
        if f0_p.exists():
            f0 = np.load(f0_p).astype(np.float32)
            if len(f0) != len(wav) // base.HOP_LENGTH:
                f0 = base.extract_f0_yin_fast(wav)
                np.save(f0_p, f0)
        else:
            f0 = base.extract_f0_yin_fast(wav)
            np.save(f0_p, f0)
        vs = base.find_valid_starts(wav)
        if len(vs) == 0:
            skipped += 1
            continue
        items.append({
            "source": name,
            "path": str(p),
            "name": f"{name}_{p.stem}",
            "wav_i16": np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16),
            "f0": f0,
            "valid_starts": vs,
            "orig_sr": orig_sr,
        })
        if (idx + 1) % 200 == 0:
            print(f"[Data:{name}] {idx+1}/{len(wavs)} (kept={len(items)}, skip={skipped})", flush=True)
    rng.shuffle(items)
    n_val = min(val_count, max(1, len(items) // 20)) if items else 0
    val_items = items[:n_val]
    train_items = items[n_val:]
    mins = sum(len(x["wav_i16"]) for x in items) / base.SAMPLE_RATE / 60.0
    print(f"[Data:{name}] READY train={len(train_items)} val={len(val_items)} skip={skipped} ({mins:.1f} min)", flush=True)
    return train_items, val_items


def sample_weighted_batch(
    pools: List[Tuple[str, List[Dict], float]],
    batch_size: int,
    aug_prob: float,
    max_shift_st: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    names_w = [w for _, items, w in pools if items]
    valid_pools = [(n, items, w) for n, items, w in pools if items]
    tot = sum(names_w)
    probs = [w / tot for w in names_w]
    chosen_items = []
    for _ in range(batch_size):
        u = random.random()
        acc = 0.0
        pick = valid_pools[-1][1]
        for _, items, p in zip([x[0] for x in valid_pools], [x[1] for x in valid_pools], probs):
            acc += p
            if u <= acc:
                pick = items
                break
        chosen_items.append(random.choice(pick))

    wavs, f0s = [], []
    shifts = [s for s in range(-max_shift_st, max_shift_st + 1) if s != 0]
    for item in chosen_items:
        wav = item["wav_i16"].astype(np.float32) / 32767.0
        f0 = item["f0"]
        if shifts and random.random() < aug_prob:
            st = float(random.choice(shifts))
            wav_s, f0_s = base.varispeed_resample(wav, f0, st)
            n_fr = len(wav_s) // base.HOP_LENGTH
            if n_fr >= base.VOCOS_CROP_FRAMES:
                sf_idx = random.randint(0, n_fr - base.VOCOS_CROP_FRAMES)
                seg = wav_s[sf_idx * base.HOP_LENGTH : (sf_idx + base.VOCOS_CROP_FRAMES) * base.HOP_LENGTH]
                f0_seg = f0_s[sf_idx : sf_idx + base.VOCOS_CROP_FRAMES]
                if float(np.sqrt(np.mean(seg * seg))) >= 0.01:
                    wavs.append(seg)
                    f0s.append(f0_seg)
                    continue
        sf_idx = int(random.choice(item["valid_starts"]))
        wavs.append(wav[sf_idx * base.HOP_LENGTH : (sf_idx + base.VOCOS_CROP_FRAMES) * base.HOP_LENGTH])
        f0s.append(f0[sf_idx : sf_idx + base.VOCOS_CROP_FRAMES])
    return torch.from_numpy(np.stack(wavs, axis=0)), torch.from_numpy(np.stack(f0s, axis=0))


@torch.no_grad()
def evaluate_stratified(
    gen: base.VocosHNMV2,
    val_items: List[Dict],
    mel_fn: base.MelSpectrogram48k,
    spec_loss_fn: base.PhaseAwareMRSTFTLoss,
    device: torch.device,
    out_wav_dir: Path,
) -> Dict:
    gen.eval()
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    max_frames = int(4.0 * base.SAMPLE_RATE / base.HOP_LENGTH)
    mel_l1s, hf_mel_l1s, stft_ls, phase_ls, zcr_rs = [], [], [], [], []
    by_src: Dict[str, List[float]] = {}
    # High-band mel bins (roughly >= 3.5 kHz on 80-bin HTK 40..18000 Hz)
    hf_start = 42

    for i, item in enumerate(val_items):
        wav_np = item["wav_i16"].astype(np.float32) / 32767.0
        n_fr = min(max_frames, len(wav_np) // base.HOP_LENGTH)
        if n_fr < 40:
            continue
        wav_np = wav_np[: n_fr * base.HOP_LENGTH]
        f0_np = item["f0"][:n_fr]

        wav_t = torch.from_numpy(wav_np)[None, :].to(device)
        f0_t = torch.from_numpy(f0_np)[None, :].to(device)
        mel_t = mel_fn(wav_t, safe_grad=False)
        pred_t = gen(mel_t, f0_t, seed=42 + i)
        mel_p = mel_fn(pred_t, safe_grad=False)

        ml1 = float(F.l1_loss(mel_p, mel_t).item())
        hfl1 = float(F.l1_loss(mel_p[:, hf_start:, :], mel_t[:, hf_start:, :]).item())
        lm, _lc, lp = spec_loss_fn(pred_t, wav_t)
        pred_np = pred_t[0].cpu().numpy()
        z_ref = base.zero_crossing_rate_hz(wav_np)
        z_pred = base.zero_crossing_rate_hz(pred_np)
        zr = z_pred / max(z_ref, 1.0)

        mel_l1s.append(ml1)
        hf_mel_l1s.append(hfl1)
        stft_ls.append(float(lm.item()))
        phase_ls.append(float(lp.item()))
        zcr_rs.append(zr)
        by_src.setdefault(item["source"], []).append(ml1)

        if i < 8:
            tag = f"{i:02d}_{item['name'][:30]}"
            sf.write(str(out_wav_dir / f"{tag}_ref.wav"), wav_np, base.SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(out_wav_dir / f"{tag}_voxvoc02.wav"), pred_np, base.SAMPLE_RATE, subtype="PCM_16")

    mean_mel = float(np.mean(mel_l1s))
    mean_hf = float(np.mean(hf_mel_l1s))
    mean_stft = float(np.mean(stft_ls))
    mean_phase = float(np.mean(phase_ls))
    mean_zcr = float(np.mean(zcr_rs))
    zcr_pen = abs(math.log(max(mean_zcr, 0.1)))
    composite = mean_mel + 0.35 * mean_hf + 0.25 * mean_stft + 0.20 * mean_phase + 0.35 * zcr_pen
    return {
        "mel_l1": round(mean_mel, 4),
        "hf_mel_l1": round(mean_hf, 4),
        "mr_stft": round(mean_stft, 4),
        "phase_if_loss": round(mean_phase, 4),
        "zcr_ratio": round(mean_zcr, 4),
        "zcr_ratio_max": round(float(np.max(zcr_rs)), 4),
        "by_src_mel_l1": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_src.items())},
        "composite_score": round(composite, 4),
    }


def write_bundle(out_dir: Path, ab_dir: Path, zip_path: Path) -> None:
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(out_dir / "ursula_vocos_v2_48k.bin", "ursula_vocos_v2_48k.bin")
        zf.write(out_dir / "metrics_history.json", "metrics_history.json")
        for p in sorted(ab_dir.glob("*.wav")):
            zf.write(p, f"{ab_dir.name}/{p.name}")
    tmp.replace(zip_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", required=True, help="name:dir:weight[:allow_upsample]")
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/voxvoc02_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/voxvoc02_p2"))
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--init-bin", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--disc-frames", type=int, default=64)
    ap.add_argument("--n-harmonics", type=int, default=256)
    ap.add_argument("--lr-g", type=float, default=1.5e-4)
    ap.add_argument("--lr-d", type=float, default=1.5e-4)
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--varispeed-prob", type=float, default=0.5)
    ap.add_argument("--varispeed-max-st", type=int, default=3)
    ap.add_argument("--mel-blur-prob", type=float, default=0.30)
    ap.add_argument("--max-per-source", type=int, default=1500)
    ap.add_argument("--val-per-source", type=int, default=6)
    ap.add_argument("--patience-evals", type=int, default=3)
    ap.add_argument("--min-delta", type=float, default=0.004)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    pools = []
    val_items = []
    for spec in args.source:
        name, root, weight, allow_up = parse_source(spec)
        tr, va = load_source_items(name, root, args.cache_dir, allow_up, args.max_per_source, args.val_per_source, args.seed)
        if tr:
            pools.append((name, tr, weight))
            val_items.extend(va)
    if not pools:
        raise RuntimeError("No training data loaded!")
    print(f"[TrainP2] sources={[(n, len(it), w) for n, it, w in pools]} val_total={len(val_items)}", flush=True)

    mel_fn = base.MelSpectrogram48k().to(device)
    spec_loss = base.PhaseAwareMRSTFTLoss().to(device)
    flags = base.FLAG_CARRIER_COVERAGE_MASK | base.FLAG_NOISE_RESIDUAL_WEIGHT

    gen = base.VocosHNMV2(num_harmonics=args.n_harmonics, flags=flags).to(device)
    if args.init_pt is not None and args.init_pt.exists():
        ckpt = torch.load(args.init_pt, map_location="cpu", weights_only=False)
        gen.load_state_dict(ckpt["gen"], strict=True)
        print(f"[TrainP2] Warm-started from PT {args.init_pt} (prev step={ckpt.get('step')})", flush=True)
    elif args.init_bin is not None and args.init_bin.exists():
        gen = base.load_voxvoc_bin(args.init_bin, override_n_harmonics=args.n_harmonics, override_flags=flags).to(device)
        print(f"[TrainP2] Warm-started from BIN {args.init_bin}", flush=True)
    else:
        all_tr = [it for _, its, _ in pools for it in its]
        m_mean, m_std = base.compute_mel_stats(all_tr, mel_fn, device, max_samples=256)
        gen.mel_mean.copy_(m_mean.to(device))
        gen.mel_std.copy_(m_std.to(device))

    ema_gen = copy.deepcopy(gen).eval()
    for p in ema_gen.parameters():
        p.requires_grad_(False)
    disc = base.CombinedDiscriminatorV2().to(device)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, args.steps), eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, args.steps - args.warmup_steps), eta_min=1e-5)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Initial baseline eval (step 0)
    m0 = evaluate_stratified(ema_gen, val_items, mel_fn, spec_loss, device, args.out_dir / "ab_step_00000")
    m0["step"] = 0
    history = [m0]
    best_score = m0["composite_score"]
    stale = 0
    print(f"[Eval step 0] {json.dumps(m0)}", flush=True)
    (args.out_dir / "metrics_history.json").write_text(json.dumps(history, indent=2) + "\n")
    t0 = time.time()

    for step in range(1, args.steps + 1):
        gen.train()
        wav_cpu, f0_cpu = sample_weighted_batch(pools, args.batch_size, args.varispeed_prob, args.varispeed_max_st)
        wav = wav_cpu.to(device, non_blocking=True)
        f0 = f0_cpu.to(device, non_blocking=True)
        with torch.no_grad():
            mel = mel_fn(wav, safe_grad=False)
            mel_in = base.apply_mel_blur_aug(mel, prob=args.mel_blur_prob)
            alpha_ref = base.estimate_harmonicity_target(wav, f0, mel_fn.hann_window)

        gan_active = step > args.warmup_steps
        d_val, adv_val, fm_val = 0.0, 0.0, 0.0

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred, aux = gen(mel_in, f0, return_aux=True)
            mel_pred = mel_fn(pred, safe_grad=True)
            l_mel = F.l1_loss(mel_pred, mel)
            l_mag, l_cplx, l_phase = spec_loss(pred, wav)
            vm = aux["uv"].expand_as(aux["mix_logit"])
            l_alpha = (
                (F.binary_cross_entropy_with_logits(aux["mix_logit"], alpha_ref, reduction="none") * vm).sum()
                / vm.sum().clamp(min=1.0)
            )

        if gan_active:
            d_len = min(base.VOCOS_CROP_FRAMES, args.disc_frames) * base.HOP_LENGTH
            s0 = random.randint(0, base.VOCOS_CROP_SAMPLES - d_len)
            y_r = wav[:, s0 : s0 + d_len].unsqueeze(1)
            y_f = pred[:, s0 : s0 + d_len].unsqueeze(1)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                r_outs, _ = disc(y_r)
                f_outs, _ = disc(y_f.detach())
                l_d = base.hinge_d_loss(r_outs, f_outs)
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 10.0)
            opt_d.step()
            sched_d.step()
            d_val = float(l_d.item())

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                r_outs, r_fmaps = disc(y_r)
                f_outs, f_fmaps = disc(y_f)
                l_adv = base.hinge_g_loss(f_outs)
                l_fm = base.fm_loss(r_fmaps, f_fmaps)
            adv_val = float(l_adv.item())
            fm_val = float(l_fm.item())
        else:
            l_adv = pred.new_tensor(0.0)
            l_fm = pred.new_tensor(0.0)

        l_g = 45.0 * l_mel + 15.0 * l_mag + 10.0 * l_cplx + 12.0 * l_phase + 2.0 * l_alpha + (1.5 * l_adv + 3.0 * l_fm if gan_active else 0.0)
        opt_g.zero_grad(set_to_none=True)
        l_g.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
        opt_g.step()
        sched_g.step()

        with torch.no_grad():
            for ep, p in zip(ema_gen.parameters(), gen.parameters()):
                ep.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)

        if step % args.log_every == 0 or step == 1:
            print(
                f"step {step:5d}/{args.steps} | mel={l_mel.item():.3f} mag={l_mag.item():.3f} "
                f"cplx={l_cplx.item():.3f} ph={l_phase.item():.3f} alp={l_alpha.item():.3f} "
                f"adv={adv_val:.3f} fm={fm_val:.3f} d={d_val:.3f} | {time.time()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ab_dir = args.out_dir / f"ab_step_{step:05d}"
            m = evaluate_stratified(ema_gen, val_items, mel_fn, spec_loss, device, ab_dir)
            m["step"] = step
            history.append(m)
            (args.out_dir / "metrics_history.json").write_text(json.dumps(history, indent=2) + "\n")
            print(f"[Eval step {step}] {json.dumps(m)}", flush=True)

            if m["composite_score"] < best_score - args.min_delta:
                best_score = m["composite_score"]
                stale = 0
                base.export_voxvoc_bin(ema_gen, args.out_dir / "ursula_vocos_v2_48k.bin", magic=base.VOXVOC02_MAGIC)
                torch.save({"step": step, "gen": ema_gen.state_dict(), "metrics": m}, args.out_dir / "best_ema.pt")
                write_bundle(args.out_dir, ab_dir, args.out_dir / "voxvoc02_best_bundle.zip")
                print(f"[BEST] Saved bundle @ step {step} score={best_score:.4f}", flush=True)
            else:
                stale += 1
                print(f"[PLATEAU] {stale}/{args.patience_evals} stale evals (best={best_score:.4f}, curr={m['composite_score']:.4f})", flush=True)
                if args.patience_evals > 0 and stale >= args.patience_evals:
                    print(f"[STOP] Plateau reached at step {step}!", flush=True)
                    break

    print(f"[Done] Best composite_score={best_score:.4f} -> {args.out_dir / 'voxvoc02_best_bundle.zip'}", flush=True)


if __name__ == "__main__":
    main()
