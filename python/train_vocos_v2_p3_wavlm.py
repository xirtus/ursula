#!/usr/bin/env python3
"""GPU Wave 1 (G1): VOXVOC02-P3 with frozen WavLM-Base perceptual feature loss.

Training-only perceptual supervision (WavLM is NEVER exported -> 0 extra Rust bytes!).
Warm-starts from VOXVOC02-P2 best_ema.pt (composite=0.6602) on the EXACT same
stratified GTSinger + VCTK 48 kHz validation split for an apples-to-apples KEEP/KILL test.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_vocos_v2_colab as base
import train_vocos_v2_p2 as p2

torch.set_float32_matmul_precision("high")


class FrozenWavLMPerceptualLoss(nn.Module):
    """Multi-layer L1 feature matching on frozen microsoft/wavlm-base (16 kHz, layers 2,4,6,8)."""

    def __init__(self, model_id: str = "microsoft/wavlm-base", layers: tuple[int, ...] = (2, 4, 6, 8)) -> None:
        super().__init__()
        from transformers import WavLMModel
        self.wavlm = WavLMModel.from_pretrained(model_id)
        self.wavlm.eval()
        for p in self.wavlm.parameters():
            p.requires_grad_(False)
        self.layers = layers

    def _to_16k(self, wav_48k: torch.Tensor) -> torch.Tensor:
        # Clean 3:1 anti-aliased downsample (48 kHz -> 16 kHz) via 9-tap Hann lowpass + stride 3
        x = wav_48k.unsqueeze(1)
        # Normalize per-utterance RMS for WavLM stability
        rms = torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-8)
        x = (x / rms.clamp(min=0.02)).clamp(-5.0, 5.0)
        k = torch.tensor([0.02, 0.06, 0.12, 0.18, 0.24, 0.18, 0.12, 0.06, 0.02], device=x.device, dtype=x.dtype).view(1, 1, 9)
        y = F.conv1d(F.pad(x, (4, 4), mode="reflect"), k, stride=3)
        return y.squeeze(1)

    def forward(self, y_hat_48k: torch.Tensor, y_real_48k: torch.Tensor) -> torch.Tensor:
        x_f = self._to_16k(y_hat_48k)
        with torch.no_grad():
            x_r = self._to_16k(y_real_48k)
            out_r = self.wavlm(x_r, output_hidden_states=True).hidden_states
            ref_feats = [out_r[i].detach() for i in self.layers]
        out_f = self.wavlm(x_f, output_hidden_states=True).hidden_states
        loss = y_hat_48k.new_tensor(0.0)
        for rf, idx in zip(ref_feats, self.layers):
            ff = out_f[idx]
            loss = loss + F.l1_loss(ff, rf)
        return loss / len(self.layers)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/voxvoc02_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/voxvoc02_p3_wavlm"))
    ap.add_argument("--init-pt", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--disc-frames", type=int, default=64)
    ap.add_argument("--n-harmonics", type=int, default=256)
    ap.add_argument("--lr-g", type=float, default=6e-5)
    ap.add_argument("--lr-d", type=float, default=6e-5)
    ap.add_argument("--wavlm-weight", type=float, default=8.0)
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--mel-blur-prob", type=float, default=0.35)
    ap.add_argument("--max-per-source", type=int, default=1600)
    ap.add_argument("--val-per-source", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    pools, val_items = [], []
    for spec in args.source:
        name, root, weight, allow_up = p2.parse_source(spec)
        tr, va = p2.load_source_items(name, root, args.cache_dir, allow_up, args.max_per_source, args.val_per_source, args.seed)
        if tr:
            pools.append((name, tr, weight))
            val_items.extend(va)

    mel_fn = base.MelSpectrogram48k().to(device)
    spec_loss = base.PhaseAwareMRSTFTLoss().to(device)
    wavlm_loss_fn = FrozenWavLMPerceptualLoss().to(device)
    print("[TrainP3] Loaded frozen microsoft/wavlm-base perceptual teacher (0 bytes at export!)", flush=True)

    flags = base.FLAG_CARRIER_COVERAGE_MASK | base.FLAG_NOISE_RESIDUAL_WEIGHT
    gen = base.VocosHNMV2(num_harmonics=args.n_harmonics, flags=flags).to(device)
    ckpt = torch.load(args.init_pt, map_location="cpu", weights_only=False)
    gen.load_state_dict(ckpt["gen"], strict=True)
    print(f"[TrainP3] Warm-started from {args.init_pt} (prev step={ckpt.get('step')})", flush=True)

    ema_gen = copy.deepcopy(gen).eval()
    for p in ema_gen.parameters():
        p.requires_grad_(False)
    disc = base.CombinedDiscriminatorV2().to(device)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, args.steps), eta_min=5e-6)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, args.steps), eta_min=5e-6)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    m0 = p2.evaluate_stratified(ema_gen, val_items, mel_fn, spec_loss, device, args.out_dir / "ab_step_00000")
    m0["step"] = 0
    history = [m0]
    best_score = m0["composite_score"]
    print(f"[Eval step 0] {json.dumps(m0)}", flush=True)
    (args.out_dir / "metrics_history.json").write_text(json.dumps(history, indent=2) + "\n")
    t0 = time.time()

    for step in range(1, args.steps + 1):
        gen.train()
        wav_cpu, f0_cpu = p2.sample_weighted_batch(pools, args.batch_size, 0.5, 3)
        wav = wav_cpu.to(device, non_blocking=True)
        f0 = f0_cpu.to(device, non_blocking=True)
        with torch.no_grad():
            mel = mel_fn(wav, safe_grad=False)
            mel_in = base.apply_mel_blur_aug(mel, prob=args.mel_blur_prob)
            alpha_ref = base.estimate_harmonicity_target(wav, f0, mel_fn.hann_window)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred, aux = gen(mel_in, f0, return_aux=True)
            mel_pred = mel_fn(pred, safe_grad=True)
            l_mel = F.l1_loss(mel_pred, mel)
            l_mag, l_cplx, l_phase = spec_loss(pred, wav)
            l_wavlm = wavlm_loss_fn(pred, wav)
            vm = aux["uv"].expand_as(aux["mix_logit"])
            l_alpha = (
                (F.binary_cross_entropy_with_logits(aux["mix_logit"], alpha_ref, reduction="none") * vm).sum()
                / vm.sum().clamp(min=1.0)
            )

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

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            r_outs, r_fmaps = disc(y_r)
            f_outs, f_fmaps = disc(y_f)
            l_adv = base.hinge_g_loss(f_outs)
            l_fm = base.fm_loss(r_fmaps, f_fmaps)

        l_g = (
            45.0 * l_mel + 15.0 * l_mag + 10.0 * l_cplx + 12.0 * l_phase
            + 2.0 * l_alpha + args.wavlm_weight * l_wavlm + 1.5 * l_adv + 3.0 * l_fm
        )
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
                f"ph={l_phase.item():.3f} wavlm={l_wavlm.item():.3f} adv={l_adv.item():.3f} d={l_d.item():.3f} | {time.time()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ab_dir = args.out_dir / f"ab_step_{step:05d}"
            m = p2.evaluate_stratified(ema_gen, val_items, mel_fn, spec_loss, device, ab_dir)
            m["step"] = step
            history.append(m)
            (args.out_dir / "metrics_history.json").write_text(json.dumps(history, indent=2) + "\n")
            print(f"[Eval step {step}] {json.dumps(m)}", flush=True)
            if m["composite_score"] < best_score - 0.002:
                best_score = m["composite_score"]
                base.export_voxvoc_bin(ema_gen, args.out_dir / "ursula_vocos_v2_48k.bin", magic=base.VOXVOC02_MAGIC)
                torch.save({"step": step, "gen": ema_gen.state_dict(), "metrics": m}, args.out_dir / "best_ema.pt")
                p2.write_bundle(args.out_dir, ab_dir, args.out_dir / "voxvoc02_p3_best_bundle.zip")
                print(f"[BEST] Saved P3 bundle @ step {step} score={best_score:.4f}", flush=True)

    print(f"[Done] P3 Best composite_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
