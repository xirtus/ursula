#!/usr/bin/env python3
"""Verification suite for Ursula Unified Speech + Speaker Cloning PyTorch (CUDA/MPS/CPU) Trainer.

Run with:
  uv run --with numpy --with torch python3 python/test_ursula_uni_speech_cuda.py
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_ursula_uni_speech_cuda import (  # noqa: E402
    DEFAULT_EMOTION_DIM,
    DEFAULT_N_SENTENCE_KINDS,
    DEFAULT_N_STRESS,
    DEFAULT_SPEAKER_DIM,
    DEFAULT_SPEECH_MELS,
    DEFAULT_VOCAB_SIZE,
    ECAPA_ASP_HIDDEN,
    ECAPA_DILATIONS,
    ECAPA_SCALE,
    SHA256_FOOTER_BYTES,
    URSSPK01_HEADER_BYTES,
    URSSPK01_HEADER_FMT,
    URSSPK01_MAGIC,
    VOXSPK01_HEADER_BYTES,
    VOXSPK01_HEADER_FMT,
    VOXSPK01_MAGIC,
    VOXSPK_DILATIONS,
    AAMSoftmaxLossTorch,
    EcapaTinyTorch,
    VoxSpeechProsodyTorch,
    build_arg_parser,
    _build_speaker_dataset_from_dirs,
    _encode_phonemes,
    _encode_phonemes_and_stress,
    _extract_speech_entries_from_tar_shards,
    _load_records_from_tar_shards,
    _make_speech_manifest_batch_fn,
    _resolve_shard_tar_paths,
    compute_expected_ursspk01_bytes,
    compute_expected_voxspk01_bytes,
    count_trainable_parameters,
    export_parity_fixtures,
    export_ursspk01_bin,
    export_voxspk01_bin,
    is_excluded_path,
    load_ursspk01_bin,
    load_voxspk01_bin,
    resample_to_48k_np,
    resolve_device,
    text_to_phoneme_ids,
    text_to_phonemes_and_stress,
    train_speaker_encoder,
    train_speech_prosody,
    validate_speech_entries,
    verify_sha256_sidecar,
    voxspeech_loss_fn,
    write_wav_pcm16,
)

EXACT_URSSPK01_DEFAULT_BYTES = 3_269_176
EXACT_VOXSPK01_DEFAULT_BYTES = 5_000_608


class TestUrsulaUniSpeechCUDA(unittest.TestCase):
    def test_01_ursspk01_byte_exact_size_unit_norm_and_roundtrip(self) -> None:
        torch.manual_seed(7)
        model = EcapaTinyTorch()
        model.eval()
        n_params = count_trainable_parameters(model)
        mel = torch.randn(3, DEFAULT_SPEECH_MELS, 96)
        with torch.no_grad():
            emb = model(mel)

        self.assertEqual(tuple(emb.shape), (3, DEFAULT_SPEAKER_DIM))
        norms = emb.norm(dim=-1).numpy()
        max_norm_err = float(np.max(np.abs(norms - 1.0)))
        self.assertLess(max_norm_err, 1e-5, f"Expected unit-norm embeddings, max err={max_norm_err}")

        with tempfile.TemporaryDirectory() as td:
            bin1 = Path(td) / "ursula_ecapa_tiny.bin"
            bin2 = Path(td) / "ursula_ecapa_tiny_rt.bin"
            meta1 = export_ursspk01_bin(model, bin1, write_sha256=True)

            self.assertEqual(meta1["magic"], "URSSPK01")
            self.assertEqual(meta1["file_size_bytes"], EXACT_URSSPK01_DEFAULT_BYTES)
            self.assertEqual(bin1.stat().st_size, EXACT_URSSPK01_DEFAULT_BYTES)
            self.assertEqual(meta1["tensor_count"], 88)
            self.assertTrue(verify_sha256_sidecar(bin1))

            # Bit-exact reload round-trip (FP16 -> load -> re-export -> load == 0.00e+00)
            m_load1 = load_ursspk01_bin(bin1, verify_sidecar=True)
            m_load1.eval()
            export_ursspk01_bin(m_load1, bin2, write_sha256=True)
            self.assertEqual(bin1.read_bytes(), bin2.read_bytes())
            m_load2 = load_ursspk01_bin(bin2, verify_sidecar=True)
            m_load2.eval()

            with torch.no_grad():
                out1 = m_load1(mel)
                out2 = m_load2(mel)
            diff_rt = float(torch.max(torch.abs(out1 - out2)).item())
            self.assertEqual(diff_rt, 0.0, f"URSSPK01 reload round-trip diff={diff_rt}")

            diff_q = float(torch.max(torch.abs(emb - out1)).item())
            self.assertLess(diff_q, 5e-3, f"FP16 quantization output diff too large: {diff_q}")

            # Tamper payload byte -> rejected
            tampered_payload = Path(td) / "tampered_payload.bin"
            raw = bytearray(bin1.read_bytes())
            raw[URSSPK01_HEADER_BYTES + 10] ^= 0xFF
            tampered_payload.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                load_ursspk01_bin(tampered_payload)

            # Tamper SHA-256 footer byte -> rejected
            tampered_footer = Path(td) / "tampered_footer.bin"
            raw2 = bytearray(bin1.read_bytes())
            raw2[-SHA256_FOOTER_BYTES + 3] ^= 0x01
            tampered_footer.write_bytes(bytes(raw2))
            with self.assertRaises(ValueError):
                load_ursspk01_bin(tampered_footer)

            print(
                f"[PASS test_01] EcapaTinyTorch params={n_params:,} bytes={bin1.stat().st_size:,} "
                f"unit_norm_err={max_norm_err:.2e} reload_diff={diff_rt:.2e} fp16_qdiff={diff_q:.2e}"
            )

    def test_02_voxspk01_byte_exact_size_causality_and_roundtrip(self) -> None:
        torch.manual_seed(11)
        model = VoxSpeechProsodyTorch()
        model.eval()
        n_params = count_trainable_parameters(model)
        B, T = 2, 64
        t0 = 31

        ph_a = torch.randint(0, DEFAULT_VOCAB_SIZE, (B, T))
        st_a = torch.randint(0, DEFAULT_N_STRESS, (B, T))
        sk = torch.tensor([0, 2], dtype=torch.int64)
        em = torch.randn(B, DEFAULT_EMOTION_DIM)
        sp = torch.randn(B, DEFAULT_SPEAKER_DIM)

        # Perturb ALL positions strictly after t0 (t > t0)
        ph_b = ph_a.clone()
        st_b = st_a.clone()
        ph_b[:, t0 + 1 :] = (ph_b[:, t0 + 1 :] + 17) % DEFAULT_VOCAB_SIZE
        st_b[:, t0 + 1 :] = (st_b[:, t0 + 1 :] + 2) % DEFAULT_N_STRESS

        with torch.no_grad():
            out_a = model(ph_a, st_a, sk, em, sp)
            out_b = model(ph_b, st_b, sk, em, sp)

        max_leak = 0.0
        for key in ("duration_s", "log_f0", "vuv", "energy", "mel_80"):
            a_t = out_a[key]
            b_t = out_b[key]
            if key == "mel_80":
                prefix_diff = float(torch.max(torch.abs(a_t[:, :, : t0 + 1] - b_t[:, :, : t0 + 1])).item())
                suffix_diff = float(torch.max(torch.abs(a_t[:, :, t0 + 1 :] - b_t[:, :, t0 + 1 :])).item())
            else:
                prefix_diff = float(torch.max(torch.abs(a_t[:, : t0 + 1] - b_t[:, : t0 + 1])).item())
                suffix_diff = float(torch.max(torch.abs(a_t[:, t0 + 1 :] - b_t[:, t0 + 1 :])).item())
            self.assertEqual(prefix_diff, 0.0, f"Future leakage detected in {key}: {prefix_diff}")
            self.assertGreater(suffix_diff, 0.0, f"Expected perturbation response after t0 in {key}")
            max_leak = max(max_leak, prefix_diff)

        self.assertTrue(bool(torch.all(out_a["duration_s"] > 0.0).item()))
        self.assertTrue(bool(torch.all((out_a["vuv"] >= 0.0) & (out_a["vuv"] <= 1.0)).item()))

        with tempfile.TemporaryDirectory() as td:
            bin1 = Path(td) / "ursula_voxspeech_prosody.bin"
            bin2 = Path(td) / "ursula_voxspeech_prosody_rt.bin"
            meta = export_voxspk01_bin(model, bin1, write_sha256=True)

            self.assertEqual(meta["magic"], "VOXSPK01")
            self.assertEqual(meta["file_size_bytes"], EXACT_VOXSPK01_DEFAULT_BYTES)
            self.assertEqual(bin1.stat().st_size, EXACT_VOXSPK01_DEFAULT_BYTES)
            self.assertEqual(meta["tensor_count"], 15 + 9 * 6)
            self.assertTrue(verify_sha256_sidecar(bin1))

            m_load1 = load_voxspk01_bin(bin1, verify_sidecar=True)
            m_load1.eval()
            export_voxspk01_bin(m_load1, bin2, write_sha256=True)
            self.assertEqual(bin1.read_bytes(), bin2.read_bytes())
            m_load2 = load_voxspk01_bin(bin2, verify_sidecar=True)
            m_load2.eval()

            with torch.no_grad():
                r1 = m_load1(ph_a, st_a, sk, em, sp)
                r2 = m_load2(ph_a, st_a, sk, em, sp)
            for key in ("duration_s", "log_f0", "vuv", "energy", "mel_80"):
                rt_diff = float(torch.max(torch.abs(r1[key] - r2[key])).item())
                self.assertEqual(rt_diff, 0.0, f"VOXSPK01 reload diff in {key}: {rt_diff}")

            # Tamper rejection
            bad = Path(td) / "bad.bin"
            raw = bytearray(bin1.read_bytes())
            raw[VOXSPK01_HEADER_BYTES + 4] ^= 0x55
            bad.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                load_voxspk01_bin(bad)

            print(
                f"[PASS test_02] VoxSpeechProsodyTorch params={n_params:,} bytes={bin1.stat().st_size:,} "
                f"rf={model.receptive_field_frames}f causal_leak={max_leak:.1f}"
            )

    def test_03_2step_smoke_train_speaker_and_speech(self) -> None:
        torch.manual_seed(19)
        rng = np.random.default_rng(19)
        dev = resolve_device("auto")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. 2-step smoke train for EcapaTinyTorch (exports .bin + .sha256 + .pt)
            enc = EcapaTinyTorch().to(dev)
            aam = AAMSoftmaxLossTorch(enc.emb_dim, num_speakers=6).to(dev)
            spk_proto = rng.standard_normal((6, DEFAULT_SPEECH_MELS, 1)).astype(np.float32)

            def spk_batch(_step: int):
                labels = rng.integers(0, 6, size=4).astype(np.int64)
                mels = spk_proto[labels] + 0.1 * rng.standard_normal((4, DEFAULT_SPEECH_MELS, 64)).astype(np.float32)
                return torch.from_numpy(mels), torch.from_numpy(labels)

            spk_bin = td_p / "ursula_ecapa_tiny.bin"
            spk_ckpt = td_p / "ursula_ecapa_tiny.pt"
            spk_rep = train_speaker_encoder(
                enc, aam, spk_batch, steps=2, log_every=1, out_bin=spk_bin, device=dev, save_ckpt_path=spk_ckpt
            )
            self.assertTrue(spk_bin.is_file())
            self.assertTrue(spk_ckpt.is_file())
            self.assertTrue(verify_sha256_sidecar(spk_bin))
            self.assertEqual(spk_bin.stat().st_size, EXACT_URSSPK01_DEFAULT_BYTES)
            self.assertEqual(len(spk_rep["losses"]), 2)
            for lv, gn in zip(spk_rep["losses"], spk_rep["grad_norms"]):
                self.assertTrue(math.isfinite(lv))
                self.assertGreater(gn, 0.0)

            # 2. 2-step smoke train for VoxSpeechProsodyTorch
            sp_model = VoxSpeechProsodyTorch().to(dev)

            def speech_batch(_step: int):
                B, T = 4, 48
                ph = torch.from_numpy(rng.integers(0, DEFAULT_VOCAB_SIZE, (B, T), dtype=np.int64))
                st = torch.from_numpy(rng.integers(0, DEFAULT_N_STRESS, (B, T), dtype=np.int64))
                sk = torch.from_numpy(rng.integers(0, DEFAULT_N_SENTENCE_KINDS, (B,), dtype=np.int64))
                em = torch.from_numpy(rng.standard_normal((B, DEFAULT_EMOTION_DIM)).astype(np.float32))
                sp = rng.standard_normal((B, DEFAULT_SPEAKER_DIM)).astype(np.float32)
                sp /= np.maximum(np.linalg.norm(sp, axis=-1, keepdims=True), 1e-8)
                dur = torch.from_numpy(rng.uniform(0.03, 0.12, (B, T)).astype(np.float32))
                vuv = torch.from_numpy((rng.random((B, T)) > 0.3).astype(np.float32))
                lf0 = torch.from_numpy(rng.uniform(4.6, 5.8, (B, T)).astype(np.float32)) * vuv
                eng = torch.from_numpy(rng.standard_normal((B, T)).astype(np.float32))
                mel = torch.from_numpy(rng.standard_normal((B, DEFAULT_SPEECH_MELS, T)).astype(np.float32))
                return (ph, st, sk, em, torch.from_numpy(sp), dur, lf0, vuv, eng, mel)

            sp_bin = td_p / "ursula_voxspeech_prosody.bin"
            sp_rep = train_speech_prosody(
                sp_model, speech_batch, steps=2, log_every=1, out_bin=sp_bin, device=dev
            )
            self.assertTrue(sp_bin.is_file())
            self.assertTrue(verify_sha256_sidecar(sp_bin))
            self.assertEqual(sp_bin.stat().st_size, EXACT_VOXSPK01_DEFAULT_BYTES)
            self.assertEqual(len(sp_rep["losses"]), 2)
            for lv, gn in zip(sp_rep["losses"], sp_rep["grad_norms"]):
                self.assertTrue(math.isfinite(lv))
                self.assertGreater(gn, 0.0)

            # 3. Verify report JSON writes cleanly via fixture CLI + shard loader exclusions
            fix_res = export_parity_fixtures(td_p / "fixtures")
            self.assertTrue(Path(fix_res["ursspk01"]["bin"]).is_file())
            self.assertTrue(Path(fix_res["voxspk01"]["bin"]).is_file())

            # Test SHARD_SCHEMA.json WebDataset tar loader + exclusion guard
            tar_p = td_p / "shard_000.tar"
            tmp_wav = td_p / "utt.wav"
            write_wav_pcm16(tmp_wav, (0.2 * np.sin(np.linspace(0, 400, 48000 // 2))).astype(np.float32))
            wav_bytes = tmp_wav.read_bytes()
            with tarfile.open(tar_p, "w") as tf:
                for uid, split, spk in [("ok_1", "train", "spkA"), ("bad-fresh-1", "train", "spkB"), ("hold_1", "test_heldout", "spkC")]:
                    info_w = tarfile.TarInfo(name=f"{uid}.wav")
                    info_w.size = len(wav_bytes)
                    tf.addfile(info_w, io.BytesIO(wav_bytes))
                    meta_b = json.dumps({"uid": uid, "speaker_id": spk, "wav_relpath": f"{uid}.wav", "split": split}).encode("utf-8")
                    info_j = tarfile.TarInfo(name=f"{uid}.json")
                    info_j.size = len(meta_b)
                    tf.addfile(info_j, io.BytesIO(meta_b))
            sm = td_p / "shard_manifest.json"
            sm.write_text(json.dumps({"shards": [{"path": tar_p.name}]}), encoding="utf-8")
            tars = _resolve_shard_tar_paths(sm)
            self.assertEqual(len(tars), 1)
            sdata = _load_records_from_tar_shards(tars, n_mels=80, verbose=False)
            self.assertEqual(len(sdata["spk_ids"]), 1)
            # bad-fresh-1.wav + bad-fresh-1.json (excluded path) + hold_1.json (test_heldout) = 3
            self.assertEqual(sdata["rejected_count"], 3)

            print(
                f"[PASS test_03] device={dev} "
                f"speaker={spk_rep['mean_ms_per_step']:.1f} ms/step (grad0={spk_rep['grad_norms'][0]:.3f}) | "
                f"speech={sp_rep['mean_ms_per_step']:.1f} ms/step (grad0={sp_rep['grad_norms'][0]:.3f})"
            )

    def test_04_cross_parity_vs_mlx_export_format(self) -> None:
        # 1. Exact header formats, magic tags, dilations & sizes match train_ursula_uni_speech.py
        self.assertEqual(URSSPK01_MAGIC, b"URSSPK01")
        self.assertEqual(URSSPK01_HEADER_FMT, "<8s4I")
        self.assertEqual(URSSPK01_HEADER_BYTES, 24)
        self.assertEqual(ECAPA_SCALE, 4)
        self.assertEqual(ECAPA_DILATIONS, (2, 3, 4))
        self.assertEqual(ECAPA_ASP_HIDDEN, 128)
        self.assertEqual(
            compute_expected_ursspk01_bytes(80, 256, 512, 256),
            EXACT_URSSPK01_DEFAULT_BYTES,
        )

        self.assertEqual(VOXSPK01_MAGIC, b"VOXSPK01")
        self.assertEqual(VOXSPK01_HEADER_FMT, "<8s10I")
        self.assertEqual(VOXSPK01_HEADER_BYTES, 48)
        self.assertEqual(VOXSPK_DILATIONS, (1, 2, 4, 1, 2, 4))
        self.assertEqual(
            compute_expected_voxspk01_bytes(42, 4, 6, 8, 256, 256, 768, 6, 7, 80),
            EXACT_VOXSPK01_DEFAULT_BYTES,
        )

        # 2. Verify exclusion rules match SHARD_SCHEMA.json
        for bad in ("a-fresh-b.wav", "a_fresh_b.wav", "._clip.wav", "studio/renders/out.wav"):
            self.assertTrue(is_excluded_path(bad), f"Expected excluded: {bad}")
        self.assertFalse(is_excluded_path("expresso/read/ex01/default/ex01_0001.wav"))

        # 3. Export fixtures and verify exact binary headers + SHA-256 footer + JSON parity contract
        with tempfile.TemporaryDirectory() as td:
            res = export_parity_fixtures(td)

            eb = Path(res["ursspk01"]["bin"]).read_bytes()
            magic, n_mels, ch, mfa, emb = struct.unpack_from(URSSPK01_HEADER_FMT, eb, 0)
            self.assertEqual((magic, n_mels, ch, mfa, emb), (b"URSSPK01", 80, 32, 64, 32))
            self.assertEqual(hashlib.sha256(eb[:-32]).digest(), eb[-32:])
            self.assertEqual(len(eb), compute_expected_ursspk01_bytes(80, 32, 64, 32))

            vb = Path(res["voxspk01"]["bin"]).read_bytes()
            vhdr = struct.unpack_from(VOXSPK01_HEADER_FMT, vb, 0)
            self.assertEqual(vhdr, (b"VOXSPK01", 42, 4, 6, 8, 32, 32, 64, 6, 7, 80))
            self.assertEqual(hashlib.sha256(vb[:-32]).digest(), vb[-32:])
            self.assertEqual(len(vb), compute_expected_voxspk01_bytes(42, 4, 6, 8, 32, 32, 64, 6, 7, 80))

            # 4. Also verify CLI --export-parity-fixture flag exits 0
            cli_dir = Path(td) / "cli_fix"
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_DIR / "train_ursula_uni_speech_cuda.py"), "--export-parity-fixture", str(cli_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("ursspk01_fixture.bin", proc.stdout)
            self.assertIn("voxspk01_fixture.bin", proc.stdout)

        # 5. Live MLX cross-check if mlx happens to be installed in the current interpreter
        try:
            import mlx.core as mx  # type: ignore
            from train_ursula_uni_speech import (  # type: ignore
                load_ursspk01_bin as mlx_load_ursspk01,
                load_voxspk01_bin as mlx_load_voxspk01,
            )
            with tempfile.TemporaryDirectory() as td:
                res = export_parity_fixtures(td)
                ej = json.loads(Path(res["ursspk01"]["json"]).read_text())
                m_ecapa = mlx_load_ursspk01(res["ursspk01"]["bin"], verify_sidecar=True)
                out_mlx = np.array(m_ecapa(mx.array(np.array(ej["input_mel"], dtype=np.float32))))
                diff_e = float(np.max(np.abs(out_mlx - np.array(ej["expected_emb"], dtype=np.float32))))
                self.assertLess(diff_e, 1e-4, f"Live MLX vs PyTorch URSSPK01 parity diff={diff_e}")

                vj = json.loads(Path(res["voxspk01"]["json"]).read_text())
                m_vox = mlx_load_voxspk01(res["voxspk01"]["bin"], verify_sidecar=True)
                inp = vj["inputs"]
                out_v = m_vox(
                    mx.array(np.array(inp["phoneme_ids"], dtype=np.int32)),
                    mx.array(np.array(inp["word_stress"], dtype=np.int32)),
                    mx.array(np.array(inp["sentence_kind_id"], dtype=np.int32)),
                    mx.array(np.array(inp["emotion_vec"], dtype=np.float32)),
                    mx.array(np.array(inp["speaker_emb"], dtype=np.float32)),
                )
                for k in ("duration_s", "log_f0", "vuv", "energy", "mel_80"):
                    diff_v = float(np.max(np.abs(np.array(out_v[k]) - np.array(vj["expected_outputs"][k], dtype=np.float32))))
                    self.assertLess(diff_v, 1e-4, f"Live MLX vs PyTorch VOXSPK01 {k} parity diff={diff_v}")
            print(f"[PASS test_04] Exact binary contract + LIVE MLX↔PyTorch parity (< 1e-4, ecapa={diff_e:.2e})")
        except ImportError:
            print("[PASS test_04] Exact binary contract, SHA-256 footer & fixture CLI verified (mlx not in env)")

    def test_05_resample_24k_and_16k_speaker_and_speech(self) -> None:
        # 1. Verify resample_to_48k_np preserves duration & fundamental frequency across common SRs
        for orig_sr in (16000, 22050, 24000, 44100):
            dur_s = 0.25
            t = np.arange(int(orig_sr * dur_s), dtype=np.float32) / float(orig_sr)
            sig = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            out = resample_to_48k_np(sig, orig_sr, 48000)
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(out)))
            expected_len = int(round(len(sig) * 48000.0 / orig_sr))
            self.assertLessEqual(abs(len(out) - expected_len), 2)
            # Dominant FFT bin must stay at 440 Hz
            spec = np.abs(np.fft.rfft(out))
            freqs = np.fft.rfftfreq(len(out), 1.0 / 48000.0)
            peak_hz = float(freqs[int(np.argmax(spec))])
            self.assertLess(abs(peak_hz - 440.0), 8.0, f"SR={orig_sr}: peak_hz={peak_hz}")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Build 24 kHz & 16 kHz amplitude-modulated voiced clips
            def _make_wave(sr: int, f0_hz: float, dur_s: float = 0.6) -> np.ndarray:
                t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
                env = 0.2 + 0.8 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 5.0 * t))
                return (0.45 * env * np.sin(2.0 * np.pi * f0_hz * t)).astype(np.float32)

            d_spk = td_p / "wavs"
            w24 = d_spk / "spk_24k" / "utt_24k.wav"
            w16 = d_spk / "spk_16k" / "utt_16k.wav"
            write_wav_pcm16(w24, _make_wave(24000, 220.0), sr=24000)
            write_wav_pcm16(w16, _make_wave(16000, 180.0), sr=16000)

            # Speaker dir loader: default resample=True keeps BOTH clips
            ds = _build_speaker_dataset_from_dirs([d_spk], n_mels=80, resample=True)
            self.assertEqual(len(ds["spk_ids"]), 2)
            self.assertEqual(ds["num_speakers"], 2)
            # With resample=False, non-48 kHz clips are rejected
            with self.assertRaises(RuntimeError):
                _build_speaker_dataset_from_dirs([d_spk], n_mels=80, resample=False)

            # WebDataset tar shard loader (with JSON sidecars)
            tar_p = td_p / "mixed_sr.tar"
            records = [
                ("u24", w24.read_bytes(), {"uid": "u24", "speaker_id": "esd:0011", "text": "Wait... [sigh] who goes there?", "emotion": "fearful", "nonverbal_tags": ["sigh"], "channel_tag": "cinema", "wav_relpath": "u24.wav", "split": "train"}),
                ("u16", w16.read_bytes(), {"uid": "u16", "speaker_id": "libritts:42", "text": "Hello [laugh] friend!", "emotion": "happy", "nonverbal_tags": ["laugh"], "channel_tag": "radio", "wav_relpath": "u16.wav", "split": "train"}),
                ("bad-fresh-9", w24.read_bytes(), {"uid": "bad-fresh-9", "speaker_id": "x", "text": "nope", "wav_relpath": "bad-fresh-9.wav", "split": "train"}),
            ]
            with tarfile.open(tar_p, "w") as tf:
                for uid, wb, meta in records:
                    iw = tarfile.TarInfo(name=f"{uid}.wav")
                    iw.size = len(wb)
                    tf.addfile(iw, io.BytesIO(wb))
                    mb = json.dumps(meta).encode("utf-8")
                    ij = tarfile.TarInfo(name=f"{uid}.json")
                    ij.size = len(mb)
                    tf.addfile(ij, io.BytesIO(mb))

            sdata = _load_records_from_tar_shards([tar_p], n_mels=80, verbose=False, resample=True)
            self.assertEqual(len(sdata["spk_ids"]), 2)
            self.assertEqual(sdata["num_speakers"], 2)

            # Speech tar extraction: seek-indexed (cache_dir=None) & cached (cache_dir=...)
            idx_entries = _extract_speech_entries_from_tar_shards([tar_p], cache_dir=None, verbose=False)
            self.assertEqual(len(idx_entries), 2)
            self.assertTrue(all("tar_offset" in e and "tar_size" in e for e in idx_entries))

            c_dir = td_p / "speech_cache"
            cached_entries = _extract_speech_entries_from_tar_shards([tar_p], cache_dir=c_dir, verbose=False)
            self.assertEqual(len(cached_entries), 2)
            self.assertTrue(all(Path(e["path"]).is_file() for e in cached_entries))

            # Speech batch fn produces valid resampled mels, phoneme IDs (incl. BR=41), stress, non-degenerate durations
            rng = np.random.default_rng(7)
            bfn_idx = _make_speech_manifest_batch_fn(idx_entries, batch_size=2, crop_frames=64, rng=rng, n_mels=80, resample=True)
            ph, st, sk, em, sp, dur, lf0, vuv, eng, mel = bfn_idx(1)
            self.assertEqual(tuple(mel.shape), (2, 80, 64))
            self.assertTrue(bool(torch.all((ph >= 0) & (ph < DEFAULT_VOCAB_SIZE)).item()))
            self.assertTrue(bool(torch.any(ph == 41).item()), "Expected BR=41 control token in batch")
            self.assertTrue(bool(torch.any(st == 1).item()), "Expected primary stress=1 on vowels")
            self.assertTrue(bool(torch.all(dur > 0.0).item()))
            self.assertGreater(float(dur.std().item()), 1e-4, "Expected non-degenerate varying frame durations")
            self.assertGreater(float(em.abs().sum().item()), 0.0, "Expected non-zero emotion_vec from emotion string")
            self.assertGreater(float(mel.abs().sum().item()), 0.0, "Expected loaded resampled mel frames")
            print(
                f"[PASS test_05] Resample 16k/22.05k/24k/44.1k -> 48k verified; "
                f"speaker+speech tar shards loaded (dur_std={float(dur.std()):.4f})"
            )

    def test_06_text_to_phoneme_ids_and_encode_fallback(self) -> None:
        ids = text_to_phoneme_ids("Wait... [sigh] who goes there?")
        self.assertIsInstance(ids, np.ndarray)
        self.assertGreater(len(ids), 5)
        self.assertTrue(bool(np.all((ids >= 0) & (ids < DEFAULT_VOCAB_SIZE))))
        self.assertIn(41, ids.tolist(), "Expected BR (41) for [sigh]")
        self.assertIn(40, ids.tolist(), "Expected SP (40) for ellipsis")
        self.assertIn(39, ids.tolist(), "Expected SIL (39) for '?'")

        ids_tags, st_tags = text_to_phonemes_and_stress("[laugh] Hello [breath] ♪ world!")
        self.assertEqual(len(ids_tags), len(st_tags))
        self.assertTrue(bool(np.all((ids_tags >= 0) & (ids_tags < DEFAULT_VOCAB_SIZE))))
        self.assertTrue(bool(np.all((st_tags >= 0) & (st_tags < DEFAULT_N_STRESS))))
        self.assertIn(41, ids_tags.tolist())
        self.assertIn(40, ids_tags.tolist())
        self.assertIn(1, st_tags.tolist())

        # _encode_phonemes preserves explicit fields and falls back to text + nonverbal_tags
        self.assertEqual(_encode_phonemes({"phoneme_ids": [1, 2, 41], "text": "ignored"}).tolist(), [1, 2, 41])
        self.assertEqual(_encode_phonemes({"phonemes": ["HH", "IY1", "BR"], "text": "ignored"}).tolist(), [15, 17, 41])
        ph_fb, st_fb = _encode_phonemes_and_stress({"text": "Wait... [sigh] who goes there?", "nonverbal_tags": ["gasp"]})
        self.assertGreater(len(ph_fb), 5)
        self.assertIn(41, ph_fb.tolist())
        self.assertIn(1, st_fb.tolist())
        print(f"[PASS test_06] text_to_phoneme_ids len={len(ids)} (BR=41, SP=40, SIL=39 verified)")

    def test_07_cli_2step_smoke_train_24khz_speaker_and_speech(self) -> None:
        script = str(SCRIPT_DIR / "train_ursula_uni_speech_cuda.py")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            t = np.arange(int(24000 * 0.6), dtype=np.float32) / 24000.0
            env = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 4.5 * t))
            w_a = td_p / "a_24k.wav"
            w_b = td_p / "b_24k.wav"
            write_wav_pcm16(w_a, (0.4 * env * np.sin(2.0 * np.pi * 210.0 * t)).astype(np.float32), sr=24000)
            write_wav_pcm16(w_b, (0.4 * env * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.float32), sr=24000)

            tar_p = td_p / "shard_24k.tar"
            with tarfile.open(tar_p, "w") as tf:
                for uid, wp, spk, txt, emo, tags in [
                    ("s1", w_a, "spkA", "Wait... [sigh] who goes there?", "fearful", ["sigh"]),
                    ("s2", w_b, "spkB", "Speak [breath] now!", "angry", ["breath"]),
                ]:
                    wb = wp.read_bytes()
                    iw = tarfile.TarInfo(name=f"{uid}.wav")
                    iw.size = len(wb)
                    tf.addfile(iw, io.BytesIO(wb))
                    meta = {
                        "uid": uid,
                        "speaker_id": spk,
                        "wav_relpath": f"{uid}.wav",
                        "split": "train",
                        "text": txt,
                        "emotion": emo,
                        "nonverbal_tags": tags,
                        "channel_tag": "cinema",
                    }
                    mb = json.dumps(meta).encode("utf-8")
                    ij = tarfile.TarInfo(name=f"{uid}.json")
                    ij.size = len(mb)
                    tf.addfile(ij, io.BytesIO(mb))

            sm = td_p / "manifest.json"
            sm.write_text(json.dumps({"shards": [{"path": tar_p.name}]}), encoding="utf-8")

            # 1. --mode speaker with 24 kHz shard manifest
            out_spk = td_p / "out_spk"
            subprocess.run(
                [
                    sys.executable, script,
                    "--mode", "speaker",
                    "--shard-manifest", str(sm),
                    "--device", "cpu",
                    "--n-mels", "80",
                    "--steps", "2",
                    "--batch-size", "2",
                    "--crop-frames", "48",
                    "--log-every", "1",
                    "--out-dir", str(out_spk),
                ],
                capture_output=True, text=True, check=True,
            )
            spk_bin = out_spk / "ursula_ecapa_tiny.bin"
            self.assertEqual(spk_bin.stat().st_size, EXACT_URSSPK01_DEFAULT_BYTES)
            self.assertTrue(verify_sha256_sidecar(spk_bin))
            spk_rep = json.loads((out_spk / "ursula_uni_speech_cuda_speaker_report.json").read_text())["reports"][0]
            self.assertTrue(all(math.isfinite(x) for x in spk_rep["losses"]))

            # 2. --mode speech with 24 kHz --shard-manifest + --cache-dir
            out_sp_shard = td_p / "out_sp_shard"
            subprocess.run(
                [
                    sys.executable, script,
                    "--mode", "speech",
                    "--shard-manifest", str(sm),
                    "--cache-dir", str(td_p / "cache_sp"),
                    "--device", "cpu",
                    "--n-mels", "80",
                    "--no-require-aligned",
                    "--no-require-speaker-emb",
                    "--no-prosody-only",
                    "--mel-loss-weight", "10.0",
                    "--steps", "2",
                    "--batch-size", "2",
                    "--crop-frames", "48",
                    "--log-every", "1",
                    "--out-dir", str(out_sp_shard),
                ],
                capture_output=True, text=True, check=True,
            )
            sp_bin = out_sp_shard / "ursula_voxspeech_prosody.bin"
            self.assertEqual(sp_bin.stat().st_size, EXACT_VOXSPK01_DEFAULT_BYTES)
            self.assertTrue(verify_sha256_sidecar(sp_bin))
            sp_rep = json.loads((out_sp_shard / "ursula_uni_speech_cuda_speech_report.json").read_text())["reports"][0]
            self.assertTrue(all(math.isfinite(x) for x in sp_rep["losses"]))

            # 3. --mode speech with 24 kHz JSONL manifest
            jsonl_p = td_p / "speech.jsonl"
            jsonl_lines = [
                json.dumps({"path": str(w_a), "text": "Wait... [sigh] who goes there?", "emotion": "fearful", "nonverbal_tags": ["sigh"], "speaker_id": "spkA", "channel_tag": "cinema"}),
                json.dumps({"wav_path": str(w_b), "text": "[laugh] Come closer!", "emotion": "amused", "nonverbal_tags": ["laugh"], "speaker_id": "spkB", "channel_tag": "radio"}),
            ]
            jsonl_p.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
            out_sp_jsonl = td_p / "out_sp_jsonl"
            subprocess.run(
                [
                    sys.executable, script,
                    "--mode", "speech",
                    "--speech-manifest", str(jsonl_p),
                    "--device", "cpu",
                    "--n-mels", "80",
                    "--no-require-aligned",
                    "--no-require-speaker-emb",
                    "--no-prosody-only",
                    "--mel-loss-weight", "10.0",
                    "--steps", "2",
                    "--batch-size", "2",
                    "--crop-frames", "48",
                    "--log-every", "1",
                    "--out-dir", str(out_sp_jsonl),
                ],
                capture_output=True, text=True, check=True,
            )
            sp_jsonl_bin = out_sp_jsonl / "ursula_voxspeech_prosody.bin"
            self.assertEqual(sp_jsonl_bin.stat().st_size, EXACT_VOXSPK01_DEFAULT_BYTES)
            self.assertTrue(verify_sha256_sidecar(sp_jsonl_bin))

            # 4. --mode speech with --speech-manifest pointing to SHARD_SCHEMA manifest.json (Colab C3 pattern)
            out_sp_c3 = td_p / "out_sp_c3"
            subprocess.run(
                [
                    sys.executable, script,
                    "--mode", "speech",
                    "--speech-manifest", str(sm),
                    "--device", "cpu",
                    "--n-mels", "80",
                    "--no-require-aligned",
                    "--no-require-speaker-emb",
                    "--no-prosody-only",
                    "--mel-loss-weight", "10.0",
                    "--steps", "2",
                    "--batch-size", "2",
                    "--crop-frames", "48",
                    "--log-every", "1",
                    "--out-dir", str(out_sp_c3),
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual((out_sp_c3 / "ursula_voxspeech_prosody.bin").stat().st_size, EXACT_VOXSPK01_DEFAULT_BYTES)
            print(
                f"[PASS test_07] CLI 2-step 24kHz smoke trains passed: "
                f"URSSPK01={spk_bin.stat().st_size:,}B VOXSPK01={sp_bin.stat().st_size:,}B"
            )

    def test_08_c3_arch_fixes_aligned_crop_flags_prosody_only_and_128mel(self) -> None:
        script = str(SCRIPT_DIR / "train_ursula_uni_speech_cuda.py")
        sr = 48000
        hop = 240
        n_frames = 160
        half = 80
        rng = np.random.default_rng(123)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Build 160-frame WAV: frames [0:80] = 200 Hz, frames [80:160] = 500 Hz
            t0 = np.arange(half * hop, dtype=np.float32) / float(sr)
            t1 = np.arange(half * hop, dtype=np.float32) / float(sr)
            wav = np.concatenate([
                0.4 * np.sin(2.0 * np.pi * 200.0 * t0),
                0.4 * np.sin(2.0 * np.pi * 500.0 * t1),
            ]).astype(np.float32)
            wav_p = td_p / "two_seg.wav"
            write_wav_pcm16(wav_p, wav, sr=sr)

            # Real aligned .npz with distinct phoneme IDs, stress, and exact aligner durations
            fph = np.concatenate([np.full(half, 10, dtype=np.int64), np.full(half, 25, dtype=np.int64)])
            fst = np.concatenate([np.full(half, 1, dtype=np.int64), np.full(half, 2, dtype=np.int64)])
            fdur = np.concatenate([
                np.full(half, 0.042, dtype=np.float32),
                np.full(half, 0.097, dtype=np.float32),
            ])
            npz_p = td_p / "two_seg_align.npz"
            np.savez(npz_p, frame_phoneme_ids=fph, frame_stress=fst, frame_durations_s=fdur)

            # Real 256-d speaker embedding
            spk_vec = rng.standard_normal(DEFAULT_SPEAKER_DIM).astype(np.float32)
            spk_vec /= float(np.linalg.norm(spk_vec))

            # 1. Matched random-window cropping (NPZ path) + exact aligner durations
            ent_npz = {
                "uid": "seg_npz",
                "path": str(wav_p),
                "frame_phoneme_ids_path": str(npz_p),
                "speaker_emb": spk_vec.tolist(),
                "emotion": "neutral",
                "text": "test",
            }
            bfn = _make_speech_manifest_batch_fn(
                [ent_npz],
                batch_size=8,
                crop_frames=48,
                rng=rng,
                n_mels=128,
                require_aligned=True,
                require_speaker_emb=True,
            )
            ph, st, _sk, _em, sp, dur, lf0, vuv, _eng, mel = bfn(1)
            self.assertEqual(tuple(mel.shape), (8, 128, 48))
            saw_seg0 = False
            saw_seg1 = False
            saw_boundary = False
            for b in range(8):
                ph_b = ph[b].numpy()
                st_b = st[b].numpy()
                du_b = dur[b].numpy()
                f0_b = np.exp(lf0[b].numpy()) * vuv[b].numpy()
                mask0 = ph_b == 10
                mask1 = ph_b == 25
                self.assertTrue(np.all(mask0 | mask1), f"Unexpected phoneme IDs: {np.unique(ph_b)}")
                if np.any(mask0):
                    saw_seg0 = True
                    self.assertTrue(np.all(st_b[mask0] == 1))
                    self.assertTrue(np.allclose(du_b[mask0], 0.042, atol=1e-5))
                    # Ignore transition frame right at boundary where STFT/YIN window spans 200->500 Hz
                    m0_core = mask0.copy()
                    if np.any(mask1):
                        m0_core[max(0, int(np.argmax(mask1)) - 4) :] = False
                    if np.any(m0_core):
                        f0_0 = f0_b[m0_core & (vuv[b].numpy() > 0.5)]
                        if len(f0_0) > 0:
                            self.assertLess(abs(float(np.median(f0_0)) - 200.0), 15.0)
                if np.any(mask1):
                    saw_seg1 = True
                    self.assertTrue(np.all(st_b[mask1] == 2))
                    self.assertTrue(np.allclose(du_b[mask1], 0.097, atol=1e-5))
                    m1_core = mask1.copy()
                    if np.any(mask0):
                        b_idx = int(np.argmax(mask1))
                        m1_core[: min(len(m1_core), b_idx + 4)] = False
                    if np.any(m1_core):
                        f0_1 = f0_b[m1_core & (vuv[b].numpy() > 0.5)]
                        if len(f0_1) > 0:
                            self.assertLess(abs(float(np.median(f0_1)) - 500.0), 25.0)
                if np.any(mask0) and np.any(mask1):
                    saw_boundary = True
                self.assertLess(float(np.max(np.abs(sp[b].numpy() - spk_vec))), 1e-5)
            self.assertTrue(saw_seg0 and saw_seg1, "Expected random crop windows to sample both segments")
            self.assertTrue(saw_boundary or (saw_seg0 and saw_seg1))

            # 2. Inline frame_phoneme_ids + phone_durations_frames (exact aligner durations)
            ent_inline = {
                "uid": "seg_inline",
                "path": str(wav_p),
                "phoneme_ids": [10, 25],
                "word_stress": [1, 2],
                "phone_durations_frames": [half, half],
                "phone_durations_s": [0.055, 0.111],
                "speaker_emb": spk_vec.tolist(),
            }
            bfn_in = _make_speech_manifest_batch_fn(
                [ent_inline],
                batch_size=4,
                crop_frames=48,
                rng=np.random.default_rng(7),
                n_mels=128,
                require_aligned=True,
                require_speaker_emb=True,
            )
            ph_i, st_i, *_rest_i = bfn_in(1)
            du_i = _rest_i[3]
            self.assertTrue(torch.allclose(du_i[ph_i == 10], torch.tensor(0.055), atol=1e-5))
            self.assertTrue(torch.allclose(du_i[ph_i == 25], torch.tensor(0.111), atol=1e-5))

            # 3. --require-aligned rejects unaligned entries
            ent_unaligned = {
                "uid": "no_align",
                "path": str(wav_p),
                "text": "hello world",
                "speaker_emb": spk_vec.tolist(),
            }
            with self.assertRaises(ValueError):
                validate_speech_entries([ent_unaligned], require_aligned=True)
            with self.assertRaises(ValueError):
                _make_speech_manifest_batch_fn([ent_unaligned], 1, 32, rng, require_aligned=True)(1)

            # 4. --require-speaker-emb rejects missing and wrong-dim speaker_emb
            ent_no_spk = {
                "uid": "no_spk",
                "path": str(wav_p),
                "frame_phoneme_ids_path": str(npz_p),
            }
            with self.assertRaises(ValueError):
                validate_speech_entries([ent_no_spk], require_speaker_emb=True)
            ent_bad_dim = {
                "uid": "bad_dim",
                "path": str(wav_p),
                "frame_phoneme_ids_path": str(npz_p),
                "speaker_emb": [1.0, 2.0, 3.0],
            }
            with self.assertRaises(ValueError):
                validate_speech_entries([ent_bad_dim], require_speaker_emb=True)

            # 5. --prosody-only (mel_loss_weight=0.0) produces strictly ZERO mel_head gradient
            m128 = VoxSpeechProsodyTorch(n_mels=128)
            m128.zero_grad(set_to_none=True)
            loss, comps = voxspeech_loss_fn(
                m128, ph, st, _sk, _em, sp, dur, lf0, vuv, _eng, mel, mel_loss_weight=0.0
            )
            self.assertTrue(math.isfinite(float(loss.item())))
            loss.backward()
            self.assertIsNone(m128.mel_head.weight.grad, "Expected zero grad on mel_head.weight in prosody-only mode")
            self.assertIsNone(m128.mel_head.bias.grad, "Expected zero grad on mel_head.bias in prosody-only mode")
            self.assertIsNotNone(m128.prosody_head.weight.grad)
            self.assertGreater(float(m128.prosody_head.weight.grad.abs().sum().item()), 0.0)

            # 6. 128-mel VOXSPK01 export / reload exact parity
            bin128 = td_p / "voxspk01_128.bin"
            meta128 = export_voxspk01_bin(m128, bin128, write_sha256=True)
            exp128 = compute_expected_voxspk01_bytes(42, 4, 6, 8, 256, 256, 768, 6, 7, 128)
            self.assertEqual(meta128["n_mels"], 128)
            self.assertEqual(meta128["file_size_bytes"], exp128)
            self.assertEqual(bin128.stat().st_size, exp128)
            m128_r = load_voxspk01_bin(bin128, verify_sidecar=True).eval()
            self.assertEqual(m128_r.n_mels, 128)
            with torch.no_grad():
                o1 = m128_r(ph, st, _sk, _em, sp)
            self.assertEqual(tuple(o1["mel_80"].shape), (8, 128, 48))

            # 7. CLI unified 128-mel default + --prosody-only + --require-aligned + --require-speaker-emb
            good_jsonl = td_p / "good_aligned.jsonl"
            good_jsonl.write_text(json.dumps(ent_npz) + "\n", encoding="utf-8")
            out_128 = td_p / "out_128"
            proc_ok = subprocess.run(
                [
                    sys.executable, script,
                    "--mode", "speech",
                    "--speech-manifest", str(good_jsonl),
                    "--prosody-only",
                    "--require-aligned",
                    "--require-speaker-emb",
                    "--device", "cpu",
                    "--steps", "2",
                    "--batch-size", "2",
                    "--crop-frames", "48",
                    "--log-every", "1",
                    "--out-dir", str(out_128),
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("n_mels=128", proc_ok.stdout)
            self.assertIn("mel_w=0.00", proc_ok.stdout)
            rep_128 = json.loads((out_128 / "ursula_uni_speech_cuda_speech_report.json").read_text())["reports"][0]
            self.assertEqual(rep_128["n_mels"], 128)
            self.assertEqual(rep_128["mel_loss_weight"], 0.0)
            self.assertTrue(rep_128["prosody_only"])
            self.assertEqual((out_128 / "ursula_voxspeech_prosody.bin").stat().st_size, exp128)

            # CLI fails loudly when --require-aligned or --require-speaker-emb is violated
            bad_jsonl = td_p / "bad_unaligned.jsonl"
            bad_jsonl.write_text(json.dumps(ent_unaligned) + "\n", encoding="utf-8")
            proc_bad_al = subprocess.run(
                [sys.executable, script, "--mode", "speech", "--speech-manifest", str(bad_jsonl), "--require-aligned", "--device", "cpu", "--steps", "1"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc_bad_al.returncode, 0)

            bad_spk_jsonl = td_p / "bad_spk.jsonl"
            bad_spk_jsonl.write_text(json.dumps(ent_no_spk) + "\n", encoding="utf-8")
            proc_bad_sp = subprocess.run(
                [sys.executable, script, "--mode", "speech", "--speech-manifest", str(bad_spk_jsonl), "--require-speaker-emb", "--device", "cpu", "--steps", "1"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc_bad_sp.returncode, 0)

            print(
                f"[PASS test_08] C3 fixes verified: matched crop (NPZ+inline), "
                f"require-aligned/speaker-emb, prosody-only zero mel grad, VOXSPK01-128={exp128:,}B"
            )

    def test_09_c3_mfa_textgrid_json_mismatch_rejection_and_safe_defaults(self) -> None:
        script = str(SCRIPT_DIR / "train_ursula_uni_speech_cuda.py")
        sr = 48000
        hop = 240
        half = 80
        rng = np.random.default_rng(321)

        # 1. Safe CLI defaults enforce all 5 C3 fixes without extra flags
        defaults = build_arg_parser().parse_args([])
        self.assertIsNone(defaults.n_mels)  # 80 for the speaker model, 128 for speech
        self.assertEqual(defaults.tokens, "auto")
        self.assertTrue(defaults.prosody_only)
        self.assertTrue(defaults.require_aligned)
        self.assertTrue(defaults.require_speaker_emb)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            t0 = np.arange(half * hop, dtype=np.float32) / float(sr)
            wav = np.concatenate([
                0.4 * np.sin(2.0 * np.pi * 200.0 * t0),
                0.4 * np.sin(2.0 * np.pi * 500.0 * t0),
            ]).astype(np.float32)
            wav_p = td_p / "mfa_two_seg.wav"
            write_wav_pcm16(wav_p, wav, sr=sr)

            spk_vec = rng.standard_normal(DEFAULT_SPEAKER_DIM).astype(np.float32)
            spk_vec /= float(np.linalg.norm(spk_vec))

            # 2. MFA Praat .TextGrid loader aligns 200 Hz -> EH (id=10, stress=1) & 500 Hz -> OY (id=25, stress=2)
            tg_p = td_p / "mfa_two_seg.TextGrid"
            tg_p.write_text(
                'File type = "ooTextFile"\n'
                'Object class = "TextGrid"\n\n'
                'xmin = 0\n'
                'xmax = 0.800\n'
                'tiers? <exists>\n'
                'size = 1\n'
                'item []:\n'
                '    item [1]:\n'
                '        class = "IntervalTier"\n'
                '        name = "phones"\n'
                '        xmin = 0\n'
                '        xmax = 0.800\n'
                '        intervals: size = 2\n'
                '        intervals [1]:\n'
                '            xmin = 0.000\n'
                '            xmax = 0.400\n'
                '            text = "EH1"\n'
                '        intervals [2]:\n'
                '            xmin = 0.400\n'
                '            xmax = 0.800\n'
                '            text = "OY2"\n',
                encoding="utf-8",
            )
            ent_tg = {
                "uid": "tg_utt",
                "path": str(wav_p),
                "textgrid_path": str(tg_p),
                "speaker_emb": spk_vec.tolist(),
                "emotion": "neutral",
            }
            validate_speech_entries([ent_tg], require_aligned=True, require_speaker_emb=True)
            bfn_tg = _make_speech_manifest_batch_fn(
                [ent_tg],
                batch_size=8,
                crop_frames=48,
                rng=rng,
                n_mels=128,
                require_aligned=True,
                require_speaker_emb=True,
            )
            ph, st, _sk, _em, _sp, dur, lf0, vuv, _eng, mel = bfn_tg(1)
            self.assertEqual(tuple(mel.shape), (8, 128, 48))
            saw_eh = False
            saw_oy = False
            for b in range(8):
                ph_b = ph[b].numpy()
                st_b = st[b].numpy()
                du_b = dur[b].numpy()
                f0_b = np.exp(lf0[b].numpy()) * vuv[b].numpy()
                m0 = ph_b == 10
                m1 = ph_b == 25
                self.assertTrue(np.all(m0 | m1), f"Unexpected TextGrid phonemes: {np.unique(ph_b)}")
                if np.any(m0):
                    saw_eh = True
                    self.assertTrue(np.all(st_b[m0] == 1))
                    self.assertTrue(np.allclose(du_b[m0], 0.400, atol=1e-4))
                    core = m0.copy()
                    if np.any(m1):
                        core[max(0, int(np.argmax(m1)) - 4) :] = False
                    f0_vals = f0_b[core & (vuv[b].numpy() > 0.5)]
                    if len(f0_vals) > 0:
                        self.assertLess(abs(float(np.median(f0_vals)) - 200.0), 15.0)
                if np.any(m1):
                    saw_oy = True
                    self.assertTrue(np.all(st_b[m1] == 2))
                    self.assertTrue(np.allclose(du_b[m1], 0.400, atol=1e-4))
                    core = m1.copy()
                    if np.any(m0):
                        core[: min(len(core), int(np.argmax(m1)) + 4)] = False
                    f0_vals = f0_b[core & (vuv[b].numpy() > 0.5)]
                    if len(f0_vals) > 0:
                        self.assertLess(abs(float(np.median(f0_vals)) - 500.0), 25.0)
            self.assertTrue(saw_eh and saw_oy)

            # 3. MFA JSON loader (`tiers.phones.entries`)
            mj_p = td_p / "mfa_two_seg.json"
            mj_p.write_text(
                json.dumps({
                    "tiers": {
                        "phones": {
                            "type": "interval",
                            "entries": [[0.0, 0.4, "EH1"], [0.4, 0.8, "OY2"]],
                        }
                    }
                }),
                encoding="utf-8",
            )
            ent_mj = {
                "uid": "mj_utt",
                "path": str(wav_p),
                "alignment_json_path": str(mj_p),
                "speaker_emb": spk_vec.tolist(),
            }
            ph_j, st_j, *_rest_j = _make_speech_manifest_batch_fn(
                [ent_mj], batch_size=4, crop_frames=48, rng=np.random.default_rng(9), n_mels=128,
                require_aligned=True, require_speaker_emb=True,
            )(1)
            du_j = _rest_j[3]
            self.assertTrue(np.all(np.isin(ph_j.numpy(), [10, 25])))
            self.assertTrue(torch.allclose(du_j, torch.tensor(0.400), atol=1e-4))
            self.assertTrue(torch.all(st_j[ph_j == 10] == 1))
            self.assertTrue(torch.all(st_j[ph_j == 25] == 2))

            # 4. Reject mismatched lengths (frame count vs mel, stress, durations, phone tables, TextGrid overflow)
            ent_short_mel = {
                "uid": "short_align",
                "path": str(wav_p),
                "frame_phoneme_ids": [10] * 50,
                "speaker_emb": spk_vec.tolist(),
            }
            with self.assertRaisesRegex(ValueError, "mismatches mel frame count"):
                _make_speech_manifest_batch_fn([ent_short_mel], 1, 32, rng, require_aligned=True)(1)

            ent_bad_stress = {
                "uid": "bad_stress",
                "path": str(wav_p),
                "frame_phoneme_ids": [10] * 160,
                "frame_stress": [1] * 100,
                "speaker_emb": spk_vec.tolist(),
            }
            with self.assertRaisesRegex(ValueError, "frame_stress len"):
                validate_speech_entries([ent_bad_stress], require_aligned=True)

            ent_bad_fdur = {
                "uid": "bad_fdur",
                "path": str(wav_p),
                "frame_phoneme_ids": [10] * 160,
                "frame_durations_s": [0.05] * 80,
                "speaker_emb": spk_vec.tolist(),
            }
            with self.assertRaisesRegex(ValueError, "frame_durations_s len"):
                validate_speech_entries([ent_bad_fdur], require_aligned=True)

            ent_bad_ptbl = {
                "uid": "bad_ptbl",
                "path": str(wav_p),
                "phoneme_ids": [10, 25],
                "phone_durations_frames": [80, 40, 40],
                "speaker_emb": spk_vec.tolist(),
            }
            with self.assertRaisesRegex(ValueError, "phone_durations_frames len"):
                validate_speech_entries([ent_bad_ptbl], require_aligned=True)

            tg_long = td_p / "too_long.TextGrid"
            tg_long.write_text(
                tg_p.read_text(encoding="utf-8").replace("0.800", "2.500").replace("0.400", "1.250"),
                encoding="utf-8",
            )
            ent_tg_long = {
                "uid": "tg_overflow",
                "path": str(wav_p),
                "textgrid_path": str(tg_long),
                "speaker_emb": spk_vec.tolist(),
            }
            with self.assertRaises(Exception):
                _make_speech_manifest_batch_fn([ent_tg_long], 1, 32, rng, require_aligned=True)(1)

            # 5. CLI with zero safety flags rejects unaligned & missing speaker_emb, succeeds on MFA TextGrid + 128-mel prosody-only
            unaligned_jl = td_p / "unaligned.jsonl"
            unaligned_jl.write_text(json.dumps({"uid": "u1", "path": str(wav_p), "text": "hello world", "speaker_emb": spk_vec.tolist()}) + "\n", encoding="utf-8")
            self.assertNotEqual(
                subprocess.run([sys.executable, script, "--mode", "speech", "--speech-manifest", str(unaligned_jl), "--device", "cpu", "--steps", "1"], capture_output=True, text=True).returncode,
                0,
            )

            no_spk_jl = td_p / "no_spk.jsonl"
            no_spk_jl.write_text(json.dumps({"uid": "u2", "path": str(wav_p), "textgrid_path": str(tg_p)}) + "\n", encoding="utf-8")
            self.assertNotEqual(
                subprocess.run([sys.executable, script, "--mode", "speech", "--speech-manifest", str(no_spk_jl), "--device", "cpu", "--steps", "1"], capture_output=True, text=True).returncode,
                0,
            )

            good_tg_jl = td_p / "good_tg.jsonl"
            good_tg_jl.write_text(json.dumps(ent_tg) + "\n", encoding="utf-8")
            out_tg = td_p / "out_tg"
            proc_ok = subprocess.run(
                [sys.executable, script, "--mode", "speech", "--speech-manifest", str(good_tg_jl), "--device", "cpu", "--steps", "2", "--batch-size", "2", "--crop-frames", "48", "--log-every", "1", "--out-dir", str(out_tg)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("n_mels=128", proc_ok.stdout)
            self.assertIn("mel_w=0.00", proc_ok.stdout)
            rep_tg = json.loads((out_tg / "ursula_uni_speech_cuda_speech_report.json").read_text())["reports"][0]
            self.assertEqual(rep_tg["n_mels"], 128)
            self.assertEqual(rep_tg["mel_loss_weight"], 0.0)
            self.assertTrue(rep_tg["prosody_only"])
            print("[PASS test_09] MFA TextGrid/JSON aligned crop, length-mismatch rejection, and safe C3 defaults verified")


if __name__ == "__main__":
    unittest.main(verbosity=2)
