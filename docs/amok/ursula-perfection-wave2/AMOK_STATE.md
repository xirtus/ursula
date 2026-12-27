# AMOK State — `ursula-perfection-wave2` (95% → 99.5%+ Studio-Glass Human Perfection)

- **Started:** 2026-12-26T19:36-06:00
- **Goal:** Eliminate **EVERY** flaw Andreas just heard (`"a little tinny, a little glitchy, a little scratchy, a little slow"`) via Kintsugi root-cause repairs, full multi-speaker scaling, `flags=31` + 50% OOF Flow-128 vocoder fine-tuning, phonetic duration alignment, EMA+cosine Flow-128 + fast 8-step ReFlow + speaking-rate control, direct **self-ear verification** (`v1` vs `v2` A/B), and a fresh **zero-history `GAP_AUDITOR`** before reporting back!
- **Colab Session:** `ursula-wave2-gpu` (fastest available `A100 -> L4 -> G4 -> H100 -> T4`)
- **Rule:** Keep `main` untouched for Andreas's review on `ursula/talking-voice-cinema-v1`; zero binary/audio leaks in git; quarantine AI-synthetic `voice_acting_pipeline`; keep `24 kHz` LibriTTS-R high-band masking ON!

## Wave 1 (5 Parallel Disjoint Tracks)
- **S0:** Provision fastest live Colab GPU (`ursula-wave2-gpu`).
- **S1:** `colab_fetch_cinema_speech.py` — fix `libritts_r`/`ravdess`/etc. transcript columns + `--whisper-transcribe` helper for cinema/radio/lyrics.
- **S2:** `align_and_embed_corpus.py` — phonetic-class duration weighting + energy-valley boundary refinement (kills stretched plosives / clipped vowels!) + `phones_per_sec` telemetry.
- **S3:** `train_voxvoc03_128_gan.py` — add `FLAG_MICRO_JITTER` (`flags=31`, exact Studio-Glass parity with `vocos.rs`!) + `--export-fp16` + OOF 128-mel fine-tuning verification.
- **S4:** `train_speech_flow_128_overfit.py` — add EMA (`0.995`) + cosine LR decay (`→ 1e-5`) + `--train-all` multi-speaker + `--eval-manifest` unseen speaker/sentence eval + `--export-oof-mels` + `--speaking-rate` + `--resume-ckpt` + fast 8-step Sway/ReFlow comparison!

## Wave 2 (Colab GPU Execution — End-to-End Polish Pass)
1. **Fetch + Whisper-transcribe** expanded real-human corpus (`VCTK` multi-speaker fast/normal + `Expresso` expressive/fast acting + `LibriTTS-R clean-100` + `RAVDESS` + `GTSinger` + `NonverbalTTS` + `Archive.org OTR`).
2. **Align (`MMS_FA` + phonetic-class/energy snapping) + `C1` embed** all clean spoken clips (thousands of real frames!).
3. **Train `Flow-128 v2`** (EMA + cosine decay + multi-speaker + fast conversational cadence!) → verify **`20/20 GATE=PASS` + unseen held-out speakers/sentences** → export **OOF predicted 128-mels**.
4. **Fine-tune `C2` (`VOXVOC03-128-UNI` `flags=31`, `24 kHz` masked, **50% real Flow-128 OOF mels!**)** until **`zcr_ratio → ~1.00`, `hf_mel_l1 < 0.20`, warm studio chest body, zero scratchiness!**
5. **Re-render `v2` A/B WAVs (`v1` vs `v2` side-by-side at `1.0×` & `1.15×` natural conversational pace + unseen held-out speakers!)**, download, **verify SHA-256 + listen directly with our own ears + automated acoustic metrics (`SNR`, `ZCR`, `spectral flatness`, `E_ih`, `hf_ratio`)**, run **fresh zero-history `GAP_AUDITOR`**, stop Colab cleanly, and build standalone **`v1` vs `v2` A/B `review.html`!**
