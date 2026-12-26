# AMOK State — `ursula-colab-cinema-amok`

- **Started:** 2026-12-26T16:33-06:00
- **Run Dir:** `/Users/xmacbookm5/Projects/ursula/docs/amok/ursula-colab-cinema-amok/`
- **Colab Session:** `ursula-matrix-a100` (isolated; `soma-gpu-rsi` untouched)
- **Mission:** Train **real** Ursula Unified Voice Matrix models on **Colab A100** using **live studio + cinema + TV + radio drama + audiobook + non-verbal corpora**, enforce the two-tier acoustic firewall (`raw_wavs_clean/` for `C2`, `raw_wavs_acting/` for `C1/C3`), verify every downloaded `.bin` locally in **zero-dep pure Rust**, run perceptual oracle + real audio audition renders, run a fresh zero-history **`GAP_AUDITOR`**, and deliver a standalone HTML project review!

## Slice DAG & Critical Path
- **S0 (`SERIAL_SPINE`):** Provision `ursula-matrix-a100` A100, verify GPU/VRAM/disk/ffmpeg/torch/datasets/soundfile, upload trainers + `models/ursula_voxvoc03_80_clean_gan_48k.bin`.
- **S1 (`C0` — Cinema/Speech/Audiobook Fetch & Firewall):** Run `colab_fetch_cinema_speech.py --profile cinema` on Colab VM → produce `raw_wavs_clean/` + `raw_wavs_acting/` + `speech_manifest.jsonl` + verified counts/durations/SNR stats.
- **S2 (`C1` — `URSSPK01` ECAPA-Tiny Speaker Encoder):** Train on `raw_wavs_clean,raw_wavs_acting` (CUDA BF16, 4000+ steps) → `ursula_ecapa_tiny.bin` (`3,269,176 B` + `.sha256`).
- **S3 (`C2` — `VOXVOC03-UNI` 48 kHz Studio-Glass Clean Vocoder):** Warm-start from `ursula_voxvoc03_80_clean_gan_48k.bin` or train fresh 128-mel GAN strictly on **`raw_wavs_clean/`** (`--allow-all-voices --allow-resample --bf16`) → `ursula_voxvoc03_uni_48k.bin` (+ `.sha256`).
- **S4 (`C3` — `VOXSPK01` Causal Cinema/Acting/Audiobook Prosody):** Train on `speech_manifest.jsonl` (CUDA BF16, 8000+ steps, `causal_leak=0.0`) → `ursula_voxspeech_prosody.bin` (`5,000,608 B` + `.sha256`).
- **S5 (Parallel Local Prep):** Build `scripts/verify_trained_matrix_local.py` (SHA-256 verify + pure-Rust `ursula-engine` smoke test + real A/B audition WAVs + perceptual metrics!).
- **S6 (`C5` — Perceptual Oracle + Download + Local Pure-Rust Verification + Fresh `GAP_AUDITOR` + `review.html`):** Run oracle on real trained weights, download all verified `.bin` + `.sha256` + eval WAVs, test in pure Rust, close any P0/P1 gaps, build standalone `review.html` with live `<audio>` players!
