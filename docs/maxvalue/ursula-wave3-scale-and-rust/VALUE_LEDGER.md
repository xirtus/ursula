# MaxValue Ledger — `ursula-wave3-scale-and-rust`

- **Updated:** 2026-12-26T23:04-06:00
- **Goal:** Solve the **ONLY remaining ceiling** proven by Wave 2 ear-check + DSP (`C2 v2 flags=31` is already Studio-Glass at `hf_mel_l1 = 0.1917`, live Rust parity `2.27e-5`!):
  1. Scale **`SpeechFlow128Conformer`** (`~16M–32M` params, **AMP BF16/FP16**, **speaker-balanced sampling**, **per-bin norm clamping**, **`SPKFLOW1` self-verifying FP16 binary export**) across **`30–60+` real speakers / `1,500+` aligned clips** so unseen voices lose the `+6 dB` loud / `hf4k=0.0675` metallic edge!
  2. Fix **`faster_whisper` cuDNN crash** with automatic PyTorch `transformers` `openai/whisper-small.en` fallback so `archive_otr` radio dramas get real verbatim transcripts!
  3. Ship **zero-dep pure-Rust `SPKFLOW1` loader + forward inference** (`crates/ursula-engine/src/speech_flow.rs`) verified to float32 parity against PyTorch so the ENTIRE `C1 → C3-Prosody → Flow-128 → C2 flags=31` talking pipeline runs **100% offline in pure Rust (`0` external crates)**!
- **EV Threshold:** `EV >= 10`.

## Wave 3 Portfolio (Strictly Disjoint Files)
| Rank | ID | Slice | Route | Impact | Unlock | Prob | Cost | EV | Owned Files | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | **W3-0** | Provision fastest live Colab GPU (`ursula-wave3-gpu`: `A100->L4->G4->H100->T4`) | `amok` | 5 | 5 | 5 | 1 | **125** | Colab runtime | `IN_PROGRESS` |
| 2 | **W3-2** | Fix `faster_whisper` cuDNN crash -> automatic `transformers` Whisper fallback | `kintsugi` | 4 | 4 | 5 | 1 | **80** | `scripts/colab_fetch_cinema_speech.py`, `scripts/test_colab_fetch_cinema_speech.py` | `IN_PROGRESS` |
| 3 | **W3-1** | `Flow-128` scale (`~16M–32M`), AMP, speaker-balanced sampler, norm clamp, **`SPKFLOW1` FP16 exporter + parity fixture** | `kintsugi` + `moonshot` | 5 | 5 | 5 | 2 | **62.5** | `scripts/train_speech_flow_128_overfit.py`, `scripts/test_train_speech_flow_128_overfit.py` | `IN_PROGRESS` |
| 4 | **W3-3** | Zero-dep pure-Rust `SPKFLOW1` loader + forward inference (`crates/ursula-engine/src/speech_flow.rs`) | `kintsugi` + `amok` | 5 | 5 | 4 | 2 | **50** | `crates/ursula-engine/src/speech_flow.rs` (wait on `lib.rs` wire until W3-1/W3-3 land!) | `IN_PROGRESS` |
| 5 | **W3-4** | **Colab Wave 3 Run:** Fetch `30–60+` real speakers (`VCTK`+`Expresso`+`LibriTTS-R`+`RAVDESS`+`LJSpeech`+Whisper `OTR`), align, train scaled `Flow-128 v3` -> export `ursula_speech_flow_128.bin`, render unseen + seen A/B WAVs, ear-check, standalone HTML review! | `amok` | 5 | 5 | 5 | 2 | **62.5** | Colab `ursula-wave3-gpu` + `docs/amok/ursula-wave3-scale/` | `QUEUED` |
