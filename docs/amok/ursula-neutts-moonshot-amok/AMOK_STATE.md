# AMOK State — `ursula-neutts-moonshot-amok` (All 3 NeuTTS Mini 1 Bets!)

- **Started:** 2026-12-27T03:20-06:00
- **Goal:** Ship **ALL 3 bets** from [MOONSHOT_BLUEPRINT.md](file:///Users/xmacbookm5/Projects/ursula/docs/moonshots/ursula-vs-neutts-mini-1/MOONSHOT_BLUEPRINT.md) at zero-gap quality, `0` external crates, `0` warnings, with real measured benchmarks & standalone HTML review!

## Wave 1 (5 Parallel Strictly Disjoint Tracks)
- **S0:** Check live Colab availability (protect any active sibling session like `instinct-apex`!). If open, grab fastest GPU (`A100 -> L4 -> G4 -> H100 -> T4`) for **Bet 1** (`~35M` `SPKFLOW1` multi-speaker run).
- **S1 (Bet 3a — `crates/ursula-engine/src/text_norm.rs`):** Zero-dep deterministic LLM-safe text normalizer (`$5`, `$12.50`, `3 May`, `1994`, `4:30 PM`, `3.14`, `100%`, ordinals, abbreviations, acronyms, negative numbers, `♪` sing preservation!) + 50+ test cases.
- **S2 (Bet 2 — `crates/ursula-engine/src/q8_0.rs`):** Zero-dep `Q8_0` (`32`-elem int8 + `f16` scale = `1.0625 B/param`) quantizer/dequantizer + AArch64 NEON `sdot` / SIMD dot kernel + **real `--release` head-to-head micro-bench vs `f32` scalar & AMX** (`min/p50/p99`, `SNR dB`, `max_abs_diff`).
- **S3 (Bet 3b — `crates/ursula-engine/src/stream_speak.rs`):** Sample-locked `20 ms` streaming chunker yielding `(pcm_chunk, Vec<SoundSpan>)` with strict zero-sample drift + boundary-crossing span clipping + `xirtus/ursula#5` CSV parity!
- **S4 (Bet 1-Prep — `scripts/wer_distill_filter.py` + `scripts/test_wer_distill_filter.py`):** Exact DP WER scorer + lazy Whisper (`faster_whisper -> transformers` fallback) + acoustic RMS/clip/ZCR/flatness gate for NeuTTS-style teacher-student distillation (`WER <= 5%`!).

## Wave 2 (Integration + Wiring + Verification + Review)
- Wire `pub mod text_norm;`, `pub mod q8_0;`, `pub mod stream_speak;` into `lib.rs` + wire `text_norm::normalize_text` into `speak.rs` + `ursula speak --stream-chunks` / `--q8` check + live M5 `ursula speak` test on raw LLM string (`"It costs $5.50 on 3 May at 4:30 PM, Dr. Vance!"`) + real `Q8_0` quantization test on **`ursula_speech_flow_128_v1_20pass.bin`** (`10.14 → ~5.4 MiB`, measure real `SNR` & `mel_l1`!) + **Bet 1 Colab `~35M` run if GPU open (else exact turnkey launch script!)** + standalone `review.html` + `#889` comms update + branch push (`main` untouched!).
