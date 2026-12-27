# Moonshot Blueprint — What Ursula Learns from NeuTTS Mini 1

- **Date:** 2026-12-27
- **Reference Analyzed:** Neuphonic **NeuTTS Mini 1** (primary search facts: ~37.0M 9L `d=512, h=8` backbone `51.6 MB` Q8_0 GGUF + ~16.8M 4L causal SEANet decoder `29.4 MB` Q8_0 GGUF = **`81.0 MB`**, separate ~38.9M `46.9 MB` Qwen3-TTS voice encoder, **24 kHz**, `19 ms` iPhone / `48 ms` Android TTFA, `~0.095×` RTF, 9 languages, `NeuTTS Open License 1.1`).
- **Clean-Room Rule:** Steal **architectural patterns only** — zero weights, zero code, zero license entanglement.

## 1. The Inversion Discovery (Why Our Ear Heard Grain on Unseen Voices)
| Component | NeuTTS Mini 1 | Ursula Today | Ratio Gap |
| :--- | :--- | :--- | :--- |
| **Acoustic Planner** | **`37.0M`** (9L, `d=512, h=8`) | **`5.29M`** (`SPKFLOW1`, 6L, `d=256, h=4`) | **7× too small** |
| **Audio Decoder** | `16.8M` (24 kHz SEANet) | `21.6M` (`VOXVOC02` 48 kHz `12L d=512`) | Already Studio-Glass (`hf_mel_l1=0.1917`) |
| **Planner : Decoder Ratio** | **`2.2 : 1`** | **`0.25 : 1`** | **~9× inverted!** |
| **Offline Voice Encoder** | `38.9M` (`46.9 MB`) | **`1.6M`** (`URSSPK01`, **`3.12 MiB`** -> `1,024 B` `.emb`!) | **Ursula already 15× smaller!** |
| **Weight Quantization** | **`Q8_0`** (`32`-elem int8 + `f16` scale, `sdot`/`vpmaddubsw`) | `f16` on disk -> `f32` in RAM | **2×–4× bandwidth left on the table** |
| **Sample Rate** | `24 kHz` (12 kHz Nyquist) | **`48 kHz`** continuous-phase HNM | **Ursula 2× air band, zero phase smear** |

## 2. Already Shipped in Ursula (No Work Needed!)
1. **Decoupled Offline Voice Encoder:** Already done in Wave 4 (`URSSPK01` `3.12 MiB` @ `59 ms` AMX/NEON → `1,024 B` raw `.emb` + `.meta.json`, **`c1_ms = 0.0 ms`** cached).
2. **48 kHz HNM-iSTFT + Live `StreamingVocos`:** Already outperforms SEANet on high-frequency air (`3.5–20 kHz`) and phase stability.
3. **Unified Speak + Sing + Continuous F0 / Tract / Physiology:** NeuTTS Mini 1 has no singing/MIDI or physical vocal tract control.

## 3. Top 3 High-EV Moonshot Bets to Build Next (Ranked)

### Bet 1 — **Flip the Capacity Ratio + Teacher-Student Distillation (`W3-4` on Colab)**
- **Hypothesis:** Scaling **`SPKFLOW1` to `~30–37M` (`d=512, n_layers=9–10, n_heads=8, ff_dim=2048`)** while keeping `VOXVOC02` Studio-Glass (or `2.88 MiB` `CausalWavehaxV15` for crowd NPCs!) fixes unseen-speaker grain and closes the intelligibility gap — plus add **WER-gated teacher distillation** (`whisper` auto-scoring + `ECHOGRAM` + human A/B) following NeuTTS's `1.07%` WER recipe.
- **Target:** Unseen-speaker `mel_l1`: `1.26 → ≤ 0.45`; `WER ≤ 3%`; `Q8_0` planner size **`~33–38 MiB`**.
- **Kill Criterion:** If 30M `SPKFLOW1` fails to beat `mel_l1 < 0.60` on held-out `vctk_p225` after `20k` steps on `30+` speakers, investigate speaker-conditioning injection (`AdaLN-Zero` instead of input concat!).

### Bet 2 — **Zero-Dep `Q8_0` Block Quantization + NEON `sdot` / AVX2 (`crates/ursula-engine/src/nn.rs` + `speech_flow.rs`)**
- **Hypothesis:** Adding `Q8_0` (`32` int8 weights + 1 `f16` scale = `34 B / 32 weights = 1.0625 B/param`) halves disk & memory bandwidth vs `f16` (and **4× vs `f32` in RAM**!) and enables AArch64 `vdotq_s32` (`sdot`) / x86 `vpmaddubsw`.
- **Target:** Cut `SPKFLOW1` RAM **`4×`**, disk **`1.88×`** (`10.14 → ~5.4 MiB`, `35M → ~37 MiB`), and cut CPU `flow_ms` **`≥ 1.6×–2.5×`** on non-AMX CPUs (Linux/Windows/Android/Steam Deck) with **`SNR ≥ 45 dB`** (`mel_l1 delta < 0.01`)!
- **Falsification Micro-Bench:** Quantize `ursula_speech_flow_128_v1_20pass.bin` to `Q8_0`, measure exact `max_abs_diff`, `mel_l1`, `RMS/ZCR`, and `p50/p99` ms vs FP32 on both `sdot` and scalar.

### Bet 3 — **Deterministic Text Normalizer (`g2p.rs`) + Live Streaming `(pcm_chunk, &[SoundSpan])` FFI**
- **Hypothesis:** Expanding `crates/ursula-engine/src/g2p.rs` with deterministic **numbers, ordinals, currency (`$5`), dates (`3 May`), times (`4:30 PM`), percentages, abbreviations (`Dr.`, `Mr.`, `St.`)** stops LLM-fed NPC lines from stumbling; wrapping `StreamingVocos` + `speak.rs` into a callback yielding **`(pcm_chunk, &[SoundSpan])` every `20 ms`** locks Foreplay facial rigs & subtitles sample-accurately during live streaming (no waiting for full-sentence disk CSV!).
- **Target:** `100%` pass on 50-case adversarial LLM-dialogue normalization suite; **`< 30 ms` TTFA** on streaming `CausalWavehaxV15` + `0` sample drift between audio and `SoundSpan` callbacks.
