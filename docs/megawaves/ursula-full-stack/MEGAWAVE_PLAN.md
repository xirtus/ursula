# Megawave Plan: `ursula-full-stack`

- **Mode:** TARGETED (`xirtus/ursula` — pure zero-dep Rust 48 kHz HNM singing & solo instrument platform)
- **Date / Commit:** 2026-12-24 @ `d2c707a`
- **Execution Posture:** CHAINED (`moonshot` → `megawave` → `amok` — A100 saturated + parallel local slices)
- **Core Leap (1 sentence):** Turn Ursula from a 29-voice CLI synth with a newly converged 80-mel vocoder into a slider-first, preset-driven, zero-dep Rust singing + solo orchestral instrument engine with perceptual WavLM-trained `VOXVOC02-P3`, real-time DSP shaping, and automated Colab→Rust→Release forge tooling.

## 1. Reality Anchor & Repetition Radar
- **Current Baseline (`d2c707a`):**
  - `ursula-engine` pure Rust: `0` external crates, `55/55` unit tests, `29/29` strict OpenSing v1 oracle tests, `0.314×` RTF (`sing22_r8`).
  - `VOXVOC02-P2` (`voxvoc02-p2-v1`, 14k steps, 4.1 h 48 kHz `GTSinger`+`VCTK`): `mel_l1=0.2270` (`gtsinger=0.2161`, `vctk=0.2379`), `hf_mel_l1=0.1603`, `mr_stft=0.9661`, `zcr_ratio=1.0693×`, `composite=0.6602` (plateau confirmed at step 12k).
  - Open gaps: `ursula_presets_v1.json` (18 presets) & prompt-to-slider spec exist on disk but are not yet wired into Rust CLI or Studio; `VOICE_ROSTER` in `studio/ursula_server.py` drifts vs `models/voices.json` on IDs `22–28`; no solo instrument `VOXVOC02` checkpoint tested yet; no `WavLM` perceptual loss ablation run yet.
- **Repeated Toil to Automate:**
  1. Manual Colab zip verification (`shasum`) → unzip → Rust E2E `ursula sing` test → ZCR/peak/RMS metrics → `gh release create` → build **`scripts/ursula_colab_forge.py`** (`1` command!).
  2. Hand-tweaking CLI flags (`--breath`, `--tension`, `--double-track`) per voice → build **pure-Rust `presets.rs` + deterministic prompt-to-slider compiler + zero-dep DSP post-chain** (`--preset`, `--prompt`, `ursula presets --json`).

## 2. 12-Month Peak (Organized 24/7 Multi-Agent Fleet)
| Lens | Concrete 1-Year End State | Measurable Target |
| --- | --- | --- |
| **User Capabilities** | Drag-and-drop 10 s voice/instrument instant clone + 3-min M5 `<500 KB` LoRA shells + 18+ presets + tactile SwiftUI Dark Liquid Glass AU/VST3/CLAP + solo violin/cello/sax/trumpet/guitar | `<16 ms` live MPE latency, `<0.15×` RTF on 1 CPU core, `<10¢` pitch MAE |
| **Self-Built Factory** | `ursula_colab_forge.py` + Soma Perceptual Sleep Distillation (`SoulX-Singer`/`Humaneness` → `verify.rs` gate → Rust student) | Manual 8-step release/eval loop → `1` CLI command |
| **Competitor & Tech Horizon** | Beats OpenSing/DiffSinger on CPU speed (`2–12×`) & footprint (`32 MB` vs `500 MB+`), beats SynthV on zero-dep openness & instant/3-min cloning | `0` external crates, `19.9 MB` vocoder, `<500 KB` shells |
| **Stack Sovereignty** | Zero Python/ONNX/GPU/SaaS at inference; pure Rust DSP + NEON/AVX2 + native macOS/SexOS audio | `0` runtime deps, `1.2 MB` stripped binary |

## 3. Time Compression (Fake Calendar Time vs. True Hard Physics)
| Item | Traditional "Estimate" | Real Blocker Type | Bucket | Today Action / Probe |
| --- | --- | --- | --- | --- |
| Preset vault + prompt-to-slider + Rust DSP post-chain | 3–4 weeks | Fake (parallelizable) | **`NOW`** | Slice `S1` (`presets.rs` + CLI `--preset`/`--prompt` + DSP chain) |
| Studio `/api/presets` + `VOICE_ROSTER` sync | 1–2 weeks | Fake (parallelizable) | **`NOW`** | Slice `S2` (`studio/ursula_server.py`) |
| Colab→Rust→Release verifier CLI (`ursula_colab_forge.py`) | 1 week | Fake (parallelizable) | **`NOW`** | Slice `S3` (Factory asset) |
| `WavLM-Base` perceptual feature loss on `VOXVOC02-P3` | 1 month | True GPU compute | **`NOW` (GPU Wave 1)** | A100 warm-start from `P2` step 8k, 4k steps (~22 min), KEEP/KILL vs `0.6602` |
| Solo orchestral instrument `VOXVOC02` (`TinySOL` + `GuitarSet`) | 2–3 months | True GPU compute | **`NOW` (GPU Wave 2)** | A100 4k-step `TinySOL` (violin/cello/sax/trumpet) + `GuitarSet` proof (~25 min) |
| `VOXFLOW3` (128-mel, no refiner, 3 MB zero-shot Timbre Encoder) | 3–4 months | True GPU + data | `NEXT_WAVE` | Launch after GPU Wave 2 if A100 budget remains |
| Native SwiftUI Liquid Glass AU/VST3/CLAP + `<16 ms` causal streaming | 2–3 months | Fake + audio host QA | `NEXT_WAVE` | Spec frozen in `PRESETS_AND_VST_SPEC.md` + 3 `vst_v2` renders |
| 30-min personal flagship dry voice recordings | Weeks (human) | True Hard Physics | `TRUE_LONG_POLE` | Phoneme checklist ready in `STUDIO_RECORDING_PROMPT_SHEET.md` |

## 4. Factory Asset Locked Into `NOW`
- **Asset:** `scripts/ursula_colab_forge.py`
- **Eliminates:** Repeated manual SHA-256 checks, unzipping, Rust `ursula sing` smoke-testing, ZCR/peak/RMS reporting, and `gh release create` publishing for every Colab bundle.
- **Location:** `/Users/xmacbookm5/Projects/ursula/scripts/ursula_colab_forge.py`

## 5. `moonshot` Detours (Falsification Bets on Live A100)
- **`G1` (`VOXVOC02-P3` WavLM Perceptual Loss):** Warm-start `P2` (`composite=0.6602`) + frozen `microsoft/wavlm-base` 16 kHz multi-layer L1 feature loss (discarded at export = `0` extra Rust bytes!) | Falsify: exact same 12-clip stratified GTSinger+VCTK val set | **Kill if:** `composite_score` fails to beat `0.6602` OR `zcr_ratio` drifts `> 1.15×` after 4k steps.
- **`G2` (`VOXVOC02-INST` Solo Orchestral + Guitar Proof):** Train `VOXVOC02` (`H=256`, `flags=3`, `19.9 MB`) on `TinySOL` (`CC BY 4.0`, violin/cello/sax/trumpet/flute/clarinet) + `GuitarSet` (`CC BY 4.0`, hexaphonic acoustic guitar) | Falsify: held-out copy-synth `mel_l1 < 0.30` & `zcr_ratio` within `0.85–1.20×` + real pure-Rust `ursula` load/synth PASS.

## 6. Executable `amok` Slice DAG (`NOW` Wave)
- **Serial Spine (`S0`):** Frozen `models/presets/ursula_presets_v1.json` schema + `train_vocos_v2_p3_wavlm.py` on GitHub.
- **Critical Path:** `S0 -> (S1 || S2 || S3 || GPU-G1) -> INT -> GPU-G2 -> Fresh Gate Audit`

| ID | Slice | Wave | Depends On | Owned Paths (Disjoint) | Acceptance Verifier |
| --- | --- | --- | --- | --- | --- |
| G1 | A100 `VOXVOC02-P3` (WavLM perceptual loss) | 1 (GPU) | S0 | `python/train_vocos_v2_p3_wavlm.py` + Colab A100 | Stratified eval vs `0.6602` + auto-bundle |
| G2 | A100 `VOXVOC02-INST` (`TinySOL`+`GuitarSet`) | 2 (GPU) | G1 | Colab A100 `/content/voxvoc02_inst/` | Held-out instrument `mel_l1`, `zcr_ratio`, Rust load |
| S1 | Pure-Rust `presets.rs` + prompt compiler + DSP post-chain | 1 (local) | S0 | `crates/ursula-engine/src/presets.rs` | `rustc --test -O -D warnings` (0 crates) |
| S2 | Studio `/api/presets`, `/api/prompt-to-sliders`, `VOICE_ROSTER` sync | 1 (local) | S0 | `studio/ursula_server.py` | `python3 -B studio/ursula_server.py --self-test` |
| S3 | Factory CLI `scripts/ursula_colab_forge.py` | 1 (local) | S0 | `scripts/ursula_colab_forge.py` | `python3 scripts/ursula_colab_forge.py --verify ~/Downloads/voxvoc02_best_bundle.zip --no-release` |
| INT | Wire `presets` + `--preset`/`--prompt` + DSP chain into `lib.rs`/`main.rs` | 2 (local) | S1 | `crates/ursula-engine/src/{lib.rs,main.rs}` | `cargo test --release && cargo tree --edges normal` (0 crates) + `oracle_suite --strict` |

## 7. Honest Deferrals (`TRUE_LONG_POLE`)
- **30-min personal dry voice recordings:** Human mic session required; phoneme-balanced recording sheet ready.
- **Full native SwiftUI AUv3/VST3/CLAP wrapper:** Requires Xcode/AudioUnit host harness; spec, 22 automation params, and 3 liquid-glass mockups are frozen and ready for Next Wave.
