# Megawave Plan — `ursula-breakthrough` (Stage 5 Post-AMX Horizon Compression)

- **Reality Anchor (Post-Stage 4):** `126/126` `--release` tests PASS (`2.51s`), `0` external crates, `0` warnings; Apple M5 `M-AMX` hits **`15.91 ms` min / `20.11 ms` p50** (`0.0187× RTF` = **53.4× realtime**, **`292.9 GFLOP/s`** double-track); Studio warm `/api/play-note` hits **`23.2 ms`** (`0.0 ms` load); `M-STREAM` hits **`11.505 ms` live TTFA** (`-59.85 dB` seam residual, zero retrain); `M-SVC` converts 1.75s WAV → `+4 st` Brass in **`84.3 ms`** (`CLEAN`); `M-MORPH` delivers continuous 2D bilinear vowel + singer + pitch-bend morphing.

## Stage 1 — New Repetition & Friction Radar
1. **Unbridged Rust Breakthroughs:** `StreamingVocos` (`11.5 ms` TTFA) and `convert_audio_svc` (`M-SVC`) live only inside Rust/CLI — NOT yet exposed over C-ABI (`ursula_ffi.h`), `ursula --mcp`, or Studio Web (`/api/svc`).
2. **Remaining `11 ms` Non-GEMM Floor (`15.9 ms` actual vs `4.6 ms` AMX GEMM floor):** `71%` of `15.9 ms` is now non-GEMM overhead (allocations, LayerNorm, `ConformerBlock` intermediate buffers, carrier/STFT, `extract_f0_200hz` scalar MPM in `svc.rs`!).
3. **Studio XY Pad Fallback Tax:** Sending `vowel_xy` drops Studio out of `23.2 ms` Resident FFI into cold CLI subprocesses because `UrsulaSynthOptions` (`160B`) doesn't yet pass `vowel_xy` or expose a dedicated streaming/SVC FFI path.

## Stage 2 — Concrete 12-Month Peak (24/7 Fleet)
1. **Live `<12 ms` Streaming C-ABI Engine (`ursula_stream_*`):** Any DAW plugin (CLAP/AUv3/Moan) or `UrsulaGlass` streams live MIDI/MPE/mic audio frame-by-frame through `libursula_engine.dylib` at `<12 ms` TTFA with zero clicks.
2. **Instant Drag-Drop Hum-to-Sing / Hum-to-Instrument Everywhere:** Drop any voice memo or hum into Studio Web, `UrsulaGlass`, or `ursula --mcp` (`ursula_svc`) and get a `CLEAN`-verified 48 kHz vocal/brass/bowed/reed stem in `<50 ms`.
3. **Sub-10 ms Batch E2E (`<10 ms` `T=170` on Apple M5):** Eliminate per-call scratch allocations and vectorize LayerNorm / `extract_f0_200hz` / carrier so non-GEMM overhead drops toward the `4.6 ms` AMX compute floor.
4. **Full DAW & Multi-Track Production:** Thin CLAP/AUv3 plugin + interactive piano-roll curve automation + Colab GPU `VOXFLOW3` MeanFlow pretraining.

## Stage 3 — Time Compression (`NOW` vs `NEXT_WAVE` vs `TRUE_LONG_POLE`)
| Bucket | Target | Leverage | Concrete Acceptance Bar |
|---|---|---:|---|
| **`NOW` (Stage 7–8)** | **C-ABI Streaming (`ursula_stream_create/push/flush/destroy`) + `ursula_svc_pcm` FFI + MCP Tool #8 (`ursula_svc`) + `/api/svc` in Studio + Sub-12 ms `M-AMX` Non-GEMM Arena/LayerNorm Optimization** | **33.3** | Streaming C-ABI verified `<12 ms` TTFA in live C/Python test; `ursula_svc_pcm` & MCP `ursula_svc` E2E PASS; `T=170` E2E drops `<13 ms` min |
| **`NEXT_WAVE`** | Thin AUv3 / CLAP plugin over `ursula_stream_*`, interactive piano-roll curve UI (`G10`), expanded EN/SV/JA G2P dictionaries (`G14`), one-click `/api/train-lora` (`G15`) | 20.0 | Unlocked directly by `ursula_stream_*` C-ABI |
| **`TRUE_LONG_POLE`** | Causal Conformer (`VOXFLOW3-Stream`) + Colab GPU MeanFlow pretraining (`G21`) | 12.5 | Requires multi-hour GPU training |

## Stage 4 — Premortem & Flywheel Mandate
- **Premortem #1:** Breaking the locked 160-byte `UrsulaSynthOptions` layout → **Tripwire:** NEVER mutate existing `UrsulaSynthOptions` fields; add strictly additive new `extern "C"` functions (`ursula_stream_*`, `ursula_svc_pcm`) keeping `sizeof(UrsulaSynthOptions) == 160` byte-exact!
- **Premortem #2:** `StreamingVocos` FFI lifetime/aliasing UB (`StreamingVocos<'a>` borrows `&VoxVocosModel`) → **Tripwire:** Store `Arc<VoxVocosModel>` inside an owned `UrsulaStreamHandle` (`StreamingVocosOwned` with `Arc`, ZERO self-referential `unsafe` lifetime hacks!).
- **Flywheel Meta-Asset:** Adding `ursula_svc` to `ursula --mcp` + `ursula_stream_*` C-ABI makes live streaming & Hum-to-Sing/Instrument instantly consumable by `UrsulaGlass`, Studio Web, Moan, Splicy, and future CLAP/AUv3 plugins!

## Stage 5 — Handoff → Stage 6 (`/cynic`) → Stage 7 (`/moonshot` #3) → Stage 8 (`/kintsugi`)
Route immediately to **Stage 6 (`/cynic`)** to red-team Stage 3–4's actual code (`nn.rs`, `vocos.rs`, `flow2.rs`, `svc.rs`, `ffi.rs`, `studio/`) and pick the single highest-impact ceiling for **Stage 7 (`/moonshot` #3)** and final hardening in **Stage 8 (`/kintsugi`)**!
