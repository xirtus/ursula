# Cynic + Kintsugi + MegaWave Plan — `ursula-kintsugi-lora-ffi`

**Repo:** `xirtus/ursula` (`main` @ `686f4de`) · **Mode:** Chained `/cynic /kintsugi /megawave /amok`

## Cynic Ranked Indictments (Zero Fluff)
| # | Lens | Blocker (`file:line`) | What It Keeps Impossible | Exact Kintsugi Cut |
|---|---|---|---|---|
| 1 | **Unwired Half-Bridge** | `python/train_urshell_lora.py` writes `URSLORA1` into `URSHELL1.lora_blocks[]`, but `crates/ursula-engine/src/vocos.rs` ignores `lora_blocks` | Real `<200 KB` Rank-16 neural voice cloning running natively in 0-crate Rust at 0 extra inference FLOPs | **K2:** Decode base64 `URSLORA1` + verify 32-byte SHA-256 footer + fold `W' = W + (alpha/r) * B @ A` into `ConvNeXtBlock` `pw1`/`pw2` in `vocos.rs` + wire in `main.rs`/`ffi.rs` |
| 2 | **Hardware Betrayal** | `apps/UrsulaGlass/Sources/UrsulaGlass/UrsulaEngineBridge.swift` spawns `ursula` subprocess on every click (+55–70 ms reload) despite `libursula_engine.dylib` existing | Instant 0 ms model-reload DAW feel in native macOS SwiftUI app | **K1:** Wire `UrsulaEngineBridge.swift` directly to `libursula_engine.dylib` via `dlopen`/`dlsym` keeping a resident `UrsulaEngineHandle` in RAM (clean CLI fallback) |
| 3 | **Packaging & E2E Blindness** | `UrsulaGlass` is a bare `.build/release/` binary (not a double-clickable `.app`), and MPS LoRA → Rust runtime E2E has never been executed | Double-clicking `UrsulaGlass.app` from Finder + verified Python MPS → Rust LoRA parity | **K3:** `scripts/build_ursula_app.sh` producing `dist/UrsulaGlass.app` + live M5 MPS → `URSLORA1` → Rust `vocos.rs` E2E verifier |

## Disjoint Slice DAG
- **K1 (`apps/UrsulaGlass/Sources/UrsulaGlass/UrsulaEngineBridge.swift`):** Native `dlopen`/`dlsym` C-ABI client for `libursula_engine.dylib` with resident `UrsulaEngineHandle` (0 ms reload) + CLI fallback.
- **K2 (`crates/ursula-engine/src/{vocos.rs,shell.rs,ffi.rs,main.rs}` + `include/ursula_ffi.h`):** Zero-dep base64 + `URSLORA1` parser + SHA-256 footer verification + zero-overhead `W' = W + (alpha/r) * B @ A` ConvNeXt LoRA fold + `ursula_engine_sing_wav_ex` (6-slider FFI).
- **K3 (`scripts/build_ursula_app.sh`, `scripts/test_lora_rust_e2e.py`):** macOS `.app` bundle packager + live M5 MPS LoRA → Rust E2E parity test.
