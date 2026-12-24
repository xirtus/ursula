# AMOK State — `ursula-native-glass-v1`

- **Goal:** Ship a real native macOS SwiftUI Dark Liquid Glass Ursula app, a zero-dependency C-ABI (`libursula_engine.dylib` + `include/ursula_ffi.h`) for zero-reload in-process DAW/AU/VST3/Swift hosting, and a local Apple Silicon MPS / CUDA Rank-16 `URSHELL1` LoRA trainer.
- **Serial Spine (`S0`):** `crates/ursula-engine` stays `0` external runtime crates (`cargo tree --edges normal`).
- **Parallel Wave 1 (Strictly Disjoint):**
  - `S1`: `crates/ursula-engine/{Cargo.toml,src/ffi.rs,src/lib.rs,include/ursula_ffi.h}` (C-ABI `cdylib`/`staticlib` + in-process `UrsulaEngineHandle` + `catch_unwind` safety + FFI test)
  - `S2`: `apps/UrsulaGlass/{Package.swift,Sources/UrsulaGlass/*.swift}` (Real compiling SwiftUI 6.4 Dark Liquid Glass macOS app with reactive vector vocalist, 18 presets, Prompt→Sliders, drag-drop `URSHELL1` cloner, `AVAudioPlayer` playback)
  - `S3`: `python/train_urshell_lora.py` + `python/test_urshell_lora.py` (Local M5 MPS / CUDA `<200 KB` Rank-16 `VOXVOC02` LoRA trainer packing into `URSHELL1` `lora_blocks`)
- **Gate:** Fresh zero-shared-history `GAP_AUDITOR` → 0 P0 / 0 P1 → standalone `docs/amok/ursula-native-glass-v1/review.html`.
