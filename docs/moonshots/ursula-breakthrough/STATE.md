# Moonshot State — `ursula-breakthrough` (8-Stage Pipeline COMPLETE)

- **Pipeline Executed:** `/moonshot → /maxvalue → /moonshot → /amok → /megawave → /cynic → /moonshot → /kintsugi`
- **Status:** `ZERO_GAP_SIGNOFF` · **All 4 Wild Bets CRYSTALLIZED (0 Killed into Graveyard)**
- **Verifier Gate (`2026-12-25`):**
  - `cargo test --release`: **`135 passed; 0 failed`**, `0` warnings, `0` external runtime crates (`cargo tree --edges normal`)
  - `cc` & `c++ -x c++-header -Wall -Wextra -Werror`: **PASS** (20 `extern "C"` exports, `sizeof(UrsulaSynthOptions) == 160` frozen)
  - Signed macOS bundle: `dist/UrsulaGlass.app` (`5.7M` arm64, `codesign --verify --deep --strict`: OK)
  - `ursula --mcp`: **8 live tools** (`ursula_presets`, `ursula_prompt_to_sliders`, `ursula_clone_shell`, `ursula_verify_wav`, `ursula_sing`, `ursula_play_note`, `ursula_bench`, `ursula_svc`)
  - `studio/ursula_server.py --self-test`: **PASS** (`v2_morph=True, wav16=True, svc_pcm=True, warm=23.4ms [load=0.0ms], svc_api=20ms resident_ffi CLEAN, cli_flags 8/8 True`)
  - `scripts/test_wave2_pipeline.py`: `5/5 OK` · `scripts/test_ursula_colab_forge.py`: `7/7 OK`

## Measured Deltas vs. `BASELINE.md` (Apple M5 `--release`)
| Metric | Stage 1 Baseline (`6d59cca`) | **Final Stage 8** | Speedup |
|---|---:|---:|---:|
| `0.85s` Note (`T=170`) E2E min / p50 | `69.9 / 201.6 ms` (Stage 2 orig: `470.5 / 611.8 ms`) | **`11.01 / 14.40 ms`** (quiet; `21.6 ms` loaded) | **6.3× vs Stage 1 (42.7× vs orig!)** |
| `3.52s` Phrase (`T=704`) E2E min / p50 | `1,078 / 1,185 ms` (`20.5 GFLOP/s`) | **`48.66 / 55.79 ms` (`435.0 GFLOP/s` quiet; `125 ms` loaded)** | **22.1× vs Stage 1!** |
| `VOXVOC02` Streaming First-Chunk / Live TTFA | `n/a` (batch only) | **`1.249 ms` compute / `11.249 ms` live TTFA (`-59.85 dB`, `CLEAN`)** | **Zero retrain!** |
| `M-SVC` 1.75s Mel + F0 / Studio `/api/svc` | `~65 ms` scalar F0 / absent | **`7.82 ms` Mel+F0 (`6.28 ms` F0) / `20 ms` Studio `/api/svc` (`CLEAN`)** | **~10× faster F0!** |
| Studio WAV16 Encoding (3.0s @ 48 kHz) | `33.53 ms` (Python loop) | **`0.087 ms` (`ursula_pcm_to_wav16` FFI)** | **383.9× faster (`1.01×` DRAM floor!)** |
| Studio Warm `/api/play-note` | `458.9 ms` orig / `56 ms` (Sabotaged CLI) | **`23.4 ms` (`0.0 ms` load, `CLEAN/94.5`)** | **19.6× vs orig!** |
