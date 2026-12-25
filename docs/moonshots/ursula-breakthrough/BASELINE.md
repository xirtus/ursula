# Ursula Breakthrough (`ursula-breakthrough`) — Stage 1 `BASE_CAMP` & Hardware Scout

**Date:** 2026-12-25  
**Repo / Commit:** `/Users/xmacbookm5/Projects/ursula` (`main` @ `6d59cca`)  
**Host Hardware:** Apple M5 (`aarch64`, macOS `27.0.1` build `26A434`), `10` CPU cores (`4` P-cores `perflevel0` + `6` E-cores `perflevel1`), `16 GiB` unified RAM (`17,179,869,184` B)  
**Build / Crate Graph:** `ursula-engine v0.2.0` (`release`: `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`), **`0` external crates** (`cargo tree --edges normal` -> `ursula-engine v0.2.0` only), release binary `crates/ursula-engine/target/release/ursula` = **`1.8 MiB`**.

---

## 1. Pinned `BASE_CAMP` Benchmarks (`6d59cca`)

Default weights on disk:
- Acoustic (`VOXFLOW2`): `models/ursula_flow2_29.bin` — **`12,501,872` B (`11.9 MiB`)** (`n_singers=29, n_phonemes=42, singer_dim=32, ph_dim=32, d_model=256, n_heads=4, ff_dim=768, conv_k=15, n_layers=6, ref_ch=192, ref_blocks=4, n_mels=80, sr=48000, hop=240`)
- Vocoder (`VOXVOC02`): `models/ursula_vocos_v2_48k.bin` — **`19,904,720` B (`19.0 MiB`)** (`n_mels=80, dim=384, hidden_dim=1152, n_blocks=10, dw_kernel=7, embed_kernel=7, n_fft=1024, hop_length=240, sr=48000, n_harmonics=256, in_ch=82, head_out=2052, flags=3`)

### 1.1 Default Single-Note Benchmark (`--iters 5 --warmup 2 --json`)
- **Workload:** `n_frames = 170` (`0.85 s` @ 48 kHz), `refine_steps = 0`, `VOXVOC02` (`flags = 3`, `H = 256`)
- **Total Neural Compute:** `5.303 GFLOP` (`VOXFLOW2` `1.943 GFLOP` + `VOXVOC02` `3.360 GFLOP`)
- **Model Load:** `load_flow_ms = 14.04 ms`, `load_vocoder_ms = 11.98 ms`

| Stage | `min_ms` | `p50_ms` | `p99_ms` | `mean_ms` | Share (`p50`) |
|---|---:|---:|---:|---:|---:|
| `flow2_ms` | `26.28` | `59.17` | `120.00` | `71.81` | `29.4%` |
| `vocos_ms` | `42.53` | `142.00` | `200.70` | `118.20` | `70.4%` |
| `physics_sculpt_ms` | `0.35` | `0.38` | `1.12` | `0.66` | `0.2%` |
| **`total_e2e_ms`** | **`69.88`** | **`201.56`** | **`320.49`** | **`190.67`** | **`100%`** |

- **`rtf_min`:** `0.0822x` (`12.2x` realtime) | **`rtf_p50`:** `0.2371x` (`4.2x` realtime)
- **`est_gflops_p50`:** **`26.31 GFLOP/s`** (only **`~1.6%`** of Apple M5 AMX peak `1,622 GFLOP/s`!)

### 1.2 Full Phrase Benchmark (`--phrase --iters 3 --warmup 1 --json`)
- **Workload:** `n_frames = 704` (`3.52 s` @ 48 kHz), `refine_steps = 0`, `VOXVOC02` (`flags = 3`, `H = 256`)
- **Total Neural Compute:** `24.269 GFLOP` (`VOXFLOW2` `10.354 GFLOP` incl. `3.045 GFLOP` attention + `VOXVOC02` `13.915 GFLOP`)
- **Model Load:** `load_flow_ms = 5.48 ms`, `load_vocoder_ms = 7.46 ms`

| Stage | `min_ms` | `p50_ms` | `p99_ms` | `mean_ms` | Share (`p50`) |
|---|---:|---:|---:|---:|---:|
| `flow2_ms` | `357.99` | `395.68` | `474.40` | `409.89` | `33.4%` |
| `vocos_ms` | `597.14` | `761.28` | `839.13` | `733.05` | `64.2%` |
| `physics_sculpt_ms` | `4.58` | `5.18` | `28.07` | `12.76` | `0.4%` |
| **`total_e2e_ms`** | **`1078.33`** | **`1185.50`** | **`1202.93`** | **`1155.71`** | **`100%`** |

- **`rtf_min`:** `0.3063x` (`3.26x` realtime) | **`rtf_p50`:** `0.3368x` (`2.97x` realtime)
- **`est_gflops_p50`:** **`20.47 GFLOP/s`** (only **`~1.3%`** of Apple M5 AMX peak!)

> **Diagnosis of `BASE_CAMP` Variance & Bottleneck:** Current `nn.rs::linear_frame_major_packed_f32` runs a hand-rolled NEON `8x8` outer-product micro-kernel fanned out via fresh `std::thread::scope` spawns (up to 4 threads) on every `Linear` call with `MACs >= 524,288`. That hits only `20–26 GFLOP/s` AND incurs heavy macOS P/E-core scheduling jitter (`min=69.9 ms` vs `p50=201.6 ms` at `T=170`).

---

## 2. Exact 48 kHz 80-Bin Log-Mel Specification (`VOXVOC02` Parity Contract for `M-SVC`)

Extracted verbatim from `python/mel.py` (`MelSpectrogram48k`), `python/train_vocos_48k.py`, `python/train_vocos_v2_colab.py` (imported by `python/train_vocos_v2_omni_echogram.py`), and `crates/ursula-engine/src/vocos.rs`. **Every single parameter below must match byte-for-byte** so pure-Rust `M-SVC` sounds studio-clean rather than muffled or metallic:

| Parameter | Exact Locked Value | Pitfall if Mismatched |
|---|---|---|
| `sr` | **`48000` Hz** | Frequency axis warps all formants |
| `n_fft` | **`1024`** (`n_bins = 513`, `df = 46.875 Hz`) | Wrong frequency resolution / bin spacing |
| `win_length` | **`1024`** | Wrong main-lobe bandwidth |
| `window` | **Periodic Hann** (`w[n] = 0.5 - 0.5 * cos(2*pi*n / 1024)`, `n = 0..1023`; matches `vocos.rs::hann_window_periodic(1024)`) | Symmetric Hann shifts phase/energy slightly |
| `hop_length` | **`240`** samples (exact **`5.0 ms`** / `200 Hz` frame rate) | Time-stretch / F0 misalignment |
| `n_mels` | **`80`** | Incompatible with `VOXVOC02` input (`82 = 80 + 2`) |
| `fmin` / `fmax` | **`40.0` Hz / `18000.0` Hz** | Using `0..24000` Hz muffles highs and shifts vocal formants! |
| **Mel scale** | **HTK**: `mel(f) = 2595.0 * log10(1.0 + f / 700.0)`, `hz(m) = 700.0 * (10^(m / 2595.0) - 1.0)` (computed in `f64`, `82` linear points `m_pts`) | Slaney mel scale shifts <1 kHz bins |
| **Filterbank norm** | **Slaney area norm**: `enorm = 2.0 / (f_right - f_left)` multiplied onto each triangle `max(0, min((f - f_l)/(f_c - f_l), (f_r - f)/(f_r - f_c)))`, cast to `f32 [80, 513]` | Unnormalized triangles boost high frequencies by +20 dB (harsh hiss) |
| **STFT `center` & padding** | **`center = False`**, **reflect pad `STFT_PAD = (1024 - 240) / 2 = 392`** samples on BOTH sides (`wav[pad - i]` on left, `wav[L - 2 - i]` on right — non-repeating boundary, exact PyTorch `mode="reflect"`) | `center=True` adds `512` pad -> yields `T + 1` frames and shifts timing by `0.5` hop |
| **Frame count invariant** | `L = T * 240` padded to `L + 784` -> `((T*240 + 784) - 1024) / 240 + 1 = T` **exact frames** | Off-by-one frame breaks `f0_hz.len() == T` alignment |
| **Spectrum type** | **Linear magnitude `\|X\| = sqrt(Re^2 + Im^2)`** (inference; `sqrt(re^2+im^2+1e-12)` during grad) | **CRITICAL:** Power `\|X\|^2` doubles log-mel range -> completely garbled/clipped audio! |
| **Log compression** | **Natural log `ln`**: `ln(max(mel_linear, 1e-5))` (`LOG_CLAMP_MIN = 1e-5`, floor `-11.512925`) | `log10` or `20*log10` breaks normalization by `2.3026x` / `8.686x` |
| **`mel_mean` / `mel_std`** | **DO NOT normalize in Mel extractor!** `VOXVOC02` stores its own `[80]` `mel_mean` & `mel_std` at bytes `64..704` of `.bin` and normalizes internally in `vocos.rs` via `(mel - mean) / std.max(1e-5)` | Double-normalizing destroys dynamic range |

### Embedded `mel_mean` / `mel_std` Verified in `models/ursula_vocos_v2_48k.bin`
- `mel_mean[80]`: `min = -8.9621`, `max = -3.3433`; first 5 `[-5.2722, -5.1769, -5.2489, -4.8985, -4.4409]`; last 5 `[-8.6043, -8.6270, -8.7644, -8.8884, -8.9621]`
- `mel_std[80]`: `min = 1.2740`, `max = 2.3049`; first 5 `[1.2740, 1.4440, 1.6713, 1.9254, 2.0883]`; last 5 `[1.4190, 1.3726, 1.3205, 1.2812, 1.2872]`
- F0 conditioning in `vocos.rs`: `uv = (f0 > 40.0) ? 1.0 : 0.0`, `log2_f0 = uv * log2(f0.max(40.0) / 220.0).clamp(-3.0, 3.0)`.
- Note: `crates/ursula-engine/src/shell.rs` currently uses 7-band energy + MPM-FFT F0 (not 80-bin mel); `M-SVC` should implement the exact 80-bin extractor above reusing `vocos.rs::FftPlan` (`1024`) + `hann_window_periodic(1024)`.

---

## 3. Apple M5 `Accelerate.framework` Symbol Probe & AMX Speed-of-Light Floor

### 3.1 Symbol & ABI Verification (macOS 27.0.1 SDK)
Verified directly against `MacOSX.sdk/.../vecLib.framework/Versions/A/libBLAS.tbd` and live `cc -framework Accelerate` link + execution tests:
- Exported SGEMM symbols: `_cblas_sgemm` (deprecated since macOS 13.3, still works), **`_cblas_sgemm$NEWLAPACK`** (current LP64 `i32` ABI, direct link & run **PASS**), `_cblas_sgemm$NEWLAPACK$ILP64`, `_cblas_sgemm_singlecore`.
- **Zero-crate Rust FFI binding (`#[cfg(target_os = "macos")]`):**
  ```rust
  #[link(name = "Accelerate", kind = "framework")]
  extern "C" {
      #[link_name = "cblas_sgemm$NEWLAPACK"]
      fn cblas_sgemm(
          order: i32, trans_a: i32, trans_b: i32,
          m: i32, n: i32, k: i32,
          alpha: f32, a: *const f32, lda: i32,
          b: *const f32, ldb: i32,
          beta: f32, c: *mut f32, ldc: i32,
      );
  }
  // CblasRowMajor = 101, CblasNoTrans = 111, CblasTrans = 112
  // Computes C[M, N] = A[M, K] * W[N, K]^T directly -> ZERO OC8 weight packing needed!
  ```
- **Zero external Rust crates preserved** (`Accelerate.framework` is a macOS system framework). Non-macOS targets cleanly fall back to the existing NEON / scalar `nn.rs` path.

### 3.2 Measured M5 AMX `cblas_sgemm$NEWLAPACK` Throughput on Exact Ursula Shapes
Measured via compiled `-O3` C probe linked against `-framework Accelerate -DACCELERATE_NEW_LAPACK`:

| Op / Shape | `(M, N, K)` | AMX `min_ms` (default) | AMX `min_ms` (1-thread) | Peak GFLOP/s |
|---|---|---:|---:|---:|
| `VOXVOC02 embed` (`T=170`) | `(170, 384, 574)` | `0.059 ms` | — | `1,270.2` |
| `VOXVOC02 pwconv1` (`T=170`) | `(170, 1152, 384)` | `0.127 ms` | `0.128 ms` | `1,184.3` |
| `VOXVOC02 pwconv2` (`T=170`) | `(170, 384, 1152)` | `0.135 ms` | `0.128 ms` | `1,114.1` |
| `VOXVOC02 head` (`T=170`) | `(170, 2052, 384)` | `0.218 ms` | `0.220 ms` | `1,228.9` |
| `VOXVOC02 embed` (`T=704`) | `(704, 384, 574)` | `0.201 ms` | — | `1,544.0` |
| `VOXVOC02 pwconv1` (`T=704`) | `(704, 1152, 384)` | `0.418 ms` | `0.420 ms` | `1,490.1` |
| `VOXVOC02 pwconv2` (`T=704`) | `(704, 384, 1152)` | `0.453 ms` | `0.442 ms` | `1,375.0` |
| `VOXVOC02 head` (`T=704`) | `(704, 2052, 384)` | `0.746 ms` | `0.785 ms` | `1,487.2` |
| `VOXVOC02 pw1/pw2/head` (`T=100`) | `(100, 1152/384/2052, ...)` | `0.087 / 0.088 / 0.151 ms` | — | `1,005–1,044` |
| `VOXVOC02 pw1/pw2/head` (`T=128`) | `(128, 1152/384/2052, ...)` | `0.089 / 0.090 / 0.155 ms` | — | `1,258–1,301` |
| `VOXFLOW2 qkv/ffn1/ffn2` (`T=170`) | `(170, 768/256, 256/768)` | `0.059 / 0.056 / 0.054 ms` | `0.066 ms` | `1,133–1,238` |
| `VOXFLOW2 conv1/out` (`T=170`) | `(170, 512/256, 256)` | `0.039 / 0.019 ms` | — | `1,143–1,173` |
| `VOXFLOW2 qkv/ffn1/ffn2` (`T=704`) | `(704, 768/256, 256/768)` | `0.211 / 0.192 / 0.177 ms` | `0.212 ms` | `1,312–1,564` |
| `VOXFLOW2 conv1/out` (`T=704`) | `(704, 512/256, 256)` | `0.129 / 0.064 ms` | — | `1,431–1,442` |
| AMX Saturation (`1024^3`) | `(1024, 1024, 1024)` | `1.324 ms` | `2.123 ms` | **`1,622.0`** |

### 3.3 Theoretical AMX Speed-of-Light Floor vs `BASE_CAMP`
- **Single-thread AMX (`VECLIB_MAXIMUM_THREADS=1`)** hits **`1,175–1,483 GFLOP/s`** on all Ursula GEMMs — identical to multi-thread on `T <= 704` with **zero thread-pool contention**!
- **Per-stage AMX GEMM Floor (`99.7%` of `VOXVOC02` FLOPs, `~99.5%` of `VOXFLOW2` FLOPs):**
  - **`T = 170` (`0.85 s`):**
    - `VOXVOC02` GEMM floor = `0.059 + 10*(0.127 + 0.135) + 0.218` = **`2.90 ms`** (vs `BASE_CAMP` `p50 = 142.00 ms` -> **`49.0x` GEMM headroom**)
    - `VOXFLOW2` GEMM floor (`refine=0`) = `6*(0.059 + 0.019 + 0.039 + 0.019 + 0.056 + 0.054) + 0.04 + ~0.15 (attn)` = **`1.67 ms`** (vs `p50 = 59.17 ms` -> **`35.4x` GEMM headroom**)
    - **Combined E2E GEMM floor:** **`4.57 ms`** (`RTF = 0.0054x`). Realistic full-pipeline target (after adding CarrierGen, FFT/iSTFT, DWConv, LayerNorm, GELU, RoPE/Softmax, Physics): **`12–20 ms`** (`RTF = 0.014–0.024x`, **`10x–17x` E2E speedup**).
  - **`T = 704` (`3.52 s`):**
    - `VOXVOC02` GEMM floor = `0.201 + 10*(0.418 + 0.453) + 0.746` = **`9.66 ms`** (vs `p50 = 761.28 ms` -> **`78.8x` GEMM headroom**)
    - `VOXFLOW2` GEMM floor (`refine=0`) = `6*(0.211 + 0.064 + 0.129 + 0.064 + 0.192 + 0.177) + 0.12 + ~2.50 (attn)` = **`7.64 ms`** (vs `p50 = 395.68 ms` -> **`51.8x` GEMM headroom**)
    - **Combined E2E GEMM floor:** **`17.30 ms`** (`RTF = 0.0049x`). Realistic full-pipeline target: **`40–70 ms`** (`RTF = 0.011–0.020x`, **`17x–30x` E2E speedup**).

> **Post-AMX Amdahl Warning:** Once AMX drops GEMM from `~190 ms` -> `~4.6 ms` (`T=170`) and `~1150 ms` -> `~17.3 ms` (`T=704`), the non-GEMM ops (`CarrierGen` 256-harmonic phasor ladder, `rfft`/`irfft` STFT/iSTFT, scalar `gelu_tanh`, `LayerNorm`, `Q@K^T` softmax) will immediately become `60–75%` of total runtime! Vectorizing/accelerating `Q@K^T + P@V` via batched AMX `cblas_sgemm` and keeping bias-add/GELU/LN tight is high-leverage follow-on work.

---

## 4. `VOXVOC02` Receptive Field & Exact Chunked OLA Streaming Math (`M-STREAM`)

Exact layer-by-layer temporal support in `crates/ursula-engine/src/vocos.rs`:
1. **`embed_conv` (`k = 7, pad = 3, stride = 1`):** half-width `r_0 = (7 - 1) / 2 = 3` frames per side.
2. **`10 × ConvNeXtBlock::dwconv` (`k = 7, pad = 3, dilation = 1`):** each adds `r_b = 3` frames -> `10 × 3 = 30` frames per side.
3. **`pwconv1`, `pwconv2`, `LayerNorm`, `head`:** strictly frame-local (`r = 0`).
   - **Total Neural Backbone Receptive Field:**
     - **Half-width (exact left context = exact right lookahead):** **`33` frames (`165 ms`)**
     - **Total diameter:** `2 × 33 + 1 = 67` frames (`335 ms`)
4. **HNM-iSTFT OLA & Carrier STFT Boundary Support (`n_fft = 1024, hop = 240, pad = 392`):**
   - For core output frames `[c_start, c_end)` (samples `[c_start*240, c_end*240)` at `wav_pad[392 + n]`):
     - Leftmost overlapping iSTFT frame: `t * 240 + 1024 > 392 + c_start * 240` => **`t >= c_start - 2`** (**`2` extra frames left**).
     - Rightmost overlapping iSTFT frame: `t * 240 < 392 + c_end * 240` => **`t <= c_end + 1`** (**`2` extra frames right** beyond `c_end - 1`).
   - Carrier STFT reflect-pad support adds `ceil(392 / 240) = 2` frames (`392` samples) of carrier audio on each side (satisfied cleanly with **0 extra neural frames** by keeping a continuous carrier ring buffer!).
5. **Exact Streaming Halo Recommendations for `M-STREAM`:**
   - **Bit-Exact Streaming Mode (offline-identical `< 1e-5` max abs diff):**
     - **`left_context = 35` frames (`175 ms`)**, **`right_lookahead = 35` frames (`175 ms`)** (clean power-friendly **`36` frames = `180 ms`** each side).
     - Recommended chunk: `chunk = 64` frames (`320 ms`) -> window `T_win = 136` frames -> AMX GEMM **`~2.3 ms`** (`RTF < 0.01x`).
     - **Mandatory phase/noise continuity rule:** Persist the `f64` harmonic phase accumulator (`cycles`) and `Rng` noise state continuously across chunks (never reset `cycles = 0.0` per chunk!), and overlap-add `wav_pad` / `env` tail (`1024 - 240 = 784` samples) across chunk boundaries.
   - **Live Low-Latency Mode (`< 60 ms` algorithmic lookahead):**
     - Keep full **`left_context = 36` frames (`180 ms`)** (zero latency penalty — past frames are already known!).
     - Trim **`right_lookahead = 8–12` frames (`40–60 ms`)** + `4`-frame (`20 ms`) raised-cosine audio crossfade (or `16` frames = `80 ms` lookahead for studio-live), leveraging LayerScale `gamma` decay in deeper ConvNeXt blocks.

---

## 5. Stop-Loss & Verification Gates (`ursula-breakthrough`)

1. **Zero-Crate Invariant:** `cargo tree --edges normal` MUST remain `ursula-engine v0.2.0` (`0` external crates; macOS `Accelerate.framework` linked via `#[cfg(target_os = "macos")] #[link(name = "Accelerate", kind = "framework")]` only).
2. **Numerical Parity Gate (AMX vs NEON/Scalar):** Every AMX-accelerated `Linear` / `VOXFLOW2` / `VOXVOC02` pass must match the existing NEON/scalar reference within **`max_abs_err <= 1e-4`** (and `RMS diff <= 1e-5`) with zero NaNs/Infs and all existing `cargo test` suites passing.
3. **AMX Speedup Gate:** Must achieve **`>= 5x` E2E `p50` speedup** on `--phrase` (`<= 235 ms`, `RTF <= 0.067x`, `est_gflops_p50 >= 100 GFLOP/s`) and **`>= 4x` E2E `p50` speedup** on default `T=170` (`<= 50 ms`, `RTF <= 0.059x`). Stop-loss: if `cblas_sgemm$NEWLAPACK` exhibits multi-thread variance regression on small `M <= 170`, pin single-core / guard dispatch threshold or use `_cblas_sgemm_singlecore` / `VECLIB_MAXIMUM_THREADS=1` semantics.
4. **`M-SVC` Mel Parity Gate:** Pure-Rust 80-bin Mel extractor must match `python/mel.py` on a 1 s 440 Hz sine & real speech WAV to **`max_abs_err < 1e-4`** across all `80 × T` bins (verifying `HTK + Slaney + periodic Hann + reflect pad 392 + linear |X| + natural ln(clamp 1e-5)`). Copy-synthesis `WAV -> Mel + F0 -> VOXVOC02 -> WAV` must achieve studio-clean quality (`Mel-L1 < 0.35`, no high-band rolloff or metallic distortion).
5. **`M-STREAM` Glitch-Free Gate:** Bit-exact streaming mode (`left=36, right=36`, persistent `f64` phase + RNG) must match offline `vocode()` within **`max_abs_err < 1e-4`** across chunk seams with zero click/pop discontinuity (`max |Δy|` at seams within normal signal slew). Low-latency mode (`lookahead <= 12` frames / `60 ms`) must have zero audible clicks and `< 15 ms` per-chunk compute on M5.
