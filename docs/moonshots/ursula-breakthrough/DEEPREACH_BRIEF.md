# Ursula Breakthrough — Stage 1 `DEEPREACH` + `HARVEST` Brief

> **Repo:** `/Users/xmacbookm5/Projects/ursula` (`main` @ `6d59cca`)  
> **Runtime Baseline:** Pure zero-dependency Rust (`crates/ursula-engine/Cargo.toml:1-21`, empty `[dependencies]`), `VOXFLOW2` (`12.5 MB`, 6-layer RoPE Conformer, `d_model=256`, `n_heads=4`, `ff_dim=768`, `conv_k=15`, `29` voices) + `VOXVOC02-OMNI-SUPER-v2` (`19.9 MB`, 10-block ConvNeXt, `dim=384`, `hidden=1152`, `k=7`, `n_fft=1024`, `hop=240` = `5.0 ms` @ `48 kHz`, `H=256`, `flags=3`, `93.71/100` ECHOGRAM `8/8 CLEAN`).  
> **Measured Baseline Speed (`README.md:117-120`):** Apple Silicon M5 `--release` 1-core CPU: `VOXVOC02` isolated `0.096x–0.108x` RTF; `VOXFLOW2` + `VOXVOC02` `play_note_pcm` `0.200x` RTF / `sing_pcm` `0.307x` RTF; resident RAM load `30.5 ms`.

---

## Executive 4-Quadrant Synthesis

| Wild Bet | Primary Breakthrough | Zero-Crate / Zero-Retrain? | Target Gain | Primary Anchor Files |
|---|---|---|---|---|
| **1. `M-AMX`** | Route FP32 GEMM (`Linear`, `embed_conv`, Conformer `Q@K^T`/`P@V`) to Apple Silicon AMX via `Accelerate.framework` `cblas_sgemm` + unified packed NEON fallback | **0 Cargo crates**, **0 retrain** | **`2.5×–6×` Vocos** (`~0.02–0.04×` RTF), **`2×–4×` Flow2** (`~0.06–0.10×` RTF) | `nn.rs:1084,1624`, `vocos.rs:942,1751,2508`, `flow2.rs:1759,2314` |
| **2. `M-SVC`** | Zero-sample Pure-Rust Hum-to-Sing, Voice-to-Voice & Hum-to-Instrument (`Brass/Bowed/Reed`) transfer via exact 48 kHz Slaney log-Mel + `MPM-FFT` F0 + `URSHELL1` envelope transfer | **0 Cargo crates**, **0 retrain** | Instant `<30 ms` analysis + real-time 48 kHz SVC & Hum-to-Instrument | `python/mel.py:29-108`, `vocos.rs:647,2456`, `verify.rs:285`, `presets.rs:2024`, `shell.rs:67`, `physics.rs:658-920` |
| **3. `M-MORPH`** | Frame-rate (`200 Hz`) continuous speaker-simplex lerp + 2D bilinear vowel-embedding morph + continuous F0/breath/tension contours in `VOXFLOW2` + live Studio XY pad | **0 Cargo crates**, **0 retrain** | Liquid mid-note voice & vowel morphing (`Studio` 4-quadrant snap → continuous 2D) | `flow2.rs:146,1050-1190`, `g2p.rs:20-23`, `studio/index.html:6196-6263,6657,7733` |
| **4. `M-STREAM`** | Ring-buffered chunked ConvNeXt + phase-continuous `cycles` & physics carrier + 392-sample carrier tail + 784-sample Hann OLA tail on `VOXVOC02-OMNI-SUPER-v2` | **0 Cargo crates**, **0 retrain** | **`<20 ms` live TTFA** (`~16.8 ms` mic / `<3 ms` score), **`<-60 dB`** boundary discontinuity | `vocos.rs:733,1244,1343,2335,2456-2625` |

---

## Quadrant 1 — `M-AMX`: Zero-Crate Apple Silicon AMX `cblas_sgemm` + Packed NEON Fallback

### 1.1 External Priors & Apple Silicon Hardware Physics (2024–2026)
- **Undocumented AMX / SME Coprocessor via Sanctioned ABI:** On Apple Silicon (M1–M3 AMX 32×32 FP32 outer-product tile array; M4–M5 AMX/SME successors), Apple routes `Accelerate.framework`'s `cblas_sgemm` straight onto the matrix coprocessor with **1.3–2.0+ TFLOP/s FP32** practical throughput at medium/large GEMMs (Corsix AMX docs; `amx-rs` / GitHub dispatch benchmarks; 2024–2026 Apple Silicon matrix-unit studies).
- **Zero Cargo Crates:** Rust links macOS system frameworks directly with zero external dependencies:
  ```rust
  #[cfg(target_os = "macos")]
  #[link(name = "Accelerate", kind = "framework")]
  extern "C" {
      fn cblas_sgemm(
          order: i32, transa: i32, transb: i32,
          m: i32, n: i32, k: i32,
          alpha: f32, a: *const f32, lda: i32,
          b: *const f32, ldb: i32,
          beta: f32, c: *mut f32, ldc: i32,
      );
  }
  ```
  - `CblasRowMajor = 101`, `CblasNoTrans = 111`, `CblasTrans = 112`.
  - **ABI Safety Guards:** Check `t_frames`, `m`, `k <= i32::MAX as usize` (and `> 0`), verify exact slice lengths (`x.len() == t * k`, `w.len() == m * k`, `out.len() == t * m`), and add a compile-time/runtime toggle (`URSULA_DISABLE_AMX=1`) so NEON parity tests and A/B benchmarks remain deterministic.

### 1.2 Exact Internal Fit & Zero-Pack Advantage
- Ursula's linear projection everywhere is `Y[T, M] = X[T, K] @ W[M, K]^T + b[M]`:
  - `nn.rs:1084` (`linear_frame_major_packed_f32`) and `nn.rs:1624` (`linear_frame_major_f32`)
  - `vocos.rs:942` (`Linear::forward_frame_major`), `vocos.rs:1751` (`embed_conv_frame_major_packed`), `vocos.rs:2508-2538` (10× `ConvNeXtBlock` + `head`)
  - `flow2.rs:1759` (`linear_frame_major_packed_parallel` — currently **duplicates** `nn.rs`'s `8x8/4x8/1x8` packed NEON kernel!) and `flow2.rs:2314-2526` (`attention_single_head`: `Q @ K^T` and `P @ V`)
- **Zero Weight-Packing Overhead:** `cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, M, K, 1.0, X, K, W, K, 0.0, Y, M)` consumes **raw row-major `Linear.weight [M, K]` directly** — eliminating the `CachedVocosPacked` (`vocos.rs:1805`) and `CachedConformerLinearPack` (`flow2.rs:1630`) `OC8` packing step on macOS for AMX-dispatched shapes!
  - Pass `beta = 0.0` (avoids reading cold `Y` from DRAM before GEMM) followed by a contiguous NEON `vaddq_f32` bias loop over each row `Y[t, 0..M]`.
  - For `embed_conv` (`vocos.rs:1751`), `x_col [T, k*in_ch = 574]` is already built row-major; its raw `embed_conv.weight [dim, in_ch, k]` needs only a tiny one-time `[dim, k, in_ch]` transpose (880 KB) to run directly through `cblas_sgemm` (`T × 574 × 384`).
- **Conformer `O(T²)` Attention Unlock (`flow2.rs:2314-2526`):**
  - For each head (`head_dim = 64`):
    1. `scores_mat [T, T] = scale * Q_h [T, 64] @ K_h [T, 64]^T` (`cblas_sgemm` with `alpha = scale`, `beta = 0.0`)
    2. Row-wise NEON softmax in-place on `scores_mat [T, T]`
    3. `out_h [T, 64] = scores_mat [T, T] @ V_h [T, 64]` (`CblasNoTrans`, `CblasNoTrans`)
  - In `phrase_mode` (`T = 700`), `Q@K^T` + `P@V` is `753M MACs` (`1.51 GFLOP`); routing to AMX when `T >= 64` crushes the quadratic scaling bottleneck.

### 1.3 Empirical Dispatch Thresholds & Anti-Regression Rules
- **Minimum Threshold (`M * N * K` where AMX beats 4-thread NEON):**
  - External AMX dispatch studies show `Accelerate` enters the AMX path around `32×32`–`64×64` (`~65K–262K` MACs); below `~131K` MACs, `libBLAS` dispatch + AMX state setup (~1–3 µs) loses to L1-resident single-thread NEON (`nn.rs:801`).
  - **Recommended Initial Dispatch Gate (to be micro-benchmarked on M5 in Stage 2):**
    - `t_frames >= 8 && m >= 16 && k >= 16 && (t_frames * m * k) >= 131_072` (128K MACs; sweep `65_536 / 131_072 / 262_144 / 524_288` in `bench.rs` to lock exact crossover!).
    - **Never wrap `cblas_sgemm` in `std::thread::scope`:** `Accelerate` manages AMX/GCD concurrency internally; double-threading causes AMX lock contention and regresses p99 latency.
    - **Small/Skinny Layers Stay on Packed NEON:** `pros_head` (`M = 3`, `flow2.rs:850`), `T < 8` tiny frames, and all non-macOS targets fall back cleanly to the existing `8x8/4x8/1x8` packed NEON / scalar kernels in `nn.rs`.
- **Target Layer MAC Table (per forward pass):**

| Layer | Shape `(K -> M)` | `T=20` (Stream) MACs | `T=160` (0.8s Note) MACs | `T=700` (3.5s Phrase) MACs | Route |
|---|---:|---:|---:|---:|---|
| Vocos `embed_conv` | `574 -> 384` | `4.41M` | `35.3M` | `154.3M` | **AMX** |
| Vocos `pwconv1` (×10) | `384 -> 1152` | `88.5M` | `707.8M` | `3,096.6M` | **AMX** |
| Vocos `pwconv2` (×10) | `1152 -> 384` | `88.5M` | `707.8M` | `3,096.6M` | **AMX** |
| Vocos `head` | `384 -> 2052` | `15.8M` | `126.1M` | `551.6M` | **AMX** |
| Flow2 `qkv_proj` (×6) | `256 -> 768` | `23.6M` | `188.7M` | `825.8M` | **AMX** |
| Flow2 `ffn_w1/w2` (×12) | `256 <-> 768` | `47.2M` | `377.5M` | `1,651.5M` | **AMX** |
| Flow2 `pros_head` | `256 -> 3` | `15.4K` | `122.9K` | `537.6K` | **NEON** (`M < 16`) |
| Flow2 `Attn QK^T+PV` (×24) | `T×T×64` | `1.2M` | `78.6M` | `1,505.3M` | **AMX** (`T >= 64`) |

---

## Quadrant 2 — `M-SVC`: Zero-Sample Pure-Rust Hum-to-Sing / Voice-to-Voice & Hum-to-Instrument Transfer

### 2.1 External Priors (2025–2026)
- Zero-shot SVC architectures (*Seed-VC*, *HQ-SVC*, *Vevo2* `arXiv:2508.16332`, *DAFMSVC*) establish that cleanly separating **fundamental frequency (`F0`)**, **spectral envelope (`log-Mel`)**, and **harmonic/aperiodic excitation** allows cross-speaker and cross-domain transfer without per-target retraining.
- **Ursula's Asymmetric Moat:** Unlike speech-only vocoders, `VOXVOC02-OMNI-SUPER-v2` (`python/train_vocos_v2_omni_echogram.py:4-8`) was trained natively at `48 kHz` across **all 4 dry acoustic domains** (`GTSinger` singing, `VCTK` speech, `TinySOL` 14 orchestral solo instruments, `GuitarSet` acoustic guitar) with `H=256` harmonics and `E_ih` negative-space loss (`93.71/100` ECHOGRAM `8/8 CLEAN`), AND `physics.rs:658-920` already ships analytical `BurgersBrassCarrier`, `BowedHelmholtzCarrier`, and `ReedBeatingCarrier` wired directly into `vocos.rs:2335-2377`!

### 2.2 Exact Zero-Dependency Pure-Rust SVC Pipeline (100% Training-Matched)
Every stage reuses an existing verified primitive except a ~90-line training-matched Slaney Mel filterbank:

1. **Audio Ingest & 48 kHz Alignment (`wav.rs:69-100`):**
   - Load WAV via `wav::read_wav_mono` (or live PCM `&[f32]`); resample to `48_000 Hz` if `sr != 48_000` (4-tap Catmull-Rom or windowed-sinc resampler); pad tail to exact multiple of `hop_length = 240` (`L = T * 240`).
2. **Exact Training-Matched 48 kHz 80-Bin HTK Slaney Log-Mel Extractor (`python/mel.py:29-108`):**
   - **STFT:** Reuse `vocos::stft_reflect(mono, 1024, 240)` (`vocos.rs:647-686`) — already exact byte-for-byte match to `F.pad(wav, (392, 392), mode="reflect")` + periodic Hann `1024` + `center=False`!
   - **Linear Magnitude:** `mag[k, t] = (re[k, t]^2 + im[k, t]^2).sqrt()` (`python/mel.py:106` — linear `|STFT|`, NOT squared power!).
   - **Cached HTK Slaney Filterbank `[80, 513]` (`OnceLock`):**
     - `mel = 2595.0 * log10(1.0 + f / 700.0)` over `fmin = 40.0 Hz`, `fmax = 18000.0 Hz` (`python/mel.py:34-35, 48-70`).
     - Slaney area normalization: `enorm = 2.0 / (f_right - f_left)` (`python/mel.py:68`).
     - Natural log compression: `log_mel[m, t] = (sum_k fb[m, k] * mag[k, t]).max(1e-5).ln()` (`python/mel.py:37, 108`).
   - **Self-Verification Gate:** Match `python/mel.py::save_mel_config` 440 Hz sine reference vector to `< 1e-5` max abs error!
3. **Dense 200 Hz `MPM-FFT` F0 Contour Extraction (`verify.rs:285-530`):**
   - Reuse zero-alloc `verify::PitchEstimator::new(48_000, 60.0)` stepped every `hop = 240` samples (`5.0 ms`) with centered `2048`-sample window (`42.7 ms`), RMS voicing gate (`-48 dBFS` / `4e-3`), and a 3-frame median filter on voiced log-F0 to suppress isolated octave slips.
4. **Pitch Shift + Formant Shift + `URSHELL1` Timbre Transfer:**
   - **Pitch Shift / Register Match:** Scale voiced `f0_hz[t] *= 2^(shift_st / 12.0)`. When a target `.shell` (`shell::load_shell`, `shell.rs:67`) is supplied with `--auto-register`, compute `shift_st = (12.0 * log2(shell.fingerprint.f0_median_hz / src_f0_median_hz)).clamp(-12.0, 12.0)`.
   - **Formant Warp:** Reuse `presets::apply_formant_shift_to_mel(&mut mel, 80, t_frames, formant_shift_st)` (`presets.rs:2024-2075`).
     - *Kintsugi Catch:* `presets.rs:2039-2040` currently warps on `0..24 kHz` rather than the training `40..18000 Hz` grid — updating `apply_formant_shift_to_mel` (or adding an exact `40..18000 Hz` grid helper) eliminates the ~0.3-bin edge distortion while preserving bit-exact `0.0` no-op!
   - **`URSHELL1` Spectral-Envelope & LoRA Transfer:**
     - Compute source 7-band profile via `verify::compute_quality_metrics` (`verify.rs:584`) and target `shell.fingerprint.bands_db` (`shell.rs:107`). Convert band-level dB delta `(target_db - src_db)` into a smooth, bounded (`±6 dB` / `±0.69` nat-log) 80-bin mel tilt/envelope bias curve added to `mel[m, t]` (preserves phonetic formant peaks & consonant intelligibility while transferring vocal warmth, chest weight, and air brightness!).
     - If `shell.lora_blocks` is non-empty, fold zero-FLOP `URSLORA1` weights via `VoxVocosModel::with_urslora1_entries` (`vocos.rs:2772`)!
     - Apply `shell.sliders` F0 expression (`presets::apply_slider_expression_to_f0`, `presets.rs:1922`) and post-DSP (`presets::apply_slider_dsp`, `presets.rs:1750`).
5. **Selectable Physical Carrier + `VOXVOC02-OMNI-SUPER-v2` Resynthesis (`vocos.rs:2456`, `physics.rs:658-920`):**
   - Route `(mel, f0_hz)` directly into `vocoder.vocode_with_physics_options(&mel, &f0_hz, None, seed, carrier_mode, flag_mask)`:
     - **Voice-to-Voice / Hum-to-Sing:** `VocoderCarrierMode::ModelDefault` (`H=256` flat) or `VocoderCarrierMode::Lf` (`FLAG_LF_CARRIER | FLAG_PHASE_MOD_NOISE`) + optional `PhysicsSculptParams::vocal_silk()` / `operatic_ring()`.
     - **Hum-to-Instrument:** `VocoderCarrierMode::Brass` (`BurgersBrassCarrier`, `physics.rs:658`), `VocoderCarrierMode::Bowed` (`BowedHelmholtzCarrier`, `physics.rs:733`), or `VocoderCarrierMode::Reed` (`ReedBeatingCarrier`, `physics.rs:845`)! Because `VOXVOC02-OMNI-SUPER-v2` was trained on `TinySOL` + `GuitarSet` + `GTSinger`, replacing the harmonic excitation with physical brass/bowed/reed waveforms while preserving the hum's exact `F0` and smoothed spectral envelope turns any vocal hum into an expressive 48 kHz horn, violin, or clarinet with **0 audio samples**.

---

## Quadrant 3 — `M-MORPH`: True Continuous Frame-Rate Timbre, Vowel & Pitch-Curve Morphing

### 3.1 Root-Cause Diagnosis of Current Discrete Bottlenecks
1. **Utterance-Global Singer Conditioning (`flow2.rs:146-171, 1058-1059, 1168`):**
   - `Flow2Params` only accepts a single `singer_id` / static `singer_blend`. `infer_score` calls `resolve_singer_embedding` **once** before the frame loop (`flow2.rs:1058`) and stamps that identical 32-dim vector into `row[96..128]` for every frame `0..T`.
2. **Discrete Piecewise-Constant Phoneme & Scalar Conditioning (`flow2.rs:1165-1184`):**
   - Each phoneme slice `[prev_ph(32), cur_ph(32), next_ph(32)]` is copied verbatim from `self.phoneme_slice(id)` (`flow2.rs:736`) with hard step changes; `breath` (`row[sc_off+7]`), `tension` (`row[sc_off+8]`), and `score_f0_hz[t]` are constant per phoneme/utterance.
3. **Studio XY Pad Quantizes 2D Coordinates Into 5 Hard Buckets (`studio/index.html:6214-6230, 6661`):**
   - Even though Three.js `ursulaAnatomy.setVowelXY(x, y)` (`studio/index.html:7733-7735`) ALREADY computes smooth `bilinearProfile(x, y, xyProfile)`, `initXyMorphPad` (`studio/index.html:6214-6230`) snaps `(x, y)` into 5 discrete tokens (`ow`, `aa`, `iy`, `eh`, `uw`) and POSTs a single string `phoneme: state.kbPhoneme` to `/api/play-note` (`studio/index.html:6661-6681`).

### 3.2 External Priors & Why Zero-Retrain Interpolation Works
- 2025–2026 flow-matching SVS papers (*TechSinger*, *DAFMSVC*, latent flow-matching SVS) show that because Conformer/flow-matching models learn smooth vector fields over continuous conditioning space, linear/simplex interpolation $e_{\text{interp}}(t) = \sum_i w_i(t) e_i$ produces artifact-free acoustic morphing without clicks or phase discontinuities.
- In `VOXFLOW2`, `in_proj` (`Linear(139 -> 256)`) followed by 6 layers of RoPE self-attention + `conv_dw(k=15, 75 ms)` operates natively at **200 Hz (`5 ms` per frame)** on continuous `f32` slices `frame_feats [T, 139]` (`flow2.rs:795`).

### 3.3 Exact Clean Extension (`MorphControl` in `flow2.rs`)
Add `pub morph: Option<MorphControl>` to `Flow2Params` (default `None` → **bit-exact zero-overhead legacy fast path**):

```rust
#[derive(Clone, Debug, Default)]
pub struct MorphControl {
    /// Time-ordered `(u_norm in 0..=1, singer_blend)` keyframes; linearly interpolated per frame
    /// in normalized simplex weight space and projected onto `singer_emb[..32]`.
    pub singer_keyframes: Vec<(f32, Vec<(usize, f32)>)>,
    /// Time-ordered `(u_norm in 0..=1, x in 0..=1, y in 0..=1)` 2D vowel pad keyframes:
    /// TL=(0,0) `aa` (id 2), TR=(1,0) `iy` (id 12), BL=(0,1) `eh` (id 8), BR=(1,1) `uw` (id 16).
    /// Bilinear blend replaces `cur_ph` (and smoothly blends `prev_ph`/`next_ph` on sustained vowels).
    pub vowel_xy_keyframes: Vec<(f32, f32, f32)>,
    /// Optional explicit per-frame phoneme-embedding simplex keyframes `(u_norm, Vec<(ph_id, w)>)`.
    pub phoneme_keyframes: Vec<(f32, Vec<(usize, f32)>)>,
    /// Optional time-varying `(u_norm, value)` curves for breath `[0,1]`, tension `[-1,1]`, and
    /// continuous pitch bend in semitones `[-12, +12]`.
    pub breath_keyframes: Vec<(f32, f32)>,
    pub tension_keyframes: Vec<(f32, f32)>,
    pub pitch_bend_st_keyframes: Vec<(f32, f32)>,
}
```

- **Exact Frame-Assembly Hooks inside `VoxFlow2Model::infer_score` (`flow2.rs:1115-1188`):**
  1. **Normalized Position:** Compute `u = t as f32 / (total_frames - 1).max(1) as f32` (or active-note normalized `u_note` excluding leading/trailing `PH_SIL` so morph sweeps span the sung note cleanly!).
  2. **Singer Morph (`row[96..128]`):** Evaluate `eval_simplex_keyframes(&morph.singer_keyframes, u)` → sum `w_i * self.singer_slice(id_i)` directly into `row[s_off..s_off + singer_dim]`.
  3. **2D Bilinear Vowel Morph (`row[0..96]`):** Only on active vowel frames (`is_vowel_id(sp.ph_id)`), compute `(x, y)` from `vowel_xy_keyframes`, derive bilinear weights `w_aa = (1-x)(1-y)`, `w_iy = x(1-y)`, `w_eh = (1-x)y`, `w_uw = x*y`, write the blended 32-dim vector into `row[ph_dim..2*ph_dim]`, and — on sustained single-vowel notes (`prev_id == PH_SIL` or `is_vowel_id`) — set `prev_ph` to `v(t - 1)` and `next_ph` to `v(t + 1)` so the triphone context stays 100% self-consistent across rapid XY drags!
  4. **Continuous Pitch-Bend & Expression (`row[128..139]`, `score_f0_hz[t]`):** Apply `bend_st(u)` to `f0_score_t = f0_score * 2^(bend_st / 12.0)`, update `row[sc_off] = (f0_score_t / 220.0).log2().clamp(-3.0, 3.0)`, write `score_f0_hz[t] = f0_score_t`, and write `breath(u)` / `tension(u)` into `row[sc_off + 7]` / `row[sc_off + 8]`.
- **Studio Liquid XY Pad Upgrade (`studio/index.html:6196-6263, 6661` + `studio/ursula_server.py:2768, 4130`):**
  - Keep `state.xyPad = { x, y }`, send `vowel_xy: [x, y]` (or recorded drag trajectory `vowel_xy_path`) to `/api/play-note` and `/api/sing`, and update the readout from snapped `"AH (aa)"` to live blend weights (e.g. `"58% AH · 28% EE · 14% EH"`), uniting the audio engine with the already-continuous Three.js `bilinearProfile(x, y)` head!

---

## Quadrant 4 — `M-STREAM`: Zero-Retrain Chunked Overlap-Add Streaming `VOXVOC02` (`<20 ms` TTFA)

### 4.1 Exact Receptive-Field & Overlap-Add Geometry of `VOXVOC02-OMNI-SUPER-v2`
Inspecting `models/ursula_vocos_v2_48k.bin` and `vocos.rs:647-775, 2456-2625`:
- **STFT / iSTFT Constants:** `sr = 48_000`, `n_fft = 1024` (`21.33 ms`), `hop = 240` (`5.0 ms`), `stft_pad = (1024 - 240) / 2 = 392 samples` (`8.17 ms = 1.633 hops`).
- **Exact OLA Dependency Window:** Output samples for emitted frame `t` live at padded indices `[t*240 + 392, (t+1)*240 + 392)`. STFT frame `u` spans `[u*240, u*240 + 1024)`. Therefore frame `t` depends strictly on STFT frames **`{t-2, t-1, t, t+1, t+2}`** — i.e., **exact 2-frame (`10.0 ms`) right lookahead** (`2 * 240 = 480 > 392` samples) and **exact `n_fft - hop = 784`-sample** persistent OLA tail!
- **ConvNeXt Receptive Field:** `embed_conv` (`k=7, pad=3`) + `10 × ConvNeXtBlock::dwconv` (`k=7, pad=3`) → one-sided RF = `11 * 3 = 33 frames` (`165 ms`), full RF = `67 frames`.
  - *External 2025–2026 Priors:* *StreamingVocos*, *WaveNeXt*, and *DLL-APNet* (`arXiv:2509.13667`, `~15 ms` latency causal amp+phase iSTFT) confirm that true causal ConvNeXt requires retraining with left-only padding. For **zero-retrain** streaming on shipped `VOXVOC02-OMNI-SUPER-v2`, **exact-left / short-right ring-buffered windowing** (`L_ctx` past frames + `C` emit frames + `R_ctx = 2` future frames) is mathematically optimal because past frames add **0 ms** latency while `R_ctx = 2` (`10 ms`) matches the exact physical iSTFT lookahead!

### 4.2 Root Causes of Chunk-Boundary Clicks & Exact `<-60 dB` Elimination Architecture
Create `pub struct StreamingVocos` (`vocos.rs`, zero external crates, reuses `CachedStftPlan`, `CachedDwWkc`, `CachedVocosPacked` / `M-AMX`):

| Discontinuity Source in Batch `vocos.rs` | Exact Line | Zero-Click Streaming Solution (`StreamingVocos`) |
|---|---|---|
| 1. Harmonic carrier resets `cycles = 0.0` per call | `vocos.rs:1244, 1343, 1389` | Persist `cycles: f64` + `prev_f0: f32` across chunks; add `eval_f0_and_base_phasor_stream` interpolating continuously from `prev_f0` → `f0[0]` with zero phase jump |
| 2. Physics carriers (`Brass`/`Bowed`/`Reed`) reset `phase = 0.0` + filter states; `Rng::new(seed)` resets | `vocos.rs:2335-2339, 2553` | Persist live carrier enum instance + `Rng` inside `StreamingVocos`; normalize with fixed calibrated RMS gain (instead of per-chunk RMS division!) so amplitude never steps at chunk boundaries |
| 3. `stft_unit_phasor_frame_major` uses `reflect_pad_1d(392)` at chunk edges | `vocos.rs:744` | Persist `harm_hist: [f32; 392]` and `noise_hist: [f32; 392]` from previous chunk, and generate carrier through the `R_ctx = 2` (`480 >= 392`) lookahead frames so EVERY emitted frame's STFT window sees 100% genuine past AND future carrier samples! |
| 4. `wav_pad`/`env` OLA buffers start zeroed each call | `vocos.rs:2575-2576` | Persist `ola_wav: [f32; 784]` and `ola_env: [f32; 784]` (`n_fft - hop`); accumulate new iSTFT frames, emit `C * 240` finalized samples divided by `ola_env[n].max(1e-8)`, then shift tail left by `C * 240` |
| 5. ConvNeXt right-edge truncation difference between chunk `k` and chunk `k+1` | `vocos.rs:2508-2538` | Maintain ring buffer of `L_ctx` (`16` default, up to `33`) past normalized `[82]` frames. Run ConvNeXt on `[L_ctx + C + R_ctx]` (`W = 19–20` frames). For **`C = 1, R_ctx = 2`**, every emitted frame sees **identical `(L_ctx, R_ctx)` geometry** (zero asymmetric edge jump!). For **`C = 2..4, R_ctx = 2`**, optional 1-frame linear blend of `head_out` across the boundary + natural 1024-pt Hann OLA across `±2` frames guarantees **`<-60 dB`** (target `<-75 dB`) boundary discontinuity! |

### 4.3 `<20 ms` TTFA Latency & Compute Budget (Zero Retrain)
- **Variable First-Chunk TTFA Trick:**
  - **First Chunk (`push_frames`):** Prime with `C_first = 1` (`5 ms`) + `R_ctx = 2` (`10 ms`) → **`15.0 ms` algorithmic lookahead** (live mic/SVC mode) or **`0.0 ms` wait** (score-playback mode where `VOXFLOW2` frames are already in RAM).
  - **Steady-State Chunks:** Emit `C = 2` (`10 ms`, `W = 20` frames with `L_ctx = 16, R_ctx = 2`) or `C = 4` (`20 ms`, `W = 22` frames) for `2×–3.5×` lower steady-state CPU load.
- **Per-Chunk FLOPs & Measured/Projected Wall-Clock Time (`VOXVOC02` `dim=384, hidden=1152, n_blocks=10`):**
  - `W = 19` frames (`C = 1`): `188.0M MACs = 0.376 GFLOP`
    - **With `M-AMX` (`~0.8–1.5 TFLOP/s` effective):** `~0.4–1.0 ms` compute → **Live TTFA `~15.5–16.0 ms` (`<20 ms`!)**; Score TTFA **`<1.5 ms`**!
    - **With 4-thread Packed NEON (`~180–250 GFLOP/s`):** `~1.5–2.2 ms` compute → **Live TTFA `~16.5–17.2 ms` (`<20 ms`!)**; Score TTFA **`<2.5 ms`**!
  - `W = 20` frames (`C = 2`, `10 ms` audio/chunk): `197.7M MACs = 0.395 GFLOP` → `~0.5–1.0 ms` AMX (`0.05–0.10×` steady-state RTF) / `~1.8–2.4 ms` NEON (`0.18–0.24×` steady-state RTF).
- **Flush Semantics:** `flush()` reflects/zero-pads the final `R_ctx = 2` frames, drains the remaining `ola_wav / ola_env` samples, and guarantees exact sample count `total_frames * 240` matching batch `vocode()`!

---

## Cross-Bet Synergies & Recommended Stage 2 Execution Order

1. **Synergy (`M-AMX` × `M-STREAM`):** `M-AMX` cuts per-chunk `W = 20` ConvNeXt compute from `~2 ms` to **`<0.8 ms`**, giving `M-STREAM` massive headroom for `L_ctx = 32` (near-exact full left receptive field!) and real-time polyphony while staying strictly `<20 ms` TTFA.
2. **Synergy (`M-SVC` × `M-STREAM`):** Combining `M-SVC` (200 Hz streaming Slaney Mel + `MPM-FFT` F0) with `M-STREAM` turns Ursula into a **live `<25 ms` zero-sample microphone-to-voice / hum-to-horn processor**!
3. **Synergy (`M-MORPH` × `M-STREAM`):** `VOXFLOW2` `MorphControl` generates continuous 200 Hz `(mel, f0)` trajectories that feed straight into `StreamingVocos` for instantaneous interactive XY pad audition in Ursula Studio & `UrsulaGlass.app`.
4. **Disjoint Slice Parallelism (Zero Merge Conflicts):**
   - **Slice A (`M-AMX`):** `nn.rs` + thin dispatch wiring in `vocos.rs` (`Linear` / `embed_conv`) & `flow2.rs` (`linear_frame_major_packed_parallel` / `attention_single_head`) + `bench.rs` threshold sweep.
   - **Slice B (`M-SVC`):** New `svc.rs` module (Slaney 48k mel + 200 Hz MPM-FFT + shell transfer + carrier resynthesis) + `presets.rs` `40..18000 Hz` formant grid option + CLI `ursula svc` subcommand.
   - **Slice C (`M-MORPH`):** `flow2.rs` `MorphControl` + `infer_score` per-frame interpolation + `studio/index.html` & `studio/ursula_server.py` continuous 2D XY pad wiring.
   - **Slice D (`M-STREAM`):** `vocos.rs` `StreamingVocos` stateful chunked OLA vocoder + `<20 ms` TTFA & `<-60 dB` boundary click verification test suite.

---

## Primary Citations & References
- **Internal Codebase (`6d59cca`):**
  - `crates/ursula-engine/Cargo.toml:1-21` (zero external dependencies)
  - `crates/ursula-engine/src/nn.rs:695-1180, 1624-1740` (`pack_weight_oc8_f32`, `linear_frame_major_packed_f32`, `linear_frame_major_f32`)
  - `crates/ursula-engine/src/flow2.rs:146-171, 695-745, 795-1190, 1630-2526` (`Flow2Params`, `resolve_singer_embedding`, `infer_score`, `linear_frame_major_packed_parallel`, `attention_single_head`)
  - `crates/ursula-engine/src/vocos.rs:92-120, 647-775, 942-990, 1244-1470, 1751-1950, 2335-2625, 2772` (`VocoderCarrierMode`, `stft_reflect`, `istft_ola`, `stft_unit_phasor_frame_major`, `generate_harmonic_carrier_*`, `vocode_with_physics_options`, `with_urslora1_entries`)
  - `crates/ursula-engine/src/verify.rs:285-530, 584` (`PitchEstimator` MPM-FFT, `compute_quality_metrics`)
  - `crates/ursula-engine/src/presets.rs:1750, 1922, 2024-2075` (`apply_slider_dsp`, `apply_slider_expression_to_f0`, `apply_formant_shift_to_mel`)
  - `crates/ursula-engine/src/shell.rs:67-115, 210-375, 640` (`VOICE_ANCHORS_22`, `UrsulaShell`, `clone_shell_from_wav`, `load_shell`)
  - `crates/ursula-engine/src/physics.rs:658-920, 1066` (`BurgersBrassCarrier`, `BowedHelmholtzCarrier`, `ReedBeatingCarrier`, `apply_physics_sculpt`)
  - `crates/ursula-engine/src/g2p.rs:20-50` (`PHONEMES` 42-phoneme IDs, `is_vowel_id`)
  - `crates/ursula-engine/src/bench.rs:150-240` (`estimate_flow2_macs`, `estimate_vocos_macs`)
  - `python/mel.py:29-108` (`MelSpectrogram48k` 48 kHz HTK Slaney log-Mel contract)
  - `python/train_vocos_v2_omni_echogram.py:1-15, 643, 845` (4-domain `VOXVOC02-OMNI-SUPER-v2` contract)
  - `studio/index.html:6196-6263, 6657-6681, 7696-7735` (discrete XY pad vs continuous Three.js `bilinearProfile`)
- **External 2024–2026 Priors:**
  - Apple Silicon AMX / `Accelerate.framework` `cblas_sgemm` outer-product architecture & dispatch thresholds (`corsix/amx`, `amx-rs`, Apple Silicon FP32 GEMM benchmarks 2024–2026)
  - Streaming iSTFT / ConvNeXt vocoders: *Vocos* (Siuzdak, ICLR 2024), *StreamingVocos* / *WaveNeXt* (2025), *DLL-APNet* (`arXiv:2509.13667`, `~15 ms` causal amp+phase iSTFT), *CosyVoice 2/3* (`arXiv:2412.10117`, `arXiv:2505.17589`)
  - Zero-shot SVC & flow-matching morphing: *Vevo2* (`arXiv:2508.16332`), *TechSinger* (2025), *DAFMSVC* (2025/2026), *Seed-VC* / *HQ-SVC*
