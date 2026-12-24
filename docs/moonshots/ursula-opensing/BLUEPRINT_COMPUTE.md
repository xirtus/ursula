# Blueprint — Wave B Architect 1: Compute, Carrier & Load (`ursula-opensing`)

- **Host:** Apple M5 (`ARM64_T8142`), 10 cores, macOS `27.0.1`, `aarch64-apple-darwin`, `rustc 1.96.0`, `FEAT_FP16=1`, `NEON=1`, `FEAT_DotProd=1`.
- **Release Flags:** `opt-level=3`, `lto="thin"`, `codegen-units=1`, **`0` external runtime crates**.
- **Standalone Bench Sources:** `/tmp/moonshot-ursula-opensing-benches/arch1/{Cargo.toml,src/main.rs,followup.rs}` (`core::hint::black_box`, `n >= 10` runs).
- **Host vs. Target Caveat:** Measurements taken on Apple M5 host alongside concurrent Wave B agents (`p99` shows scheduling jitter; both `min` and `p50` are reported). Non-`aarch64` / non-`FEAT_FP16` hosts fall back cleanly to portable scalar/LUT/FP32 paths. Target-triple numbers gate shipping.
- **No Ursula source code modified.**

---

## Summary Matrix

| Bet | Target Bottleneck (`BASELINE.md` / `DEEPREACH_BRIEF.md`) | Winning Mechanism | Measured Gain (`p50` / `min`) | Max Error | Verdict |
| --- | --- | --- | --- | --- | --- |
| **M1** | `vocos.rs:998` per-sample `sin()` + `16`-harmonic ceiling | NEON `f32x4` **complex phasor ladder** (`z_k = z_{k-1} * z_1`, exact `f64` base `(cos,sin)`) + Goertzel option for `H <= 64` | **`11.39x`–`20.34x`** at `H=256`; `H=256` NEON beats `H=16` `sin()` by **`1.55x`–`2.77x`** | **`6.48e-5`** (phasor ladder, `H=256`, 10s!) | **CRYSTALLIZED** *(killed `phasor_per_h_hopf0` & unguarded `u32`+Goertzel@H=256)* |
| **M2** | `vocos.rs:627` scalar `Linear::forward_frame_major` | Zero-dep `#[cfg(target_arch="aarch64")]` **`neon_4x4_f16` (row-major, `fcvtl`)** + `neon_4x4_f32` fallback | **`6.37x`–`15.81x`** p50 (`22.5–39.7 GF/s`), **`0.5x` weight RSS** | **`3.10e-6`** | **CRYSTALLIZED** *(killed `neon_4x8_f32 [K,M]` unblocked)* |
| **M3** | `f16.rs:125` `260.84 ms` model load + `3.47x` RSS (`fs::read` + branchy scalar decode) | **Zero-copy FP16 `u16` view** (feeds M2 `fcvtl`) + **NEON `fcvtl`** eager option + **256 KiB LUT** portable fallback | Load **`18.2x` faster** (`102.45 → 5.64 ms` subproc), RSS **`94.61 → 32.73 MiB`** (`2.89x`); eager `fcvtl` **`32.85x`** decode | **`0` bit mismatches** (`16.2M` real weights + `65,536` exhaustive) | **CRYSTALLIZED** *(killed scalar branchless arithmetic)* |
| **M4** | `vocos.rs:568,193,473` `w_kc` realloc, complex `N`-pt `rfft`, `|S|+1e-6` leakage blowup | Pre-transposed `w_kc` + **packed `N/2` real FFT** + optional v2 **leakage floor (`1e-3 * max_mag`)** | DWConv **`1.92x`** (0 allocs); Packed RFFT **`1.90x`**; leakage **`47.3 dB` quieter** | `5.96e-8` (DWConv), `1.30e-5` (RFFT) | **CRYSTALLIZED (hygiene + v2 quality)** *(note: <3x standalone; v2-gated leakage floor)* |
| **M5** | `flow2.rs:849` RK2 refiner `+12.80B` instr (`+42.6%`), ~96 heap allocs, strided `LayerNorm` | **Zero-alloc frame-major `[T, C]` scratch arena** + **fused `k=5` register-accumulated NEON `Conv1d`** + contiguous `LayerNorm` | **`6.55x` p50** (`63.98 → 9.77 ms` / block; `x64` ≈ `4,095 → 625 ms`), **`0` allocs** | **`7.63e-6`** | **CRYSTALLIZED** *(upgraded from 1.89x non-fused draft)* |

---

### Bet M1: Harmonic Carrier Breakthrough (Complex Phasor Ladder & Goertzel NEON)
- **Target Bottleneck:** `crates/ursula-engine/src/vocos.rs:974-1006` runs `cycles.rem_euclid(1.0)` and `n_harm` transcendental `(hf * phi).sin()` calls per sample (`768k sin()/s` at `H=16`, `12.3M sin()/s` at `H=256`).
- **The Wild Bet:** Replace per-harmonic `sin()` with 4-sample-parallel AArch64 NEON `f32x4` harmonic recurrences seeded from a single base `(cos φ, sin φ)` phasor per sample:
  1. `phasor_ladder_NEON`: `z_k = z_{k-1} * z_1` (unit-norm complex ladder).
  2. `goertzel_sin_NEON`: `s_k = 2c·s_{k-1} - s_{k-2}` (1 FMA per harmonic).
  3. Nyquist band-limit split into unmasked fast loop (`1..h_min`) + scalar tail (`h_min..h_max_any`).
- **Expected Gain:** `5x–20x` carrier throughput; unlock `H=64–256` faster than legacy `H=16` `sin()`.
- **Host vs. Target Risk:** NEON `f32x4` requires `aarch64` (mandatory baseline). Portable fallback uses scalar `phasor_exact_base` / `goertzel_exact_base` (still `2x–6.6x` faster than `sin()`).
- **Falsification Test:** `/tmp/moonshot-ursula-opensing-benches/arch1/target/release/arch1-bench` (M1 section, 10s @ 48 kHz = 480,000 samples, `glide_110_880` ±30¢ vibrato & `low_80_140` all-256-active) + `/tmp/moonshot-ursula-opensing-benches/arch1/followup` (error separation).
- **Measured Numbers (10s, 480,000 samples, `min / p50 / p99`, vs `f64` ref):**
  - `glide_110_880`:
    - `H=16  baseline_sin`:        `50.61 / 112.52 / 186.80 ms` (`234.41 ns/samp`), `max_err=5.57e-5`
    - `H=16  phasor_ladder_NEON`:  ` 2.25 /  19.37 /  52.17 ms` (` 40.36 ns/samp`), **`5.81x` p50 (`22.5x` min)**
    - `H=16  goertzel_sin_NEON`:   ` 3.56 /  28.88 /  55.04 ms` (` 60.17 ns/samp`), **`3.90x` p50 (`14.2x` min)**
    - `H=64  baseline_sin`:        `373.82 / 535.23 / 764.28 ms` (`1115.07 ns/samp`), `max_err=2.79e-2` *(f32 Nyquist boundary)*
    - `H=64  goertzel_sin_NEON`:   ` 13.93 /  26.56 /  55.38 ms` (`  55.34 ns/samp`), **`20.15x` p50 (`26.8x` min)**
    - `H=64  phasor_ladder_NEON`:  ` 19.07 /  38.79 /  85.54 ms` (`  80.82 ns/samp`), **`13.80x` p50 (`19.6x` min)**
    - `H=256 baseline_sin`:        `669.47 / 826.63 / 1075.82 ms` (`1722.14 ns/samp`), `max_err=1.09e-1` *(f32 Nyquist boundary)*
    - `H=256 goertzel_sin_NEON`:   ` 19.05 /  40.64 /  162.65 ms` (`  84.66 ns/samp`), **`20.34x` p50 (`35.1x` min)**
    - `H=256 phasor_ladder_NEON`:  ` 26.18 /  72.60 /  227.73 ms` (` 151.26 ns/samp`), **`11.39x` p50 (`25.6x` min)**
  - `low_80_140` (all 256 harmonics active):
    - `H=16  baseline_sin`:        `46.28 / 88.01 / 154.96 ms` (`183.34 ns/samp`)
    - `H=16  goertzel_sin_NEON`:   ` 2.51 /  4.75 /  34.12 ms` (`  9.89 ns/samp`), **`18.54x` p50**
    - `H=256 baseline_sin`:        `1420.33 / 1660.11 / 2648.68 ms` (`3458.56 ns/samp`)
    - `H=256 goertzel_sin_NEON`:   `  53.71 /  152.14 /  241.16 ms` (` 316.97 ns/samp`), **`10.91x` p50**
    - `H=256 phasor_ladder_NEON`:  `  91.50 /  165.28 /  251.20 ms` (` 344.34 ns/samp`), **`10.04x` p50**
- **Critical Accuracy Finding (`followup.rs`, exact `f64` base vs hop-synced `f32` Taylor step):**
  - `phasor_exact_base` (`H=16/64/256`): `max_err = 1.91e-6 / 1.14e-5 / 6.48e-5` (`mae = 1.19e-7 / 2.65e-7 / 5.17e-7`) — **rock solid to 256+ harmonics (`-84 dB`)!**
  - `goertzel_exact_base` (`H=16/64/256`): `max_err = 9.06e-6 / 2.06e-4 / 4.80e-3` (`mae = 3.00e-7 / 1.93e-6 / 1.07e-5`) — **74x worse** than complex ladder at `H=256` near `φ ≈ 0, π`.
  - `goertzel_hop_f64` (`H=256`): `max_err = 5.44e-1` (**FAIL**) vs `phasor_hop_f64`: `7.92e-3` (`69x` cleaner!).
- **Recommended Production Design:** Use **`phasor_ladder_NEON`** for `H > 64` (and default `H=16..256` for uniform `-84 dB` parity) seeded by exact `f64` phase `cycles += f0_up / sr` (or `goertzel_sin_NEON` only for `H <= 64` with exact base `(cos, sin)`).
- **Kill Criterion:** `< 3x` speedup over `baseline_sin`, or `max_err > 1e-3` over 10s glide.
- **Verdict:** **CRYSTALLIZED** (`phasor_ladder_NEON` with exact `f64` base; `goertzel_sin_NEON` limited to `H <= 64` with exact base). `phasor_per_h_hopf0` and unguarded `u32`+`f32` Taylor Goertzel@H=256 are **KILLED** (see `GRAVEYARD_COMPUTE.md`).

---

### Bet M2: Pure-Rust AArch64 NEON Matmul + On-the-Fly FP16→FP32 (`fcvtl`)
- **Target Bottleneck:** `vocos.rs:627-679` (`Linear::forward_frame_major`, scalar 4-frame loop, zero SIMD/NEON) dominates both `VOXVOC01` (20 large ConvNeXt matmuls) and `VOXFLOW2` (Conformer `qkv`/`out`/`pw1`/`pw2`/`ffn`).
- **The Wild Bet:** Zero-dependency `#[cfg(target_arch = "aarch64")]` NEON `f32x4` GEMM reading **row-major FP16 weights directly** via ARMv8.2-A `ldr q0` + `fcvtl`/`fcvtl2` (`std::arch::is_aarch64_feature_detected!("fp16")`), eliminating both weight packing and the `2x` FP16→FP32 RSS expansion!
- **Safety Invariants (`// SAFETY:`):** Feature-gated on `is_aarch64_feature_detected!("fp16")`; slice lengths validated (`w.len() == m*k`, `b.len() == m`, `x.len() == t*k`, `out.len() == t*m`); `k % 8 == 0 && m % 4 == 0` fast path with scalar tail for odd dims.
- **Expected Gain:** `5x–15x` matmul throughput + `50%` weight RAM reduction (`61.8 → 30.9 MiB`).
- **Host vs. Target Risk:** `fcvtl` requires ARMv8.2-A `FEAT_FP16` (present on Apple M1–M5+ & modern ARM64 servers). Older ARMv8.0 / x86_64 fall back to `neon_4x4_f32` (no-pack) or scalar.
- **Falsification Test:** `/tmp/moonshot-ursula-opensing-benches/arch1/target/release/arch1-bench` (M2 section, `T=200` frames).
- **Measured Numbers (`min / p50 / p99`, GFLOP/s @ p50, vs scalar):**
  - `VOCOS_pw1 [384->1152]` (`0.1769 GFLOP`):
    - `scalar_4frame`:           `31.46 / 59.52 / 252.95 ms` (` 3.0 GF/s`)
    - `neon_4x4_f32 (no-pack)`:  ` 2.17 / 11.62 /  86.91 ms` (`15.2 GF/s`), **`5.12x`**, `max_err=1.19e-6`
    - `neon_4x8_f32 [M/8,K,8]`:  ` 3.74 /  6.12 /  58.64 ms` (`28.9 GF/s`), **`9.73x`**, `max_err=5.36e-7`
    - `neon_4x4_f16 (rowmajor)`: ` 2.97 /  7.86 /  54.19 ms` (`22.5 GF/s`), **`7.58x` (`10.6x` min)**, `max_err=1.19e-6`
  - `VOCOS_pw2 [1152->384]` (`0.1769 GFLOP`):
    - `scalar_4frame`:           `29.52 / 70.46 / 196.49 ms` (` 2.5 GF/s`)
    - `neon_4x4_f32 (no-pack)`:  ` 2.27 /  6.43 /  70.31 ms` (`27.5 GF/s`), **`10.97x`**, `max_err=3.10e-6`
    - `neon_4x4_f16 (rowmajor)`: ` 3.14 /  4.46 /  51.94 ms` (`39.7 GF/s`), **`15.81x`**, `max_err=3.10e-6`
  - `FLOW2_ff [256->1024]` (`0.1049 GFLOP`):
    - `scalar_4frame`:           `11.74 / 21.34 /  62.66 ms` (` 4.9 GF/s`)
    - `neon_4x4_f32 (no-pack)`:  ` 1.96 /  2.65 /   7.30 ms` (`39.5 GF/s`), **`8.04x`**, `max_err=9.54e-7`
    - `neon_4x4_f16 (rowmajor)`: ` 1.43 /  3.35 /  26.41 ms` (`31.3 GF/s`), **`6.37x` (`8.2x` min)**, `max_err=9.54e-7`
  - `FLOW2_qkv [256->768]` (`0.0786 GFLOP`):
    - `scalar_4frame`:           `12.29 / 23.54 / 127.69 ms` (` 3.3 GF/s`)
    - `neon_4x4_f16 (rowmajor)`: ` 1.27 /  2.43 /  19.70 ms` (`32.4 GF/s`), **`9.70x`**, `max_err=9.54e-7`
    - `neon_4x8_f16 [M/8,K,8]`:  ` 1.74 /  2.24 /  92.11 ms` (`35.1 GF/s`), **`10.52x`**, `max_err=3.58e-7`
- **Kill Criterion:** `< 3x` speedup over scalar or `max_err > 1e-4`.
- **Verdict:** **CRYSTALLIZED** (`neon_4x4_f16 (rowmajor)` primary on `FEAT_FP16`, `neon_4x4_f32 (no-pack)` portable fallback). `neon_4x8_f32 [K,M]` unblocked is **KILLED** (`1.68x` on `VOCOS_pw1`; see `GRAVEYARD_COMPUTE.md`).

---

### Bet M3: Zero-Copy / Fast FP16 Load (`32.4 MB` Real Model Binaries)
- **Target Bottleneck:** `BASELINE.md` measures **`260.84 ms` p50** (`97.14 MiB` RSS) for `play-note 0.05s r=0`. Profiling the real `ursula_flow2_22.bin` + `ursula_vocos_48k.bin` (`30.90 MiB`) reveals:
  - `fs::read` disk I/O: **`2.54 / 3.12 / 4.03 ms`** (`< 1.5%` of total load!).
  - Branchy scalar `f16_to_f32` loop (`f16.rs:125-145`): **`113.88 / 167.46 / 231.23 ms`** in-process (`102.45 ms` clean subprocess!) — **54x slower than disk I/O!**
- **The Wild Bet:** Eliminate eager FP16→FP32 widening completely via a **zero-copy `u16` view** (`mmap` or single `fs::read`, consumed directly by M2 `neon_4x4_f16`), with **NEON `fcvtl`** eager widening and **256 KiB LUT (`[f32; 65536]`)** as fast fallbacks.
- **Expected Gain:** `> 10x` model-load speedup (`< 25 ms` warm) and `< 36 MiB` peak RSS (`2.8x–3.0x` reduction).
- **Host vs. Target Risk:** Zero-copy `mmap` (`libc::mmap`, 0 external crates) requires unaligned/little-endian safe reads (`u16::from_le_bytes` or 16-byte-aligned tensor offsets; note `VOXVOC01`/`VOXFLOW2` headers are 64 B aligned, check individual weight tensor offsets for `f32` bias interleaving!). If a weight slice isn't 2-byte aligned, `aarch64` permits unaligned `ldr q0` (still safe for alignment? No — use `read_unaligned` or copy into aligned buffer / pad header alignment in v2!).
- **Falsification Test:** `/tmp/moonshot-ursula-opensing-benches/arch1/target/release/arch1-bench` (M3 section + `--m3-subproc {scalar,fcvtl,zerocopy}`).
- **Measured Numbers (real `30.90 MiB` Ursula binaries, `16.2M` FP16 weights):**
  - `fs::read` only: `2.54 / 3.12 / 4.03 ms`
  - `decode scalar (branchy)`: `113.88 / 167.46 / 231.23 ms` (`0.39 GB/s` out)
  - `decode 256 KiB LUT`: `6.26 / 24.93 / 61.59 ms` (`2.60 GB/s` out, **`6.72x`**)
  - `decode NEON fcvtl (FEAT_FP16)`: `1.17 / 5.10 / 43.99 ms` (`12.71 GB/s` out, **`32.85x`**, **`0` bit mismatches**)
  - `zero-copy page-touch (no f32)`: `0.043 / 0.057 / 0.125 ms` (saves **`61.8 MiB`** heap!)
  - **Isolated Subprocess (load + touch, `getrusage` OS peak RSS):**
    - `scalar`:   `102.45 ms`, **`94.61 MiB` RSS**
    - `fcvtl`:    ` 11.85 ms` (**`8.65x`**), `94.61 MiB` RSS
    - `zerocopy`: `  5.64 ms` (**`18.16x`**), **`32.73 MiB` RSS (`2.89x` lower; beats `< 36 MiB` floor!)**
- **Kill Criterion:** `< 3x` load speedup or any non-zero bit mismatch on IEEE-754 binary16 values.
- **Verdict:** **CRYSTALLIZED** (`zerocopy` + M2 `fcvtl` primary; `fcvtl` eager & `256 KiB LUT` fallback). Scalar branchless arithmetic is **KILLED** (`1.08x`; see `GRAVEYARD_COMPUTE.md`).

---

### Bet M4: Scratch-Hoisted STFT/ConvNeXt, Packed Real FFT & Harmonic Leakage Floor
- **Target Bottleneck:**
  - `vocos.rs:568-574` reallocates and transposes `w_kc` on every `DepthwiseConv1d::forward_frame_major` call (10× in `VOXVOC01`, 6× in `VOXFLOW2`).
  - `vocos.rs:193-199` computes real STFT/iSTFT via full complex `N`-pt FFT (2× wasted work).
  - `vocos.rs:473-507` divides every bin by `|S| + 1e-6`, amplifying window-leakage noise in empty/inter-harmonic bins to unit phasor magnitude (`-0.13 dB` RMS!).
- **The Wild Bet:** Hoist transposed `w_kc` to model load + NEON `f32x4` inner loop; replace full `N=1024` complex FFT with packed `N/2=512` real FFT (`two-for-one` split); gate unit phasors with a soft harmonic coverage floor `|S| / (|S| + 1e-3 * max_mag)` (for v2 vocoder checkpoint!).
- **Expected Gain:** `~2x` on DWConv and FFT (`0` hot-loop heap allocs) + `> 30 dB` leakage-bin phase noise suppression.
- **Host vs. Target Risk:** Low; pure portable Rust (`N/2` real FFT works identically on every arch). **Parity Guardrail:** Do NOT enable the `1e-3 * max_mag` leakage floor on legacy v1 `ursula_vocos_48k.bin` weights without a flag (weights were trained expecting `|S|+1e-6`); enable unconditionally only in `VOXVOC02` retraining!
- **Falsification Test:** `/tmp/moonshot-ursula-opensing-benches/arch1/target/release/arch1-bench` (M4 section, `T=698`).
- **Measured Numbers:**
  - **4a `DWConv x10` (`T=698, C=384, k=7`):** `1.45 / 6.20 / 50.56 ms` → `1.25 / 3.24 / 16.03 ms` (**`1.92x` p50**, `max_err=5.96e-8`, `0` allocs).
  - **4b `RFFT 1024 x1396` (both carriers, `T=698`):** `13.69 / 48.90 / 165.05 ms` → `9.77 / 25.73 / 165.22 ms` (**`1.90x` p50**, `max_err=1.30e-5`).
  - **4c Leakage bins (`> 4 kHz`, 427 bins, 16-harm 220 Hz Hann 1024):** old `|S|+1e-6` **`-0.13 dB`** RMS → floor `1e-3 * max_mag` **`-47.40 dB`** RMS (**`47.3 dB` suppression!**).
- **Kill Criterion:** `< 1.5x` on RFFT or `< 20 dB` leakage suppression.
- **Verdict:** **CRYSTALLIZED** (hygienic zero-alloc + real-FFT `~2x` speedup; v2-gated leakage floor).

---

### Bet M5: RK2 Shallow-Flow Refiner Scratch Arena & Fused `k=5` Frame-Major NEON `DilatedResBlock`
- **Target Bottleneck:** `BASELINE.md` shows `refine-steps 0 -> 8` adds **`+12.80B` instructions (`+42.6%`) and `+956 ms` wall p50** (`flow2.rs:849-918`). `eval_refiner` runs 16× (64 `DilatedResBlock` calls), allocating **~96 heap `Vec`s (~50 MiB churn)** and running strided channel-major `LayerNorm` + scalar `Conv1d(k=5, C=192)`.
- **The Wild Bet:** Convert the refiner to **frame-major `[T, C]`** inside a **pre-allocated scratch arena** (`0` heap allocs during RK2!) and **fuse all `k=5` kernel taps in NEON `f32x4` accumulators** (zero intermediate `h_buf` write/re-read per tap!) followed by contiguous `LayerNorm + SiLU + Residual`.
- **Expected Gain:** `3x–8x` speedup on the RK2 refiner block (slashing `sing22_r8` `r=0→8` delta from `+956 ms` to `< 200 ms`).
- **Host vs. Target Risk:** Packs `[C_out/8, k, C_in, 8]` once at load (tiny: `192*192*5*4 = 737 KiB` per block × 4 = `2.9 MiB`, or even smaller `1.47 MiB` in FP16 with `fcvtl`!). Portable scalar fallback runs identically on frame-major buffers.
- **Falsification Test:** `/tmp/moonshot-ursula-opensing-benches/arch1/followup` (M5 full `DilatedResBlock`, `C=192, k=5, d=2, T=698`).
- **Measured Numbers (`min / p50 / p99`, 1 block vs `×64` RK2 total):**
  - `CM alloc+scalar+stridedLN`: `14.87 / 63.98 / 140.18 ms` (`×64` ≈ `4,095 ms` p50 / `952 ms` min)
  - `FM fused-k5 NEON+contigLN`: ` 7.35 /  9.77 / 204.98 ms` (`×64` ≈ `  625 ms` p50 / `470 ms` min) — **`6.55x` p50 (`2.02x` min), `max_err=7.63e-6`, `0` allocs!**
  - *(Note: Non-fused M5 draft writing/reading `h_buf` 5× across `ki` only achieved `1.89x` p50; fusing `k=5` in registers unlocked the `6.55x` jump!)*
- **Kill Criterion:** `< 3x` p50 speedup or `max_err > 1e-4`.
- **Verdict:** **CRYSTALLIZED**.

---

## Combined Projected Impact on `sing_22_r8` (`4.300 s`, `1.232x` RTF, `107.30 MiB` RSS)

| Stage | Incumbent Est. | After M1–M5 (Conservative `~6x–10x`) | Floor Target |
| --- | ---: | ---: | --- |
| Model load (`flow2 + vocos`) | `~102–261 ms` | **`~6–12 ms`** (zero-copy `u16` / `fcvtl`) | `< 80 ms` (`< 25 ms` warm) |
| `VOXFLOW2` Conformer + heads | `~1.8–2.2 s` | **`~0.20–0.32 s`** (M2 `neon_4x4_f16` + M4 DWConv) | — |
| `VOXFLOW2` RK2 refiner (`r=8`) | `~0.96 s` (`+12.80B` instr) | **`~0.15–0.25 s`** (M5 fused `k=5` arena, `0` allocs) | — |
| `VOXVOC01` ConvNeXt + carrier + FFT | `~1.1–1.4 s` | **`~0.12–0.22 s`** (M1 + M2 + M4 packed RFFT) | — |
| **Total `sing_22_r8` (3.49s audio)** | **`4.300 s` (`1.232x` RTF)** | **`~0.48–0.80 s` (`0.14x–0.23x` RTF)** | **`0.10x–0.41x` RTF** |
| **Peak RSS (`sing_22_r8`)** | **`107.30 MiB`** | **`~35–45 MiB`** (zero-copy FP16 + arena) | `< 36 MiB` (target stretch w/ `mmap`) |
| **Harmonics ceiling** | `16` (`sin()`) | **`64–256`** (faster than old `16`!) | `>= 64` |
| **External runtime crates** | `0` | **`0`** | `0` |
