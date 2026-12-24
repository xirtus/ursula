# DEEPREACH Brief: `ursula-opensing`

> **Scope:** Synthesize 4-quadrant priors to upgrade **Ursula** (`/Users/xmacbookm5/Projects/ursula`, pure zero-dep Rust 48 kHz `VOXFLOW2` + `VOXVOC01`) with **OpenSing** (`/tmp/opensing-inspect`, `https://github.com/JagTheHero/opensing` v0.2.0) packaging, `.oscore` authoring, vowel-on-beat timing, multi-language G2P, and closed-loop QA—while beating both baselines by 3x–12x+ on latency, RSS, cold start, and perceptual phase fidelity.

---

## 1. Academic & Hardware Priors

### 1.1 Phase-Aware Neural / HNM Vocoders & Losses
- **Vocos ([`arXiv:2306.00814`](https://arxiv.org/abs/2306.00814), Siuzdak 2023):** Frame-level ConvNeXt backbone predicting complex STFT coefficients into a single iSTFT; eliminates transposed-conv upsampling cost, but magnitude-heavy supervision produces "phasiness" when phase is weakly constrained.
- **APNet / APNet2 ([`arXiv:2305.07952`](https://arxiv.org/abs/2305.07952), Ai & Ling 2023; [`arXiv:2311.11545`](https://arxiv.org/abs/2311.11545), Du, Lu, Ai & Ling 2023):** Replaces raw wrapped-phase MSE (which explodes across `±π`) with **Parallel Estimation** + **Anti-Wrapping Phase Losses** using periodic cosine/anti-wrap metrics on:
  - **Instantaneous Phase (IP):** `f_aw(φ_hat - φ)`
  - **Group Delay (GD):** negative frequency derivative `-∂φ/∂ω` (enforces transient sharpness and intra-frame coherence)
  - **Instantaneous Frequency (IF) / Phase Time Difference:** `∂φ/∂t` (enforces inter-frame harmonic continuity).
- **BigVGAN v2 ([`arXiv:2206.04658`](https://arxiv.org/abs/2206.04658), Lee et al. 2023; NVIDIA v2 2024):** Periodic **Snake** activations + anti-aliased multi-periodicity (AMP) blocks + **multi-scale sub-band CQT discriminator** for high-band harmonic preservation; demonstrates fused kernels cut inference overhead while generalizing to bright singing.
- **SiFi-GAN ([`arXiv:2210.15533`](https://arxiv.org/abs/2210.15533), Yoneyama et al. 2022):** Source-Filter HiFi-GAN decoupling pitch-conditioned harmonic excitation from vocal-tract filtering; directly motivates scaling `VOXVOC01`'s harmonic bank above 16 partials so high F0/bright harmonics stay phase-locked rather than falling back to `U_noise`.
- **InstructSing ([`arXiv:2409.06330`](https://arxiv.org/abs/2409.06330), 2024):** Uses a differentiable Harmonic-plus-Noise (HNM) module to generate an instructive excitation signal before UNet/WaveNet refinement with MPD + MR-STFT discriminators, achieving fast 48 kHz SVS convergence.
- **GOLF ([`arXiv:2306.17252v3`](https://arxiv.org/abs/2306.17252v3), 2024) & PeriodWave ([`arXiv:2408.07547`](https://arxiv.org/abs/2408.07547) / ICLR 2025) & RFWave ([`arXiv:2403.05010`](https://arxiv.org/abs/2403.05010), 2024):** Differentiable glottal-flow + IIR filter (GOLF) natively reconstructs vocal phase without glitches; PeriodWave injects multi-period estimators into flow matching to disentangle periodicity; RFWave performs multi-band rectified flow over complex spectrograms for fast frame-level waveform reconstruction. *(Note: the earlier draft misattributed `arXiv:2508.14709` as SVS Vocos bandwidth extension; that paper is actually Guimarães et al., Aug 2025, IEEE ASRU speech enhancement via neural differentiable DSP vocoder refinement, so the unverified SVS bandwidth-extension claim has been removed.)*
- **Actionable Training Loss Upgrade for `VOXVOC01`:** Add magnitude-weighted complex STFT L1 + APNet2 anti-wrapping IP/GD/IF losses + multi-scale CQT discriminator alongside the existing `45 * Mel-L1 + 15 * MR-STFT` (`train_vocos_48k.py:1424-1427`), and expand `VOCOS_NUM_HARMONICS` from `16` (`train_vocos_48k.py:93`) to `48–64+` (or F0-adaptive up to 22 kHz) since `n_harmonics` is already a header field in `VOXVOC01`.

### 1.2 Fast Exact Harmonic Additive Synthesis & Apple Silicon NEON
- **Complex Phasor Recurrence (`z *= w`):** Replacing per-sample per-harmonic `(hf * phi).sin()` with a unit complex rotator `z_n = z_{n-1} * w` (where `w = exp(i * 2π * f0 / sr)`) turns `H` transcendental `sin()` calls per sample into `H` FMA pairs (`4–6` cycles vs `~25–40` cycles each). Renormalize `z *= (1.5 - 0.5*|z|^2)` once per hop (240 samples) to prevent amplitude drift while keeping phase exact.
- **Second-Order Chebyshev Recurrence:** `T_0(x)=1`, `T_1(x)=x=cos(θ)`, `T_k(x) = 2x·T_{k-1}(x) - T_{k-2}(x)` (and `U_k` for `sin(kθ) = sin(θ)·U_{k-1}(cos θ)`) computes ALL `H` harmonics from a **single** `(cos φ, sin φ)` base phasor! Pure FMA (`vfmaq_f32` / `vmlaq_f32` in ARM NEON `f32x4`) with zero table lookups, zero per-harmonic phase state, and exact Nyquist band-limiting via harmonic loop bound `H_max = min(n_harmonics, floor(22000 / f0))`.
- **NEON `f32x4` Vectorization on Apple M-series:** Process 4 consecutive samples (or 4 harmonics/channels) per register in `generate_harmonic_carrier`, `Linear::forward_frame_major`, `DepthwiseConv1d`, and `LayerNorm`. Using `#[cfg(target_arch = "aarch64")]` `std::arch::aarch64` intrinsics keeps **zero external crates** while unlocking ~3x–8x throughput over scalar auto-vec loops.

### 1.3 Fast Pure-Rust Pitch Trackers for Note-by-Note Verification (<5 cent error)
| Algorithm | Mechanism | ML Weights | Typical Singing Error | Failure Mode / Strength |
|---|---|---|---|---|
| **Raw Autocorrelation** (OpenSing `verify.py:16`) | Unnormalized FFT ACF peak, threshold `0.35`, `fmin=110 Hz` | None | 15–50+ cents (frequent octave errors) | Fails below A2, sub-harmonic splits on breathy/bright notes |
| **YIN** (de Cheveigné & Kawahara 2002) | CMNDF + absolute threshold + parabolic interp | None | ~2–5 cents on clean voiced frames | Fast, simple, zero-dep; slight octave dips on transitions |
| **pYIN** (Mauch & Dixon 2014) | Probabilistic CMNDF candidate distribution + Viterbi HMM | None | **<3 cents** (RPA >92% at 25¢) | Eliminates octave jumps across vibrato & consonant edges |
| **MPM / McLeod Pitch Method** (McLeod & Wyvill 2005) | Normalized Square Difference Function (NSDF) key maxima | None | **~1–4 cents** on sustained vowels | Best real-time purity/speed tradeoff; zero-alloc per frame |
| **CREPE** (Kim et al. 2018) / **RMVPE** (Wei et al. 2023) | CNN / deep bottleneck 360-bin pitch salience | 1–90 MB ONNX | <1–2 cents (robust in noise) | Overkill for dry studio stem QA; breaks zero-dep Rust goal |

- **Verdict for Ursula `verify`:** Implement zero-dep **MPM/NSDF + YIN-CMNDF** (optionally Viterbi-smoothed like pYIN) directly in Rust with `fmin=55 Hz` (A1) to `fmax=1200 Hz` (D6) and parabolic lag interpolation for **<5 cent** note-center accuracy on dry singing without ML weights.

### 1.4 Consonant-on-Beat Alignment & Duration Modeling
- **P-Center Theory (Morton, Marcus & Frankish, *Psychol. Rev.* 1976):** Listeners perceive a syllable's rhythmic beat at its **perceptual center** (near vowel onset / energy rise), NOT the acoustic onset of leading consonants.
- **OpenSing Vowel-on-Beat (`timeline.py:162-215`):** Places every syllable's vowel nucleus **exactly on the written beat**, pulling onset consonants into the preceding gap/coda window using singer-measured `articulation` parameters (`initial`, `final`, `joined`, `refFrames`, `speedExponent`, `pair`, `cluster`, `last`):
  - `speed(gap) = (min(gap, refFrames) / refFrames) ^ speedExponent`
  - `d_i = base_i * speed(gap) * exp(shrink)` (`shrink = pair` if 2 consonants, `cluster` if ≥3; last consonant scaled by `exp(last)`).
- **DiffSinger / OpenUtau / Vocaloid Prior:** Consonant pre-roll prevents rhythmic drag at >110 BPM and fixes slurred clusters; Japanese small `っ` (`ja_cl`) holds the *next* onset consonant (`GEMINATE_FRAMES`), and `ou`/`ei` collapse into sustained long vowels.

---

## 2. Forgotten & Misunderstood Systems

- **SMS / Spectral Modeling Synthesis (Serra & Smith 1990) & PARSHL (Smith & Serra 1987):** Cleanly separates audio into deterministic sinusoidal partials (phase-tracked) + stochastic residual (time-varying filtered noise). Validates fixing `VOXVOC01` to gate/mask harmonic phasors by actual bin energy (do NOT normalize window-leakage bins to unit magnitude!).
- **WORLD / D4C Aperiodicity (Morise 2016, "Definitive Decomposition Derived Dirt-Cheap"):** Estimates band-wise ratio between periodic and aperiodic energy at ultra-low cost. Gives Ursula a **zero-ML Harmonic-to-Noise Ratio (HNR)** & band-aperiodicity metric for `verify` and a training target for `VOXVOC01`'s `mix_logit` head.
- **Klatt Formant Synthesizer Tricks (Klatt 1980):** Cascade/parallel voicing, aspiration, and frication noise separation + spectral-tilt control—explains why bright SynthV/Suno presets with -20 dB sub-200 Hz energy sound "thin/tin-like" regardless of vocoder sample rate.
- **Demoscene / Tracker Fixed-Point Phase Accumulators (`u32` wrap):** Storing phase as `u32` (`inc = round(f0 * 2^32 / sr)`) wraps modulo `2π` in a **single wrapping integer add** (eliminates `f64::rem_euclid(1.0)` completely!). Upper bits index a tiny quarter-wave LUT or Chebyshev seed.
- **Harmonic Table / Split-Radix Real FFT:** Real-valued STFT/iSTFT via packed `N/2`-point complex FFT runs **~2x faster** than running full radix-2 complex `N`-point FFT with zeroed imaginary lanes (`vocos.rs:193-199`).
- **DOOM WAD / Quake PK3 / SF2 Zero-Copy Stored Archives:** OpenSing already writes `.onnx`/`.bin`/`.safetensors` as `ZIP_STORED` (`archive.py:13,70`). Parsing the ZIP Central Directory directly in Rust (~100 lines, zero decompression for stored assets!) and `mmap`-ing model bytes directly gives **<1 ms cold start** and eliminates OpenSing's full-archive temp-dir disk extraction (`render.py:100-103`) AND Ursula's `fs::read` + eager FP16→FP32 doubling (`f16.rs:125-145`).

---

## 3. Unlabeled Bleeding-Edge Repos & License Hygiene (2025–2026)

### 3.1 Licensing Hazard: PyPI `cmudict` (GPL-3.0) vs Raw CMUdict (BSD-2-Clause)
- **Critical Finding:** OpenSing (`pyproject.toml:18`, `src/opensing/g2p.py:12`) imports PyPI `cmudict>=1.0` (`prosegrinder/cmudict`), whose **Python wrapper is GPL-3.0-or-later**!
- **License-Clean Replacement:** The **raw CMU Pronouncing Dictionary data** (`cmudict.dict`) is **BSD-2-Clause**. Ursula MUST parse/pack a compiled compact binary/DAWG lexicon directly from the raw BSD-2-Clause data (with attribution)—never vendor the GPL wrapper.
- **License-Clean Multilingual G2P Ecosystem:**
  - **English:** Raw **CMUdict** (BSD-2-Clause) or **hexgrad/misaki** (Apache-2.0 G2P engine for Kokoro) + Ursula's rule-based LTS fallback.
  - **Japanese:** Complete kana→phoneme table (Hiragana/Katakana digraphs + `っ`/`ー`/`ん`, clean MIT/clean-room rule table like `opensing/g2p.py:21-60`; note OpenSing itself is **MIT**, `pyproject.toml:12`) + optional **UniDic/MeCab** (BSD) if kanji is later added.
  - **Swedish:** **NST Swedish pronunciation lexicon** (CC0 / public domain Nordic Language Technology corpus) compiled into a compact prefix/hash table to replace the 27-word `SWEDISH_WORD_MAP` hack (`ursula_server.py:59-87`).
  - **Avoid:** `espeak-ng` (GPL-3.0).

### 3.2 Adjacent Rust / SVS Ecosystem (2025–2026)
- **OpenSing (`JagTheHero/opensing` v0.2.0, MIT):** Clean open `.osing` (ZIP+SHA256+`ZIP_STORED`) and `.oscore` (YAML/JSON) spec, `articulation` timing, 9-ch `score_feats`, and CLI agent-native `--json` UX. Weak on Python runtime overhead, GPL `cmudict` dependency, naive ACF verifier, and large ONNX models.
- **OpenUtau / DiffSinger ONNX ecosystem:** Mature MIT C# phonemizers and ONNX acoustic/variance exports; demonstrates multi-language G2P plugin boundaries and per-note expression curves.
- **Pure-Rust ML Runtimes (`candle`, `burn`, `tract`) vs Zero-Dep NEON:** Adding `candle`/`burn`/`tract` pulls 80–200+ transitive crates and balloons stripped binary size by 5–25 MB. Staying **zero-dep** in `ursula-engine` with custom `aarch64` NEON `f32x4` GEMM/Conv/LayerNorm/Chebyshev kernels + optional mmap FP16 weights preserves **<500 KB** binary size and **0 transitive crates**.

---

## 4. Inherent Bottleneck Map (Exact Code-Level Findings)

### 4.1 Ursula (`xirtus/ursula`)

| # | Severity | Exact Location | Bottleneck / Defect | Impact |
|---|---|---|---|---|
| U1 | **P0** | `crates/ursula-engine/src/vocos.rs:998` | Per-sample, per-harmonic `(hf * phi).sin()` + `f64::rem_euclid(1.0)` inside inner loop (`vocos.rs:992-999`). | `768k` `sin()`/s at 16 harmonics (`3M+` at 64 harmonics). |
| U2 | **P0** | `python/train_vocos_48k.py:93,1424-1427` | Magnitude-only loss (`45*Mel-L1 + 15*MR-STFT`) + locked `n_harmonics=16`. High-band (>16th harmonic) relies on `U_noise` & weak MPD supervision. | ZCR **2.6–3.1x** reference on bright/soprano copy-synth at identical spectral envelope (`TOP_NOTCH_QUALITY_PLAN.md:72-79`). |
| U3 | **P0** | `crates/ursula-engine/src/vocos.rs:473-507` | `stft_unit_phasor_frame_major` divides every bin by `|S| + 1e-6`, amplifying window leakage bins to unit phasor magnitude. | Assigns arbitrary/noisy phase to empty inter-harmonic & high-band bins. |
| U4 | **P0** | `studio/ursula_server.py:630` | Prefers regressed `ursula_flow2_29.bin` over `ursula_flow2_22.bin` (`active = m29 if m29 is not None else m22`) for ALL voices. Report `models/ursula_flow2_29_report.json` proves base-22 regressed: `base_mel_l1` `0.7498→0.7638`, `mel_l1_e2e` `0.8437→0.8816`, `hf_mel_l1` `0.7432→0.7748`, `f0_cents_mae` `44.88→45.34`, `uv_acc` `96.49→96.27%`. | Every legacy 22-voice render in Studio silently uses worse weights. |
| U5 | **P1** | `studio/ursula_server.py:330,353,377,396,812` | Studio presets & API default `refine_steps=0` while Rust CLI defaults to `8` (`flow2.rs:180`, `main.rs:344`). No listening gate exists; probe shows `0→8` raised centroid & lowered HNR. | Divergent CLI vs Studio sound with no objective gate. |
| U6 | **P1** | `crates/ursula-engine/src/vocos.rs:627-679`, `flow2.rs:321-359` | Naive scalar `Linear::forward_frame_major` (no NEON/SIMD/AMX tiling) and naive `O(T^2)` scalar attention with per-score `exp()`. | Leaves 3x–10x CPU speed on the table on Apple Silicon. |
| U7 | **P1** | `crates/ursula-engine/src/vocos.rs:568,193-199`, `flow2.rs:1100` | Hot-loop heap churn: `DepthwiseConv1d` reallocates & transposes `w_kc` on every call; `eval_refiner` allocates per RK2 substep; `rfft_into` uses full complex FFT on real input (2x wasted work). | Redundant allocations + cache thrashing + 2x FFT cost. |
| U8 | **P1** | `crates/ursula-engine/src/f16.rs:125-145` | `fs::read` + eager FP16→FP32 widening doubles memory (~32 MB disk → ~64 MB+ weight RSS) on every CLI invocation; Studio spawns a fresh subprocess per request (`ursula_server.py:884,1045`). | Slow per-request cold start + avoidable RSS doubling. |
| U9 | **P1** | `crates/ursula-engine/src/flow2.rs:1244-1290` | Flat `CONS_TARGET_S = 0.08` placed *inside* written note start (shifts vowel P-center late); no singer-specific `articulation` cluster scaling. | Rhythmic drag and uneven consonant clusters vs OpenSing. |
| U10 | **P1** | `crates/ursula-engine/src/g2p.rs:1-1022` & `main.rs` | English-only 475-match-arm hardcoded lexicon; Swedish is a 27-word Python dict (`ursula_server.py:59-87`); zero Japanese; no `.oscore`/`.osing`/multi-track/`verify` QA CLI. | Cannot consume OpenSing artifacts or self-verify pitch/HNR/ZCR. |

### 4.2 OpenSing (`/tmp/opensing-inspect` v0.2.0)

| # | Severity | Exact Location | Bottleneck / Defect | Impact |
|---|---|---|---|---|
| O1 | **P0** | `pyproject.toml:18`, `src/opensing/g2p.py:12` | Runtime dependency on PyPI `cmudict>=1.0` (**GPL-3.0-or-later** wrapper). | Copyleft license contamination if shipped in permissive/commercial builds. |
| O2 | **P1** | `src/opensing/archive.py:100-140`, `render.py:97-105` | Every `render` re-hashes 100% of archive bytes (SHA-256) AND calls `zf.extractall(tmp_dir)` to disk before loading ONNX, defeating its own `ZIP_STORED` optimization. | Seconds of cold-start I/O & doubled disk footprint on every render. |
| O3 | **P1** | `src/opensing/synth_onnx.py:29-31,72-84` | Heavy Python + NumPy + SciPy + `onnxruntime` stack, 3 separate ONNX sessions (`variance`, `acoustic`, `vocoder`), 0.5 GB GPU arena penalty per window size change. | Hundreds of ms–seconds cold start, hundreds of MB RSS. |
| O4 | **P1** | `src/opensing/verify.py:16-43` | Naive FFT autocorrelation (`peak >= 0.35`, `fmin=110 Hz`, no CMNDF/NSDF, no HMM) with zero HNR/ZCR/band-tilt checks. | Drops low baritone/bass notes, misses octave flips & phasey timbre. |
| O5 | **P2** | `src/opensing/timeline.py:265-292` | 9-channel `score_feats` (`rel_pos`, normalized `base`, `step-base`, note `rel_pos`, `log_dur`, `dp`, `dn`, phrase start/end exp decay) differs from `VOXFLOW2`'s 11-channel scalars (`flow2.rs:1022-1091`). | Requires explicit adapter mapping when driving `VOXFLOW2` from `.oscore`. |

---

## 5. High-Leverage Synthesis Targets for Wave B (Kintsugi Bets)

1. **Zero-Copy `.osing` Reader + mmap FP16 Engine:** Custom ~120-line ZIP Central Directory parser directly mmap-ing `ZIP_STORED` models (`<1 ms` cold start, `0` temp-dir extraction, optional on-the-fly FP16→NEON dot product).
2. **Chebyshev + Fixed-Point `u32` Carrier + Real Split-Radix iSTFT:** Replace `768k/s` `sin()` + `rem_euclid` + complex FFT with single base phasor + NEON `f32x4` Chebyshev recurrence + packed `N/2` real FFT (target **5x–20x** carrier/STFT speedup).
3. **NEON `f32x4` Scratch-Free Inference Kernels:** Preallocated arena buffers + transposed-once `w_kc` + tiled 4×4/4×8 `f32x4` GEMM/Conv/LayerNorm in zero-dep Rust (target **3x–8x** RTF drop).
4. **Native `.oscore` + Vowel-on-Beat Timeline + License-Clean EN/JA/SV G2P:** Port OpenSing's MIT `timeline.py` P-center alignment + `expression.py` scoops/vibrato/flips + kana table, paired with raw BSD-2 CMUdict & CC0 NST Swedish compiled compact tables.
5. **Closed-Loop `ursula verify` (MPM/YIN + D4C-HNR + ZCR + Tilt):** Zero-ML pure-Rust QA gate (<5 cent error, 55–1200 Hz) + model-routing fix (`ursula_flow2_22.bin` for IDs `0..21`, `29.bin` only for `22..28` until retrained).
6. **Vocoder v2 Training Spec (Offline Python):** Upgrade `VOXVOC01` to `n_harmonics = 48–64`, magnitude-gated harmonic phasors (fixing U3), and APNet2 anti-wrapping IP/GD/IF + complex STFT + CQT discriminator losses to eliminate the 2.6–3.1x ZCR "tinny" artifact.
