# Moonshot Blueprint (Protocol, Pitch Verifier, Archive/Codec & Vocoder Quality): `ursula-opensing`

> **Architect:** Wave B Moonshot Architect 2 (`M5–M8` + Wave C Parallel Implementation DAG)
> **Scope:** Pitch verifier (`M5`), zero-dep `.osing` archive/crypto/inflate core (`M6`), zero-alloc `.oscore` timeline/articulation/G2P (`M7`), backward-compatible `VOXVOC02`/`VOXVOC01` vocoder quality blueprint (`M8`), and conflict-free Wave C DAG.
> **Host Caveat:** All micro-benchmarks run with `rustc --edition 2021 -O` (`opt-level=3`, `core::hint::black_box`, `0` external crates) on **Apple M5 (`aarch64-apple-darwin`), macOS 27.0.1, `rustc 1.96.0`** alongside concurrent Wave B load (explaining elevated p99 tail spikes on short runs). Target-triple measurements gate shipping.
> **Standalone Benches:** `/tmp/moonshot-ursula-opensing-benches/arch2/{m5_pitch_bench.rs,m5_fast_bench.rs,m6_archive_bench.rs,m6_sha2_hw_bench.rs,m7_oscore_bench.rs}`.
> **Repo Hygiene:** Zero edits made to `ursula` source files.

---

## Summary of Crystallized Wild Bets (`M5–M8`)

| Bet | Subsystem | Incumbent / Baseline | Measured Result (min / p50 / p99) | Speedup / Gain | Verdict |
| --- | --- | --- | --- | --- | --- |
| **M5** | Singing Pitch Verifier (`C2`–`C6`, `SNR=15dB`) | OpenSing `autocorr` (`fmin=110 Hz`, misses bass); `YIN-time` `68.0 ms` (20fr) / `355.6 ms` (60fr) | `MPM-FFT-packed4k`: **`0.979 / 2.013 / 167.095 ms`** (20fr), **`4.484 / 7.388 / 151.640 ms`** (60fr); STAT err **`0.44c` p50 / `2.97c` p99** (`bass <110Hz`: `1.98c` / `2.97c`), **`0/25` octave errors** | **33.8×–48.1×** vs `YIN-time`; `<5c` error & `<10ms` budget met; bass `60 Hz` floor | **CRYSTALLIZED** |
| **M6** | Zero-Dep `.osing` Archive Core (`440 LOC`: SHA-256 + CRC32 + RFC 1951 Inflate + ZIP) | OpenSing Python `zipfile`: `62.69 ms` subprocess / `0.897 ms` in-proc; scalar CRC32 `371.5 ms`; scalar SHA-256 `609.1 ms` (32 MiB) | ZIP parse: **`0.001 / 0.002 ms`**; RFC 1951 inflate (`BTYPE=2` dyn Huff, 41 KB JSON): **`0.104 / 0.417 ms`**; CRC32 slice-by-8 (32 MiB): **`24.55 / 72.23 ms`**; `aarch64` SHA2 HW (32 MiB): **`15.68 / 48.79 ms`** (`2.00 GiB/s` min); **NIST CAVP 9/9 PASS**, **Python cross-verify PASS**, **neg-sec 4/4 PASS** | **448×** ZIP header parse vs in-proc; **7.88× min** CRC32; **25.4× min** SHA-256; **0 crates** | **CRYSTALLIZED** |
| **M7** | Zero-Alloc `.oscore` Parser + `articulationMs` + EN/JA/SV G2P | Python `pyyaml` + `cmudict` (`GPL-3.0`, ~3.4 MB) + frame-rate-coupled timing | 4-track / 25-note / 73-span / 1094-fr EN+JA+SV+derived: cold **`5.75 / 10.17 / 22.79 µs`** (`0.0102 ms` p50), warm arena **`5.29 / 5.46 / 9.29 µs`** (`0.0055 ms` p50); **gapless/zero-overlap PASS** | **98×–182×** below `1.0 ms` budget; **0 GPL deps** | **CRYSTALLIZED** |
| **M8** | Vocoder Quality Contract (`VOXVOC02` / `VOXVOC01` ext, Phase 2 Offline) | `n_harmonics=16` (`U = S / (|S|+1e-6)` unit-phasor leakage blowup above `16·f0`, ZCR **2.6–3.1×** ref) | Spec-only (no 40-min training job run): backward-compatible `VOXVOC02` header + carrier coverage mask + wrapped-phase STFT loss + `alpha` target + `22/29` routing + `refine_steps` explicit policy + `pcm16/pcm24/f32` WAV | Fixes root-cause HF phasiness & base-22 regression without breaking existing `.bin` assets | **PENDING (Phase 2)** |

---

## Wild Bets (Phase 3 Spec — Template #5)

### Bet M5: Zero-Alloc Real-Packed Wiener-Khinchin `MPM-FFT` Singing Pitch Verifier
- **Target Bottleneck:** OpenSing `verify.py` hardcodes `fmin = 110.0 Hz` (misses baritone/bass voices `C2`–`A2`: `65.4–110 Hz`, e.g., `custom_anyone` MIDI 46) and relies on NumPy/SciPy. Naive pure-Rust time-domain `YIN` (`O(W·τ)`) takes **`68.0 ms` p50 (20 fr) / `355.6 ms` p50 (60 fr)** on 5 s @ 48 kHz mono, exceeding the `<10 ms` real-time verifier budget by **6.8×–35.6×**.
- **The Wild Bet:** Implement zero-allocation **McLeod Pitch Method (MPM / NSDF)** using a **single-pair real-packed 4096-pt Wiener-Khinchin FFT** (`z[n] = a[n] + i·b[n]` recovers both `A[k]` and `B[k]` from **1 forward FFT**, then `conj(A)·B` + **1 inverse FFT** yields exact linear cross-correlation `r_ab[τ]` for `τ ∈ [0, τ_max+1]`, paired with an `O(N)` energy prefix sum). Reuse Ursula's existing radix-2 `FftPlan` from `crates/ursula-engine/src/vocos.rs` — **0 external crates**. Search `fmin = 60.0 Hz` (`C2`) to `fmax = 1200.0 Hz` (`D6`), pick the first positive-lobe peak `>= 0.93 · max_peak`, and apply 3-point parabolic interpolation.
- **Expected Gain:** `<5 cents` error across `C2`–`C6` (including `<110 Hz` bass), `0%` octave-error rate, and `<10 ms` wall time on a 5 s 48 kHz mono buffer (`>30×` faster than time-domain YIN).
- **Host vs. Target Risk:** Preallocated `ZeroAllocPitch` scratch buffer is `~100 KiB` (fits comfortably inside L2 on Apple M5 and modern x86_64; for `#![no_std]`/embedded targets, replace `Vec` with fixed stack/static slices). Concurrent host scheduling caused p99 spikes (`151–167 ms`) despite tight `min/p50` (`0.98/2.01 ms`).
- **Falsification Test:**
  ```bash
  cd /tmp/moonshot-ursula-opensing-benches/arch2
  rustc --edition 2021 -O m5_pitch_bench.rs -o m5_pitch_bench && ./m5_pitch_bench
  rustc --edition 2021 -O m5_fast_bench.rs -o m5_fast_bench && ./m5_fast_bench
  ```
- **Measured Results (C2 `65.4 Hz` .. C6 `1046.5 Hz`, 25 notes, `SNR = 15 dB`, 10 harmonics):**
  - **Initial comparison (`m5_pitch_bench`, `n=15`):**
    | Method | STAT err p50 / p99 | Bass `<110 Hz` p50 / p99 | Oct Err | Miss | 5 s 20fr wall min/p50/p99 (ms) |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | `YIN-time` | `0.66c` / `6.05c` | `2.05c` / `6.05c` | `0/25` | `0` | `43.448 / 68.018 / 132.674` |
    | `MPM-time` | `0.49c` / `4.23c` | `1.07c` / `4.23c` | `0/25` | `0` | `38.825 / 70.848 / 234.234` |
    | `FFT-autocorr` (naive) | `0.53c` / `1199.92c` | `2.72c` / `6.33c` | **`1/25 (4.0%)`** | `0` | `1.988 / 4.852 / 32.373` |
    | `YIN-FFT` (alloc) | `0.66c` / `6.05c` | `2.05c` / `6.05c` | `0/25` | `0` | `5.896 / 11.456 / 47.886` |
    | `MPM-FFT` (alloc) | `0.49c` / `4.23c` | `1.07c` / `4.23c` | `0/25` | `0` | `6.664 / 14.136 / 50.867` |
  - **Zero-alloc real-packed 4096-pt follow-up (`m5_fast_bench`, `n=25`, `w_max=1536`, `tau_max=800`):**
    | Method | STAT p50 / p99 (bass) | VIB 5-hop (`±35c@5.5Hz`) p50 / p99 (bass) | Oct | 5 s 20fr min/p50/p99 (ms) | 5 s 60fr min/p50/p99 (ms) |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | **`MPM-FFT-packed4k`** | **`0.44c` / `2.97c`** (`1.98c` / `2.97c`) | `6.65c` / `9.04c` (`4.85c` / `6.65c`) | **`0/25`** | **`0.979 / 2.013 / 167.095`** | **`4.484 / 7.388 / 151.640`** |
    | `YIN-FFT-packed4k` | `0.79c` / `4.03c` (`2.32c` / `4.03c`) | `6.37c` / `7.38c` (`4.20c` / `5.55c`) | `0/25` | `1.421 / 3.696 / 199.524` | `3.126 / 8.561 / 125.598` |
  - **Note on vibrato fixture (`VIB5h`):** Over `0.25 s` (`middle 50%` of `0.5 s` note), `5.5 Hz` vibrato spans `1.375` cycles, so the *analytical* mean of `35·sin(2π·5.5·t)` itself is non-zero (`~5–7 cents`) — `MPM-FFT-packed4k` tracks it cleanly with `0/25` octave errors. In `verify.rs`, average across full-cycle windows or report both median `f0_hz` and `f0_iqr_cents` alongside `cents_error`.
- **Kill Criterion:** Discard if `p99` stationary error `>= 5.0 cents`, octave-error rate `> 0%` on `C2`–`C6` `SNR=15dB`, OR `p50` 5 s 20-frame wall time `>= 10.0 ms`.
- **Verdict:** **CRYSTALLIZED** (`MPM-FFT-packed4k` beats every threshold; `FFT-autocorr` and time-domain `YIN`/`MPM` moved to `GRAVEYARD_PROTOCOL.md`).

---

### Bet M6: 440-LOC Zero-Dep Archive Core (`SHA-256` HW/Scalar + `CRC32 slice-by-8` + `RFC 1951 Inflate` + `ZIP_STORED` Zero-Copy)
- **Target Bottleneck:** Reference OpenSing `pack+validate` spawns Python `zipfile` (`62.69 ms` p50 subprocess / `0.897 ms` p50 in-proc). Adding `zip` + `flate2` + `crc32fast` + `sha2` crates pulls `~25+` transitive crates, violating `BASELINE.md`'s **hard `0` external runtime crate floor**. On 32 MiB `.osing` archives (`model/acoustic.bin` + `model/vocoder.bin`), naive scalar byte-table CRC32 (`371.55 ms` p50) and scalar SHA-256 (`609.14 ms` p50) dominate full integrity validation (`~1.02 s` p50).
- **The Wild Bet:** Ship a **440-LOC pure zero-dep archive core** (`crates/ursula-engine/src/osing.rs`):
  1. **Zero-copy `ZIP` parser (`59 LOC`):** EOCD + central-directory + local-header slicing directly over `&[u8]` (`mmap`-ready for `ZIP_STORED` `.bin` models), enforcing `_is_safe_relpath`, canonical `out_dir` containment, duplicate-name rejection, and strict bounds checking.
  2. **Compact `RFC 1951` Inflate (`213 LOC`):** Complete raw DEFLATE decoder supporting `BTYPE=0` (stored), `BTYPE=1` (fixed Huffman), and `BTYPE=2` (dynamic Huffman) with canonical tree oversubscription check, `LEN`/`NLEN` validation, back-reference bounds checks, and **hard `max_out` zip-bomb expansion cap** — **0 external crates**. Writer emits `ZIP_STORED` for `.bin`/binary assets (zero-copy!) and `ZIP_STORED` or verified deflate for JSON members.
  3. **IEEE 802.3 `CRC32 slice-by-8` (`61 LOC`):** 8×256-entry `const` lookup table computed at compile time (`8 KiB` `.rodata`), eliminating `crc32fast`.
  4. **Dual-path FIPS 180-4 `SHA-256` (`107 LOC` scalar + `~65 LOC` `core::arch::aarch64` `sha2`):** Runtime-dispatched via `std::arch::is_aarch64_feature_detected!("sha2")` on `aarch64` (portable scalar fallback everywhere else; optional `x86_64` `sha` dispatch later) — **0 external crates**.
- **Expected Gain:** `0` external crates, `< 0.5 ms` total validation on metadata-only `.osing` (`>120×` vs OpenSing subprocess), `< 50 ms` min full cryptographic validation of a 32 MiB `.osing` (`>12×–25×` faster than scalar Rust).
- **Host vs. Target Risk:** Security-critical crypto/decompression! Mandatory gates before shipping: (a) full NIST CAVP SHA-256 vectors + differential test vs Python `hashlib.sha256` (OpenSSL), (b) `RFC 1951` stored/fixed/dynamic Huffman corpus + Python `zipfile` cross-verify + zip-bomb/truncated/corrupt-CRC negative tests + fuzzing in Wave C `oracle_suite/`, (c) `unsafe` restricted solely to `#[target_feature(enable = "sha2")]` intrinsics behind runtime feature detection with documented `// SAFETY:` invariants.
- **Falsification Test:**
  ```bash
  cd /tmp/moonshot-ursula-opensing-benches/arch2
  rustc --edition 2021 -O m6_archive_bench.rs -o m6_archive_bench && ./m6_archive_bench fixture_32mb.osing
  rustc --edition 2021 -O m6_sha2_hw_bench.rs -o m6_sha2_hw_bench && ./m6_sha2_hw_bench
  ```
- **Measured Results (32.00 MiB `fixture_32mb.osing` created by Python `zipfile`, `33,557,290 B` total, `g2p/en.json` `BTYPE=2` dynamic Huffman `41,403 B -> 1,642 B`):**
  - **Correctness:** NIST CAVP SHA-256 **`PASS (9/9)`** (empty, `"abc"`, 448-bit, 55/56/63/64/65-byte boundaries, 1M `'a'`); `aarch64` SHA2 HW **`PASS (5/5)`**; IEEE CRC32 **`0xCBF43926` PASS** (byte + slice-by-8); Python `zipfile` cross-verify **`PASS` (`4` deflated members, `SHA256SUMS` exact `4/4`)**; Negative security tests **`PASS (4/4)`** (empty fixed block, bomb cap, truncated dynamic, truncated zip).
  - **Performance (`n=12` archive, `n=20` SHA2-HW):**
    | Stage (32 MiB `.osing`) | min (ms) | p50 (ms) | p99 (ms) | Throughput (min / p50) |
    | --- | ---: | ---: | ---: | ---: |
    | ZIP parse (EOCD + CD + LH) | **`0.001`** | **`0.002`** | `7.443` | zero-copy slice |
    | RFC 1951 inflate (4 JSON members, 41 KB dyn Huff) | **`0.104`** | **`0.417`** | `35.500` | — |
    | CRC32 byte-table (baseline) | `193.373` | `371.547` | `630.364` | `165 / 86 MiB/s` |
    | **CRC32 slice-by-8** | **`24.552`** | **`72.228`** | `206.555` | **`1.27 / 0.43 GiB/s`** (**7.88× min**) |
    | SHA-256 pure-Rust scalar | `398.570` | `609.136` | `1312.451` | `80 / 53 MiB/s` |
    | **SHA-256 `core::arch::aarch64` HW** | **`15.681`** | **`48.789`** | `262.829` | **`2.00 / 0.64 GiB/s`** (**25.4× min**) |
    | **Full validate (combined est. `s8 + hw`)** | **`~40.3 ms`** | **`~121.4 ms`** | — | **~19× min faster than scalar `777.6 ms`** |
  - **Measured LOC:** SHA-256 scalar `107 LOC` (+ `~65 LOC` HW), CRC32 `61 LOC`, RFC 1951 inflate `213 LOC`, ZIP parser `59 LOC` = **`440 LOC` core** (`0` crates, fits well under `~350–500 LOC` feasibility bound; `miniz_oxide` exemption is **NOT** needed).
- **Kill Criterion:** Any failure on NIST CAVP vectors, Python `zipfile` dynamic-Huffman fixtures, or negative security tests; OR RFC 1951 inflate exceeding `600 LOC` without passing fuzzing/corpus checks (fallback: Gate 2 1-crate `miniz_oxide` exemption).
- **Verdict:** **CRYSTALLIZED** (clean-room `0`-crate core verified feasible and fast; `CRC32 byte-table` and `SHA-256 scalar-only` fast-path logged in `GRAVEYARD_PROTOCOL.md`).

---

### Bet M7: Arena-Reused Zero-Dep `.oscore` Timeline + `articulationMs` Precedence + EN/JA/SV G2P
- **Target Bottleneck:** Reference OpenSing requires `pyyaml` + GPL-3.0 `cmudict` (`~3.4 MB` raw text) + Python timeline expansion, and suffers from silent frame-rate mismatch when `articulation` tables from 44.1 kHz / 512 hop (`11.61 ms/fr`) banks are reused at 48 kHz / 240 hop (`5.00 ms/fr`, `2.322×` scale factor).
- **The Wild Bet:** Implement a zero-dependency line/flow `.oscore` YAML/JSON parser (`crates/ursula-engine/src/oscore.rs`) + reusable `ArenaScratch` timeline planner enforcing:
  1. **`articulationMs` precedence:** Millisecond-denominated `articulationMs` takes strict precedence over frame-denominated `articulation`; fallback scales by `(refHopSize / refSampleRate) / (targetHop / targetSr)` (defaulting ref to `44100/512`).
  2. **Exact OpenSing v0.2.0 articulation:** Vowel-on-beat pre-roll, breath insertion in rests `>0.28 s` (`BREATH_FRAMES`), continuation lyrics (`-`, `+`, `—`, `ー`), geminate `っ` hold, `joined`/`initial`/`final` consonant fitting dropping earliest consonants first, and **strict gapless/zero-overlap invariant**.
  3. **Clean-room EN/JA/SV G2P (zero GPL `cmudict`):** Reuse `ursula-engine/src/g2p.rs` (475 EN match arms + LTS rules), port MIT OpenSing `g2p_ja` (katakana→hiragana, digraphs, small tsu, long-vowel collapse, kanji warning), port Ursula's internal `SWEDISH_WORD_MAP` (27 entries from `studio/ursula_server.py`), plus optional `.osing` `g2p/{en,ja,sv}.json` override dicts.
  4. **Hardened parser catches:** **Quote-aware `#` comment stripping** (bug caught in falsification bench: naive `split('#')` truncates sharp pitches like `"F#4"`!), structured JSON errors on malformed YAML (no raw panic), empty `track.notes` guard, `derive_from` cycle detection, and `beats_per_bar = num * (4.0 / den)` for `3/4` and `6/8`.
- **Expected Gain:** `< 1.0 ms` cold parse+plan on a multi-track EN/JA/SV `.oscore`, `0` external crates, `0` GPL dependencies, exact cross-frame-rate timing parity.
- **Host vs. Target Risk:** Low. Static `&'static str` tables + borrowed note slices keep allocations near zero; full `.oscore` parser in Wave C must also handle dict-form notes (`{beat, dur, pitch, lyric, phonemes}`), inline `{attrs}` objects, `score_features [9, T]`, and arbitrary UTF-8 lyric keys.
- **Falsification Test:**
  ```bash
  cd /tmp/moonshot-ursula-opensing-benches/arch2
  rustc --edition 2021 -O m7_oscore_bench.rs -o m7_oscore_bench && ./m7_oscore_bench
  ```
- **Measured Results (4 tracks: `lead` EN, `ja_verse` JA w/ `っ` & `F#4`, `sv_bridge` SV w/ `snälla`, `double_l` derived; `n=200` runs):**
  - **Gapless/zero-overlap invariant:** **`PASS`** (`tracks=4`, `total_spans_ms=73 == total_spans_fr=73`, `max_frames=1094`).
  - **Cold parse+plan (fresh `Vec` allocs):** **`min = 5.75 µs` | `p50 = 10.17 µs` (`0.0102 ms`) | `p99 = 22.79 µs`** (**98× below `1.0 ms` target!**).
  - **Warm parse+plan (`ArenaScratch` reuse):** **`min = 5.29 µs` | `p50 = 5.46 µs` (`0.0055 ms`) | `p99 = 9.29 µs`** (**182× below `1.0 ms` target!**).
- **Kill Criterion:** Cold parse+plan `p50 >= 1.0 ms`, any gap/overlap in emitted phoneme spans, or any GPL `cmudict` dependency introduced.
- **Verdict:** **CRYSTALLIZED** (`0.0102 ms` cold p50, quote-aware `#` bug already caught and fixed).

---

### Bet M8: Vocoder Quality Blueprint — Backward-Compatible `VOXVOC02` / `VOXVOC01` Contract (Phase 2 Offline Training)
- **Target Bottleneck (Root Cause Found in Source):**
  - In `crates/ursula-engine/src/vocos.rs:473–509` and `python/train_vocos_48k.py:489–515`, `CarrierGen` generates only **`n_harmonics = 16`** harmonics and computes **`U = S / (|S| + 1e-6)`**.
  - For low/mid pitches (`C2 = 65.4 Hz` → ceiling `1.05 kHz`; `A3 = 220 Hz` → ceiling `3.52 kHz`; `E4 = 330 Hz` → ceiling `5.28 kHz`; `A4 = 440 Hz` → ceiling `7.04 kHz`), **every STFT bin above `16·f0` contains only Hann window sidelobe leakage (`~1e-3..1e-5`)**, which dwarfs `eps = 1e-6` and gets amplified to **unit magnitude `|U_harm| ≈ 1.0`**. That injects incoherent metallic phase noise into upper harmonic bands — directly explaining the measured **2.6–3.1× ZCR blowup** vs Ref Synth reference (`chiffon`: `1257→3854 Hz`, `flannel`: `1564→3986 Hz`, `organdy`: `2134→4323 Hz`) and phasey timbre reported in `REA_ORACLE_SPEC.md §4.3`.
  - Meanwhile, `studio/ursula_server.py:627–630` silently routes ALL singers through `ursula_flow2_29.bin` (regressing base-22 voices: `mel_l1_e2e 0.8437→0.8816`, `hf_mel_l1 0.7432→0.7748`) and defaults `refine_steps=0` while CLI `main.rs` defaults `refine_steps=8` (and wrongly documents `--refine-sigma` default `0.20` while runtime uses `0.08`).
- **The Wild Bet (No 40-min Training Job Executed in Wave B — Exact Minimal Contract Only):**
  1. **Backward-Compatible Binary Header (`VOXVOC01` + `VOXVOC02` flags):**
     - Keep the **exact 64-byte little-endian layout `<8s14I`** (`n_mels, dim, hidden_dim, n_blocks, dw_kernel, embed_kernel, n_fft, hop_length, sample_rate, n_harmonics, in_channels, head_out_dim, flags, reserved`).
     - **`VOXVOC01` (`flags == 0`, existing `models/ursula_vocos_48k.bin`):** Loads and synthesizes **100% unchanged** (`n_harmonics = 16`, exact parity with `v0.2.0`).
     - **`VOXVOC02` (accepted by both `b"VOXVOC02"` magic OR `b"VOXVOC01"` with `flags != 0`):**
       - `n_harmonics`: **adaptive up to `256`** (`min(n_harmonics_cap, floor(22000.0 / f0_hz))`, with `n_harmonics` header field storing the cap, e.g., `256` — guarantees full-band harmonic coverage all the way down to `C2 = 65.4 Hz` where `22000/65.4 = 336`, capped at `256` = `16.7 kHz`!).
       - `flags` bitmask (documented in both `vocos.rs` and `train_vocos_48k.py`):
         - `BIT 0 (0x01) = FLAG_CARRIER_COVERAGE_MASK`: Enforce smooth raised-cosine harmonic ceiling mask `c(k, f0)` fading to `0.0` over `[f_cov - 500 Hz, f_cov]` where `f_cov = min(22000.0, n_harm_eff * f0_hz)` AND **energy-gated phasor normalization**:
           `U_harm[k] = S_harm[k] / (|S_harm[k]| + eps_gate) * mask_cov[k]`
           (zeroing unit-phasor leakage blowup where carrier energy is absent; blend residual `w_n` to `1.0` smoothly when `mask_cov == 0` so high un-covered frequencies receive clean noise rather than blown-up sidelobes!).
         - `BIT 1 (0x02) = FLAG_HARMONIC_ROLLOFF_SQRT`: Keep `1/sqrt(h)` default when unset; allow band-limited soft rolloff when trained with `VOXVOC02`.
         - `BIT 2 (0x04) = FLAG_NOISE_RESIDUAL_WEIGHT`: Normalize `w_h = sqrt(alpha * mask_cov)`, `w_n = sqrt(1 - alpha * mask_cov)` (exact power conservation `w_h^2 + w_n^2 = 1`).
       - `reserved`: Pack `u16` `carrier_eps_log10` (default `0` → `1e-4`, eliminates `1e-6` sidelobe blowup) + `u16` `f_fade_hz` (default `0` → `500 Hz`). Zero header growth, zero weight-layout change!
  2. **Phase 2 Offline Training Loss Contract (`python/train_vocos_48k.py`):**
     - **Adaptive `CarrierGen(num_harmonics=256)`** computing exact `f64` cumulative phase on CPU (bit-exact with Rust `generate_harmonic_carrier`) with `FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT`.
     - **Complex + Wrapped-Phase STFT Loss:** Add `L_cplx = λ_c * (||Re(S_hat) - Re(S)||_1 + ||Im(S_hat) - Im(S)||_1)` (multi-scale `[256, 512, 1024, 2048]`) + **instantaneous-frequency / wrapped-phase loss** `L_phase = λ_p * mean(W_mag * (1 - cos(Δφ_hat - Δφ)))` weighted by normalized log-magnitude `W_mag` so silent bins don't inject gradient noise.
     - **Reference Harmonicity `alpha` Supervision:** Extract frame-band aperiodicity/harmonicity proxy `alpha_ref ∈ [0, 1]` from ground-truth voiced singing STFT (comb-filter / harmonic-to-residual ratio per band) and add `L_alpha = λ_a * BCEWithLogits(mix_logit, alpha_ref)` on voiced frames (`uv_frame == 1`), stopping the discriminator from exploiting phasey `mix_logit` drift!
     - Keep existing `45 * Mel-L1 + 15 * MR-STFT + 2.0 * FM(MPD+MRD) + 1.0 * HingeAdv(MPD+MRD)`.
  3. **Phase 1 Immediate Policy Fixes (Zero Retraining Required!):**
     - **Studio `22/29` Model Routing (`studio/ursula_server.py`):** Singers `0..=21` → `ursula_flow2_22.bin`; singers `22..=28` → `ursula_flow2_29.bin` (unless explicit override), fixing the documented base-22 regression (`oracle_suite` flips `studio_defaults_to_29_for_all` from WARN to FAIL once landed).
     - **Explicit `refine_steps` & `refine_sigma` Policy:** Reconcile `print_usage()` + `Flow2Params::default()` doc comments from `0.20` → **`0.08`** (matching actual runtime), and emit `refine_steps` and `refine_sigma` explicitly in all `--json` / Studio responses (`verify --json --quality` echoes metadata). Set Studio default to `0` (`fast draft`) with explicit UI/CLI preset `8` (`refined`), documented identically across CLI & Studio.
     - **24-bit PCM & IEEE f32 WAV Export (`crates/ursula-engine/src/wav.rs`):** Add `--format pcm16|pcm24|f32` (default `pcm16` for 100% backward compatibility) + RIFF/WAVE reader supporting `pcm16`, `pcm24`, and `ieee_f32` for `verify`.
- **Expected Gain:** Eliminates `>16·f0` unit-phasor leakage blowup (targeting ZCR ratio `0.85–1.15×` vs reference, instead of `2.6–3.1×`), restores base-22 acoustic parity via automatic routing, and removes silent `refine_steps`/`refine_sigma` drift.
- **Host vs. Target Risk:** Increasing `n_harmonics` `16 → 256` raises `generate_harmonic_carrier` scalar sin() cost on bass notes (`C2`: 16× more `sin()` calls per sample). **Mitigation:** Architect 1's SIMD/angle-recurrence oscillator (`sin(h·φ) = 2·cos(φ)·sin((h-1)·φ) - sin((h-2)·φ)`) eliminates `sin()` calls inside the harmonic loop (1 `sin/cos` per sample instead of up to 256!).
- **Falsification Test (Phase 2 offline, NOT run in Wave B):**
  - Train `VOXVOC02` checkpoint on the identical 65% human / 35% Ref Synth split + 6 held-out clips; compare Rust vs PyTorch FP16 parity (`waveform MAE <= 1e-4`), ZCR ratio (`0.85–1.15×`), matched HNR by band, and AB listening test.
- **Kill Criterion:** Reject `VOXVOC02` checkpoint if FP16 Rust/PyTorch parity `mel_mae > 1e-3`, held-out ZCR ratio fails to drop below `1.5×` reference, OR `VOXVOC01` legacy regression occurs (`mel_mae > 1e-4`).
- **Verdict:** **PENDING (Phase 2 offline training contract locked; Phase 1 routing/doc/WAV items enter Wave C directly).**

---

## Wave C Parallel Implementation DAG (Zero Merge Conflicts!)

Every Wave C artisan owns a **disjoint file set**. Track 1 (compute kernels from Architect 1's `M1–M4`) and Track 2 (protocol/archive/G2P/verifier from `M5–M7` + `M8` Phase 1) run **100% in parallel** before a single thin **Integration Artisan** wires `lib.rs` + `main.rs`.

```mermaid
flowchart LR
    subgraph WaveC_P1["Wave C Phase 1 (Fully Parallel — Disjoint Files)"]
        A1["Artisan A1: Compute Kernels<br/>(nn.rs, f16.rs, flow2.rs)"]
        A2["Artisan A2: Vocos Fast + VOXVOC02 Header<br/>(vocos.rs)"]
        A3["Artisan A3: JSON + .osing Archive Core (M6)<br/>(json.rs, osing.rs)"]
        A4["Artisan A4: .oscore + Articulation + Expression (M7)<br/>(oscore.rs, expression.rs)"]
        A5["Artisan A5: G2P EN/JA/SV + Formant DSP<br/>(g2p.rs, synth_dsp.rs)"]
        A6["Artisan A6: WAV 16/24/f32 + MPM-FFT Verify (M5)<br/>(wav.rs, verify.rs)"]
        A7["Artisan A7: Studio 22/29 Routing + Docs<br/>(studio/ursula_server.py)"]
    end

    subgraph WaveC_P2["Wave C Phase 2 (Thin Wiring)"]
        INT["Integration Artisan<br/>(lib.rs, main.rs)"]
    end

    subgraph WaveC_P3["Wave C Phase 3 (Adversarial Expansion)"]
        ORC["Oracle Suite Artisan<br/>(oracle_suite/run_oracle.py)"]
    end

    A1 --> INT
    A2 --> INT
    A3 --> INT
    A4 --> INT
    A5 --> INT
    A6 --> INT
    A7 --> ORC
    INT --> ORC
```

### Exact File Ownership Matrix (Zero Overlap!)

| Artisan | Role | Exclusive File Ownership | Depends On | Key Deliverables |
| --- | --- | --- | --- | --- |
| **A1** | Compute Kernels (Architect 1 M1–M4) | `crates/ursula-engine/src/{nn.rs, f16.rs, flow2.rs}` | Gate 2 approval | Architect 1's winning SIMD/layout/mmap/flow bets; fix `Flow2Params::default()` doc (`0.20` → `0.08`) |
| **A2** | Vocos Runtime + `VOXVOC02` Header | `crates/ursula-engine/src/vocos.rs` | Gate 2 approval | Expose `pub(crate) struct FftPlan` (reused by `verify.rs`); accept `VOXVOC02` / `VOXVOC01` `flags` (`FLAG_CARRIER_COVERAGE_MASK`, `FLAG_NOISE_RESIDUAL_WEIGHT`) with 100% unchanged `VOXVOC01` (`flags==0`) path; integrate Architect 1's Vocos speedups |
| **A3** | JSON + Zero-Dep `.osing` Archive (**M6**) | `crates/ursula-engine/src/{json.rs, osing.rs}` *(new files)* | None | RFC 8259 JSON parser (depth cap) + sorted pretty writer; 440-LOC ZIP zero-copy reader + `ZIP_STORED` writer + RFC 1951 inflate (`max_out` bomb cap) + `CRC32 slice-by-8` + `SHA-256` (`aarch64` `sha2` HW + scalar fallback, NIST CAVP unit tests); `_is_safe_relpath`, canonical unpack containment, `SHA256SUMS.json`, `stats` parity |
| **A4** | `.oscore` + Articulation + Expression (**M7**) | `crates/ursula-engine/src/{oscore.rs, expression.rs}` *(new files)* | None (uses trait/fn signature for G2P bridged in A5/INT) | Quote-aware YAML subset + JSON `.oscore` loader (tuple + dict notes, `beats_per_bar`, `derive_from` cycle guard, empty-track guard, structured errors); `articulationMs` precedence + frame-rate scaling; `ArenaScratch` `plan_timeline`; `score_features [9, T]`; `expression.rs` (`scoop`, `vibrato`, `flip`, `deadpan`) |
| **A5** | Clean-Room EN/JA/SV G2P + Formant DSP | `crates/ursula-engine/src/{g2p.rs, synth_dsp.rs}` (`synth_dsp.rs` new) | None | Keep Ursula EN lexicon (zero GPL `cmudict`); add `g2p/{en,ja,sv}.json` override hook; port MIT `g2p_ja` (with kanji drop warning) + Ursula internal `SWEDISH_WORD_MAP`; OpenSing→42-phoneme bridge; pure-Rust `formant-dsp` 2-pole resonator fallback synth |
| **A6** | WAV 16/24/f32 + `MPM-FFT` Verifier (**M5**) | `crates/ursula-engine/src/{wav.rs, verify.rs}` (`verify.rs` new) | A2's `FftPlan` signature (or self-contained radix-2 helper if decoupled) | Extend `wav.rs` with `pcm24` + `f32` writer and RIFF/WAVE reader (`pcm16`/`pcm24`/`f32`); `verify.rs` implementing zero-alloc `MPM-FFT-packed4k` (`fmin=60 Hz`, `fmax=1200 Hz`, `<5c`, `<10ms`), OpenSing issue codes, derived-track `transpose`/`delay_ms`, and `--quality` Phase 0 metrics (ZCR, band HNR, spectral tilt, 7-band energy) |
| **A7** | Studio Routing & Metadata Policy | `studio/ursula_server.py` | None | Auto-route singers `0..=21` → `ursula_flow2_22.bin`, `22..=28` → `ursula_flow2_29.bin` (with explicit override); echo `refine_steps` & `refine_sigma` in responses |
| **INT** | Thin CLI & Lib Wiring | `crates/ursula-engine/src/{lib.rs, main.rs}` | A1–A6 | Declare new `pub mod` items; wire `pack`, `unpack`, `validate`, `render`, `verify`, `sing-take` (`--json`, exit `0/1`); preserve all 5 legacy subcommands + flag-based `sing --voice <v.osing>` dispatch; fix `print_usage()` `--refine-sigma` default (`0.20` → `0.08`) |
| **ORC** | Gate 3 Strict Oracle Expansion | `docs/moonshots/ursula-opensing/oracle_suite/run_oracle.py` | INT + A7 | Add real non-mocked checks from `REA_ORACLE_SPEC.md §5.4`: NIST CAVP SHA-256 + `hashlib` diff, dynamic-Huffman ZIP, zip-bomb cap, corrupt CRC, truncated ZIP, uppercase SHA-256 hex rejection, malformed YAML JSON error, non-UTF8 JSON, empty `track.notes`, `derive_from` cycle, bass `<110 Hz` (`C2`/`F2`/`G2`) verify, legacy `sing` + `--double-track` + `VOXFLOW1`/`VOXNSF01` checks, and flip `studio_defaults_to_29_for_all` to FAIL |

### Zero-Conflict Guarantee
- **Zero shared files** across A1–A7.
- A3, A4, A5, A6, and A7 can be written and unit-tested (`cargo test --lib` or standalone) immediately in parallel.
- Only `INT` touches `lib.rs` and `main.rs`, after A1–A6 land.
- **External dependency check:** `cargo tree --edges normal` remains strictly **`0` external crates** across all 8 artisans!
