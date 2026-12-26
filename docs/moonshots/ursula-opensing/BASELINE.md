# Baseline: `ursula-engine` v0.2.0 (`5e62bc1`) + OpenSing `v0.2.0` (`6824f53`)

- **Ursula Commit:** `5e62bc1` (`crates/ursula-engine`, `ursula-engine v0.2.0`)
- **OpenSing Commit:** `6824f53` (`/tmp/opensing-inspect`, `opensing v0.2.0`, MIT)
- **Workload Commands (exact reproducible):**
  - Build: `CARGO_TARGET_DIR=/tmp/moonshot-ursula-opensing-base cargo build --release --manifest-path /Users/xmacbookm5/Projects/ursula/crates/ursula-engine/Cargo.toml`
  - Sing (`flow2_22`, `r=8`): `ursula-stripped sing models/ursula_flow2_22.bin models/ursula_vocos_48k.bin organdy "mid night sig nal wakes the bright stage" "69,72,76,74,72,71,69,69" sing_22_r8.wav --tempo 124 --breath 0.15 --tension 0.20 --clean-studio 1.0 --refine-steps 8`
  - Sing (`flow2_22`, `r=0`): same with `--refine-steps 0`
  - Sing (`flow2_29`, `r=8`): same with `models/ursula_flow2_29.bin`
  - Play-note (`2.5s`, `r=0` vs `r=8`): `ursula-stripped play-note models/ursula_flow2_22.bin models/ursula_vocos_48k.bin alto AA 69 2.5 pn_2p5_r{0,8}.wav --breath 0.18 --tension 0.10 --clean-studio 1.0 --refine-steps {0,8}`
  - CLI spawn (no model load): `ursula-stripped` (exits with usage)
  - OpenSing stdlib check: `PYTHONPATH=/tmp/opensing-inspect/src python3` calling `pack_voicebank` + `validate_voicebank` on `examples/demo-voice`
- **Environment:** Apple M5 (`ARM64_T8142`), 10 cores, 16 GiB RAM (`17,179,869,184` B), macOS `27.0.1` (`26A434`), Darwin `27.0.0`, target `aarch64-apple-darwin`, `rustc 1.96.0 (ac68faa20 2026-05-25)`, `cargo 1.96.0`, release profile `opt-level=3`, `lto="thin"`, `codegen-units=1`, Python `3.15.2` (Homebrew), `uv` present.
- **Host Measurement Caveat:** Measured on Apple M5 host alongside concurrent Wave A discovery load; `real_s` exhibits modest scheduling jitter (`user_s` and hardware `instructions retired` are reported alongside wall time for stability). Host numbers justify prototyping; target-triple numbers gate shipping.

---

## Core Baseline & Target Table

| Metric | Incumbent (Measured) | 3x–12x Floor | 1000x Moonshot | Measurement Method |
| --- | --- | --- | --- | --- |
| **CLI spawn / usage cold start** (no model load) | `5.70 ms` p50 / `6.90 ms` p99 (`4.88 ms` min, `n=10`) | `< 1.9 ms` p50 | `< 0.05 ms` (in-proc / daemon) | `subprocess.run` wall clock (`n=10`) |
| **Model-load + minimal synth** (`play-note 0.05s r=0`, 50 frames / `0.25s` WAV) | `260.84 ms` p50 / `274.53 ms` p99 (`239.37 ms` min, `420.41 ms` first cold, `2.54B` instr, `97.14 MiB` RSS) | `< 80 ms` p50 (`< 25 ms` warm) | `< 0.3 ms` warm (`mmap` zero-copy) | `/usr/bin/time -l` + `perf_counter` (`n=5`) |
| **Sing wall latency** (`flow2_22`, 8-note 124 BPM, `3.49s` / 698 fr, `r=8`) | `4.300 s` p50 / `5.559 s` p99 (`3.996 s` min, `4.182 s` first; `42.87B` instr) | `0.36–1.43 s` p50 (`3x–12x`) | `< 4.3 ms` (cached/incremental) / `< 50 ms` full neural | `/usr/bin/time -l` + `perf_counter` (`n=6`) |
| **Sing RTF** (`wall / audio_dur`, `flow2_22`, `r=8`) | `1.232x` p50 / `1.593x` p99 (`1.145x` min; reported internal `1.217x`) | `0.10x–0.41x` RTF | `< 0.005x` (AMX/ANE/Metal batch) / `< 0.02x` real-time stream | `wall_py_s / 3.49s` (`n=6`) |
| **Sing RTF** (`flow2_22`, `r=0`, base mel only) | `0.958x` p50 / `1.075x` p99 (`0.881x` min; `30.07B` instr) | `0.08x–0.32x` RTF | `< 0.005x` batch | `wall_py_s / 3.49s` (`n=5`) |
| **Sing RTF** (`flow2_29`, `r=8`, `3.39s` / 678 fr) | `1.283x` p50 / `1.454x` p99 (`1.189x` min; `41.52B` instr) | `0.11x–0.43x` RTF | `< 0.005x` batch | `wall_py_s / 3.39s` (`n=6`) |
| **Throughput** (frames/s, `flow2_22`, `r=8`, `698 fr`) | `162.3 fr/s` p50 (`0.81x` real-time @ 200 Hz frame rate) | `487–1,948 fr/s` | `> 100,000 fr/s` (ANE/GPU/SIMT) | `698 / wall_p50` |
| **Peak RSS** (`sing flow2_22 r=8`, `30.9 MiB` FP16 weights) | `107.30 MiB` p50 (`112,517,120` B) / `107.33 MiB` max; footprint `112.28 MiB` | `< 36 MiB` (`mmap` FP16/BF16 + arena) | `< 8 MiB` working set (streaming) | `/usr/bin/time -l` `maximum resident set size` |
| **Release compile time** (clean build) | `6.15 s` cargo (`6.24 s` real, `7.41 s` user, `0.44 s` sys) | `< 2.1 s` | `< 1.0 s` | `/usr/bin/time -p cargo build --release` |
| **Binary size** (release / stripped) | `750,848 B` (`733.3 KiB`) / **`642,592 B`** (`627.5 KiB`) | `< 215 KiB` stripped | `< 64 KiB` stripped (`no_std` core) | `stat -f '%z'` after `strip` |
| **Transitive external crates** | **`0`** (`1` total crate: `ursula-engine v0.2.0`) | `0` (maintain zero-dep invariant) | `0` (`#![no_std]` core DSP/math stretch target + thin OS shim) | `cargo tree --edges normal` / `--prefix none` |
| **Model weight footprint** (`flow2 + vocos`) | `32,406,144 B` (`30.90 MiB`, 22v) / `32,406,592 B` (`30.91 MiB`, 29v) | `< 10.8 MiB` (INT8/Q4) | `< 500 KB` per voice shell (shared core) | `stat -f '%z'` on `models/*.bin` |
| **OpenSing `pack+validate` cold start** (stdlib subset) | `62.69 ms` p50 (`51.32–88.69 ms`, `n=5`); `20.72 MiB` RSS; `925 B` `.osing` | `< 5.2 ms` (Rust CLI) | `< 0.06 ms` in-proc | `subprocess` + `/usr/bin/time -l` |
| **OpenSing `pack+validate` in-process** (stdlib) | `0.897 ms` p50 / `3.124 ms` p99 (`0.427 ms` min, `n=20`) | `< 0.30 ms` | `< 0.005 ms` zero-copy header check | `time.perf_counter` (`n=20`) |

> **Why Peak RSS is `3.47x` FP16 weight size:** `ursula-engine` reads `30.9 MiB` of FP16 binaries via `fs::read` and materializes unpacked `f32` weights (`~61.8 MiB`) alongside intermediate tensors (`~112.3 MiB` peak footprint).
> **README Claim vs Measured End-to-End RTF:** `README.md` cites `0.368x` RTF for `VOXVOC01` alone; end-to-end `VOXFLOW2 + VOXVOC01` (`r=8`) measures **`1.232x–1.283x` RTF** on Apple M5, consistent with `studio/ursula_ab_metrics.json` (`1.06x–1.25x` RTF).

---

## Detailed Benchmark Runs (`ursula-stripped`, Apple M5)

| Benchmark | Runs | First / Min (ms) | p50 (ms) | p99 (ms) | Max (ms) | `user_s` p50 | `sys_s` p50 | Instr p50 | Cycles p50 | Audio Dur / Frames | RTF p50 | RSS p50 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| CLI spawn (usage) | 10 | 4.88 / 4.88 | 5.70 | 6.90 | 6.93 | — | — | — | — | — | — | — |
| `play-note 0.05s r=0` | 5 | 239.37 / 239.37 | 260.84 | 274.53 | 274.78 | 0.220 | 0.010 | 2.54B | 0.78B | 0.25s / 50 | 1.043x | 97.14 |
| `sing flow2_22 r=8` | 6 | 4181.66 / 3996.18 | 4299.57 | 5559.14 | 5592.55 | 3.805 | 0.085 | 42.87B | 12.56B | 3.49s / 698 | 1.232x | 107.30 |
| `sing flow2_22 r=0` | 5 | 3761.03 / 3075.16 | 3343.53 | 3750.91 | 3761.03 | 2.810 | 0.080 | 30.07B | 9.39B | 3.49s / 698 | 0.958x | 107.06 |
| `sing flow2_29 r=8` | 6 | 4928.57 / 4031.36 | 4350.81 | 4927.56 | 4928.57 | 3.420 | 0.100 | 41.52B | 11.57B | 3.39s / 678 | 1.283x | 107.02 |
| `play-note 2.5s r=0` | 5 | 2496.40 / 2384.43 | 2516.34 | 3176.81 | 3185.18 | 2.030 | 0.060 | 22.75B | 6.85B | 2.70s / 540 | 0.932x | 103.02 |
| `play-note 2.5s r=8` | 5 | 3730.03 / 3652.04 | 3724.30 | 4425.26 | 4454.22 | 2.640 | 0.080 | 32.95B | 9.27B | 2.70s / 540 | 1.379x | 101.53 |

- **RK2 Shallow-Flow Cost (`refine-steps 0 -> 8`):**
  - `sing flow2_22` (698 frames): **`+12.80B` instructions (`+42.6%`)**, `+956 ms` wall p50 (`+28.6%`).
  - `play-note 2.5s` (540 frames): **`+10.20B` instructions (`+44.8%`)**, `+1,208 ms` wall p50 (`+48.0%`).
- **Derived Per-Frame Cost:**
  - `r=0` steady-state (698 fr vs 50 fr slope): `~42.5M` instr/frame (`~8.5B` instr/s needed for 1.0x real-time @ 200 Hz).
  - `r=8` steady-state (698 fr): `~61.4M` instr/frame (`~12.3B` instr/s needed for 1.0x real-time @ 200 Hz).

---

## Output Audio & Acoustic Quality Metrics (Pure-Python Stdlib Analyzer)

All renders output **48,000 Hz, 1-channel, 16-bit PCM WAV**. Analysis uses 1024-pt Hann STFT (hop 512) and autocorrelation HNR proxy (lag 70–1000 Hz over active middle frames):

| Clip | Size (B) | Dur (s) | Peak (dBFS) | RMS (dBFS) | Floor p10 (dB) | ZCR (rate / Hz) | Centroid Mean (Hz) | HF ≥3.5kHz (%) | HF ≥4kHz (%) | HF ≥8kHz (%) | HNR Proxy Med (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sing_22_r8.wav` | 335,084 | 3.490 | -6.69 | -25.58 | -61.1 | 0.10891 / 2613.8 | 4066.9 | 19.281 | 18.077 | 9.626 | 7.24 |
| `sing_22_r0.wav` | 335,084 | 3.490 | -14.34 | -26.21 | -59.0 | 0.09672 / 2321.2 | 3506.0 | 16.348 | 15.827 | 8.934 | 8.26 |
| `sing_29_r8.wav` | 325,484 | 3.390 | -4.43 | -23.81 | -52.4 | 0.10505 / 2521.1 | 3902.4 | 19.128 | 18.509 | 10.072 | 7.50 |
| `pn_2p5_r0.wav` (A4, `AA`) | 259,244 | 2.700 | -17.01 | -25.97 | -38.0 | 0.04398 / 1055.6 | 2244.0 | 1.197 | 0.361 | 0.082 | 10.01 |
| `pn_2p5_r8.wav` (A4, `AA`) | 259,244 | 2.700 | -8.24 | -22.41 | -34.9 | 0.05830 / 1399.3 | 2304.6 | 1.250 | 0.503 | 0.174 | 11.45 |

- **`refine-steps 8` vs `0` acoustic delta (`play-note 2.5s alto AA A4`):** `+8.77 dB` peak, `+3.56 dB` RMS, `+1.44 dB` HNR proxy median, `+343.7 Hz` ZCR, `+60.6 Hz` spectral centroid, and `2.12x` HF ≥8 kHz energy ratio (`0.082%` → `0.174%`).
- **HNR Proxy Discrepancy Note:** `docs/TOP_NOTCH_QUALITY_PLAN.md:163-164` reported `refine_steps 0 → 8` **lowered** HNR (`19.5 → 17.8 dB` on Alto MIDI 64, `19.5 → 15.3 dB` on Chiffon MIDI 64), whereas the `BASELINE.md` `play-note 2.5s alto AA A4` (MIDI 69) autocorrelation proxy measured `10.01 → 11.45 dB` (`+1.44 dB`). Because the two probes differ in pitch/vowel/estimator windowing, the HNR proxy alone is **NOT** an auto-kill gate without a matched measurement (identical clip, pitch, vowel, estimator) plus a listening check.

---

## Recorded Repository Metrics Summary

### `models/ursula_flow2_29_report.json` (`ursula.flow2_29_report/1.0`, 29 singers, 2200 EMA steps, `9.23 min` training)
- **FP16 Roundtrip Parity (Rust vs PyTorch, singers `[0, 1, 12, 20, 28]`):** `passed_1e3_gate: true`, `dur_max_diff_vs_f16_torch = 6.26e-7`, `pros_max_diff_vs_f16_torch = 2.38e-6`, `mel_max_diff_vs_f16_torch = 3.81e-6`, `mel_mae_vs_f16_torch = 5.44e-7`, `mel_mae_vs_f32_torch = 8.79e-4`.
- **Final Best Validation Metrics (step 2200 vs step 0):**
  - `all29_overall` (43 files, 302,189 fr): `base_mel_l1` `0.787` → `0.776`, `f0_cents_mae` `46.40` → `46.34`, `uv_acc_pct` `95.60%` → `95.56%`, `energy_db_mae` `4.44` → `4.30`, `dur_log_mae` `0.176` → `0.173`.
  - `custom7` (7 files, 11,961 fr): `base_mel_l1` `1.696` → `1.074`, `f0_cents_mae` `80.72` → `69.08`, `uv_acc_pct` `74.13%` → `78.31%`, `dur_log_mae` `0.184` → `0.057`.
  - `refsynth` (24 files, 76,800 fr): `base_mel_l1` `0.500` → `0.509`, `f0_cents_mae` `26.07` → `26.94`, `uv_acc_pct` `97.58%` → `97.61%`, `energy_db_mae` `1.82` → `1.84`.
  - `nus48e` (6 files, 205,888 fr): `base_mel_l1` `0.843` → `0.858`, `f0_cents_mae` `51.30` → `51.64`, `uv_acc_pct` `96.17%` → `95.84%`.
  - `gtsinger` (6 files, 7,540 fr): `base_mel_l1` `0.765` → `0.775`, `f0_cents_mae` `58.58` → `58.17`, `uv_acc_pct` `94.11%` → `94.24%`.

### `models/voices.json` (`ursula.voices/1.0`)
- `n_singers: 29`, `sample_rate: 48000`, `hop_length: 240`, `model_file: ursula_flow2_29.bin`, `vocoder_file: ursula_vocos_48k.bin`.
- Categories: `refsynth: 8`, `nus48e: 12`, `gtsinger: 2`, `custom: 7`. Languages: `en: 27`, `sv: 2`.

### `studio/ursula_ab_metrics.json` (94 clips: 92 studio, 2 retro)
- Studio aggregate: `hf_over_rms_median = 0.1912` (max `0.7189`), `zcr_hz_median = 3887.8 Hz`, `floor_p10_db_median = -46.9 dB` (range `-97.7` to `-28.6 dB`).
- Retro aggregate (2 clips): `hf_over_rms_mean = 0.1285`.
- Sample studio render RTFs (`render_s / dur_s`): `s2_sea_organdy_mono` `2.84/2.68 = 1.060x`, `s2_sea_chiffon_mono` `2.87/2.68 = 1.071x`, `s2_sea_gtsinger_en_alto_1_mono` `3.23/2.68 = 1.205x`, `s1_chiffon_base_mono` `5.54/4.42 = 1.253x`.

### Model Asset Sizes (`models/`)
- `ursula_flow2_22.bin`: `12,501,424 B` (`11.92 MiB`)
- `ursula_flow2_29.bin`: `12,501,872 B` (`11.92 MiB`)
- `ursula_vocos_48k.bin`: `19,904,720 B` (`18.98 MiB`)
- `retro_vocalizer/vox_flow_human.bin`: `1,310,240 B` (`1.25 MiB`)
- `retro_vocalizer/vox_nsf_human.bin`: `1,023,978 B` (`0.98 MiB`)

---

## OpenSing `/tmp/opensing-inspect` Environment Status

- **Source size:** `1,897` LOC across 11 Python files (`archive.py`, `g2p.py`, `schema.py` are pure stdlib; remaining 8 import `numpy`, `scipy`, `soundfile`, `pyyaml`).
- **Missing offline deps:** Host Python (`3.12`/`3.13`/`3.14`/`3.15`) has no `numpy`/`scipy`, and `uv run --offline` failed on missing cached wheel `scipy==1.18.1` (`cp314-macosx_14_0_arm64`). Therefore `opensing render` (`formant-dsp` demo) and `opensing verify` are **unmeasured** offline (avoided spending time installing external packages).
- **Measured stdlib subset (`pack_voicebank` + `validate_voicebank` on `examples/demo-voice`):** `62.69 ms` subprocess p50 (`51.32–88.69 ms`), `0.897 ms` in-process p50, `20.72 MiB` RSS, `demo.osing = 925 B`. (Temporary `.venv` created during offline probe was removed.)

---

## Non-Negotiable Parity Floor
- [ ] **Hard `0` external runtime crates:** `cargo tree` reports **0** external runtime crates for the inference binary/lib (optional SIMD/platform intrinsics only via `core::arch`). For `.osing` archives, RFC 1951 deflate/inflate MUST be clean-room pure Rust verified against official RFC 1951/zlib test vectors + fuzzing (OR `ZIP_STORED`-only for the zero-copy `.osing` fast path plus verified pure-Rust RFC 1951 inflate for JSON members). Do NOT pull `miniz_oxide` unless explicitly exempted at Gate 2.
- [ ] **`#![no_std]` scope clarification:** `#![no_std]` core DSP/math is a **1000x moonshot stretch target**, NOT a Wave C blocker (`g2p`, `wav`, `verify`, `flow2`, and CLI I/O remain `std`).
- [ ] Exact 48 kHz mono & `--double-track` stereo 16-bit PCM WAV output compatibility across `VOXFLOW2` (`22` & `29` voices), `VOXFLOW1`, `VOXVOC01`, and `VOXNSF01` magic headers.
- [ ] Bit-accurate / numerical parity vs `ursula-engine v0.2.0` reference (`mel_mae < 1e-4` vs FP16 PyTorch/Rust baseline; waveform MAE `<= 1e-4` / `-80 dB` noise floor; HNR proxy within `±0.5 dB` on sustained vowel `play-note`).
- [ ] Full OpenSing `.osing` pack/unpack/validate + `.oscore` timeline/score contract support without regressing Ursula dry-studio cleanliness (`floor_p10_db <= -45 dB` on phrase silence, no clipping `peak < 0 dBFS`).
- [ ] Deterministic output given identical `--seed`, CLI flags (`sing`, `play-note`, `verify-flow2`, `vocode-vocos`, `vocode-npy`, `--phonemes-score`, `--refine-steps`, `--refine-sigma`, `--breath`, `--tension`, `--clean-studio`, `--tempo`, `--double-track`).
- [ ] Zero `unwrap()` panics on malformed `.bin`/`.osing`/`.oscore` headers or truncated files.

## Stop-Loss Budget
- **Max failed wild bets:** `3` killed bets per subsystem / `90 minutes` per subsystem (`6` max total across run) in `GRAVEYARD.md` before locking the best verified win for that subsystem (matmul/SIMD kernel, memory/weight layout, flow-refiner/vocoder scheduling, OpenSing archive/parser).
- **Hard Quality Gate:** Any speedup bet that degrades `mel_mae > 1e-3`, introduces audible clicks/clipping (`peak >= -0.1 dBFS`), or adds external Rust crate dependencies (without an explicit Gate 2 exemption) is auto-killed unless explicitly justified in `HARVEST_LEDGER.json`. *(Note: HNR proxy drop `> 1.0 dB` is a **review flag**, NOT a standalone auto-kill gate, until paired with a matched measurement and listening check — see HNR Proxy Discrepancy Note above.)*
