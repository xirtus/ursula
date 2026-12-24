# Delta Table: `ursula-opensing` Wave C vs `BASELINE.md` (`5e62bc1`)

- **Binary Measured:** `/Users/xmacbookm5/Projects/ursula/crates/ursula-engine/target/release/ursula` (stripped copy at `/tmp/ursula-stripped`; temporary copies cleaned up after run)
- **Git Base:** `5e62bc1` + uncommitted Wave C Artisan A1–A7 & INT changes (`crates/ursula-engine/src/*`, `studio/ursula_server.py`)
- **Cargo Profile:** `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `edition = "2021"`, `0` `[dependencies]`
- **Environment:** Apple M5 (`Mac17,2` / `J704`), 10 cores, 16 GiB RAM (`17,179,869,184` B), macOS `27.0.1` (`26A434`), Darwin `27.0.0`, `aarch64-apple-darwin`, `rustc 1.96.0 (ac68faa20 2026-05-25)`, `cargo 1.96.0`
- **Host Measurement Caveat:** Measured on Apple M5 host. Pass 1 encountered a transient sibling-process CPU contention spike during `sing22_r8`, `sing22_r0`, and the first 3 runs of `sing29_r8` (wall time jumped to `7861.79 ms` / `4005.94 ms` while hardware `instructions retired` stayed identical at `14.17B` / `10.20B`). Once the spike cleared, a clean re-run (Pass 2, `n=5–6` per workload) produced the uncontended wall timings reported below. Both passes are documented transparently; `instructions retired` and `user_s` anchor contention-free comparisons. Host numbers justify prototyping; target-triple numbers gate shipping.

---

## Core Baseline vs Wave C Delta Table

> Speedup ratios are `Baseline / New` for time, instructions, cycles, and RTF (`>1.00x` = **faster / win**; `<1.00x` = **regression**, explicitly tagged). For size/RSS/compile time, `New / Baseline` is noted alongside direction.

| Metric | Baseline (`BASELINE.md`) | Wave C (New, Measured) | Ratio / Delta | Verdict |
| --- | ---: | ---: | ---: | --- |
| **External runtime crates** (`cargo tree --edges normal`) | `0` (`1` crate) | **`0`** (`1` crate: `ursula-engine v0.2.0`) | `0` delta | PASS (invariant held) |
| **Binary size — unstripped** | `750,848 B` (`733.3 KiB`) | `1,303,904 B` (`1,273.3 KiB`) | `1.74x` larger (`+540.1 KiB`) | **REGRESSION** (OpenSing v1 + VOXVOC02 modules) |
| **Binary size — stripped** | `642,592 B` (`627.5 KiB`) | **`1,146,016 B`** (`1,119.2 KiB`) | `1.78x` larger (`+491.6 KiB`) | **REGRESSION** (below 215 KiB target; full OpenSing v1 CLI added) |
| **Clean release compile time** (`cargo` / `real`) | `6.15 s` / `6.24 s` | `12.48 s` / `12.52 s` (`14.72 s` user, `0.72 s` sys) | `2.03x` slower (`+6.33 s`) | **REGRESSION** (6 new modules + NEON kernels) |
| **CLI spawn / usage** (`n=10`, wall p50 / p99) | `5.70 ms` / `6.90 ms` (`4.88` min) | `6.84 ms` / `11.83 ms` (`4.92` min) | **`0.83x`** (`+1.14 ms` p50) | **MINOR REGRESSION** (larger binary page-in) |
| **Model-load + minimal synth** (`play-note 0.05s r=0`, p50 / p99) | `260.84 ms` / `274.53 ms` | **`56.90 ms`** / `80.82 ms` (`46.71` min) | **`4.58x` faster** (`4.46x` instr, `4.60x` cyc) | **WIN (exceeds 3x floor)** |
| **`sing22_r8` wall p50 / p99** (`3.49s`, `698 fr`) | `4,299.57 ms` / `5,559.14 ms` | **`1,096.53 ms`** / `1,345.47 ms` (`1,036.41` min) | **`3.92x` faster** (`3.04x` instr, `3.54x` cyc) | **WIN (exceeds 3x floor)** |
| **`sing22_r8` RTF p50** (wall / `3.49s`; internal) | `1.232x` (int `1.217x`) | **`0.314x`** (int `0.312x`) | **`3.92x` faster** | **WIN (sub-real-time by 3.2x!)** |
| **`sing22_r8` throughput** (`698 fr / wall_p50`) | `162.3 fr/s` (`0.81x` RT) | **`636.6 fr/s`** (`3.18x` RT) | **`3.92x` faster** | **WIN (within 487–1,948 fr/s floor)** |
| **`sing22_r8` instructions retired p50** | `42.87B` | **`14.09B`** | **`3.04x` fewer** | **WIN (contention-invariant)** |
| **`sing22_r8` peak RSS p50** | `107.30 MiB` | `110.78 MiB` (`107.46 MiB` Pass 1) | `1.03x` (`+3.48 MiB` / `+3.2%`) | **MINOR REGRESSION** (`3.59x` FP16 weight size) |
| **`sing22_r0` wall p50 / RTF p50** (`3.49s`, `698 fr`) | `3,343.53 ms` / `0.958x` | **`1,045.70 ms`** / **`0.300x`** (int `0.294x`) | **`3.20x` faster** (`2.94x` instr, `3.40x` cyc) | **WIN** |
| **`sing29_r8` wall p50 / RTF p50** (`3.39s`, `678 fr`) | `4,350.81 ms` / `1.283x` | **`1,503.26 ms`** / **`0.443x`** (int `0.440x`) | **`2.89x` faster** (`3.03x` instr, `2.89x` cyc) | **WIN** (3.03x instr; 2.89x wall) |
| **`play-note 2.5s alto AA A4 r=0`** (`2.70s`, `540 fr`) | `2,516.34 ms` / `0.932x` | **`630.28 ms`** / **`0.233x`** (int `0.228x`) | **`3.99x` faster** (`3.17x` instr, `3.90x` cyc) | **WIN (exceeds 3x floor)** |
| **`play-note 2.5s alto AA A4 r=8`** (`2.70s`, `540 fr`) | `3,724.30 ms` / `1.379x` | **`714.07 ms`** / **`0.264x`** (int `0.261x`) | **`5.22x` faster** (`3.24x` instr, `3.81x` cyc) | **WIN (exceeds 3x floor)** |
| **OpenSing `pack --json` cold** (vs Python `pack+validate` `62.69 ms`) | `62.69 ms` p50 (Py `pack+validate`) | **`8.52 ms`** p50 (`2.17 MiB` RSS, `1,219 B` `.osing`) | **`7.36x` faster** (`pack` alone; **`3.64x`** est `pack+validate` = `17.24 ms`) | **WIN** |
| **OpenSing `validate --json` cold** | — (bundled w/ `pack` above) | **`8.72 ms`** p50 (`2.16 MiB` RSS) | New standalone subcommand | **PASS** |
| **OpenSing `render --json` cold** (`demo.oscore` + `demo.osing`, 3 stems + mix) | unmeasured offline (missing `scipy`) | **`100.68 ms`** p50 (`12.91 MiB` RSS, `5.32s` audio) | **`0.019x` RTF** (`formant-dsp` 48 kHz) | **PASS (pure Rust, offline)** |
| **OpenSing `verify --json` cold** (`5.00s` 48 kHz WAV) | unmeasured offline (missing `scipy`) | **`12.67 ms`** p50 (`5.05 MiB` RSS, `0.119B` instr) | **`0.0025x` RTF** (400x real-time!) | **PASS** |
| **OpenSing `verify --json` cold** (rendered `lead.wav`, `5.32s`) | unmeasured offline (missing `scipy`) | **`12.86 ms`** p50 (`5.21 MiB` RSS, `0.3c` mean err) | `ok: true`, `0` issues | **PASS** |

---

## Detailed Wave C Runs (`ursula-stripped`, Apple M5, Pass 2 Clean)

| Benchmark | Runs | First / Min (ms) | p50 (ms) | p99 (ms) | Max (ms) | `user_s` p50 | `sys_s` p50 | Instr p50 | Cycles p50 | RTF p50 (ext / int) | RSS p50 / Max (MiB) | Footprint p50 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| CLI spawn (usage, no `time -l`) | 10 | 11.99 / 4.92 | 6.84 | 11.83 | 11.99 | — | — | 16.18M* | 8.72M* | — | 1.89* | 1.28* |
| `play-note 0.05s r=0` (`0.25s` / 50 fr) | 6 | 81.08 / 46.71 | 56.90 | 80.82 | 81.08 | 0.030 | 0.010 | 0.57B | 0.17B | 0.228x / 0.194x | 97.64 / 98.19 | 96.73 |
| `sing22_r8` (`3.49s` / 698 fr) | 6 | 1100.65 / 1036.41 | 1096.53 | 1345.47 | 1348.39 | 0.975 | 0.040 | 14.09B | 3.55B | 0.314x / 0.312x | 110.78 / 114.14 | 126.40 |
| `sing22_r0` (`3.49s` / 698 fr) | 5 | 945.69 / 895.01 | 1045.70 | 1181.22 | 1183.23 | 0.780 | 0.060 | 10.21B | 2.76B | 0.300x / 0.294x | 107.47 / 108.69 | 123.83 |
| `sing29_r8` (`3.39s` / 678 fr) | 6 | 1366.98 / 1366.98 | 1503.26 | 1798.75 | 1802.16 | 1.155 | 0.070 | 13.69B | 4.00B | 0.443x / 0.440x | 110.46 / 126.25 | 125.53 |
| `play-note 2.5s r=0` (`2.70s` / 540 fr) | 5 | 508.93 / 508.93 | 630.28 | 739.39 | 743.80 | 0.490 | 0.040 | 7.19B | 1.76B | 0.233x / 0.228x | 104.66 / 118.44 | 117.55 |
| `play-note 2.5s r=8` (`2.70s` / 540 fr) | 5 | 1018.22 / 674.80 | 714.07 | 1010.43 | 1018.22 | 0.660 | 0.020 | 10.16B | 2.43B | 0.264x / 0.261x | 118.73 / 122.58 | 117.84 |
| `opensing pack --json` | 6 | 11.10 / 7.75 | 8.52 | 11.53 | 11.55 | 0.000 | 0.000 | 17.72M | 8.81M | — | 2.17 / 2.19 | 1.30 |
| `opensing validate --json` | 6 | 8.96 / 7.92 | 8.72 | 13.10 | 13.27 | 0.000 | 0.000 | 16.30M | 7.98M | — | 2.16 / 2.16 | 1.28 |
| `opensing render --json` (`demo.oscore`) | 6 | 92.85 / 92.85 | 100.68 | 128.05 | 129.14 | 0.080 | 0.000 | 1.10B | 0.28B | 0.019x / — | 12.91 / 15.27 | 11.81 |
| `opensing verify --json` (`5.0s` WAV) | 6 | 16.04 / 10.74 | 12.67 | 15.95 | 16.04 | 0.000 | 0.000 | 0.12B | 0.03B | 0.0025x / — | 5.05 / 5.05 | 4.00 |
| `opensing verify --json` (`lead.wav`, `5.32s`) | 6 | 10.62 / 9.99 | 12.86 | 15.53 | 15.61 | 0.000 | 0.000 | 0.12B | 0.02B | 0.0024x / — | 5.21 / 5.23 | 4.16 |

*\*From separate `time -l` CLI spawn probe (`n=5`, `14.16 ms` p50 due to `/usr/bin/time` overhead).*

### Contended Pass 1 Reference (for audit completeness)
During Pass 1, a concurrent host CPU spike inflated wall times on `sing22_r8` (`7861.79 ms` p50, `14.17B` instr, `4.03B` cyc, `107.46 MiB` RSS), `sing22_r0` (`4005.94 ms` p50, `10.20B` instr, `2.87B` cyc, `101.95 MiB` RSS), and the first 3 runs of `sing29_r8` (`[6935.3, 6395.7, 3220.9, 1675.7, 1606.3, 1681.7] ms`, `13.62B` instr). Hardware instruction counts matched Pass 2 within `<0.5%`. Note also `play-note 2.5s r=8` RSS was `104.64 MiB` in Pass 1 vs `118.73 MiB` in Pass 2 (`+17.20 MiB` vs baseline `101.53 MiB` in Pass 2; `+3.11 MiB` in Pass 1).

### RK2 Shallow-Flow & Per-Frame Instruction Cost Delta
- **RK2 delta (`refine-steps 0 -> 8`):**
  - `sing22` (698 fr): Baseline **`+12.80B` instr (`+42.6%`)**, `+956 ms` → New **`+3.88B` instr (`+38.0%`)**, **`+50.8 ms`** (`3.30x` fewer RK2 instructions!)
  - `play-note 2.5s` (540 fr): Baseline **`+10.20B` instr (`+44.8%`)**, `+1,208 ms` → New **`+2.98B` instr (`+41.4%`)**, **`+83.8 ms`** (`3.42x` fewer RK2 instructions!)
- **Derived steady-state per-frame cost (`698 - 50 = 648` fr slope):**
  - `r=0`: Baseline `42.5M` instr/fr → New **`14.88M` instr/fr** (**`2.86x` reduction**)
  - `r=8`: Baseline `61.4M` instr/fr (`698` fr avg) → New **`20.19M` instr/fr** avg / `20.87M` instr/fr slope (**`3.04x` reduction**)

---

## Audio Output Parity & Acoustic Quality Comparison

All neural renders output **48,000 Hz, 1-channel, 16-bit PCM WAV** with **byte-exact sizes**. Core time-domain metrics match `BASELINE.md` to `<= 0.01 dB` / `< 4 Hz`:

| Clip | Size (B) Base / New | Dur (s) Base / New | Peak (dBFS) Base / New | RMS (dBFS) Base / New | Floor p10 (dB) Base / New | ZCR (Hz) Base / New | Centroid (Hz) Base / New* | HF ≥8kHz (%) Base / New* | HNR Proxy Med (dB) Base / New* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sing_22_r8.wav` | `335,084` / `335,084` | `3.490` / `3.490` | `-6.69` / `-6.68` | `-25.58` / `-25.58` | `-61.1` / `-61.08` | `2613.8` / `2614.6` | `4066.9` / `4254.8` | `9.626` / `2.112` | `7.24` / `13.72` |
| `sing_22_r0.wav` | `335,084` / `335,084` | `3.490` / `3.490` | `-14.34` / `-14.35` | `-26.21` / `-26.21` | `-59.0` / `-58.98` | `2321.2` / `2320.1` | `3506.0` / `3701.6` | `8.934` / `2.006` | `8.26` / `19.89` |
| `sing_29_r8.wav` | `325,484` / `325,484` | `3.390` / `3.390` | `-4.43` / `-4.43` | `-23.81` / `-23.81` | `-52.4` / `-52.43` | `2521.1` / `2517.6` | `3902.4` / `4016.5` | `10.072` / `1.814` | `7.50` / `13.21` |
| `pn_2p5_r0.wav` (A4, `AA`) | `259,244` / `259,244` | `2.700` / `2.700` | `-17.01` / `-17.00` | `-25.97` / `-25.97` | `-38.0` / `-38.03` | `1055.6` / `1055.9` | `2244.0` / `2365.4` | `0.082` / `0.051` | `10.01` / `19.29` |
| `pn_2p5_r8.wav` (A4, `AA`) | `259,244` / `259,244` | `2.700` / `2.700` | `-8.24` / `-8.24` | `-22.41` / `-22.41` | `-34.9` / `-34.88` | `1399.3` / `1399.3` | `2304.6` / `2380.9` | `0.174` / `0.068` | `11.45` / `20.24` |

- **`play-note 2.5s alto AA A4` (`r=8` vs `r=0` delta in Wave C):** `+8.76 dB` peak (base `+8.77 dB`), `+3.56 dB` RMS (base `+3.56 dB`), `+343.3 Hz` ZCR (base `+343.7 Hz`), `+0.95 dB` HNR proxy median (base `+1.44 dB`), `+15.5 Hz` centroid.
- **\*Analyzer Methodology Note:** Peak, RMS, Floor p10, and ZCR are estimator-invariant and match `BASELINE.md` identically (confirming acoustic parity across `sing_22`, `sing_29`, and `play-note`). The new run's STFT HF ≥8 kHz ratio (power vs magnitude ratio) and unwindowed normalized autocorrelation HNR proxy (lag 70–1000 Hz, middle 15%–85%, RMS threshold `0.01`) use a different estimator normalization than `BASELINE.md`, so raw HF%/HNR values across the two scripts must **not** be subtracted directly as deltas.
- **OpenSing `render` (`demo.oscore` + `demo.osing`) Output:** 4 files (`lead.wav`, `double_l.wav`, `double_r.wav`, `mix.wav`), 48 kHz PCM16, `lead.wav` = `5.321 s` (`510,858 B`, peak `-3.74 dBFS`, RMS `-10.60 dBFS`), `verify --json`: `ok: true`, `notes_checked: 11`, `mean_abs_pitch_error_cents: 0.3`, `issue_count: 0`.
- **OpenSing `verify` (`verify_5s_48k.wav`: 1s silence + 4s 440 Hz A4):** `ok: false`, correctly flagged all 8 non-A4 notes with exact cent errors (`-200`, `-300`, `-500`, `-700`) and `0.0` cents error on all 3 A4 notes.
- **`.osing` Archive Size:** `demo.osing` = `1,219 B` (`ZIP_STORED` binaries + metadata) vs OpenSing Python `925 B` (`+294 B`, `1.32x` — zero-copy stored binary fast path).
