# Ursula Before-Wave-3 Baseline: ECHOGRAM + SomaAudioJepa Audit

- **Machine-readable data:** [`BASELINE_ECHOGRAM_JEPA.json`](./BASELINE_ECHOGRAM_JEPA.json)
- **Scorers:** `pms-education/tools/jepa_opt/echogram.py` (`echogram.v1`) + `tools/jepa_opt/jepa_model.py` (`SomaAudioJepa` checkpoint `docs/amok/soma-audio-jepa-pms-vox/soma_audio_jepa.npz`)
- **Targets audited:**
  1. `VOXVOC02-Probe` (`voxvoc02_bundle.zip`, step 2000, GTSinger only, 6 ground-truth A/B pairs)
  2. `VOXVOC02-P2` (`voxvoc02_best_bundle.zip`, step 8000, GTSinger + VCTK, 8 ground-truth A/B pairs: 6 GTSinger + 2 VCTK)
  3. Real Rust `ursula sing` renders (`ursula_flow2_29.bin`, `--seed 42 --tempo 95`) comparing legacy `VOXVOC01` (`models/ursula_vocos_48k.bin`) vs `VOXVOC02-Probe` vs `VOXVOC02-P2` on `natalie_2` (soprano) and `hayden_2` (tenor)

---

## 1. Executive Summary (A/B Ground-Truth Pairs)

| Model / Slice | Pairs | Quarantine Verdict | ECHOGRAM `void_score` (↑) | Min–Max `void_score` | JEPA `composite_energy` (↓) | JEPA `latent_l2` (↓) | JEPA `mel_l1_db` (↓) | JEPA `trans_surp` mean / p95 (↓) | `phase_coh_err` (↓) | `wf_skew_err` (↓) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VOXVOC02-Probe** (2k, GTSinger) | 6 | **6/6 CLEAN** (0 flags) | **94.94** (med 95.99) | 88.73–98.37 | 1.8481 | 2.8714 | 1.3682 | **0.1678** / **0.8102** | 0.2750 | 0.5028 |
| **VOXVOC02-P2** (8k, ALL) | 8 | **8/8 CLEAN** (0 flags) | **95.01** (med 94.73) | **93.41**–97.87 | **1.6784** (-9.2%) | **2.4303** (-15.4%) | **0.8799** (-35.7%) | 0.2599 / 1.1528 | **0.2525** (-8.2%) | **0.3850** (-23.4%) |
| └ *VOXVOC02-P2 (GTSinger only)* | 6 | 6/6 CLEAN (0 flags) | 94.96 (med 94.44) | 93.41–97.87 | **1.6495** (-10.7%) | 2.3653 | 0.8913 | 0.2557 / 1.1252 | 0.2561 | 0.3705 |
| └ *VOXVOC02-P2 (VCTK only)* | 2 | 2/2 CLEAN (0 flags) | 95.15 (med 95.15) | 94.20–96.10 | 1.7649 | 2.6255 | 0.8458 | 0.2724 / 1.2356 | 0.2417 | 0.4287 |

### ECHOGRAM 4-Channel Diagnostics (Mean Across A/B Pairs)

| Channel / Metric | VOXVOC02-Probe (n=6) | VOXVOC02-P2 ALL (n=8) | VOXVOC02-P2 GTSinger (n=6) | VOXVOC02-P2 VCTK (n=2) |
|---|---:|---:|---:|---:|
| **Flags (`VACUUM_VOID` / `WHITE_HISS_OVERSHOOT` / `SPLICE_POPS` / `CLIPPED`)** | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` |
| `E_ih` `void_share_db` (cand / ref) | -26.02 / -27.02 dB | -23.22 / -22.93 dB | -25.34 / -25.88 dB | -16.86 / -14.10 dB |
| `E_ih` `void_tilt_db_per_oct` (cand / ref) | -4.94 / -5.14 | -4.87 / -4.81 | -3.86 / -3.74 | -7.91 / -8.03 |
| `E_ih` `void_flatness_1_12k` (cand / ref) | 0.0794 / 0.0730 | 0.1034 / 0.0981 | 0.1270 / 0.1219 | 0.0327 / 0.0267 |
| `E_ih` `void_entropy_norm` (cand / ref) | 0.6895 / 0.6816 | 0.7005 / 0.6755 | 0.7587 / 0.7456 | 0.5258 / 0.4655 |
| `E_cp` `piriform_dip_4p3_5p2k_db` (cand / ref) | -2.71 / -1.58 dB | +1.66 / +1.31 dB | +2.57 / +2.06 dB | -1.08 / -0.94 dB |
| `E_gap` `pop_event_count` / `dead_black` / `clipped` | 0.0 / 0.000 / 0.0 | 0.0 / 0.000 / 0.0 | 0.0 / 0.000 / 0.0 | 0.0 / 0.000 / 0.0 |
| `E_res` `ref_mae_db` / `ref_oof_mae_db` | 4.84 / 8.00 dB | 5.28 / 12.06 dB | 4.63 / 10.79 dB | 7.22 / 15.86 dB |
| `E_res` `ref_hf_4_12k_bias_db` | +0.28 dB | **+1.04 dB** | +0.49 dB | **+2.68 dB** |
| **Penalties:** `tilt_drift` / `flatness_drift` / `entropy_drift` / `missing_piriform` | 1.17 / 0.36 / 1.47 / 2.06 | **0.39** / **0.26** / **1.06** / 3.28 | **0.31** / **0.26** / **0.61** / 3.86 | 0.63 / 0.27 / 2.42 / 1.54 |

---

## 2. Per-Pair Breakdown

### VOXVOC02-Probe (`ab_step_02000`, GTSinger)
| Pair ID | Domain | `void_score` | Verdict | `E_ih` tilt | `E_ih` flat | `E_cp` piriform | `E_res` MAE (HF bias) | JEPA CE | `latent_l2` | `trans_surp` (p95) | `mel_l1_db` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `00_0003` | gtsinger | 88.73 | CLEAN | -7.22 | 0.1174 | +5.90 dB | 3.88 (-0.38) | 1.5735 | 2.425 | 0.106 (0.468) | 1.019 |
| `01_0021` | gtsinger | 96.35 | CLEAN | -3.30 | 0.1232 | -5.67 dB | 5.26 (+0.72) | 1.8308 | 2.833 | 0.210 (0.969) | 1.649 |
| `02_0006` | gtsinger | 98.37 | CLEAN | -7.00 | 0.0307 | -5.18 dB | 5.41 (-0.18) | 1.8523 | 2.985 | 0.167 (0.870) | 1.309 |
| `03_0012` | gtsinger | 96.22 | CLEAN | -1.73 | 0.0685 | -13.30 dB | 5.04 (+1.03) | 2.1662 | 3.298 | 0.150 (0.840) | 1.978 |
| `04_0004` | gtsinger | 95.76 | CLEAN | -5.37 | 0.0532 | -0.46 dB | 4.74 (-0.32) | 1.8630 | 2.919 | 0.217 (0.933) | 1.236 |
| `05_0004` | gtsinger | 94.20 | CLEAN | -5.01 | 0.0833 | +2.44 dB | 4.73 (+0.83) | 1.8026 | 2.768 | 0.159 (0.781) | 1.018 |

### VOXVOC02-P2 (`ab_step_08000`, GTSinger + VCTK)
| Pair ID | Domain | `void_score` | Verdict | `E_ih` tilt | `E_ih` flat | `E_cp` piriform | `E_res` MAE (HF bias) | JEPA CE | `latent_l2` | `trans_surp` (p95) | `mel_l1_db` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `00_gtsinger_0006` | gtsinger | 93.41 | CLEAN | -4.77 | 0.0762 | +7.56 dB | 4.12 (+1.06) | 1.6443 | 2.489 | 0.228 (0.999) | 0.807 |
| `01_gtsinger_0006` | gtsinger | 95.27 | CLEAN | -1.90 | 0.0874 | +0.21 dB | 5.68 (+0.05) | 1.7010 | 2.538 | 0.249 (1.139) | 1.053 |
| `02_gtsinger_0009` | gtsinger | 96.02 | CLEAN | -3.88 | 0.1895 | +1.29 dB | 4.43 (+0.69) | 1.6765 | 2.255 | 0.241 (0.930) | 1.087 |
| `03_gtsinger_0002` | gtsinger | 93.57 | CLEAN | -4.78 | 0.0794 | +5.88 dB | 4.54 (-0.68) | 1.5513 | 2.344 | 0.187 (0.828) | 0.759 |
| `04_gtsinger_0007` | gtsinger | 93.61 | CLEAN | -2.95 | 0.2038 | +3.40 dB | 4.73 (+1.56) | 1.8877 | 2.393 | 0.401 (1.984) | 0.887 |
| `05_gtsinger_0002` | gtsinger | 97.87 | CLEAN | -4.88 | 0.1258 | -2.92 dB | 4.28 (+0.24) | 1.4362 | 2.174 | 0.228 (0.870) | 0.756 |
| `06_vctk_p225_0164` | vctk | 94.20 | CLEAN | -6.71 | 0.0384 | -0.72 dB | 6.50 (+1.97) | 1.7358 | 2.500 | 0.295 (1.331) | 0.778 |
| `07_vctk_p225_0383` | vctk | 96.10 | CLEAN | -9.12 | 0.0270 | -1.44 dB | 7.94 (+3.39) | 1.7940 | 2.751 | 0.250 (1.140) | 0.913 |

---

## 3. Standalone Rust `ursula sing` Comparison (`VOXVOC01` vs `VOXVOC02-Probe` vs `VOXVOC02-P2`)

Rendered with `/Users/xmacbookm5/Projects/ursula/crates/ursula-engine/target/release/ursula` using `models/ursula_flow2_29.bin`, `--seed 42 --tempo 95`:
- `natalie_2` (soprano): `"shine bright through the silver night"` (`64,67,69,67,64,62,64`, 3.90s @ 48 kHz)
- `hayden_2` (tenor): `"hold the light until the dawn"` (`52,55,57,55,52,50,52`, 4.09s @ 48 kHz)

| Singer | Vocoder | Verdict / Flags | `E_ih` share (dB) | `E_ih` tilt (dB/oct) | `E_ih` flat (1–12k) | `E_cp` piriform (dB) | `E_gap` pops / `dx_kurt` / `dead_black` | `E_res` `cv_mae` (dB) | JEPA standalone `surp` mean (p95) |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `natalie_2` | **VOXVOC01** (legacy) | CLEAN `[]` | -27.23 | -2.86 | 0.1460 | -0.43 | 0 / 37.9 / 0.013 | 6.79 | 2.7157 (4.8171) |
| `natalie_2` | **VOXVOC02-Probe** | CLEAN `[]` | -25.95 | -2.95 | 0.1272 | -0.48 | 0 / 32.2 / 0.000 | 6.20 | 2.6106 (5.3035) |
| `natalie_2` | **VOXVOC02-P2** | CLEAN `[]` | -26.12 | **-3.66** | 0.1651 | **-0.82** | 0 / **33.6** / 0.007 | **6.26** | 2.8032 (5.0102) |
| `hayden_2` | **VOXVOC01** (legacy) | CLEAN `[]` | -21.12 | -2.08 | 0.2004 | -4.10 | 0 / **99.4** / 0.000 | 6.12 | 2.6624 (4.9520) |
| `hayden_2` | **VOXVOC02-Probe** | CLEAN `[]` | -20.27 | -4.21 | 0.1887 | -4.44 | 0 / 54.7 / 0.000 | 6.05 | 2.6397 (4.9596) |
| `hayden_2` | **VOXVOC02-P2** | CLEAN `[]` | -19.14 | **-3.80** | 0.2407 | -3.67 | 0 / **68.8** / 0.000 | **5.56** | 2.6777 (**4.7712**) |

### Cross-Vocoder JEPA Shift on `ursula sing` (anchored to `VOXVOC02-P2`)
- `natalie_2`: `VOXVOC01 vs P2` JEPA CE = `1.5316` (`latent_l2=2.5194`, `phase_coh_err=0.2168`, `wf_skew_err=0.4468`, `mel_l1_db=1.0283`)
- `hayden_2`: `VOXVOC01 vs P2` JEPA CE = `2.5157` (`latent_l2=3.7899`, `phase_coh_err=0.4120`, `wf_skew_err=0.8471`, `mel_l1_db=0.7487`) — large waveform-skew & phase-coherence shift despite small `mel_l1_db` (0.75 dB), confirming `VOXVOC01`'s high `dx_kurt=99.4` and flat `-2.08 dB/oct` tilt.

---

## 4. Wave 3 Actionable Findings

1. **Zero quarantine defects across all models:** Every A/B pair (14/14) and every `ursula sing` render (6/6) is `CLEAN` with zero `VACUUM_VOID`, `WHITE_HISS_OVERSHOOT`, `SPLICE_POPS`, or `CLIPPED` flags.
2. **VOXVOC02-P2 is a clear overall step up:** Compared to Probe, P2 cuts JEPA `composite_energy` by **-9.2%** overall (**-10.7%** on GTSinger), `mel_l1_db` by **-35.7%**, `waveform_skew_err` by **-23.4%**, and `tilt_drift` by **3x** (`1.17 -> 0.39`), while raising the `void_score` floor from `88.73 -> 93.41`. Compared to legacy `VOXVOC01` on `ursula sing`, P2 restores natural vocal spectral tilt (`-2.08 -> -3.80 dB/oct` on tenor, `-2.86 -> -3.66 dB/oct` on soprano), cuts `hayden_2` derivative kurtosis (`99.4 -> 68.8`), and lowers `E_res cv_mae` by `0.53–0.56 dB`.
3. **Three concrete Wave 3 targets exposed by ECHOGRAM + JEPA (invisible to Mel-L1 alone):**
   - **Temporal transition surprise regression on P2:** `transition_surprise_mean` rose **+55%** (`0.1678 -> 0.2599`) and `p95` rose **+42%** (`0.8102 -> 1.1528`, spiking to `1.984` on `04_gtsinger_0007`) from Probe to P2. Adding a JEPA/multi-frame temporal-coherence or delta-phase consistency term in Wave 3 directly targets this.
   - **VCTK speech 4–12 kHz overshoot:** `E_res ref_hf_4_12k_bias_db` is `+2.68 dB` on VCTK (`+3.39 dB` on `07_vctk_p225_0383`), vs `+0.49 dB` on GTSinger.
   - **Piriform shadow (`E_cp`, 4.3–5.2 kHz):** Accounts for **66% of P2's remaining ECHOGRAM penalty** (`3.28` of `4.99` total penalty pts).
