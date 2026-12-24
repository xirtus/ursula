# MaxValue EV Ledger — `ursula-10yr-peak`

- **Repo:** `xirtus/ursula` (`main` @ `dad4ef7`) · **Companion:** `pms-education` (pure-Rust physical modeling DSP + ECHOGRAM + `SomaAudioJepa`)
- **Formula:** `EV = (User_Impact × Ecosystem_Unlock × Ship_Probability) / Critical_Path_Cost` (`1–5` each; stop bar: **`EV ≥ 10`**)
- **Research Briefs:** [DEEPREACH_PHYSICS.md](../../moonshots/ursula-10yr-peak/DEEPREACH_PHYSICS.md) (30+ verified citations) · [DEEPREACH_DATA_AND_MODELS.md](../../moonshots/ursula-10yr-peak/DEEPREACH_DATA_AND_MODELS.md) (zero-overlap datasets & 2025–2026 architectures)

## Ranked Portfolio Table

| Rank | ID | Candidate Move | Skill | I | E | P | C | EV | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `M1` | **Fix `flow2` refiner regression (`refine_steps=0` default)** + **Transactional `URSLORA1` validation** (fixes partial-mutation corruption bug, dup-layer check) + **Precomputed `FftPlan` / `Hann` / `dw_w_kc` & `RefinerArena` cache** | `kintsugi` | 5 | 4 | 5 | 1 | **100.0** | **WAVE 1 (NOW)** |
| 2 | `M2` | **Zero-Reload FFI Turbo + In-RAM PCM Streaming (`ursula_engine_sing_pcm`)** + `(shell_sha256 → Arc<VoxVocosModel>)` LoRA cache + cached `PresetVault` + `double_track` & `seed` in FFI | `moonshot` + `kintsugi` | 5 | 5 | 5 | 2 | **62.5** | **WAVE 1 (NOW)** |
| 3 | `M3` | **Zero-Dep Pure-Rust Physical Acoustics Engine (`physics.rs`)** reusing `pms-education/src/vocal.rs` + `DEEPREACH_PHYSICS`: Fant LF glottal pulse, Dang–Honda piriform-fossa notch (`4.3–4.9 kHz`), Levine–Schwinger lip rad, cycle-sync breath (`35/65`), Burgers brass shock-warp, smooth `β`-bowed Helmholtz carrier + `--physics` CLI | `moonshot` + `kintsugi` | 5 | 4 | 5 | 2 | **50.0** | **WAVE 1 (NOW)** |
| 4 | `M4` | **`VOXFLOW3` Next-Gen `X-Pred MeanFlow` Trainer (`arXiv:2609.12728`)**: fixes detached `base_mel`, bimodal `zero_r0_prob=0.25`, `sigma` mismatch, unclamped `dur_out`, adds `E_ih + E_cp` piriform supervision, 1–2 step streaming export | `moonshot` | 5 | 4 | 4 | 2 | **40.0** | **WAVE 1 (NOW)** |
| 5 | `M5` | **`UrsulaGlass` Streaming & Physics Upgrade**: wire `ursula_engine_sing_pcm` into `AVAudioEngine` (zero disk WAVs!), `double_track` via FFI, multi-model handle cache, physics sculpt controls | `amok` | 4 | 4 | 4 | 2 | **32.0** | **WAVE 2** |
| 6 | `M6` | **Headless Colab `VOXFLOW3` MeanFlow Training** on `GTSinger` + `VCTK` + `PTDB-TUG` (48 kHz + EGG!) + `EG-IPT` (96 kHz guitar) + `URMP` (48 kHz classical stems) | `moonshot` | 5 | 4 | 3 | 3 | **20.0** | **NEXT_WAVE (GPU)** |
| 7 | `M7` | **Causal `DLL-APNet`-style `<15 ms` Streaming `VOXVOC-LITE`** + `diffTLM` (`arXiv:2609.36737`) / `torchlpc` (`arXiv:2406.05128`) training prior + `MERT` / `KAD` eval | `moonshot` | 5 | 4 | 3 | 4 | **15.0** | **TRUE_LONG_POLE** |
| 8 | `M8` | **Full 3D `MscaleFNO` Cavity/Bell Surrogate** + real-time MRI/EGG articulatory inversion (USC 75-speaker rt-MRI + PTDB-TUG + SingBAP) | `moonshot` | 5 | 3 | 2 | 5 | **6.0** | **PARKED (10-Yr)** |

## Stop-Loss & Guardrails
- `crates/ursula-engine/Cargo.toml` stays strictly **`0` external runtime crates**.
- Preserve 100% backward compatibility with `VOXVOC01`, `VOXVOC02`, `VOXFLOW2`, `URSHELL1`, `URSLORA1`, and legacy CLI flags.
- Fresh zero-shared-history `GAP_AUDITOR` gate required before closing Wave 1 (`0 P0 / 0 P1`).
