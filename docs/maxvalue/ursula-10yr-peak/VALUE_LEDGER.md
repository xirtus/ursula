# MaxValue EV Ledger — `ursula-10yr-peak`

- **Repo:** `xirtus/ursula` (`main`) · **Companion:** `pms-education` (pure-Rust physical modeling DSP + ECHOGRAM + `SomaAudioJepa`)
- **Formula:** `EV = (User_Impact × Ecosystem_Unlock × Ship_Probability) / Critical_Path_Cost` (`1–5` each; stop bar: **`EV ≥ 10`**)
- **Research Briefs:** [DEEPREACH_PHYSICS.md](../../moonshots/ursula-10yr-peak/DEEPREACH_PHYSICS.md) (30+ verified citations) · [DEEPREACH_DATA_AND_MODELS.md](../../moonshots/ursula-10yr-peak/DEEPREACH_DATA_AND_MODELS.md) (zero-overlap datasets & 2025–2026 architectures)
- **Wave Reviews:** [Wave 2 Review](../../amok/ursula-10yr-peak-w2/review.html) · [Wave 3 Review](../../amok/ursula-10yr-peak-w3/review.html)

## Ranked Portfolio Table (Post-Wave 3 Re-Score)

| Rank | ID | Candidate Move | Skill | I | E | P | C | EV | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `M1` | **Fix `flow2` refiner regression (`refine_steps=0` default)** + **Transactional `URSLORA1` validation** + **Precomputed `FftPlan` / `Hann` / `dw_w_kc` & `RefinerPack` cache** | `kintsugi` | 5 | 4 | 5 | 1 | **100.0** | **DONE (Wave 1 · `bd3af24`)** |
| 2 | `M2` | **Zero-Reload FFI Turbo + In-RAM PCM Streaming (`ursula_engine_sing_pcm`)** + `(shell_sha256 → Arc<VoxVocosModel>)` LoRA cache + cached `PresetVault` + `double_track` & `seed` in FFI | `moonshot` + `kintsugi` | 5 | 5 | 5 | 2 | **62.5** | **DONE (Wave 1 · `bd3af24`)** |
| 3 | `M3` | **Zero-Dep Pure-Rust Physical Acoustics Engine (`physics.rs`)**: Fant LF glottal pulse, Dang–Honda piriform-fossa notch (`4.3–4.9 kHz`), Levine–Schwinger lip rad, cycle-sync breath (`35/65`), Burgers brass shock-warp, smooth `β`-bowed Helmholtz carrier + `--physics` CLI | `moonshot` + `kintsugi` | 5 | 4 | 5 | 2 | **50.0** | **DONE (Wave 1 · `bd3af24`)** |
| 4 | `M4` | **`VOXFLOW3` Next-Gen `X-Pred MeanFlow` Trainer (`arXiv:2609.12728`)**: fixes detached `base_mel`, bimodal `zero_r0_prob=0.25`, `sigma` mismatch, unclamped `dur_out`, adds `E_ih + E_cp` piriform supervision, 1–2 step streaming export (`-51.3%` Mel-L1 live MPS toy5) | `moonshot` | 5 | 4 | 4 | 2 | **40.0** | **DONE (Wave 1 · `bd3af24`)** |
| 5 | `M5` | **`UrsulaGlass` Streaming & Physics Upgrade + Studio Physics Sculpt + Dataset/MeanFlow Factory**: zero-disk `AVAudioEngine` PCM streaming, 3-model LRU cache, Studio Physics Sculpt pill bar, `fetch_wave2_datasets.py` + `run_ursula_headless_meanflow.sh` | `amok` | 4 | 4 | 4 | 2 | **32.0** | **DONE (Wave 2 · `57da6f0`)** |
| 6 | `M5b` | **100% Zero-Disk Physics FFI + Live CoreMIDI & Glass Piano + `VOXVOC02` Analytic LF & Phase-Mod Noise Flags**: `ursula_physics_sculpt_pcm` (`0.604 ms` in-place), `ursula_engine_play_note_pcm` (`425.6 ms` warm), `FLAG_LF_CARRIER` (`-14.16 dB` HF rolloff), `FLAG_PHASE_MOD_NOISE` (`+5.41 dB` open/closed), 2-octave CoreMIDI `PianoKeyboardView`, pure-Swift WAV export + `.oscore` YAML/JSON import | `amok` + `kintsugi` | 5 | 4 | 5 | 2 | **50.0** | **DONE (Wave 3 · ZERO_GAP_SIGNOFF)** |
| 7 | `M6` | **Headless Colab `VOXFLOW3` MeanFlow Full Training** on `GTSinger` + `VCTK` + `PTDB-TUG` (48 kHz + EGG) + `EG-IPT` (96 kHz guitar) + `URMP` (48 kHz classical stems) | `moonshot` | 5 | 4 | 3 | 3 | **20.0** | **NEXT_WAVE (Requires Colab GPU Run + Corpus Staging)** |
| 8 | `M7` | **Causal `DLL-APNet`-style `<15 ms` Streaming `VOXVOC-LITE`** + `diffTLM` (`arXiv:2609.36737`) / `torchlpc` (`arXiv:2406.05128`) training prior + `MERT` / `KAD` eval | `moonshot` | 5 | 4 | 3 | 4 | **15.0** | **TRUE_LONG_POLE (Multi-Session GPU R&D)** |
| 9 | `M8` | **Full 3D `MscaleFNO` Cavity/Bell Surrogate** + real-time MRI/EGG articulatory inversion (USC 75-speaker rt-MRI + PTDB-TUG + SingBAP) | `moonshot` | 5 | 3 | 2 | 5 | **6.0** | **PARKED (10-Yr Horizon)** |

## Verified Wave 3 Receipts (M5 arm64)
- **Zero-Dep Engine Invariant:** `cargo tree --edges normal` → `ursula-engine v0.2.0` (`0` external runtime crates).
- **Test & Compiler Suite:** `cargo build --release` (`0` warnings), `cargo test --release` (`87 passed; 0 failed`), `cc` & `c++ -x c++-header` `-Wall -Wextra -Werror` clean, `swift build -c release` (Swift 6.0, `0` errors, `0` warnings).
- **Live M5 FFI E2E (`libursula_engine.dylib` + `ursula_flow2_29.bin` + `ursula_vocos_v2_48k.bin`):**
  - One-time engine load: **`27.8 ms`** (`0 ms` model reload thereafter)
  - 6/6 piano vowels (`aa`, `iy`, `ih`, `ow`, `uw`, `l aa`): **PASS** (`425.6 ms` fastest warm `0.650 s` note = `0.655× RTF`)
  - In-RAM `ursula_physics_sculpt_pcm` (`operatic_ring` @ 48 kHz): **`0.604 ms` mean** (`0.302–0.845 ms`)
- **Signed Native Bundle:** `dist/UrsulaGlass.app` (`4.7M` arm64, `885K` `libursula_engine.dylib`, `2.4M` `UrsulaGlass`, `1.4M` `ursula`, `codesign --verify --deep --strict`: OK).
- **Adversarial Audit:** Fresh zero-shared-history `GAP_AUDITOR` caught & verified closed `1 P0` (CoreMIDI raw-pointer unaligned packet iteration) + `2 P1` (canonical ARPAbet vowel mapping + `.oscore` UTF-8 BOM stripping) → **`ZERO_GAP_SIGNOFF`**.

## Stop-Loss & Decision
All unblocked local engineering moves (`M1`, `M2`, `M3`, `M4`, `M5`, `M5b`) are now **100% shipped & verified**. Remaining moves (`M6` full Colab GPU MeanFlow pretraining, `M7` causal `<15 ms` vocoder R&D) require dedicated multi-hour GPU training runs (`NEXT_WAVE` / `TRUE_LONG_POLE`), while `M8` sits below the `EV ≥ 10` bar (`6.0`). Stopping cleanly at the portfolio local optimum.
