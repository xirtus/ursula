# MegaWave Plan — Ursula 10-Year Perfected Peak Compressed Into Executable Waves

**Slug:** `ursula-10yr-peak` · **Repo:** `xirtus/ursula` (`main` @ `dad4ef7`) · **Companion:** `pms-education`

---

## 1. Where Ursula Peaks in 10 Years (Best-Case, Unlimited Funding & Research)

If a world-class acoustics, ML, biomechanics, and systems team spent 10 years perfecting Ursula:
1. **Physics-First Living Instrument (Not a Black-Box Vocoder):** Every human voice and solo orchestral instrument runs on a **unified port-Hamiltonian exciter + neural-operator resonator**: exact glottal LF/body-cover collision (`Oq, Rk, Ra`), mucosal wave & vocal-fry diplophonia, Curle/Reynolds aeroacoustic jet turbulence locked to the glottal open phase, real-time 3D piriform/vallecula/nasal/bell cavity acoustics distilled via `MscaleFNO` (`arXiv:2606.08448`), Burgers brass shock-wave steepening, and Friedlander/Helmholtz bowed-string slip-stick friction (`arXiv:2505.18950`).
2. **True `<3 ms` Live MPE / Breath-Controller Performance:** Zero-buffer causal `X-Pred MeanFlow` (`arXiv:2609.12728`) acoustic predictor + causal `DLL-APNet`-class (`arXiv:2509.13667`) amplitude/phase vocoder running lock-free inside an audio thread (`<5%` of one CPU core, `<35 MB` RAM, `0` heap allocs per callback). Play a vocal or solo cello live from a MIDI keyboard, breath controller, or hummed mic line with imperceptible latency.
3. **1-Second Zero-Shot Identity + Editable Anatomy (`URSHELL1`):** Record 3 seconds of any singer, actor, or rare vintage violin → self-supervised `diffTLM` (`arXiv:2609.36737`) + `EGGCodec` (`arXiv:2508.08924`) infers the physical vocal tract shape (MRI-grounded via USC 75-speaker rt-MRI), glottal open quotient, and `<200 KB` `URSLORA1` residual identity shell — then lets you **age the voice, widen the pharynx, shift formant cavities, add husky fry, or morph 40% cello into 60% alto mid-note**.
4. **Perfect Verification & Zero Uncanny Valley:** Closed-loop perceptual + physical scoring combining pure-Rust 4-channel ECHOGRAM (`E_ih` void, `E_cp` piriform/closed-phase, `E_gap` splice clicks, `E_res` living surprise), `SomaAudioJepa`, `KAD` (`arXiv:2502.15602`), `Audiobox-Aesthetics` (`arXiv:2502.05139`), and `SingMOS-Pro`/`SongEval`.
5. **Open, Portable, Zero-Bloat Sovereignty:** Single `<2 MB` zero-dependency native library (`rlib`/`dylib`/AUv3/VST3/WASM) with data-only SHA-256-verified `.shell` packs and open `.oscore`/OpenSing scores.

---

## 2. How We Build the Core of That 10-Year Vision **NOW**

| 10-Year Capability | What's Fake Calendar Time (Build **NOW**) | True Long-Pole + Today Probe |
|---|---|---|
| **1-Step Clean Acoustic Flow** | Fix `flow2.rs` default `refine_steps: 0` (instant `+15–26%` Mel-L1 recovery!) + write `train_flow2_v2_meanflow.py` (`X-Pred MeanFlow`, un-detached joint loss, `E_ih+E_cp` supervision) | Full multi-million-step pretraining on `PTDB-TUG` + `EG-IPT` + `URMP` + `GTSinger` |
| **Physics-Grounded Voice & Instrument Engine** | Build zero-dep `crates/ursula-engine/src/physics.rs` reusing `pms-education/src/vocal.rs`: Fant LF glottal pulse, Dang–Honda piriform notch (`4.3–4.9 kHz`), Levine–Schwinger lip rad, cycle-sync breath (`35/65`), Burgers brass shock-warp, smooth `β`-bowed Helmholtz carrier | Full 3D `MscaleFNO` cavity PDE solver (distilled behind same interface) |
| **Zero-Latency DAW / Live Audio Thread** | Add `ursula_engine_sing_pcm` / `ursula_engine_free_pcm` zero-disk RAM buffer FFI + `(shell_sha256 → Arc<VoxVocosModel>)` LoRA cache + cached `PresetVault` + `double_track` & `seed` in `ffi.rs` | Sample-accurate causal `<5 ms` chunked ring-buffer vocoding (`DLL-APNet` twin) |
| **Safe, Instant `<200 KB` Neural Voice Clones** | Fix `vocos.rs` transactional `apply_urslora1` (zero partial-mutation corruption + duplicate-layer guard) + precomputed `FftPlan`/`Hann`/`dw_w_kc` cache | `EGGCodec` pseudo-GCI labels + `CAMPPlus` `<7M` timbre encoder trained on Colab |

---

## 3. Wave 1 Execution DAG (4 Strictly Disjoint Parallel Slices)

- **`M1` (`crates/ursula-engine/src/{flow2.rs,vocos.rs}`):** `refine_steps: 0` default + transactional `apply_urslora1` + duplicate-layer rejection + cached `FftPlan` / `Hann` / `dw_w_kc` & `RefinerArena` packed weights.
- **`M2` (`crates/ursula-engine/src/ffi.rs`, `include/ursula_ffi.h`):** `ursula_engine_sing_pcm` / `ursula_engine_free_pcm` zero-disk FFI + `(shell_sha256 → Arc<VoxVocosModel>)` & `PresetVault` caching + `double_track` & `seed` options.
- **`M3` (`crates/ursula-engine/src/{physics.rs,lib.rs,main.rs}`):** Zero-dep pure-Rust physical-acoustic engine (`LfGlottal`, `CycleSyncBreath`, `PiriformFossaFilter`, `LipRadiation`, `BurgersBrass`, `BowedHelmholtz`, `ReedValve`, `apply_physics_sculpt`) + `ursula physics-sculpt` CLI + `--physics` flag on `sing`.
- **`M4` (`python/{train_flow2_v2_meanflow.py,test_meanflow_loss.py}`):** `X-Pred MeanFlow` (`arXiv:2609.12728`) acoustic model trainer fixing all 3 bugs in `train_flow2_conformer.py` + fast live MPS/CPU/NumPy unit test.

*(Fresh zero-shared-history `GAP_AUDITOR` runs across all 4 slices before commit & push.)*
