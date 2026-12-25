# Moonshot Blueprint — `ursula-breakthrough`

- **Run Slug:** `ursula-breakthrough` (`main` @ `6d59cca`)
- **Invariants:** `crates/ursula-engine/Cargo.toml` stays strictly **`0` external crates**; all legacy C-ABI/CLI/model formats stay 100% backward compatible.

## Wild Bet Specifications & Falsification Micro-Benches (Gate 2)

### Bet 1: `M-AMX` — Zero-Crate Apple Silicon AMX `cblas_sgemm$NEWLAPACK`
- **Mechanism:** On `#[cfg(target_os = "macos")]`, link Apple's system `Accelerate.framework` (`#[link(name = "Accelerate", kind = "framework")]`) declaring `#[link_name = "cblas_sgemm$NEWLAPACK"]` directly in `nn.rs`. Dispatch row-major `CblasTrans` directly on `Linear.weight [out_f, in_f]` when `t_frames >= 4 && in_f >= 16 && out_f >= 16 && (t_frames * in_f * out_f) >= 65_536` (and for `Q@K^T` / `P@V` in `flow2.rs` + `embed_conv` in `vocos.rs`). Keep packed `8×8` NEON + `std::thread::scope` for non-macOS and tiny shapes.
- **Asymmetric Moat:** Deletes OC8 weight packing overhead AND stale-cache risk on macOS while hitting `1,100–1,560 GFLOP/s` on Apple M5 AMX with **0 Cargo dependencies**!
- **Kill Criterion:** E2E `T=170` min `< 25 ms` AND `T=704` min `< 110 ms` (on quiet M5), `max_abs_diff <= 1e-4` vs scalar, `114/114` tests PASS.

### Bet 2: `M-STREAM` — Zero-Retrain Phase-Continuous Chunked OLA `StreamingVocos`
- **Mechanism:** Add `StreamingVocosState` in `vocos.rs` carrying persistent `cycles: f64` (harmonic carrier phase), `Rng` (noise continuity), `392`-sample carrier history, `784`-sample iSTFT OLA tail, and `L_ctx` left mel/F0 ring buffer. Prime chunk 0 with `C_first = 1..2, R_ctx = 2` (`10 ms` lookahead), then stream `C = 2..4` frames per step (`10–20 ms` chunks).
- **Kill Criterion:** First-chunk compute `< 5 ms` (total live TTFA `< 18 ms` = `10 ms` lookahead + `5 ms` frame + `<3 ms` compute), chunk-to-chunk boundary discontinuity `< -55 dB` vs full-utterance `vocode()`, `E_ih == CLEAN`.

### Bet 3: `M-SVC` — Pure-Rust Zero-Sample Hum-to-Sing / Voice-to-Voice & Hum-to-Instrument Transfer
- **Mechanism:** New `crates/ursula-engine/src/svc.rs`: exact `python/mel.py` `[40..18000 Hz]` HTK-Slaney linear-`|X|` `ln(max(mel, 1e-5))` 80-mel extractor (`n_fft=1024, hop=240, pad=392`), `PitchEstimator` MPM-FFT F0, semitone pitch shift, fixed `40..18000 Hz` mel-axis formant shift (`presets.rs:2039` aligned!), optional `URSHELL1`/`URSLORA1` timbre & slider transfer, and selectable `VocoderCarrierMode` (`default|lf|brass|bowed|reed`) through `VOXVOC02-OMNI-SUPER-v2`.
- **Kill Criterion:** Pure-Rust mel extractor matches exact `python/mel.py` formula to `< 1e-4` max-abs-diff; live WAV → `ursula svc` → WAV round-trip runs in `< 60 ms` (`T=170`), `E_ih == CLEAN`, audible & measured pitch/formant/carrier shift.

### Bet 4: `M-MORPH` — True Continuous Frame-Rate Timbre, 2D Bilinear Vowel & Pitch-Curve Morphing
- **Mechanism:** Add `pub morph: Option<MorphControl>` (`None` = bit-exact bypass) to `Flow2Params` in `flow2.rs`: per-frame `singer_blend` lerp (`start_blend → end_blend`), continuous 2D bilinear vowel embedding interpolation across 4 anchor corners (`aa`, `iy`, `eh`, `uw`) at `200 Hz`, and smooth F0 pitch-bend cents envelope. Expose continuous `vowel_xy` in Studio's 2D XY pad & CLI `--vowel-xy x,y` / `--morph-to`.
- **Kill Criterion:** `morph == None` is `0.0` bit-exact; sweeping `(0,0) → (1,1)` shifts spectral centroid smoothly without discontinuity; `114+` tests PASS.
