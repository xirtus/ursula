# Ursula Top-Notch Voice Quality Plan

**Status:** research + planning document, written 2026-12-15.
**Scope:** `xirtus/ursula` singing synthesis, not the MOSSlanding speech-TTS app.
**Baseline:** `models/ursula_flow2_22.bin` + `models/ursula_vocos_48k.bin`
(the vocoder is byte-identical to `vox/neural/nsf_flow/models/vox_vocos_48k.bin`).

---

## 1. Short version

Ursula is **already a native 48 kHz PCM engine**. Its signal path is:

```
MIDI/lyrics/CC -> VOXFLOW2 (Conformer + shallow flow refiner)
              -> 80-bin log-mel + F0 at 200 Hz
              -> VOXVOC01 (16-harmonic + noise HNM vocoder, ConvNeXt, OLA iSTFT)
              -> 48 kHz 16-bit PCM WAV
```

It has **no RVQ codebooks, no LLM, no sampling temperature/top-p, no reference-audio
conditioning, no Opus/WebRTC stage, and the Studio does not enable AGC/noise
suppression**. Therefore the four bottlenecks in the MOSSlanding comparison
(downsampling, codebook starvation, sample-clock mismatch, decoding temperature)
do not explain Ursula's sound. Changing those things will not fix it.

The measured problems are inside the two neural stages:

1. **The vocoder reproduces the spectrum but not the waveform phase.**
2. **The harmonic carrier covers only 16 harmonics**, leaving most of the high band
   without a harmonic model, and its unit-phasor normalization assigns arbitrary
   phases to bins that contain only carrier leakage.
3. **The training objective is magnitude-only** (Mel-L1 + magnitude MR-STFT), with
   only a small adversarial term, so phase/aperiodicity are weakly supervised.
4. **The acoustic model and released-model selection are not quality-gated.**
   Studio defaults to the 29-voice expansion for *all* voices, but that expansion's
   own report shows regression on the original 22 voices.

The fix order is therefore: (a) fix model routing and evaluation, (b) upgrade the
HNM carrier and phase-aware training, (c) clean and rebalance the corpus, then
(d) decide whether the 32 MB pure-Rust ceiling is enough.

---

## 2. What the code and artifacts actually show

### 2.1 The output chain is not truncating or degrading sample rate

* `crates/ursula-engine/src/wav.rs` writes raw PCM WAV at the model's sample rate.
* All studio A/B clips and renders inspected are **48,000 Hz PCM** (`pcm_s16le`).
* `studio/index.html` creates `AudioContext`, `GainNode`, analyzers and
  `createBufferSource`; it has no `getUserMedia`, `noiseSuppression`,
  `echoCancellation`, `autoGainControl`, Opus encoder, or low-bitrate intermediate.
* `studio/ursula_server.py` calls the Rust binary and serves its WAV; no resampling
  or codec step on the server.

So the MOSSlanding-inspired remediation items 1 and 2 ("force 24/48 kHz", "disable
AGC/noise suppression") are already satisfied or not applicable. A 48 kHz file
can still *sound* narrowband, and that is a model/carrier problem, not a clock
problem.

### 2.2 Vocoder matches spectral envelope but changes phase/fine structure

The only ground-truth copy-synthesis A/B in the family is in `vox`:
`docs/ab_clips/vocos_g1_<voice>_{ref,new_vocos,old_nsf}.wav`. The new-vocos clips
are produced from the *reference's own* mel + F0, so this isolates VOXVOC01.

Measured on those pairs:

| Held-out clip | HF RMS / RMS (ref -> vocos) | ZCR Hz (ref -> vocos) | 6-10 kHz band (ref -> vocos) |
|---|---:|---:|---:|
| GTSinger EN-Alto-1 | 0.168 -> 0.159 | 3372 -> 3347 | -20.3 -> -21.3 dB |
| GTSinger EN-Tenor-1 | 0.077 -> 0.077 | 1522 -> 1408 | -28.7 -> -29.0 dB |
| NUS-48E MCUR sing | 0.133 -> 0.132 | 2731 -> 2794 | -29.5 -> -30.1 dB |
| Ref Synth `chiffon` | 0.122 -> 0.122 | 1257 -> **3854** | -29.7 -> -30.2 dB |
| Ref Synth `flannel` | 0.142 -> 0.142 | 1564 -> **3986** | -26.7 -> -27.5 dB |
| Ref Synth `organdy` | 0.158 -> 0.158 | 2134 -> **4323** | -36.4 -> -37.5 dB |

The spectral envelope and high-frequency energy are essentially identical; the
waveform's zero-crossing structure is not. For the bright/soprano material, the
zero-crossing rate is **2.6-3.1x** the reference at the same power spectrum. That
is the signature of a phase-vocoded, noise-like waveform: it can measure well on
Mel-L1 and still have the metallic/phasey timbre that listeners call "tin-like".
The `old_nsf` clips are darker (lower ZCR, thinner high band), which is a
different failure mode, not the target.

### 2.3 The HNM carrier has an architectural ceiling

`VOXVOC01` in `crates/ursula-engine/src/vocos.rs`:

* `generate_harmonic_carrier` sums harmonics `1..=n_harmonics` with fixed
  `1/sqrt(h)` amplitudes and zero starting phase (`sin(h * phi)`);
* `n_harmonics` is locked to **16** in `python/train_vocos_48k.py`;
* `stft_unit_phasor_frame_major` normalizes **every** STFT bin to unit magnitude
  (`S / (|S| + 1e-6)`), including bins where the 16-harmonic signal has only
  window leakage.

Coverage at typical sung F0:

| F0 | 16th harmonic | 64th harmonic | Needed for 18-22 kHz |
|---:|---:|---:|---|
| 80 Hz (bass) | 1.28 kHz | 5.12 kHz | 225+ |
| 147 Hz (tenor) | 2.35 kHz | 9.4 kHz | 122+ |
| 330 Hz (alto) | 5.28 kHz | 21.1 kHz | 55+ |
| 392 Hz (soprano) | 6.27 kHz | 25.1 kHz (clamped) | 46+ |

Everything above the 16th harmonic is represented by `U_noise` or by normalized
carrier leakage. That is exactly where natural vocal timbre (singer's formant,
breath, sibilance, air) lives, and it is also the setting where the copy-synthesis
ZCR mismatch is largest. More harmonics is a high-leverage, low-architecture-risk
experiment because `n_harmonics` is already a per-model header field in Rust.

### 2.4 The loss does not directly supervise phase

Both generator losses are magnitude-only:

* `F.l1_loss(mel_fake, mel_real)` (Mel-L1);
* `MultiResolutionSTFTLoss` imported from
  `vox/neural/nsf_flow/train_nsf_hifigan.py`: it uses only `mag_r` and `mag_f`
  (spectral convergence + log-magnitude L1), never the complex STFT or phase.
* The adversarial term is weighted far below the spectral losses
  (45*Mel + 15*MR-STFT vs 1*adv + 2*FM) and is the only phase-sensitive pressure
  through the MPD (and MRD is magnitude-based).

The predicted phase rotation `P_vt` therefore receives weak, indirect supervision.
That explains how the vocoder can match the reference envelope while producing a
waveform with 2-3x the reference ZCR.

### 2.5 Corpus and validation are thin for a "studio-grade" claim

* Vocoder corpus: **65% human / 35% Ref Synth**; human is GTSinger + NUS-48E singing.
  NUS-48E is mostly **44.1 kHz** in the manifest and is upsampled to 48 kHz; only
  GTSinger is natively 48 kHz. The 48 kHz target is therefore not fully supported
  by 48 kHz human truth.
* Custom ingest applies side-cancellation de-reverb and RMS normalization; the
  recording prompt sheet itself warns that aggressive denoising causes metallic
  artifacts in 2-8 kHz. Synthetic-voice and de-reverberation residue must be
  audited, not assumed clean.
* Validation is **6 clips** (3 human + 3 Ref Synth in the vocoder summary), with
  checkpoint selection by weighted Mel-L1/MR-STFT. There is no blind listening
  gate and no phase/harmonicity metric.
* The 29-voice expansion ran **2,200 steps in 9.2 minutes** from the 22-voice
  checkpoint, with 55% Custom-7 data. Each Custom voice has only ~77-303 s total.
  `models/ursula_flow2_29_report.json` reports, on its own held-out metrics:

  | Base-22 metric (step 0 -> best) | Delta |
  |---|---:|
  | base Mel-L1 | 0.7498 -> 0.7638 (**+0.0140 worse**) |
  | end-to-end Mel-L1 | 0.8437 -> 0.8816 (**+0.0379 worse**) |
  | HF Mel-L1 | 0.7432 -> 0.7748 (**+0.0316 worse**) |
  | F0 cents MAE | 44.88 -> 45.34 (**+0.46 worse**) |
  | UV accuracy | 96.49 -> 96.27 (**-0.22 pp**) |

  The "best" checkpoint is the last step, i.e. still moving. This is a regression,
  not zero-forgetting, regardless of what other docs call it.

### 2.6 Studio defaults can hide or worsen quality

* `studio/ursula_server.py` clamps `refine_steps` with default **0** for presets and
  requests; the CLI default is **8**.
* In a controlled 2.5 s note render (same model, seed, and controls):
  * Alto MIDI 64: refine 0 -> 8 raised spectral centroid **695 -> 852 Hz** and
    lowered harmonic-to-noise proxy **19.5 -> 17.8 dB**.
  * Chiffon MIDI 64: centroid **864 -> 949 Hz**, HNR **19.5 -> 15.3 dB**.
  More refine steps currently mean *brighter and noisier*, not automatically more
  natural. The Studio is not using the CLI default and nobody has a listening gate
  for either.
* Studio prefers `ursula_flow2_29.bin` for all voices; the README still describes
  22 active / 29 pending. The stale docs and the regression above interact.

### 2.7 Evidence that "thin + hissy" is also an acoustic-model issue

Generated outputs can be much thinner/brighter than the human target even when
the vocoder's copy-synthesis is spectrally faithful. Example: a single sustained
MIDI 64 note with the same settings:

| Voice | Energy < 200 Hz | 6-10 kHz band | HF/HNR proxy |
|---|---:|---:|---:|
| GTSinger EN-Alto-1 | -31.3 dB | -37.9 dB | 19.5 dB |
| Ref Synth Chiffon | **-51.2 dB** | **-26.4 dB** | 19.5 dB |

The Ref Synth/Custom timbres are deliberately "crisp", but 20 dB less low chest and
11 dB more 6-10 kHz is the thin, shiny side of tin-like. The flow model and its
training balance decide which spectral envelope gets sent to the vocoder; the
vocoder then renders that envelope with noise-like high-band phase. Both stages
need work.

---

## 3. Root-cause ranking

| Rank | Cause | Confidence | Primary evidence |
|---:|---|---|---|
| 1 | Phase/fine structure not learned; HNM uses fixed carrier + magnitude-only loss | high | ZCR 2.6-3.1x at identical spectrum; loss code |
| 2 | Fixed 16-harmonic carrier; unit-phasor leakage in high bands | high | carrier code + F0 coverage table |
| 3 | Corpus quality/balance (35% synth, 44.1k NUS upsampled, Custom de-reverb) and tiny validation | medium-high | training config, manifest, ingest code |
| 4 | Acoustic-model regression / bad model routing and Studio defaults | high (for 29 model) | 29-voice report; server defaults |
| 5 | Refiner steps used without listening gate | medium | controlled note probe |
| - | Sample-rate truncation, RVQ/quantization, WebRTC filters, decoding temperature | ruled out for ursula | code and file inspection |

### What to do with the MOSSlanding plan

MOSSlanding is a **speech TTS desktop launcher** around MOSS-TTS. Ursula is a
**controllable singing synthesizer**. Routing Ursula's singing through a TTS
endpoint would replace the product, not repair it, and would not preserve its
score-level F0/phoneme/expression control or its zero-sample pure-Rust property.
Keep them separate:

* Use MOSSlanding as a **perceptual reference** for spoken voice only.
* If a shared daemon is wanted for a voice-agent product, expose MOSS-TTS on a
  separate `/v1/audio/speech` service for **speech**; leave Ursula's 48 kHz engine
  as the singing path.
* The MOSS settings in the proposal (`temperature=0.8-1.0`, `top_p=0.9-0.95`,
  reference clips, etc.) have no counterpart in Ursula. Also verify them against
  the shipped MOSSlanding code before applying them there: its backend defaults
  are temperature 1.7, top_p 0.8, top_k 25, repetition_penalty 1.0.

---

## 4. Phased plan

### Phase 0 — Freeze a quality bench (0.5-1 day)

Do this before any retraining; otherwise the existing metrics will keep saying
"better" while the timbre gets worse.

Deliverables:

1. **Copy-synthesis bench** (vocoder only): fixed held-out clips (human + bright
   synthetic + low male + high female), reference and vocoder output, same
   normalization, no cherry-picking. Reuse the `vox` A/B manifest.
2. **Score-only bench** (flow + vocoder): fixed lyrics/notes/controls across all
   29 voices and both models; report per voice and pooled.
3. **Metrics** (in addition to Mel-L1 / MR-STFT):
   * phase: phase-increment loss or complex-STFT phase error, weighted by
     magnitude; ZCR ratio vs reference;
   * harmonicity: HNR / harmonic-to-noise energy ratio in voiced frames, by band;
   * timbre balance: energy in <200 Hz, 200-1k, 1-3k, 3-6k, 6-10k, 10-16k, >16k
     relative to total; spectral tilt;
   * timing/expression: F0 cents, voiced/unvoiced accuracy, energy error, duration;
   * runtime and Rust/PyTorch parity.
4. **Blind listening page**: randomized, loudness-matched, reference/original
   available, naturalness + similarity ratings, per-listener analysis. Metrics do
   not establish preference.
5. Store results in a versioned JSON next to the models; freeze seeds and splits.

Gate: the bench reproducibly reports the current Phase 1 problems (baseline
numbers above) and includes at least 6 held-out voices with ground-truth audio.

### Phase 1 — Ship-safe fixes, no retraining (1 day)

1. **Route base voices to the 22-voice model** until the 29-voice checkpoint is
   fixed. Concretely, in `studio/ursula_server.py` select:
   * singer id 0-21 -> `models/ursula_flow2_22.bin`
   * singer id 22-28 -> `models/ursula_flow2_29.bin`
   The binary supports both; only the server's single "active flow" selection and
   the CLI's caller choice need to change. Alternatively keep 22 as the global
   default and mark Custom voices preview until retrained.
2. **Make Studio defaults explicit and tested**: choose `refine_steps` (0 vs 4 vs 8)
   from the Phase 0 listening bench, per voice group if necessary; stop silently
   hard-coding 0 for every preset. Expose the value in the exported render
   metadata.
3. **Fix the documentation/state drift**: README says 22 active / 29 pending;
   Studio prefers 29; the 29 report shows base-22 regression. Updating these
   claims is a quality action, not cosmetic.
4. **Add 24-bit or 32-bit float WAV export** (optional mode, keep 48 kHz) and an
   optional peak-safe loudness normalization. Current 16-bit files are quiet
   (many peaks around -10 dBFS); quiet files invite users to add gain to a noisy
   high band.
5. **Keep the 48 kHz path untouched.** Do not add sample-rate conversion or
   noise-suppression filters.

Gate: same or better blind preference for base voices, no metric regression, docs
consistent with the model actually served.

### Phase 2 — Vocoder V2: harmonics + phase supervision (2-5 days)

This is the highest-leverage timbre work. VOXVOC01 training took only ~40 minutes
for 12,000 steps on this M5 MPS, so multiple experiments are cheap.

#### 2A. Expand the harmonic carrier

* Raise `n_harmonics` from 16 to an adaptive/fixed value that covers the band
  actually used. Start with **64** (fast check) and **256** (or per-frame
  `min(256, floor(22000 / f0))`); for low male F0, 64 is still only ~5 kHz.
* Use the existing header field for the new value; keep loader support for old
  models. The Rust carrier loop needs phase-recurrence or a table-driven
  oscillator so 256 harmonics remain cheap (current per-sample `sin` per harmonic
  would hurt RTF).
* Ensure `U_harm` is meaningful only where harmonics exist; do not normalize
  near-zero leakage bins to unit magnitude. Add an explicit harmonic-coverage
  mask or floor the carrier magnitude before normalization.

#### 2B. Supervise phase and aperiodicity

* Add a **phase-aware loss** on the same STFT grid (complex STFT loss or weighted
  `1 - cos(phase_pred - phase_ref)`), with weights by magnitude and harmonicity.
* Add a **harmonicity/aperiodicity target**: derive a target `alpha` (or
  harmonic mask) from the reference using the known F0 and supervise the mix
  logits. This prevents the model from explaining away high bands as noise.
* Keep Mel-L1 and magnitude MR-STFT; keep/raise waveform-domain adversarial
  pressure only after checking it does not reintroduce hiss.
* Evaluate all changes on the copy-synthesis bench, especially bright synthetic
  voices where the ZCR mismatch is largest.

#### 2C. Clean the corpus

* For the vocoder, raise the real-human share (target >= 80%); keep GTSinger as
  48 kHz truth; audit NUS-48E 44.1 kHz upsampling and consider a clean 48 kHz
  subset/re-capture.
* Audit Custom side-cancellation/de-reverb output by comparing dry reference vs
  processed; exclude phrases with metallic/denoise residue. The prompt sheet's
  warning about de-noising in 2-8 kHz applies to the vocoder's own corpus.
* Split by song/singer, not by random crop; include per-voice held-out metrics.
* Increase token budget if needed: new Custom voices at 77-303 s are too short to
  support a "studio-grade" claim for each.

#### 2D. Retrain and gate

* Train VOXVOC02 (or VOXVOC01+harmonics) for 12k+ steps, at least 2 seeds, and
  select by the new composite + listening, not Mel-L1 alone.
* Rust parity: <1e-4 waveform MAE against PyTorch; update
  `models/ursula_vocos_48k.bin` contract only after gate.
* Gate: no regression in Mel/MR-STFT; ZCR within ~10% of reference on held-out
  bright voices; improved harmonicity and phase metric; blind preference over
  baseline on pre-registered clips.

### Phase 3 — Acoustic model, voices and expression (3-7 days)

The vocoder cannot fix a thin/unnatural mel. Work on VOXFLOW2 after Phase 2 (or in
parallel on a copy that does not block it):

1. **Repair the 29-voice regression**: train the Custom voices with stronger
   regularization/replay, validate on base-22 and Custom-7 separately, and do not
   promote a checkpoint that worsens base-22 e2e Mel/HF/F0. Consider separate
   adapters/shells for the 7 new voices instead of overwriting the base model.
2. **Per-voice quality floor**: grade every voice on the Phase 0 bench; hide or
   label preview voices that fail. The 29 voices are not equally supported by
   their data.
3. **Collect more dry 48 kHz audio** per voice using
   `docs/STUDIO_RECORDING_PROMPT_SHEET.md`; avoid de-reverb/denoise artifacts;
   ensure text/phoneme labels are accurate.
4. **G2P/lyric accuracy**: the repo has a 42-phoneme built-in G2P and a CMUdict
   vendor asset in Studio. Add lexicon-backed pronunciation for English/Swedish,
   OOV rules, and regression tests for real lyric lines. This addresses "cheap"
   diction/pronunciation even when timbre is fixed.
5. **Expression**: tune the flow refiner (steps/sigma) with listening, add
   multi-take seed selection for critical lines, and validate vibrato, breath,
   dynamics and consonant timing against references. "More steps" is not a
   quality policy.
6. **Low-F0 resolution check**: 1024-point STFT at 48 kHz has 46.9 Hz bins;
   harmonics of an 80-165 Hz voice are less than 3.5 bins apart. If Phase 2 helps
   high voices but not low male voices, evaluate a larger analysis STFT (e.g.
   2048/4096) for the carrier/harmonic path while keeping the synthesis hop.

### Phase 4 — Quality-ceiling decision (only after Phase 2/3 results)

If the pure-Rust, ~32 MB, VOXVOC/HNM design still trails a strong reference in
blind tests, make an explicit product decision instead of endless parameter work:

* **Keep the compact path** and accept a lower naturalness ceiling (then avoid
  "studio-grade"/MOSSlanding-equivalence claims).
* **Hybrid**: keep the HNM harmonic core and add a small pure-Rust neural
  residual for high-band/transient phase; this preserves zero dependency but
  grows the model and complicates the contract.
* **Quality-first backend**: adopt a larger neural vocoder / audio codec decoder
  (compiled or external) for a "studio" tier, while keeping Ursula's compact
  zero-sample path as the default. This is a different product/architecture class,
  not a tuning change.
* **Speech vs singing**: if the real use case is natural spoken replies, use a
  separate MOSS-TTS service for speech and stop judging the singing engine
  against a speech model. No shared endpoint should silently substitute one for
  the other.

---

## 5. Verification gates (suggested)

| Gate | Change | Must pass |
|---|---|---|
| G0 | Bench exists | Reproduces baseline copy-synth + score-only numbers; blind page works |
| G1 | Model routing/defaults | Base 22 outputs come from base model; no metric or blind regression; docs match |
| G2 | Harmonics | Copy-synth ZCR ratio closer to 1; phase metric improves; no Mel/MR-STFT regression |
| G3 | Phase supervision | Same as G2 plus blind preference > 60% vs G2 baseline on pre-registered set |
| G4 | Corpus/flow retrain | Per-voice no regression; Custom-7 gain does not cost base-22; pronunciation tests pass |
| G5 | Final | Listeners, not metrics alone, prefer new model; runtime/parity/format checks pass |

Numbers are starting targets, not promises; the listening panel is the final gate.

---

## 6. First three actions

1. Stop serving the 29-voice checkpoint globally; route base-22 voices to
   `ursula_flow2_22.bin` and record the 29 report regression in the Studio/readme.
2. Add the Phase 0 bench (phase/harmonicity/band metrics + blind listen) and run it
   on the current files, so every later claim is comparable.
3. Prototype the harmonic expansion + phase-aware loss in `vox` first (it already
   has the ground-truth copy-synthesis room), train a 40-minute checkpoint, and
   only then port the winning contract to Ursula's Rust loader.

---

## 7. Files that will be touched

Runtime and model contract:

* `crates/ursula-engine/src/vocos.rs` — carrier harmonics, coverage mask, phase
  handling, header/loader compatibility.
* `crates/ursula-engine/src/flow2.rs` — only if refiner/flow behavior changes.
* `crates/ursula-engine/src/wav.rs` — optional 24-bit/float export.

Training and evaluation:

* `python/train_vocos_48k.py` — harmonic count, phase/aperiodicity losses, corpus
  mix, selection metric.
* `python/mel.py` — only if analysis resolution changes.
* `python/expand_ursula_29.py` / `python/train_flow2_conformer.py` — per-voice
  validation and anti-forgetting selection.
* `vox/neural/nsf_flow/train_nsf_hifigan.py` — `MultiResolutionSTFTLoss` lives
  here and is imported by Ursula; either extend it or add a Ursula-local
  phase-aware loss.

Product and docs:

* `studio/ursula_server.py` — per-voice model routing, refine defaults, export
  options.
* `studio/index.html` / `studio/ursula_server.py` — expose quality settings and
  show which model/settings produced a render.
* `README.md`, `docs/URSULA_EXPANSION_ROADMAP.md` — align claims and model status
  with measurements.

---

## 8. What not to do

* Do not add a MOSS-TTS `/v1/audio/speech` dependency to Ursula's singing path.
* Do not change sample rate, add noise suppression/AGC, or chase WebRTC codecs;
  none are in the path.
* Do not tune sampling temperatures/top-p for Ursula; there is no token sampler.
* Do not treat `--refine-steps 8` as automatically "more quality"; measure it.
* Do not promote the 29-voice model for the base-22 voices while its own report
  shows regression.
* Do not select checkpoints on Mel-L1 alone; that is how a phase-vocoded waveform
  gets certified as better.
