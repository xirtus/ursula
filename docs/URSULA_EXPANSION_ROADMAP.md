# Ursula Universal Neural-Acoustic Expansion Roadmap

> **Scope:** Implementation-ready engineering blueprint for evolving **`xirtus/ursula`** from a studio-dry 48 kHz neural-acoustic singing synthesizer (`VOXFLOW2` + `VOXVOC01`) into a **universal, low-latency, zero-sample generative physical-modeling synthesizer** capable of capturing and playing **both human voices and any acoustic instrument** across DAW plugins, browsers, and microkernel audio services.

---

## Executive Overview

Ursula's Gate 1 (`VOXVOC01`, `19.9 MB` FP16, `Mel-L1 = 0.163`, `RTF = 0.368x`) and Gate 2 (`VOXFLOW2`, `12.5 MB` FP16, `base_mel_l1 = 0.502`, `F0 = 26.0c`, `UV = 97.68%`) milestones proved a decisive architectural principle: **separating exact analytical wave-physics carriers from frame-rate neural spectral/phase surfaces eliminates sampler memory bloat without sacrificing acoustic realism.**

Because human vocalization (periodic glottal fold vibration + turbulent vocal-tract airflow filtered by an articulating resonant cavity) is physically isomorphic to nearly every pitched acoustic instrument in existence, the same zero-dependency Rust engine scales directly to five high-impact expansions:

| Pillar | Codename / Format | Core Objective | Target Metric |
|---|---|---|---|
| **1. Universal Instrument Capture** | `VOXINST2` + `VOXVOC02` | Capture & synthesize bowed strings, woodwinds, brass, and plucked/struck instruments with continuous physical articulations | Universal `Mel-L1 < 0.18`, attack onset `< 1.0 ms` error |
| **2. Live Low-Latency Streaming** | `VOXVOC01-Live` + Causal Conformer | Real-time MIDI/MPE & breath-controller playability with zero audio-thread heap allocations | **`20.0 – 25.6 ms`** total algorithmic latency |
| **3. Shareable Timbre Shells** | `URSHELL1` (`.shell`) | Freeze base models and ship any new voice or instrument as a Rank-16 LoRA + FiLM adapter | **`300 – 500 KB`** per voice/instrument · 3-min capture |
| **4. Live SVC & Mic-to-Instrument** | `UrsulaLiveSVC` | Sing, hum, or blow into a live mic and output any Ursula voice or acoustic instrument in real time | `< 30 ms` glass-to-glass · continuous pitch/vibrato lock |
| **5. Native Targets, SIMD & SexOS** | NEON/AVX2 · AU/VST3/CLAP · WASM · `ursula-svc` | Register-tiled zero-dep SIMD kernels, DAW plugins, browser `AudioWorklet`, and SexOS zero-copy IPC audio daemon | Single-thread CPU **`RTF < 0.08x`** (`10+` voices/core) |

---

## Pillar 1 — Universal Acoustic Instrument Capture (`VOXINST2` + Shared `VOXVOC01` / `VOXVOC02`)

### 1.1 Why `VOXVOC01` Wave Physics Generalizes to Any Pitched Acoustic Instrument

In `crates/ursula-engine/src/vocos.rs`, `VOXVOC01` synthesizes every `48 kHz` STFT frame (`n_fft = 1024`, `hop = 240`, `513` complex bins) via an explicit Harmonic-Plus-Noise complex spectral transfer equation:

$$Z(k, t) = M(k, t) \cdot \left( \sqrt{\alpha(k, t) + \varepsilon}\, U_{\text{harm}}(k, t)\, P_{\text{vt}}(k, t) + \sqrt{1 - \alpha(k, t) + \varepsilon}\, U_{\text{noise}}(k, t) \right)$$

Every single term maps 1-to-1 onto classical musical acoustics:

| `VOXVOC01` Physical Term | Human Voice | Bowed Strings (Violin, Cello, Viola, Erhu) | Woodwinds & Brass (Sax, Clarinet, Flute, Trumpet, Didgeridoo) | Plucked & Struck (Guitar, Sitar, Harp, Piano) |
|---|---|---|---|---|
| **`U_harm(k, t)`**<br>Continuous-phase 16-harmonic carrier (`f64` cycle integrator) | Glottal pulse train (periodic vocal fold oscillation) | **Helmholtz stick-slip string motion** (exact continuous phase across glissandi & vibrato) | **Bore standing-wave modes** (cylindrical odd-dominant clarinet, conical sax, flared brass) | **Sustained string/soundboard modal vibration** (inharmonicity extension optional via `β_stiff`) |
| **`U_noise(k, t)`**<br>Broadband Gaussian unit phasor | Glottal aspiration, `/s, ʃ, f, θ/` fricative turbulence | **Bow-hair rosin friction, scratch & col legno noise** | **Air-jet edge tone (flute), reed/lip turbulence, sub-tone & jazz growl** | **Fingernail/pick scrape, hammer felt thud, string-fret buzz** |
| **`α(k, t) ∈ [0, 1]`**<br>Per-bin harmonicity gate | Voiced-to-whisper & consonant-to-vowel mix | **Bow pressure / sul ponticello transition** (clean harmonic core vs. glassy/noisy bow bite) | **Exact breath-to-tone bifurcation** (`pp` pure air jet smoothly locking into bore oscillation) | **Attack-to-sustain transition** (aperiodic impact decaying into pure modal sustain) |
| **`P_vt(k, t) ∈ S¹`**<br>Unit complex phase response | Vocal-tract formant group delay & lip radiation | **Spruce top / maple back body impulse & bridge phase response** | **Tone-hole lattice & bell radiation phase dispersion** | **Soundboard Helmholtz + bridge coupling phase** |
| **`M(k, t)`**<br>513-bin spectral envelope | Vowel formants & singer's formant cluster | **Wood body resonances (`A0`, `B1-`, `B1+`), bridge hill, bow-position comb notches** | **Reed formant, mute notch filters (Harmon/cup/straight), bore harmonic roll-off** | **Pluck-position comb zeros (`sin(nπ x_p/L)`) & decay-rate-dependent HF damping** |

### 1.2 Adding a 1-Channel Transient / Pluck Impulse Carrier (`VOXVOC02`)

Continuous-excitation instruments (voices, bowed strings, winds, brass) already achieve near-transparent synthesis on the existing `VOXVOC01` carrier (`U_harm` + `U_noise`). However, **plucked and struck instruments** (acoustic guitar, sitar, harp, piano, pizzicato strings, marimba) concentrate sub-millisecond phase-aligned energy at the exact sample of pick release or hammer impact. Pure `U_noise` has random phase across bins, which slightly softens razor-sharp transient attacks.

To nail crisp attacks without storing any attack WAV samples, `VOXVOC02` adds a single analytical **Transient Impulse Carrier (`s_imp[n]`)**:

1. **Analytical Impulse Excitation (`s_imp[n]`):** At each note onset or re-articulation sample offset `n_0` (resolved to exact sample precision within the `240`-sample hop), emit a band-limited minimum-phase excitation pulse (raised-cosine / sinc-windowed Dirac delta scaled by strike velocity `v ∈ [0, 1]` and pluck hardness `h ∈ [0, 1]`):
   $$s_{\text{imp}}[n] = \sum_{e} v_e \cdot \text{sinc}_{f_c(h_e)}(n - n_{0,e}) \cdot w_{\text{decay}}(n - n_{0,e})$$
2. **Unit Phasor Extraction (`U_imp(k, t)`):** Computed with the exact same `stft_unit_phasor_frame_major` helper (`n_fft = 1024`, `hop = 240`), yielding phase-coherent impulse phase across all 513 frequency bins.
3. **3-Way Simplex HNM-T Head (`VOXVOC02`, `head_out_dim = 5 * n_bins = 2565`):**
   - Outputs `[log_mag, alpha_logit, beta_logit, p_re, p_im]` (5 surfaces × 513 bins; `+0.25 MB` FP16 weight delta in `head`!).
   - Per-bin power weights normalized via a 3-way softmax over `[alpha_logit, beta_logit, 0]` (gated by `uv` for harmonic and `onset_gate` for impulse) so `w_h² + w_i² + w_n² = 1`:
     $$Z(k, t) = M(k, t) \cdot \left( w_h(k, t)\, U_{\text{harm}}(k, t)\, P_{\text{vt}}(k, t) + w_i(k, t)\, U_{\text{imp}}(k, t)\, P_{\text{vt}}(k, t) + w_n(k, t)\, U_{\text{noise}}(k, t) \right)$$
   - Backward compatible: when `onset_gate == 0` (all vocal and sustained wind/bowed frames), `VOXVOC02` collapses cleanly to `VOXVOC01` with zero overhead.

### 1.3 Concrete `VOXINST2` Performance Controller Schema

`VOXINST2` reuses the exact 6-layer RoPE Conformer + Shallow RK2 Flow Refiner backbone of `VOXFLOW2` (`crates/ursula-engine/src/flow2.rs`), replacing the 42-phoneme ARPAbet table with a **Universal Instrument Articulation Vocabulary + Continuous Physical Control Vector**.

#### Binary Header (`VOXINST2`, 64 bytes, `<8s14I`)

```text
magic        : b"VOXINST2"   (8 bytes)
n_instruments: u32           (e.g., 64 canonical instruments/voices)
n_artics     : u32           (48 universal discrete articulation tokens)
inst_dim     : u32 = 32      (instrument identity embedding)
artic_dim    : u32 = 32      (discrete articulation embedding)
ctrl_dim     : u32 = 18      (continuous physical articulation vector)
d_model      : u32 = 256     (Conformer width)
n_heads      : u32 = 4       (RoPE attention heads, head_dim = 64)
ff_dim       : u32 = 768     (Conformer FFN width)
conv_k       : u32 = 15      (depthwise temporal kernel)
n_layers     : u32 = 6       (Conformer layers)
ref_ch       : u32 = 192     (Shallow RK2 refiner channels)
n_mels       : u32 = 80      (48 kHz Slaney log-Mel)
sample_rate  : u32 = 48000
hop_length   : u32 = 240     (200 Hz / 5.0 ms frames)
```

#### Discrete Articulation Tokens (`n_artics = 48`)

Mirrors `[prev_artic, curr_artic, next_artic]` (`3 * 32 = 96` dims) so transitions between playing techniques (e.g., `DETACHE → LEGATO → SUL_PONT`) receive identical co-articulation context as phonemes in `VOXFLOW2`:

- **Core / Universal (`0–7`):** `SIL`, `BREATH_NOISE`, `SUSTAIN_NORM`, `LEGATO`, `STACCATO`, `MARCATO`, `TREMOLO`, `TRILL`
- **Bowed Strings (`8–17`):** `DETACHE`, `SPICCATO`, `SAUTILLE`, `SUL_PONT`, `SUL_TASTO`, `COL_LEGNO`, `PIZZICATO`, `BARTOK_PIZZ`, `HARMONIC_NAT`, `HARMONIC_ART`
- **Woodwinds & Brass (`18–29`):** `SUBTONE`, `FLUTTER_TONGUE`, `GROWL`, `SLAP_TONGUE`, `DOUBLE_TONGUE`, `MULTIPHONIC`, `FALL_OFF`, `DOIT`, `SHAKE`, `MUTE_STRAIGHT`, `MUTE_HARMON`, `MUTE_CUP`
- **Plucked & Struck (`30–39`):** `PLUCK_FINGER`, `PLUCK_PICK`, `PALM_MUTE`, `SLAP_BASS`, `POP_BASS`, `BEND_UP`, `HAMMER_ON`, `PULL_OFF`, `STRIKE_SOFT`, `STRIKE_HARD`
- **Extended / Vocal Crossover (`40–47`):** `GLISS_UP`, `GLISS_DOWN`, `PORTAMENTO`, `GHOST_NOTE`, `KEY_CLICK`, `RESONANCE_RING`, `SWELL_FP`, `RESERVED`

#### Continuous Physical Articulation Vector (`ctrl_dim = 18`, 200 Hz frame-rate)

Every dimension is normalized to `[-1, 1]` or `[0, 1]` and directly mappable to MIDI CC / MPE per-note expression:

| Index | Control Name | Range | MIDI / MPE Default Mapping | Physical Meaning |
|---:|---|---|---|---|
| `0` | `note_midi_norm` | `[-2, 2]` | Pitch + MPE Pitch Bend | Continuous target pitch `(midi - 60) / 24` |
| `1` | `vel_dynamics` | `[0, 1]` | Velocity / `CC11` Expression | Excitation energy / dynamic intensity |
| `2` | `bow_pressure` | `[0, 1]` | MPE Pressure (Z) / `CC2` | Normal force on string (or blowing overpressure) |
| `3` | `bow_speed` | `[0, 1]` | `CC11` / Breath velocity | Bow velocity across string |
| `4` | `bow_position` | `[-1, 1]` | MPE Slide (`CC74`) | `-1` = *sul tasto* (warm) → `0` = *ordinario* → `+1` = *sul ponticello* (glassy) |
| `5` | `lip_tension` | `[-1, 1]` | `CC16` / Pitch offset | Brass embouchure tightness & register bias |
| `6` | `reed_stiffness` | `[-1, 1]` | `CC17` | Woodwind reed bite / brightness / high-partial edge |
| `7` | `breath_air` | `[0, 1]` | `CC2` Breath | Air/rosin turbulence ratio (maps smoothly to `1 - α`) |
| `8` | `flutter_depth` | `[0, 1]` | `CC18` | Periodic tongue/air-column amplitude modulation (`15–30 Hz`) |
| `9` | `growl_amount` | `[0, 1]` | `CC19` | Vocal-fold + reed subharmonic intermodulation |
| `10` | `mute_state` | `[0, 1]` | `CC20` | Continuous mute insertion / damping spectral shift |
| `11` | `vibrato_depth` | `[0, 1]` | `CC1` Mod Wheel | Pitch/amplitude vibrato excursion |
| `12` | `vibrato_rate` | `[-1, 1]` | `CC21` | Vibrato LFO rate offset (`4.0 – 8.0 Hz`) |
| `13` | `pluck_hardness` | `[0, 1]` | Velocity / `CC22` | Pick/hammer stiffness (`f_c` of `U_imp` carrier) |
| `14` | `pluck_position` | `[0, 1]` | MPE Slide (`CC74`) | Bridge (`0`) to 12th-fret (`1`) comb-filter position |
| `15` | `damping` | `[0, 1]` | `CC64` / `CC23` | Palm mute / felt damper / release decay rate |
| `16` | `onset_impulse` | `[0, 1]` | Note-On trigger | Sub-hop transient impulse gate feeding `VOXVOC02` |
| `17` | `clean_studio` | `[0, 1]` | Engine flag (`1.0`) | Dry close-mic studio conditioning floor |

### 1.4 5-Minute Acoustic Instrument Capture Protocol

Mirroring `docs/STUDIO_RECORDING_PROMPT_SHEET.md`, any acoustic player can capture an instrument in one dry 5-minute mono 48 kHz take:
1. **Pass 1 (1:00):** Chromatic `pp → ff` crescendo swells every 3rd semitone across the instrument's full range (teaches `vel_dynamics`, `breath_air`, and pitch-dependent body resonances `M`, `P_vt`).
2. **Pass 2 (1:30):** Continuous articulation sweeps — *sul tasto ↔ ordinario ↔ sul ponticello*, clean ↔ flutter/growl, soft pluck ↔ hard bridge pick, open ↔ muted (teaches continuous `ctrl_dim` axes).
3. **Pass 3 (1:00):** Attack & transient grid — staccato, spiccato, pizzicato, key clicks, slap tongue, hard hammer strikes (trains `VOXVOC02` `U_imp` + `β(k,t)`).
4. **Pass 4 (1:30):** Expressive legato & scale-leap musical phrases with natural vibrato and portamento (trains `VOXINST2` Conformer transitions & `F0` micro-prosody).

---

## Pillar 2 — 20–30 ms Live Low-Latency Streaming (`VOXVOC01-Live` + Causal Streaming Conformer)

The offline Gate 1/2 models use centered (non-causal) convolutions (`pad = k / 2`) and full-sequence attention, which require the entire phrase upfront. To make Ursula playable **live on a MIDI/MPE keyboard, EWI wind controller, or live microphone**, we convert both stages to strict **bounded-lookahead causal streaming** with **zero heap allocations on the audio thread**.

### 2.1 Causal Conversion of `VOXVOC01` (`VOXVOC01-Live`)

Every layer in `VOXVOC01` (`crates/ursula-engine/src/vocos.rs`) becomes frame-by-frame streamable with a tiny L1/L2-resident ring buffer:

- **`embed_conv` (`82 -> 384`, `k = 7`):** Replace symmetric `pad = 3` with causal `left_pad = 6` (or `left_pad = 4, right_lookahead = 2` for `10 ms` lookahead). State ring buffer: `6 × 82 × 4 B = 1.97 KB`.
- **10 × `ConvNeXtBlock` (`dwconv`, `dim = 384`, `k = 7`):** Replace symmetric `pad = 3` with causal `left_pad = k - 1 = 6`. Each block stores a fixed circular history of the last `6` frame vectors:
  $$\text{State}_{\text{ConvNeXt}} = 10 \text{ blocks} \times 6 \text{ frames} \times 384 \text{ ch} \times 4 \text{ bytes} = \mathbf{92.16\text{ KB}}$$
  Pointwise layers (`norm`, `pwconv1`, `gelu_tanh`, `pwconv2`, `gamma`, `final_norm`, `head`) are strictly per-frame (`k = 1`) and require **0 frames of extra latency**!
- **Carrier Phase & OLA Continuity:**
  - `cycles: f64` persists continuously across hops (`cycles = (cycles + f0 / 48000.0).rem_euclid(1.0)`), guaranteeing click-free infinite sustain.
  - Harmonic and noise analysis STFTs use a `1024`-sample rolling FIFO ring shifted by `240` samples per hop.
  - iSTFT Overlap-Add maintains a `1024`-sample accumulator ring `ola_buf` + `ola_env`, emitting `240` finalized output samples every `5.0 ms`.

### 2.2 Causal Streaming Conformer (`VOXFLOW2-Live` / `VOXINST2-Live`)

1. **Sliding-Window Causal RoPE Attention:** Restrict each head's KV-cache to a fixed circular window of `W = 64` past frames (`320 ms` context) + `L = 2` lookahead frames (`10.0 ms`). Because RoPE encodes relative distance `q_i · k_j` directly via position offset `(i - j)`, a ring-buffered KV-cache of `66` frames (`6 layers × 2 × 66 × 256 × 4 B = 811 KB`) runs in `O(1)` time per hop regardless of performance length!
2. **Causal Conformer Depthwise Conv (`conv_k = 15`):** Shift to `left_pad = 12, right_lookahead = 2` (`14`-frame ring cache per layer: `6 × 14 × 256 × 4 B = 86 KB`).
3. **Zero-Latency Base Mel + Optional 2-Step Causal Flow:** In live play mode, `base_mel_head` (`Gate 2 = 0.502 Mel-L1`) runs in a single deterministic forward pass (`0` extra lookahead); an optional "Ultra Quality" toggle runs `2` causal RK2 steps with causal dilations `[1, 2, 4, 1]` inside the same `2`-frame lookahead window.

### 2.3 Exact Algorithmic Latency Budget (`48 kHz`, `hop = 240`)

| Pipeline Stage | Standard Symmetric Hann OLA | Asymmetric Low-Latency OLA (`W_syn`) | Notes |
|---|---:|---:|---|
| Conformer + ConvNeXt Lookahead (`2` frames) | `10.00 ms` | `10.00 ms` | Preserves plosive bursts, bow attacks, and formant glides |
| Frame Hop Buffering (`hop = 240` @ `48 kHz`) | `5.00 ms` | `5.00 ms` | Exact `200 Hz` feature clock |
| OLA iSTFT Reconstruction Tail | `10.67 ms` (`512` samples) | `5.00 ms` (`240` samples) | Asymmetric Hann-Tukey synthesis window concentrates energy in the final `240` samples |
| **Total Algorithmic Latency** | **`25.67 ms`** | **`20.00 ms`** | **Comfortably inside the `< 30 ms` live playability threshold** |

*(Add `1.33 – 2.67 ms` host audio driver I/O for a 64–128 sample DAW buffer → **`21.3 – 28.3 ms` total live keyboard-to-ear latency**.)*

### 2.4 Lock-Free Zero-Allocation Rust Real-Time Audio Engine

Every buffer is pre-allocated once during `UrsulaLiveProcessor::new(...)` on the non-RT setup thread. The real-time audio callback `process_block(&mut self, block: &mut [f32])` performs **zero `malloc`/`free`, zero mutex locks, and zero syscalls**:

```rust
/// Fixed-capacity ring buffer for causal depthwise convolutions (zero RT allocations).
pub struct CausalConvRing<const K_MINUS_1: usize> {
    buf: Vec<f32>,      // pre-allocated [K_MINUS_1 * channels]
    channels: usize,
    write_pos: usize,
}

/// Lock-free single-producer / single-consumer control event (MIDI/MPE/Shell swap).
#[repr(C)]
pub struct ControlEvent {
    pub sample_offset: u32,
    pub voice_id: u16,
    pub artic_id: u16,
    pub f0_hz: f32,
    pub ctrl: [f32; 18],
}

/// Real-time audio-thread processor for VST3 / AU / CLAP / WASM / SexOS.
pub struct UrsulaLiveProcessor {
    // Frozen base models + hot-swappable active LoRA shell (ArcSwap / epoch-based)
    flow_state: CausalConformerState,   // 66-frame RoPE KV ring + conv_k=15 rings (~900 KB)
    vocos_state: CausalVocosState,      // 10x 6-frame ConvNeXt rings (~94 KB)
    carrier_cycles: f64,                // continuous-phase f64 harmonic accumulator
    rng_state: u64,                     // deterministic splitmix64/xoshiro noise carrier

    // Pre-allocated STFT / OLA rings and scratch arenas (n_fft = 1024, hop = 240)
    harm_in_ring: [f32; 1024],
    noise_in_ring: [f32; 1024],
    ola_wav_ring: [f32; 1024],
    ola_env_ring: [f32; 1024],
    out_fifo: [f32; 480],               // decouples arbitrary DAW block sizes (32..2048) from hop=240
    out_read: usize,
    out_avail: usize,
    scratch: LiveScratchArena,          // pre-sized for 1 frame [dim, hidden_dim, head_out_dim, n_fft]
}

impl UrsulaLiveProcessor {
    /// Hard real-time audio callback: zero heap allocations, zero locks.
    pub fn process_block(&mut self, events: &[ControlEvent], out_mono: &mut [f32]) {
        let mut cursor = 0usize;
        while cursor < out_mono.len() {
            if self.out_avail == 0 {
                // Step 1: Consume any ControlEvents due at this 240-sample hop boundary
                // Step 2: Run 1 causal frame of VOXFLOW2-Live / VOXINST2-Live -> (mel[80], f0_hz)
                // Step 3: Advance CarrierGen by 240 samples -> update harm_in_ring & noise_in_ring
                // Step 4: Run 1 causal frame of VOXVOC01-Live -> HNM complex bins -> IRFFT -> OLA
                // Step 5: Finalize 240 samples into self.out_fifo (out_avail = 240)
                self.render_one_hop(events);
            }
            let take = (out_mono.len() - cursor).min(self.out_avail);
            out_mono[cursor..cursor + take]
                .copy_from_slice(&self.out_fifo[self.out_read..self.out_read + take]);
            self.out_read += take;
            self.out_avail -= take;
            cursor += take;
        }
    }
}
```

---

## Pillar 3 — Shareable `< 500 KB` "Voice Shells" & "Instrument Shells" (`URSHELL1`)

Shipping a fresh `32.4 MB` model for every new vocalist, cello, or tenor saxophone does not scale for community sharing or browser loading. Because `VOXVOC01` (`19.9 MB`) and base `VOXFLOW2` / `VOXINST2` (`12.5 MB`) already encode universal acoustics, vocal-tract physics, and harmonic/noise mechanics, **an individual voice or instrument only needs a tiny low-rank residual delta.**

### 3.1 Exact Parameter & Byte Budget (`URSHELL1` `.shell` Format)

Freeze the base `VOXVOC01` + `VOXFLOW2`/`VOXINST2` weights and store only Rank-16 LoRA adapters (`W' = W + (α/r) · B A`), per-block FiLM timbre modulators (`γ_s ⊙ x + β_s`), and identity embeddings in FP16:

| Shell Component | Target Layers | Rank / Shape | Params | FP16 Size |
|---|---|---|---:|---:|
| **Identity Embedding** | `singer_emb` / `inst_emb` | `[32]` | `32` | `0.1 KB` |
| **Conformer Attention LoRA** | `6` layers × (`qkv_proj` `256→768` + `out_proj` `256→256`) | `r = 16` | `147,456` | `288.0 KB` |
| **Acoustic & Prosody Head Delta** | `base_mel_head` (`259→80`, `r=8`) + `pros_head` (`256→3` full) | `r = 8` / full | `3,483` | `6.8 KB` |
| **Shallow Refiner FiLM** | `4` `DilatedResBlock`s × `(γ, β)` (`192` ch) | FiLM | `1,536` | `3.0 KB` |
| **`VOXVOC01` ConvNeXt FiLM** | `embed_norm` + `10` ConvNeXt blocks × `(γ, β)` (`384` ch) | FiLM | `8,448` | `16.5 KB` |
| **`VOXVOC01` Spectral/Phase Head LoRA** | `head` (`384 → 2052`) — custom body resonances & phase | `r = 8` (`r = 16` opt.) | `19,488` (`38,976`) | `38.1 KB` (`76.1 KB`) |
| **Header + Provenance Manifest** | `URSHELL1` binary header + UTF-8 metadata (range, tags, SHA-256 base hash, consent flags) | Fixed + JSON | — | `4.0 KB` |
| **Total `.shell` File Size** | **Complete new voice or acoustic instrument** | **Zero raw audio samples** | **`180,443`** | **`~356.5 KB`** *(~395 KB w/ r=16 head)* |

### 3.2 Zero-Sample Distribution, Hot-Swap & Latent Shell Morphing

- **3-Minute Capture-to-Shell Training:** From **2–5 minutes of dry 48 kHz audio**, `ingest_mic_session.py` extracts `(mel, f0, artic)` frames, and `train_shell_lora.py` optimizes only the `~180K` shell parameters (base models frozen) in **`~3 minutes` on Apple Silicon MPS / single GPU** (or `~12 minutes` on CPU).
- **Zero Audio Samples Ever Distributed:** A `.shell` file contains strictly low-rank linear matrices and spectral bias vectors—zero PCM snippets, zero wavetables—making shells instant to download (`< 0.4 MB`), DAW-project-embeddable, and free of raw sample-redistribution bloat.
- **Zero-Overhead Runtime Merge & Continuous Timbre Morphing:**
  - For static playback, `B @ A` merges once into the in-memory layer weights on shell load (`< 2 ms`), incurring **0% extra inference latency**!
  - For live morphing between two shells (e.g., `60% Solaria + 40% Solo Cello`, or `70% Alto Sax + 30% Clarinet`), Ursula evaluates `x @ A_1^T @ B_1^T * (1 - μ) + x @ A_2^T @ B_2^T * μ` dynamically in `< 3%` extra FLOPs!

---

## Pillar 4 — Live Singing Voice Conversion (SVC) & Mic-to-Instrument Mode

Because `VOXVOC01` takes `(mel, f0)` directly and `VOXFLOW2`/`VOXINST2` separate **linguistic/articulation content** from **identity embeddings & shells**, Ursula natively supports two transformative real-time microphone workflows:

```mermaid
flowchart LR
    MIC["48 kHz Dry Microphone Input"] --> FEAT["Causal Frame Extractor (200 Hz Log-Mel + Fast Causal YIN F0 + Alpha/RMS)"]
    FEAT --> ROUTE["Mode Router"]

    ROUTE --> SVC_BN["Speaker-Invariant Content Bottleneck (Phoneme/Articulation Projection)"]
    SVC_BN --> SVC_DEC["Target Voice Shell (URSHELL1) + Pitch Shift / Key Lock"]
    SVC_DEC --> LIVE_VOC["VOXVOC01-Live (Causal HNM-Vocos + OLA iSTFT)"]

    ROUTE --> INST_MAP["Acoustic-to-Physics Mapper (F0 + Breath Alpha + Brightness -> 18-dim Ctrl Vector)"]
    INST_MAP --> INST_DEC["VOXINST2-Live + Target Instrument Shell (Violin / Sax / Flute / Guitar)"]
    INST_DEC --> LIVE_VOC

    LIVE_VOC --> OUT["Real-Time 48 kHz Studio Output (< 30 ms)"]
```

### 4.1 Vocal-to-Vocal Live Singing Voice Conversion (SVC)

1. **Causal Feature Front-End (`8.0 – 10.6 ms` analysis window):** Computes exact 80-bin 48 kHz Slaney log-Mel frames and fast causal YIN `F0(t)` (with octave-error Viterbi smoothing over 2 frames) plus optional semitone transposition (`±12 st`) and scale-quantized pitch correction.
2. **Speaker-Invariant Content Bottleneck:** A lightweight causal 4-layer Conformer encoder (`~3.5 MB` FP16) trained with adversarial speaker-gradient reversal + phonetic CTC distillation maps source microphone Mel frames into speaker-neutral phonetic/articulation latents `c(t)` while passing exact timing, vibrato micro-pitch `ΔF0(t)`, breath energy, and voicing mask `uv(t)` straight through.
3. **Target Shell Reconstruction:** `c(t)` + shifted `F0(t)` + target `.shell` identity drive `VOXFLOW2-Live` -> `VOXVOC01-Live`. You sing live into a studio mic and hear yourself instantly as any of Ursula's 29 voices or custom `< 500 KB` Voice Shells—retaining every subtle breath, scoop, and vibrato inflection.

### 4.2 Mic-to-Instrument Mode (Hum / Scat / Blow → Live Acoustic Instrument)

Humming, singing, or blowing into a microphone is one of the most expressive continuous controllers ever invented:
- **Vocal `F0(t)`** → continuous instrument pitch + natural glissando & vibrato (`note_midi_norm`, `vibrato_depth`).
- **Vocal RMS envelope** → `bow_speed` / `vel_dynamics` (with optional onset transient detector triggering `onset_impulse` for guitar/harp/pizzicato!).
- **Vocal harmonic-to-noise ratio (`1 - α_mic`)** → `breath_air` / `bow_pressure` (whispering/sighing into the mic produces airy flute jet noise or whispery sul tasto bow; belting locks into full brass/cello core!).
- **Vocal vowel formant centroid (`F1/F2`, e.g., `"oo"` vs `"ee"` vs `"ah"`)** → continuous timbre axis (`bow_position` *sul tasto ↔ sul ponticello*, brass mute sweep, or reed brightness)!
- **Vocal flutter / throat growl (`15–35 Hz` AM roughness)** → directly drives `flutter_depth` and `growl_amount` on sax, trumpet, and flute!

---

## Pillar 5 — Cross-Platform Native Targets, SIMD Optimization & SexOS Integration

### 5.1 Pure Zero-Dep Rust SIMD Tiling: Pushing `RTF` from `0.368x` to `< 0.08x`

Profiling `crates/ursula-engine/src/vocos.rs` shows where single-thread CPU time is spent per `5.0 ms` hop (`200 Hz` frame rate):

| Kernel | MACs / Frame | Share of `VOXVOC01` Compute | Current Scalar Bottleneck |
|---|---:|---:|---|
| `10 × (pwconv1 + pwconv2)` (`384 ↔ 1152`) | `8.85M` | **89.5%** | Unblocked dot-product loop loading `f32` weights from L2/DRAM |
| `head` (`384 → 2052`) | `0.79M` | **8.0%** | Large output projection (`3.15 MB` in FP32 vs `1.58 MB` in FP16) |
| `embed_conv` + `10 × dwconv` + `FftPlan` | `0.25M` | **2.5%** | Scalar radix-2 butterfly & channel loop |
| **Total (`VOXVOC01`)** | **`9.89M` MACs (`19.8M` FLOPs)** | **100%** | **`3.95 GFLOP/s` required for `1.0x` real-time** |

Using Rust's built-in `core::arch::{aarch64, x86_64, wasm32}` intrinsics (**still 100% zero external crates!**):

1. **Packed FP16 Weight Storage + In-Register Widening:** Keep linear weights packed in `f16` (using hardware `vcvt_f32_f16` on `aarch64` NEON FP16 and `_mm256_cvtph_ps` on `x86_64` F16C). Cuts model memory footprint in half (`~39 MB` FP32 → `~19.9 MB` FP16) so the entire active ConvNeXt working set stays hot inside Apple Silicon / Ryzen / Core L2/L3 cache!
2. **`4×8` / `8×8` Register-Blocked GEMV & GEMM Micro-Kernels:**
   - **Live 1-frame streaming (`GEMV`):** Process `8` output channels simultaneously per `k`-step using `4` NEON `vfmaq_f32` accumulators (`16` lanes) or `4` AVX2 `_mm256_fmadd_ps` accumulators (`32` lanes), amortizing input vector loads `8×` and saturating dual FMA execution ports.
   - **Offline phrase rendering (`GEMM`, `T` frames batched):** Tile `MR = 4` frames × `NR = 8` output channels in registers, achieving `> 55 GFLOP/s` on a single Apple M-series or modern x86_64 core.
3. **SIMD Split-Radix FFT (`n_fft = 1024`):** Vectorize the inner butterfly stages in `FftPlan::execute_inplace` (`4`-wide NEON / `8`-wide AVX2), trimming STFT/iSTFT time below `0.02 ms/hop`.
4. **Projected Single-Thread Performance:**
   - Offline phrase render (`VOXVOC01`): `0.368x` → **`0.05x – 0.07x` RTF** (`14× – 20×` faster than real time on 1 CPU core!).
   - Live streaming (`VOXFLOW2-Live` + `VOXVOC01-Live`): **`< 0.40 ms` compute per `5.0 ms` hop (`< 8%` of 1 CPU core)** — enabling **10+ simultaneous polyphonic neural voices/instruments on a single CPU core** without a GPU!

### 5.2 Cross-Platform Native Deployment Matrix

All targets share one `#![no_std]`-compatible DSP core (`ursula-core`, using `alloc` strictly at initialization time and zero allocations in `process_block`):

| Target Platform | Packaging & API | SIMD Backend | Key Capabilities |
|---|---|---|---|
| **macOS** | **AUv3 + VST3** Universal Binary (`aarch64` + `x86_64`) | `core::arch::aarch64` NEON+FP16 / AVX2 | Native Logic Pro / Ableton / Reaper MPE + `.shell` drag-and-drop |
| **Windows & Linux** | **VST3 + CLAP** (`x86_64` + `aarch64`) | Runtime CPUID dispatch (`AVX2+FMA+F16C` / `SSE4.2` / `NEON`) | CLAP polyphonic per-note modulation for all 18 `VOXINST2` physical axes |
| **Web / Browser** | **WebAssembly `AudioWorklet`** (`wasm32-unknown-unknown`) | `wasm32` `simd128` (`f32x4`) | Streams `< 500 KB` `.shell` files over HTTP; zero-install Ursula Studio in any browser |
| **SexOS** | **Native Non-POSIX Microkernel Audio Service (`ursula-svc`)** | `aarch64` NEON / `x86_64` AVX2 | Zero-copy shared-memory IPC ring; deterministic RT execution |

### 5.3 SexOS Non-POSIX Microkernel Native Audio Architecture

On **SexOS** (non-POSIX capability microkernel), Ursula bypasses POSIX file/socket/mutex abstractions entirely and runs as a dedicated, isolated user-space real-time audio service (`ursula-svc`):

```mermaid
flowchart LR
    APP["DAW / Synth Client Process"] -- "Capability Handle: ControlRing (SPSC Shm)" --> SVC["ursula-svc (no_std RT Process, Pinned Core)"]
    SHELL_STORE["Read-Only VMO Pages (Base Weights + .shell LoRAs)"] -. "Zero-Copy Memory Map" .-> SVC
    SVC -- "Capability Handle: AudioRing (Zero-Copy DMA Shm)" --> MIXER["SexOS Audio Mixer / Hardware DAC Driver"]
```

- **Zero-Copy Shared-Memory Rings (`ShmAudioRing` & `ShmControlRing`):** Client apps and the SexOS audio mixer communicate with `ursula-svc` exclusively via lock-free atomic acquire/release head/tail indices in capability-mapped shared pages — **zero syscalls and zero buffer copies on the audio path**.
- **Read-Only Shared Weight VMOs:** Multiple instances of `ursula-svc` map the same physical `VOXVOC01` (`19.9 MB`) and `VOXFLOW2` (`12.5 MB`) read-only virtual memory object pages; each voice instance allocates only its `~1.0 MB` causal ring state + `~400 KB` `.shell` LoRA delta!
- **Deterministic Real-Time WCET:** Because `process_block` is strictly `O(1)` per `240`-sample hop with zero allocations, zero page faults (pre-faulted locked pages), and `< 0.40 ms` compute per `5.0 ms` deadline, `ursula-svc` satisfies hard microkernel RT scheduling budgets natively.

---

## Phased Implementation Milestones & Verification Gates

Following Ursula's strict Gate 1 / Gate 2 empirical verification discipline, every expansion milestone ships only after passing quantitative acoustic, parity, and real-time gates:

| Gate | Milestone | Concrete Deliverables | Hard Acceptance Criteria |
|---|---|---|---|
| **Gate 3** | **SIMD Core + `VOXVOC01-Live`** | NEON/AVX2 FP16 tiled kernels in `ursula-engine`; causal `VOXVOC01-Live` + `UrsulaLiveProcessor::process_block` | Pure-Rust vs. PyTorch `MAE < 1e-4`; single-thread `RTF < 0.08x`; `0` audio-thread heap allocs (verified via custom counting allocator); `≤ 25.6 ms` total latency |
| **Gate 4** | **`URSHELL1` `< 500 KB` Shells** | Frozen base fine-tuner (`train_shell_lora.py`) + Rust `.shell` loader & zero-overhead weight merger | `.shell` size `< 500 KB` FP16; speaker/timbre cosine similarity `> 0.90` from ≤ 5 min dry audio; `< 3 min` training time on MPS/GPU |
| **Gate 5** | **`VOXINST2` + `VOXVOC02` Instruments** | 1-channel transient carrier `U_imp`; 48-token + 18-dim continuous articulation controller; starter packs (Solo Violin, Cello, Alto Sax, Flute, Acoustic Guitar) | Instrument `Mel-L1 < 0.18`; pluck/bow attack transient error `< 1.0 ms`; smooth continuous MPE sweep across `bow_position` & `breath_air` |
| **Gate 6** | **Live SVC & Mic-to-Instrument** | Causal `8 ms` Mel/YIN front-end + speaker-invariant content bottleneck + acoustic-to-physics mapper | Glass-to-glass live mic latency `< 30 ms`; `F0` tracking `< 15 cents` on voiced singing; clean real-time vocal-to-voice and hum-to-violin demos |
| **Gate 7** | **Multi-Platform Native Release** | macOS AUv3/VST3, Windows/Linux VST3/CLAP, WebAssembly `AudioWorklet` in Ursula Studio, and SexOS `ursula-svc` shared-memory daemon | Pass `pluginval` strictness level 10 (AU/VST3/CLAP); zero xruns at 64-sample buffer / 48 kHz; verified SexOS zero-copy IPC audio playback |
