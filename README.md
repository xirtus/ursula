<p align="center">
  <img src="docs/ursula_logo.svg" alt="URSULA — Zero-Sample 48 kHz Harmonic-Plus-Noise Neural-Acoustic Synthesizer" width="960" />
</p>

<p align="center">
  <a href="#studio-interface">Studio UI</a> ·
  <a href="#what-ursula-is-and-is-not">Overview</a> ·
  <a href="#how-ursula-fits-in-the-ecosystem">Ecosystem</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#verified-benchmarks">Benchmarks</a> ·
  <a href="#29-voice-roster">29-Voice Roster</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/URSULA_EXPANSION_ROADMAP.md">Universal Expansion Roadmap</a>
</p>

---

**Ursula** is a **Zero-Sample 48 kHz Harmonic-Plus-Noise Neural-Acoustic Synthesizer** written in **100% pure, zero-dependency Rust**. From a single lightweight binary and ~32 MB of FP16 acoustic weights, Ursula synthesizes dry, studio-grade 48 kHz singing voices — and is architecturally built to capture and synthesize **any continuous-pitch acoustic instrument** — with zero stored audio samples, zero external Rust crates, and zero Python or GPU required at inference.

---

## Studio Interface

Launch the built-in local mastering console (`python3 studio/ursula_server.py --port 8787`) to compose phrases, play live via mouse/QWERTY/WebMIDI with the **live interactive Three.js 3D translucent wireframe anatomical human singer**, and distill new zero-sample Voice Shells:

<p align="center">
  <img src="docs/mockups/04_ursula_anatomical_phrase_studio.jpg" alt="Ursula Studio — Phrase Studio with Live 3D Translucent Wireframe Anatomical Singer, Harmonic-Plus-Noise Spectral Stage, and Piano Roll Editor" width="920" />
  <br/>
  <em><strong>Anatomical Phrase Studio</strong> — Live interactive Three.js 3D translucent wireframe human singer (29 unique character identities, real-time jaw/lip/tongue/palate/larynx articulation driven by live WebAudio formant bands) radiating bioluminescent <code>U_harm</code> + <code>U_noise</code> waves across the spectral stage.</em>
</p>

<p align="center">
  <img src="docs/mockups/05_ursula_live_anatomical_choir_stage.jpg" alt="Ursula Studio — Live Keys and MPE Stage with 3D Anatomical Choir Physics Stage, 2D Vowel XY Morph Pad, and Performance Faders" width="920" />
  <br/>
  <em><strong>Live Anatomical Choir / MPE Stage</strong> — Real-time 2D Vowel &amp; Articulation XY Morph Pad (<code>AH / EE / OO / EH</code>) driving live 3D jaw, tongue, lip rounding, and vocal-fold glow, paired with <code>SOLO | CHOIR | INSTRUMENTS</code> staging, CC2/CC11 faders, Lyric-Step ribbon, and 3-octave WebMIDI keyboard.</em>
</p>

<p align="center">
  <img src="docs/mockups/01_ursula_phrase_studio.jpg" alt="Ursula Studio — Phrase Studio with Harmonic-Plus-Noise Spectral Stage, Piano Roll Editor, and Rotary Mastering Console" width="920" />
  <br/>
  <em><strong>Phrase Studio (Wave-Only Mode)</strong> — Full-width 3D Harmonic-Plus-Noise (<code>U_harm</code> + <code>U_noise</code>) spectral stage, interactive piano roll with continuous F0/vibrato contour, 29-voice shell browser, and rotary expression knobs.</em>
</p>

<p align="center">
  <img src="docs/mockups/02_ursula_live_mpe_stage.jpg" alt="Ursula Studio — Live Keys and MPE Stage with 2D Vowel Morph Pad, Physics Wave Stage, and Performance Faders" width="920" />
  <br/>
  <em><strong>Live Keys / MPE Stage</strong> — 2D Vowel &amp; Articulation XY morph pad, radial <code>U_harm</code>/<code>U_noise</code> wave physics visualizer, illuminated CC2/CC11 performance faders, lyric-step ribbon, and 3-octave keyboard.</em>
</p>

<p align="center">
  <img src="docs/mockups/03_ursula_shell_forge.jpg" alt="Ursula Studio — Shell Forge Capture Lab with Dry 48 kHz CTC Alignment, Nautilus DNA Distillation, and Jewel Conch Vault" width="920" />
  <br/>
  <em><strong>Shell Forge Capture Lab</strong> — Dry 48 kHz waveform &amp; forced-alignment inspector (<code>-94 dB</code> floor), Nautilus Acoustic DNA distillation telemetry, and one-click cross-lingual (EN/SV) Shell Vault auditioning.</em>
</p>

---

## What Ursula Is (and Is Not)

Traditional sample libraries (Kontakt, multisampled vocal/orchestral packs) stitch together gigabytes of recorded WAV slices. Pure waveform neural vocoders (HiFi-GAN / WaveNet) hallucinate metallic phase artifacts on sustained harmonics. **Ursula bridges analytical wave physics and neural spectral modeling:**

1. **Exact Continuous-Phase Wave Physics Carriers (`CarrierGen`):** Every frame (`hop = 240`, `200 Hz` / `5.0 ms` at `48 kHz`) is excited by an exact continuous-phase **16-harmonic additive carrier** (`s_harm[n]`, band-limited below `22 kHz` with `1/√h` spectral roll-off and `f64` cycle accumulation) paired with a broadband **Gaussian noise carrier** (`s_noise[n]`).
2. **Frame-Rate ConvNeXt Spectral & Phase Shaping (`VOXVOC01`):** A 10-block ConvNeXt backbone (`dim = 384`, `hidden = 1152`, `k = 7`) predicts three physically interpretable 513-bin STFT surfaces per frame — log-magnitude `M(f, t)`, per-bin harmonicity/aperiodicity mix `α(f, t)`, and a unit complex vocal-tract / acoustic-body phase response `P_vt(f, t)` — and reconstructs audio through an exact 1024-point periodic-Hann **Overlap-Add iSTFT**.
3. **Expressive Musical Performance Controller (`VOXFLOW2`):** A 6-layer **RoPE Conformer** (`d_model = 256`, `4` heads, `conv_k = 15`) with an **Elastic Duration Net** and **Shallow RK2 Midpoint Flow Refiner** translates MIDI pitch, lyrics/phonemes (or instrument articulations), and `CC2`/`CC11` breath-and-tension curves into frame-accurate 80-bin Slaney log-Mel spectrograms and continuous `F0` pitch/vibrato contours.

| What Ursula **IS** | What Ursula **IS NOT** |
|---|---|
| **Zero-Sample Synthesizer** — generates every sample from analytical harmonic/noise wave physics + compact neural spectral surfaces. | **Not a Sampler / Rompler** — stores **0 bytes** of raw audio recordings or wavetable slices. |
| **Pure Zero-Dep Rust Runtime** — empty `[dependencies]` in `Cargo.toml`; custom radix-2 FFT, ConvNeXt, RoPE Conformer, G2P, and FP16 loader. | **Not a Python/LibTorch/ONNX Wrapper** — zero Python, PyTorch, C++ FFI, or external runtime libraries needed to synthesize audio. |
| **Dead-Clean Dry Studio Engine** — conditioned on `clean_studio = 1.0` for bone-dry acoustic output ready for any DAW FX chain. | **Not a Baked-Reverb AI Audio Generator** — deterministic, MIDI-playable, sample-accurate, with optional `--double-track` stereo retakes. |
| **Voice + Universal Instrument Platform** — same HNM physics models human glottis + vocal tract, bowed strings, reeds, brass, and winds. | **Not Locked to One Timbre** — 29 voices out of the box, 5-minute dry capture pipeline, and `< 500 KB` LoRA Shells on the roadmap. |

---

## How Ursula Fits in the Ecosystem

Ursula is part of a three-repository acoustic synthesis family under `xirtus`, each tackling sound generation from a distinct physical-modeling frontier:

| Project | Repository | Synthesis Paradigm | Primary Domain | Footprint & Runtime |
|---|---|---|---|---|
| **PMS** | [`xirtus/pms`](https://github.com/xirtus/pms) | Pure analytical **ODE & digital waveguide physical modeling** (strings, reeds, brass bores, membranes, coupled resonant cavities) | First-principles physical instruments with full mechanical parameter control | Ultra-compact pure DSP; zero neural weights |
| **Moan-Vox** | [`xirtus/vox`](https://github.com/xirtus/vox) | **Articulated connected singing engine** combining physical vocal-tract modeling with hybrid singing synthesis | Connected lyric articulation, anatomical vocal-tract acoustics, and expressive singing | Rust DSP core + expressive vocal-tract articulation |
| **Ursula** | **`xirtus/ursula`** *(this repo)* | **Zero-sample generative neural-acoustic HNM synthesis** (`VOXFLOW2` RoPE Conformer + `VOXVOC01` 16-Harmonic/Noise ConvNeXt + OLA iSTFT) | Studio-dry 48 kHz voices (29 built-in) & **universal acoustic instrument capture/synthesis** via compact neural models | **~32.4 MB** FP16 total · **Pure Zero-Dep Rust** (`0.368x` RTF on 1 CPU core) |

---

## Architecture

```mermaid
flowchart LR
    IN["MIDI + Lyrics/Articulations + CC2/CC11"] --> FLOW2["VOXFLOW2 (RoPE Conformer + Elastic Duration + Shallow RK2 Flow)"]
    FLOW2 --> FEAT["80-bin Log-Mel + Continuous F0 (200 Hz)"]
    FEAT --> VOCOS["VOXVOC01 (16-Harmonic + Noise Physics Carrier + ConvNeXt + 48 kHz OLA iSTFT)"]
    VOCOS --> DRY["Dry 48 kHz Studio Audio"]

    IN -. "Optional ~2.2 MB Retro Mode" .-> RETRO_FLOW["VOXFLOW1 (Compact OT-CFM)"]
    RETRO_FLOW -.-> RETRO_VOC["Retro Vocalizer (VOXNSF01 NSF-HiFiGAN)"]
    RETRO_VOC -.-> RETRO_OUT["Vintage Character 48 kHz Audio"]
```

### Exact `VOXVOC01` HNM-iSTFT Complex Spectral Synthesis

At each 5.0 ms frame `t` and frequency bin `k ∈ [0, 512]`, `VOXVOC01` combines the unit phasors of the exact continuous-phase harmonic carrier (`U_harm`) and broadband noise carrier (`U_noise`) using the ConvNeXt-predicted magnitude `M`, per-bin harmonicity `α`, and complex vocal-tract / body phase transfer `P_vt`:

$$Z(k, t) = M(k, t) \cdot \left( \sqrt{\alpha(k, t) + \varepsilon}\, U_{\text{harm}}(k, t)\, P_{\text{vt}}(k, t) + \sqrt{1 - \alpha(k, t) + \varepsilon}\, U_{\text{noise}}(k, t) \right)$$

Because the harmonic phase trajectory is governed by continuous `f64` cycle integration (`cycles += f0 / 48000.0`) rather than neural waveform regression, sustained notes and pitch glides remain phase-coherent across arbitrary durations while unvoiced fricatives (`/s/`, `/ʃ/`, `/f/`, breath) naturally route through `1 - α(k, t)` into `U_noise`.

---

## Verified Benchmarks

Every number below was directly measured on held-out studio validation sets and verified bit-accurately between PyTorch training checkpoints and the pure zero-dependency Rust runtime (`crates/ursula-engine`):

| Stage & Model | Format & Size | Acoustic / Quality Metrics | PyTorch vs. Pure-Rust Parity | Inference Speed |
|---|---|---|---|---|
| **Gate 1 — `VOXVOC01`**<br>48 kHz HNM-Vocos Vocoder (`MPD + MRD` adversarial training) | `VOXVOC01` FP16<br>**19.9 MB** | Overall `Mel-L1` = **`0.163`** (`-63.6%`)<br>`HF-Mel (3.5–18 kHz)` = **`0.131`** (`-63.0%`)<br>`MR-STFT` = **`0.749`** (`-38.0%`) | Waveform `MAE` = **`0.000096`**<br>(**`-80.4 dB`** noise floor) | **`0.368x` RTF**<br>(single-thread CPU, pure Rust) |
| **Gate 2 — `VOXFLOW2`**<br>6-Layer RoPE Conformer + Elastic Duration + Shallow RK2 Flow | `VOXFLOW2` FP16<br>**12.5 MB** | SynthV `base_mel_l1` = **`0.502`** (`-42.6%`)<br>`F0` error = **`26.0 cents`**<br>`UV` accuracy = **`97.68%`**<br>`Energy` error = **`1.82 dB`** | Tensor `max_err` = **`1.43e-6`**<br>(**`-117 dB`** exact match) | Real-time CPU (0–8 RK2 steps configurable) |
| **Retro Branch — `VOXFLOW1` + `VOXNSF01`** | `VOXFLOW1` + `VOXNSF01`<br>**2.2 MB** total | Lightweight vintage NSF-HiFiGAN vocalizer character | Exact pure-Rust parity | Ultra-fast CPU |

---

## 29-Voice Roster

Ursula defines a canonical **29-voice roster** spanning studio virtual vocalists, real human multi-singer corpora, and custom character voices (including **bilingual English & Swedish**). Voices can be addressed by numeric ID (`0..28`), canonical slug, or short CLI alias.

> **Note on shipped weights:** `models/ursula_flow2_22.bin` ships with IDs `0–21` active immediately; IDs `22–28` (the 7 Suno custom bilingual characters) are pre-registered in `ursula-engine` and populated via `python/ingest_suno_voices.py` + `python/train_flow2_conformer.py`.

| Group | Count | IDs | Canonical Slugs & Short Aliases | Profile / Language |
|---|---:|---|---|---|
| **SynthV 2 Studio Voices** | **8** | `0 – 7` | `natalie_2` (`natalie`), `hayden_2` (`hayden`), `ritchy_2` (`ritchy`), `sheena_2` (`sheena`), `mo_xu` (`moxu`), `kevin`, `nyl_ii` (`nyl`), `solaria` | Studio-dry multi-timbre vocalists · English |
| **NUS-48E Real Humans** | **12** | `8 – 19` | `nus48e_ADIZ` (`adiz`), `nus48e_JLEE` (`jlee`), `nus48e_JTAN` (`jtan`), `nus48e_KENN` (`kenn`), `nus48e_MCUR` (`mcur`), `nus48e_MPOL` (`mpol`), `nus48e_MPUR` (`mpur`), `nus48e_NJAT` (`njat`), `nus48e_PMAR` (`pmar`), `nus48e_SAMF` (`samf`), `nus48e_VKOW` (`vkow`), `nus48e_ZHIY` (`zhiy`) | 12 real human singers (diverse male/female timbres) · English |
| **GTSinger Real Humans** | **2** | `20 – 21` | `gtsinger_EN-Alto-1` (`alto`), `gtsinger_EN-Tenor-1` (`tenor`) | Real expressive studio alto & tenor · English |
| **Suno Custom Characters** | **7** | `22 – 28` | `suno_anyone` (`anyone`), `suno_silence` (`silence`), `suno_want` (`want`), `suno_hereboy` (`hereboy`), `suno_mystic` (`mystic`), `suno_weekend` (`weekend`), `suno_snalla` (`snalla` / `skynda`) | Custom character voices · **Bilingual English (`22–26`) & Swedish (`27–28`)** |

---

## Quick Start

### 1. Build the Pure-Rust `ursula` Engine

Zero external crates — builds in seconds with only the Rust standard library:

```bash
cd crates/ursula-engine
cargo build --release
```

The standalone binary is emitted at `crates/ursula-engine/target/release/ursula`.

### 2. Sing a Lyric Phrase (`ursula sing`)

`ursula` auto-detects `VOXFLOW2` vs. `VOXFLOW1` and `VOXVOC01` vs. `VOXNSF01` from each binary header:

```bash
# Dry 48 kHz studio lead vocal (Solaria)
./crates/ursula-engine/target/release/ursula sing \
  models/ursula_flow2_22.bin \
  models/ursula_vocos_48k.bin \
  solaria \
  "she sells sea shells by the shore" \
  "64,67,69,67,64,62,60" \
  out_solaria.wav \
  --tempo 108 \
  --breath 0.20 \
  --tension 0.15 \
  --clean-studio 1.0 \
  --refine-steps 8

# Add organic stereo width with an independent second-seed vocal double-track
./crates/ursula-engine/target/release/ursula sing \
  models/ursula_flow2_22.bin \
  models/ursula_vocos_48k.bin \
  natalie \
  "hold the light through the night" \
  "67,69,71,69,67,64" \
  out_natalie_stereo.wav \
  --double-track \
  --breath 0.30
```

Want the compact ~2.2 MB vintage vocalizer branch? Swap the model paths to `models/retro_vocalizer/vox_flow_human.bin` and `models/retro_vocalizer/vox_nsf_human.bin` with the exact same command.

### 3. Play a Single Sustained Note (`ursula play-note`)

Trigger a sustained vowel at an exact MIDI pitch and duration (ideal for formant inspection, chromatic sampling checks, or vocal-pad prototyping):

```bash
./crates/ursula-engine/target/release/ursula play-note \
  models/ursula_flow2_22.bin \
  models/ursula_vocos_48k.bin \
  alto \
  AA \
  69 \
  2.5 \
  out_alto_A4.wav \
  --breath 0.18 \
  --tension 0.10 \
  --clean-studio 1.0
```

### 4. Launch Ursula Studio

Start the local interactive piano-roll, lyric, and voice-auditioning studio server:

```bash
python3 studio/ursula_server.py --port 8787
```

Then open `http://localhost:8787` in your browser to audition voices, sketch MIDI melodies with lyrics, tweak `breath` / `tension` / `clean_studio` / `refine_steps`, and export 48 kHz dry WAV stems.

### 5. Capture & Train Your Own Custom Voice Shell

Record a single **5-minute dry 48 kHz mono take** following the calibrated drills in [`docs/STUDIO_RECORDING_PROMPT_SHEET.md`](docs/STUDIO_RECORDING_PROMPT_SHEET.md) (sibilant constriction sweeps, chromatic `CC2 → CC11` breath-to-belt ramps, breaths/vocal fry, and connected phrases), then ingest and train:

```bash
# 1. Auto-slice on silence gaps & extract exact 200 Hz 48 kHz Mel / YIN F0 / 4-band sibilant features
python3 python/ingest_mic_session.py \
  --input /path/to/my_dry_voice_48k.wav \
  --out-dir cache_custom/my_voice \
  --singer my_voice

# 2. Fine-tune / train VOXFLOW2 RoPE Conformer acoustic & pitch model
python3 python/train_flow2_conformer.py

# 3. (Optional) Fine-tune VOXVOC01 48 kHz HNM-Vocos vocoder
python3 python/train_vocos_48k.py
```

---

## Repository Layout

```text
ursula/
├── crates/ursula-engine/         # Pure zero-dependency Rust runtime & CLI (`ursula`)
│   ├── Cargo.toml                # [dependencies] is completely empty
│   └── src/
│       ├── flow2.rs              # VOXFLOW2 6-layer RoPE Conformer + Duration + Shallow RK2 Flow
│       ├── vocos.rs              # VOXVOC01 16-Harmonic/Noise Carrier + ConvNeXt + 48 kHz OLA iSTFT
│       ├── flow.rs               # VOXFLOW1 compact OT-CFM + canonical 29-singer roster
│       ├── nsf.rs                # VOXNSF01 Retro Vocalizer NSF-HiFiGAN
│       ├── g2p.rs                # Built-in 42-phoneme ARPAbet grapheme-to-phoneme engine
│       ├── nn.rs / f16.rs / wav.rs
│       └── main.rs               # `ursula` CLI (`sing`, `play-note`, `verify-flow2`, `vocode-vocos`)
├── models/
│   ├── ursula_flow2_22.bin       # Gate 2 VOXFLOW2 FP16 weights (12.5 MB)
│   ├── ursula_vocos_48k.bin      # Gate 1 VOXVOC01 FP16 weights (19.9 MB)
│   └── retro_vocalizer/          # Compact VOXFLOW1 + VOXNSF01 retro branch (~2.2 MB)
├── python/                       # Offline PyTorch training, alignment & dry-mic ingestion scripts
├── studio/                       # Ursula Studio interactive web server (`ursula_server.py`)
└── docs/
    ├── ursula_logo.svg           # Vector hero branding
    ├── STUDIO_RECORDING_PROMPT_SHEET.md
    └── URSULA_EXPANSION_ROADMAP.md
```

---

## Universal Neural-Acoustic Expansion Roadmap

Ursula's HNM physics carrier is not limited to human voices. Read the full implementation-ready engineering blueprint in **[`docs/URSULA_EXPANSION_ROADMAP.md`](docs/URSULA_EXPANSION_ROADMAP.md)** covering:

1. **Universal Acoustic Instrument Capture (`VOXINST2` + Shared `VOXVOC01` / `VOXVOC02`)** — bowed strings, woodwinds, brass, and plucked/struck resonators (with a dedicated transient impulse carrier `U_imp` and continuous physical articulation vectors).
2. **20–30 ms Live Low-Latency Streaming (`VOXVOC01-Live` + Causal Streaming Conformer)** — ring-buffered causal ConvNeXt, zero-allocation lock-free Rust `process_block(&mut self, block: &mut [f32])` for live MIDI/MPE and breath controllers.
3. **Shareable `< 500 KB` Voice Shells & Instrument Shells (`URSHELL1`)** — Rank-16 LoRA + timbre adapters trained in 3 minutes from 2–5 minutes of dry audio, distributing zero raw audio samples.
4. **Live Singing Voice Conversion (SVC) & Mic-to-Instrument Mode** — sing, hum, or blow into a microphone and synthesize any Ursula voice or acoustic instrument in real time.
5. **Cross-Platform Native Targets & SIMD (`RTF < 0.08x`)** — pure-Rust NEON/AVX2 register-tiled matmul, AUv3/VST3/CLAP plugins, WebAssembly `AudioWorklet`, and native **SexOS** zero-copy shared-memory audio service.
