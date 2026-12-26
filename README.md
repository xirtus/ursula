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

**Ursula** is a **Zero-Sample 48 kHz Harmonic-Plus-Noise Neural-Acoustic Synthesizer** written in **100% pure, zero-dependency Rust** (`ursula` CLI + `libursula_engine.dylib` C-ABI FFI + native macOS `UrsulaGlass.app` + local Ursula Studio). From a single lightweight binary and ~32 MB of FP16 acoustic weights (`VOXFLOW2` + `VOXVOC02-OMNI-SUPER-v2`), Ursula synthesizes dry, studio-grade 48 kHz singing across **all 29 shipped voices** — plus physical instrument carriers (`LF / Brass / Bowed / Reed`) — with zero stored audio samples, zero external Rust crates, and zero Python or GPU required at inference.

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
  <em><strong>Live Anatomical Choir / MPE Stage</strong> — 2D Vowel XY Pad (<code>AH / EE / OH / EH / OO</code>) driving live 3D jaw, tongue, lip rounding, and vocal-fold glow, paired with <code>SOLO | CHOIR | INSTRUMENTS</code> staging (<code>CHOIR</code> enables stereo <code>--double-track</code>; <code>INSTRUMENTS</code> selects physical carriers <code>LF / Brass / Bowed / Reed</code> on <code>VOXVOC02-OMNI-SUPER-v2</code>), CC2/CC11 faders, Lyric-Step ribbon, and 3-octave WebMIDI keyboard.</em>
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

Traditional sample libraries (multisampled vocal/orchestral packs) stitch together gigabytes of recorded WAV slices. Pure waveform neural vocoders (HiFi-GAN / WaveNet) hallucinate metallic phase artifacts on sustained harmonics. **Ursula bridges analytical wave physics and neural spectral modeling:**

1. **Exact Continuous-Phase Wave Physics Carriers (`CarrierGen`):** Every frame (`hop = 240`, `200 Hz` / `5.0 ms` at `48 kHz`) is excited by an exact continuous-phase **256-harmonic band-limited additive carrier** (`VOXVOC02-OMNI-SUPER-v2`, `H = 256`, `f64` cycle accumulation below Nyquist; backward-compatible with legacy `VOXVOC01` `H = 16`) paired with a broadband **Gaussian noise carrier** (`s_noise[n]`). Pure-Rust physical carriers (`LfGlottalSource`, `BurgersBrassCarrier`, `BowedHelmholtzCarrier`, `ReedBeatingCarrier`) and `physics-sculpt` (`vocal_silk`, `operatic_ring`, `breathy_intimate`, `neutral`) are built directly into `crates/ursula-engine/src/physics.rs`.
2. **Frame-Rate ConvNeXt Spectral & Phase Shaping (`VOXVOC02-OMNI-SUPER-v2`):** A 10-block ConvNeXt backbone (`dim = 384`, `hidden = 1152`, `k = 7`, `19.9 MB` FP16, `flags = 3`: `FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT`) predicts three physically interpretable 513-bin STFT surfaces per frame — log-magnitude `M(f, t)`, per-bin harmonicity/aperiodicity mix `α(f, t)`, and a unit complex vocal-tract / acoustic-body phase response `P_vt(f, t)` — achieving **`93.71/100` ECHOGRAM (`8/8 CLEAN`)** through an exact 1024-point periodic-Hann **Overlap-Add iSTFT**.
3. **Expressive Musical Performance Controller (`VOXFLOW2`):** A 6-layer **RoPE Conformer** (`d_model = 256`, `4` heads, `conv_k = 15`) with an **Elastic Duration Net** and **Shallow RK2 Midpoint Flow Refiner** translates MIDI pitch, lyrics/phonemes, presets/prompts, and `CC2`/`CC11` breath-and-tension curves into frame-accurate 80-bin Slaney log-Mel spectrograms and continuous `F0` pitch/vibrato contours.

| What Ursula **IS** | What Ursula **IS NOT** |
|---|---|
| **Zero-Sample Synthesizer** — generates every sample from analytical harmonic/noise wave physics + compact neural spectral surfaces. | **Not a Sampler / Rompler** — stores **0 bytes** of raw audio recordings or wavetable slices. |
| **Pure Zero-Dep Rust Core + Native C-ABI FFI & `UrsulaGlass.app`** — empty `[dependencies]` in `Cargo.toml`; standalone `1.4 MB` CLI + `890 KB` `libursula_engine.dylib` powering native macOS `UrsulaGlass.app`. | **Not a Python/LibTorch/ONNX Wrapper** — zero Python, PyTorch, or external runtime libraries needed to synthesize audio (Python is optional for offline training & the stdlib Studio web UI). |
| **Dead-Clean Dry Studio Engine** — conditioned on `clean_studio = 1.0` for bone-dry acoustic output ready for any DAW FX chain, plus optional `--physics` acoustic sculpt and `--double-track` stereo retakes. | **Not a Baked-Reverb AI Audio Generator** — deterministic, MIDI-playable, sample-accurate; live Studio & `UrsulaGlass` playback is currently note-at-a-time monophonic batch synthesis (multi-track stems via `.oscore` CLI `render`). |
| **29 Shipped Voices + Data-Only Voice Cloning** — all 29 voices shipped out of the box (`ursula_flow2_22.bin` + `ursula_flow2_29.bin`), `<15 ms` SHA-256-sealed `URSHELL1` shells, and `<500 KB` fold-in-place `URSLORA1` adapters (zero extra inference FLOPs). | **Not Locked to One Timbre** — open binary formats (`VOXFLOW2`, `VOXVOC02`, `URSHELL1`, `URSLORA1`, OpenSing v1 `.osing`/`.oscore`), 100% offline with zero DRM. |

---

## How Ursula Fits in the Ecosystem

Ursula is part of a three-repository acoustic synthesis family under `xirtus`, each tackling sound generation from a distinct physical-modeling frontier:

| Project | Repository | Synthesis Paradigm | Primary Domain | Footprint & Runtime |
|---|---|---|---|---|
| **PMS** | [`xirtus/pms`](https://github.com/xirtus/pms) | Pure analytical **ODE & digital waveguide physical modeling** (strings, reeds, brass bores, membranes, coupled resonant cavities) | First-principles physical instruments with full mechanical parameter control | Ultra-compact pure DSP; zero neural weights |
| **Moan-Vox** | [`xirtus/vox`](https://github.com/xirtus/vox) | **Articulated connected singing engine** combining physical vocal-tract modeling with hybrid singing synthesis | Connected lyric articulation, anatomical vocal-tract acoustics, and expressive singing | Rust DSP core + expressive vocal-tract articulation |
| **Ursula** | **`xirtus/ursula`** *(this repo)* | **Zero-sample generative neural-acoustic HNM synthesis** (`VOXFLOW2` RoPE Conformer + `VOXVOC02-OMNI-SUPER-v2` 256-Harmonic/Noise ConvNeXt + OLA iSTFT) | Studio-dry 48 kHz voices (**29 shipped**) + physical carriers (`LF/Brass/Bowed/Reed`) & data-only `URSHELL1`/`URSLORA1` voice shells | **~32.4 MB** FP16 active pair · **Pure Zero-Dep Rust** (`0.096x–0.108x` vocoder RTF / `0.307x` full `sing_pcm` RTF on 1 CPU core) |

---

## Architecture

```mermaid
flowchart LR
    IN["MIDI + Lyrics/Phonemes + Presets/Prompt + CC2/CC11"] --> FLOW2["VOXFLOW2 (RoPE Conformer + Elastic Duration + Shallow RK2 Flow)"]
    FLOW2 --> FEAT["80-bin Log-Mel + Continuous F0 (200 Hz)"]
    FEAT --> VOCOS["VOXVOC02-OMNI-SUPER-v2 (H=256 Harmonic + Noise Physics Carrier + ConvNeXt + 48 kHz OLA iSTFT)"]
    VOCOS --> DRY["Dry 48 kHz Studio Audio (+ Optional Physics Sculpt / Double-Track)"]

    IN -. "Optional ~2.2 MB Retro Mode" .-> RETRO_FLOW["VOXFLOW1 (Compact OT-CFM)"]
    RETRO_FLOW -.-> RETRO_VOC["Retro Vocalizer (VOXNSF01 NSF-HiFiGAN)"]
    RETRO_VOC -.-> RETRO_OUT["Vintage Character 48 kHz Audio"]
```

### Exact `VOXVOC02` / `VOXVOC01` HNM-iSTFT Complex Spectral Synthesis

At each 5.0 ms frame `t` and frequency bin `k ∈ [0, 512]`, `VOXVOC02-OMNI-SUPER-v2` (`H = 256`, with `FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT`, backward-compatible with `VOXVOC01` `H = 16`) combines the unit phasors of the exact continuous-phase harmonic carrier (`U_harm`) and broadband noise carrier (`U_noise`) using the ConvNeXt-predicted magnitude `M`, per-bin harmonicity `α`, and complex vocal-tract / body phase transfer `P_vt`:

$$Z(k, t) = M(k, t) \cdot \left( \sqrt{\alpha(k, t) + \varepsilon}\, U_{\text{harm}}(k, t)\, P_{\text{vt}}(k, t) + \sqrt{1 - \alpha(k, t) + \varepsilon}\, U_{\text{noise}}(k, t) \right)$$

Because the harmonic phase trajectory is governed by continuous `f64` cycle integration (`cycles += f0 / 48000.0`) rather than neural waveform regression, sustained notes and pitch glides remain phase-coherent across arbitrary durations while unvoiced fricatives (`/s/`, `/ʃ/`, `/f/`, breath) naturally route through `1 - α(k, t)` into `U_noise`.

---

## Verified Benchmarks

Every number below was directly measured on held-out studio validation sets and verified against the pure zero-dependency Rust runtime (`crates/ursula-engine`, Apple M5 `--release` single-thread CPU):

| Stage & Model | Format & Size | Acoustic / Quality Metrics | PyTorch vs. Pure-Rust Parity | Inference Speed |
|---|---|---|---|---|
| **Default Vocoder — `VOXVOC02-OMNI-SUPER-v2`**<br>48 kHz 256-Harmonic HNM-Vocos (`ursula_vocos_v2_48k.bin`) | `VOXVOC02` FP16<br>**19.9 MB** (`H=256`, `flags=3`) | ECHOGRAM Void Score = **`93.71/100`**<br>**`8/8 CLEAN`** (zero vacuum void / white-hiss artifacts) | Bit-verified `VOXVOC02` header + OLA iSTFT + `URSLORA1` zero-FLOP fold | **`0.096x–0.108x` RTF**<br>(isolated vocoder, 1 CPU core) |
| **Legacy A/B Vocoder — `VOXVOC01`**<br>48 kHz 16-Harmonic HNM-Vocos (`ursula_vocos_48k.bin`) | `VOXVOC01` FP16<br>**19.9 MB** (`H=16`, `flags=0`) | Overall `Mel-L1` = **`0.163`** (`-63.6%`)<br>`HF-Mel (3.5–18 kHz)` = **`0.131`** (`-63.0%`)<br>`MR-STFT` = **`0.749`** (`-38.0%`) | Waveform `MAE` = **`0.000096`**<br>(**`-80.4 dB`** noise floor) | **`0.368x` RTF**<br>(legacy baseline, 1 CPU core) |
| **Acoustic Model — `VOXFLOW2`**<br>6-Layer RoPE Conformer + Elastic Duration + Shallow RK2 Flow (`ursula_flow2_22.bin` + `ursula_flow2_29.bin`) | `VOXFLOW2` FP16<br>**12.5 MB** each (**29 voices shipped**) | Ref Synth `base_mel_l1` = **`0.502`** (`-42.6%`)<br>`F0` error = **`26.0 cents`**<br>`UV` accuracy = **`97.68%`**<br>`Energy` error = **`1.82 dB`** | Tensor `max_err` = **`1.43e-6`**<br>(**`-117 dB`** exact match) | **`0.200x` RTF** (`play_note_pcm`, `steps=0`) / **`0.307x` RTF** (`sing_pcm`, `steps=0`) |
| **Native C-ABI FFI + `UrsulaGlass.app`** | `libursula_engine.dylib` **890 KB** + SwiftUI `.app` | Resident zero-reload RAM engine (`ursula_engine_create`, `sing_pcm`, `play_note_pcm`, `physics_sculpt_pcm`) | Identical Rust engine core | **`30.5 ms`** one-time RAM load (`0 ms` per-note reload) |
| **Retro Branch — `VOXFLOW1` + `VOXNSF01`** | `VOXFLOW1` + `VOXNSF01`<br>**2.2 MB** total | Lightweight vintage NSF-HiFiGAN vocalizer character | Exact pure-Rust parity | Ultra-fast CPU |

---

## 29-Voice Roster

Ursula ships a canonical **29-voice roster** spanning studio virtual vocalists, real human multi-singer corpora, and custom character voices (including **English & Swedish**). Voices can be addressed by numeric ID (`0..28`), canonical slug, or short CLI alias.

> **Shipped weights (`29/29` ready out of the box):** Both `models/ursula_flow2_22.bin` (base studio & real-human IDs `0–21`) and `models/ursula_flow2_29.bin` (custom character IDs `22–28`, flagged `preview` in Studio routing) are shipped in `models/` and routed automatically by `studio/ursula_server.py` and `UrsulaGlass.app`. Note: explicit ARPAbet `--phonemes-score` or `.oscore` `render` gives highest pronunciation fidelity for Swedish phrases.

| Group | Count | IDs | Canonical Slugs & Short Aliases | Profile / Language |
|---|---:|---|---|---|
| **Ref Synth Studio Voices** | **8** | `0 – 7` | `laura`, `owen`, `marcus`, `nina`, `theo`, `henry`, `ivy`, `grace` | Studio-dry multi-timbre vocalists · English |
| **NUS-48E Real Humans** | **12** | `8 – 19` | `nus48e_ADIZ` (`adiz`), `nus48e_JLEE` (`jlee`), `nus48e_JTAN` (`jtan`), `nus48e_KENN` (`kenn`), `nus48e_MCUR` (`mcur`), `nus48e_MPOL` (`mpol`), `nus48e_MPUR` (`mpur`), `nus48e_NJAT` (`njat`), `nus48e_PMAR` (`pmar`), `nus48e_SAMF` (`samf`), `nus48e_VKOW` (`vkow`), `nus48e_ZHIY` (`zhiy`) | 12 real human singers (diverse male/female timbres) · English |
| **GTSinger Real Humans** | **2** | `20 – 21` | `gtsinger_EN-Alto-1` (`alto`), `gtsinger_EN-Tenor-1` (`tenor`) | Real expressive studio alto & tenor · English |
| **Custom Characters** | **7** | `22 – 28` | `custom_anyone` (`anyone`), `custom_silence` (`silence`), `custom_want` (`want`), `custom_hereboy` (`hereboy`), `custom_mystic` (`mystic`), `custom_weekend` (`weekend`), `custom_snalla` (`snalla` / `skynda`) | Custom character voices · **Bilingual English (`22–26`) & Swedish (`27–28`)** |

---

## Quick Start

### 1. Build the Pure-Rust `ursula` Engine & C-ABI FFI

Zero external crates — builds in seconds with only the Rust standard library:

```bash
cd crates/ursula-engine
cargo build --release
```

Emits the standalone CLI at `crates/ursula-engine/target/release/ursula` (`1.4 MB`) and C-ABI FFI library at `crates/ursula-engine/target/release/libursula_engine.dylib` (`890 KB`).

### 2. Sing a Lyric Phrase (`ursula sing`)

`ursula` auto-detects `VOXFLOW2` vs. `VOXFLOW1` and `VOXVOC02` / `VOXVOC01` vs. `VOXNSF01` from each binary header:

```bash
# Dry 48 kHz studio lead vocal (Grace via VOXVOC02-OMNI-SUPER-v2)
./crates/ursula-engine/target/release/ursula sing \
  models/ursula_flow2_22.bin \
  models/ursula_vocos_v2_48k.bin \
  grace \
  "she sells sea shells by the shore" \
  "64,67,69,67,64,62,60" \
  out_grace.wav \
  --tempo 108 \
  --breath 0.20 \
  --tension 0.15 \
  --clean-studio 1.0 \
  --refine-steps 0

# Add organic stereo width, timbre sliders & physical acoustics sculpt
./crates/ursula-engine/target/release/ursula sing \
  models/ursula_flow2_22.bin \
  models/ursula_vocos_v2_48k.bin \
  laura \
  "hold the light through the night" \
  "67,69,71,69,67,64" \
  out_laura_stereo.wav \
  --double-track \
  --breath 0.30 \
  --chest 0.20 \
  --air 0.45 \
  --brightness 0.10 \
  --physics vocal_silk \
  --refine-steps 0
```

For a face that sings along, add `--sounds out_grace.csv`. It writes when each sound begins and ends, one `sound,start_s,end_s` per line with ARPAbet names. [Foreplay](https://github.com/xirtus/foreplay) reads the pair: put the WAV and the CSV in one folder and people in the game can sing the line.

Want to audition the legacy `VOXVOC01` baseline or compact ~2.2 MB vintage vocalizer branch? Swap the vocoder path to `models/ursula_vocos_48k.bin` or `models/retro_vocalizer/vox_flow_human.bin` + `models/retro_vocalizer/vox_nsf_human.bin`.

### 3. Play a Single Sustained Note (`ursula play-note`)

Trigger a sustained vowel at an exact MIDI pitch and duration (ideal for formant inspection, chromatic sampling checks, or vocal-pad prototyping):

```bash
./crates/ursula-engine/target/release/ursula play-note \
  models/ursula_flow2_22.bin \
  models/ursula_vocos_v2_48k.bin \
  alto \
  AA \
  69 \
  2.5 \
  out_alto_A4.wav \
  --breath 0.18 \
  --tension 0.10 \
  --clean-studio 1.0 \
  --refine-steps 0
```

### 4. Launch Ursula Studio or Native `UrsulaGlass.app`

Start the local interactive piano-roll, lyric, and voice-auditioning studio server (strictly localhost-origin secured):

```bash
python3 studio/ursula_server.py --port 8787
```

Then open `http://127.0.0.1:8787` in your browser to audition all 29 voices, A/B `VOXVOC02-OMNI-SUPER-v2` vs `VOXVOC01` vs `VOXNSF01`, tweak expression knobs & `physics-sculpt`, clone `<15 ms` `URSHELL1` shells, and export 48 kHz dry WAV stems.

On macOS, you can also launch the native SwiftUI frontend backed directly by resident `libursula_engine.dylib`:

```bash
open dist/UrsulaGlass.app
```

### 5. Clone & Train Your Own Custom Voice Shell (`URSHELL1` / `URSLORA1`)

Extract an instant `<15 ms` SHA-256-verified `URSHELL1` voice shell directly in pure Rust, or train a `<500 KB` fold-in-place `URSLORA1` adapter / fine-tuned `VOXFLOW2` checkpoint from a dry 48 kHz take (see [`docs/STUDIO_RECORDING_PROMPT_SHEET.md`](docs/STUDIO_RECORDING_PROMPT_SHEET.md)):

```bash
# 1. Instant <15 ms pure-Rust URSHELL1 voice shell
./crates/ursula-engine/target/release/ursula clone-shell \
  /path/to/my_dry_voice_48k.wav \
  --out studio/shells/my_voice.shell \
  --name my_voice

# 2. (Optional) Train a <500 KB fold-in-place URSLORA1 adapter
python3 python/train_urshell_lora.py \
  --input /path/to/my_dry_voice_48k.wav \
  --out-shell studio/shells/my_voice.shell \
  --name my_voice

# 3. (Optional) Full dry-mic ingestion & VOXFLOW2 / VOXVOC02 fine-tuning
python3 python/ingest_mic_session.py \
  --input /path/to/my_dry_voice_48k.wav \
  --out-dir cache_custom/my_voice \
  --singer my_voice
python3 python/train_flow2_conformer.py
```

---

## Repository Layout

```text
ursula/
├── crates/ursula-engine/         # Pure zero-dependency Rust runtime, CLI (`ursula`) & C-ABI FFI (`libursula_engine.dylib`)
│   ├── Cargo.toml                # [dependencies] is completely empty
│   └── src/
│       ├── flow2.rs              # VOXFLOW2 6-layer RoPE Conformer + Duration + Shallow RK2 Flow
│       ├── vocos.rs              # VOXVOC02 (H=256) / VOXVOC01 (H=16) HNM-Vocos + URSLORA1 fold + OLA iSTFT
│       ├── physics.rs            # Pure-Rust physics-sculpt + LF/Brass/Bowed/Reed physical carriers
│       ├── ffi.rs                # Resident zero-reload C-ABI FFI (`ursula_ffi.h`)
│       ├── presets.rs / shell.rs # 18-voice Preset Vault, Prompt-to-Sliders & SHA-256 URSHELL1 shells
│       ├── osing.rs / oscore.rs  # OpenSing v1 `.osing` archive & `.oscore` multi-track renderer
│       ├── verify.rs             # Pure-Rust MPM-FFT pitch/clipping & ECHOGRAM E_ih verifier
│       ├── flow.rs / nsf.rs      # VOXFLOW1 compact OT-CFM + VOXNSF01 Retro Vocalizer + 29-voice roster
│       ├── g2p.rs / expression.rs / nn.rs / f16.rs / wav.rs
│       └── main.rs               # `ursula` CLI (`sing`, `play-note`, `render`, `clone-shell`, `physics-sculpt`, `verify`, ...)
├── apps/UrsulaGlass/             # Native macOS SwiftUI app powered by resident `libursula_engine.dylib`
├── dist/UrsulaGlass.app/         # Packaged macOS application bundle
├── models/
│   ├── ursula_flow2_22.bin       # VOXFLOW2 FP16 base checkpoint (IDs 0–21, 12.5 MB)
│   ├── ursula_flow2_29.bin       # VOXFLOW2 FP16 29-voice checkpoint (custom IDs 22–28, 12.5 MB)
│   ├── ursula_vocos_v2_48k.bin   # Default VOXVOC02-OMNI-SUPER-v2 FP16 vocoder (H=256, 93.71/100 8/8 CLEAN, 19.9 MB)
│   ├── ursula_vocos_48k.bin      # Legacy VOXVOC01 FP16 vocoder for A/B comparison (H=16, 19.9 MB)
│   ├── presets/ursula_presets_v1.json
│   ├── voices.json               # Canonical 29-voice manifest
│   └── retro_vocalizer/          # Compact VOXFLOW1 + VOXNSF01 retro branch (~2.2 MB)
├── python/                       # Offline PyTorch training, LoRA (`train_urshell_lora.py`) & dry-mic ingestion scripts
├── scripts/                      # Portable Colab->Rust->Release forge & test harnesses (`ursula_colab_forge.py`)
├── studio/                       # Ursula Studio pure-stdlib local web server (`ursula_server.py`) & UI (`index.html`)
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

---

## References: The Free Datasets Ursula Learned From

Ursula sings because researchers recorded, labelled and shared these collections for free. We are proud to have trained on them, and we recommend every one of them. None of their audio is in this repository.

- **[GTSinger](https://huggingface.co/datasets/AaronZ345/GTSinger)** — professional singers, recorded in a studio, with the techniques they used marked by hand. Voices 20 (alto) and 21 (tenor), the acoustic model shared by all 29 voices, and the vocoders were trained on its English recordings. It gave Ursula its two most expressive human voices. License: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
  > Y. Zhang, C. Pan, W. Guo, R. Li, Z. Zhu, J. Wang, W. Xu, J. Lu, Z. Hong, C. Wang, L. Zhang, J. He, Z. Jiang, Y. Chen, C. Yang, J. Zhou, X. Cheng, Z. Zhao. [*GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks*](https://arxiv.org/abs/2409.13832). NeurIPS 2024, Datasets and Benchmarks Track.
- **[NUS-48E](https://ieeexplore.ieee.org/document/6694316/)** — twelve people singing and speaking the same songs, with every phoneme labelled. Voices 8 to 19, the shared acoustic model and the `VOXVOC01` vocoder were trained on its singing. It gave Ursula twelve different human voices and taught it how sung English differs from spoken English. Terms: research use only.
  > Z. Duan, H. Fang, B. Li, K. C. Sim, Y. Wang. *The NUS Sung and Spoken Lyrics Corpus: A Quantitative Comparison of Singing and Speech*. APSIPA ASC 2013.
- **[VCTK](https://doi.org/10.7488/ds/2645)** — English read by 110 speakers with many accents. The `VOXVOC02` vocoder was trained on 500 of its recordings. Its clean, dry speech sharpened Ursula's consonants. License: open, with attribution (see the dataset page).
  > J. Yamagishi, C. Veaux, K. MacDonald. *CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92)*. University of Edinburgh, 2019.
- **[TinySOL](https://doi.org/10.5281/zenodo.3685367)** — single notes from orchestral instruments, recorded at Ircam. The `VOXVOC02` vocoder was trained on it, and its error on instrument notes fell by more than half. License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  > C.-E. Cella, D. Ghisi, V. Lostanlen, F. Lévy, J. Fineberg, Y. Maresz. *TinySOL: an audio dataset of isolated musical notes*. Zenodo, 2020.
- **[GuitarSet](https://doi.org/10.5281/zenodo.3371780)** — acoustic guitar playing with detailed transcriptions. The `VOXVOC02` vocoder was trained on it, which taught it plucked strings. License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  > Q. Xi, R. Bittner, J. Pauwels, X. Ye, J. P. Bello. *GuitarSet: A Dataset for Guitar Transcription*. ISMIR 2018.
