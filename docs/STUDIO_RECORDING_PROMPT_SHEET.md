# Moan-Vox Studio Vocal Recording Prompt Sheet (5-Minute Dry Calibration)

> **Purpose:** Capture a single **5-minute, studio-dry, close-mic mono vocal take** (or clean de-reverbed vocal stem) that calibrates **VOXFLOW1** (elastic duration + prosody + 80-bin Slaney log-Mel) and **VOXNSF01** (48 kHz NSF-HiFiGAN vocoder) across sibilant constriction morphs, breath-to-belt dynamics (`CC2 → CC11`), real studio breaths/vocal fry/glottal stops, and connected A/B singing phrases.

---

## 0. Studio Signal-Chain & Booth Checklist (Read Before Hitting Record)

| Setting | Exact Specification | Why It Matters |
|---|---|---|
| **Format** | **48,000 Hz · 24-bit · Mono PCM WAV** | Native contract of `mel.py`, `VOXFLOW1`, and `VOXNSF01` (`HOP = 240`, exact `5.0 ms` / `200 Hz` frames). |
| **Mic & Placement** | Large-diaphragm condenser or studio dynamic, **12–15 cm (5–6 in)** distance, **15° off-axis** | Captures full `4–10 kHz` `/s/` and `2–4 kHz` `/ʃ/` detail without plosive overload. |
| **Pop Filter** | **Dual-mesh nylon or metal pop shield** 5 cm in front of capsule | Blocks `/p, t, k/` air blasts without dulling high-frequency fricatives. |
| **Acoustic Space** | Dead dry booth or heavy blanket enclosure (**RT60 < 60 ms**) | Zero room reflections; reverb smears consonant bursts and breaks inverse fitting. |
| **FX Chain** | **ZERO FX** — no reverb, delay, EQ, compressor, de-esser, noise gate, or pitch correction | De-essers destroy `/s/` & `/ʃ/` energy; gates clip quiet inhales, `/f, θ/` tails, and vocal fry. |
| **Gain Staging** | Full belt peaks at **`-6 to -3 dBFS`**; whisper breaths stay above **`-50 dBFS`** | Preserves full dynamic range for Pass 2 (`CC2 → CC11`) without clipping. |
| **Utterance Gaps** | Leave a clean **`0.4–0.6 s` silence gap (`> 250 ms`)** between every item | Enables automatic, zero-clip utterance slicing in `ingest_mic_session.py`. |

### 5-Minute Session Time Budget

| Block | Timecode | Content | Target Slices |
|---|---|---|---|
| **Pre-Roll** | `0:00 – 0:05` | 3 s pure room tone (breath held, zero movement) + spoken slate (*"Singer name, dry 48k take 1"*) | Room floor ref |
| **Pass 1** | `0:05 – 1:25` | Sibilant & Affricate Morph Drills (`SH / S / CH / TS / F / TH`) | ~22 slices |
| **Pass 2** | `1:25 – 2:55` | Chromatic Breath-to-Belt Ramps (`CC2 → CC11`, every 3rd semitone) | 14–18 slices |
| **Pass 3** | `2:55 – 3:55` | Studio Breaths, Descending Vocal Fry & Glottal Stops | 30 slices |
| **Pass 4** | `3:55 – 5:00` | Connected A/B Evaluation Melodies (4 phrases) | 4–8 slices |

---

## Pass 1 — Sibilant & Affricate Morph Drills (`0:05 – 1:25`)

> **Calibration Target:** Maps exact 4-band unvoiced spectral centroids and energy envelopes across **`2–4 kHz` (`/ʃ/`)**, **`4–10 kHz` (`/s/`)**, and **`1.5–8 kHz` (`/f, θ/`)**, plus affricate stop-closure + burst timing (`CH`, `TS`).

### 1A. Continuous 5-Second Constriction Sweeps (`0:05 – 0:20`)

Hold steady, unvoiced airflow (zero vocal fold pitch) for **5.0 seconds per sweep**. Morph tongue blade and lips **smoothly without stopping the air**, pausing **0.5 s** between takes.

| Take | Timecode | Continuous 5.0 s Morph Trajectory (1.0 s per target) | Acoustic Focus |
|---|---|---|---|
| **1A-1** | `0:05 – 0:11` | `sss (1s) ──▶ shhh (1s) ──▶ sss (1s) ──▶ fff (1s) ──▶ thhh (1s)` | Forward centroid sweep: `7 kHz → 2.8 kHz → 7 kHz → diffuse 1.5–8 kHz` |
| **1A-2** | `0:12 – 0:18` | `shhh (1s) ──▶ sss (1s) ──▶ thhh (1s) ──▶ fff (1s) ──▶ shhh (1s)` | Reverse hysteresis + lip-rounding return into dark `/ʃ/` |

### 1B. Rapid CV Sibilant & Affricate Grid (`0:20 – 0:45`)

Sing at a relaxed mid-chest pitch (Alto/Soprano: **`E4`**, Baritone/Tenor: **`A3`**) around **100 BPM**. Keep each triplet crisp (~1.5 s), then leave a **0.5 s silence gap** before the next triplet. Perform each row **2×** (Take 1: natural studio; Take 2: bright/articulate).

| Row | Target | Spoken/Sung Triplet | IPA | Timing & Articulation Cue |
|---|---|---|---|---|
| **1B-1** | `/s/` | `sa · see · soo` (×2) | `/sɑ · si · su/` | Clean `110–140 ms` `/s/` hiss before each vowel; notice lip-rounding shift on `soo`. |
| **1B-2** | `/ʃ/` | `sha · shee · shoo` (×2) | `/ʃɑ · ʃi · ʃu/` | Full lip protrusion; keep `2–4 kHz` body rich and distinct from `/s/`. |
| **1B-3** | `/tʃ/` | `cha · chee · choo` (×2) | `/tʃɑ · tʃi · tʃu/` | Audible stop closure (`30–50 ms`) followed by tight `80–110 ms` palatal burst. |
| **1B-4** | `/ts/` | `tsa · tsee · tsoo` (×2) | `/tsɑ · tsi · tsu/` | Crisp alveolar stop-to-`/s/` release (`4–10 kHz` burst — no `/ʃ/` bleed). |
| **1B-5** *(opt)* | `/f, θ/` | `fa · fee · foo` / `tha · thee · thoo` | `/fɑ·fi·fu/` · `/θɑ·θi·θu/` | Light upper-teeth contact; keep gentle diffuse air steady (`90–120 ms`). |

### 1C. High-Density Phonetic Pangrams (`0:45 – 1:25`)

Deliver each pangram **twice**: once in crisp rhythmic speech-singing (rap/recitative cadence) and once sung on a smooth 4-note pop melody (`1 – 3 – 5 – 3` in your comfortable key). Leave a **0.5 s gap** after every line.

| Cue | Timecode | Pangram Text | Target Phoneme Density | Exact Timing Cue |
|---|---|---|---|---|
| **1C-1** | `0:45 – 0:54` | **"She sells seashells"** | `/ʃ i · s ɛ l z · s i ʃ ɛ l z/` | `~3.0 s` · Hold initial `/ʃ/` `120 ms`; crisp `/z → s/` cross-word join; don't clip final `/z/`. |
| **1C-2** | `0:55 – 1:04` | **"Choose six sharp shears"** | `/tʃ u z · s ɪ k s · ʃ ɑ ɹ p · ʃ ɪ ɹ z/` | `~3.5 s` · Clean `/tʃ/` stop closure; distinct `/k s → ʃ/` cluster boundary; sharp `/p/` release. |
| **1C-3** | `1:05 – 1:14` | **"Catch such fresh fish"** | `/k æ tʃ · s ʌ tʃ · f ɹ ɛ ʃ · f ɪ ʃ/` | `~3.5 s` · Nail coda `/tʃ/` and `/ʃ/` full tails (`> 100 ms`) without swallowing ends. |
| **1C-4** | `1:15 – 1:25` | **"Soft silver shadows shift smoothly"** | `/s ɔ f t · s ɪ l v ɚ · ʃ æ d oʊ z · ʃ ɪ f t · s m u ð l i/` | `~4.0 s` · Legato flow across `f t → s`, `z → ʃ`, `f t → s`; keep `/ð/` voiced and clear. |

---

## Pass 2 — Chromatic Breath-to-Belt Ramps (`1:25 – 2:55`)

> **Calibration Target:** Measures continuous glottal adduction and harmonic-to-noise transition from pure whisper-breath (**`CC2 = 1.0, CC11 = 0.15`**) into full resonant chest belt (**`CC2 = 0.0, CC11 = 1.0`**) across two full octaves every **3rd semitone** (diminished-7th pitch grid).

### Exact 4.0-Second Ramp Envelope (Per Note)

```
Time:     0.0s ─────────▶ 1.0s ─────────▶ 2.0s ─────────▶ 3.0s ─────────▶ 4.0s  │ +0.5s gap
Dynamic:  pp (whisper)    mp (airy)       mf (modal core) ff (full belt)        │ silence
CC2:      1.00 ─────────▶ 0.55 ─────────▶ 0.15 ─────────▶ 0.00                  │
CC11:     0.15 ─────────▶ 0.45 ─────────▶ 0.75 ─────────▶ 1.00                  │
```

- **Start on pure unvoiced/whispered vowel breath** (`0.0–1.0 s`) — audible airflow, zero harsh click.
- **Lock clean voicing smoothly** (`1.0–2.0 s`) without pitch scoop or sudden register crack.
- **Open into full chest/mix belt** (`2.0–4.0 s`) with steady pitch (minimal vibrato on `2.0–3.2 s`, natural release at `4.0 s`).
- **Maintain constant mic distance** (do not pull back more than 3–4 cm on `ff` so true dynamic ratio is captured).

### Pitch Grids (Every 3rd Semitone)

Pick the grid matching your voice type. Hold **`/ɑ/` ("ah")** on all **9 pitches** (`~40 s`), then hold **`/i/` ("ee")** on all **9 pitches** (`~40 s`, or fast-track 5 alternating rungs marked `★` to stay strictly inside 5:00).

#### Alto / Soprano Grid (`G3 .. G5`)

| Rung | Note | MIDI | F0 (Hz) | `/ɑ/` ("ah") 4s Ramp | `/i/` ("ee") 4s Ramp |
|---:|---|---:|---:|---|---|
| 1 `★` | **G3** | 55 | 196.0 | `[ ]` Whisper → Chest | `[ ]` Whisper → Chest |
| 2 | **Bb3** | 58 | 233.1 | `[ ]` Whisper → Chest | `[ ]` Whisper → Chest |
| 3 `★` | **Db4** | 61 | 277.2 | `[ ]` Whisper → Chest | `[ ]` Whisper → Chest |
| 4 | **E4** | 64 | 329.6 | `[ ]` Whisper → Chest | `[ ]` Whisper → Chest |
| 5 `★` | **G4** | 67 | 392.0 | `[ ]` Whisper → Mix/Belt | `[ ]` Whisper → Mix/Belt |
| 6 | **Bb4** | 70 | 466.2 | `[ ]` Whisper → Belt | `[ ]` Whisper → Belt |
| 7 `★` | **Db5** | 73 | 554.4 | `[ ]` Whisper → Belt | `[ ]` Whisper → Belt |
| 8 | **E5** | 76 | 659.3 | `[ ]` Whisper → Head/Belt | `[ ]` Whisper → Head/Belt |
| 9 `★` | **G5** | 79 | 784.0 | `[ ]` Whisper → Full Top | `[ ]` Whisper → Full Top |

#### Baritone / Tenor Grid (`C3 .. C5`)

| Rung | Note | MIDI | F0 (Hz) | `/ɑ/` ("ah") 4s Ramp | `/i/` ("ee") 4s Ramp |
|---:|---|---:|---:|---|---|
| 1 `★` | **C3** | 48 | 130.8 | `[ ]` Whisper → Low Chest | `[ ]` Whisper → Low Chest |
| 2 | **Eb3** | 51 | 155.6 | `[ ]` Whisper → Chest | `[ ]` Whisper → Chest |
| 3 `★` | **Gb3** | 54 | 185.0 | `[ ]` Whisper → Chest | `[ ]` Whisper → Chest |
| 4 | **A3** | 57 | 220.0 | `[ ]` Whisper → Chest | `[ ]` Whisper → Chest |
| 5 `★` | **C4** | 60 | 261.6 | `[ ]` Whisper → Chest | `[ ]` Whisper → Chest |
| 6 | **Eb4** | 63 | 311.1 | `[ ]` Whisper → Mix/Belt | `[ ]` Whisper → Mix/Belt |
| 7 `★` | **Gb4** | 66 | 370.0 | `[ ]` Whisper → Belt | `[ ]` Whisper → Belt |
| 8 | **A4** | 69 | 440.0 | `[ ]` Whisper → High Belt | `[ ]` Whisper → High Belt |
| 9 `★` | **C5** | 72 | 523.3 | `[ ]` Whisper → Full Top | `[ ]` Whisper → Full Top |

---

## Pass 3 — Studio Breaths, Onsets & Vocal Fry (`2:55 – 3:55`)

> **Calibration Target:** Isolates real organic pre-phrase inhales (`br`), low-frequency **`80–250 Hz` vocal fry / pre-voicing bar** pulse trains, and crisp vowel-initial glottal catches so synthesis never sounds sterile or gated.

Leave a clean **0.4–0.5 s silence gap** between every individual token.

### 3A. 10 Isolated Studio Inhale Breaths (`2:55 – 3:12`)

- **5× Sharp / Quick Catch-Breaths (`100–150 ms` each):** Bright, fast open-mouth oral intake like catching air mid-chorus or before a fast bar. Keep throat relaxed (no whistling).
- **5× Soft / Deep Phrase Inhales (`200–300 ms` each):** Warm, unhurried ballad intake through an open vowel cavity (`/hɑ/` shape).

### 3B. 10 Descending Sighs into Low Vocal Fry (`3:12 – 3:38`)

- **5× on `/ɑ/` (`"aaah ↘ creak"`):** Start relaxed at low-mid chest (Alto/Soprano `D4`, Baritone/Tenor `G3`), sigh smoothly downward over `1.5–2.0 s` and let subglottal pressure drop into slow, distinct **vocal fry pulses (`45–85 Hz`)** for the final `0.5 s`.
- **5× on `/ʌ/` (`"uuuh ↘ creak"`):** Same smooth descent with darker neutral vocal tract, holding crisp low-frequency fry at the tail.

### 3C. 10 Stressed Word-Initial Glottal Stops (`3:38 – 3:55`)

Deliver **2 takes** of the 5-word vowel-initial set (10 tokens total), pausing **0.5 s** after each word:

| Take | Style | Word Sequence (0.5 s gap between each word) | IPA |
|---|---|---|---|
| **3C-1** | Firm Pop / Rock Glottal Catch | **`all · eel · oak · ice · out`** | `/ʔɔl · ʔil · ʔoʊk · ʔaɪs · ʔaʊt/` |
| **3C-2** | Clean Intimate Studio Onset | **`all · eel · oak · ice · out`** | `/ʔɔl · ʔil · ʔoʊk · ʔaɪs · ʔaʊt/` |

---

## Pass 4 — Connected A/B Melodies & Custom Dry Persona Guide (`3:55 – 5:00`)

### 4A. Live Mic Connected A/B Melodies (`3:55 – 5:00`)

Sing these **4 connected calibration lines** (directly aligned with `build_neural_ab.py` so real mic takes can be compared 1:1 against `vox-neural`). Leave **0.6 s silence** between lines. Transpose by octave (`±12 st`) to fit Alto/Soprano vs. Baritone/Tenor comfortably.

| Line | Style / Feel | BPM | MIDI Notes (Example Key) | Lyrics (Sibilant + Legato Calibration) |
|---|---|---:|---|---|
| **4A-1** | Smooth Pop Legato | 104 | `64, 67, 69, 67, 64, 62, 64` | *"she sees the shining sea so sweet"* |
| **4A-2** | Pop/Rock Drive | 108 | `55, 57, 60, 59, 57, 55, 52` | *"chase the shadow so close to me"* |
| **4A-3** | Rhythmic Rap / Articulated | 118 | `50, 53, 55, 53, 50, 52, 50` | *"catch the chance and switch the sound"* |
| **4A-4** | Powerhouse Belt Cadence | 100 | `62, 65, 69, 72, 70, 69, 67` | *"show me the silver light so high"* |

---

### 4B. Custom Dry Persona Guide (Custom Mode Style + Lyrics Templates)

When bootstrapping a synthetic reference persona from **a song generator in custom mode** (before de-reverb + inverse-fitting / auto-ingest), use strict negative-space dry-studio tags so the generator creates a clean, solo close-mic vocal stem.

#### Ready-to-Paste Style Prompt Presets

- **Preset A — Pop Soprano / Alto (Intimate → Belt):**
  ```text
  raw dry studio acapella, solo female vocal only, zero instruments, zero drums, zero bass, zero synths, zero reverb, zero delay, close-mic large diaphragm condenser, anechoic vocal booth, crisp natural sibilance, intimate breath detail, dynamic whisper to full chest belt, dry mono vocal stem, 102 bpm
  ```
- **Preset B — Baritone / Tenor (Warm Chest → Grit):**
  ```text
  raw dry studio acapella, solo male baritone tenor vocal only, zero instruments, zero accompaniment, zero reverb, zero echo, close-mic studio condenser, dead dry vocal booth, natural inhale breaths, subtle vocal fry on low phrase endings, clean articulation, dry mono vocal stem, 96 bpm
  ```
- **Preset C — Crisp Rap / Articulation Drill:**
  ```text
  raw dry studio acapella, solo vocal only, zero beat, zero percussion, zero reverb, close-mic spoken-sung pop rap, ultra-crisp sibilants and affricates, tight diction, dry vocal booth mono stem, 114 bpm
  ```

> **Exclude Styles Box:** `reverb, echo, delay, chorus, harmonies, backing vocals, choir, drums, percussion, piano, guitar, synth, bass, strings, crowd, live room, lo-fi, vinyl`

#### Ready-to-Paste Custom Mode Lyrics Template

```text
[Solo Acapella Vocal Only, Ultra Dry Close-Mic]

[Whisper, Intimate]
(ahhh...)
She sees the shining sea so sweet
Soft silver shadows shift smoothly

[Breath]
[Clean Modal Chest]
Choose six sharp shears, catch such fresh fish
She sells seashells down by the silent shore

[Pause]
[Whisper to Full Chest Belt]
(ahhh... ahhh... eeee...)
Show me the silver light so high
Chase the shadow so close to me

[Breath]
[Crisp Rhythmic Articulation]
Catch the chance and switch the sound
All, eel, oak, ice, out

[Soft Descending Sigh, Vocal Fry]
(aaah...)
Such a soft hush on the shore
```

---

### 4C. De-Reverb & Stem Hygiene Checklist (Before Inverse-Fitting / Ingest)

Run every generator export (or imperfect room recording) through this exact 5-step hygiene gate before feeding it to `ingest_mic_session.py`:

1. **[ ] Vocal Stem Isolation (if ANY accompaniment leaked):**
   - Separate with **BS-RoFormer** or **Mel-Band RoFormer** (`vocals_only`).
   - Solo-audition **`6–14 kHz`** with a high-pass filter: confirm **zero residual hi-hat or shaker bleed** (hi-hats corrupt the `4–10 kHz` `/s/` centroid!).
2. **[ ] De-Reverb & De-Echo:**
   - Pass through **UVR5 `Reverb_HQ_By_FoxJoy`** or **`UVR-DeEcho-DeReverb`**.
   - Inspect plosive/sibilant tails (`/tʃ/`, `/s/`, `/p/`) in a spectrogram: decay tails must drop below `-45 dBFS` within **`< 60 ms`**.
   - **Never** stack aggressive denoising that creates metallic "watery" artifacts in `2–8 kHz`.
3. **[ ] Exact 48 kHz / 24-bit Mono PCM Conversion:**
   - If sourcing from a song generator (`44.1 kHz` WAV/MP3), upsample cleanly with high-precision `soxr` (prefer WAV export over MP3 to avoid `16 kHz` low-pass brickwall):
     ```bash
     ffmpeg -i custom_dry_stem.wav -ac 1 -ar 48000 \
       -af "aresample=resampler=soxr:precision=28,highpass=f=35:poles=2" \
       -c:a pcm_s24le custom_dry_48k_mono.wav
     ```
4. **[ ] Gain & Dynamics Hygiene:**
   - High-pass at **`35 Hz`** only (kills DC offset and mic stand rumble while preserving **`80–250 Hz` vocal fry**).
   - Peak-normalize to **`-1.0 dBFS`** if quiet; **zero compression, zero de-essing, zero noise gate**.
5. **[ ] Auto-Ingest & Manifest Verification:**
   - Run `ingest_mic_session.py` (command below) and verify in `session_manifest.json`:
     - `audio_contract.sr == 48000`, `hop_length == 240`, `n_mels == 80`.
     - `summary.noise_floor_db < -52.0` (clean booth / clean de-reverb).
     - `summary.total_nsf_valid_crops > 0` (`RMS > -45 dBFS`, `zero_run_frac < 0.05`).
     - Distinct separation between `sh_2_4k` (~`2.5–3.5 kHz`) and `s_4_10k` (~`5.5–8.5 kHz`) centroids on Pass 1 slices.

---

## 5. Auto-Ingest CLI Quickstart

```bash
~/Library/Application\ Support/MOSSlanding/venv/bin/python \
  /Users/xmacbookm5/Projects/vox/neural/nsf_flow/ingest_mic_session.py \
  --input /path/to/dry_studio_take_48k.wav \
  --out-dir /path/to/ingested_session \
  --singer my_singer \
  --min-silence-ms 250
```

**Outputs ready for `train_flow_acoustic.py` and `train_nsf_hifigan.py`:**
- `wavs/utt_XXXX.wav` — 48 kHz mono 24-bit WAV slices aligned to exact `T × 240` sample multiples.
- `features/utt_XXXX.npz` — `200 Hz` (`5 ms`) `mel [80, T]` (`VOXNSF01_MEL_V1`), FFT-YIN `f0_hz [T]`, `uv_mask [T]`, `uv_target [T]`, `log_energy_norm [T]`, and 4-band sibilant centroid/energy arrays (`sh_2_4k`, `s_4_10k`, `fth_1p5_8k`, `fry_80_250`).
- `session_manifest.json` — complete slice index, acoustic diagnostics, and direct training hooks.
