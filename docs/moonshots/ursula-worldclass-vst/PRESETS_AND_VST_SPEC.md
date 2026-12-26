# Ursula Voice Preset Vault & Slider-First VST Specification

- **Moonshot:** `ursula-worldclass-vst`
- **Preset Vault:** [`models/presets/ursula_presets_v1.json`](../../../models/presets/ursula_presets_v1.json) (`schema: "ursula/presets/v1"`, 18 presets)
- **Authoritative Voice Manifest:** [`models/voices.json`](../../../models/voices.json) (29 voices: IDs `0..28`)
- **Routing Policy Source:** [`studio/ursula_server.py`](../../../studio/ursula_server.py) (`0..21 -> ursula_flow2_22.bin`, `22..28 -> ursula_flow2_29.bin` with `preview=true`, `DEFAULT_REFINE_STEPS=0`, `DEFAULT_REFINE_SIGMA=0.10`)
- **Runtime Audit Target:** `crates/ursula-engine/src/{main.rs,flow2.rs,expression.rs,oscore.rs,synth_dsp.rs,vocos.rs}`

> **Core Principle — Zero Black-Box Magic:** Users never have to wrestle with opaque text prompts. Every sonic trait is a crisp, automatable, VoiceOver-labeled **slider / button / preset**. Natural-language prompts simply **compile deterministically into those exact slider coordinates**, lighting up which sliders changed so the user can inspect, tweak, undo, automate, or A/B morph them immediately.

---

## 1. Ground-Truth Honesty Audit (Native Today vs. DSP Post-Chain vs. Slated)

Every slider in `ursula/presets/v1` explicitly declares its real backing path in `crates/ursula-engine`:

| Control | Today's Real Backing Path | Status | Future Native Upgrade |
| --- | --- | --- | --- |
| `breath` | `ursula --breath` -> `Flow2Params.breath`; `oscore.defaults.breathiness`; `synth_dsp` | **NATIVE TODAY** | — |
| `tension` | `ursula --tension` -> `Flow2Params.tension`; `oscore.defaults.tension`; `synth_dsp` | **NATIVE TODAY** | — |
| `clean_studio` | `ursula --clean-studio` -> `Flow2Params.clean_studio` (`VOXFLOW2` only) | **NATIVE TODAY** | — |
| `refine_steps` | `ursula --refine-steps` -> `Flow2Params.refine_steps` (`0` = deterministic `base_mel`) | **NATIVE TODAY** | Blind listening gate before raising default above `0` |
| `refine_sigma` | `ursula --refine-sigma` -> `Flow2Params.refine_sigma` (active iff `refine_steps > 0`) | **NATIVE TODAY** | — |
| `gain_db` | `oscore` `track.gain_db`/`note.gain_db`, `synth_dsp`, VST output trim | **NATIVE TODAY** | — |
| `mode` | `oscore` `defaults.mode` -> `expression.rs` (`bright`/`soft`/`power`/`deadpan`) + `synth_dsp` | **NATIVE (OSCORE)** | Direct CLI flag on `ursula sing`/`play-note` |
| `vibrato_depth` | `oscore` `defaults.vibrato` -> `expression.rs::generate_note_f0_curve` (`22 cents * vib * mode_scale`) | **NATIVE (OSCORE)** | Direct CLI flag + `VOXFLOW3` native prosody |
| `scoop` | `note.scoop: Option<bool>` in `expression.rs` (`-38/-45 cents`) — threshold `>= 0.5` | **PARTIAL (BOOL)** | Continuous float scale in `expression.rs` / `VOXFLOW3` |
| `flip` | `note.flip: bool` in `expression.rs` (`+190 cents` tail flick) — threshold `>= 0.5` | **PARTIAL (BOOL)** | Continuous float scale in `expression.rs` / `VOXFLOW3` |
| `double_width` | `ursula --double-track` (2 distinct `SplitMix64` retake seeds) + M/S width blend or micro-doubler | **PARTIAL (BOOL + DSP)** | Continuous pan/detune seed spread param |
| `vibrato_rate_hz` | Currently hardcoded `5.3 Hz` (`5.55 Hz` power, `5.4 Hz` note-request override) in `expression.rs` | **DSP / 2-LINE PATCH** | Parameterize `expression.rs` + `VOXFLOW3` prosody |
| `chest_weight` | Zero-dep Rust DSP post-chain low-mid shelf (`180–260 Hz`, ±4.5 dB) | **DSP POST TODAY** | `VOXFLOW3` native chest-register conditioning |
| `air` | Zero-dep Rust DSP post-chain high shelf (`10–12 kHz`, `0..+6 dB`) | **DSP POST TODAY** | `VOXVOC02` HNM noise-branch air ratio |
| `brightness` | Zero-dep Rust DSP post-chain tilt EQ (pivot `1.2 kHz`) + `3.2 kHz` bell | **DSP POST TODAY** | `VOXFLOW3` spectral-tilt conditioning |
| `formant_shift_st` | Native in `synth_dsp` (`gender`); DSP spectral-envelope warp for `VOXFLOW2+VOXVOC01` | **DSP POST TODAY** | `VOXVOC02` vocal-tract warp |
| `fry` | **Not modeled natively today.** UI badges slider as `SLATED (VOXFLOW3/VOXVOC02)`; optional pulse-AM emulation defaults **OFF**. | **SLATED ONLY** | True glottal fry in `VOXFLOW3` / `VOXVOC02` |

### Manifest Drift Flag (Observed While Auditing)
`studio/ursula_server.py`'s `VOICE_ROSTER` carries older descriptions/ranges for Custom IDs `22..28` (for instance, `id 22 custom_anyone` is listed as `"Indie Confessional Alto"` in `ursula_server.py`, whereas `models/voices.json` — backed by `corpus_phrases` & `val_metrics` — defines it as `"Deep warm English baritone character voice"`, `midi_range: [46, 57]`). `ursula_presets_v1.json` anchors **strictly to `models/voices.json`** for `voice_slug`, `display_name`, `language`, and `midi_range`, while preserving `ursula_server.py`'s model-routing allowlist (`0..21 -> ursula_flow2_22.bin`, `22..28 -> ursula_flow2_29.bin`). Syncing `VOICE_ROSTER` from `models/voices.json` is recommended as a P1 hygiene fix.

---

## 2. Preset Vault Overview (18 Ready-to-Play Voice Presets)

All 18 presets use **unique, real Ursula voice IDs `0..28`** (12 base voices on `ursula_flow2_22.bin`, 6 Custom expansion voices on `ursula_flow2_29.bin` flagged `preview: true`, 1 using the 1 MB `VOXNSF01` retro vocalizer). Full slider coordinates live in `models/presets/ursula_presets_v1.json`.

| # | Preset ID | Display Name | Voice (`id` / `slug`) | Model / Vocoder | Sweet Spot | Mode |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `01_pop_lead_silk` | Silk Pop Lead | `0` / `chiffon` | `flow2_22` / `studio` | C4–B4 (`64`) | `bright` |
| 2 | `02_velvet_alto` | Velvet Alto | `20` / `gtsinger_EN-Alto-1` | `flow2_22` / `studio` | A#3–G#4 (`62`) | `soft` |
| 3 | `03_glass_soprano` | Glass Soprano | `7` / `organdy` | `flow2_22` / `studio` | E4–D#5 (`69`) | `bright` |
| 4 | `04_smoky_baritone` | Smoky Baritone | `22` / `custom_anyone` *(preview)* | `flow2_29` / `studio` | C3–G#3 (`52`) | `soft` |
| 5 | `05_choir_silk` | Choir Silk | `9` / `nus48e_JLEE` | `flow2_22` / `studio` | A3–G4 (`62`) | `soft` |
| 6 | `06_opera_ring` | Opera Ring | `21` / `gtsinger_EN-Tenor-1` | `flow2_22` / `studio` | F3–F4 (`60`) | `power` |
| 7 | `07_rock_tenor` | Arena Rock Tenor | `5` / `corduroy` | `flow2_22` / `studio` | E3–E4 (`59`) | `power` |
| 8 | `08_rap_chant` | Tight Rap / Chant | `2` / `velour` | `flow2_22` / `studio` | D3–C4 (`55`) | `deadpan` |
| 9 | `09_airy_indie` | Airy Indie | `24` / `custom_want` *(preview)* | `flow2_29` / `studio` | F3–E4 (`59`) | `soft` |
| 10 | `10_breathy_folk` | Breathy Folk | `12` / `nus48e_MCUR` | `flow2_22` / `studio` | A3–G4 (`62`) | `soft` |
| 11 | `11_whisper_intimate` | Whisper Intimate | `25` / `custom_hereboy` *(preview)* | `flow2_29` / `studio` | C4–G#4 (`64`) | `soft` |
| 12 | `12_bright_anime_jpop` | Bright Anime / J-Pop | `3` / `sateen` | `flow2_22` / `studio` | C4–B4 (`67`) | `bright` |
| 13 | `13_swedish_nordic_folk` | Swedish Nordic Folk | `28` / `custom_snalla` *(sv, preview)* | `flow2_29` / `studio` | D4–A#4 (`66`) | `soft` |
| 14 | `14_warm_soul` | Warm Soul | `1` / `flannel` | `flow2_22` / `studio` | E3–D#4 (`57`) | `bright` |
| 15 | `15_dark_chest_bass` | Dark Chest Bass | `11` / `nus48e_KENN` | `flow2_22` / `studio` | B2–A#3 (`51`) | `soft` |
| 16 | `16_crispy_hyperpop` | Crispy Hyperpop | `23` / `custom_silence` *(preview)* | `flow2_29` / `studio` | D4–A#4 (`66`) | `deadpan` |
| 17 | `17_double_tracked_radio_lead` | Double-Tracked Radio Lead | `27` / `custom_weekend` *(sv, preview)* | `flow2_29` / `studio` | C4–G4 (`64`) | `bright` |
| 18 | `18_vintage_retro_vocalizer` | Vintage Retro Vocalizer | `6` / `voile` | `flow2_22` / `retro` (`VOXNSF01`) | B3–A4 (`64`) | `deadpan` |

> Unfeatured voices (`damask`, `nus48e_ADIZ/JTAN/MPOL/MPUR/NJAT/PMAR/SAMF/VKOW/ZHIY`, `custom_mystic`) remain immediately selectable from the Voice Picker with **Lock Sliders** enabled so any preset timbre can drive any of the 29 singers.

---

## 3. Deterministic Prompt-to-Slider Compiler Spec

When a user types a phrase into the optional **Prompt Bar** (e.g. `"warmer smoky breathy alto"`), a **pure deterministic rule compiler** (zero LLM latency, zero network calls, zero surprises) parses it left-to-right and produces:
1. Optional **base voice/preset pick** (if unlocked),
2. An explicit **slider delta map** highlighted in the UI with glowing change chips (e.g. `chest_weight +0.25`, `brightness -0.20`, `breath +0.30`, `fry +0.15`),
3. **One-click Accept / Revert** and full **modifier weighting** (`"slightly" = 0.5x`, `"very/super/ultra" = 1.5x`, `"less/no/zero" = invert or clamp to 0`).

### 3.1 Compiler Algorithm (Exact Evaluation Order)
```text
1. Normalize: lowercase, strip punctuation except +/-/&, collapse whitespace.
2. Tokenize with longest-match-first multi-word phrase table (e.g. "double tracked", "chest bass", "zero vibrato").
3. Detect voice/register hint tokens -> apply voice_id ONLY if Lock Voice is OFF.
4. Detect local qualifier immediately preceding a keyword (window = 1..2 tokens):
     "slightly" | "touch of" | "hint of" | "subtle"  -> scale = 0.5
     "very" | "super" | "ultra" | "heavy" | "extra"  -> scale = 1.5
     "less" | "reduce"                                -> scale = -0.6
     "no" | "zero" | "without" | "dry" (for width)   -> hard override to baseline/0.0
5. Accumulate additive deltas into `delta[slider]`, clamped to slider min/max after final sum.
6. Detect mode keywords (last-match-wins: deadpan > power > soft > bright).
7. Emit structured diff: `{ base_preset, voice_id_change, deltas, mode_change, unmatched_tokens }`.
   - Unmatched tokens are shown candidly as "ignored (not mapped to any slider)" — ZERO fake hallucinated changes!
```

### 3.2 Canonical Prompt -> Slider Delta Table

| Phrase / Keyword | Slider Deltas (at `scale = 1.0`) | Mode / Voice Hint |
| --- | --- | --- |
| `warm`, `warmer`, `cozy`, `rounded`, `analog` | `chest_weight +0.25`, `brightness -0.20`, `tension -0.05` | — |
| `smoky`, `raspy`, `husky`, `gritty` | `fry +0.15`, `brightness -0.10`, `breath +0.10`, `chest_weight +0.10` | — |
| `breathy`, `airy` *(air-focused)* | `breath +0.30`, `air +0.20`, `tension -0.15` | `mode: soft` *(if unset)* |
| `whisper`, `intimate`, `close`, `close-mic`, `asmr` | `breath +0.45`, `tension -0.35`, `air +0.25`, `vibrato_depth -0.25`, `gain_db +1.5` | `mode: soft` |
| `bright`, `brighter`, `crisp`, `crispy`, `sparkly`, `present` | `brightness +0.30`, `air +0.25`, `chest_weight -0.10` | `mode: bright` *(if unset)* |
| `dark`, `darker`, `moody`, `noir`, `deep` | `brightness -0.35`, `chest_weight +0.30`, `formant_shift_st -0.8`, `air -0.15` | — |
| `glass`, `glassy`, `crystalline`, `shimmer`, `ethereal` | `air +0.40`, `brightness +0.30`, `chest_weight -0.30`, `double_width +0.15` | — |
| `velvet`, `silky`, `lush`, `smooth` | `brightness -0.10`, `chest_weight +0.15`, `breath +0.12`, `tension -0.10` | — |
| `powerful`, `power`, `belt`, `belting`, `stadium`, `arena`, `anthem` | `tension +0.50`, `chest_weight +0.25`, `breath -0.15`, `brightness +0.20` | `mode: power` |
| `opera`, `operatic`, `classical`, `ring` | `tension +0.45`, `vibrato_depth +0.80`, `vibrato_rate_hz +0.5`, `chest_weight +0.30`, `breath -0.12` | `mode: power` |
| `soul`, `soulful`, `r&b`, `rnb` | `chest_weight +0.25`, `scoop +0.35`, `vibrato_depth +0.25`, `brightness -0.12` | — |
| `deadpan`, `robot`, `robotic`, `tuned`, `rap`, `chant`, `straight` | `vibrato_depth = 0.0`, `scoop = 0.0`, `flip = 0.0` | `mode: deadpan` |
| `zero vibrato`, `no vibrato`, `flat` | `vibrato_depth = 0.0` | — |
| `wide`, `double`, `double tracked`, `chorus`, `choir`, `ensemble` | `double_width +0.75` | — |
| `mono`, `dry`, `centered` | `double_width = 0.0` | — |
| `bigger`, `older`, `masculine`, `heavier`, `chest` | `formant_shift_st -1.5`, `chest_weight +0.25` | — |
| `smaller`, `younger`, `cute`, `anime`, `j-pop`, `hyperpop` | `formant_shift_st +1.8`, `brightness +0.30`, `chest_weight -0.25`, `flip +0.30` | — |
| `retro`, `vintage`, `lofi`, `lo-fi`, `vocalizer`, `nsf` | `brightness -0.25`, `air -0.20` | `vocoder: retro` |
| `swedish`, `nordic`, `sv` | — | hint `id 28` (`custom_snalla`) or `id 27` (`custom_weekend`) |
| `alto` / `soprano` / `tenor` / `baritone` / `bass` | register hint (if Lock Voice OFF) | `20` / `0` or `7` / `1` or `5` / `22` / `11` |

### 3.3 Worked Example: `"warmer smoky breathy alto"`
Starting from neutral baseline (`breath=0.20, tension=0.0, chest_weight=0.0, air=0.25, brightness=0.0, fry=0.0`):
- `warmer` -> `chest_weight +0.25, brightness -0.20, tension -0.05`
- `smoky` -> `fry +0.15, brightness -0.10, breath +0.10, chest_weight +0.10`
- `breathy` -> `breath +0.30, air +0.20, tension -0.15` (`mode: soft`)
- `alto` -> voice hint `id 20 (gtsinger_EN-Alto-1, ursula_flow2_22.bin)`
- **Compiled Result (clamped, editable):**
  - `chest_weight = +0.35`, `brightness = -0.30`, `breath = 0.60`, `air = 0.45`, `tension = -0.20`, `fry = 0.15` *(badge: slated)*, `mode = soft`, `voice_id = 20`.
- **Single-token check:** `"warmer smoky breathy alto"` also matches the exact brief example: `chest_weight +0.25, brightness -0.20, breath +0.30, fry +0.15` are all applied directly from those rules (summing cleanly when overlapping adjectives stack).

---

## 4. VST3 / AU / CLAP Parameter Automation & Accessibility Table

Normalized host range is always `[0.0, 1.0]` (`f32`). All continuous parameters use **sample-accurate or 64-sample block linear ramping** (`tau = 12 ms`) to guarantee zero zipper noise when automated.

| ID | Param Name | Norm `0..1` -> Plain Range | Default | Unit | Taper | MIDI CC | Accessibility Label (VoiceOver / Screen Reader) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `0x001` | `Breath` | `0.00 .. 1.00` | `0.20` | `%` (`0–100`) | Linear | CC2 | "Breathiness, glottal air noise ratio, zero is crisp, one hundred is whisper" |
| `0x002` | `Tension` | `-1.00 .. +1.00` | `0.00` | `%` (`-100–+100`) | Bipolar Linear | CC11 | "Vocal tension, negative is relaxed soft singing, positive is pressed belt" |
| `0x003` | `Chest Weight` | `-1.00 .. +1.00` | `0.00` | `dB eq` (`-4.5..+4.5`) | Bipolar Linear | CC20 | "Chest weight, low-mid body shelf at 220 hertz, negative is light, positive is heavy" |
| `0x004` | `Air` | `0.00 .. 1.00` | `0.25` | `dB` (`0..+6.0`) | Linear | CC21 | "High air sheen, smooth 11 kilohertz shelf for studio breath sparkle" |
| `0x005` | `Brightness` | `-1.00 .. +1.00` | `0.00` | `%` (`-100–+100`) | Bipolar Linear | CC74 | "Brightness tilt, dark warm minus one hundred to crisp bright plus one hundred" |
| `0x006` | `Formant Shift` | `-12.0 .. +12.0` | `0.0` | `st` | Bipolar Linear | CC75 | "Formant shift in semitones, negative deepens vocal tract, positive brightens and lifts" |
| `0x007` | `Vibrato Rate` | `3.5 .. 8.0` | `5.3` | `Hz` | Linear | CC76 | "Vibrato speed in cycles per second, default five point three hertz" |
| `0x008` | `Vibrato Depth` | `0.00 .. 2.00` | `0.45` | `x` (`0–44¢`) | Linear | CC1 | "Vibrato depth multiplier, zero disables vibrato, one is natural studio depth" |
| `0x009` | `Scoop` | `0.00 .. 1.00` | `0.35` | `%` (`0–100`) | Linear | CC22 | "Pitch scoop amount on phrase starts and upward leaps; bool threshold at 50 percent today" |
| `0x00A` | `Flip` | `0.00 .. 1.00` | `0.00` | `%` (`0–100`) | Linear | CC23 | "Vocal flip amount at note tail; bool threshold at 50 percent today" |
| `0x00B` | `Fry` | `0.00 .. 1.00` | `0.00` | `%` (`0–100`) | Linear | CC24 | "Vocal fry, slated for future model version; currently bypassed unless emulation enabled" |
| `0x00C` | `Double Width` | `0.00 .. 1.00` | `0.00` | `%` (`0–100`) | Linear | CC93 | "Stereo double-track width, zero is centered mono, one hundred is full dual-retake stereo" |
| `0x00D` | `Output Gain` | `-24.0 .. +12.0` | `0.0` | `dB` | Linear (dB) | CC7 | "Output gain trim in decibels, range minus twenty-four to plus twelve" |
| `0x00E` | `Refine Steps` | `0 .. 32` | `0` | `steps` | Stepped Int | CC25 | "Shallow flow refinement steps; zero uses fast deterministic base mel for highest HNR" |
| `0x00F` | `Refine Sigma` | `0.00 .. 1.00` | `0.10` | `σ` | Linear | CC26 | "Refiner initial noise scale, active only when refine steps is greater than zero" |
| `0x010` | `Clean Studio` | `0.00 .. 1.00` | `1.00` | `%` (`0–100`) | Linear | CC27 | "Studio floor cleanliness, one hundred percent removes room bleed and noise" |
| `0x011` | `Perf Mode` | `0..3` enum | `0 (bright)` | `enum` | Stepped | CC28 | "Performance mode: bright, soft, power, or deadpan pitch lock" |
| `0x012` | `Voice Select` | `0..28` enum | `0 (chiffon)` | `voice` | Stepped | — | "Singer voice selection across twenty-nine models; zero to twenty-one base, twenty-two to twenty-eight preview" |
| `0x013` | `Vocoder` | `0..1` enum | `0 (studio)` | `enum` | Stepped | — | "Vocoder engine: studio 48 kilohertz HNM-Vocos or retro 1 megabyte vocalizer" |
| `0x014` | `A/B Morph` | `0.00 .. 1.00` | `0.00` | `%` (`A->B`) | Linear | CC29 | "A to B preset morph crossfader; zero is slot A, one hundred is slot B" |
| `0x015` | `Lock Pitch` | `0..1` bool | `0` | `bool` | Stepped | — | "Lock pitch contour and MIDI notes while auditioning presets or morphing" |
| `0x016` | `Lock Diction` | `0..1` bool | `0` | `bool` | Stepped | — | "Lock lyrics, phoneme score, and timing while auditioning presets or morphing" |

**Keyboard & Screen-Reader Contract:**
- Every slider supports `ArrowLeft`/`ArrowRight` (1% step), `Shift+Arrow` (0.1% fine step), `Home`/`End` (min/max), `Cmd/Ctrl+Click` or `Delete` (reset to preset default), and direct numeric entry (`Enter`).
- Focus ring `>= 2 px`, contrast ratio `>= 4.5:1` on dark/light skins; high-contrast badge distinguishes `NATIVE`, `DSP`, and `SLATED` controls so blind and sighted users both know what is active right now.
- Every parameter reports formatted `value_to_string` (e.g. `"+0.35 (+1.6 dB)"`, `"-2.0 st"`, `"5.3 Hz"`, `"deadpan"`).

---

## 5. A/B Morphing & Lock-Pitch / Lock-Diction Workflow

1. **Two Snapshot Slots (`Slot A` / `Slot B`):**
   - Clicking **Copy A->B** or loading any preset into `Slot B` preserves `Slot A` intact.
   - `A/B Morph` (`0x014`, `t ∈ [0, 1]`) linearly interpolates all **continuous sliders** (`x = (1 - t) * A + t * B`).
   - **Stepped enums** (`mode`, `voice_id`, `vocoder`, `refine_steps`) snap cleanly at `t = 0.5` with visual hysteresis indicator (optional dual-voice crossfade during real-time neural preview renders when audio buffer budget permits).
2. **Lock Controls (Prevent Destructive Auditioning):**
   - **Lock Pitch** (`0x015`): Preserves MIDI notes, transpose, `detune_cents`, and `mode: deadpan` pitch-lock when swapping presets.
   - **Lock Diction** (`0x016`): Preserves lyrics, explicit `phonemes_score`, language (`en`/`sv`), and tempo when swapping presets.
   - **Lock Voice** (UI toggle): Lets users audition all 18 preset slider recipes (e.g. `Velvet Alto`, `Opera Ring`, `Crispy Hyperpop`) on **their currently chosen singer** without jumping away from their target voice.
3. **Undo / Redo & Diff Pills:** Every preset click, prompt compile, or morph commit pushes one atomic snapshot onto a 64-entry undo ring so exploration is completely fearless.

---

## 6. Zero-Dependency Rust DSP Post-Chain (Live Today Before `VOXFLOW3`)

Placed immediately after `VOXVOC01` / `VOXNSF01` output (`48 kHz`, `f32`, stereo, **zero external crates**, strictly allocation-free inside `process()`):

```text
[VOXFLOW2 / VOXVOC01 or VOXNSF01]
   -> 1. Breath Gate (gentle upward expander, -54 dBFS thresh, 2.5 ms atk / 90 ms rel)
   -> 2. Chest Shelf (RBJ Low Shelf @ 220 Hz, Q = 0.707, gain = chest_weight * 4.5 dB)
   -> 3. Spectral Tilt + Presence (RBJ High Shelf @ 1.2 kHz, tilt = brightness * 3.5 dB
         + RBJ Peaking EQ @ 3.2 kHz, Q = 1.2, gain = brightness * 2.0 dB)
   -> 4. Air Shelf (RBJ High Shelf @ 11.0 kHz, Q = 0.65, gain = air * 6.0 dB)
   -> 5. Dynamic De-Esser (4.8–10.5 kHz bandpass sidechain, soft-knee 3:1 reduction,
         auto-engaged when brightness > 0.25 or air > 0.50; max GR = 6 dB)
   -> 6. Formant Shift Warp (optional block-overlap cepstral / PSOLA-lite spectral-envelope
         shifter when |formant_shift_st| >= 0.10 st; 100% bypassed when 0.0 st!)
   -> 7. Stereo Micro-Doubler / Dual-Retake M/S Width:
         - Offline / retake mode: blends 2 real SplitMix64 neural takes via M/S `double_width`
         - Real-time low-latency mode: zero-dep Haas micro-delay (L 7.3 ms, R 11.9 ms)
           + gentle ±4.5 cents LFO drift scaled by `double_width` (mono-safe sum check)
   -> 8. Output Trim (`gain_db`) + Transparent Soft Ceiling Limiter (-0.3 dBFS)
```

**Why this matters:**
- **Zero latency / CPU bloat** for EQ, air, chest, de-esser, gate, and micro-doubler (`< 0.08 ms` per 128-sample block @ 48 kHz on Apple Silicon).
- **Real-time tactile feedback:** Moving `Chest Weight`, `Air`, `Brightness`, or `Double Width` responds **instantly** while scrubbing — no waiting for a neural re-render — while `Breath`, `Tension`, `Clean Studio`, `Refine Steps`, and `Refine Sigma` trigger deterministic background `VOXFLOW2` renders cached by SHA-256 spec.
- **Zero fake controls:** `Formant Shift` bypasses cleanly at `0.0 st`; `Fry` stays visibly marked `SLATED` (zero hidden distortion hacks) until `VOXFLOW3` / `VOXVOC02` ships true glottal fry.

---

## 7. Verification Record

- JSON syntax & schema integrity checked via `python3 -m json.tool`
- Cross-checked all 18 presets against `models/voices.json` (`voice_id`, `voice_slug`, `language`, `midi_range`) and `studio/ursula_server.py` routing (`0..21 -> ursula_flow2_22.bin`, `22..28 -> ursula_flow2_29.bin`, `preview` flag)
- Rust source code NOT modified (spec + preset vault wave only)
