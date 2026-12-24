# Orchestral & Solo Instrument Blueprint — `VOXINST2` × `VOXVOC02` × `PMS`

> **Phase:** `/moonshot` `DEEPREACH` Scout (Zero Source Edits)  
> **Target System:** `xirtus/ursula` — pure zero-dep Rust 48 kHz HNM neural-acoustic synth (`VOXFLOW2` + `VOXVOC02`, `H=256`, `0.314×` RTF on 1 CPU core)  
> **Builds Directly On:** [`docs/URSULA_EXPANSION_ROADMAP.md`](../../URSULA_EXPANSION_ROADMAP.md) (Pillar 1 `VOXINST2` + `VOXVOC02` + Pillar 3 `URSHELL1`) and live `crates/ursula-engine/src/vocos.rs`  
> **Sister Ecosystem:** `xirtus/pms` (`MIT OR Apache-2.0`, 73 zero-sample instruments, 0 external crates) & `Moan` (`demos_v5/` bowed/SMS physical models)

---

## Executive Summary

Ursula already proved that separating exact analytical wave-physics carriers from frame-rate neural spectral/phase surfaces delivers studio-dry 48 kHz audio at **`0.314×` RTF** on a single CPU core without sampler bloat. Scaling from voice to **universal solo instruments** (violin, cello, viola, double bass, saxophone, trumpet, flute, clarinet, acoustic & electric guitar) requires solving **three exact physical gaps** — sub-millisecond phase-aligned attack transients (`U_imp`), optional stiff-string inharmonicity (`B`), and real-time instrument articulation conditioning (`ctrl_dim = 18`).

The **killer moonshot** goes one step further: **`PMS × Ursula`**. Replace Ursula's generic sine-ladder + Gaussian carriers with **`xirtus/pms`'s zero-sample `no_std` analytical physics exciters** (Helmholtz stick-slip bow, single-reed/lip-valve bore oscillation, plucked string + knock impulse), and let `VOXVOC02` + `< 500 KB` `URSHELL1` shells learn only the **real-world body/bridge/radiation residual** that pure physical models struggle to match.

---

## 1. Verified Solo Instrument Dataset Catalog (16+ Audited Datasets)

> **Strict Commercial Hygiene:** Only **Group A** datasets carry verified commercial-safe licenses (`CC BY 4.0` or unrestricted Public Domain). **Group B** datasets are **excluded from commercial base weights** (usable only for internal research benchmarking or eval unless separately licensed). Every URL/DOI below was verified directly via web search.

### Group A — Commercial-Safe Datasets (`CC BY 4.0` / Public Domain)

| # | Dataset | Canonical URL / DOI | License | SR / Format | Scale | Dry / Cleanliness | Labels / MIDI | Instruments Covered |
|---:|---|---|---|---|---|---|---|---|
| 1 | **TinySOL** | [doi:10.5281/zenodo.3632287](https://doi.org/10.5281/zenodo.3632287) | **CC BY 4.0** (audio + metadata) | `44.1 kHz` / 16-bit mono WAV | ~2,478–2,913 notes (2–10 s; **~2–3 h**) | **Very dry**, isolated *ordinario* notes, no mutes | Pitch, dynamic, instrument, string/tech CSV | **Violin, viola, cello, contrabass, alto sax, trumpet, flute, clarinet**, oboe, bassoon, horn, trombone, tuba, accordion |
| 2 | **GuitarSet** | [doi:10.5281/zenodo.3371780](https://doi.org/10.5281/zenodo.3371780) | **CC BY 4.0** | `44.1 kHz` / 24-bit WAV (hex + mic) | 360 excerpts (~30 s; **~3 h**) | **Ultra-dry** (6-string hexaphonic pickup isolates every string!) | JAMS + MIDI per-string pitch contours, fret/string tab, beats, chords, comp/solo | **Acoustic guitar** (steel-string, mono + per-string polyphonic!) |
| 3 | **URMP** | [labsites.rochester.edu/air/projects/URMP.html](https://labsites.rochester.edu/air/projects/URMP.html) | **CC BY 4.0** | **`48 kHz` / 24-bit** isolated stems | 44 pieces (~**3.75–4 h** isolated tracks) | **Dry studio** close-condenser individual tracks (recorded separately, synchronized) | Ground-truth frame-level F0, aligned MIDI scores, video | **Violin, viola, cello, double bass, saxophone, trumpet, flute, clarinet**, oboe, bassoon, horn, trombone, tuba |
| 4 | **Medley-solos-DB** | [doi:10.5281/zenodo.3464194](https://doi.org/10.5281/zenodo.3464194) *(v1: [1344103](https://doi.org/10.5281/zenodo.1344103))* | **CC BY 4.0** | `44.1 kHz` mono WAV (3 s clips) | 21,571 clips (**~18 h** sliced) | Mostly dry/mixed-studio solos (slight production FX on elec. guitar) | Instrument class only (no MIDI/note timestamps) | **Violin, tenor sax, trumpet, flute, clarinet, distorted electric guitar**, piano, female voice |
| 5 | **University of Iowa MIS** | [theremin.music.uiowa.edu/MIS](https://theremin.music.uiowa.edu/MIS) | **Public Domain / Unrestricted** ("any projects, without restrictions") | `44.1 kHz`/16-bit AIFF (legacy) & **`96 kHz`/24-bit** Decca Tree (post-2011) | Large chromatic scale bank (`pp`, `mf`, `ff`) | **Dry / anechoic-like** single notes (center mic available on 96 kHz sets) | Filename pitch, dynamic, articulation (`vib`/`nonvib`, `sul`, `pizz`) | **Violin, viola, cello, double bass, alto/soprano sax, trumpet, flute, bass/Bb clarinet**, piano, guitar, brass, percussion |
| 6 | **NSynth** | [magenta.tensorflow.org/datasets/nsynth](https://magenta.tensorflow.org/datasets/nsynth) | **CC BY 4.0** | **`16 kHz`** mono WAV (4 s) ⚠️ | 305,979 notes (~340 h) | Dry commercial sample library notes | Pitch, velocity, family, source, sonic qualities JSON | Broad (`string`, `brass`, `reed`, `flute`, `guitar`, `bass`) — **use only for F0/prior pretraining; too low SR for 48 kHz timbre!** |
| 7 | **CocoChorales** | [withgoogle.com / Magenta](https://magenta.tensorflow.org/datasets/) *(MIDI-DDSP + Coconet)* | **CC BY 4.0** | Synthetic stems (MIDI-DDSP output) | **1,400+ h** stems + mixes | Synthetic (zero room noise, **NOT real acoustic timbre**) | Exact MIDI, F0, loudness, synthesis params | Orchestral strings, woodwinds, brass (**useful for `VOXINST2` controller pretraining only, never `VOXVOC02` ground truth**) |
| 8 | **MusicNet** | [zenodo.org (MusicNet)](https://zenodo.org/search?q=MusicNet) *(Musopen / CC sources)* | **CC BY 4.0** *(compiled from CC/PD)* | `44.1 kHz` WAV | 330 recordings (**34+ h**) | **Polyphonic chamber** (with hall reverb — NOT dry solo!) | >1M note-level labels + instrument IDs | Violin, viola, cello, clarinet, flute, piano, horn (**eval/MIDI-alignment only**) |

> **⚠️ Verify-Before-Commercial Entry:** **EGDB / EGDB-PG** (electric guitar database: base 240 tracks / ~2 h raw DI + PG 514 h amp-rendered, [arXiv/Zenodo variants](https://zenodo.org/search?q=EGDB%20guitar)). Base subsets reference `CC BY 4.0` on Zenodo while some amp-rendered/request variants carry research-only terms — **audit the exact downloaded record's LICENSE file before training commercial weights.**

### Group B — Non-Commercial / Research / Restricted (DO NOT Ship in Commercial Weights)

| # | Dataset | Canonical URL / DOI | License / Restriction | SR / Format | Scale | Dry / Cleanliness | Labels / MIDI | Notes |
|---:|---|---|---|---|---|---|---|---|
| 9 | **OrchideaSOL** | [doi:10.5281/zenodo.3740399](https://doi.org/10.5281/zenodo.3740399) *(metadata: [3686251](https://doi.org/10.5281/zenodo.3686251))* | **IRCAM Forum License** (audio); *metadata only* is `CC BY 4.0` | `44.1 kHz` / 16-bit mono WAV | 13,265 notes (**~10–15 h**) | Very dry, extended techs + mutes! | Full pitch, dynamic, mute, technique CSV | Best extended-tech reference (eval/research only; requires free IRCAM account) |
| 10 | **Good-Sounds** | [upf.edu / good-sounds](https://www.upf.edu/web/mtg/good-sounds) | **CC BY-NC 4.0** | **`48 kHz` / 32-bit** mono | Single notes & scales across 12 instruments | Very dry studio ("good" vs "bad" tone labels!) | Pitch, tone quality ratings | Gold-standard acoustic quality rubric for research eval |
| 11 | **Philharmonia** | [philharmonia.co.uk/resources/sound-samples](https://www.philharmonia.co.uk/resources/sound-samples) | **Royalty-free compositions; NO virtual-instrument / dataset repackaging** | **MP3** (compressed) | Thousands of orchestral notes/phrases | Studio dry (Air Studios) | Filename pitch/dyn/artic | **Legally unsafe** for shipping a commercial neural synth; lossy MP3 |
| 12 | **IDMT-SMT-Guitar** | [Fraunhofer IDMT](https://www.idmt.fraunhofer.de/en/publications/datasets/guitar.html) | **CC BY-NC-ND 4.0** | `44.1 kHz` / 16–24-bit mono | ~340 min (**~5.6 h**) | Dry electric + acoustic DI | Playing techs, bends, vibrato, XML/MIDI | Great internal benchmark for pluck/bend/vibrato articulation error |
| 13 | **IDMT-SMT-Audio-Effects** | [Fraunhofer IDMT](https://www.idmt.fraunhofer.de/en/publications/datasets/audio_effects.html) | **CC BY-NC-ND 4.0** | `44.1 kHz` / 16-bit mono | 55,044 WAVs (**~30 h**) | Dry DI + labeled FX chains | Exact effect type & params | Research only (guitar/bass FX modeling) |
| 14 | **MUSDB18-HQ** | [doi:10.5281/zenodo.3338373](https://doi.org/10.5281/zenodo.3338373) | **Research/Edu Only** (46 MedleyDB `BY-NC-SA 4.0`, DSD100, NI, Easton Ellises) | `44.1 kHz` / 32-bit WAV | 150 full songs (stems) | Mix stems (`vocals`, `drums`, `bass`, `other` — **not solo instruments**) | Stem boundaries only | Source-separation benchmark only |
| 15 | **Filosax** | [Zenodo / Filosax](https://zenodo.org/search?q=Filosax) | **Restricted** (commercial backing tracks; request access + reconstruct) | Multitrack stems | 48 pieces (**~24 h** total; ~5 h/player) | Dry sax stems paired w/ backing | `.jams`, `.json` notes, MIDI, MusicXML | Best real-world jazz sax nuance reference (non-redistributable) |
| 16 | **GAPS (2024)** | [doi:10.5281/zenodo.13962272](https://doi.org/10.5281/zenodo.13962272) | **CC BY-NC-SA 4.0** | Variable real recordings (YT + studio) | 300 classical guitar perfs (**~14 h**) | **Mixed acoustic/room** (200+ players) | High-res aligned MIDI, MusicXML, tab, downbeats | 2024 ISMIR gem for classical guitar `VOXINST2` timing eval (NC only!) |
| 17 | **SynthTab (2024)** | [arXiv:2309.09085](https://arxiv.org/abs/2309.09085) / `synthtab.dev` | **CC BY-NC 4.0** | Synthetic guitar renders | Large-scale (DadaGP-derived) | Synthetic (clean) | Exact MIDI + guitar tab | Synthetic transcription data (NC only) |

### Commercial-Safe Instrument Coverage Matrix (Target 8 Families)

| Instrument Family | Best Dry `CC BY` / `PD` Source | Phrase/Legato Source (`CC BY`) | Native 48 kHz+? | Key Gap to Close via 5-Min Capture Protocol |
|---|---|---|---|---|
| **Violin** | TinySOL + UIowa MIS (96 kHz) | **URMP (48 kHz!)** | Yes (UIowa/URMP) | Continuous `bow_position` (*sul tasto ↔ sul ponticello*) sweeps |
| **Viola** | TinySOL + UIowa MIS | **URMP (48 kHz!)** | Yes | Spiccato / *sul ponticello* / mute transitions |
| **Cello** | TinySOL + UIowa MIS | **URMP (48 kHz!)** | Yes | Low-register rosin bite + *col legno* / Bartók pizz |
| **Double Bass** | TinySOL + UIowa MIS | **URMP (48 kHz!)** | Yes | Slap / orchestral arco-to-pizz transitions |
| **Saxophone** | TinySOL + UIowa MIS (alto/sop) | **URMP (48 kHz!)** + Medley-solos-DB | Yes | Jazz subtone, slap tongue, growl, fall-offs (Filosax is NC!) |
| **Trumpet** | TinySOL + UIowa MIS | **URMP (48 kHz!)** | Yes | Straight / Harmon / cup mute sweeps, `ff` brass blat |
| **Flute & Clarinet** | TinySOL + UIowa MIS | **URMP (48 kHz!)** | Yes | Breath-to-tone bifurcation, flutter tongue, key clicks |
| **Acoustic Guitar** | **GuitarSet (hex per-string!)** | **GuitarSet** | `44.1 → 48 kHz` | Fingernail vs pick hardness, bridge-to-neck pluck pos |
| **Electric Guitar** | Audit **EGDB** base record (`CC BY`) | Medley-solos-DB (distorted, class-only) | `44.1 → 48 kHz` | Clean DI pickup position, palm mute, pinch harmonics |

> **2024–2026 Hugging Face / Zenodo Note:** Most newly published 2024–2026 solo datasets (`GAPS`, `SynthTab`, `ViolinDiff` checkpoints) carry **`CC BY-NC`** licenses. For **commercial** `VOXVOC02` training, **URMP (`48 kHz`, `CC BY 4.0`) + GuitarSet (`CC BY 4.0`) + TinySOL (`CC BY 4.0`) + UIowa MIS (PD, up to `96 kHz`)** form the strongest legal core — supplemented by Ursula's **5-minute dry studio capture protocol** (`URSULA_EXPANSION_ROADMAP.md` §1.4) for missing continuous articulation sweeps.

---

## 2. State-of-the-Art Zero-Sample / Tiny Neural Instrument Models (2024–2026)

| System / Paper | Architecture | Sample Rate | Model Size / Speed | Live Causal Latency? | Physical Interpretability | License | Verdict vs. Ursula |
|---|---|---|---|---|---|---|---|
| **DDSP** (`magenta/ddsp`) | Harmonic osc + filtered noise + GRU/MLP decoder | 16–48 kHz (often 16 kHz) | Small (~2–10 MB); fast on CPU | Only with causal forks | High (`f0`, loudness, harmonic amps) | `Apache-2.0` | **Predecessor.** Weak phase realism & softened plucks vs. `VOXVOC02` HNM+`P_vt`. |
| **MIDI-DDSP** (`magenta/midi-ddsp`) | 3-stage Note → Expression → Synthesis (DDSP) | 16–44.1 kHz | Med–large (3 sub-nets) | **No** (offline hierarchical) | High (vibrato, vol, breath, attack) | `Apache-2.0` | **Design inspiration** for `VOXINST2` note-to-expression split; too slow/dated. |
| **RAVE** (`acids-ircam/RAVE`) | PQMF + convolutional VAE + adversarial fine-tune | **48 kHz** | ~20–80 MB; **20–25× RT on CPU** | Yes (streaming variants) | **Low** (opaque latent dims; timbre transfer) | **`CC-BY-NC-4.0`** | **Fastest open neural baseline**, but NC license & no MPE physical control. |
| **Neutone SDK** (`Neutone`/`QosmoInc/neutone_sdk`) | PyTorch/TorchScript DAW wrapper (VST3/AU) | Dynamic resample | Host only (model-dependent) | Yes (block buffered) | Depends on model | **`GPL-3.0`** | Good prototyping host, **not a zero-dep Rust runtime**. |
| **DDSP-Violin** (EURASIP) | Bowed-string regularized DDSP source-filter | 44.1–48 kHz | Tiny (~MB) | Potentially | Very high (bowed-string prior) | Research paper | Validates **physically-informed carrier regularization** for bowed strings. |
| **ViolinDiff** (`arXiv:2409.12477`) | 2-stage diffusion w/ pitch-bend conditioning | 44.1–48 kHz | Large diffusion | **No** (iterative offline) | Medium (pitch bend) | **Non-commercial** (`daewoung/ViolinDiff`) | Strong offline violin benchmark; far too slow & NC. |
| **VIOLET** (`arXiv:2608.07944`, 2026) | DiT + rectified flow, technique & dynamics conditioning | **48 kHz** | Very large (DiT) | **No** (offline diffusion) | Medium-high (technique tokens) | Research / inspect | **2026 offline quality bar** for violin articulation tokens — validates `VOXINST2`'s `n_artics`! |
| **Guitar Latent Flow Matching** (`arXiv:2610.36786`, 2026) | 2-stage MIDI → per-string `(f0, amp)` → latent flow matching | 44.1–48 kHz | Large LFM | **No** (offline) | High (per-string F0/amp) | Research / inspect | **Validates Ursula's 2-stage split** (`VOXINST2` continuous curves → acoustic decoder). |
| **DDSP-Sax-Transformer** | PyTorch DDSP sax timbre transfer (CREPE F0) | 16–44.1 kHz | Small | TorchScript/ONNX | Medium | Open-source | Narrow single-instrument voice→sax demo. |
| **`xirtus/pms`** *(local)* | **Pure zero-dep Rust physics** (73 insts: bowed, reed, brass, plucked, piano, world) | 44.1–48+ kHz | **1.8 MB WASM** · 0 MB samples | **Yes (sub-ms, 0 alloc)** | **100% physical** (`wear`, `player_state`, `body_modes`) | **`MIT OR Apache-2.0`** | **Best zero-sample analytical exciter in existence**, slightly synthetic body/radiation residual. |
| **`Moan` SYMP** *(local `demos_v5/`)* | `bowed_v6` / `sms_v5` violin, cello, tenor sax, trumpet, grand | 48 kHz | Pure Rust · 0 MB samples | **Yes (0 alloc)** | High | `GPL-3.0-only` | Ready-made local A/B reference WAVs in `Moan/demos_v5/`. |
| **Ursula (`VOXFLOW2` + `VOXVOC02`)** | **6-layer RoPE Conformer + HNM-iSTFT ConvNeXt (`H=256`)** | **48 kHz** | **32.4 MB FP16** (`+356 KB`/`.shell`) · **`0.314×` RTF** 1-core | **Yes (`20–25.6 ms` planned)** | **High** (18-dim `ctrl` + `P_vt` + `α/β`) | Zero-dep pure Rust | **Only architecture combining 48 kHz learned realism + zero-sample `URSHELL1` + live CPU speed + clean licensing.** |

---

## 3. Exact Physics Gap Map (`Voice` → `Solo Instrument`)

### 3.1 Where a Pure Singing Carrier (`U_harm` + Random-Phase `U_noise`) Breaks

| Instrument Phenomenon | Why Singing Carrier Fails | Perceptual Artifact | Minimal Exact Fix |
|---|---|---|---|
| **Guitar pluck / harp / pizzicato attack** | Random-phase `U_noise` smears energy across `n_fft = 1024` (21.3 ms window); no sub-hop phase alignment | Softened, "cottony" or bow-like pick attack (`> 3 ms` onset smear) | **`U_imp(k, t)`** analytical minimum-phase sinc/raised-cosine Dirac carrier at exact sample offset `n_0` + 3-way simplex `(w_h, w_i, w_n)` |
| **Steel-string guitar / piano / bass inharmonicity** | Exact harmonic ladder assumes $f_k = k \cdot f_0$ | Metallic/dull upper partials on low wound strings (`E2–A2`), flat high attack shimmer | Optional stiff-string dispersion coefficient **$B$**: $f_k = k f_0 \sqrt{1 + B k^2}$ |
| **Pluck-position comb zeros** | Voice formants shift smoothly; plucking at `x_p/L` nulls every `(L/x_p)`-th harmonic | Static hollow tone regardless of picking near bridge vs fretboard | Continuous **`pluck_pos`** (`ctrl[14]`) conditioning `M(k, t)` (plus optional analytical comb mask in `PMS` carrier) |
| **Violin / cello bow attack & Helmholtz stick-slip** | Vocal glottal pulse is smooth rounded flow; bowed string has a razor-sharp velocity flyback (sawtooth corner) + rosin crunch | "Synthesizer choir" onset; loses crisp *martelé* / *spiccato* bite | Higher `n_harmonics` (already dynamic in `vocos.rs`: `16 → 64/256+`), **`U_imp`** rosin bite micro-impulse, **`bow_vel` / `bow_force` / `bow_pos`** conditioning |
| **Saxophone / clarinet reed chiff & growl** | Cylindrical clarinet emphasizes odd harmonics (`1, 3, 5...`); conical sax nonlinearly saturates; jazz growl adds `20–40 Hz` AM subharmonics | Fluty/reedy blur on `ff` attack, missing tongue slap & growl grit | **`U_imp`** tongue/slap transient + **`reed_breath` / `reed_stiffness` / `growl_amount`** conditioning (or direct PMS `reed.rs` carrier!) |
| **Trumpet blat & Harmon/straight/cup mute** | Brass `ff` undergoes acoustic shock-wave steepening (phase-locked HF energy burst); mutes insert razor-narrow resonant notch poles | Flat dynamic scaling (`ff` sounds like louder `mf`); muffled mute notches | **`lip_tension` / `vel_dynamics` / `mute_state`** + `P_vt` phase dispersion (or direct PMS `trumpet.rs` shock-wave exciter!) |
| **Note release / palm mute / felt damper** | Voice trails off smoothly via breath drop; fretted/keyed release has frequency-dependent exponential decay | Unnatural lingering ring or abrupt click cutoff | **`release_damp`** (`ctrl[15]`) driving HF decay rate & rapid `α → 0` transition |

### 3.2 Exact Minimal Extensions to `crates/ursula-engine/src/vocos.rs`

> **Critical Codebase Audit Finding:** `VOXVOC02_MAGIC` **already exists** in [`crates/ursula-engine/src/vocos.rs`](../../../crates/ursula-engine/src/vocos.rs#L35-L45) with:
> - `FLAG_CARRIER_COVERAGE_MASK = 1 << 0` (harmonic leakage floor `1e-3 * max_mag`)
> - `FLAG_NOISE_RESIDUAL_WEIGHT = 1 << 1` (raised-cosine coverage mask blend)
> - `reserved >> 16` storing `fade_hz` ([`vocos.rs:1906`](../../../crates/ursula-engine/src/vocos.rs#L1906))
> - Dynamic `n_harmonics` (`16`, `64`, `256+`) already supported in the `aarch64` NEON phasor ladder ([`vocos.rs:1244-1350`](../../../crates/ursula-engine/src/vocos.rs#L1244-L1350))
> - Strict check `head_out_dim == 4 * (n_fft / 2 + 1)` at [`vocos.rs:1586`](../../../crates/ursula-engine/src/vocos.rs#L1586)
>
> **Do NOT collide with flags bits `0–1`!** Allocate bits `2–3` cleanly while keeping `flags == 0` and `flags == 0b11` 100% byte-compatible:

1. **New Header Flag Bits (`vocos.rs`):**
   - `pub const FLAG_IMPULSE_CARRIER: u32 = 1 << 2;` — relaxes [`vocos.rs:1586`](../../../crates/ursula-engine/src/vocos.rs#L1586) to accept `head_out_dim = 5 * (n_fft / 2 + 1) = 2565` (`[log_mag, alpha_logit, beta_logit, p_re, p_im]`, **`+0.25 MB` FP16** delta in `head`!).
   - `pub const FLAG_STIFF_INHARMONIC: u32 = 1 << 3;` — enables per-note/per-instrument stiffness coefficient `B ∈ [0, 5e-3]` (stored in lower 16 bits of `reserved` as FP16 or passed per-frame alongside `f0_hz`).
   - *(Optional Future Flag)* `pub const FLAG_EXTERNAL_CARRIER: u32 = 1 << 4;` — allows injecting **PMS's analytical `s_pms_exc[n]` waveform directly** as the primary phase-coherent carrier (zero extra weights!).

2. **`U_imp(k, t)` Transient Impulse Carrier (`s_imp[n]`):**
   - At each onset/pluck/slap event `(sample_offset n_0, velocity v, hardness h)`, emit a band-limited minimum-phase pulse:
     $$s_{\text{imp}}[n] = \sum_{e} v_e \cdot \operatorname{sinc}_{f_c(h_e)}(n - n_{0,e}) \cdot w_{\text{decay}}(n - n_{0,e})$$
   - Compute `stft_unit_phasor_frame_major(&s_imp, n_fft, hop, t_frames, &window, &plan, Some(1e-3))` reusing the existing helper at [`vocos.rs:582`](../../../crates/ursula-engine/src/vocos.rs#L582).
   - 3-way power-conserving simplex blend (`w_h² + w_i² + w_n² = 1`):
     $$Z(k, t) = M(k, t) \cdot \left( w_h\, U_{\text{harm}}\, P_{\text{vt}} + w_i\, U_{\text{imp}}\, P_{\text{vt}} + w_n\, U_{\text{noise}} \right)$$
   - When `onset_gate == 0` on sustained frames, `w_i = 0` — zero regression on voice, bowed sustain, or wind sustain!

3. **Optional Stiff-String Inharmonicity (`B`):**
   - Replace harmonic frequency $f_k = k \cdot f_0$ with:
     $$f_k = k \cdot f_0 \sqrt{1 + B \cdot k^2}$$
   - **Important DSP Note:** When `B > 0`, the partials are no longer exact integer multiples of $\phi_1$, so the fast complex phasor recurrence $z_k = z_{k-1} \cdot z_1$ in `generate_harmonic_carrier_neon` ([`vocos.rs:1303`](../../../crates/ursula-engine/src/vocos.rs#L1303)) **no longer holds**.
   - **Zero-regression dispatch:** Keep the existing `f32x4` complex phasor ladder untouched when `B == 0.0` (voice, winds, brass, bowed strings). When `FLAG_STIFF_INHARMONIC` is active and `B > 0.0`, maintain a tiny `cycles_k: [f64; N_HARM]` accumulator (or `f32x4` SIMD sine polynomial per active partial below `22 kHz`) — trivial cost on sparse low strings (`~20–80` partials above `E2`).

4. **Instrument Articulation Conditioning (Aligned with `VOXINST2` `ctrl_dim = 18`):**
   - **Do NOT invent a conflicting schema!** Reuse `VOXINST2` (`URSULA_EXPANSION_ROADMAP.md` §1.3): `n_artics = 48` discrete tokens (`[prev, curr, next]` co-articulation) + `ctrl_dim = 18` frame-rate continuous vector:
     - **Bowed strings:** `bow_speed` (`bow_vel`, `ctrl[3]`), `bow_pressure` (`bow_force`, `ctrl[2]`), `bow_position` (`bow_pos`, `ctrl[4]`: `-1` *sul tasto* → `+1` *sul ponticello*)
     - **Winds & brass:** `breath_air` (`reed_breath`, `ctrl[7]`), `reed_stiffness` (`ctrl[6]`), `lip_tension` (`ctrl[5]`), `flutter_depth` (`ctrl[8]`), `growl_amount` (`ctrl[9]`), `mute_state` (`ctrl[10]`)
     - **Plucked / struck:** `pluck_hardness` (`ctrl[13]`), `pluck_position` (`pluck_pos`, `ctrl[14]`), `damping` (`release_damp`, `ctrl[15]`), `onset_impulse` (`ctrl[16]`)
     - **Universal:** `note_midi_norm` (`ctrl[0]`), `vel_dynamics` (`ctrl[1]`), `vibrato_depth` (`ctrl[11]`), `vibrato_rate` (`ctrl[12]`), `clean_studio` (`ctrl[17]`)

---

## 4. The Killer Moonshot: `PMS × Ursula` Hybrid

> **Core Thesis:** `VOXVOC02` is insanely good at learning real wood-body resonance, bridge phase, air/radiation dispersion, and microphone color from 3–5 min of dry recordings. **`xirtus/pms`** is insanely good at real-time, zero-sample, 0-alloc nonlinear **excitation physics** (stick-slip rosin friction, conical/cylindrical reed bifurcation, lip-valve brass shock waves, stiff-string pluck + knock). **Stop asking a neural net to hallucinate ODE physics, and stop asking a 1.8 MB analytical synth to hand-tune a Stradivarius top plate!**

### Architecture (`FLAG_EXTERNAL_CARRIER`)

```mermaid
flowchart LR
    MIDI["MIDI / MPE / Mic-to-Inst"] --> PMS_EXC["xirtus/pms no_std Analytical Exciter (0 MB samples, 0 alloc)<br/>bowed_string / reed / flute / trumpet / plucked / piano"]
    MIDI --> INST["VOXINST2 (or URSHSHELL1)<br/>200 Hz Mel + Physical Control Trajectory"]
    PMS_EXC -->|"s_pms_exc[n] (phase-coherent stick-slip / reed / pluck + knock)"| STFT["stft_unit_phasor_frame_major -> U_pms(k, t)"]
    PMS_EXC -->|"s_pms_imp[n] (pick/slap/hammer impulse)"| STFT_I["U_imp(k, t)"]
    NOISE["xoshiro Gaussian Noise"] --> STFT_N["U_noise(k, t)"]
    INST --> VOC["VOXVOC02 + <500 KB URSHELL1<br/>Learned Wood/Bell/Bridge Body M(k,t) & Phase P_vt(k,t)"]
    STFT --> VOC
    STFT_I --> VOC
    STFT_N --> VOC
    VOC --> OUT["48 kHz Studio Solo Instrument (< 0.35× RTF, 0 Samples!)"]
```

- **Real Local PMS Modules Ready to Reuse** (`/Users/xmacbookm5/Projects/pms-education/src/`):
  - **Bowed strings:** `bowed_string.rs`, `violin.rs`
  - **Winds & brass:** `reed.rs`, `flute.rs`, `trumpet.rs`, `freereed.rs`, `world_winds.rs`, `didgeridoo.rs`
  - **Plucked / struck:** `plucked.rs`, `plucked_partials.rs`, `plucked_knock.bin`, `bass.rs`, `world_plucked.rs`, `piano.rs`, `piano_bridge.rs`
  - **Shared physics/ensemble infra:** `exciter_ssm.rs`, `modal_bank.rs`, `coupled_resonator.rs`, `body_modes.rs`, `body_radiation.rs`, `wear.rs`, `player_state.rs`, `ensemble_engine/{coalescer,dynamics,humanizer,macros,voice_leading}.rs`
- **Local A/B Reference Renders Ready** (`/Users/xmacbookm5/Projects/Moan/demos_v5/`):
  - `01_bowed_v6_violin.wav`, `01_sms_v5_violin.wav`, `02_bowed_v6_cello.wav`, `02_sms_v5_cello.wav`, `03_sms_v5_tenor_sax.wav`, `04_sms_v5_trumpet.wav`, `05_sms_v5_grand.wav`

### Phased Roadmap (Zero-Sample → Universal Solo Orchestra)

| Phase | Milestone | Concrete Deliverable | Exit Gate |
|---|---|---|---|
| **P0 (< 30 min A100)** | **Single-Instrument Falsification** | GuitarSet hex stems (`CC BY 4.0`) testing `U_imp` + stiff `B` vs. plain `VOXVOC02` harmonic carrier | Attack onset `< 1.0 ms`, `Mel-L1 < 0.18`, clear win vs. plain carrier & MIDI-sample stiffness |
| **P1 (1–2 days)** | **Rust `vocos.rs` Flag Bits 2–3** | Implement `FLAG_IMPULSE_CARRIER` (`5 * n_bins`), `FLAG_STIFF_INHARMONIC` (`B`), parity tests vs. PyTorch | `MAE < 1e-4`, `RTF < 0.35×` (`< 0.08×` after Gate 3 SIMD), zero regression on `VOXVOC01`/`02` voice models |
| **P2 (1 week)** | **`VOXINST2` + 4-Instrument Core** | Train on `URMP (48 kHz)` + `TinySOL` + `GuitarSet` + `UIowa MIS` (100% commercial-safe!) | Violin, Cello, Alto Sax, Trumpet, Acoustic Guitar all pass `Mel-L1 < 0.18` & `< 1.0 ms` attack error |
| **P3 (1 week)** | **`PMS × Ursula` Exciter Bridge** | Implement `FLAG_EXTERNAL_CARRIER` feeding `pms` exciters (`bowed_string`, `reed`, `trumpet`, `plucked`) into `VOXVOC02` | Beat **both** standalone `PMS`/`Moan demos_v5/` AND standalone `VOXVOC02` on blind listening & attack/body MCD |
| **P4** | **`URSHELL1` `< 500 KB` Instrument Shells** | 5-min capture script + Rank-16 LoRA shells for custom soloists, Strads, vintage saxes & guitars | `< 500 KB`/instrument, 0 samples shipped, hot-swap & live morphing (`Violin × Cello`, `Sax × Clarinet`) |

---

### First Colab A100 Falsification Micro-Experiment (**< 30 Minutes Total Wall-Clock!**)

- **Instrument & Dataset (Primary — Hardest Transient/Inharmonicity Test):** **GuitarSet (`CC BY 4.0`, [doi:10.5281/zenodo.3371780](https://doi.org/10.5281/zenodo.3371780))** — **hexaphonic single-string stems** (ultra-dry monophonic notes with exact JAMS/MIDI onsets and per-string pitch contours, resampled `44.1 → 48 kHz` via `soxr`). *(Alternative fast control run: **TinySOL** [doi:10.5281/zenodo.3632287](https://doi.org/10.5281/zenodo.3632287) violin + cello + sax + trumpet — ~18 min A100.)*
- **Data Split:** 200 single-string excerpts train (~20–30 min clean active monophonic notes), 20 held-out excerpts eval (unseen player/key).
- **Controlled 3-Arm Ablation (Same Backbone, Same Steps, Same `hop=240`, `n_fft=1024`, `48 kHz`):**
  1. **Arm A (Control — Existing `VOXVOC02`):** `U_harm` (`H=64`, `B=0`) + `U_noise` (`4 * n_bins`)
  2. **Arm B (`VOXVOC02` + `U_imp` + `B`):** Add `FLAG_IMPULSE_CARRIER` (`5 * n_bins`) + per-string stiff-string `B` (`1e-5`–`4e-4` on low wound strings)
  3. **Arm C (`PMS × Ursula` Oracle):** Inject `xirtus/pms` `plucked.rs` raw string+knock carrier (`U_pms` + `U_noise`, `4 * n_bins`)
- **Compute Budget (`1× Colab A100 40 GB`, `bf16`):**
  - Download + hex-stem unpack + `48 kHz` Mel/F0/onset extraction: **~5 min**
  - Train Arms A, B, C (15k steps each, batch 32 × 1 s crops): **~6–7 min × 3 ≈ 19–21 min**
  - Objective eval + side-by-side WAV export (vs. raw GuitarSet + `Moan` / MIDI-sample pluck): **~2 min**
  - **Total: ~26–28 minutes!**
- **Hard Falsification / Kill Criteria:**
  - **KEEP `U_imp` (`Arm B`)** iff attack onset error drops **`≤ 1.0 ms`** (vs. Arm A) **AND** full-band `Mel-L1 < 0.18` **AND** first-20 ms attack MR-STFT drops **≥ 15%** vs. Arm A. Otherwise **KILL `U_imp`** and rely solely on `PMS` carrier (`Arm C`).
  - **KEEP `PMS × Ursula` (`Arm C`)** iff Arm C beats Arm A on attack transient SNR **≥ 3 dB** AND achieves `Mel-L1 < 0.16` with **zero extra head weights** (stays `4 * n_bins`!).
  - **Proof Against MIDI-Sample Stiffness:** Render an identical 16-bar expressive GuitarSet phrase (slides, dynamics, repeated notes) comparing (1) static round-robin MIDI sample playback vs. (2) Arm B/C — verify zero machine-gunning, continuous vibrato/bend smoothness, and `< 0.35×` single-core CPU RTF in pure Rust.
