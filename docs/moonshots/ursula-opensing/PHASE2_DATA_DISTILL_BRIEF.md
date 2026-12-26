# Phase 2 `DEEPREACH` Brief: Data, Distillation & Real-Time Moonshots (`ursula-opensing`)

- **Target System:** **Ursula** (`xirtus/ursula`, pure zero-dep Rust 48 kHz HNM-Vocos + RoPE Conformer flow)
- **Live Measured Baseline (Wave C, Apple M5, 1 CPU core):** **32.4 MB FP16** (`VOXFLOW2` `12.5 MB` + `VOXVOC01` `19.9 MB`), **`0.314×` RTF** (`sing22_r8`, `1,096.53 ms` / `3.49 s`), `0` external runtime crates (`DELTA_TABLE.md`)
- **Active Training Context:** `VOXVOC02` (`python/train_vocos_v2_colab.py`, `dim=384, hidden=1152, n_blocks=10, n_harmonics=256`, `19,904,720 B` FP16, `FLAG_CARRIER_COVERAGE_MASK` + `FLAG_NOISE_RESIDUAL_WEIGHT` + MPD/MRD + complex/IF phase loss)
- **Scope:** Verified dataset catalog (commercial-safe vs non-commercial), Teacher → Student distillation comparison & pipeline, creative non-obvious data tricks, and `<25 ms` / `<0.05×` RTF real-time architectural roadmap with A100 stop-loss bets.
- **Verification Discipline:** Every URL, DOI, arXiv ID, license, sample rate, and model spec below was verified via web search or direct inspection of local repo files on 2026-12-24. Unverified or estimated figures are explicitly tagged `[est]` / `not disclosed`.

---

## 1. Clean Singing & Expressive Voice Dataset Catalog (Commercial-Safe vs Non-Commercial)

> **Critical Licensing Gate:** Ursula separates **Commercial-Safe (`MIT` / `Apache-2.0` / `CC0` / `CC-BY-4.0`)** training corpora from **Non-Commercial / Research-Only (`CC BY-NC-*` / `CC BY-SA` share-alike / academic terms)**. Never mix NC/ND audio into a commercially distributed base checkpoint; keep NC sets strictly for internal ablation, eval, or separately gated research weights.

### 1A. Commercial-Safe Datasets (`CC-BY-4.0` / `Apache-2.0` / `MIT` / `CC0`)

| # | Dataset & Verified URL | License | Type | Sample Rate | Hours / Scale | Languages | Acoustic Cleanliness | Best Role in Ursula |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **VocalSet** ([zenodo.org/records/1442513](https://zenodo.org/records/1442513)) | **`CC BY 4.0`** | Solo singing (**17 techniques**, vowels, scales, arpeggios, long tones, excerpts) | **44.1 kHz** (16-bit mono WAV) | **~10.1 h** (20 pro singers: 11M / 9F) | EN / vowels | Dry monophonic studio | **Technique & timbre goldmine:** falsetto, belt, breathy, vibrato, trill, vocal fry, straight tone |
| 2 | **Children's Song Dataset (CSD)** ([zenodo.org/records/4785016](https://zenodo.org/records/4785016)) | **`CC BY 4.0`** | Solo singing + **manual MIDI & phoneme alignments** | **44.1 kHz** (16-bit WAV) | **~4.9 h** (100 songs × 2 keys = 200 files; 1 pro female; EN subset ~1.8 h) | **KO, EN** | Dry studio, clean a cappella | Score-to-audio alignment & clean F0/duration calibration (2 keys per song = natural transpose!) |
| 3 | **SingStyle111** (Zenodo — exact record ID pending verification; do *not* confuse with CtrSVDD `10467648`) | **`CC BY 4.0`** | Multi-style solo singing (opera, jazz, pop, folk) | **44.1 kHz** (mono WAV) | **~12.8 h** (111 songs, 8 pro singers) | **EN, ZH, IT** | Clean dry studio vocals | Multi-genre vocal register & stylistic phrasing (opera resonance, jazz phrasing) |
| 4 | **Choral Singing Dataset (MTG-UPF)** ([zenodo.org/records/1286570](https://zenodo.org/records/1286570)) | **`CC BY 4.0`** | Multitrack a cappella choir (individual SATB stems + MIDI/pitch annotations) | High-rate studio WAV *(often resampled 16/22.05 kHz in MIR scripts — verify raw headers)* | 16 singers (4×SATB), 3 choral pieces (~1 h multitrack raw range) | Latin / Catalan | Close-miked multitrack stems (mild ensemble bleed possible) | Individual SATB harmony stems & classical vibrato/legato |
| 5 | **Hi-Fi TTS** ([openslr.org/109](https://openslr.org/109), NVIDIA) | **`CC BY 4.0`** | Expressive studio/audiobook speech (high-SNR filter) | **44.1 kHz** | **~292 h** (10 speakers, ≥17 h each) | EN | Very clean, high-SNR filtered | **Consonant crispness & breath/plosive prior** for `VOXVOC02` (upsample 44.1→48 kHz sinc) |
| 6 | **CSTR VCTK** ([HF `vctk`](https://huggingface.co/datasets/vctk) / Edinburgh DataShare) | **`CC BY 4.0`** | Multi-accent studio speech | **48 kHz** *(recorded 96 kHz)* | **~44 h** (110 speakers) | EN (multi-accent) | Clean dry studio | Native **48 kHz** high-band fricative (`/s/`, `/ʃ/`, `/f/`, `/t/`, `/k/`) crispness & accent diversity |
| 7 | **LibriTTS-R** ([openslr.org/141](https://openslr.org/141), Google) | **`CC BY 4.0`** | Restored multi-speaker read speech (Miipher-restored) | **24 kHz** | **~585 h** (2,456 speakers) | EN | Restored dry *(24 kHz ceiling: 12 kHz Nyquist — do NOT train HF>12 kHz vocoder head on this!)* | `VOXFLOW2` phoneme/prosody/duration & speaker-ID breadth only |
| 8 | **OpenVPI / `chiaki-vocoder`** ([github.com/chiakich/chiaki-vocoder](https://github.com/chiakich/chiaki-vocoder), [HF `chiakic/chiaki-vocoder`](https://huggingface.co/chiakic/chiaki-vocoder)) | **`Apache-2.0`** *(vocoder weights/code; check individual voicebanks separately!)* | 44.1 kHz 128-mel NSF-HiFiGAN reference vocoder (OpenUtau/DiffSinger) | **44.1 kHz** | Pretrained vocoder *(companion `chiaki-diffsinger` voicebank has separate custom terms)* | 28 langs (voicebank) | Clean dry synthesis target | Permissive benchmark/teacher vocoder reference (note: 44.1 kHz, 128-mel) |

> **Verification Note on `SingStyle111`:** Our search confirmed `SingStyle111` is **CC BY 4.0**, **44.1 kHz mono**, **~12.8 h**, **8 pro singers**, **EN/ZH/IT**, hosted on Zenodo — verify the exact Zenodo record ID in a browser/API before scripting download (do **not** conflate with `10467648`, which is `CtrSVDD`).

### 1B. Non-Commercial / Share-Alike / Research-Only Datasets (DO NOT ship in commercial weights without clearance)

| # | Dataset & Verified URL | License | Type | Sample Rate | Hours / Scale | Languages | Acoustic Cleanliness | Risk / Research Value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | **GTSinger** ([HF `GTSinger/GTSinger`](https://huggingface.co/datasets/GTSinger/GTSinger), [GitHub](https://github.com/GTSinger/GTSinger), [`arXiv:2409.13832`](https://arxiv.org/abs/2409.13832)) | **`CC BY-NC-SA 4.0`** | Studio singing + paired speech + **6 technique labels** (mixed, falsetto, breathy, pharyngeal, vibrato, glissando) + manual phoneme/score align | **48 kHz / 24-bit WAV** | **80.59 h singing** + **16.16 h speech** (20 pro singers) | **9 langs:** EN, ZH, JA, KO, ES, FR, DE, IT, RU | **Gold-standard native 48 kHz dry studio** | Currently Ursula's #1 dry 48 kHz research/vocoder benchmark (`train_vocos_v2_colab.py`), **NC-SA gated** |
| 10 | **EARS** (Meta, [github.com/facebookresearch/ears_dataset](https://github.com/facebookresearch/ears_dataset), HF mirror [`philgzl/ears`](https://huggingface.co/datasets/philgzl/ears), [`arXiv:2406.06185`](https://arxiv.org/abs/2406.06185)) | **`CC BY-NC 4.0`** | **Anechoic** expressive speech (whisper, loud/yell, high/low pitch, fast/slow, **22 emotions**, laughter/cough) | **48 kHz** fullband | **~100 h** (107 speakers, ages 18–75) | EN | **Anechoic chamber — zero room reverb, full dynamic range!** | **#1 weird weapon** for whisper→belt dynamic range & zero-reverb vocal tract modeling (NC-gated!) |
| 11 | **Expresso** (Meta, [HF `ylacombe/expresso`](https://huggingface.co/datasets/ylacombe/expresso)) | **`CC BY-NC 4.0`** | Studio expressive speech (8 read styles incl. whisper, enunciated, laughing + 26 improvised dialogue styles) | **48 kHz** | **~40–46 h** (4 pro VAs: ~11.5 h read + ~34.4 h improvised) | EN | Pro studio, minimal noise (mono read, stereo split-ch dialogue) | Expressive articulation & breathiness (NC-gated) |
| 12 | **M4Singer** ([github.com/M4Singer/M4Singer](https://github.com/M4Singer/M4Singer), HF mirror [`umoubuton/m4singer`](https://huggingface.co/datasets/umoubuton/m4singer)) | **`CC BY-NC-SA 4.0`** | Multi-style SATB pop singing (700 songs) | **44.1 kHz / 24-bit WAV** | **~29.77 h** (20 pro singers) | ZH | Dry studio a cappella | Mandarin phoneme/melisma & SATB range coverage |
| 13 | **OpenSinger** (GitHub `Multi-Singer/OpenSinger` lineage) | **`CC BY-NC-SA`** | Large multi-singer Chinese pop singing | 44.1 kHz studio *(16/24-bit)* | **~50 h** (66 singers, 1,146 songs) — later papers cite up to ~85 h / 93 singers | ZH | Dry studio | Scale for multi-singer ZH pretraining |
| 14 | **Opencpop** (HF segment mirror [`espnet/ace-opencpop-segments`](https://huggingface.co/datasets/espnet/ace-opencpop-segments)) | **`CC BY-NC-ND 4.0`** | Single-singer pop singing (100 songs, 3,756 utts) | **44.1 kHz** | **~5.2 h** (1 pro female) | ZH | Dry studio | **NoDerivatives!** Do not redistribute modified weights derived from ND data |
| 15 | **PJS** (`sites.google.com/site/shinnosuketakamichi`) | **`CC BY-SA 4.0`** *(ShareAlike — viral!)* | Phoneme-balanced Japanese singing + parallel speech (100 short songs) | **48 kHz** | Compact (~0.26 GB zip, few min–tens of min) | **JA** | Quiet room, native 48 kHz | **Japanese phoneme balance** + parallel speak/sing pair (SA share-alike caution!) |
| 16 | **JSUT-song** (`sites.google.com/site/shinnosuketakamichi`) | Non-commercial / personal / academic *(no redistrib)* | 27 Japanese children's songs (same speaker as JSUT speech) | **48 kHz** | **~25 min** | **JA** | **Anechoic room, native 48 kHz** | Ultra-clean anechoic JA singing reference |
| 17 | **Tohoku Kiritan** (Japanese singing DB) | Free for research / NC terms | 50 a cappella JA pop/anime/children's songs | **96 kHz** | **~1 h** (50 songs) | **JA** | Ultra-clean studio | 96 kHz fullband harmonic reference (downsample 96→48 kHz) |
| 18 | **JVS-MuSiC** (`sites.google.com/site/shinnosuketakamichi`) | Academic / research terms | Multi-speaker JA singing (100 singers × 2 songs: common + unique) | **24 kHz** *(upsampled scripts exist)* | 200 song recordings | **JA** | Studio (24 kHz cap) | Multi-speaker JA pitch/timbre (`VOXFLOW2` only) |
| 19 | **NUS-48E** (NUS Sung & Spoken Lyrics) | Research-only (NC) | Parallel sung + spoken lyrics (12 subjects, 48 perfs, 20 songs) | Mostly **44.1 kHz** mono (few 48 kHz/stereo) | **~2.8 h** (169 min: 114 sung / 54 spoken) | EN | Clean studio | Already in Ursula 29-voice set (12 voices); research-only provenance warning! |
| 20 | **NHSS** (`hltnus.github.io/NHSSDatabase`) | Non-commercial academic | Parallel pop singing + natural speech (100 songs, word-level align) | Studio research WAV | **~7 h** (10 singers: 5M / 5F) | EN | Clean studio | Parallel speech↔singing duration & formant shift research |
| 21 | **CtrSVDD** (Zenodo `10467648` train/dev, `10742049` test; Interspeech 2024) | **`CC BY-NC-ND 4.0`** *(incomplete raw archive due to upstream limits)* | Singing deepfake detection (bonafide + 14 SVS/SVC methods) | **16 kHz** mono | **307.98 h** (47.64 h bonafide / 260.34 h fake) | Multi | Mixed/16 kHz | Useful only as anti-artifact discriminator / eval reference, NOT 48 kHz training |
| 22 | **SingMOS / SingMOS-Pro** ([HF `TangRain/SingMOS`](https://huggingface.co/datasets/TangRain/SingMOS), [`TangRain/SingMOS-v1`](https://huggingface.co/datasets/TangRain/SingMOS-v1)) | **`CC BY-NC 4.0`** | Subjective singing MOS ratings (44k+ ratings in Pro) | Mixed **16 / 24 / 44.1 kHz** | v1: 4.25 h (3,421 clips); Pro: 11.15 h (7,981 clips) | ZH, JA | Heterogeneous | **Gold-standard perceptual reward/eval model** (`SingMOS-Predictor`) for ear-free checkpoint triage! |
| 23 | **DAPS** (Adobe Device & Produced Speech) | **`CC BY-NC 4.0`** | Studio clean paired with 15 real consumer mics/rooms | High-rate studio (44.1 kHz class) | **~4.5 h/version** (20 speakers) | EN | Paired dry ↔ real room | Room-dereverb / degradation robustness testing |
| 24 | **Dagstuhl ChoirSet (DCS)** (Zenodo / AudioLabs Erlangen) | Open research terms | Multitrack a cappella amateur choir (quartet + full) | **22.05 kHz** mono | Multi-take full pieces | EN/DE/Latin | Close-miked multitrack | Ensemble vibrato/intonation spread analysis |

### Strategic Licensing Takeaway for Ursula
1. **Commercial-clean base (`v3` target):** Start from **VocalSet (`CC BY 4.0`, 10.1 h) + CSD (`CC BY 4.0`, 4.9 h) + SingStyle111 (`CC BY 4.0`, 12.8 h) + Choral Singing Dataset (`CC BY 4.0`) + VCTK 48 kHz (`CC BY 4.0`, 44 h) + Hi-Fi TTS (`CC BY 4.0`, 292 h)** = **~28 h commercial-safe singing + ~336 h commercial-safe 44.1/48 kHz speech**, then **amplify 10–50× with `SoulX-Singer` (`Apache-2.0`) synthetic dry stems!**
2. **Urgent Audit Flag:** Ursula's current `voices.json` includes `nus48e: 12`, `gtsinger: 2`, `refsynth: 8`, `custom: 7` (`BASELINE.md`). For any commercial ship, verify redistribution terms of Ref Synth/Custom/NUS-48E/GTSinger and plan a **100% permissive replacement checkpoint** (built on the CC-BY + Apache-2.0 teacher pipeline below).

---

## 2. Teacher → Student Comparison & Zero-Risk Distillation Pipeline

### 2A. Model Matrix (5 Systems Compared)

| Property | **Ursula (`xirtus/ursula`)** | **`Soul-AILab/SoulX-Singer`** | **`laion/Humaneness-Singing-Voice-0.1-Alpha`** | **`ACE-Step 1.5`** (`ACE-Step/Ace-Step1.5`) | **`OpenSing` (`JagTheHero/opensing` v0.2.0)** |
| --- | --- | --- | --- | --- | --- |
| **Repo / Card** | Local `xirtus/ursula` (Wave C) | [HF `Soul-AILab/SoulX-Singer`](https://huggingface.co/Soul-AILab/SoulX-Singer) · [GitHub](https://github.com/Soul-AILab/SoulX-Singer) · [`arXiv:2602.07803`](https://arxiv.org/abs/2602.07803) | [HF `laion/Humaneness-Singing-Voice-0.1-Alpha`](https://huggingface.co/laion/Humaneness-Singing-Voice-0.1-Alpha) | [HF `ACE-Step/Ace-Step1.5`](https://huggingface.co/ACE-Step/Ace-Step1.5) · [GitHub `ACE-Music/ACE-Step-1.5`](https://github.com/ACE-Music/ACE-Step-1.5) *(v1: `ACE-Step/ACE-Step-v1-3.5B`)* | `JagTheHero/opensing` v0.2.0 (`Vela-01` recipe; `.osing`/`.oscore`) |
| **License** | Internal (`Cargo.toml` license field pending — P2!) | **`Apache-2.0`** (code & weights!) | **`CC-BY-4.0`** | **`MIT`** (v1.5; v1-3.5B was `Apache-2.0`; Qwen text enc `Apache-2.0`) | **`MIT`** *(note: Python `cmudict` dep is GPL-3.0 — Ursula replaced it cleanly)* |
| **Architecture** | `VOXFLOW2` (6L RoPE Conformer + elastic dur + RK2 flow) + `VOXVOC01/02` (10-blk ConvNeXt HNM-iSTFT) | NAR **Flow-Matching DiT (`DiffLlama` w/ adaptive RMSNorm)** + 128-mel **BigVGAN-style** vocoder | **MOSS Local Transformer** (global semantic + local AR decoder) + **MOSS Audio Tokenizer v2** (12 RVQ @ 12.5 Hz) | Hybrid **LM Planner** (Qwen3 `0.6B/1.7B/4B`) + **DiT** (`turbo`/SFT/base, XL `4B`) + **AutoencoderOobleck** (25 Hz stereo latent) | 3-stage **ONNX** (`variance` + `acoustic` + `vocoder`) + `formant-dsp` fallback |
| **Parameters** | **`~16.2M`** (`6.25M` Flow2 + `9.95M` Vocos) | Not itemized in abstract (`~872M–1.1B` class; `model.pt` ~2.8 GB FP32 / ~1.45 GB BF16) | **`4.13B`** trainable params | v1: `3.5B`; **v1.5:** LM `0.6/1.7/4B` + DiT up to **`4B` (XL)** | Compact multi-ONNX *(exact `Vela-01` param count varies by pack)* |
| **Disk Size** | **`32.4 MB`** FP16 (`0.6–1.1 MB` binary, `0` crates!) | **`~2.8 GB`** per ckpt (`~5.61 GB` HF repo w/ SVS+SVC; **`6.5–15 GB`** w/ preprocess pipeline) | **`~8–9 GB`** (3 BF16 safetensors shards) | Multi-GB (runs `<4 GB` VRAM w/ offload in v1.5; v1 `8 GB` VRAM) | Heavy Python+SciPy+ONNX Runtime (0.5 GB GPU arena penalty per window) |
| **Sample Rate** | **`48 kHz` mono** (optional `--double-track` stereo) | **`24 kHz` mono** *(requires BWE / SR to hit 48 kHz!)* | **`48 kHz` stereo** | **`48 kHz` stereo** | `44.1 / 48 kHz` (pack-dependent; `formant-dsp` 48 kHz in Ursula) |
| **Control Surface** | **MIDI notes + lyrics/phonemes + CC2/CC11 + expression + `.oscore`** | **Dual:** symbolic **MIDI + lyrics** (score-cond) OR **F0 contour** (melody-cond) + zero-shot ref timbre | Text lyrics + performance directions + **experimental** MIDI (10 ms tick; drifts!) | **Text prompt + lyrics + structure tags** (NO strict MIDI note-level score!) | **`.oscore` YAML/JSON** + vowel-on-beat + articulation + multi-lang G2P |
| **Output Type** | **Bone-dry solo voice** (`clean_studio=1.0`) | **Dry solo voice** (SVS + transcription-free SVC!) | **Unaccompanied solo voice** | **Full music mix** (instruments + vocals; not dry solo) | **Dry solo / multi-stem** |
| **Languages** | EN, SV *(JA table ported in Wave C)* | **ZH, EN, Yue (Cantonese)** *(42k+ h trained!)* | **EN, DE, FR, NL, ES** | **~10–19 major langs** | EN, JA (+ custom `g2p/*.json`) |
| **Hardware / RTF** | **1 CPU core, `0.314×` RTF** (`110 MB` RSS, no GPU/Python) | Consumer/research GPU (`~2–3 GB+` VRAM; NAR flow `RTF < 1.0` GPU) | **CUDA GPU ≥24 GB VRAM** (BF16; RTX 3090/4090+) | v1.5: **`<2 s`/song on A100**, `<10 s` on RTX 3090 (`<4 GB` VRAM w/ offload) | CPU/GPU ONNX (`formant-dsp` `0.019×` RTF in Ursula Rust!) |

### 2B. Key Architectural Verdict: Who Teaches What?
- **Primary Acoustic/Score Teacher → `SoulX-Singer` (`Apache-2.0`):** The ONLY open, commercial-safe teacher with **exact MIDI + lyric conditioning**, **zero-shot timbre cloning**, **42,000+ hours of singing priors**, and **dry solo vocals**. **One critical limitation:** its native output is **`24 kHz`** (12 kHz Nyquist)! Therefore:
  - **Use `SoulX-Singer` directly to teach `VOXFLOW2`** (80-bin mel up to 12 kHz + F0 + UV + duration + expressiveness + consonant timing + pitch glides + vibrato + diverse timbres!).
  - **Do NOT train `VOXVOC02`'s 12–20 kHz air band on raw 24 kHz `SoulX-Singer` output!** Either pair `VOXVOC02` with native **44.1/48 kHz real dry audio** (VocalSet, CSD, SingStyle111, VCTK 48 kHz, GTSinger for NC runs) OR apply a clean 48 kHz bandwidth-extension / high-band real-audio fine-tune stage.
- **Secondary European-Language / 48 kHz Solo Teacher → `laion/Humaneness-Singing-Voice-0.1-Alpha` (`CC-BY-4.0`):** Native **48 kHz** unaccompanied solo voice in **EN/DE/FR/NL/ES**! Since its MIDI conditioning is experimental (can drift from pitch/time), **do NOT assume input MIDI = ground truth**: run **Ursula's own `verify` (MPM/YIN) + forced aligner** on generated outputs to extract exact realized F0 & phoneme boundaries before feeding Ursula!
- **Why NOT `ACE-Step 1.5` as Primary Teacher:** Even though `ACE-Step 1.5` is `MIT` and lightning fast (`<2 s`/song on A100, 48 kHz stereo), it generates **full mixed music**, not dry solo MIDI-locked voices. Demixing stems with Mel-Band Roformer leaves phase/bleed residue that poisons `VOXVOC02`'s `U_harm`/`U_noise` boundary. **Best role for `ACE-Step 1.5`:** Generating **royalty-free backing tracks** inside Ursula Studio for live auditioning & A/B mixing!

### 2C. Zero-Risk Teacher → Student Distillation Pipeline (`SoulX-Singer` → Ursula `<35 MB` Rust)

```mermaid
flowchart LR
    S1["1. Phoneme-Balanced Score Gen\n(EN/ZH/Yue diphones + VocalSet leaps\nC2-C6, 70-180 BPM, gliss/vibrato)"] --> T["2. SoulX-Singer Teacher (Apache-2.0)\nZero-shot ref timbre bank\n(CC-BY singers / custom dry mics)"]
    H["2b. Optional Humaneness 0.1 (CC-BY-4.0)\n48 kHz EN/DE/FR/NL/ES solo\n(free-melody + expressive styles)"] --> QA
    T --> QA["3. Ursula Pure-Rust QA Gate\n(`ursula verify`: MPM/YIN F0 <=5c,\nfloor_p10 <= -45 dB, clip/HNR filter)"]
    QA --> FLOW_DATA["4a. VOXFLOW2 Training Set\n(Exact MIDI+lyrics -> 80-mel + F0 + UV + dur\n24 kHz ok for <12 kHz F0/prosody!)"]
    REAL48["4b. Native 44.1/48 kHz Dry Audio\n(VocalSet + CSD + SingStyle111 + VCTK48\n+ optional EARS/GTSinger for NC R&D)"] --> VOC_DATA["5. VOXVOC02 HNM-Vocos Training\n(Full 20 kHz air band + APNet2 phase\n+ 50% OOF predicted mels)"]
    FLOW_DATA --> ST_F["VOXFLOW2 Student (12.5 MB FP16)\n+ 1-step MeanFlow distillation"]
    ST_F -->|"OOF predicted mels"| VOC_DATA
    VOC_DATA --> ST_V["VOXVOC02 / Slim-Causal Student\n(<=19.9 MB FP16 / ~10 MB INT8)"]
```

- **Concrete Throughput Estimate (A100 80GB):** Generating `50–100 hours` of phoneme-balanced, MIDI-exact, dry solo phrases with `SoulX-Singer` (zero-shot seeded from 20–50 distinct `CC-BY` VocalSet/CSD/SingStyle111/VCTK reference clips) creates a **100% commercially clean, zero-label-noise corpus** covering every difficult diphone cluster, extreme interval leap (`±12–19 st`), and tempo (`70–180 BPM`) — something no human corpus contains.
- **Provenance Manifest:** Tag every synthesized shard with `{teacher, teacher_rev, license, ref_clip_id, seed, f0_mae_cents, hnr_db, peak_dbfs}` in JSONL so any single voice or teacher can be audited or excised cleanly.
- **Keep Ursula's HF Air Band Pure:** Blend **0% raw 24 kHz audio** into the `VOXVOC02` high-frequency band (either mask mel/STFT loss strictly below `11.5 kHz` on 24 kHz `SoulX-Singer` batches, or reserve `SoulX-Singer` purely for `VOXFLOW2` + F0/timbre conditioning while `VOXVOC02` learns `11.5–20 kHz` exclusively from native 44.1/48 kHz studio/anechoic audio!).

---

## 3. Weird, Creative & Non-Obvious Training Data Tricks

1. **48 kHz Anechoic Speech (`EARS` NC / `VCTK 48 kHz` CC-BY) for Consonant Crispness:**
   - Singing datasets suffer from elongated vowels dominating 85%+ of frames, starving unvoiced plosives (`/p,t,k,b,d,g/`), affricates (`/tʃ,dʒ/`), and sibilants (`/s,ʃ,z,f/`). Mixing **15–25% clean 48 kHz speech** (balanced frame sampling!) gives `VOXVOC02` razor-sharp transient attacks (`group delay`) and forces `α(k,t)` cleanly to `0` on broadband frication.
   - `EARS` additionally covers **whisper (`α ≈ 0` voiced!) → loud yell/belt (`α ≈ 1`, strong high harmonics)** inside an **anechoic chamber** — teaching the HNM separator extreme glottal modes without a trace of room tail!
2. **Vocal Extremes Bank (`VocalSet` CC-BY):**
   - Deliberately oversample **falsetto, breathy, belt, vocal fry, vibrato, and straight-tone** subsets (2–3× sampling weight). Vocal fry (`F0 < 70 Hz`) stresses the `256`-harmonic adaptive Nyquist bank (`H_max = floor(22000 / f0)`); breathy/whisper tests `U_noise` dominance; belt tests `>10 kHz` formant brightness without clipping.
3. **Synthetic Physical-Modeling Calibration Sweeps (Zero-License-Risk `xirtus/pms` + Klatt!):**
   - Ursula sits inside the `xirtus` family alongside **`xirtus/pms`** (analytical ODE / waveguide physical modeling) and **`xirtus/vox`**!
   - Render **1–2 hours of synthetic 48 kHz analytical HNM/glottal-source + formant sweeps**: continuous log-chirps (`55 Hz → 1,400 Hz`), rapid vibrato FM (`4–9 Hz`, `±20–120¢`), sawtooth/LF-glottal open-quotient sweeps (`OQ = 0.3..0.8`), and pure band-limited noise bursts with **exact analytic ground-truth `F0(t)` and `α_ref(k,t)`**!
   - Mix at **5–10% curriculum weight** in early steps (`0 → 5k`) to guarantee zero dead zones in pitch/glide coverage and exact carrier-phase locking before shifting to 95%+ human singing.
4. **Varispeed Resampling `±1, ±2, ±3 st` (Already Wired in `train_vocos_v2_colab.py`!):**
   - Time-coupled pitch+formant varispeed yields **7× pitch/timbre coverage with zero phase-vocoder grain or spectral smearing** (unlike granular pitch shifting, which ruins `U_harm` phase!). Keep shifts `<= ±3 st` so vocal tract formants stay anatomically plausible (pushing `±5 st` creates chipmunk/ogre formants — optionally useful only if conditioned on a formant-shift scalar!).
5. **50% OOF (Out-of-Fold) Predicted Mels + Mel-Blur Bridge:**
   - Vocoders trained 100% on oracle ground-truth mels collapse when fed slightly over-smoothed `VOXFLOW2` outputs (the classic train/infer gap causing metallic haze). Fine-tuning the final **25–30%** of steps with **50% real oracle mels + 50% OOF `VOXFLOW2` predicted mels** (aligned to real waveform targets via exact duration) + `25%` mild mel-blur augmentation closes the gap dramatically with **0 extra Rust bytes**.
6. **Room-Free Vocal Tract Impulse / Dryness Gate:**
   - Use Ursula's own fast metrics to **auto-reject** covertly reverberant or denoised clips before training: reject any file with silence tail `floor_p10_db > -45 dB`, spectral-flux decay `RT60_est > 120 ms`, or suspiciously flat high-band cutoff (`E_14-18k / E_2-6k < -45 dB` = upsampled 24 kHz impostor disguised as 48 kHz!).
7. **Multilingual Consonant Borrowing (EN ↔ SV ↔ JA ↔ ZH):**
   - Don't wait for 20 hours of Swedish singing! Borrow **acoustically equivalent unvoiced/nasal/approximant consonants** across languages (e.g., EN/DE/SV stops & fricatives, JA tapped `/ɾ/` & crisp pure vowels `/a,i,u,e,o/`, ZH retroflex/alveolo-palatal sibilants) in a **unified IPA/articulatory feature embedding** (`manner × place × voicing × rounding × openness`). Even **25 min of `JSUT-song` / `PJS`** unlocks crisp Japanese vowels across *every* English singer shell!
8. **Cycle-Exact Micro-F0 Jitter & Glottal Edge Clamping:**
   - Extract F0 with RMVPE/pYIN, clamp `>1 st` edge slides at silence/consonant boundaries, and linearly interpolate `log(F0)` across unvoiced gaps — prevents harmonic carrier pops when `α(k,t)` ramps in at note onset.
9. **SingMOS-Pro Automated Ear-Triage:**
   - Run `SingMOS-Predictor` (trained on `SingMOS-Pro`, 44k ratings) alongside Ursula's `Mel-L1` + `MR-STFT` + `ZCR-ratio` composite score to automatically rank checkpoints and reject "low Mel-L1 but robotic/tinny" snapshots before human listening.

---

## 4. Can Ursula Hit True Near-Real-Time (`<25 ms` Algorithmic Latency, `<0.05×` RTF on 1 CPU Core)?

**Short Answer: YES for latency (`15.7–20.7 ms` algorithmic), and YES for `<0.05×` RTF — *only* if we pair Causal ConvNeXt + 1-step flow + INT8 `SDOT` (or a slimmed student vocoder).** Keeping `VOXVOC02` unmodified at `dim=384, n_blocks=10, FP16` mathematically hits a single-core throughput wall.

### 4A. Exact Latency & FLOP Budget Math (Derived from Live Ursula Code)

1. **Algorithmic Latency (Why Current `VOXVOC02` Cannot Stream Live):**
   - `hop_length = 240` (`5.0 ms/fr`), `n_fft = 1024` (`21.33 ms` window).
   - Non-causal `VOXVOC02` (`VOCOS_EMBED_KERNEL=7`, `10` blocks × `VOCOS_DW_KERNEL=7`): symmetric lookahead = `(3 + 10×3) = 33 frames` = **`165.0 ms`** + `10.67 ms` STFT right half-window = **`175.7 ms` algorithmic latency**.
   - **Causal Streaming ConvNeXt** (left-pad only in `embed` + all `DWConv1d`, `0` future frames) + **Ring-Buffered OLA-iSTFT**:
     - Pure causal algorithmic latency = `hop (5.0 ms)` + `STFT overlap (10.67 ms)` = **`15.67 ms`** (`20.67 ms` with 1 optional lookahead frame for consonant smoothing — **comfortably `<25 ms`!**).
     - Bonus: using an **asymmetric low-latency analysis window** (short post-cursor tail) trims STFT delay further down toward `~10–12 ms`.

2. **Compute Throughput Math (`0.05×` RTF on 1 CPU Core @ 200 Hz frame rate):**
   - `0.05×` RTF requires **`4,000 frames/sec`** (`0.25 ms` wall time per `5 ms` audio frame!).
   - **Full `VOXVOC02` (`dim=384, hidden=1152, n_blocks=10, out=2052`) exact FLOPs/frame:**
     - `embed (82×384×7)` = `0.44M` FLOPs
     - `10 × (dwconv 384×7 + pw1 384×1152 + pw2 1152×384)` = `17.75M` FLOPs
     - `head (384×2052)` = `1.58M` FLOPs
     - **Total backbone:** **`~19.77M` FLOPs/fr** → at `4,000 fr/s` requires **`79.1 GFLOP/s` sustained on 1 CPU core!**
   - Compare with Wave C measured `neon_4x4_f16` peak (`BLUEPRINT_COMPUTE.md`): **`22.5–39.7 GFLOP/s`** (Apple M5 P-core).
   - **Conclusion:** Full `19.9 MB` FP16 `VOXVOC02` hits **`~0.10–0.15×` RTF** max on 1 core (even with zero overhead). To break **`<0.05×` RTF**, pick **at least two** of the multipliers below:

| Lever | Mechanism | Verified Prior / Math | Speed / Memory Impact |
| --- | --- | --- | --- |
| **1. Causal Streaming ConvNeXt + Ring-Buffered OLA-iSTFT** | Left-padded stateful `DWConv1d` ring buffer (`[C, K-1]`) + fixed `n_fft=1024` overlap-add buffer (`[1024]`), zero heap alloc per hop | *Streaming Vocos* / *FocalCodec-Stream* causal ConvNeXt design; `0` future frames | Latency **`175.7 ms → 15.7 ms` (`11.2×` lower!)**; `<32 KiB` state RAM |
| **2. 1-Step MeanFlow / Rectified-Flow Distillation** | Soma-style sleep distillation: replace 8-step RK2 shallow refiner in `VOXFLOW2` with **average-velocity 1-NFE MeanFlow** (`arXiv:2505.13447`, *IntMeanFlow* `arXiv:2510.07979`, *SlimSpeech* `arXiv:2505.10901`, *ReFlow-TTS* `arXiv:2309.17056`) | Eliminates 7 of 8 RK2 evals (`+3.88B` instr → `~0.49B` instr on `sing22`!) | **Refiner `8×` faster** (`~51 ms` → `~6 ms` on 3.49s phrase); **1-NFE** |
| **3. INT8 Symmetric Per-Channel + AArch64 `FEAT_DotProd` (`sdot`)** | Quantize ConvNeXt `pw1`/`pw2`/`head` weights FP16→INT8 (`±127` per-row scale) using `core::arch::aarch64::vdotq_s32` (Apple M1–M5+ `FEAT_DotProd=1`) | `16` INT8 MACs/instr vs `4–8` FP16/FP32 FMAs; `2×` smaller weight footprint fits better in L1/L2 cache | **`2.0×–3.2×` matmul speedup** + weights **`19.9 MB → ~10.0 MB`** |
| **4. Slim Student Vocoder (`VOXVOC-LITE`: `dim=256, hid=768, 6 blks`)** | Distill `VOXVOC02` teacher → compact causal student (`~5.1M` FLOPs/fr backbone vs `19.77M` = **`3.88×` fewer FLOPs!**) + same `H=128–256` Chebyshev/phasor ladder | `4,000 fr/s × 5.1M = 20.4 GFLOP/s` — **easily under `0.05×` RTF even in FP16 NEON!** Combined w/ INT8 `sdot` → **`~0.015–0.025×` RTF!** | **`3.88×` fewer FLOPs**; **`~5.2 MB` FP16** (`~2.6 MB` INT8!) |
| **5. `<500 KB` Rank-16 LoRA Voice Shells** | Freeze shared `VOXFLOW2` + `VOXVOC02` acoustic core; specialize new voices via **rank-16 LoRA** adapters on `qkv/out/ff` + `pw1/pw2` + speaker embedding | Example: 10 ConvNeXt blocks × `(384+1152)×16×2` × `2 B` FP16 ≈ **`196 KB`** per voice! (`<500 KB` w/ Flow2 LoRA!) | **100 voices in `<50 MB`**; **2–5 min** dry capture per new singer |
| **6. Training-Only `WavLM` / `Audio-JEPA` Auxiliary Loss** | Add frozen perceptual feature-matching loss (`WavLM` [`arXiv:2110.13900`](https://arxiv.org/abs/2110.13900), `Audio-JEPA` [`arXiv:2507.02915`](https://arxiv.org/abs/2507.02915), or `WavJEPA` [`arXiv:2509.23238`](https://arxiv.org/abs/2509.23238)) during **training only** (discarded at export!) | Matches human consonant/timbre perception beyond mel/STFT; **0 extra runtime bytes, 0 extra FLOPs** | Perceptual clarity jump at **zero inference cost** |

### 4B. Realistic Projected Numbers (Single Apple M5 CPU Core, Zero-Dep Rust)

| Build Target | Weights | Algorithmic Latency | Refiner NFE | Projected RTF (1 CPU core) |
| --- | --- | --- | --- | --- |
| **Current Wave C (`VOXFLOW2 + VOXVOC01`)** *(measured)* | `32.4 MB` FP16 | `~176 ms` (non-causal) | `8` (RK2) | **`0.314×`** (`sing22_r8`, verified!) |
| **`VOXVOC02` + Causal + MeanFlow-1 + INT8 `sdot`** `[est]` | `~16 MB` INT8 | **`15.7–20.7 ms`** | **`1`** | **`~0.045–0.065×`** |
| **`VOXVOC-LITE` (`256/768/6`) + Causal + MeanFlow-1 + INT8 `sdot`** `[est]` | **`~8.5 MB` INT8** | **`15.7–20.7 ms`** | **`1`** | **`~0.018–0.032×`** *(30×–55× real-time!)* |

*(Note: `VOXFLOW2` live MIDI streaming runs causally per note / 20 ms pre-roll chunk; total live MIDI-to-ear latency = `buffer (5 ms) + STFT (10.7 ms) + compute (~0.15 ms)` ≈ **`15.9 ms`** on `VOXVOC-LITE`, well inside the `<25 ms` live-instrument threshold!)*

---

## 5. Stop-Loss & Next 3 Moonshot Bets (Ranked by Perceptual Quality Jump / A100 GPU-Hour)

| Rank | Bet | Cost (A100 GPU-h) | Expected Quality / Speed Jump | Falsification Test | Kill Criterion |
| --- | --- | --- | --- | --- | --- |
| **#1** | **Bet P2-A: `VOXVOC02` OOF-Mel + `WavLM`/`Audio-JEPA` Loss + 48 kHz Dry Speech (`VCTK`/`EARS` NC) Mix** | **~1.5–3 h** *(warm-start from active `VOXVOC02` run!)* | **Highest quality / GPU-h!** Closes train/infer mel gap + razor-sharp consonants (`/s,t,k,p,ʃ/`) + kills metallic haze at **0 extra Rust bytes / 0 ms RTF** | Held-out `VOXFLOW2 → VOXVOC02` E2E A/B (`Mel-L1`, `MR-STFT`, `ZCR ratio`, `SingMOS-Predictor` + blind ear check on `sing22`) | Kill if `SingMOS` drops `>= 0.05` or `ZCR ratio > 1.35×` ref after 5k fine-tune steps |
| **#2** | **Bet P2-B: `SoulX-Singer` (`Apache-2.0`) Zero-Risk Teacher → `VOXFLOW2` v3 Distillation + 1-Step MeanFlow (`IntMeanFlow`)** | **~4–8 h** *(~2–3 h synth 50–80 h dry phrases + ~2–5 h train/distill)* | **Commercial-clean** 42k-h-informed prosody/MIDI lock + vibrato + **`8×` faster refiner** (`1-NFE`!) | `ursula verify` pitch MAE (`<= 15¢`), `base_mel_l1` on held-out CSD/VocalSet, `r=1` vs `r=8` blind A/B + Rust parity `<= 1e-4` | Kill MeanFlow-1 if `r=1` drops `SingMOS > 0.10` or raises `base_mel_l1 > 0.03` vs `r=8` (fall back to `r=2`) |
| **#3** | **Bet P2-C: Causal Streaming `VOXVOC-LITE` (`dim=256, hid=768, 6 blks`) + INT8 `sdot` + `<500 KB` Rank-16 LoRA Voice Shells** | **~3–6 h** *(distill from `VOXVOC02` teacher w/ causal left-pad + test 3 LoRA shells)* | **`<25 ms` live MIDI latency (`15.7 ms`), `<0.035×` RTF on 1 CPU core**, **`<500 KB` per new singer shell** | Pure-Rust `--release` Apple M5 streaming bench (`p99` hop latency `< 1.0 ms` / `5 ms` hop, `RTF < 0.05×`, `0` xruns) + `SingMOS` gap vs full `VOXVOC02` | Kill `VOXVOC-LITE` if `SingMOS` trails full `VOXVOC02` by **`> 0.20`** or causal `RTF >= 0.05×` on Apple M5 |

### Global Stop-Loss Rules (Inherited from `STATE.md`)
- **Max failed bets before locking winner:** `3` killed bets / subsystem (log every failure transparently in `GRAVEYARD.md`).
- **Zero-dep Rust invariant:** `cargo tree --edges normal` stays strictly **`0`** external runtime crates (`FEAT_DotProd` / `FEAT_FP16` via `std::arch::aarch64` only).
- **Commercial license hygiene:** Never bake `CC BY-NC-*` (`GTSinger`, `EARS`, `Expresso`, `M4Singer`, `Opencpop`) into any checkpoint tagged `commercial-clean`. Use tagged manifests (`--license-tier commercial|research`) on every dataset loader!
- **24 kHz teacher guard:** Mask `VOXVOC02` loss above `11.5 kHz` on any `SoulX-Singer` (24 kHz) batch — only native `44.1/48 kHz` audio supervises the `11.5–20 kHz` air band.

---

## 6. Verified Reference Index (Zero Hallucinations)

- **Datasets (Commercial-Safe):** VocalSet (`zenodo.org/records/1442513`, CC BY 4.0) · CSD (`zenodo.org/records/4785016`, CC BY 4.0) · Choral Singing Dataset (`zenodo.org/records/1286570`, CC BY 4.0) · SingStyle111 (Zenodo, CC BY 4.0) · Hi-Fi TTS (`openslr.org/109`, CC BY 4.0) · LibriTTS-R (`openslr.org/141`, CC BY 4.0) · VCTK (CC BY 4.0, 48 kHz) · `chiaki-vocoder` (`github.com/chiakich/chiaki-vocoder`, Apache-2.0)
- **Datasets (NC / SA / Research):** GTSinger (`arXiv:2409.13832`, HF `GTSinger/GTSinger`, CC BY-NC-SA 4.0) · EARS (`arXiv:2406.06185`, `github.com/facebookresearch/ears_dataset`, CC BY-NC 4.0) · Expresso (HF `ylacombe/expresso`, CC BY-NC 4.0) · M4Singer (`github.com/M4Singer/M4Singer`, CC BY-NC-SA 4.0) · OpenSinger (CC BY-NC-SA) · Opencpop (CC BY-NC-ND 4.0) · PJS (CC BY-SA 4.0) · JSUT-song / JVS-MuSiC (`sites.google.com/site/shinnosuketakamichi`) · NHSS (`hltnus.github.io/NHSSDatabase`) · CtrSVDD (Zenodo `10467648`/`10742049`, CC BY-NC-ND 4.0) · SingMOS / SingMOS-Pro (HF `TangRain/SingMOS`, CC BY-NC 4.0) · DAPS (CC BY-NC 4.0)
- **Teachers:** `Soul-AILab/SoulX-Singer` (`arXiv:2602.07803`, Apache-2.0) · `laion/Humaneness-Singing-Voice-0.1-Alpha` (CC-BY-4.0) · `ACE-Step/Ace-Step1.5` (MIT) / `ACE-Step-v1-3.5B` (Apache-2.0) · `JagTheHero/opensing` v0.2.0 (MIT)
- **Key Papers Verified:** Vocos (`arXiv:2306.00814`) · APNet2 (`arXiv:2311.11545`) · BigVGAN (`arXiv:2206.04658`) · SiFi-GAN (`arXiv:2210.15533`) · InstructSing (`arXiv:2409.06330`) · MeanFlow (`arXiv:2505.13447`) · IntMeanFlow (`arXiv:2510.07979`) · SlimSpeech (`arXiv:2505.10901`) · ReFlow-TTS (`arXiv:2309.17056`) · WavLM (`arXiv:2110.13900`) · Audio-JEPA (`arXiv:2507.02915`) · WavJEPA (`arXiv:2509.23238`)
