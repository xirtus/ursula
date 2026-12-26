# Ursula Cinema Matrix — Ecosystem Map (`ursula-colab-cinema-amok`)

Locked integration map connecting the Colab A100 training pipeline, binary weight contracts, pure-Rust `ursula-engine` CLI/MCP runtime, verification scripts, and standalone HTML review renderer.

> **Scope note:** Derived strictly from `crates/ursula-engine/src/main.rs` (CLI options/subcommands), `python/train_ursula_uni_speech_cuda.py` (`load_ursspk01_bin`, `load_voxspk01_bin`), and `docs/amok/ursula-colab-cinema-amok/AMOK_STATE.md`.

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    subgraph Colab["Colab A100 (ursula-matrix-a100)"]
        F["colab_fetch_cinema_speech.py\n(--profile cinema)"]
        FC["raw_wavs_clean/\n(studio/clean firewall)"]
        FA["raw_wavs_acting/\n(cinema/TV/radio/audiobook)"]
        M["speech_manifest.jsonl"]
        T1["C1: train_ursula_uni_speech_cuda.py\nEcapaTinyTorch (BF16)"]
        T2["C2: VOXVOC03-UNI 48 kHz GAN\n(strictly clean tier)"]
        T3["C3: train_ursula_uni_speech_cuda.py\nVoxSpeechProsodyTorch (BF16)"]
        F --> FC
        F --> FA
        F --> M
        FC --> T1
        FA --> T1
        FC --> T2
        M --> T3
    end

    subgraph Artifacts["Locked Self-Verifying Artifacts (+ .sha256)"]
        B1["ursula_ecapa_tiny.bin\nURSSPK01 (3,269,176 B)"]
        B2["ursula_voxvoc03_uni_48k.bin\nVOXVOC02 (19,904,720 / 21,744,208 B)"]
        B3["ursula_voxspeech_prosody.bin\nVOXSPK01 (5,000,608 B)"]
        R["*_report.json"]
        T1 --> B1
        T2 --> B2
        T3 --> B3
        T1 -.-> R
        T2 -.-> R
        T3 -.-> R
    end

    subgraph Local["Local Zero-Dep Verification & Reporting"]
        V["verify_trained_matrix_local.py\nSHA-256 + sizes + Rust smoke"]
        O["matrix_eval_oracle.py\noracle_matrix_v1.json"]
        RS["ursula-engine (pure Rust)\nvoice_dna / vocos / speech_prosody"]
        H["render_cinema_matrix_report.py\nreview.html (zero CDN)"]
        B1 --> V
        B2 --> V
        B3 --> V
        V --> RS
        RS --> O
        B1 --> H
        B2 --> H
        B3 --> H
        R --> H
        M --> H
        O --> H
    end

    subgraph Downstream["Ecosystem Consumers"]
        OS["OpenSing v1 (.osing / .oscore)"]
        FP["Foreplay NPC Visemes (0..=14)"]
        MCP["MCP stdio server (10 tools)"]
        RS --> OS
        RS --> FP
        RS --> MCP
    end
```

---

## 2. Locked Binary Weight Contracts

All three matrix binaries append a **32-byte raw SHA-256 footer** over the preceding header + tensor payload and pair with an optional `<file>.bin.sha256` sidecar. Every float scalar is checked for finiteness at load time.

### 2.1 `URSSPK01` — Speaker Encoder (`EcapaTinyTorch`)

| Property | Value |
| --- | --- |
| **Python Trainer / Loader** | `python/train_ursula_uni_speech_cuda.py` → `load_ursspk01_bin(bin_path, verify_sidecar=False, device="cpu")` |
| **Rust Runtime Module** | `crates/ursula-engine/src/voice_dna.rs` |
| **Magic / Header** | `b"URSSPK01"`, struct `<8s4I` (**24 bytes**) |
| **Header Fields** | `magic`, `n_mels`, `channels`, `mfa_dim`, `emb_dim` |
| **Default Dimensions** | `(80, 256, 512, 256)` — `ECAPA_SCALE=4`, `ECAPA_DILATIONS=(2, 3, 4)`, `ECAPA_ASP_HIDDEN=128` |
| **Tensor Payload** | `88` FP16 (`<f2`) tensors (`1,634,560` scalars) |
| **Total Exact Size** | `24 + 1,634,560 * 2 + 32` = **`3,269,176` bytes** |
| **Exact Load Order** | `stem` (`weight/bias`), `stem_norm` → `blocks[]` (`pw1`, `norm1`, `branches[]`, `branch_norms[]`, `pw2`, `norm2`, `se1`, `se2`) → `mfa`, `mfa_norm` → `asp_fc1`, `asp_fc2`, `pool_norm`, `proj` |
| **Verification Invariants** | Optional `.sha256` sidecar check; mandatory 32 B SHA-256 footer strip+verify; exact magic; every `<f2` finite; exact EOF (`cur == len(payload)`) |

### 2.2 `VOXSPK01` — Causal Speech Prosody (`VoxSpeechProsodyTorch`)

| Property | Value |
| --- | --- |
| **Python Trainer / Loader** | `python/train_ursula_uni_speech_cuda.py` → `load_voxspk01_bin(bin_path, verify_sidecar=False, device="cpu")` |
| **Rust Runtime Module** | `crates/ursula-engine/src/speech_prosody.rs` |
| **Magic / Header** | `b"VOXSPK01"`, struct `<8s10I` (**48 bytes**) |
| **Header Fields** | `magic`, `vocab_size`, `n_stress`, `n_sentence_kinds`, `emotion_dim`, `speaker_dim`, `dim`, `hidden_dim`, `n_blocks`, `dw_kernel`, `n_mels` |
| **Default Dimensions** | `(42, 4, 6, 8, 256, 256, 768, 6, 7, 80)` — `VOXSPK_DILATIONS=(1, 2, 4, 1, 2, 4)` |
| **Vocab Contract** | `42` tokens matching `crates/ursula-engine/src/g2p.rs::PHONEMES` (39 ARPAbet + `SIL=39`, `SP=40`, `BR=41`) |
| **Causality Contract** | Strictly left-padded dilated depthwise ConvNeXt (`padding=0`, explicit left pad `(kernel_size - 1) * dilation`) → **`causal_leak == 0.0`** across all 5 heads |
| **Tensor Payload** | `15 + 9 * n_blocks` (`69` at `n_blocks=6`) mixed FP16 (`<f2`) + FP32 (`<f4`) tensors |
| **Total Exact Size** | **`5,000,608` bytes** (header 48 B + mixed payload + 32 B SHA-256 footer) |
| **Exact Load Order** | `phoneme_emb.w` (f16), `stress_emb.w` (f16), `sentence_emb.w` (f16), `emotion_proj.w` (f16) / `.b` (f32), `speaker_proj.w` (f16) / `.b` (f32), `in_norm.w/.b` (f32) → `blocks[]` (`dwconv.w` f16 / `.b` f32, `norm.w/.b` f32, `pwconv1.w` f16 / `.b` f32, `pwconv2.w` f16 / `.b` f32, `gamma` f32) → `final_norm.w/.b` (f32), `prosody_head.w` (f16) / `.b` (f32), `mel_head.w` (f16) / `.b` (f32) |
| **Verification Invariants** | Optional `.sha256` sidecar check; mandatory 32 B SHA-256 footer strip+verify; exact magic; every `<f2`/`<f4` finite; exact EOF (`cur == len(payload)`) |

### 2.3 `VOXVOC02` / `VOXVOC03-UNI` — 48 kHz Studio-Glass Clean Vocoder

| Property | Value |
| --- | --- |
| **Rust Runtime Module** | `crates/ursula-engine/src/vocos.rs` |
| **Magic / Header** | `b"VOXVOC01"` or `b"VOXVOC02"`, struct `<8s14I` (**64 bytes**) |
| **Default Exact Sizes** | 80-mel: **`19,904,720` bytes** · 128-mel: **`21,744,208` bytes** |
| **Acoustic Firewall** | Trained **strictly** on `raw_wavs_clean/` (never `raw_wavs_acting/`) |
| **Flag Bits** | `bit 0` `FLAG_CARRIER_COVERAGE_MASK` · `bit 1` `FLAG_NOISE_RESIDUAL_WEIGHT` · `bit 2` `FLAG_LF_CARRIER` · `bit 3` `FLAG_PHASE_MOD_NOISE` · `bit 4` `FLAG_MICRO_JITTER` |

### 2.4 Companion Audio / Identity Constants

- **Sample rate / hop:** `SAMPLE_RATE = 48000`, `HOP_LENGTH = 240` (5.0 ms frame hop), `LOG_CLAMP_MIN = 1e-5`.
- **Excluded substrings during training:** `("-fresh-", "_fresh_", "._", "studio/renders/")`.
- **Receptive field (causal `VOXSPK01` default):** `1 + sum((7 - 1) * d for d in (1, 2, 4, 1, 2, 4))` = `1 + 84` = **`85` frames** (425 ms at 5.0 ms/frame).

---

## 3. Pure-Rust `ursula-engine` CLI Surface

Source: `crates/ursula-engine/src/main.rs` (`print_usage()` + `fn main()` match dispatch).

### 3.1 OpenSing v1 Subcommands (all support `--json`, exit `0` ok / `1` fail)

| Subcommand | Signature & Key Options |
| --- | --- |
| `pack` | `ursula pack <voice-dir> <out.osing> [--json]` — ZIP_STORED verified archive |
| `validate` | `ursula validate <voice.osing> [--json]` — manifest, stats, path safety, `SHA256SUMS.json`, backend layout |
| `unpack` | `ursula unpack <voice.osing> <out-dir> [--json]` — zip-slip safe extraction |
| `render` | `ursula render <song.oscore> --voice <voice.osing> --out <out-dir> [--seed N] [--wav-format pcm16\|pcm24\|f32] [--clean-studio 0..1] [--refine-steps N] [--refine-sigma F] [--json]` |
| `verify` | `ursula verify <song.oscore> <track.wav> [--voice <voice.osing>] [--track <name>] [--preroll-sec F] [--pitch-tol F] [--fmin F --fmax F] [--ref <ref.wav>] [--quality] [--refine-steps N --refine-sigma F] [--json]` |
| `sing-take` | `ursula sing-take <take.npz\|take.npy\|take.json> --voice <voice.osing> --out <out.wav> [--seed N] [--wav-format pcm16\|pcm24\|f32] [--clean-studio F] [--refine-steps N] [--refine-sigma F] [--json]` |

### 3.2 Voice Matrix, Identity, Cinema NPC & Studio Subcommands

| Subcommand | Signature & Key Options | Ecosystem Link |
| --- | --- | --- |
| `presets` | `ursula presets [--file <path>] [--json]` | Default vault: `models/presets/ursula_presets_v1.json` |
| `prompt-to-sliders` | `ursula prompt-to-sliders "<prompt>" [--preset <id>] [--file <path>] [--json]` | Deterministic prompt → clamped slider state |
| `clone-shell` | `ursula clone-shell <ref.wav> --out <out.shell> [--name <label>] [--json]` | Pure-Rust `<15 ms` `URSHELL1` voice/instrument shell |
| `inspect-shell` | `ursula inspect-shell <file.shell> [--json]` | SHA-256 verification & shell inspection |
| `physics-sculpt` | `ursula physics-sculpt <in.wav> <out.wav> [--preset vocal_silk\|operatic_ring\|breathy_intimate\|neutral] [--piriform-db F] [--piriform-hz F] [--lip-air F] [--wav-format FMT] [--json]` | Dang-Honda piriform notch + Levine-Schwinger lip presence |
| `bench` | `ursula bench --flow <vox_flow2.bin> --vocoder <vox_vocoder.bin> [--iters 7] [--warmup 2] [--dur 0.65] [--refine-steps 0] [--double-track] [--physics operatic_ring] [--phrase] [--json]` | `--release` per-stage RTF, min/p50/p99, GFLOP/s |
| `midi-inspect` | `ursula midi-inspect <song.mid> [--json]` | SMF 0/1 parser |
| `svc` | `ursula svc <in.wav> <vox_vocoder.bin> <out.wav> [--pitch-shift ST] [--formant-shift ST] [--carrier default\|flat\|lf\|brass\|bowed\|reed] [--phase-mod-noise] [--physics PRESET] [--shell FILE] [--prompt TEXT] [--seed N] [--wav-format FMT] [--json]` | Zero-sample transfer via `VOXVOC02` |
| `npc` | `ursula npc <flow2.bin> <vocos.bin> <voice> "<script>" <out.wav> [--seed N] [--visemes-out path.json] [--dna path.dna] [--mood tavern] [--bpm 96] [--json]` | `Mode::Speak` default, explicit `♪ sing ♪`, `[sigh]/[laugh]/[whisper]/[shout]`, Foreplay `0..=14` visemes |
| `voice-dna` | `ursula voice-dna <in.wav> <out.dna> [--name label] [--json]` | SHA-256-sealed `URSDNA1` identity binary |
| `causal-npc` | `ursula causal-npc [--wavehax path.mvx1] [--mapper path.mvx1] [--voices 16] [--frames 120] [--out-wav path.wav] [--json]` | Concurrent real-time Causal Wavehax v1.5 (5.0 ms frames) |
| `mcp` / `--mcp` | `ursula mcp` or `ursula --mcp` | Built-in zero-dep JSON-RPC 2.0 MCP stdio server (10 tools) |

### 3.3 Legacy & Parity Verification Subcommands

| Subcommand | Signature & Key Options |
| --- | --- |
| `sing` | `ursula sing <vox_flow.bin> <vox_vocoder.bin> <singer> "<lyrics>" <midi_csv> <out.wav> [OPTIONS]` (auto-routes to `sing-take` when `--voice` is present; supports `--double-track`, `--breath`, `--tension`, `--chest`, `--air`, `--brightness`, `--fry`, `--tempo`, `--lang en\|ja\|sv`, `--clean-studio`, `--refine-steps`, `--refine-sigma`, `--preset`, `--presets-file`, `--prompt`, `--shell`, `--physics`, `--carrier`, `--phase-mod-noise`, `--vowel-xy`, `--vowel-xy-end`, `--pitch-bend`, `--wav-format`, `--phonemes-score`, `--midi`, `--export-mid`) |
| `play-note` | `ursula play-note <vox_flow.bin> <vox_vocoder.bin> <singer> <vowel_ph> <midi> <dur_s> <out.wav> [OPTIONS]` |
| `verify-flow2` | `ursula verify-flow2 <vox_flow2.bin> <frame_feats_f32.bin> <score_f0_f32.bin> <x0_f32.bin> <n_frames> <out_mel_f32.bin> <out_pros_f32.bin> [--refine-steps 8] [--refine-sigma 0.08] [--seed 42] [--frame-major]` |
| `vocode-npy` | `ursula vocode-npy <vox_nsf.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav> [--seed N]` |
| `vocode-vocos` | `ursula vocode-vocos <vox_vocos.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav> [--seed N] [--noise-f32 <noise_f32.bin>]` |

Auto-detection in `main.rs`:
- Acoustic model magic: `VOXFLOW2` or `VOXFLOW1`.
- Vocoder magic: `VOXVOC01`, `VOXVOC02`, or `VOXNSF01` (note: `--carrier`, `--phase-mod-noise`, and `URSLORA1` voice-shell adapters require `VOXVOC01`/`VOXVOC02`, not `VOXNSF01`).

---

## 4. Pipeline & Verification Script Map

| Script | Role | Key Inputs / Outputs |
| --- | --- | --- |
| `scripts/colab_fetch_cinema_speech.py` | S1 two-tier fetch + acoustic firewall | Outputs `raw_wavs_clean/`, `raw_wavs_acting/`, `speech_manifest.jsonl` |
| `python/train_ursula_uni_speech_cuda.py` | S2/S4 CUDA BF16 training + binary export/load | Exports/loads `URSSPK01` (`3,269,176 B`) & `VOXSPK01` (`5,000,608 B`) + `.sha256` |
| `scripts/verify_trained_matrix_local.py` | S5 local binary/SHA-256/size/Rust verifier | Checks `ursula_ecapa_tiny.bin`, `ursula_voxvoc03_uni_48k.bin`, `ursula_voxspeech_prosody.bin`, optional `oracle_matrix_v1.json` |
| `scripts/matrix_eval_oracle.py` | S6 anti-Goodhart perceptual & continuity oracle | Emits `oracle_matrix_v1.json` (`overall_ok`, `summary`, `audio_audits`, `dna_audits`, `dna_pairwise_cosine`, `bench_audit`, `script_checks`, `neural`) |
| `scripts/render_cinema_matrix_report.py` | S6-prep standalone HTML review generator | `--models-dir`, `--fetch-summary`, `--oracle-json`, `--out-html` → dark-glass HTML with zero external CDNs, inline SVG charts, SHA-256 badges, binary size/causality checks, and `<audio>` players for WAVs in `assets/` |

---

## 5. Slice S6-prep Ownership

Files created by S6-prep:
- `docs/amok/ursula-colab-cinema-amok/ECOSYSTEM_MAP.md` (this document)
- `scripts/render_cinema_matrix_report.py` (stdlib-only, verified via `python3 -m py_compile`)

Untouched by S6-prep: `crates/`, `python/`, `models/`, and all sibling scripts.
