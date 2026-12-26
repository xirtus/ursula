# REA Oracle Specification: `ursula-opensing`

> **Incumbent Reference:** `JagTheHero/opensing` v0.2.0 (`6824f53`, `/tmp/opensing-inspect`)
> **Target Engine:** `xirtus/ursula` (`5e62bc1`, `/Users/xmacbookm5/Projects/ursula`, pure zero-dep Rust `733 KB` release binary)
> **Audit Method:** Direct full-source audit of all 11 modules in `src/opensing/`, `tests/test_opensing.py`, `examples/`, `SPEC.md`, and `crates/ursula-engine/src/*.rs` (plus `studio/ursula_server.py`, `models/voices.json`, `models/ursula_flow2_29_report.json`, and `docs/TOP_NOTCH_QUALITY_PLAN.md`).

---

## 1. `.osing` Voicebank Archive Format (`opensing/v1`)

A `.osing` archive is a standard ZIP file containing voice identity, synthesis configuration, model weights/profile, optional pronunciation dictionaries and art, and a strict SHA-256 manifest.

### 1.1 Directory Layout

```text
<voice-id>.osing
├── opensing.json          # Required: identity, languages, range, sweetSpot, modes, license, stats
├── voice.json             # Required: backend selector & backend-specific synthesis config
├── model/                 # Required: backend artifacts
│   ├── variance.onnx      # [neural-onnx] pitch/loudness variance model
│   ├── acoustic.onnx      # [neural-onnx] acoustic mel spectrogram model
│   ├── vocoder.onnx       # [neural-onnx] waveform vocoder model
│   ├── profile.json       # [formant-dsp] built-in formant synth settings
│   ├── acoustic.bin       # [ursula-hnm] native VOXFLOW2 / VOXFLOW1 weights (extension)
│   ├── vocoder.bin        # [ursula-hnm] native VOXVOC01 / VOXNSF01 weights (extension)
│   ├── acoustic_22.bin    # [ursula-hnm optional] non-regressed 22-singer model for IDs 0..=21
│   ├── acoustic_29.bin    # [ursula-hnm optional] 29-singer expansion model for IDs 22..=28
│   └── voices.json        # [ursula-hnm optional] canonical singer roster + MIDI ranges + metrics
├── g2p/                   # Optional: override dictionaries (en.json, ja.json, sv.json)
│   ├── en.json            # lowercase word -> list[str] ARPAbet tokens
│   ├── ja.json            # hiragana word -> list[str] romaji/kana tokens
│   └── sv.json            # [ursula extension] lowercase Swedish word -> list[str] phoneme tokens
├── art/                   # Optional: preview.png, turnaround.png, icon.png
└── SHA256SUMS.json        # Required: lowercase hex SHA-256 of every other member
```

### 1.2 Member Path Safety & Duplicate Rules

Every member path MUST satisfy `_is_safe_relpath(name)`:
1. Non-empty string.
2. Does NOT start with `/`.
3. Does NOT contain `\`.
4. Splitting on `/` yields NO segment equal to `""`, `"."`, or `".."`.
5. No duplicate filenames inside the ZIP central directory (`len(names) == len(set(names))`).

Any violation fails `validate` immediately with exit code `1` before reading member payloads. Implementations MUST also reject zip-slip via symlink/prefix escape when unpacking (`target.resolve()` inside `out_dir.resolve()`), and MUST enforce decompression size limits against zip bombs when inflating `ZIP_DEFLATED` entries.

### 1.3 Compression Policy (`ZIP_STORED` vs `ZIP_DEFLATED`)

| Extension class | Members | ZIP Method | Validation severity if violated |
| --- | --- | --- | --- |
| `BINARY_EXTS` | `.onnx`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.wav`, `.flac`, `.bin`, `.safetensors` | `ZIP_STORED` (`0`) | Warning (`"Binary member <name> should use ZIP_STORED"`) |
| Text / metadata | `.json`, all other extensions | `ZIP_DEFLATED` (`8`) | Accepted (no warning) |

`pack` sorts `all_entries` (all non-checksum members including `opensing.json`) lexicographically by POSIX path before writing them, then appends `SHA256SUMS.json` compressed with `ZIP_DEFLATED`.

### 1.4 `SHA256SUMS.json` Exactness

- Keys MUST equal `sorted(n for n in archive_names if n != "SHA256SUMS.json")` exactly — no missing keys, no extra keys.
- Values MUST be 64-character lowercase hexadecimal SHA-256 digests over the **uncompressed** member bytes.
- `pack` formats `SHA256SUMS.json` with `indent=2`, `sort_keys=True`, trailing `\n` (UTF-8).
- Note: OpenSing `validate` checks `actual == checksums[member]` (exact lowercase equality; uppercase hex fails).

### 1.5 `opensing.json` Schema & `stats` Parity

```json
{
  "format": "opensing/v1",
  "id": "demo",
  "name": "Demo Voice",
  "languages": ["en", "ja"],
  "range": ["G3", "A5"],
  "sweetSpot": ["C4", "F5"],
  "modes": ["bright", "power", "soft", "deadpan"],
  "license": "MIT",
  "backend": "formant-dsp",
  "stats": {
    "files": 3,
    "models": 1,
    "artAssets": 0,
    "languages": 2,
    "modes": 4
  }
}
```

Exact `stats` recomputed by `pack` and strictly verified by `validate`:
- `files`: count of all members **excluding** `SHA256SUMS.json` (i.e., **including** `opensing.json`, `voice.json`, `model/*`, `g2p/*`, `art/*`).
- `models`: count of non-checksum members starting with `"model/"`.
- `artAssets`: count of non-checksum members starting with `"art/"`.
- `languages`: `len(manifest.get("languages") or [])`.
- `modes`: `len(manifest.get("modes") or [])`.

`pack` behavior:
- Forces `manifest["format"] = "opensing/v1"`.
- Recomputes `manifest["stats"]` unconditionally.
- Calls `manifest.setdefault("backend", voice_cfg.get("backend", "formant-dsp"))`.
- Serializes `opensing.json` with `indent=2`, `ensure_ascii=False`, trailing `\n` (UTF-8) before hashing into `SHA256SUMS.json`.

Validation requirements:
- `manifest["format"] == "opensing/v1"`.
- `manifest["stats"] == expected_stats`.
- `range` (optional for `validate`, used by `verify`): 2-element list of pitch names `["<low>", "<high>"]`, e.g. `["G3", "A5"]`.
- `sweetSpot`: optional 2-element pitch list returned in `validate --json`.

### 1.6 `voice.json` Fields & Backend Layouts

#### A. `"formant-dsp"` Backend
- Required file: `model/profile.json`.
- `voice.json`:
  ```json
  {
    "backend": "formant-dsp",
    "sampleRate": 48000,
    "phonemesets": {"en": "arpabet", "ja": "romaji_kana"}
  }
  ```
- `model/profile.json`:
  ```json
  {"formantScale": 1.05}
  ```
  Default `formantScale` in `synth_dsp.py` if omitted: `1.04` (`examples/demo-voice` uses `1.05`, `test_opensing.py` uses `1.06`).
- `sampleRate` defaults to `48000` in `render.py` if omitted.

#### B. `"neural-onnx"` Backend
- Required files: `model/variance.onnx`, `model/acoustic.onnx`, `model/vocoder.onnx`.
- `voice.json` required fields:
  - `backend`: `"neural-onnx"`
  - `sampleRate`: integer Hz (Vela-01: `44100`)
  - `hopSize`: integer samples/frame (Vela-01: `512`)
  - `numMels`: integer mel bins (Vela-01: `128`)
  - `f0CenterHz`: float (Vela-01: `300.0`)
  - `f0Log2Scale`: float (Vela-01: `1.5`)
  - `modes`: map of mode name -> int ID (e.g. `{"bright": 0, "soft": 1, "power": 2, "deadpan": 0}`)
  - `phonemeMap`: map of token -> int ID (`SP`, `AP`, stress-stripped uppercase ARPAbet, `ja_<romaji>`)
  - `articulation`: table described in §1.7 (missing raises `ValueError: "voice.json has no articulation table: this voicebank predates OpenSing 0.2"`)
- Model I/O contracts (`T` dynamic; IDs `int64`, others `float32`):
  - `variance.onnx`:
    - Inputs: `ph_ids [1, T]`, `score_feats [1, 9, T]`, `mode_id [1]`, `noise [1, 3, T]`
    - Output: `[1, 2, T]` (`[0]` = pitch delta in semitones, `[1]` = loudness `0..1` representing 60 dB range)
    - Chunking: `longest=360` frames, `12`-frame padding context each side (`s = max(0, a-12)`, `e = min(frames, b+12)`).
  - `acoustic.onnx`:
    - Inputs: `ph_ids [1, T]`, `log_f0_norm [1, T]`, `uv [1, T]` (all `1.0`), `energy [1, T]`, `ph_rel_pos [1, T]`, `mode_id [1]`, `noise [1, numMels, T]`
    - Output: `[1, numMels, T]`
    - Chunking: `SONG_FRAMES=440`, `WINDOW=472` (`SONG_FRAMES + 32`), `BLEND=6` linear cross-fade tail.
    - `log_f0_norm = (log2(clip(f0_hz, 50.0, 1400.0)) - log2(f0CenterHz)) / f0Log2Scale`.
  - `vocoder.onnx`:
    - Input: `mel [1, numMels, T]`
    - Output: `[1, 1, hopSize * T]` (or reshaped flat `hopSize * T` samples).
    - Chunking: `SONG_FRAMES=440`, `32`-frame padding context each side.
- Pitch post-processing in `OnnxNeuralBackend`:
  - `voiced` = `is_vowel(p)` or `p in VOICED_EN` (`B, D, DH, G, JH, L, M, N, NG, R, V, W, Y, Z, ZH`) or `p in VOICED_JA` (`ja_{b,d,g,j,z,m,n,r,w,y,v}`).
  - Linearly interpolate predicted delta `out[0]` across unvoiced frames.
  - `hold_tune`: for each `(a, b, midi)` span where `>= 6` vowel frames exist, compute `off = median(semis[a + n//4 : a + n - n//4]) - midi`. If `|off| > TUNE_SLACK (0.25 st)`, subtract `(off - copysign(0.25, off)) * (0.5 - 0.5 * cos(pi * ramp))` where `ramp = clip(min(idx, rev_idx) / (n / 4), 0, 1)`.
  - Apply explicit score note requests via `apply_note_requests`.
  - Loudness smoothing: 15-tap normalized Hanning (`np.hanning(17)[1:-1]`).
  - Gain ramp: 31-tap boxcar over `note.gain_db / 60.0`; `energy = clip(loudness + convolved_gain, 0.0, 1.0)`.
  - Final peak normalization: if `peak > 1e-6`, scale to `0.794` (-2.0 dBFS).

#### C. `"ursula-hnm"` Backend (First-Class Native Pure-Rust Extension)

Maps Ursula's native zero-dependency `.bin` models directly into `.osing` without ONNX Runtime:

- Required files: `model/acoustic.bin` (`VOXFLOW2` or `VOXFLOW1`) and `model/vocoder.bin` (`VOXVOC01` or `VOXNSF01`).
- Optional files: `model/voices.json`, `model/acoustic_22.bin`, `model/acoustic_29.bin`, `model/retro/flow.bin`, `model/retro/vocoder.bin`.
- Compression: ALL `.bin` files MUST use `ZIP_STORED` (already in `BINARY_EXTS` — zero-copy mmap-ready!).
- Exact binary header layouts verified in `crates/ursula-engine/src/`:
  - `VOXFLOW2` (64 bytes, `<8s14I`): `magic="VOXFLOW2"`, `n_singers` (`22` or `29`), `n_phonemes=42`, `singer_dim=32`, `ph_dim=32`, `d_model=256`, `n_heads=4`, `ff_dim=768`, `conv_k=15`, `n_layers=6`, `ref_ch=192`, `ref_blocks=4`, `n_mels=80`, `sample_rate=48000`, `hop_length=240`.
    - Measured model files: `ursula_flow2_22.bin` (`12,501,424` bytes), `ursula_flow2_29.bin` (`12,501,872` bytes).
  - `VOXFLOW1` (48 bytes, `<8s10I`): `magic="VOXFLOW1"`, `n_singers`, `n_phonemes=42`, `cond_dim=64`, `pros_ch=64`, `mel_ch=128`, `n_mels=80`, `pros_blocks=4`, `mel_blocks=6`, `sample_rate=48000`, `hop_length=240`.
    - Measured retro file: `models/retro_vocalizer/vox_flow_human.bin` (`1.2 MB`).
  - `VOXVOC01` (64 bytes, `<8s14I`): `magic="VOXVOC01"`, `n_mels=80`, `dim=384`, `hidden_dim=1152`, `n_blocks=10`, `dw_kernel=7`, `embed_kernel=7`, `n_fft=1024`, `hop_length=240`, `sample_rate=48000`, `n_harmonics=16` (upgradeable via header field!), `in_channels=82`, `head_out_dim=2052`, `flags=0`, `reserved=0`.
    - Measured file: `ursula_vocos_48k.bin` (`19,904,720` bytes).
  - `VOXNSF01` (80 bytes, `<8s5I4I4I2I3I`): `magic="VOXNSF01"`, `n_mels=80`, `ch_init=128`, `n_harmonics=8`, `sample_rate=48000`, `hop_length=240`, `upsample_rates=[5,4,4,3]`, `upsample_kernels=[10,8,8,6]`, `mrf_kernels=[3,7]`, `mrf_dilations=[1,3,5]`.
    - Measured retro file: `models/retro_vocalizer/vox_nsf_human.bin` (`1.0 MB`).
- Proposed `voice.json` for `"ursula-hnm"`:
  ```json
  {
    "backend": "ursula-hnm",
    "sampleRate": 48000,
    "hopSize": 240,
    "numMels": 80,
    "phonemeCount": 42,
    "singerId": 0,
    "singerSlug": "chiffon",
    "recommendedCleanStudio": 1.0,
    "recommendedRefineSteps": 0,
    "recommendedRefineSigma": 0.08,
    "routing": {
      "model22": "model/acoustic_22.bin",
      "model29": "model/acoustic_29.bin",
      "singers22Range": [0, 21],
      "singers29Range": [22, 28],
      "defaultRule": "use_22_for_base_voices"
    },
    "modes": {"bright": 0, "soft": 1, "power": 2, "deadpan": 3},
    "articulation": { ... }
  }
  ```
- **Phoneme Bridge (OpenSing → Ursula 42-phoneme IDs):**
  - OpenSing `SP` → Ursula `sil` (`0`), `AP` → `br` (`1`).
  - OpenSing uppercase ARPAbet (stress stripped) → lowercase Ursula symbol (`AA`→`aa`, `IH`→`ih`, ..., `ZH`→`zh`; `H`→`hh`).
  - Missing in OpenSing ARPAbet: Ursula adds `ax` (`17`, reduced schwa).
  - Japanese `ja_*` tokens: approximate via closest Ursula phoneme table (e.g., `ja_a`→`aa`, `ja_i`→`iy`, `ja_u`→`uw`, `ja_e`→`eh`, `ja_o`→`ow`, `ja_N`→`n`, `ja_r`→`r`/`l`, `ja_ts`→`t s`, `ja_j`→`jh`, `ja_h`→`hh`, `ja_cl`→geminate duration hold, not emitted) until a native JP model is trained.
  - Swedish (`sv`): map via `SWEDISH_WORD_MAP` (harvested from `studio/ursula_server.py`) + Swedish grapheme rules directly onto the 42-phoneme set (`custom_weekend` ID `27`, `custom_snalla` ID `28`).
- **Model Pair Compatibility Guard** (from `ursula-engine/src/main.rs::validate_model_pair`):
  - `singer_id < acoustic.n_singers()`
  - `acoustic.sample_rate == vocoder.sample_rate`
  - `acoustic.hop_length == vocoder.hop_length`
  - `acoustic.n_mels == vocoder.n_mels`
- **Backend Dispatch:** Validate accepts `"formant-dsp"`, `"neural-onnx"`, and `"ursula-hnm"`. Unsupported backends return `ok: false` with `"Unknown backend: <name>"`. When Ursula renders a `"neural-onnx"` archive without an ONNX plugin, it returns a clear structured error rather than panicking or pulling `onnxruntime`.

### 1.7 `articulation` Timing Formula & Timeline Algorithm

`articulation` in `voice.json`:
```json
{
  "refFrames": 38.0,
  "speedExponent": 0.57,
  "pair": -0.31,
  "cluster": -0.63,
  "last": 0.17,
  "joined": {"S": 21.0, "T": 9.0, ...},
  "initial": {"S": 18.0, ...},
  "final": {"T": 4.0, ...}
}
```

Exact formulas (`opensing/timeline.py`):
- **Constants:**
  - `SILENCE = "SP"`, `BREATH = "AP"`
  - `REST_SEC = 0.16` (gap >= `0.16` s ends the phrase; shorter is sung joined)
  - `BREATH_SEC = 0.28` (rest room > `0.28` s inserts a breath)
  - `BREATH_FRAMES = 16`
  - `GEMINATE_FRAMES = 8.0`
  - `CONTINUE_LYRICS = {"-", "+", "—", "ー"}`
  - `GLIDE = hanning(15)[1:-1] / sum(hanning(15)[1:-1])` (13-tap pitch glide)
- **Speed factor:**
  ```text
  speed(vowel_gap) = (min(vowel_gap, refFrames) / refFrames) ** speedExponent
  ```
- **Joined consonant group** (`group` between two vowels separated by `vowel_gap` frames):
  ```text
  shrink = 0.0 if len(group) < 2 else (pair if len(group) == 2 else cluster)
  length[i] = joined.get(p_i, 11.0) * speed(vowel_gap) * exp(shrink)
  if len(group) > 1:
      length[-1] *= exp(last)
  ```
- **Edge consonant group** (`where` is `"initial"` after rest or `"final"` before rest):
  ```text
  length[i] = cfg[where].get(p_i, joined.get(p_i, 9.0))
  ```
- **Fitting (`_fit(lengths, room)`):**
  - `room = max(room, 0)`
  - `drop = max(0, len(lengths) - room)` — drops earliest consonants first so those closest to the vowel survive!
  - `kept = lengths[drop:]`
  - `scale = min(1.0, room / max(sum(kept), 1e-6))`
  - `out = [max(1, round(x * scale)) for x in kept]`
  - While `sum(out) > room`: decrement the current maximum element by 1.
  - Return `[0] * drop + out`.
- **Syllable placement (`plan_timeline`):**
  - Beat to frame: `round((lead_sec + beat * (60.0 / bpm)) / frame_sec)`.
  - Each syllable ends at `max(start + 3, frame_of(start_beat + duration))`; overlapping previous syllable is trimmed to `start`.
  - Total frames: `syl[-1].end + round(tail_sec / frame_sec)` (`tail_sec = 0.6`).
  - Vowel starts **on the written beat**; initial onset consonants fit in `s.start - sung_to - 2` frames before it.
  - Breath frames placed immediately before initial onset: `min(BREATH_FRAMES, room - 6)` when `room * frame_sec > BREATH_SEC`.
  - Joined gap (`nxt` exists and `(nxt.start - s.end) * frame_sec < REST_SEC`):
    - `group = s.coda + nxt.onset`, `gap = (nxt.start - s.start) / n_vowels`.
    - Add `nxt.hold * (speed(gap) if nxt.hold <= GEMINATE_FRAMES else 1.0)` to `want[len(s.coda)]` if `nxt.onset` is non-empty.
    - Fit into `int(0.66 * gap)`.
  - Phrase-final gap:
    - `group = s.coda`, fit into `int(0.5 * (s.end - s.start) / n_vowels) + 4`.
    - `spare = nxt.start - s.end - 4 if nxt else 99`.
    - `vowel_end = max(s.start + 3, s.end - sum(lengths) + min(spare, sum(lengths) // 2))`.
  - Core splitting (`_split_core`): inner consonants fit into `int(0.5 * (end - start))`; remaining frames split evenly across vowels via rounded `linspace`.
  - Invariant verified by tests: **zero gaps and zero overlaps** across `line.phonemes`, ending exactly at `line.frames`.
- **Note for `ursula-hnm` frame rate & `articulationMs` precedence:** At 48 kHz / 240 hop (`frame_sec = 0.005` s = 200 Hz vs Vela's 44.1 kHz / 512 hop = `0.01161` s = 86.13 Hz), `articulationMs` (millisecond-denominated table) **MUST take precedence** over frame-denominated `articulation`. When falling back to frame-denominated `articulation`, require `refSampleRate` and `refHopSize` if present — defaulting to `44100` / `512` per OpenSing v0.2.0 — and scale frame-denominated fields (`BREATH_FRAMES`, `GEMINATE_FRAMES`, `refFrames`, `joined`/`initial`/`final`) by `(refHopSize / refSampleRate) / frame_sec_target` (`≈ 2.322x` for 44.1k/512 → 48k/240).

### 1.8 `score_features` Exact 9-Channel Tensor

Computed per frame `[9, T]` (`float32`), plus smoothed melody `base [T]` (`float64`):
- `sung`: boolean mask (`ph_id not in {SP, AP}`).
- `step [T]`: written MIDI contour (after a rest, new pitch starts at the syllable's initial consonants).
- `base [T]`: `convolve(pad(step, 6, mode="edge"), GLIDE, mode="valid")`.
- Channels:
  - `out[0]`: `rel_pos` (`0..1` linear position within current phoneme run; `0.5` if length 1).
  - `out[1]`: `((base - 69.0) / 12.0 + log2(440.0 / 300.0)) / 1.5`.
  - `out[2]`: `(step - base) / 2.0`.
  - `out[3]`: note-local relative position `linspace(0, 1, b-a)` (`0.5` if length 1).
  - `out[4]`: `log(min(4.0, max(0.04, (b - a) * frame_sec)))` (default `log(0.15)` outside notes).
  - `out[5]`: incoming interval `clip((midi - prev_midi) / 12.0, -1.0, 1.0)` (`0` on phrase-initial note).
  - `out[6]`: outgoing interval `clip((next_midi - midi) / 12.0, -1.0, 1.0)` (`0` on phrase-final note).
  - `out[7]`: `exp(-t / 0.5)` from phrase start (`0` outside phrases).
  - `out[8]`: `exp(-(T_phrase - t) / 0.5)` to phrase end (`0` outside phrases).

---

## 2. `.oscore` Song Format (`opensing/score/v1`)

Accepted as YAML (any non-`.json` extension) or JSON (`.json` extension).

### 2.1 Top-Level Fields & Defaults

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `format` | string | `"opensing/score/v1"` | Must equal `"opensing/score/v1"` else error |
| `title` | string | `"Untitled"` | Human-readable metadata |
| `bpm` | float | `120.0` | Must be `> 0` else error |
| `time_signature` | string | `"4/4"` | `"num/den"`, used for `beats_per_bar` |
| `key` | string | `"C"` | Human metadata; not used during synthesis |
| `voice` | string | `""` | Human metadata; CLI selects voice via `--voice` |
| `defaults` | object | see below | Merged over built-in defaults |
| `tracks` | list | `[]` | List of track definitions |

Built-in `defaults`:
```json
{
  "mode": "bright",
  "vibrato": 0.45,
  "breathiness": 0.15,
  "tension": 0.15,
  "gender": 0.0,
  "auto_pitch": true
}
```

### 2.2 Phrases, Notes & Timing Math

Each track has either `phrases` OR `derive_from`:

```yaml
- name: lead
  phrases:
    - bar: 1                 # 1-indexed integer (required)
      lang: en               # optional, default "en", lowercased
      mode: bright           # optional, default defaults.mode
      notes:
        # Tuple form: [beat, dur, pitch, lyric, {attrs}?]
        - [0.0, 0.5, "A4", "mid"]
        - [0.5, 1.0, "C5", "night", {vibrato: 0.6, flip: false}]
        # Dict form:
        - beat: 1.5
          dur: 0.5
          pitch: "D5"
          lyric: "-"
          phonemes: "K AO F"  # optional string (whitespace-split) or list[str]
```

Exact timing math:
- `beats_per_bar = float(num) * (4.0 / float(den))` (in quarter-note units for ALL time signatures!)
- `start_beat = (bar - 1) * beats_per_bar + beat`
  - Verified oracle cases (bar 2, beat 1): `4/4` → `5.0`, `3/4` → `4.0`, `6/8` → `4.0`.
- Notes within each track are sorted by `(bar, beat)`.
- Pitch parsing regex: `^([A-Ga-g])([#b]?)(-?\d)$` (`SEMITONES = {C:0, D:2, E:4, F:5, G:7, A:9, B:11}`, `#`=+1, `b`=-1):
  - `midi = (int(octave) + 1) * 12 + semi` (e.g. `A4` = `69`, `C4` = `60`, `G3` = `55`, `A5` = `81`, `Bb3` = `58`, `F#5` = `78`).
  - `midi_to_hz(m) = 440.0 * 2.0 ** ((m - 69.0) / 12.0)`.
  - `hz_to_midi(hz) = 69.0 + 12.0 * log2(hz / 440.0)` (`0.0` if `hz <= 0`).
- **Preroll:** `PREROLL_SEC = 1.0` seconds before beat 0 on EVERY rendered stem and `mix.wav`. Beat 0 starts exactly at sample `round(1.0 * sample_rate)`.
- **Tail:** Neural backend adds `tail_sec = 0.6`; DSP backend adds `+0.45` s after the last note end.

### 2.3 Derived Tracks (`derive_from`)

| Field | Type | Default | Behavior |
| --- | --- | --- | --- |
| `derive_from` | string \| null | `null` | Source track name; missing target MUST fail with error |
| `detune_cents` | float | `0.0` | Added to F0 (`semis + detune_cents / 100.0`) |
| `delay_ms` | float | `0.0` | Prepends `round(delay_ms * 0.001 * sr)` zero samples if `> 0` |
| `gender_offset` | float | `0.0` | Formant shift (`2 ** (-0.35 * gender)` in DSP) |
| `transpose` | int | `0` | Semitones added to MIDI pitch |
| `pan` | float | `0.0` | Clamped `[-1.0, 1.0]`, equal-power law `angle = (pan + 1) * pi / 4` (`L=cos`, `R=sin`) |
| `gain_db` | float | `0.0` | Linear gain `10 ** (gain_db / 20.0)` |

Mix normalization: if `peak(mix) > 0.92`, scale `mix` by `0.89 / peak`.

### 2.4 Note Options & Backend Parity Matrix

| Option | Type | DSP Backend | OpenSing ONNX | Ursula HNM (`VOXFLOW2`) |
| --- | --- | --- | --- | --- |
| `vibrato` | float \| null | Yes (`defaults.vibrato` = 0.45) | Yes (`None`=natural, `0`=straight, `>0`=depth) | Map to F0 modulation post-prosody |
| `scoop` | bool \| null | Yes (auto on phrase-start/leap>2) | Yes (`true` = `-0.8 st` quadratic slide) | Map to F0 curve |
| `flip` | bool | Yes (`+190 cents` tail flick) | Yes (`+1.9 st` tail flick) | Map to F0 curve |
| `gain_db` | float | Yes (linear dB) | Yes (`gain_db / 60.0` energy shift) | Yes (mel/gain scaling) |
| `lang` | string | Yes (`en`, `ja`) | Yes (`en`, `ja`) | Yes (`en`, `sv`, `ja` bridge) |
| `mode` | string | Yes (`bright`, `soft`, `power`, `deadpan`) | Yes (mode ID; `deadpan`=exact pitch) | Yes (`deadpan`=exact pitch, style presets) |
| `phonemes` | str \| list | Yes (override G2P) | Yes (override G2P) | Yes (override G2P, 42-ph bridge) |
| `breathiness` | float \| null | Yes (aspiration noise gain) | Ignored | **Native** (`Flow2Params::breath` in `[0, 1]`) |
| `tension` | float \| null | Yes (harmonic tilt) | Ignored | **Native** (`Flow2Params::tension` in `[-1, 1]`) |
| `gender` | float \| null | Yes (formant scale) | Ignored | Future (formant/pitch warp) |

### 2.5 Special Lyric & Phoneme Rules

- **Continuation:** Lyrics in `{"-", "+", "—", "ー"}` (when no `phonemes` override is given and a previous syllable exists) extend the previous syllable's vowel across the new pitch and note span.
- **Japanese (`lang: "ja"`):**
  - Katakana `U+30A1..=U+30F6` converted to Hiragana (`code - 0x60`).
  - Digraphs (`きゃ`, `しゃ`, `ちゃ`, `ふぁ`, `てぃ`, `ゔぁ`, etc.) matched before monographs.
  - Small tsu `っ` (`ja_cl`): NOT emitted as a phoneme; sets `hold = GEMINATE_FRAMES (8.0)` on the next syllable's first onset consonant (or `0.8 * (end - start)` when `っ` is on its own note).
  - Long vowels: adjacent `("ja_o", "ja_u")` collapse to `("ja_o", "ja_o")`; `("ja_e", "ja_i")` collapse to `("ja_e", "ja_e")`.
  - Particle は pronounced "wa": authors write `"わ"` (spec explicitly does NOT auto-rewrite は to わ).
  - Kanji is NOT supported/transliterated.
  - Long dash `ー`: maps to `[]` in `KANA_MONO` and is also in `CONTINUE_LYRICS`.
- **English (`lang: "en"`):**
  - Strip non-`[a-zA-Z']`, lowercase.
  - Lookup priority: `g2p/en.json` custom dict → built-in lexicon → (OpenSing: `cmudict`, **excluded in Ursula due to GPL-3.0-or-later!**) → digraph/letter-to-sound rules (skips trailing silent `e` for words with length > 2).

---

## 3. CLI Surface, `--json` Schemas & Exit Codes

### 3.1 OpenSing v0.2.0 CLI (`opensing`)

All commands accept `--json`, print JSON on stdout when `--json` is set, emit `{"ok": false, "error": "..."}` on handled errors (`OSError`, `ValueError`, `TypeError`, `RuntimeError`), and exit `0` if `res.get("ok", False)` is true else `1`.

| Command | Syntax | `--json` Success Schema |
| --- | --- | --- |
| `pack` | `opensing pack <src_dir> <out_archive> [--json]` | `{"ok": true, "path": str, "files": int, "stats": {...}}` |
| `unpack` | `opensing unpack <archive> <out_dir> [--json]` | `{"ok": true, "path": str, "files": int}` |
| `validate` | `opensing validate <archive> [--json]` | `{"ok": bool, "id": str, "name": str, "backend": str, "languages": [...], "modes": [...], "range": [str,str], "sweetSpot": [str,str], "stats": {...}, "errors": [...], "warnings": [...]}` |
| `render` | `opensing render <score> --voice <osing> --out <dir> [--seed 42] [--json]` | `{"ok": true, "voice": str, "backend": str, "sample_rate": int, "preroll_sec": 1.0, "stems": [{"track": str, "file": str, "notes": int, "duration_sec": float}], "mix": str\|null}` |
| `verify` | `opensing verify <score> <wav> [--track lead] [--voice <osing>] [--pitch-tol 45.0] [--json]` | See §4.2 |
| `sing` | `opensing sing <take.npz> --voice <osing> --out <wav> [--seed 42] [--json]` | `{"ok": true, "voice": str, "file": str, "duration_sec": float}` |

Note: `opensing sing` accepts `.npz` (`ph_ids`, `semis`, `loud`, `mode` arrays, frame 0 = sample 0, no preroll). In OpenSing, `sing` rejects non-`neural-onnx` banks. For Ursula, `sing` should retain backward compatibility with Ursula's existing positional form (see §3.2) and support `.osing` / raw take input unambiguously!

### 3.2 Existing Ursula CLI (`ursula`)

Current subcommands in `crates/ursula-engine/src/main.rs` (exit `0` ok, `1` error on stderr):

| Subcommand | Exact Syntax | Flags & Defaults |
| --- | --- | --- |
| `sing` | `ursula sing <flow.bin> <vocoder.bin> <singer> "<lyrics>" <midi_csv> <out.wav>` or `... <singer> <out.wav> --phonemes-score "<lines>"` | `--seed 42`, `--double-track`, `--breath 0.2`, `--tension 0.0`, `--tempo 100.0`, `--clean-studio 1.0`, `--refine-steps 8`, `--refine-sigma 0.08`, `--phonemes-score` |
| `play-note` | `ursula play-note <flow.bin> <vocoder.bin> <singer> <vowel_ph> <midi> <dur_s> <out.wav>` | `--seed 42`, `--double-track`, `--breath 0.15`, `--tension 0.0`, `--clean-studio 1.0`, `--refine-steps 8`, `--refine-sigma 0.08` |
| `verify-flow2` | `ursula verify-flow2 <flow2.bin> <frame_feats_f32.bin> <score_f0_f32.bin> <x0_f32.bin> <n_frames> <out_mel.bin> <out_pros.bin>` | `--refine-steps 8`, `--refine-sigma 0.08`, `--seed 42`, `--frame-major` |
| `vocode-npy` | `ursula vocode-npy <nsf.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav>` | `--seed 12345` |
| `vocode-vocos` | `ursula vocode-vocos <vocos.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav>` | `--seed 12345`, `--noise-f32 <path>` |

> **Caught Spec Discrepancy (Ursula `main.rs`):** `print_usage()` states `--refine-sigma F (default: 0.20)` in `sing` and `verify-flow2`, AND `Flow2Params::default()` doc comment says `(default 0.20)`, but the **actual runtime default** in `cmd_sing`, `cmd_play_note`, `cmd_verify_flow2`, and `Flow2Params::default()` is **`0.08`**. Fix doc/code alignment!

### 3.3 Unified Future Ursula CLI Routing (`sing` vs `sing-take`)

All existing 5 subcommands MUST remain intact. New OpenSing-compatible subcommands (`pack`, `unpack`, `validate`, `render`, `verify`, `sing-take`) accept `--json` and obey exit code `0`/`1`.

- **Canonical take-render subcommand:** `ursula sing-take <take.npz|take.json> --voice <v.osing> --out <out.wav> [--seed 42] [--json]` is the **unambiguous canonical** subcommand for OpenSing-style frame-take synthesis.
- **OpenSing-compat flag-based dispatch on `sing`:** When `ursula sing` is invoked with `--voice` AND a `.npz`/`.npy`/`.json` take path as the first positional argument, dispatch to `sing-take` (`opensing sing <take.npz> --voice <v.osing> --out <out.wav>` parity). Otherwise keep legacy positional dispatch `ursula sing <flow.bin> <vocoder.bin> ...` unchanged with zero breakage.

---

## 4. `verify` Checks, Thresholds & Ursula Phase 0 Quality Metrics

### 4.1 OpenSing `verify` Algorithm & Thresholds

1. Load `.oscore`, locate `track` (default `"lead"`). Error if missing.
2. Read WAV, average channels to mono (`always_2d=True`).
3. Global loudness:
   - `peak_dbfs = 20 * log10(max(max(|mono|), 1e-12))`
   - `rms_dbfs = 20 * log10(max(sqrt(mean(mono^2)), 1e-12))`
4. Optional `--voice <osing>`:
   - Read `opensing.json["range"]` → `[range_min_midi, range_max_midi]`.
   - If `voice.json` contains `articulation`, plan the timeline to locate each note's **longest overlapping vowel span** `(s_sec, e_sec)`.
5. Per note:
   - Span defaults to `(PREROLL_SEC + start_beat * sec_per_beat, + duration * sec_per_beat)` if no `articulation`.
   - Measure middle 50%: `[s_sec + 0.25*(e-s), s_sec + 0.75*(e-s)]`.
   - `seg_db = 20 * log10(max(rms(seg), 1e-12))`.
   - Autocorrelation F0 (`_estimate_f0_autocorr`):
     - `len(seg) >= 256`, `fmin = 110.0 Hz`, `fmax = 1100.0 Hz`, zero-mean, `energy >= 1e-7`.
     - Zero-padded FFT autocorrelation normalized by `acf[0] + 1e-12`.
     - Peak region `[max(1, int(sr/fmax)), min(n-1, int(sr/fmin))]`; peak MUST be `>= 0.35`, else `None`.
     - Parabolic interpolation on `(y0, y1, y2)` around `lag`.
     - `cents_err = round((hz_to_midi(f0_hz) - note.midi) * 100.0, 1)`.
6. Exact issue codes & thresholds:

| Issue Code | Condition | Scope |
| --- | --- | --- |
| `silent_or_dropped` | `seg_db < -48.0` dBFS | per note |
| `pitch_error_{err:+.0f}_cents` | `cents_err is not None and abs(cents_err) > pitch_tol_cents` (default `45.0`) | per note |
| `below_voicebank_range` | `range_min_midi is not None and note.midi < range_min_midi` | per note |
| `above_voicebank_range` | `range_max_midi is not None and note.midi > range_max_midi` | per note |
| `clipping_risk` | `peak_dbfs > -0.3` dBFS | global (`note_index: null`) |

### 4.2 `verify --json` Schema

```json
{
  "ok": true,
  "track": "lead",
  "sample_rate": 48000,
  "duration_sec": 5.45,
  "peak_dbfs": -3.12,
  "rms_dbfs": -16.45,
  "notes_checked": 7,
  "mean_abs_pitch_error_cents": 8.4,
  "issue_count": 0,
  "issues": [],
  "notes": [
    {
      "index": 0,
      "bar": 1,
      "beat": 0.0,
      "lyric": "mid",
      "target_pitch": "A4",
      "measured_f0_hz": 440.12,
      "cents_error": 0.5,
      "rms_dbfs": -14.2,
      "issues": []
    }
  ]
}
```

### 4.3 Ursula Phase 0 Quality Metrics Extension (from `TOP_NOTCH_QUALITY_PLAN.md`)

In addition to OpenSing's note-level checks, Ursula's extended quality gate (`--quality` / oracle suite) MUST measure and report:

| Metric | Definition / Target | Known Baseline Finding |
| --- | --- | --- |
| Sample rate & bit depth | `48000` Hz, `pcm_s16le` (or `24`/`f32` opt-in) | Already satisfied in `wav.rs` |
| Peak / RMS dBFS | No clipping (`peak_dbfs <= -0.3`), sane vocal level | Gate enforced |
| Zero-Crossing Rate (ZCR Hz) | `0.5 * sr * count(sign changes) / (N - 1)` | Ref Synth copy-synth currently **2.6–3.1x** reference (`chiffon`: 1257→3854, `flannel`: 1564→3986, `organdy`: 2134→4323 Hz) |
| ZCR Ratio vs Reference | `zcr_test / max(zcr_ref, 1.0)` (target `~0.85–1.15`) | Flags phase-vocoded/noisy HF timbre |
| HNR by Band (dB) | Autocorrelation peak ratio `10*log10(r_max / (1 - r_max))` in voiced frames per band | Controlled probe: Alto refine 0→8 dropped HNR `19.5 → 17.8 dB`, Chiffon `19.5 → 15.3 dB` |
| Spectral Tilt (dB/oct) | Linear regression slope of log-band energy vs `log2(center_hz)` | Captures thin/bright vs warm balance |
| 7-Band Relative Energy (dB) | `<200`, `200-1k`, `1-3k`, `3-6k`, `6-10k`, `10-16k`, `>16k` Hz relative to total | Chiffon MIDI 64: `<200 Hz` `-51.2 dB`, `6-10 kHz` `-26.4 dB` (vs Alto `-31.3` / `-37.9 dB`) |
| 22 vs 29 Model Routing | Singers `0..=21` → `ursula_flow2_22.bin`; `22..=28` → `ursula_flow2_29.bin` (unless explicit override) | Prevents measured base-22 regression (`base_mel_l1`: `0.7498→0.7638`, `mel_l1_e2e`: `0.8437→0.8816`, `hf_mel_l1`: `0.7432→0.7748`, `f0_cents_mae`: `44.88→45.34`, `uv_acc`: `96.49→96.27%`) |
| `refine_steps` / `refine_sigma` Metadata | Report exact values used in JSON/oracle output; reconcile Studio default `0` vs CLI default `8` | Avoids silent mismatch across Studio & CLI |

---

## 5. Edge Cases, Malformed Inputs, Determinism & UX Wins

### 5.1 Edge Cases & Bugs Found in Reference OpenSing v0.2.0

1. **`cli.py` misses `json.JSONDecodeError` (Wait: subclass of `ValueError` in Py3 — OK) and `yaml.YAMLError` (NOT caught by `(OSError, ValueError, TypeError, RuntimeError)`)** — malformed YAML crashes with raw traceback instead of `{"ok": false, "error": ...}`. Ursula MUST return clean JSON error + exit 1.
2. **Empty `track.notes` crashes `plan_timeline`** at `syl[-1].end` (`IndexError`) — guard with explicit empty-track return or silence buffer.
3. **`derive_from` chaining / cycles**: OpenSing resolves `by_name[t.derive_from]` directly without handling derived-from-derived or detecting cycles. Reject missing targets and cycles explicitly.
4. **`verify.py` fails to apply `transpose`/`detune_cents`/`delay_ms` on derived tracks** when passed `--track double_l` or `--track harmony`. Ursula should account for `transpose`/`delay_ms` when verifying a derived track.
5. **Bass pitch floor in `verify.py`:** `_estimate_f0_autocorr` hardcodes `fmin = 110.0 Hz` (`A2`), which misses baritone/bass voices (`custom_anyone` goes down to MIDI 46 = `Bb2` ≈ `116.5 Hz`, and `G2` = `98 Hz` or `F2` = `87 Hz` is completely missed). Lower `fmin` to `65.0 Hz` (`C2`) when checking low voices (or accept `--fmin`/`--fmax`).
6. **`g2p_ja` silently ignores unknown characters** (kanji, punctuation, spaces) and falls back to `["a"]` if empty. Emit a warning in `--json` when kanji/unmapped chars are dropped.
7. **`unpack_voicebank` does not re-check path escape against `out_dir.resolve()`** before writing; only checks `_is_safe_relpath`. Add canonical containment check too.
8. **`verify_render` with `note.midi` on `opensing.json` missing `range`**: skips range check cleanly (no crash). Keep that behavior.
9. **`opensing.json` stats & `SHA256SUMS.json` on non-UTF8 JSON**: must fail cleanly with exit 1, never panic.
10. **Non-monotonic or overlapping notes**: `notes.sort(key=(bar, beat))` and `out[-1].end = start` clamp overlap. Note: negative `beat` or `dur <= 0` should be rejected or clamped safely.
11. **`zipfile.ZipFile` with malformed CRC/truncated stream**: must fail validation with exit 1, never crash.

### 5.2 Deterministic `--seed` Behavior

- Same `(score, voice, seed)` MUST yield **bit-identical** PCM output across repeated invocations.
- Different `seed` yields distinct stochastic takes:
  - OpenSing DSP: `rng = np.random.default_rng(seed + idx * 101)` per track index `idx`.
  - OpenSing ONNX: variance noise seeded with `seed + 9`, acoustic noise seeded with `seed` (and track offset `idx * 101`).
  - Ursula `ursula-engine`: `Flow2Params::seed = seed`; double-track right channel uses `seed_r = seed.wrapping_add(1337).wrapping_mul(0x9E37_79B9_7F4A_7C15)`.
- Oracle check: run render twice with `--seed 42` → identical SHA-256 of `lead.wav`; run with `--seed 99` → different SHA-256 on stochastic backends.

### 5.3 UX & Ergonomic Wins Over OpenSing

1. **Zero-dependency single native binary (~1 MB):** Eliminates Python 3.11+, `numpy`, `scipy`, `soundfile`, `pyyaml`, `cmudict`, and multi-hundred-MB `onnxruntime` install trees. Instant startup (ms vs hundreds of ms/seconds).
2. **Native 48 kHz HNM-Vocos (`ursula-hnm`) inside `.osing`:** No ONNX conversion, no CUDA DLL preloading, no 0.5 GB dynamic-shape GPU memory cliffs, `ZIP_STORED` `.bin` weights ready for direct zero-copy mmap.
3. **True `breathiness` and `tension` conditioning on neural voices:** OpenSing silently ignores `breathiness`/`tension` in `neural-onnx`; Ursula feeds them natively into `VOXFLOW2`.
4. **Built-in Swedish (`sv`) support:** Native `SWEDISH_WORD_MAP` + rules + `custom_weekend` / `custom_snalla` voices alongside English (and Japanese bridge).
5. **Regression-safe `22/29` automatic model routing:** Protects base-22 voices from the documented 29-voice fine-tuning regression automatically while keeping all 29 voices usable.
6. **Integrated Phase 0 objective quality metrics in `verify --json --quality`:** ZCR, HNR by band, spectral tilt, 7-band energy balance, and `refine_steps`/`refine_sigma` echo so AI agents can catch metallic/tinny/phasey timbre automatically, not just pitch error.
7. **Millisecond-unit `articulationMs` optional alias:** Eliminates silent frame-rate mismatch bugs between 44.1k/512 and 48k/240 banks.
8. **Safer error handling & lower `fmin` pitch floor:** Structured JSON errors on YAML syntax errors, empty tracks, derived-track cycles, and accurate bass pitch verification down to `C2` (`65 Hz`).
9. **24-bit PCM & IEEE f32 WAV export options** alongside default 16-bit PCM (`--format pcm16|pcm24|f32`).

### 5.4 Gate 3 `oracle_suite` Expansion Requirements (Slated for Wave C)

Before Gate 3 sign-off (`--strict` exit `0`), `oracle_suite/run_oracle.py` MUST add real (non-mocked) test coverage for:
- **NIST CAVP SHA-256 vectors:** empty message, short/long vectors, exact `55/56/63/64/65`-byte block-boundary cases, and differential comparison against Python `hashlib.sha256`.
- **ZIP / RFC 1951 security & robustness:** dynamic-Huffman `ZIP_DEFLATED` members, zip-bomb expansion cap rejection, malformed CRC-32 rejection, truncated ZIP rejection, and uppercase SHA-256 hex rejection in `SHA256SUMS.json`.
- **Malformed `.oscore` / `.osing` inputs:** non-UTF-8 JSON members, malformed YAML syntax (must emit `{"ok": false, "error": ...}` + exit `1`), empty `track.notes` handling (no `IndexError`/panic), and `derive_from` cycle rejection.
- **Bass pitch verification:** `<110 Hz` pitch checks (`C2` = `65.4 Hz`, `F2` = `87.3 Hz`, `G2` = `98.0 Hz`) confirming lowered `fmin`.
- **Legacy Ursula parity:** `ursula sing` legacy positional parity, `--double-track` stereo output parity, and `VOXFLOW1` / `VOXNSF01` binary header checks.
- **Routing flip check:** once Phase 1 lands, `ursula_models_and_routing` must flip from `PASS` (with warning note) to `FAIL` if `studio_defaults_to_29_for_all` remains present.
