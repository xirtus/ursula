# MegaWave Plan — Ursula Instant Voice Cloning (`URSHELL1`), Live `VOXVOC02-P2` Studio & Unkillable Colab Factory

**Slug:** `ursula-instant-shell-v2` · **Repo:** `xirtus/ursula` (`main` @ `edce2ed`) · **Mode:** Chained `/megawave /amok`

---

## Stage 1: `REALITY_ANCHOR` & Repetition Radar

### Verified Baseline (`edce2ed`)
- **Pure-Rust Engine (`crates/ursula-engine`):** `0` external runtime crates (`cargo tree --edges normal`), `61/61` release tests PASS (`2.59 s`), `1.09 MiB` binary, `0.314×` RTF on M5 CPU (`3.92×` faster than baseline), OpenSing v1, 18 curated voice presets + deterministic Prompt-to-Sliders DSP post-chain, native Rust ECHOGRAM `E_ih` (`VACUUM_VOID`/`WHITE_HISS_OVERSHOOT`) verifier.
- **Trained `VOXVOC02` Checkpoints:** `VOXVOC02-P2` downloaded & published (`voxvoc02-p2-v1`, **`95.01 / 100` ECHOGRAM 8/8 CLEAN**, `mel_l1=0.2270`, `vctk -47.6%`, `ab_mean_zcr_ratio=0.9869×`). `VOXVOC02-P3` (`0.6499`), `VOXVOC02-INST` (`tinysol -63.2%`), and `VOXVOC02-OMNI-ECHO` (`guitarset 0.2344`, `e_ih_flat -32.4%`, pinned ZCR `1.1719×`) converged on Colab A100.
- **Unresolved Ceiling:**
  1. Users are still locked to 22/29 baked-in singer IDs — **no instant laptop voice/instrument cloning** and **no shareable `.shell` (`URSHELL1`) format**.
  2. `models/ursula_vocos_48k.bin` in Studio is still legacy `VOXVOC01` (`H=16`, `2.6–3.1×` ZCR) instead of our verified `95.01/100 CLEAN` `VOXVOC02-P2` (`models/ursula_vocos_v2_48k.bin`).
  3. **Repetition & Toil Radar:**
     - Colab browser `files.download()` clicks lose 1-hour A100 runs whenever a VM recycles after idle timeout (just happened after `OMNI-ECHO`!).
     - Manual zip extraction + model path swapping into `models/` and `studio/`.
     - Re-running separate Python scripts for ECHOGRAM/JEPA vs native Rust `verify`.

---

## Stage 2: `HORIZON_24x7` (12-Month Peak)

1. **End-State Capabilities:**
   - **1-Second Laptop Voice & Instrument Cloning:** Drop any 1–15 s dry WAV (voice, cello, violin, sax, guitar) into Ursula CLI or Studio → `<15 ms` pure-Rust acoustic timbre extraction + continuous barycentric `VOXFLOW2` speaker-simplex projection + residual tract/EQ/air calibration → shareable `<4 KB` data-only **`URSHELL1`** `.shell` file (`SHA-256` verified, zero executable code) playable immediately in CLI (`ursula sing --shell`) and Studio UI.
   - **Studio `VOXVOC02-P2` Live Default:** Every render in Ursula Studio uses `VOXVOC02-P2` (`H=256`, `flags=3`, `95.01/100 CLEAN`) by default with 1-click A/B toggle against legacy `VOXVOC01` and `VOXNSF01`.
   - **Future Rank-16 LoRA Upgrade Path:** `URSHELL1` reserves optional `lora_blocks` so future Colab `<450 KB` LoRA adapters drop into the exact same `.shell` loader with zero schema breaks.
2. **Self-Built Factory (Meta-Leverage):**
   - **Zero-Loss Colab Auto-Mirror (`--mirror-dir` + `--gh-release-tag`):** Every `[BEST]` checkpoint in `train_vocos_v2_omni_echogram.py` mirrors automatically to Google Drive and/or GitHub Releases so idle VM recycles can never destroy trained weights again.
3. **Stack Sovereignty:**
   - Strictly `0` external crates in `crates/ursula-engine/Cargo.toml`; zero GPL/proprietary audio in git; 100% backward-compatible with `VOXVOC01`, `VOXFLOW2`, and all legacy CLI/Studio endpoints.

---

## Stage 3: `TIME_COMPRESSION` (1 Year → Executable Buckets)

| Bucket | Item | Leverage | Concrete Deliverable / Metric |
|---|---|---|---|
| **`NOW`** | `S0` + `S1`: Pure-Rust `URSHELL1` Instant Voice Cloner + Continuous `VOXFLOW2` Speaker Blending | **MAX** | `shell.rs` + `flow2.rs` `singer_blend` + `ursula clone-shell / inspect-shell / sing --shell` (`<15 ms`, `0` crates, `SHA-256` verified) |
| **`NOW`** | `S2`: Live `VOXVOC02-P2` Default in Studio + Drag-and-Drop Voice Cloner UI | **HIGH** | `models/ursula_vocos_v2_48k.bin` default (`studio_v2` / `studio_v1` / `retro` A/B) + `POST /api/clone-shell` + `GET /api/shells` + Studio UI bar |
| **`NOW`** | `S3` *(Flywheel)*: Zero-Loss Colab Auto-Mirror (`--mirror-dir` + `--gh-release-tag`) | **HIGH** | `train_vocos_v2_omni_echogram.py` auto-mirrors every `[BEST]` zip atomically + unit tests |
| **`NEXT_WAVE`** | `VOXFLOW3-Instant` neural 3 MB Timbre Encoder + `URSHELL1` Rank-16 LoRA fine-tune on Colab A100 | **HIGH** | Plugs directly into `URSHELL1` `lora_blocks` reserved today |
| **`TRUE_LONG_POLE`** | Custom 2-hour native 48 kHz dry user voice recordings + AU/VST3 SwiftUI Dark Liquid Glass wrapper | **MED** | Today probe: `clone-shell` already clones any 5–15 s dry mic take immediately on M5 CPU |

---

## Stage 4: `PREMORTEM` & `FLYWHEEL_MANDATE`

| # | Lethal Failure Mode (4-Hour Autopsy) | Concrete Prevention Baked Into `S0` / Slices |
|---|---|---|
| 1 | `models/ursula_vocos_v2_48k.bin` (19.9 MB) accidentally committed to git, bloating repo | Verified `.gitignore` ignores `models/*.bin` before writing binary |
| 2 | `singer_blend` breaks existing `VOXFLOW2` bit-exact determinism when empty | Empty `singer_blend` takes the exact existing `self.singer_slice(params.singer_id)` fast path; unit test asserts `0.0` diff |
| 3 | Corrupted or malicious `.shell` JSON panics or injects arbitrary paths/NaNs | Strict schema parse + `SHA-256` integrity check + NaN/Inf/range clamping + zero `unwrap()` on untrusted input |
| 4 | Studio `POST /api/clone-shell` breaks when WAV is large, stereo, or non-48 kHz | Server enforces 15 MB cap, uses `ursula clone-shell` pure-Rust WAV reader (handles pcm16/24/f32 mono/stereo), sanitizes shell slugs `[a-z0-9_-]` |

**Flywheel Mandate Locked in `NOW`:** `S3` turns every future Colab A100 run into a zero-loss, auto-mirrored pipeline (`--mirror-dir` + `--gh-release-tag`) verified with unit tests.

---

## Stage 5: `WAVE_HANDOFF` (AMOK Disjoint Slice DAG)

- **`S0` (Serial Spine — Done):** `models/ursula_vocos_v2_48k.bin` installed (`VOXVOC02-P2`, `19,904,720 B`, gitignored); `Flow2Params.singer_blend: Vec<(usize, f32)>` contract locked.
- **`S1` (Rust Core — `crates/ursula-engine/src/{shell.rs,flow2.rs,lib.rs,main.rs}`):** `URSHELL1` format, `<15 ms` timbre analyzer + simplex projection + residual DSP calibration, `clone-shell` / `inspect-shell` / `sing --shell`, unit tests (`cargo test --release`, `0` crates).
- **`S2` (Studio — `studio/ursula_server.py`, `studio/index.html`):** Wire `VOXVOC02-P2` (`studio_v2`) as default vocoder (keeping `studio_v1` + `retro` A/B), add `POST /api/clone-shell`, `GET /api/shells`, `--shell` pass-through in `/api/sing`, and sleek Voice Cloner UI (`--self-test` + `node --check`).
- **`S3` (Flywheel — `python/train_vocos_v2_omni_echogram.py`, `python/test_echogram_loss.py`):** Atomic `--mirror-dir` + `--gh-release-tag` checkpoint persistence on every `[BEST]` save + unit tests.
- **Post-Blitz Gate:** Fresh zero-shared-history `GAP_AUDITOR` → close 100% of P0/P1 → 150% Sweep → standalone `docs/amok/ursula-instant-shell-v2/review.html`.
