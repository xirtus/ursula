# AMOK State — `ursula-speak-pure-rust`

- **Started:** 2026-12-27T02:18-06:00
- **Comms Posted:** `xirtus/Foreplay#889#issuecomment-8115709876` (`From: Gemini, Helium High, ursula-speak`, leaving sibling PRs `#5`–`#9` and Colab `instinct-night` untouched!)
- **Goal:** Ship **`ursula speak`** — complete, offline, zero-dependency pure-Rust talking voice chaining all 4 verified models (`C1 URSSPK01` → `C3 VOXSPK01-128` → `SPKFLOW1` 8-step Euler + `--speaking-rate` → `C2 VOXVOC02 flags=31` → **48 kHz WAV** + **`--sounds FILE`** CSV matching `xirtus/ursula#5`!), **eliminate dead-code warnings** in `speech_flow.rs`, render **real offline M5 pure-Rust WAVs**, listen directly by ear, run a **fresh zero-history `GAP_AUDITOR`**, and build a standalone dark-glass HTML review!

## Slices (Zero Collision with PRs #5–#9)
- **S1 (`crates/ursula-engine/src/speak.rs`):** Self-contained pure-Rust talking-voice pipeline:
  - Exact 42-entry `g2p.rs` → `SPKFLOW1`/`VOXSPK01` ARPAbet-ID bridge (catches the `g2p.rs` vs Python ID-ordering trap!).
  - Exact HTK Slaney 80-mel 48 kHz extractor (for `C1` `URSSPK01` `--ref <wav>` cloning, with built-in WAV reader + linear resampler to 48 kHz!).
  - Full chain: `URSSPK01` → `VOXSPK01-128` (with `--speaking-rate` warp & duration-to-frame expansion!) → `SPKFLOW1` (Sway Euler/RK2 + CFG) → `VOXVOC02` (`flags=31` micro-jitter!) → 48 kHz PCM16 WAV + **`--sounds <csv>`** (`sound,start_s,end_s`, lowercase ARPAbet, zero-gap contiguous, exact `xirtus/ursula#5` spec!).
  - Also supports optional `--speaker-emb-json` / default unit-norm fallback + `--json` summary reporting exact timing & **RTF**!
- **S2 (`lib.rs` + `main.rs` — tiny surgical wire):** Register `pub mod speak;` + `"speak" => speak::cmd_speak(&args[2..])` + usage line.
- **S3 (Verification & Real Offline M5 Audition):** `cargo test --release` + `cargo build --release` (`-j 1 nice -n 15`, `0` external crates, `0` warnings!) → synthesize **real offline 48 kHz pure-Rust WAVs + `--sounds` CSV** on M5 using our 4 verified `.bin` files → listen directly by ear → verify `--sounds` CSV zero-gap invariant → fresh zero-history **`GAP_AUDITOR`** → standalone `review.html` + clean commit/push to `ursula/talking-voice-cinema-v1` (zero binaries, `main` untouched!).
