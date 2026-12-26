# Megawave Plan — `ursula-10stage` (1-Year Horizon Compression)

- **Target:** `xirtus/ursula` (Zero-dep pure-Rust 48 kHz neural-acoustic singing & solo-instrument synthesizer)
- **Live Reality Anchor (Post-Stage 5):** `101/101` `--release` tests PASS (`2.31s`), `0` warnings, `0` external crates (`1.4 MB` CLI, `890 KB` `libursula_engine.dylib`), `0.85s` note E2E **`70.22 ms min / 89.67 ms p50` (`0.083× RTF` = `12.1× realtime`)**, double-track **`107.61 ms` (`75.64 GFLOP/s`)**, Resident FFI Studio (`0.0 ms` reload).

---

## Stage 1 — `REALITY_ANCHOR` & Repetition Radar
Manual toil loops we keep paying repeatedly across sessions:
1. **Positional 21-arg FFI drift:** Every new engine feature (`carrier`, `phase_mod_noise`, `lang`) forces editing `ffi.rs`, `ursula_ffi.h`, `UrsulaEngineBridge.swift`, and `ursula_server.py` separately.
2. **Manual acoustic verification:** Running `ursula verify` by hand after renders instead of automatic in-RAM ECHOGRAM `E_ih` / peak / RMS quality telemetry on every synth buffer.
3. **Hand-typed MIDI CSVs:** Typing `"60,64,67,71"` by hand instead of importing real Standard MIDI Files (`.mid`) from DAWs (such as Moan) or exporting synthesized melodies back as `.mid`.
4. **Ad-hoc shell orchestration from AI agents / Moan / Splicy:** No built-in MCP server (`ursula --mcp`) despite `splicy-studio --mcp` proving how fast native JSON-RPC stdio compounds multi-tool workflows.

---

## Stage 2 — `HORIZON_24x7` (Concrete 12-Month Peak)
1. **End-State Capabilities:**
   - Polyphonic 8-voice live playable vocal & physical-instrument synth (`<20 ms` streaming TTFA, `70 ms` full-note batch today) with CoreMIDI + velocity + physical carriers (`LF`/`Brass`/`Bowed`/`Reed`) + instant `6 ms` `URSHELL1` cloning.
   - Zero-friction DAW interchange: native `.mid` (SMF 0/1) & `.oscore` import/export, dry 48 kHz stems, and thin AUv3 / CLAP plugin over the same `890 KB` `libursula_engine.dylib`.
   - Built-in automatic acoustic verification (`E_ih` void/hiss score + F0 pitch accuracy + clipping check) on every render, GUI badge, and CI run.
2. **Self-Built Factory (Meta-Leverage):**
   - **`ursula --mcp`**: Zero-dependency JSON-RPC 2.0 stdio MCP server exposing `ursula_sing`, `ursula_play_note`, `ursula_clone_shell`, `ursula_prompt_to_sliders`, `ursula_verify_wav`, `ursula_presets`, `ursula_bench`, and `ursula_midi_inspect` so every future agent, Moan stem job, or Splicy timeline drives Ursula directly.
   - **`ursula bench --json`** + **`ursula_verify_pcm_json`**: Automated speed + acoustic quality telemetry preventing any future regression.
3. **Tech, Hardware & Competitor Horizon:**
   - Beat Ref Synth (DRM/sample-packs) and cloud song generators (cloud wet mixes) by shipping an open, `<1 MB` embeddable `Send + Sync` C-ABI engine with zero-sample physical carriers, instant cloning, and native agent/DAW control.
4. **Stack Sovereignty:**
   - Strictly **`0` external Rust runtime crates** forever (`std` only); zero `pip` deps for Studio; pure-Swift `UrsulaGlass.app` talking directly to `libursula_engine.dylib`.

---

## Stage 3 — `TIME_COMPRESSION` (`Leverage = (Impact × Multiplier) / Serial Spine Cost`)

| Bucket | Item | Leverage | Concrete Output / Metric |
|---|---|---:|---|
| **`NOW`** | **`S0` Kintsugi Spine (Stage 8):** `#[repr(C)]` `UrsulaSynthOptions` (`struct_size` ABI guard carrying `carrier`, `phase_mod_noise`, `lang`, `physics_preset`) + `ursula_engine_synthesize_pcm_v2` + `ursula_verify_pcm_json` (in-RAM ECHOGRAM `E_ih` + peak/RMS/F0 verifier!) | **25.0** | Eliminates 21-arg C-ABI drift forever; unlocks `S1..S4` in parallel; strict `cc`/`c++ -Werror` clean |
| **`NOW`** | **`S1` Pure-Rust Standard MIDI File (`midi.rs`, SMF Format 0/1):** Zero-dep `.mid` parser + writer + `ursula midi-inspect` + `--midi <song.mid>` / `--export-mid <out.mid>` in CLI | **20.0** | Round-trip verified SMF 0/1 parser/writer; rejects truncated/malformed files cleanly |
| **`NOW`** | **`S2` Native Zero-Dep MCP Server (`mcp.rs` + `ursula --mcp`):** JSON-RPC 2.0 stdio server (`initialize`, `tools/list`, `tools/call`) exposing 7 live Ursula tools (**Flywheel Meta-Asset!**) | **25.0** | Full stdio contract tests + live `--mcp` E2E test with `0` external crates |
| **`NOW`** | **`S3` 8-Voice Polyphonic `UrsulaGlass` + Tempo/BPM + Carrier/Phase-Mod + Live ECHOGRAM Quality Badge:** 8 `AVAudioPlayerNode` voice pool (chords + velocity + active prompt), `.oscore` BPM preservation, tempo & carrier UI, live `ursula_verify_pcm_json` quality badge, unified `OMNI-SUPER-v2` label | **16.7** | Swift 6.0 0-warning release build + signed `UrsulaGlass.app`; chords never cancel playing notes |
| **`NOW`** | **`S4` Studio Web Live Quality Badge + `v2` FFI Carrier/Phase-Mod Zero-Fallback Routing:** Wire `ursula_engine_synthesize_pcm_v2` & `ursula_verify_pcm_json` into `studio/ursula_server.py` + live `E_ih` badge in `studio/index.html` | **16.7** | Even custom `LF`/`Brass`/`Bowed`/`Reed` carriers & `phase_mod_noise` run at `0.0 ms` reload in Resident FFI + auto-display `E_ih` score in Studio |
| **`NEXT_WAVE`** | Interactive Piano-Roll curve editor (`G10`), thin CLAP/AUv3 wrapper (`G13-DAW`), expanded EN/SV/JA G2P lexicons (`G14`), one-click `/api/train-lora` (`G15`) | 12.5 | Unlocked cleanly by `UrsulaSynthOptions` + `midi.rs` |
| **`TRUE_LONG_POLE`** | Causal `<20 ms` streaming `VOXVOC02-Live` (`G16`), real-time mic-to-sing `SVC` (`G17`), full Colab GPU `VOXFLOW3` MeanFlow pretraining (`G21`) | 10.0 | Today Probe already live (`ursula bench --iters 7` at `70.2 ms` batch + `train_flow2_v2_meanflow.py` MPS `-51.3%`) |

---

## Stage 4 — `PREMORTEM` & `FLYWHEEL_MANDATE`
1. **Premortem #1 — C-ABI Struct Layout Mismatch (Rust ↔ C ↔ Swift ↔ Python):**
   - *Tripwire in `S0`:* Explicit `struct_size: usize` first field checked at runtime (`URSULA_ERR_INVALID_ARG` on mismatch), `#[repr(C)]` layout `#[test]` asserting exact `size_of` + `offset_of!` for every field, and strict `cc` + `c++ -x c++-header -Wall -Wextra -Werror`.
2. **Premortem #2 — Polyphonic Audio Graph Race / Stale Voice Leak in `UrsulaGlass`:**
   - *Tripwire in `S3`:* Fixed 8-voice round-robin `AVAudioPlayerNode` pool attached once to `mainMixerNode` under `@MainActor`, per-voice cancellation token ONLY when stealing the oldest slot, and per-voice gain normalized (`1 / sqrt(active)` ceiling) to avoid clipping on chords.
3. **Premortem #3 — `ursula --mcp` Blocking or Malformed JSON-RPC Crash:**
   - *Tripwire in `S2`:* Line-delimited JSON-RPC 2.0 parser using existing `crate::json::parse` with `depth_cap`, strict JSON-RPC error codes (`-32700`, `-32601`, `-32602`), zero panics on EOF/invalid UTF-8, unit + live subprocess stdio E2E test.
4. **Premortem #4 — Mid-Wave Merge Collisions Across `S1..S4`:**
   - *Tripwire:* Strictly disjoint file ownership (`S1` = `midi.rs`, `S2` = `mcp.rs`, `S3` = `apps/UrsulaGlass/**`, `S4` = `studio/**`), plus one clean orchestrator stitch in `lib.rs` + `main.rs`.

**Flywheel Meta-Asset Locked into `NOW`:** **`ursula --mcp`** (`S2`) — permanently eliminates ad-hoc CLI glue for every future agent, Moan DAW bridge, and Splicy timeline workflow.

---

## Stage 5 — `WAVE_HANDOFF` (Stage 8 `S0` → Stage 9 AMOK `S1..S4`)
- **Stage 8 (`/kintsugi` Serial Spine `S0`):** `crates/ursula-engine/src/ffi.rs` + `crates/ursula-engine/include/ursula_ffi.h`
  - Add `#[repr(C)] UrsulaSynthOptions` (`struct_size` guarded), `ursula_engine_synthesize_pcm_v2` (supporting sing & play-note + `carrier_mode` + `phase_mod_noise` + `lang` + `physics_preset` in ONE call!), and `ursula_verify_pcm_json` (in-RAM ECHOGRAM `E_ih`, peak dBFS, RMS dBFS, clipping count, estimated median F0 Hz!).
- **Stage 9 (`/amok` Parallel Blitz `S1..S4`, 100% disjoint files):**
  - `S1`: `crates/ursula-engine/src/midi.rs` (zero-dep SMF 0/1 parser + exporter + alignment helper)
  - `S2`: `crates/ursula-engine/src/mcp.rs` (zero-dep JSON-RPC 2.0 `ursula --mcp` server + 7 tools)
  - `S3`: `apps/UrsulaGlass/Sources/UrsulaGlass/{UrsulaEngineBridge.swift,PianoKeyboardView.swift,ContentView.swift}` (8-voice polyphonic pool, velocity, active prompt, `.oscore` BPM, tempo, carrier/phase-mod, `ursula_verify_pcm_json` live quality badge, `OMNI-SUPER-v2` label)
  - `S4`: `studio/ursula_server.py` + `studio/index.html` (route `v2` FFI with carrier/phase-mod/lang + live `ursula_verify_pcm_json` ECHOGRAM badge in Studio UI)
- **Stitch + Fresh `GAP_AUDITOR` + 150% Sweep + `docs/amok/ursula-10stage/review.html`** → **Stage 10 (`/maxvalue` Final Re-Score & Push)**!
