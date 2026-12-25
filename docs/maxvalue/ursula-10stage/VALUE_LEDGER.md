# MaxValue EV Ledger — `ursula-10stage` (Final — Stage 10 Re-Score)

- **Repo:** `xirtus/ursula` (`main`) · **10-Stage Sequential Pipeline Complete:** `/gaps-auditor → /kintsugi → /maxvalue → /cynic → /kintsugi → /maxvalue → /megawave → /kintsugi → /amok → /maxvalue`
- **Artifacts:**
  - [GAP_LEDGER.md](../../audits/ursula-10stage/GAP_LEDGER.md) (Stage 1)
  - [CYNIC_TRIAL.md](../../audits/ursula-10stage/CYNIC_TRIAL.md) (Stage 4)
  - [MEGAWAVE_PLAN.md](../../megawaves/ursula-10stage/MEGAWAVE_PLAN.md) (Stage 7)
  - [review.html](../../amok/ursula-10stage/review.html) (Stage 9 Visual Review)
  - [WAVE_LOG.md](./WAVE_LOG.md) (Stage 10 Per-Stage Receipts)

## All 14 High-EV Gaps Closed Across Stages 2, 5, 8 & 9

| ID | Sev | Original EV | Closed In | Exact Verified Outcome |
|---|---:|---:|---|---|
| `G7` | `P1` | **100.0** | Stage 2 | Pure zero-dep `ursula bench` (`bench.rs`, `--phrase`, `--double-track`, `--json`) |
| `G5` | `P1` | **62.5** | Stage 5 | Packed `8×8` `vfmaq_laneq_f32` NEON + `std::thread::scope` + NEON `embed_conv`/attention + parallel `double_track`: **`470.5/611.8 ms → 70.2/89.7 ms` (6.8× faster, `75.64 GFLOP/s`)** |
| `G1` | `P0` | **50.0** | Stage 2 | Auto EN/JA/SV `align_lyrics_and_midi_lang` (`flow.rs`) + `--lang` CLI/FFI/Studio |
| `G6` | `P1` | **50.0** | Stage 2 + 5 + 9 | Resident `libursula_engine.dylib` `v2` FFI in `studio/ursula_server.py` (`458.9 ms → 78.8 ms` warm, `0.0 ms` reload, -280 LOC duplicate Python, strict loopback CORS + 403 cross-origin POST guard) |
| `G19` | `P2` | **50.0** | Stage 8 + 9 | In-RAM `ursula_verify_pcm_json` C-ABI + live ECHOGRAM `E_ih`/peak/F0 quality badge in BOTH `UrsulaGlass` and Studio Web (`CLEAN · 94.5/100`) |
| `G18` | `P2` | **41.7** | Stage 9 | Built-in zero-dep native JSON-RPC 2.0 MCP server (`ursula --mcp`, 7 live tools — Flywheel Meta-Asset!) |
| `G13-MID` | `P1` | **41.7** | Stage 9 | Zero-dep Standard MIDI File SMF 0/1 parser/writer (`midi.rs`, `ursula midi-inspect`, `--midi`, `--export-mid`, repeated-note fidelity verified) |
| `G4` | `P0` | **40.0** | Stage 2 + 9 | Unified `refine_steps=0` default, truthful `VOXVOC02-OMNI-SUPER-v2 · 93.7/100 · 8/8 CLEAN` branding across CLI/Studio/UrsulaGlass/README, `[VOXVOC02]` tag |
| `G11` | `P1` | **40.0** | Stage 2 | `0` hardcoded `xmacbookm5` paths across Rust, Swift, Studio HTML/Python, README, Forge |
| `G2` | `P0` | **33.3** | Stage 2 | All 6 dropped `SliderState` params (`formant_shift_st`, `vibrato_rate_hz`, `vibrato_depth`, `scoop`, `flip`, `mode`) wired in `presets.rs`, `ffi.rs`, `main.rs` |
| `G3` | `P0` | **33.3** | Stage 2 + 8 + 9 | `VocoderCarrierMode` (`default|flat|lf|brass|bowed|reed`) + `FLAG_PHASE_MOD_NOISE` wired across Rust, 160B `UrsulaSynthOptions` C-ABI `v2`, Studio, and `UrsulaGlass` |
| `G8-FP32` | `P1` | **33.3** | Stage 5 | Deleted duplicate `vpaddq` GEMM, unified on 128B-aligned packed `8×8` outer-product NEON micro-kernel (`59.1–75.6 GFLOP/s` pure Rust) |
| `G9` | `P1` | **26.7** | Stage 9 | 8-voice round-robin polyphonic `AVAudioPlayerNode` pool in `UrsulaGlass` + MIDI velocity + active prompt + safe `ensurePlayerNodeConnected` |
| `G12` | `P1` | **26.7** | Stage 9 | Closed major Studio ↔ `UrsulaGlass` drift (tempo/BPM, `.oscore` BPM binding, carrier + phase-mod controls, live ECHOGRAM badge, unified `v2` FFI) |

## Remaining Frontier (Re-Scored Post-Stage 9)

| Rank | ID | Candidate Move | Optimal Skill | I | E | P | C | EV | Disposition |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `G10` | Interactive Piano Roll with per-note duration drag & continuous F0/breath/tension curve lanes | `megawave` → `amok` | 5 | 5 | 4 | 4 | **25.0** | `NEXT_WAVE` (Dedicated UI Sprint) |
| 2 | `G13-DAW` | Thin AUv3 / CLAP DAW Plugin wrapping `libursula_engine.dylib` (`UrsulaSynthOptions` v2 ready!) | `megawave` → `amok` | 5 | 5 | 4 | 4 | **25.0** | `NEXT_WAVE` (Dedicated Plugin Target) |
| 3 | `G16` | Causal `<20 ms` Ring-Buffered Streaming `VOXVOC02-Live` + Chunked Conformer | `moonshot` | 5 | 5 | 4 | 4 | **25.0** | `TRUE_LONG_POLE` (New Causal Architecture + GPU Retrain) |
| 4 | `G15` | Reproducible Python ML venv bootstrap + one-click `/api/train-lora` UX | `kintsugi` | 3 | 4 | 4 | 2 | **24.0** | `NEXT_WAVE` (Requires Local Torch/Numpy Env) |
| 5 | `G14` | Compact compressed EN/SV/JA G2P dictionaries (~100k EN + 2k SV + JA Kanji table) | `amok` | 4 | 4 | 4 | 3 | **21.3** | `NEXT_WAVE` |
| 6 | `G20` | Continuous Real-Time Timbre & Vowel Embedding Morphing mid-note | `moonshot` | 4 | 4 | 4 | 3 | **21.3** | `NEXT_WAVE` |
| 7 | `G17` | Real-Time Hum-to-Sing / Mic-to-Instrument Transfer (`SVC` + `physics.rs` carriers) | `moonshot` | 5 | 5 | 3 | 4 | **18.8** | `TRUE_LONG_POLE` |
| 8 | `G21` | Full Colab GPU `VOXFLOW3` 1-Step MeanFlow Pretraining (`GTSinger` + `VCTK` + `PTDB-TUG` + `EG-IPT` + `URMP`) | `moonshot` | 5 | 4 | 3 | 4 | **15.0** | `TRUE_LONG_POLE` (Multi-Hour GPU Run) |

## Stop-Loss Decision (Stage 10 Complete)
All 10 requested sequential stages are complete with **0 open P0**, **0 open P1 on touched scope (`ZERO_GAP_SIGNOFF`)**, **`114/114` Rust `--release` tests PASS**, **`0` external runtime crates**, **`0` compiler warnings** (Rust & Swift 6.0), signed **`5.5M` `UrsulaGlass.app`**, and all Python suites passing. Remaining items are cleanly separated into dedicated `NEXT_WAVE` sprints (DAW plugin / piano-roll curve UI / G2P dictionaries) and multi-hour GPU `TRUE_LONG_POLE` waves. Stopping cleanly per MaxValue budget/horizon boundary.
