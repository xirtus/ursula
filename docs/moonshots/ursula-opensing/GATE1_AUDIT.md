# Gate 1 Adversarial Audit: `ursula-opensing`

- **Auditor:** Fresh `GAP_AUDITOR` (`8441dc1f-431f-4301-955a-6339bea6ac25`), zero shared history with Wave A authors.
- **Scope Audited:** `STATE.md`, `BASELINE.md`, `DEEPREACH_BRIEF.md`, `REA_ORACLE_SPEC.md`, `HARVEST_LEDGER.json`, `oracle_suite/run_oracle.py` + `fixtures/`.
- **Source Code Modified:** None (read-only audit).

## Executive Summary

Wave A produced strong, real Apple M5 measurements, a thorough OpenSing/Ursula parity spec, a license-aware harvest ledger (correctly catching PyPI `cmudict` GPL-3.0), and a real, zero-mock pure-stdlib `oracle_suite/run_oracle.py`. However, **Gate 1 cannot pass** as written due to **2 confirmed incorrect/misattributed arXiv citations in `DEEPREACH_BRIEF.md` (P0)** and **6 concrete P1 contradictions/gaps** across `STATE.md`, `BASELINE.md`, `HARVEST_LEDGER.json`, and `oracle_suite/run_oracle.py`. All fixes are surgical doc/harness updates.

---

## Check-by-Check Audit

### 1. Placeholders (`TODO`, `TBD`, dummy numbers) — PASS (minor formatting notes)
- Regex scan (`TODO|TBD|FIXME|XXX|placeholder|dummy`) found **0 hits** across `BASELINE.md`, `DEEPREACH_BRIEF.md`, `REA_ORACLE_SPEC.md`, `HARVEST_LEDGER.json`.
- `BASELINE.md:48` uses `—` for `user_s`/`sys_s`/`Instr`/`Cycles` on sub-10ms `CLI spawn (usage)` (acceptable).
- `REA_ORACLE_SPEC.md:198` uses `"articulation": { ... }` as an illustrative snippet (full schema follows in §1.7).

### 2. `BASELINE.md` Measurements, Parity Floor, Stop-Loss & Contradictions — PASS w/ P1 Mismatches
- **Verified exact numbers:**
  - Model byte sizes match `stat`: `12,501,424` (`flow2_22`), `12,501,872` (`flow2_29`), `19,904,720` (`vocos`), `1,310,240` (`vox_flow_human`), `1,023,978` (`vox_nsf_human`).
  - `models/voices.json` counts match: `29` total (`nus48e: 12`, `refsynth: 8`, `custom: 7`, `gtsinger: 2`; `en: 27`, `sv: 2`).
  - `models/ursula_flow2_29_report.json` numbers match: `passed_1e3_gate: true`, `mel_mae_vs_f16_torch = 5.44e-7`, `mel_mae_vs_f32_torch = 8.79e-4`, and base-22 regressions (`0.7498→0.7638`, `0.8437→0.8816`, `0.7432→0.7748`, `44.88→45.34`, `96.49%→96.27%`).
  - `studio/ursula_ab_metrics.json` count matches (`94` clips).
  - `README.md:83,117` claim (`0.368x` RTF, vocoder-only) vs measured end-to-end `VOXFLOW2+VOXVOC01` (`1.232x–1.283x` RTF) is explicitly and accurately reconciled.
  - Offline OpenSing `render`/`verify` are honestly marked **unmeasured** (missing cached `scipy==1.18.1` wheel); stdlib `pack+validate` subset is measured (`62.69 ms` subprocess / `0.897 ms` in-proc).
- **Discrepancies flagged:**
  - **P1-1 (`STATE.md` vs `BASELINE.md` Stop-Loss Budget):** `STATE.md:6` says `6 failed wild bets max / 2 hours wall-clock cap`, while `BASELINE.md:124-125` says `3 killed bets per subsystem / 90 minutes per subsystem`. Align both to one unambiguous budget.
  - **P1-2 (Opposing HNR direction note):** `TOP_NOTCH_QUALITY_PLAN.md:163-164` reports `refine_steps 0→8` **lowered** HNR (`19.5→17.8` dB Alto, `19.5→15.3` dB Chiffon), whereas `BASELINE.md:69` (`play-note 2.5s alto AA A4`) measured `refine_steps 0→8` **raising** autocorrelation HNR proxy median (`10.01→11.45` dB, `+1.44` dB). Note this discrepancy explicitly before using HNR proxy as an auto-kill gate.

### 3. `DEEPREACH_BRIEF.md` Citations & Code Line References — FAIL (2 P0 Citation Errors)
- **P0-1 (Wrong arXiv ID for RFWave):** `DEEPREACH_BRIEF.md:18` cites `RFWave (arXiv:2403.00010, 2024)`. Actual arXiv ID for *RFWave: Multi-band Rectified Flow for Audio Waveform Reconstruction* (Liu, Dai, Wu) is **`arXiv:2403.05010`**.
- **P0-2 (Misattributed Paper for `arXiv:2508.14709`):** `DEEPREACH_BRIEF.md:18` claims `arXiv:2508.14709` is *"SVS explicit bandwidth extension adapts Vocos to larger linear spectrograms for high-frequency singing realism."* In fact, **`arXiv:2508.14709`** is *"Improving Resource-Efficient Speech Enhancement via Neural Differentiable DSP Vocoder Refinement"* (Guimarães et al., Aug 2025, IEEE ASRU). Replace with the actual SVS bandwidth-extension paper or drop the claim.
- **Verified real arXiv IDs (spot-check):** `arXiv:2305.07952` (APNet), `arXiv:2311.11545` (APNet2 — minor nit: omits first two authors Du & Lu), `arXiv:2409.06330` (InstructSing), `arXiv:2306.17252` (GOLF), `arXiv:2408.07547` (PeriodWave).
- **Verified accurate source line refs:** `vocos.rs:998` (`(hf * phi).sin()`), `vocos.rs:473-507` (`stft_unit_phasor_frame_major`), `vocos.rs:568` (`w_kc` realloc), `vocos.rs:193-199` (`rfft_into`), `train_vocos_48k.py:93` (`VOCOS_NUM_HARMONICS = 16`), `train_vocos_48k.py:1424-1427` (`45*Mel + 15*MR-STFT`), `flow2.rs:180`, `flow2.rs:1287` (`CONS_TARGET_S`), `f16.rs:125-145`, `main.rs:307,316` (`0.20` doc vs `0.08` runtime default confirmed!), `pyproject.toml:18` (`cmudict>=1.0`), `verify.py:17-45`, `archive.py:12,76,98`, `render.py:107`.
- **Minor line-ref / URL nits (P2):**
  - `DEEPREACH_BRIEF.md:62,100`: `SWEDISH_WORD_MAP` is at `studio/ursula_server.py:59-87` (cited `55-82`, still 27 entries).
  - `DEEPREACH_BRIEF.md:94`: `active = m29 if m29 is not None else m22` is at `studio/ursula_server.py:630` (cited `43-49,646`; lines `43-49` are constants, `646` is `binary_available`).
  - `DEEPREACH_BRIEF.md:100` says `~400-word`, `HARVEST_LEDGER.json:77` says `458`, actual `crates/ursula-engine/src/g2p.rs` has **`475`** match arms.
  - Most citations use bare `arXiv:...` IDs without full `https://arxiv.org/abs/...` URLs; non-arXiv refs (YIN, pYIN, MPM, Morton 1976, SMS, WORLD, Klatt, `misaki`, NST) lack links/DOIs.
- All 4 quadrants (Academic/Hardware, Forgotten Systems, Unlabeled Repos/License Hygiene, Inherent Bottleneck Map) are present with concrete mechanisms.

### 4. `HARVEST_LEDGER.json` Validity, Counts, Licenses & Security Policy — PASS w/ P1 Policy Tension
- Valid JSON array, **19 entries**: `STRIP_AND_PORT: 7`, `REIMPLEMENT: 6`, `ADOPT: 3`, `REJECT_BLOAT: 3`.
- **License accuracy:** Confirmed `cmudict==1.1.3` (`prosegrinder/python-cmudict`, locked in `/tmp/opensing-inspect/uv.lock:112-121`) is **GPL-3.0**. `REJECT_BLOAT` verdict is correct.
- **Note:** `crates/ursula-engine/Cargo.toml` currently has no `license` field declared, though `HARVEST_LEDGER.json` labels internal modules `MIT/Apache-2.0 (internal)`.
- **P1-3 (Zero-Dep Policy vs `miniz_oxide` & Hand-Rolled Security-Critical Primitives):**
  - `BASELINE.md:112` sets "`cargo tree` reports **0** external runtime crates" as a Non-Negotiable Parity Floor.
  - `HARVEST_LEDGER.json` marks `deflate/inflate` (`miniz_oxide-0.8.x`) as `STRIP_AND_PORT` with **`transitive_crates: 1`** (contradicts the hard 0-crate floor unless Wave B/C resolves whether to permit `miniz_oxide` or implement/verify a 0-dep RFC 1951 inflate).
  - `sha256` (`REIMPLEMENT`, `security_critical: true`) and `archive/zip` (`REIMPLEMENT`, `security_critical: true`) properly cite the Moonshot exception rule (NIST CAVP vectors, block-boundary/Monte Carlo tests, differential tests vs `hashlib.sha256`, zip-bomb caps, fuzzing), **but none of those vectors/tests exist in `oracle_suite/` yet**.

### 5. `oracle_suite/run_oracle.py` Execution & Realness — PASS (w/ P1 State Claim & Coverage Gaps)
- Executed cleanly with **zero fake mocks** (real stdlib RIFF/WAVE I/O, real radix-2 FFT STFT/HNR/tilt, real subprocess renders).
- Actual output on current `target/release/ursula`:
  - `auto` mode (no `--strict`): exit **`0`**, `total: 16, passed: 3, failed: 0, skipped_unsupported: 13`.
  - `--strict` mode: exit **`1`** (because 13/16 are `SKIP_UNSUPPORTED`).
- **P1-4 (`STATE.md:18` inaccurate status):** `STATE.md` claims `done (oracle strict PASS on current ursula)`. False — `--strict` exits `1` until OpenSing subcommands are implemented.
- **P1-5 (`run_oracle.py` coverage gaps vs `REA_ORACLE_SPEC.md`):**
  - Does not test: NIST CAVP SHA-256 vectors (incl. 55/56/63/64/65-byte boundaries), dynamic-Huffman `ZIP_DEFLATED`, zip-bomb size cap, malformed CRC/truncated ZIP, uppercase SHA-256 hex rejection, non-UTF8 JSON, malformed YAML, empty `track.notes`, `derive_from` cycles, bass `<110 Hz` pitch verification (`C2`/`G2`/`F2`), `ursula sing` CLI parity, `--double-track`, or `VOXFLOW1`/`VOXNSF01` headers.
  - `ursula_models_and_routing` returns `PASS` even while `studio_defaults_to_29_for_all` is still present (acceptable for Wave A baseline; must flip to `FAIL` at Gate 3).

### 6. `.osing` / `.oscore` Spec vs Pure Zero-Dep Rust Policy — P1 Ambiguities
- `neural-onnx` handling is clean (return structured error without pulling `onnxruntime`).
- **P1-6 (`sing` subcommand collision & `articulation` scaling & `#![no_std]` scope):**
  1. Disambiguate `opensing sing <take.npz> --voice ... --out ...` vs `ursula sing <flow.bin> <vocoder.bin> ...` (either lock `sing-take` as canonical or document unambiguous flag-based dispatch + `.npz`/`.npy` parser scope).
  2. Specify `ursula-hnm` `articulation` vs `articulationMs` precedence (OpenSing v0.2.0 `voice.json` carries no `refSampleRate`/`refHopSize`, so frame-denominated tables are ambiguous across 44.1k/512 vs 48k/240).
  3. Clarify `#![no_std]` is a 1000x moonshot goal (`BASELINE.md:37`), not a Wave C blocker (since `g2p`/`wav`/`verify`/`flow2` remain `std`).

---

## Required Fixes to Pass Gate 1 (Fast, Surgical)

1. **[P0] `DEEPREACH_BRIEF.md:18`:** Fix `RFWave` arXiv ID `2403.00010` → `2403.05010`, and replace/remove the misattributed `arXiv:2508.14709` claim (it is Guimarães et al. speech enhancement, not SVS Vocos bandwidth extension).
2. **[P1] `STATE.md:18`:** Change `oracle strict PASS on current ursula` → `oracle auto PASS (3/16 pass, 13 skip, 0 fail; --strict exits 1)`.
3. **[P1] `STATE.md:6` vs `BASELINE.md:124-125`:** Reconcile Stop-Loss Budget (`6/2h` vs `3/90m` per subsystem).
4. **[P1] `HARVEST_LEDGER.json` vs `BASELINE.md:112`:** Resolve `miniz_oxide` (1 crate) vs hard `0` external crate rule, and document mandatory Gate 2/3 verification for `sha256` (NIST CAVP + differential test) and `inflate`/ZIP (bomb/CRC/dynamic-Huffman corpus).
5. **[P1] `REA_ORACLE_SPEC.md` + `BASELINE.md`:** Clarify `sing` vs `sing-take` dispatch, `articulationMs` precedence, HNR proxy discrepancy (`TOP_NOTCH_QUALITY_PLAN.md` vs `BASELINE.md`), and note `oracle_suite` Gate 3 additions (CAVP, zip-bomb, CRC, YAML error, empty track, `derive_from` cycle, `<110 Hz` bass verify).
6. **[P2] Citation / line-ref cleanup:** Fix `ursula_server.py` lines (`59-87` for `SWEDISH_WORD_MAP`, `630` for `active = m29`), reconcile `g2p.rs` entry count (`475`), add full arXiv URLs, add Du & Lu to APNet2 attribution, add `license` note for `Cargo.toml`.

GATE1_VERDICT: FAIL

---

## Re-Audit Verdict

- **Re-Auditor:** Fresh `GAP_AUDITOR` (`23fbdf83-33d5-4404-b9f0-704a41e557aa`), re-verifying all 6 required fixes across `DEEPREACH_BRIEF.md`, `STATE.md`, `BASELINE.md`, `HARVEST_LEDGER.json`, and `REA_ORACLE_SPEC.md`.
- **Verification Results:**
  1. **`DEEPREACH_BRIEF.md` — PASS:** `2403.00010` removed; `2403.05010` (RFWave) present with full `https://arxiv.org/abs/2403.05010` URL (alongside full URLs on all arXiv refs); misattributed `2508.14709` SVS bandwidth-extension claim removed and accurately disclaimed; `ursula_server.py:59-87` (`SWEDISH_WORD_MAP`), `ursula_server.py:630` (`active = m29 if m29 is not None else m22`), and `g2p.rs` (`475`-arm note) aligned; APNet2 (`arXiv:2311.11545`) updated to `Du, Lu, Ai & Ling 2023`.
  2. **`STATE.md` — PASS:** Line 18 accurately records `oracle auto PASS: 3/16 pass, 13 skip, 0 fail; --strict exits 1` (re-verified via `run_oracle.py` -> auto exit `0`, `--strict` exit `1`); line 6 stop-loss budget (`3 killed bets per subsystem / 90 minutes per subsystem (6 max total across run)`) matches `BASELINE.md`.
  3. **`BASELINE.md` — PASS:** Stop-loss budget aligned with `STATE.md`; HNR proxy discrepancy note added (`TOP_NOTCH_QUALITY_PLAN.md:163-164` vs `BASELINE.md` `play-note`, demoted from standalone auto-kill to review flag pending matched probe + listening check); hard `0` external runtime crate floor reconciled (`REIMPLEMENT` clean-room RFC 1951 or `ZIP_STORED` fast path, no `miniz_oxide` without explicit Gate 2 exemption); `#![no_std]` explicitly scoped as 1000x stretch target rather than Wave C blocker.
  4. **`HARVEST_LEDGER.json` — PASS:** Valid JSON, `19` entries (`REIMPLEMENT: 7`, `STRIP_AND_PORT: 6`, `ADOPT: 3`, `REJECT_BLOAT: 3`); `deflate/inflate` reconciled to `REIMPLEMENT` with `transitive_crates: 0` (clean-room RFC 1951 + mandatory RFC/zlib/corpus/fuzz gates, `miniz_oxide` restricted to explicit Gate 2 fallback); all `11` internal entries document that `crates/ursula-engine/Cargo.toml` currently omits a `license` field.
  5. **`REA_ORACLE_SPEC.md` — PASS:** §3.3 disambiguates canonical `sing-take` vs flag-dispatched `sing` (`--voice` + `.npz`/`.npy`/`.json` vs legacy positional); §1.7/§5.3 specify `articulationMs` precedence over frame-denominated `articulation` (with `44100/512` default fallback scaling); §5.4 adds the Gate 3 `oracle_suite` expansion checklist (NIST CAVP SHA-256 + boundaries, RFC 1951 dynamic-Huffman/zip-bomb/CRC/uppercase-hex, malformed YAML/non-UTF-8/empty `track.notes`/`derive_from` cycles, `<110 Hz` bass verify, legacy `ursula sing`/`--double-track`/`VOXFLOW1`/`VOXNSF01`, and routing flip gate).

GATE1_VERDICT: PASS
