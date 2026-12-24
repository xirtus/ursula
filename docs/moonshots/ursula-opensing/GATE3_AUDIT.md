# Gate 3 Adversarial Audit: `ursula-opensing`

> **Auditor:** Fresh `GAP_AUDITOR` (zero shared history with Wave A/B/C authors)
> **Template:** Bunraku Moonshot Template #7 (`references/templates.md`)
> **Scope:** `/Users/xmacbookm5/Projects/ursula/crates/ursula-engine/{Cargo.toml,src/*.rs}`, `studio/ursula_server.py`, `docs/moonshots/ursula-opensing/{REA_ORACLE_SPEC.md,BASELINE.md,DELTA_TABLE.md,oracle_suite/run_oracle.py,oracle_suite/gate3_report.json}`
> **Code Modified:** None (read-only audit).

---

## Executive Summary

**0 P0 / 3 P1** (+ 7 P2 notes). Parity, zero-dependency budget, unsafe soundness, stub-freedom, and benchmark honesty are strong (`29/29` strict oracle pass, `55/55` release unit tests pass, `studio/ursula_server.py --self-test` pass, `0` external crates, every `unsafe` block verified sound). However, three genuine **P1 panic/OOM safety defects** remain reachable from malformed binary headers or valid custom-`n_phonemes` models + takes, so Gate 3 **FAILS** until those 3 lines are guarded.

| Criterion (Template #7) | Status | Summary |
| --- | --- | --- |
| 1. Parity | PASS (with P2 notes) | `run_oracle.py --mode ursula --strict` 29/29 (`rc=0`), `cargo test --release` 55/55 (`rc=0`), `ursula_server.py --self-test` (`rc=0`). `--refine-sigma` CLI/doc/Flow2 unified to `0.08`. |
| 2. No Stubs | PASS (with P2 note) | 0 `todo!`/`unimplemented!`/`TODO`/`FIXME`/`XXX`/`HACK`; `let _ =` restricted to cleanup, infallible `String` formatting, `?`-propagated check, and 1 unused var. Minor silent JSON coercion in `load_take` (P2). |
| 3. Error & Panic Safety | **FAIL (3 P1)** | 0 `unwrap()`/`expect()` in 9/13 modules; remaining hits are internal invariants. **3 P1s:** unbounded `Vec::with_capacity` from untrusted `u32` header in `vocos.rs:1638` and `flow2.rs:579`, plus unchecked `ph_id < n_phonemes` slice panic in `main.rs:2002-2004`. |
| 4. Soundness | PASS | Every `unsafe` block across `f16.rs`, `nn.rs`, `vocos.rs`, `flow2.rs`, `osing.rs` verified for alignment, aliasing, lifetime, bounds, `target_feature`, and runtime feature detection. |
| 5. Dependency Budget | PASS (with P2 note) | `cargo tree --edges normal`: strictly `0` external crates; `otool -L`: only `libSystem.B.dylib`; zero GPL `cmudict`. `Cargo.toml` lacks `license` field and repo lacks `LICENSE` (P2). |
| 6. Benchmark Integrity | PASS (with P2 note) | Release flags, variance (`min`/`p50`/`p99`/`max`), Pass 1 contention spike, regressions, and host-vs-target caveat explicitly disclosed. Unit typo `+553.1 KiB` / `+503.4 KiB` vs true `+540.1 KiB` / `+491.6 KiB` in `DELTA_TABLE.md:18-19` (P2). |
| 7. Hygiene | PASS (with P2 note) | No `.worktrees/` directory or stray repo temp files; `crates/ursula-engine/target` is `13M`. Leftover `/tmp/moonshot-ursula-opensing-benches` (`35M`) should be removed after sign-off (P2). |

---

## P0 / P1 Findings (Must Fix Before Gate 3 Sign-Off)

### P1-1: Unbounded `Vec::with_capacity(n_blocks)` from untrusted `VOXVOC01`/`VOXVOC02` header
- **Location:** `crates/ursula-engine/src/vocos.rs:1638`
- **Issue:** `n_blocks` is read directly as a `u32` from the untrusted 64-byte header (`vocos.rs:1561`) with zero upper bound before `let mut blocks = Vec::with_capacity(n_blocks);`.
- **Empirical Evidence:** Tested an 80-byte crafted `VOXVOC01` (`n_mels=0, dim=1, hidden_dim=1, n_blocks=0xFFFFFFFF, dw_kernel=1, embed_kernel=1, n_fft=2, hop=2, sr=1, in_channels=2, head_out_dim=8`). On macOS arm64, `vm_allocate` lazily overcommits virtual space (standalone `rustc -O` probe confirmed `Vec::with_capacity(0xFFFFFFFF)` returns `cap=4294967295 bytes=824633720640`), so macOS happened to reach EOF (`rc=1`, `3.3 MiB` RSS) — **on non-overcommit Linux (`vm.overcommit_memory=2` / cgroups), Windows, or 32-bit targets (where `usize` multiply overflows), an 80-byte crafted `.bin` immediately aborts/OOM-panics.**
- **Fix:** Validate `n_blocks` against remaining bytes (`(data.len().saturating_sub(cur)) / min_block_bytes`) and/or a sane cap (e.g., `MAX_VOCOS_BLOCKS = 256`), and prefer `Vec::try_reserve_exact` (matching `wav.rs:582`).

### P1-2: Unbounded `Vec::with_capacity(header.n_layers)` from untrusted `VOXFLOW2` header
- **Location:** `crates/ursula-engine/src/flow2.rs:579`
- **Issue:** `header.n_layers` is read as an arbitrary `u32` (`flow2.rs:549`), is not bounded by `VoxFlow2Header::validate()` (`flow2.rs:92-135`), and is passed straight to `let mut layers = Vec::with_capacity(header.n_layers);`.
- **Impact:** Same as P1-1 — a small crafted `VOXFLOW2` file (`~207 KB` prefix with `n_layers = 0xFFFFFFFF`) requests hundreds of GiB before EOF is detected, causing immediate OOM abort / capacity-overflow panic on non-overcommit allocators or 32-bit targets. *(By contrast, `flow.rs` validates `pros_blocks == 4 && mel_blocks == 6`, and `nsf.rs` hardcodes `4` stages.)*
- **Fix:** Bound `header.n_layers` in `VoxFlow2Header::validate()` / against `(data.len().saturating_sub(cur)) / min_layer_bytes` (e.g., `MAX_FLOW2_LAYERS = 128`) before `Vec::with_capacity`, or use `try_reserve_exact`.

### P1-3: Slice index-out-of-bounds panic in `cmd_sing_take` for custom `VOXFLOW2` with `n_phonemes < 42`
- **Location:** `crates/ursula-engine/src/main.rs:2002-2004` (and hardcoded `42` bounds at `main.rs:1714`, `main.rs:1798`)
- **Issue:** `VoxFlow2Header::validate()` (`flow2.rs:94`) permits any `n_phonemes >= 1`. However, `load_take` hardcodes `id < 42` (`main.rs:1714` JSON, `main.rs:1798` NPZ), and `cmd_sing_take` slices `&m.phoneme_emb[prev_id * ph_dim..(prev_id + 1) * ph_dim]`, `cur_id`, and `next_id` directly at `main.rs:2002-2004` without checking `< m.header.n_phonemes`.
- **Impact:** Pairing a valid `VOXFLOW2` model with `n_phonemes = 10` and a take containing `ph_id = 20` passes validation and panics at runtime with slice index out of bounds. *(Note: `singer_id` is safe because `validate_model_pair` checks `singer_id < acoustic.n_singers()`.)*
- **Fix:** Check every `ph_id < m.header.n_phonemes` (and `< m.header.n_phonemes` for `Flow1` as well) in `cmd_sing_take` before indexing `phoneme_emb`, returning `Err(...)` cleanly.

---

## P2 Observations & Non-Blocking Notes

1. **Silent JSON coercion in `load_take` (`crates/ursula-engine/src/main.rs:1721,1727,1744`):** `take.json` maps non-numeric `f0_hz`/`semis` elements via `.as_f64().unwrap_or(0.0)` and `loud` elements via `.as_f64().unwrap_or(1.0)` instead of returning a validation error.
2. **`studio/ursula_server.py:57` default sigma mismatch:** `DEFAULT_REFINE_SIGMA = 0.10`, whereas Rust CLI & `Flow2Params::default()` are unified at `0.08` (`main.rs:378,388,1173,1982,2144,2304,2447`, `flow2.rs:166,181,2019`). `DEFAULT_REFINE_STEPS = 0` matches `ursula-hnm`.
3. **`sing-take` / `sing --voice` minor UX gaps (`crates/ursula-engine/src/main.rs:361,368,1757-1762,2698`):**
   - `print_usage()` advertises `<take.npz|take.npy|take.json>`, but `load_take` unconditionally rejects single `.npy` files (`single .npy file lacks paired ph_ids + semis/f0_hz arrays`).
   - `main.rs:2698` routes any `sing` invocation containing exact token `--voice` to `cmd_sing_take` without checking that the first positional arg ends in `.npz`/`.npy`/`.json` (as specified in `REA_ORACLE_SPEC.md` §3.3). Misrouted legacy invocations still fail cleanly with `rc=1` usage error.
4. **Missing `license` metadata (`crates/ursula-engine/Cargo.toml`):** `[package]` omits `license` / `license-file`, and `/Users/xmacbookm5/Projects/ursula/LICENSE` does not exist.
5. **`DELTA_TABLE.md:18-19` KB/KiB unit label typo:** Unstripped delta `1,303,904 - 750,848 = 553,056 B = +540.1 KiB` is written as `+553.1 KiB`; stripped delta `1,146,016 - 642,592 = 503,424 B = +491.6 KiB` is written as `+503.4 KiB` (divided by `1000` instead of `1024`). All other 29 ratios checked match `BASELINE.md` within `±0.01x` rounding.
6. **Leftover scratch directory:** `/tmp/moonshot-ursula-opensing-benches` (`35M`, `arch1/` + `arch2/`) remains in `/tmp`. (`/tmp/moonshot-inverse-subd*` belong to a separate concurrent moonshot and were not touched.)
7. **Oracle coverage scope notes & doc placement:**
   - `osing.rs:184`: `// SAFETY:` comment sits inside the function body (`L190-194`) rather than as a `# Safety` rustdoc section on `unsafe fn compress_block_aarch64_sha2` (invariants themselves are accurate).
   - `f16.rs:398`: `count.checked_mul(2).unwrap()` is unreachable for `&[u16]` (byte length `<= isize::MAX`), though `count * 2` or returning `Result` eliminates the textual `.unwrap()`.
   - `flow.rs:283-284`, `flow2.rs:561-562`, `nsf.rs:208`, `vocos.rs:728,915`: unchecked `u32 * u32` before `read_f16_vec` cannot overflow on 64-bit targets, but `checked_mul` improves 32-bit portability.
   - `oracle_suite` does not run OpenSing Python `render`/`verify` differential offline (missing `numpy`/`scipy`), and tests `ursula_sing_take_npz_and_flag_dispatch` with a `ZIP_STORED` `.npz` (deflate path is covered by `archive_deflate_dynamic_huffman`). `take.json` and `verify` on derived tracks with `transpose` are covered in Rust unit tests (`verify::tests::test_issue_detection_preroll_vowel_core_and_derived_track`) rather than `run_oracle.py`.
   - `DELTA_TABLE.md` reports full CLI subprocess end-to-end workloads (no standalone `black_box` micro-benches cited, so DCE risk does not apply to the reported numbers).

---

## Detailed Audit Log

### 1. Empirical Verifier Commands
- `python3 docs/moonshots/ursula-opensing/oracle_suite/run_oracle.py --mode ursula --strict` -> **`rc=0`**, `total=29, passed=29, failed=0, skipped_unsupported=0`.
- `cargo test --release` (in `crates/ursula-engine`) -> **`rc=0`**, `55 passed; 0 failed; 0 ignored; finished in 1.89s`.
- `python3 studio/ursula_server.py --self-test` -> **`rc=0`**, `SELF-TEST PASS: 0..21->ursula_flow2_22.bin, 22..28->ursula_flow2_29.bin (preview), overrides/allowlist/wav_format/f32-hdr ok, DEFAULT_REFINE_STEPS=0, DEFAULT_REFINE_SIGMA=0.1, cli_wav_format=True`.
- `cargo tree --edges normal` (in `crates/ursula-engine`) -> **`rc=0`**, `ursula-engine v0.2.0` (`0` external runtime crates).
- `otool -L crates/ursula-engine/target/release/ursula` -> `/usr/lib/libSystem.B.dylib` only.
- Malformed header probe (`VOXVOC01 n_blocks=0xFFFFFFFF`, `VOXFLOW2 n_layers=0xFFFFFFFF`, `vocode-vocos n_frames=u64::MAX`) -> `rc=1` on macOS due to lazy `vm_allocate` overcommit; standalone `rustc -O` probe confirmed `Vec::with_capacity(0xFFFFFFFF)` allocates `824,633,720,640` bytes (`P1-1`, `P1-2`).

### 2. Production `unwrap()` / `expect()` Scan (excluding `#[cfg(test)]`)
- `expression.rs`: 0
- `flow.rs`: 0
- `g2p.rs`: 0
- `json.rs`: 0
- `lib.rs`: 0
- `main.rs`: 0
- `nsf.rs`: 0
- `oscore.rs`: 0
- `osing.rs`: 0
- `synth_dsp.rs`: 0
- `verify.rs`: 0
- `wav.rs`: 0
- `f16.rs`: 4 (`L237` exact 65,536-entry LUT `expect`; `L321` doc comment; `L325` `debug_assert!`; `L398` `&[u16]` len * 2 cannot overflow `usize`)
- `flow2.rs`: 2 (`L1589, L1591` internal conv/tensor overflow `expect`)
- `nn.rs`: 3 (`L439, L445, L452` internal linear dim overflow `expect`)
- `vocos.rs`: 7 (`L748, L770, L771, L799, L938, L943, L947` internal dwconv/linear dim overflow `expect`)

### 3. `unsafe` Block Inventory (All Verified Sound)
- `f16.rs`: `L189` (`as_aligned_u16`, alignment + LE checked), `L217` (`decode_to_vec`, writes all `0..len` before `set_len`), `L258/L265/L291/L310` (`decode_f16_neon_fcvtl_raw`, `fp16` gated, `options(nostack, preserves_flags)`), `L324/L330/L343/L352/L380/L397/L401/L444/L493` (bounds + LE + non-overlap + `fp16` runtime check).
- `nn.rs`: `L629` (`linear_neon_4x4_f32`, mandatory NEON, `validate_linear_dims`), `L836/L871/L1163` (`linear_neon_f16_rowmajor_4x4`, `fp16` runtime check, distinct `lateout` vregs, `options(nostack, readonly, preserves_flags)`).
- `vocos.rs`: `L862` (`dwconv_pretransposed_neon`), `L1030` (`Linear::forward_frame_major_neon`), `L1446` (NEON phasor ladder, `1 <= h_min <= h_max_any <= n_harm`, `n+4 <= n_samples`).
- `flow2.rs`: `L1610` (`dilated_resblock_fm_fused`, `c % 8 == 0`, overflow-checked asserts), `L1822` (`row_mean_inv_std`, `c_vec <= c`).
- `osing.rs`: `L184/L305` (`compress_block_aarch64_sha2`, `#[target_feature(enable = "sha2")]`, runtime `is_aarch64_feature_detected!("sha2")`, fixed-size `[u32; 8]`/`[u8; 64]`/`K256`).

### 4. Stub / Silent Error / GPL Scan
- Zero `todo!`, `unimplemented!`, `TODO`, `FIXME`, `XXX`, `HACK` in `crates/ursula-engine/src/*.rs` and `studio/ursula_server.py`.
- Zero `cmudict` code or GPL dependencies (`g2p.rs:1670` and `oscore.rs:4` only state absence of GPL `cmudict`).
- `studio/ursula_server.py` `mock_models` appears strictly inside `--self-test` (`L1677`).

### 5. `DELTA_TABLE.md` Verification
- Binary size verified on disk: `crates/ursula-engine/target/release/ursula` = `1,303,904 B` (matches `DELTA_TABLE.md`).
- 29/31 arithmetic checks matched `BASELINE.md` within `±0.01x` rounding; the 2 mismatches are KB-vs-KiB delta labels at `DELTA_TABLE.md:18-19` (`+553.1 KiB` should be `+540.1 KiB`; `+503.4 KiB` should be `+491.6 KiB`).

### 6. Hygiene Check
- `/Users/xmacbookm5/Projects/ursula/.worktrees`: absent.
- `/Users/xmacbookm5/Projects/ursula/crates/ursula-engine/target`: `13M`.
- `/tmp/moonshot-ursula-opensing-benches`: `35M` leftover directory (`arch1`, `arch2`).
- `git status -s`: expected uncommitted Wave A–C edits (`f16.rs`, `flow2.rs`, `g2p.rs`, `lib.rs`, `main.rs`, `nn.rs`, `vocos.rs`, `wav.rs`, `ursula_server.py`) and new files (`expression.rs`, `json.rs`, `oscore.rs`, `osing.rs`, `synth_dsp.rs`, `verify.rs`, `docs/TOP_NOTCH_QUALITY_PLAN.md`, `docs/moonshots/`).

---

## Required Fixes to Flip Verdict to `PASS`

1. `crates/ursula-engine/src/vocos.rs:1638` — bound `n_blocks` against remaining file bytes / sane cap before `Vec::with_capacity(n_blocks)` (or `try_reserve_exact`).
2. `crates/ursula-engine/src/flow2.rs:579` — bound `header.n_layers` in `VoxFlow2Header::validate()` / against remaining file bytes before `Vec::with_capacity(header.n_layers)` (or `try_reserve_exact`).
3. `crates/ursula-engine/src/main.rs:2002-2004` (and `L1714`, `L1798`) — verify `ph_id < acoustic.n_phonemes()` before slicing `phoneme_emb` in `cmd_sing_take`.

GATE3_VERDICT: FAIL

---

## Re-Audit Verdict

Fresh adversarial re-audit verified all 3 P1 fixes and P2 hygiene/documentation items closed (zero source files modified):

1. **P1-1 (`crates/ursula-engine/src/vocos.rs:1636-1657`):** Closed. `n_blocks` is bounded by `MAX_VOCOS_BLOCKS = 256` and `rem_bytes / min_block_bytes` (`dim.saturating_mul(2)`), followed by `Vec::new()` + `blocks.try_reserve_exact(n_blocks)` (no unbounded `Vec::with_capacity`).
2. **P1-2 (`crates/ursula-engine/src/flow2.rs:576-598`):** Closed. `header.n_layers` is bounded by `MAX_FLOW2_LAYERS = 128` and `rem_bytes / min_layer_bytes` (`header.d_model.saturating_mul(2)`), followed by `Vec::new()` + `layers.try_reserve_exact(header.n_layers)` (no unbounded `Vec::with_capacity`).
3. **P1-3 (`crates/ursula-engine/src/main.rs:1992-2016`):** Closed. `cmd_sing_take` verifies `PH_SIL < n_phonemes` and `prev_id < n_phonemes && cur_id < n_phonemes && next_id < n_phonemes` for every frame before slicing `m.phoneme_emb`.
4. **P2-5 (`docs/moonshots/ursula-opensing/DELTA_TABLE.md:18-19`):** Closed. Binary size deltas corrected to `+540.1 KiB` (unstripped, `1,303,904 B`) and `+491.6 KiB` (stripped, `1,146,016 B`).
5. **P2-6 (`/tmp/moonshot-ursula-opensing-benches`):** Closed. Scratch benchmark directory removed (`No such file or directory`).
6. **Oracle & Dependencies:** `docs/moonshots/ursula-opensing/oracle_suite/gate3_report.json` (`2026-12-23 20:51:54`, post-`20:50:00` release rebuild) reports `ok: true`, `total: 29, passed: 29, failed: 0, skipped_unsupported: 0`. `cargo tree --manifest-path /Users/xmacbookm5/Projects/ursula/crates/ursula-engine/Cargo.toml --edges normal` confirms `0` external runtime crates (`ursula-engine v0.2.0` only).

GATE3_VERDICT: PASS
