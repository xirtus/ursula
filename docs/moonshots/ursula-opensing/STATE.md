# Moonshot State: ursula-opensing

- **Incumbent:** Ursula `5e62bc1` (`xirtus/ursula`, pure zero-dep Rust `VOXFLOW2` + `VOXVOC01` 48 kHz HNM) + Reference Spec `JagTheHero/opensing` (`v0.2.0`)
- **Target Triple / Host:** `aarch64-apple-darwin` (Apple M5) — hard `0` external runtime crates
- **Current Gate:** **ZERO_GAP_SIGNOFF**
- **Stop-Loss Budget:** 3 killed bets per subsystem / 90 minutes per subsystem (6 max total across run) (spent: 0 subsystems exhausted)

## Gate Ledger
| Gate | Status | Auditor Conv/Ref | Artifact | Notes |
| --- | --- | --- | --- | --- |
| Gate 1 (Spec) | PASS | `23fbdf83-33d5-4404-b9f0-704a41e557aa` | BASELINE, DEEPREACH, REA, HARVEST, GATE1_AUDIT | 0 P0 / 0 P1 after fixing 2 P0 arXiv refs + 6 P1 contradictions |
| Gate 2 (Bets) | PASS | Puppeteer micro-bench verdict | BLUEPRINT_COMPUTE, BLUEPRINT_PROTOCOL, GRAVEYARD_COMPUTE, GRAVEYARD_PROTOCOL | Crystallized M1, M2, M3, M4, M5c, M5p, M6, M7, M8-compat |
| Gate 3 (Zero-Gap) | PASS (`ZERO_GAP_SIGNOFF`) | `53df20fb-c32d-4d46-9436-6090205fa686` | `GATE3_AUDIT.md`, `oracle_suite/gate3_report.json` (29/29), `DELTA_TABLE.md` | 0 P0 / 0 P1 after guarding `vocos.rs`, `flow2.rs`, `main.rs` |

## Summary Metrics (Verified `--release`, Apple M5)
- **External crates (`cargo tree --edges normal`):** `0`
- **Release unit tests (`cargo test --release`):** `55/55 PASS`
- **Strict oracle suite (`oracle_suite/run_oracle.py --mode ursula --strict`):** `29/29 PASS` (0 fail, 0 skip)
- **Studio self-test (`studio/ursula_server.py --self-test`):** `PASS`
- **End-to-end `sing22_r8`:** `4299.57 ms` (`1.232x` RTF) → **`1096.53 ms` (`0.314x` RTF, `3.92x` faster, `3.04x` fewer instr)**
- **Model load (`play-note 0.05s`):** `260.84 ms` → **`56.90 ms` (`4.58x` faster)**
- **OpenSing `pack`:** `62.69 ms` (Python) → **`8.52 ms` (`7.36x` faster, pure Rust)**
- **Pitch verifier (`verify`, 5s 48 kHz):** **`12.67 ms`**, `0.36c` p50 / `2.98c` p99, `0/25` octave errors (`C2–C6`)

## Follow-Up (Phase 2 — Out of Scope for Zero-Dep Wave C)
- Offline PyTorch retraining of `VOXVOC02` (`n_harmonics=64/256`, `FLAG_CARRIER_COVERAGE_MASK = 1<<0`, `FLAG_NOISE_RESIDUAL_WEIGHT = 1<<1`, complex/wrapped-phase STFT loss, reference harmonicity target, clean 48 kHz human-weighted corpus). Note: align `BLUEPRINT_PROTOCOL.md` flag bit `1<<1` vs `1<<2` before writing trainer export.
- Review/resolve P2 notes in `GATE3_AUDIT.md` (align `studio/ursula_server.py` `DEFAULT_REFINE_SIGMA` `0.10 -> 0.08`, add `license` field to `Cargo.toml` + `LICENSE` file, tighten `load_take` JSON non-numeric rejection).
- Commit/push changes in `/Users/xmacbookm5/Projects/ursula` when ready (currently uncommitted).
