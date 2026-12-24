# AMOK State — Ursula ECHOGRAM + OMNI Wave 3 (`ursula-echogram-omni`)

- **Workspace:** `/Users/xmacbookm5/Projects/ursula`
- **Branch / HEAD:** `main` @ `b314ef2` (`fix(amok): close GAP_AUDITOR P1-1, P1-2, P2 in train_vocos_v2_omni_echogram.py`)
- **Phase:** **Phase 4 Complete** (Visual Proof & Standalone HTML Review Delivered) — **GPU Wave 3 Live** (`VOXVOC02-OMNI-ECHO`)
- **Gap Gate Status:** **`0 P0 / 0 P1 / 0 P2` OPEN** (all 3 `GAP_AUDITOR` findings closed in `b314ef2`)

---

## Executive Snapshot

| Dimension | Verified Result |
|---|---|
| **Runtime Engine** | Pure zero-dep Rust 48 kHz HNM-Vocos (`0` external crates, `1.09 MiB` release binary) |
| **CPU Speed (M5)** | `0.314×` RTF (`3.92×` faster than baseline) |
| **Model Footprint** | `19.9 MB` `VOXVOC02` binary weights (`0` extra Rust bytes for WavLM + `E_ih` training losses) |
| **ECHOGRAM Audit (`VOXVOC02-P2`)** | **`95.01 / 100`** (`8/8 CLEAN`, `0` `VACUUM_VOID`, `0` `WHITE_HISS_OVERSHOOT`, `0` `SPLICE_POPS`, `0` `CLIPPED`) |
| **SomaAudioJepa (`VOXVOC02-P2`)** | **`-10.7%` CE on GTSinger** (`1.8481 → 1.6495`), `-9.2%` overall (`1.8481 → 1.6784`), `mel_l1_db` `-35.7%`, `wf_skew_err` `-23.4%` |
| **Studio & Preset Vault** | 18-voice Preset Vault & Prompt-to-Sliders wired in `studio/index.html` (`668c46e`) |

---

## Wave & Slice Status

| Slice / Wave | Commit / Artifact | Status | Key Outcome |
|---|---|---|---|
| **Baseline Audit** | `99dc4af` / [`BASELINE_ECHOGRAM_JEPA.md`](./BASELINE_ECHOGRAM_JEPA.md) | **DONE** | Audited 14 A/B pairs (`Probe` + `P2`) + 6 `ursula sing` renders (`VOXVOC01` / `Probe` / `P2`) with ECHOGRAM v1 + `SomaAudioJepa`. |
| **OMNI-ECHO Trainer** | `99dc4af` / [`train_vocos_v2_omni_echogram.py`](../../../python/train_vocos_v2_omni_echogram.py) | **DONE** | Unified 4-domain (`GTSinger` + `VCTK` + `TinySOL` + `GuitarSet`) + differentiable `InterHarmonicVoidLoss (E_ih)` + frozen `WavLM`. |
| **Colab Forge Bridge** | `99dc4af` / [`ursula_colab_forge.py`](../../../scripts/ursula_colab_forge.py) | **DONE** | Pure-stdlib Colab orchestration + batched `pms-education/tools/jepa_opt` ECHOGRAM + `SomaAudioJepa` gate. |
| **Fresh `GAP_AUDITOR` Gate** | `b314ef2` / [`GAP_LEDGER.md`](./GAP_LEDGER.md) | **CLOSED** | Caught & closed `P1-1` (`parse_omni_source`), `P1-2` (fail-fast `--init-pt`/`--init-bin`), and `P2` (`DEFAULT_OMNI_SOURCES`). |
| **GPU Wave 3 Training** | `VOXVOC02-OMNI-ECHO` | **LIVE** | Running unified 4-domain + `E_ih` + frozen `WavLM` on Colab A100; targets P2's `trans_surp` (+55%), VCTK HF bias (+2.68 dB), and piriform shadow (66% of penalty). |
| **Phase 4 Visual Proof** | [`review.html`](./review.html) | **DONE** | Self-contained dark-liquid-glass HTML review with inline SVG charts, VST v2 mockups, ecosystem map, and zero-gap ledger. |

---

## Artifacts in This Directory

- [`review.html`](./review.html) — Standalone dark-liquid-glass project review (zero external CDNs)
- [`BASELINE_ECHOGRAM_JEPA.md`](./BASELINE_ECHOGRAM_JEPA.md) — Human-readable ECHOGRAM + SomaAudioJepa baseline report
- [`BASELINE_ECHOGRAM_JEPA.json`](./BASELINE_ECHOGRAM_JEPA.json) — Full machine-readable per-pair and per-render audit JSON
- [`ECOSYSTEM_MAP.md`](./ECOSYSTEM_MAP.md) — `Ursula ↔ PMS ↔ VOX ↔ Soma` integration contract and asset inventory
- [`GAP_LEDGER.md`](./GAP_LEDGER.md) — Fresh `GAP_AUDITOR` findings and exact closure receipts
