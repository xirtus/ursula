# Zero-Gap Audit Ledger — `ursula-echogram-omni`

- **Audit Gate:** Fresh adversarial `GAP_AUDITOR` pass on Wave 3 OMNI-ECHO trainer & forge wiring (`99dc4af`)
- **Closure Commit:** `b314ef2` (`fix(amok): close GAP_AUDITOR P1-1, P1-2, P2 in train_vocos_v2_omni_echogram.py`)
- **Current Balance:** **`0 P0` / `0 P1` / `0 P2` OPEN**

---

## Audit Findings & Closure Receipts

| ID | Severity | Target | Finding (Fresh `GAP_AUDITOR`) | Exact Fix (`b314ef2`) | Status |
|---|---|---|---|---|---|
| **P1-1** | **P1** | `python/train_vocos_v2_omni_echogram.py` (`parse_omni_source`) | In 4-field `--source name:path:weight:flag`, passing `"0"` or `"1"` as the 4th field was misparsed as `max_files=0` or `max_files=1` instead of `allow_up` boolean, and unrecognized non-integer tokens silently resolved to `allow_up=False` instead of failing fast. | Explicitly parse boolean tokens (`true/false/yes/no/up` and 4-field `0/1`) as `allow_up`, parse integer tokens as `max_files`, and raise `ValueError` on invalid 4th tokens. | **CLOSED** (`b314ef2`) |
| **P1-2** | **P1** | `python/train_vocos_v2_omni_echogram.py` (`main`) | `--init-pt` and `--init-bin` checked `args.init_pt.exists()` inside an `if/elif` chain, so a typo or missing checkpoint path silently fell through to random scratch initialization without error — risking an entire A100 run training from scratch unintentionally. | Split existence checks inside `if args.init_pt is not None:` and `elif args.init_bin is not None:` to raise `FileNotFoundError` immediately when the specified checkpoint file is missing. | **CLOSED** (`b314ef2`) |
| **P2-1** | **P2** | `python/train_vocos_v2_omni_echogram.py` (`DEFAULT_OMNI_SOURCES`) | Hardcoded `:1600` as a 4th field on every default source string, silently overriding `--max-files-per-source` CLI arguments when using default 4-domain sources. | Removed hardcoded `:1600` suffix from `DEFAULT_OMNI_SOURCES` so `--max-files-per-source` cleanly controls per-domain caps unless explicitly overridden in `--source`. | **CLOSED** (`b314ef2`) |

---

## Cynic Indictments → AMOK Cuts (Pre-Wave-3 Structural Proof)

| Cynic Indictment | Empirical Evidence | AMOK Cut / Resolution |
|---|---|---|
| **Mel-L1 alone misses HF buzz / void collapse** | `VOXVOC02-INST` step 4k→6k improved `tinysol` Mel-L1 (`0.2320 → 0.2243`) while `zcr_ratio` crept upward `1.191 → 1.280` without an `E_ih` loss. | Added differentiable `InterHarmonicVoidLoss (E_ih)` in `train_vocos_v2_omni_echogram.py` + `test_echogram_loss.py` (`0` extra Rust bytes). |
| **Single-domain models fail cross-domain generalization** | `VOXVOC01` suffered `2.6–3.1×` ZCR and `-2.08 to -2.86 dB/oct` `E_ih` tilt; `VOXVOC02-P2` showed `+2.68 dB` 4–12 kHz bias on VCTK vs `+0.49 dB` on GTSinger. | Unified 4-domain OMNI mix (`GTSinger 35%`, `VCTK 20%`, `TinySOL 25%`, `GuitarSet 20%`) + frozen `WavLM-base`. |
| **Unmeasured temporal & piriform regressions** | ECHOGRAM + `SomaAudioJepa` revealed P2's `transition_surprise_mean` rose `+55%` (`0.1678 → 0.2599`) and piriform shadow (`E_cp`, 4.3–5.2 kHz) accounted for `66%` (`3.28 / 4.99`) of remaining penalty. | Wired batched ECHOGRAM + `SomaAudioJepa` verification gate directly into `scripts/ursula_colab_forge.py` and targeted both in Wave 3. |
