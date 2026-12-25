# MaxValue EV Ledger — `ursula-breakthrough` (Final — Stage 8 Complete)

- **Repo:** `/Users/xmacbookm5/Projects/ursula` (`135/135` `--release` tests PASS, `0` warnings, `0` external crates)
- **Artifacts:** [BASELINE.md](../../moonshots/ursula-breakthrough/BASELINE.md) · [DEEPREACH_BRIEF.md](../../moonshots/ursula-breakthrough/DEEPREACH_BRIEF.md) · [HARVEST_LEDGER.json](../../moonshots/ursula-breakthrough/HARVEST_LEDGER.json) · [MOONSHOT_BLUEPRINT.md](../../moonshots/ursula-breakthrough/MOONSHOT_BLUEPRINT.md) · [MEGAWAVE_PLAN.md](../../megawaves/ursula-breakthrough/MEGAWAVE_PLAN.md) · [CYNIC_TRIAL.md](../../audits/ursula-breakthrough/CYNIC_TRIAL.md) · [STATE.md](../../moonshots/ursula-breakthrough/STATE.md) · [review.html](../../amok/ursula-breakthrough/review.html)

## All 4 Moonshot Wild Bets + All 6 Stage-6 Cynic Blockers — 100% CLOSED

| ID | EV | Status | Verified Result |
|---|---:|---|---|
| `M-AMX` | **125.0** | **DONE (Stage 3 + 7)** | Zero-crate macOS `Accelerate.framework` `cblas_sgemm$NEWLAPACK` + zero-alloc arenas + NEON HNM/GLU/DWConv + `fast_exp_f32x4` NaN preservation: **`11.01 ms` `T=170` min (`368.3 GFLOP/s`), `48.66 ms` `T=704` min (`435.0 GFLOP/s`)**, `0` Cargo crates. |
| `M-STREAM` | **62.5** | **DONE (Stage 4 + 7 + 8)** | Zero-retrain `StreamingVocos` & `StreamingVocosOwned` (`Arc<VoxVocosModel>`) + `ursula_stream_{create,push,flush,destroy}` C-ABI: **`1.249 ms` first-chunk compute (`11.249 ms` live TTFA), `-59.85 dB` seam residual, `CLEAN`**. |
| `M-SVC` | **62.5** | **DONE (Stage 4 + 7 + 8)** | Exact `40..18000 Hz` HTK-Slaney 80-Mel (`presets.rs` formant grid aligned!) + 4-thread `100 Hz` MPM-FFT F0 (`6.28 ms`!) + `ursula svc` CLI + MCP Tool #8 `ursula_svc` + `ursula_svc_pcm` C-ABI + Studio `POST /api/svc` (**`20 ms` resident FFI `CLEAN`**). |
| `M-MORPH` | **50.0** | **DONE (Stage 4 + 8)** | Per-frame `MorphControl` (2D bilinear `aa/iy/eh/uw`, speaker ramp, pitch-bend) + additive `ursula_engine_synthesize_pcm_v2_morph` C-ABI + opt-in `#btnVowelXyMorph` in Studio (Cynic Blocker #1 eliminated; `0.0 ms` load on both default and morph requests). |
| `K-WAV16` | **40.0** | **DONE (Stage 8)** | Zero-alloc `ursula_pcm_to_wav16` C-ABI replacing Studio's Python per-sample loop: `33.53 ms → 0.087 ms` (**383.9× faster**, `1.01×` DRAM floor). |

## Next Frontier (`NEXT_WAVE` / `TRUE_LONG_POLE`)
- `NEXT_WAVE`: Thin AUv3 / CLAP plugin over `ursula_stream_*` C-ABI, interactive piano-roll curve automation (`G10`), expanded EN/SV/JA G2P dictionaries (`G14`).
- `TRUE_LONG_POLE`: Causal Conformer (`VOXFLOW3-Stream`) & Colab GPU MeanFlow pretraining (`G21`).
