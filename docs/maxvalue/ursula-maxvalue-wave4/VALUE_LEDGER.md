# MaxValue Ledger — `ursula-maxvalue-wave4`

- **Updated:** 2026-12-27T02:39-06:00
- **Live Phase 0 Findings:**
  - Sibling Colab session `instinct-apex` is active — leave completely untouched.
  - `no open pull requests in xirtus/ursula` — zero PR conflict.
  - **`c1_ms = 544 ms` is now `48.4%` of total `ursula speak` runtime** (`voice_dna.rs` `Ursspk01ModelFile` uses scalar loops with zero AMX/NEON!).
  - **`--save-speaker-emb` / `--speaker-emb`** eliminates repeated `--ref` extraction for NPC dialogue lines (`→ ~0.16× RTF` = `6×+` RT!).
  - **`ursula_speak` MCP tool** unlocks 1-call offline 48 kHz neural speech + `#5` `--sounds` CSV across SexOS/Foreplay/Claude/Gemini/Codex/DeepSeek!
- **EV Threshold:** `EV >= 10`.

## Ranked Wave 4 Portfolio (Strictly Disjoint Files)
| Rank | ID | Slice | Route | Impact | Unlock | Prob | Cost | EV | Owned Files | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | **W4-1** | `C1` `URSSPK01` AMX `cblas_sgemm` + NEON speedup (`544 ms → ~20 ms` target!) | `kintsugi` | 5 | 5 | 5 | 1 | **125.0** | `crates/ursula-engine/src/voice_dna.rs` | `IN_PROGRESS` |
| 2 | **W4-2** | `ursula speak` `--save-speaker-emb` / `--speaker-emb` binary/JSON cache + public `synthesize_speak()` API | `kintsugi` + `amok` | 5 | 4 | 5 | 1 | **100.0** | `crates/ursula-engine/src/speak.rs` | `IN_PROGRESS` |
| 3 | **W4-3** | Expose `ursula_speak` native MCP tool (11 tools total, zero external crates) | `amok` | 4 | 5 | 5 | 2 | **50.0** | `crates/ursula-engine/src/mcp.rs` | `IN_PROGRESS` |
| 4 | **W4-4** | Re-bench live `ursula speak` M5, run fresh zero-history `GAP_AUDITOR`, build standalone `review.html`, push clean branch + `#889` comms update | `gaps-auditor` | 4 | 4 | 5 | 2 | **40.0** | `docs/amok/ursula-maxvalue-wave4/` | `QUEUED` |
