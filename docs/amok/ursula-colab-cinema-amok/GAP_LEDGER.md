# GAP Ledger — `ursula-colab-cinema-amok`

## Live Run Findings (C0 Fetch on Tesla T4)
| ID | Severity | Area | Finding | Disposition |
| :--- | :---: | :--- | :--- | :--- |
| **L1** | P1 | `colab_fetch_cinema_speech.py` (`lj_speech`) | `keithito/lj_speech` fails under `datasets>=4` (`Dataset scripts are no longer supported`). | Fix locally in Wave 2 (use `hf_repo_files`/tarball or parquet mirror). |
| **L2** | P1 | `colab_fetch_cinema_speech.py` (`emovdb`) | `Abhinay45/EmovDB` has unsupported layout for `load_dataset`. | Fix locally in Wave 2 (switch to `hf_repo_files` or alternate mirror). |
| **L3** | P1 | `colab_fetch_cinema_speech.py` (`story_tts`) | `Arsenal/StoryTTS` raises `ValueError: Invalid string class label StoryTTS@...` via streaming `load_dataset`; ships `StoryTTS.zip` (5.4 GB) directly. | Fix locally in Wave 2 (`hf_hub_download` zip backend). |
| **L4** | P2 | `colab_fetch_cinema_speech.py` (`voice_acting_pipeline`) | Unauthenticated 450 MB tar shards download slowly (~3-8 min/tar). | Banked **30** clips; add `HF_TOKEN` note & per-source timeout. |
| **L5** | P2 | `colab_fetch_cinema_speech.py` (`archive_otr`, `archive_noir`) | `archive_otr` banked **20** real radio-drama clips before 120s timeout; `archive_noir` timed out searching/downloading. | Add per-item HTTP timeout + larger `--sources archive_otr` budget for full run. |
| **L6** | INFO | Colab GPU Pool | `A100/L4/G4/H100` returned HTTP `503 Service Unavailable`; `T4` (15.36 GiB, `torch 2.14.1+cu130`) provisioned cleanly. | Running `C1 (2500) -> C3 (3000) -> C2 (clean-only)` on Tesla T4 FP32/AMP. |
