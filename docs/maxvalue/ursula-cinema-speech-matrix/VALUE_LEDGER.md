# MaxValue Ledger — `ursula-cinema-speech-matrix`

- **Updated:** 2026-12-26T16:22-06:00
- **Goal:** Prepare and launch **Colab A100** training for **realistic human speech across Cinema, Television, Classic Movies, Radio Dramas, Audiobooks (Books-on-Tape), and Expressive Character Acting** — with zero dead HF mirrors, zero sample-rate drop bugs, and an acoustic firewall protecting Studio-Glass 48 kHz vocoder fidelity.
- **EV Threshold:** `EV >= 10` (`EV = (User_Impact * Ecosystem_Unlock * Ship_Probability) / Critical_Path_Cost`).
- **Hard Guardrails:** `0` external crates in `crates/ursula-engine/Cargo.toml`; protect sibling Colab session `soma-gpu-rsi`; keep all weights/WAVs/tars out of git.

## Live Audit Findings (Pre-Launch Blockers Caught)
1. **`mythicinmemory/libritts_r_filtered` -> HTTP 401 Unauthorized** (replaced by `parler-tts/libritts_r_filtered` + `parler-tts/libritts_r_filtered-speaker-descriptions`).
2. **`vt57299/vctk` -> empty repo** (only `README.md` + `.gitattributes`; replaced by `sanchit-gandhi/vctk`).
3. **`basis-ai/basis-global-emotions` -> manual gate**; **`amphion/Emilia-Dataset` -> auto gate** (needs HF token).
4. **`train_ursula_uni_speech_cuda.py` silently dropped all `sr != 48000` clips** in both `.tar` shard loading and speech manifest batching, lacked `--shard-manifest` in `--mode speech`, and left `phoneme_ids` zeroed when only `text` is present.
5. **`run_colab_voice_matrix.sh` C2** called `train_voxvoc03_128_gan.py` without `--allow-all-voices --allow-resample` (would reject VCTK/GTSinger and all non-48 kHz WAVs!).

## Ranked Wave 1 Portfolio (Strictly Disjoint Files)
| Rank | ID | Slice | Route | Impact | Unlock | Prob | Cost | EV | Owned Files | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | **M1** | Fix CUDA trainer resampling, `--mode speech` shard loader, text→phoneme fallback | `kintsugi` | 5 | 5 | 5 | 1 | **125.0** | `python/train_ursula_uni_speech_cuda.py`, `python/test_ursula_uni_speech_cuda.py` | `DONE (7/7 PASS)` |
| 2 | **M2** | Update live HF/Archive.org Cinema, TV, Radio Drama & Audiobook registry + `acoustic_role` firewall | `megawave` + `kintsugi` | 5 | 5 | 5 | 2 | **62.5** | `scripts/build_voice_matrix_corpus.py`, `scripts/test_build_voice_matrix_corpus.py` | `DONE (8/8 PASS)` |
| 3 | **M3+M4** | Turnkey Colab Cinema/Audiobook fetcher + ffmpeg dialogue/SNR cleaner + C2 `--allow-all-voices --allow-resample` & clean/acting split | `kintsugi` + `amok` | 5 | 5 | 5 | 2 | **62.5** | `scripts/colab_fetch_cinema_speech.py`, `scripts/test_colab_fetch_cinema_speech.py`, `scripts/run_colab_voice_matrix.sh`, `scripts/test_colab_voice_matrix.py` | `DONE (18/18 PASS)` |

## Wave 2 (Gated on User Colab Green Light)
| Rank | ID | Slice | Route | EV | Blocker |
| :--- | :--- | :--- | :--- | :---: | :--- |
| 4 | **M5** | Provision isolated `ursula-matrix-a100`, run `C0 (fetch+clean) -> C1 -> C2 -> C3 -> C5`, verify SHA-256 + Perceptual Oracle | `amok` | **62.5** | User opening Colab (~5 min) |

## Verified Live Ungated HF & Archive.org Sources
- **Studio Clean (`vocoder_clean` + `speaker_timbre` + `prosody_acting`):**
  - `sanchit-gandhi/vctk` (`cc-by-4.0`, `PUBLIC_OK`, 48 kHz multi-accent)
  - `parler-tts/libritts_r_filtered` (`cc-by-4.0`, `PUBLIC_OK`, 24 kHz restored audiobooks, 2,400+ speakers) + `parler-tts/libritts_r_filtered-speaker-descriptions`
  - `ylacombe/expresso` (`cc-by-nc-4.0`, 48 kHz studio expressive acting)
  - `deepvk/NonverbalTTS` (`apache-2.0`, laughs/sighs/breaths/coughs)
  - `Abhinay45/EmovDB` (`mit`, amused/sleepy/angry/disgusted)
  - `xbgoose/ravdess` (24 actors speaking + singing 7 emotions)
  - `jspaulsen/esd` (`cc-by-nc-4.0`, parallel emotions)
  - `myleslinder/crema-d` (`odbl`, 91 actors)
  - `keithito/lj_speech` (`unlicense`, `PUBLIC_OK`)
  - `GTSinger/GTSinger` (expressive singing techniques)
- **Cinema, TV, Acting & Books-on-Tape (`prosody_acting` + `speaker_timbre` — NEVER raw into C2 vocoder!):**
  - `HKUSTAudio/ISCSLP2026-CoT-TTS` (`movie-en1/`, `movie-en2/` real English film & TV dialogue + CoT MOS!)
  - `FreedomIntelligence/ExpressiveSpeech` (Expresso + M3ED + IEMOCAP curated)
  - `TTS-AGI/voice-acting-pipeline-output` (`apache-2.0`, 1,000+ emotion-named `.tar` shards!)
  - `Arsenal/StoryTTS` (`cc-by-nc-4.0`, 61 hrs storytelling / audiobook delivery)
  - `pykeio/librivox-tracks` (`cc-by-4.0`, `PUBLIC_OK`, LibriVox catalog)
  - Archive.org: `otrr` / `Old-Time-Radio-Collection` / `126_Orson_Welles_Radio_Shows`, `cinema-collection-film-noir`, `librivoxaudio`
