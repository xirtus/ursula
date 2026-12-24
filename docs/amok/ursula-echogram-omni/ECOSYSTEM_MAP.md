# Ecosystem Integration Map — `Ursula ↔ PMS ↔ VOX ↔ Soma`

This map documents how **Ursula** connects to **PMS** (`pms-education`), **VOX** (`VOXVOC02` binary ABI), and **Soma** (`SomaAudioJepa`) with zero external Rust runtime dependencies and zero extra runtime bytes for training-time perceptual/acoustic losses.

---

## 1. End-to-End Pipeline Topology

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  Colab A100 Training (python/train_vocos_v2_omni_echogram.py)              │
│  4 Domains: GTSinger (35%) + VCTK (20%) + TinySOL (25%) + GuitarSet (20%)  │
│  Losses: Mel-L1 + MR-STFT + Phase-IF + InterHarmonicVoidLoss (E_ih)        │
│          + Frozen WavLM-base (0 extra Rust bytes at export)                │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │  pure-stdlib orchestration
                                ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  scripts/ursula_colab_forge.py  (pure Python stdlib, tested by             │
│  scripts/test_ursula_colab_forge.py)                                       │
│  • Exports 19.9 MB VOXVOC02 binary weights                                 │
│  • Runs batched ECHOGRAM + SomaAudioJepa verification gate                 │
└───────────┬────────────────────────────────────────────┬───────────────────┘
            │  batched acoustic & latent audit           │  19.9 MB VOXVOC02 .bin
            ▼                                            ▼
┌──────────────────────────────────────┐   ┌─────────────────────────────────┐
│  PMS + Soma Verification Oracle      │   │  Ursula Pure-Rust Runtime       │
│  pms-education/tools/jepa_opt/       │   │  crates/ursula-engine           │
│  • echogram.py (4-channel E_ih,      │   │  • 0 external crates            │
│    E_cp, E_gap, E_res; void_score)   │   │  • 1.09 MiB release binary      │
│  • jepa_model.py + SomaAudioJepa     │   │  • 0.314× RTF on M5 CPU         │
│    (soma_audio_jepa.npz)             │   │    (3.92× faster than baseline) │
└──────────────────────────────────────┘   └────────────────┬────────────────┘
                                                            │  HTTP / Web UI
                                                            ▼
                                           ┌─────────────────────────────────┐
                                           │  Ursula Studio & VST v2 Surface │
                                           │  • studio/index.html (668c46e)  │
                                           │    18-voice Preset Vault &      │
                                           │    Prompt-to-Sliders UI         │
                                           │  • docs/mockups/vst_v2/*.jpg    │
                                           │    Liquid-glass VST3/AU mockups │
                                           └─────────────────────────────────┘
```

---

## 2. Cross-System Integration Contracts

| System | Role in Wave 3 | Concrete Entry Points | Invariant / Guarantee |
|---|---|---|---|
| **Ursula (Rust Engine)** | 48 kHz HNM-Vocos synthesis, presets, prompt-to-sliders, DSP post-chain | `crates/ursula-engine/` (`e2bf134`) | `0` external crates, `1.09 MiB` binary, `0.314×` RTF on M5 CPU. |
| **Ursula (Colab Forge)** | Zero-dep CLI for A100 launch, artifact pull, and batched ECHOGRAM + JEPA gating | [`scripts/ursula_colab_forge.py`](../../../scripts/ursula_colab_forge.py), [`scripts/test_ursula_colab_forge.py`](../../../scripts/test_ursula_colab_forge.py) | Pure Python stdlib; invokes `pms-education/tools/jepa_opt` in batch mode. |
| **Ursula (OMNI-ECHO Trainer)** | Unified 4-domain training with differentiable `E_ih` void loss + frozen `WavLM` | [`python/train_vocos_v2_omni_echogram.py`](../../../python/train_vocos_v2_omni_echogram.py), [`python/test_echogram_loss.py`](../../../python/test_echogram_loss.py) | Strict fail-fast `--init-pt`/`--init-bin` & CLI source parsing (`b314ef2`). |
| **VOX (`VOXVOC02` ABI)** | Compact 48 kHz HNM-Vocos weight format (`19.9 MB`) | `models/ursula_vocos_48k.bin` (legacy `VOXVOC01`) → `VOXVOC02` checkpoints | Training-time `WavLM` and `InterHarmonicVoidLoss` add `0` runtime bytes. |
| **PMS (`ECHOGRAM v1`)** | 4-channel negative-space acoustic scorer (`E_ih`, `E_cp`, `E_gap`, `E_res`) | `/Users/xmacbookm5/Projects/pms-education/tools/jepa_opt/echogram.py` | Quarantine gate: `0` `VACUUM_VOID`, `0` `WHITE_HISS_OVERSHOOT`, `0` `SPLICE_POPS`, `0` `CLIPPED`. |
| **Soma (`SomaAudioJepa`)** | Self-supervised latent perceptual & temporal-transition energy oracle | `/Users/xmacbookm5/Projects/pms-education/tools/jepa_opt/jepa_model.py` + `docs/amok/soma-audio-jepa-pms-vox/soma_audio_jepa.npz` | Captures waveform skew, phase coherence, and frame-to-frame transition surprise invisible to Mel-L1 alone. |
| **Ursula Studio & VST v2** | Interactive 18-voice Preset Vault, Prompt-to-Sliders, and liquid-glass VST3/AU design | [`studio/index.html`](../../../studio/index.html) (`668c46e`), [`docs/mockups/vst_v2/`](../../mockups/vst_v2/) (`0169326`) | Direct Rust preset & slider parity with Studio web UI. |

---

## 3. Verified Visual & UI Assets

- Studio Web UI: [`studio/index.html`](../../../studio/index.html) (18-voice Preset Vault & Prompt-to-Sliders wired in `668c46e`)
- VST v2 Mockup 01 (Main Liquid Glass): [`docs/mockups/vst_v2/01_ursula_vst_main_liquid_glass.jpg`](../../mockups/vst_v2/01_ursula_vst_main_liquid_glass.jpg)
- VST v2 Mockup 02 (Voice Designer & Presets): [`docs/mockups/vst_v2/02_ursula_vst_voice_designer_presets.jpg`](../../mockups/vst_v2/02_ursula_vst_voice_designer_presets.jpg)
- VST v2 Mockup 03 (Live MPE Stage): [`docs/mockups/vst_v2/03_ursula_vst_live_mpe_stage.jpg`](../../mockups/vst_v2/03_ursula_vst_live_mpe_stage.jpg)
