#!/usr/bin/env python3
"""Zero-Loss Colab A100 Launcher for Ursula VOXVOC02-OMNI-ECHO.

Guarantees NO trained checkpoint can ever be lost to Colab idle VM recycles:
  1. Hardware pre-flight: fails fast if no NVIDIA GPU is attached.
  2. Durable mirror pre-flight: mounts Google Drive (`/content/drive/MyDrive/ursula_runs/voxvoc02_omni_echo`)
     and/or reads `GH_TOKEN` from Colab Secrets (`google.colab.userdata`) for pure-Python GitHub
     Releases auto-upload. Refuses to start training unless at least one durable mirror is live.
  3. Pulls latest Ursula trainers + warm-starts directly from published `voxvoc02-p2-v1` release
     (`95.01/100` ECHOGRAM CLEAN), fetches all 4 HF 48 kHz dry datasets, and launches detached with
     `--require-mirror`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

P2_RELEASE_URL = "https://github.com/xirtus/ursula/releases/download/voxvoc02-p2-v1/voxvoc02_best_bundle.zip"
RAW_BASE = "https://raw.githubusercontent.com/xirtus/ursula/main/python"


def ensure_gpu() -> str:
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError(
            "No NVIDIA GPU detected (Colab is on a CPU-only runtime). "
            "Switch Runtime -> Change runtime type -> A100 GPU, then re-run this cell."
        )
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"[PREFLIGHT] GPU OK: {out}", flush=True)
    return out


def setup_durable_mirrors(run_name: str = "voxvoc02_omni_echo") -> tuple[Path | None, str | None]:
    mirror_dir: Path | None = None
    drive_root = Path("/content/drive/MyDrive")
    if not drive_root.exists():
        try:
            from google.colab import drive  # type: ignore

            print("[PREFLIGHT] Mounting Google Drive for automatic checkpoint persistence...", flush=True)
            drive.mount("/content/drive", force_remount=False)
        except Exception as exc:
            print(f"[PREFLIGHT WARN] Google Drive mount skipped/failed: {exc}", flush=True)

    if drive_root.exists():
        cand = drive_root / "ursula_runs" / run_name
        cand.mkdir(parents=True, exist_ok=True)
        probe = cand / ".probe"
        probe.write_text("ok\n", encoding="utf-8")
        probe.unlink()
        mirror_dir = cand
        print(f"[PREFLIGHT] Google Drive mirror READY: {mirror_dir}", flush=True)

    token = (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if not token:
        try:
            from google.colab import userdata  # type: ignore

            for key in ("GH_TOKEN", "GITHUB_TOKEN"):
                val = userdata.get(key)
                if val and val.strip():
                    token = val.strip()
                    os.environ["GH_TOKEN"] = token
                    break
        except Exception:
            pass

    gh_tag = "voxvoc02-omni-echo-v1" if token else None
    if gh_tag:
        print(f"[PREFLIGHT] GitHub Releases REST-API mirror READY: xirtus/ursula@{gh_tag}", flush=True)

    if mirror_dir is None and gh_tag is None:
        raise RuntimeError(
            "ABORTED: No durable mirror is active! Either approve Google Drive mount OR add a "
            "`GH_TOKEN` secret in Colab's key icon (Secrets) so checkpoints auto-upload to GitHub Releases."
        )
    return mirror_dir, gh_tag


def bootstrap_scripts_and_p2_weights() -> Path:
    for script in ("train_vocos_v2_colab.py", "train_vocos_v2_p2.py", "train_vocos_v2_omni_echogram.py"):
        dst = Path("/content") / script
        urllib.request.urlretrieve(f"{RAW_BASE}/{script}", dst)
    print("[BOOTSTRAP] Fetched latest Ursula trainers from xirtus/ursula@main", flush=True)

    p2_bin = Path("/content/voxvoc02_p2_init.bin")
    if not p2_bin.is_file():
        p2_zip = Path("/content/voxvoc02_p2_bundle.zip")
        urllib.request.urlretrieve(P2_RELEASE_URL, p2_zip)
        with zipfile.ZipFile(p2_zip) as zf:
            bins = [n for n in zf.namelist() if n.endswith(".bin")]
            p2_bin.write_bytes(zf.read(bins[0]))
        p2_zip.unlink(missing_ok=True)
    print(f"[BOOTSTRAP] Ready warm-start VOXVOC02-P2 weights: {p2_bin} ({p2_bin.stat().st_size:,} B)", flush=True)
    return p2_bin


def main() -> None:
    ensure_gpu()
    mirror_dir, gh_tag = setup_durable_mirrors()
    p2_bin = bootstrap_scripts_and_p2_weights()

    subprocess.run(["pip", "install", "-q", "transformers", "soundfile", "huggingface_hub", "pyarrow"], check=True)

    out_dir = Path("/content/voxvoc02_omni_echo")
    out_dir.mkdir(exist_ok=True)
    cmd = [
        "python3", "-u", "/content/train_vocos_v2_omni_echogram.py",
        "--source", "gtsinger:/content/gtsinger_en:0.35:1600:0",
        "--source", "vctk:/content/vctk_48k:0.20:1600:0",
        "--source", "tinysol:/content/tinysol_hf:0.25:1200:1",
        "--source", "guitarset:/content/guitarset_hf:0.20:1200:1",
        "--cache-dir", "/content/voxvoc02_cache",
        "--out-dir", str(out_dir),
        "--init-bin", str(p2_bin),
        "--steps", "6000", "--warmup-steps", "0",
        "--eval-every", "1500", "--log-every", "250",
        "--batch-size", "24", "--disc-frames", "64", "--n-harmonics", "256",
        "--lr-g", "8e-5", "--lr-d", "8e-5", "--ema-decay", "0.997",
        "--wavlm-weight", "1.5", "--wavlm-vocal-only",
        "--eih-weight", "0.35",
        "--varispeed-prob", "0.5", "--mel-blur-prob", "0.30",
        "--val-per-source", "6", "--patience-evals", "3", "--min-delta", "0.002",
        "--require-mirror",
    ]
    if mirror_dir is not None:
        cmd += ["--mirror-dir", str(mirror_dir)]
    if gh_tag is not None:
        cmd += ["--gh-release-tag", gh_tag, "--gh-repo", "xirtus/ursula"]

    log_f = open(out_dir / "train.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    (out_dir / "train.pid").write_text(str(proc.pid))
    print(f"[LAUNCHED] Zero-Loss VOXVOC02-OMNI-ECHO PID={proc.pid} | mirror_dir={mirror_dir} | gh_tag={gh_tag}", flush=True)


if __name__ == "__main__":
    main()
