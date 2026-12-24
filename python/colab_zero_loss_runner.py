#!/usr/bin/env python3
"""Zero-Loss Unattended Colab A100 Runner for Ursula (All 3 Showcase Runs).

Guarantees NO trained checkpoint can ever be lost to Colab idle VM recycles:
  1. Hardware pre-flight: fails fast if no NVIDIA GPU is attached.
  2. Durable mirror pre-flight: mounts Google Drive (`/content/drive/MyDrive/ursula_runs/`)
     and/or reads `GH_TOKEN` from Colab Secrets (`google.colab.userdata`) for pure-Python GitHub
     Releases auto-upload. Refuses to start training unless at least one durable mirror is live.
  3. Automatically fetches all 4 native 48 kHz dry datasets from Hugging Face (GTSinger EN,
     VCTK 48k, TinySOL 14 orchestral solos, GuitarSet) — zero Zenodo timeouts — and warm-starts
     from our published `voxvoc02-p2-v1` release (`95.01/100` ECHOGRAM CLEAN).
  4. Runs ALL 3 showcase waves sequentially in a single detached session, auto-uploading every
     `[BEST]` bundle to its own GitHub Release tag + Google Drive mirror:
       - Run 1: `voxvoc02-p3-wavlm-v1` (Vocal + Speech + Frozen WavLM + Differentiable E_ih)
       - Run 2: `voxvoc02-inst-echo-v1` (14 Orchestral Solos + Guitar + Differentiable E_ih)
       - Run 3: `voxvoc02-omni-echo-v1` (Unified 4-Domain + WavLM + Differentiable E_ih)
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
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


def setup_durable_mirrors() -> tuple[Path | None, bool]:
    mirror_root: Path | None = None
    drive_root = Path("/content/drive/MyDrive")
    if not drive_root.exists():
        try:
            from google.colab import drive  # type: ignore

            print("[PREFLIGHT] Mounting Google Drive for automatic checkpoint persistence...", flush=True)
            drive.mount("/content/drive", force_remount=False)
        except Exception as exc:
            print(f"[PREFLIGHT WARN] Google Drive mount skipped/failed: {exc}", flush=True)

    if drive_root.exists():
        cand = drive_root / "ursula_runs"
        cand.mkdir(parents=True, exist_ok=True)
        probe = cand / ".probe"
        probe.write_text("ok\n", encoding="utf-8")
        probe.unlink()
        mirror_root = cand
        print(f"[PREFLIGHT] Google Drive mirror READY: {mirror_root}", flush=True)

    token = (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if not token:
        try:
            from google.colab import userdata  # type: ignore

            for key in ("GH_TOKEN", "GITHUB_TOKEN"):
                try:
                    val = userdata.get(key)
                    if val and val.strip():
                        token = val.strip()
                        os.environ["GH_TOKEN"] = token
                        break
                except Exception:
                    pass
        except Exception:
            pass

    has_gh = bool(token)
    if has_gh:
        print("[PREFLIGHT] GitHub Releases REST-API mirror READY (GH_TOKEN active)", flush=True)

    if mirror_root is None and not has_gh:
        raise RuntimeError(
            "ABORTED: No durable mirror is active! Either approve Google Drive mount OR add a "
            "`GH_TOKEN` secret in Colab's key icon (Secrets) with Notebook access ON."
        )
    return mirror_root, has_gh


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
    print(f"[BOOTSTRAP] Warm-start VOXVOC02-P2 weights ready: {p2_bin} ({p2_bin.stat().st_size:,} B)", flush=True)
    return p2_bin


def _pull_hf_parquet_wavs(repo_id: str, out_dir: Path, max_files: int) -> int:
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("*.wav"))
    if len(existing) >= min(max_files, 200):
        print(f"[DATA:{repo_id}] Reusing {len(existing)} cached WAVs in {out_dir}", flush=True)
        return len(existing)

    api = HfApi()
    parquets = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet")]
    written = len(existing)
    for pf in parquets:
        if written >= max_files:
            break
        local_pf = hf_hub_download(repo_id=repo_id, filename=pf, repo_type="dataset")
        table = pq.read_table(local_pf)
        audio_col = next((c for c in table.column_names if "audio" in c.lower()), None)
        if audio_col is None:
            continue
        for row in table[audio_col].to_pylist():
            if written >= max_files:
                break
            raw = row.get("bytes") if isinstance(row, dict) else None
            if not raw:
                continue
            try:
                wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if len(wav) < int(sr * 0.8):
                    continue
                sf.write(out_dir / f"{repo_id.split('/')[-1]}_{written:05d}.wav", wav, sr)
                written += 1
            except Exception:
                continue
    print(f"[DATA:{repo_id}] READY {written} WAVs in {out_dir}", flush=True)
    return written


def _pull_gtsinger_en(out_dir: Path, max_files: int = 1600) -> int:
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfApi, hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.rglob("*.wav"))
    if len(existing) >= 400:
        print(f"[DATA:GTSinger] Reusing {len(existing)} cached WAVs in {out_dir}", flush=True)
        return len(existing)

    api = HfApi()
    all_files = api.list_repo_files("AaronZ345/GTSinger", repo_type="dataset")
    en_wavs = [f for f in all_files if "english" in f.lower() and f.lower().endswith(".wav")]
    written = len(existing)

    if en_wavs:
        selected = en_wavs[: max(0, max_files - written)]
        def _dl(idx_f: tuple[int, str]) -> int:
            idx, fname = idx_f
            try:
                p = hf_hub_download(repo_id="AaronZ345/GTSinger", filename=fname, repo_type="dataset")
                dst = out_dir / f"gts_{idx:05d}.wav"
                shutil.copy2(p, dst)
                return 1
            except Exception:
                return 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            written += sum(ex.map(_dl, enumerate(selected, start=written)))
    else:
        en_zips = [f for f in all_files if "english" in f.lower() and f.lower().endswith(".zip")]
        for zname in en_zips:
            if written >= max_files:
                break
            zpath = hf_hub_download(repo_id="AaronZ345/GTSinger", filename=zname, repo_type="dataset")
            with zipfile.ZipFile(zpath) as zf:
                for member in zf.namelist():
                    if written >= max_files:
                        break
                    if member.lower().endswith(".wav") and "__MACOSX" not in member:
                        dst = out_dir / f"gts_{written:05d}.wav"
                        dst.write_bytes(zf.read(member))
                        written += 1

    print(f"[DATA:GTSinger] READY {written} WAVs in {out_dir}", flush=True)
    return written


def ensure_all_datasets() -> None:
    _pull_gtsinger_en(Path("/content/gtsinger_en"), max_files=1600)
    _pull_hf_parquet_wavs("sanchit-gandhi/vctk", Path("/content/vctk_48k"), max_files=500)
    _pull_hf_parquet_wavs("dronefreak/TinySOL", Path("/content/tinysol_hf"), max_files=1200)
    _pull_hf_parquet_wavs("taohu/guitarset", Path("/content/guitarset_hf"), max_files=300)


def build_suite_script(p2_bin: Path, mirror_root: Path | None, has_gh: bool) -> Path:
    """Emit a detached sequential 3-run orchestrator script."""
    script_path = Path("/content/run_ursula_all3.py")

    def _mirror_flags(run_name: str, gh_tag: str) -> list[str]:
        flags = ["--require-mirror"]
        if mirror_root is not None:
            flags += ["--mirror-dir", str(mirror_root / run_name)]
        if has_gh:
            flags += ["--gh-release-tag", gh_tag, "--gh-repo", "xirtus/ursula"]
        return flags

    runs = [
        {
            "name": "voxvoc02_p3_wavlm",
            "cmd": [
                "python3", "-u", "/content/train_vocos_v2_omni_echogram.py",
                "--source", "gtsinger:/content/gtsinger_en:0.70:1600:0",
                "--source", "vctk:/content/vctk_48k:0.30:1600:0",
                "--cache-dir", "/content/voxvoc02_cache",
                "--out-dir", "/content/voxvoc02_p3_wavlm",
                "--init-bin", str(p2_bin),
                "--steps", "3000", "--warmup-steps", "0",
                "--eval-every", "1000", "--log-every", "250",
                "--batch-size", "24", "--disc-frames", "64", "--n-harmonics", "256",
                "--lr-g", "6e-5", "--lr-d", "6e-5", "--ema-decay", "0.997",
                "--wavlm-weight", "4.0", "--eih-weight", "0.35",
                "--varispeed-prob", "0.5", "--mel-blur-prob", "0.35",
                "--val-per-source", "6", "--patience-evals", "2", "--min-delta", "0.002",
                *_mirror_flags("voxvoc02_p3_wavlm", "voxvoc02-p3-wavlm-v1"),
            ],
        },
        {
            "name": "voxvoc02_inst_echo",
            "cmd": [
                "python3", "-u", "/content/train_vocos_v2_omni_echogram.py",
                "--source", "tinysol:/content/tinysol_hf:0.60:1200:1",
                "--source", "guitarset:/content/guitarset_hf:0.40:1200:1",
                "--cache-dir", "/content/voxvoc02_cache",
                "--out-dir", "/content/voxvoc02_inst_echo",
                "--init-pt", "/content/voxvoc02_p3_wavlm/best_ema.pt",
                "--steps", "4500", "--warmup-steps", "0",
                "--eval-every", "1500", "--log-every", "250",
                "--batch-size", "24", "--disc-frames", "64", "--n-harmonics", "256",
                "--lr-g", "1.0e-4", "--lr-d", "1.0e-4", "--ema-decay", "0.997",
                "--wavlm-weight", "0.0", "--eih-weight", "0.40",
                "--varispeed-prob", "0.5", "--mel-blur-prob", "0.20",
                "--val-per-source", "6", "--patience-evals", "2", "--min-delta", "0.003",
                *_mirror_flags("voxvoc02_inst_echo", "voxvoc02-inst-echo-v1"),
            ],
        },
        {
            "name": "voxvoc02_omni_echo",
            "cmd": [
                "python3", "-u", "/content/train_vocos_v2_omni_echogram.py",
                "--source", "gtsinger:/content/gtsinger_en:0.35:1600:0",
                "--source", "vctk:/content/vctk_48k:0.20:1600:0",
                "--source", "tinysol:/content/tinysol_hf:0.25:1200:1",
                "--source", "guitarset:/content/guitarset_hf:0.20:1200:1",
                "--cache-dir", "/content/voxvoc02_cache",
                "--out-dir", "/content/voxvoc02_omni_echo",
                "--init-pt", "/content/voxvoc02_p3_wavlm/best_ema.pt",
                "--steps", "6000", "--warmup-steps", "0",
                "--eval-every", "1500", "--log-every", "250",
                "--batch-size", "24", "--disc-frames", "64", "--n-harmonics", "256",
                "--lr-g", "8e-5", "--lr-d", "8e-5", "--ema-decay", "0.997",
                "--wavlm-weight", "1.5", "--wavlm-vocal-only", "--eih-weight", "0.35",
                "--varispeed-prob", "0.5", "--mel-blur-prob", "0.30",
                "--val-per-source", "6", "--patience-evals", "3", "--min-delta", "0.002",
                *_mirror_flags("voxvoc02_omni_echo", "voxvoc02-omni-echo-v1"),
            ],
        },
    ]

    import json as _json

    body = f"""#!/usr/bin/env python3
import json, subprocess, sys, time
from pathlib import Path

RUNS = {_json.dumps(runs, indent=2)}
for idx, r in enumerate(RUNS, 1):
    print(f"\\n========== [SUITE {{idx}}/{{len(RUNS)}}] STARTING {{r['name']}} ==========", flush=True)
    t0 = time.time()
    rc = subprocess.call(r["cmd"])
    dt = (time.time() - t0) / 60.0
    print(f"========== [SUITE {{idx}}/{{len(RUNS)}}] FINISHED {{r['name']}} rc={{rc}} ({{dt:.1f}} min) ==========", flush=True)
    if rc != 0:
        sys.exit(rc)
print("\\n[SUITE COMPLETE] ALL 3 RUNS FINISHED & MIRRORED!", flush=True)
"""
    script_path.write_text(body, encoding="utf-8")
    return script_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["all3", "omni"], default="all3")
    args = ap.parse_args()

    ensure_gpu()
    mirror_root, has_gh = setup_durable_mirrors()
    p2_bin = bootstrap_scripts_and_p2_weights()

    subprocess.run(["pip", "install", "-q", "transformers", "soundfile", "huggingface_hub", "pyarrow"], check=True)
    ensure_all_datasets()

    suite_dir = Path("/content/voxvoc02_suite")
    suite_dir.mkdir(exist_ok=True)
    suite_script = build_suite_script(p2_bin, mirror_root, has_gh)
    log_f = open(suite_dir / "suite.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "-u", str(suite_script)],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    (suite_dir / "suite.pid").write_text(str(proc.pid))
    print(
        f"[LAUNCHED] UNATTENDED 3-RUN SHOWCASE SUITE PID={proc.pid} | mirror_root={mirror_root} | gh_mirror={has_gh}",
        flush=True,
    )


if __name__ == "__main__":
    main()
