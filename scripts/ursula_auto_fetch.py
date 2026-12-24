#!/usr/bin/env python3
"""Zero-Click Automatic Fetcher + ECHOGRAM/JEPA Gate + Installer for Ursula Colab Releases.

Pulls any auto-mirrored Colab release from GitHub (`gh release download`) with zero browser clicks,
verifies SHA-256 (when a `.sha256` asset is present), runs `scripts/ursula_colab_forge.py`
(pure-Rust E2E + 4-channel ECHOGRAM + SomaAudioJepa), and optionally atomically installs the
verified `VOXVOC02` binary into `models/ursula_vocos_v2_48k.bin`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FORGE_SCRIPT = REPO_ROOT / "scripts" / "ursula_colab_forge.py"
DEFAULT_INSTALL_PATH = REPO_ROOT / "models" / "ursula_vocos_v2_48k.bin"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_file(path: Path) -> str:
    tok = path.read_text(encoding="utf-8").strip().split()[0].lower()
    if len(tok) != 64:
        raise RuntimeError(f"Invalid sha256 digest in {path}: {tok!r}")
    return tok


def atomic_install_bin(bundle_zip: Path, dest_bin: Path) -> tuple[Path, int]:
    with zipfile.ZipFile(bundle_zip) as zf:
        bins = [n for n in zf.namelist() if n.endswith(".bin") and not n.startswith("__MACOSX")]
        if not bins:
            raise RuntimeError(f"No .bin file found inside {bundle_zip}")
        data = zf.read(bins[0])
    if data[:8] not in (b"VOXVOC01", b"VOXVOC02"):
        raise RuntimeError(f"Unexpected vocoder magic {data[:8]!r} in {bins[0]}")
    dest_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_bin.with_suffix(".bin.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest_bin)
    return dest_bin, len(data)


def main() -> int:
    ap = argparse.ArgumentParser(description="Auto-download, verify, and install a Ursula Colab GitHub Release.")
    ap.add_argument("--tag", required=True, help="GitHub release tag (e.g. voxvoc02-omni-echo-v1)")
    ap.add_argument("--repo", default="xirtus/ursula")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "Downloads", help="Where to save the downloaded bundle zip")
    ap.add_argument("--min-void-score", type=float, default=80.0, help="ECHOGRAM minimum void_score gate (0-100)")
    ap.add_argument("--install", action="store_true", help="Atomically install verified .bin into models/ursula_vocos_v2_48k.bin")
    ap.add_argument("--install-path", type=Path, default=DEFAULT_INSTALL_PATH)
    ap.add_argument("--skip-rust", action="store_true", help="Skip Rust E2E smoke test in forge")
    args = ap.parse_args()

    if shutil.which("gh") is None:
        raise RuntimeError("`gh` CLI not found on PATH; install/authenticate GitHub CLI first.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ursula_autofetch_") as td:
        tmp_dir = Path(td)
        cmd = ["gh", "release", "download", args.tag, "--repo", args.repo, "--dir", str(tmp_dir), "--clobber"]
        print(f"[AUTO-FETCH] Downloading release {args.repo}@{args.tag} ...", flush=True)
        subprocess.run(cmd, check=True)

        zips = sorted(tmp_dir.glob("*.zip"))
        if not zips:
            raise RuntimeError(f"No .zip bundle found in release {args.repo}@{args.tag}")
        src_zip = zips[0]
        dest_zip = args.out_dir / src_zip.name
        tmp_dest = dest_zip.with_suffix(".zip.tmp")
        shutil.copy2(src_zip, tmp_dest)
        os.replace(tmp_dest, dest_zip)

        expected_sha: str | None = None
        sha_files = sorted(tmp_dir.glob("*.sha256"))
        if sha_files:
            expected_sha = parse_sha256_file(sha_files[0])
            actual_sha = sha256_file(dest_zip)
            if actual_sha != expected_sha:
                raise RuntimeError(f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
            print(f"[AUTO-FETCH] SHA-256 VERIFIED: {actual_sha}", flush=True)
        else:
            actual_sha = sha256_file(dest_zip)
            print(f"[AUTO-FETCH] Downloaded {dest_zip} ({dest_zip.stat().st_size:,} B, sha256={actual_sha})", flush=True)

        forge_cmd = [
            sys.executable, str(FORGE_SCRIPT),
            "--bundle", str(dest_zip),
            "--no-release",
            "--min-void-score", str(args.min_void_score),
            "--json",
        ]
        if expected_sha:
            forge_cmd += ["--expected-sha256", expected_sha]
        if args.skip_rust:
            forge_cmd.append("--skip-rust")

        print(f"[AUTO-FETCH] Running Forge + ECHOGRAM + SomaAudioJepa gate (min_void_score={args.min_void_score}) ...", flush=True)
        proc = subprocess.run(forge_cmd, capture_output=True, text=True, check=True)
        report = json.loads(proc.stdout)
        eg = report.get("echogram_jepa") or {}
        print(
            f"[AUTO-FETCH] FORGE PASS | void_score={eg.get('mean_void_score')} (min={eg.get('min_void_score')}, "
            f"clean={eg.get('clean_count')}/{eg.get('pairs_evaluated')}) | jepa_ce={eg.get('mean_jepa_score')}",
            flush=True,
        )

        if args.install:
            installed_path, n_bytes = atomic_install_bin(dest_zip, args.install_path)
            print(f"[AUTO-FETCH] INSTALLED LIVE -> {installed_path} ({n_bytes:,} B)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
