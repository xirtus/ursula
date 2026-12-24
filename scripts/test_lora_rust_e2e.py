#!/usr/bin/env python3
"""End-to-End Apple Silicon MPS/CPU URSLORA1 -> Rust Engine Verification Harness.

Verifies the full Ursula Voice Shell + Rank-16 Neural LoRA pipeline:
  (a) Clones a real reference WAV from `studio/renders/` via `ursula clone-shell`
      into `/tmp/ursula_lora_e2e/base.shell`.
  (b) Runs a fast 2-step Apple Silicon MPS (or CPU) Rank-16 `URSLORA1` training step
      via `python/train_urshell_lora.py`, attaching a real non-zero `URSLORA1` block
      into `/tmp/ursula_lora_e2e/lora.shell` with valid canonical `URSHELL1` SHA-256.
  (c) Runs `ursula inspect-shell /tmp/ursula_lora_e2e/lora.shell --json` asserting
      `"valid": true` and `len(lora_blocks) == 1`.
  (d) Renders BOTH `base.shell` and `lora.shell` via `ursula sing` with
      `models/ursula_vocos_v2_48k.bin`, verifying both succeed cleanly, are finite,
      non-silent, and measuring waveform distinctness (`--require-distinct` enforces
      measurable divergence once the Rust `URSLORA1` fold is active).
  (e) Cleans up `/tmp/ursula_lora_e2e` on exit (unless `--keep-tmp` is passed).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORK_DIR = Path("/tmp/ursula_lora_e2e")
DEFAULT_URSULA_BIN = REPO_ROOT / "crates" / "ursula-engine" / "target" / "release" / "ursula"
DEFAULT_FLOW_BIN = REPO_ROOT / "models" / "ursula_flow2_29.bin"
DEFAULT_VOCODER_BIN = REPO_ROOT / "models" / "ursula_vocos_v2_48k.bin"
DEFAULT_TRAINER_SCRIPT = REPO_ROOT / "python" / "train_urshell_lora.py"
DEFAULT_RENDERS_DIR = REPO_ROOT / "studio" / "renders"


def run_cmd(cmd: Sequence[str], cwd: Optional[Path] = None, label: str = "") -> subprocess.CompletedProcess[str]:
    tag = f"[{label}] " if label else ""
    print(f"{tag}$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        if proc.stdout:
            print(proc.stdout, file=sys.stderr)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")
    return proc


def pick_reference_wav(renders_dir: Path, explicit: Optional[Path]) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Explicit reference WAV not found: {explicit}")
        return explicit
    preferred = renders_dir / "sing_natalie_2_ec1f8500c23ea9d1.wav"
    if preferred.is_file():
        return preferred
    wavs = sorted(renders_dir.glob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"No .wav files found in {renders_dir}")
    return wavs[0]


def probe_python_with_torch(explicit_python: Optional[str]) -> Tuple[str, bool, bool]:
    """Find a Python executable with PyTorch (+ MPS) if available.

    Returns: (python_executable, has_torch, has_mps)
    """
    candidates: List[str] = []
    if explicit_python:
        candidates.append(explicit_python)
    else:
        candidates.append(sys.executable)
        for venv_py in (
            REPO_ROOT / ".venv" / "bin" / "python3",
            REPO_ROOT / ".venv" / "bin" / "python",
        ):
            if venv_py.is_file():
                candidates.append(str(venv_py))
        for name in ("python3.12", "python3.13", "python3.14", "python3.11", "python3"):
            resolved = shutil.which(name)
            if resolved:
                candidates.append(resolved)

    seen = set()
    unique_candidates: List[str] = []
    for c in candidates:
        real = str(Path(c).resolve()) if Path(c).exists() else c
        if real not in seen:
            seen.add(real)
            unique_candidates.append(c)

    probe_code = (
        "import json, torch; "
        "mps = bool(hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()); "
        "print(json.dumps({'torch': True, 'mps': mps, 'version': torch.__version__}))"
    )
    for py in unique_candidates:
        proc = subprocess.run([py, "-c", probe_code], text=True, capture_output=True, check=False)
        if proc.returncode == 0:
            try:
                info = json.loads(proc.stdout.strip().splitlines()[-1])
                if info.get("torch"):
                    return py, True, bool(info.get("mps", False))
            except (json.JSONDecodeError, IndexError):
                pass
    return unique_candidates[0], False, False


def verify_lora_bin_nonzero(lora_bin_path: Path) -> Dict[str, Any]:
    """Parse URSLORA1 binary header + FP16 tensors using stdlib only and confirm non-zero B weights."""
    data = lora_bin_path.read_bytes()
    header_fmt = "<8sIIfIIIII"
    header_size = struct.calcsize(header_fmt)
    record_fmt = "<IIII"
    record_size = struct.calcsize(record_fmt)
    footer_size = 32
    if len(data) < header_size + footer_size:
        raise ValueError(f"URSLORA1 file too small: {len(data)} bytes")

    magic, version, rank, alpha, dim, hidden_dim, n_blocks, n_adapters, flags = struct.unpack_from(
        header_fmt, data, 0
    )
    if magic != b"URSLORA1":
        raise ValueError(f"Unexpected URSLORA1 magic: {magic!r}")
    if rank <= 0 or n_adapters <= 0:
        raise ValueError(f"Invalid URSLORA1 metadata: rank={rank}, n_adapters={n_adapters}")

    cur = header_size
    max_abs_a = 0.0
    max_abs_b = 0.0
    for _ in range(n_adapters):
        _block_idx, _layer_id, in_features, out_features = struct.unpack_from(record_fmt, data, cur)
        cur += record_size
        n_a = rank * in_features
        n_b = out_features * rank
        a_vals = struct.unpack_from(f"<{n_a}e", data, cur)
        cur += n_a * 2
        b_vals = struct.unpack_from(f"<{n_b}e", data, cur)
        cur += n_b * 2
        for v in a_vals:
            if not math.isfinite(v):
                raise ValueError("Non-finite float16 weight in LoRA A")
            av = abs(v)
            if av > max_abs_a:
                max_abs_a = av
        for v in b_vals:
            if not math.isfinite(v):
                raise ValueError("Non-finite float16 weight in LoRA B")
            av = abs(v)
            if av > max_abs_b:
                max_abs_b = av

    if max_abs_b <= 0.0:
        raise AssertionError("URSLORA1 adapter B weights are all zero after training")

    return {
        "version": version,
        "rank": rank,
        "alpha": alpha,
        "dim": dim,
        "hidden_dim": hidden_dim,
        "n_blocks": n_blocks,
        "n_adapters": n_adapters,
        "size_bytes": len(data),
        "max_abs_a": max_abs_a,
        "max_abs_b": max_abs_b,
    }


def read_wav_mono_float(path: Path) -> Tuple[int, List[float]]:
    """Read PCM WAV (16/24/32-bit) into normalized float samples in [-1, 1] using stdlib only."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0:
        return sr, []

    total_samples = n_frames * ch
    if sw == 2:
        ints = struct.unpack(f"<{total_samples}h", raw)
        floats = [v / 32768.0 for v in ints]
    elif sw == 4:
        ints = struct.unpack(f"<{total_samples}i", raw)
        floats = [v / 2147483648.0 for v in ints]
    elif sw == 3:
        floats = []
        for idx in range(0, len(raw), 3):
            b0, b1, b2 = raw[idx], raw[idx + 1], raw[idx + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val >= 0x800000:
                val -= 0x1000000
            floats.append(val / 8388608.0)
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} in {path}")

    if ch == 1:
        return sr, floats

    mono = [sum(floats[i : i + ch]) / float(ch) for i in range(0, len(floats), ch)]
    return sr, mono


def analyze_wav(path: Path) -> Dict[str, Any]:
    sr, samples = read_wav_mono_float(path)
    if not samples:
        raise AssertionError(f"Rendered WAV is empty: {path}")
    sq_sum = 0.0
    peak = 0.0
    for s in samples:
        if not math.isfinite(s):
            raise AssertionError(f"Non-finite sample detected in {path}")
        sq_sum += s * s
        a = abs(s)
        if a > peak:
            peak = a
    rms = math.sqrt(sq_sum / len(samples))
    if rms < 1e-4:
        raise AssertionError(f"Rendered WAV is silent (rms={rms:.6e}): {path}")
    return {
        "path": str(path),
        "sample_rate": sr,
        "num_samples": len(samples),
        "duration_sec": len(samples) / float(sr),
        "rms": rms,
        "peak": peak,
        "samples": samples,
    }


def compare_waveforms(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    n = min(len(a), len(b))
    if n == 0:
        return {"compared_samples": 0.0, "max_abs_diff": 0.0, "rms_diff": 0.0}
    sq_diff = 0.0
    max_diff = 0.0
    for i in range(n):
        d = abs(a[i] - b[i])
        if d > max_diff:
            max_diff = d
        sq_diff += d * d
    return {
        "compared_samples": float(n),
        "max_abs_diff": max_diff,
        "rms_diff": math.sqrt(sq_diff / n),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="End-to-End MPS/CPU URSLORA1 -> Rust Ursula Engine verification."
    )
    parser.add_argument("--ursula-bin", type=Path, default=DEFAULT_URSULA_BIN)
    parser.add_argument("--flow-bin", type=Path, default=DEFAULT_FLOW_BIN)
    parser.add_argument("--vocoder", type=Path, default=DEFAULT_VOCODER_BIN)
    parser.add_argument("--ref-wav", type=Path, default=None, help="Override reference WAV from studio/renders/")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--python", type=str, default=None, help="Python executable with PyTorch for LoRA training")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "mps", "cuda", "cpu"))
    parser.add_argument("--steps", type=int, default=2, help="LoRA optimization steps (default: 2)")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument(
        "--require-distinct",
        action="store_true",
        help="Fail if base.wav and lora.wav are identical (enable once Rust URSLORA1 fold is active).",
    )
    parser.add_argument("--keep-tmp", action="store_true", help="Keep /tmp/ursula_lora_e2e after exit")
    args = parser.parse_args()

    for label, path in (
        ("ursula binary", args.ursula_bin),
        ("flow model", args.flow_bin),
        ("vocoder model", args.vocoder),
        ("LoRA trainer", DEFAULT_TRAINER_SCRIPT),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")

    ref_wav = pick_reference_wav(DEFAULT_RENDERS_DIR, args.ref_wav)
    work_dir: Path = args.work_dir
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    base_shell = work_dir / "base.shell"
    lora_shell = work_dir / "lora.shell"
    lora_bin = work_dir / "adapter.lora.bin"
    base_wav = work_dir / "base.wav"
    lora_wav = work_dir / "lora.wav"

    try:
        # (a) Clone real reference WAV via `ursula clone-shell`
        clone_proc = run_cmd(
            [
                str(args.ursula_bin),
                "clone-shell",
                str(ref_wav),
                "--out",
                str(base_shell),
                "--name",
                "lora-e2e-base",
                "--json",
            ],
            cwd=REPO_ROOT,
            label="a:clone-shell",
        )
        clone_json = json.loads(clone_proc.stdout)
        if not clone_json.get("ok"):
            raise AssertionError(f"clone-shell did not return ok=true: {clone_json}")
        if not base_shell.is_file():
            raise AssertionError(f"base.shell not written: {base_shell}")
        print(f"  -> Cloned {ref_wav.name} into {base_shell}", flush=True)

        # (b) Train 2-step MPS/CPU Rank-16 URSLORA1 and attach into lora.shell
        train_py, has_torch, has_mps = probe_python_with_torch(args.python)
        if not has_torch:
            raise RuntimeError(
                f"PyTorch not found in {train_py} (pass --python /path/to/python with torch+mps installed)"
            )
        device = args.device
        if device == "auto":
            device = "mps" if has_mps else "cpu"
        print(f"  -> Training {args.steps}-step Rank-{args.rank} URSLORA1 via {train_py} on device={device}", flush=True)

        run_cmd(
            [
                train_py,
                str(DEFAULT_TRAINER_SCRIPT),
                "--audio",
                str(ref_wav),
                "--base-bin",
                str(args.vocoder),
                "--out-lora",
                str(lora_bin),
                "--shell",
                str(base_shell),
                "--out-shell",
                str(lora_shell),
                "--rank",
                str(args.rank),
                "--alpha",
                str(float(args.rank)),
                "--steps",
                str(args.steps),
                "--batch-size",
                "1",
                "--crop-frames",
                "64",
                "--lr",
                "5e-3",
                "--device",
                device,
                "--log-every",
                "1",
            ],
            cwd=REPO_ROOT,
            label="b:train-lora",
        )
        lora_meta = verify_lora_bin_nonzero(lora_bin)
        print(
            f"  -> Verified URSLORA1: {lora_meta['size_bytes']:,} B, rank={lora_meta['rank']}, "
            f"adapters={lora_meta['n_adapters']}, max|B|={lora_meta['max_abs_b']:.4e}",
            flush=True,
        )

        # (c) Verify canonical URSHELL1 SHA-256 and lora_blocks via `ursula inspect-shell --json`
        inspect_proc = run_cmd(
            [str(args.ursula_bin), "inspect-shell", str(lora_shell), "--json"],
            cwd=REPO_ROOT,
            label="c:inspect-shell",
        )
        inspect_json = json.loads(inspect_proc.stdout)
        if inspect_json.get("valid") is not True:
            raise AssertionError(f"Expected valid=true from inspect-shell, got: {inspect_json}")
        lora_blocks = inspect_json.get("shell", {}).get("lora_blocks", [])
        if len(lora_blocks) != 1:
            raise AssertionError(f"Expected len(lora_blocks) == 1, got {len(lora_blocks)}")
        if not str(lora_blocks[0]).startswith("urslora1:"):
            raise AssertionError(f"Unexpected lora_blocks[0] prefix: {str(lora_blocks[0])[:32]!r}")
        print(f"  -> inspect-shell valid=true, lora_blocks=1 ({str(lora_blocks[0])[:44]}...)", flush=True)

        # (d) Render BOTH base.shell and lora.shell with ursula sing
        for tag, shell_file, out_wav in (
            ("d1:sing-base", base_shell, base_wav),
            ("d2:sing-lora", lora_shell, lora_wav),
        ):
            run_cmd(
                [
                    str(args.ursula_bin),
                    "sing",
                    str(args.flow_bin),
                    str(args.vocoder),
                    "0",
                    "la la",
                    "60,64",
                    str(out_wav),
                    "--shell",
                    str(shell_file),
                    "--seed",
                    "42",
                    "--refine-steps",
                    "4",
                ],
                cwd=REPO_ROOT,
                label=tag,
            )

        base_stats = analyze_wav(base_wav)
        lora_stats = analyze_wav(lora_wav)
        diff = compare_waveforms(base_stats["samples"], lora_stats["samples"])
        distinct = diff["max_abs_diff"] > 1e-6

        print(
            f"  -> base.wav: {base_stats['duration_sec']:.2f}s @ {base_stats['sample_rate']} Hz, "
            f"rms={base_stats['rms']:.4f}, peak={base_stats['peak']:.4f}",
            flush=True,
        )
        print(
            f"  -> lora.wav: {lora_stats['duration_sec']:.2f}s @ {lora_stats['sample_rate']} Hz, "
            f"rms={lora_stats['rms']:.4f}, peak={lora_stats['peak']:.4f}",
            flush=True,
        )
        print(
            f"  -> diff(base, lora): max_abs={diff['max_abs_diff']:.6e}, rms={diff['rms_diff']:.6e}, "
            f"distinct={distinct}",
            flush=True,
        )

        if args.require_distinct and not distinct:
            raise AssertionError(
                f"Expected base.wav and lora.wav to be measurably distinct (max_abs_diff={diff['max_abs_diff']:.3e})"
            )
        if not distinct:
            print(
                "  -> NOTE: Waveforms are currently identical; re-run with --require-distinct once Rust URSLORA1 fold lands.",
                flush=True,
            )

        print("PASS: URSLORA1 MPS/CPU -> URSHELL1 -> Rust E2E verification succeeded.", flush=True)
        return 0
    finally:
        # (e) Clean up /tmp/ursula_lora_e2e on exit
        if not args.keep_tmp and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
            print(f"[e:cleanup] Removed {work_dir}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
