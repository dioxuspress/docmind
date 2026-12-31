#!/usr/bin/env python3
"""Zero-dependency offline parity & microbenchmark driver for examples/docmind."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str], cwd: Path) -> str:
  proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
  if proc.returncode != 0:
    sys.stderr.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
  return proc.stdout


def cargo_target_dir() -> Path:
  out = run_cmd(["cargo", "metadata", "--no-deps", "--format-version", "1"], ROOT)
  meta = json.loads(out)
  return Path(meta["target_directory"])


def main() -> None:
  parser = argparse.ArgumentParser(description="Run DocMind offline verification and benchmarks.")
  parser.add_argument("--profile", choices=["debug", "release"], default="release")
  parser.add_argument("--verify-only", action="store_true")
  parser.add_argument("--write", type=Path, default=None)
  args = parser.parse_args()

  build_cmd = ["cargo", "build", "-p", "docmind"]
  if args.profile == "release":
    build_cmd.append("--release")
  t_build = time.perf_counter()
  run_cmd(build_cmd, ROOT)
  build_seconds = round(time.perf_counter() - t_build, 2)

  target_dir = cargo_target_dir()
  bin_name = "docmind.exe" if os.name == "nt" else "docmind"
  bin_path = target_dir / args.profile / bin_name
  if not bin_path.exists():
    raise FileNotFoundError(f"Compiled binary not found at {bin_path}")
  bin_bytes = bin_path.stat().st_size

  t_suite = time.perf_counter()
  golden = json.loads(run_cmd([str(bin_path), "verify-golden"], ROOT))
  memory = json.loads(run_cmd([str(bin_path), "memory-budget"], ROOT))
  retrieval = json.loads(run_cmd([str(bin_path), "retrieval-ctc"], ROOT))
  rl_cal = json.loads(run_cmd([str(bin_path), "rl-calibration"], ROOT))
  gateway = json.loads(run_cmd([str(bin_path), "gateway-audit"], ROOT))
  bench_cmd = [str(bin_path), "bench"]
  if args.verify_only:
    bench_cmd.append("--verify-only")
  bench = json.loads(run_cmd(bench_cmd, ROOT))
  suite_seconds = round(time.perf_counter() - t_suite, 3)

  # Enforce hard numerical & safety gates
  assert golden["candle_unmerged_parity"]["worst_abs_err"] < 1e-5
  assert golden["burn_flex_parity"]["worst_abs_err"] < 1e-5
  assert golden["candle_merged_vs_unmerged_logits_err"] < 1e-5
  assert golden["burn_untransposed_square_drift"] > 0.1
  assert golden["burn_missing_lora_scale_drift"] > 0.1
  assert memory["qlora_nf4_ckpt"]["fits_24gib_l4"] is True
  assert memory["nf4_dora_and_merge_guard"]["naive_4bit_inplace_merge_max_err"] > 0.02
  assert retrieval["unfiltered_top1_clause"] == "C104-2023-REVOKED"
  assert retrieval["filtered_top1_clause"] == "C209-2026-ACTIVE"
  assert retrieval["clean_mask_audit"]["valid_assistant_only"] is True
  assert retrieval["leaked_mask_audit"]["valid_assistant_only"] is False
  assert rl_cal["temperature_calibration"]["rank_order_preserved"] is True
  assert gateway["uncaught_hallucination_leaks"] == 0
  assert gateway["backpressure_dropped"] == 1

  rustc_ver = run_cmd(["rustc", "--version"], ROOT).strip()
  ledger = {
    "project": "docmind",
    "version": "1.0.0",
    "profile": args.profile,
    "verify_only": args.verify_only,
    "environment": {
      "os": platform.system(),
      "arch": platform.machine(),
      "rustc": rustc_ver,
    },
    "binary": {
      "bytes": bin_bytes,
      "mib": round(bin_bytes / (1024 * 1024), 2),
      "build_seconds": build_seconds,
      "offline_suite_seconds": suite_seconds,
    },
    "golden_verification": golden,
    "memory_and_nf4": memory,
    "retrieval_ctc_mask_vlm": retrieval,
    "rl_and_calibration": rl_cal,
    "gateway_audit": gateway,
    "microbenchmarks": bench,
  }

  if args.write is not None:
    args.write.parent.mkdir(parents=True, exist_ok=True)
    args.write.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  print(
    f"DOCMIND_BENCH_PASS profile={args.profile} binary_mib={ledger['binary']['mib']} "
    f"candle_merged_us={bench['candle_batch8_merged_us']} "
    f"burn_merged_us={bench['burn_flex_batch8_merged_us']} "
    f"candle_err={bench['candle_parity_worst_abs_err']:.3e} "
    f"burn_err={bench['burn_parity_worst_abs_err']:.3e} "
    f"gateway_leaks={gateway['uncaught_hallucination_leaks']}"
  )


if __name__ == "__main__":
  main()
