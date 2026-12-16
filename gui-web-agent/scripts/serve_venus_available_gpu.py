#!/usr/bin/env python3
"""Start the existing vLLM model without reserving nearly all free VRAM.

vLLM's normal profiling chooses the KV cache. The memory target is capped so a
mostly idle GPU does not become almost full at startup. This does not change
model precision, context length, batching, or execution mode.
"""

import argparse
import math
import os
import shutil
import subprocess
import sys


def gpu_memory_mib(index: int) -> tuple[int, int]:
    result = subprocess.run(
        [
            "nvidia-smi", "-i", str(index),
            "--query-gpu=memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError(f"Expected one GPU memory row, got {len(rows)}")
    free_text, total_text = (part.strip() for part in rows[0].split(","))
    free_mib, total_mib = int(free_text), int(total_text)
    if not (0 < free_mib <= total_mib):
        raise ValueError("nvidia-smi returned invalid free/total GPU memory")
    return free_mib, total_mib


def utilization(free_mib: int, total_mib: int, reserve_mib: int) -> float:
    if reserve_mib < 0:
        raise ValueError("GPU reserve cannot be negative")
    budget_mib = free_mib - reserve_mib
    if budget_mib <= 0:
        raise ValueError(
            f"Only {free_mib} MiB GPU memory is free; the startup reserve is "
            f"{reserve_mib} MiB"
        )
    # Round down so the vLLM startup check is below the free-memory snapshot.
    value = math.floor(budget_mib / total_mib * 10000) / 10000
    if value <= 0:
        raise ValueError("Available GPU memory is too small for vLLM's utilization setting")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--reserve-mib", type=int, default=2048,
                        help="VRAM left free for other processes and startup changes")
    parser.add_argument("--max-gpu-memory-utilization", type=float, default=0.45,
                        help="Maximum fraction of total VRAM to request (default: 0.45)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--served-model-name", default="UI-Venus-2-9B")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 < args.max_gpu_memory_utilization <= 1:
        parser.error("--max-gpu-memory-utilization must be greater than 0 and at most 1")

    try:
        free_mib, total_mib = gpu_memory_mib(args.gpu_index)
        fraction = min(utilization(free_mib, total_mib, args.reserve_mib),
                       args.max_gpu_memory_utilization)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.exit(2, f"GPU check failed: {exc}\n")

    command = [
        "vllm", "serve", args.model_path,
        "--served-model-name", args.served_model_name,
        "--host", args.host,
        "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", f"{fraction:.4f}",
    ]
    print(
        f"GPU {args.gpu_index}: {free_mib} MiB free / {total_mib} MiB total; "
        f"requesting at most {fraction * total_mib:.0f} MiB "
        f"({fraction:.4f} of total).", flush=True
    )
    print("Starting: " + " ".join(command), flush=True)
    if args.dry_run:
        return 0
    if shutil.which("vllm") is None:
        parser.exit(2, "vllm executable not found; activate the server virtual environment\n")
    os.execvp(command[0], command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
