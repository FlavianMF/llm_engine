#!/usr/bin/env python3
"""
PROTOTYPE — throwaway verification and benchmark harness (Wayfinder ticket 08).
Purpose: validate the exact CLI contract, greedy-decode parity check, and Lenovo LOQ
hardware invariant checks before locking docs/spec.md.
"""

import argparse
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_MODEL = "models/Qwen3-0.6B-Q8_0.gguf"
VRAM_HEADROOM_MIB = 512

# Baselines recorded in ticket 04 (Qwen3-0.6B-Q8_0.gguf, tg128)
BASELINES_TOK_S = {
    "cpu": 37.02,
    "gpu": 241.15,
}

# Greedy-decode golden prompts from ticket 04
GOLDEN_CASES = [
    (
        "capital_france",
        "What is the capital of France? Reply in one short sentence.",
        "The capital of France is Paris.",
    ),
    (
        "cpu_caches",
        "Explain how CPU caches work in three concise sentences.",
        (
            "CPU caches are memory blocks that store frequently used data from "
            "the main memory (RAM) to reduce the need for repeated access. They "
            "store instructions and data that are most frequently used, improving "
            "processing speed. This reduces the number of memory accesses and "
            "speeds up program execution."
        ),
    ),
]


def query_gpu_once():
    """Return dict of live RTX 5050 telemetry via nvidia-smi, or None."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,power.draw,clocks.current.sm,clocks.current.memory,"
        "memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "power_w": float(parts[1]),
            "sm_mhz": int(parts[2]),
            "mem_mhz": int(parts[3]),
            "vram_used_mib": int(parts[4]),
            "vram_total_mib": int(parts[5]),
            "temp_c": int(parts[6]),
        }
    except Exception:
        return None


class GpuMonitor:
    """Background 200ms nvidia-smi poller for LOQ invariant checks."""

    def __init__(self, interval_s=0.2):
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            s = query_gpu_once()
            if s:
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def start(self):
        s = query_gpu_once()
        if s:
            self.samples.append(s)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)

    def summary(self):
        if not self.samples:
            return None
        return {
            "name": self.samples[0]["name"],
            "samples": len(self.samples),
            "peak_power_w": max(s["power_w"] for s in self.samples),
            "peak_sm_mhz": max(s["sm_mhz"] for s in self.samples),
            "peak_mem_mhz": max(s["mem_mhz"] for s in self.samples),
            "peak_vram_mib": max(s["vram_used_mib"] for s in self.samples),
            "vram_total_mib": self.samples[0]["vram_total_mib"],
            "peak_temp_c": max(s["temp_c"] for s in self.samples),
        }


def check_zero_toolchain(binary_path: Path):
    """Fail if the ELF binary contains compiler signature strings."""
    data = binary_path.read_bytes()
    sigs = [b"GCC: (", b"clang version", b"rustc version"]
    found = [s.decode() for s in sigs if s in data]
    return (len(found) == 0, found)


def parse_metrics(stderr_text: str):
    """Parse METRICS key=value line from engine stderr."""
    for line in stderr_text.splitlines():
        if line.startswith("METRICS "):
            kv = {}
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        kv[k] = float(v) if "." in v else int(v)
                    except ValueError:
                        kv[k] = v
            return kv
    return {}


def run_llama_cli_self_test(model_path: str, prompt: str, threads: int, max_tokens: int):
    """Run local llama-cli pure CPU (-dev none -ngl 0) as a harness self-test."""
    llama_cli = shutil.which("llama-cli") or str(Path.home() / ".local/bin/llama-cli")
    cmd = [
        llama_cli,
        "-m", model_path,
        "-dev", "none",
        "-ngl", "0",
        "-t", str(threads),
        "-st",
        "--simple-io",
        "--color", "off",
        "--temp", "0",
        "--top-k", "1",
        "--seed", "0",
        "-n", str(max_tokens),
        "--no-warmup",
        "--chat-template-kwargs", '{"enable_thinking":false}',
        "-p", prompt,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    # Extract assistant reply (strip prompt echo / thinking / llama.cpp footer)
    out = proc.stdout.strip()
    # Parse llama-cli eval speed if present in stdout/stderr
    combined = proc.stdout + "\n" + proc.stderr
    m_tg = re.search(r"Generation:\s*([0-9.]+)\s*t/s", combined)
    tg_tps = float(m_tg.group(1)) if m_tg else 0.0
    return proc.returncode, out, {"tg_tps": tg_tps, "wall_ms": round(elapsed_ms, 1)}


def run_custom_engine(engine: str, model: str, prompt: str, threads: int, max_tokens: int):
    """Run our Raw Machine Code Engine using the proposed CLI contract."""
    cmd = [
        engine,
        "-m", model,
        "-p", prompt,
        "-n", str(max_tokens),
        "-t", str(threads),
        "--greedy",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    metrics = parse_metrics(proc.stderr)
    if "gen_tokens" in metrics and "tg_ms" in metrics and metrics["tg_ms"] > 0:
        metrics["tg_tps"] = round(metrics["gen_tokens"] / (metrics["tg_ms"] / 1000.0), 2)
    metrics["wall_ms"] = round(elapsed_ms, 1)
    return proc.returncode, proc.stdout.strip(), metrics


def evaluate_loq_invariants(gpu_sum, tier: str):
    """Assert LOQ power, clock, and zero-sysmem-fallback invariants."""
    checks = []
    if not gpu_sum:
        checks.append(("GPU_TELEMETRY", "SKIP", "nvidia-smi unavailable"))
        return checks
    vram_limit = gpu_sum["vram_total_mib"] - VRAM_HEADROOM_MIB
    vram_ok = gpu_sum["peak_vram_mib"] <= vram_limit
    checks.append((
        "ZERO_SYSMEM_FALLBACK",
        "PASS" if vram_ok else "FAIL",
        f"peak_vram={gpu_sum['peak_vram_mib']} MiB <= limit={vram_limit} MiB "
        f"(total={gpu_sum['vram_total_mib']} MiB - {VRAM_HEADROOM_MIB} MiB headroom)",
    ))
    if tier in ("gpu", "hybrid"):
        power_ok = gpu_sum["peak_power_w"] >= 35.0
        checks.append((
            "LOQ_PERFORMANCE_TGP",
            "PASS" if power_ok else "WARN",
            f"peak_power={gpu_sum['peak_power_w']:.1f} W (expect 45-53 W in Performance mode)",
        ))
        checks.append((
            "GPU_CLOCKS_AND_TEMP",
            "INFO",
            f"peak_sm={gpu_sum['peak_sm_mhz']} MHz, peak_mem={gpu_sum['peak_mem_mhz']} MHz, "
            f"peak_temp={gpu_sum['peak_temp_c']} C",
        ))
    else:
        cpu_clean = gpu_sum["peak_vram_mib"] <= 512
        checks.append((
            "PURE_CPU_NO_CUDA",
            "PASS" if cpu_clean else "WARN",
            f"peak_vram={gpu_sum['peak_vram_mib']} MiB during CPU-only run",
        ))
    return checks


def main():
    ap = argparse.ArgumentParser(description="PROTOTYPE parity & LOQ benchmark harness")
    ap.add_argument("--mode", choices=["self-test", "engine"], default="self-test")
    ap.add_argument("--engine", default="", help="Path to Host Binary (when --mode engine)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tier", choices=["cpu", "gpu", "hybrid"], default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    print("=== PROTOTYPE HARNESS STATE ===")
    print(f"mode={args.mode} tier={args.tier} threads={args.threads} model={args.model}")

    if args.mode == "engine":
        eng_path = Path(args.engine)
        if not eng_path.is_file():
            print(f"ERROR: engine binary not found: {eng_path}")
            sys.exit(2)
        zt_ok, sigs = check_zero_toolchain(eng_path)
        print(f"ZERO_TOOLCHAIN: {'PASS' if zt_ok else 'FAIL'} (size={eng_path.stat().st_size} B, sigs={sigs})")

    mon = GpuMonitor()
    mon.start()
    all_pass = True
    speeds = []

    for case_id, prompt, expected in GOLDEN_CASES:
        if args.mode == "self-test":
            rc, out, metrics = run_llama_cli_self_test(args.model, prompt, args.threads, args.max_tokens)
            matched = expected in out
        else:
            rc, out, metrics = run_custom_engine(args.engine, args.model, prompt, args.threads, args.max_tokens)
            matched = (out == expected)
        ok = (rc == 0) and matched
        all_pass = all_pass and ok
        if metrics.get("tg_tps", 0) > 0:
            speeds.append(metrics["tg_tps"])
        print(f"[{'PASS' if ok else 'FAIL'}] parity:{case_id} rc={rc} metrics={metrics}")
        if not matched:
            print(f"  expected: {expected!r}")
            print(f"  got:      {out[:200]!r}")

    mon.stop()
    gpu_sum = mon.summary()
    print("\n=== LOQ HARDWARE INVARIANTS ===")
    for name, status, detail in evaluate_loq_invariants(gpu_sum, args.tier):
        print(f"[{status}] {name}: {detail}")
        if status == "FAIL":
            all_pass = False

    if speeds and args.tier in BASELINES_TOK_S:
        avg_tps = sum(speeds) / len(speeds)
        base = BASELINES_TOK_S[args.tier]
        print(f"\n=== SPEED VS BASELINE ({args.tier.upper()}) ===")
        print(f"measured={avg_tps:.2f} tok/s | baseline={base:.2f} tok/s | speedup={avg_tps / base:.2f}x")

    print(f"\nOVERALL: {'PASS' if all_pass else 'FAIL'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
