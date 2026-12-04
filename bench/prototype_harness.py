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
QWEN36_MOE_MODEL = (
    "/home/flv/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-GGUF/"
    "snapshots/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
)
VRAM_HEADROOM_MIB = 512

# Model profiles with exact greedy-decode golden cases and llama.cpp baselines
MODEL_PROFILES = {
    "qwen3-0.6b": {
        "default_model": DEFAULT_MODEL,
        "baselines_tg": {"cpu": 37.02, "gpu": 241.15},
        "baselines_pp": {},
        "default_ctx": None,
        "golden_cases": [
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
        ],
    },
    "qwen36-moe": {
        "default_model": QWEN36_MOE_MODEL,
        # llama-cli -ot ".ffn_.*_exps.=CPU" baseline on Lenovo LOQ RTX 5050 + DDR5
        "baselines_tg": {"hybrid": 4.40},
        "baselines_pp": {"hybrid": 2.10},
        "default_ctx": 4096,
        "golden_cases": [
            (
                "capital_france",
                "What is the capital of France? Reply in one short sentence.",
                "The capital of France is Paris.",
            ),
            (
                "cpu_caches",
                "Explain how CPU caches work in three concise sentences.",
                (
                    "CPU caches are small, high-speed memory locations situated close to "
                    "the processor that store frequently accessed data and instructions from "
                    "the main RAM. By keeping this information readily available, the cache "
                    "significantly reduces the time the CPU spends waiting for data, thereby "
                    "accelerating overall system performance. This hierarchy operates on the "
                    "principle of locality, where recently or"
                ),
            ),
        ],
    },
}

# Backwards-compatible aliases
BASELINES_TOK_S = MODEL_PROFILES["qwen3-0.6b"]["baselines_tg"]
GOLDEN_CASES = MODEL_PROFILES["qwen3-0.6b"]["golden_cases"]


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


def run_llama_cli_self_test(
    model_path: str, prompt: str, threads: int, max_tokens: int,
    tier: str = "cpu", ctx: int | None = None,
):
    """Run local llama-cli baseline for the requested tier."""
    llama_cli = shutil.which("llama-cli") or str(Path.home() / ".local/bin/llama-cli")
    cmd = [llama_cli, "-m", model_path]
    if tier == "hybrid":
        cmd += ["-ngl", "99", "-ot", ".ffn_.*_exps.=CPU"]
    elif tier == "gpu":
        cmd += ["-ngl", "99"]
    else:
        cmd += ["-dev", "none", "-ngl", "0"]
    if ctx:
        cmd += ["-c", str(ctx)]
    cmd += [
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
    out = proc.stdout.strip()
    combined = proc.stdout + "\n" + proc.stderr
    m_pp = re.search(r"Prompt:\s*([0-9.]+)\s*t/s", combined)
    m_tg = re.search(r"Generation:\s*([0-9.]+)\s*t/s", combined)
    pp_tps = float(m_pp.group(1)) if m_pp else 0.0
    tg_tps = float(m_tg.group(1)) if m_tg else 0.0
    return proc.returncode, out, {"pp_tps": pp_tps, "tg_tps": tg_tps, "wall_ms": round(elapsed_ms, 1)}


def run_custom_engine(
    engine: str, model: str, prompt: str, threads: int, max_tokens: int,
    ctx: int | None = None,
):
    """Run our Raw Machine Code Engine using the CLI contract."""
    cmd = [
        engine,
        "-m", model,
        "-p", prompt,
        "-n", str(max_tokens),
        "-t", str(threads),
        "--greedy",
    ]
    if ctx:
        cmd += ["-c", str(ctx)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    metrics = parse_metrics(proc.stderr)
    if "prompt_tokens" in metrics and "pp_ms" in metrics and metrics["pp_ms"] > 0:
        metrics["pp_tps"] = round(metrics["prompt_tokens"] / (metrics["pp_ms"] / 1000.0), 2)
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
    ap.add_argument("--model-profile", choices=sorted(MODEL_PROFILES.keys()), default="qwen3-0.6b")
    ap.add_argument("--engine", default="", help="Path to Host Binary (when --mode engine)")
    ap.add_argument("--model", default="", help="Override model GGUF path")
    ap.add_argument("--tier", choices=["cpu", "gpu", "hybrid"], default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=0, help="Override context length (-c)")
    args = ap.parse_args()

    prof = MODEL_PROFILES[args.model_profile]
    model_path = args.model or prof["default_model"]
    ctx = args.ctx or prof["default_ctx"]

    print("=== PROTOTYPE HARNESS STATE ===")
    print(f"mode={args.mode} profile={args.model_profile} tier={args.tier} threads={args.threads} ctx={ctx} model={model_path}")

    all_pass = True
    if args.mode == "engine":
        eng_path = Path(args.engine)
        if not eng_path.is_file():
            print(f"ERROR: engine binary not found: {eng_path}")
            sys.exit(2)
        zt_ok, sigs = check_zero_toolchain(eng_path)
        all_pass = all_pass and zt_ok
        print(f"ZERO_TOOLCHAIN: {'PASS' if zt_ok else 'FAIL'} (size={eng_path.stat().st_size} B, sigs={sigs})")

    mon = GpuMonitor()
    mon.start()
    tg_speeds = []
    pp_speeds = []

    for case_id, prompt, expected in prof["golden_cases"]:
        if args.mode == "self-test":
            rc, out, metrics = run_llama_cli_self_test(
                model_path, prompt, args.threads, args.max_tokens, tier=args.tier, ctx=ctx,
            )
            matched = expected in out
        else:
            rc, out, metrics = run_custom_engine(
                args.engine, model_path, prompt, args.threads, args.max_tokens, ctx=ctx,
            )
            matched = (out == expected)
        ok = (rc == 0) and matched
        all_pass = all_pass and ok
        if metrics.get("tg_tps", 0) > 0:
            tg_speeds.append(metrics["tg_tps"])
        if metrics.get("pp_tps", 0) > 0:
            pp_speeds.append(metrics["pp_tps"])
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

    if tg_speeds and args.tier in prof["baselines_tg"]:
        avg_tg = sum(tg_speeds) / len(tg_speeds)
        max_tg = max(tg_speeds)
        base_tg = prof["baselines_tg"][args.tier]
        print(f"\n=== DECODE SPEED VS BASELINE ({args.tier.upper()}) ===")
        print(
            f"avg={avg_tg:.2f} tok/s | peak={max_tg:.2f} tok/s | "
            f"baseline={base_tg:.2f} tok/s | speedup={avg_tg / base_tg:.2f}x (peak {max_tg / base_tg:.2f}x)"
        )
    if pp_speeds and args.tier in prof["baselines_pp"]:
        avg_pp = sum(pp_speeds) / len(pp_speeds)
        base_pp = prof["baselines_pp"][args.tier]
        print(f"\n=== PREFILL SPEED VS BASELINE ({args.tier.upper()}) ===")
        print(f"avg={avg_pp:.2f} tok/s | baseline={base_pp:.2f} tok/s | speedup={avg_pp / base_pp:.2f}x")

    print(f"\nOVERALL: {'PASS' if all_pass else 'FAIL'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
