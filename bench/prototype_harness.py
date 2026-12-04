#!/usr/bin/env python3
"""
PROTOTYPE — verification and benchmark harness for llm_engine.
Validates the CLI contract, greedy-decode parity check, Lenovo LOQ hardware
invariants, Boost Companion preflight/session, and streaming GPU telemetry.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    from bench.gpu_boost import (
        BoostController,
        BoostError,
        GpuTelemetryMonitor,
        add_boost_args,
        check_post_run_boost_gate,
        format_telemetry_line,
    )
except ImportError:
    from gpu_boost import (
        BoostController,
        BoostError,
        GpuTelemetryMonitor,
        add_boost_args,
        check_post_run_boost_gate,
        format_telemetry_line,
    )

DEFAULT_MODEL = "models/Qwen3-0.6B-Q8_0.gguf"
HF_HOME = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
QWEN36_MOE_MODEL = str(
    HF_HOME
    / "hub"
    / "models--unsloth--Qwen3.6-35B-A3B-GGUF"
    / "snapshots"
    / "a483e9e6cbd595906af30beda3187c2663a1118c"
    / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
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


def _run_with_pid_vram(cmd: list[str], monitor: GpuTelemetryMonitor | None, check_pid_vram: bool):
    """Run subprocess while optionally sampling per-PID VRAM on demand."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak_pid_vram = 0
    if check_pid_vram and monitor is not None and monitor.available:
        peak_pid_vram = max(peak_pid_vram, monitor.query_pid_vram_mib(proc.pid))
    stdout_text, stderr_text = proc.communicate()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, stdout_text, stderr_text, elapsed_ms, peak_pid_vram


def run_llama_cli_self_test(
    model_path: str,
    prompt: str,
    threads: int,
    max_tokens: int,
    tier: str = "cpu",
    ctx: int | None = None,
    monitor: GpuTelemetryMonitor | None = None,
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
    rc, stdout_text, stderr_text, elapsed_ms, peak_pid_vram = _run_with_pid_vram(
        cmd, monitor=monitor, check_pid_vram=(tier == "cpu")
    )
    out = stdout_text.strip()
    combined = stdout_text + "\n" + stderr_text
    m_pp = re.search(r"Prompt:\s*([0-9.]+)\s*t/s", combined)
    m_tg = re.search(r"Generation:\s*([0-9.]+)\s*t/s", combined)
    pp_tps = float(m_pp.group(1)) if m_pp else 0.0
    tg_tps = float(m_tg.group(1)) if m_tg else 0.0
    metrics = {
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "wall_ms": round(elapsed_ms, 1),
        "pid_vram_mib": peak_pid_vram,
    }
    return rc, out, metrics


def run_custom_engine(
    engine: str,
    model: str,
    prompt: str,
    threads: int,
    max_tokens: int,
    ctx: int | None = None,
    tier: str = "cpu",
    monitor: GpuTelemetryMonitor | None = None,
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
    rc, stdout_text, stderr_text, elapsed_ms, peak_pid_vram = _run_with_pid_vram(
        cmd, monitor=monitor, check_pid_vram=(tier == "cpu")
    )
    metrics = parse_metrics(stderr_text)
    if "prompt_tokens" in metrics and "pp_ms" in metrics and metrics["pp_ms"] > 0:
        metrics["pp_tps"] = round(metrics["prompt_tokens"] / (metrics["pp_ms"] / 1000.0), 2)
    if "gen_tokens" in metrics and "tg_ms" in metrics and metrics["tg_ms"] > 0:
        metrics["tg_tps"] = round(metrics["gen_tokens"] / (metrics["tg_ms"] / 1000.0), 2)
    metrics["wall_ms"] = round(elapsed_ms, 1)
    metrics["pid_vram_mib"] = peak_pid_vram
    return rc, stdout_text.strip(), metrics


def evaluate_loq_invariants(
    telemetry_sum: dict | None,
    tier: str,
    *,
    vram_total_mib: int | None = None,
    peak_pid_vram_mib: int | None = None,
):
    """Assert LOQ power, clock, throttle, and zero-sysmem-fallback invariants."""
    checks = []
    if not telemetry_sum:
        checks.append(("GPU_TELEMETRY", "SKIP", "nvidia-smi unavailable"))
        return checks

    peak_vram = telemetry_sum.get("peak_vram_mib")
    if vram_total_mib is not None and peak_vram is not None:
        vram_limit = vram_total_mib - VRAM_HEADROOM_MIB
        vram_ok = peak_vram <= vram_limit
        checks.append((
            "ZERO_SYSMEM_FALLBACK",
            "PASS" if vram_ok else "FAIL",
            f"peak_vram={peak_vram} MiB <= limit={vram_limit} MiB "
            f"(total={vram_total_mib} MiB - {VRAM_HEADROOM_MIB} MiB headroom)",
        ))

    flags = telemetry_sum.get("flags") or []
    if tier in ("gpu", "hybrid"):
        unboosted = "unboosted" in flags
        throttled = "throttled" in flags
        checks.append((
            "LOQ_PERFORMANCE_TGP",
            "WARN" if unboosted else "PASS",
            f"peak_power={telemetry_sum.get('peak_power_w')} W, "
            f"enforced_limit={telemetry_sum.get('peak_enforced_limit_w')} W, "
            f"default_limit={telemetry_sum.get('default_power_limit_w')} W",
        ))
        checks.append((
            "GPU_THROTTLE_STATE",
            "WARN" if throttled else "PASS",
            f"flags={flags}, throttle_counts={telemetry_sum.get('throttle_counts')}",
        ))
        checks.append((
            "GPU_CLOCKS_AND_TEMP",
            "WARN" if "thermal_warning" in flags else "INFO",
            f"peak_sm={telemetry_sum.get('peak_sm_mhz')} MHz, "
            f"peak_mem={telemetry_sum.get('peak_mem_mhz')} MHz, "
            f"peak_temp={telemetry_sum.get('peak_temp_c')} C, "
            f"pstates={telemetry_sum.get('pstates')}",
        ))
    else:
        if peak_pid_vram_mib is not None:
            cpu_clean = peak_pid_vram_mib == 0
            checks.append((
                "PURE_CPU_NO_CUDA",
                "PASS" if cpu_clean else "FAIL",
                f"peak_pid_vram={peak_pid_vram_mib} MiB (gpu_peak_vram={peak_vram} MiB)",
            ))
        else:
            cpu_clean = (peak_vram or 0) <= 512
            checks.append((
                "PURE_CPU_NO_CUDA",
                "PASS" if cpu_clean else "WARN",
                f"peak_vram={peak_vram} MiB during CPU-only run",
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
    ap.add_argument("--json", dest="json_path", default=None, help="Optional JSON report output path")
    add_boost_args(ap)
    args = ap.parse_args()

    prof = MODEL_PROFILES[args.model_profile]
    model_path = args.model or prof["default_model"]
    ctx = args.ctx or prof["default_ctx"]

    try:
        boost_ctrl = BoostController(llm_boost_dir=args.llm_boost_dir)
    except BoostError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    with boost_ctrl:
        try:
            boost_status = boost_ctrl.prepare(boost=args.boost, require_boost=args.require_boost)
        except BoostError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(2)

        print("=== PROTOTYPE HARNESS STATE ===")
        print(
            f"mode={args.mode} profile={args.model_profile} tier={args.tier} "
            f"threads={args.threads} ctx={ctx} model={model_path}"
        )
        print(
            f"boost: state={boost_status['state']} reason={boost_status['reason']} "
            f"we_activated={boost_status['we_activated']} companion_found={boost_status['companion_found']}"
        )

        all_pass = True
        if args.mode == "engine":
            eng_path = Path(args.engine)
            if not eng_path.is_file():
                print(f"ERROR: engine binary not found: {eng_path}", file=sys.stderr)
                sys.exit(2)
            zt_ok, sigs = check_zero_toolchain(eng_path)
            all_pass = all_pass and zt_ok
            print(
                f"ZERO_TOOLCHAIN: {'PASS' if zt_ok else 'FAIL'} "
                f"(size={eng_path.stat().st_size} B, sigs={sigs})"
            )

        mon = GpuTelemetryMonitor()
        mon.start()
        tg_speeds = []
        pp_speeds = []
        case_reports = []
        peak_pid_vram_mib = 0

        try:
            for case_id, prompt, expected in prof["golden_cases"]:
                if args.mode == "self-test":
                    rc, out, metrics = run_llama_cli_self_test(
                        model_path,
                        prompt,
                        args.threads,
                        args.max_tokens,
                        tier=args.tier,
                        ctx=ctx,
                        monitor=mon,
                    )
                    matched = expected in out
                else:
                    rc, out, metrics = run_custom_engine(
                        args.engine,
                        model_path,
                        prompt,
                        args.threads,
                        args.max_tokens,
                        ctx=ctx,
                        tier=args.tier,
                        monitor=mon,
                    )
                    matched = (out == expected)
                ok = (rc == 0) and matched
                all_pass = all_pass and ok
                peak_pid_vram_mib = max(peak_pid_vram_mib, int(metrics.get("pid_vram_mib", 0)))
                if metrics.get("tg_tps", 0) > 0:
                    tg_speeds.append(metrics["tg_tps"])
                if metrics.get("pp_tps", 0) > 0:
                    pp_speeds.append(metrics["pp_tps"])
                case_reports.append({
                    "case_id": case_id,
                    "ok": ok,
                    "rc": rc,
                    "metrics": metrics,
                })
                print(f"[{'PASS' if ok else 'FAIL'}] parity:{case_id} rc={rc} metrics={metrics}")
                if not matched:
                    print(f"  expected: {expected!r}")
                    print(f"  got:      {out[:200]!r}")

            if mon.available and mon.sample_count == 0:
                mon.sample_now()
        finally:
            mon.stop()

        telemetry_sum = mon.summary(boost_state=boost_ctrl.state, tier=args.tier)
        invariants = evaluate_loq_invariants(
            telemetry_sum,
            args.tier,
            vram_total_mib=mon.vram_total_mib,
            peak_pid_vram_mib=peak_pid_vram_mib if args.tier == "cpu" else None,
        )

        print("\n=== LOQ HARDWARE INVARIANTS ===")
        for name, status, detail in invariants:
            print(f"[{status}] {name}: {detail}")
            if status == "FAIL":
                all_pass = False
        if telemetry_sum:
            print(f"[INFO] GPU_TELEMETRY_SUMMARY: {format_telemetry_line(telemetry_sum)}")

        try:
            check_post_run_boost_gate(
                telemetry_sum,
                require_boost=args.require_boost,
                tier=args.tier,
            )
        except BoostError as exc:
            print(f"[FAIL] REQUIRE_BOOST_GATE: {exc}", file=sys.stderr)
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
            print(
                f"avg={avg_pp:.2f} tok/s | baseline={base_pp:.2f} tok/s | "
                f"speedup={avg_pp / base_pp:.2f}x"
            )

        if args.json_path:
            report = {
                "mode": args.mode,
                "model_profile": args.model_profile,
                "tier": args.tier,
                "model": model_path,
                "threads": args.threads,
                "ctx": ctx,
                "overall_pass": all_pass,
                "cases": case_reports,
                "invariants": [
                    {"name": name, "status": status, "detail": detail}
                    for name, status, detail in invariants
                ],
                "boost": boost_ctrl.status_dict(),
                "telemetry": telemetry_sum,
            }
            out_path = Path(args.json_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            print(f"\nSaved prototype report JSON to {args.json_path}")

        print(f"\nOVERALL: {'PASS' if all_pass else 'FAIL'}")
        sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
