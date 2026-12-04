#!/usr/bin/env python3
"""Thin Python launcher for llm_engine Host Binaries with optional Boost Session.

Usage:
    python3 bench/run_engine.py [--boost] [--require-boost] [--llm-boost-dir PATH] <target> [--] [engine args...]

Target aliases:
    serve  -> build/engine_serve
    hybrid -> build/engine_hybrid
    gpu    -> build/engine_gpu
    cpu    -> build/engine
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

try:
    from bench.gpu_boost import (
        BoostController,
        BoostError,
        GpuTelemetryMonitor,
        check_post_run_boost_gate,
        format_telemetry_line,
    )
except ImportError:
    from gpu_boost import (
        BoostController,
        BoostError,
        GpuTelemetryMonitor,
        check_post_run_boost_gate,
        format_telemetry_line,
    )

TARGET_ALIASES: dict[str, str] = {
    "serve": "build/engine_serve",
    "hybrid": "build/engine_hybrid",
    "gpu": "build/engine_gpu",
    "cpu": "build/engine",
}

USAGE_TEXT = (
    "Usage: python3 bench/run_engine.py "
    "[--boost] [--require-boost] [--llm-boost-dir PATH] <target> [--] [engine args...]\n"
    "Targets: serve | hybrid | gpu | cpu | <path-to-binary>\n"
)


def parse_launcher_argv(argv: Sequence[str]) -> dict[str, Any]:
    """Parse leading launcher options, <target>, optional --, and raw engine args."""
    boost = False
    require_boost = False
    llm_boost_dir: str | None = None
    idx = 0
    n = len(argv)

    while idx < n:
        tok = argv[idx]
        if tok in ("-h", "--help"):
            return {"help": True}
        if tok == "--boost":
            boost = True
            idx += 1
            continue
        if tok == "--require-boost":
            require_boost = True
            idx += 1
            continue
        if tok == "--llm-boost-dir":
            if idx + 1 >= n:
                raise ValueError("--llm-boost-dir requires a path argument")
            llm_boost_dir = argv[idx + 1]
            idx += 2
            continue
        if tok.startswith("--llm-boost-dir="):
            llm_boost_dir = tok.split("=", 1)[1]
            if not llm_boost_dir:
                raise ValueError("--llm-boost-dir requires a non-empty path argument")
            idx += 1
            continue
        if tok == "--":
            idx += 1
            break
        if tok.startswith("-"):
            raise ValueError(f"Unknown launcher flag before <target>: {tok}")
        break

    if idx >= n:
        raise ValueError("Missing <target> argument")

    target = argv[idx]
    idx += 1
    if idx < n and argv[idx] == "--":
        idx += 1

    engine_args = list(argv[idx:])
    return {
        "help": False,
        "boost": boost,
        "require_boost": require_boost,
        "llm_boost_dir": llm_boost_dir,
        "target": target,
        "engine_args": engine_args,
    }


def resolve_target(target: str) -> str:
    """Resolve shorthand alias or return explicit executable path."""
    return TARGET_ALIASES.get(target, target)


def infer_tier(target: str, engine_args: Sequence[str]) -> str:
    """Infer execution tier for telemetry heuristics and --require-boost gating."""
    for idx, tok in enumerate(engine_args):
        if tok == "--tier" and idx + 1 < len(engine_args):
            val = engine_args[idx + 1].strip().lower()
            if val in ("cpu", "gpu", "hybrid"):
                return val
        if tok.startswith("--tier="):
            val = tok.split("=", 1)[1].strip().lower()
            if val in ("cpu", "gpu", "hybrid"):
                return val

    if target == "cpu" or os.path.basename(resolve_target(target)) == "engine":
        return "cpu"
    if target == "hybrid" or os.path.basename(resolve_target(target)) == "engine_hybrid":
        return "hybrid"
    return "gpu"


def run_launcher(
    argv: Sequence[str],
    *,
    stderr: TextIO | None = None,
    boost_factory: Callable[..., BoostController] = BoostController,
    monitor_factory: Callable[..., GpuTelemetryMonitor] = GpuTelemetryMonitor,
    popen_factory: Callable[..., Any] = subprocess.Popen,
) -> int:
    """Execute the launcher workflow and return the exit code."""
    err = sys.stderr if stderr is None else stderr

    try:
        parsed = parse_launcher_argv(argv)
    except ValueError as exc:
        print(f"[run_engine] ERROR: {exc}\n{USAGE_TEXT}", file=err, flush=True)
        return 2

    if parsed.get("help"):
        print(USAGE_TEXT, file=err, flush=True)
        return 0

    binary_path = resolve_target(parsed["target"])
    engine_args: list[str] = parsed["engine_args"]
    tier = infer_tier(parsed["target"], engine_args)

    try:
        boost_ctrl = boost_factory(
            llm_boost_dir=parsed["llm_boost_dir"],
            stderr=err,
            install_signal_handlers=False,
        )
    except BoostError as exc:
        print(f"[run_engine] ERROR: {exc}", file=err, flush=True)
        return 2

    try:
        boost_status = boost_ctrl.prepare(
            boost=parsed["boost"],
            require_boost=parsed["require_boost"],
        )
    except BoostError as exc:
        print(f"[run_engine] ERROR: {exc}", file=err, flush=True)
        return 2

    print(
        f"[run_engine] target={binary_path} tier={tier} "
        f"boost_state={boost_status['state']} reason={boost_status['reason']} "
        f"we_activated={boost_status['we_activated']}",
        file=err,
        flush=True,
    )

    monitor = monitor_factory()
    monitor.start()
    child: Any = None
    child_rc = 1

    in_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint = signal.getsignal(signal.SIGINT) if in_main_thread else None
    prev_sigterm = signal.getsignal(signal.SIGTERM) if in_main_thread else None

    def _forward_signal(signum: int, _frame: Any) -> None:
        if child is not None and child.poll() is None:
            try:
                child.send_signal(signum)
            except OSError:
                pass

    if in_main_thread:
        signal.signal(signal.SIGINT, _forward_signal)
        signal.signal(signal.SIGTERM, _forward_signal)

    try:
        cmd = [binary_path, *engine_args]
        try:
            child = popen_factory(cmd)
        except OSError as exc:
            print(f"[run_engine] ERROR: failed to launch {binary_path}: {exc}", file=err, flush=True)
            return 127

        while True:
            try:
                child_rc = child.wait()
                break
            except KeyboardInterrupt:
                if child.poll() is None:
                    try:
                        child.send_signal(signal.SIGINT)
                    except OSError:
                        pass
                continue
    finally:
        if in_main_thread:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        if monitor.available and monitor.sample_count == 0:
            monitor.sample_now()
        monitor.stop()
        if boost_ctrl.we_activated_boost:
            print("[run_engine] restoring Boost Companion state...", file=err, flush=True)
        boost_ctrl.restore()

    telemetry_sum = monitor.summary(boost_state=boost_ctrl.state, tier=tier)
    print(
        f"[run_engine] exit={child_rc} {format_telemetry_line(telemetry_sum)}",
        file=err,
        flush=True,
    )

    exit_code = (128 + abs(child_rc)) if child_rc < 0 else int(child_rc)

    try:
        check_post_run_boost_gate(
            telemetry_sum,
            require_boost=parsed["require_boost"],
            tier=tier,
        )
    except BoostError as exc:
        print(f"[run_engine] ERROR: {exc}", file=err, flush=True)
        exit_code = 1

    return exit_code


def main() -> None:
    sys.exit(run_launcher(sys.argv[1:]))


if __name__ == "__main__":
    main()
