# Specification: `llm-boost` Integration & Unified GPU Telemetry (`llm_engine`)

Status: **Locked** (Wayfinder Map: [boost-map.md](wayfinder/boost-map.md))

## 1. Scope, Ownership & Architecture Boundary

- **Python tooling layer only**: All boost orchestration and **GPU Telemetry** live in zero-dependency Python stdlib modules under `bench/`.
- **Host Binary untouched**: `build/engine`, `build/engine_gpu`, `build/engine_hybrid`, and `build/engine_serve` stay pure Linux ELF64 under the **Zero-Toolchain Rule**. They never call PowerShell, Windows WMI, or NVML.
- **External Boost Companion**: `llm_engine` invokes [llm-boost](../../llm-boost/README.md) as an optional external **Boost Companion**. Never duplicate `Set-LenovoBoost.ps1` or `profiles/*.json` inside `llm_engine`.
- **UAC policy**: Check-only preflight runs by default with zero UAC prompts. Invoke UAC (`-Profile llm`) only on explicit `--boost`.
- **Safety guardrails**: Never pass `-Force` automatically. Degrade gracefully to telemetry-only or no-op on native Linux, non-Lenovo hosts, or machines without `llm-boost`.
- **Out of scope**: Native Linux Lenovo WMI/EC control, `llm-boost` interactive onboarding interviews, and any host-power logic inside ELF64 binaries.

## 2. Shared Module Contract (`bench/gpu_boost.py`)

Unify companion discovery, no-UAC state detection, **Boost Session** lifecycle, and streaming **GPU Telemetry** in one stdlib-only module: `bench/gpu_boost.py`.

### 2.1 Companion Discovery Order

Resolve the **Boost Companion** root directory in this exact order:

1. `--llm-boost-dir <path>` CLI argument.
2. `LLM_BOOST_HOME` environment variable.
3. Sibling `../llm-boost` relative to the `llm_engine` repository root.

Validation rules:
- If an explicit path (`--llm-boost-dir` or `LLM_BOOST_HOME`) does not contain `scripts/Set-LenovoBoost.ps1`, raise a fast configuration error and exit non-zero. Do not fall back.
- If no explicit path is set and `../llm-boost/scripts/Set-LenovoBoost.ps1` is absent, or the host is not WSL2 with `/mnt/c` mounted, mark companion state as `unavailable`.
- Skip `powershell.exe -Detect` in both check-only preflight and `--boost`. Delegate **Hardware Profile** matching directly to `Set-LenovoBoost.ps1 -Profile llm` and surface its `stderr` on mismatch.

### 2.2 WSL2 PowerShell & Win32 IPC

- PowerShell binary: `/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe`.
- Powercfg binary: `/mnt/c/Windows/System32/powercfg.exe`.
- Path translation for `Set-LenovoBoost.ps1`: call `wslpath -w <posix_path>`; if `wslpath` is absent, fall back to `\\wsl.localhost\<WSL_DISTRO_NAME><posix_path_with_backslashes>`.
- Command shape: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File <win_path> -Profile <llm|restore>`.
- Always decode Windows JSON files with `utf-8-sig` (PowerShell 5.1 BOM safety) and run subprocesses with `text=True` (CRLF normalization).
- Never rely on parsing `Set-LenovoBoost.ps1 -Status` stdout (`Write-Host` appends a non-JSON line after `last-state.json`).

### 2.3 No-UAC State Detection & State Machine

Read host boost state without triggering UAC by combining three non-elevated signals:

1. **Direct DrvFS cache read**: Scan `/mnt/c/Users/*/AppData/Local/llm-boost` (ignoring `Default`, `Public`, `All Users`, `Default User`). If multiple matches exist, select the directory with the newest `last-state.json` (or `previous-state.json`).
2. **Boot-time freshness**: Compare `last-state.json` `st_mtime` against `time.time() - float(Path("/proc/uptime").read_text().split()[0])`.
3. **Active Windows power plan**: Run `powercfg.exe /getactivescheme` (`5s` timeout), extract the 36-char GUID with `re.search(r"([0-9a-fA-F-]{36})", stdout)`, and compare (case-insensitive) against `last-state.json["PowerPlan"]` (falling back to `llm.powerPlan` from `profiles/*.json`).

| State | Condition | Diagnostic `reason` examples |
| :--- | :--- | :--- |
| `unavailable` | Non-WSL2 host, `/mnt/c` missing, or companion absent | `non_wsl2`, `companion_missing` |
| `not_boosted` | Companion found and `previous-state.json` absent | `no_active_marker` |
| `boosted` | `previous-state.json` exists, `last-state.json` newer than current boot, and `powercfg` GUID matches expected `powerPlan` | `verified_cache_and_powerplan` |
| `stale_or_degraded` | `previous-state.json` exists, but cache predates boot, `powercfg` disagrees/fails/times out, or `last-state.json` is unreadable | `cache_predates_boot`, `powerplan_mismatch`, `powercfg_failed`, `corrupt_cache` |

### 2.4 Boost Session Lifecycle, Timeouts & Signal Handling

- **Ownership rule**:
  - Without `--boost`: preflight only, `we_activated_boost = False`, never invoke UAC, never restore.
  - With `--boost` and `state == "boosted"`: skip UAC, `we_activated_boost = False`, never restore.
  - With `--boost` and `state in ("not_boosted", "stale_or_degraded")`: invoke `-Profile llm` (triggers UAC). On exit `0`, start a **Boost Session** (`we_activated_boost = True`).
- **Fail-fast policy**: If `--boost` is passed and companion is `unavailable`, UAC is cancelled, or `-Profile llm` exits non-zero / times out, abort immediately with a non-zero exit code and clear `stderr` diagnostics.
- **Timeouts**: `60s` for UAC-interactive commands (`-Profile llm`, `-Profile restore`); `5s` for non-elevated probes (`powercfg.exe`).
- **No `--no-restore` flag**: Keep the CLI minimal. Users running multiple benchmarks back-to-back can run `llm-boost llm` externally so `llm_engine` sees `boosted` and skips both UAC and restore.
- **Restore on exit**: When `we_activated_boost` is `True`, register an idempotent restore guard for normal exit (`atexit` / context manager `__exit__`), `SIGINT`, and `SIGTERM` that runs `-Profile restore` once.
  - A second `SIGINT` while restore is waiting aborts restore immediately.
  - If restore fails, times out, is cancelled at UAC, or is interrupted by a second `SIGINT`, log a warning with the manual recovery command (`llm-boost restore`) to `stderr` and exit cleanly without hanging.

## 3. Streaming GPU Telemetry & Heuristics (`GpuTelemetryMonitor`)

### 3.1 Binary Resolution & Streaming Query

- Resolve `nvidia-smi`: prefer `/usr/lib/wsl/lib/nvidia-smi` if executable, else `shutil.which("nvidia-smi")`. If absent, degrade to a graceful no-op (`summary() -> None`).
- Launch one persistent streaming child process:
  ```text
  nvidia-smi --query-gpu=name,pstate,clocks.current.sm,clocks.current.memory,power.draw,enforced.power.limit,power.default_limit,temperature.gpu,memory.used,memory.total,utilization.gpu,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown --format=csv,noheader,nounits --loop-ms=200
  ```
- **Validated driver gotchas (RTX 5050 Laptop, driver `617.42`)**:
  - Do **not** query `power.limit` (returns `[N/A]`); always use `enforced.power.limit` and `power.default_limit`.
  - Do **not** check `clocks_event_reasons.active != 0` (`0x400` `Reliability` is asserted even at idle); use the four explicit boolean columns above.
- **O(1) accumulators**: Maintain thread-safe (`threading.Lock`) running lifetime and windowed accumulators (`reset_window()`, `sample_now()`, `summary()`, `window_summary()`) without storing unbounded sample lists, so long-running `engine_serve` sessions use constant memory.
- **Per-PID VRAM**: Query `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits` on demand (`query_pid_vram_mib(pid)` at window boundaries or `--tier cpu` checks) instead of polling inside the 200 ms loop.

### 3.2 Hardware-Agnostic Heuristics (`gpu` and `hybrid` runs)

Thresholds are relative to `power.default_limit` so future `llm-boost/profiles/*.json` laptops work without hardcoded wattage:

- **`unboosted` flag**: Set when preflight `boost_state != "boosted"` OR `peak_enforced_limit_w <= power_default_limit_w + 1.0` (automatically catches the Lenovo LOQ 35 W High-Performance cap).
- **`throttled` flag**: Set when any sample has `hw_thermal_slowdown`, `sw_thermal_slowdown`, or `hw_power_brake_slowdown` active, OR when `sw_power_cap` is active on `>= 25%` of busy samples (`util_gpu_pct >= 50%`) while `enforced.power.limit <= power_default_limit_w + 1.0`.
- **Thermal warning (non-fatal)**: Emit a warning when `peak_temp_c >= 85`.

### 3.3 `--require-boost` Gating & `--tier cpu` Rules

- **`--require-boost`**:
  - Never triggers UAC on its own (UAC requires explicit `--boost`).
  - Preflight gate: fail fast before execution if `boost_state != "boosted"` (after attempting `--boost` if both flags are set).
  - Post-run gate (`gpu` and `hybrid` runs): exit non-zero if telemetry flags `unboosted` or `throttled`.
- **`--tier cpu`**:
  - Keep `GpuTelemetryMonitor` active (with on-demand per-PID VRAM checks) to preserve the `0 MiB` / `PURE_CPU_NO_CUDA` invariant.
  - Honor explicit `--boost` on `--tier cpu` (activates Lenovo Performance fan curve and CPU thermal headroom).
  - Skip GPU `unboosted` and `throttled` warnings by default on `--tier cpu`. When `--require-boost` is combined with `--tier cpu`, gate only on preflight `boost_state == "boosted"`.

## 4. Harness Integration (`prototype_harness.py` & `serve_harness.py`)

- Replace `GpuMonitor` in [bench/prototype_harness.py](../bench/prototype_harness.py) and `VramPoller` in [bench/serve_harness.py](../bench/serve_harness.py) with `GpuTelemetryMonitor` and `BoostController` from `bench/gpu_boost.py`.
- Add identical CLI flags to both harnesses:
  - `--boost`: Activate boost via **Boost Companion** if not already `boosted`, and restore on exit.
  - `--require-boost`: Enforce preflight and post-run boost/throttle gates.
  - `--llm-boost-dir <path>`: Explicit path override for the **Boost Companion**.
- Add `--json <path>` to `bench/prototype_harness.py` (optional structured run report).
- Embed two consistent JSON sub-objects in every row of `serve_harness.py --bench-json` and in `prototype_harness.py --json`:

```json
{
  "boost": {
    "state": "boosted",
    "reason": "verified_cache_and_powerplan",
    "we_activated": false,
    "companion_found": true
  },
  "telemetry": {
    "peak_power_w": 54.8,
    "peak_enforced_limit_w": 57.3,
    "default_power_limit_w": 35.0,
    "peak_sm_mhz": 1950,
    "peak_mem_mhz": 11001,
    "peak_vram_mib": 5884,
    "peak_temp_c": 71,
    "pstates": ["P2", "P4"],
    "throttle_counts": {
      "sw_power_cap": 0,
      "hw_thermal_slowdown": 0,
      "sw_thermal_slowdown": 0,
      "hw_power_brake_slowdown": 0
    },
    "flags": []
  }
}
```

When `nvidia-smi` is unavailable, emit `"telemetry": null`.

## 5. Thin Python Launcher (`bench/run_engine.py`)

CLI contract:

```text
python3 bench/run_engine.py [--boost] [--require-boost] [--llm-boost-dir PATH] <target> [--] [engine args...]
```

- **Target resolution**: Accept shorthand aliases (`serve` -> `build/engine_serve`, `hybrid` -> `build/engine_hybrid`, `gpu` -> `build/engine_gpu`, `cpu` -> `build/engine`) or any explicit executable path.
- **Pass-through**: Forward all remaining arguments untouched to the **Host Binary** (supporting `--` as an optional separator).
- **Output hygiene**: Print startup boost status and exit telemetry summary to `stderr` only, keeping child `stdout` completely clean for interactive `--chat` and piped output.
- **Signals & exit**: Forward `SIGINT` and `SIGTERM` to the child process, wait for child exit, stop `GpuTelemetryMonitor`, run restore if `we_activated_boost` is `True`, and exit with the child's return code (or non-zero if `--require-boost` post-run gate fails).

## 6. Verification Contract

### 6.1 Mocked Unit Test Suite (`bench/test_gpu_boost.py`, stdlib `unittest`)

Must pass offline on any Linux/WSL2 host with zero hardware or UAC side effects:

1. **Discovery**: `--llm-boost-dir` > `LLM_BOOST_HOME` > `../llm-boost` precedence; fail-fast on invalid explicit path; `unavailable` on missing sibling or native Linux (`/mnt/c` absent).
2. **No-UAC state machine**: `boosted`, `not_boosted`, `stale_or_degraded` (pre-boot `st_mtime`, `powercfg` GUID mismatch, `powercfg` timeout/failure, unreadable `last-state.json`), multi-user `/mnt/c/Users/*` newest-file tiebreaker, `utf-8-sig` BOM decoding.
3. **Boost activation & ownership**: Skip UAC on `boosted` (`we_activated_boost=False`); run `-Profile llm` without `-Force` on `not_boosted` / `stale_or_degraded` (`we_activated_boost=True`); fail fast on UAC cancel, non-zero exit, `60s` timeout, or `unavailable`.
4. **Restore & signals**: Idempotent single restore on normal exit / `SIGINT` / `SIGTERM`; zero restore when `we_activated_boost=False`; second `SIGINT` breaks out and prints `llm-boost restore`; restore failure prints warning + manual command.
5. **Telemetry & heuristics**: Streaming CSV parsing (including `[N/A]` tolerance), O(1) lifetime + windowed peaks, `unboosted` on `enforced.power.limit <= default_limit + 1.0`, `throttled` on thermal/power-brake bits or `>= 25%` busy `sw_power_cap` at base TGP (zero false positives on idle or boosted power cap), `>= 85 C` warning, `--require-boost` preflight/post-run gating, `--tier cpu` rules, `nvidia-smi` absent -> `None`.
6. **Launcher CLI**: Alias mapping (`serve`/`hybrid`/`gpu`/`cpu`/explicit path), `--` pass-through, `stderr`-only status output, child exit code propagation.

### 6.2 Live Lenovo LOQ Smoke Checks (Unsandboxed WSL2 Host)

Run manually on the target Lenovo LOQ (i7-13650HX + RTX 5050 Laptop, WSL2) after unit tests pass:

1. **Direct DrvFS & `powercfg` spot-check**: Verify `/mnt/c/Users/*/AppData/Local/llm-boost/{previous-state,last-state}.json` read and `powercfg.exe /getactivescheme` GUID extraction (blocked in agent sandbox during Ticket 01).
2. **Zero-UAC preflight**: Run `prototype_harness.py --tier gpu --json /tmp/proto.json` and `serve_harness.py --bench --bench-tiers gpu --bench-concurrency 1 --bench-json /tmp/serve.json` without `--boost`; confirm zero UAC prompts and valid `boost` + `telemetry` JSON fields.
3. **Managed Boost Session**: Run `bench/run_engine.py --boost --require-boost serve models/Qwen3-0.6B-Q8_0.gguf --tier gpu --slots 2`, confirm UAC activation, `enforced.power.limit > 35 W`, clean `SIGINT` shutdown, and automatic restore.
4. **CPU tier invariant**: Run `prototype_harness.py --tier cpu` and confirm `PURE_CPU_NO_CUDA` (`0 MiB` PID VRAM) passes without spurious GPU `unboosted` warnings.

## 7. Implementation Handoff Checklist

Files to create or update in the build session:

- Create `bench/gpu_boost.py` (`BoostController`, `GpuTelemetryMonitor`, shared CLI/JSON helpers).
- Create `bench/run_engine.py` (thin launcher for `engine_serve`, `engine_hybrid`, `engine_gpu`, `engine`).
- Create `bench/test_gpu_boost.py` (stdlib `unittest` suite covering Section 6.1).
- Update `bench/prototype_harness.py` (replace `GpuMonitor`, add `--boost`, `--require-boost`, `--llm-boost-dir`, `--json`).
- Update `bench/serve_harness.py` (replace `VramPoller`, add `--boost`, `--require-boost`, `--llm-boost-dir`, enrich `--bench-json`).
- Update `README.md` with brief usage examples for `--boost`, `--require-boost`, and `bench/run_engine.py`.
