#!/usr/bin/env python3
"""Zero-dependency Boost Companion orchestration and streaming GPU telemetry.

Implements Sections 2 and 3 of docs/boost-spec.md for llm_engine:
- Companion discovery (--llm-boost-dir > LLM_BOOST_HOME > ../llm-boost)
- No-UAC WSL2 state detection (DrvFS cache + /proc/uptime + powercfg.exe)
- Managed Boost Session lifecycle with idempotent restore on exit/SIGINT/SIGTERM
- Persistent streaming nvidia-smi telemetry with O(1) lifetime and windowed stats
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, TextIO

DEFAULT_UAC_TIMEOUT_S = 60.0
DEFAULT_PROBE_TIMEOUT_S = 5.0
DEFAULT_TELEMETRY_INTERVAL_MS = 200

IGNORED_WINDOWS_USERS = frozenset({"default", "public", "all users", "default user"})
GUID_RE = re.compile(r"([0-9a-fA-F-]{36})")

NVIDIA_SMI_QUERY_FIELDS = (
    "name,pstate,clocks.current.sm,clocks.current.memory,"
    "power.draw,enforced.power.limit,power.default_limit,"
    "temperature.gpu,memory.used,memory.total,utilization.gpu,"
    "clocks_event_reasons.sw_power_cap,"
    "clocks_event_reasons.hw_thermal_slowdown,"
    "clocks_event_reasons.sw_thermal_slowdown,"
    "clocks_event_reasons.hw_power_brake_slowdown"
)

WSL_NVIDIA_SMI_PATH = Path("/usr/lib/wsl/lib/nvidia-smi")
SCRIPT_REL_PATH = Path("scripts") / "Set-LenovoBoost.ps1"


class BoostError(RuntimeError):
    """Base error for boost configuration, activation, or gating failures."""


class BoostConfigError(BoostError):
    """Raised when an explicit companion path is invalid."""


class BoostActivationError(BoostError):
    """Raised when --boost cannot activate the Boost Companion."""


class BoostRequirementError(BoostError):
    """Raised when --require-boost fails preflight or post-run gating."""


def add_boost_args(parser: argparse.ArgumentParser) -> None:
    """Register standard boost CLI flags on an argparse parser."""
    parser.add_argument(
        "--boost",
        action="store_true",
        help="Activate Boost Companion (-Profile llm) if not already boosted, and restore on exit.",
    )
    parser.add_argument(
        "--require-boost",
        action="store_true",
        help="Fail fast if preflight is not boosted or if post-run GPU telemetry flags unboosted/throttled.",
    )
    parser.add_argument(
        "--llm-boost-dir",
        default=None,
        help="Explicit path override for the external llm-boost companion repository.",
    )


def default_repo_root() -> Path:
    """Return the llm_engine repository root containing bench/gpu_boost.py."""
    return Path(__file__).resolve().parent.parent


def is_wsl2_host(
    mnt_c: Path = Path("/mnt/c"),
    proc_version_path: Path = Path("/proc/version"),
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when running on WSL2 with /mnt/c mounted."""
    if not mnt_c.is_dir():
        return False
    env_map = os.environ if env is None else env
    if env_map.get("WSL_DISTRO_NAME") or env_map.get("WSL_INTEROP"):
        return True
    try:
        version_text = proc_version_path.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False
    return "microsoft" in version_text or "wsl" in version_text


def resolve_companion_dir(
    llm_boost_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
) -> tuple[Path | None, bool, str | None]:
    """Resolve Boost Companion root in strict precedence order.

    Precedence:
    1. --llm-boost-dir CLI argument
    2. LLM_BOOST_HOME environment variable
    3. Sibling ../llm-boost relative to llm_engine repository root

    Raises BoostConfigError immediately if an explicit path lacks
    scripts/Set-LenovoBoost.ps1.
    Returns (companion_dir_or_None, was_explicit, source_label).
    """
    env_map = os.environ if env is None else env
    if llm_boost_dir is not None and str(llm_boost_dir).strip():
        candidate = Path(str(llm_boost_dir)).expanduser()
        script_path = candidate / SCRIPT_REL_PATH
        if not script_path.is_file():
            raise BoostConfigError(
                f"Invalid --llm-boost-dir: missing {SCRIPT_REL_PATH} under {candidate}"
            )
        return candidate, True, "--llm-boost-dir"

    env_dir = env_map.get("LLM_BOOST_HOME", "").strip()
    if env_dir:
        candidate = Path(env_dir).expanduser()
        script_path = candidate / SCRIPT_REL_PATH
        if not script_path.is_file():
            raise BoostConfigError(
                f"Invalid LLM_BOOST_HOME: missing {SCRIPT_REL_PATH} under {candidate}"
            )
        return candidate, True, "LLM_BOOST_HOME"

    root = default_repo_root() if repo_root is None else Path(repo_root)
    sibling = root.parent / "llm-boost"
    if (sibling / SCRIPT_REL_PATH).is_file():
        return sibling, False, "sibling"
    return None, False, None


def translate_posix_to_windows_path(
    posix_path: str | Path,
    env: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> str:
    """Translate a WSL2 POSIX path to a Windows path via wslpath -w with fallback."""
    posix_str = str(posix_path)
    try:
        res = runner(
            ["wslpath", "-w", posix_str],
            capture_output=True,
            text=True,
            timeout=DEFAULT_PROBE_TIMEOUT_S,
            check=False,
        )
        if res.returncode == 0 and res.stdout and res.stdout.strip():
            return res.stdout.strip()
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        pass

    env_map = os.environ if env is None else env
    distro = env_map.get("WSL_DISTRO_NAME") or "Ubuntu"
    normalized = posix_str if posix_str.startswith("/") else "/" + posix_str
    win_tail = normalized.replace("/", "\\")
    return f"\\\\wsl.localhost\\{distro}{win_tail}"


def _read_json_utf8_sig(path: Path) -> Any:
    """Read a JSON file using utf-8-sig to tolerate PowerShell 5.1 UTF-8 BOM."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _find_latest_cache_dir(mnt_c: Path) -> Path | None:
    """Scan /mnt/c/Users/*/AppData/Local/llm-boost and pick the newest cache dir."""
    users_dir = mnt_c / "Users"
    if not users_dir.is_dir():
        return None

    best_dir: Path | None = None
    best_mtime = -1.0

    try:
        entries = list(users_dir.iterdir())
    except OSError:
        return None

    for user_entry in entries:
        if not user_entry.is_dir():
            continue
        if user_entry.name.lower() in IGNORED_WINDOWS_USERS:
            continue
        cache_dir = user_entry / "AppData" / "Local" / "llm-boost"
        if not cache_dir.is_dir():
            continue

        last_state = cache_dir / "last-state.json"
        prev_state = cache_dir / "previous-state.json"
        mtime = -1.0
        for candidate in (last_state, prev_state):
            try:
                if candidate.is_file():
                    st_m = candidate.stat().st_mtime
                    if st_m > mtime:
                        mtime = st_m
            except OSError:
                continue
        if mtime >= 0.0 and mtime > best_mtime:
            best_mtime = mtime
            best_dir = cache_dir

    return best_dir


def _load_profile_power_plans(companion_dir: Path | None) -> list[str]:
    """Read fallback llm.powerPlan GUIDs from companion profiles/*.json."""
    if companion_dir is None:
        return []
    profiles_dir = companion_dir / "profiles"
    if not profiles_dir.is_dir():
        return []
    plans: list[str] = []
    for path in sorted(profiles_dir.glob("*.json")):
        try:
            data = _read_json_utf8_sig(path)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(data, dict):
            llm_obj = data.get("llm")
            if isinstance(llm_obj, dict):
                plan = llm_obj.get("powerPlan") or llm_obj.get("PowerPlan")
                if isinstance(plan, str) and plan.strip():
                    plans.append(plan.strip().lower())
    return plans


class BoostController:
    """Coordinates no-UAC preflight, Boost Session activation, and idempotent restore."""

    def __init__(
        self,
        llm_boost_dir: str | Path | None = None,
        *,
        env: Mapping[str, str] | None = None,
        repo_root: Path | None = None,
        mnt_c: Path = Path("/mnt/c"),
        proc_version_path: Path = Path("/proc/version"),
        proc_uptime_path: Path = Path("/proc/uptime"),
        uac_timeout_s: float = DEFAULT_UAC_TIMEOUT_S,
        probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
        runner: Callable[..., Any] = subprocess.run,
        popen_factory: Callable[..., Any] = subprocess.Popen,
        now_fn: Callable[[], float] = time.time,
        stderr: TextIO | None = None,
        install_signal_handlers: bool = True,
    ) -> None:
        self._env = os.environ if env is None else env
        self._repo_root = repo_root
        self._mnt_c = Path(mnt_c)
        self._proc_version_path = Path(proc_version_path)
        self._proc_uptime_path = Path(proc_uptime_path)
        self._uac_timeout_s = float(uac_timeout_s)
        self._probe_timeout_s = float(probe_timeout_s)
        self._runner = runner
        self._popen_factory = popen_factory
        self._now_fn = now_fn
        self._stderr = sys.stderr if stderr is None else stderr
        self._install_signal_handlers = install_signal_handlers

        # Discovery validates explicit --llm-boost-dir / LLM_BOOST_HOME immediately.
        self.companion_dir, self._explicit_dir, self._discovery_source = resolve_companion_dir(
            llm_boost_dir=llm_boost_dir,
            env=self._env,
            repo_root=self._repo_root,
        )
        self.companion_found = self.companion_dir is not None

        self.state: str = "unavailable"
        self.reason: str = "not_checked"
        self.we_activated_boost: bool = False
        self.cache_dir: Path | None = None
        self.active_power_plan: str | None = None

        self._lock = threading.Lock()
        self._restore_started = False
        self._restore_done = False
        self._atexit_registered = False
        self._signal_handlers_installed = False
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None

    @property
    def powershell_exe(self) -> Path:
        return self._mnt_c / "Windows" / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"

    @property
    def powercfg_exe(self) -> Path:
        return self._mnt_c / "Windows" / "System32" / "powercfg.exe"

    @property
    def script_posix_path(self) -> Path | None:
        if self.companion_dir is None:
            return None
        return self.companion_dir / SCRIPT_REL_PATH

    def status_dict(self) -> dict[str, Any]:
        """Return the Section 4 boost JSON sub-object."""
        return {
            "state": self.state,
            "reason": self.reason,
            "we_activated": self.we_activated_boost,
            "companion_found": self.companion_found,
        }

    def _build_ps_command(self, profile: str) -> list[str]:
        if self.script_posix_path is None:
            raise BoostActivationError("Boost Companion script path is unavailable.")
        win_path = translate_posix_to_windows_path(
            self.script_posix_path,
            env=self._env,
            runner=self._runner,
        )
        return [
            str(self.powershell_exe),
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            win_path,
            "-Profile",
            profile,
        ]

    def _read_boot_time(self) -> float | None:
        try:
            uptime_s = float(self._proc_uptime_path.read_text(encoding="utf-8").split()[0])
            return self._now_fn() - uptime_s
        except (OSError, ValueError, IndexError):
            return None

    def _query_active_power_plan(self) -> str | None:
        try:
            res = self._runner(
                [str(self.powercfg_exe), "/getactivescheme"],
                capture_output=True,
                text=True,
                timeout=self._probe_timeout_s,
                check=False,
            )
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            return None
        if res.returncode != 0:
            return None
        match = GUID_RE.search(res.stdout or "")
        return match.group(1).lower() if match else None

    def detect_state(self) -> dict[str, Any]:
        """Determine host boost state without triggering UAC."""
        if not is_wsl2_host(
            mnt_c=self._mnt_c,
            proc_version_path=self._proc_version_path,
            env=self._env,
        ):
            self.state = "unavailable"
            self.reason = "non_wsl2"
            return self.status_dict()

        if not self.companion_found or self.companion_dir is None:
            self.state = "unavailable"
            self.reason = "companion_missing"
            return self.status_dict()

        cache_dir = _find_latest_cache_dir(self._mnt_c)
        self.cache_dir = cache_dir
        if cache_dir is None or not (cache_dir / "previous-state.json").is_file():
            self.state = "not_boosted"
            self.reason = "no_active_marker"
            return self.status_dict()

        last_state_path = cache_dir / "last-state.json"
        if not last_state_path.is_file():
            self.state = "stale_or_degraded"
            self.reason = "corrupt_cache"
            return self.status_dict()

        try:
            last_state_stat = last_state_path.stat()
            last_state_data = _read_json_utf8_sig(last_state_path)
            if not isinstance(last_state_data, dict):
                raise ValueError("last-state.json root is not a JSON object")
        except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
            self.state = "stale_or_degraded"
            self.reason = "corrupt_cache"
            return self.status_dict()

        boot_time = self._read_boot_time()
        if boot_time is not None and last_state_stat.st_mtime < boot_time:
            self.state = "stale_or_degraded"
            self.reason = "cache_predates_boot"
            return self.status_dict()

        active_guid = self._query_active_power_plan()
        self.active_power_plan = active_guid
        if active_guid is None:
            self.state = "stale_or_degraded"
            self.reason = "powercfg_failed"
            return self.status_dict()

        expected_plans: list[str] = []
        raw_plan = last_state_data.get("PowerPlan") or last_state_data.get("powerPlan")
        if isinstance(raw_plan, str) and raw_plan.strip():
            expected_plans.append(raw_plan.strip().lower())
        else:
            expected_plans.extend(_load_profile_power_plans(self.companion_dir))

        if expected_plans and active_guid in expected_plans:
            self.state = "boosted"
            self.reason = "verified_cache_and_powerplan"
            return self.status_dict()

        self.state = "stale_or_degraded"
        self.reason = "powerplan_mismatch"
        return self.status_dict()

    def preflight(self) -> dict[str, Any]:
        """Alias for no-UAC state detection."""
        return self.detect_state()

    def activate(self) -> dict[str, Any]:
        """Activate boost via -Profile llm when needed, owning restore on success."""
        self.detect_state()
        if self.state == "unavailable":
            raise BoostActivationError(
                f"Cannot activate boost: Boost Companion is unavailable ({self.reason})."
            )
        if self.state == "boosted":
            self.we_activated_boost = False
            return self.status_dict()

        cmd = self._build_ps_command("llm")
        try:
            res = self._runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._uac_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise BoostActivationError(
                f"Boost activation timed out after {int(self._uac_timeout_s)}s "
                f"(UAC prompt may still be pending)."
            ) from exc
        except OSError as exc:
            raise BoostActivationError(f"Failed to invoke PowerShell for boost: {exc}") from exc

        if res.returncode != 0:
            err_detail = (res.stderr or res.stdout or "").strip()
            msg = f"Boost Companion exited with code {res.returncode}"
            if err_detail:
                msg = f"{msg}: {err_detail}"
            raise BoostActivationError(msg)

        self.we_activated_boost = True
        self.state = "boosted"
        self.reason = "activated_by_session"
        self._register_restore_guards()
        return self.status_dict()

    def check_require_boost(self) -> None:
        """Enforce --require-boost preflight gate without triggering UAC."""
        if self.state != "boosted":
            raise BoostRequirementError(
                f"--require-boost preflight failed: state={self.state} ({self.reason}). "
                f"Run with --boost or activate boost externally via 'llm-boost llm'."
            )

    def prepare(self, *, boost: bool = False, require_boost: bool = False) -> dict[str, Any]:
        """Run preflight, optional --boost activation, and optional --require-boost gate."""
        if boost:
            self.activate()
        else:
            self.detect_state()
        if require_boost:
            self.check_require_boost()
        return self.status_dict()

    def _register_restore_guards(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.restore)
            self._atexit_registered = True
        if self._install_signal_handlers and not self._signal_handlers_installed:
            if threading.current_thread() is threading.main_thread():
                self._prev_sigint = signal.getsignal(signal.SIGINT)
                self._prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGINT, self._handle_termination_signal)
                signal.signal(signal.SIGTERM, self._handle_termination_signal)
                self._signal_handlers_installed = True

    def _uninstall_signal_handlers(self) -> None:
        if self._signal_handlers_installed and threading.current_thread() is threading.main_thread():
            if self._prev_sigint is not None:
                signal.signal(signal.SIGINT, self._prev_sigint)
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
            self._signal_handlers_installed = False

    def _handle_termination_signal(self, signum: int, _frame: Any) -> None:
        self.restore()
        raise SystemExit(128 + signum)

    def _warn_manual_restore(self, detail: str) -> None:
        print(
            f"[boost] WARNING: automatic restore did not complete ({detail}). "
            f"Run 'llm-boost restore' manually.",
            file=self._stderr,
            flush=True,
        )

    def restore(self) -> bool:
        """Idempotently restore host state if this session activated boost."""
        with self._lock:
            if not self.we_activated_boost or self._restore_started:
                return True
            self._restore_started = True

        cmd = self._build_ps_command("restore")
        proc: Any = None
        interrupted = False
        in_main_thread = threading.current_thread() is threading.main_thread()
        prev_sigint = signal.getsignal(signal.SIGINT) if in_main_thread else None

        def _abort_restore_on_second_sigint(_signum: int, _frame: Any) -> None:
            nonlocal interrupted
            interrupted = True
            if proc is not None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.kill()
                except OSError:
                    pass
            raise KeyboardInterrupt

        if in_main_thread:
            signal.signal(signal.SIGINT, _abort_restore_on_second_sigint)

        try:
            proc = self._popen_factory(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            stdout_text, stderr_text = proc.communicate(timeout=self._uac_timeout_s)
            if interrupted:
                self._warn_manual_restore("interrupted by second SIGINT")
                return False
            if proc.returncode != 0:
                detail = (stderr_text or stdout_text or f"exit code {proc.returncode}").strip()
                self._warn_manual_restore(detail)
                return False
            self._restore_done = True
            return True
        except KeyboardInterrupt:
            if proc is not None:
                try:
                    proc.kill()
                except OSError:
                    pass
            self._warn_manual_restore("interrupted by second SIGINT")
            return False
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    proc.kill()
                    proc.communicate(timeout=2.0)
                except Exception:
                    pass
            self._warn_manual_restore(f"timed out after {int(self._uac_timeout_s)}s")
            return False
        except OSError as exc:
            self._warn_manual_restore(str(exc))
            return False
        finally:
            if in_main_thread and prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            self._uninstall_signal_handlers()

    def __enter__(self) -> BoostController:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        try:
            self.restore()
        finally:
            self._uninstall_signal_handlers()


def resolve_nvidia_smi(
    wsl_path: Path = WSL_NVIDIA_SMI_PATH,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> str | None:
    """Resolve nvidia-smi preferring /usr/lib/wsl/lib/nvidia-smi."""
    if wsl_path.is_file() and os.access(str(wsl_path), os.X_OK):
        return str(wsl_path)
    return which_fn("nvidia-smi")


def _parse_optional_float(token: str) -> float | None:
    s = token.strip()
    if not s or s.startswith("[") or s.upper() == "N/A":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_optional_int(token: str) -> int | None:
    val = _parse_optional_float(token)
    if val is None:
        return None
    return int(round(val))


def _parse_throttle_bool(token: str) -> bool:
    s = token.strip().lower()
    return s in ("active", "true", "1", "yes")


def parse_nvidia_smi_csv_line(line: str) -> dict[str, Any] | None:
    """Parse one CSV line from streaming nvidia-smi into a typed sample dict."""
    raw = line.strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) < 15:
        return None

    name = parts[0]
    pstate = parts[1]
    if pstate.startswith("[") or pstate.upper() == "N/A":
        pstate = ""

    return {
        "name": name,
        "pstate": pstate,
        "sm_mhz": _parse_optional_int(parts[2]),
        "mem_mhz": _parse_optional_int(parts[3]),
        "power_w": _parse_optional_float(parts[4]),
        "enforced_limit_w": _parse_optional_float(parts[5]),
        "default_limit_w": _parse_optional_float(parts[6]),
        "temp_c": _parse_optional_int(parts[7]),
        "vram_used_mib": _parse_optional_int(parts[8]),
        "vram_total_mib": _parse_optional_int(parts[9]),
        "util_gpu_pct": _parse_optional_int(parts[10]),
        "sw_power_cap": _parse_throttle_bool(parts[11]),
        "hw_thermal_slowdown": _parse_throttle_bool(parts[12]),
        "sw_thermal_slowdown": _parse_throttle_bool(parts[13]),
        "hw_power_brake_slowdown": _parse_throttle_bool(parts[14]),
    }


class _TelemetryAccumulator:
    """O(1) constant-memory accumulator for streaming GPU telemetry samples."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sample_count: int = 0
        self.name: str | None = None
        self.peak_power_w: float | None = None
        self.peak_enforced_limit_w: float | None = None
        self.default_power_limit_w: float | None = None
        self.peak_sm_mhz: int | None = None
        self.peak_mem_mhz: int | None = None
        self.peak_vram_mib: int | None = None
        self.vram_total_mib: int | None = None
        self.peak_temp_c: int | None = None
        self.pstates: set[str] = set()
        self.throttle_counts: dict[str, int] = {
            "sw_power_cap": 0,
            "hw_thermal_slowdown": 0,
            "sw_thermal_slowdown": 0,
            "hw_power_brake_slowdown": 0,
        }
        self.busy_samples: int = 0
        self.busy_base_tgp_sw_power_cap_samples: int = 0

    def update(self, sample: Mapping[str, Any]) -> None:
        self.sample_count += 1
        if sample.get("name") and self.name is None:
            self.name = str(sample["name"])
        if sample.get("pstate"):
            self.pstates.add(str(sample["pstate"]))

        power_w = sample.get("power_w")
        if power_w is not None:
            if self.peak_power_w is None or power_w > self.peak_power_w:
                self.peak_power_w = power_w

        enforced = sample.get("enforced_limit_w")
        if enforced is not None:
            if self.peak_enforced_limit_w is None or enforced > self.peak_enforced_limit_w:
                self.peak_enforced_limit_w = enforced

        default_lim = sample.get("default_limit_w")
        if default_lim is not None:
            self.default_power_limit_w = default_lim

        sm_mhz = sample.get("sm_mhz")
        if sm_mhz is not None:
            if self.peak_sm_mhz is None or sm_mhz > self.peak_sm_mhz:
                self.peak_sm_mhz = sm_mhz

        mem_mhz = sample.get("mem_mhz")
        if mem_mhz is not None:
            if self.peak_mem_mhz is None or mem_mhz > self.peak_mem_mhz:
                self.peak_mem_mhz = mem_mhz

        vram_used = sample.get("vram_used_mib")
        if vram_used is not None:
            if self.peak_vram_mib is None or vram_used > self.peak_vram_mib:
                self.peak_vram_mib = vram_used

        vram_total = sample.get("vram_total_mib")
        if vram_total is not None:
            self.vram_total_mib = vram_total

        temp_c = sample.get("temp_c")
        if temp_c is not None:
            if self.peak_temp_c is None or temp_c > self.peak_temp_c:
                self.peak_temp_c = temp_c

        for key in (
            "sw_power_cap",
            "hw_thermal_slowdown",
            "sw_thermal_slowdown",
            "hw_power_brake_slowdown",
        ):
            if sample.get(key):
                self.throttle_counts[key] += 1

        util_pct = sample.get("util_gpu_pct")
        if util_pct is not None and util_pct >= 50:
            self.busy_samples += 1
            eff_default = default_lim if default_lim is not None else self.default_power_limit_w
            if (
                sample.get("sw_power_cap")
                and enforced is not None
                and eff_default is not None
                and enforced <= eff_default + 1.0
            ):
                self.busy_base_tgp_sw_power_cap_samples += 1

    def to_summary(self, *, boost_state: str | None = None, tier: str = "gpu") -> dict[str, Any] | None:
        if self.sample_count == 0:
            return None

        flags = evaluate_telemetry_flags(
            peak_enforced_limit_w=self.peak_enforced_limit_w,
            default_power_limit_w=self.default_power_limit_w,
            peak_temp_c=self.peak_temp_c,
            throttle_counts=self.throttle_counts,
            busy_samples=self.busy_samples,
            busy_base_tgp_sw_power_cap_samples=self.busy_base_tgp_sw_power_cap_samples,
            boost_state=boost_state,
            tier=tier,
        )

        return {
            "peak_power_w": round(self.peak_power_w, 1) if self.peak_power_w is not None else None,
            "peak_enforced_limit_w": (
                round(self.peak_enforced_limit_w, 1)
                if self.peak_enforced_limit_w is not None
                else None
            ),
            "default_power_limit_w": (
                round(self.default_power_limit_w, 1)
                if self.default_power_limit_w is not None
                else None
            ),
            "peak_sm_mhz": self.peak_sm_mhz,
            "peak_mem_mhz": self.peak_mem_mhz,
            "peak_vram_mib": self.peak_vram_mib,
            "peak_temp_c": self.peak_temp_c,
            "pstates": sorted(self.pstates),
            "throttle_counts": dict(self.throttle_counts),
            "flags": flags,
        }


def evaluate_telemetry_flags(
    *,
    peak_enforced_limit_w: float | None,
    default_power_limit_w: float | None,
    peak_temp_c: int | None,
    throttle_counts: Mapping[str, int],
    busy_samples: int,
    busy_base_tgp_sw_power_cap_samples: int,
    boost_state: str | None = None,
    tier: str = "gpu",
) -> list[str]:
    """Compute hardware-agnostic unboosted, throttled, and thermal_warning flags."""
    flags: list[str] = []

    if tier != "cpu":
        is_unboosted = False
        if boost_state is not None and boost_state != "boosted":
            is_unboosted = True
        if (
            peak_enforced_limit_w is not None
            and default_power_limit_w is not None
            and peak_enforced_limit_w <= default_power_limit_w + 1.0
        ):
            is_unboosted = True
        if is_unboosted:
            flags.append("unboosted")

        is_throttled = (
            throttle_counts.get("hw_thermal_slowdown", 0) > 0
            or throttle_counts.get("sw_thermal_slowdown", 0) > 0
            or throttle_counts.get("hw_power_brake_slowdown", 0) > 0
        )
        if not is_throttled and busy_samples > 0:
            if (busy_base_tgp_sw_power_cap_samples / busy_samples) >= 0.25:
                is_throttled = True
        if is_throttled:
            flags.append("throttled")

    if peak_temp_c is not None and peak_temp_c >= 85:
        flags.append("thermal_warning")

    return flags


def check_post_run_boost_gate(
    telemetry_summary: Mapping[str, Any] | None,
    *,
    require_boost: bool,
    tier: str = "gpu",
) -> None:
    """Enforce --require-boost post-run gate for gpu and hybrid runs."""
    if not require_boost or tier == "cpu":
        return
    if not telemetry_summary:
        return
    flags = telemetry_summary.get("flags") or []
    blocking = [f for f in flags if f in ("unboosted", "throttled")]
    if blocking:
        raise BoostRequirementError(
            f"--require-boost post-run gate failed on tier={tier}: flags={blocking}"
        )


class GpuTelemetryMonitor:
    """Persistent streaming nvidia-smi monitor with O(1) lifetime and windowed stats."""

    def __init__(
        self,
        *,
        interval_ms: int = DEFAULT_TELEMETRY_INTERVAL_MS,
        nvidia_smi_path: str | None = None,
        popen_factory: Callable[..., Any] = subprocess.Popen,
        runner: Callable[..., Any] = subprocess.run,
    ) -> None:
        self.interval_ms = int(interval_ms)
        self.nvidia_smi = (
            nvidia_smi_path if nvidia_smi_path is not None else resolve_nvidia_smi()
        )
        self.available = bool(self.nvidia_smi)
        self._popen_factory = popen_factory
        self._runner = runner

        self._lock = threading.Lock()
        self._lifetime = _TelemetryAccumulator()
        self._window = _TelemetryAccumulator()
        self._proc: Any = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def _build_stream_cmd(self) -> list[str]:
        assert self.nvidia_smi is not None
        return [
            self.nvidia_smi,
            f"--query-gpu={NVIDIA_SMI_QUERY_FIELDS}",
            "--format=csv,noheader,nounits",
            f"--loop-ms={self.interval_ms}",
        ]

    def _build_oneshot_cmd(self) -> list[str]:
        assert self.nvidia_smi is not None
        return [
            self.nvidia_smi,
            f"--query-gpu={NVIDIA_SMI_QUERY_FIELDS}",
            "--format=csv,noheader,nounits",
        ]

    def ingest_csv_line(self, line: str) -> bool:
        """Parse and record one CSV line into lifetime and window accumulators."""
        sample = parse_nvidia_smi_csv_line(line)
        if sample is None:
            return False
        with self._lock:
            self._lifetime.update(sample)
            self._window.update(sample)
        return True

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                if self._stop_event.is_set():
                    break
                self.ingest_csv_line(line)
        except Exception:
            pass

    def start(self) -> bool:
        """Start the persistent streaming nvidia-smi child process."""
        if not self.available:
            return False
        self._stop_event.clear()
        try:
            self._proc = self._popen_factory(
                self._build_stream_cmd(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError:
            self.available = False
            self._proc = None
            return False
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        """Stop the streaming nvidia-smi child process and reader thread."""
        self._stop_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except OSError:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def sample_now(self) -> bool:
        """Run a synchronous single-shot nvidia-smi query and record the sample."""
        if not self.available or self.nvidia_smi is None:
            return False
        try:
            res = self._runner(
                self._build_oneshot_cmd(),
                capture_output=True,
                text=True,
                timeout=DEFAULT_PROBE_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        if res.returncode != 0 or not res.stdout:
            return False
        ingested = False
        for line in res.stdout.splitlines():
            if self.ingest_csv_line(line):
                ingested = True
                break
        return ingested

    def reset_window(self) -> None:
        """Reset windowed accumulators and capture a boundary sample."""
        with self._lock:
            self._window.reset()
        self.sample_now()

    def query_pid_vram_mib(self, pid: int) -> int:
        """Query per-process GPU memory usage on demand (0 if none or unavailable)."""
        if not self.available or self.nvidia_smi is None:
            return 0
        try:
            res = self._runner(
                [
                    self.nvidia_smi,
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=DEFAULT_PROBE_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return 0
        if res.returncode != 0 or not res.stdout:
            return 0

        total_mib = 0
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                mem = _parse_optional_int(parts[1])
                if mem is not None:
                    total_mib += mem
        return total_mib

    @property
    def vram_total_mib(self) -> int | None:
        with self._lock:
            return self._lifetime.vram_total_mib

    @property
    def gpu_name(self) -> str | None:
        with self._lock:
            return self._lifetime.name

    @property
    def sample_count(self) -> int:
        with self._lock:
            return self._lifetime.sample_count

    def summary(
        self,
        *,
        boost_state: str | None = None,
        tier: str = "gpu",
    ) -> dict[str, Any] | None:
        """Return the lifetime telemetry summary dict, or None if unavailable."""
        with self._lock:
            return self._lifetime.to_summary(boost_state=boost_state, tier=tier)

    def window_summary(
        self,
        *,
        boost_state: str | None = None,
        tier: str = "gpu",
    ) -> dict[str, Any] | None:
        """Return the windowed telemetry summary dict, or None if unavailable."""
        with self._lock:
            return self._window.to_summary(boost_state=boost_state, tier=tier)

    def __enter__(self) -> GpuTelemetryMonitor:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()


def format_telemetry_line(telemetry: Mapping[str, Any] | None) -> str:
    """Format a compact one-line summary of GPU telemetry for stderr/console output."""
    if not telemetry:
        return "telemetry=unavailable"
    parts = [
        f"power={telemetry.get('peak_power_w')}W",
        f"enforced={telemetry.get('peak_enforced_limit_w')}W",
        f"default={telemetry.get('default_power_limit_w')}W",
        f"sm={telemetry.get('peak_sm_mhz')}MHz",
        f"mem={telemetry.get('peak_mem_mhz')}MHz",
        f"vram={telemetry.get('peak_vram_mib')}MiB",
        f"temp={telemetry.get('peak_temp_c')}C",
        f"pstates={','.join(telemetry.get('pstates') or []) or 'none'}",
    ]
    flags = telemetry.get("flags") or []
    if flags:
        parts.append(f"flags={','.join(flags)}")
    return " ".join(parts)
