#!/usr/bin/env python3
"""Offline stdlib unittest suite for bench/gpu_boost.py and bench/run_engine.py.

Covers every requirement in Section 6.1 of docs/boost-spec.md with zero hardware
or UAC side effects.
"""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import gpu_boost  # noqa: E402
import prototype_harness  # noqa: E402
import run_engine  # noqa: E402
import serve_harness  # noqa: E402

PLAN_GUID = "381b4222-f694-41f0-9685-ff5bb260df2e"
OTHER_GUID = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"


def _make_fake_companion(root: Path, *, power_plan: str = PLAN_GUID) -> Path:
    """Create a minimal fake llm-boost repo directory with script and profile."""
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / "scripts" / "Set-LenovoBoost.ps1").write_text("# stub\n", encoding="utf-8")
    (root / "profiles").mkdir(parents=True, exist_ok=True)
    profile = {
        "id": "test-loq",
        "llm": {"smartFanMode": 3, "dynamicBoostWatts": 15, "powerPlan": power_plan},
    }
    (root / "profiles" / "test-loq.json").write_text(json.dumps(profile), encoding="utf-8")
    return root


def _make_wsl_fixture(tmp: Path, *, uptime_s: float = 3600.0):
    """Create fake /mnt/c, /proc/version, and /proc/uptime inside tmp."""
    mnt_c = tmp / "mnt_c"
    (mnt_c / "Users").mkdir(parents=True, exist_ok=True)
    proc_version = tmp / "proc_version"
    proc_version.write_text("Linux version 6.6.87.2-microsoft-standard-WSL2\n", encoding="utf-8")
    proc_uptime = tmp / "proc_uptime"
    proc_uptime.write_text(f"{uptime_s:.2f} 1000.00\n", encoding="utf-8")
    return mnt_c, proc_version, proc_uptime


def _write_cache(
    mnt_c: Path,
    user: str,
    *,
    previous_state: bool = True,
    last_state_obj: dict | str | None = None,
    mtime: float | None = None,
    bom: bool = False,
) -> Path:
    cache_dir = mnt_c / "Users" / user / "AppData" / "Local" / "llm-boost"
    cache_dir.mkdir(parents=True, exist_ok=True)
    enc = "utf-8-sig" if bom else "utf-8"
    if previous_state:
        prev = cache_dir / "previous-state.json"
        prev.write_text(json.dumps({"PowerPlan": OTHER_GUID}), encoding=enc)
        if mtime is not None:
            os.utime(prev, (mtime, mtime))
    if last_state_obj is not None:
        last = cache_dir / "last-state.json"
        text = last_state_obj if isinstance(last_state_obj, str) else json.dumps(last_state_obj)
        last.write_text(text, encoding=enc)
        if mtime is not None:
            os.utime(last, (mtime, mtime))
    return cache_dir


def _csv_line(
    *,
    name: str = "NVIDIA GeForce RTX 5050 Laptop GPU",
    pstate: str = "P2",
    sm_mhz: str = "1950",
    mem_mhz: str = "11001",
    power_w: str = "54.8",
    enforced_w: str = "57.3",
    default_w: str = "35.0",
    temp_c: str = "71",
    vram_used: str = "5884",
    vram_total: str = "8151",
    util_pct: str = "92",
    sw_power_cap: str = "Not Active",
    hw_thermal: str = "Not Active",
    sw_thermal: str = "Not Active",
    hw_power_brake: str = "Not Active",
) -> str:
    return ", ".join(
        [
            name,
            pstate,
            sm_mhz,
            mem_mhz,
            power_w,
            enforced_w,
            default_w,
            temp_c,
            vram_used,
            vram_total,
            util_pct,
            sw_power_cap,
            hw_thermal,
            sw_thermal,
            hw_power_brake,
        ]
    )


class TestDiscovery(unittest.TestCase):
    """Section 6.1.1: Companion discovery precedence and fail-fast rules."""

    def test_precedence_cli_over_env_over_sibling(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cli_dir = _make_fake_companion(base / "cli-boost")
            env_dir = _make_fake_companion(base / "env-boost")
            sib_dir = _make_fake_companion(base / "llm-boost")
            repo_root = base / "llm_engine"
            repo_root.mkdir()

            found, explicit, src = gpu_boost.resolve_companion_dir(
                llm_boost_dir=cli_dir,
                env={"LLM_BOOST_HOME": str(env_dir)},
                repo_root=repo_root,
            )
            self.assertEqual(found, cli_dir)
            self.assertTrue(explicit)
            self.assertEqual(src, "--llm-boost-dir")

            found, explicit, src = gpu_boost.resolve_companion_dir(
                llm_boost_dir=None,
                env={"LLM_BOOST_HOME": str(env_dir)},
                repo_root=repo_root,
            )
            self.assertEqual(found, env_dir)
            self.assertTrue(explicit)
            self.assertEqual(src, "LLM_BOOST_HOME")

            found, explicit, src = gpu_boost.resolve_companion_dir(
                llm_boost_dir=None,
                env={},
                repo_root=repo_root,
            )
            self.assertEqual(found, sib_dir)
            self.assertFalse(explicit)
            self.assertEqual(src, "sibling")

    def test_invalid_explicit_path_fails_fast_without_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            _make_fake_companion(base / "llm-boost")
            repo_root = base / "llm_engine"
            repo_root.mkdir()
            bad_dir = base / "missing-boost"
            bad_dir.mkdir()

            with self.assertRaises(gpu_boost.BoostConfigError):
                gpu_boost.resolve_companion_dir(
                    llm_boost_dir=bad_dir, env={}, repo_root=repo_root
                )

            with self.assertRaises(gpu_boost.BoostConfigError):
                gpu_boost.resolve_companion_dir(
                    llm_boost_dir=None,
                    env={"LLM_BOOST_HOME": str(bad_dir)},
                    repo_root=repo_root,
                )

    def test_missing_sibling_or_native_linux_is_unavailable(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo_root = base / "llm_engine"
            repo_root.mkdir()
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base)

            ctrl = gpu_boost.BoostController(
                env={},
                repo_root=repo_root,
                mnt_c=mnt_c,
                proc_version_path=proc_ver,
                proc_uptime_path=proc_up,
            )
            st = ctrl.detect_state()
            self.assertEqual(st["state"], "unavailable")
            self.assertEqual(st["reason"], "companion_missing")
            self.assertFalse(st["companion_found"])

            # Native Linux (/mnt/c absent)
            _make_fake_companion(base / "llm-boost")
            native_ver = base / "native_version"
            native_ver.write_text("Linux version 6.8.0-generic\n", encoding="utf-8")
            ctrl_linux = gpu_boost.BoostController(
                env={},
                repo_root=repo_root,
                mnt_c=base / "nonexistent_mnt_c",
                proc_version_path=native_ver,
                proc_uptime_path=proc_up,
            )
            st_linux = ctrl_linux.detect_state()
            self.assertEqual(st_linux["state"], "unavailable")
            self.assertEqual(st_linux["reason"], "non_wsl2")

    def test_wslpath_fallback_when_wslpath_absent(self):
        def missing_wslpath(*_args, **_kwargs):
            raise FileNotFoundError("wslpath")

        win = gpu_boost.translate_posix_to_windows_path(
            "/home/flv/projetos/llm/llm-boost/scripts/Set-LenovoBoost.ps1",
            env={"WSL_DISTRO_NAME": "Ubuntu-24.04"},
            runner=missing_wslpath,
        )
        self.assertEqual(
            win,
            r"\\wsl.localhost\Ubuntu-24.04\home\flv\projetos\llm\llm-boost\scripts\Set-LenovoBoost.ps1",
        )


class TestNoUacStateMachine(unittest.TestCase):
    """Section 6.1.2: No-UAC state detection, BOM, multi-user tiebreaker, degradation."""

    def _powercfg_runner(self, guid: str | None = PLAN_GUID, returncode: int = 0, timeout: bool = False):
        calls = []

        def runner(cmd, **_kwargs):
            calls.append(cmd)
            if timeout:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
            out = f"Power Scheme GUID: {guid}  (Balanced)\r\n" if guid else ""
            return SimpleNamespace(returncode=returncode, stdout=out, stderr="")

        return runner, calls

    def test_boosted_with_utf8_bom(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            comp = _make_fake_companion(base / "llm-boost")
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base, uptime_s=1000.0)
            now = 10_000.0  # boot_time = 9000.0
            _write_cache(
                mnt_c,
                "flv",
                previous_state=True,
                last_state_obj={"PowerPlan": PLAN_GUID.upper()},
                mtime=9500.0,
                bom=True,
            )
            runner, calls = self._powercfg_runner(PLAN_GUID)

            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp,
                env={},
                mnt_c=mnt_c,
                proc_version_path=proc_ver,
                proc_uptime_path=proc_up,
                runner=runner,
                now_fn=lambda: now,
            )
            st = ctrl.detect_state()
            self.assertEqual(st["state"], "boosted")
            self.assertEqual(st["reason"], "verified_cache_and_powerplan")
            self.assertFalse(st["we_activated"])
            # Ensure powershell.exe was never called during preflight
            self.assertTrue(all("powershell.exe" not in " ".join(c).lower() for c in calls))

    def test_not_boosted_when_previous_state_absent(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            comp = _make_fake_companion(base / "llm-boost")
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base, uptime_s=1000.0)
            _write_cache(
                mnt_c,
                "flv",
                previous_state=False,
                last_state_obj={"PowerPlan": PLAN_GUID},
                mtime=9500.0,
            )
            runner, calls = self._powercfg_runner(PLAN_GUID)
            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp,
                env={},
                mnt_c=mnt_c,
                proc_version_path=proc_ver,
                proc_uptime_path=proc_up,
                runner=runner,
                now_fn=lambda: 10_000.0,
            )
            st = ctrl.detect_state()
            self.assertEqual(st["state"], "not_boosted")
            self.assertEqual(st["reason"], "no_active_marker")
            self.assertEqual(calls, [])

    def test_stale_or_degraded_variants(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            comp = _make_fake_companion(base / "llm-boost")
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base, uptime_s=1000.0)
            now = 10_000.0  # boot_time = 9000.0

            # 1. Pre-boot st_mtime
            _write_cache(mnt_c, "flv", previous_state=True, last_state_obj={"PowerPlan": PLAN_GUID}, mtime=8000.0)
            runner, _ = self._powercfg_runner(PLAN_GUID)
            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner, now_fn=lambda: now,
            )
            self.assertEqual(ctrl.detect_state()["reason"], "cache_predates_boot")
            self.assertEqual(ctrl.state, "stale_or_degraded")

            # 2. powercfg GUID mismatch
            _write_cache(mnt_c, "flv", previous_state=True, last_state_obj={"PowerPlan": PLAN_GUID}, mtime=9500.0)
            runner_mismatch, _ = self._powercfg_runner(OTHER_GUID)
            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner_mismatch, now_fn=lambda: now,
            )
            self.assertEqual(ctrl.detect_state()["reason"], "powerplan_mismatch")
            self.assertEqual(ctrl.state, "stale_or_degraded")

            # 3. powercfg timeout
            runner_to, _ = self._powercfg_runner(timeout=True)
            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner_to, now_fn=lambda: now,
            )
            self.assertEqual(ctrl.detect_state()["reason"], "powercfg_failed")
            self.assertEqual(ctrl.state, "stale_or_degraded")

            # 4. powercfg non-zero exit
            runner_fail, _ = self._powercfg_runner(returncode=1)
            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner_fail, now_fn=lambda: now,
            )
            self.assertEqual(ctrl.detect_state()["reason"], "powercfg_failed")
            self.assertEqual(ctrl.state, "stale_or_degraded")

            # 5. Unreadable / corrupt last-state.json
            _write_cache(mnt_c, "flv", previous_state=True, last_state_obj="{not valid json", mtime=9500.0)
            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner, now_fn=lambda: now,
            )
            self.assertEqual(ctrl.detect_state()["reason"], "corrupt_cache")
            self.assertEqual(ctrl.state, "stale_or_degraded")

    def test_multi_user_newest_tiebreaker_and_ignored_system_users(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            comp = _make_fake_companion(base / "llm-boost")
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base, uptime_s=1000.0)
            now = 10_000.0

            # Ignored system user with newest mtime must be skipped
            _write_cache(mnt_c, "Public", previous_state=False, last_state_obj={"PowerPlan": OTHER_GUID}, mtime=9999.0)
            # Older real user (stale)
            _write_cache(mnt_c, "alice", previous_state=True, last_state_obj={"PowerPlan": OTHER_GUID}, mtime=9200.0)
            # Newer real user (valid boosted, fallback to profile powerPlan)
            _write_cache(mnt_c, "bob", previous_state=True, last_state_obj={"SmartFanMode": 3}, mtime=9800.0)

            runner, _ = self._powercfg_runner(PLAN_GUID)
            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner, now_fn=lambda: now,
            )
            st = ctrl.detect_state()
            self.assertEqual(st["state"], "boosted")
            self.assertEqual(ctrl.cache_dir.parent.parent.parent.name, "bob")


class TestBoostActivationAndRestore(unittest.TestCase):
    """Section 6.1.3 & 6.1.4: Activation ownership, fail-fast, restore & signals."""

    def test_skip_uac_when_already_boosted_and_never_restore(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            comp = _make_fake_companion(base / "llm-boost")
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base, uptime_s=1000.0)
            _write_cache(mnt_c, "flv", previous_state=True, last_state_obj={"PowerPlan": PLAN_GUID}, mtime=9500.0)

            ps_calls = []
            restore_calls = []

            def runner(cmd, **_kwargs):
                if "powercfg.exe" in cmd[0]:
                    return SimpleNamespace(returncode=0, stdout=f"GUID: {PLAN_GUID}", stderr="")
                ps_calls.append(cmd)
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            def popen_factory(cmd, **_kwargs):
                restore_calls.append(cmd)
                raise AssertionError("restore should not be called when we_activated_boost=False")

            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner, popen_factory=popen_factory,
                now_fn=lambda: 10_000.0, install_signal_handlers=False,
            )
            with ctrl:
                st = ctrl.prepare(boost=True, require_boost=True)
                self.assertEqual(st["state"], "boosted")
                self.assertFalse(ctrl.we_activated_boost)
            self.assertEqual(ps_calls, [])
            self.assertEqual(restore_calls, [])

    def test_activate_on_not_boosted_and_idempotent_single_restore(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            comp = _make_fake_companion(base / "llm-boost")
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base, uptime_s=1000.0)

            run_calls = []
            restore_calls = []

            def runner(cmd, **_kwargs):
                run_calls.append(cmd)
                if cmd[0] == "wslpath":
                    return SimpleNamespace(returncode=0, stdout=r"C:\boost\Set-LenovoBoost.ps1\n", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            class FakeProc:
                returncode = 0
                def communicate(self, timeout=None):
                    return ("", "")

            def popen_factory(cmd, **_kwargs):
                restore_calls.append(cmd)
                return FakeProc()

            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner, popen_factory=popen_factory,
                now_fn=lambda: 10_000.0, install_signal_handlers=False,
            )
            with ctrl:
                st = ctrl.activate()
                self.assertEqual(st["state"], "boosted")
                self.assertTrue(ctrl.we_activated_boost)
                ps_cmds = [c for c in run_calls if "powershell.exe" in c[0]]
                self.assertEqual(len(ps_cmds), 1)
                self.assertIn("-Profile", ps_cmds[0])
                self.assertIn("llm", ps_cmds[0])
                self.assertNotIn("-Force", ps_cmds[0])
                self.assertNotIn("-Detect", ps_cmds[0])
                # Explicit restore inside block + __exit__ must still run restore once
                self.assertTrue(ctrl.restore())
            self.assertTrue(ctrl.restore())
            self.assertEqual(len(restore_calls), 1)
            self.assertIn("restore", restore_calls[0])
            self.assertNotIn("-Force", restore_calls[0])

    def test_activate_fail_fast_on_uac_cancel_timeout_or_unavailable(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            comp = _make_fake_companion(base / "llm-boost")
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base, uptime_s=1000.0)

            # UAC cancel / non-zero exit
            def runner_cancel(cmd, **_kwargs):
                if cmd[0] == "wslpath":
                    return SimpleNamespace(returncode=0, stdout=r"C:\boost\Set-LenovoBoost.ps1", stderr="")
                return SimpleNamespace(returncode=1, stdout="", stderr="UAC cancelled by user")

            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner_cancel, install_signal_handlers=False,
            )
            with self.assertRaises(gpu_boost.BoostActivationError) as ctx:
                ctrl.activate()
            self.assertIn("UAC cancelled", str(ctx.exception))
            self.assertFalse(ctrl.we_activated_boost)

            # 60s timeout
            def runner_timeout(cmd, **_kwargs):
                if cmd[0] == "wslpath":
                    return SimpleNamespace(returncode=0, stdout=r"C:\boost\Set-LenovoBoost.ps1", stderr="")
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=60)

            ctrl_to = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner_timeout, install_signal_handlers=False,
            )
            with self.assertRaises(gpu_boost.BoostActivationError) as ctx_to:
                ctrl_to.activate()
            self.assertIn("timed out", str(ctx_to.exception))

            # Unavailable host
            ctrl_unavail = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=base / "no_mnt_c", proc_version_path=proc_ver,
                proc_uptime_path=proc_up, install_signal_handlers=False,
            )
            with self.assertRaises(gpu_boost.BoostActivationError):
                ctrl_unavail.activate()

    def test_restore_second_sigint_and_failure_emit_manual_command(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            comp = _make_fake_companion(base / "llm-boost")
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base, uptime_s=1000.0)

            def runner_ok(cmd, **_kwargs):
                if cmd[0] == "wslpath":
                    return SimpleNamespace(returncode=0, stdout=r"C:\boost\Set-LenovoBoost.ps1", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            # Case A: second SIGINT during restore
            err_buf = io.StringIO()
            killed = []

            class InterruptingProc:
                returncode = None
                def communicate(self, timeout=None):
                    raise KeyboardInterrupt
                def terminate(self):
                    killed.append("terminate")
                def kill(self):
                    killed.append("kill")

            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner_ok,
                popen_factory=lambda *_a, **_kw: InterruptingProc(),
                stderr=err_buf, install_signal_handlers=False,
            )
            ctrl.activate()
            ok = ctrl.restore()
            self.assertFalse(ok)
            self.assertIn("kill", killed)
            self.assertIn("llm-boost restore", err_buf.getvalue())

            # Case B: restore failure (non-zero exit)
            err_buf_fail = io.StringIO()

            class FailingProc:
                returncode = 5
                def communicate(self, timeout=None):
                    return ("", "UAC denied")

            ctrl2 = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner_ok,
                popen_factory=lambda *_a, **_kw: FailingProc(),
                stderr=err_buf_fail, install_signal_handlers=False,
            )
            ctrl2.activate()
            ok2 = ctrl2.restore()
            self.assertFalse(ok2)
            self.assertIn("llm-boost restore", err_buf_fail.getvalue())

            # Case C: termination signal handler invokes single idempotent restore
            restore_count = []

            class OkProc:
                returncode = 0
                def communicate(self, timeout=None):
                    return ("", "")

            def count_popen(*_a, **_kw):
                restore_count.append(1)
                return OkProc()

            ctrl3 = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner_ok,
                popen_factory=count_popen, install_signal_handlers=False,
            )
            ctrl3.activate()
            with self.assertRaises(SystemExit) as sysex:
                ctrl3._handle_termination_signal(signal.SIGTERM, None)
            self.assertEqual(sysex.exception.code, 128 + signal.SIGTERM)
            ctrl3.restore()
            self.assertEqual(len(restore_count), 1)

    def test_activate_on_stale_or_degraded(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            comp = _make_fake_companion(base / "llm-boost")
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base, uptime_s=1000.0)
            _write_cache(mnt_c, "flv", previous_state=True, last_state_obj={"PowerPlan": PLAN_GUID}, mtime=8000.0)

            ps_calls = []

            def runner(cmd, **_kwargs):
                if cmd[0] == "wslpath":
                    return SimpleNamespace(returncode=0, stdout=r"C:\boost\Set-LenovoBoost.ps1", stderr="")
                ps_calls.append(cmd)
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            class OkProc:
                returncode = 0
                def communicate(self, timeout=None):
                    return ("", "")

            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=runner,
                popen_factory=lambda *_a, **_kw: OkProc(),
                now_fn=lambda: 10_000.0, install_signal_handlers=False,
            )
            with ctrl:
                st = ctrl.activate()
                self.assertEqual(st["state"], "boosted")
                self.assertTrue(ctrl.we_activated_boost)
                self.assertEqual(len(ps_calls), 1)
                self.assertIn("llm", ps_calls[0])
                self.assertNotIn("-Force", ps_calls[0])


class TestTelemetryAndHeuristics(unittest.TestCase):
    """Section 6.1.5: CSV parsing, O(1) accumulators, flags, gating, CPU tier."""

    def test_csv_parsing_and_na_tolerance(self):
        line = _csv_line(
            pstate="P4",
            sm_mhz="[N/A]",
            mem_mhz="11001",
            power_w="[Not Supported]",
            enforced_w="57.3",
            default_w="35.0",
            temp_c="68",
            vram_used="1200",
            vram_total="8151",
            util_pct="N/A",
            sw_power_cap="Active",
        )
        s = gpu_boost.parse_nvidia_smi_csv_line(line)
        self.assertIsNotNone(s)
        self.assertIsNone(s["sm_mhz"])
        self.assertIsNone(s["power_w"])
        self.assertIsNone(s["util_gpu_pct"])
        self.assertEqual(s["mem_mhz"], 11001)
        self.assertTrue(s["sw_power_cap"])
        self.assertFalse(s["hw_thermal_slowdown"])

    def test_lifetime_and_windowed_peaks_and_absent_nvidia_smi(self):
        mon_none = gpu_boost.GpuTelemetryMonitor(nvidia_smi_path="")
        self.assertFalse(mon_none.available)
        self.assertFalse(mon_none.start())
        self.assertIsNone(mon_none.summary())
        self.assertIsNone(mon_none.window_summary())
        self.assertEqual(mon_none.query_pid_vram_mib(1234), 0)

        mon = gpu_boost.GpuTelemetryMonitor(
            nvidia_smi_path="/usr/bin/nvidia-smi",
            runner=lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout=""),
        )
        mon.ingest_csv_line(_csv_line(power_w="58.0", enforced_w="60.0", vram_used="6000", pstate="P2"))
        mon.reset_window()
        mon.ingest_csv_line(_csv_line(power_w="42.0", enforced_w="55.0", vram_used="2400", pstate="P4"))

        life = mon.summary(boost_state="boosted", tier="gpu")
        win = mon.window_summary(boost_state="boosted", tier="gpu")
        self.assertEqual(life["peak_power_w"], 58.0)
        self.assertEqual(life["peak_vram_mib"], 6000)
        self.assertEqual(life["pstates"], ["P2", "P4"])
        self.assertEqual(win["peak_power_w"], 42.0)
        self.assertEqual(win["peak_vram_mib"], 2400)
        self.assertEqual(win["pstates"], ["P4"])
        self.assertEqual(life["flags"], [])

    def test_unboosted_throttled_and_zero_false_positives(self):
        # 1. Unboosted on enforced <= default + 1.0 (35 W cap)
        mon = gpu_boost.GpuTelemetryMonitor(nvidia_smi_path="/usr/bin/nvidia-smi")
        mon.ingest_csv_line(_csv_line(power_w="34.9", enforced_w="35.0", default_w="35.0", util_pct="95"))
        s = mon.summary(boost_state="boosted", tier="gpu")
        self.assertIn("unboosted", s["flags"])
        self.assertNotIn("throttled", s["flags"])

        # 2. Throttled on >= 25% busy sw_power_cap at base TGP
        mon2 = gpu_boost.GpuTelemetryMonitor(nvidia_smi_path="/usr/bin/nvidia-smi")
        mon2.ingest_csv_line(_csv_line(enforced_w="35.0", default_w="35.0", util_pct="90", sw_power_cap="Active"))
        mon2.ingest_csv_line(_csv_line(enforced_w="35.0", default_w="35.0", util_pct="90", sw_power_cap="Not Active"))
        mon2.ingest_csv_line(_csv_line(enforced_w="35.0", default_w="35.0", util_pct="90", sw_power_cap="Not Active"))
        mon2.ingest_csv_line(_csv_line(enforced_w="35.0", default_w="35.0", util_pct="90", sw_power_cap="Not Active"))
        s2 = mon2.summary(boost_state="boosted", tier="gpu")
        self.assertIn("throttled", s2["flags"])

        # 3. Zero false positives on idle sw_power_cap (util < 50%) or boosted power cap (enforced > default + 1.0)
        mon3 = gpu_boost.GpuTelemetryMonitor(nvidia_smi_path="/usr/bin/nvidia-smi")
        mon3.ingest_csv_line(_csv_line(enforced_w="35.0", default_w="35.0", util_pct="10", sw_power_cap="Active"))
        mon3.ingest_csv_line(_csv_line(enforced_w="57.0", default_w="35.0", util_pct="99", sw_power_cap="Active"))
        s3 = mon3.summary(boost_state="boosted", tier="gpu")
        self.assertEqual(s3["flags"], [])

        # 4. Thermal slowdown bit -> throttled; >= 85 C -> thermal_warning (non-fatal)
        mon4 = gpu_boost.GpuTelemetryMonitor(nvidia_smi_path="/usr/bin/nvidia-smi")
        mon4.ingest_csv_line(_csv_line(enforced_w="55.0", default_w="35.0", temp_c="86", hw_thermal="Active"))
        s4 = mon4.summary(boost_state="boosted", tier="gpu")
        self.assertIn("throttled", s4["flags"])
        self.assertIn("thermal_warning", s4["flags"])

        # 5. >= 85 C alone is non-fatal under --require-boost
        mon5 = gpu_boost.GpuTelemetryMonitor(nvidia_smi_path="/usr/bin/nvidia-smi")
        mon5.ingest_csv_line(_csv_line(enforced_w="55.0", default_w="35.0", temp_c="87"))
        s5 = mon5.summary(boost_state="boosted", tier="gpu")
        self.assertEqual(s5["flags"], ["thermal_warning"])
        gpu_boost.check_post_run_boost_gate(s5, require_boost=True, tier="gpu")

    def test_require_boost_gating_and_cpu_tier_rules(self):
        # GPU tier post-run gate fails on unboosted
        mon = gpu_boost.GpuTelemetryMonitor(nvidia_smi_path="/usr/bin/nvidia-smi")
        mon.ingest_csv_line(_csv_line(enforced_w="35.0", default_w="35.0"))
        s_gpu = mon.summary(boost_state="boosted", tier="gpu")
        with self.assertRaises(gpu_boost.BoostRequirementError):
            gpu_boost.check_post_run_boost_gate(s_gpu, require_boost=True, tier="gpu")

        # CPU tier skips unboosted/throttled warnings and passes post-run gate
        s_cpu = mon.summary(boost_state="not_boosted", tier="cpu")
        self.assertEqual(s_cpu["flags"], [])
        gpu_boost.check_post_run_boost_gate(s_cpu, require_boost=True, tier="cpu")

        # On-demand per-PID VRAM query
        def pid_runner(cmd, **_kwargs):
            self.assertIn("--query-compute-apps=pid,used_memory", cmd)
            return SimpleNamespace(returncode=0, stdout="1111, 512\n2222, 1024\n", stderr="")

        mon_pid = gpu_boost.GpuTelemetryMonitor(nvidia_smi_path="/usr/bin/nvidia-smi", runner=pid_runner)
        self.assertEqual(mon_pid.query_pid_vram_mib(2222), 1024)
        self.assertEqual(mon_pid.query_pid_vram_mib(9999), 0)

        # --require-boost preflight gate never triggers UAC
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            comp = _make_fake_companion(base / "llm-boost")
            mnt_c, proc_ver, proc_up = _make_wsl_fixture(base, uptime_s=1000.0)
            called = []
            ctrl = gpu_boost.BoostController(
                llm_boost_dir=comp, env={}, mnt_c=mnt_c, proc_version_path=proc_ver,
                proc_uptime_path=proc_up, runner=lambda c, **kw: called.append(c),
                install_signal_handlers=False,
            )
            with self.assertRaises(gpu_boost.BoostRequirementError):
                ctrl.prepare(boost=False, require_boost=True)
            self.assertEqual(called, [])

    def test_streaming_popen_reader_thread(self):
        lines = [
            _csv_line(power_w="48.5", enforced_w="55.0", vram_used="2048", pstate="P2") + "\n",
            _csv_line(power_w="53.2", enforced_w="57.0", vram_used="2488", pstate="P2") + "\n",
        ]

        class FakeStreamProc:
            def __init__(self):
                self.stdout = iter(lines)
                self.terminated = False
            def terminate(self):
                self.terminated = True
            def wait(self, timeout=None):
                return 0
            def kill(self):
                pass

        fake_proc = FakeStreamProc()
        launched_cmd = []

        def fake_popen(cmd, **_kw):
            launched_cmd.extend(cmd)
            return fake_proc

        mon = gpu_boost.GpuTelemetryMonitor(
            nvidia_smi_path="/usr/lib/wsl/lib/nvidia-smi",
            popen_factory=fake_popen,
        )
        self.assertTrue(mon.start())
        mon._thread.join(timeout=2.0)
        mon.stop()

        self.assertIn("--loop-ms=200", launched_cmd)
        query_arg = next(arg for arg in launched_cmd if arg.startswith("--query-gpu="))
        fields = query_arg.split("=", 1)[1].split(",")
        self.assertNotIn("power.limit", fields)
        self.assertNotIn("clocks_event_reasons.active", fields)
        self.assertIn("enforced.power.limit", fields)
        self.assertIn("power.default_limit", fields)
        self.assertTrue(fake_proc.terminated)
        s = mon.summary(boost_state="boosted", tier="gpu")
        self.assertEqual(s["peak_power_w"], 53.2)
        self.assertEqual(s["peak_vram_mib"], 2488)
        self.assertEqual(mon.vram_total_mib, 8151)


class TestHarnessInvariants(unittest.TestCase):
    """Non-UAC invariant regression checks for prototype_harness and serve_harness."""

    def test_prototype_loq_invariants_gpu_cpu_and_unavailable(self):
        checks_skip = prototype_harness.evaluate_loq_invariants(None, "gpu")
        self.assertEqual(checks_skip[0][0], "GPU_TELEMETRY")
        self.assertEqual(checks_skip[0][1], "SKIP")

        gpu_sum = {
            "peak_power_w": 52.0,
            "peak_enforced_limit_w": 57.0,
            "default_power_limit_w": 35.0,
            "peak_sm_mhz": 1950,
            "peak_mem_mhz": 11001,
            "peak_vram_mib": 2488,
            "peak_temp_c": 70,
            "pstates": ["P2"],
            "throttle_counts": {
                "sw_power_cap": 0,
                "hw_thermal_slowdown": 0,
                "sw_thermal_slowdown": 0,
                "hw_power_brake_slowdown": 0,
            },
            "flags": [],
        }
        checks_gpu = dict(
            (name, status)
            for name, status, _ in prototype_harness.evaluate_loq_invariants(
                gpu_sum, "gpu", vram_total_mib=8151
            )
        )
        self.assertEqual(checks_gpu["ZERO_SYSMEM_FALLBACK"], "PASS")
        self.assertEqual(checks_gpu["LOQ_PERFORMANCE_TGP"], "PASS")
        self.assertEqual(checks_gpu["GPU_THROTTLE_STATE"], "PASS")

        checks_cpu_ok = dict(
            (name, status)
            for name, status, _ in prototype_harness.evaluate_loq_invariants(
                gpu_sum, "cpu", vram_total_mib=8151, peak_pid_vram_mib=0
            )
        )
        self.assertEqual(checks_cpu_ok["PURE_CPU_NO_CUDA"], "PASS")
        self.assertNotIn("LOQ_PERFORMANCE_TGP", checks_cpu_ok)

        checks_cpu_fail = dict(
            (name, status)
            for name, status, _ in prototype_harness.evaluate_loq_invariants(
                gpu_sum, "cpu", vram_total_mib=8151, peak_pid_vram_mib=128
            )
        )
        self.assertEqual(checks_cpu_fail["PURE_CPU_NO_CUDA"], "FAIL")

    def test_serve_harness_replaced_vram_poller(self):
        self.assertFalse(hasattr(serve_harness, "VramPoller"))
        self.assertFalse(hasattr(prototype_harness, "GpuMonitor"))


class TestRunEngineLauncher(unittest.TestCase):
    """Section 6.1.6: Launcher CLI aliases, pass-through, stderr hygiene, exit codes."""

    def test_alias_mapping_and_passthrough(self):
        self.assertEqual(run_engine.resolve_target("serve"), "build/engine_serve")
        self.assertEqual(run_engine.resolve_target("hybrid"), "build/engine_hybrid")
        self.assertEqual(run_engine.resolve_target("gpu"), "build/engine_gpu")
        self.assertEqual(run_engine.resolve_target("cpu"), "build/engine")
        self.assertEqual(run_engine.resolve_target("/tmp/custom_bin"), "/tmp/custom_bin")

        parsed = run_engine.parse_launcher_argv(
            ["--boost", "--require-boost", "--llm-boost-dir", "/x", "serve", "--", "model.gguf", "--tier", "gpu", "--help"]
        )
        self.assertTrue(parsed["boost"])
        self.assertTrue(parsed["require_boost"])
        self.assertEqual(parsed["llm_boost_dir"], "/x")
        self.assertEqual(parsed["target"], "serve")
        self.assertEqual(parsed["engine_args"], ["model.gguf", "--tier", "gpu", "--help"])

    def test_stderr_only_output_and_exit_code_propagation(self):
        class StubBoost:
            state = "not_boosted"
            reason = "no_active_marker"
            we_activated_boost = False
            restored = False

            def prepare(self, *, boost=False, require_boost=False):
                return {
                    "state": self.state,
                    "reason": self.reason,
                    "we_activated": self.we_activated_boost,
                    "companion_found": True,
                }

            def restore(self):
                self.restored = True
                return True

        class StubMonitor:
            available = False
            sample_count = 0
            def start(self): return False
            def stop(self): pass
            def sample_now(self): return False
            def summary(self, **_kw): return None

        stub_boost = StubBoost()
        launched_cmds = []

        class StubChild:
            def __init__(self, rc):
                self._rc = rc
            def poll(self):
                return self._rc
            def wait(self):
                return self._rc
            def send_signal(self, _sig):
                pass

        def make_popen(rc):
            def _popen(cmd, **_kw):
                launched_cmds.append(cmd)
                return StubChild(rc)
            return _popen

        err_buf = io.StringIO()
        out_buf = io.StringIO()
        orig_stdout = sys.stdout
        try:
            sys.stdout = out_buf
            rc = run_engine.run_launcher(
                ["hybrid", "models/m.gguf", "--chat"],
                stderr=err_buf,
                boost_factory=lambda **_kw: stub_boost,
                monitor_factory=lambda: StubMonitor(),
                popen_factory=make_popen(42),
            )
        finally:
            sys.stdout = orig_stdout

        self.assertEqual(rc, 42)
        self.assertEqual(out_buf.getvalue(), "")
        self.assertIn("[run_engine]", err_buf.getvalue())
        self.assertEqual(launched_cmds, [["build/engine_hybrid", "models/m.gguf", "--chat"]])
        self.assertTrue(stub_boost.restored)

    def test_post_run_require_boost_gate_overrides_zero_exit_code(self):
        class StubBoost:
            state = "boosted"
            reason = "verified_cache_and_powerplan"
            we_activated_boost = False
            def prepare(self, **_kw):
                return {"state": self.state, "reason": self.reason, "we_activated": False, "companion_found": True}
            def restore(self): return True

        class UnboostedMonitor:
            available = True
            sample_count = 1
            def start(self): return True
            def stop(self): pass
            def sample_now(self): return True
            def summary(self, **_kw):
                return {
                    "peak_power_w": 34.5,
                    "peak_enforced_limit_w": 35.0,
                    "default_power_limit_w": 35.0,
                    "peak_sm_mhz": 1200,
                    "peak_mem_mhz": 8000,
                    "peak_vram_mib": 1000,
                    "peak_temp_c": 65,
                    "pstates": ["P2"],
                    "throttle_counts": {
                        "sw_power_cap": 0,
                        "hw_thermal_slowdown": 0,
                        "sw_thermal_slowdown": 0,
                        "hw_power_brake_slowdown": 0,
                    },
                    "flags": ["unboosted"],
                }

        class OkChild:
            def poll(self): return 0
            def wait(self): return 0

        err_buf = io.StringIO()
        rc = run_engine.run_launcher(
            ["--require-boost", "gpu", "-m", "m.gguf"],
            stderr=err_buf,
            boost_factory=lambda **_kw: StubBoost(),
            monitor_factory=lambda: UnboostedMonitor(),
            popen_factory=lambda *_a, **_kw: OkChild(),
        )
        self.assertEqual(rc, 1)
        self.assertIn("post-run gate failed", err_buf.getvalue())

    def test_real_subprocess_stdout_hygiene_and_exit_code(self):
        res = subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "run_engine.py"),
                "/bin/sh",
                "--",
                "-c",
                "printf 'clean_payload\\n'; exit 7",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 7)
        self.assertEqual(res.stdout, "clean_payload\n")
        self.assertIn("[run_engine]", res.stderr)


if __name__ == "__main__":
    unittest.main()
