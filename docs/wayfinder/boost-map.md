# Wayfinder Map: `llm-boost` Integration in `llm_engine`

`labels: wayfinder:map`

## Destination

Lock an implementation-ready spec ([docs/boost-spec.md](../boost-spec.md)) and verification contract in `llm_engine` for integrating [llm-boost](../../../llm-boost/README.md) as an optional external companion in the Python layer (shared stdlib module, `bench/prototype_harness.py`, `bench/serve_harness.py`, and a thin Python launcher for `build/engine_serve` and `build/engine_hybrid`). Keep the **Host Binary** pure Linux ELF64 under the **Zero-Toolchain Rule**, avoid unexpected UAC prompts, and degrade gracefully on unsupported hosts.

## Notes

- Domain & constraints: [GLOSSARY.md](../../GLOSSARY.md) (**Raw Machine Code Engine**, **Host Binary**, **GPU Kernel**, **Zero-Toolchain Rule**, **Execution Tier**, **Benchmark Baseline**, **Greedy-Decode Parity**).
- Companion repo: `/home/flv/projetos/llm/llm-boost` (`scripts/Set-LenovoBoost.ps1`, `shell/llm-boost.sh`, `profiles/*.json`).
- Skills every session should consult: `grilling`, `domain-modeling` (for `wayfinder:grilling`), `research` (for `wayfinder:research`).
- Settled charting constraints:
  - **Layer**: Python tooling and server-launch layer only; **Host Binary** stays untouched.
  - **Ownership**: Call `llm-boost` as an optional external companion; do not duplicate its PowerShell scripts or WMI profiles inside `llm_engine`.
  - **UAC policy**: Check-only preflight by default; invoke UAC (`llm-boost llm`) only on explicit `--boost`.
  - **Restore ownership**: Restore on exit (`SIGINT`/`SIGTERM`/normal exit) only when `llm_engine` itself activated boost.
  - **Telemetry contract**: Record live GPU telemetry and warn/tag unboosted or throttled runs by default; provide `--require-boost` for strict benchmark gating.
  - **Guardrails & portability**: Never pass `-Force` automatically; degrade gracefully to telemetry-only or no-op on non-Lenovo or native Linux hosts.
- Planning mode: resolve decisions into a locked spec and verification contract, then hand off implementation to a build session after the map closes.

## Decisions so far

<!-- the index: one line per closed ticket, enough to judge relevance, then zoom the link for the detail the ticket holds -->
- [01-research-wsl2-llm-boost-ipc-and-telemetry](boost-issues/01-research-wsl2-llm-boost-ipc-and-telemetry.md): Use streaming `nvidia-smi --loop-ms=200` with `enforced.power.limit` (not `[N/A]` `power.limit`) and explicit throttle booleans (avoiding idle `0x400` Reliability bit), read `llm-boost` JSON cache directly over `/mnt/c` + cross-check `powercfg`/live power ceiling, and unify `GpuMonitor` + `VramPoller` into one stdlib module (PowerShell/`/mnt/c` live probes were sandbox-blocked and statically analyzed).
- [Grilling: Boost Module Discovery, State Detection & Lifecycle Contract](boost-issues/02-grilling-boost-discovery-state-and-lifecycle.md): Discover `llm-boost` via `--llm-boost-dir` -> `LLM_BOOST_HOME` -> `../llm-boost` (fail fast on invalid explicit path, delegate profile guard to `-Profile llm`), classify no-UAC state into `boosted`/`not_boosted`/`stale_or_degraded`/`unavailable` via DrvFS cache + `powercfg` + `/proc/uptime`, fail fast on `--boost` errors (`60s` UAC / `5s` probe timeouts), omit `--no-restore`, restore idempotently on exit/`SIGINT`/`SIGTERM` with second-`Ctrl-C` escape + manual `llm-boost restore` hint, and added 4 terms to `GLOSSARY.md`.
- [Grilling: Telemetry Thresholds, Harness Integration & Launcher CLI Contract](boost-issues/03-grilling-telemetry-thresholds-harness-and-launcher-cli.md): Stream `nvidia-smi --loop-ms=200` with O(1) accumulators in `bench/gpu_boost.py`, detect `unboosted`/`throttled` relative to `power.default_limit` + explicit throttle booleans + `85 C` warning, gate `--require-boost` without UAC, honor explicit `--boost` on `--tier cpu` while keeping `0 MiB` VRAM checks, emit unified `boost`/`telemetry` JSON in both harnesses, and add thin `stderr`-status launcher `bench/run_engine.py`.
- [Task: Lock `docs/boost-spec.md` and Verification Contract](boost-issues/04-task-lock-boost-spec-and-verification-contract.md): Locked implementation-ready [docs/boost-spec.md](../boost-spec.md) with `bench/gpu_boost.py`, harness/launcher contracts, mocked unit test matrix (`bench/test_gpu_boost.py`), live Lenovo LOQ smoke checks, and build handoff checklist. Map complete.

## Not yet specified

(none remaining — all fog resolved; ready for final spec consolidation)

## Out of scope

- Calling PowerShell, Windows WMI, or NVML from the **Host Binary** (`build/engine*`).
- Duplicating `Set-LenovoBoost.ps1` or `profiles/*.json` inside `llm_engine`.
- Integrating `llm-boost`'s interactive `AGENTS.md` onboarding interview into `llm_engine`.
- Native Linux Lenovo WMI/EC thermal control.
