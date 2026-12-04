Type: prototype
Status: resolved
Assignee: agent
Blocked by: 04

# Prototype greedy-decode parity and LOQ benchmark harness

## Question

What minimal verification and benchmark script shape lets us validate greedy-decode token parity against the `llama.cpp` baseline ([Provision local llama.cpp baseline and Qwen3-0.6B Q8_0 GGUF](./04-task-provision-llama-cpp-baseline-and-qwen3-gguf.md)) while asserting Lenovo LOQ power, clock, and zero-sysmem-fallback invariants?

## Answer

Validated via throwaway prototype [prototype_harness.py](../../../bench/prototype_harness.py) (zero-dependency Python stdlib). Locked benchmark protocol and Host Binary CLI/telemetry contract:

- **Host Binary CLI interface**:
  - Flags: `-m <model.gguf> -p <prompt> -n <max_tokens> -t <threads> --greedy` (plus `--tier cpu|gpu|hybrid` in Stage 2).
  - `stdout`: raw generated UTF-8 text only (streamed token-by-token or printed cleanly with no banners/logs).
  - `stderr`: one machine-parseable summary line on exit:
    `METRICS prompt_tokens=<N> gen_tokens=<N> pp_ms=<F> tg_ms=<F> vram_used_mib=<N> peak_rss_mib=<N>`
- **Verification gates**:
  - **Zero-Toolchain check**: scan the Host Binary and fail if compiler signature strings (`GCC: (`, `clang version`, `rustc version`) appear.
  - **Greedy-Decode Parity**: require exact match against the two golden prompts from [Provision local llama.cpp baseline and Qwen3-0.6B Q8_0 GGUF](./04-task-provision-llama-cpp-baseline-and-qwen3-gguf.md).
- **Lenovo LOQ hardware invariants (200 ms `nvidia-smi` poller)**:
  - Query `name,power.draw,clocks.current.sm,clocks.current.memory,memory.used,memory.total,temperature.gpu` (`power.limit` returns `[N/A]` on WSL2 Laptop GPU, so omit it).
  - **Zero-sysmem-fallback**: assert `peak_vram <= memory.total - 512 MiB` (`<= 7639 MiB` on this 8151 MiB RTX 5050).
  - **GPU/Hybrid thermal mode check**: warn if `peak_power < 35 W` during sustained GPU decode (expected `45–53 W` in Lenovo Performance mode) and log peak SM/memory clocks and GPU temperature.
  - **Pure-CPU cleanliness**: assert `peak_vram <= 512 MiB` during CPU-only runs.
- **Speedup reporting**: compare average decode `tok/s` (`gen_tokens / (tg_ms / 1000)`) against the recorded `llama.cpp` baselines (`37.02 tok/s` pure CPU, `241.15 tok/s` RTX 5050 on `Qwen3-0.6B-Q8_0.gguf`).
