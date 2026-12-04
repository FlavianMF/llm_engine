# Raw Machine Code Local LLM Engine

Zero-toolchain raw x86-64 + PTX ISA 9.0 LLM inference engine emitted directly as W^X ELF64 binaries from zero-dependency Python stdlib scripts.

## Rules & Invariants

- **Zero-Toolchain**: Never invokes `gcc`, `clang`, `nasm`, `gas`, `ld`, `nvcc`, or `ptxas`.
- **W^X ELF64**: `build/engine` is a static ELF64 binary (zero shared libs). `build/engine_gpu`, `build/engine_hybrid`, and `build/engine_serve` are dynamic ELF64 binaries linked only to `DT_NEEDED: libcuda.so.1` (zero `libc.so.6`, zero `DT_VERNEED`).
- **Hard VRAM Guard**: Enforces `peak_vram <= 7639 MiB` (`<= free_vram - 512 MiB` via `cuMemGetInfo_v2`, zero silent PCIe sysmem fallback) on an 8151 MiB RTX 5050 Laptop GPU.
- **Exact Greedy-Decode Parity**: Bit-identical greedy output against `llama-cli` on golden prompts across all tiers.

## Prerequisites

- Linux x86-64 (WSL2 works) with Python 3 (stdlib only), `readelf`, and AVX2 + AVX-VNNI CPU support.
- `gpu` and `hybrid` tiers: NVIDIA GPU with driver `libcuda.so.1` (8 GB VRAM for `hybrid`).
- `Qwen3-0.6B-Q8_0.gguf` in `models/` (`huggingface.co/Qwen/Qwen3-0.6B-GGUF`, gitignored).
- `hybrid` tier: `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` from `unsloth/Qwen3.6-35B-A3B-GGUF`, resolved under `$HF_HOME` (default `~/.cache/huggingface`).
- Parity checks and baselines: `llama-cli` and `llama-bench` from `llama.cpp` on `PATH`.
- Optional: sibling `../llm-boost` (or `LLM_BOOST_HOME`) for the Boost Companion.

## Build

```bash
python3 src/emit_stage1.py                   # build/engine        (Stage 1: pure CPU AVX2)
python3 src/emit_stage2.py                   # build/engine_gpu    (Stage 2A: VRAM-resident GPU)
python3 src/emit_stage2.py --tier hybrid     # build/engine_hybrid (Stage 3: Hybrid Split MoE)
python3 src/emit_serve.py                    # build/engine_serve  (OpenAI HTTP/1.1 + SSE server)
```

## Unified 3-Tier Benchmark Results (Lenovo LOQ — i7-13650HX + RTX 5050 8 GB)

| Tier | Binary | Model | Parity | Peak VRAM | Prefill (`pp`) | Decode (`tg`) | Speedup vs. `llama.cpp` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Stage 1 (`cpu`) | `build/engine` | `Qwen3-0.6B-Q8_0` | PASS (2/2) | `0 MiB` | `19.38–33.28 tok/s` | `39.91 tok/s` avg | `1.08x` |
| Stage 2A (`gpu`) | `build/engine_gpu` | `Qwen3-0.6B-Q8_0` | PASS (2/2) | `1142 MiB` | `396.55–415.97 tok/s` | `291.02 tok/s` avg | `1.21x` |
| Stage 3 (`hybrid`) | `build/engine_hybrid` | `Qwen3.6-35B-A3B-UD-IQ4_XS` | PASS (2/2) | `6501 MiB` | `19.97 tok/s` (`1.14–1.27 s`) | `16.71 tok/s` avg (`16.79` peak) | Throughput Parity (`0.85x–1.02x` decode vs. `17.87 tok/s`, same placement, warm cache), prefill not re-measured |

Baseline: `llama.cpp` on the same machine, same quantization, warm page cache. `Throughput Parity` means the engine's decode `tok/s` falls within the measured range of that baseline (not token-exact parity, which the `Parity` column covers).

## Verify

```bash
python3 bench/prototype_harness.py --mode engine --engine build/engine --tier cpu --model-profile qwen3-0.6b --threads 10
python3 bench/prototype_harness.py --mode engine --engine build/engine_gpu --tier gpu --model-profile qwen3-0.6b --threads 8
python3 bench/prototype_harness.py --mode engine --engine build/engine_hybrid --tier hybrid --model-profile qwen36-moe --threads 10 --ctx 4096
```

## Sampling & Interactive Chat (`build/engine_hybrid`)

- `--greedy` or `--temp 0`: Exact GPU argmax.
- `--temp <f32> --top-p <f32> --seed <u64>`: Temperature + top-p nucleus sampling.
- `--chat`: Interactive multi-turn chat loop with KV cache and GDN state reuse (`/exit` or `/quit` to exit).

## OpenAI API Server (`build/engine_serve`)

`build/engine_serve` serves `cpu`, `gpu`, and `hybrid` tiers from one W^X ELF64 binary with eager multi-slot KV/GDN allocation and HTTP/1.1 + SSE streaming.

```bash
build/engine_serve models/Qwen3-0.6B-Q8_0.gguf --host 127.0.0.1 --port 8080 --tier auto --slots auto
```

### Main Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Bind IPv4 address (`127.0.0.1` only in v1) |
| `--port` | `8080` | TCP listen port |
| `--tier` | `auto` | Execution tier: `auto`, `cpu`, `gpu`, or `hybrid` |
| `--slots` | `auto` | Concurrent slots (`auto` fits up to `16` within VRAM budget) |
| `--ctx-size` / `-c` | `4096` | Per-slot context length (`kv_len`) |
| `--prefill-chunk` | `16` | Prompt tokens per prefilling slot per round-robin cycle |
| `-t` / `--threads` | `8` | CPU worker thread count (`cpu` and `hybrid` tiers) |

### OpenAI Endpoints

- `GET /health`: Returns `200 OK` with `{"status":"ok"}` (`503` while loading).
- `GET /v1/models`: Lists the loaded GGUF model ID.
- `POST /v1/chat/completions`: Supports multi-turn Qwen3/Qwen3.6 framing, streaming SSE (`stream: true`), `stream_options.include_usage`, `temperature`, `top_p`, `seed`, `stop`, and `chat_template_kwargs.enable_thinking`.
- `POST /v1/completions`: Raw prompt completion with streaming SSE and stop sequences.
- `OPTIONS *`: Returns `204 No Content` with `Access-Control-Allow-Origin: *`.

### Multi-Slot Benchmark Results (`build/engine_serve`)

Measured with `python3 bench/serve_harness.py --bench --threads 10` (`--slots 4 --ctx-size 4096 --prefill-chunk 16`, `max_tokens=64`, greedy decode):

| Tier | Model | Concurrency | TTFT (ms) | Aggregate Decode (tok/s) | Peak VRAM (MiB) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `gpu` | `Qwen3-0.6B-Q8_0.gguf` | 1 | `88.62` | `323.66` | `2488` |
| `gpu` | `Qwen3-0.6B-Q8_0.gguf` | 2 | `179.93` | `320.30` | `2488` |
| `gpu` | `Qwen3-0.6B-Q8_0.gguf` | 4 | `298.89` | `235.71` | `2488` |
| `cpu` | `Qwen3-0.6B-Q8_0.gguf` | 1 | `795.29` | `33.43` | `0` |
| `cpu` | `Qwen3-0.6B-Q8_0.gguf` | 2 | `1664.29` | `38.27` | `0` |
| `cpu` | `Qwen3-0.6B-Q8_0.gguf` | 4 | `2902.18` | `31.33` | `0` |
| `hybrid` | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | 1 | `2429.17` | `15.76` | `6316` |
| `hybrid` | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | 2 | `4675.91` | `14.69` | `6316` |
| `hybrid` | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | 4 | `9124.55` | `13.77` | `6316` |

### Verify Server

```bash
python3 bench/serve_harness.py --tier gpu --slots 2
python3 bench/serve_harness.py --tier cpu --slots 2
python3 bench/serve_harness.py --tier hybrid --slots 2 --threads 10
python3 bench/serve_harness.py --bench --threads 10
```

## Optional Boost Companion & GPU Telemetry (`bench/`)

Both benchmark harnesses and `bench/run_engine.py` integrate with the optional sibling `../llm-boost` **Boost Companion** (overridable via `--llm-boost-dir` or `LLM_BOOST_HOME`) and stream live `nvidia-smi` **GPU Telemetry**. Default runs perform a zero-UAC preflight check; UAC runs only when you pass `--boost`.

```bash
# Zero-UAC preflight + structured JSON report (boost + telemetry)
python3 bench/prototype_harness.py --mode engine --engine build/engine_gpu --tier gpu --json /tmp/proto.json
python3 bench/serve_harness.py --bench --bench-tiers gpu --bench-concurrency 1 --bench-json /tmp/serve.json

# Activate Boost Session (restores automatically on exit/SIGINT/SIGTERM) + strict gating
python3 bench/prototype_harness.py --boost --require-boost --mode engine --engine build/engine_hybrid --tier hybrid --model-profile qwen36-moe --threads 10 --ctx 4096
python3 bench/serve_harness.py --boost --require-boost --llm-boost-dir ../llm-boost --bench --threads 10

# Thin launcher (aliases: serve, hybrid, gpu, cpu, or explicit path; status on stderr only)
python3 bench/run_engine.py --boost --require-boost serve models/Qwen3-0.6B-Q8_0.gguf --tier gpu --slots 2
python3 bench/run_engine.py --boost hybrid -- -m models/Qwen3-0.6B-Q8_0.gguf --chat
```

## License

MIT. See [LICENSE](LICENSE).
