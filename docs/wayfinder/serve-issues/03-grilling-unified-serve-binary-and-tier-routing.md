# Grilling: Unified `engine_serve` Binary & Execution Tier Auto-Routing

`labels: wayfinder:grilling`
`status: closed`
`assignee: agent`
`blocked_by: []`

## Question

How should `build/engine_serve` inspect an arbitrary GGUF at startup and deterministically select its **Execution Tier** (CPU-only, GPU-only, or Hybrid Split MoE) and optional CLI overrides (`--tier`, `-c`, `-t`), while preserving `ZERO_TOOLCHAIN`, W^X ELF64, and `peak_vram <= 7639 MiB`?

## Resolution

- **CLI `--tier auto|cpu|gpu|hybrid`**:
  - `--tier auto` (default): if `m_n_experts > 0`, select Hybrid Split MoE; else if dense weights + KV cache fit within `cuMemGetInfo_v2` `live_free - 512 MiB` (`<= 7639 MiB`), select GPU-only; else fall back to CPU-only.
  - Explicit `--tier cpu|gpu|hybrid`: force that tier (and fail fast if `gpu` exceeds `live_free - 512 MiB`).
- **Lazy CUDA init**: `build/engine_serve` embeds both PTX modules (`PTX_QWEN3_Q8_0` + `PTX_QWEN35_MOE`) and CPU AVX2 kernels, calling `cuInit` only when `gpu` or `hybrid` tier is active (keeping `peak_vram = 0 MiB` on `cpu`).
- **Model ID & validation**: `/v1/models` exposes the GGUF basename (or `general.name` if present); `request.model` accepts that ID, `"default"`, or `"*"`, returning `404 model_not_found` otherwise.
