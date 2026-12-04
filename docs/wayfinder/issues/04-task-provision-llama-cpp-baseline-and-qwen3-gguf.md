Type: task
Status: resolved
Assignee: agent

# Provision local llama.cpp baseline and Qwen3-0.6B Q8_0 GGUF

## Question

Locate or install local `llama.cpp` (`llama-bench` and `llama-cli`) and obtain the `Qwen3-0.6B` (`Q8_0`) GGUF weights on this machine (handling any Fortinet TLS block on `huggingface.co` via GitHub Releases or local mirror), then record the baseline CPU decode tok/s and greedy-decode reference tokens.

## Answer

### Provisioned binaries and model weights

- **`llama.cpp` binaries**: Already installed at `/home/flv/.local/bin/{llama-bench,llama-cli,llama-quantize,llama-server}` (symlinks to `/home/flv/.local/src/llama.cpp/build/bin/`), version `0.8.0-dev (build 1, commit ac8e169)`, built with GNU 13.3.0 for `x86_64` with CUDA 12.0 support (`NVIDIA GeForce RTX 5050 Laptop GPU`, 8123 MiB VRAM).
- **`Qwen3-0.6B` (`Q8_0`) weights**: Downloaded directly from `https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf` (no TLS block) to `models/Qwen3-0.6B-Q8_0.gguf` (gitignored via `.gitignore`).
  - Size: `639,446,688` bytes (`604.15 MiB` reported by `llama-bench`, `596.05 M` params).
  - SHA256: `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`.
- **Other locally cached Qwen3 GGUFs** (relevant for Stage 2): `/home/flv/.cache/huggingface/hub/` already contains `models--Qwen--Qwen3-8B-GGUF` and `models--unsloth--Qwen3.6-35B-A3B-GGUF`.

### Critical benchmark trap discovered

- In CUDA-enabled `llama.cpp` builds, passing `-ngl 0` alone still routes `pp128` through CUDA (`792.21 tok/s` on 1 thread). Pure-CPU baselines **must** pass `-dev none -ngl 0`.

### `llama-bench` baseline (`Qwen3-0.6B-Q8_0.gguf`, `-p 128 -n 128 -r 3`)

Pure CPU (`-dev none -ngl 0`):

| Threads | `pp128` (tok/s) | `tg128` (tok/s) |
| ------: | --------------: | --------------: |
|       1 |   75.67 ± 2.57  |   15.07 ± 0.37  |
|       4 |  196.15 ± 14.53 |   36.44 ± 1.00  |
|       6 |  208.26 ± 4.03  |   36.63 ± 1.13  |
|       8 |  208.09 ± 5.65  |   35.46 ± 1.90  |
|      10 |  253.77 ± 7.32  | **37.02 ± 0.33** |

RTX 5050 GPU reference (`-ngl 99 -t 8`):

| `pp128` (tok/s) | `tg128` (tok/s) |
| --------------: | --------------: |
| 10762.80 ± 2062.14 | 241.15 ± 20.92 |

Note: At 16 threads (`-ngl 0` without `-dev none`), `tg128` collapsed to `12.54 ± 4.24 tok/s` due to virtual SMT / hybrid contention. Peak pure-CPU decode (`37.02 tok/s` on `604.15 MiB` ≈ `23.4 GB/s` effective) uses under 40% of the i7-13650HX's ~60 GB/s DDR5-4800 bandwidth.

### Greedy-decode reference outputs (`llama-cli`)

Common flags: `-dev none -ngl 0 -t 8 -st --simple-io --color off --temp 0 --top-k 1 --seed 0 -n 64 --no-warmup --chat-template-kwargs '{"enable_thinking":false}'`.

1. Prompt: `What is the capital of France? Reply in one short sentence.`
   - Reference output: `The capital of France is Paris.`
2. Prompt: `Explain how CPU caches work in three concise sentences.`
   - Reference output: `CPU caches are memory blocks that store frequently used data from the main memory (RAM) to reduce the need for repeated access. They store instructions and data that are most frequently used, improving processing speed. This reduces the number of memory accesses and speeds up program execution.`
