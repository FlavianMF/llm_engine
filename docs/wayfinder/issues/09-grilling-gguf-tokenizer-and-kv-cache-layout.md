Type: grilling
Status: resolved
Assignee: agent
Blocked by: 06, 07

# Decide GGUF parser, BPE tokenizer, and KV cache layout

## Question

Given the locked ELF64 Host Binary structure ([Decide ELF64 binary layout and zero-toolchain authoring format](./06-grilling-elf64-layout-and-zero-toolchain-format.md)) and Stage 1/Stage 2A quantization formats (`Q8_0`, `Q4_K`, `Q6_K` in [Decide Stage 2 target model and RTX 5050 kernel strategy](./07-grilling-stage2-model-and-gpu-kernel-strategy.md)), what minimal GGUF v3 parser subset, BPE tokenizer strategy, and KV cache memory layout, precision, and maximum context window should Stage 1 (`Qwen3-0.6B` CPU) and Stage 2A (`Qwen3-8B` 8 GB VRAM) lock in?

## Answer

Locked GGUF parser, BPE tokenizer, and KV cache architecture (verified against `models/Qwen3-0.6B-Q8_0.gguf`: GGUF v3, 310 tensors, `F32`+`Q8_0`, tied `token_embd.weight`, `attn_q_norm`/`attn_k_norm`, `gpt2`/`qwen2` BPE with 151,936 tokens and 151,387 merges):

- **Zero-copy Qwen3 GGUF v3 parser over `mmap`**:
  - Parse the GGUF v3 header and KV metadata directly in the `mmap`ped file without heap `malloc` or weight copies.
  - Extract only the ~14 required `qwen3.*` and `tokenizer.ggml.*` metadata keys (skip all other keys cleanly) and populate a fixed layer pointer table supporting `F32`, `Q8_0`, `Q4_K`, and `Q6_K`.
  - Support per-head QK-Norm (`blk.L.attn_q_norm.weight`, `blk.L.attn_k_norm.weight`) and fall back to tied `token_embd.weight` when `output.weight` is absent.
- **In-binary BPE tokenizer + `--tokens` bring-up bypass**:
  - **Decode**: Always decode output token IDs in-binary via a direct `mmap` offset table over `tokenizer.ggml.tokens` plus GPT-2 byte-to-UTF8 unmapping.
  - **Encode**: Encode `-p <text>` in-binary using a compact open-addressing hash table over `tokenizer.ggml.tokens` and `tokenizer.ggml.merges` with Qwen3 chat-template framing (`<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`).
  - **Bring-up bypass**: Support `--tokens <id,id,...>` so Stage 1 matvec and attention kernels can be verified for Greedy-Decode Parity before full regex pre-tokenization is finished.
- **FP16 KV cache in `[layer][k_or_v][kv_head][pos][head_dim]` layout**:
  - Store K and V in FP16 (`112 KiB/token` on `Qwen3-0.6B`, `144 KiB/token` on `Qwen3-8B`) to preserve exact Greedy-Decode Parity with zero KV quantization drift.
  - Align each `head_dim=128` vector to 256 B (4 cache lines) for coalesced AVX2 and RTX 5050 warp reads.
- **Default and maximum context window (`-c`)**:
  - Default to `-c 4096` (`448 MiB` on `0.6B`, `576 MiB` on `8B`), configurable via `-c N` up to `8192` in Stage 2A VRAM (`1.125 GiB`, leaving >1 GiB headroom below `7639 MiB`) and `16384` in Stage 1 DDR5.
  - Clamp or fail fast against the startup `cuMemGetInfo_v2` 512 MiB headroom guard in GPU mode.
