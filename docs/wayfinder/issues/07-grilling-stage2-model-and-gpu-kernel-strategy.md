Type: grilling
Status: resolved
Assignee: agent
Blocked by: 03, 04

# Decide Stage 2 target model and RTX 5050 kernel strategy

## Question

Using the Blackwell driver findings ([Verify libcuda.so ABI and Blackwell PTX/SASS loading on WSL2](./03-research-blackwell-rtx5050-wsl2-libcuda-abi.md)) and local baseline measurements ([Provision local llama.cpp baseline and Qwen3-0.6B Q8_0 GGUF](./04-task-provision-llama-cpp-baseline-and-qwen3-gguf.md)), should Stage 2 target a VRAM-resident dense model (`Qwen3-8B` Q4_K_M) or a Hybrid Split MoE model (`Qwen3-30B-A3B` across 8 GB VRAM + DDR5), and should GPU kernels use hand-authored PTX or raw cubin/SASS?

## Answer

Locked Stage 2 target model and RTX 5050 (`sm_120`, 8151 MiB GDDR7) kernel strategy:

- **GPU kernel format (hand-authored UTF-8 PTX ISA 9.0, `.target sm_120`)**:
  - Embed UTF-8 PTX kernel source strings in the **Host Binary** RX segment and compile them live inside the CUDA 13.4 driver via `cuModuleLoadData` (zero `nvcc`/`ptxas`, strict **Zero-Toolchain Rule** compliance).
  - Do not attempt undocumented Blackwell cubin/SASS binary emission.
- **Phased Stage 2 Execution Tier**:
  - **Stage 2A (VRAM-resident dense)**: Bring up GPU kernels on `Qwen3-0.6B` (`Q8_0`, beating the `241.15 tok/s` baseline), then target `Qwen3-8B` (`Q4_K_M`, ~5.0 GB, already in local HF cache) fully resident in 8 GB GDDR7 VRAM.
  - **Stage 2B (Hybrid Split MoE)**: Once Stage 2A saturates GDDR7 bandwidth, extend to MoE (`Qwen3-30B-A3B` / locally cached `Qwen3.6-35B-A3B`) keeping shared attention + hot experts in VRAM and routing cold experts to Stage 1's DDR5 AVX2 CPU engine.
- **Quantization kernel coverage (`Q8_0`, `Q4_K`, `Q6_K`)**:
  - Implement PTX dequant-matvec kernels for `Q8_0` (`Qwen3-0.6B` bring-up), `Q4_K`, and `Q6_K` (`Qwen3-8B` `Q4_K_M` weights, embeddings, and sensitive projections), plus fused RMSNorm, RoPE, SwiGLU, and warp-cooperative attention kernels.
- **Zero-sysmem-fallback VRAM budget guard**:
  - Query free VRAM at startup via `cuMemGetInfo_v2` and enforce a hard ceiling with **512 MiB headroom** reserved for Windows/DWM.
  - Refuse GPU allocations past that ceiling: fail fast in GPU-only mode (Stage 2A) or route overflow tensors to Stage 1 CPU DDR5 in Hybrid mode (Stage 2B). Never allow silent PCIe sysmem spill.
