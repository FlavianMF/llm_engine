# Local Raw Machine Code LLM Engine

Core vocabulary for the compiler-free local LLM inference engine targeting the Lenovo LOQ (Intel i7-13650HX, DDR5-4800, NVIDIA RTX 5050 8 GB).

## Language

**Raw Machine Code Engine**:
A compiler-free local LLM inference engine composed of a **Host Binary** and optional **GPU Kernels**.
_Avoid_: Assembly engine, compiled runtime

**Host Binary**:
The hand-emitted ELF64 x86-64 executable that runs directly on Linux/WSL2 without a C compiler, assembler, or linker.
_Avoid_: Wrapper, launcher

**GPU Kernel**:
A hand-authored PTX or raw cubin/SASS compute routine loaded through `libcuda.so` onto the NVIDIA GPU.
_Avoid_: Shader, CUDA C kernel

**Zero-Toolchain Rule**:
The constraint that no compiler, assembler, or linker (`gcc`, `clang`, `nasm`, `ld`, `nvcc`) participates in building the **Host Binary** or **GPU Kernels**.
_Avoid_: No-compiler mode, pure hex rule

**Execution Tier**:
The hardware placement strategy for model weights and compute: CPU-only, GPU-only, or Hybrid Split across DDR5 and VRAM.
_Avoid_: Backend, device mode

**Benchmark Baseline**:
The measured `llama.cpp` decode speed (tokens/sec) and output correctness on this exact machine and GGUF model.
_Avoid_: Reference run, target score

**Greedy-Decode Parity**:
Exact token sequence match (or bounded logit tolerance) under greedy decoding against the **Benchmark Baseline** on the same GGUF file.
_Avoid_: Accuracy check, output sanity

**Throughput Parity**:
The engine's decode speed (tokens/sec) falls within the measured range of the **Benchmark Baseline** (`0.85×–1.02×`) under the same weight placement and a warm page cache. It says nothing about token correctness.
_Avoid_: Parity (alone), speedup, equal performance

**Boost Companion**:
An optional external host-side utility that switches laptop power and thermal profiles on behalf of the Python tooling layer.
_Avoid_: PowerShell wrapper, boost script

**Boost Session**:
A managed execution window in which the tooling activated boost itself and owns restoring the host state on exit.
_Avoid_: Boost lock, active mode

**Hardware Profile**:
A validated machine-specific preset in the **Boost Companion** that pairs a hardware model identifier with safe thermal and power targets.
_Avoid_: Config file, device hack

**GPU Telemetry**:
Live power, clock, temperature, memory, P-state, and throttle measurements sampled from the GPU during a run.
_Avoid_: Stats, GPU logs
