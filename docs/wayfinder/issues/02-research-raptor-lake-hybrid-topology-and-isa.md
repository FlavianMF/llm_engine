Type: research
Status: resolved

# Profile i7-13650HX Raptor Lake topology and ISA under WSL2

## Question

On this exact Intel Core i7-13650HX under WSL2, which logical CPU IDs map to P-cores versus E-cores, how are L1/L2/L3 caches shared across cores, and how do AVX-VNNI (`vpdpbusd`) and AVX2+FMA (`vpmaddwd`/`vfmadd231ps`) compare for Q8_0 matvec throughput against DDR5-4800 bandwidth?

## Answer

- **Topology under WSL2**: Hyper-V hides the physical 6P+8E layout of the i7-13650HX (`family 6, model 183, stepping 1`). Linux sees 20 homogeneous vCPUs (`cpu0`–`cpu19`) as 10 virtual cores × 2 SMT siblings (`0-1` .. `18-19`), with no `core_type`, no `cpu_core`/`cpu_atom`, and empty `cpufreq/`. Guest `sched_setaffinity` cannot pin to physical P-cores, but pinning workers to even vCPUs (`0, 2, 4, ...`) avoids virtual SMT sibling collisions.
- **Caches (sysfs)**: Each virtual sibling pair shares 48 KiB L1d (12-way), 32 KiB L1i (8-way), and a synthesized 1280 KiB L2 (10-way). All 20 vCPUs share one 24 MiB L3 (12-way, 64 B lines).
- **ISA and Roofline**: All 20 vCPUs expose `avx2`, `fma`, `avx_vnni` (`vpdpbusd`), `f16c`, and `gfni`, with no AVX-512 and no `avx_vnni_int8`. Both `vpdpbusd` (32 MACs/cycle/P-core) and `vpmaddubsw`+`vpmaddwd` (32 MACs/cycle/P-core) far exceed DDR5-4800 practical bandwidth (~60 GB/s = 56.5 GMAC/s for `Q8_0`). Target `vpdpbusd` anyway for shorter hand-emitted machine code, more free YMM registers, zero `int16` saturation risk, and faster batched prefill.
- **Threading and `Qwen3-0.6B` residency**: Sweep 6–8 threads first (avoid 20 threads). Full `Qwen3-0.6B` weights (~639 MB `Q8_0`, ~397–484 MB `Q4_K_M`) exceed 24 MiB L3 by 16×–27×, so batch-1 decode streams every weight from DDR5 (~94 tok/s `Q8_0` ceiling, ~124–150 tok/s `Q4_K_M` ceiling), while activations fit in L1d and ~200 tokens of FP16 KV cache fit in L3.

Full report: [02-raptor-lake-topology-isa.md](../research/02-raptor-lake-topology-isa.md)
