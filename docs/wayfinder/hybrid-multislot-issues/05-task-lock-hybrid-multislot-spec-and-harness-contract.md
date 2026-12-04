# Task: Lock Hybrid Multi-Slot Spec Addendum & `serve_harness.py` Contract

`labels: wayfinder:task`
`status: closed`
`assignee: agent`
`blocked_by: [03-grilling-per-slot-graph-architecture-and-vram-fallback.md, 04-grilling-hybrid-batched-prefill-dispatch-and-chunking.md]`

## Question

Record the locked hybrid multi-slot optimization addendum in [docs/serve-spec.md](../../serve-spec.md) and define the `c=4` hybrid TTFT (`<= 4800 ms`), aggregate decode parity (slots `1..N-1` matching slot `0`), VRAM ceiling (`<= 7639 MiB`), and **Greedy-Decode Parity** verification cases for [bench/serve_harness.py](../../../bench/serve_harness.py).

## Resolution

Locked **Section 9: Hybrid Multi-Slot Optimization Addendum** in [docs/serve-spec.md](../../serve-spec.md) and updated the `--prefill-chunk` default table entry (`16` on `cpu`/`gpu`, `64` on `hybrid`). All implementation decisions and `bench/serve_harness.py` acceptance gates are now fixed and ready for execution.
