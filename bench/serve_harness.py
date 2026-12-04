#!/usr/bin/env python3
"""Verification harness for build/engine_serve against docs/serve-spec.md Section 7.

Validates:
1. Binary audit: readelf -d shows DT_NEEDED libcuda.so.1 only, zero DT_VERNEED, W^X PT_LOAD.
2. Lifecycle & routing: /health (200), /v1/models (<model_id>), 404 unknown model,
   400 malformed JSON / context overflow, 204 OPTIONS, 413 payload too large.
3. Completion & SSE: non-streaming & streaming (data: {...}\n\n + data: [DONE]\n\n) on
   /v1/chat/completions (multi-turn + golden greedy parity) and /v1/completions,
   UTF-8 multi-byte token boundaries, stop sequences, stream_options.include_usage,
   and temperature/top_p/seed sampling.
4. Concurrency & disconnect: parallel requests up to N slots interleaving cleanly,
   503 + Retry-After: 1 when N+1 arrives, and mid-stream client disconnect releasing
   the slot for immediate reuse.
5. VRAM ceiling: peak_vram <= 7639 MiB on gpu/hybrid and 0 MiB on --tier cpu.
"""

import argparse
import concurrent.futures
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    from bench.gpu_boost import (
        BoostController,
        BoostError,
        GpuTelemetryMonitor,
        add_boost_args,
        check_post_run_boost_gate,
        format_telemetry_line,
    )
except ImportError:
    from gpu_boost import (
        BoostController,
        BoostError,
        GpuTelemetryMonitor,
        add_boost_args,
        check_post_run_boost_gate,
        format_telemetry_line,
    )

DEFAULT_MODEL = "models/Qwen3-0.6B-Q8_0.gguf"
HF_HOME = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
QWEN36_MOE_MODEL = str(
    HF_HOME
    / "hub"
    / "models--unsloth--Qwen3.6-35B-A3B-GGUF"
    / "snapshots"
    / "a483e9e6cbd595906af30beda3187c2663a1118c"
    / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
)
VRAM_CEILING_MIB = 7639


def check_binary_audit(bin_path: str):
    print("[1/5] Binary audit (ELF64 W^X, DT_NEEDED, zero DT_VERNEED)...")
    assert os.path.isfile(bin_path), f"Missing binary: {bin_path}"

    dyn = subprocess.check_output(["readelf", "-d", bin_path], text=True)
    needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", dyn)
    assert needed == ["libcuda.so.1"], f"Expected DT_NEEDED=['libcuda.so.1'], got {needed}"
    assert "VERNEED" not in dyn, f"Found unexpected DT_VERNEED in {bin_path}"

    ph = subprocess.check_output(["readelf", "-lW", bin_path], text=True)
    loads = [ln for ln in ph.splitlines() if ln.strip().startswith("LOAD")]
    assert len(loads) == 2, f"Expected 2 PT_LOAD segments (RX + RW), got {len(loads)}"
    for ln in loads:
        assert "RWE" not in ln, f"W^X violation in PT_LOAD: {ln}"
    assert "GNU_STACK" in ph, "Missing PT_GNU_STACK"
    for ln in ph.splitlines():
        if ln.strip().startswith("GNU_STACK"):
            assert "RWE" not in ln and " E " not in ln, f"Executable GNU_STACK: {ln}"
    print("  PASS: DT_NEEDED=['libcuda.so.1'], zero libc.so.6, zero DT_VERNEED, strict W^X")


def http_req(port: int, method: str, path: str, body=None, headers=None, timeout=60.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = dict(headers or {})
    if body is not None:
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        hdrs["Content-Length"] = str(len(body))
    conn.request(method, path, body=body, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read()
    res_hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, res_hdrs, raw


def http_sse_req(port: int, path: str, payload: dict, timeout=60.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = json.dumps(payload).encode("utf-8")
    conn.request(
        "POST",
        path,
        body=body,
        headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
    )
    resp = conn.getresponse()
    status = resp.status
    res_hdrs = {k.lower(): v for k, v in resp.getheaders()}
    chunks = []
    saw_done = False
    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode("utf-8")
        if s.startswith("data: "):
            data = s[6:].strip()
            if data == "[DONE]":
                saw_done = True
            else:
                chunks.append(json.loads(data))
    conn.close()
    return status, res_hdrs, chunks, saw_done


def http_sse_bench_req(port: int, path: str, payload: dict, timeout=180.0):
    t_start = time.perf_counter()
    t_first_tok = None
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = json.dumps(payload).encode("utf-8")
    conn.request(
        "POST",
        path,
        body=body,
        headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
    )
    resp = conn.getresponse()
    status = resp.status
    content_chunks = 0
    completion_tokens = 0
    text_parts = []
    chunk_times = []
    saw_done = False
    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode("utf-8")
        if s.startswith("data: "):
            data = s[6:].strip()
            if data == "[DONE]":
                saw_done = True
            else:
                obj = json.loads(data)
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        now = time.perf_counter()
                        if t_first_tok is None:
                            t_first_tok = now
                        chunk_times.append(now)
                        text_parts.append(delta["content"])
                        content_chunks += 1
                usage = obj.get("usage")
                if usage and usage.get("completion_tokens"):
                    completion_tokens = int(usage["completion_tokens"])
    t_end = time.perf_counter()
    conn.close()
    assert status == 200, f"Bench SSE request failed with HTTP {status}"
    assert saw_done, "Bench SSE request missing data: [DONE]"
    if t_first_tok is None:
        t_first_tok = t_end
    if completion_tokens <= 0:
        completion_tokens = max(content_chunks, 1)
    return {
        "ttft_ms": (t_first_tok - t_start) * 1000.0,
        "t_start": t_start,
        "t_first_tok": t_first_tok,
        "t_end": t_end,
        "completion_tokens": completion_tokens,
        "text": "".join(text_parts),
        "chunk_times": chunk_times,
    }


def wait_ready(port: int, proc: subprocess.Popen, timeout_s=60.0):
    deadline = time.time() + timeout_s
    saw_503 = False
    while time.time() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"Server exited early ({proc.returncode}): {err}")
        try:
            st, _, raw = http_req(port, "GET", "/health", timeout=2.0)
            if st == 200:
                return saw_503
            if st == 503:
                saw_503 = True
        except Exception:
            pass
        time.sleep(0.1)
    raise TimeoutError(f"Server on port {port} did not become ready within {timeout_s}s")


def run_suite(args, boost_ctrl: BoostController):
    check_binary_audit(args.engine)

    model_path = args.model
    model_id = os.path.basename(model_path)

    cmd = [
        args.engine,
        model_path,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--tier", args.tier,
        "--slots", str(args.slots),
        "--ctx-size", str(args.ctx_size),
        "--threads", str(args.threads),
    ]
    if args.prefill_chunk is not None:
        cmd.extend(["--prefill-chunk", str(args.prefill_chunk)])
    print(f"Launching: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    mon = GpuTelemetryMonitor()
    mon.start()
    peak_proc_mib = 0

    ready_line = ""
    def drain_stderr():
        nonlocal ready_line
        for line in iter(proc.stderr.readline, b""):
            txt = line.decode("utf-8", errors="replace").rstrip()
            print(f"  [server] {txt}")
            if txt.startswith("READY "):
                ready_line = txt

    err_thread = threading.Thread(target=drain_stderr, daemon=True)
    err_thread.start()

    try:
        wait_ready(args.port, proc, timeout_s=90.0)

        # Parse active slots from READY line
        m_slots = re.search(r"slots=(\d+)", ready_line)
        active_slots = int(m_slots.group(1)) if m_slots else int(args.slots)
        m_vram = re.search(r"vram_mib=(\d+)", ready_line)
        reported_vram = int(m_vram.group(1)) if m_vram else 0

        # [2/5] Lifecycle & routing
        print("[2/5] Lifecycle & routing (/health, /v1/models, OPTIONS, 404, 400, 413)...")
        st, hdrs, raw = http_req(args.port, "GET", "/health")
        assert st == 200 and json.loads(raw) == {"status": "ok"}, f"/health failed: {st} {raw}"
        assert hdrs.get("access-control-allow-origin") == "*"

        st, hdrs, raw = http_req(args.port, "OPTIONS", "/v1/chat/completions")
        assert st == 204, f"OPTIONS failed: {st}"
        assert hdrs.get("access-control-allow-origin") == "*"

        st, _, raw = http_req(args.port, "GET", "/v1/models")
        assert st == 200
        models_obj = json.loads(raw)
        assert models_obj["object"] == "list" and models_obj["data"][0]["id"] == model_id, models_obj

        st, _, raw = http_req(args.port, "POST", "/v1/chat/completions", {
            "model": "nonexistent-model-xyz",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert st == 404 and json.loads(raw)["error"]["type"] == "model_not_found", f"404 failed: {st} {raw}"

        st, _, raw = http_req(args.port, "POST", "/v1/chat/completions", b"{not valid json")
        assert st == 400 and "error" in json.loads(raw), f"400 malformed failed: {st} {raw}"

        st, _, raw = http_req(args.port, "POST", "/v1/chat/completions", {"model": model_id})
        assert st == 400, f"400 missing messages failed: {st} {raw}"

        # Context overflow -> 400
        huge_prompt = "hello " * (args.ctx_size + 50)
        st, _, raw = http_req(args.port, "POST", "/v1/completions", {
            "model": model_id,
            "prompt": huge_prompt,
            "max_tokens": 4,
        })
        assert st == 400 and json.loads(raw)["error"]["type"] == "context_length_exceeded", f"400 ctx failed: {st} {raw}"

        # 413 payload too large (> 4 MiB)
        s = socket.create_connection(("127.0.0.1", args.port), timeout=5.0)
        s.sendall(
            f"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {5 * 1024 * 1024}\r\n\r\n".encode()
        )
        resp_413 = s.recv(4096).decode("utf-8", errors="replace")
        s.close()
        assert "413 Payload Too Large" in resp_413, f"413 failed: {resp_413[:200]}"
        print("  PASS: /health, OPTIONS 204, /v1/models, 404, 400 JSON/ctx, 413")

        # [3/5] Completion & SSE
        print("[3/5] Completion & SSE (chat, multi-turn, completions, UTF-8, stop, usage)...")
        # 3a. Non-streaming greedy parity check
        st, _, raw = http_req(args.port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "What is the capital of France? Reply in one short sentence."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "unknown_extra_field": {"nested": [1, 2, True, None, "ok"]},
        })
        assert st == 200, f"chat non-stream failed: {st} {raw}"
        j = json.loads(raw)
        content = j["choices"][0]["message"]["content"].strip()
        assert content == "The capital of France is Paris.", f"Parity mismatch: {content!r}"
        assert j["choices"][0]["finish_reason"] == "stop"
        assert j["usage"]["prompt_tokens"] > 0 and j["usage"]["completion_tokens"] > 0

        # 3b. Streaming SSE + include_usage + "default" model alias
        st, hdrs, chunks, saw_done = http_sse_req(args.port, "/v1/chat/completions", {
            "model": "default",
            "messages": [{"role": "user", "content": "What is the capital of France? Reply in one short sentence."}],
            "max_tokens": 32,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert st == 200 and "text/event-stream" in hdrs.get("content-type", ""), (st, hdrs)
        assert saw_done, "Missing data: [DONE]"
        assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
        streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        assert streamed.strip() == "The capital of France is Paris.", f"SSE parity mismatch: {streamed!r}"
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] > 0

        # 3c. Multi-turn chat (with <think>...</think> in history stripped)
        st, _, raw = http_req(args.port, "POST", "/v1/chat/completions", {
            "model": "*",
            "messages": [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "My favorite color is cerulean."},
                {"role": "assistant", "content": "<think>remember cerulean</think>\nGot it!"},
                {"role": "user", "content": "What is my favorite color? Reply in one word."},
            ],
            "max_tokens": 16,
            "temperature": 0.0,
        })
        assert st == 200, f"multi-turn failed: {st} {raw}"
        mt_txt = json.loads(raw)["choices"][0]["message"]["content"].strip()
        assert "cerulean" in mt_txt.lower(), f"Multi-turn context lost: {mt_txt!r}"

        # 3d. /v1/completions (raw prompt, non-streaming + stop sequence)
        st, _, raw = http_req(args.port, "POST", "/v1/completions", {
            "model": model_id,
            "prompt": "1, 2, 3, 4,",
            "max_tokens": 16,
            "stop": ["7"],
            "temperature": 0.0,
        })
        assert st == 200, f"/v1/completions failed: {st} {raw}"
        comp_j = json.loads(raw)
        assert comp_j["object"] == "text_completion"
        assert "7" not in comp_j["choices"][0]["text"], f"Stop sequence leaked: {comp_j}"

        # 3e. UTF-8 multi-byte token boundary streaming (emoji / Portuguese accents)
        st, _, chunks, saw_done = http_sse_req(args.port, "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "Responda em português com acentos e um emoji de foguete."}],
            "max_tokens": 24,
            "stream": True,
        })
        assert st == 200 and saw_done
        utf8_txt = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        assert len(utf8_txt) > 0

        # 3f. Seeded temperature + top_p sampling determinism
        samp_payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": "Name one planet."}],
            "max_tokens": 12,
            "temperature": 0.7,
            "top_p": 0.9,
            "seed": 12345,
        }
        st1, _, raw1 = http_req(args.port, "POST", "/v1/chat/completions", samp_payload)
        st2, _, raw2 = http_req(args.port, "POST", "/v1/chat/completions", samp_payload)
        assert st1 == 200 and st2 == 200
        t1 = json.loads(raw1)["choices"][0]["message"]["content"]
        t2 = json.loads(raw2)["choices"][0]["message"]["content"]
        assert t1 == t2 and len(t1) > 0, f"Seeded sampling mismatch: {t1!r} != {t2!r}"

        # 3g. chat_template_kwargs.enable_thinking = true
        st, _, raw = http_req(args.port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 24,
            "chat_template_kwargs": {"enable_thinking": True},
        })
        assert st == 200 and len(json.loads(raw)["choices"][0]["message"]["content"]) > 0
        print(f"  PASS: greedy parity, SSE+usage, multi-turn ({mt_txt!r}), /v1/completions, UTF-8 ({utf8_txt[:40]!r}), seeded sampling, thinking")

        # [4/5] Concurrency, 503 busy, and mid-stream client disconnect
        print(f"[4/5] Concurrency ({active_slots} slots), 503 overflow, and mid-stream disconnect...")
        # 4a. Parallel requests = min(active_slots, 4) or active_slots if small
        n_par = active_slots
        if n_par <= 6:
            # Launch n_par long streaming requests + 1 overflow request -> expect 503 + Retry-After: 1
            def long_req(idx):
                return http_sse_req(args.port, "/v1/chat/completions", {
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"Count slowly from 1 to 20 (req {idx})."}],
                    "max_tokens": 24,
                    "stream": True,
                })

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_par + 1) as ex:
                futs = [ex.submit(long_req, i) for i in range(n_par)]
                time.sleep(0.15)
                st_503, hdrs_503, raw_503 = http_req(args.port, "POST", "/v1/chat/completions", {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "overflow"}],
                    "max_tokens": 8,
                })
                results = [f.result() for f in futs]

            for st_i, _, ch_i, done_i in results:
                assert st_i == 200 and done_i and len(ch_i) > 1, f"Parallel req failed: {st_i} {done_i}"
            assert st_503 == 503 and hdrs_503.get("retry-after") == "1", f"Expected 503 Retry-After: 1, got {st_503} {hdrs_503} {raw_503}"
            print(f"  PASS: {n_par} parallel slots interleaved cleanly + slot {n_par+1} got 503 Retry-After: 1")
        else:
            # Test 4 parallel requests cleanly
            def par_req(idx):
                return http_sse_req(args.port, "/v1/chat/completions", {
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"What is {idx+1} + {idx+1}? Reply briefly."}],
                    "max_tokens": 16,
                    "stream": True,
                })
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(par_req, range(4)))
            for st_i, _, ch_i, done_i in results:
                assert st_i == 200 and done_i and len(ch_i) > 1
            print(f"  PASS: 4 parallel slots interleaved cleanly (active_slots={active_slots})")

        # 4b. Mid-stream client disconnect + immediate reuse
        s = socket.create_connection(("127.0.0.1", args.port), timeout=5.0)
        body = json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": "Write a very long story about a spaceship."}],
            "max_tokens": 128,
            "stream": True,
        }).encode("utf-8")
        s.sendall(
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
        )
        first_bytes = s.recv(512)
        assert b"200 OK" in first_bytes
        s.close()  # Abrupt mid-stream disconnect!
        time.sleep(0.1)

        # Immediately issue a fresh request and confirm server is healthy & slot reused
        st, _, raw = http_req(args.port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "What is the capital of France? Reply in one short sentence."}],
            "max_tokens": 20,
        })
        assert st == 200 and json.loads(raw)["choices"][0]["message"]["content"].strip() == "The capital of France is Paris."
        print("  PASS: mid-stream client disconnect reclaimed slot for immediate reuse")

        # [5/5] VRAM ceiling check
        if mon.available and mon.sample_count == 0:
            mon.sample_now()
        peak_proc_mib = max(peak_proc_mib, mon.query_pid_vram_mib(proc.pid))
        mon.stop()
        telemetry_sum = mon.summary(boost_state=boost_ctrl.state, tier=args.tier)
        gpu_peak_mib = (telemetry_sum or {}).get("peak_vram_mib") or 0
        print(
            f"[5/5] VRAM ceiling check (tier={args.tier}, reported={reported_vram} MiB, "
            f"proc_peak={peak_proc_mib} MiB, gpu_peak={gpu_peak_mib} MiB)..."
        )
        if args.tier == "cpu":
            assert reported_vram == 0 and peak_proc_mib == 0, (
                f"CPU tier must use 0 MiB VRAM, got reported={reported_vram} proc={peak_proc_mib}"
            )
            print("  PASS: CPU tier peak_vram = 0 MiB (lazy CUDA init verified)")
        else:
            assert reported_vram <= VRAM_CEILING_MIB, f"Reported VRAM {reported_vram} > {VRAM_CEILING_MIB}"
            if gpu_peak_mib > 0:
                assert gpu_peak_mib <= VRAM_CEILING_MIB, (
                    f"Total GPU VRAM {gpu_peak_mib} > {VRAM_CEILING_MIB}"
                )
            print(f"  PASS: peak_vram <= {VRAM_CEILING_MIB} MiB")

        if telemetry_sum:
            print(f"  [telemetry] {format_telemetry_line(telemetry_sum)}")
        check_post_run_boost_gate(
            telemetry_sum,
            require_boost=args.require_boost,
            tier=args.tier,
        )

        print("\nALL 5 VERIFICATION CONTRACTS PASSED!")
    finally:
        mon.stop()
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def run_bench_tier(
    args,
    tier: str,
    model_path: str,
    concurrencies: list[int],
    boost_ctrl: BoostController,
):
    model_id = os.path.basename(model_path)
    req_slots = max(concurrencies)
    cmd = [
        args.engine,
        model_path,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--tier", tier,
        "--slots", str(req_slots),
        "--ctx-size", str(args.ctx_size),
        "--threads", str(args.threads),
    ]
    if args.prefill_chunk is not None:
        cmd.extend(["--prefill-chunk", str(args.prefill_chunk)])
    print(f"\n[bench:{tier}] Launching: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    mon = GpuTelemetryMonitor()
    mon.start()

    ready_line = ""

    def drain_stderr():
        nonlocal ready_line
        for line in iter(proc.stderr.readline, b""):
            txt = line.decode("utf-8", errors="replace").rstrip()
            print(f"  [server:{tier}] {txt}")
            if txt.startswith("READY "):
                ready_line = txt

    err_thread = threading.Thread(target=drain_stderr, daemon=True)
    err_thread.start()

    rows = []
    try:
        wait_ready(args.port, proc, timeout_s=120.0)
        m_slots = re.search(r"slots=(\d+)", ready_line)
        active_slots = int(m_slots.group(1)) if m_slots else req_slots
        m_vram = re.search(r"vram_mib=(\d+)", ready_line)
        reported_vram = int(m_vram.group(1)) if m_vram else 0
        assert active_slots >= req_slots, (
            f"Tier {tier} allocated {active_slots} slots, need >= {req_slots}"
        )

        # Warmup all slots so lazy per-slot CUDA Graphs are captured before timing
        def warmup_one(idx: int):
            return http_sse_bench_req(args.port, "/v1/chat/completions", {
                "model": model_id,
                "messages": [{"role": "user", "content": f"Warmup slot {idx}. Reply briefly."}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            })

        with concurrent.futures.ThreadPoolExecutor(max_workers=req_slots) as ex:
            list(ex.map(warmup_one, range(req_slots)))

        # Section 9.3: Exact Greedy-Decode Parity across all slots 0..N-1 concurrently
        if tier == "hybrid" and req_slots > 1:
            def parity_req(_idx: int):
                return http_sse_bench_req(args.port, "/v1/chat/completions", {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "What is the capital of France? Reply in one short sentence."}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": True,
                })

            with concurrent.futures.ThreadPoolExecutor(max_workers=req_slots) as ex:
                p_res = list(ex.map(parity_req, range(req_slots)))
            p_texts = [r["text"].strip() for r in p_res]
            assert len(set(p_texts)) == 1 and p_texts[0] == "The capital of France is Paris.", (
                f"Hybrid multi-slot greedy parity mismatch across {req_slots} slots: {p_texts!r}"
            )
            print(f"  [bench:{tier}] PASS: exact Greedy-Decode Parity across all {req_slots} slots ({p_texts[0]!r})")

        bench_prompt = (
            "Explain how Linux virtual memory, multi-level page tables, "
            "and TLB caching work in modern x86-64 processors."
        )

        c1_decode_tps = None
        for conc in concurrencies:
            mon.reset_window()

            def one_req(idx: int):
                return http_sse_bench_req(args.port, "/v1/chat/completions", {
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"[{idx + 1}] {bench_prompt}"}],
                    "max_tokens": args.bench_max_tokens,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                })

            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                results = list(ex.map(one_req, range(conc)))

            mon.sample_now()
            proc_vram_mib = mon.query_pid_vram_mib(proc.pid)
            win_telemetry = mon.window_summary(boost_state=boost_ctrl.state, tier=tier)

            avg_ttft_ms = sum(r["ttft_ms"] for r in results) / len(results)
            t_dec_start = max(r["t_first_tok"] for r in results)
            steady_toks = sum(1 for r in results for t in r["chunk_times"] if t > t_dec_start)
            steady_wall_s = max(r["t_end"] for r in results) - t_dec_start
            agg_decode_tps = (steady_toks / steady_wall_s) if steady_wall_s > 0 else 0.0
            total_comp_toks = sum(r["completion_tokens"] for r in results)

            if tier == "cpu":
                assert reported_vram == 0 and proc_vram_mib == 0, (
                    f"CPU tier must use 0 MiB VRAM, got reported={reported_vram} proc={proc_vram_mib}"
                )
                peak_vram_mib = 0
            else:
                win_peak_vram = (win_telemetry or {}).get("peak_vram_mib") or 0
                peak_vram_mib = win_peak_vram or reported_vram
                assert reported_vram <= VRAM_CEILING_MIB, (
                    f"Reported VRAM {reported_vram} > {VRAM_CEILING_MIB}"
                )
                assert peak_vram_mib <= VRAM_CEILING_MIB, (
                    f"Peak VRAM {peak_vram_mib} > {VRAM_CEILING_MIB}"
                )

            row = {
                "tier": tier,
                "model": model_id,
                "concurrency": conc,
                "ttft_ms": round(avg_ttft_ms, 2),
                "agg_decode_tps": round(agg_decode_tps, 2),
                "peak_vram_mib": peak_vram_mib,
                "reported_vram_mib": reported_vram,
                "completion_tokens": total_comp_toks,
                "boost": boost_ctrl.status_dict(),
                "telemetry": win_telemetry,
            }
            rows.append(row)
            print(
                f"  [bench:{tier}] c={conc}: TTFT={row['ttft_ms']:.2f} ms, "
                f"agg_decode={row['agg_decode_tps']:.2f} tok/s ({total_comp_toks} toks), "
                f"peak_vram={row['peak_vram_mib']} MiB | {format_telemetry_line(win_telemetry)}"
            )
            if tier == "hybrid":
                if conc == 1:
                    c1_decode_tps = agg_decode_tps
                elif conc >= 4:
                    assert avg_ttft_ms <= 4800.0, (
                        f"Section 9.3 hybrid c={conc} TTFT {avg_ttft_ms:.2f} ms > 4800 ms"
                    )
                    if c1_decode_tps is not None:
                        assert agg_decode_tps >= 0.90 * c1_decode_tps, (
                            f"Section 9.3 hybrid c={conc} agg_decode {agg_decode_tps:.2f} tok/s "
                            f"< 90% of c=1 ({c1_decode_tps:.2f} tok/s)"
                        )
    finally:
        mon.stop()
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
    return rows


def run_bench(args, boost_ctrl: BoostController):
    check_binary_audit(args.engine)
    if args.bench_tiers:
        tiers = [t.strip() for t in args.bench_tiers.split(",") if t.strip()]
    elif args.tier:
        tiers = [args.tier]
    else:
        tiers = ["gpu", "cpu", "hybrid"]

    concurrencies = [int(x.strip()) for x in args.bench_concurrency.split(",") if x.strip()]
    all_rows = []
    for tier in tiers:
        if args.model and len(tiers) == 1:
            model_path = args.model
        else:
            model_path = QWEN36_MOE_MODEL if tier == "hybrid" else DEFAULT_MODEL
        all_rows.extend(run_bench_tier(args, tier, model_path, concurrencies, boost_ctrl))

    print("\n## Multi-Slot Serving Benchmark Results\n")
    print("| Tier | Model | Concurrency | TTFT (ms) | Aggregate Decode (tok/s) | Peak VRAM (MiB) |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in all_rows:
        print(
            f"| `{r['tier']}` | `{r['model']}` | {r['concurrency']} | "
            f"{r['ttft_ms']:.2f} | {r['agg_decode_tps']:.2f} | {r['peak_vram_mib']} |"
        )

    if args.bench_json:
        out_path = Path(args.bench_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved benchmark JSON to {args.bench_json}")

    for r in all_rows:
        check_post_run_boost_gate(
            r.get("telemetry"),
            require_boost=args.require_boost,
            tier=r["tier"],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", default="build/engine_serve")
    p.add_argument("--model", default=None)
    p.add_argument("--tier", default=None, choices=["auto", "cpu", "gpu", "hybrid"])
    p.add_argument("--slots", default="2")
    p.add_argument("--ctx-size", type=int, default=4096)
    p.add_argument("--prefill-chunk", type=int, default=None)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--bench", action="store_true", help="Run multi-slot latency/throughput/VRAM benchmark")
    p.add_argument("--bench-tiers", default=None, help="Comma-separated tiers for --bench (default: gpu,cpu,hybrid)")
    p.add_argument("--bench-concurrency", default="1,2,4", help="Comma-separated concurrency levels (default: 1,2,4)")
    p.add_argument("--bench-max-tokens", type=int, default=64, help="Max tokens per request in --bench")
    p.add_argument("--bench-json", default=None, help="Optional JSON output path for --bench results")
    add_boost_args(p)
    args = p.parse_args()

    try:
        boost_ctrl = BoostController(llm_boost_dir=args.llm_boost_dir)
    except BoostError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    with boost_ctrl:
        try:
            boost_status = boost_ctrl.prepare(boost=args.boost, require_boost=args.require_boost)
            print(
                f"[boost] state={boost_status['state']} reason={boost_status['reason']} "
                f"we_activated={boost_status['we_activated']} companion_found={boost_status['companion_found']}"
            )
            if args.bench:
                run_bench(args, boost_ctrl)
            else:
                if args.tier is None:
                    args.tier = "gpu"
                if args.model is None:
                    args.model = QWEN36_MOE_MODEL if args.tier == "hybrid" else DEFAULT_MODEL
                run_suite(args, boost_ctrl)
        except BoostError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
