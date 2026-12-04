"""Raw x86-64 HTTP/1.1, JSON parser, UTF-8/JSON escaper, SSE writer, and Linux epoll networking for engine_serve."""

import struct
from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    XMM0, XMM1, XMM2, XMM3,
    mem, rip,
)

# Linux x86-64 syscall numbers
SYS_CLOSE = 3
SYS_SOCKET = 41
SYS_SENDTO = 44
SYS_RECVFROM = 45
SYS_BIND = 49
SYS_LISTEN = 50
SYS_SETSOCKOPT = 54
SYS_EPOLL_WAIT = 232
SYS_EPOLL_CTL = 233
SYS_ACCEPT4 = 288
SYS_EPOLL_CREATE1 = 291

# Linux socket / epoll constants
AF_INET = 2
SOCK_STREAM = 1
SOCK_NONBLOCK = 0x800
SOCK_CLOEXEC = 0x80000
SOL_SOCKET = 1
SO_REUSEADDR = 2
IPPROTO_TCP = 6
TCP_NODELAY = 1
MSG_NOSIGNAL = 0x4000
EPOLLIN = 1
EPOLLOUT = 4
EPOLLERR = 8
EPOLLHUP = 16
EPOLLRDHUP = 0x2000
EPOLL_CTL_ADD = 1
EPOLL_CTL_DEL = 2
EPOLL_CTL_MOD = 3
EPOLL_CLOEXEC = 0x80000

EAGAIN = 11
BACKPRESSURE_TIMEOUT_NS = 10_000_000_000  # 10 seconds

MAX_SLOTS = 16
MAX_CONNS = 32
MAX_BODY_BYTES = 4 * 1024 * 1024  # 4 MiB
CONN_RECV_CAP = MAX_BODY_BYTES + 16384
SLOT_SEND_CAP = 1024 * 1024       # 1 MiB demand-paged send buffer per slot
SLOT_TEXT_CAP = 256 * 1024        # 256 KiB demand-paged decoded text buffer per slot
REQ_ARENA_CAP = 4 * 1024 * 1024 + 65536
MAX_MESSAGES = 64
MAX_STOPS = 4
MAX_STOP_LEN = 56

# Connection states
CONN_FREE = 0
CONN_READING = 1
CONN_ACTIVE_SLOT = 2

# Connection struct offsets (stride = 128)
CONN_STRIDE = 128
C_STATE = 0
C_FD = 8
C_RECV_BUF = 16
C_RECV_LEN = 24
C_HDR_END = 32
C_CONTENT_LEN = 40
C_SLOT_IDX = 48
C_METHOD = 56
C_PATH_ID = 64

# Method IDs
METH_OTHER = 0
METH_GET = 1
METH_POST = 2
METH_OPTIONS = 3

# Path IDs
PATH_OTHER = 0
PATH_HEALTH = 1
PATH_MODELS = 2
PATH_CHAT = 3
PATH_COMP = 4

# Slot states
SLOT_FREE = 0
SLOT_PREFILL = 1
SLOT_DECODE = 2
SLOT_DRAINING = 3
SLOT_DISCONNECTED = 4

# Slot struct offsets (stride = 512)
SLOT_STRIDE = 512
S_STATE = 0
S_CONN_IDX = 8
S_FD = 16
S_IS_CHAT = 24
S_IS_STREAM = 32
S_INC_USAGE = 40
S_THINK = 48
S_MAX_TOKS = 56
S_TEMP = 64
S_TOP_P = 72
S_SEED = 80
S_PROMPT_PTR = 88
S_PROMPT_LEN = 96
S_POS = 104
S_GEN_CNT = 112
S_NEXT_TOK = 120
S_FINISH_REASON = 128
S_ROLE_SENT = 136
S_REQ_ID = 144
S_UTF8_LEN = 152
S_UTF8_BUF = 160
S_SEND_BUF = 168
S_SEND_HEAD = 176
S_SEND_TAIL = 184
S_EAGAIN_NS = 192
S_EPOLL_OUT = 200
S_TEXT_BUF = 208
S_TEXT_LEN = 216
S_TEXT_EMITTED = 224
S_N_STOPS = 232
S_MAX_STOP_LEN = 240
S_STOP_LENS = 248   # 4 * 8 = 32 bytes
S_STOP_BUFS = 280   # 4 * 56 = 224 bytes (ends at 504 <= 512)

LISTEN_EP_DATA = 0xFFFF


def alloc_serve_http_state(st):
    """Allocate RW state for networking, connections, slots, and request parsing."""
    st.alloc("srv_listen_fd", 8)
    st.alloc("srv_epfd", 8)
    st.alloc("srv_model_ready", 8)
    st.alloc("srv_loader_done", 8)
    st.alloc("srv_req_seq", 8)
    st.alloc("srv_sockaddr", 16, align=8)
    st.alloc("srv_one", 4, align=4)
    st.alloc("srv_ev_tmp", 16, align=8)
    st.alloc("srv_events", 16 * 12 + 16, align=8)

    # Model identity strings (derived from argv model path + GGUF general.name)
    st.alloc("srv_model_id_ptr", 8)     # basename (e.g. "Qwen3-0.6B-Q8_0.gguf")
    st.alloc("srv_model_id_len", 8)
    st.alloc("srv_model_stem_len", 8)   # basename without ".gguf"

    # Connection table & slot table
    st.alloc("srv_conns", MAX_CONNS * CONN_STRIDE, align=64)
    st.alloc("srv_slots", MAX_SLOTS * SLOT_STRIDE, align=64)
    st.alloc("srv_active_slots", 8)     # number of slots configured (1..MAX_SLOTS)

    # Single-threaded request parsing scratch (allocated via mmap at startup)
    st.alloc("req_str_arena", 8)
    st.alloc("req_str_cursor", 8)
    st.alloc("req_model_buf", 256, align=16)
    st.alloc("req_model_len", 8)
    st.alloc("req_has_model", 8)
    st.alloc("req_has_messages", 8)
    st.alloc("req_has_prompt", 8)
    st.alloc("req_prompt_ptr", 8)
    st.alloc("req_prompt_len", 8)
    st.alloc("req_n_msgs", 8)
    # Message descriptors: MAX_MESSAGES * 32 bytes {role_ptr, role_len, content_ptr, content_len}
    st.alloc("req_msgs", MAX_MESSAGES * 32, align=64)
    # Scratch buffer for building HTTP responses / SSE frames (64 KiB via mmap)
    st.alloc("srv_resp_buf", 8)


def emit_serve_http(a: Assembler, ro):
    """Emit HTTP/1.1 parser, JSON parser, chat framer, UTF-8/JSON escaper, SSE/JSON writers, and socket helpers."""

    # Common HTTP response templates & fragments
    ro.add_cstr(
        "http_204_options",
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n",
    )
    ro.add_cstr(
        "http_200_health",
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: 15\r\n"
        "Connection: close\r\n\r\n"
        '{"status":"ok"}',
    )
    ro.add_cstr(
        "http_503_loading",
        "HTTP/1.1 503 Service Unavailable\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Retry-After: 1\r\n"
        "Content-Length: 74\r\n"
        "Connection: close\r\n\r\n"
        '{"error":{"message":"loading","type":"server_error","param":null,"code":null}}',
    )
    ro.add_cstr(
        "http_503_busy",
        "HTTP/1.1 503 Service Unavailable\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Retry-After: 1\r\n"
        "Content-Length: 82\r\n"
        "Connection: close\r\n\r\n"
        '{"error":{"message":"all slots busy","type":"server_error","param":null,"code":null}}',
    )
    ro.add_cstr(
        "http_400_bad_json",
        "HTTP/1.1 400 Bad Request\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: 92\r\n"
        "Connection: close\r\n\r\n"
        '{"error":{"message":"invalid request","type":"invalid_request_error","param":null,"code":null}}',
    )
    ro.add_cstr(
        "http_400_ctx",
        "HTTP/1.1 400 Bad Request\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: 100\r\n"
        "Connection: close\r\n\r\n"
        '{"error":{"message":"context length exceeded","type":"context_length_exceeded","param":null,"code":null}}',
    )
    ro.add_cstr(
        "http_404_model",
        "HTTP/1.1 404 Not Found\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: 85\r\n"
        "Connection: close\r\n\r\n"
        '{"error":{"message":"model not found","type":"model_not_found","param":null,"code":null}}',
    )
    ro.add_cstr(
        "http_404_path",
        "HTTP/1.1 404 Not Found\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: 89\r\n"
        "Connection: close\r\n\r\n"
        '{"error":{"message":"endpoint not found","type":"invalid_request_error","param":null,"code":null}}',
    )
    ro.add_cstr(
        "http_413_large",
        "HTTP/1.1 413 Payload Too Large\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: 90\r\n"
        "Connection: close\r\n\r\n"
        '{"error":{"message":"payload too large","type":"payload_too_large","param":null,"code":null}}',
    )
    ro.add_cstr(
        "http_200_json_hdr1",
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: ",
    )
    ro.add_cstr("http_hdr_close_end", "\r\nConnection: close\r\n\r\n")
    ro.add_cstr(
        "http_200_sse_hdr",
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
    )

    # Fix exact Content-Length for static JSON error responses dynamically?
    # Let's verify lengths in Python and emit exact headers!
    def add_static_http(label, status_line, body, extra_hdr=""):
        hdr = (
            f"HTTP/1.1 {status_line}\r\n"
            f"Content-Type: application/json\r\n"
            f"Access-Control-Allow-Origin: *\r\n"
            f"{extra_hdr}"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
            f"{body}"
        )
        ro.add_cstr(label, hdr)
        return len(hdr)

    len_health = add_static_http("resp_200_health", "200 OK", '{"status":"ok"}')
    len_503_load = add_static_http(
        "resp_503_loading", "503 Service Unavailable",
        '{"error":{"message":"model loading","type":"server_error","param":null,"code":null}}',
        "Retry-After: 1\r\n",
    )
    len_503_busy = add_static_http(
        "resp_503_busy", "503 Service Unavailable",
        '{"error":{"message":"all slots busy","type":"server_error","param":null,"code":null}}',
        "Retry-After: 1\r\n",
    )
    len_400_json = add_static_http(
        "resp_400_json", "400 Bad Request",
        '{"error":{"message":"invalid request","type":"invalid_request_error","param":null,"code":null}}',
    )
    len_400_ctx = add_static_http(
        "resp_400_ctx", "400 Bad Request",
        '{"error":{"message":"context length exceeded","type":"context_length_exceeded","param":null,"code":null}}',
    )
    len_404_model = add_static_http(
        "resp_404_model", "404 Not Found",
        '{"error":{"message":"model not found","type":"model_not_found","param":null,"code":null}}',
    )
    len_404_path = add_static_http(
        "resp_404_path", "404 Not Found",
        '{"error":{"message":"not found","type":"invalid_request_error","param":null,"code":null}}',
    )
    len_413_large = add_static_http(
        "resp_413_large", "413 Payload Too Large",
        '{"error":{"message":"payload too large","type":"payload_too_large","param":null,"code":null}}',
    )
    len_204_opt = len(
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n"
    )

    # Store lengths in Python dict for helper emitters
    static_lens = {
        "resp_200_health": len_health,
        "resp_503_loading": len_503_load,
        "resp_503_busy": len_503_busy,
        "resp_400_json": len_400_json,
        "resp_400_ctx": len_400_ctx,
        "resp_404_model": len_404_model,
        "resp_404_path": len_404_path,
        "resp_413_large": len_413_large,
        "http_204_options": len_204_opt,
    }

    # Path & header strings
    ro.add_cstr("s_path_health", "/health")
    ro.add_cstr("s_path_models", "/v1/models")
    ro.add_cstr("s_path_chat", "/v1/chat/completions")
    ro.add_cstr("s_path_comp", "/v1/completions")
    ro.add_cstr("s_hdr_cl", "content-length:")

    # JSON keys & literals
    ro.add_cstr("jk_model", "model")
    ro.add_cstr("jk_messages", "messages")
    ro.add_cstr("jk_role", "role")
    ro.add_cstr("jk_content", "content")
    ro.add_cstr("jk_prompt", "prompt")
    ro.add_cstr("jk_stream", "stream")
    ro.add_cstr("jk_stream_opts", "stream_options")
    ro.add_cstr("jk_inc_usage", "include_usage")
    ro.add_cstr("jk_max_tokens", "max_tokens")
    ro.add_cstr("jk_max_comp_tokens", "max_completion_tokens")
    ro.add_cstr("jk_temperature", "temperature")
    ro.add_cstr("jk_top_p", "top_p")
    ro.add_cstr("jk_seed", "seed")
    ro.add_cstr("jk_stop", "stop")
    ro.add_cstr("jk_chat_kwargs", "chat_template_kwargs")
    ro.add_cstr("jk_enable_think", "enable_thinking")
    ro.add_cstr("jk_default", "default")
    ro.add_cstr("jk_star", "*")
    ro.add_cstr("jk_assistant", "assistant")
    ro.add_cstr("jk_think_open", "<think>")
    ro.add_cstr("jk_think_close", "</think>")
    ro.add_cstr("jk_gguf_ext", ".gguf")
    ro.add_bytes("ro_hex_digits", b"0123456789abcdef", align=16)

    # OpenAI JSON response fragments
    ro.add_cstr("js_models_pre", '{"object":"list","data":[{"id":"')
    ro.add_cstr("js_models_post", '","object":"model","created":0,"owned_by":"local"}]}')

    ro.add_cstr("js_chat_pre1", '{"id":"chatcmpl-')
    ro.add_cstr("js_chat_pre2", '","object":"chat.completion","created":0,"model":"')
    ro.add_cstr("js_chat_pre3", '","choices":[{"index":0,"message":{"role":"assistant","content":"')
    ro.add_cstr("js_chat_fin_stop", '"},"finish_reason":"stop"}],"usage":{"prompt_tokens":')
    ro.add_cstr("js_chat_fin_len", '"},"finish_reason":"length"}],"usage":{"prompt_tokens":')

    ro.add_cstr("js_comp_pre1", '{"id":"cmpl-')
    ro.add_cstr("js_comp_pre2", '","object":"text_completion","created":0,"model":"')
    ro.add_cstr("js_comp_pre3", '","choices":[{"index":0,"text":"')
    ro.add_cstr("js_comp_fin_stop", '","finish_reason":"stop"}],"usage":{"prompt_tokens":')
    ro.add_cstr("js_comp_fin_len", '","finish_reason":"length"}],"usage":{"prompt_tokens":')

    ro.add_cstr("js_usage_ct", ',"completion_tokens":')
    ro.add_cstr("js_usage_tt", ',"total_tokens":')
    ro.add_cstr("js_usage_end", "}}")

    # SSE fragments
    ro.add_cstr("sse_chat_pre1", 'data: {"id":"chatcmpl-')
    ro.add_cstr("sse_chat_pre2", '","object":"chat.completion.chunk","created":0,"model":"')
    ro.add_cstr("sse_chat_role", '","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n')
    ro.add_cstr("sse_chat_delta1", '","choices":[{"index":0,"delta":{"content":"')
    ro.add_cstr("sse_chat_delta2", '"},"finish_reason":null}]}\n\n')
    ro.add_cstr("sse_chat_fin_stop", '","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n')
    ro.add_cstr("sse_chat_fin_len", '","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n')

    ro.add_cstr("sse_comp_pre1", 'data: {"id":"cmpl-')
    ro.add_cstr("sse_comp_pre2", '","object":"text_completion","created":0,"model":"')
    ro.add_cstr("sse_comp_delta1", '","choices":[{"index":0,"text":"')
    ro.add_cstr("sse_comp_delta2", '","finish_reason":null}]}\n\n')
    ro.add_cstr("sse_comp_fin_stop", '","choices":[{"index":0,"text":"","finish_reason":"stop"}]}\n\n')
    ro.add_cstr("sse_comp_fin_len", '","choices":[{"index":0,"text":"","finish_reason":"length"}]}\n\n')

    ro.add_cstr("sse_usage_pre", '","choices":[],"usage":{"prompt_tokens":')
    ro.add_cstr("sse_usage_end", "}}\n\n")
    ro.add_cstr("sse_done", "data: [DONE]\n\n")

    # =========================================================================
    # Low-level helper: fn_memcpy(rdi=dst, rsi=src, rdx=len) -> rax (dst+len)
    # =========================================================================
    a.label("fn_memcpy")
    a.xor_r32_r32(RCX, RCX)
    a.label(".mc_l")
    a.cmp_r64_r64(RCX, RDX)
    a.jae(".mc_d")
    a.movzx_r64_mem8(RAX, mem(RSI, 0, RCX, 1))
    a.mov_mem_r8(mem(RDI, 0, RCX, 1), RAX)
    a.inc_r64(RCX)
    a.jmp(".mc_l")
    a.label(".mc_d")
    a.lea(RAX, mem(RDI, 0, RDX, 1))
    a.ret()

    # =========================================================================
    # fn_append_json_escaped(rdi=dst, rsi=src, rdx=len) -> rax (new dst)
    # =========================================================================
    a.label("fn_append_json_escaped")
    a.push(RBX)
    a.mov_r64_r64(RAX, RDI)   # dst
    a.xor_r32_r32(RCX, RCX)   # i = 0
    a.lea(R8, rip("ro_hex_digits"))
    a.label(".je_loop")
    a.cmp_r64_r64(RCX, RDX)
    a.jae(".je_done")
    a.movzx_r64_mem8(R9, mem(RSI, 0, RCX, 1))
    a.cmp_r32_imm(R9, ord('"'))
    a.je(".je_quote")
    a.cmp_r32_imm(R9, ord("\\"))
    a.je(".je_bslash")
    a.cmp_r32_imm(R9, 0x0A)
    a.je(".je_nl")
    a.cmp_r32_imm(R9, 0x0D)
    a.je(".je_cr")
    a.cmp_r32_imm(R9, 0x09)
    a.je(".je_tab")
    a.cmp_r32_imm(R9, 0x20)
    a.jb(".je_ctrl")
    a.mov_mem_r8(mem(RAX), R9)
    a.inc_r64(RAX)
    a.jmp(".je_next")

    a.label(".je_quote")
    a.mov_mem8_imm8(mem(RAX, 0), ord("\\"))
    a.mov_mem8_imm8(mem(RAX, 1), ord('"'))
    a.add_r64_imm(RAX, 2)
    a.jmp(".je_next")

    a.label(".je_bslash")
    a.mov_mem8_imm8(mem(RAX, 0), ord("\\"))
    a.mov_mem8_imm8(mem(RAX, 1), ord("\\"))
    a.add_r64_imm(RAX, 2)
    a.jmp(".je_next")

    a.label(".je_nl")
    a.mov_mem8_imm8(mem(RAX, 0), ord("\\"))
    a.mov_mem8_imm8(mem(RAX, 1), ord("n"))
    a.add_r64_imm(RAX, 2)
    a.jmp(".je_next")

    a.label(".je_cr")
    a.mov_mem8_imm8(mem(RAX, 0), ord("\\"))
    a.mov_mem8_imm8(mem(RAX, 1), ord("r"))
    a.add_r64_imm(RAX, 2)
    a.jmp(".je_next")

    a.label(".je_tab")
    a.mov_mem8_imm8(mem(RAX, 0), ord("\\"))
    a.mov_mem8_imm8(mem(RAX, 1), ord("t"))
    a.add_r64_imm(RAX, 2)
    a.jmp(".je_next")

    a.label(".je_ctrl")
    a.mov_mem8_imm8(mem(RAX, 0), ord("\\"))
    a.mov_mem8_imm8(mem(RAX, 1), ord("u"))
    a.mov_mem8_imm8(mem(RAX, 2), ord("0"))
    a.mov_mem8_imm8(mem(RAX, 3), ord("0"))
    a.mov_r64_r64(R10, R9)
    a.shr_r64_imm(R10, 4)
    a.and_r64_imm(R10, 0xF)
    a.movzx_r64_mem8(RBX, mem(R8, 0, R10, 1))
    a.mov_mem_r8(mem(RAX, 4), RBX)
    a.and_r64_imm(R9, 0xF)
    a.movzx_r64_mem8(RBX, mem(R8, 0, R9, 1))
    a.mov_mem_r8(mem(RAX, 5), RBX)
    a.add_r64_imm(RAX, 6)

    a.label(".je_next")
    a.inc_r64(RCX)
    a.jmp(".je_loop")

    a.label(".je_done")
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_send_raw_fd(rdi=fd, rsi=buf, rdx=len) -> rax (bytes sent or -errno)
    # =========================================================================
    a.label("fn_send_raw_fd")
    a.mov_r32_imm32(R10, MSG_NOSIGNAL)
    a.xor_r32_r32(R8, R8)
    a.xor_r32_r32(R9, R9)
    a.mov_r32_imm32(RAX, SYS_SENDTO)
    a.syscall()
    a.ret()

    # =========================================================================
    # fn_send_static_and_close(rdi=conn_ptr, rsi=buf, rdx=len)
    # Sends a small static HTTP response, deletes fd from epoll, closes fd, frees conn.
    # =========================================================================
    a.label("fn_send_static_and_close")
    a.push(RBX)
    a.mov_r64_r64(RBX, RDI)
    a.mov_r64_mem(RDI, mem(RBX, C_FD))
    a.call("fn_send_raw_fd")
    a.mov_r64_r64(RDI, RBX)
    a.call("fn_close_conn")
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_close_conn(rdi=conn_ptr)
    # =========================================================================
    a.label("fn_close_conn")
    a.push(RBX)
    a.mov_r64_r64(RBX, RDI)
    a.mov_r64_mem(R8, mem(RBX, C_FD))
    a.cmp_r64_imm(R8, 0)
    a.jl(".cc_done")
    # epoll_ctl(epfd, EPOLL_CTL_DEL, fd, NULL)
    a.mov_r64_mem(RDI, rip("srv_epfd"))
    a.mov_r32_imm32(RSI, EPOLL_CTL_DEL)
    a.mov_r64_r64(RDX, R8)
    a.xor_r32_r32(R10, R10)
    a.mov_r32_imm32(RAX, SYS_EPOLL_CTL)
    a.syscall()
    # close(fd)
    a.mov_r64_mem(RDI, mem(RBX, C_FD))
    a.mov_r32_imm32(RAX, SYS_CLOSE)
    a.syscall()
    a.mov_mem64_imm32(mem(RBX, C_FD), -1)
    a.label(".cc_done")
    a.mov_mem64_imm32(mem(RBX, C_STATE), CONN_FREE)
    a.mov_mem64_imm32(mem(RBX, C_RECV_LEN), 0)
    a.mov_mem64_imm32(mem(RBX, C_HDR_END), 0)
    a.mov_mem64_imm32(mem(RBX, C_CONTENT_LEN), 0)
    a.mov_mem64_imm32(mem(RBX, C_SLOT_IDX), -1)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_slot_queue_bytes(rdi=slot_ptr, rsi=src, rdx=len)
    # Appends bytes to slot.send_buf (compacting head if needed).
    # =========================================================================
    a.label("fn_slot_queue_bytes")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.mov_r64_r64(RBX, RDI)
    a.mov_r64_r64(R12, RSI)
    a.mov_r64_r64(R13, RDX)
    a.test_r64_r64(R13, R13)
    a.jz(".sq_done")

    a.mov_r64_mem(RAX, mem(RBX, S_SEND_TAIL))
    a.add_r64_r64(RAX, R13)
    a.cmp_r64_imm(RAX, SLOT_SEND_CAP)
    a.jbe(".sq_copy")
    # Compact send_buf if head > 0
    a.mov_r64_mem(RCX, mem(RBX, S_SEND_HEAD))
    a.test_r64_r64(RCX, RCX)
    a.jz(".sq_drop")
    a.mov_r64_mem(RDX, mem(RBX, S_SEND_TAIL))
    a.sub_r64_r64(RDX, RCX)  # rem = tail - head
    a.mov_r64_mem(RDI, mem(RBX, S_SEND_BUF))
    a.lea(RSI, mem(RDI, 0, RCX, 1))
    a.push(RDX)
    a.call("fn_memcpy")
    a.pop(RDX)
    a.mov_mem64_imm32(mem(RBX, S_SEND_HEAD), 0)
    a.mov_mem_r64(mem(RBX, S_SEND_TAIL), RDX)
    a.lea(RAX, mem(RDX, 0, R13, 1))
    a.cmp_r64_imm(RAX, SLOT_SEND_CAP)
    a.ja(".sq_drop")

    a.label(".sq_copy")
    a.mov_r64_mem(RDI, mem(RBX, S_SEND_BUF))
    a.mov_r64_mem(RAX, mem(RBX, S_SEND_TAIL))
    a.lea(RDI, mem(RDI, 0, RAX, 1))
    a.mov_r64_r64(RSI, R12)
    a.mov_r64_r64(RDX, R13)
    a.call("fn_memcpy")
    a.mov_r64_mem(RAX, mem(RBX, S_SEND_TAIL))
    a.add_r64_r64(RAX, R13)
    a.mov_mem_r64(mem(RBX, S_SEND_TAIL), RAX)
    a.jmp(".sq_done")

    a.label(".sq_drop")
    a.mov_mem64_imm32(mem(RBX, S_STATE), SLOT_DISCONNECTED)

    a.label(".sq_done")
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_slot_flush_send(rdi=slot_ptr)
    # Non-blocking sendto(..., MSG_NOSIGNAL) with EPOLLOUT + 10s backpressure timeout.
    # =========================================================================
    a.label("fn_slot_flush_send")
    a.push(RBX)
    a.push(R12)
    a.sub_r64_imm(RSP, 8)
    a.mov_r64_r64(RBX, RDI)

    a.label(".sfs_loop")
    a.mov_r64_mem(R12, mem(RBX, S_SEND_HEAD))
    a.mov_r64_mem(RDX, mem(RBX, S_SEND_TAIL))
    a.sub_r64_r64(RDX, R12)
    a.jle(".sfs_empty")

    a.mov_r64_mem(RDI, mem(RBX, S_FD))
    a.mov_r64_mem(RSI, mem(RBX, S_SEND_BUF))
    a.lea(RSI, mem(RSI, 0, R12, 1))
    a.call("fn_send_raw_fd")
    a.cmp_r64_imm(RAX, 0)
    a.jg(".sfs_sent")
    a.cmp_r64_imm(RAX, -EAGAIN)
    a.je(".sfs_eagain")
    # EPIPE / ECONNRESET / other fatal error -> disconnect
    a.mov_mem64_imm32(mem(RBX, S_STATE), SLOT_DISCONNECTED)
    a.jmp(".sfs_done")

    a.label(".sfs_sent")
    a.add_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(RBX, S_SEND_HEAD), R12)
    a.mov_mem64_imm32(mem(RBX, S_EAGAIN_NS), 0)
    a.jmp(".sfs_loop")

    a.label(".sfs_eagain")
    # Record timestamp if first EAGAIN; drop if > 10s elapsed
    a.call("fn_now_ns")
    a.mov_r64_mem(RCX, mem(RBX, S_EAGAIN_NS))
    a.test_r64_r64(RCX, RCX)
    a.jnz(".sfs_chk_to")
    a.mov_mem_r64(mem(RBX, S_EAGAIN_NS), RAX)
    a.jmp(".sfs_arm_out")

    a.label(".sfs_chk_to")
    a.sub_r64_r64(RAX, RCX)
    a.mov_r64_imm64(RCX, BACKPRESSURE_TIMEOUT_NS)
    a.cmp_r64_r64(RAX, RCX)
    a.jb(".sfs_arm_out")
    a.mov_mem64_imm32(mem(RBX, S_STATE), SLOT_DISCONNECTED)
    a.jmp(".sfs_done")

    a.label(".sfs_arm_out")
    a.cmp_mem64_imm(mem(RBX, S_EPOLL_OUT), 0)
    a.jne(".sfs_done")
    a.mov_mem64_imm32(mem(RBX, S_EPOLL_OUT), 1)
    a.lea(R10, rip("srv_ev_tmp"))
    a.mov_mem32_imm32(mem(R10, 0), EPOLLIN | EPOLLRDHUP | EPOLLOUT)
    a.mov_r64_mem(RAX, mem(RBX, S_CONN_IDX))
    a.mov_mem_r64(mem(R10, 4), RAX)
    a.mov_r64_mem(RDI, rip("srv_epfd"))
    a.mov_r32_imm32(RSI, EPOLL_CTL_MOD)
    a.mov_r64_mem(RDX, mem(RBX, S_FD))
    a.mov_r32_imm32(RAX, SYS_EPOLL_CTL)
    a.syscall()
    a.jmp(".sfs_done")

    a.label(".sfs_empty")
    a.mov_mem64_imm32(mem(RBX, S_SEND_HEAD), 0)
    a.mov_mem64_imm32(mem(RBX, S_SEND_TAIL), 0)
    a.mov_mem64_imm32(mem(RBX, S_EAGAIN_NS), 0)
    a.cmp_mem64_imm(mem(RBX, S_EPOLL_OUT), 0)
    a.je(".sfs_done")
    a.mov_mem64_imm32(mem(RBX, S_EPOLL_OUT), 0)
    a.lea(R10, rip("srv_ev_tmp"))
    a.mov_mem32_imm32(mem(R10, 0), EPOLLIN | EPOLLRDHUP)
    a.mov_r64_mem(RAX, mem(RBX, S_CONN_IDX))
    a.mov_mem_r64(mem(R10, 4), RAX)
    a.mov_r64_mem(RDI, rip("srv_epfd"))
    a.mov_r32_imm32(RSI, EPOLL_CTL_MOD)
    a.mov_r64_mem(RDX, mem(RBX, S_FD))
    a.mov_r32_imm32(RAX, SYS_EPOLL_CTL)
    a.syscall()

    a.label(".sfs_done")
    a.add_r64_imm(RSP, 8)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_init_model_id()
    # Sets srv_model_id_ptr / srv_model_id_len (basename of cfg_model_path) and stem len.
    # =========================================================================
    a.label("fn_init_model_id")
    a.mov_r64_mem(RDI, rip("cfg_model_path"))
    a.mov_r64_r64(R8, RDI)   # last_start = path
    a.xor_r32_r32(RCX, RCX)
    a.label(".imid_scan")
    a.movzx_r64_mem8(RAX, mem(RDI, 0, RCX, 1))
    a.test_r32_r32(RAX, RAX)
    a.jz(".imid_found")
    a.cmp_r32_imm(RAX, ord("/"))
    a.jne(".imid_nx")
    a.lea(R8, mem(RDI, 1, RCX, 1))
    a.label(".imid_nx")
    a.inc_r64(RCX)
    a.jmp(".imid_scan")
    a.label(".imid_found")
    a.mov_mem_r64(rip("srv_model_id_ptr"), R8)
    a.mov_r64_r64(RDI, R8)
    a.call("fn_strlen")
    a.mov_mem_r64(rip("srv_model_id_len"), RAX)
    a.mov_mem_r64(rip("srv_model_stem_len"), RAX)
    # Check if ends with ".gguf"
    a.cmp_r64_imm(RAX, 5)
    a.jbe(".imid_ret")
    a.sub_r64_imm(RAX, 5)
    a.mov_r64_mem(RDI, rip("srv_model_id_ptr"))
    a.add_r64_r64(RDI, RAX)
    a.mov_r32_imm32(RSI, 5)
    a.lea(RDX, rip("jk_gguf_ext"))
    a.mov_r32_imm32(RCX, 5)
    a.push(RAX)
    a.call("fn_memeq")
    a.pop(RCX)
    a.test_r32_r32(RAX, RAX)
    a.jz(".imid_ret")
    a.mov_mem_r64(rip("srv_model_stem_len"), RCX)
    a.label(".imid_ret")
    a.ret()

    # =========================================================================
    # fn_send_models_resp(rdi=conn_ptr)
    # Builds GET /v1/models JSON response and sends + closes conn.
    # =========================================================================
    a.label("fn_send_models_resp")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.mov_r64_r64(RBX, RDI)
    a.mov_r64_mem(R12, rip("srv_resp_buf"))  # body at R12 + 4096
    a.lea(R13, mem(R12, 4096))
    a.mov_r64_r64(RDI, R13)
    a.lea(RSI, rip("js_models_pre"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, rip("srv_model_id_ptr"))
    a.mov_r64_mem(RDX, rip("srv_model_id_len"))
    a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("js_models_post"))
    a.call("fn_append_cstr")
    a.sub_r64_r64(RAX, R13)  # body_len
    a.push(RAX)

    # Build full HTTP response at R12
    a.mov_r64_r64(RDI, R12)
    a.lea(RSI, rip("http_200_json_hdr1"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, mem(RSP, 0))
    a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("http_hdr_close_end"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_r64(RSI, R13)
    a.pop(RDX)
    a.call("fn_memcpy")
    a.mov_r64_r64(RDX, RAX)
    a.sub_r64_r64(RDX, R12)
    a.mov_r64_r64(RDI, RBX)
    a.mov_r64_r64(RSI, R12)
    a.call("fn_send_static_and_close")

    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # JSON Parsing Helpers
    # =========================================================================

    # fn_json_skip_ws(rdi=p, rsi=end) -> rax=new_p
    a.label("fn_json_skip_ws")
    a.mov_r64_r64(RAX, RDI)
    a.label(".jsw_l")
    a.cmp_r64_r64(RAX, RSI)
    a.jae(".jsw_d")
    a.movzx_r64_mem8(RCX, mem(RAX))
    a.cmp_r32_imm(RCX, ord(" "))
    a.je(".jsw_n")
    a.cmp_r32_imm(RCX, ord("\t"))
    a.je(".jsw_n")
    a.cmp_r32_imm(RCX, ord("\r"))
    a.je(".jsw_n")
    a.cmp_r32_imm(RCX, ord("\n"))
    a.je(".jsw_n")
    a.ret()
    a.label(".jsw_n")
    a.inc_r64(RAX)
    a.jmp(".jsw_l")
    a.label(".jsw_d")
    a.ret()

    # fn_hex_val(rdi=ch) -> rax (0..15 or -1)
    a.label("fn_hex_val")
    a.mov_r64_r64(RAX, RDI)
    a.sub_r64_imm(RAX, ord("0"))
    a.cmp_r64_imm(RAX, 9)
    a.jbe(".hv_ok")
    a.mov_r64_r64(RAX, RDI)
    a.or_r64_imm(RAX, 0x20)
    a.sub_r64_imm(RAX, ord("a"))
    a.cmp_r64_imm(RAX, 5)
    a.ja(".hv_bad")
    a.add_r64_imm(RAX, 10)
    a.label(".hv_ok")
    a.ret()
    a.label(".hv_bad")
    a.mov_r64_imm32(RAX, -1)
    a.ret()

    # fn_json_parse_string(rdi=p, rsi=end, rdx=dst, rcx=dst_cap) -> rax=new_p (0 on err), rdx=written_len
    # If dst == 0, skips string without writing (still validates syntax).
    a.label("fn_json_parse_string")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.mov_r64_r64(R12, RDI)  # p
    a.mov_r64_r64(R13, RSI)  # end
    a.mov_r64_r64(R14, RDX)  # dst (may be 0)
    a.mov_r64_r64(R15, RCX)  # dst_cap
    a.xor_r32_r32(RBX, RBX)  # written = 0

    a.cmp_r64_r64(R12, R13)
    a.jae(".jps_err")
    a.cmp_mem8_imm(mem(R12), ord('"'))
    a.jne(".jps_err")
    a.inc_r64(R12)

    a.label(".jps_loop")
    a.cmp_r64_r64(R12, R13)
    a.jae(".jps_err")
    a.movzx_r64_mem8(RAX, mem(R12))
    a.inc_r64(R12)
    a.cmp_r32_imm(RAX, ord('"'))
    a.je(".jps_ok")
    a.cmp_r32_imm(RAX, ord("\\"))
    a.je(".jps_esc")
    a.cmp_r32_imm(RAX, 0x20)
    a.jb(".jps_err")
    # Normal byte in RAX
    a.test_r64_r64(R14, R14)
    a.jz(".jps_loop")
    a.cmp_r64_r64(RBX, R15)
    a.jae(".jps_loop")
    a.mov_mem_r8(mem(R14, 0, RBX, 1), RAX)
    a.inc_r64(RBX)
    a.jmp(".jps_loop")

    a.label(".jps_esc")
    a.cmp_r64_r64(R12, R13)
    a.jae(".jps_err")
    a.movzx_r64_mem8(RAX, mem(R12))
    a.inc_r64(R12)
    a.cmp_r32_imm(RAX, ord('"')); a.je(".jps_put1")
    a.cmp_r32_imm(RAX, ord("\\")); a.je(".jps_put1")
    a.cmp_r32_imm(RAX, ord("/")); a.je(".jps_put1")
    a.cmp_r32_imm(RAX, ord("b")); a.jne(".jps_ef"); a.mov_r32_imm32(RAX, 8); a.jmp(".jps_put1")
    a.label(".jps_ef")
    a.cmp_r32_imm(RAX, ord("f")); a.jne(".jps_en"); a.mov_r32_imm32(RAX, 12); a.jmp(".jps_put1")
    a.label(".jps_en")
    a.cmp_r32_imm(RAX, ord("n")); a.jne(".jps_er"); a.mov_r32_imm32(RAX, 10); a.jmp(".jps_put1")
    a.label(".jps_er")
    a.cmp_r32_imm(RAX, ord("r")); a.jne(".jps_et"); a.mov_r32_imm32(RAX, 13); a.jmp(".jps_put1")
    a.label(".jps_et")
    a.cmp_r32_imm(RAX, ord("t")); a.jne(".jps_eu"); a.mov_r32_imm32(RAX, 9); a.jmp(".jps_put1")
    a.label(".jps_eu")
    a.cmp_r32_imm(RAX, ord("u"))
    a.jne(".jps_err")
    # Parse 4 hex digits -> R8 = codepoint
    a.lea(RAX, mem(R12, 4))
    a.cmp_r64_r64(RAX, R13)
    a.ja(".jps_err")
    a.xor_r32_r32(R8, R8)
    a.xor_r32_r32(R9, R9)
    a.label(".jps_u4")
    a.movzx_r64_mem8(RDI, mem(R12, 0, R9, 1))
    a.call("fn_hex_val")
    a.test_r64_r64(RAX, RAX)
    a.js(".jps_err")
    a.shl_r64_imm(R8, 4)
    a.or_r64_r64(R8, RAX)
    a.inc_r64(R9)
    a.cmp_r64_imm(R9, 4)
    a.jb(".jps_u4")
    a.add_r64_imm(R12, 4)
    # Encode BMP codepoint R8 as UTF-8
    a.test_r64_r64(R14, R14)
    a.jz(".jps_loop")
    a.cmp_r64_imm(R8, 0x80)
    a.jae(".jps_u_2")
    a.mov_r64_r64(RAX, R8)
    a.jmp(".jps_put1")
    a.label(".jps_u_2")
    a.cmp_r64_imm(R8, 0x800)
    a.jae(".jps_u_3")
    a.lea(RAX, mem(RBX, 2))
    a.cmp_r64_r64(RAX, R15)
    a.ja(".jps_loop")
    a.mov_r64_r64(RAX, R8); a.shr_r64_imm(RAX, 6); a.or_r64_imm(RAX, 0xC0)
    a.mov_mem_r8(mem(R14, 0, RBX, 1), RAX); a.inc_r64(RBX)
    a.mov_r64_r64(RAX, R8); a.and_r64_imm(RAX, 0x3F); a.or_r64_imm(RAX, 0x80)
    a.mov_mem_r8(mem(R14, 0, RBX, 1), RAX); a.inc_r64(RBX)
    a.jmp(".jps_loop")
    a.label(".jps_u_3")
    a.lea(RAX, mem(RBX, 3))
    a.cmp_r64_r64(RAX, R15)
    a.ja(".jps_loop")
    a.mov_r64_r64(RAX, R8); a.shr_r64_imm(RAX, 12); a.or_r64_imm(RAX, 0xE0)
    a.mov_mem_r8(mem(R14, 0, RBX, 1), RAX); a.inc_r64(RBX)
    a.mov_r64_r64(RAX, R8); a.shr_r64_imm(RAX, 6); a.and_r64_imm(RAX, 0x3F); a.or_r64_imm(RAX, 0x80)
    a.mov_mem_r8(mem(R14, 0, RBX, 1), RAX); a.inc_r64(RBX)
    a.mov_r64_r64(RAX, R8); a.and_r64_imm(RAX, 0x3F); a.or_r64_imm(RAX, 0x80)
    a.mov_mem_r8(mem(R14, 0, RBX, 1), RAX); a.inc_r64(RBX)
    a.jmp(".jps_loop")

    a.label(".jps_put1")
    a.test_r64_r64(R14, R14)
    a.jz(".jps_loop")
    a.cmp_r64_r64(RBX, R15)
    a.jae(".jps_loop")
    a.mov_mem_r8(mem(R14, 0, RBX, 1), RAX)
    a.inc_r64(RBX)
    a.jmp(".jps_loop")

    a.label(".jps_ok")
    a.mov_r64_r64(RAX, R12)
    a.mov_r64_r64(RDX, RBX)
    a.pop(R15); a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBX)
    a.ret()

    a.label(".jps_err")
    a.xor_r32_r32(RAX, RAX)
    a.xor_r32_r32(RDX, RDX)
    a.pop(R15); a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBX)
    a.ret()

    # fn_json_skip_value(rdi=p, rsi=end, rdx=depth) -> rax=new_p (0 on err)
    a.label("fn_json_skip_value")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.cmp_r64_imm(RDX, 64)
    a.ja(".jsv_err")
    a.mov_r64_r64(R13, RDX)  # depth
    a.mov_r64_r64(R12, RSI)  # end
    a.call("fn_json_skip_ws")
    a.mov_r64_r64(RBX, RAX)
    a.cmp_r64_r64(RBX, R12)
    a.jae(".jsv_err")
    a.movzx_r64_mem8(RAX, mem(RBX))
    a.cmp_r32_imm(RAX, ord('"'))
    a.je(".jsv_str")
    a.cmp_r32_imm(RAX, ord("{"))
    a.je(".jsv_obj")
    a.cmp_r32_imm(RAX, ord("["))
    a.je(".jsv_arr")
    a.cmp_r32_imm(RAX, ord("t"))
    a.je(".jsv_true")
    a.cmp_r32_imm(RAX, ord("f"))
    a.je(".jsv_false")
    a.cmp_r32_imm(RAX, ord("n"))
    a.je(".jsv_null")
    # Must be number: '-' or '0'..'9'
    a.cmp_r32_imm(RAX, ord("-"))
    a.jne(".jsv_num_d")
    a.inc_r64(RBX)
    a.cmp_r64_r64(RBX, R12)
    a.jae(".jsv_err")
    a.label(".jsv_num_d")
    a.movzx_r64_mem8(RAX, mem(RBX))
    a.sub_r64_imm(RAX, ord("0"))
    a.cmp_r64_imm(RAX, 9)
    a.ja(".jsv_err")
    a.label(".jsv_num_l")
    a.inc_r64(RBX)
    a.cmp_r64_r64(RBX, R12)
    a.jae(".jsv_ret_rbx")
    a.movzx_r64_mem8(RAX, mem(RBX))
    a.cmp_r32_imm(RAX, ord("0"))
    a.jb(".jsv_num_chk")
    a.cmp_r32_imm(RAX, ord("9"))
    a.jbe(".jsv_num_l")
    a.label(".jsv_num_chk")
    a.cmp_r32_imm(RAX, ord(".")); a.je(".jsv_num_l")
    a.cmp_r32_imm(RAX, ord("e")); a.je(".jsv_num_l")
    a.cmp_r32_imm(RAX, ord("E")); a.je(".jsv_num_l")
    a.cmp_r32_imm(RAX, ord("+")); a.je(".jsv_num_l")
    a.cmp_r32_imm(RAX, ord("-")); a.je(".jsv_num_l")
    a.jmp(".jsv_ret_rbx")

    a.label(".jsv_str")
    a.mov_r64_r64(RDI, RBX)
    a.mov_r64_r64(RSI, R12)
    a.xor_r32_r32(RDX, RDX)
    a.xor_r32_r32(RCX, RCX)
    a.call("fn_json_parse_string")
    a.pop(R13); a.pop(R12); a.pop(RBX)
    a.ret()

    a.label(".jsv_true")
    a.lea(RAX, mem(RBX, 4))
    a.cmp_r64_r64(RAX, R12)
    a.ja(".jsv_err")
    a.cmp_mem32_imm(mem(RBX), 0x65757274)  # "true"
    a.jne(".jsv_err")
    a.add_r64_imm(RBX, 4)
    a.jmp(".jsv_ret_rbx")

    a.label(".jsv_null")
    a.lea(RAX, mem(RBX, 4))
    a.cmp_r64_r64(RAX, R12)
    a.ja(".jsv_err")
    a.cmp_mem32_imm(mem(RBX), 0x6C6C756E)  # "null"
    a.jne(".jsv_err")
    a.add_r64_imm(RBX, 4)
    a.jmp(".jsv_ret_rbx")

    a.label(".jsv_false")
    a.lea(RAX, mem(RBX, 5))
    a.cmp_r64_r64(RAX, R12)
    a.ja(".jsv_err")
    a.cmp_mem32_imm(mem(RBX), 0x736C6166)  # "fals"
    a.jne(".jsv_err")
    a.cmp_mem8_imm(mem(RBX, 4), ord("e"))
    a.jne(".jsv_err")
    a.add_r64_imm(RBX, 5)
    a.jmp(".jsv_ret_rbx")

    a.label(".jsv_arr")
    a.inc_r64(RBX)
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R12); a.call("fn_json_skip_ws")
    a.mov_r64_r64(RBX, RAX)
    a.cmp_r64_r64(RBX, R12); a.jae(".jsv_err")
    a.cmp_mem8_imm(mem(RBX), ord("]"))
    a.je(".jsv_close1")
    a.label(".jsv_arr_l")
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R12); a.lea(RDX, mem(R13, 1))
    a.call("fn_json_skip_value")
    a.test_r64_r64(RAX, RAX); a.jz(".jsv_err")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R12); a.call("fn_json_skip_ws")
    a.mov_r64_r64(RBX, RAX)
    a.cmp_r64_r64(RBX, R12); a.jae(".jsv_err")
    a.cmp_mem8_imm(mem(RBX), ord("]")); a.je(".jsv_close1")
    a.cmp_mem8_imm(mem(RBX), ord(",")); a.jne(".jsv_err")
    a.inc_r64(RBX)
    a.jmp(".jsv_arr_l")

    a.label(".jsv_obj")
    a.inc_r64(RBX)
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R12); a.call("fn_json_skip_ws")
    a.mov_r64_r64(RBX, RAX)
    a.cmp_r64_r64(RBX, R12); a.jae(".jsv_err")
    a.cmp_mem8_imm(mem(RBX), ord("}")); a.je(".jsv_close1")
    a.label(".jsv_obj_l")
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R12); a.call("fn_json_skip_ws")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R12); a.xor_r32_r32(RDX, RDX); a.xor_r32_r32(RCX, RCX)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jsv_err")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R12); a.call("fn_json_skip_ws")
    a.mov_r64_r64(RBX, RAX)
    a.cmp_r64_r64(RBX, R12); a.jae(".jsv_err")
    a.cmp_mem8_imm(mem(RBX), ord(":")); a.jne(".jsv_err")
    a.inc_r64(RBX)
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R12); a.lea(RDX, mem(R13, 1))
    a.call("fn_json_skip_value")
    a.test_r64_r64(RAX, RAX); a.jz(".jsv_err")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R12); a.call("fn_json_skip_ws")
    a.mov_r64_r64(RBX, RAX)
    a.cmp_r64_r64(RBX, R12); a.jae(".jsv_err")
    a.cmp_mem8_imm(mem(RBX), ord("}")); a.je(".jsv_close1")
    a.cmp_mem8_imm(mem(RBX), ord(",")); a.jne(".jsv_err")
    a.inc_r64(RBX)
    a.jmp(".jsv_obj_l")

    a.label(".jsv_close1")
    a.inc_r64(RBX)
    a.label(".jsv_ret_rbx")
    a.mov_r64_r64(RAX, RBX)
    a.pop(R13); a.pop(R12); a.pop(RBX)
    a.ret()

    a.label(".jsv_err")
    a.xor_r32_r32(RAX, RAX)
    a.pop(R13); a.pop(R12); a.pop(RBX)
    a.ret()

    # fn_json_parse_bool(rdi=p, rsi=end) -> rax=new_p (0 on err), rdx=0|1
    a.label("fn_json_parse_bool")
    a.call("fn_json_skip_ws")
    a.lea(RCX, mem(RAX, 4))
    a.cmp_r64_r64(RCX, RSI)
    a.ja(".jpb_err")
    a.cmp_mem32_imm(mem(RAX), 0x65757274)  # "true"
    a.jne(".jpb_f")
    a.add_r64_imm(RAX, 4)
    a.mov_r32_imm32(RDX, 1)
    a.ret()
    a.label(".jpb_f")
    a.lea(RCX, mem(RAX, 5))
    a.cmp_r64_r64(RCX, RSI)
    a.ja(".jpb_err")
    a.cmp_mem32_imm(mem(RAX), 0x736C6166)  # "fals"
    a.jne(".jpb_err")
    a.cmp_mem8_imm(mem(RAX, 4), ord("e"))
    a.jne(".jpb_err")
    a.add_r64_imm(RAX, 5)
    a.xor_r32_r32(RDX, RDX)
    a.ret()
    a.label(".jpb_err")
    a.xor_r32_r32(RAX, RAX)
    a.ret()

    # fn_json_parse_u64(rdi=p, rsi=end) -> rax=new_p (0 on err), rdx=val
    a.label("fn_json_parse_u64")
    a.call("fn_json_skip_ws")
    a.cmp_r64_r64(RAX, RSI)
    a.jae(".jpu_err")
    a.movzx_r64_mem8(RCX, mem(RAX))
    a.sub_r64_imm(RCX, ord("0"))
    a.cmp_r64_imm(RCX, 9)
    a.ja(".jpu_err")
    a.xor_r32_r32(RDX, RDX)
    a.label(".jpu_l")
    a.cmp_r64_r64(RAX, RSI)
    a.jae(".jpu_ok")
    a.movzx_r64_mem8(RCX, mem(RAX))
    a.sub_r64_imm(RCX, ord("0"))
    a.cmp_r64_imm(RCX, 9)
    a.ja(".jpu_ok")
    a.imul_r64_r64_imm(RDX, RDX, 10)
    a.add_r64_r64(RDX, RCX)
    a.inc_r64(RAX)
    a.jmp(".jpu_l")
    a.label(".jpu_ok")
    a.ret()
    a.label(".jpu_err")
    a.xor_r32_r32(RAX, RAX)
    a.ret()

    # fn_json_parse_f32(rdi=p, rsi=end) -> rax=new_p (0 on err), edx=f32_bits
    a.label("fn_json_parse_f32")
    a.call("fn_json_skip_ws")
    a.cmp_r64_r64(RAX, RSI)
    a.jae(".jpf_err")
    a.mov_r64_r64(R8, RAX)  # p
    a.movzx_r64_mem8(RCX, mem(R8))
    a.sub_r64_imm(RCX, ord("0"))
    a.cmp_r64_imm(RCX, 9)
    a.ja(".jpf_err")
    a.vxorps_x(XMM0, XMM0, XMM0)
    a.vmovss_x_m(XMM2, rip("ro_f32_ten"))
    a.label(".jpf_int")
    a.cmp_r64_r64(R8, RSI)
    a.jae(".jpf_ok")
    a.movzx_r64_mem8(RCX, mem(R8))
    a.cmp_r32_imm(RCX, ord("."))
    a.je(".jpf_dot")
    a.sub_r32_imm(RCX, ord("0"))
    a.cmp_r32_imm(RCX, 9)
    a.ja(".jpf_ok")
    a.vmulss(XMM0, XMM0, XMM2)
    a.vcvtsi2ss_r32(XMM1, XMM1, RCX)
    a.vaddss(XMM0, XMM0, XMM1)
    a.inc_r64(R8)
    a.jmp(".jpf_int")
    a.label(".jpf_dot")
    a.inc_r64(R8)
    a.vmovss_x_m(XMM3, rip("ro_f32_ten"))
    a.label(".jpf_frac")
    a.cmp_r64_r64(R8, RSI)
    a.jae(".jpf_ok")
    a.movzx_r64_mem8(RCX, mem(R8))
    a.sub_r32_imm(RCX, ord("0"))
    a.cmp_r32_imm(RCX, 9)
    a.ja(".jpf_ok")
    a.vcvtsi2ss_r32(XMM1, XMM1, RCX)
    a.vdivss(XMM1, XMM1, XMM3)
    a.vaddss(XMM0, XMM0, XMM1)
    a.vmulss(XMM3, XMM3, XMM2)
    a.inc_r64(R8)
    a.jmp(".jpf_frac")
    a.label(".jpf_ok")
    a.mov_r64_r64(RAX, R8)
    a.vmovd_r32_x(RDX, XMM0)
    a.ret()
    a.label(".jpf_err")
    a.xor_r32_r32(RAX, RAX)
    a.ret()

    # =========================================================================
    # fn_json_parse_request(rdi=json_ptr, rsi=json_len, rdx=slot_ptr, rcx=is_chat) -> rax (0=ok, 400, 404)
    # =========================================================================
    a.label("fn_json_parse_request")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    # Stack: [rsp+0..63] = key_buf (64B), [rsp+64] = key_len, [rsp+72] = is_chat
    a.sub_r64_imm(RSP, 88)

    a.mov_r64_r64(R12, RDI)          # p
    a.lea(R13, mem(RDI, 0, RSI, 1))  # end
    a.mov_r64_r64(R14, RDX)          # slot_ptr
    a.mov_mem_r64(mem(RSP, 72), RCX) # is_chat

    # Reset request scratch & slot defaults
    a.mov_mem64_imm32(rip("req_str_cursor"), 0)
    a.mov_mem64_imm32(rip("req_has_model"), 0)
    a.mov_mem64_imm32(rip("req_has_messages"), 0)
    a.mov_mem64_imm32(rip("req_has_prompt"), 0)
    a.mov_mem64_imm32(rip("req_n_msgs"), 0)

    a.mov_mem_r64(mem(R14, S_IS_CHAT), RCX)
    a.mov_mem64_imm32(mem(R14, S_IS_STREAM), 0)
    a.mov_mem64_imm32(mem(R14, S_INC_USAGE), 0)
    a.mov_mem64_imm32(mem(R14, S_THINK), 0)
    a.mov_r64_mem(RAX, rip("cfg_ctx"))
    a.mov_mem_r64(mem(R14, S_MAX_TOKS), RAX)
    a.mov_mem64_imm32(mem(R14, S_TEMP), 0)              # 0.0f greedy
    a.mov_mem64_imm32(mem(R14, S_TOP_P), 0x3F800000)    # 1.0f
    a.mov_mem64_imm32(mem(R14, S_SEED), 42)
    a.mov_mem64_imm32(mem(R14, S_N_STOPS), 0)
    a.mov_mem64_imm32(mem(R14, S_MAX_STOP_LEN), 0)

    # Expect '{'
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("{")); a.jne(".jpr_400")
    a.inc_r64(R12)

    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("}")); a.je(".jpr_obj_done")

    a.label(".jpr_kv_loop")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R13)
    a.lea(RDX, mem(RSP, 0)); a.mov_r32_imm32(RCX, 63)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(RSP, 64), RDX)

    # Expect ':'
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord(":")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)

    def match_key(lbl, s, target):
        a.lea(RDI, mem(RSP, 0))
        a.mov_r64_mem(RSI, mem(RSP, 64))
        a.lea(RDX, rip(lbl))
        a.mov_r32_imm32(RCX, len(s))
        a.call("fn_memeq")
        a.test_r32_r32(RAX, RAX)
        a.jnz(target)

    match_key("jk_model", "model", ".jpr_k_model")
    match_key("jk_messages", "messages", ".jpr_k_messages")
    match_key("jk_prompt", "prompt", ".jpr_k_prompt")
    match_key("jk_stream", "stream", ".jpr_k_stream")
    match_key("jk_stream_opts", "stream_options", ".jpr_k_sopts")
    match_key("jk_max_tokens", "max_tokens", ".jpr_k_maxtok")
    match_key("jk_max_comp_tokens", "max_completion_tokens", ".jpr_k_maxtok")
    match_key("jk_temperature", "temperature", ".jpr_k_temp")
    match_key("jk_top_p", "top_p", ".jpr_k_topp")
    match_key("jk_seed", "seed", ".jpr_k_seed")
    match_key("jk_stop", "stop", ".jpr_k_stop")
    match_key("jk_chat_kwargs", "chat_template_kwargs", ".jpr_k_ctk")

    # Unknown key -> skip valid JSON value
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.xor_r32_r32(RDX, RDX)
    a.call("fn_json_skip_value")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.jmp(".jpr_kv_next")

    # "model"
    a.label(".jpr_k_model")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.lea(RDX, rip("req_model_buf")); a.mov_r32_imm32(RCX, 255)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(rip("req_model_len"), RDX)
    a.mov_mem64_imm32(rip("req_has_model"), 1)
    a.jmp(".jpr_kv_next")

    # "prompt"
    a.label(".jpr_k_prompt")
    a.mov_r64_mem(RBX, rip("req_str_arena"))
    a.mov_r64_mem(RCX, rip("req_str_cursor"))
    a.lea(RDX, mem(RBX, 0, RCX, 1))
    a.mov_mem_r64(rip("req_prompt_ptr"), RDX)
    a.mov_r32_imm32(RAX, REQ_ARENA_CAP)
    a.sub_r64_r64(RAX, RCX)
    a.mov_r64_r64(RCX, RAX)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(rip("req_prompt_len"), RDX)
    a.add_r64_mem(RDX, rip("req_str_cursor"))
    a.mov_mem_r64(rip("req_str_cursor"), RDX)
    a.mov_mem64_imm32(rip("req_has_prompt"), 1)
    a.jmp(".jpr_kv_next")

    # "stream"
    a.label(".jpr_k_stream")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.call("fn_json_parse_bool")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(R14, S_IS_STREAM), RDX)
    a.jmp(".jpr_kv_next")

    # "stream_options": { "include_usage": bool, ... }
    a.label(".jpr_k_sopts")
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("n")); a.je(".jpr_skip_null")
    a.cmp_mem8_imm(mem(R12), ord("{")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("}")); a.je(".jpr_sub_close")
    a.label(".jpr_so_l")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R13)
    a.lea(RDX, mem(RSP, 0)); a.mov_r32_imm32(RCX, 63)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX); a.mov_mem_r64(mem(RSP, 64), RDX)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord(":")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.lea(RDI, mem(RSP, 0)); a.mov_r64_mem(RSI, mem(RSP, 64))
    a.lea(RDX, rip("jk_inc_usage")); a.mov_r32_imm32(RCX, len("include_usage"))
    a.call("fn_memeq")
    a.test_r32_r32(RAX, RAX); a.jz(".jpr_so_skip")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.call("fn_json_parse_bool")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(R14, S_INC_USAGE), RDX)
    a.jmp(".jpr_so_nx")
    a.label(".jpr_so_skip")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.xor_r32_r32(RDX, RDX)
    a.call("fn_json_skip_value")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.label(".jpr_so_nx")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("}")); a.je(".jpr_sub_close")
    a.cmp_mem8_imm(mem(R12), ord(",")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.jmp(".jpr_so_l")

    # "chat_template_kwargs": { "enable_thinking": bool, ... }
    a.label(".jpr_k_ctk")
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("n")); a.je(".jpr_skip_null")
    a.cmp_mem8_imm(mem(R12), ord("{")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("}")); a.je(".jpr_sub_close")
    a.label(".jpr_ctk_l")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R13)
    a.lea(RDX, mem(RSP, 0)); a.mov_r32_imm32(RCX, 63)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX); a.mov_mem_r64(mem(RSP, 64), RDX)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord(":")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.lea(RDI, mem(RSP, 0)); a.mov_r64_mem(RSI, mem(RSP, 64))
    a.lea(RDX, rip("jk_enable_think")); a.mov_r32_imm32(RCX, len("enable_thinking"))
    a.call("fn_memeq")
    a.test_r32_r32(RAX, RAX); a.jz(".jpr_ctk_skip")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.call("fn_json_parse_bool")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(R14, S_THINK), RDX)
    a.jmp(".jpr_ctk_nx")
    a.label(".jpr_ctk_skip")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.xor_r32_r32(RDX, RDX)
    a.call("fn_json_skip_value")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.label(".jpr_ctk_nx")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("}")); a.je(".jpr_sub_close")
    a.cmp_mem8_imm(mem(R12), ord(",")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.jmp(".jpr_ctk_l")

    a.label(".jpr_sub_close")
    a.inc_r64(R12)
    a.jmp(".jpr_kv_next")

    a.label(".jpr_skip_null")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.xor_r32_r32(RDX, RDX)
    a.call("fn_json_skip_value")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.jmp(".jpr_kv_next")

    # "max_tokens" / "max_completion_tokens"
    a.label(".jpr_k_maxtok")
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("n")); a.je(".jpr_skip_null")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.call("fn_json_parse_u64")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(R14, S_MAX_TOKS), RDX)
    a.jmp(".jpr_kv_next")

    # "temperature"
    a.label(".jpr_k_temp")
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("n")); a.je(".jpr_skip_null")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.call("fn_json_parse_f32")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(R14, S_TEMP), RDX)
    a.jmp(".jpr_kv_next")

    # "top_p"
    a.label(".jpr_k_topp")
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("n")); a.je(".jpr_skip_null")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.call("fn_json_parse_f32")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(R14, S_TOP_P), RDX)
    a.jmp(".jpr_kv_next")

    # "seed"
    a.label(".jpr_k_seed")
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("n")); a.je(".jpr_skip_null")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.call("fn_json_parse_u64")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(R14, S_SEED), RDX)
    a.jmp(".jpr_kv_next")

    # "stop": null | string | [string, ...] (up to 4)
    a.label(".jpr_k_stop")
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("n")); a.je(".jpr_skip_null")
    a.cmp_mem8_imm(mem(R12), ord('"')); a.jne(".jpr_stop_arr")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.lea(RDX, mem(R14, S_STOP_BUFS)); a.mov_r32_imm32(RCX, MAX_STOP_LEN)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.test_r64_r64(RDX, RDX); a.jz(".jpr_kv_next")
    a.mov_mem_r64(mem(R14, S_STOP_LENS), RDX)
    a.mov_mem64_imm32(mem(R14, S_N_STOPS), 1)
    a.mov_mem_r64(mem(R14, S_MAX_STOP_LEN), RDX)
    a.jmp(".jpr_kv_next")

    a.label(".jpr_stop_arr")
    a.cmp_mem8_imm(mem(R12), ord("[")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("]")); a.je(".jpr_sub_close")
    a.label(".jpr_sa_l")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.mov_r64_mem(RBX, mem(R14, S_N_STOPS))
    a.cmp_r64_imm(RBX, MAX_STOPS)
    a.jae(".jpr_sa_skip")
    a.imul_r64_r64_imm(RDX, RBX, MAX_STOP_LEN)
    a.lea(RDX, mem(R14, S_STOP_BUFS, RDX, 1))
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.mov_r32_imm32(RCX, MAX_STOP_LEN)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.test_r64_r64(RDX, RDX); a.jz(".jpr_sa_nx")
    a.mov_mem_r64(mem(R14, S_STOP_LENS, RBX, 8), RDX)
    a.inc_r64(RBX)
    a.mov_mem_r64(mem(R14, S_N_STOPS), RBX)
    a.cmp_r64_mem(RDX, mem(R14, S_MAX_STOP_LEN))
    a.jbe(".jpr_sa_nx")
    a.mov_mem_r64(mem(R14, S_MAX_STOP_LEN), RDX)
    a.jmp(".jpr_sa_nx")
    a.label(".jpr_sa_skip")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.xor_r32_r32(RDX, RDX); a.xor_r32_r32(RCX, RCX)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.label(".jpr_sa_nx")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("]")); a.je(".jpr_sub_close")
    a.cmp_mem8_imm(mem(R12), ord(",")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.jmp(".jpr_sa_l")

    # "messages": [ { "role": "...", "content": "..." }, ... ]
    a.label(".jpr_k_messages")
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("[")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.mov_mem64_imm32(rip("req_has_messages"), 1)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("]")); a.je(".jpr_sub_close")

    a.label(".jpr_msg_loop")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("{")); a.jne(".jpr_400")
    a.inc_r64(R12)

    a.mov_r64_mem(RBX, rip("req_n_msgs"))
    a.cmp_r64_imm(RBX, MAX_MESSAGES); a.jae(".jpr_400")
    # R15 = &req_msgs[RBX * 32]
    a.mov_r64_r64(RAX, RBX); a.shl_r64_imm(RAX, 5)
    a.lea(R15, rip("req_msgs")); a.add_r64_r64(R15, RAX)
    a.mov_mem64_imm32(mem(R15, 0), 0)
    a.mov_mem64_imm32(mem(R15, 8), 0)
    a.mov_mem64_imm32(mem(R15, 16), 0)
    a.mov_mem64_imm32(mem(R15, 24), 0)

    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("}")); a.je(".jpr_msg_obj_end")

    a.label(".jpr_mkv_l")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R13)
    a.lea(RDX, mem(RSP, 0)); a.mov_r32_imm32(RCX, 63)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX); a.mov_mem_r64(mem(RSP, 64), RDX)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord(":")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)

    # role?
    a.lea(RDI, mem(RSP, 0)); a.mov_r64_mem(RSI, mem(RSP, 64))
    a.lea(RDX, rip("jk_role")); a.mov_r32_imm32(RCX, 4)
    a.call("fn_memeq")
    a.test_r32_r32(RAX, RAX); a.jnz(".jpr_m_role")
    # content?
    a.lea(RDI, mem(RSP, 0)); a.mov_r64_mem(RSI, mem(RSP, 64))
    a.lea(RDX, rip("jk_content")); a.mov_r32_imm32(RCX, 7)
    a.call("fn_memeq")
    a.test_r32_r32(RAX, RAX); a.jnz(".jpr_m_content")
    # Skip unknown message field
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.xor_r32_r32(RDX, RDX)
    a.call("fn_json_skip_value")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.jmp(".jpr_mkv_nx")

    a.label(".jpr_m_role")
    a.mov_r64_mem(RBP, rip("req_str_arena"))
    a.mov_r64_mem(RCX, rip("req_str_cursor"))
    a.lea(RDX, mem(RBP, 0, RCX, 1))
    a.mov_mem_r64(mem(R15, 0), RDX)
    a.mov_r32_imm32(RAX, REQ_ARENA_CAP); a.sub_r64_r64(RAX, RCX); a.mov_r64_r64(RCX, RAX)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(R15, 8), RDX)
    a.add_r64_mem(RDX, rip("req_str_cursor")); a.mov_mem_r64(rip("req_str_cursor"), RDX)
    a.jmp(".jpr_mkv_nx")

    a.label(".jpr_m_content")
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("n"))
    a.jne(".jpr_mc_str")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.xor_r32_r32(RDX, RDX)
    a.call("fn_json_skip_value")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.jmp(".jpr_mkv_nx")
    a.label(".jpr_mc_str")
    a.mov_r64_mem(RBP, rip("req_str_arena"))
    a.mov_r64_mem(RCX, rip("req_str_cursor"))
    a.lea(RDX, mem(RBP, 0, RCX, 1))
    a.mov_mem_r64(mem(R15, 16), RDX)
    a.mov_r32_imm32(RAX, REQ_ARENA_CAP); a.sub_r64_r64(RAX, RCX); a.mov_r64_r64(RCX, RAX)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13)
    a.call("fn_json_parse_string")
    a.test_r64_r64(RAX, RAX); a.jz(".jpr_400")
    a.mov_r64_r64(R12, RAX)
    a.mov_mem_r64(mem(R15, 24), RDX)
    a.add_r64_mem(RDX, rip("req_str_cursor")); a.mov_mem_r64(rip("req_str_cursor"), RDX)

    a.label(".jpr_mkv_nx")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("}")); a.je(".jpr_msg_obj_end")
    a.cmp_mem8_imm(mem(R12), ord(",")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.jmp(".jpr_mkv_l")

    a.label(".jpr_msg_obj_end")
    a.inc_r64(R12)
    a.inc_r64(RBX)
    a.mov_mem_r64(rip("req_n_msgs"), RBX)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("]")); a.je(".jpr_sub_close")
    a.cmp_mem8_imm(mem(R12), ord(",")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.jmp(".jpr_msg_loop")

    # Next top-level key
    a.label(".jpr_kv_next")
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.mov_r64_r64(R12, RAX)
    a.cmp_r64_r64(R12, R13); a.jae(".jpr_400")
    a.cmp_mem8_imm(mem(R12), ord("}")); a.je(".jpr_obj_done")
    a.cmp_mem8_imm(mem(R12), ord(",")); a.jne(".jpr_400")
    a.inc_r64(R12)
    a.jmp(".jpr_kv_loop")

    a.label(".jpr_obj_done")
    a.inc_r64(R12)
    a.mov_r64_r64(RDI, R12); a.mov_r64_r64(RSI, R13); a.call("fn_json_skip_ws")
    a.cmp_r64_r64(RAX, R13); a.jne(".jpr_400")

    # Validate required fields
    a.cmp_mem64_imm(rip("req_has_model"), 0); a.je(".jpr_400")
    a.cmp_mem64_imm(mem(RSP, 72), 0); a.je(".jpr_chk_comp")
    a.cmp_mem64_imm(rip("req_has_messages"), 0); a.je(".jpr_400")
    a.cmp_mem64_imm(rip("req_n_msgs"), 0); a.je(".jpr_400")
    a.jmp(".jpr_chk_model")
    a.label(".jpr_chk_comp")
    a.cmp_mem64_imm(rip("req_has_prompt"), 0); a.je(".jpr_400")

    # Validate model matches basename, stem, general.name, "default", or "*"
    a.label(".jpr_chk_model")
    a.lea(RDI, rip("req_model_buf")); a.mov_r64_mem(RSI, rip("req_model_len"))
    a.mov_r64_mem(RDX, rip("srv_model_id_ptr")); a.mov_r64_mem(RCX, rip("srv_model_id_len"))
    a.call("fn_memeq"); a.test_r32_r32(RAX, RAX); a.jnz(".jpr_ok")

    a.lea(RDI, rip("req_model_buf")); a.mov_r64_mem(RSI, rip("req_model_len"))
    a.mov_r64_mem(RDX, rip("srv_model_id_ptr")); a.mov_r64_mem(RCX, rip("srv_model_stem_len"))
    a.call("fn_memeq"); a.test_r32_r32(RAX, RAX); a.jnz(".jpr_ok")

    a.mov_r64_mem(RDX, rip("m_model_name_ptr"))
    a.test_r64_r64(RDX, RDX); a.jz(".jpr_cm_def")
    a.lea(RDI, rip("req_model_buf")); a.mov_r64_mem(RSI, rip("req_model_len"))
    a.mov_r64_mem(RCX, rip("m_model_name_len"))
    a.call("fn_memeq"); a.test_r32_r32(RAX, RAX); a.jnz(".jpr_ok")

    a.label(".jpr_cm_def")
    a.lea(RDI, rip("req_model_buf")); a.mov_r64_mem(RSI, rip("req_model_len"))
    a.lea(RDX, rip("jk_default")); a.mov_r32_imm32(RCX, 7)
    a.call("fn_memeq"); a.test_r32_r32(RAX, RAX); a.jnz(".jpr_ok")

    a.lea(RDI, rip("req_model_buf")); a.mov_r64_mem(RSI, rip("req_model_len"))
    a.lea(RDX, rip("jk_star")); a.mov_r32_imm32(RCX, 1)
    a.call("fn_memeq"); a.test_r32_r32(RAX, RAX); a.jnz(".jpr_ok")

    a.mov_r32_imm32(RAX, 404)
    a.jmp(".jpr_ret")

    a.label(".jpr_ok")
    a.xor_r32_r32(RAX, RAX)
    a.jmp(".jpr_ret")

    a.label(".jpr_400")
    a.mov_r32_imm32(RAX, 400)

    a.label(".jpr_ret")
    a.add_r64_imm(RSP, 88)
    a.pop(R15); a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBP); a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_encode_slot_prompt(rdi=slot_ptr) -> rax (0=ok, 400=context_length_exceeded)
    # Encodes req_msgs (if is_chat) or req_prompt (if completions) into slot.prompt_ptr.
    # =========================================================================
    a.label("fn_encode_slot_prompt")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 24)  # [rsp+0]=ctx_lim (cfg_ctx - 1)

    a.mov_r64_r64(R14, RDI)                 # slot_ptr
    a.mov_r64_mem(R12, mem(R14, S_PROMPT_PTR))  # out_buf
    a.xor_r32_r32(R13, R13)                 # total = 0
    a.mov_r64_mem(RAX, rip("cfg_ctx"))
    a.dec_r64(RAX)                          # prompt_tokens must be < ctx_size
    a.mov_mem_r64(mem(RSP, 0), RAX)

    a.cmp_mem64_imm(mem(R14, S_IS_CHAT), 0)
    a.jne(".esp_chat")

    # Raw /v1/completions prompt
    a.mov_r64_mem(RDI, rip("req_prompt_ptr"))
    a.mov_r64_mem(RSI, rip("req_prompt_len"))
    a.mov_r64_r64(RDX, R12)
    a.mov_r64_mem(RCX, mem(RSP, 0))
    a.call("fn_bpe_encode_raw")
    a.cmp_r64_mem(RAX, mem(RSP, 0))
    a.ja(".esp_overflow")
    a.mov_r64_r64(R13, RAX)
    a.jmp(".esp_ok")

    # Multi-turn Qwen3 / Qwen3.6 chat framing
    a.label(".esp_chat")
    a.xor_r32_r32(RBX, RBX)  # msg_idx = 0

    def emit_tok_sym(sym):
        a.mov_r64_mem(RAX, rip(sym))
        a.test_r64_r64(RAX, RAX)
        sk = a.new_label("ets")
        a.js(sk)
        a.cmp_r64_mem(R13, mem(RSP, 0))
        a.jae(".esp_overflow")
        a.mov_mem_r32(mem(R12, 0, R13, 4), RAX)
        a.inc_r64(R13)
        a.label(sk)

    a.label(".esp_msg_l")
    a.cmp_r64_mem(RBX, rip("req_n_msgs"))
    a.jae(".esp_gen_prompt")

    # R15 = &req_msgs[RBX * 32]
    a.mov_r64_r64(RAX, RBX); a.shl_r64_imm(RAX, 5)
    a.lea(R15, rip("req_msgs")); a.add_r64_r64(R15, RAX)

    # <|im_start|>
    emit_tok_sym("tok_im_start")

    # BPE(role)
    a.mov_r64_mem(RDI, mem(R15, 0))
    a.mov_r64_mem(RSI, mem(R15, 8))
    a.lea(RDX, mem(R12, 0, R13, 4))
    a.mov_r64_mem(RCX, mem(RSP, 0)); a.sub_r64_r64(RCX, R13)
    a.call("fn_bpe_encode_raw")
    a.add_r64_r64(R13, RAX)
    a.cmp_r64_mem(R13, mem(RSP, 0)); a.ja(".esp_overflow")

    # \n (198)
    emit_tok_sym("tok_nl")

    # If role == "assistant", strip <think>...</think> from content
    a.mov_r64_mem(RBP, mem(R15, 16))  # content_ptr
    a.mov_r64_mem(R8, mem(R15, 24))   # content_len
    a.mov_r64_mem(RDI, mem(R15, 0)); a.mov_r64_mem(RSI, mem(R15, 8))
    a.lea(RDX, rip("jk_assistant")); a.mov_r32_imm32(RCX, 9)
    a.push(R8)
    a.call("fn_memeq")
    a.pop(R8)
    a.test_r32_r32(RAX, RAX)
    a.jz(".esp_enc_content")

    # Check if content starts with "<think>" (7 bytes)
    a.cmp_r64_imm(R8, 15)  # len("<think></think>") = 15
    a.jb(".esp_enc_content")
    a.mov_r64_r64(RDI, RBP); a.mov_r32_imm32(RSI, 7)
    a.lea(RDX, rip("jk_think_open")); a.mov_r32_imm32(RCX, 7)
    a.push(R8)
    a.call("fn_memeq")
    a.pop(R8)
    a.test_r32_r32(RAX, RAX)
    a.jz(".esp_enc_content")

    # Find "</think>" (8 bytes) in content[7..R8]
    a.mov_r32_imm32(R9, 7)
    a.label(".esp_find_tc")
    a.lea(RAX, mem(R9, 8))
    a.cmp_r64_r64(RAX, R8)
    a.ja(".esp_enc_content")
    a.lea(RDI, mem(RBP, 0, R9, 1)); a.mov_r32_imm32(RSI, 8)
    a.lea(RDX, rip("jk_think_close")); a.mov_r32_imm32(RCX, 8)
    a.push(R8); a.push(R9)
    a.call("fn_memeq")
    a.pop(R9); a.pop(R8)
    a.test_r32_r32(RAX, RAX)
    a.jnz(".esp_strip_tc")
    a.inc_r64(R9)
    a.jmp(".esp_find_tc")

    a.label(".esp_strip_tc")
    a.add_r64_imm(R9, 8)
    # Skip optional leading newlines right after </think>
    a.label(".esp_strip_nl")
    a.cmp_r64_r64(R9, R8)
    a.jae(".esp_strip_done")
    a.cmp_mem8_imm(mem(RBP, 0, R9, 1), ord("\n"))
    a.jne(".esp_strip_done")
    a.inc_r64(R9)
    a.jmp(".esp_strip_nl")
    a.label(".esp_strip_done")
    a.add_r64_r64(RBP, R9)
    a.sub_r64_r64(R8, R9)

    a.label(".esp_enc_content")
    a.mov_r64_r64(RDI, RBP)
    a.mov_r64_r64(RSI, R8)
    a.lea(RDX, mem(R12, 0, R13, 4))
    a.mov_r64_mem(RCX, mem(RSP, 0)); a.sub_r64_r64(RCX, R13)
    a.call("fn_bpe_encode_raw")
    a.add_r64_r64(R13, RAX)
    a.cmp_r64_mem(R13, mem(RSP, 0)); a.ja(".esp_overflow")

    # <|im_end|>, \n
    emit_tok_sym("tok_im_end")
    emit_tok_sym("tok_nl")

    a.inc_r64(RBX)
    a.jmp(".esp_msg_l")

    # Generation prompt: <|im_start|> assistant \n [<think> \n\n </think> \n\n | <think> \n]
    a.label(".esp_gen_prompt")
    emit_tok_sym("tok_im_start")
    a.lea(RDI, rip("jk_assistant")); a.mov_r32_imm32(RSI, 9)
    a.lea(RDX, mem(R12, 0, R13, 4))
    a.mov_r64_mem(RCX, mem(RSP, 0)); a.sub_r64_r64(RCX, R13)
    a.call("fn_bpe_encode_raw")
    a.add_r64_r64(R13, RAX)
    a.cmp_r64_mem(R13, mem(RSP, 0)); a.ja(".esp_overflow")
    emit_tok_sym("tok_nl")

    a.cmp_mem64_imm(mem(R14, S_THINK), 0)
    a.jne(".esp_think_on")
    emit_tok_sym("tok_think_open")
    emit_tok_sym("tok_nl2")
    emit_tok_sym("tok_think_close")
    emit_tok_sym("tok_nl2")
    a.jmp(".esp_ok")

    a.label(".esp_think_on")
    emit_tok_sym("tok_think_open")
    emit_tok_sym("tok_nl")

    a.label(".esp_ok")
    a.test_r64_r64(R13, R13)
    a.jz(".esp_overflow")
    a.mov_mem_r64(mem(R14, S_PROMPT_LEN), R13)
    # Clamp max_tokens to <= cfg_ctx - prompt_len
    a.mov_r64_mem(RAX, rip("cfg_ctx"))
    a.sub_r64_r64(RAX, R13)
    a.cmp_r64_mem(RAX, mem(R14, S_MAX_TOKS))
    a.jae(".esp_mt_ok")
    a.mov_mem_r64(mem(R14, S_MAX_TOKS), RAX)
    a.label(".esp_mt_ok")
    a.xor_r32_r32(RAX, RAX)
    a.jmp(".esp_ret")

    a.label(".esp_overflow")
    a.mov_r32_imm32(RAX, 400)

    a.label(".esp_ret")
    a.add_r64_imm(RSP, 24)
    a.pop(R15); a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBP); a.pop(RBX)
    a.ret()

    # =========================================================================
    # SSE & JSON Response Emitters for Slots
    # =========================================================================

    # fn_slot_emit_sse_role(rdi=slot_ptr)
    a.label("fn_slot_emit_sse_role")
    a.push(RBX); a.push(R12)
    a.mov_r64_r64(RBX, RDI)
    a.mov_r64_mem(R12, rip("srv_resp_buf"))
    a.mov_r64_r64(RDI, R12)
    a.lea(RSI, rip("sse_chat_pre1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_REQ_ID)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_chat_pre2")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("srv_model_id_ptr"))
    a.mov_r64_mem(RDX, rip("srv_model_id_len")); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_chat_role")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDX, RAX); a.sub_r64_r64(RDX, R12)
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R12)
    a.call("fn_slot_queue_bytes")
    a.mov_r64_r64(RDI, RBX); a.call("fn_slot_flush_send")
    a.pop(R12); a.pop(RBX)
    a.ret()

    # fn_slot_emit_sse_delta(rdi=slot_ptr, rsi=txt_ptr, rdx=txt_len)
    a.label("fn_slot_emit_sse_delta")
    a.push(RBX); a.push(R12); a.push(R13); a.push(R14)
    a.mov_r64_r64(RBX, RDI); a.mov_r64_r64(R13, RSI); a.mov_r64_r64(R14, RDX)
    a.test_r64_r64(R14, R14); a.jz(".sed_done")
    a.mov_r64_mem(R12, rip("srv_resp_buf"))
    a.mov_r64_r64(RDI, R12)
    a.cmp_mem64_imm(mem(RBX, S_IS_CHAT), 0); a.je(".sed_comp")
    a.lea(RSI, rip("sse_chat_pre1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_REQ_ID)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_chat_pre2")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("srv_model_id_ptr"))
    a.mov_r64_mem(RDX, rip("srv_model_id_len")); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_chat_delta1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R13); a.mov_r64_r64(RDX, R14); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_chat_delta2")); a.call("fn_append_cstr")
    a.jmp(".sed_send")
    a.label(".sed_comp")
    a.lea(RSI, rip("sse_comp_pre1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_REQ_ID)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_comp_pre2")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("srv_model_id_ptr"))
    a.mov_r64_mem(RDX, rip("srv_model_id_len")); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_comp_delta1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R13); a.mov_r64_r64(RDX, R14); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_comp_delta2")); a.call("fn_append_cstr")
    a.label(".sed_send")
    a.mov_r64_r64(RDX, RAX); a.sub_r64_r64(RDX, R12)
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R12)
    a.call("fn_slot_queue_bytes")
    a.mov_r64_r64(RDI, RBX); a.call("fn_slot_flush_send")
    a.label(".sed_done")
    a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBX)
    a.ret()

    # fn_slot_finish(rdi=slot_ptr)
    # Flushes held-back text, emits final SSE chunk (+ usage + [DONE]) or full JSON response.
    a.label("fn_slot_finish")
    a.push(RBX); a.push(R12); a.push(R13); a.push(R14)
    a.mov_r64_r64(RBX, RDI)
    a.mov_r64_mem(R12, rip("srv_resp_buf"))

    a.cmp_mem64_imm(mem(RBX, S_IS_STREAM), 0)
    a.je(".sf_nonstream")

    # Streaming finish:
    # 1. Flush any held-back text
    a.mov_r64_mem(R13, mem(RBX, S_TEXT_EMITTED))
    a.mov_r64_mem(R14, mem(RBX, S_TEXT_LEN))
    a.sub_r64_r64(R14, R13)
    a.jle(".sf_s_final")
    a.mov_r64_r64(RDI, RBX)
    a.mov_r64_mem(RSI, mem(RBX, S_TEXT_BUF)); a.add_r64_r64(RSI, R13)
    a.mov_r64_r64(RDX, R14)
    a.call("fn_slot_emit_sse_delta")
    a.mov_r64_mem(RAX, mem(RBX, S_TEXT_LEN))
    a.mov_mem_r64(mem(RBX, S_TEXT_EMITTED), RAX)

    # 2. Final finish_reason chunk
    a.label(".sf_s_final")
    a.mov_r64_r64(RDI, R12)
    a.cmp_mem64_imm(mem(RBX, S_IS_CHAT), 0); a.je(".sf_s_comp")
    a.lea(RSI, rip("sse_chat_pre1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_REQ_ID)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_chat_pre2")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("srv_model_id_ptr"))
    a.mov_r64_mem(RDX, rip("srv_model_id_len")); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("sse_chat_fin_stop"))
    a.cmp_mem64_imm(mem(RBX, S_FINISH_REASON), 2); a.jne(".sf_s_c1")
    a.lea(RSI, rip("sse_chat_fin_len"))
    a.label(".sf_s_c1")
    a.call("fn_append_cstr")
    a.jmp(".sf_s_usage")

    a.label(".sf_s_comp")
    a.lea(RSI, rip("sse_comp_pre1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_REQ_ID)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_comp_pre2")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("srv_model_id_ptr"))
    a.mov_r64_mem(RDX, rip("srv_model_id_len")); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("sse_comp_fin_stop"))
    a.cmp_mem64_imm(mem(RBX, S_FINISH_REASON), 2); a.jne(".sf_s_p1")
    a.lea(RSI, rip("sse_comp_fin_len"))
    a.label(".sf_s_p1")
    a.call("fn_append_cstr")

    # 3. Optional usage chunk
    a.label(".sf_s_usage")
    a.cmp_mem64_imm(mem(RBX, S_INC_USAGE), 0); a.je(".sf_s_done_tok")
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("sse_chat_pre1"))
    a.cmp_mem64_imm(mem(RBX, S_IS_CHAT), 0); a.jne(".sf_su_1")
    a.lea(RSI, rip("sse_comp_pre1"))
    a.label(".sf_su_1")
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_REQ_ID)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("sse_chat_pre2"))
    a.cmp_mem64_imm(mem(RBX, S_IS_CHAT), 0); a.jne(".sf_su_2")
    a.lea(RSI, rip("sse_comp_pre2"))
    a.label(".sf_su_2")
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("srv_model_id_ptr"))
    a.mov_r64_mem(RDX, rip("srv_model_id_len")); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_usage_pre")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_PROMPT_LEN)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("js_usage_ct")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_GEN_CNT)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("js_usage_tt")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_PROMPT_LEN)); a.add_r64_mem(RSI, mem(RBX, S_GEN_CNT)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_usage_end")); a.call("fn_append_cstr")

    a.label(".sf_s_done_tok")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("sse_done")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDX, RAX); a.sub_r64_r64(RDX, R12)
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R12)
    a.call("fn_slot_queue_bytes")
    a.mov_mem64_imm32(mem(RBX, S_STATE), SLOT_DRAINING)
    a.mov_r64_r64(RDI, RBX); a.call("fn_slot_flush_send")
    a.jmp(".sf_ret")

    # Non-streaming finish: build JSON body in req_str_arena (up to 4 MiB), then HTTP header + body into slot.send_buf
    a.label(".sf_nonstream")
    a.mov_r64_mem(R13, rip("req_str_arena"))
    a.mov_r64_r64(RDI, R13)
    a.cmp_mem64_imm(mem(RBX, S_IS_CHAT), 0); a.je(".sf_ns_comp")
    a.lea(RSI, rip("js_chat_pre1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_REQ_ID)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("js_chat_pre2")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("srv_model_id_ptr"))
    a.mov_r64_mem(RDX, rip("srv_model_id_len")); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("js_chat_pre3")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_TEXT_BUF))
    a.mov_r64_mem(RDX, mem(RBX, S_TEXT_LEN)); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("js_chat_fin_stop"))
    a.cmp_mem64_imm(mem(RBX, S_FINISH_REASON), 2); a.jne(".sf_ns_u")
    a.lea(RSI, rip("js_chat_fin_len"))
    a.jmp(".sf_ns_u")

    a.label(".sf_ns_comp")
    a.lea(RSI, rip("js_comp_pre1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_REQ_ID)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("js_comp_pre2")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("srv_model_id_ptr"))
    a.mov_r64_mem(RDX, rip("srv_model_id_len")); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("js_comp_pre3")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_TEXT_BUF))
    a.mov_r64_mem(RDX, mem(RBX, S_TEXT_LEN)); a.call("fn_append_json_escaped")
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("js_comp_fin_stop"))
    a.cmp_mem64_imm(mem(RBX, S_FINISH_REASON), 2); a.jne(".sf_ns_u")
    a.lea(RSI, rip("js_comp_fin_len"))

    a.label(".sf_ns_u")
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_PROMPT_LEN)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("js_usage_ct")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_GEN_CNT)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("js_usage_tt")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, mem(RBX, S_PROMPT_LEN)); a.add_r64_mem(RSI, mem(RBX, S_GEN_CNT)); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("js_usage_end")); a.call("fn_append_cstr")
    a.mov_r64_r64(R14, RAX); a.sub_r64_r64(R14, R13)  # body_len

    # HTTP headers in R12
    a.mov_r64_r64(RDI, R12); a.lea(RSI, rip("http_200_json_hdr1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, R14); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("http_hdr_close_end")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDX, RAX); a.sub_r64_r64(RDX, R12)
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R12); a.call("fn_slot_queue_bytes")
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R13); a.mov_r64_r64(RDX, R14); a.call("fn_slot_queue_bytes")
    a.mov_mem64_imm32(mem(RBX, S_STATE), SLOT_DRAINING)
    a.mov_r64_r64(RDI, RBX); a.call("fn_slot_flush_send")

    a.label(".sf_ret")
    a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_slot_append_token(rdi=slot_ptr, rsi=tok_id) -> rax (1 if stop triggered, 0 else)
    # Decodes tok_id, buffers partial UTF-8 until complete codepoints form, appends to
    # slot.out_text_buf, checks stop strings, and emits SSE delta if streaming.
    # =========================================================================
    a.label("fn_slot_append_token")
    a.push(RBX); a.push(RBP); a.push(R12); a.push(R13); a.push(R14); a.push(R15)
    a.sub_r64_imm(RSP, 536)  # [rsp+0..519]=tmp_utf8_buf, RSP%16==0

    a.mov_r64_r64(RBX, RDI)  # slot_ptr
    a.mov_r64_r64(R12, RSI)  # tok_id

    # Copy any pending utf8_buf bytes (0..3) to RSP
    a.mov_r64_mem(R13, mem(RBX, S_UTF8_LEN))
    a.xor_r32_r32(RCX, RCX)
    a.label(".sat_cp")
    a.cmp_r64_r64(RCX, R13)
    a.jae(".sat_dec")
    a.movzx_r64_mem8(RAX, mem(RBX, S_UTF8_BUF, RCX, 1))
    a.mov_mem_r8(mem(RSP, 0, RCX, 1), RAX)
    a.inc_r64(RCX)
    a.jmp(".sat_cp")

    a.label(".sat_dec")
    a.mov_r64_r64(RDI, R12)
    a.lea(RSI, mem(RSP, 0, R13, 1))
    a.call("fn_decode_token")
    a.add_r64_r64(R13, RAX)  # total_bytes in RSP[0..R13)

    # Walk UTF-8 sequences to find complete prefix length R14
    a.xor_r32_r32(R14, R14)
    a.label(".sat_u8")
    a.cmp_r64_r64(R14, R13)
    a.jae(".sat_u8_done")
    a.movzx_r64_mem8(RAX, mem(RSP, 0, R14, 1))
    a.cmp_r32_imm(RAX, 0x80); a.jb(".sat_u8_1")
    a.mov_r64_r64(RCX, RAX); a.and_r64_imm(RCX, 0xE0)
    a.cmp_r32_imm(RCX, 0xC0); a.je(".sat_u8_2")
    a.mov_r64_r64(RCX, RAX); a.and_r64_imm(RCX, 0xF0)
    a.cmp_r32_imm(RCX, 0xE0); a.je(".sat_u8_3")
    a.mov_r64_r64(RCX, RAX); a.and_r64_imm(RCX, 0xF8)
    a.cmp_r32_imm(RCX, 0xF0); a.je(".sat_u8_4")
    # Stray/invalid byte: advance 1
    a.label(".sat_u8_1")
    a.inc_r64(R14); a.jmp(".sat_u8")
    a.label(".sat_u8_2")
    a.lea(RDX, mem(R14, 2)); a.cmp_r64_r64(RDX, R13); a.ja(".sat_u8_done")
    a.add_r64_imm(R14, 2); a.jmp(".sat_u8")
    a.label(".sat_u8_3")
    a.lea(RDX, mem(R14, 3)); a.cmp_r64_r64(RDX, R13); a.ja(".sat_u8_done")
    a.add_r64_imm(R14, 3); a.jmp(".sat_u8")
    a.label(".sat_u8_4")
    a.lea(RDX, mem(R14, 4)); a.cmp_r64_r64(RDX, R13); a.ja(".sat_u8_done")
    a.add_r64_imm(R14, 4); a.jmp(".sat_u8")

    # Save leftover incomplete bytes (R13 - R14) into slot.utf8_buf
    a.label(".sat_u8_done")
    a.mov_r64_r64(RCX, R13); a.sub_r64_r64(RCX, R14)
    a.mov_mem_r64(mem(RBX, S_UTF8_LEN), RCX)
    a.xor_r32_r32(RDX, RDX)
    a.label(".sat_sv")
    a.cmp_r64_r64(RDX, RCX); a.jae(".sat_app")
    a.lea(R8, mem(R14, 0, RDX, 1))
    a.movzx_r64_mem8(RAX, mem(RSP, 0, R8, 1))
    a.mov_mem_r8(mem(RBX, S_UTF8_BUF, RDX, 1), RAX)
    a.inc_r64(RDX); a.jmp(".sat_sv")

    # Append R14 complete UTF-8 bytes to slot.out_text_buf
    a.label(".sat_app")
    a.test_r64_r64(R14, R14); a.jz(".sat_ret0")
    a.mov_r64_mem(R15, mem(RBX, S_TEXT_LEN))
    a.lea(RAX, mem(R15, 0, R14, 1))
    a.cmp_r64_imm(RAX, SLOT_TEXT_CAP); a.ja(".sat_chk_stop")
    a.mov_r64_mem(RDI, mem(RBX, S_TEXT_BUF)); a.add_r64_r64(RDI, R15)
    a.mov_r64_r64(RSI, RSP); a.mov_r64_r64(RDX, R14)
    a.call("fn_memcpy")
    a.add_r64_r64(R15, R14)
    a.mov_mem_r64(mem(RBX, S_TEXT_LEN), R15)

    # Check stop strings in out_text_buf[out_text_emitted .. text_len)
    a.label(".sat_chk_stop")
    a.mov_r64_mem(R12, mem(RBX, S_N_STOPS))
    a.test_r64_r64(R12, R12); a.jz(".sat_emit")
    a.xor_r32_r32(RBP, RBP)  # k = 0
    a.label(".sat_st_k")
    a.cmp_r64_r64(RBP, R12); a.jae(".sat_emit")
    a.mov_r64_mem(R14, mem(RBX, S_STOP_LENS, RBP, 8))  # slen
    a.mov_r64_mem(R15, mem(RBX, S_TEXT_LEN))
    a.cmp_r64_r64(R15, R14); a.jb(".sat_st_kn")
    a.sub_r64_r64(R15, R14)  # max_start = text_len - slen
    a.mov_r64_mem(R13, mem(RBX, S_TEXT_EMITTED))
    a.label(".sat_st_pos")
    a.cmp_r64_r64(R13, R15); a.ja(".sat_st_kn")
    a.mov_r64_mem(RDI, mem(RBX, S_TEXT_BUF)); a.add_r64_r64(RDI, R13)
    a.mov_r64_r64(RSI, R14)
    a.imul_r64_r64_imm(RDX, RBP, MAX_STOP_LEN)
    a.lea(RDX, mem(RBX, S_STOP_BUFS, RDX, 1))
    a.mov_r64_r64(RCX, R14)
    a.call("fn_memeq")
    a.test_r32_r32(RAX, RAX); a.jnz(".sat_st_hit")
    a.inc_r64(R13)
    a.jmp(".sat_st_pos")
    a.label(".sat_st_kn")
    a.inc_r64(RBP)
    a.jmp(".sat_st_k")

    a.label(".sat_st_hit")
    # Truncate text_len to R13 (match_pos) and return 1 (stop)
    a.mov_mem_r64(mem(RBX, S_TEXT_LEN), R13)
    a.mov_r32_imm32(RAX, 1)
    a.jmp(".sat_ret")

    # Stream safe prefix (holding back max_stop_len - 1 bytes if n_stops > 0)
    a.label(".sat_emit")
    a.cmp_mem64_imm(mem(RBX, S_IS_STREAM), 0); a.je(".sat_ret0")
    a.mov_r64_mem(R15, mem(RBX, S_TEXT_LEN))
    a.mov_r64_mem(RAX, mem(RBX, S_MAX_STOP_LEN))
    a.cmp_r64_imm(RAX, 1); a.jbe(".sat_e_go")
    a.dec_r64(RAX)
    a.cmp_r64_r64(R15, RAX); a.jbe(".sat_ret0")
    a.sub_r64_r64(R15, RAX)
    a.label(".sat_e_go")
    a.mov_r64_mem(R13, mem(RBX, S_TEXT_EMITTED))
    a.cmp_r64_r64(R15, R13); a.jbe(".sat_ret0")
    a.mov_r64_r64(RDX, R15); a.sub_r64_r64(RDX, R13)
    a.mov_r64_r64(RDI, RBX)
    a.mov_r64_mem(RSI, mem(RBX, S_TEXT_BUF)); a.add_r64_r64(RSI, R13)
    a.call("fn_slot_emit_sse_delta")
    a.mov_mem_r64(mem(RBX, S_TEXT_EMITTED), R15)

    a.label(".sat_ret0")
    a.xor_r32_r32(RAX, RAX)
    a.label(".sat_ret")
    a.add_r64_imm(RSP, 536)
    a.pop(R15); a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBP); a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_http_try_parse_headers(rdi=conn_ptr) -> rax (0=incomplete, 1=ready, 413=too_large)
    # =========================================================================
    a.label("fn_http_try_parse_headers")
    a.push(RBX); a.push(R12); a.push(R13); a.push(R14)
    a.mov_r64_r64(RBX, RDI)
    a.mov_r64_mem(R12, mem(RBX, C_RECV_BUF))
    a.mov_r64_mem(R13, mem(RBX, C_RECV_LEN))

    a.cmp_mem64_imm(mem(RBX, C_HDR_END), 0)
    a.jne(".hph_chk_body")

    # Search for "\r\n\r\n" (0x0A0D0A0D)
    a.cmp_r64_imm(R13, 4); a.jb(".hph_inc")
    a.lea(R14, mem(R13, -3))
    a.xor_r32_r32(RCX, RCX)
    a.label(".hph_find")
    a.cmp_r64_r64(RCX, R14); a.jae(".hph_inc")
    a.cmp_mem32_imm(mem(R12, 0, RCX, 1), 0x0A0D0A0D)
    a.je(".hph_found")
    a.inc_r64(RCX)
    a.jmp(".hph_find")

    a.label(".hph_found")
    a.add_r64_imm(RCX, 4)
    a.mov_mem_r64(mem(RBX, C_HDR_END), RCX)

    # Parse method: GET / POST / OPTIONS
    a.mov_mem64_imm32(mem(RBX, C_METHOD), METH_OTHER)
    a.mov_r32_mem(RAX, mem(R12, 0))
    a.cmp_r32_imm(RAX, 0x20544547)  # "GET "
    a.jne(".hph_m_post")
    a.mov_mem64_imm32(mem(RBX, C_METHOD), METH_GET)
    a.mov_r32_imm32(R8, 4)
    a.jmp(".hph_path")
    a.label(".hph_m_post")
    a.cmp_r32_imm(RAX, 0x54534F50)  # "POST"
    a.jne(".hph_m_opt")
    a.cmp_mem8_imm(mem(R12, 4), ord(" ")); a.jne(".hph_path_done")
    a.mov_mem64_imm32(mem(RBX, C_METHOD), METH_POST)
    a.mov_r32_imm32(R8, 5)
    a.jmp(".hph_path")
    a.label(".hph_m_opt")
    a.cmp_r32_imm(RAX, 0x4954504F)  # "OPTI"
    a.jne(".hph_path_done")
    a.mov_mem64_imm32(mem(RBX, C_METHOD), METH_OPTIONS)
    a.jmp(".hph_path_done")

    # Parse path starting at R12+R8 until ' ' or '?' or '\r'
    a.label(".hph_path")
    a.lea(RDI, mem(R12, 0, R8, 1))
    a.xor_r32_r32(RSI, RSI)
    a.label(".hph_pl")
    a.movzx_r64_mem8(RAX, mem(RDI, 0, RSI, 1))
    a.cmp_r32_imm(RAX, ord(" ")); a.je(".hph_pe")
    a.cmp_r32_imm(RAX, ord("?")); a.je(".hph_pe")
    a.cmp_r32_imm(RAX, ord("\r")); a.je(".hph_pe")
    a.cmp_r32_imm(RAX, 0); a.je(".hph_pe")
    a.inc_r64(RSI)
    a.cmp_r64_imm(RSI, 128); a.jb(".hph_pl")
    a.label(".hph_pe")
    a.mov_mem64_imm32(mem(RBX, C_PATH_ID), PATH_OTHER)
    a.push(RDI); a.push(RSI)
    a.lea(RDX, rip("s_path_health")); a.mov_r32_imm32(RCX, len("/health"))
    a.call("fn_memeq")
    a.pop(RSI); a.pop(RDI)
    a.test_r32_r32(RAX, RAX); a.jz(".hph_p2")
    a.mov_mem64_imm32(mem(RBX, C_PATH_ID), PATH_HEALTH); a.jmp(".hph_path_done")
    a.label(".hph_p2")
    a.push(RDI); a.push(RSI)
    a.lea(RDX, rip("s_path_models")); a.mov_r32_imm32(RCX, len("/v1/models"))
    a.call("fn_memeq")
    a.pop(RSI); a.pop(RDI)
    a.test_r32_r32(RAX, RAX); a.jz(".hph_p3")
    a.mov_mem64_imm32(mem(RBX, C_PATH_ID), PATH_MODELS); a.jmp(".hph_path_done")
    a.label(".hph_p3")
    a.push(RDI); a.push(RSI)
    a.lea(RDX, rip("s_path_chat")); a.mov_r32_imm32(RCX, len("/v1/chat/completions"))
    a.call("fn_memeq")
    a.pop(RSI); a.pop(RDI)
    a.test_r32_r32(RAX, RAX); a.jz(".hph_p4")
    a.mov_mem64_imm32(mem(RBX, C_PATH_ID), PATH_CHAT); a.jmp(".hph_path_done")
    a.label(".hph_p4")
    a.lea(RDX, rip("s_path_comp")); a.mov_r32_imm32(RCX, len("/v1/completions"))
    a.call("fn_memeq")
    a.test_r32_r32(RAX, RAX); a.jz(".hph_path_done")
    a.mov_mem64_imm32(mem(RBX, C_PATH_ID), PATH_COMP)

    # Scan headers for case-insensitive "content-length:"
    a.label(".hph_path_done")
    a.mov_mem64_imm32(mem(RBX, C_CONTENT_LEN), 0)
    a.mov_r64_mem(R14, mem(RBX, C_HDR_END))
    a.xor_r32_r32(RCX, RCX)
    a.label(".hph_hl")
    a.lea(RAX, mem(RCX, 15))
    a.cmp_r64_r64(RAX, R14); a.jae(".hph_chk_body")
    # Check if at line start (RCX==0 or prev byte == '\n')
    a.test_r64_r64(RCX, RCX); a.jz(".hph_hcmp")
    a.cmp_mem8_imm(mem(R12, -1, RCX, 1), ord("\n")); a.jne(".hph_hnx")
    a.label(".hph_hcmp")
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("s_hdr_cl"))
    a.label(".hph_hc")
    a.cmp_r64_imm(R8, 15); a.jae(".hph_hcl_hit")
    a.lea(R10, mem(RCX, 0, R8, 1))
    a.movzx_r64_mem8(RAX, mem(R12, 0, R10, 1))
    # lowercase A-Z
    a.cmp_r32_imm(RAX, ord("A")); a.jb(".hph_hnl")
    a.cmp_r32_imm(RAX, ord("Z")); a.ja(".hph_hnl")
    a.or_r64_imm(RAX, 0x20)
    a.label(".hph_hnl")
    a.movzx_r64_mem8(RDX, mem(R9, 0, R8, 1))
    a.cmp_r32_r32(RAX, RDX); a.jne(".hph_hnx")
    a.inc_r64(R8); a.jmp(".hph_hc")

    a.label(".hph_hcl_hit")
    a.add_r64_imm(RCX, 15)
    a.label(".hph_cl_ws")
    a.cmp_r64_r64(RCX, R14); a.jae(".hph_chk_body")
    a.cmp_mem8_imm(mem(R12, 0, RCX, 1), ord(" ")); a.je(".hph_cl_wsn")
    a.cmp_mem8_imm(mem(R12, 0, RCX, 1), ord("\t")); a.jne(".hph_cl_num")
    a.label(".hph_cl_wsn")
    a.inc_r64(RCX); a.jmp(".hph_cl_ws")
    a.label(".hph_cl_num")
    a.lea(RDI, mem(R12, 0, RCX, 1))
    a.call("fn_parse_u64")
    a.mov_mem_r64(mem(RBX, C_CONTENT_LEN), RAX)
    a.jmp(".hph_chk_body")

    a.label(".hph_hnx")
    a.inc_r64(RCX); a.jmp(".hph_hl")

    a.label(".hph_chk_body")
    a.mov_r64_mem(RAX, mem(RBX, C_CONTENT_LEN))
    a.cmp_r64_imm(RAX, MAX_BODY_BYTES)
    a.ja(".hph_413")
    a.add_r64_mem(RAX, mem(RBX, C_HDR_END))
    a.cmp_r64_r64(R13, RAX)
    a.jb(".hph_inc")
    a.mov_r32_imm32(RAX, 1)
    a.jmp(".hph_ret")

    a.label(".hph_413")
    a.mov_r32_imm32(RAX, 413)
    a.jmp(".hph_ret")

    a.label(".hph_inc")
    a.xor_r32_r32(RAX, RAX)

    a.label(".hph_ret")
    a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_serve_init_socket() -> rax (0 on ok, -1 on err)
    # Creates non-blocking TCP socket on 127.0.0.1:cfg_port + epoll fd.
    # =========================================================================
    a.label("fn_serve_init_socket")
    a.push(RBX)
    a.mov_mem32_imm32(rip("srv_one"), 1)

    # socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)
    a.mov_r32_imm32(RDI, AF_INET)
    a.mov_r32_imm32(RSI, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC)
    a.xor_r32_r32(RDX, RDX)
    a.mov_r32_imm32(RAX, SYS_SOCKET)
    a.syscall()
    a.cmp_r64_imm(RAX, 0); a.jl(".sis_err")
    a.mov_r64_r64(RBX, RAX)
    a.mov_mem_r64(rip("srv_listen_fd"), RBX)

    # setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, 4)
    a.mov_r64_r64(RDI, RBX)
    a.mov_r32_imm32(RSI, SOL_SOCKET)
    a.mov_r32_imm32(RDX, SO_REUSEADDR)
    a.lea(R10, rip("srv_one"))
    a.mov_r32_imm32(R8, 4)
    a.mov_r32_imm32(RAX, SYS_SETSOCKOPT)
    a.syscall()

    # Fill sockaddr_in: AF_INET (u16), htons(cfg_port) (u16), 127.0.0.1 (0x0100007F)
    a.lea(R8, rip("srv_sockaddr"))
    a.mov_mem64_imm32(mem(R8, 0), 0)
    a.mov_mem64_imm32(mem(R8, 8), 0)
    a.mov_mem8_imm8(mem(R8, 0), AF_INET)
    a.mov_r64_mem(RAX, rip("cfg_port"))
    a.mov_r64_r64(RCX, RAX)
    a.shr_r64_imm(RAX, 8)
    a.mov_mem_r8(mem(R8, 2), RAX)
    a.mov_mem_r8(mem(R8, 3), RCX)
    a.mov_mem32_imm32(mem(R8, 4), 0x0100007F)  # 127.0.0.1 in network byte order

    # bind(listen_fd, &sockaddr, 16)
    a.mov_r64_r64(RDI, RBX)
    a.mov_r64_r64(RSI, R8)
    a.mov_r32_imm32(RDX, 16)
    a.mov_r32_imm32(RAX, SYS_BIND)
    a.syscall()
    a.cmp_r64_imm(RAX, 0); a.jl(".sis_err")

    # listen(listen_fd, 64)
    a.mov_r64_r64(RDI, RBX)
    a.mov_r32_imm32(RSI, 64)
    a.mov_r32_imm32(RAX, SYS_LISTEN)
    a.syscall()
    a.cmp_r64_imm(RAX, 0); a.jl(".sis_err")

    # epoll_create1(EPOLL_CLOEXEC)
    a.mov_r32_imm32(RDI, EPOLL_CLOEXEC)
    a.mov_r32_imm32(RAX, SYS_EPOLL_CREATE1)
    a.syscall()
    a.cmp_r64_imm(RAX, 0); a.jl(".sis_err")
    a.mov_mem_r64(rip("srv_epfd"), RAX)

    # epoll_ctl(epfd, EPOLL_CTL_ADD, listen_fd, {EPOLLIN, LISTEN_EP_DATA})
    a.lea(R10, rip("srv_ev_tmp"))
    a.mov_mem32_imm32(mem(R10, 0), EPOLLIN)
    a.mov_mem64_imm32(mem(R10, 4), LISTEN_EP_DATA)
    a.mov_r64_r64(RDI, RAX)
    a.mov_r32_imm32(RSI, EPOLL_CTL_ADD)
    a.mov_r64_r64(RDX, RBX)
    a.mov_r32_imm32(RAX, SYS_EPOLL_CTL)
    a.syscall()

    # Initialize conn fds = -1
    a.lea(R8, rip("srv_conns"))
    a.xor_r32_r32(RCX, RCX)
    a.label(".sis_ic")
    a.cmp_r64_imm(RCX, MAX_CONNS); a.jae(".sis_ok")
    a.mov_mem64_imm32(mem(R8, C_STATE), CONN_FREE)
    a.mov_mem64_imm32(mem(R8, C_FD), -1)
    a.mov_mem64_imm32(mem(R8, C_SLOT_IDX), -1)
    a.add_r64_imm(R8, CONN_STRIDE)
    a.inc_r64(RCX); a.jmp(".sis_ic")

    a.label(".sis_ok")
    a.xor_r32_r32(RAX, RAX)
    a.pop(RBX)
    a.ret()

    a.label(".sis_err")
    a.mov_r64_imm32(RAX, -1)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_serve_init_buffers()
    # Allocates demand-paged request arena, resp buf, per-conn recv bufs, per-slot bufs.
    # =========================================================================
    a.label("fn_serve_init_buffers")
    a.push(RBX); a.push(R12)

    a.mov_r32_imm32(RDI, REQ_ARENA_CAP); a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("req_str_arena"), RAX)
    a.mov_r32_imm32(RDI, 65536); a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("srv_resp_buf"), RAX)

    # Per-connection recv_buf (4 MiB + 16 KiB virtual demand-paged)
    a.lea(RBX, rip("srv_conns"))
    a.xor_r32_r32(R12, R12)
    a.label(".sib_c")
    a.cmp_r64_imm(R12, MAX_CONNS); a.jae(".sib_s0")
    a.mov_r32_imm32(RDI, CONN_RECV_CAP); a.call("fn_mmap_anon")
    a.mov_mem_r64(mem(RBX, C_RECV_BUF), RAX)
    a.add_r64_imm(RBX, CONN_STRIDE)
    a.inc_r64(R12); a.jmp(".sib_c")

    # Per-slot prompt_toks, send_buf, text_buf
    a.label(".sib_s0")
    a.lea(RBX, rip("srv_slots"))
    a.xor_r32_r32(R12, R12)
    a.label(".sib_s")
    a.cmp_r64_imm(R12, MAX_SLOTS); a.jae(".sib_done")
    a.mov_r64_mem(RDI, rip("cfg_ctx")); a.shl_r64_imm(RDI, 2); a.add_r64_imm(RDI, 4096)
    a.call("fn_mmap_anon")
    a.mov_mem_r64(mem(RBX, S_PROMPT_PTR), RAX)
    a.mov_r32_imm32(RDI, SLOT_SEND_CAP); a.call("fn_mmap_anon")
    a.mov_mem_r64(mem(RBX, S_SEND_BUF), RAX)
    a.mov_r32_imm32(RDI, SLOT_TEXT_CAP); a.call("fn_mmap_anon")
    a.mov_mem_r64(mem(RBX, S_TEXT_BUF), RAX)
    a.mov_mem64_imm32(mem(RBX, S_STATE), SLOT_FREE)
    a.add_r64_imm(RBX, SLOT_STRIDE)
    a.inc_r64(R12); a.jmp(".sib_s")

    a.label(".sib_done")
    a.pop(R12); a.pop(RBX)
    a.ret()

    return static_lens
