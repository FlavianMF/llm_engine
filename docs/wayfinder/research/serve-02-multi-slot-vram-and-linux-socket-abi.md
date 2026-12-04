# Research Report: Multi-Slot VRAM Footprint & Linux x86-64 Socket/Epoll ABI

Ticket: [Research: Multi-Slot KV/GDN VRAM Budget & Linux x86-64 Socket/Epoll ABI](../serve-issues/02-research-multi-slot-vram-and-linux-socket-abi.md)

## 1. Per-Slot VRAM Footprint & Capacity (RTX 5050 `7639 MiB` Ceiling)

| Component | `Qwen3-0.6B-Q8_0` (`ctx=4096`) | `Qwen3-0.6B-Q8_0` (`ctx=2048`) | `Qwen3.6-35B-A3B` (`ctx=4096`) | `Qwen3.6-35B-A3B` (`ctx=2048`) |
| :--- | ---: | ---: | ---: | ---: |
| **FP16 KV Cache** | `448.00 MiB` | `224.00 MiB` | `80.00 MiB` | `40.00 MiB` |
| **GDN `d_ssm_state`** | `0` | `0` | `60.00 MiB` | `60.00 MiB` |
| **GDN `d_conv_state`** | `0` | `0` | `2.8125 MiB` | `2.8125 MiB` |
| **Per-Slot State (KV + GDN)** | **`448.00 MiB`** | **`224.00 MiB`** | **`142.8125 MiB`** | **`102.8125 MiB`** |
| **Activation Scratch** | `0.6387 MiB` | `0.6387 MiB` | `4.947 MiB` | `4.947 MiB` |

- **Arithmetic Capacity (`7639 MiB` ceiling, shared scratch)**:
  - `Qwen3-0.6B-Q8_0`: **`15` slots** at `ctx=4096` (`7414 MiB`); **`31` slots** at `ctx=2048` (`7637 MiB`).
  - `Qwen3.6-35B-A3B-UD-IQ4_XS` (without evicting the 9 GPU expert layers, `5884 MiB` 1-slot base): **`13` slots** at `ctx=4096` (`7597.75 MiB`); **`18` slots** at `ctx=2048` (`7591.31 MiB`).
- **WDDM Live-Free Headroom Caveat**: Multi-slot allocation must gate on `cuMemGetInfo_v2` (`live_free >= slot_bytes + 512 MiB`) because WDDM desktop overhead reduces actual free VRAM below the nominal `7639 MiB` ceiling.

## 2. Linux x86-64 Socket & Epoll ABI (Header-Verified)

- **Syscall numbers (`/usr/include/x86_64-linux-gnu/asm/unistd_64.h`)**:
  - `read=0`, `write=1`, `close=3`, `socket=41`, `sendto=44`, `recvfrom=45`, `bind=49`, `listen=50`, `setsockopt=54`, `epoll_wait=232`, `epoll_ctl=233`, `accept4=288`, `epoll_create1=291`.
- **Constants**:
  - `AF_INET=2`, `SOCK_STREAM=1`, `SOCK_NONBLOCK=2048` (`0x800`), `SOCK_CLOEXEC=524288` (`0x80000`).
  - `SOL_SOCKET=1`, `SO_REUSEADDR=2`, `IPPROTO_TCP=6`, `TCP_NODELAY=1`, `MSG_NOSIGNAL=16384` (`0x4000`).
  - `EPOLLIN=1`, `EPOLLOUT=4`, `EPOLLERR=8`, `EPOLLHUP=16`, `EPOLLRDHUP=8192` (`0x2000`), `EPOLLET=0x80000000`.
  - `EPOLL_CTL_ADD=1`, `EPOLL_CTL_DEL=2`, `EPOLL_CLOEXEC=524288`.
- **Struct layouts on x86-64**:
  - `struct sockaddr_in`: **`16` bytes** (`+0: u16 sin_family`, `+2: u16 sin_port` BE, `+4: u32 sin_addr` BE, `+8: u8[8] sin_zero`).
  - `struct epoll_event`: **`12` bytes** (`__attribute__((__packed__))`, `+0: u32 events`, `+4: u64 data`).
