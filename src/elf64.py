"""Zero-dependency static W^X ELF64 builder (two PT_LOAD segments: RX + RW)."""

import os
import stat
import struct

PAGE_SIZE = 0x1000
BASE_VADDR = 0x400000

ELF_EHDR_SIZE = 64
ELF_PHDR_SIZE = 56
PT_LOAD = 1
PF_X = 1
PF_W = 2
PF_R = 4


def align_up(v, align):
    return (v + align - 1) & ~(align - 1)


def build_static_elf64(rx_payload: bytes, rw_payload: bytes, entry_offset: int,
                       rw_memsz: int = None, base_vaddr: int = BASE_VADDR):
    """Build a static W^X ELF64 executable with 2 PT_LOAD segments.

    Segment 1 (RX): file offset 0, vaddr base_vaddr. Contains EHDR + 2 PHDRs + rx_payload.
    Segment 2 (RW): next 4 KiB page boundary in both file and vaddr. Contains rw_payload (+ optional zero BSS).

    entry_offset: byte offset within rx_payload where _start begins.
    Returns: (elf_bytes, rx_vaddr_start, rw_vaddr_start)
    """
    hdr_total = ELF_EHDR_SIZE + 2 * ELF_PHDR_SIZE  # 176 bytes
    rx_filesz = hdr_total + len(rx_payload)
    rx_memsz = rx_filesz

    rw_file_off = align_up(rx_filesz, PAGE_SIZE)
    rw_vaddr = base_vaddr + rw_file_off
    rw_filesz = len(rw_payload)
    if rw_memsz is None:
        rw_memsz = max(rw_filesz, PAGE_SIZE)
    else:
        rw_memsz = max(rw_memsz, rw_filesz)

    e_entry = base_vaddr + hdr_total + entry_offset

    # ELF64 header (64 bytes)
    e_ident = (
        b"\x7fELF"
        + bytes([2, 1, 1, 0])  # 64-bit, little-endian, EV_CURRENT, SysV ABI
        + b"\x00" * 8
    )
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        e_ident,
        2,              # e_type = ET_EXEC
        62,             # e_machine = EM_X86_64
        1,              # e_version = EV_CURRENT
        e_entry,        # e_entry
        ELF_EHDR_SIZE,  # e_phoff
        0,              # e_shoff (none)
        0,              # e_flags
        ELF_EHDR_SIZE,  # e_ehsize
        ELF_PHDR_SIZE,  # e_phentsize
        2,              # e_phnum
        0,              # e_shentsize
        0,              # e_shnum
        0,              # e_shstrndx
    )

    # Program header 0: RX segment
    phdr_rx = struct.pack(
        "<IIQQQQQQ",
        PT_LOAD,
        PF_R | PF_X,
        0,              # p_offset
        base_vaddr,     # p_vaddr
        base_vaddr,     # p_paddr
        rx_filesz,      # p_filesz
        rx_memsz,       # p_memsz
        PAGE_SIZE,      # p_align
    )

    # Program header 1: RW segment
    phdr_rw = struct.pack(
        "<IIQQQQQQ",
        PT_LOAD,
        PF_R | PF_W,
        rw_file_off,    # p_offset
        rw_vaddr,       # p_vaddr
        rw_vaddr,       # p_paddr
        rw_filesz,      # p_filesz
        rw_memsz,       # p_memsz
        PAGE_SIZE,      # p_align
    )

    out = bytearray()
    out.extend(ehdr)
    out.extend(phdr_rx)
    out.extend(phdr_rw)
    out.extend(rx_payload)
    # Pad to rw_file_off
    out.extend(b"\x00" * (rw_file_off - len(out)))
    out.extend(rw_payload)

    return bytes(out), base_vaddr + hdr_total, rw_vaddr


def write_elf_and_hex(elf_bytes: bytes, bin_path: str, hex_path: str):
    os.makedirs(os.path.dirname(bin_path), exist_ok=True)
    with open(bin_path, "wb") as f:
        f.write(elf_bytes)
    os.chmod(bin_path, os.stat(bin_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # Reproducible hex dump (32 bytes per line)
    lines = []
    for off in range(0, len(elf_bytes), 32):
        chunk = elf_bytes[off:off + 32]
        lines.append(f"{off:08x}: {chunk.hex()}\n")
    with open(hex_path, "w") as f:
        f.writelines(lines)
