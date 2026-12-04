"""Zero-dependency static W^X ELF64 builder (two PT_LOAD segments: RX + RW)."""

import os
import stat
import struct

PAGE_SIZE = 0x1000
BASE_VADDR = 0x400000

ELF_EHDR_SIZE = 64
ELF_PHDR_SIZE = 56
PT_LOAD = 1
PT_DYNAMIC = 2
PT_INTERP = 3
PT_GNU_STACK = 0x6474E551
PF_X = 1
PF_W = 2
PF_R = 4

# Dynamic section tags
DT_NULL = 0
DT_NEEDED = 1
DT_HASH = 4
DT_STRTAB = 5
DT_SYMTAB = 6
DT_RELA = 7
DT_RELASZ = 8
DT_RELAENT = 9
DT_STRSZ = 10
DT_SYMENT = 11

R_X86_64_GLOB_DAT = 6
INTERP_PATH = b"/lib64/ld-linux-x86-64.so.2\x00"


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


class DynamicLayout:
    """Computes fixed RX/RW dynamic-linking metadata layout for a W^X dynamic ELF64."""

    def __init__(self, needed_libs, imported_syms, base_vaddr: int = BASE_VADDR):
        self.needed_libs = list(needed_libs)
        self.imported_syms = list(imported_syms)
        self.base_vaddr = base_vaddr
        self.num_phdrs = 5  # PT_INTERP, PT_LOAD(RX), PT_LOAD(RW), PT_DYNAMIC, PT_GNU_STACK

        off = ELF_EHDR_SIZE + self.num_phdrs * ELF_PHDR_SIZE

        # .interp
        self.interp_off = off
        self.interp_size = len(INTERP_PATH)
        off = align_up(off + self.interp_size, 8)

        # .dynstr
        self.dynstr_off = off
        dynstr = bytearray(b"\x00")
        self.lib_str_offs = []
        for lib in self.needed_libs:
            self.lib_str_offs.append(len(dynstr))
            dynstr.extend(lib.encode("utf-8") + b"\x00")
        self.sym_str_offs = []
        for sym in self.imported_syms:
            self.sym_str_offs.append(len(dynstr))
            dynstr.extend(sym.encode("utf-8") + b"\x00")
        self.dynstr_bytes = bytes(dynstr)
        self.dynstr_size = len(self.dynstr_bytes)
        off = align_up(off + self.dynstr_size, 8)

        # .dynsym: 1 undef + N imported symbols (24 bytes each)
        self.dynsym_off = off
        nsyms = 1 + len(self.imported_syms)
        dynsym = bytearray(24)  # STN_UNDEF
        for str_off in self.sym_str_offs:
            # st_name(I), st_info(B)=(STB_GLOBAL<<4)|STT_FUNC=0x12, st_other(B)=0,
            # st_shndx(H)=0 (SHN_UNDEF), st_value(Q)=0, st_size(Q)=0
            dynsym.extend(struct.pack("<IBBHQQ", str_off, 0x12, 0, 0, 0, 0))
        self.dynsym_bytes = bytes(dynsym)
        off = align_up(off + len(self.dynsym_bytes), 8)

        # .hash: SysV hash table (nbucket=1, nchain=nsyms, bucket=[0], chain=[0]*nsyms)
        self.hash_off = off
        self.hash_bytes = struct.pack(f"<{2 + 1 + nsyms}I", 1, nsyms, 0, *([0] * nsyms))
        off = align_up(off + len(self.hash_bytes), 8)

        # .rela.dyn: N * 24 bytes (populated once rw_vaddr is known)
        self.rela_off = off
        self.rela_size = len(self.imported_syms) * 24
        off = align_up(off + self.rela_size, 16)

        # RX code begins here
        self.rx_code_off = off
        self.rx_code_vaddr = base_vaddr + off

        # RW prefix: .dynamic + .got
        n_dyn_entries = len(self.needed_libs) + 9  # NEEDED*k + HASH,STRTAB,SYMTAB,RELA,RELASZ,RELAENT,STRSZ,SYMENT,NULL
        self.dynamic_rw_off = 0
        self.dynamic_size = n_dyn_entries * 16
        self.got_rw_off = align_up(self.dynamic_size, 8)
        self.got_offsets = {}
        for i, sym in enumerate(self.imported_syms):
            self.got_offsets[sym] = self.got_rw_off + i * 8
        self.rw_prefix_size = self.got_rw_off + len(self.imported_syms) * 8
        self.bss_start_off = align_up(self.rw_prefix_size, 64)

    def build_elf64(self, rx_code_payload: bytes, entry_offset: int, rw_memsz: int):
        """Build final W^X dynamic ELF64 bytes."""
        rx_filesz = self.rx_code_off + len(rx_code_payload)
        rw_file_off = align_up(rx_filesz, PAGE_SIZE)
        rw_vaddr = self.base_vaddr + rw_file_off

        # Build .rela.dyn with final GOT vaddrs
        rela = bytearray()
        for i, sym in enumerate(self.imported_syms):
            got_vaddr = rw_vaddr + self.got_offsets[sym]
            r_info = ((i + 1) << 32) | R_X86_64_GLOB_DAT
            rela.extend(struct.pack("<QQq", got_vaddr, r_info, 0))

        # Build .dynamic table
        dyn_entries = []
        for lib_off in self.lib_str_offs:
            dyn_entries.append((DT_NEEDED, lib_off))
        dyn_entries.extend([
            (DT_HASH, self.base_vaddr + self.hash_off),
            (DT_STRTAB, self.base_vaddr + self.dynstr_off),
            (DT_SYMTAB, self.base_vaddr + self.dynsym_off),
            (DT_RELA, self.base_vaddr + self.rela_off),
            (DT_RELASZ, self.rela_size),
            (DT_RELAENT, 24),
            (DT_STRSZ, self.dynstr_size),
            (DT_SYMENT, 24),
            (DT_NULL, 0),
        ])
        dyn_bytes = b"".join(struct.pack("<QQ", tag, val) for tag, val in dyn_entries)
        assert len(dyn_bytes) == self.dynamic_size

        rw_prefix = bytearray(dyn_bytes)
        rw_prefix.extend(b"\x00" * (self.rw_prefix_size - len(rw_prefix)))
        rw_filesz = len(rw_prefix)
        rw_memsz = max(rw_memsz, rw_filesz)

        e_entry = self.rx_code_vaddr + entry_offset

        e_ident = (
            b"\x7fELF"
            + bytes([2, 1, 1, 0])
            + b"\x00" * 8
        )
        ehdr = struct.pack(
            "<16sHHIQQQIHHHHHH",
            e_ident,
            2,              # ET_EXEC
            62,             # EM_X86_64
            1,              # EV_CURRENT
            e_entry,
            ELF_EHDR_SIZE,
            0, 0,
            ELF_EHDR_SIZE,
            ELF_PHDR_SIZE,
            self.num_phdrs,
            0, 0, 0,
        )

        phdr_interp = struct.pack(
            "<IIQQQQQQ",
            PT_INTERP, PF_R,
            self.interp_off,
            self.base_vaddr + self.interp_off,
            self.base_vaddr + self.interp_off,
            self.interp_size, self.interp_size, 1,
        )
        phdr_rx = struct.pack(
            "<IIQQQQQQ",
            PT_LOAD, PF_R | PF_X,
            0, self.base_vaddr, self.base_vaddr,
            rx_filesz, rx_filesz, PAGE_SIZE,
        )
        phdr_rw = struct.pack(
            "<IIQQQQQQ",
            PT_LOAD, PF_R | PF_W,
            rw_file_off, rw_vaddr, rw_vaddr,
            rw_filesz, rw_memsz, PAGE_SIZE,
        )
        phdr_dyn = struct.pack(
            "<IIQQQQQQ",
            PT_DYNAMIC, PF_R | PF_W,
            rw_file_off + self.dynamic_rw_off,
            rw_vaddr + self.dynamic_rw_off,
            rw_vaddr + self.dynamic_rw_off,
            self.dynamic_size, self.dynamic_size, 8,
        )
        phdr_stack = struct.pack(
            "<IIQQQQQQ",
            PT_GNU_STACK, PF_R | PF_W,
            0, 0, 0, 0, 0, 16,
        )

        out = bytearray()
        out.extend(ehdr)
        out.extend(phdr_interp)
        out.extend(phdr_rx)
        out.extend(phdr_rw)
        out.extend(phdr_dyn)
        out.extend(phdr_stack)
        assert len(out) == self.interp_off

        out.extend(INTERP_PATH)
        out.extend(b"\x00" * (self.dynstr_off - len(out)))
        out.extend(self.dynstr_bytes)
        out.extend(b"\x00" * (self.dynsym_off - len(out)))
        out.extend(self.dynsym_bytes)
        out.extend(b"\x00" * (self.hash_off - len(out)))
        out.extend(self.hash_bytes)
        out.extend(b"\x00" * (self.rela_off - len(out)))
        out.extend(rela)
        out.extend(b"\x00" * (self.rx_code_off - len(out)))
        out.extend(rx_code_payload)
        assert len(out) == rx_filesz

        out.extend(b"\x00" * (rw_file_off - len(out)))
        out.extend(rw_prefix)

        return bytes(out), rw_vaddr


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
