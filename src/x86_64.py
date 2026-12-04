"""Zero-dependency x86-64 / VEX / AVX2 / FMA / F16C machine code emitter."""

import struct

# 64-bit / 32-bit / 8-bit GP register indices
RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = 0, 1, 2, 3, 4, 5, 6, 7
R8, R9, R10, R11, R12, R13, R14, R15 = 8, 9, 10, 11, 12, 13, 14, 15

# XMM / YMM register indices
XMM0, XMM1, XMM2, XMM3, XMM4, XMM5, XMM6, XMM7 = range(8)
XMM8, XMM9, XMM10, XMM11, XMM12, XMM13, XMM14, XMM15 = range(8, 16)
YMM0, YMM1, YMM2, YMM3, YMM4, YMM5, YMM6, YMM7 = range(8)
YMM8, YMM9, YMM10, YMM11, YMM12, YMM13, YMM14, YMM15 = range(8, 16)

# Condition codes for jcc / cmovcc / setcc
CC_O = 0x0
CC_NO = 0x1
CC_B = CC_C = CC_NAE = 0x2
CC_AE = CC_NB = CC_NC = 0x3
CC_E = CC_Z = 0x4
CC_NE = CC_NZ = 0x5
CC_BE = CC_NA = 0x6
CC_A = CC_NBE = 0x7
CC_S = 0x8
CC_NS = 0x9
CC_L = CC_NGE = 0xC
CC_GE = CC_NL = 0xD
CC_LE = CC_NG = 0xE
CC_G = CC_NLE = 0xF


class Mem:
    """Memory operand: [base + index*scale + disp] or [rip + label + disp]."""

    def __init__(self, base=None, disp=0, index=None, scale=1, rip_label=None):
        self.base = base
        self.disp = disp
        self.index = index
        self.scale = scale
        self.rip_label = rip_label
        assert scale in (1, 2, 4, 8), f"Invalid scale {scale}"
        if index is not None:
            assert index != RSP, "RSP cannot be SIB index"


def mem(base=None, disp=0, index=None, scale=1):
    return Mem(base=base, disp=disp, index=index, scale=scale)


def rip(label, disp=0):
    return Mem(rip_label=label, disp=disp)


class Assembler:
    """Raw x86-64 + VEX/AVX2/FMA/F16C byte emitter with automatic label resolution."""

    def __init__(self, base_vaddr=0x400000):
        self.base_vaddr = base_vaddr
        self.buf = bytearray()
        self.labels = {}       # name -> offset in buf (or external vaddr via define_extern)
        self.externs = {}      # name -> absolute vaddr
        self.fixups = []       # (patch_pos, next_ip_pos, label, addend, kind)
        self._anon_id = 0

    def pos(self):
        return len(self.buf)

    def new_label(self, prefix="L"):
        self._anon_id += 1
        return f".{prefix}_{self._anon_id}"

    def label(self, name):
        assert name not in self.labels, f"Duplicate label: {name}"
        self.labels[name] = len(self.buf)

    def define_extern(self, name, vaddr):
        self.externs[name] = vaddr

    def align(self, n, pad_byte=0x90):
        rem = len(self.buf) % n
        if rem:
            self.buf.extend(bytes([pad_byte]) * (n - rem))

    def emit(self, *bs):
        for b in bs:
            if isinstance(b, (bytes, bytearray)):
                self.buf.extend(b)
            else:
                self.buf.append(b & 0xFF)

    def emit_u16(self, v):
        self.buf.extend(struct.pack("<H", v & 0xFFFF))

    def emit_u32(self, v):
        self.buf.extend(struct.pack("<I", v & 0xFFFFFFFF))

    def emit_i32(self, v):
        self.buf.extend(struct.pack("<i", v))

    def emit_u64(self, v):
        self.buf.extend(struct.pack("<Q", v & 0xFFFFFFFFFFFFFFFF))

    def emit_f32(self, v):
        self.buf.extend(struct.pack("<f", v))

    def emit_f64(self, v):
        self.buf.extend(struct.pack("<d", v))

    def emit_bytes(self, data: bytes):
        self.buf.extend(data)

    def resolve(self):
        """Patch all rel32 label fixups. Call once after all labels and externs are defined."""
        for patch_pos, next_ip_pos, name, addend, kind in self.fixups:
            if name in self.labels:
                target_vaddr = self.base_vaddr + self.labels[name]
            elif name in self.externs:
                target_vaddr = self.externs[name]
            else:
                raise KeyError(f"Undefined label: {name}")
            if kind == "rel32":
                next_vaddr = self.base_vaddr + next_ip_pos
                rel = (target_vaddr + addend) - next_vaddr
                if not (-0x80000000 <= rel <= 0x7FFFFFFF):
                    raise ValueError(f"rel32 out of range for {name}: {rel}")
                struct.pack_into("<i", self.buf, patch_pos, rel)
            elif kind == "abs64":
                struct.pack_into("<Q", self.buf, patch_pos, target_vaddr + addend)
            else:
                raise ValueError(f"Unknown fixup kind {kind}")
        self.fixups.clear()

    # ---------- Internal ModRM / SIB / REX / VEX helpers ----------

    def _rex(self, w=0, r=0, x=0, b=0, force=False):
        val = 0x40 | ((w & 1) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1)
        if val != 0x40 or force:
            self.emit(val)

    def _modrm_reg(self, reg, rm):
        self.emit(0xC0 | ((reg & 7) << 3) | (rm & 7))

    def _modrm_mem(self, reg, m: Mem, extra_imm_bytes=0):
        """Emit ModRM (+ optional SIB + disp) for memory operand m.
        extra_imm_bytes: number of immediate bytes following the ModRM/disp (needed for RIP-relative).
        """
        r = reg & 7
        if m.rip_label is not None:
            # [rip + disp32]: mod=00, rm=101
            self.emit((r << 3) | 5)
            patch_pos = len(self.buf)
            self.emit_i32(0)
            next_ip_pos = len(self.buf) + extra_imm_bytes
            self.fixups.append((patch_pos, next_ip_pos, m.rip_label, m.disp, "rel32"))
            return

        if m.base is None and m.index is None:
            # Absolute [disp32] via SIB (mod=00, rm=100, SIB=0x25)
            self.emit((r << 3) | 4)
            self.emit(0x25)
            self.emit_i32(m.disp)
            return

        scale_bits = {1: 0, 2: 1, 4: 2, 8: 3}[m.scale]

        if m.base is None and m.index is not None:
            # [index*scale + disp32]: mod=00, rm=100, SIB=(scale, index, 5)
            self.emit((r << 3) | 4)
            self.emit((scale_bits << 6) | ((m.index & 7) << 3) | 5)
            self.emit_i32(m.disp)
            return

        base_low = m.base & 7
        need_sib = (m.index is not None) or (base_low == 4)

        if m.disp == 0 and base_low != 5:
            mod = 0
            disp_size = 0
        elif -128 <= m.disp <= 127:
            mod = 1
            disp_size = 1
        else:
            mod = 2
            disp_size = 4

        if need_sib:
            self.emit((mod << 6) | (r << 3) | 4)
            idx_low = (m.index & 7) if m.index is not None else 4
            self.emit((scale_bits << 6) | (idx_low << 3) | base_low)
        else:
            self.emit((mod << 6) | (r << 3) | base_low)

        if disp_size == 1:
            self.emit(m.disp & 0xFF)
        elif disp_size == 4:
            self.emit_i32(m.disp)

    def _mem_xb(self, m: Mem):
        x = (m.index >> 3) & 1 if m.index is not None else 0
        b = (m.base >> 3) & 1 if m.base is not None else 0
        return x, b

    def _vex(self, L, pp, mmmmm, W, R, X, B, vvvv=0):
        """Emit 2-byte or 3-byte VEX prefix.
        pp: 0=none, 1=66, 2=F3, 3=F2
        mmmmm: 1=0F, 2=0F38, 3=0F3A
        R, X, B: 1 if high bit of reg/index/rm is set (will be inverted in VEX).
        """
        inv_R = (~R) & 1
        inv_X = (~X) & 1
        inv_B = (~B) & 1
        inv_v = (~vvvv) & 0xF
        if mmmmm == 1 and W == 0 and X == 0 and B == 0:
            # 2-byte VEX: C5 [R vvvv L pp]
            self.emit(0xC5, (inv_R << 7) | (inv_v << 3) | ((L & 1) << 2) | (pp & 3))
        else:
            # 3-byte VEX: C4 [R X B mmmmm] [W vvvv L pp]
            self.emit(
                0xC4,
                (inv_R << 7) | (inv_X << 6) | (inv_B << 5) | (mmmmm & 0x1F),
                ((W & 1) << 7) | (inv_v << 3) | ((L & 1) << 2) | (pp & 3),
            )

    def _vex_rr(self, opcode, L, pp, mmmmm, W, dst, src1, src2, imm8=None):
        self._vex(L, pp, mmmmm, W, (dst >> 3) & 1, 0, (src2 >> 3) & 1, src1)
        self.emit(opcode)
        self._modrm_reg(dst, src2)
        if imm8 is not None:
            self.emit(imm8 & 0xFF)

    def _vex_rm(self, opcode, L, pp, mmmmm, W, dst, src1, m: Mem, imm8=None):
        x, b = self._mem_xb(m)
        self._vex(L, pp, mmmmm, W, (dst >> 3) & 1, x, b, src1)
        self.emit(opcode)
        self._modrm_mem(dst, m, extra_imm_bytes=1 if imm8 is not None else 0)
        if imm8 is not None:
            self.emit(imm8 & 0xFF)

    # ---------- GP Data Movement ----------

    def mov_r64_imm64(self, dst, imm):
        self._rex(w=1, b=(dst >> 3) & 1)
        self.emit(0xB8 + (dst & 7))
        self.emit_u64(imm)

    def mov_r64_imm32(self, dst, imm):
        """Sign-extended 32-bit immediate to 64-bit register (or zero-ext if 0 <= imm <= 0xFFFFFFFF)."""
        if 0 <= imm <= 0xFFFFFFFF:
            self.mov_r32_imm32(dst, imm)
        elif -0x80000000 <= imm <= 0x7FFFFFFF:
            self._rex(w=1, b=(dst >> 3) & 1)
            self.emit(0xC7)
            self._modrm_reg(0, dst)
            self.emit_i32(imm)
        else:
            self.mov_r64_imm64(dst, imm)

    def mov_r32_imm32(self, dst, imm):
        self._rex(w=0, b=(dst >> 3) & 1)
        self.emit(0xB8 + (dst & 7))
        self.emit_u32(imm)

    def mov_r64_r64(self, dst, src):
        if dst == src:
            return
        self._rex(w=1, r=(src >> 3) & 1, b=(dst >> 3) & 1)
        self.emit(0x89)
        self._modrm_reg(src, dst)

    def mov_r32_r32(self, dst, src):
        self._rex(w=0, r=(src >> 3) & 1, b=(dst >> 3) & 1)
        self.emit(0x89)
        self._modrm_reg(src, dst)

    def mov_r64_mem(self, dst, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=1, r=(dst >> 3) & 1, x=x, b=b)
        self.emit(0x8B)
        self._modrm_mem(dst, m)

    def mov_mem_r64(self, m: Mem, src):
        x, b = self._mem_xb(m)
        self._rex(w=1, r=(src >> 3) & 1, x=x, b=b)
        self.emit(0x89)
        self._modrm_mem(src, m)

    def mov_r32_mem(self, dst, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=0, r=(dst >> 3) & 1, x=x, b=b)
        self.emit(0x8B)
        self._modrm_mem(dst, m)

    def mov_mem_r32(self, m: Mem, src):
        x, b = self._mem_xb(m)
        self._rex(w=0, r=(src >> 3) & 1, x=x, b=b)
        self.emit(0x89)
        self._modrm_mem(src, m)

    def mov_mem_r16(self, m: Mem, src):
        self.emit(0x66)
        x, b = self._mem_xb(m)
        self._rex(w=0, r=(src >> 3) & 1, x=x, b=b)
        self.emit(0x89)
        self._modrm_mem(src, m)

    def mov_mem_r8(self, m: Mem, src):
        x, b = self._mem_xb(m)
        need_rex = src >= 4
        self._rex(w=0, r=(src >> 3) & 1, x=x, b=b, force=need_rex)
        self.emit(0x88)
        self._modrm_mem(src, m)

    def mov_mem8_imm8(self, m: Mem, imm):
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0xC6)
        self._modrm_mem(0, m, extra_imm_bytes=1)
        self.emit(imm & 0xFF)

    def mov_mem32_imm32(self, m: Mem, imm):
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0xC7)
        self._modrm_mem(0, m, extra_imm_bytes=4)
        self.emit_u32(imm)

    def mov_mem64_imm32(self, m: Mem, imm):
        x, b = self._mem_xb(m)
        self._rex(w=1, x=x, b=b)
        self.emit(0xC7)
        self._modrm_mem(0, m, extra_imm_bytes=4)
        self.emit_i32(imm)

    def movzx_r64_mem8(self, dst, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=0, r=(dst >> 3) & 1, x=x, b=b)
        self.emit(0x0F, 0xB6)
        self._modrm_mem(dst, m)

    def movzx_r64_mem16(self, dst, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=0, r=(dst >> 3) & 1, x=x, b=b)
        self.emit(0x0F, 0xB7)
        self._modrm_mem(dst, m)

    def movsx_r64_mem8(self, dst, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=1, r=(dst >> 3) & 1, x=x, b=b)
        self.emit(0x0F, 0xBE)
        self._modrm_mem(dst, m)

    def movsx_r64_mem32(self, dst, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=1, r=(dst >> 3) & 1, x=x, b=b)
        self.emit(0x63)
        self._modrm_mem(dst, m)

    def lea(self, dst, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=1, r=(dst >> 3) & 1, x=x, b=b)
        self.emit(0x8D)
        self._modrm_mem(dst, m)

    # ---------- GP ALU ----------

    def _alu_rr(self, op_rm_r, dst, src, w=1):
        self._rex(w=w, r=(src >> 3) & 1, b=(dst >> 3) & 1)
        self.emit(op_rm_r)
        self._modrm_reg(src, dst)

    def _alu_r_imm(self, ext, dst, imm, w=1):
        self._rex(w=w, b=(dst >> 3) & 1)
        if -128 <= imm <= 127:
            self.emit(0x83)
            self._modrm_reg(ext, dst)
            self.emit(imm & 0xFF)
        else:
            self.emit(0x81)
            self._modrm_reg(ext, dst)
            self.emit_i32(imm)

    def _alu_r_mem(self, op_r_rm, dst, m: Mem, w=1):
        x, b = self._mem_xb(m)
        self._rex(w=w, r=(dst >> 3) & 1, x=x, b=b)
        self.emit(op_r_rm)
        self._modrm_mem(dst, m)

    def _alu_mem_imm(self, ext, m: Mem, imm, w=1):
        x, b = self._mem_xb(m)
        self._rex(w=w, x=x, b=b)
        if -128 <= imm <= 127:
            self.emit(0x83)
            self._modrm_mem(ext, m, extra_imm_bytes=1)
            self.emit(imm & 0xFF)
        else:
            self.emit(0x81)
            self._modrm_mem(ext, m, extra_imm_bytes=4)
            self.emit_i32(imm)

    def add_r64_r64(self, d, s): self._alu_rr(0x01, d, s, 1)
    def add_r64_imm(self, d, imm): self._alu_r_imm(0, d, imm, 1)
    def add_r32_r32(self, d, s): self._alu_rr(0x01, d, s, 0)
    def add_r32_imm(self, d, imm): self._alu_r_imm(0, d, imm, 0)
    def add_r64_mem(self, d, m): self._alu_r_mem(0x03, d, m, 1)

    def sub_r64_r64(self, d, s): self._alu_rr(0x29, d, s, 1)
    def sub_r64_imm(self, d, imm): self._alu_r_imm(5, d, imm, 1)
    def sub_r32_r32(self, d, s): self._alu_rr(0x29, d, s, 0)
    def sub_r32_imm(self, d, imm): self._alu_r_imm(5, d, imm, 0)

    def and_r64_r64(self, d, s): self._alu_rr(0x21, d, s, 1)
    def and_r64_imm(self, d, imm): self._alu_r_imm(4, d, imm, 1)
    def and_r32_imm(self, d, imm): self._alu_r_imm(4, d, imm, 0)

    def or_r64_r64(self, d, s): self._alu_rr(0x09, d, s, 1)
    def or_r64_imm(self, d, imm): self._alu_r_imm(1, d, imm, 1)

    def xor_r64_r64(self, d, s): self._alu_rr(0x31, d, s, 1)
    def xor_r32_r32(self, d, s): self._alu_rr(0x31, d, s, 0)
    def xor_r64_imm(self, d, imm): self._alu_r_imm(6, d, imm, 1)

    def cmp_r64_r64(self, a, b): self._alu_rr(0x39, a, b, 1)
    def cmp_r64_imm(self, a, imm): self._alu_r_imm(7, a, imm, 1)
    def cmp_r32_r32(self, a, b): self._alu_rr(0x39, a, b, 0)
    def cmp_r32_imm(self, a, imm): self._alu_r_imm(7, a, imm, 0)
    def cmp_r64_mem(self, a, m): self._alu_r_mem(0x3B, a, m, 1)
    def cmp_mem32_imm(self, m, imm): self._alu_mem_imm(7, m, imm, 0)
    def cmp_mem64_imm(self, m, imm): self._alu_mem_imm(7, m, imm, 1)
    def cmp_mem8_imm(self, m: Mem, imm):
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0x80)
        self._modrm_mem(7, m, extra_imm_bytes=1)
        self.emit(imm & 0xFF)

    def test_r64_r64(self, a, b):
        self._rex(w=1, r=(b >> 3) & 1, b=(a >> 3) & 1)
        self.emit(0x85)
        self._modrm_reg(b, a)

    def test_r32_r32(self, a, b):
        self._rex(w=0, r=(b >> 3) & 1, b=(a >> 3) & 1)
        self.emit(0x85)
        self._modrm_reg(b, a)

    def test_r64_imm(self, a, imm):
        self._rex(w=1, b=(a >> 3) & 1)
        self.emit(0xF7)
        self._modrm_reg(0, a)
        self.emit_i32(imm)

    def neg_r64(self, d):
        self._rex(w=1, b=(d >> 3) & 1)
        self.emit(0xF7)
        self._modrm_reg(3, d)

    def imul_r64_r64(self, dst, src):
        self._rex(w=1, r=(dst >> 3) & 1, b=(src >> 3) & 1)
        self.emit(0x0F, 0xAF)
        self._modrm_reg(dst, src)

    def imul_r64_r64_imm(self, dst, src, imm):
        self._rex(w=1, r=(dst >> 3) & 1, b=(src >> 3) & 1)
        if -128 <= imm <= 127:
            self.emit(0x6B)
            self._modrm_reg(dst, src)
            self.emit(imm & 0xFF)
        else:
            self.emit(0x69)
            self._modrm_reg(dst, src)
            self.emit_i32(imm)

    def cqo(self):
        self.emit(0x48, 0x99)

    def idiv_r64(self, src):
        self._rex(w=1, b=(src >> 3) & 1)
        self.emit(0xF7)
        self._modrm_reg(7, src)

    def div_r64(self, src):
        self._rex(w=1, b=(src >> 3) & 1)
        self.emit(0xF7)
        self._modrm_reg(6, src)

    def _shift_imm(self, ext, dst, imm, w=1):
        self._rex(w=w, b=(dst >> 3) & 1)
        if imm == 1:
            self.emit(0xD1)
            self._modrm_reg(ext, dst)
        else:
            self.emit(0xC1)
            self._modrm_reg(ext, dst)
            self.emit(imm & 0x3F)

    def shl_r64_imm(self, d, imm): self._shift_imm(4, d, imm, 1)
    def shr_r64_imm(self, d, imm): self._shift_imm(5, d, imm, 1)
    def sar_r64_imm(self, d, imm): self._shift_imm(7, d, imm, 1)
    def shl_r32_imm(self, d, imm): self._shift_imm(4, d, imm, 0)
    def shr_r32_imm(self, d, imm): self._shift_imm(5, d, imm, 0)
    def sar_r32_imm(self, d, imm): self._shift_imm(7, d, imm, 0)

    def shl_r64_cl(self, d):
        self._rex(w=1, b=(d >> 3) & 1)
        self.emit(0xD3)
        self._modrm_reg(4, d)

    def inc_r64(self, d):
        self._rex(w=1, b=(d >> 3) & 1)
        self.emit(0xFF)
        self._modrm_reg(0, d)

    def dec_r64(self, d):
        self._rex(w=1, b=(d >> 3) & 1)
        self.emit(0xFF)
        self._modrm_reg(1, d)

    def cmovcc_r64_r64(self, cc, dst, src):
        self._rex(w=1, r=(dst >> 3) & 1, b=(src >> 3) & 1)
        self.emit(0x0F, 0x40 | (cc & 0xF))
        self._modrm_reg(dst, src)

    # ---------- Stack & Control Flow ----------

    def push(self, reg):
        if reg >= 8:
            self.emit(0x41)
        self.emit(0x50 + (reg & 7))

    def pop(self, reg):
        if reg >= 8:
            self.emit(0x41)
        self.emit(0x58 + (reg & 7))

    def ret(self):
        self.emit(0xC3)

    def nop(self):
        self.emit(0x90)

    def pause(self):
        self.emit(0xF3, 0x90)

    def ud2(self):
        self.emit(0x0F, 0x0B)

    def syscall(self):
        self.emit(0x0F, 0x05)

    def rep_movsb(self):
        self.emit(0xF3, 0xA4)

    def rep_stosb(self):
        self.emit(0xF3, 0xAA)

    def call(self, label):
        self.emit(0xE8)
        patch_pos = len(self.buf)
        self.emit_i32(0)
        self.fixups.append((patch_pos, len(self.buf), label, 0, "rel32"))

    def call_r64(self, reg):
        self._rex(w=0, b=(reg >> 3) & 1)
        self.emit(0xFF)
        self._modrm_reg(2, reg)

    def call_mem(self, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0xFF)
        self._modrm_mem(2, m)

    def jmp(self, label):
        self.emit(0xE9)
        patch_pos = len(self.buf)
        self.emit_i32(0)
        self.fixups.append((patch_pos, len(self.buf), label, 0, "rel32"))

    def jcc(self, cc, label):
        self.emit(0x0F, 0x80 | (cc & 0xF))
        patch_pos = len(self.buf)
        self.emit_i32(0)
        self.fixups.append((patch_pos, len(self.buf), label, 0, "rel32"))

    def je(self, l): self.jcc(CC_E, l)
    def jz(self, l): self.jcc(CC_Z, l)
    def jne(self, l): self.jcc(CC_NE, l)
    def jnz(self, l): self.jcc(CC_NZ, l)
    def jl(self, l): self.jcc(CC_L, l)
    def jle(self, l): self.jcc(CC_LE, l)
    def jg(self, l): self.jcc(CC_G, l)
    def jge(self, l): self.jcc(CC_GE, l)
    def jb(self, l): self.jcc(CC_B, l)
    def jbe(self, l): self.jcc(CC_BE, l)
    def ja(self, l): self.jcc(CC_A, l)
    def jae(self, l): self.jcc(CC_AE, l)
    def js(self, l): self.jcc(CC_S, l)
    def jns(self, l): self.jcc(CC_NS, l)

    # ---------- Atomics & Prefetch ----------

    def lock_xadd_mem32_r32(self, m: Mem, reg):
        self.emit(0xF0)
        x, b = self._mem_xb(m)
        self._rex(w=0, r=(reg >> 3) & 1, x=x, b=b)
        self.emit(0x0F, 0xC1)
        self._modrm_mem(reg, m)

    def lock_inc_mem32(self, m: Mem):
        self.emit(0xF0)
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0xFF)
        self._modrm_mem(0, m)

    def lock_cmpxchg_mem32_r32(self, m: Mem, reg):
        self.emit(0xF0)
        x, b = self._mem_xb(m)
        self._rex(w=0, r=(reg >> 3) & 1, x=x, b=b)
        self.emit(0x0F, 0xB1)
        self._modrm_mem(reg, m)

    def mfence(self):
        self.emit(0x0F, 0xAE, 0xF0)

    def prefetchnta(self, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0x0F, 0x18)
        self._modrm_mem(0, m)

    def prefetcht0(self, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0x0F, 0x18)
        self._modrm_mem(1, m)

    # ---------- VEX Scalar Float (XMM) ----------

    def vzeroupper(self):
        self.emit(0xC5, 0xF8, 0x77)

    def vmovss_x_m(self, dst, m: Mem):
        self._vex_rm(0x10, 0, 2, 1, 0, dst, 0, m)

    def vmovss_m_x(self, m: Mem, src):
        self._vex_rm(0x11, 0, 2, 1, 0, src, 0, m)

    def vmovss_x_x_x(self, dst, src1, src2):
        self._vex_rr(0x10, 0, 2, 1, 0, dst, src1, src2)

    def vmovsd_x_m(self, dst, m: Mem):
        self._vex_rm(0x10, 0, 3, 1, 0, dst, 0, m)

    def vmovsd_m_x(self, m: Mem, src):
        self._vex_rm(0x11, 0, 3, 1, 0, src, 0, m)

    def vmovd_x_r32(self, dst, src):
        self._vex_rr(0x6E, 0, 1, 1, 0, dst, 0, src)

    def vmovd_r32_x(self, dst, src):
        self._vex_rr(0x7E, 0, 1, 1, 0, src, 0, dst)

    def vmovq_x_r64(self, dst, src):
        self._vex_rr(0x6E, 0, 1, 1, 1, dst, 0, src)

    def vmovq_r64_x(self, dst, src):
        self._vex_rr(0x7E, 0, 1, 1, 1, src, 0, dst)

    def vaddss(self, d, s1, s2): self._vex_rr(0x58, 0, 2, 1, 0, d, s1, s2)
    def vsubss(self, d, s1, s2): self._vex_rr(0x5C, 0, 2, 1, 0, d, s1, s2)
    def vmulss(self, d, s1, s2): self._vex_rr(0x59, 0, 2, 1, 0, d, s1, s2)
    def vdivss(self, d, s1, s2): self._vex_rr(0x5E, 0, 2, 1, 0, d, s1, s2)
    def vmaxss(self, d, s1, s2): self._vex_rr(0x5F, 0, 2, 1, 0, d, s1, s2)
    def vminss(self, d, s1, s2): self._vex_rr(0x5D, 0, 2, 1, 0, d, s1, s2)
    def vsqrtss(self, d, s1, s2): self._vex_rr(0x51, 0, 2, 1, 0, d, s1, s2)

    def vaddss_m(self, d, s1, m: Mem): self._vex_rm(0x58, 0, 2, 1, 0, d, s1, m)
    def vmulss_m(self, d, s1, m: Mem): self._vex_rm(0x59, 0, 2, 1, 0, d, s1, m)
    def vdivss_m(self, d, s1, m: Mem): self._vex_rm(0x5E, 0, 2, 1, 0, d, s1, m)

    def vfmadd231ss(self, d, s1, s2): self._vex_rr(0xB9, 0, 1, 2, 0, d, s1, s2)
    def vfmadd231ss_m(self, d, s1, m: Mem): self._vex_rm(0xB9, 0, 1, 2, 0, d, s1, m)

    def vucomiss(self, a, b): self._vex_rr(0x2E, 0, 0, 1, 0, a, 0, b)
    def vucomisd(self, a, b): self._vex_rr(0x2E, 0, 1, 1, 0, a, 0, b)

    def vcvtsi2ss_r64(self, d, s1, r64): self._vex_rr(0x2A, 0, 2, 1, 1, d, s1, r64)
    def vcvtsi2ss_r32(self, d, s1, r32): self._vex_rr(0x2A, 0, 2, 1, 0, d, s1, r32)
    def vcvttss2si_r64(self, r64, s): self._vex_rr(0x2C, 0, 2, 1, 1, r64, 0, s)
    def vcvtss2si_r32(self, r32, s): self._vex_rr(0x2D, 0, 2, 1, 0, r32, 0, s)

    def vcvtss2sd(self, d, s1, s2): self._vex_rr(0x5A, 0, 2, 1, 0, d, s1, s2)
    def vcvtsd2ss(self, d, s1, s2): self._vex_rr(0x5A, 0, 3, 1, 0, d, s1, s2)
    def vaddsd(self, d, s1, s2): self._vex_rr(0x58, 0, 3, 1, 0, d, s1, s2)
    def vsubsd(self, d, s1, s2): self._vex_rr(0x5C, 0, 3, 1, 0, d, s1, s2)
    def vmulsd(self, d, s1, s2): self._vex_rr(0x59, 0, 3, 1, 0, d, s1, s2)
    def vdivsd(self, d, s1, s2): self._vex_rr(0x5E, 0, 3, 1, 0, d, s1, s2)
    def vsqrtsd(self, d, s1, s2): self._vex_rr(0x51, 0, 3, 1, 0, d, s1, s2)
    def vcvtsi2sd_r64(self, d, s1, r64): self._vex_rr(0x2A, 0, 3, 1, 1, d, s1, r64)
    def vcvttsd2si_r64(self, r64, s): self._vex_rr(0x2C, 0, 3, 1, 1, r64, 0, s)

    # ---------- AVX2 / FMA / F16C 256-bit (YMM) & 128-bit (XMM) ----------

    def vmovups_y_m(self, dst, m: Mem): self._vex_rm(0x10, 1, 0, 1, 0, dst, 0, m)
    def vmovups_m_y(self, m: Mem, src): self._vex_rm(0x11, 1, 0, 1, 0, src, 0, m)
    def vmovups_x_m(self, dst, m: Mem): self._vex_rm(0x10, 0, 0, 1, 0, dst, 0, m)
    def vmovups_m_x(self, m: Mem, src): self._vex_rm(0x11, 0, 0, 1, 0, src, 0, m)

    def vmovdqu_y_m(self, dst, m: Mem): self._vex_rm(0x6F, 1, 2, 1, 0, dst, 0, m)
    def vmovdqu_m_y(self, m: Mem, src): self._vex_rm(0x7F, 1, 2, 1, 0, src, 0, m)
    def vmovdqu_x_m(self, dst, m: Mem): self._vex_rm(0x6F, 0, 2, 1, 0, dst, 0, m)
    def vmovdqu_m_x(self, m: Mem, src): self._vex_rm(0x7F, 0, 2, 1, 0, src, 0, m)

    def vbroadcastss_y_m(self, dst, m: Mem): self._vex_rm(0x18, 1, 1, 2, 0, dst, 0, m)
    def vbroadcastss_y_x(self, dst, src): self._vex_rr(0x18, 1, 1, 2, 0, dst, 0, src)

    def vxorps_y(self, d, s1, s2): self._vex_rr(0x57, 1, 0, 1, 0, d, s1, s2)
    def vxorps_x(self, d, s1, s2): self._vex_rr(0x57, 0, 0, 1, 0, d, s1, s2)
    def vandps_y(self, d, s1, s2): self._vex_rr(0x54, 1, 0, 1, 0, d, s1, s2)
    def vandps_y_m(self, d, s1, m: Mem): self._vex_rm(0x54, 1, 0, 1, 0, d, s1, m)
    def vpxor_y(self, d, s1, s2): self._vex_rr(0xEF, 1, 1, 1, 0, d, s1, s2)

    def vaddps_y(self, d, s1, s2): self._vex_rr(0x58, 1, 0, 1, 0, d, s1, s2)
    def vaddps_y_m(self, d, s1, m: Mem): self._vex_rm(0x58, 1, 0, 1, 0, d, s1, m)
    def vsubps_y(self, d, s1, s2): self._vex_rr(0x5C, 1, 0, 1, 0, d, s1, s2)
    def vmulps_y(self, d, s1, s2): self._vex_rr(0x59, 1, 0, 1, 0, d, s1, s2)
    def vmulps_y_m(self, d, s1, m: Mem): self._vex_rm(0x59, 1, 0, 1, 0, d, s1, m)
    def vdivps_y(self, d, s1, s2): self._vex_rr(0x5E, 1, 0, 1, 0, d, s1, s2)
    def vmaxps_y(self, d, s1, s2): self._vex_rr(0x5F, 1, 0, 1, 0, d, s1, s2)
    def vminps_y(self, d, s1, s2): self._vex_rr(0x5D, 1, 0, 1, 0, d, s1, s2)
    def vhaddps_y(self, d, s1, s2): self._vex_rr(0x7C, 1, 3, 1, 0, d, s1, s2)
    def vhaddps_x(self, d, s1, s2): self._vex_rr(0x7C, 0, 3, 1, 0, d, s1, s2)

    def vaddps_x(self, d, s1, s2): self._vex_rr(0x58, 0, 0, 1, 0, d, s1, s2)
    def vmaxps_x(self, d, s1, s2): self._vex_rr(0x5F, 0, 0, 1, 0, d, s1, s2)

    def vfmadd231ps_y(self, d, s1, s2): self._vex_rr(0xB8, 1, 1, 2, 0, d, s1, s2)
    def vfmadd231ps_y_m(self, d, s1, m: Mem): self._vex_rm(0xB8, 1, 1, 2, 0, d, s1, m)
    def vfmadd213ps_y(self, d, s1, s2): self._vex_rr(0xA8, 1, 1, 2, 0, d, s1, s2)
    def vfnmadd231ps_y(self, d, s1, s2): self._vex_rr(0xBC, 1, 1, 2, 0, d, s1, s2)

    # Integer AVX2 for Q15/Q8_0/IQ3_S/IQ4_XS/Q6_K matvec
    def vpmovsxbw_y_m(self, dst, m: Mem): self._vex_rm(0x20, 1, 1, 2, 0, dst, 0, m)
    def vpmovsxbw_y_x(self, dst, src): self._vex_rr(0x20, 1, 1, 2, 0, dst, 0, src)
    def vpmovzxbw_y_x(self, dst, src): self._vex_rr(0x30, 1, 1, 2, 0, dst, 0, src)
    def vpmovsxbd_y_m(self, dst, m: Mem): self._vex_rm(0x21, 1, 1, 2, 0, dst, 0, m)
    def vpmovsxbd_y_x(self, dst, src): self._vex_rr(0x21, 1, 1, 2, 0, dst, 0, src)
    def vpmovzxbd_y_x(self, dst, src): self._vex_rr(0x31, 1, 1, 2, 0, dst, 0, src)
    def vpshufb_x(self, d, s1, s2): self._vex_rr(0x00, 0, 1, 2, 0, d, s1, s2)
    def vpshufb_y(self, d, s1, s2): self._vex_rr(0x00, 1, 1, 2, 0, d, s1, s2)
    def vpand_x(self, d, s1, s2): self._vex_rr(0xDB, 0, 1, 1, 0, d, s1, s2)
    def vpand_y(self, d, s1, s2): self._vex_rr(0xDB, 1, 1, 1, 0, d, s1, s2)
    def vpor_y(self, d, s1, s2): self._vex_rr(0xEB, 1, 1, 1, 0, d, s1, s2)
    def vpsubw_y_m(self, d, s1, m: Mem): self._vex_rm(0xF9, 1, 1, 1, 0, d, s1, m)
    def vpsignw_y(self, d, s1, s2): self._vex_rr(0x09, 1, 1, 2, 0, d, s1, s2)
    def vpmulld_y(self, d, s1, s2): self._vex_rr(0x40, 1, 1, 2, 0, d, s1, s2)
    def vpbroadcastd_y_x(self, d, s): self._vex_rr(0x58, 1, 1, 2, 0, d, 0, s)
    def vbroadcasti128_y_m(self, d, m: Mem): self._vex_rm(0x5A, 1, 1, 2, 0, d, 0, m)
    def vinserti128_y_x(self, d, s1, s2, imm8): self._vex_rr(0x38, 1, 1, 3, 0, d, s1, s2, imm8=imm8)
    def vinserti128_y_m(self, d, s1, m: Mem, imm8): self._vex_rm(0x38, 1, 1, 3, 0, d, s1, m, imm8=imm8)
    def vextracti128(self, dst_x, src_y, imm8): self._vex_rr(0x39, 1, 1, 3, 0, src_y, 0, dst_x, imm8=imm8)
    def vpsrlw_x(self, d, s, imm8): self._vex_rr(0x71, 0, 1, 1, 0, 2, d, s, imm8=imm8)
    def vpsrlw_y(self, d, s, imm8): self._vex_rr(0x71, 1, 1, 1, 0, 2, d, s, imm8=imm8)
    def vpsllw_y(self, d, s, imm8): self._vex_rr(0x71, 1, 1, 1, 0, 6, d, s, imm8=imm8)
    def vpsrldq_x(self, d, s, imm8): self._vex_rr(0x73, 0, 1, 1, 0, 3, d, s, imm8=imm8)
    def vxorps_y_m(self, d, s1, m: Mem): self._vex_rm(0x57, 1, 0, 1, 0, d, s1, m)
    def vpinsrd_x_r32(self, d, s1, r32, imm8): self._vex_rr(0x22, 0, 1, 3, 0, d, s1, r32, imm8=imm8)
    def vpinsrq_x_r64(self, d, s1, r64, imm8): self._vex_rr(0x22, 0, 1, 3, 1, d, s1, r64, imm8=imm8)
    def vpmaddwd_y(self, d, s1, s2): self._vex_rr(0xF5, 1, 1, 1, 0, d, s1, s2)
    def vpmaddwd_y_m(self, d, s1, m: Mem): self._vex_rm(0xF5, 1, 1, 1, 0, d, s1, m)
    def vpdpwssd_y(self, d, s1, s2): self._vex_rr(0x52, 1, 1, 2, 0, d, s1, s2)
    def vpaddd_y(self, d, s1, s2): self._vex_rr(0xFE, 1, 1, 1, 0, d, s1, s2)
    def vcvtdq2ps_y(self, d, s): self._vex_rr(0x5B, 1, 0, 1, 0, d, 0, s)
    def vcvtps2dq_y(self, d, s): self._vex_rr(0x5B, 1, 1, 1, 0, d, 0, s)
    def vpackssdw_y(self, d, s1, s2): self._vex_rr(0x6B, 1, 1, 1, 0, d, s1, s2)
    def vpermq_y(self, d, s, imm8): self._vex_rr(0x00, 1, 1, 3, 1, d, 0, s, imm8=imm8)

    # x87 helpers for one-time startup RoPE table (ln, sin, cos)
    def fld_m32(self, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0xD9)
        self._modrm_mem(0, m)

    def fstp_m32(self, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0xD9)
        self._modrm_mem(3, m)

    def fld_m64(self, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0xDD)
        self._modrm_mem(0, m)

    def fstp_m64(self, m: Mem):
        x, b = self._mem_xb(m)
        self._rex(w=0, x=x, b=b)
        self.emit(0xDD)
        self._modrm_mem(3, m)

    def fldln2(self): self.emit(0xD9, 0xED)
    def fyl2x(self): self.emit(0xD9, 0xF1)
    def fsincos(self): self.emit(0xD9, 0xFB)

    # F16C
    def vcvtph2ps_y_m(self, dst, m: Mem): self._vex_rm(0x13, 1, 1, 2, 0, dst, 0, m)
    def vcvtph2ps_x_m(self, dst, m: Mem): self._vex_rm(0x13, 0, 1, 2, 0, dst, 0, m)
    def vcvtph2ps_x_x(self, dst, src): self._vex_rr(0x13, 0, 1, 2, 0, dst, 0, src)
    def vcvtps2ph_m_y(self, m: Mem, src, imm8=0): self._vex_rm(0x1D, 1, 1, 3, 0, src, 0, m, imm8=imm8)
    def vcvtps2ph_m_x(self, m: Mem, src, imm8=0): self._vex_rm(0x1D, 0, 1, 3, 0, src, 0, m, imm8=imm8)

    # Extract / shuffle
    def vextractf128(self, dst_x, src_y, imm8):
        self._vex_rr(0x19, 1, 1, 3, 0, src_y, 0, dst_x, imm8=imm8)

    def vshufps_x(self, d, s1, s2, imm8):
        self._vex_rr(0xC6, 0, 0, 1, 0, d, s1, s2, imm8=imm8)

    def vmovhlps(self, d, s1, s2):
        self._vex_rr(0x12, 0, 0, 1, 0, d, s1, s2)

    def vmovshdup_x(self, d, s):
        self._vex_rr(0x16, 0, 2, 1, 0, d, 0, s)
