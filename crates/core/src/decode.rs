//! Instruction decoder for 64-bit and 32-bit code.

/// The kind of code segment a program runs in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Bits64,
    /// IA-32 protected mode with flat segments.
    Bits32,
}

macro_rules! ops {
    ($($name:ident)*) => {
        /// Operations, named like their mnemonics. A trailing underscore avoids a Rust
        /// keyword. Conditional instructions, string instructions and the CBW/CWD
        /// families have one entry each; [`Instr::cond`] and [`Instr::size`] select the form.
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Op { $($name),* }

        impl Op {
            pub fn name(self) -> &'static str {
                match self { $(Op::$name => stringify!($name).trim_end_matches('_')),* }
            }
        }
    };
}

ops! {
    add or adc sbb and sub xor cmp test mov movabs movsx movsxd movzx xchg lea push pop
    pushf popf lahf sahf enter leave call jmp ret jcc setcc cmovcc loop_ loope loopne jrcxz
    rol ror rcl rcr shl shr sar shld shrd inc dec not neg mul imul div idiv
    cbw cwd bt bts btr btc bsf bsr tzcnt lzcnt popcnt bswap movbe crc32 adcx adox
    xadd cmpxchg cmpxchg8b cmpxchg16b xlat movs cmps stos lods scas
    clc stc cmc cld std nop pause endbr64 endbr32 prefetch int3 int ud2 syscall cpuid rdtsc rdtscp xgetbv
    rdrand rdseed rdfsbase rdgsbase wrfsbase wrgsbase lfence mfence sfence clflush
    hlt cli sti in_ out
    pusha popa daa das aaa aas aam aad salc into bound arpl les lds lss lfs lgs
    andn bextr blsr blsmsk blsi bzhi mulx pdep pext sarx shlx shrx rorx
    ldmxcsr stmxcsr movnti
    movups movupd movss movsd movlps movhlps movlpd movsldup movddup movhps movlhps movhpd movshdup
    unpcklps unpcklpd unpckhps unpckhpd movaps movapd cvtsi2ss cvtsi2sd movntps movntpd
    cvttss2si cvttsd2si cvtss2si cvtsd2si ucomiss ucomisd comiss comisd movmskps movmskpd
    sqrtps sqrtpd sqrtss sqrtsd rsqrtps rsqrtss rcpps rcpss
    andps andpd andnps andnpd orps orpd xorps xorpd
    addps addpd addss addsd mulps mulpd mulss mulsd subps subpd subss subsd
    minps minpd minss minsd divps divpd divss divsd maxps maxpd maxss maxsd
    cvtps2pd cvtpd2ps cvtss2sd cvtsd2ss cvtdq2ps cvtps2dq cvttps2dq cvttpd2dq cvtdq2pd cvtpd2dq
    punpcklbw punpcklwd punpckldq punpcklqdq punpckhbw punpckhwd punpckhdq punpckhqdq
    packsswb packuswb packssdw packusdw pcmpgtb pcmpgtw pcmpgtd pcmpgtq
    pcmpeqb pcmpeqw pcmpeqd pcmpeqq movd movq movdqa movdqu lddqu movntdq movntdqa maskmovdqu
    pshufd pshufhw pshuflw psrlw psrld psrlq psraw psrad psllw pslld psllq psrldq pslldq
    haddpd haddps hsubpd hsubps addsubpd addsubps
    cmpps cmppd cmpss cmpsd pinsrw pextrw shufps shufpd pmovmskb
    paddb paddw paddd paddq psubb psubw psubd psubq
    paddsb paddsw paddusb paddusw psubsb psubsw psubusb psubusw
    pminub pminsw pmaxub pmaxsw pminsb pminsd pminuw pminud pmaxsb pmaxsd pmaxuw pmaxud
    pand pandn por pxor pavgb pavgw pmullw pmulhuw pmulhw pmuludq pmaddwd psadbw
    pshufb phaddw phaddd phaddsw pmaddubsw phsubw phsubd phsubsw psignb psignw psignd pmulhrsw
    pblendvb blendvps blendvpd ptest pabsb pabsw pabsd
    pmovsxbw pmovsxbd pmovsxbq pmovsxwd pmovsxwq pmovsxdq
    pmovzxbw pmovzxbd pmovzxbq pmovzxwd pmovzxwq pmovzxdq
    pmuldq pmulld phminposuw roundps roundpd roundss roundsd blendps blendpd pblendw palignr
    pextrb pextrd pextrq extractps pinsrb pinsrd pinsrq insertps dpps dppd mpsadbw pclmulqdq
    pcmpestrm pcmpestri pcmpistrm pcmpistri
    fadd fmul fcom fcomp fsub fsubr fdiv fdivr fiadd fimul ficom ficomp fisub fisubr fidiv fidivr
    faddp fmulp fcompp fsubp fsubrp fdivp fdivrp fucom fucomp fucompp fcomi fcomip fucomi fucomip
    fcmovcc fld fild fst fstp fist fistp fisttp fxch fchs fabs ftst fxam
    fld1 fldl2t fldl2e fldpi fldlg2 fldln2 fldz fsqrt frndint fprem fprem1 fscale fxtract
    ffree ffreep fincstp fdecstp fnop fwait fninit fnclex fldcw fnstcw fnstsw fldenv fnstenv fnsave frstor
}

impl Op {
    /// SSE operations whose 16-byte memory operand may be unaligned.
    pub(crate) fn allows_unaligned(self) -> bool {
        use Op::*;
        matches!(self, movups | movupd | movdqu | lddqu | pcmpestrm | pcmpestri | pcmpistrm | pcmpistri)
    }

    pub(crate) fn is_x87(self) -> bool {
        self as u16 >= Op::fadd as u16
    }

    pub fn is_string(self) -> bool {
        matches!(self, Op::movs | Op::cmps | Op::stos | Op::lods | Op::scas)
    }
}

/// Base register value meaning RIP-relative addressing.
pub const RIP: u8 = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Seg {
    #[default]
    None,
    Fs,
    Gs,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mem {
    /// 0-15, or [`RIP`].
    pub base: Option<u8>,
    pub index: Option<u8>,
    /// Log2 of the scale.
    pub scale: u8,
    pub disp: i64,
    pub seg: Seg,
    /// Address size in bytes, to which the computation is truncated.
    pub width: u8,
}

/// Operand sizes are in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Operand {
    #[default]
    None,
    Reg(u8, u8),
    /// AH, CH, DH or BH, numbered from zero.
    High(u8),
    Xmm(u8),
    /// x87 register, relative to the top of the stack.
    St(u8),
    /// Segment register: ES, CS, SS, DS, FS or GS.
    Seg(u8),
    /// The location described by [`Instr::mem`].
    Mem(u8),
    Imm(i64),
    /// Branch displacement from the next instruction.
    Rel(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instr {
    pub op: Op,
    pub len: u8,
    /// Operand size in bytes.
    pub size: u8,
    pub cond: u8,
    pub operands: [Operand; 4],
    pub mem: Mem,
    pub lock: bool,
    /// F3 and F2 prefixes; meaningful for string instructions only.
    pub rep: bool,
    pub repne: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// Not an instruction in this mode.
    Invalid,
    /// A real instruction of this length that is not simulated.
    Unsupported(u8),
    /// The bytes end before the instruction does.
    Truncated,
}
use DecodeError::*;
type Result<T> = std::result::Result<T, DecodeError>;

/// Decode the instruction at the start of `bytes`.
pub fn decode(bytes: &[u8], mode: Mode) -> Result<Instr> {
    let long = mode == Mode::Bits64;
    let mut d = Decoder {
        bytes,
        long,
        pos: 0,
        rex: 0,
        has_rex: false,
        p66: false,
        rep: false,
        repne: false,
        lock: false,
        mem: Mem { width: if long { 8 } else { 4 }, ..Mem::default() },
    };
    d.instruction()
}

struct Decoder<'a> {
    bytes: &'a [u8],
    /// 64-bit mode.
    long: bool,
    pos: usize,
    rex: u8,
    has_rex: bool,
    p66: bool,
    rep: bool,
    repne: bool,
    lock: bool,
    mem: Mem,
}

#[derive(Clone, Copy)]
struct ModRm {
    /// Register field, extended with REX.R.
    reg: u8,
    /// The rm register extended with REX.B, or `None` for memory.
    rm: Option<u8>,
}

impl ModRm {
    /// The register field as an opcode extension.
    fn ext(self) -> u8 {
        self.reg & 7
    }
}

/// Operand forms of SSE instructions. Sizes are in bytes.
#[derive(Clone, Copy)]
enum Form {
    N,
    /// XMM register in the reg field.
    V,
    /// XMM register or memory.
    W(u8),
    /// XMM register in the rm field, memory not allowed.
    U,
    /// General register in the reg field: 4 bytes, or following REX.W.
    G,
    Gy,
    /// General register (4 bytes) or memory of the given size.
    E(u8),
    /// General register or memory, following REX.W.
    Ey,
    M(u8),
    I,
    /// Implicit XMM0.
    X0,
}

const ALU: [Op; 8] = [Op::add, Op::or, Op::adc, Op::sbb, Op::and, Op::sub, Op::xor, Op::cmp];
const SHIFT: [Op; 8] = [Op::rol, Op::ror, Op::rcl, Op::rcr, Op::shl, Op::shr, Op::shl, Op::sar];

impl Decoder<'_> {
    fn u8(&mut self) -> Result<u8> {
        if self.pos == 15 {
            return Err(Invalid);
        }
        let b = *self.bytes.get(self.pos).ok_or(Truncated)?;
        self.pos += 1;
        Ok(b)
    }

    /// Sign-extended immediate of 1, 2, 4 or 8 bytes.
    fn imm(&mut self, size: u8) -> Result<i64> {
        let mut v = 0u64;
        for i in 0..size {
            v |= (self.u8()? as u64) << (8 * i);
        }
        let shift = 64 - 8 * size as u32;
        Ok((v << shift) as i64 >> shift)
    }

    /// Immediate for an operand of `size` bytes; at most 32 bits are encoded.
    fn imm_z(&mut self, size: u8) -> Result<Operand> {
        self.imm(size.min(4)).map(Operand::Imm)
    }

    fn uimm8(&mut self) -> Result<Operand> {
        Ok(Operand::Imm(self.u8()? as i64))
    }

    fn w(&self) -> bool {
        self.rex & 8 != 0
    }

    fn opsize(&self) -> u8 {
        if self.w() {
            8
        } else if self.p66 {
            2
        } else {
            4
        }
    }

    /// Operand size of stack instructions, and of branches in 32-bit mode.
    fn stack_size(&self) -> u8 {
        match (self.p66 && !self.w(), self.long) {
            (true, _) => 2,
            (_, true) => 8,
            (_, false) => 4,
        }
    }

    /// Operand size of branches. In 64-bit mode they ignore the prefix.
    fn branch_size(&self) -> u8 {
        if self.long { 8 } else { self.stack_size() }
    }

    /// Displacement of a near branch that is not a short one.
    fn rel(&mut self) -> Result<Operand> {
        self.imm(self.branch_size().min(4)).map(Operand::Rel)
    }

    fn gpr(&self, n: u8, size: u8) -> Operand {
        if size == 1 && !self.has_rex && (4..8).contains(&n) {
            Operand::High(n - 4)
        } else {
            Operand::Reg(n, size)
        }
    }

    fn modrm(&mut self) -> Result<ModRm> {
        let b = self.u8()?;
        let (md, rm) = (b >> 6, b & 7);
        let reg = b >> 3 & 7 | (self.rex & 4) << 1;
        let b_ext = (self.rex & 1) << 3;
        if md == 3 {
            return Ok(ModRm { reg, rm: Some(rm | b_ext) });
        }
        if self.mem.width == 2 {
            return self.modrm16(md, rm, reg);
        }
        let mut disp_size = [0, 1, 4][md as usize];
        if rm == 4 {
            let sib = self.u8()?;
            let index = sib >> 3 & 7 | (self.rex & 2) << 2;
            self.mem.scale = sib >> 6;
            self.mem.index = (index != 4).then_some(index);
            if sib & 7 == 5 && md == 0 {
                disp_size = 4;
            } else {
                self.mem.base = Some(sib & 7 | b_ext);
            }
        } else if rm == 5 && md == 0 {
            self.mem.base = self.long.then_some(RIP);
            disp_size = 4;
        } else {
            self.mem.base = Some(rm | b_ext);
        }
        if disp_size != 0 {
            self.mem.disp = self.imm(disp_size)?;
        }
        Ok(ModRm { reg, rm: None })
    }

    /// The address forms of 16-bit addressing.
    fn modrm16(&mut self, md: u8, rm: u8, reg: u8) -> Result<ModRm> {
        const BX: u8 = 3;
        const BP: u8 = 5;
        const SI: u8 = 6;
        const DI: u8 = 7;
        let (base, index) = [
            (BX, Some(SI)), (BX, Some(DI)), (BP, Some(SI)), (BP, Some(DI)), (SI, None), (DI, None),
            (BP, None), (BX, None),
        ][rm as usize];
        let absolute = md == 0 && rm == 6;
        (self.mem.base, self.mem.index) = ((!absolute).then_some(base), index);
        let size = if absolute { 2 } else { md };
        if size != 0 {
            self.mem.disp = self.imm(size)?;
        }
        Ok(ModRm { reg, rm: None })
    }

    fn rm(&self, m: ModRm, size: u8) -> Operand {
        m.rm.map_or(Operand::Mem(size), |n| self.gpr(n, size))
    }

    fn finish(&self, op: Op, size: u8, operands: &[Operand]) -> Result<Instr> {
        let mut all = [Operand::None; 4];
        all[..operands.len()].copy_from_slice(operands);
        if self.lock {
            use Op::*;
            let lockable = matches!(
                op,
                add | or | adc | sbb | and | sub | xor | inc | dec | not | neg | bts | btr | btc
                    | xadd | xchg | cmpxchg | cmpxchg8b | cmpxchg16b
            );
            if !lockable || !matches!(all[0], Operand::Mem(_)) {
                return Err(Invalid);
            }
        }
        Ok(Instr {
            op,
            len: self.pos as u8,
            size,
            cond: 0,
            operands: all,
            mem: self.mem,
            lock: self.lock,
            rep: self.rep,
            repne: self.repne,
        })
    }

    fn conditional(&self, op: Op, cond: u8, size: u8, operands: &[Operand]) -> Result<Instr> {
        Ok(Instr { cond: cond & 15, ..self.finish(op, size, operands)? })
    }

    fn unsupported<T>(&self) -> Result<T> {
        Err(Unsupported(self.pos as u8))
    }

    /// An instruction with a ModRM byte that is not simulated.
    fn unsupported_modrm<T>(&mut self) -> Result<T> {
        self.modrm()?;
        self.unsupported()
    }

    fn instruction(&mut self) -> Result<Instr> {
        let opcode = loop {
            let b = self.u8()?;
            match b {
                0x66 => self.p66 = true,
                0x67 => self.mem.width = if self.long { 4 } else { 2 },
                0xf0 => self.lock = true,
                0xf2 => (self.repne, self.rep) = (true, false),
                0xf3 => (self.repne, self.rep) = (false, true),
                0x26 | 0x2e | 0x36 | 0x3e => {} // no effect with flat segments
                0x64 => self.mem.seg = Seg::Fs,
                0x65 => self.mem.seg = Seg::Gs,
                0x40..=0x4f if self.long => {
                    (self.rex, self.has_rex) = (b & 15, true);
                    continue;
                }
                _ => break b,
            }
            // REX counts only directly before the opcode.
            (self.rex, self.has_rex) = (0, false);
        };
        self.one_byte(opcode)
    }

    fn one_byte(&mut self, opcode: u8) -> Result<Instr> {
        use Operand::{Imm, Mem as M, Rel};
        let z = self.opsize();
        // For the many opcodes whose bit 0 selects between bytes and full operands.
        let s = if opcode & 1 == 0 { 1 } else { z };
        let low = opcode & 7 | (self.rex & 1) << 3;
        match opcode {
            0x00..=0x3f if opcode & 7 < 6 => {
                let op = ALU[(opcode >> 3) as usize];
                match opcode & 7 {
                    0 | 1 => {
                        let m = self.modrm()?;
                        self.finish(op, s, &[self.rm(m, s), self.gpr(m.reg, s)])
                    }
                    2 | 3 => {
                        let m = self.modrm()?;
                        self.finish(op, s, &[self.gpr(m.reg, s), self.rm(m, s)])
                    }
                    _ => {
                        let imm = self.imm_z(s)?;
                        self.finish(op, s, &[Operand::Reg(0, s), imm])
                    }
                }
            }
            0x0f => self.two_byte(),
            0x06..=0x62 | 0x82 | 0x9a | 0xc4..=0xc5 | 0xce | 0xd4..=0xd6 | 0xea
                if !self.long && !(0x50..0x60).contains(&opcode) && !self.is_vector(opcode) =>
            {
                self.legacy(opcode)
            }
            0x50..=0x57 => self.finish(Op::push, self.stack_size(), &[Operand::Reg(low, self.stack_size())]),
            0x58..=0x5f => self.finish(Op::pop, self.stack_size(), &[Operand::Reg(low, self.stack_size())]),
            0x62 => self.evex(),
            0x63 if !self.long => {
                let m = self.modrm()?;
                self.finish(Op::arpl, 2, &[self.rm(m, 2), self.gpr(m.reg, 2)])
            }
            0x63 => {
                let m = self.modrm()?;
                self.finish(Op::movsxd, z, &[self.gpr(m.reg, z), self.rm(m, z.min(4))])
            }
            0x68 | 0x6a => {
                let size = self.stack_size();
                let imm = Imm(self.imm(if opcode == 0x6a { 1 } else { size.min(4) })?);
                self.finish(Op::push, size, &[imm])
            }
            0x69 | 0x6b => {
                let m = self.modrm()?;
                let imm = if opcode == 0x6b { Imm(self.imm(1)?) } else { self.imm_z(z)? };
                self.finish(Op::imul, z, &[self.gpr(m.reg, z), self.rm(m, z), imm])
            }
            0x6c | 0x6d => self.finish(Op::in_, s, &[]),
            0x6e | 0x6f => self.finish(Op::out, s, &[]),
            0x70..=0x7f => {
                let rel = Rel(self.imm(1)?);
                self.conditional(Op::jcc, opcode, self.branch_size(), &[rel])
            }
            0x80 | 0x81 | 0x83 => {
                let m = self.modrm()?;
                let imm = if opcode == 0x83 { Imm(self.imm(1)?) } else { self.imm_z(s)? };
                self.finish(ALU[m.ext() as usize], s, &[self.rm(m, s), imm])
            }
            0x84..=0x87 => {
                let m = self.modrm()?;
                let op = if opcode < 0x86 { Op::test } else { Op::xchg };
                self.finish(op, s, &[self.rm(m, s), self.gpr(m.reg, s)])
            }
            0x88 | 0x89 => {
                let m = self.modrm()?;
                self.finish(Op::mov, s, &[self.rm(m, s), self.gpr(m.reg, s)])
            }
            0x8a | 0x8b => {
                let m = self.modrm()?;
                self.finish(Op::mov, s, &[self.gpr(m.reg, s), self.rm(m, s)])
            }
            0x8d => {
                let m = self.modrm()?;
                if m.rm.is_some() {
                    return Err(Invalid);
                }
                self.finish(Op::lea, z, &[self.gpr(m.reg, z), M(z)])
            }
            0x8c | 0x8e => {
                let m = self.modrm()?;
                let n = m.ext();
                // There are six segment registers, and CS cannot be written.
                if n > 5 || n == 1 && opcode == 0x8e {
                    return Err(Invalid);
                }
                if opcode == 0x8c {
                    let size = if m.rm.is_some() { z } else { 2 };
                    self.finish(Op::mov, size, &[self.rm(m, size), Operand::Seg(n)])
                } else {
                    let size = if m.rm.is_some() { z } else { 2 };
                    self.finish(Op::mov, size, &[Operand::Seg(n), self.rm(m, size)])
                }
            }
            0x8f => {
                if self.bytes.get(self.pos).is_some_and(|b| b & 31 >= 8) {
                    return self.xop();
                }
                let m = self.modrm()?;
                if m.ext() != 0 {
                    return Err(Invalid);
                }
                let size = self.stack_size();
                self.finish(Op::pop, size, &[self.rm(m, size)])
            }
            0x90 if self.rep => self.finish(Op::pause, 0, &[]),
            0x90 if self.rex & 1 == 0 && z != 2 => self.finish(Op::nop, 0, &[]),
            0x90..=0x97 => self.finish(Op::xchg, z, &[Operand::Reg(low, z), Operand::Reg(0, z)]),
            0x98 => self.finish(Op::cbw, z, &[]),
            0x99 => self.finish(Op::cwd, z, &[]),
            0x9b => self.finish(Op::fwait, 0, &[]),
            0x9c => self.finish(Op::pushf, self.stack_size(), &[]),
            0x9d => self.finish(Op::popf, self.stack_size(), &[]),
            0x9e => self.finish(Op::sahf, 1, &[]),
            0x9f => self.finish(Op::lahf, 1, &[]),
            0xa0..=0xa3 => {
                self.mem.disp = self.imm(self.mem.width)?;
                let (a, m) = (Operand::Reg(0, s), M(s));
                self.finish(if self.long { Op::movabs } else { Op::mov }, s, &if opcode < 0xa2 { [a, m] } else { [m, a] })
            }
            0xa4 | 0xa5 => self.finish(Op::movs, s, &[]),
            0xa6 | 0xa7 => self.finish(Op::cmps, s, &[]),
            0xa8 | 0xa9 => {
                let imm = self.imm_z(s)?;
                self.finish(Op::test, s, &[Operand::Reg(0, s), imm])
            }
            0xaa | 0xab => self.finish(Op::stos, s, &[]),
            0xac | 0xad => self.finish(Op::lods, s, &[]),
            0xae | 0xaf => self.finish(Op::scas, s, &[]),
            0xb0..=0xb7 => {
                let imm = Imm(self.imm(1)?);
                self.finish(Op::mov, 1, &[self.gpr(low, 1), imm])
            }
            0xb8..=0xbf => {
                let imm = Imm(self.imm(z)?);
                self.finish(if z == 8 { Op::movabs } else { Op::mov }, z, &[Operand::Reg(low, z), imm])
            }
            0xc0 | 0xc1 => {
                let m = self.modrm()?;
                let imm = self.uimm8()?;
                self.finish(SHIFT[m.ext() as usize], s, &[self.rm(m, s), imm])
            }
            0xd0..=0xd3 => {
                let m = self.modrm()?;
                let count = if opcode < 0xd2 { Imm(1) } else { Operand::Reg(1, 1) };
                self.finish(SHIFT[m.ext() as usize], s, &[self.rm(m, s), count])
            }
            0xc2 => {
                let n = Imm(self.imm(2)? & 0xffff);
                self.finish(Op::ret, self.branch_size(), &[n])
            }
            0xc3 => self.finish(Op::ret, self.branch_size(), &[]),
            0xc4 | 0xc5 => self.vex(opcode),
            0xc6 | 0xc7 => {
                let m = self.modrm()?;
                let imm = self.imm_z(s)?;
                match m.ext() {
                    0 => self.finish(Op::mov, s, &[self.rm(m, s), imm]),
                    7 if m.rm == Some(0) => self.unsupported(), // XBEGIN, XABORT
                    _ => Err(Invalid),
                }
            }
            0xc8 => {
                let size = Imm(self.imm(2)? & 0xffff);
                let level = self.uimm8()?;
                self.finish(Op::enter, self.stack_size(), &[size, level])
            }
            0xc9 => self.finish(Op::leave, self.stack_size(), &[]),
            0xca => {
                self.imm(2)?;
                self.unsupported()
            }
            0xcb | 0xcf | 0xf1 => self.unsupported(), // far return, IRET, INT1
            0xcc => self.finish(Op::int3, 0, &[]),
            0xcd => {
                let n = self.uimm8()?;
                self.finish(Op::int, 0, &[n])
            }
            0xd7 => self.finish(Op::xlat, 1, &[]),
            0xd8..=0xdf => self.x87(opcode),
            0xe0..=0xe3 => {
                let op = [Op::loopne, Op::loope, Op::loop_, Op::jrcxz][(opcode & 3) as usize];
                let rel = Rel(self.imm(1)?);
                self.finish(op, self.branch_size(), &[rel])
            }
            0xe4..=0xe7 => {
                self.u8()?;
                self.finish(if opcode < 0xe6 { Op::in_ } else { Op::out }, s, &[])
            }
            0xe8 | 0xe9 => {
                let rel = self.rel()?;
                self.finish(if opcode == 0xe8 { Op::call } else { Op::jmp }, self.branch_size(), &[rel])
            }
            0xeb => {
                let rel = Rel(self.imm(1)?);
                self.finish(Op::jmp, self.branch_size(), &[rel])
            }
            0xec | 0xed => self.finish(Op::in_, s, &[]),
            0xee | 0xef => self.finish(Op::out, s, &[]),
            0xf4 => self.finish(Op::hlt, 0, &[]),
            0xf5 => self.finish(Op::cmc, 0, &[]),
            0xf6 | 0xf7 => {
                let m = self.modrm()?;
                let rm = self.rm(m, s);
                match m.ext() {
                    0 | 1 => {
                        let imm = self.imm_z(s)?;
                        self.finish(Op::test, s, &[rm, imm])
                    }
                    n => {
                        let op = [Op::not, Op::neg, Op::mul, Op::imul, Op::div, Op::idiv][n as usize - 2];
                        self.finish(op, s, &[rm])
                    }
                }
            }
            0xf8 => self.finish(Op::clc, 0, &[]),
            0xf9 => self.finish(Op::stc, 0, &[]),
            0xfa => self.finish(Op::cli, 0, &[]),
            0xfb => self.finish(Op::sti, 0, &[]),
            0xfc => self.finish(Op::cld, 0, &[]),
            0xfd => self.finish(Op::std, 0, &[]),
            0xfe | 0xff => {
                let m = self.modrm()?;
                let near = self.branch_size();
                match (m.ext(), opcode) {
                    (0, _) => self.finish(Op::inc, s, &[self.rm(m, s)]),
                    (1, _) => self.finish(Op::dec, s, &[self.rm(m, s)]),
                    (2, 0xff) => self.finish(Op::call, near, &[self.rm(m, near)]),
                    (4, 0xff) => self.finish(Op::jmp, near, &[self.rm(m, near)]),
                    (6, 0xff) => {
                        let size = self.stack_size();
                        self.finish(Op::push, size, &[self.rm(m, size)])
                    }
                    (3 | 5, 0xff) if m.rm.is_none() => self.unsupported(), // far call and jump
                    _ => Err(Invalid),
                }
            }
            _ => Err(Invalid),
        }
    }

    fn x87(&mut self, opcode: u8) -> Result<Instr> {
        use Op::*;
        const ARITH: [Op; 8] = [fadd, fmul, fcom, fcomp, fsub, fsubr, fdiv, fdivr];
        const INTEGER: [Op; 8] = [fiadd, fimul, ficom, ficomp, fisub, fisubr, fidiv, fidivr];
        // With ST(i) as destination the reversed forms trade places.
        const REVERSED: [Op; 8] = [fadd, fmul, nop, nop, fsubr, fsub, fdivr, fdiv];
        const POPPING: [Op; 8] = [faddp, fmulp, nop, nop, fsubrp, fsubp, fdivrp, fdivp];
        const D9: [Op; 32] = [
            fchs, fabs, nop, nop, ftst, fxam, nop, nop, fld1, fldl2t, fldl2e, fldpi, fldlg2, fldln2, fldz,
            nop, nop, nop, nop, nop, fxtract, fprem1, fdecstp, fincstp, fprem, nop, fsqrt, nop, frndint,
            fscale, nop, nop,
        ];
        let m = self.modrm()?;
        let n = m.ext() as usize;
        let Some(rm) = m.rm else {
            let (op, size) = match (opcode, n) {
                (0xd8, _) => (ARITH[n], 4),
                (0xdc, _) => (ARITH[n], 8),
                (0xda, _) => (INTEGER[n], 4),
                (0xde, _) => (INTEGER[n], 2),
                (0xd9 | 0xdd, 0 | 2 | 3) => ([fld, nop, fst, fstp][n], if opcode == 0xd9 { 4 } else { 8 }),
                (0xd9, 4) => (fldenv, 0),
                (0xd9, 5) => (fldcw, 2),
                (0xd9, 6) => (fnstenv, 0),
                (0xd9, 7) => (fnstcw, 2),
                (0xdb, 0..=3) => ([fild, fisttp, fist, fistp][n], 4),
                (0xdb, 5) => (fld, 10),
                (0xdb, 7) => (fstp, 10),
                (0xdd, 1) => (fisttp, 8),
                (0xdd, 4) => (frstor, 0),
                (0xdd, 6) => (fnsave, 0),
                (0xdd, 7) => (fnstsw, 2),
                (0xdf, 0..=3) => ([fild, fisttp, fist, fistp][n], 2),
                (0xdf, 5) => (fild, 8),
                (0xdf, 7) => (fistp, 8),
                (0xdf, _) => return self.unsupported(), // FBLD, FBSTP
                _ => return Err(Invalid),
            };
            // 14- and 94-byte environments are a relic of 16-bit mode.
            if size == 0 && self.p66 {
                return self.unsupported();
            }
            return self.finish(op, size, &[Operand::Mem(size)]);
        };
        let i = Operand::St(rm & 7);
        let top = Operand::St(0);
        let low = n << 3 & 0x18 | (rm & 7) as usize;
        match (opcode, n) {
            (0xd8, 2 | 3) => self.finish(ARITH[n], 0, &[i]),
            (0xd8, _) => self.finish(ARITH[n], 0, &[top, i]),
            (0xdc, 0 | 1 | 4..=7) => self.finish(REVERSED[n], 0, &[i, top]),
            (0xde, 0 | 1 | 4..=7) => self.finish(POPPING[n], 0, &[i, top]),
            (0xde, 3) if rm & 7 == 1 => self.finish(fcompp, 0, &[]),
            (0xd9, 0) => self.finish(fld, 0, &[i]),
            (0xd9, 1) => self.finish(fxch, 0, &[i]),
            (0xd9, 2) if rm & 7 == 0 => self.finish(fnop, 0, &[]),
            (0xd9, 4..=7) => match D9[low] {
                nop if n >= 6 => self.unsupported(), // transcendental functions
                nop => Err(Invalid),
                op => self.finish(op, 0, &[]),
            },
            // B, E, BE and U, which is the condition P, then their opposites.
            (0xda | 0xdb, 0..=3) => {
                let cond = [2, 4, 6, 10][n] | opcode & 1;
                self.conditional(fcmovcc, cond, 0, &[top, i])
            }
            (0xda, 5) if rm & 7 == 1 => self.finish(fucompp, 0, &[]),
            (0xdb, 4) if rm & 7 == 2 => self.finish(fnclex, 0, &[]),
            (0xdb, 4) if rm & 7 == 3 => self.finish(fninit, 0, &[]),
            (0xdb, 5) => self.finish(fucomi, 0, &[top, i]),
            (0xdb, 6) => self.finish(fcomi, 0, &[top, i]),
            (0xdd, 0) => self.finish(ffree, 0, &[i]),
            (0xdd, 2) => self.finish(fst, 0, &[i]),
            (0xdd, 3) => self.finish(fstp, 0, &[i]),
            (0xdd, 4) => self.finish(fucom, 0, &[i]),
            (0xdd, 5) => self.finish(fucomp, 0, &[i]),
            (0xdf, 0) => self.finish(ffreep, 0, &[i]),
            (0xdf, 4) if rm & 7 == 0 => self.finish(fnstsw, 2, &[Operand::Reg(0, 2)]),
            (0xdf, 5) => self.finish(fucomip, 0, &[top, i]),
            (0xdf, 6) => self.finish(fcomip, 0, &[top, i]),
            _ => Err(Invalid),
        }
    }

    /// Opcodes shared by VEX and EVEX prefixes and by instructions with a memory operand.
    fn is_vector(&self, opcode: u8) -> bool {
        matches!(opcode, 0x62 | 0xc4 | 0xc5) && self.bytes.get(self.pos).is_some_and(|b| b >> 6 == 3)
    }

    /// One-byte instructions that do not exist in 64-bit mode.
    fn legacy(&mut self, opcode: u8) -> Result<Instr> {
        let z = self.opsize();
        match opcode {
            0x06 | 0x0e | 0x16 | 0x1e => {
                self.finish(Op::push, self.stack_size(), &[Operand::Seg(opcode >> 3)])
            }
            0x07 | 0x17 | 0x1f => self.finish(Op::pop, self.stack_size(), &[Operand::Seg(opcode >> 3)]),
            0x27 => self.finish(Op::daa, 1, &[]),
            0x2f => self.finish(Op::das, 1, &[]),
            0x37 => self.finish(Op::aaa, 1, &[]),
            0x3f => self.finish(Op::aas, 1, &[]),
            0x40..=0x47 => self.finish(Op::inc, z, &[Operand::Reg(opcode & 7, z)]),
            0x48..=0x4f => self.finish(Op::dec, z, &[Operand::Reg(opcode & 7, z)]),
            0x60 => self.finish(Op::pusha, z, &[]),
            0x61 => self.finish(Op::popa, z, &[]),
            0x82 => {
                let m = self.modrm()?;
                let imm = Operand::Imm(self.imm(1)?);
                self.finish(ALU[m.ext() as usize], 1, &[self.rm(m, 1), imm])
            }
            0x62 | 0xc4 | 0xc5 => {
                let m = self.modrm()?;
                let op = match opcode {
                    0x62 => Op::bound,
                    0xc4 => Op::les,
                    _ => Op::lds,
                };
                self.finish(op, z, &[Operand::Reg(m.reg, z), Operand::Mem(0)])
            }
            0x9a | 0xea => {
                self.imm(z)?;
                self.imm(2)?;
                self.unsupported() // far call and jump
            }
            0xce => self.finish(Op::into, 0, &[]),
            0xd4 | 0xd5 => {
                let base = self.uimm8()?;
                self.finish(if opcode == 0xd4 { Op::aam } else { Op::aad }, 1, &[base])
            }
            0xd6 => self.finish(Op::salc, 1, &[]),
            _ => Err(Invalid),
        }
    }

    /// Mandatory prefix of SSE instructions: none, 66, F3 or F2.
    fn mandatory(&self) -> u8 {
        if self.rep {
            2
        } else if self.repne {
            3
        } else {
            self.p66 as u8
        }
    }

    fn two_byte(&mut self) -> Result<Instr> {
        use Operand::{Imm, Mem as M};
        let opcode = self.u8()?;
        let z = self.opsize();
        let s = if opcode & 1 == 0 { 1 } else { z };
        match opcode {
            0x00 | 0x02 | 0x03 | 0x20..=0x23 => self.unsupported_modrm(),
            0x01 => {
                let m = self.modrm()?;
                match self.bytes[self.pos - 1] {
                    0xd0 => self.finish(Op::xgetbv, 0, &[]),
                    0xf9 => self.finish(Op::rdtscp, 0, &[]),
                    _ if m.rm.is_none() && m.ext() == 5 => Err(Invalid),
                    _ => self.unsupported(),
                }
            }
            0x05 if self.long => self.finish(Op::syscall, 0, &[]),
            0x05 => self.unsupported(),
            0x06..=0x09 | 0x30 | 0x32..=0x35 | 0x37 | 0x77 | 0xaa => self.unsupported(),
            0x0b => self.finish(Op::ud2, 0, &[]),
            0x0d | 0x18 => {
                // PREFETCHW hints are numbered from 8.
                let base = if opcode == 0x0d { 8 } else { 0 };
                let m = self.modrm()?;
                match m.rm {
                    None => self.finish(Op::prefetch, m.ext() | base, &[M(1)]),
                    Some(_) => self.finish(Op::nop, z, &[self.rm(m, z)]),
                }
            }
            0x1a | 0x1b => self.unsupported_modrm(), // MPX
            0x19..=0x1f => {
                let m = self.modrm()?;
                match self.bytes[self.pos - 1] {
                    0xfa if opcode == 0x1e && self.rep => return self.finish(Op::endbr64, 0, &[]),
                    0xfb if opcode == 0x1e && self.rep => return self.finish(Op::endbr32, 0, &[]),
                    _ => {}
                }
                self.finish(Op::nop, z, &[self.rm(m, z)])
            }
            0x31 => self.finish(Op::rdtsc, 0, &[]),
            0x38 => self.map_38(),
            0x3a => {
                let opcode = self.u8()?;
                self.sse(3, opcode)
            }
            0x40..=0x4f => {
                let m = self.modrm()?;
                self.conditional(Op::cmovcc, opcode, z, &[self.gpr(m.reg, z), self.rm(m, z)])
            }
            0x80..=0x8f => {
                let rel = self.rel()?;
                self.conditional(Op::jcc, opcode, self.branch_size(), &[rel])
            }
            0x90..=0x9f => {
                let m = self.modrm()?;
                self.conditional(Op::setcc, opcode, 1, &[self.rm(m, 1)])
            }
            0xa0 | 0xa1 | 0xa8 | 0xa9 => {
                let op = if opcode & 1 == 0 { Op::push } else { Op::pop };
                self.finish(op, self.stack_size(), &[Operand::Seg(4 + (opcode >> 3 & 1))])
            }
            0xa2 => self.finish(Op::cpuid, 0, &[]),
            0xa3 | 0xab | 0xb3 | 0xbb => {
                let m = self.modrm()?;
                let op = [Op::bt, Op::bts, Op::btr, Op::btc][(opcode >> 3 & 3) as usize];
                self.finish(op, z, &[self.rm(m, z), self.gpr(m.reg, z)])
            }
            0xba => {
                let m = self.modrm()?;
                let imm = self.uimm8()?;
                if m.ext() < 4 {
                    return Err(Invalid);
                }
                let op = [Op::bt, Op::bts, Op::btr, Op::btc][(m.ext() & 3) as usize];
                self.finish(op, z, &[self.rm(m, z), imm])
            }
            0xa4 | 0xa5 | 0xac | 0xad => {
                let m = self.modrm()?;
                let count = if opcode & 1 == 0 { self.uimm8()? } else { Operand::Reg(1, 1) };
                let op = if opcode < 0xa8 { Op::shld } else { Op::shrd };
                self.finish(op, z, &[self.rm(m, z), self.gpr(m.reg, z), count])
            }
            0xae => self.group_15(),
            0xaf => {
                let m = self.modrm()?;
                self.finish(Op::imul, z, &[self.gpr(m.reg, z), self.rm(m, z)])
            }
            0xb0 | 0xb1 | 0xc0 | 0xc1 => {
                let m = self.modrm()?;
                let op = if opcode < 0xc0 { Op::cmpxchg } else { Op::xadd };
                self.finish(op, s, &[self.rm(m, s), self.gpr(m.reg, s)])
            }
            0xb2 | 0xb4 | 0xb5 => {
                let m = self.modrm()?;
                if m.rm.is_some() {
                    return Err(Invalid);
                }
                let op = match opcode {
                    0xb2 => Op::lss,
                    0xb4 => Op::lfs,
                    _ => Op::lgs,
                };
                self.finish(op, z, &[Operand::Reg(m.reg, z), M(0)])
            }
            0xb6 | 0xb7 | 0xbe | 0xbf => {
                let m = self.modrm()?;
                let op = if opcode < 0xb8 { Op::movzx } else { Op::movsx };
                self.finish(op, z, &[self.gpr(m.reg, z), self.rm(m, 1 + (opcode & 1))])
            }
            0xb8 | 0xbc | 0xbd => {
                let op = match (opcode, self.rep) {
                    (0xb8, true) => Op::popcnt,
                    (0xb8, false) => return Err(Invalid),
                    (0xbc, false) => Op::bsf,
                    (0xbc, true) => Op::tzcnt,
                    (_, false) => Op::bsr,
                    (_, true) => Op::lzcnt,
                };
                let m = self.modrm()?;
                self.finish(op, z, &[self.gpr(m.reg, z), self.rm(m, z)])
            }
            0xb9 | 0xff => {
                self.modrm()?;
                Err(Invalid) // UD1, UD0
            }
            0xc3 if self.mandatory() == 0 => {
                let m = self.modrm()?;
                if m.rm.is_some() {
                    return Err(Invalid);
                }
                self.finish(Op::movnti, z, &[M(z), self.gpr(m.reg, z)])
            }
            0xc7 => {
                let m = self.modrm()?;
                match (m.ext(), m.rm) {
                    (1, None) if self.w() => self.finish(Op::cmpxchg16b, 16, &[M(16)]),
                    (1, None) => self.finish(Op::cmpxchg8b, 8, &[M(8)]),
                    (6, Some(_)) if !self.rep => self.finish(Op::rdrand, z, &[self.rm(m, z)]),
                    (7, Some(_)) if !self.rep => self.finish(Op::rdseed, z, &[self.rm(m, z)]),
                    (0 | 2, _) | (1, Some(_)) => Err(Invalid),
                    _ => self.unsupported(),
                }
            }
            0xc8..=0xcf => {
                let n = opcode & 7 | (self.rex & 1) << 3;
                self.finish(Op::bswap, z, &[Operand::Reg(n, z)])
            }
            0x71..=0x73 => {
                use Op::*;
                let m = self.modrm()?;
                let imm = Imm(self.u8()? as i64);
                let op = match (opcode, m.ext()) {
                    (0x71, 2) => psrlw,
                    (0x71, 4) => psraw,
                    (0x71, 6) => psllw,
                    (0x72, 2) => psrld,
                    (0x72, 4) => psrad,
                    (0x72, 6) => pslld,
                    (0x73, 2) => psrlq,
                    (0x73, 3) if self.p66 => psrldq,
                    (0x73, 6) => psllq,
                    (0x73, 7) if self.p66 => pslldq,
                    _ => return Err(Invalid),
                };
                match (m.rm, self.mandatory()) {
                    (Some(n), 1) => self.finish(op, 16, &[Operand::Xmm(n), imm]),
                    (Some(_), 0) => self.unsupported(), // MMX
                    _ => Err(Invalid),
                }
            }
            _ => self.sse(1, opcode),
        }
    }

    fn group_15(&mut self) -> Result<Instr> {
        let m = self.modrm()?;
        let n = self.gpr(m.rm.unwrap_or(0), if self.w() { 8 } else { 4 });
        match (m.ext(), m.rm, self.mandatory()) {
            (2, None, 0) => self.finish(Op::ldmxcsr, 4, &[Operand::Mem(4)]),
            (3, None, 0) => self.finish(Op::stmxcsr, 4, &[Operand::Mem(4)]),
            (7, None, 0 | 1) => self.finish(Op::clflush, 1, &[Operand::Mem(1)]),
            (0..=3, Some(_), 2) if !self.long => Err(Invalid),
            (0, Some(_), 2) => self.finish(Op::rdfsbase, 8, &[n]),
            (1, Some(_), 2) => self.finish(Op::rdgsbase, 8, &[n]),
            (2, Some(_), 2) => self.finish(Op::wrfsbase, 8, &[n]),
            (3, Some(_), 2) => self.finish(Op::wrgsbase, 8, &[n]),
            (5, Some(_), 0) => self.finish(Op::lfence, 0, &[]),
            (6, Some(_), 0) => self.finish(Op::mfence, 0, &[]),
            (7, Some(_), 0) => self.finish(Op::sfence, 0, &[]),
            _ => self.unsupported(), // FXSAVE and XSAVE families, CLWB, CET
        }
    }

    fn map_38(&mut self) -> Result<Instr> {
        let opcode = self.u8()?;
        let z = self.opsize();
        match (opcode, self.repne) {
            (0xf0 | 0xf1, true) => {
                let m = self.modrm()?;
                let src = if opcode == 0xf0 { 1 } else { z };
                let dst = if self.w() { 8 } else { 4 };
                self.finish(Op::crc32, src, &[Operand::Reg(m.reg, dst), self.rm(m, src)])
            }
            (0xf0 | 0xf1, false) => {
                let m = self.modrm()?;
                if m.rm.is_some() {
                    return Err(Invalid);
                }
                let (r, m) = (Operand::Reg(m.reg, z), Operand::Mem(z));
                self.finish(Op::movbe, z, &if opcode == 0xf0 { [r, m] } else { [m, r] })
            }
            (0xf6, _) if matches!(self.mandatory(), 1 | 2) => {
                let op = if self.rep { Op::adox } else { Op::adcx };
                let size = if self.w() { 8 } else { 4 };
                let m = self.modrm()?;
                self.finish(op, size, &[Operand::Reg(m.reg, size), self.rm(m, size)])
            }
            _ => self.sse(2, opcode),
        }
    }

    fn sse(&mut self, map: u8, opcode: u8) -> Result<Instr> {
        let m = self.modrm()?;
        let found = sse_table(map, opcode, self.mandatory(), m.rm.is_some(), self.w());
        let Some((op, forms)) = found else {
            // Skip the immediate of instructions that are known but not simulated.
            if map == 3 || matches!((map, opcode), (1, 0x70 | 0xc2 | 0xc4..=0xc6)) {
                self.u8()?;
            }
            return self.unsupported();
        };
        let y = if self.w() { 8 } else { 4 };
        let mut operands = [Operand::None; 4];
        for (operand, form) in operands.iter_mut().zip(forms) {
            *operand = match form {
                Form::N => Operand::None,
                Form::V => Operand::Xmm(m.reg),
                Form::W(n) => m.rm.map_or(Operand::Mem(n), Operand::Xmm),
                Form::U => Operand::Xmm(m.rm.ok_or(Invalid)?),
                Form::G => Operand::Reg(m.reg, 4),
                Form::Gy => Operand::Reg(m.reg, y),
                Form::E(n) => m.rm.map_or(Operand::Mem(n), |r| Operand::Reg(r, 4)),
                Form::Ey => m.rm.map_or(Operand::Mem(y), |r| Operand::Reg(r, y)),
                Form::M(n) if m.rm.is_none() => Operand::Mem(n),
                Form::M(_) => return Err(Invalid),
                Form::I => self.uimm8()?,
                Form::X0 => Operand::Xmm(0),
            };
        }
        self.finish(op, y, &operands)
    }

    /// VEX prefix: the BMI instructions are simulated, AVX is not.
    fn vex(&mut self, prefix: u8) -> Result<Instr> {
        if self.has_rex || self.p66 || self.rep || self.repne || self.lock {
            return Err(Invalid);
        }
        let b = self.u8()?;
        self.rex = (!b >> 7) << 2;
        let (map, last) = if prefix == 0xc4 {
            self.rex = !b >> 5;
            let last = self.u8()?;
            self.rex |= last >> 4 & 8;
            (b & 31, last)
        } else {
            (1, b)
        };
        // In 32-bit mode the bits for more registers and for 64-bit operands have no effect.
        self.has_rex = true;
        let mut vvvv = !last >> 3 & 15;
        if !self.long {
            (self.rex, vvvv) = (0, vvvv & 7);
        }
        let (long, pp) = (last & 4 != 0, last & 3);
        let opcode = self.u8()?;
        if map == 1 && opcode == 0x77 {
            return self.unsupported(); // VZEROUPPER
        }
        if !(1..=3).contains(&map) {
            return Err(Invalid);
        }
        let size = if self.w() { 8 } else { 4 };
        let m = self.modrm()?;
        let (reg, rm, v) = (Operand::Reg(m.reg, size), self.rm(m, size), Operand::Reg(vvvv, size));
        if !long {
            // Operand order: destination, first source, second source.
            match (map, opcode, pp) {
                (2, 0xf2, 0) => return self.finish(Op::andn, size, &[reg, v, rm]),
                (2, 0xf3, 0) if (1..=3).contains(&m.ext()) => {
                    let op = [Op::blsr, Op::blsmsk, Op::blsi][m.ext() as usize - 1];
                    return self.finish(op, size, &[v, rm]);
                }
                (2, 0xf5, 0) => return self.finish(Op::bzhi, size, &[reg, rm, v]),
                (2, 0xf5, 2) => return self.finish(Op::pext, size, &[reg, v, rm]),
                (2, 0xf5, 3) => return self.finish(Op::pdep, size, &[reg, v, rm]),
                (2, 0xf6, 3) => return self.finish(Op::mulx, size, &[reg, v, rm]),
                (2, 0xf7, _) => {
                    let op = [Op::bextr, Op::shlx, Op::sarx, Op::shrx][pp as usize];
                    return self.finish(op, size, &[reg, rm, v]);
                }
                (3, 0xf0, 3) => {
                    let imm = self.uimm8()?;
                    return self.finish(Op::rorx, size, &[reg, rm, imm]);
                }
                _ => {}
            }
        }
        if map == 3 || matches!((map, opcode), (1, 0x70..=0x73 | 0xc2 | 0xc4..=0xc6)) {
            self.u8()?;
        }
        self.unsupported()
    }

    /// AMD's XOP instructions are not simulated; only find the length.
    fn xop(&mut self) -> Result<Instr> {
        let map = self.u8()? & 31;
        self.u8()?;
        self.u8()?;
        self.modrm()?;
        match map {
            8 => self.imm(1)?,
            9 => 0,
            10 => self.imm(4)?,
            _ => return Err(Invalid),
        };
        self.unsupported()
    }

    /// AVX-512 is not simulated; only find the length.
    fn evex(&mut self) -> Result<Instr> {
        if self.has_rex || self.p66 || self.rep || self.repne || self.lock {
            return Err(Invalid);
        }
        let map = self.u8()? & 7;
        self.u8()?;
        self.u8()?;
        let opcode = self.u8()?;
        self.modrm()?;
        if map == 3 || matches!((map, opcode), (1, 0x70..=0x73 | 0xc2 | 0xc4..=0xc6)) {
            self.u8()?;
        }
        self.unsupported()
    }
}

/// SSE to SSE4.2 instructions. `map` is 1 for 0F, 2 for 0F38 and 3 for 0F3A; `p` is the
/// mandatory prefix: none, 66, F3, F2.
fn sse_table(map: u8, opcode: u8, p: u8, reg_form: bool, w: bool) -> Option<(Op, [Form; 3])> {
    use Form::*;
    use Op::*;
    const VW: [Form; 3] = [V, W(16), N];
    const WV: [Form; 3] = [W(16), V, N];
    const VWI: [Form; 3] = [V, W(16), I];
    // Packed single, packed double, scalar single and scalar double.
    let arith = |ops: [Op; 4]| (ops[p as usize], [V, W([16, 16, 4, 8][p as usize]), N]);
    // Packed single and double only.
    let pair = |a: Op, b: Op, forms: [Form; 3]| match p {
        0 => Some((a, forms)),
        1 => Some((b, forms)),
        _ => None,
    };
    if map == 1 {
        let found = match opcode {
            0x10 => arith([movups, movupd, movss, movsd]),
            0x11 => {
                let (op, [v, w, n]) = arith([movups, movupd, movss, movsd]);
                (op, [w, v, n])
            }
            0x12 => match p {
                0 if reg_form => (movhlps, [V, U, N]),
                0 => (movlps, [V, M(8), N]),
                1 => (movlpd, [V, M(8), N]),
                2 => (movsldup, VW),
                _ => (movddup, [V, W(8), N]),
            },
            0x13 => return pair(movlps, movlpd, [M(8), V, N]),
            0x14 => return pair(unpcklps, unpcklpd, VW),
            0x15 => return pair(unpckhps, unpckhpd, VW),
            0x16 => match p {
                0 if reg_form => (movlhps, [V, U, N]),
                0 => (movhps, [V, M(8), N]),
                1 => (movhpd, [V, M(8), N]),
                2 => (movshdup, VW),
                _ => return None,
            },
            0x17 => return pair(movhps, movhpd, [M(8), V, N]),
            0x28 => return pair(movaps, movapd, VW),
            0x29 => return pair(movaps, movapd, WV),
            0x2a if p >= 2 => ([cvtsi2ss, cvtsi2sd][p as usize - 2], [V, Ey, N]),
            0x2b => return pair(movntps, movntpd, [M(16), V, N]),
            0x2c if p == 2 => (cvttss2si, [Gy, W(4), N]),
            0x2c if p == 3 => (cvttsd2si, [Gy, W(8), N]),
            0x2d if p == 2 => (cvtss2si, [Gy, W(4), N]),
            0x2d if p == 3 => (cvtsd2si, [Gy, W(8), N]),
            0x2e if p == 0 => (ucomiss, [V, W(4), N]),
            0x2e if p == 1 => (ucomisd, [V, W(8), N]),
            0x2f if p == 0 => (comiss, [V, W(4), N]),
            0x2f if p == 1 => (comisd, [V, W(8), N]),
            0x50 => return pair(movmskps, movmskpd, [G, U, N]),
            0x51 => arith([sqrtps, sqrtpd, sqrtss, sqrtsd]),
            0x52 if p == 0 => (rsqrtps, VW),
            0x52 if p == 2 => (rsqrtss, [V, W(4), N]),
            0x53 if p == 0 => (rcpps, VW),
            0x53 if p == 2 => (rcpss, [V, W(4), N]),
            0x54 => return pair(andps, andpd, VW),
            0x55 => return pair(andnps, andnpd, VW),
            0x56 => return pair(orps, orpd, VW),
            0x57 => return pair(xorps, xorpd, VW),
            0x58 => arith([addps, addpd, addss, addsd]),
            0x59 => arith([mulps, mulpd, mulss, mulsd]),
            0x5a if p == 0 => (cvtps2pd, [V, W(8), N]),
            0x5a => arith([cvtps2pd, cvtpd2ps, cvtss2sd, cvtsd2ss]),
            0x5b if p < 3 => ([cvtdq2ps, cvtps2dq, cvttps2dq][p as usize], VW),
            0x5c => arith([subps, subpd, subss, subsd]),
            0x5d => arith([minps, minpd, minss, minsd]),
            0x5e => arith([divps, divpd, divss, divsd]),
            0x5f => arith([maxps, maxpd, maxss, maxsd]),
            0x6f if p == 1 => (movdqa, VW),
            0x6f if p == 2 => (movdqu, VW),
            0x7f if p == 1 => (movdqa, WV),
            0x7f if p == 2 => (movdqu, WV),
            0x6e if p == 1 => (if w { movq } else { movd }, [V, Ey, N]),
            0x7e if p == 1 => (if w { movq } else { movd }, [Ey, V, N]),
            0x7e if p == 2 => (movq, [V, W(8), N]),
            0xd6 if p == 1 => (movq, [W(8), V, N]),
            0x70 if p != 0 => ([pshufd, pshufhw, pshuflw][p as usize - 1], VWI),
            0x7c if p == 1 => (haddpd, VW),
            0x7c if p == 3 => (haddps, VW),
            0x7d if p == 1 => (hsubpd, VW),
            0x7d if p == 3 => (hsubps, VW),
            0xd0 if p == 1 => (addsubpd, VW),
            0xd0 if p == 3 => (addsubps, VW),
            0xc2 => {
                let (op, [v, w, _]) = arith([cmpps, cmppd, cmpss, cmpsd]);
                (op, [v, w, I])
            }
            0xc4 if p == 1 => (pinsrw, [V, E(2), I]),
            0xc5 if p == 1 => (pextrw, [G, U, I]),
            0xc6 => return pair(shufps, shufpd, VWI),
            0xd7 if p == 1 => (pmovmskb, [G, U, N]),
            0xe6 if p == 1 => (cvttpd2dq, VW),
            0xe6 if p == 2 => (cvtdq2pd, [V, W(8), N]),
            0xe6 if p == 3 => (cvtpd2dq, VW),
            0xe7 if p == 1 => (movntdq, [M(16), V, N]),
            0xf0 if p == 3 => (lddqu, [V, M(16), N]),
            0xf7 if p == 1 => (maskmovdqu, [V, U, N]),
            0x60..=0x6d if p == 1 => {
                const OPS: [Op; 14] = [
                    punpcklbw, punpcklwd, punpckldq, packsswb, pcmpgtb, pcmpgtw, pcmpgtd, packuswb,
                    punpckhbw, punpckhwd, punpckhdq, packssdw, punpcklqdq, punpckhqdq,
                ];
                (OPS[opcode as usize - 0x60], VW)
            }
            0x74..=0x76 if p == 1 => ([pcmpeqb, pcmpeqw, pcmpeqd][opcode as usize - 0x74], VW),
            0xd1..=0xfe if p == 1 => {
                // Gaps are handled above; `nop` marks them.
                const OPS: [Op; 46] = [
                    psrlw, psrld, psrlq, paddq, pmullw, nop, nop, psubusb, psubusw, pminub, pand,
                    paddusb, paddusw, pmaxub, pandn, pavgb, psraw, psrad, pavgw, pmulhuw, pmulhw,
                    nop, nop, psubsb, psubsw, pminsw, por, paddsb, paddsw, pmaxsw, pxor, nop, psllw,
                    pslld, psllq, pmuludq, pmaddwd, psadbw, nop, psubb, psubw, psubd, psubq, paddb,
                    paddw, paddd,
                ];
                match OPS[opcode as usize - 0xd1] {
                    nop => return None,
                    op => (op, VW),
                }
            }
            _ => return None,
        };
        return Some(found);
    }
    if p != 1 {
        return None;
    }
    if map == 2 {
        let op = match opcode {
            0x00..=0x0b => [
                pshufb, phaddw, phaddd, phaddsw, pmaddubsw, phsubw, phsubd, phsubsw, psignb, psignw,
                psignd, pmulhrsw,
            ][opcode as usize],
            0x10 => return Some((pblendvb, [V, W(16), X0])),
            0x14 => return Some((blendvps, [V, W(16), X0])),
            0x15 => return Some((blendvpd, [V, W(16), X0])),
            0x17 => ptest,
            0x1c..=0x1e => [pabsb, pabsw, pabsd][opcode as usize - 0x1c],
            0x20..=0x25 | 0x30..=0x35 => {
                const OPS: [[Op; 6]; 2] = [
                    [pmovsxbw, pmovsxbd, pmovsxbq, pmovsxwd, pmovsxwq, pmovsxdq],
                    [pmovzxbw, pmovzxbd, pmovzxbq, pmovzxwd, pmovzxwq, pmovzxdq],
                ];
                let n = opcode as usize & 7;
                let size = [8, 4, 2, 8, 4, 8][n];
                return Some((OPS[(opcode >> 4) as usize - 2][n], [V, W(size), N]));
            }
            0x28 => pmuldq,
            0x29 => pcmpeqq,
            0x2a => return Some((movntdqa, [V, M(16), N])),
            0x2b => packusdw,
            0x37..=0x41 => [
                pcmpgtq, pminsb, pminsd, pminuw, pminud, pmaxsb, pmaxsd, pmaxuw, pmaxud, pmulld,
                phminposuw,
            ][opcode as usize - 0x37],
            _ => return None,
        };
        return Some((op, VW));
    }
    Some(match opcode {
        0x08 => (roundps, VWI),
        0x09 => (roundpd, VWI),
        0x0a => (roundss, [V, W(4), I]),
        0x0b => (roundsd, [V, W(8), I]),
        0x0c => (blendps, VWI),
        0x0d => (blendpd, VWI),
        0x0e => (pblendw, VWI),
        0x0f => (palignr, VWI),
        0x14 => (pextrb, [E(1), V, I]),
        0x15 => (pextrw, [E(2), V, I]),
        0x16 => (if w { pextrq } else { pextrd }, [Ey, V, I]),
        0x17 => (extractps, [E(4), V, I]),
        0x20 => (pinsrb, [V, E(1), I]),
        0x21 => (insertps, [V, W(4), I]),
        0x22 => (if w { pinsrq } else { pinsrd }, [V, Ey, I]),
        0x40 => (dpps, VWI),
        0x41 => (dppd, VWI),
        0x42 => (mpsadbw, VWI),
        0x44 => (pclmulqdq, VWI),
        0x60 => (pcmpestrm, VWI),
        0x61 => (pcmpestri, VWI),
        0x62 => (pcmpistrm, VWI),
        0x63 => (pcmpistri, VWI),
        _ => return None,
    })
}
