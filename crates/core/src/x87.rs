//! The x87 floating-point unit. All its exceptions are masked and leave no flags, except
//! for stack faults. Transcendental instructions are not simulated.

use crate::cpu::{Cpu, Fault, RAX, flag::*};
use crate::decode::{Instr, Op, Operand};
use crate::soft::{EXTENDED, Format, Kind, Soft, TRUNCATE};
use std::cmp::Ordering;

const C0: u16 = 1 << 8;
const C1: u16 = 1 << 9;
const C2: u16 = 1 << 10;
const C3: u16 = 1 << 14;
/// Invalid operation because of a stack fault.
const STACK_FAULT: u16 = 1 << 6 | 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fpu {
    /// Physical registers: significand, and sign with exponent.
    pub regs: [(u64, u16); 8],
    pub top: u8,
    /// Bit mask of physical registers in use.
    pub used: u8,
    pub control: u16,
    /// Status word without TOP.
    status: u16,
}

impl Default for Fpu {
    fn default() -> Self {
        Self { regs: [(0, 0); 8], top: 0, used: 0, control: 0x37f, status: 0 }
    }
}

impl Fpu {
    pub fn status(&self) -> u16 {
        self.status | (self.top as u16) << 11
    }

    fn set_status(&mut self, v: u16) {
        self.status = v & !0x3800;
        self.top = (v >> 11 & 7) as u8;
    }

    fn slot(&self, n: u8) -> usize {
        (self.top + n & 7) as usize
    }

    /// Contents of ST(n), or `None` if it is empty.
    pub fn st(&self, n: u8) -> Option<(u64, u16)> {
        let k = self.slot(n);
        (self.used >> k & 1 != 0).then_some(self.regs[k])
    }

    /// Contents of ST(n) rounded to double precision, for display.
    pub fn value(&self, n: u8) -> Option<f64> {
        self.st(n).map(|(mant, se)| Soft::from_f80(mant, se).to_f64(0))
    }

    fn get(&mut self, n: u8) -> Soft {
        match self.st(n) {
            Some((mant, se)) => Soft::from_f80(mant, se),
            None => {
                self.status = self.status & !C1 | STACK_FAULT;
                Soft::DEFAULT_NAN
            }
        }
    }

    fn set_raw(&mut self, n: u8, v: (u64, u16)) {
        let k = self.slot(n);
        self.regs[k] = v;
        self.used |= 1 << k;
    }

    fn set(&mut self, n: u8, v: Soft) {
        self.set_raw(n, v.to_f80());
    }

    fn push_raw(&mut self, v: (u64, u16)) {
        let full = self.st(7).is_some();
        self.top = self.top.wrapping_sub(1) & 7;
        if full {
            self.status |= C1 | STACK_FAULT;
        }
        self.set_raw(0, if full { Soft::DEFAULT_NAN.to_f80() } else { v });
    }

    fn push(&mut self, v: Soft) {
        self.push_raw(v.to_f80());
    }

    fn pop(&mut self) {
        self.used &= !(1 << self.top);
        self.top = self.top + 1 & 7;
    }

    fn mode(&self) -> u32 {
        (self.control >> 10 & 3) as u32
    }

    /// Precision control limits the significand but not the exponent.
    fn format(&self) -> Format {
        let bits = match self.control >> 8 & 3 {
            0 => 24,
            2 => 53,
            _ => 64,
        };
        Format { bits, ..EXTENDED }
    }

    fn set_condition(&mut self, bits: u16) {
        self.status = self.status & !(C0 | C1 | C2 | C3) | bits;
    }

    fn compare(&mut self, b: Soft) -> u16 {
        match Soft::compare(self.get(0), b) {
            None => C0 | C2 | C3,
            Some(Ordering::Less) => C0,
            Some(Ordering::Equal) => C3,
            Some(Ordering::Greater) => 0,
        }
    }

    /// Two bits per register: valid, zero, special or empty.
    fn tags(&self) -> u16 {
        (0..8).fold(0, |tags, k| {
            let tag = if self.used >> k & 1 == 0 {
                3
            } else {
                match (self.regs[k].1 & 0x7fff, self.regs[k].0) {
                    (0, 0) => 1,
                    (1..0x7fff, m) if m >> 63 != 0 => 0,
                    _ => 2,
                }
            };
            tags | tag << (2 * k)
        })
    }

    fn environment(&self) -> [u8; 28] {
        let mut out = [0; 28];
        // Instruction and data pointers are not tracked and read as zero.
        let words = [self.control as u32, self.status() as u32, self.tags() as u32];
        for (k, w) in words.iter().enumerate() {
            out[4 * k..4 * k + 4].copy_from_slice(&(w | 0xffff_0000).to_le_bytes());
        }
        out[24..28].copy_from_slice(&0xffff_0000u32.to_le_bytes());
        out
    }

    fn set_environment(&mut self, data: &[u8]) {
        let word = |k: usize| u16::from_le_bytes([data[k], data[k + 1]]);
        self.control = word(0) | 0x40;
        self.set_status(word(4));
        self.used = (0..8).fold(0, |used, k| used | ((word(8) >> (2 * k) & 3 != 3) as u8) << k);
    }
}

fn arithmetic(op: Op, a: Soft, b: Soft, f: Format, mode: u32) -> Soft {
    match op {
        Op::fadd | Op::faddp | Op::fiadd => Soft::add(a, b, f, mode),
        Op::fmul | Op::fmulp | Op::fimul => Soft::mul(a, b, f, mode),
        Op::fsub | Op::fsubp | Op::fisub => subtract(a, b, f, mode),
        Op::fsubr | Op::fsubrp | Op::fisubr => subtract(b, a, f, mode),
        Op::fdiv | Op::fdivp | Op::fidiv => Soft::div(a, b, f, mode),
        _ => Soft::div(b, a, f, mode),
    }
}

fn subtract(a: Soft, b: Soft, f: Format, mode: u32) -> Soft {
    if b.is_nan() { Soft::pick_nan(a, b) } else { Soft::add(a, b.negated(), f, mode) }
}

impl Cpu {
    /// A memory operand converted to extended precision.
    fn load_float(&self, i: &Instr, k: usize) -> Result<Soft, Fault> {
        use Op::*;
        let Operand::Mem(size) = i.operands[k] else { return Ok(Soft::DEFAULT_NAN) };
        let v = self.load(self.address(i), size)?;
        let integer = matches!(i.op, fild | fiadd | fimul | fisub | fisubr | fidiv | fidivr | ficom | ficomp);
        Ok(if integer {
            Soft::from_int(crate::exec::sext(v, size))
        } else if size == 4 {
            Soft::from_f32(f32::from_bits(v as u32))
        } else {
            Soft::from_f64(f64::from_bits(v))
        })
    }

    fn operand_st(i: &Instr, k: usize) -> u8 {
        if let Operand::St(n) = i.operands[k] { n } else { 0 }
    }

    pub(crate) fn exec_x87(&mut self, i: &Instr) -> Result<(), Fault> {
        use Op::*;
        let (mode, format) = (self.fpu.mode(), self.fpu.format());
        let memory = matches!(i.operands[0], Operand::Mem(_));
        match i.op {
            fadd | fmul | fsub | fsubr | fdiv | fdivr | fiadd | fimul | fisub | fisubr | fidiv | fidivr
                if memory =>
            {
                let b = self.load_float(i, 0)?;
                let a = self.fpu.get(0);
                self.fpu.set(0, arithmetic(i.op, a, b, format, mode));
            }
            fadd | fmul | fsub | fsubr | fdiv | fdivr | faddp | fmulp | fsubp | fsubrp | fdivp | fdivrp => {
                let (x, y) = (Self::operand_st(i, 0), Self::operand_st(i, 1));
                let (a, b) = (self.fpu.get(x), self.fpu.get(y));
                self.fpu.set(x, arithmetic(i.op, a, b, format, mode));
                if matches!(i.op, faddp | fmulp | fsubp | fsubrp | fdivp | fdivrp) {
                    self.fpu.pop();
                }
            }
            fcom | fcomp | fcompp | fucom | fucomp | fucompp | ficom | ficomp | ftst => {
                let b = match i.op {
                    ftst => Soft::zero(false),
                    fcompp | fucompp => self.fpu.get(1),
                    _ if memory => self.load_float(i, 0)?,
                    _ => self.fpu.get(Self::operand_st(i, 0)),
                };
                let bits = self.fpu.compare(b);
                self.fpu.set_condition(bits);
                if !matches!(i.op, fcom | fucom | ficom | ftst) {
                    self.fpu.pop();
                }
                if matches!(i.op, fcompp | fucompp) {
                    self.fpu.pop();
                }
            }
            fcomi | fcomip | fucomi | fucomip => {
                let b = self.fpu.get(Self::operand_st(i, 1));
                let bits = self.fpu.compare(b);
                let f = [(C0, CF), (C2, PF), (C3, ZF)].iter().filter(|(c, _)| bits & c != 0);
                self.flags = f.fold(self.flags & !STATUS, |f, (_, bit)| f | bit);
                if matches!(i.op, fcomip | fucomip) {
                    self.fpu.pop();
                }
            }
            fcmovcc => {
                let n = Self::operand_st(i, 1);
                if self.condition(i.cond) {
                    let v = self.fpu.st(n).unwrap_or(Soft::DEFAULT_NAN.to_f80());
                    self.fpu.set_raw(0, v);
                }
            }
            fld => match i.operands[0] {
                Operand::St(n) => {
                    // Copying does not alter NaNs.
                    let v = self.fpu.st(n).unwrap_or(Soft::DEFAULT_NAN.to_f80());
                    self.fpu.push_raw(v);
                }
                Operand::Mem(10) => {
                    let b: [u8; 10] = self.mem.read(self.address(i)).map_err(Fault::Read)?;
                    let mant = u64::from_le_bytes(b[..8].try_into().unwrap());
                    self.fpu.push_raw((mant, u16::from_le_bytes([b[8], b[9]])));
                }
                _ => {
                    // Conversion to extended precision is exact, but quiets NaNs.
                    let v = self.load_float(i, 0)?;
                    self.fpu.push(v.round_to(EXTENDED, 0));
                }
            },
            fild => {
                let v = self.load_float(i, 0)?;
                self.fpu.push(v);
            }
            fst | fstp => {
                match i.operands[0] {
                    Operand::St(n) => {
                        let v = self.fpu.st(0).unwrap_or(Soft::DEFAULT_NAN.to_f80());
                        self.fpu.set_raw(n, v);
                    }
                    Operand::Mem(10) => {
                        let (mant, se) = self.fpu.st(0).unwrap_or(Soft::DEFAULT_NAN.to_f80());
                        let bytes = (mant as u128 | (se as u128) << 64).to_le_bytes();
                        self.mem.write(self.address(i), &bytes[..10]).map_err(Fault::Write)?;
                    }
                    _ => {
                        let v = self.fpu.get(0);
                        let single = i.operands[0] == Operand::Mem(4);
                        let bits = if single {
                            v.to_f32(mode).to_bits() as u64
                        } else {
                            v.to_f64(mode).to_bits()
                        };
                        self.write(i, 0, bits)?;
                    }
                }
                if i.op == fstp {
                    self.fpu.pop();
                }
            }
            fist | fistp | fisttp => {
                let bits = if let Operand::Mem(n) = i.operands[0] { 8 * n as u32 } else { 64 };
                let v = self.fpu.get(0).to_int(bits, if i.op == fisttp { TRUNCATE } else { mode });
                // Numbers that do not fit give the most negative one.
                self.write(i, 0, v.unwrap_or(i64::MIN >> (64 - bits)) as u64)?;
                if i.op != fist {
                    self.fpu.pop();
                }
            }
            fxch => {
                let n = Self::operand_st(i, 0);
                let empty = Soft::DEFAULT_NAN.to_f80();
                let (a, b) = (self.fpu.st(0).unwrap_or(empty), self.fpu.st(n).unwrap_or(empty));
                self.fpu.set_raw(0, b);
                self.fpu.set_raw(n, a);
            }
            fchs | fabs => {
                let (mant, se) = self.fpu.st(0).unwrap_or(Soft::DEFAULT_NAN.to_f80());
                self.fpu.set_raw(0, (mant, if i.op == fabs { se & 0x7fff } else { se ^ 0x8000 }));
            }
            fxam => {
                let k = self.fpu.slot(0);
                let se = self.fpu.regs[k].1;
                let bits = match self.fpu.st(0) {
                    None => C3 | C0,
                    Some((0, e)) if e & 0x7fff == 0 => C3,
                    Some((_, e)) if e & 0x7fff == 0 => C3 | C2,
                    Some((m, _)) if m >> 63 == 0 => 0,
                    Some((m, e)) => match Soft::from_f80(m, e).kind {
                        Kind::Nan => C0,
                        Kind::Infinite => C2 | C0,
                        _ => C2,
                    },
                };
                self.fpu.set_condition(bits | if se >> 15 != 0 { C1 } else { 0 });
            }
            fld1 => self.fpu.push(Soft::from_int(1)),
            fldz => self.fpu.push(Soft::zero(false)),
            fldl2t | fldl2e | fldpi | fldlg2 | fldln2 => {
                // 64 bits rounded down, the exponent, and whether rounding to nearest goes up.
                let (mant, exp, above) = match i.op {
                    fldl2t => (0xd49a_784b_cd1b_8afe, 0x4000, false),
                    fldl2e => (0xb8aa_3b29_5c17_f0bb, 0x3fff, true),
                    fldpi => (0xc90f_daa2_2168_c234, 0x4000, true),
                    fldlg2 => (0x9a20_9a84_fbcf_f798, 0x3ffd, true),
                    _ => (0xb172_17f7_d1cf_79ab, 0x3ffe, true),
                };
                let up = mode == 2 || mode == 0 && above;
                self.fpu.push_raw((mant + up as u64, exp));
            }
            fsqrt => {
                let v = self.fpu.get(0);
                self.fpu.set(0, v.sqrt(format, mode));
            }
            frndint => {
                let v = self.fpu.get(0);
                self.fpu.set(0, v.integral(mode));
            }
            fprem | fprem1 => {
                let (a, b) = (self.fpu.get(0), self.fpu.get(1));
                // Always complete, where hardware may need several rounds.
                let (r, q) = Soft::remainder(a, b, i.op == fprem1);
                self.fpu.set(0, r);
                let bits = [(4, C0), (2, C3), (1, C1)].iter().filter(|(b, _)| q & b != 0);
                self.fpu.set_condition(bits.fold(0, |bits, (_, c)| bits | c));
            }
            fscale => {
                let (a, b) = (self.fpu.get(0), self.fpu.get(1));
                self.fpu.set(0, scale(a, b, format, mode));
            }
            fxtract => {
                let v = self.fpu.get(0);
                let (exponent, significand) = match v.kind {
                    Kind::Finite => (Soft::from_int(v.exp as i64), Soft { exp: 0, ..v }),
                    Kind::Zero => (Soft::infinity(true), v),
                    Kind::Infinite => (Soft::infinity(false), v),
                    Kind::Nan => (Soft::pick_nan(v, v), Soft::pick_nan(v, v)),
                };
                self.fpu.set(0, exponent);
                self.fpu.push(significand);
            }
            ffree | ffreep => {
                let k = self.fpu.slot(Self::operand_st(i, 0));
                self.fpu.used &= !(1 << k);
                if i.op == ffreep {
                    self.fpu.pop();
                }
            }
            fincstp => self.fpu.top = self.fpu.top + 1 & 7,
            fdecstp => self.fpu.top = self.fpu.top.wrapping_sub(1) & 7,
            fnop | fwait => {}
            fninit => self.fpu = Fpu { regs: self.fpu.regs, ..Fpu::default() },
            fnclex => self.fpu.status &= C0 | C1 | C2 | C3,
            fldcw => self.fpu.control = self.read(i, 0, 2)? as u16 | 0x40,
            fnstcw => self.write(i, 0, self.fpu.control as u64)?,
            fnstsw => {
                let v = self.fpu.status() as u64;
                match i.operands[0] {
                    Operand::Mem(_) => self.write(i, 0, v)?,
                    _ => self.set_reg(RAX, v, 2),
                }
            }
            fnstenv => {
                let e = self.fpu.environment();
                self.mem.write(self.address(i), &e).map_err(Fault::Write)?;
                self.fpu.control |= 0x3f;
            }
            fldenv => {
                let e: [u8; 28] = self.mem.read(self.address(i)).map_err(Fault::Read)?;
                self.fpu.set_environment(&e);
            }
            fnsave => {
                let mut data = self.fpu.environment().to_vec();
                for n in 0..8 {
                    let (mant, se) = self.fpu.regs[self.fpu.slot(n)];
                    data.extend(mant.to_le_bytes());
                    data.extend(se.to_le_bytes());
                }
                self.mem.write(self.address(i), &data).map_err(Fault::Write)?;
                self.fpu = Fpu { regs: self.fpu.regs, ..Fpu::default() };
            }
            _ => {
                let data: [u8; 108] = self.mem.read(self.address(i)).map_err(Fault::Read)?;
                self.fpu.set_environment(&data);
                for n in 0..8 {
                    let b = &data[28 + 10 * n..];
                    let k = self.fpu.slot(n as u8);
                    self.fpu.regs[k] =
                        (u64::from_le_bytes(b[..8].try_into().unwrap()), u16::from_le_bytes([b[8], b[9]]));
                }
            }
        }
        Ok(())
    }
}

/// `a` times two to the truncated value of `b`.
fn scale(a: Soft, b: Soft, f: Format, mode: u32) -> Soft {
    use Kind::*;
    match (a.kind, b.kind) {
        (Nan, _) | (_, Nan) => Soft::pick_nan(a, b),
        (Infinite, Infinite) if b.sign => Soft::DEFAULT_NAN,
        (Zero, Infinite) if !b.sign => Soft::DEFAULT_NAN,
        (Finite, Infinite) if b.sign => Soft::zero(a.sign),
        (Finite, Infinite) => Soft::infinity(a.sign),
        (Finite, _) => {
            let n = b.to_int(32, TRUNCATE).unwrap_or(if b.sign { -1 << 20 } else { 1 << 20 });
            let n = n.clamp(-1 << 20, 1 << 20) as i32;
            Soft { exp: a.exp + n, ..a }.round_to(Format { bits: f.bits.max(64), ..EXTENDED }, mode)
        }
        _ => a,
    }
}
