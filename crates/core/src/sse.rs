//! Execution of SSE to SSE4.2 instructions.
//!
//! Floating-point exceptions are neither raised nor recorded in MXCSR, and its FTZ and
//! DAZ bits are ignored.

use crate::cpu::{Cpu, Fault, RAX, RCX, RDI, RDX, flag::*};
use crate::decode::{Instr, Op, Operand};
use crate::soft::{DOUBLE, Format, NEAREST, SINGLE, Soft};

/// An element of an XMM register.
pub(crate) trait Lane: Copy {
    /// Elements per register.
    const N: usize;
    fn get(x: u128, k: usize) -> Self;
    /// The register with element `k` replaced.
    fn put(self, x: u128, k: usize) -> u128;
}

macro_rules! lanes {
    ($($t:ty, $bits:ty, $from:expr, $to:expr;)*) => {$(
        impl Lane for $t {
            const N: usize = 16 / size_of::<$t>();
            #[inline(always)]
            fn get(x: u128, k: usize) -> Self {
                $from((x >> (k * 8 * size_of::<$t>())) as $bits)
            }
            #[inline(always)]
            fn put(self, x: u128, k: usize) -> u128 {
                let shift = k * 8 * size_of::<$t>();
                x & !((<$bits>::MAX as u128) << shift) | ($to(self) as u128) << shift
            }
        }
    )*};
}

lanes! {
    u8, u8, |v| v, |v| v;
    i8, u8, |v| v as i8, |v| v as u8;
    u16, u16, |v| v, |v| v;
    i16, u16, |v| v as i16, |v| v as u16;
    u32, u32, |v| v, |v| v;
    i32, u32, |v| v as i32, |v| v as u32;
    u64, u64, |v| v, |v| v;
    i64, u64, |v| v as i64, |v| v as u64;
    f32, u32, f32::from_bits, f32::to_bits;
    f64, u64, f64::from_bits, f64::to_bits;
}

/// Build a register from its elements.
#[inline(always)]
fn build<T: Lane>(mut f: impl FnMut(usize) -> T) -> u128 {
    let mut x = 0;
    for k in 0..T::N {
        x = f(k).put(x, k);
    }
    x
}

#[inline(always)]
fn zip<T: Lane, R: Lane>(a: u128, b: u128, f: impl Fn(T, T) -> R) -> u128 {
    build(|k| f(T::get(a, k), T::get(b, k)))
}

/// Combine neighbouring elements, first those of `a` and then those of `b`.
fn horizontal<T: Lane>(a: u128, b: u128, f: impl Fn(T, T) -> T) -> u128 {
    build(|k| {
        let (x, k) = if k < T::N / 2 { (a, k) } else { (b, k - T::N / 2) };
        f(T::get(x, 2 * k), T::get(x, 2 * k + 1))
    })
}

fn unpack<T: Lane>(a: u128, b: u128, high: bool) -> u128 {
    let base = if high { T::N / 2 } else { 0 };
    build(|k| T::get(if k & 1 == 0 { a } else { b }, base + k / 2))
}

/// Narrow the elements of `a` and then `b`.
fn pack<T: Lane, R: Lane>(a: u128, b: u128, f: impl Fn(T) -> R) -> u128 {
    build(|k| f(if k < T::N { T::get(a, k) } else { T::get(b, k - T::N) }))
}

fn widen<T: Lane, R: Lane>(x: u128, f: impl Fn(T) -> R) -> u128 {
    build(|k| f(T::get(x, k)))
}

pub(crate) trait Float: Lane + PartialOrd {
    const DEFAULT_NAN: Self;
    const ZERO: Self;
    const ONES: Self;
    fn nan(self) -> bool;
    fn quiet(self) -> Self;
    const FORMAT: Format;
    fn unpack(self) -> Soft;
    fn pack(v: Soft, mode: u32) -> Self;
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn div(self, b: Self) -> Self;
    fn sqrt(self) -> Self;
    /// Round to an integer: 0 to nearest, 1 down, 2 up, 3 toward zero.
    fn round_to(self, mode: u32) -> Self;
}

macro_rules! float {
    ($t:ident, $quiet:expr, $format:expr, $unpack:ident, $pack:ident) => {
        impl Float for $t {
            const DEFAULT_NAN: Self = $t::from_bits(!($quiet - 1));
            const FORMAT: Format = $format;
            fn unpack(self) -> Soft { Soft::$unpack(self) }
            fn pack(v: Soft, mode: u32) -> Self { v.$pack(mode) }
            const ZERO: Self = 0.0;
            const ONES: Self = $t::from_bits(!0);
            fn nan(self) -> bool { self.is_nan() }
            fn quiet(self) -> Self { $t::from_bits(self.to_bits() | $quiet) }
            fn add(self, b: Self) -> Self { self + b }
            fn sub(self, b: Self) -> Self { self - b }
            fn mul(self, b: Self) -> Self { self * b }
            fn div(self, b: Self) -> Self { self / b }
            fn sqrt(self) -> Self { $t::sqrt(self) }
            fn round_to(self, mode: u32) -> Self {
                if self.is_nan() {
                    return self.quiet();
                }
                match mode & 3 {
                    0 => self.round_ties_even(),
                    1 => self.floor(),
                    2 => self.ceil(),
                    _ => self.trunc(),
                }
            }
        }
    };
}
float!(f32, 1 << 22, SINGLE, from_f32, to_f32);
float!(f64, 1 << 51, DOUBLE, from_f64, to_f64);

/// Apply an operation with the NaN rules of the hardware: the first NaN operand is
/// returned quieted, and invalid operations give the default NaN.
#[inline(always)]
fn arith<F: Float>(a: F, b: F, f: impl Fn(F, F) -> F) -> F {
    if a.nan() {
        return a.quiet();
    }
    if b.nan() {
        return b.quiet();
    }
    let r = f(a, b);
    if r.nan() { F::DEFAULT_NAN } else { r }
}

/// ADD, MUL, SUB, MIN, DIV and MAX, in the order [`Op`] lists them.
#[inline(always)]
fn basic<F: Float>(which: u16, a: F, b: F, mode: u32) -> F {
    match which {
        // Unordered or equal operands give the second one.
        3 => if a < b { a } else { b },
        5 => if a > b { a } else { b },
        // The host rounds to nearest.
        _ if mode != NEAREST => directed(which, a, b, mode),
        0 => arith(a, b, F::add),
        1 => arith(a, b, F::mul),
        2 => arith(a, b, F::sub),
        _ => arith(a, b, F::div),
    }
}

#[cold]
fn directed<F: Float>(which: u16, a: F, b: F, mode: u32) -> F {
    arith(a, b, |a, b| {
        let (a, b, f) = (a.unpack(), b.unpack(), F::FORMAT);
        let r = match which {
            0 => Soft::add(a, b, f, mode),
            1 => Soft::mul(a, b, f, mode),
            2 => Soft::add(a, b.negated(), f, mode),
            _ => Soft::div(a, b, f, mode),
        };
        F::pack(r, mode)
    })
}

fn square_root<F: Float>(v: F, mode: u32) -> F {
    arith(v, v, |v, _| {
        if mode == NEAREST { v.sqrt() } else { F::pack(v.unpack().sqrt(F::FORMAT, mode), mode) }
    })
}

fn compare<F: Float>(predicate: u64, a: F, b: F) -> F {
    let r = match predicate & 3 {
        0 => a == b,
        1 => a < b,
        2 => a <= b,
        _ => a.nan() || b.nan(),
    };
    if r != (predicate & 4 != 0) { F::ONES } else { F::ZERO }
}

fn to_i32(v: f64) -> i32 {
    if v >= -2147483648.0 && v < 2147483648.0 { v as i32 } else { i32::MIN }
}

fn to_i64(v: f64) -> i64 {
    if v >= -9223372036854775808.0 && v < 9223372036854775808.0 { v as i64 } else { i64::MIN }
}

fn narrow(v: f64, mode: u32) -> f32 {
    if mode != NEAREST {
        Soft::from_f64(v).to_f32(mode)
    } else if v.is_nan() {
        let b = v.to_bits();
        f32::from_bits((b >> 32) as u32 & 0x8000_0000 | 0x7fc0_0000 | (b >> 29) as u32 & 0x3f_ffff)
    } else {
        v as f32
    }
}

fn from_int<F: Float>(v: i64, mode: u32) -> F {
    F::pack(Soft::from_int(v), mode)
}

fn extend(v: f32) -> f64 {
    if v.is_nan() {
        let b = v.to_bits() as u64;
        f64::from_bits((b & 0x8000_0000) << 32 | 0x7ff8 << 48 | (b & 0x3f_ffff) << 29)
    } else {
        v as f64
    }
}

fn shift_lanes(op: Op, a: u128, count: u64) -> u128 {
    let left = |bits: u64| count < bits;
    match op {
        Op::psllw if left(16) => zip(a, a, |v: u16, _| v << count),
        Op::pslld if left(32) => zip(a, a, |v: u32, _| v << count),
        Op::psllq if left(64) => zip(a, a, |v: u64, _| v << count),
        Op::psrlw if left(16) => zip(a, a, |v: u16, _| v >> count),
        Op::psrld if left(32) => zip(a, a, |v: u32, _| v >> count),
        Op::psrlq if left(64) => zip(a, a, |v: u64, _| v >> count),
        Op::psraw => zip(a, a, |v: i16, _| v >> count.min(15)),
        Op::psrad => zip(a, a, |v: i32, _| v >> count.min(31)),
        _ => 0,
    }
}

fn dot<F: Float>(a: u128, b: u128, imm: u64, mode: u32) -> u128 {
    let product = |k: usize| {
        if imm >> (4 + k) & 1 != 0 { basic(1, F::get(a, k), F::get(b, k), mode) } else { F::ZERO }
    };
    let sum = |x, y| basic(0, x, y, mode);
    // The order of addition decides which of several NaNs is returned, and differs
    // between the elements of the result.
    build(|k| {
        if imm >> k & 1 == 0 {
            F::ZERO
        } else if F::N == 4 {
            let pair = |j| sum(product(2 * j + 1 - (k & 1)), product(2 * j + (k & 1)));
            sum(pair(k / 2), pair(1 - k / 2))
        } else {
            sum(product(k), product(1 - k))
        }
    })
}

fn clmul(a: u64, b: u64) -> u128 {
    (0..64).filter(|k| b >> k & 1 != 0).fold(0, |r, k| r ^ (a as u128) << k)
}

/// The aggregation step of the PCMPxSTRx instructions: one bit per element of `b`.
/// `la` and `lb` are the numbers of valid elements.
fn compare_strings<T: Lane + PartialOrd>(a: u128, la: usize, b: u128, lb: usize, imm: u64) -> u32 {
    let (n, x, y) = (T::N, |k| T::get(a, k), |k| T::get(b, k));
    let mut r = 0;
    for j in 0..n {
        let hit = match imm >> 2 & 3 {
            0 => j < lb && (0..la).any(|i| x(i) == y(j)),
            1 => j < lb && (0..la / 2).any(|i| x(2 * i) <= y(j) && y(j) <= x(2 * i + 1)),
            2 => if j < la && j < lb { x(j) == y(j) } else { j >= la && j >= lb },
            _ => (0..n - j).all(|i| i >= la || i + j < lb && x(i) == y(i + j)),
        };
        r |= (hit as u32) << j;
    }
    match imm >> 4 & 3 {
        1 => !r & ((1u32 << n) - 1),
        3 => r ^ ((1u32 << lb) - 1),
        _ => r,
    }
}

impl Cpu {
    /// Value of an operand, zero-extended to a full register.
    #[inline(always)]
    fn xread(&self, i: &Instr, k: usize) -> Result<u128, Fault> {
        match i.operands[k] {
            Operand::Xmm(n) => Ok(self.xmm[n as usize]),
            Operand::Mem(16) => {
                let a = self.address(i);
                if a & 15 != 0 && !i.op.allows_unaligned() {
                    return Err(Fault::Unaligned(a));
                }
                self.mem.read(a).map(u128::from_le_bytes).map_err(Fault::Read)
            }
            _ => self.read(i, k, 8).map(u128::from),
        }
    }

    /// Write a whole register, or as many low bytes as fit in the operand.
    #[inline(always)]
    fn xwrite(&mut self, i: &Instr, k: usize, v: u128) -> Result<(), Fault> {
        match i.operands[k] {
            Operand::Xmm(n) => self.xmm[n as usize] = v,
            Operand::Mem(16) => {
                let a = self.address(i);
                if a & 15 != 0 && !i.op.allows_unaligned() {
                    return Err(Fault::Unaligned(a));
                }
                self.mem.write(a, &v.to_le_bytes()).map_err(Fault::Write)?;
            }
            _ => self.write(i, k, v as u64)?,
        }
        Ok(())
    }

    /// Replace the lowest element of the destination register.
    fn set_low<T: Lane>(&mut self, i: &Instr, v: T) {
        if let Operand::Xmm(n) = i.operands[0] {
            self.xmm[n as usize] = v.put(self.xmm[n as usize], 0);
        }
    }

    /// The rounding mode in MXCSR.
    fn rounding(&self) -> u32 {
        self.mxcsr >> 13 & 3
    }

    fn compare_scalars<F: Float>(&mut self, a: F, b: F) {
        let f = if a.nan() || b.nan() {
            ZF | PF | CF
        } else if a == b {
            ZF
        } else if a < b {
            CF
        } else {
            0
        };
        self.flags = self.flags & !STATUS | f;
    }

    fn string_compare(&mut self, i: &Instr) -> Result<(), Fault> {
        let (a, b, imm) = (self.xread(i, 0)?, self.xread(i, 1)?, self.read(i, 2, 1)?);
        let words = imm & 1 != 0;
        let n = if words { 8 } else { 16 };
        let (la, lb) = if matches!(i.op, Op::pcmpestri | Op::pcmpestrm) {
            let length = |v: u64| {
                let v = if i.size == 8 { v as i64 } else { v as i32 as i64 };
                v.unsigned_abs().min(n as u64) as usize
            };
            (length(self.r[RAX]), length(self.r[RDX]))
        } else {
            let length = |x: u128| {
                let zero = |&k: &usize| if words { u16::get(x, k) == 0 } else { u8::get(x, k) == 0 };
                (0..n).find(zero).unwrap_or(n)
            };
            (length(a), length(b))
        };
        let r = match imm & 3 {
            0 => compare_strings::<u8>(a, la, b, lb, imm),
            1 => compare_strings::<u16>(a, la, b, lb, imm),
            2 => compare_strings::<i8>(a, la, b, lb, imm),
            _ => compare_strings::<i16>(a, la, b, lb, imm),
        };
        let high = imm & 0x40 != 0;
        if matches!(i.op, Op::pcmpestri | Op::pcmpistri) {
            let index = match (r, high) {
                (0, _) => n as u32,
                (_, true) => 31 - r.leading_zeros(),
                (_, false) => r.trailing_zeros(),
            };
            self.r[RCX] = index as u64;
        } else {
            let bit = |k: usize| r >> k & 1 != 0;
            self.xmm[0] = match (high, words) {
                (false, _) => r as u128,
                (true, false) => build(|k| if bit(k) { u8::MAX } else { 0 }),
                (true, true) => build(|k| if bit(k) { u16::MAX } else { 0 }),
            };
        }
        let f = [(r != 0, CF), (lb < n, ZF), (la < n, SF), (r & 1 != 0, OF)];
        let f = f.iter().filter(|(on, _)| *on).fold(0, |f, (_, bit)| f | bit);
        self.flags = self.flags & !STATUS | f;
        Ok(())
    }

    pub(crate) fn exec_sse(&mut self, i: &Instr) -> Result<(), Fault> {
        use Op::*;
        let op = i.op;
        let mode = self.rounding();
        // The arithmetic operations are listed in groups of PS, PD, SS and SD.
        let group = |first: Op, last: Op| {
            let n = (op as u16).wrapping_sub(first as u16);
            (n <= last as u16 - first as u16).then_some((n / 4, n % 4))
        };
        if let Some((which, form)) = group(addps, maxsd) {
            let (a, b) = (self.xread(i, 0)?, self.xread(i, 1)?);
            match form {
                0 => self.xwrite(i, 0, zip(a, b, |a: f32, b| basic(which, a, b, mode)))?,
                1 => self.xwrite(i, 0, zip(a, b, |a: f64, b| basic(which, a, b, mode)))?,
                2 => self.set_low(i, basic(which, f32::get(a, 0), f32::get(b, 0), mode)),
                _ => self.set_low(i, basic(which, f64::get(a, 0), f64::get(b, 0), mode)),
            }
            return Ok(());
        }
        match op {
            // ---- Moves ----
            movups | movupd | movaps | movapd | movdqa | movdqu | lddqu | movntps | movntpd | movntdq
            | movntdqa => {
                let v = self.xread(i, 1)?;
                self.xwrite(i, 0, v)?;
            }
            movd | movq => {
                // Register destinations are cleared above the value.
                let mut v = self.xread(i, 1)?;
                if op == movq {
                    v = v as u64 as u128;
                }
                self.xwrite(i, 0, v)?;
            }
            movss | movsd => {
                let v = self.xread(i, 1)?;
                match (i.operands[0], i.operands[1]) {
                    (Operand::Xmm(_), Operand::Xmm(_)) if op == movss => self.set_low(i, v as u32),
                    (Operand::Xmm(_), Operand::Xmm(_)) => self.set_low(i, v as u64),
                    _ => self.xwrite(i, 0, v)?,
                }
            }
            movlps | movlpd => {
                let v = self.xread(i, 1)?;
                match i.operands[0] {
                    Operand::Xmm(_) => self.set_low(i, v as u64),
                    _ => self.xwrite(i, 0, v)?,
                }
            }
            movhps | movhpd => match i.operands[0] {
                Operand::Xmm(n) => {
                    let v = self.xread(i, 1)? as u64;
                    self.xmm[n as usize] = v.put(self.xmm[n as usize], 1);
                }
                _ => {
                    let v = self.xread(i, 1)? >> 64;
                    self.xwrite(i, 0, v)?;
                }
            },
            maskmovdqu => {
                let (v, m) = (self.xread(i, 0)?, self.xread(i, 1)?);
                // No ModRM byte describes the address, so only a segment base is added.
                let base = self.r[RDI] & u64::MAX >> (64 - 8 * i.mem.width as u32);
                let base = base.wrapping_add(self.address(i));
                for k in (0..16).filter(|&k| u8::get(m, k) & 0x80 != 0) {
                    self.store(self.wrap(base.wrapping_add(k as u64)), u8::get(v, k) as u64, 1)?;
                }
            }
            movmskps => {
                let v = self.xread(i, 1)?;
                self.write(i, 0, (0..4).map(|k| (u32::get(v, k) as u64 >> 31) << k).sum())?;
            }
            movmskpd => {
                let v = self.xread(i, 1)?;
                self.write(i, 0, (0..2).map(|k| (u64::get(v, k) >> 63) << k).sum())?;
            }
            pmovmskb => {
                let v = self.xread(i, 1)?;
                self.write(i, 0, (0..16).map(|k| (u8::get(v, k) as u64 >> 7) << k).sum())?;
            }

            // ---- Conversions ----
            cvtsi2ss | cvtsi2sd => {
                let v = self.read(i, 1, 8)?;
                let v = if i.size == 8 { v as i64 } else { v as i32 as i64 };
                if op == cvtsi2ss {
                    self.set_low(i, from_int::<f32>(v, mode));
                } else {
                    self.set_low(i, from_int::<f64>(v, mode));
                }
            }
            cvttss2si | cvttsd2si | cvtss2si | cvtsd2si => {
                let v = self.xread(i, 1)?;
                let v = if matches!(op, cvttss2si | cvtss2si) {
                    f32::get(v, 0) as f64
                } else {
                    f64::get(v, 0)
                };
                let v = v.round_to(if matches!(op, cvttss2si | cvttsd2si) { 3 } else { self.rounding() });
                self.write(i, 0, if i.size == 8 { to_i64(v) as u64 } else { to_i32(v) as u64 })?;
            }
            cvtss2sd => {
                let v = f32::get(self.xread(i, 1)?, 0);
                self.set_low(i, extend(v));
            }
            cvtsd2ss => {
                let v = f64::get(self.xread(i, 1)?, 0);
                self.set_low(i, narrow(v, mode));
            }
            ucomiss | comiss => {
                let (a, b) = (self.xread(i, 0)?, self.xread(i, 1)?);
                self.compare_scalars(f32::get(a, 0), f32::get(b, 0));
            }
            ucomisd | comisd => {
                let (a, b) = (self.xread(i, 0)?, self.xread(i, 1)?);
                self.compare_scalars(f64::get(a, 0), f64::get(b, 0));
            }
            sqrtss => {
                let v = f32::get(self.xread(i, 1)?, 0);
                self.set_low(i, square_root(v, mode));
            }
            sqrtsd => {
                let v = f64::get(self.xread(i, 1)?, 0);
                self.set_low(i, square_root(v, mode));
            }
            rcpss => {
                let v = f32::get(self.xread(i, 1)?, 0);
                self.set_low(i, basic(4, 1.0, v, NEAREST));
            }
            rsqrtss => {
                let v = f32::get(self.xread(i, 1)?, 0);
                self.set_low(i, basic(4, 1.0, square_root(v, NEAREST), NEAREST));
            }
            roundss | roundsd => {
                let (v, imm) = (self.xread(i, 1)?, self.read(i, 2, 1)? as u32);
                let mode = if imm & 4 != 0 { self.rounding() } else { imm };
                if op == roundss {
                    self.set_low(i, f32::get(v, 0).round_to(mode));
                } else {
                    self.set_low(i, f64::get(v, 0).round_to(mode));
                }
            }
            cmpss | cmpsd => {
                let (a, b, p) = (self.xread(i, 0)?, self.xread(i, 1)?, self.read(i, 2, 1)?);
                if op == cmpss {
                    self.set_low(i, compare(p, f32::get(a, 0), f32::get(b, 0)));
                } else {
                    self.set_low(i, compare(p, f64::get(a, 0), f64::get(b, 0)));
                }
            }

            // ---- Transfers between register files ----
            pextrb | pextrw | pextrd | pextrq | extractps => {
                let (v, k) = (self.xread(i, 1)?, self.read(i, 2, 1)? as usize);
                let v = match op {
                    pextrb => u8::get(v, k & 15) as u64,
                    pextrw => u16::get(v, k & 7) as u64,
                    pextrq => u64::get(v, k & 1),
                    _ => u32::get(v, k & 3) as u64,
                };
                self.write(i, 0, v)?;
            }
            pinsrb | pinsrw | pinsrd | pinsrq => {
                let (x, v, k) = (self.xread(i, 0)?, self.read(i, 1, 8)?, self.read(i, 2, 1)? as usize);
                let x = match op {
                    pinsrb => (v as u8).put(x, k & 15),
                    pinsrw => (v as u16).put(x, k & 7),
                    pinsrd => (v as u32).put(x, k & 3),
                    _ => v.put(x, k & 1),
                };
                self.xwrite(i, 0, x)?;
            }
            ptest => {
                let (a, b) = (self.xread(i, 0)?, self.xread(i, 1)?);
                let zf = if a & b == 0 { ZF } else { 0 };
                let cf = if !a & b == 0 { CF } else { 0 };
                self.flags = self.flags & !STATUS | zf | cf;
            }
            pcmpestri | pcmpestrm | pcmpistri | pcmpistrm => self.string_compare(i)?,

            // ---- Everything else combines two registers and possibly an immediate ----
            _ => {
                let (a, b) = (self.xread(i, 0)?, self.xread(i, 1)?);
                let imm = match i.operands[2] {
                    Operand::Imm(v) => v as u64,
                    _ => 0,
                };
                let r = self.packed(i, a, b, imm);
                self.xwrite(i, 0, r)?;
            }
        }
        Ok(())
    }

    fn packed(&self, i: &Instr, a: u128, b: u128, imm: u64) -> u128 {
        use Op::*;
        const HIGH: u128 = (u64::MAX as u128) << 64;
        let mode = self.rounding();
        let ones = |on: bool, all: i64| if on { all } else { 0 };
        let round = |v: f64, mode: u32| to_i32(v.round_to(mode));
        match i.op {
            // ---- Logic ----
            andps | andpd | pand => a & b,
            andnps | andnpd | pandn => !a & b,
            orps | orpd | por => a | b,
            xorps | xorpd | pxor => a ^ b,

            // ---- Shuffles ----
            movhlps => a & HIGH | b >> 64,
            movlhps => a & !HIGH | b << 64,
            movsldup => build(|k| u32::get(b, k & !1)),
            movshdup => build(|k| u32::get(b, k | 1)),
            movddup => build(|_| u64::get(b, 0)),
            unpcklps | punpckldq => unpack::<u32>(a, b, false),
            unpckhps | punpckhdq => unpack::<u32>(a, b, true),
            unpcklpd | punpcklqdq => unpack::<u64>(a, b, false),
            unpckhpd | punpckhqdq => unpack::<u64>(a, b, true),
            punpcklbw => unpack::<u8>(a, b, false),
            punpckhbw => unpack::<u8>(a, b, true),
            punpcklwd => unpack::<u16>(a, b, false),
            punpckhwd => unpack::<u16>(a, b, true),
            packsswb => pack(a, b, |v: i16| v.clamp(-128, 127) as i8),
            packuswb => pack(a, b, |v: i16| v.clamp(0, 255) as u8),
            packssdw => pack(a, b, |v: i32| v.clamp(-32768, 32767) as i16),
            packusdw => pack(a, b, |v: i32| v.clamp(0, 65535) as u16),
            pshufd => build(|k| u32::get(b, (imm >> (2 * k)) as usize & 3)),
            pshuflw => build(|k| u16::get(b, if k < 4 { (imm >> (2 * k)) as usize & 3 } else { k })),
            pshufhw => {
                build(|k| u16::get(b, if k < 4 { k } else { 4 + ((imm >> (2 * k - 8)) as usize & 3) }))
            }
            shufps => build(|k| u32::get(if k < 2 { a } else { b }, (imm >> (2 * k)) as usize & 3)),
            shufpd => build(|k| u64::get(if k < 1 { a } else { b }, (imm >> k) as usize & 1)),
            pshufb => build(|k| {
                let n = u8::get(b, k);
                if n & 0x80 != 0 { 0 } else { u8::get(a, n as usize & 15) }
            }),
            palignr => {
                let n = imm as usize;
                build(|k| match n + k {
                    j @ 0..16 => u8::get(b, j),
                    j @ 16..32 => u8::get(a, j - 16),
                    _ => 0,
                })
            }
            // The count is the second operand.
            pslldq => if b < 16 { a << (8 * b) } else { 0 },
            psrldq => if b < 16 { a >> (8 * b) } else { 0 },
            pblendvb => build(|k| u8::get(if u8::get(self.xmm[0], k) >> 7 != 0 { b } else { a }, k)),
            blendvps => build(|k| u32::get(if u32::get(self.xmm[0], k) >> 31 != 0 { b } else { a }, k)),
            blendvpd => build(|k| u64::get(if u64::get(self.xmm[0], k) >> 63 != 0 { b } else { a }, k)),
            blendps => build(|k| u32::get(if imm >> k & 1 != 0 { b } else { a }, k)),
            blendpd => build(|k| u64::get(if imm >> k & 1 != 0 { b } else { a }, k)),
            pblendw => build(|k| u16::get(if imm >> k & 1 != 0 { b } else { a }, k)),
            insertps => {
                // A memory source is a single element.
                let from = if let Operand::Mem(_) = i.operands[1] { 0 } else { imm >> 6 & 3 };
                let x = u32::get(b, from as usize).put(a, (imm >> 4 & 3) as usize);
                build(|k| if imm >> k & 1 != 0 { 0 } else { u32::get(x, k) })
            }

            // ---- Integer arithmetic ----
            paddb => zip(a, b, u8::wrapping_add),
            paddw => zip(a, b, u16::wrapping_add),
            paddd => zip(a, b, u32::wrapping_add),
            paddq => zip(a, b, u64::wrapping_add),
            psubb => zip(a, b, u8::wrapping_sub),
            psubw => zip(a, b, u16::wrapping_sub),
            psubd => zip(a, b, u32::wrapping_sub),
            psubq => zip(a, b, u64::wrapping_sub),
            paddsb => zip(a, b, i8::saturating_add),
            paddsw => zip(a, b, i16::saturating_add),
            paddusb => zip(a, b, u8::saturating_add),
            paddusw => zip(a, b, u16::saturating_add),
            psubsb => zip(a, b, i8::saturating_sub),
            psubsw => zip(a, b, i16::saturating_sub),
            psubusb => zip(a, b, u8::saturating_sub),
            psubusw => zip(a, b, u16::saturating_sub),
            pminub => zip(a, b, <u8 as Ord>::min),
            pminuw => zip(a, b, <u16 as Ord>::min),
            pminud => zip(a, b, <u32 as Ord>::min),
            pminsb => zip(a, b, <i8 as Ord>::min),
            pminsw => zip(a, b, <i16 as Ord>::min),
            pminsd => zip(a, b, <i32 as Ord>::min),
            pmaxub => zip(a, b, <u8 as Ord>::max),
            pmaxuw => zip(a, b, <u16 as Ord>::max),
            pmaxud => zip(a, b, <u32 as Ord>::max),
            pmaxsb => zip(a, b, <i8 as Ord>::max),
            pmaxsw => zip(a, b, <i16 as Ord>::max),
            pmaxsd => zip(a, b, <i32 as Ord>::max),
            pcmpeqb => zip(a, b, |a: i8, b| ones(a == b, -1) as i8),
            pcmpeqw => zip(a, b, |a: i16, b| ones(a == b, -1) as i16),
            pcmpeqd => zip(a, b, |a: i32, b| ones(a == b, -1) as i32),
            pcmpeqq => zip(a, b, |a: i64, b| ones(a == b, -1)),
            pcmpgtb => zip(a, b, |a: i8, b| ones(a > b, -1) as i8),
            pcmpgtw => zip(a, b, |a: i16, b| ones(a > b, -1) as i16),
            pcmpgtd => zip(a, b, |a: i32, b| ones(a > b, -1) as i32),
            pcmpgtq => zip(a, b, |a: i64, b| ones(a > b, -1)),
            pavgb => zip(a, b, |a: u8, b| ((a as u16 + b as u16 + 1) >> 1) as u8),
            pavgw => zip(a, b, |a: u16, b| ((a as u32 + b as u32 + 1) >> 1) as u16),
            pmullw => zip(a, b, i16::wrapping_mul),
            pmulld => zip(a, b, i32::wrapping_mul),
            pmulhw => zip(a, b, |a: i16, b| (a as i32 * b as i32 >> 16) as i16),
            pmulhuw => zip(a, b, |a: u16, b| (a as u32 * b as u32 >> 16) as u16),
            pmulhrsw => zip(a, b, |a: i16, b| (((a as i32 * b as i32 >> 14) + 1) >> 1) as i16),
            pmuludq => zip(a, b, |a: u64, b| (a as u32 as u64) * (b as u32 as u64)),
            pmuldq => zip(a, b, |a: i64, b| (a as i32 as i64) * (b as i32 as i64)),
            pmaddwd => build(|k| {
                let p = |k| i16::get(a, k) as i32 * i16::get(b, k) as i32;
                p(2 * k).wrapping_add(p(2 * k + 1))
            }),
            pmaddubsw => build(|k| {
                let p = |k| u8::get(a, k) as i32 * i8::get(b, k) as i32;
                (p(2 * k) + p(2 * k + 1)).clamp(-32768, 32767) as i16
            }),
            psadbw => build(|k| {
                (8 * k..8 * k + 8).map(|k| u8::get(a, k).abs_diff(u8::get(b, k)) as u64).sum::<u64>()
            }),
            mpsadbw => {
                let (from, block) = ((imm >> 2 & 1) as usize * 4, (imm & 3) as usize * 4);
                build(|k| {
                    let d = |j| u8::get(a, from + k + j).abs_diff(u8::get(b, block + j)) as u16;
                    (0..4).map(d).sum::<u16>()
                })
            }
            phaddw => horizontal(a, b, i16::wrapping_add),
            phaddd => horizontal(a, b, i32::wrapping_add),
            phaddsw => horizontal(a, b, i16::saturating_add),
            phsubw => horizontal(a, b, i16::wrapping_sub),
            phsubd => horizontal(a, b, i32::wrapping_sub),
            phsubsw => horizontal(a, b, i16::saturating_sub),
            psignb => zip(a, b, |a: i8, b| a.wrapping_mul(b.signum())),
            psignw => zip(a, b, |a: i16, b| a.wrapping_mul(b.signum())),
            psignd => zip(a, b, |a: i32, b| a.wrapping_mul(b.signum())),
            pabsb => widen(b, i8::unsigned_abs),
            pabsw => widen(b, i16::unsigned_abs),
            pabsd => widen(b, i32::unsigned_abs),
            phminposuw => {
                let k = (0..8).min_by_key(|&k| u16::get(b, k)).unwrap_or(0);
                u16::get(b, k) as u128 | (k as u128) << 16
            }
            pclmulqdq => clmul(u64::get(a, (imm & 1) as usize), u64::get(b, (imm >> 4 & 1) as usize)),
            psllw | pslld | psllq | psrlw | psrld | psrlq | psraw | psrad => {
                let count = if let Operand::Imm(n) = i.operands[1] { n as u64 } else { b as u64 };
                shift_lanes(i.op, a, count)
            }
            pmovsxbw => widen(b, |v: i8| v as i16),
            pmovsxbd => widen(b, |v: i8| v as i32),
            pmovsxbq => widen(b, |v: i8| v as i64),
            pmovsxwd => widen(b, |v: i16| v as i32),
            pmovsxwq => widen(b, |v: i16| v as i64),
            pmovsxdq => widen(b, |v: i32| v as i64),
            pmovzxbw => widen(b, |v: u8| v as u16),
            pmovzxbd => widen(b, |v: u8| v as u32),
            pmovzxbq => widen(b, |v: u8| v as u64),
            pmovzxwd => widen(b, |v: u16| v as u32),
            pmovzxwq => widen(b, |v: u16| v as u64),
            pmovzxdq => widen(b, |v: u32| v as u64),

            // ---- Floating point ----
            sqrtps => widen(b, |v: f32| square_root(v, mode)),
            sqrtpd => widen(b, |v: f64| square_root(v, mode)),
            // Hardware approximates these two; the exact result is within its tolerance.
            rcpps => widen(b, |v: f32| basic(4, 1.0, v, NEAREST)),
            rsqrtps => widen(b, |v: f32| basic(4, 1.0, square_root(v, NEAREST), NEAREST)),
            haddps => horizontal(a, b, |a: f32, b| basic(0, a, b, mode)),
            haddpd => horizontal(a, b, |a: f64, b| basic(0, a, b, mode)),
            hsubps => horizontal(a, b, |a: f32, b| basic(2, a, b, mode)),
            hsubpd => horizontal(a, b, |a: f64, b| basic(2, a, b, mode)),
            addsubps => build(|k| basic(if k & 1 == 0 { 2 } else { 0 }, f32::get(a, k), f32::get(b, k), mode)),
            addsubpd => build(|k| basic(if k & 1 == 0 { 2 } else { 0 }, f64::get(a, k), f64::get(b, k), mode)),
            cmpps => zip(a, b, |a: f32, b| compare(imm, a, b)),
            cmppd => zip(a, b, |a: f64, b| compare(imm, a, b)),
            dpps => dot::<f32>(a, b, imm, mode),
            dppd => dot::<f64>(a, b, imm, mode),
            roundps | roundpd => {
                let mode = if imm & 4 != 0 { self.rounding() } else { imm as u32 };
                if i.op == roundps {
                    widen(b, |v: f32| v.round_to(mode))
                } else {
                    widen(b, |v: f64| v.round_to(mode))
                }
            }
            cvtps2pd => widen(b, extend),
            cvtpd2ps => {
                f32::put(narrow(f64::get(b, 0), mode), 0, 0) | f32::put(narrow(f64::get(b, 1), mode), 0, 1)
            }
            cvtdq2ps => widen(b, |v: i32| from_int::<f32>(v as i64, mode)),
            cvtdq2pd => widen(b, |v: i32| v as f64),
            cvtps2dq => widen(b, |v: f32| round(v as f64, self.rounding())),
            cvttps2dq => widen(b, |v: f32| round(v as f64, 3)),
            cvtpd2dq | cvttpd2dq => {
                let mode = if i.op == cvttpd2dq { 3 } else { self.rounding() };
                build(|k| if k < 2 { round(f64::get(b, k), mode) } else { 0 })
            }
            other => unreachable!("{other:?} is not an SSE operation"),
        }
    }
}
