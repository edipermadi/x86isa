//! Floating-point arithmetic in software, for the 80-bit format of the x87 unit and for
//! rounding modes the host does not use. Exception flags are not computed.

use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Zero,
    Finite,
    Infinite,
    Nan,
}

/// An unpacked number. Finite ones have the value `mant * 2^(exp - 63)` with the top bit
/// of `mant` set; for NaNs `mant` is the significand of the 80-bit format.
#[derive(Clone, Copy, Debug)]
pub struct Soft {
    pub kind: Kind,
    pub sign: bool,
    pub exp: i32,
    pub mant: u64,
}

/// Precision and exponent range to round to.
#[derive(Clone, Copy)]
pub struct Format {
    pub bits: u32,
    pub min: i32,
    pub max: i32,
}

pub const SINGLE: Format = Format { bits: 24, min: -126, max: 127 };
pub const DOUBLE: Format = Format { bits: 53, min: -1022, max: 1023 };
pub const EXTENDED: Format = Format { bits: 64, min: -16382, max: 16383 };

pub const NEAREST: u32 = 0;
pub const DOWN: u32 = 1;
pub const UP: u32 = 2;
pub const TRUNCATE: u32 = 3;

const TOP: u64 = 1 << 63;
const QUIET: u64 = 3 << 62;

/// Shift right, keeping a record of lost bits in the lowest one.
fn shift_sticky(v: u128, n: u32) -> u128 {
    match n {
        0 => v,
        1..128 => v >> n | (v << (128 - n) != 0) as u128,
        _ => (v != 0) as u128,
    }
}

/// Whether to round a magnitude up, given the lowest kept bit and the discarded
/// fraction compared with one half.
fn round_up(mode: u32, sign: bool, odd: bool, half: Ordering, inexact: bool) -> bool {
    match mode {
        NEAREST => half == Ordering::Greater || half == Ordering::Equal && odd,
        DOWN => sign && inexact,
        UP => !sign && inexact,
        _ => false,
    }
}

impl Soft {
    pub const DEFAULT_NAN: Soft = Soft { kind: Kind::Nan, sign: true, exp: 0, mant: QUIET };

    /// Encodings that only the 8087 used; any operation on them gives the default NaN.
    const UNSUPPORTED: Soft = Soft { mant: 0, ..Self::DEFAULT_NAN };

    pub fn zero(sign: bool) -> Self {
        Soft { kind: Kind::Zero, sign, exp: 0, mant: 0 }
    }

    pub fn infinity(sign: bool) -> Self {
        Soft { kind: Kind::Infinite, sign, exp: 0, mant: 0 }
    }

    pub fn is_nan(self) -> bool {
        self.kind == Kind::Nan
    }

    pub fn negated(self) -> Self {
        Soft { sign: !self.sign, ..self }
    }

    /// `mant * 2^(exp - 63)` for any `mant`.
    fn normalized(sign: bool, exp: i32, mant: u64) -> Self {
        if mant == 0 {
            return Self::zero(sign);
        }
        let n = mant.leading_zeros();
        Soft { kind: Kind::Finite, sign, exp: exp - n as i32, mant: mant << n }
    }

    /// Round `mant * 2^(exp - 127)`, whose lowest bit may be sticky, to a format.
    fn rounded(sign: bool, exp: i32, mant: u128, f: Format, mode: u32) -> Self {
        if mant == 0 {
            return Self::zero(sign);
        }
        let n = mant.leading_zeros();
        let (mut mant, mut exp) = (mant << n, exp - n as i32);
        if exp < f.min {
            mant = shift_sticky(mant, (f.min - exp) as u32);
            exp = f.min;
        }
        let drop = 128 - f.bits;
        let rest = mant << f.bits;
        let mut kept = (mant >> drop) as u64;
        if round_up(mode, sign, kept & 1 != 0, rest.cmp(&(1 << 127)), rest != 0) {
            kept = kept.wrapping_add(1);
            if kept == 0 || f.bits < 64 && kept >> f.bits != 0 {
                (kept, exp) = (1 << (f.bits - 1), exp + 1);
            }
        }
        if exp > f.max {
            let to_infinity = round_up(mode, sign, true, Ordering::Greater, true);
            if to_infinity {
                return Self::infinity(sign);
            }
            (kept, exp) = (u64::MAX >> (64 - f.bits), f.max);
        }
        Self::normalized(sign, exp, kept << (64 - f.bits))
    }

    pub fn round_to(self, f: Format, mode: u32) -> Self {
        match self.kind {
            Kind::Finite => Self::rounded(self.sign, self.exp, (self.mant as u128) << 64, f, mode),
            Kind::Nan => Soft { mant: self.mant | QUIET, ..self },
            _ => self,
        }
    }

    // ---- Conversions ----

    pub fn from_int(v: i64) -> Self {
        Self::normalized(v < 0, 63, v.unsigned_abs())
    }

    fn from_bits(bits: u64, f: Format, width: u32) -> Self {
        let sign = bits >> (width - 1) & 1 != 0;
        let fraction = (bits << (65 - f.bits)) >> 1;
        let exponent = (bits & !(1 << (width - 1))) >> (f.bits - 1);
        match exponent as i32 - f.max {
            e if e > f.max && fraction == 0 => Self::infinity(sign),
            e if e > f.max => Soft { kind: Kind::Nan, sign, exp: 0, mant: TOP | fraction },
            _ if exponent == 0 => Self::normalized(sign, f.min, fraction),
            e => Self::normalized(sign, e, TOP | fraction),
        }
    }

    fn to_bits(self, f: Format, width: u32, mode: u32) -> u64 {
        let v = self.round_to(f, mode);
        let special = (2 * f.max as u64 + 1) << (f.bits - 1);
        let magnitude = match v.kind {
            Kind::Zero => 0,
            Kind::Infinite => special,
            Kind::Nan => special | (v.mant & !TOP) >> (64 - f.bits),
            Kind::Finite if v.exp < f.min => v.mant >> (64 - f.bits) >> (f.min - v.exp),
            Kind::Finite => {
                ((v.exp + f.max) as u64) << (f.bits - 1) | (v.mant & !TOP) >> (64 - f.bits)
            }
        };
        magnitude | (v.sign as u64) << (width - 1)
    }

    pub fn from_f32(v: f32) -> Self {
        Self::from_bits(v.to_bits() as u64, SINGLE, 32)
    }

    pub fn from_f64(v: f64) -> Self {
        Self::from_bits(v.to_bits(), DOUBLE, 64)
    }

    pub fn to_f32(self, mode: u32) -> f32 {
        f32::from_bits(self.to_bits(SINGLE, 32, mode) as u32)
    }

    pub fn to_f64(self, mode: u32) -> f64 {
        f64::from_bits(self.to_bits(DOUBLE, 64, mode))
    }

    /// Round to an integer value.
    pub fn integral(self, mode: u32) -> Self {
        if self.kind != Kind::Finite || self.exp >= 63 {
            return self.round_to(EXTENDED, mode);
        }
        let v = if self.exp < -1 { 1 } else { (self.mant as u128) << (self.exp + 1) };
        // The integer part is in the high half, the fraction in the low one.
        let (whole, rest) = ((v >> 64) as u64, v as u64);
        let up = round_up(mode, self.sign, whole & 1 != 0, rest.cmp(&TOP), rest != 0);
        Self::normalized(self.sign, 63, whole + up as u64)
    }

    /// Convert to a signed integer of `bits` bits; `None` if it does not fit.
    pub fn to_int(self, bits: u32, mode: u32) -> Option<i64> {
        let v = self.integral(mode);
        match v.kind {
            Kind::Zero => Some(0),
            Kind::Finite if v.exp < bits as i32 - 1 => {
                let m = (v.mant >> (63 - v.exp)) as i64;
                Some(if v.sign { -m } else { m })
            }
            Kind::Finite if v.sign && v.exp == bits as i32 - 1 && v.mant == TOP => {
                Some(i64::MIN >> (64 - bits))
            }
            _ => None,
        }
    }

    // ---- Arithmetic ----

    /// The NaN that an x87 operation on at least one NaN returns.
    pub fn pick_nan(a: Self, b: Self) -> Self {
        let quiet = |v: Self| v.mant & QUIET == QUIET;
        if [a, b].iter().any(|v| v.is_nan() && v.mant == 0) {
            return Self::DEFAULT_NAN;
        }
        let first = match (a.is_nan(), b.is_nan()) {
            (true, false) => true,
            (false, _) => false,
            // A quiet NaN wins over a signalling one, then the larger significand.
            _ if quiet(a) != quiet(b) => quiet(a),
            _ if a.mant != b.mant => a.mant > b.mant,
            _ => !a.sign,
        };
        let v = if first { a } else { b };
        Soft { mant: v.mant | QUIET, ..v }
    }

    pub fn add(a: Self, b: Self, f: Format, mode: u32) -> Self {
        use Kind::*;
        match (a.kind, b.kind) {
            (Nan, _) | (_, Nan) => Self::pick_nan(a, b),
            (Infinite, Infinite) if a.sign != b.sign => Self::DEFAULT_NAN,
            (Infinite, _) => a,
            (_, Infinite) => b,
            (Zero, Zero) => Self::zero(if a.sign == b.sign { a.sign } else { mode == DOWN }),
            (Zero, _) => b.round_to(f, mode),
            (_, Zero) => a.round_to(f, mode),
            _ => {
                let (a, b) = if (a.exp, a.mant) >= (b.exp, b.mant) { (a, b) } else { (b, a) };
                // One spare bit at the top for the carry.
                let x = (a.mant as u128) << 63;
                let y = shift_sticky((b.mant as u128) << 63, (a.exp - b.exp) as u32);
                let sum = if a.sign == b.sign { x + y } else { x - y };
                if sum == 0 {
                    return Self::zero(mode == DOWN);
                }
                Self::rounded(a.sign, a.exp + 1, sum, f, mode)
            }
        }
    }

    pub fn mul(a: Self, b: Self, f: Format, mode: u32) -> Self {
        use Kind::*;
        let sign = a.sign != b.sign;
        match (a.kind, b.kind) {
            (Nan, _) | (_, Nan) => Self::pick_nan(a, b),
            (Infinite, Zero) | (Zero, Infinite) => Self::DEFAULT_NAN,
            (Infinite, _) | (_, Infinite) => Self::infinity(sign),
            (Zero, _) | (_, Zero) => Self::zero(sign),
            _ => Self::rounded(sign, a.exp + b.exp + 1, a.mant as u128 * b.mant as u128, f, mode),
        }
    }

    pub fn div(a: Self, b: Self, f: Format, mode: u32) -> Self {
        use Kind::*;
        let sign = a.sign != b.sign;
        match (a.kind, b.kind) {
            (Nan, _) | (_, Nan) => Self::pick_nan(a, b),
            (Infinite, Infinite) | (Zero, Zero) => Self::DEFAULT_NAN,
            (Infinite, _) | (_, Zero) => Self::infinity(sign),
            (Zero, _) | (_, Infinite) => Self::zero(sign),
            _ => {
                // 95 or 96 bits of quotient and a sticky bit.
                let (n, d) = ((a.mant as u128) << 63, b.mant as u128);
                let (high, rest) = (n / d, (n % d) << 32);
                let q = (high << 32 | rest / d) << 1 | (rest % d != 0) as u128;
                Self::rounded(sign, a.exp - b.exp + 31, q, f, mode)
            }
        }
    }

    pub fn sqrt(self, f: Format, mode: u32) -> Self {
        match self.kind {
            Kind::Nan => Self::pick_nan(self, self),
            Kind::Zero => self,
            _ if self.sign => Self::DEFAULT_NAN,
            Kind::Infinite => self,
            Kind::Finite => {
                let n = (self.mant as u128) << (63 + (self.exp & 1));
                let root = n.isqrt();
                let rest = n - root * root;
                let m = root << 2 | ((rest > root) as u128) << 1 | (rest != 0) as u128;
                Self::rounded(false, (self.exp >> 1) + 62, m, f, mode)
            }
        }
    }

    /// `None` if either is a NaN.
    pub fn compare(a: Self, b: Self) -> Option<Ordering> {
        let key = |v: Self| match v.kind {
            Kind::Zero => (i32::MIN, 0),
            Kind::Infinite => (i32::MAX, 0),
            _ => (v.exp, v.mant),
        };
        if a.is_nan() || b.is_nan() {
            return None;
        }
        if a.kind == Kind::Zero && b.kind == Kind::Zero {
            return Some(Ordering::Equal);
        }
        let sign = |v: Self| if v.kind == Kind::Zero { 0 } else { 1 - 2 * v.sign as i32 };
        Some(sign(a).cmp(&sign(b)).then_with(|| {
            let magnitude = key(a).cmp(&key(b));
            if a.sign { magnitude.reverse() } else { magnitude }
        }))
    }

    /// Remainder and the low bits of the quotient, which is truncated or, if `nearest`,
    /// rounded to the nearest integer.
    pub fn remainder(a: Self, b: Self, nearest: bool) -> (Self, u64) {
        use Kind::*;
        match (a.kind, b.kind) {
            (Nan, _) | (_, Nan) => return (Self::pick_nan(a, b), 0),
            (Infinite, _) | (_, Zero) => return (Self::DEFAULT_NAN, 0),
            (Zero, _) | (_, Infinite) => return (a, 0),
            _ => {}
        }
        if a.exp < b.exp - 1 || a.exp < b.exp && !nearest {
            return (a, 0);
        }
        // Long division, one bit at a time. `r` is in units of the last place of `b`,
        // or half of that if `a` is the smaller one.
        let half = a.exp < b.exp;
        let d = (b.mant as u128) << half as u32;
        let (mut r, mut q) = (a.mant as u128, 0u64);
        for k in 0..=(a.exp - b.exp).max(0) {
            if k != 0 {
                r <<= 1;
                q <<= 1;
            }
            if r >= d {
                r -= d;
                q |= 1;
            }
        }
        let mut sign = a.sign;
        if nearest && (2 * r > d || 2 * r == d && q & 1 != 0) {
            (r, q, sign) = (d - r, q.wrapping_add(1), !sign);
        }
        if r == 0 {
            return (Self::zero(a.sign), q);
        }
        (Self::rounded(sign, b.exp - half as i32 + 64, r, EXTENDED, NEAREST), q)
    }

    // ---- The 80-bit format ----

    /// From the significand and the sign and exponent word.
    pub fn from_f80(mant: u64, se: u16) -> Self {
        let (sign, exp) = (se >> 15 != 0, (se & 0x7fff) as i32);
        match (exp, mant & TOP != 0) {
            (0, _) => Self::normalized(sign, EXTENDED.min, mant),
            (_, false) => Self::UNSUPPORTED,
            (0x7fff, _) if mant == TOP => Self::infinity(sign),
            (0x7fff, _) => Soft { kind: Kind::Nan, sign, exp: 0, mant },
            _ => Soft { kind: Kind::Finite, sign, exp: exp - EXTENDED.max, mant },
        }
    }

    /// The number must already fit, as results of arithmetic do.
    pub fn to_f80(self) -> (u64, u16) {
        let (mant, exp) = match self.kind {
            Kind::Zero => (0, 0),
            Kind::Infinite => (TOP, 0x7fff),
            Kind::Nan => (self.mant, 0x7fff),
            Kind::Finite if self.exp < EXTENDED.min => {
                (self.mant >> (EXTENDED.min - self.exp).min(63), 0)
            }
            Kind::Finite => (self.mant, (self.exp + EXTENDED.max) as u16),
        };
        (mant, exp | (self.sign as u16) << 15)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The software arithmetic must agree with the host's in the mode the host uses.
    #[test]
    fn agrees_with_the_host() {
        let mut x = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Often use nearby exponents, so that cancellation and denormals occur.
            match x % 4 {
                0 => x,
                1 => x & 0x800f_ffff_ffff_ffff | (1000 + x % 50) << 52,
                2 => x & 0x800f_ffff_ffff_ffff | (x % 60) << 52,
                _ => x & 0xfff0_0000_0000_0000 | x & 0xff,
            }
        };
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
        for _ in 0..300_000 {
            let (a, b) = (f64::from_bits(next()), f64::from_bits(next()));
            let (s, t) = (Soft::from_f64(a), Soft::from_f64(b));
            assert!(same(s.to_f64(NEAREST), a), "{a:e}");
            assert!(same(Soft::add(s, t, DOUBLE, NEAREST).to_f64(NEAREST), a + b), "{a:e} + {b:e}");
            assert!(same(Soft::mul(s, t, DOUBLE, NEAREST).to_f64(NEAREST), a * b), "{a:e} * {b:e}");
            assert!(same(Soft::div(s, t, DOUBLE, NEAREST).to_f64(NEAREST), a / b), "{a:e} / {b:e}");
            assert!(same(s.sqrt(DOUBLE, NEAREST).to_f64(NEAREST), a.sqrt()), "sqrt {a:e}");
            assert!(same(Soft::remainder(s, t, false).0.to_f64(NEAREST), a % b), "{a:e} % {b:e}");
            assert_eq!(s.to_f32(NEAREST).to_bits() << 1 >> 1, (a as f32).to_bits() << 1 >> 1, "{a:e}");
            assert_eq!(Soft::compare(s, t), a.partial_cmp(&b));
            assert!(same(s.integral(NEAREST).to_f64(NEAREST), a.round_ties_even()), "{a:e}");
        }
    }
}
