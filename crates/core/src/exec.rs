//! Execution of general-purpose instructions.
//!
//! Memory is written before registers and flags, so that a faulting instruction
//! leaves the processor state unchanged.

use crate::cpu::{Cpu, Fault, RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP, Stop, flag::*};
use crate::decode::{Instr, Mode, Op, Operand, RIP, Seg};

fn mask(size: u8) -> u64 {
    u64::MAX >> (64 - 8 * size as u32)
}

fn msb(v: u64, size: u8) -> bool {
    v >> (8 * size as u32 - 1) & 1 != 0
}

pub(crate) fn sext(v: u64, size: u8) -> i64 {
    let shift = 64 - 8 * size as u32;
    (v << shift) as i64 >> shift
}

fn when(on: bool, bit: u64) -> u64 {
    if on { bit } else { 0 }
}

/// Sign, zero and parity of a result.
fn szp(v: u64, size: u8) -> u64 {
    let v = v & mask(size);
    when(v == 0, ZF) | when(msb(v, size), SF) | when((v as u8).count_ones() & 1 == 0, PF)
}

/// Sum and all status flags. The operands must be zero-extended.
fn add(a: u64, b: u64, carry: bool, size: u8) -> (u64, u64) {
    let r = a.wrapping_add(b).wrapping_add(carry as u64) & mask(size);
    let carries = a & b | (a | b) & !r;
    let f = when(msb(carries, size), CF) | when(carries & 8 != 0, AF);
    (r, f | when(msb((a ^ r) & (b ^ r), size), OF) | szp(r, size))
}

fn sub(a: u64, b: u64, borrow: bool, size: u8) -> (u64, u64) {
    let r = a.wrapping_sub(b).wrapping_sub(borrow as u64) & mask(size);
    let borrows = !a & b | !(a ^ b) & r;
    let f = when(msb(borrows, size), CF) | when(borrows & 8 != 0, AF);
    (r, f | when(msb((a ^ b) & (a ^ r), size), OF) | szp(r, size))
}

/// Result and flags of a rotate or shift by a count that is already masked and not zero.
/// Flags the architecture leaves undefined get some deterministic value.
fn shift(op: Op, a: u64, count: u32, size: u8, flags: u64) -> (u64, u64) {
    let bits = 8 * size as u32;
    let m = mask(size);
    let top2 = |r: u64| msb(r, size) != msb(r << 1, size);
    match op {
        Op::shl => {
            let r = a << count & m;
            let cf = count <= bits && a >> (bits - count) & 1 != 0;
            (r, flags & !STATUS | when(cf, CF) | when(msb(r, size) != cf, OF) | szp(r, size))
        }
        Op::shr => {
            let r = a >> count;
            let cf = a >> (count - 1) & 1 != 0;
            (r, flags & !STATUS | when(cf, CF) | when(msb(a, size), OF) | szp(r, size))
        }
        Op::sar => {
            let s = sext(a, size);
            let r = (s >> count) as u64 & m;
            (r, flags & !STATUS | when(s >> (count - 1) & 1 != 0, CF) | szp(r, size))
        }
        Op::rol | Op::ror => {
            let n = count % bits;
            let left = if op == Op::rol { n } else { (bits - n) % bits };
            let r = if left == 0 { a } else { (a << left | a >> (bits - left)) & m };
            let (cf, of) = if op == Op::rol {
                (r & 1 != 0, msb(r, size) != (r & 1 != 0))
            } else {
                (msb(r, size), top2(r))
            };
            (r, flags & !(CF | OF) | when(cf, CF) | when(of, OF))
        }
        _ => {
            // Rotate through carry, as one value of bits + 1 bits.
            let n = count % (bits + 1);
            let left = if op == Op::rcl { n } else { (bits + 1 - n) % (bits + 1) };
            let wide = a as u128 | ((flags & CF) as u128) << bits;
            let wide = if left == 0 { wide } else { wide << left | wide >> (bits + 1 - left) };
            let (r, cf) = (wide as u64 & m, wide >> bits & 1 != 0);
            let of = if op == Op::rcl { msb(r, size) != cf } else { top2(r) };
            (r, flags & !(CF | OF) | when(cf, CF) | when(of, OF))
        }
    }
}

fn pext(v: u64, mut m: u64) -> u64 {
    let (mut r, mut k) = (0, 0);
    while m != 0 {
        r |= (v >> m.trailing_zeros() & 1) << k;
        k += 1;
        m &= m - 1;
    }
    r
}

fn pdep(v: u64, mut m: u64) -> u64 {
    let (mut r, mut k) = (0, 0);
    while m != 0 {
        r |= (v >> k & 1) << m.trailing_zeros();
        k += 1;
        m &= m - 1;
    }
    r
}

fn crc32c(crc: u32, data: u64, size: u8) -> u32 {
    let mut crc = crc as u64 ^ (data & mask(size));
    // At most 64 bits are shifted out; the high half of a quadword is folded in on the way.
    for _ in 0..8 * size {
        crc = crc >> 1 ^ if crc & 1 != 0 { 0x82f6_3b78 } else { 0 };
    }
    crc as u32
}

impl Cpu {
    /// Address of the memory operand.
    #[inline]
    pub(crate) fn address(&self, i: &Instr) -> u64 {
        let m = &i.mem;
        let mut a = m.disp as u64;
        match m.base {
            Some(RIP) => a = a.wrapping_add(self.next),
            Some(b) => a = a.wrapping_add(self.r[b as usize]),
            None => {}
        }
        if let Some(x) = m.index {
            a = a.wrapping_add(self.r[x as usize] << m.scale);
        }
        self.wrap((a & mask(m.width)).wrapping_add(self.segment(i)))
    }

    fn segment(&self, i: &Instr) -> u64 {
        match i.mem.seg {
            Seg::None => 0,
            Seg::Fs => self.fs_base,
            Seg::Gs => self.gs_base,
        }
    }

    #[inline(always)]
    pub(crate) fn load(&self, addr: u64, size: u8) -> Result<u64, Fault> {
        match size {
            1 => self.mem.read::<1>(addr).map(|b| b[0] as u64),
            2 => self.mem.read(addr).map(|b| u16::from_le_bytes(b) as u64),
            4 => self.mem.read(addr).map(|b| u32::from_le_bytes(b) as u64),
            _ => self.mem.read(addr).map(u64::from_le_bytes),
        }
        .map_err(Fault::Read)
    }

    #[inline(always)]
    pub(crate) fn store(&mut self, addr: u64, v: u64, size: u8) -> Result<(), Fault> {
        self.mem.write(addr, &v.to_le_bytes()[..size as usize]).map_err(Fault::Write)
    }

    /// Value of an operand, zero-extended; immediates are truncated to `size` bytes.
    #[inline(always)]
    pub(crate) fn read(&self, i: &Instr, k: usize, size: u8) -> Result<u64, Fault> {
        Ok(match i.operands[k] {
            Operand::Reg(n, size) => self.r[n as usize] & mask(size),
            Operand::High(n) => self.r[n as usize] >> 8 & 0xff,
            Operand::Mem(size) => self.load(self.address(i), size)?,
            Operand::Seg(n) => self.selectors[n as usize] as u64,
            Operand::Imm(v) | Operand::Rel(v) => v as u64 & mask(size),
            Operand::Xmm(_) | Operand::St(_) | Operand::None => 0,
        })
    }

    #[inline(always)]
    pub(crate) fn set_reg(&mut self, n: usize, v: u64, size: u8) {
        self.r[n] = match size {
            8 => v,
            4 => v & 0xffff_ffff,
            _ => self.r[n] & !mask(size) | v & mask(size),
        };
    }

    #[inline(always)]
    pub(crate) fn write(&mut self, i: &Instr, k: usize, v: u64) -> Result<(), Fault> {
        match i.operands[k] {
            Operand::Reg(n, size) => self.set_reg(n as usize, v, size),
            Operand::High(n) => {
                self.r[n as usize] = self.r[n as usize] & !0xff00 | (v & 0xff) << 8;
            }
            Operand::Mem(size) => self.store(self.address(i), v, size)?,
            Operand::Seg(n) => self.load_segment(n, v as u16)?,
            _ => {}
        }
        Ok(())
    }

    fn load_segment(&mut self, n: u8, selector: u16) -> Result<(), Fault> {
        const FIRST_TLS: usize = 12;
        let entry = (selector >> 3) as usize;
        let base = match selector & !3 {
            0 if n != 2 => 0,
            0x20 | 0x28 if selector & 3 == 3 => 0,
            _ if n != 2 && selector & 7 == 3 => {
                let base = entry.checked_sub(FIRST_TLS).and_then(|k| *self.tls.get(k)?);
                base.ok_or(Fault::Selector(selector))? as u64
            }
            _ => return Err(Fault::Selector(selector)),
        };
        // Code and stack segments differ in more than their base.
        if n == 2 && entry != 5 {
            return Err(Fault::Selector(selector));
        }
        match n {
            4 => self.fs_base = base,
            5 => self.gs_base = base,
            _ if base != 0 => return Err(Fault::Selector(selector)), // DS and ES stay flat
            _ => {}
        }
        self.selectors[n as usize] = selector;
        Ok(())
    }

    fn set_status(&mut self, f: u64) {
        self.flags = self.flags & !STATUS | f;
    }

    pub(crate) fn condition(&self, cond: u8) -> bool {
        let f = self.flags;
        let less = (f & SF != 0) != (f & OF != 0);
        let c = match cond >> 1 {
            0 => f & OF != 0,
            1 => f & CF != 0,
            2 => f & ZF != 0,
            3 => f & (CF | ZF) != 0,
            4 => f & SF != 0,
            5 => f & PF != 0,
            6 => less,
            _ => less || f & ZF != 0,
        };
        c != (cond & 1 != 0)
    }

    fn push(&mut self, v: u64, size: u8) -> Result<(), Fault> {
        let sp = self.wrap(self.r[RSP].wrapping_sub(size as u64));
        self.store(sp, v, size)?;
        self.r[RSP] = sp;
        Ok(())
    }

    fn pop(&mut self, size: u8) -> Result<u64, Fault> {
        let v = self.load(self.r[RSP], size)?;
        self.r[RSP] = self.wrap(self.r[RSP].wrapping_add(size as u64));
        Ok(v)
    }

    fn branch(&mut self, i: &Instr) -> Result<(), Fault> {
        self.next = match i.operands[0] {
            Operand::Rel(d) => self.next.wrapping_add(d as u64) & mask(i.size),
            _ => self.read(i, 0, i.size)?,
        };
        Ok(())
    }

    #[inline]
    pub(crate) fn exec(&mut self, i: &Instr) -> Result<(), Stop> {
        let s = i.size;
        match i.op {
            Op::mov | Op::movabs | Op::movzx | Op::movnti => {
                let v = self.read(i, 1, s)?;
                self.write(i, 0, v)?;
            }
            Op::movsx | Op::movsxd => {
                let from = match i.operands[1] {
                    Operand::Reg(_, n) | Operand::Mem(n) => n,
                    _ => 1,
                };
                let v = sext(self.read(i, 1, from)?, from) as u64;
                self.write(i, 0, v)?;
            }
            Op::lea => {
                // Segment bases do not take part.
                let a = self.address(i).wrapping_sub(self.segment(i));
                self.write(i, 0, a)?;
            }
            Op::add | Op::adc | Op::sub | Op::sbb | Op::cmp => {
                let (a, b) = (self.read(i, 0, s)?, self.read(i, 1, s)?);
                let carry = matches!(i.op, Op::adc | Op::sbb) && self.flag(CF);
                let f = if matches!(i.op, Op::add | Op::adc) { add } else { sub };
                let (r, f) = f(a, b, carry, s);
                if i.op != Op::cmp {
                    self.write(i, 0, r)?;
                }
                self.set_status(f);
            }
            Op::and | Op::or | Op::xor | Op::test => {
                let (a, b) = (self.read(i, 0, s)?, self.read(i, 1, s)?);
                let r = match i.op {
                    Op::or => a | b,
                    Op::xor => a ^ b,
                    _ => a & b,
                };
                if i.op != Op::test {
                    self.write(i, 0, r)?;
                }
                self.set_status(szp(r, s));
            }
            Op::jcc => {
                if self.condition(i.cond) {
                    self.branch(i)?;
                }
            }
            Op::jmp => self.branch(i)?,
            Op::call => {
                let back = self.next;
                // Read the target first: it may be relative to RSP.
                self.branch(i)?;
                self.push(back, s)?;
            }
            Op::ret => {
                self.next = self.pop(s)?;
                if let Operand::Imm(n) = i.operands[0] {
                    self.r[RSP] = self.wrap(self.r[RSP].wrapping_add(n as u64));
                }
            }
            Op::push => {
                let v = self.read(i, 0, s)?;
                self.push(v, s)?;
            }
            Op::pop => {
                // RSP changes before the destination address is computed or RSP is written.
                let old = self.r[RSP];
                let v = self.pop(s)?;
                if let Err(e) = self.write(i, 0, v) {
                    self.r[RSP] = old;
                    return Err(e.into());
                }
            }
            Op::setcc => self.write(i, 0, self.condition(i.cond) as u64)?,
            Op::cmovcc => {
                let v = self.read(i, 1, s)?;
                let old = self.read(i, 0, s)?;
                // The upper half is cleared even if the condition is false.
                self.write(i, 0, if self.condition(i.cond) { v } else { old })?;
            }
            Op::inc | Op::dec => {
                let a = self.read(i, 0, s)?;
                let (r, f) = if i.op == Op::inc { add(a, 1, false, s) } else { sub(a, 1, false, s) };
                self.write(i, 0, r)?;
                self.set_status(f & !CF | self.flags & CF);
            }
            Op::neg => {
                let (r, f) = sub(0, self.read(i, 0, s)?, false, s);
                self.write(i, 0, r)?;
                self.set_status(f);
            }
            Op::not => {
                let v = !self.read(i, 0, s)?;
                self.write(i, 0, v)?;
            }
            Op::rol | Op::ror | Op::rcl | Op::rcr | Op::shl | Op::shr | Op::sar => {
                let a = self.read(i, 0, s)?;
                let count = self.read(i, 1, 1)? as u32 & if s == 8 { 63 } else { 31 };
                let (r, f) = if count == 0 { (a, self.flags) } else { shift(i.op, a, count, s, self.flags) };
                self.write(i, 0, r)?;
                self.flags = f;
            }
            Op::shld | Op::shrd => self.double_shift(i)?,
            Op::xchg => {
                let (a, b) = (self.read(i, 0, s)?, self.read(i, 1, s)?);
                self.write(i, 0, b)?;
                self.write(i, 1, a)?;
            }
            Op::xadd => {
                let (a, b) = (self.read(i, 0, s)?, self.read(i, 1, s)?);
                let (r, f) = add(a, b, false, s);
                if let Operand::Mem(_) = i.operands[0] {
                    self.write(i, 0, r)?;
                    self.write(i, 1, a)?;
                } else {
                    // The sum wins if both operands are the same register.
                    self.write(i, 1, a)?;
                    self.write(i, 0, r)?;
                }
                self.set_status(f);
            }
            Op::cmpxchg => {
                let (old, new) = (self.read(i, 0, s)?, self.read(i, 1, s)?);
                let (_, f) = sub(self.r[RAX] & mask(s), old, false, s);
                let equal = f & ZF != 0;
                // Memory is written in either case, a register only on success.
                if equal || matches!(i.operands[0], Operand::Mem(_)) {
                    self.write(i, 0, if equal { new } else { old })?;
                }
                if !equal {
                    self.set_reg(RAX, old, s);
                }
                self.set_status(f);
            }
            Op::cmpxchg8b => {
                let a = self.address(i);
                let old = self.load(a, 8)?;
                let equal = old == self.r[RDX] << 32 | self.r[RAX] & 0xffff_ffff;
                let new = self.r[RCX] << 32 | self.r[RBX] & 0xffff_ffff;
                self.store(a, if equal { new } else { old }, 8)?;
                if !equal {
                    self.r[RAX] = old & 0xffff_ffff;
                    self.r[RDX] = old >> 32;
                }
                self.set_flag(ZF, equal);
            }
            Op::cmpxchg16b => {
                let a = self.address(i);
                if a & 15 != 0 {
                    return Err(Fault::Unaligned(a).into());
                }
                let old = self.mem.read(a).map(u128::from_le_bytes).map_err(Fault::Read)?;
                let pair = |high: u64, low: u64| (high as u128) << 64 | low as u128;
                let equal = old == pair(self.r[RDX], self.r[RAX]);
                let new = if equal { pair(self.r[RCX], self.r[RBX]) } else { old };
                self.mem.write(a, &new.to_le_bytes()).map_err(Fault::Write)?;
                if !equal {
                    (self.r[RAX], self.r[RDX]) = (old as u64, (old >> 64) as u64);
                }
                self.set_flag(ZF, equal);
            }
            Op::mul | Op::imul => self.multiply(i)?,
            Op::div | Op::idiv => self.divide(i)?,
            Op::cbw => {
                let v = sext(self.r[RAX] & mask(s / 2), s / 2) as u64;
                self.set_reg(RAX, v, s);
            }
            Op::cwd => {
                let v = if msb(self.r[RAX], s) { u64::MAX } else { 0 };
                self.set_reg(RDX, v, s);
            }
            Op::bt | Op::bts | Op::btr | Op::btc => self.bit_test(i)?,
            Op::bsf | Op::bsr | Op::tzcnt | Op::lzcnt | Op::popcnt => {
                let v = self.read(i, 1, s)?;
                let bits = 8 * s as u32;
                let zeros = v.leading_zeros() - (64 - bits);
                let r = match i.op {
                    Op::popcnt => v.count_ones(),
                    Op::lzcnt => zeros,
                    Op::bsr => bits.wrapping_sub(1 + zeros),
                    _ => v.trailing_zeros().min(bits),
                } as u64;
                match i.op {
                    Op::popcnt => self.set_status(when(v == 0, ZF)),
                    Op::lzcnt | Op::tzcnt => self.set_status(when(v == 0, CF) | when(r == 0, ZF)),
                    _ => self.set_status(when(v == 0, ZF)),
                }
                // BSF and BSR leave the destination alone if there is no bit to find.
                if v != 0 || !matches!(i.op, Op::bsf | Op::bsr) {
                    self.write(i, 0, r)?;
                }
            }
            Op::bswap => {
                let v = self.read(i, 0, s)?;
                // The 16-bit form is undefined; processors clear the register.
                self.write(i, 0, if s == 2 { 0 } else { v.swap_bytes() >> (64 - 8 * s as u32) })?;
            }
            Op::movbe => {
                let v = self.read(i, 1, s)?;
                self.write(i, 0, v.swap_bytes() >> (64 - 8 * s as u32))?;
            }
            Op::crc32 => {
                let v = self.read(i, 1, s)?;
                let r = crc32c(self.read(i, 0, 4)? as u32, v, s);
                self.write(i, 0, r as u64)?;
            }
            Op::adcx | Op::adox => {
                let bit = if i.op == Op::adcx { CF } else { OF };
                let (a, b) = (self.read(i, 0, s)?, self.read(i, 1, s)?);
                let (r, f) = add(a, b, self.flag(bit), s);
                self.write(i, 0, r)?;
                self.set_flag(bit, f & CF != 0);
            }
            Op::pushf => self.push(self.flags, s)?,
            Op::popf => {
                // The trap flag is ignored: the simulator has its own way to single-step.
                const WRITABLE: u64 = STATUS | DF | 1 << 14 | 1 << 18 | 1 << 21;
                let writable = WRITABLE & mask(s);
                self.flags = self.flags & !writable | self.pop(s)? & writable;
            }
            Op::lahf => {
                let v = (self.flags & 0xff) << 8;
                self.r[RAX] = self.r[RAX] & !0xff00 | v;
            }
            Op::sahf => {
                let m = STATUS & 0xff;
                self.flags = self.flags & !m | self.r[RAX] >> 8 & m;
            }
            Op::enter => self.enter(i)?,
            Op::leave => {
                let v = self.load(self.r[RBP], s)?;
                self.r[RSP] = self.wrap(self.r[RBP].wrapping_add(s as u64));
                self.set_reg(RBP, v, s);
            }
            Op::loop_ | Op::loope | Op::loopne => {
                let width = i.mem.width;
                self.set_reg(RCX, self.r[RCX].wrapping_sub(1), width);
                let more = match i.op {
                    Op::loope => self.flag(ZF),
                    Op::loopne => !self.flag(ZF),
                    _ => true,
                };
                if more && self.r[RCX] & mask(width) != 0 {
                    self.branch(i)?;
                }
            }
            Op::jrcxz => {
                if self.r[RCX] & mask(i.mem.width) == 0 {
                    self.branch(i)?;
                }
            }
            Op::xlat => {
                let a = self.r[RBX].wrapping_add(self.r[RAX] & 0xff) & mask(i.mem.width);
                let v = self.load(self.wrap(a.wrapping_add(self.segment(i))), 1)?;
                self.set_reg(RAX, v, 1);
            }
            Op::movs | Op::cmps | Op::stos | Op::lods | Op::scas => self.string(i)?,
            Op::clc => self.set_flag(CF, false),
            Op::stc => self.set_flag(CF, true),
            Op::cmc => self.flags ^= CF,
            Op::cld => self.set_flag(DF, false),
            Op::std => self.set_flag(DF, true),
            Op::nop | Op::pause | Op::endbr64 | Op::endbr32 | Op::prefetch | Op::clflush => {}
            Op::lfence | Op::mfence | Op::sfence => {}
            Op::int3 => {
                self.rip = self.next;
                self.instructions += 1;
                return Err(Stop::Int3);
            }
            Op::int => {
                let n = self.read(i, 0, 1)? as u8;
                if n == 0x80 && self.mode == Mode::Bits32 {
                    return self.syscall32();
                }
                return Err(Fault::Interrupt(n).into());
            }
            Op::ud2 => return Err(Fault::Invalid.into()),
            Op::hlt | Op::cli | Op::sti | Op::in_ | Op::out => return Err(Fault::Privileged.into()),
            Op::syscall => self.syscall()?,
            Op::cpuid => self.cpuid(),
            Op::rdtsc | Op::rdtscp => {
                let t = self.nanoseconds();
                (self.r[RAX], self.r[RDX]) = (t & 0xffff_ffff, t >> 32);
                if i.op == Op::rdtscp {
                    self.r[RCX] = 0;
                }
            }
            Op::xgetbv => return Err(Fault::Invalid.into()), // CPUID does not offer OSXSAVE
            Op::rdrand | Op::rdseed => {
                let v = self.random();
                self.write(i, 0, v)?;
                self.set_status(CF);
            }
            Op::rdfsbase => self.write(i, 0, self.fs_base)?,
            Op::rdgsbase => self.write(i, 0, self.gs_base)?,
            Op::wrfsbase => self.fs_base = self.read(i, 0, 8)?,
            Op::wrgsbase => self.gs_base = self.read(i, 0, 8)?,
            Op::pusha => {
                let sp = self.r[RSP];
                let data: Vec<u8> =
                    (0..8).rev().flat_map(|n| self.r[n].to_le_bytes().into_iter().take(s as usize)).collect();
                let new = self.wrap(sp.wrapping_sub(data.len() as u64));
                self.mem.write(new, &data).map_err(Fault::Write)?;
                self.r[RSP] = new;
            }
            Op::popa => {
                let sp = self.r[RSP];
                let mut values = [0; 8];
                for (k, v) in values.iter_mut().enumerate() {
                    *v = self.load(self.wrap(sp.wrapping_add(k as u64 * s as u64)), s)?;
                }
                // The stored stack pointer is skipped.
                for n in (0..8).filter(|&n| n != RSP) {
                    self.set_reg(n, values[7 - n], s);
                }
                self.r[RSP] = self.wrap(sp.wrapping_add(8 * s as u64));
            }
            Op::daa | Op::das | Op::aaa | Op::aas | Op::aam | Op::aad => self.decimal(i)?,
            Op::salc => self.set_reg(RAX, if self.flag(CF) { 0xff } else { 0 }, 1),
            Op::into => {
                if self.flag(OF) {
                    return Err(Fault::Overflow.into());
                }
            }
            Op::bound => {
                let a = self.address(i);
                let v = sext(self.read(i, 0, s)?, s);
                let low = sext(self.load(a, s)?, s);
                let high = sext(self.load(self.wrap(a.wrapping_add(s as u64)), s)?, s);
                if v < low || v > high {
                    return Err(Fault::Bounds.into());
                }
            }
            Op::arpl => {
                let (a, b) = (self.read(i, 0, 2)?, self.read(i, 1, 2)?);
                let raise = a & 3 < b & 3;
                if raise {
                    self.write(i, 0, a & !3 | b & 3)?;
                }
                self.set_flag(ZF, raise);
            }
            Op::les | Op::lds | Op::lss | Op::lfs | Op::lgs => {
                let a = self.address(i);
                let v = self.load(a, s)?;
                let selector = self.load(self.wrap(a.wrapping_add(s as u64)), 2)? as u16;
                let n = match i.op {
                    Op::les => 0,
                    Op::lss => 2,
                    Op::lds => 3,
                    Op::lfs => 4,
                    _ => 5,
                };
                self.load_segment(n, selector)?;
                self.write(i, 0, v)?;
            }
            Op::ldmxcsr => {
                let v = self.read(i, 0, 4)? as u32;
                if v >> 16 != 0 {
                    return Err(Fault::Invalid.into());
                }
                self.mxcsr = v;
            }
            Op::stmxcsr => self.write(i, 0, self.mxcsr as u64)?,
            Op::andn | Op::bextr | Op::blsr | Op::blsmsk | Op::blsi | Op::bzhi | Op::mulx | Op::pdep
            | Op::pext | Op::sarx | Op::shlx | Op::shrx | Op::rorx => self.bmi(i)?,
            op if op.is_x87() => self.exec_x87(i)?,
            _ => self.exec_sse(i)?,
        }
        Ok(())
    }

    /// Adjustments for packed and unpacked decimal arithmetic.
    fn decimal(&mut self, i: &Instr) -> Result<(), Fault> {
        let (al, ah) = (self.r[RAX] & 0xff, self.r[RAX] >> 8 & 0xff);
        let low = al & 15 > 9 || self.flag(AF);
        match i.op {
            Op::daa | Op::das => {
                let high = al > 0x99 || self.flag(CF);
                let by = if low { 6 } else { 0 } + if high { 0x60 } else { 0 };
                let r = if i.op == Op::daa { al + by } else { al.wrapping_sub(by) } & 0xff;
                // DAS also carries if subtracting six borrows.
                let carry = high || i.op == Op::das && low && al < 6;
                self.set_reg(RAX, r, 1);
                self.set_status(szp(r, 1) | when(carry, CF) | when(low, AF));
            }
            Op::aaa | Op::aas => {
                let mut ax = self.r[RAX] & 0xffff;
                if low {
                    ax = if i.op == Op::aaa { ax + 0x106 } else { ax.wrapping_sub(0x106) };
                }
                self.set_reg(RAX, ax & 0xff0f, 2);
                self.set_status(szp(ax & 15, 1) | when(low, CF | AF));
            }
            Op::aam => {
                let base = self.read(i, 0, 1)?;
                if base == 0 {
                    return Err(Fault::Divide);
                }
                self.set_reg(RAX, al / base << 8 | al % base, 2);
                self.set_status(szp(al % base, 1));
            }
            _ => {
                let r = al + ah * self.read(i, 0, 1)? & 0xff;
                self.set_reg(RAX, r, 2);
                self.set_status(szp(r, 1));
            }
        }
        Ok(())
    }

    fn double_shift(&mut self, i: &Instr) -> Result<(), Fault> {
        let s = i.size;
        let bits = 8 * s as u32;
        let (a, b) = (self.read(i, 0, s)?, self.read(i, 1, s)?);
        let count = self.read(i, 2, 1)? as u32 & if s == 8 { 63 } else { 31 };
        if count == 0 {
            return self.write(i, 0, a);
        }
        // Counts above 16 are undefined for words; processors continue with the first operand.
        let (r, cf) = if s == 2 {
            let (a, b) = (a as u128, b as u128);
            if i.op == Op::shld {
                let wide = a << 32 | b << 16 | a;
                (wide << count >> 32, wide >> (48 - count) & 1)
            } else {
                let wide = a << 32 | b << 16 | a;
                (wide >> count, wide >> (count - 1) & 1)
            }
        } else if i.op == Op::shld {
            let wide = (a as u128) << bits | b as u128;
            (wide << count >> bits, wide >> (2 * bits - count) & 1)
        } else {
            let wide = (b as u128) << bits | a as u128;
            (wide >> count, wide >> (count - 1) & 1)
        };
        let r = r as u64 & mask(s);
        self.write(i, 0, r)?;
        self.set_status(when(cf != 0, CF) | when(msb(a ^ r, s), OF) | szp(r, s));
        Ok(())
    }

    fn multiply(&mut self, i: &Instr) -> Result<(), Fault> {
        let s = i.size;
        let signed = i.op == Op::imul;
        let extend = |v: u64| if signed { sext(v, s) as i128 } else { v as i128 };
        let (a, b) = match i.operands {
            [_, Operand::None, ..] => (self.r[RAX] & mask(s), self.read(i, 0, s)?),
            [_, _, Operand::None, _] => (self.read(i, 0, s)?, self.read(i, 1, s)?),
            _ => (self.read(i, 1, s)?, self.read(i, 2, s)?),
        };
        let p = extend(a).wrapping_mul(extend(b));
        let r = p as u64 & mask(s);
        if i.operands[1] != Operand::None {
            self.write(i, 0, r)?;
        } else if s == 1 {
            self.set_reg(RAX, p as u64, 2);
        } else {
            self.set_reg(RAX, r, s);
            self.set_reg(RDX, (p >> (8 * s as u32)) as u64, s);
        }
        let overflow = extend(r) != p;
        self.set_status(when(overflow, CF | OF) | szp(r, s) & (SF | PF));
        Ok(())
    }

    fn divide(&mut self, i: &Instr) -> Result<(), Fault> {
        let s = i.size;
        let bits = 8 * s as u32;
        let d = self.read(i, 0, s)?;
        let n = if s == 1 {
            self.r[RAX] as u128 & 0xffff
        } else {
            ((self.r[RDX] & mask(s)) as u128) << bits | (self.r[RAX] & mask(s)) as u128
        };
        let (q, r) = if i.op == Op::div {
            if d == 0 || n / d as u128 > mask(s) as u128 {
                return Err(Fault::Divide);
            }
            ((n / d as u128) as u64, (n % d as u128) as u64)
        } else {
            let n = (n << (128 - 2 * bits)) as i128 >> (128 - 2 * bits);
            let d = sext(d, s) as i128;
            let q = n.checked_div(d).ok_or(Fault::Divide)?;
            if q != sext(q as u64 & mask(s), s) as i128 {
                return Err(Fault::Divide);
            }
            (q as u64, (n % d) as u64)
        };
        if s == 1 {
            self.set_reg(RAX, q & 0xff | (r & 0xff) << 8, 2);
        } else {
            self.set_reg(RAX, q, s);
            self.set_reg(RDX, r, s);
        }
        Ok(())
    }

    fn bit_test(&mut self, i: &Instr) -> Result<(), Fault> {
        let s = i.size;
        let bits = 8 * s as u64;
        let index = self.read(i, 1, s)?;
        let at = match (i.operands[0], i.operands[1]) {
            // A register index reaches beyond the operand, in both directions.
            (Operand::Mem(_), Operand::Reg(..)) => {
                let units = sext(index, s) >> bits.trailing_zeros();
                Some(self.wrap(self.address(i).wrapping_add((units as u64).wrapping_mul(s as u64))))
            }
            (Operand::Mem(_), _) => Some(self.address(i)),
            _ => None,
        };
        let v = match at {
            Some(a) => self.load(a, s)?,
            None => self.read(i, 0, s)?,
        };
        let bit = 1 << (index % bits);
        let r = match i.op {
            Op::bts => v | bit,
            Op::btr => v & !bit,
            _ => v ^ bit,
        };
        if i.op != Op::bt {
            match at {
                Some(a) => self.store(a, r, s)?,
                None => self.write(i, 0, r)?,
            }
        }
        self.set_flag(CF, v & bit != 0);
        Ok(())
    }

    fn enter(&mut self, i: &Instr) -> Result<(), Fault> {
        let s = i.size;
        let (size, level) = (self.read(i, 0, 8)?, self.read(i, 1, 8)? & 31);
        let old = self.r[RSP];
        let frame = self.wrap(old.wrapping_sub(s as u64));
        let result = (|| {
            self.push(self.r[RBP], s)?;
            for k in 1..level {
                let v = self.load(self.wrap(self.r[RBP].wrapping_sub(s as u64 * k)), s)?;
                self.push(v, s)?;
            }
            if level > 0 {
                self.push(frame, s)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.r[RSP] = old;
            return result;
        }
        self.r[RSP] = self.wrap(self.r[RSP].wrapping_sub(size));
        self.set_reg(RBP, frame, s);
        Ok(())
    }

    /// String instructions. On a fault the registers describe the elements still to do.
    fn string(&mut self, i: &Instr) -> Result<(), Fault> {
        let s = i.size;
        let width = i.mem.width;
        let m = mask(width);
        let step = if self.flag(DF) { (s as u64).wrapping_neg() } else { s as u64 };
        let source = self.segment(i);
        let repeat = i.rep || i.repne;
        let compares = matches!(i.op, Op::cmps | Op::scas);
        while !repeat || self.r[RCX] & m != 0 {
            let (si, di) = (self.wrap(source.wrapping_add(self.r[RSI] & m)), self.r[RDI] & m);
            match i.op {
                Op::movs => {
                    let v = self.load(si, s)?;
                    self.store(di, v, s)?;
                }
                Op::stos => self.store(di, self.r[RAX], s)?,
                Op::lods => {
                    let v = self.load(si, s)?;
                    self.set_reg(RAX, v, s);
                }
                Op::cmps => {
                    let (a, b) = (self.load(si, s)?, self.load(di, s)?);
                    self.set_status(sub(a, b, false, s).1);
                }
                _ => {
                    let b = self.load(di, s)?;
                    self.set_status(sub(self.r[RAX] & mask(s), b, false, s).1);
                }
            }
            if matches!(i.op, Op::movs | Op::cmps | Op::lods) {
                self.set_reg(RSI, self.r[RSI].wrapping_add(step), width);
            }
            if i.op != Op::lods {
                self.set_reg(RDI, self.r[RDI].wrapping_add(step), width);
            }
            if !repeat {
                break;
            }
            self.set_reg(RCX, self.r[RCX].wrapping_sub(1), width);
            if compares && self.flag(ZF) != i.rep {
                break;
            }
        }
        Ok(())
    }

    fn bmi(&mut self, i: &Instr) -> Result<(), Fault> {
        let s = i.size;
        let bits = 8 * s as u64;
        let a = self.read(i, 1, s)?;
        let b = self.read(i, 2, s)?;
        let count = (b % bits) as u32;
        match i.op {
            Op::andn => {
                let r = !a & b;
                self.write(i, 0, r)?;
                self.set_status(szp(r, s) & (ZF | SF));
            }
            Op::blsr | Op::blsmsk | Op::blsi => {
                let below = a.wrapping_sub(1);
                let r = match i.op {
                    Op::blsr => a & below,
                    Op::blsmsk => a ^ below,
                    _ => a & a.wrapping_neg(),
                } & mask(s);
                self.write(i, 0, r)?;
                let cf = (a == 0) != (i.op == Op::blsi);
                self.set_status(szp(r, s) & (ZF | SF) | when(cf, CF));
            }
            Op::bextr => {
                let (start, len) = (b & 0xff, b >> 8 & 0xff);
                let r = if start < 64 { a >> start } else { 0 };
                let r = if len < 64 { r & !(u64::MAX << len) } else { r };
                self.write(i, 0, r)?;
                self.set_status(when(r == 0, ZF));
            }
            Op::bzhi => {
                let n = b & 0xff;
                let r = if n < bits { a & !(u64::MAX << n) } else { a };
                self.write(i, 0, r)?;
                self.set_status(szp(r, s) & (ZF | SF) | when(n >= bits, CF));
            }
            Op::mulx => {
                let p = (self.r[RDX] & mask(s)) as u128 * b as u128;
                // The high half wins if both destinations are the same.
                self.write(i, 1, p as u64)?;
                self.write(i, 0, (p >> bits) as u64)?;
            }
            Op::pdep => self.write(i, 0, pdep(a, b))?,
            Op::pext => self.write(i, 0, pext(a, b))?,
            Op::sarx => self.write(i, 0, (sext(a, s) >> count) as u64)?,
            Op::shlx => self.write(i, 0, a << count)?,
            Op::shrx => self.write(i, 0, a >> count)?,
            _ => {
                let r = if count == 0 { a } else { a >> count | a << (bits as u32 - count) };
                self.write(i, 0, r)?;
            }
        }
        Ok(())
    }

    fn cpuid(&mut self) {
        let text = |s: &[u8; 4]| u32::from_le_bytes(*s);
        let [a, b, c, d] = match (self.r[RAX] as u32, self.r[RCX] as u32) {
            (0, _) => [7, text(b"x86i"), text(b" sim"), text(b"sa  ")],
            // FPU, TSC, CX8, CMOV, CLFLUSH, SSE, SSE2; SSE3 to SSE4.2, PCLMULQDQ, CX16, MOVBE,
            // POPCNT, RDRAND
            (1, _) => [0x000f_0000, 8 << 8, 0x40d8_2203, 0x0608_8111],
            // FSGSBASE, BMI1, BMI2, RDSEED, ADX
            (7, 0) => [0, 0x000c_0109, 0, 0],
            (0x8000_0000, _) => [0x8000_0001, 0, 0, 0],
            // LAHF, LZCNT, PREFETCHW; SYSCALL, NX, RDTSCP, long mode
            // SYSCALL is not available to 32-bit programs.
            (0x8000_0001, _) if self.mode == Mode::Bits32 => [0, 0, 0x121, 0x2810_0000],
            (0x8000_0001, _) => [0, 0, 0x121, 0x2810_0800],
            _ => [0; 4],
        };
        for (n, v) in [(RAX, a), (RBX, b), (RCX, c), (RDX, d)] {
            self.r[n] = v as u64;
        }
    }
}
