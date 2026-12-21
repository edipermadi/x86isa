//! Processor state, program start-up and the fetch-decode-execute loop.

use crate::decode::{DecodeError, Instr, Mode, decode};
use crate::mem::{Memory, READ, WRITE};
use crate::program::Program;
use crate::x87::Fpu;
use std::collections::{BTreeSet, VecDeque};
use std::fmt;

/// Bits of RFLAGS.
pub mod flag {
    pub const CF: u64 = 1;
    pub const PF: u64 = 1 << 2;
    pub const AF: u64 = 1 << 4;
    pub const ZF: u64 = 1 << 6;
    pub const SF: u64 = 1 << 7;
    pub const IF: u64 = 1 << 9;
    pub const DF: u64 = 1 << 10;
    pub const OF: u64 = 1 << 11;
    /// The flags set by arithmetic.
    pub const STATUS: u64 = CF | PF | AF | ZF | SF | OF;
}

pub const RAX: usize = 0;
pub const RCX: usize = 1;
pub const RDX: usize = 2;
pub const RBX: usize = 3;
pub const RSP: usize = 4;
pub const RBP: usize = 5;
pub const RSI: usize = 6;
pub const RDI: usize = 7;

pub const STACK_TOP: u64 = 0x7fff_ffff_f000;
/// The same for 32-bit programs.
pub const STACK_TOP_32: u64 = 0xffff_e000;
pub const STACK_SIZE: u64 = 8 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// #UD
    Invalid,
    /// A real instruction that this simulator does not implement.
    Unsupported,
    /// #GP from an instruction reserved for the operating system.
    Privileged,
    /// INT n for a vector that user programs may not invoke.
    Interrupt(u8),
    /// #OF from INTO, and #BR from BOUND.
    Overflow,
    Bounds,
    /// #GP from loading a segment register with a selector that does not exist.
    Selector(u16),
    /// #DE: division by zero or quotient overflow.
    Divide,
    /// #GP from an SSE operand or CMPXCHG16B that must be 16-byte aligned.
    Unaligned(u64),
    Read(u64),
    Write(u64),
    Fetch(u64),
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match *self {
            Fault::Invalid => write!(f, "invalid instruction"),
            Fault::Unsupported => write!(f, "instruction not supported by the simulator"),
            Fault::Privileged => write!(f, "privileged instruction"),
            Fault::Interrupt(n) => write!(f, "int {n:#x} not supported"),
            Fault::Overflow => write!(f, "overflow trap"),
            Fault::Bounds => write!(f, "bound range exceeded"),
            Fault::Selector(s) => write!(f, "bad segment selector {s:#x}"),
            Fault::Divide => write!(f, "divide error"),
            Fault::Unaligned(a) => write!(f, "unaligned 16-byte access to {a:#x}"),
            Fault::Read(a) => write!(f, "bad read from {a:#x}"),
            Fault::Write(a) => write!(f, "bad write to {a:#x}"),
            Fault::Fetch(a) => write!(f, "instruction fetch from {a:#x}, which is not executable"),
        }
    }
}

/// Why execution stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// RIP reached a user breakpoint; the instruction has not been executed.
    Breakpoint(u64),
    /// INT3; RIP is after the instruction, so the program can be continued.
    Int3,
    Exit(i32),
    /// The program killed itself with a signal, as `abort` does.
    Signal(i32),
    /// The program reads standard input and none is available. Continuing after adding
    /// to [`Cpu::input`] or setting [`Cpu::input_closed`] retries the read.
    Input,
    Fault(Fault),
}

impl From<Fault> for Stop {
    fn from(f: Fault) -> Self {
        Stop::Fault(f)
    }
}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Stop::Breakpoint(a) => write!(f, "breakpoint at {a:#x}"),
            Stop::Int3 => write!(f, "int3"),
            Stop::Exit(c) => write!(f, "program exited with code {c}"),
            Stop::Signal(n) => write!(f, "program killed itself with signal {n}"),
            Stop::Input => write!(f, "waiting for input"),
            Stop::Fault(x) => write!(f, "fault: {x}"),
        }
    }
}

const CACHE: usize = 8192;

#[derive(Clone)]
pub struct Cpu {
    pub mode: Mode,
    /// General registers, in encoding order: RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8-R15.
    /// The upper halves are zero in 32-bit mode.
    pub r: [u64; 16],
    pub rip: u64,
    /// RFLAGS; see [`flag`].
    pub flags: u64,
    pub xmm: [u128; 16],
    pub mxcsr: u32,
    pub fpu: Fpu,
    /// Segment selectors: ES, CS, SS, DS, FS, GS.
    pub selectors: [u16; 6],
    /// Bases of the thread-local storage descriptors of 32-bit programs.
    pub(crate) tls: [Option<u32>; 3],
    pub fs_base: u64,
    pub gs_base: u64,
    pub mem: Memory,
    pub breakpoints: BTreeSet<u64>,
    /// Console output not yet collected.
    pub output: Vec<u8>,
    /// Bytes waiting to be read from standard input.
    pub input: VecDeque<u8>,
    pub input_closed: bool,
    pub instructions: u64,

    /// Address of the next instruction, while one executes.
    pub(crate) next: u64,
    pub(crate) brk_start: u64,
    pub(crate) brk: u64,
    pub(crate) mmap_next: u64,
    /// Time spent sleeping, in nanoseconds.
    pub(crate) slept: u64,
    random: u64,
    /// Decoded instructions, valid for one state of the code in memory.
    cache: Vec<Option<(u64, Instr)>>,
    cache_generation: u64,
}

impl Cpu {
    /// A process image of `program` as Linux would start it, without arguments.
    pub fn new(program: &Program) -> Result<Self, String> {
        Self::with_args(program, &["program"])
    }

    pub fn with_args(program: &Program, args: &[&str]) -> Result<Self, String> {
        let mut mem = Memory::default();
        let mut end = 0;
        for s in &program.segments {
            // Segments may share a page; the union of their protections then applies.
            let mut page = s.addr & !0xfff;
            while page < s.addr + s.size {
                let ok = match mem.protection(page) {
                    Some(prot) => mem.protect(page, 1, prot | s.prot),
                    None => mem.map(page, 1, s.prot),
                };
                if !ok {
                    return Err(format!("{} bytes at {:#x} do not fit in memory", s.size, s.addr));
                }
                page += 4096;
            }
            if !mem.load(s.addr, &s.data) {
                return Err(format!("cannot load {:#x}", s.addr));
            }
            end = end.max(page);
        }
        let long = program.mode == Mode::Bits64;
        let top = if long { STACK_TOP } else { STACK_TOP_32 };
        if !mem.is_free(top - STACK_SIZE, STACK_SIZE)
            || !mem.map(top - STACK_SIZE, STACK_SIZE, READ | WRITE)
        {
            return Err("no room for the stack".into());
        }
        let mut cpu = Cpu {
            mode: program.mode,
            selectors: if long { [0, 0x33, 0x2b, 0, 0, 0] } else { [0x2b, 0x23, 0x2b, 0x2b, 0, 0] },
            tls: [None; 3],
            r: [0; 16],
            rip: program.entry,
            flags: flag::IF | 2,
            xmm: [0; 16],
            mxcsr: 0x1f80,
            fpu: Fpu::default(),
            fs_base: 0,
            gs_base: 0,
            mem,
            breakpoints: BTreeSet::new(),
            output: Vec::new(),
            input: VecDeque::new(),
            input_closed: false,
            instructions: 0,
            next: 0,
            brk_start: end,
            brk: end,
            mmap_next: top - STACK_SIZE - (1 << 20),
            slept: 0,
            random: 0x9e37_79b9_7f4a_7c15,
            cache: vec![None; CACHE],
            cache_generation: 0,
        };
        cpu.build_stack(program, args, top)?;
        Ok(cpu)
    }

    /// Lay out argc, argv, an empty environment and the auxiliary vector.
    fn build_stack(&mut self, program: &Program, args: &[&str], top: u64) -> Result<(), String> {
        let bottom = top - STACK_SIZE / 2;
        let mut sp = top - 16;
        let mut place = |mem: &mut Memory, bytes: &[u8]| {
            sp = sp.checked_sub(bytes.len() as u64).filter(|&a| a > bottom)?;
            mem.load(sp, bytes).then_some(sp)
        };
        let mut pointers = Vec::new();
        for arg in args {
            let bytes = [arg.as_bytes(), b"\0"].concat();
            pointers.push(place(&mut self.mem, &bytes).ok_or("arguments are too long")?);
        }
        let seed = [self.random(), self.random()].map(u64::to_le_bytes).concat();
        let random = place(&mut self.mem, &seed).ok_or("arguments are too long")?;
        let (phdr, phent, phnum) = program.headers;
        let mut words = vec![args.len() as u64];
        words.extend(&pointers);
        words.extend([0, 0]); // end of argv, empty environment
        if phdr != 0 {
            words.extend([3, phdr, 4, phent, 5, phnum]);
        }
        let name = pointers.first().copied().unwrap_or(0);
        // AT_PAGESZ, AT_ENTRY, UIDs and GIDs, AT_SECURE, AT_RANDOM, AT_EXECFN, AT_NULL
        words.extend([6, 4096, 9, program.entry, 11, 1000, 12, 1000, 13, 1000, 14, 1000]);
        words.extend([23, 0, 25, random, 31, name, 0, 0]);
        let word = if self.mode == Mode::Bits64 { 8 } else { 4 };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes().into_iter().take(word)).collect();
        let sp = (random - bytes.len() as u64) & !15;
        if sp < bottom || !self.mem.load(sp, &bytes) {
            return Err("arguments are too long".into());
        }
        self.r[RSP] = sp;
        Ok(())
    }

    /// Reproducible pseudo-random numbers (SplitMix64).
    pub(crate) fn random(&mut self) -> u64 {
        self.random = self.random.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.random ^ self.random >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    /// Simulated time: one nanosecond per instruction, plus time slept.
    pub(crate) fn nanoseconds(&self) -> u64 {
        self.instructions.saturating_add(self.slept)
    }

    /// Truncate an address to the size of the address space.
    #[inline(always)]
    pub(crate) fn wrap(&self, addr: u64) -> u64 {
        if self.mode == Mode::Bits64 { addr } else { addr as u32 as u64 }
    }

    pub fn flag(&self, bit: u64) -> bool {
        self.flags & bit != 0
    }

    pub fn set_flag(&mut self, bit: u64, on: bool) {
        self.flags = if on { self.flags | bit } else { self.flags & !bit };
    }

    /// Decode the instruction at `addr` as it would be fetched.
    pub fn decode_at(&self, addr: u64) -> Result<Instr, Fault> {
        let (bytes, len) = self.mem.fetch(addr);
        decode(&bytes[..len], self.mode).map_err(|e| match e {
            DecodeError::Invalid => Fault::Invalid,
            DecodeError::Unsupported(_) => Fault::Unsupported,
            DecodeError::Truncated => Fault::Fetch(addr.wrapping_add(len as u64)),
        })
    }

    /// Execute one instruction, ignoring breakpoints. A repeated string instruction
    /// counts as one. After a fault the registers and RIP are as before the instruction.
    #[inline]
    pub fn step(&mut self) -> Result<(), Stop> {
        if self.cache_generation != self.mem.code_generation {
            self.cache.fill(None);
            self.cache_generation = self.mem.code_generation;
        }
        let slot = self.rip as usize % CACHE;
        let i = match self.cache[slot] {
            Some((tag, i)) if tag == self.rip => i,
            _ => {
                let i = self.decode_at(self.rip)?;
                self.cache[slot] = Some((self.rip, i));
                i
            }
        };
        self.next = self.wrap(self.rip.wrapping_add(i.len as u64));
        self.exec(&i)?;
        self.rip = self.next;
        self.instructions += 1;
        Ok(())
    }

    /// Execute up to `n` instructions. A breakpoint on the first one is ignored, so that
    /// execution can continue from it.
    pub fn run(&mut self, n: u64) -> Result<(), Stop> {
        for k in 0..n {
            if k != 0 && !self.breakpoints.is_empty() && self.breakpoints.contains(&self.rip) {
                return Err(Stop::Breakpoint(self.rip));
            }
            self.step()?;
        }
        Ok(())
    }
}
