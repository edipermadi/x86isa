//! The debugging session: a program, its processor and how it is being run.

use x86isa_core::{Cpu, Op, Program, Stop, cpu::RSP};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Paused,
    Running,
    /// Running until control returns to `pc` with the stack unwound to `sp`.
    Until { pc: u64, sp: u64 },
}

pub struct Session {
    pub program: Program,
    pub cpu: Cpu,
    mode: Mode,
    /// Set once the program has exited or faulted; only a reset clears it.
    finished: bool,
    /// The running program is blocked reading the console.
    waiting: bool,
    /// Registers and RIP before the last run or step, for highlighting changes.
    previous: [u64; 17],
}

impl Session {
    pub fn new(program: Program) -> Result<Self, String> {
        let cpu = Cpu::new(&program)?;
        let previous = registers(&cpu);
        Ok(Self { program, cpu, mode: Mode::Paused, finished: false, waiting: false, previous })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        let breakpoints = std::mem::take(&mut self.cpu.breakpoints);
        self.cpu = Cpu::new(&self.program)?;
        self.cpu.breakpoints = breakpoints;
        self.mode = Mode::Paused;
        self.finished = false;
        self.previous = registers(&self.cpu);
        Ok(())
    }

    pub fn is_running(&self) -> bool {
        self.mode != Mode::Paused
    }

    pub fn can_run(&self) -> bool {
        !self.finished && !self.is_running()
    }

    pub fn is_waiting(&self) -> bool {
        self.is_running() && self.waiting
    }

    /// Whether the last run or step changed a register; 16 is RIP.
    pub fn changed(&self, reg: u8) -> bool {
        self.previous[reg as usize] != registers(&self.cpu)[reg as usize]
    }

    pub fn pause(&mut self) {
        self.mode = Mode::Paused;
    }

    pub fn start(&mut self) {
        self.previous = registers(&self.cpu);
        self.mode = Mode::Running;
    }

    /// Start running to the instruction after a call; false if there is no call here.
    pub fn start_over(&mut self) -> bool {
        let Ok(i) = self.cpu.decode_at(self.cpu.rip) else { return false };
        if i.op != Op::call {
            return false;
        }
        self.previous = registers(&self.cpu);
        let next = self.cpu.rip.wrapping_add(i.len as u64);
        self.mode = Mode::Until { pc: next, sp: self.cpu.r[RSP] };
        true
    }

    pub fn step(&mut self) -> Option<Stop> {
        self.previous = registers(&self.cpu);
        let result = self.cpu.step();
        self.stopped(result)
    }

    /// Execute for about `slice` of wall-clock time.
    pub fn advance(&mut self, slice: Duration) -> Option<Stop> {
        let end = Instant::now() + slice;
        while self.is_running() && Instant::now() < end {
            let result = match self.mode {
                Mode::Until { pc, sp } => self.run_until(pc, sp),
                _ => self.cpu.run(20_000),
            };
            self.waiting = result == Err(Stop::Input);
            if self.waiting {
                return None; // try again in the next frame
            }
            if result.is_err() {
                return self.stopped(result);
            }
            // The next chunk's first instruction would skip its breakpoint check.
            if self.is_running() && self.cpu.breakpoints.contains(&self.cpu.rip) {
                return self.stopped(Err(Stop::Breakpoint(self.cpu.rip)));
            }
        }
        None
    }

    fn run_until(&mut self, pc: u64, sp: u64) -> Result<(), Stop> {
        for _ in 0..20_000 {
            self.cpu.step()?;
            if self.cpu.rip == pc && self.cpu.r[RSP] >= sp {
                self.mode = Mode::Paused;
                break;
            }
            if self.cpu.breakpoints.contains(&self.cpu.rip) {
                return Err(Stop::Breakpoint(self.cpu.rip));
            }
        }
        Ok(())
    }

    fn stopped(&mut self, result: Result<(), Stop>) -> Option<Stop> {
        let stop = result.err()?;
        self.mode = Mode::Paused;
        self.finished = matches!(stop, Stop::Exit(_) | Stop::Signal(_) | Stop::Fault(_));
        Some(stop)
    }
}

fn registers(cpu: &Cpu) -> [u64; 17] {
    std::array::from_fn(|n| if n == 16 { cpu.rip } else { cpu.r[n] })
}
