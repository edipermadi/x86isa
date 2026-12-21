//! Headless runner: executes a program connected to the standard streams.

use std::io::{BufRead, Write};
use std::process::ExitCode;
use x86isa_core::{Cpu, Mode, Program, Stop, asm, disasm, listing};

const USAGE: &str = "usage: x86isa-run [--trace] [--list] [--max N] [--32] FILE(.s|ELF|raw binary) [ARGUMENT...]";

struct Args {
    trace: bool,
    list: bool,
    max: u64,
    /// Raw binaries contain 32-bit code.
    raw32: bool,
    /// The program and its arguments.
    program: Vec<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args { trace: false, list: false, max: u64::MAX, raw32: false, program: Vec::new() };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--trace" => a.trace = true,
            "--list" => a.list = true,
            "--32" => a.raw32 = true,
            "--max" => a.max = it.next().and_then(|n| n.parse().ok()).ok_or(USAGE)?,
            s if s.starts_with('-') => return Err(USAGE.into()),
            _ => {
                a.program.push(arg);
                a.program.extend(it.by_ref());
            }
        }
    }
    if a.program.is_empty() { Err(USAGE.into()) } else { Ok(a) }
}

/// One line per instruction: address, disassembly, flags and registers.
fn trace(cpu: &Cpu) {
    let text = cpu.decode_at(cpu.rip).map_or("?".into(), |i| disasm::format(&i, cpu.rip));
    let regs: Vec<_> = cpu.r.iter().take(if cpu.mode == Mode::Bits64 { 16 } else { 8 }).map(|r| format!("{r:x}")).collect();
    eprintln!("{:x} {text:<44} {:03x} {}", cpu.rip, cpu.flags, regs.join(" "));
}

fn real_main() -> Result<ExitCode, String> {
    let args = parse_args()?;
    let path = &args.program[0];
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let program = if path.to_lowercase().ends_with(".s") {
        asm::assemble(&String::from_utf8_lossy(&data))?
    } else if args.raw32 && !data.starts_with(b"\x7fELF") {
        Program::from_binary(&data, Mode::Bits32)?
    } else {
        Program::parse(&data)?
    };
    let mut out = std::io::stdout().lock();
    if args.list {
        for l in listing::listing(&program) {
            if let Some(name) = &l.label {
                writeln!(out, "{name}:").map_err(|e| e.to_string())?;
            }
            writeln!(out, "{:8x}  {:<30}  {}", l.addr, l.encoding, l.text).map_err(|e| e.to_string())?;
        }
        return Ok(ExitCode::SUCCESS);
    }
    let arguments: Vec<_> = args.program.iter().map(String::as_str).collect();
    let mut cpu = Cpu::with_args(&program, &arguments)?;
    let stop = loop {
        let left = args.max - cpu.instructions;
        if left == 0 {
            return Err(format!("instruction limit reached at {:#x}", cpu.rip));
        }
        if args.trace {
            trace(&cpu);
        }
        let result = cpu.run(if args.trace { 1 } else { left.min(100_000) });
        out.write_all(&std::mem::take(&mut cpu.output)).map_err(|e| e.to_string())?;
        match result {
            Ok(()) => {}
            Err(Stop::Input) => {
                out.flush().map_err(|e| e.to_string())?;
                let mut line = Vec::new();
                let n = std::io::stdin().lock().read_until(b'\n', &mut line).map_err(|e| e.to_string())?;
                cpu.input.extend(line);
                cpu.input_closed = n == 0;
            }
            Err(stop) => break stop,
        }
    };
    out.flush().map_err(|e| e.to_string())?;
    if let Stop::Exit(code) = stop {
        return Ok(ExitCode::from(code as u8));
    }
    Err(format!("{stop} (rip {:#x}, {} instructions)", cpu.rip, cpu.instructions))
}

fn main() -> ExitCode {
    real_main().unwrap_or_else(|e| {
        eprintln!("{e}");
        ExitCode::from(125)
    })
}
