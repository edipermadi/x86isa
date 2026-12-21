//! Intel-syntax disassembly.

use crate::decode::{Instr, Mem, Op, Operand, RIP, Seg};

const REG64: [&str; 17] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15", "rip",
];
const CONDS: [&str; 16] =
    ["o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge", "le", "g"];

/// Name of a general register, by encoding, for an operand size in bytes. 16 is RIP.
pub fn reg_name(n: u8, size: u8) -> String {
    let full = REG64[n as usize];
    match (n, size) {
        (_, 8) => full.into(),
        (16, _) => "eip".into(),
        (8.., _) => format!("{full}{}", ["b", "w", "d"][size.trailing_zeros() as usize]),
        (_, 4) => format!("e{}", &full[1..]),
        (_, 2) => full[1..].into(),
        (0..4, _) => format!("{}l", &full[1..2]),
        _ => format!("{}l", &full[1..]),
    }
}

/// Address a direct branch, or a RIP-relative or absolute operand, refers to.
pub fn target(i: &Instr, addr: u64) -> Option<u64> {
    let next = addr.wrapping_add(i.len as u64);
    if let Operand::Rel(d) = i.operands[0] {
        return Some(next.wrapping_add(d as u64) & u64::MAX >> (64 - 8 * i.size as u32));
    }
    let uses_mem = i.operands.iter().any(|o| matches!(o, Operand::Mem(_)));
    match i.mem {
        _ if !uses_mem => None,
        Mem { base: Some(RIP), disp, .. } => Some(next.wrapping_add(disp as u64)),
        Mem { base: None, index: None, seg: Seg::None, width: 4, disp, .. } => Some(disp as u32 as u64),
        _ => None,
    }
}

fn memory(i: &Instr, size: u8) -> String {
    let m = &i.mem;
    let width = match (i.op, size) {
        (Op::lea, _) | (_, 0) => "",
        (_, 1) => "byte ptr ",
        (_, 2) => "word ptr ",
        (_, 4) => "dword ptr ",
        (_, 8) => "qword ptr ",
        (_, 10) => "tbyte ptr ",
        _ => "xmmword ptr ",
    };
    let seg = match m.seg {
        Seg::Fs => "fs:",
        Seg::Gs => "gs:",
        Seg::None => "",
    };
    let mut parts = Vec::new();
    if let Some(b) = m.base {
        parts.push(reg_name(b, m.width));
    }
    if let Some(x) = m.index {
        let scale = if m.width == 2 { String::new() } else { format!("*{}", 1 << m.scale) };
        parts.push(reg_name(x, m.width) + &scale);
    }
    let sum = parts.join("+");
    let disp = match m.disp {
        d if parts.is_empty() => format!("{:#x}", d as u64 & u64::MAX >> (64 - 8 * m.width as u32)),
        0 => String::new(),
        d if d < 0 => format!("-{:#x}", d.unsigned_abs()),
        d => format!("+{d:#x}"),
    };
    format!("{width}{seg}[{sum}{disp}]")
}

fn mnemonic(i: &Instr) -> String {
    let by_size = |names: [&str; 4]| names[i.size.trailing_zeros() as usize].to_string();
    match i.op {
        Op::jrcxz => ["", "jcxz", "jecxz", "jrcxz"][i.mem.width.trailing_zeros() as usize].into(),
        Op::jcc => format!("j{}", CONDS[i.cond as usize]),
        Op::fcmovcc => {
            let name = ["b", "nb", "e", "ne", "be", "nbe", "u", "nu"];
            format!("fcmov{}", name[if i.cond < 8 { i.cond as usize - 2 } else { i.cond as usize - 4 }])
        }
        Op::setcc => format!("set{}", CONDS[i.cond as usize]),
        Op::cmovcc => format!("cmov{}", CONDS[i.cond as usize]),
        Op::cbw => by_size(["", "cbw", "cwde", "cdqe"]),
        Op::cwd => by_size(["", "cwd", "cdq", "cqo"]),
        Op::movs | Op::cmps | Op::stos | Op::lods | Op::scas => {
            let prefix = match (i.rep, i.repne, i.op) {
                (true, _, Op::cmps | Op::scas) => "repe ",
                (true, ..) => "rep ",
                (_, true, _) => "repne ",
                _ => "",
            };
            format!("{prefix}{}{}", i.op.name(), by_size(["b", "w", "d", "q"]))
        }
        Op::prefetch => match i.size {
            0 => "prefetchnta".into(),
            1..=3 => format!("prefetcht{}", i.size - 1),
            9 => "prefetchw".into(),
            _ => "prefetch".into(),
        },
        op => op.name().into(),
    }
}

/// Disassemble an instruction located at `addr`.
pub fn format(i: &Instr, addr: u64) -> String {
    let mut text = String::new();
    if i.lock {
        text.push_str("lock ");
    }
    text += &mnemonic(i);
    for (k, operand) in i.operands.iter().enumerate() {
        let s = match *operand {
            Operand::None => break,
            Operand::Reg(n, size) => reg_name(n, size),
            Operand::High(n) => ["ah", "ch", "dh", "bh"][n as usize].into(),
            Operand::Xmm(n) => format!("xmm{n}"),
            Operand::Seg(n) => ["es", "cs", "ss", "ds", "fs", "gs"][n as usize].into(),
            Operand::St(n) => format!("st({n})"),
            Operand::Mem(size) => memory(i, size),
            // Signed immediates are shown at the width of the operation.
            Operand::Imm(v) => {
                let bits = 8 * i.size.clamp(1, 8) as u32;
                format!("{:#x}", if v < 0 { v as u64 & (u64::MAX >> (64 - bits)) } else { v as u64 })
            }
            Operand::Rel(_) => format!("{:#x}", target(i, addr).unwrap_or(0)),
        };
        text.push_str(if k == 0 { " " } else { ", " });
        text += &s;
    }
    text
}
