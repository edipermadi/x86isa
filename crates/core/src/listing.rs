//! Static disassembly of a loaded program.

use crate::decode::{DecodeError, decode};
use crate::disasm;
use crate::program::Program;

#[derive(Clone, Debug)]
pub struct Line {
    pub addr: u64,
    pub label: Option<String>,
    /// Raw encoding, in hexadecimal.
    pub encoding: String,
    pub text: String,
}

/// Disassemble every code section of `program`, restarting at each symbol.
pub fn listing(program: &Program) -> Vec<Line> {
    let mut lines = Vec::new();
    for range in &program.code {
        let Some(segment) = program
            .segments
            .iter()
            .find(|s| range.start >= s.addr && range.start - s.addr < s.data.len() as u64)
        else {
            continue;
        };
        let end = range.end.min(segment.addr + segment.data.len() as u64);
        let code = &segment.data[(range.start - segment.addr) as usize..(end - segment.addr) as usize];
        let mut symbols = program.symbols.range(range.start..end).peekable();
        let mut pos = 0;
        while pos < code.len() {
            let addr = range.start + pos as u64;
            let mut label = None;
            while let Some((_, name)) = symbols.next_if(|(a, _)| **a <= addr) {
                label = Some(name.clone());
            }
            // Never run across the next symbol.
            let limit = symbols.peek().map_or(code.len(), |(a, _)| (**a - range.start) as usize);
            let bytes = &code[pos..limit.min(pos + 15)];
            let (len, text) = match decode(bytes, program.mode) {
                Ok(i) => {
                    let mut text = disasm::format(&i, addr);
                    if let Some(t) = disasm::target(&i, addr) {
                        text += &program.symbol_suffix(t);
                    }
                    (i.len as usize, text)
                }
                Err(DecodeError::Unsupported(n)) => (n as usize, "<unsupported>".into()),
                Err(DecodeError::Invalid | DecodeError::Truncated) => (1, "<bad>".into()),
            };
            let encoding: Vec<_> = bytes[..len].iter().map(|b| format!("{b:02x}")).collect();
            lines.push(Line { addr, label, encoding: encoding.join(" "), text });
            pos += len;
        }
    }
    lines
}
