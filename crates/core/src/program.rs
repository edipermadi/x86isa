//! Loading programs from ELF files and raw binaries.

use crate::decode::Mode;
use crate::mem::{EXEC, READ, WRITE};
use std::collections::BTreeMap;

/// Where raw binaries, and by convention static executables, are loaded.
pub const IMAGE_BASE: u64 = 0x40_0000;
/// Load address for position-independent executables.
const PIE_BASE: u64 = 0x5555_5555_4000;
const PIE_BASE_32: u64 = 0x5655_5000;
/// No sensible static program comes close to this.
const MAX_IMAGE: u64 = 256 << 20;

#[derive(Clone, Debug)]
pub struct Segment {
    pub addr: u64,
    pub data: Vec<u8>,
    /// Size in memory; the part beyond `data` is zero.
    pub size: u64,
    pub prot: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub mode: Mode,
    pub entry: u64,
    pub segments: Vec<Segment>,
    /// Address ranges holding instructions.
    pub code: Vec<std::ops::Range<u64>>,
    pub symbols: BTreeMap<u64, String>,
    /// Address, entry size and count of the program headers, for the auxiliary vector.
    pub headers: (u64, u64, u64),
}

struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn get(&self, off: u64, len: u64) -> Result<&[u8], String> {
        off.checked_add(len)
            .and_then(|end| self.0.get(usize::try_from(off).ok()?..usize::try_from(end).ok()?))
            .ok_or_else(|| "truncated ELF file".to_string())
    }
    fn u16(&self, off: u64) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.get(off, 2)?.try_into().unwrap()))
    }
    fn u32(&self, off: u64) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.get(off, 4)?.try_into().unwrap()))
    }
    fn u64(&self, off: u64) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.get(off, 8)?.try_into().unwrap()))
    }
    fn str(&self, off: u64) -> Result<String, String> {
        let tail = self.get(off, (self.0.len() as u64).saturating_sub(off))?;
        let len = tail.iter().position(|&b| b == 0).ok_or("truncated ELF file")?;
        Ok(String::from_utf8_lossy(&tail[..len]).into_owned())
    }
}

impl Program {
    /// Detect ELF by its magic number and treat anything else as raw 64-bit code.
    pub fn parse(data: &[u8]) -> Result<Self, String> {
        if data.starts_with(b"\x7fELF") { Self::from_elf(data) } else { Self::from_binary(data, Mode::Bits64) }
    }

    /// Raw machine code, loaded and entered at [`IMAGE_BASE`] in writable memory.
    pub fn from_binary(data: &[u8], mode: Mode) -> Result<Self, String> {
        if data.is_empty() {
            return Err("file is empty".into());
        }
        let size = data.len() as u64;
        if size > MAX_IMAGE {
            return Err("file is too large".into());
        }
        Ok(Program {
            mode,
            entry: IMAGE_BASE,
            segments: vec![Segment {
                addr: IMAGE_BASE,
                data: data.to_vec(),
                size,
                prot: READ | WRITE | EXEC,
            }],
            code: vec![IMAGE_BASE..IMAGE_BASE + size],
            ..Default::default()
        })
    }

    pub fn from_elf(data: &[u8]) -> Result<Self, String> {
        const EM_386: u16 = 3;
        const EM_X86_64: u16 = 62;
        let b = Bytes(data);
        let ident = b.get(0, 16)?;
        let mode = match (ident[4], b.u16(18)?) {
            _ if !ident.starts_with(b"\x7fELF") || ident[5] != 1 => None,
            (1, EM_386) => Some(Mode::Bits32),
            (2, EM_X86_64) => Some(Mode::Bits64),
            _ => None,
        };
        let mode = mode.ok_or("not an x86 or x86-64 ELF file")?;
        let long = mode == Mode::Bits64;
        // Fields that are 64 bits wide in one class and 32 in the other.
        let word = |off32: u64, off64: u64| if long { b.u64(off64) } else { b.u32(off32).map(u64::from) };
        let half = |off32: u64, off64: u64| b.u16(if long { off64 } else { off32 }).map(u64::from);
        let bias = match b.u16(16)? {
            2 => 0,
            3 if long => PIE_BASE,
            3 => PIE_BASE_32,
            _ => return Err("ELF file is not an executable; link it first".into()),
        };
        let limit = if long { 1 << 47 } else { 1 << 32 };
        let mut p = Program { mode, entry: word(24, 24)?.wrapping_add(bias), ..Default::default() };

        let (phoff, phentsize, phnum) = (word(28, 32)?, half(42, 54)?, half(44, 56)?);
        b.get(phoff, phentsize * phnum)?;
        let mut total = 0u64;
        for i in 0..phnum {
            let h = phoff + i * phentsize;
            let (ty, flags, off) = (b.u32(h)?, b.u32(if long { h + 4 } else { h + 24 })?, word(h + 4, h + 8)?);
            let (vaddr, filesz, size) = (word(h + 8, h + 16)?, word(h + 16, h + 32)?, word(h + 20, h + 40)?);
            match ty {
                1 if size != 0 => {
                    let addr = vaddr.checked_add(bias).ok_or("bad segment address")?;
                    total = total.saturating_add(size);
                    if filesz > size || total > MAX_IMAGE || addr.checked_add(size).is_none_or(|e| e > limit) {
                        return Err("bad segment size".into());
                    }
                    let prot = (flags >> 2 & 1) as u8 | (flags & 2) as u8 | (flags << 2 & 4) as u8;
                    if off <= phoff && phoff + phentsize * phnum <= off.saturating_add(filesz) {
                        p.headers = (addr + (phoff - off), phentsize, phnum);
                    }
                    p.segments.push(Segment { addr, data: b.get(off, filesz)?.to_vec(), size, prot });
                }
                3 => return Err("program is dynamically linked; link it with -static".into()),
                _ => {}
            }
        }
        if p.segments.is_empty() {
            return Err("ELF file has nothing to load".into());
        }

        let (shoff, shentsize, shnum) = (word(32, 40)?, half(46, 58)?, half(48, 60)?);
        if shnum != 0 {
            b.get(shoff, shentsize * shnum)?;
        }
        for i in 0..shnum {
            let h = shoff + i * shentsize;
            let (ty, flags, addr) = (b.u32(h + 4)?, word(h + 8, h + 8)?, word(h + 12, h + 16)?);
            let (off, size) = (word(h + 16, h + 24)?, word(h + 20, h + 32)?);
            if ty == 1 && flags & 4 != 0 && size != 0 {
                let start = addr.wrapping_add(bias);
                let loaded = |s: &Segment| {
                    start >= s.addr && start.checked_add(size).is_some_and(|e| e <= s.addr + s.size)
                };
                if !p.segments.iter().any(loaded) {
                    return Err("bad section size".into());
                }
                p.code.push(start..start + size);
            }
            if ty == 2 {
                b.get(off, size)?;
                let link = b.u32(if long { h + 40 } else { h + 24 })? as u64;
                if link >= shnum {
                    return Err("bad symbol table".into());
                }
                let strings = shoff + link * shentsize;
                let strings = word(strings + 16, strings + 24)?;
                let entry = if long { 24 } else { 16 };
                for s in 0..size / entry {
                    p.add_symbol(&b, off + s * entry, strings, bias)?;
                }
            }
        }
        if p.code.is_empty() {
            // Section headers are optional.
            p.code = p
                .segments
                .iter()
                .filter(|s| s.prot & EXEC != 0)
                .map(|s| s.addr..s.addr + s.data.len() as u64)
                .collect();
        }
        p.code.sort_by_key(|r| r.start);
        Ok(p)
    }

    fn add_symbol(&mut self, b: &Bytes, off: u64, strings: u64, bias: u64) -> Result<(), String> {
        let name = b.u32(off)? as u64;
        let (value, info, section) = if self.mode == Mode::Bits64 {
            (b.u64(off + 8)?, b.get(off + 4, 1)?[0], b.u16(off + 6)?)
        } else {
            (b.u32(off + 4)? as u64, b.get(off + 12, 1)?[0], b.u16(off + 14)?)
        };
        if name == 0 || section == 0 || section >= 0xff00 || info & 15 > 2 {
            return Ok(());
        }
        let name = b.str(strings.saturating_add(name))?;
        // The linker's own markers would hide the program's labels.
        if matches!(name.as_str(), "__bss_start" | "_edata" | "_end") {
            return Ok(());
        }
        let addr = value.wrapping_add(bias);
        // Prefer global names over local ones at the same address.
        if info >> 4 == 1 || !self.symbols.contains_key(&addr) {
            self.symbols.insert(addr, name);
        }
        Ok(())
    }

    /// ` <name+offset>` for an address inside the image, or nothing.
    pub fn symbol_suffix(&self, addr: u64) -> String {
        if !self.segments.iter().any(|s| addr >= s.addr && addr - s.addr < s.size) {
            return String::new();
        }
        match self.symbols.range(..=addr).next_back() {
            Some((&a, name)) if a == addr => format!(" <{name}>"),
            Some((&a, name)) if addr - a < 0x10000 => format!(" <{name}+{:#x}>", addr - a),
            _ => String::new(),
        }
    }
}
