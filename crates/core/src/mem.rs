//! Paged, sparse memory with per-page protection.

use std::cell::Cell;
use std::collections::HashMap;

pub const PAGE: u64 = 4096;
/// Mapped memory is limited so that a runaway program cannot exhaust the host.
pub const MAX_PAGES: usize = 1 << 17;

pub const READ: u8 = 1;
pub const WRITE: u8 = 2;
pub const EXEC: u8 = 4;

const TLB: usize = 256;
const EMPTY: (u64, u32, u8) = (u64::MAX, 0, 0);

#[derive(Clone)]
pub struct Memory {
    /// Page number to frame number and protection.
    pages: HashMap<u64, (u32, u8)>,
    frames: Vec<u8>,
    free: Vec<u32>,
    tlb: [Cell<(u64, u32, u8)>; TLB],
    /// Changes whenever previously decoded instructions may have become stale.
    pub(crate) code_generation: u64,
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            pages: HashMap::new(),
            frames: Vec::new(),
            free: Vec::new(),
            tlb: std::array::from_fn(|_| Cell::new(EMPTY)),
            code_generation: 0,
        }
    }
}

/// Page numbers covering `len` bytes at `addr`; `None` if the range wraps or is not canonical.
fn page_range(addr: u64, len: u64) -> Option<std::ops::Range<u64>> {
    let end = addr.checked_add(len).filter(|&e| e <= 1 << 47)?;
    Some(addr / PAGE..end.div_ceil(PAGE))
}

impl Memory {
    fn flush(&mut self) {
        self.tlb.iter().for_each(|e| e.set(EMPTY));
        self.code_generation += 1;
    }

    /// Map zeroed pages over a range, replacing what was there. False if out of memory.
    #[must_use]
    pub fn map(&mut self, addr: u64, len: u64, prot: u8) -> bool {
        let Some(range) = page_range(addr, len) else { return false };
        if range.end - range.start > (MAX_PAGES - self.pages.len()) as u64 {
            return false;
        }
        for page in range {
            let frame = match self.pages.get(&page) {
                Some(&(frame, _)) => {
                    self.clear(frame);
                    frame
                }
                None => match self.free.pop() {
                    Some(frame) => {
                        self.clear(frame);
                        frame
                    }
                    None => {
                        self.frames.resize(self.frames.len() + PAGE as usize, 0);
                        (self.frames.len() / PAGE as usize - 1) as u32
                    }
                },
            };
            self.pages.insert(page, (frame, prot));
        }
        self.flush();
        true
    }

    fn clear(&mut self, frame: u32) {
        let o = frame as usize * PAGE as usize;
        self.frames[o..o + PAGE as usize].fill(0);
    }

    pub fn unmap(&mut self, addr: u64, len: u64) {
        let Some(range) = page_range(addr, len) else { return };
        let mut removed = Vec::new();
        self.pages.retain(|page, (frame, _)| {
            let hit = range.contains(page);
            if hit {
                removed.push(*frame);
            }
            !hit
        });
        self.free.extend(removed);
        self.flush();
    }

    /// Change protection; false if part of the range is not mapped.
    pub fn protect(&mut self, addr: u64, len: u64, prot: u8) -> bool {
        let Some(range) = page_range(addr, len) else { return false };
        for page in range {
            match self.pages.get_mut(&page) {
                Some(entry) => entry.1 = prot,
                None => return false,
            }
        }
        self.flush();
        true
    }

    pub fn is_free(&self, addr: u64, len: u64) -> bool {
        page_range(addr, len).is_some_and(|mut r| {
            r.end - r.start <= MAX_PAGES as u64 && r.all(|p| !self.pages.contains_key(&p))
        })
    }

    /// Protection of the page holding `addr`, or `None` if it is not mapped.
    pub fn protection(&self, addr: u64) -> Option<u8> {
        self.pages.get(&(addr / PAGE)).map(|&(_, prot)| prot)
    }

    #[inline(always)]
    fn lookup(&self, addr: u64) -> Option<(usize, u8)> {
        let page = addr / PAGE;
        let slot = &self.tlb[page as usize % TLB];
        let (tag, mut frame, mut prot) = slot.get();
        if tag != page {
            (frame, prot) = *self.pages.get(&page)?;
            slot.set((page, frame, prot));
        }
        Some((frame as usize * PAGE as usize + (addr % PAGE) as usize, prot))
    }

    /// Read bytes; the error is the first inaccessible address.
    #[inline(always)]
    pub fn read<const N: usize>(&self, addr: u64) -> Result<[u8; N], u64> {
        if addr % PAGE <= PAGE - N as u64 {
            match self.lookup(addr) {
                Some((o, prot)) if prot != 0 => Ok(self.frames[o..o + N].try_into().unwrap()),
                _ => Err(addr),
            }
        } else {
            let mut out = [0; N];
            for (i, b) in out.iter_mut().enumerate() {
                let a = addr.wrapping_add(i as u64);
                *b = self.byte(a).ok_or(a)?;
            }
            Ok(out)
        }
    }

    /// One byte, if it is readable.
    pub fn byte(&self, addr: u64) -> Option<u8> {
        self.lookup(addr).filter(|&(_, prot)| prot != 0).map(|(o, _)| self.frames[o])
    }

    #[inline(always)]
    fn writable(&mut self, addr: u64) -> Result<usize, u64> {
        match self.lookup(addr) {
            Some((o, prot)) if prot & WRITE != 0 => {
                if prot & EXEC != 0 {
                    self.code_generation += 1;
                }
                Ok(o)
            }
            _ => Err(addr),
        }
    }

    /// Write bytes, or nothing at all if any of them is not writable.
    #[inline(always)]
    pub fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64> {
        let room = (PAGE - addr % PAGE) as usize;
        if data.len() <= room {
            let o = self.writable(addr)?;
            self.frames[o..o + data.len()].copy_from_slice(data);
            return Ok(());
        }
        let mut chunks = Vec::new();
        let (mut at, mut rest) = (addr, data);
        while !rest.is_empty() {
            let n = rest.len().min((PAGE - at % PAGE) as usize);
            chunks.push((self.writable(at)?, &rest[..n]));
            rest = &rest[n..];
            at = at.wrapping_add(n as u64);
        }
        for (o, chunk) in chunks {
            self.frames[o..o + chunk.len()].copy_from_slice(chunk);
        }
        Ok(())
    }

    /// Store an image regardless of protection. The range must be mapped.
    #[must_use]
    pub fn load(&mut self, addr: u64, data: &[u8]) -> bool {
        let (mut at, mut rest) = (addr, data);
        while !rest.is_empty() {
            let Some((o, _)) = self.lookup(at) else { return false };
            let n = rest.len().min((PAGE - at % PAGE) as usize);
            self.frames[o..o + n].copy_from_slice(&rest[..n]);
            rest = &rest[n..];
            at += n as u64;
        }
        self.code_generation += 1;
        true
    }

    /// Up to 15 executable bytes at `addr`, for instruction fetch.
    pub fn fetch(&self, addr: u64) -> ([u8; 15], usize) {
        let mut out = [0; 15];
        for (i, b) in out.iter_mut().enumerate() {
            match self.lookup(addr.wrapping_add(i as u64)) {
                Some((o, prot)) if prot & EXEC != 0 => *b = self.frames[o],
                _ => return (out, i),
            }
        }
        (out, 15)
    }

    pub fn read64(&self, addr: u64) -> Option<u64> {
        self.read(addr).ok().map(u64::from_le_bytes)
    }
}
