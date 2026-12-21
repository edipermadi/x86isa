//! The part of the Linux system call interface that small static programs need.
//! Programs cannot reach host files, processes or the network.

use crate::cpu::{Cpu, RAX, RBX, RCX, RDI, RDX, RSI, STACK_SIZE, Stop, flag};
use crate::mem::{EXEC, MAX_PAGES, PAGE, READ, WRITE};

const ENOENT: i64 = -2;
const EBADF: i64 = -9;
const ENOMEM: i64 = -12;
const EFAULT: i64 = -14;
const EINVAL: i64 = -22;
const ENOTTY: i64 = -25;
const ESPIPE: i64 = -29;
const ENOSYS: i64 = -38;

/// The process ID programs see.
const PID: i64 = 1000;
/// Start of simulated time: 2025-01-01 00:00:00 UTC.
const EPOCH: u64 = 1_735_689_600;

fn protection(prot: u64) -> u8 {
    // Linux and this simulator agree on the bits; writable or executable implies readable.
    let p = prot as u8 & (READ | WRITE | EXEC);
    if p != 0 { p | READ } else { 0 }
}

impl Cpu {
    pub(crate) fn syscall(&mut self) -> Result<(), Stop> {
        let [a, b, c, d] = [self.r[RDI], self.r[RSI], self.r[RDX], self.r[10]];
        let result = match self.r[RAX] {
            0 => self.sys_read(a, b, c)?,
            1 => self.sys_write(a, b, c),
            20 => self.sys_writev(a, b, c, 8),
            3 => if a < 3 { 0 } else { EBADF },
            5 => self.sys_fstat(a, b),
            262 if d & 0x1000 != 0 => self.sys_fstat(a, c), // AT_EMPTY_PATH
            8 => if a < 3 { ESPIPE } else { EBADF },
            9 => self.sys_mmap(a, b, c, d),
            10 => {
                let ok = a % PAGE == 0 && self.mem.protect(a, b, protection(c));
                if ok { 0 } else { ENOMEM }
            }
            11 if a % PAGE != 0 || b == 0 => EINVAL,
            11 => {
                self.mem.unmap(a, b);
                0
            }
            12 => self.sys_brk(a),
            // Signals are never delivered: a fault stops the simulator instead. Threads do
            // not exist, so there is nobody to wait for or to wake.
            13 | 14 | 24 | 28 | 131 | 202 | 273 => 0,
            16 => if a < 3 { ENOTTY } else { EBADF },
            35 => self.sys_sleep(a, 8),
            230 => self.sys_sleep(c, 8),
            39 | 186 | 218 => PID,
            110 => 1,
            102 | 104 | 107 | 108 => 1000,
            60 | 231 => return Err(Stop::Exit(a as i32 & 0xff)),
            62 | 200 if b != 0 => return Err(Stop::Signal(b as i32)),
            234 if c != 0 => return Err(Stop::Signal(c as i32)),
            62 | 200 | 234 => 0,
            63 => self.sys_uname(a),
            2 | 4 | 6 | 21 | 89 | 257 | 262 | 267 | 269 | 332 | 439 => ENOENT,
            96 => self.sys_time(a, 1000, 8),
            228 => self.sys_time(b, 1, 8),
            201 => {
                let now = EPOCH + self.nanoseconds() / 1_000_000_000;
                if a != 0 && self.mem.write(a, &now.to_le_bytes()).is_err() { EFAULT } else { now as i64 }
            }
            158 => self.sys_arch_prctl(a, b),
            302 if c == 0 => {
                if d == 0 { 0 } else { self.put(d, &Self::limits(b)) }
            }
            318 => self.sys_getrandom(a, b),
            _ => ENOSYS,
        };
        self.r[RAX] = result as u64;
        self.r[RCX] = self.next;
        self.r[11] = self.flags | flag::IF | 2;
        Ok(())
    }

    /// Soft and hard resource limit; only the stack has one.
    fn limits(resource: u64) -> [u64; 2] {
        [if resource == 3 { STACK_SIZE } else { u64::MAX }, u64::MAX]
    }

    /// INT 0x80, the interface of 32-bit programs, with numbers and structures of its own.
    pub(crate) fn syscall32(&mut self) -> Result<(), Stop> {
        let [a, b, c, d] = [RBX, RCX, RDX, RSI].map(|n| self.r[n]);
        let result = match self.r[RAX] {
            3 => self.sys_read(a, b, c)?,
            4 => self.sys_write(a, b, c),
            146 => self.sys_writev(a, b, c, 4),
            6 => if a < 3 { 0 } else { EBADF },
            197 => self.sys_fstat64(a, b),
            300 if d & 0x1000 != 0 => self.sys_fstat64(a, c), // AT_EMPTY_PATH
            19 | 140 => if a < 3 { ESPIPE } else { EBADF },
            // The offset, in EBP, does not matter for anonymous memory.
            192 => self.sys_mmap(a, b, c, d),
            90 => {
                // The old form takes a pointer to its arguments.
                let args: Vec<_> = (0..4).filter_map(|k| self.word(a + 4 * k, 4)).collect();
                match args[..] {
                    [a, b, c, d] => self.sys_mmap(a, b, c, d),
                    _ => EFAULT,
                }
            }
            125 => {
                let ok = a % PAGE == 0 && self.mem.protect(a, b, protection(c));
                if ok { 0 } else { ENOMEM }
            }
            91 if a % PAGE != 0 || b == 0 => EINVAL,
            91 => {
                self.mem.unmap(a, b);
                0
            }
            45 => self.sys_brk(a),
            48 | 67 | 126 | 158 | 174 | 175 | 186 | 219 | 240 | 311 | 422 => 0,
            54 => if a < 3 { ENOTTY } else { EBADF },
            162 => self.sys_sleep(a, 4),
            267 => self.sys_sleep(c, 4),
            407 => self.sys_sleep(c, 8),
            20 | 224 | 258 => PID,
            64 => 1,
            24 | 47 | 49 | 50 | 199..=202 => 1000,
            1 | 252 => return Err(Stop::Exit(a as i32 & 0xff)),
            37 | 238 if b != 0 => return Err(Stop::Signal(b as i32)),
            270 if c != 0 => return Err(Stop::Signal(c as i32)),
            37 | 238 | 270 => 0,
            122 => self.sys_uname(a),
            5 | 10 | 33 | 38 | 85 | 195 | 196 | 295 | 300 | 305 | 307 | 439 => ENOENT,
            78 => self.sys_time(a, 1000, 4),
            265 => self.sys_time(b, 1, 4),
            403 => self.sys_time(b, 1, 8),
            13 => {
                let now = EPOCH + self.nanoseconds() / 1_000_000_000;
                if a != 0 && self.store(a, now, 4).is_err() { EFAULT } else { now as i64 }
            }
            191 => self.put_words(b, &Self::limits(a), 4),
            340 if c == 0 => if d == 0 { 0 } else { self.put(d, &Self::limits(b)) },
            243 => self.sys_set_thread_area(a),
            355 => self.sys_getrandom(a, b),
            _ => ENOSYS,
        };
        self.r[RAX] = result as u32 as u64;
        Ok(())
    }

    /// Describe a thread-local storage segment for FS or GS.
    fn sys_set_thread_area(&mut self, descriptor: u64) -> i64 {
        let (Some(entry), Some(base)) = (self.word(descriptor, 4), self.word(descriptor + 4, 4)) else {
            return EFAULT;
        };
        let slot = if entry == u32::MAX as u64 {
            self.tls.iter().position(Option::is_none)
        } else {
            (12..15).contains(&entry).then(|| entry as usize - 12)
        };
        let Some(slot) = slot else { return if entry == u32::MAX as u64 { -3 } else { EINVAL } };
        if self.store(descriptor, slot as u64 + 12, 4).is_err() {
            return EFAULT;
        }
        self.tls[slot] = Some(base as u32);
        0
    }

    fn sys_fstat64(&mut self, fd: u64, buffer: u64) -> i64 {
        if fd >= 3 {
            return EBADF;
        }
        let mut stat = [0u64; 24];
        stat[4] = 0o020620; // character device
        stat[5] = 1; // st_nlink
        stat[6] = 1000; // st_uid
        stat[8] = 0x8800; // st_rdev
        stat[13] = 1024; // st_blksize
        self.put_words(buffer, &stat, 4)
    }

    /// Read a word of 4 or 8 bytes.
    fn word(&self, addr: u64, size: u8) -> Option<u64> {
        self.load(addr, size).ok()
    }

    fn put(&mut self, addr: u64, words: &[u64]) -> i64 {
        self.put_words(addr, words, 8)
    }

    /// Store words of 4 or 8 bytes.
    fn put_words(&mut self, addr: u64, words: &[u64], size: usize) -> i64 {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes().into_iter().take(size)).collect();
        if self.mem.write(addr, &bytes).is_ok() { 0 } else { EFAULT }
    }

    fn sys_read(&mut self, fd: u64, buffer: u64, len: u64) -> Result<i64, Stop> {
        if fd != 0 {
            return Ok(EBADF);
        }
        if len == 0 {
            return Ok(0);
        }
        if self.input.is_empty() {
            return if self.input_closed { Ok(0) } else { Err(Stop::Input) };
        }
        // Like a terminal, return at most one line.
        let line = self.input.iter().position(|&b| b == b'\n').map_or(self.input.len(), |n| n + 1);
        let n = line.min(usize::try_from(len).unwrap_or(usize::MAX));
        let data: Vec<u8> = self.input.iter().copied().take(n).collect();
        if self.mem.write(buffer, &data).is_err() {
            return Ok(EFAULT);
        }
        self.input.drain(..n);
        Ok(n as i64)
    }

    fn sys_write(&mut self, fd: u64, buffer: u64, len: u64) -> i64 {
        if fd != 1 && fd != 2 {
            return EBADF;
        }
        let start = self.output.len();
        for k in 0..len {
            match self.mem.byte(buffer.wrapping_add(k)) {
                Some(b) => self.output.push(b),
                None => break,
            }
        }
        let written = self.output.len() - start;
        if written == 0 && len != 0 { EFAULT } else { written as i64 }
    }

    fn sys_writev(&mut self, fd: u64, vector: u64, count: u64, word: u8) -> i64 {
        if count > 1024 {
            return EINVAL;
        }
        let mut total = 0;
        for k in 0..count {
            let entry = vector.wrapping_add(2 * word as u64 * k);
            let (Some(base), Some(len)) = (self.word(entry, word), self.word(entry.wrapping_add(word as u64), word))
            else {
                return EFAULT;
            };
            let n = self.sys_write(fd, base, len);
            if n < 0 {
                return if total == 0 { n } else { total };
            }
            total += n;
        }
        total
    }

    /// The standard streams look like a terminal, so that C programs flush every line.
    fn sys_fstat(&mut self, fd: u64, buffer: u64) -> i64 {
        if fd >= 3 {
            return EBADF;
        }
        let mut stat = [0u64; 18];
        stat[2] = 1; // st_nlink
        stat[3] = 0o020620 | 1000 << 32; // character device, uid
        stat[5] = 0x8800; // st_rdev
        stat[7] = 1024; // st_blksize
        self.put(buffer, &stat)
    }

    fn sys_mmap(&mut self, addr: u64, len: u64, prot: u64, flags: u64) -> i64 {
        const FIXED: u64 = 0x10;
        const ANONYMOUS: u64 = 0x20;
        const FIXED_NOREPLACE: u64 = 0x10_0000;
        if flags & ANONYMOUS == 0 {
            return EBADF;
        }
        if len == 0 {
            return EINVAL;
        }
        if len > MAX_PAGES as u64 * PAGE {
            return ENOMEM;
        }
        let len = len.next_multiple_of(PAGE);
        let at = if flags & (FIXED | FIXED_NOREPLACE) != 0 {
            if addr % PAGE != 0 {
                return EINVAL;
            }
            if flags & FIXED_NOREPLACE != 0 && !self.mem.is_free(addr, len) {
                return -17; // EEXIST
            }
            addr
        } else {
            let Some(mut at) = self.mmap_next.checked_sub(len) else { return ENOMEM };
            while !self.mem.is_free(at, len) {
                match at.checked_sub(len) {
                    Some(lower) => at = lower,
                    None => return ENOMEM,
                }
            }
            at
        };
        if !self.mem.map(at, len, protection(prot)) {
            return ENOMEM;
        }
        if flags & (FIXED | FIXED_NOREPLACE) == 0 {
            self.mmap_next = at;
        }
        at as i64
    }

    fn sys_brk(&mut self, addr: u64) -> i64 {
        let (old, new) = (self.brk.next_multiple_of(PAGE), addr.checked_next_multiple_of(PAGE));
        if let Some(new) = new
            && addr >= self.brk_start
        {
            if new > old {
                let len = new - old;
                if !self.mem.is_free(old, len) || !self.mem.map(old, len, READ | WRITE) {
                    return self.brk as i64;
                }
            } else if new < old {
                self.mem.unmap(new, old - new);
            }
            self.brk = addr;
        }
        self.brk as i64
    }

    fn sys_sleep(&mut self, request: u64, word: u8) -> i64 {
        let (Some(s), Some(ns)) = (self.word(request, word), self.word(request.wrapping_add(word as u64), word))
        else {
            return EFAULT;
        };
        if s > i64::MAX as u64 || ns >= 1_000_000_000 {
            return EINVAL;
        }
        // Sleeping takes no host time.
        self.slept = self.slept.saturating_add(s.saturating_mul(1_000_000_000).saturating_add(ns));
        0
    }

    fn sys_time(&mut self, buffer: u64, unit: u64, word: usize) -> i64 {
        let now = self.nanoseconds();
        self.put_words(buffer, &[EPOCH + now / 1_000_000_000, now % 1_000_000_000 / unit], word)
    }

    fn sys_uname(&mut self, buffer: u64) -> i64 {
        let mut data = [0; 65 * 6];
        // 32-bit programs see the 64-bit kernel too.
        for (k, s) in ["Linux", "x86isa", "6.12.0", "#1", "x86_64"].iter().enumerate() {
            data[65 * k..65 * k + s.len()].copy_from_slice(s.as_bytes());
        }
        if self.mem.write(buffer, &data).is_ok() { 0 } else { EFAULT }
    }

    fn sys_arch_prctl(&mut self, code: u64, addr: u64) -> i64 {
        match code {
            0x1001 => self.gs_base = addr,
            0x1002 => self.fs_base = addr,
            0x1003 => return self.put(addr, &[self.fs_base]),
            0x1004 => return self.put(addr, &[self.gs_base]),
            _ => return EINVAL,
        }
        0
    }

    fn sys_getrandom(&mut self, buffer: u64, len: u64) -> i64 {
        let len = len.min(256);
        let data: Vec<u8> = (0..len).map(|_| self.random() as u8).collect();
        if self.mem.write(buffer, &data).is_ok() { len as i64 } else { EFAULT }
    }
}
