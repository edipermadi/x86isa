//! Assembling source text with the GNU binutils.

use crate::decode::Mode;
use crate::program::Program;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};

/// Toolchain prefix, needed on hosts that are not x86-64; set with `X86ISA_CROSS`.
fn prefix() -> String {
    std::env::var("X86ISA_CROSS").unwrap_or_default()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> std::io::Result<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!("x86isa-{}-{nanos}-{n}", std::process::id()));
        fs::create_dir(&dir)?; // fails rather than reusing somebody else's directory
        Ok(Self(dir))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(dir: &TempDir, tool: &str, args: &[&str]) -> Result<(), String> {
    let name = prefix() + tool;
    let out = Command::new(&name)
        .args(args)
        .current_dir(&dir.0)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {name}: {e}\nInstall the GNU binutils."))?;
    if out.status.success() {
        return Ok(());
    }
    Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
}

/// Sources with a `.code32` directive are 32-bit programs.
fn mode(source: &str) -> Mode {
    let directive = |line: &str| line.split('#').next().unwrap_or("").trim() == ".code32";
    if source.lines().any(directive) { Mode::Bits32 } else { Mode::Bits64 }
}

/// Assemble and link `source`, which is in Intel syntax unless it says otherwise.
/// It is a 64-bit program unless it contains a `.code32` directive.
/// On failure the tools' diagnostics are returned.
pub fn assemble(source: &str) -> Result<Program, String> {
    let dir = TempDir::new().map_err(|e| format!("cannot create a temporary directory: {e}"))?;
    // `as` concatenates its inputs but numbers the lines of each file separately.
    let write = |name: &str, text: &str| fs::write(dir.0.join(name), text).map_err(|e| e.to_string());
    write("prelude.s", ".intel_syntax noprefix\n.text\n")?;
    write("source.s", &format!("{source}\n"))?;
    let (class, emulation) = match mode(source) {
        Mode::Bits64 => ("--64", "elf_x86_64"),
        Mode::Bits32 => ("--32", "elf_i386"),
    };
    run(&dir, "as", &[class, "-o", "source.o", "prelude.s", "source.s"])?;
    // Without _start the linker would only warn, and starting at .text is what we want.
    run(&dir, "ld", &["-m", emulation, "-static", "-z", "noexecstack", "-o", "source.elf", "source.o"])?;
    let elf = fs::read(dir.0.join("source.elf")).map_err(|e| e.to_string())?;
    Program::from_elf(&elf)
}
