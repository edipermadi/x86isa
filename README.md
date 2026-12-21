# x86isa

An x86-64 and 32-bit x86 instruction set simulator with a GTK4 debugger, written in Rust.

It simulates user-mode programs on Linux: write assembly or load a static ELF
executable, then step through it while watching registers, flags, memory and
console output.

## Building

Needs a recent Rust toolchain and the GTK 4.12+ development files
(`libgtk-4-dev` on Debian). The Assemble button also needs GNU binutils; on
hosts that are not x86-64, set `X86ISA_CROSS` to a toolchain prefix such as
`x86_64-linux-gnu-`.

    cargo run --release -p x86isa                       # editor with a sample program
    cargo run --release -p x86isa -- examples/echo.s    # .s, ELF or raw binary

| Key        | Action            | Key    | Action      |
|------------|-------------------|--------|-------------|
| Ctrl+Enter | Assemble and load | F11    | Step        |
| F5         | Run / pause       | F10    | Step over   |
| Ctrl+R     | Reset             | Ctrl+O / Ctrl+S | Open / save |

Source is in Intel syntax (`.att_syntax` switches) and 64-bit, unless it contains a
`.code32` directive as `examples/hello32.s` does. Click the left margin of the
disassembly to toggle a breakpoint. While the program is paused, edit a register
and press Enter, or click a flag. The memory view accepts a hexadecimal address
or a symbol.

`x86isa-run` runs programs without a GUI (`--trace`, `--list`, `--max N`, and
`--32` for raw binaries of 32-bit code):

    cargo run --release -p x86isa-core -- examples/fibonacci.s

It also runs C programs that are linked with `-static`, and passes them arguments
and standard input.

## What is simulated

- The general-purpose instructions of 64-bit mode and of 32-bit protected mode with
  flat segments, including 16-bit addressing, with BMI1, BMI2, ADX, LZCNT,
  POPCNT, MOVBE, CRC32, RDRAND and CMPXCHG16B.
- SSE to SSE4.2 and PCLMULQDQ, including the MXCSR rounding modes.
- x87 with 80-bit precision, rounding and precision control.
- Paged memory with protection, up to 512 MiB, and an 8 MiB stack.
- The Linux system calls that small static programs need: console input and
  output, memory, time and exit. 64-bit programs use
  `syscall`, 32-bit ones `int 0x80`. Programs cannot access host files.

Not simulated: AVX and later, AES, SHA, MMX, FXSAVE/XSAVE, x87 transcendental and
BCD instructions, segments other than thread-local storage in FS and GS, far calls
and jumps, `sysenter`, 16-bit code, privileged instructions, threads and signal delivery. `CPUID` reports only what is
there, so C libraries choose suitable code.

Known deviations from hardware:

- Floating-point exceptions are neither raised nor recorded in MXCSR and the x87
  status word, and FTZ and DAZ are ignored.
- RCPPS and RSQRTPS return exact rather than approximate results.
- Time is counted in instructions: one takes a nanosecond, and sleeping takes no
  real time. Random numbers are the same in every run.

Faults stop the simulator with an explanation, with RIP on the offending
instruction, instead of raising a signal. Unknown system calls return `ENOSYS`.
Raw binaries are loaded at `0x400000`.

## Testing

    cargo test
    cargo build --release
    tools/native_check.py    # random instructions, compared with this computer's processor
    tools/program_check.py   # static C programs, compared with native runs
    tools/disasm_check.py    # decoder and disassembler, compared with GNU objdump

`native_check.py` and `disasm_check.py` check 32-bit code with `--bits 32`;
`program_check.py` always runs both kinds. The first two scripts need an x86-64
Linux host. `disasm_check.py` reports about 27
differences in libcrypto, all in data or in notation for redundant prefixes. The GUI
test opens a window briefly and is skipped when there is no display.
