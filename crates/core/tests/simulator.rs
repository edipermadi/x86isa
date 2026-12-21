//! Tests on raw encodings, so that they run without an assembler. Broad coverage of
//! instruction semantics comes from `tools/native_check.py`.

use x86isa_core::cpu::{RAX, RBX, RCX, RDI, RDX, RSI, RSP, flag};
use x86isa_core::program::IMAGE_BASE as BASE;
use x86isa_core::{Cpu, DecodeError, Fault, Mode, Program, Stop, asm, disasm, listing};

fn decode(bytes: &[u8]) -> Result<x86isa_core::Instr, DecodeError> {
    x86isa_core::decode(bytes, Mode::Bits64)
}

fn cpu(code: &[u8]) -> Cpu {
    Cpu::new(&Program::from_binary(code, Mode::Bits64).unwrap()).unwrap()
}

/// Run code up to an INT3 that is appended to it.
fn run(code: &[u8]) -> Cpu {
    let mut c = cpu(&[code, &[0xcc]].concat());
    assert_eq!(c.run(10_000), Err(Stop::Int3));
    c
}

fn fault(code: &[u8], offset: u64) -> Fault {
    let mut c = cpu(code);
    let Err(Stop::Fault(f)) = c.run(100) else { panic!("no fault") };
    assert_eq!(c.rip, BASE.wrapping_add(offset), "RIP must stay on the faulting instruction");
    f
}

#[test]
fn partial_register_writes() {
    // mov rax,-1; mov ax,0x1234; mov ah,0x56
    let c = run(&[0x48, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff, 0x66, 0xb8, 0x34, 0x12, 0xb4, 0x56]);
    assert_eq!(c.r[RAX], 0xffff_ffff_ffff_5634);
    // mov rax,-1; mov eax,eax
    let c = run(&[0x48, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff, 0x89, 0xc0]);
    assert_eq!(c.r[RAX], 0xffff_ffff);
}

#[test]
fn flags_of_subtraction() {
    // xor eax,eax; sub eax,1
    let c = run(&[0x31, 0xc0, 0x83, 0xe8, 0x01]);
    assert_eq!(c.r[RAX], 0xffff_ffff);
    assert_eq!(c.flags & flag::STATUS, flag::CF | flag::PF | flag::AF | flag::SF);
}

#[test]
fn call_and_return() {
    // call f; int3; f: mov al,7; ret
    let mut c = cpu(&[0xe8, 1, 0, 0, 0, 0xcc, 0xb0, 7, 0xc3]);
    let sp = c.r[RSP];
    assert_eq!(c.run(100), Err(Stop::Int3));
    assert_eq!((c.r[RAX], c.r[RSP], c.rip), (7, sp, BASE + 6));
}

#[test]
fn breakpoint_stops_before_and_resumes() {
    // mov al,1; mov al,2; int3
    let mut c = cpu(&[0xb0, 1, 0xb0, 2, 0xcc]);
    c.breakpoints.insert(BASE + 2);
    assert_eq!(c.run(100), Err(Stop::Breakpoint(BASE + 2)));
    assert_eq!(c.r[RAX], 1);
    assert_eq!(c.run(100), Err(Stop::Int3));
    assert_eq!(c.r[RAX], 2);
}

#[test]
fn faults_leave_rip_on_the_instruction() {
    assert_eq!(fault(&[0x90, 0x0f, 0x0b], 1), Fault::Invalid);
    assert_eq!(fault(&[0x90, 0x06], 1), Fault::Invalid);
    assert_eq!(fault(&[0xf4], 0), Fault::Privileged);
    assert_eq!(fault(&[0xcd, 0x80], 0), Fault::Interrupt(0x80));
    assert_eq!(fault(&[0xd9, 0xfe], 0), Fault::Unsupported); // fsin
    assert_eq!(fault(&[0x31, 0xc0, 0x8b, 0x00], 2), Fault::Read(0));
    assert_eq!(fault(&[0x31, 0xc0, 0x89, 0x00], 2), Fault::Write(0));
    assert_eq!(fault(&[0x31, 0xc0, 0xff, 0xe0], 0u64.wrapping_sub(BASE)), Fault::Fetch(0)); // jmp rax
    assert_eq!(fault(&[0x31, 0xc9, 0xf7, 0xf1], 2), Fault::Divide); // div ecx
    // lea rax,[rsp+1]; movaps xmm0,[rax]
    let f = fault(&[0x48, 0x8d, 0x44, 0x24, 0x01, 0x0f, 0x28, 0x00], 5);
    assert!(matches!(f, Fault::Unaligned(a) if a & 15 == 1));
}

#[test]
fn faulting_push_changes_nothing() {
    // xor esp,esp; push rax
    let mut c = cpu(&[0x31, 0xe4, 0x50]);
    assert_eq!(c.run(10), Err(Stop::Fault(Fault::Write(u64::MAX - 7))));
    assert_eq!(c.r[RSP], 0);
}

#[test]
fn signed_division_overflow_is_an_error() {
    let mut c = cpu(&[0x48, 0xf7, 0xf9, 0xcc]); // idiv rcx
    (c.r[RDX], c.r[RAX], c.r[RCX]) = (u64::MAX, 1 << 63, u64::MAX);
    assert_eq!(c.run(10), Err(Stop::Fault(Fault::Divide)));
    // The smallest 128-bit number, over -1.
    (c.r[RDX], c.r[RAX]) = (1 << 63, 0);
    assert_eq!(c.run(10), Err(Stop::Fault(Fault::Divide)));
}

#[test]
fn interrupted_string_instruction_reports_progress() {
    let mut c = cpu(&[0xf3, 0xaa]); // rep stosb
    let top = x86isa_core::cpu::STACK_TOP;
    (c.r[RDI], c.r[RCX]) = (top - 3, 10);
    assert_eq!(c.run(1), Err(Stop::Fault(Fault::Write(top))));
    assert_eq!((c.r[RDI], c.r[RCX]), (top, 7));
}

#[test]
fn self_modifying_code_is_seen() {
    // mov byte ptr [rip+1],5 ; mov al,1 -- twice, so that the instruction is cached first
    // mov ecx,2; l: mov al,1; mov byte ptr [rip-8],5; loop l
    let c = run(&[
        0xb9, 2, 0, 0, 0, 0xb0, 1, 0xc6, 0x05, 0xf8, 0xff, 0xff, 0xff, 5, 0xe2, 0xf5,
    ]);
    assert_eq!(c.r[RAX] & 0xff, 5);
}

#[test]
fn input_blocks_until_available() {
    // xor edi,edi; push rdi; mov rsi,rsp; mov edx,8; xor eax,eax; syscall; int3
    let mut c =
        cpu(&[0x31, 0xff, 0x57, 0x48, 0x89, 0xe6, 0xba, 8, 0, 0, 0, 0x31, 0xc0, 0x0f, 0x05, 0xcc]);
    assert_eq!(c.run(100), Err(Stop::Input));
    assert_eq!(c.run(100), Err(Stop::Input));
    c.input.extend(b"ab\ncd");
    assert_eq!(c.run(100), Err(Stop::Int3));
    assert_eq!(c.r[RAX], 3, "one line at a time");
    assert_eq!(c.mem.read::<3>(c.r[RSI]), Ok(*b"ab\n"));
}

#[test]
fn accesses_cross_pages() {
    let mut c = cpu(&[0x48, 0x89, 0x03, 0x48, 0x8b, 0x0b, 0xcc]); // mov [rbx],rax; mov rcx,[rbx]
    (c.r[RBX], c.r[RAX]) = ((c.r[RSP] & !0xfff) - 3, 0x1122_3344_5566_7788);
    assert_eq!(c.run(10), Err(Stop::Int3));
    assert_eq!(c.r[RCX], 0x1122_3344_5566_7788);
}

#[test]
fn decoder_errors() {
    assert_eq!(decode(&[0x48, 0x8b]), Err(DecodeError::Truncated));
    assert_eq!(decode(&[0x66; 14]), Err(DecodeError::Truncated));
    assert_eq!(decode(&[0x66; 16]), Err(DecodeError::Invalid)); // too long
    assert_eq!(decode(&[0xf0, 0x90]), Err(DecodeError::Invalid)); // lock nop
    assert_eq!(decode(&[0xf0, 0x01, 0xc0]), Err(DecodeError::Invalid)); // lock add eax,eax
    assert_eq!(decode(&[0xc5, 0xf8, 0x77]), Err(DecodeError::Unsupported(3))); // vzeroupper
}

fn cpu32(code: &[u8]) -> Cpu {
    Cpu::new(&Program::from_binary(code, Mode::Bits32).unwrap()).unwrap()
}

#[test]
fn the_same_bytes_mean_different_things_in_32_bit_mode() {
    let code = [0x48, 0x89, 0xc3, 0xcc]; // mov rbx,rax, or dec eax; mov ebx,eax
    let mut c = cpu32(&code);
    assert_eq!(c.run(10), Err(Stop::Int3));
    assert_eq!((c.r[RAX], c.r[RBX]), (0xffff_ffff, 0xffff_ffff));
}

#[test]
fn addresses_wrap_in_32_bit_mode() {
    // mov eax,[ebx+8], where the sum exceeds 32 bits
    let mut c = cpu32(&[0x8b, 0x43, 8, 0xcc]);
    c.r[RBX] = 0xffff_fff8;
    assert_eq!(c.run(1), Err(Stop::Fault(Fault::Read(0))));
    // push eax at the bottom of the address space
    let mut c = cpu32(&[0x50]);
    c.r[RSP] = 0;
    assert_eq!(c.run(1), Err(Stop::Fault(Fault::Write(0xffff_fffc))));
}

#[test]
fn faults_of_32_bit_instructions() {
    let fault = |code: &[u8]| cpu32(code).run(10);
    assert_eq!(fault(&[0xd4, 0]), Err(Stop::Fault(Fault::Divide))); // aam 0
    // mov al,0x7f; inc al; into
    assert_eq!(fault(&[0xb0, 0x7f, 0xfe, 0xc0, 0xce]), Err(Stop::Fault(Fault::Overflow)));
    // mov eax,0x63; mov gs,eax: no such thread-local storage yet
    assert_eq!(fault(&[0xb8, 0x63, 0, 0, 0, 0x8e, 0xe8]), Err(Stop::Fault(Fault::Selector(0x63))));
    // xor eax,eax; push eax; push eax; mov al,1; bound eax,[esp]
    let code = [0x31, 0xc0, 0x50, 0x50, 0xb0, 1, 0x62, 0x04, 0x24];
    assert_eq!(fault(&code), Err(Stop::Fault(Fault::Bounds)));
    // int 0x80 is for 32-bit programs, syscall is not
    assert_eq!(fault(&[0xb0, 1, 0xb3, 9, 0xcd, 0x80]), Err(Stop::Exit(9)));
    assert_eq!(fault(&[0x0f, 0x05]), Err(Stop::Fault(Fault::Unsupported)));
}

/// Neither decoding nor executing arbitrary bytes may panic.
#[test]
fn random_code_does_not_panic() {
    let mut x = 1u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for round in 0..20 {
        let mode = if round % 2 == 0 { Mode::Bits64 } else { Mode::Bits32 };
        let width = if round % 2 == 0 { u64::MAX } else { u32::MAX as u64 };
        let code: Vec<u8> = (0..4096).flat_map(|_| next().to_le_bytes()).collect();
        let program = Program::from_binary(&code, mode).unwrap();
        listing::listing(&program);
        let mut c = Cpu::new(&program).unwrap();
        let stack = c.r[RSP];
        for k in 0..code.len() as u64 {
            for r in &mut c.r {
                *r = match next() % 4 {
                    0 => stack - next() % 256,
                    1 => next() % 256,
                    2 => u64::MAX - next() % 4,
                    _ => next(),
                } & width;
            }
            // Repetition counts are kept small and system calls are left out.
            c.r[RCX] %= 1000;
            c.rip = BASE + k;
            if c.decode_at(c.rip).is_ok_and(|i| i.op == x86isa_core::Op::syscall) {
                continue;
            }
            let _ = c.step();
        }
    }
}

#[test]
fn disassembly() {
    let text = |bytes: &[u8]| disasm::format(&decode(bytes).unwrap(), 0x1000);
    assert_eq!(text(&[0x48, 0x8b, 0x44, 0x8b, 0xf8]), "mov rax, qword ptr [rbx+rcx*4-0x8]");
    assert_eq!(text(&[0x64, 0x8b, 0x04, 0x25, 0x10, 0, 0, 0]), "mov eax, dword ptr fs:[0x10]");
    assert_eq!(text(&[0x74, 0xfe]), "je 0x1000");
    assert_eq!(text(&[0xf3, 0x48, 0xa5]), "rep movsq");
    assert_eq!(text(&[0x83, 0xc8, 0xff]), "or eax, 0xffffffff");
}

#[test]
fn malformed_files_are_errors() {
    assert!(Program::parse(&[]).is_err());
    assert!(Program::parse(b"\x7fELF").is_err());
    let mut elf = vec![0xff; 256];
    elf[..6].copy_from_slice(b"\x7fELF\x02\x01");
    elf[16..20].copy_from_slice(&[2, 0, 62, 0]);
    assert!(Program::parse(&elf).is_err());
}

fn have_assembler() -> bool {
    let found = asm::assemble("nop").is_ok();
    if !found {
        eprintln!("skipped: no assembler");
    }
    found
}

#[test]
fn examples_run() {
    if !have_assembler() {
        return;
    }
    for (source, input, expected) in [
        (include_str!("../../../examples/fibonacci.s"), "", "0\n1\n1\n2\n3\n5\n8\n13\n21\n34\n55\n89\n144\n233\n377\n610\n987\n1597\n2584\n4181\n"),
        (include_str!("../../../examples/echo.s"), "Hello, [world]!\nzZaA\n", "HELLO, [WORLD]!\nZZAA\n"),
        (include_str!("../../../examples/hello32.s"), "", "2 to the 20th is 01048576\n"),
    ] {
        let mut cpu = Cpu::new(&asm::assemble(source).unwrap()).unwrap();
        cpu.input.extend(input.bytes());
        cpu.input_closed = true;
        assert_eq!(cpu.run(1_000_000), Err(Stop::Exit(0)));
        assert_eq!(String::from_utf8_lossy(&cpu.output), expected);
    }
}

#[test]
fn assembler_errors_name_the_source_line() {
    if have_assembler() {
        let err = asm::assemble("nop\nbogus\n").unwrap_err();
        assert!(err.contains("source.s:2:"), "{err}");
    }
}

#[test]
fn listing_names_targets() {
    if have_assembler() {
        let p = asm::assemble("f: nop\n jmp f\n").unwrap();
        let lines = listing::listing(&p);
        assert_eq!(lines[0].label.as_deref(), Some("f"));
        assert_eq!(lines[1].text, format!("jmp {:#x} <f>", p.entry));
    }
}
