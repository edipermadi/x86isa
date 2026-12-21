#!/usr/bin/env python3
"""Differential test: run random instructions on x86isa and on this computer's processor.

Each case loads random registers, flags and scratch memory, executes one instruction
(sometimes after others that make its operands suitable), and records the resulting
state. The same static ELF file runs natively and in the simulator, and the records
are compared. Flags that the architecture leaves undefined are ignored.

With --bits 32 the same is done for 32-bit code.

usage: native_check.py [--bits 32] [--cases N] [--seed S] [--jobs J] [--only MNEMONIC]
(after cargo build --release)
Needs GNU binutils and an x86-64 Linux host with SSE4.2, BMI1/2, ADX and PCLMULQDQ.
"""
import argparse, collections, concurrent.futures, os, pathlib, random, re, struct, subprocess, sys, tempfile

RUN = pathlib.Path(__file__).resolve().parent.parent / "target/release/x86isa-run"
NEEDED = "sse4_2 bmi1 bmi2 adx pclmulqdq movbe popcnt abm fsgsbase"
CF, PF, AF, ZF, SF, DF, OF = 1, 4, 16, 64, 128, 0x400, 0x800
FLAGS = CF | PF | AF | ZF | SF | DF | OF
SCRATCH = 512                               # bytes; r14 points to the middle
NAMES = ["rax", "rcx", "rdx", "rbx", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"]
OPERANDS = NAMES[:13]                       # r14 = scratch memory, r15 = small index
INTERESTING = [0, 1, 2, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000, 0xffffffff,
               0x100000000, 0x7fffffffffffffff, 0x8000000000000000, 0xffffffffffffffff, 0xfffffffffffffffe, 31, 32, 63, 64]
F32 = [0, 0x80000000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001, 0xffc12345, 1, 0x80000001,
       0x7fffff, 0x7f7fffff, 0x3f000000, 0x40200000, 0xc0200000, 0x4f000000, 0xcf000000, 0x5f000000, 0x3effffff]
F64 = [struct.unpack("<Q", struct.pack("<d", x))[0] for x in
       (0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 1e300, -1e300, 1e-300, 2147483647.5, -2147483648.5, 9.3e18, 1e-40, 3.4e38, 1e39)]
F64 += [0x7ff0 << 48, 0xfff0 << 48, 0x7ff8 << 48, 0x7ff0 << 48 | 1, 0xfff8123456789abc, 1, 1 << 63 | 1, (1 << 52) - 1]

HARNESS = """
.intel_syntax noprefix
.text
.globl _start
_start:
{cases}
    lea rsi, [rip+records]
    mov r12, {size}
1:  mov edi, 1
    mov rdx, r12
    mov eax, 1
    syscall
    test rax, rax
    jle 2f
    add rsi, rax
    sub r12, rax
    jnz 1b
2:  xor edi, edi
    mov eax, 60
    syscall

load:                                       # everything but RIP from the next state
    pop [rip+back]
    mov rsi, [rip+state]
    lea rdi, [rip+scratch]
    mov ecx, {scratch}/8
    cld
    rep movsq
    mov rsp, rsi
    .irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    movdqu xmm\\n, [rsp+\\n*16]
    .endr
    add rsp, 256
    .irp r, {names}
    pop \\r
    .endr
    popfq
    mov [rip+state], rsp
    lea rsp, [rip+stack]
    jmp [rip+back]

save:
    pop [rip+back]
    mov [rip+stack_pointer], rsp
    mov rsp, [rip+record]
    lea rsp, [rsp+{scratch}+256+16*8]
    pushfq
    .irp r, {reversed}
    push \\r
    .endr
    .irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    movdqu [rsp-256+\\n*16], xmm\\n
    .endr
    lea rsi, [rip+scratch]
    lea rdi, [rsp-256-{scratch}]
    mov ecx, {scratch}/8
    cld
    rep movsq
    mov rax, [rip+stack_pointer]
    mov [rsp+16*8], rax
    lea rax, [rsp+17*8]
    mov [rip+record], rax
    lea rsp, [rip+stack]
    jmp [rip+back]

.data
state:  .quad states
record: .quad records
modes:  .long 0x1f80, 0x3f80, 0x5f80, 0x7f80
        # x87 control words: precision, then rounding
        .irp p, 0x07f, 0x27f, 0x37f, 0x37f
        .word \\p, \\p+0x400, \\p+0x800, \\p+0xc00
        .endr
.balign 16
states: .incbin "states.bin"
.bss
back:   .skip 8
stack_pointer: .skip 8
.balign 64
scratch: .skip {scratch}
        .skip 1024
stack:  .skip 64
records: .skip {size}
"""
HARNESS32 = """
.intel_syntax noprefix
.text
.globl _start
_start:
{cases}
    lea esi, [records]
    mov edi, {size}
1:  mov ebx, 1
    mov ecx, esi
    mov edx, edi
    mov eax, 4
    int 0x80
    test eax, eax
    jle 2f
    add esi, eax
    sub edi, eax
    jnz 1b
2:  xor ebx, ebx
    mov eax, 1
    int 0x80

load:
    pop [back]
    mov esi, [state]
    lea edi, [scratch]
    mov ecx, {scratch}/4
    cld
    rep movsd
    mov esp, esi
    .irp n, 0,1,2,3,4,5,6,7
    movdqu xmm\\n, [esp+\\n*16]
    .endr
    add esp, 128
    .irp r, {names}
    pop \\r
    .endr
    popfd
    mov [state], esp
    lea esp, [stack]
    jmp [back]

save:
    pop [back]
    mov [stack_pointer], esp
    mov esp, [record]
    lea esp, [esp+{scratch}+128+8*4]
    pushfd
    .irp r, {reversed}
    push \\r
    .endr
    .irp n, 0,1,2,3,4,5,6,7
    movdqu [esp-128+\\n*16], xmm\\n
    .endr
    lea esi, [scratch]
    lea edi, [esp-128-{scratch}]
    mov ecx, {scratch}/4
    cld
    rep movsd
    mov eax, [stack_pointer]
    mov [esp+8*4], eax
    lea eax, [esp+9*4]
    mov [record], eax
    lea esp, [stack]
    jmp [back]
""" + HARNESS[HARNESS.index("\n.data"):].replace(".quad", ".long")
NAMES32 = ["eax", "ecx", "edx", "ebx", "edi", "ebp", "esi"]     # ebp = scratch memory, esi = small index


def reg(name, size):
    if name[1].isdigit():
        return name + {1: "b", 2: "w", 4: "d", 8: ""}[size]
    if size == 8: return name
    if size == 4: return "e" + name[1:]
    if size == 2: return name[1:]
    return name[1] + "l" if name[2] == "x" else name[1:] + "l"


WIDTH = {1: "byte", 2: "word", 4: "dword", 8: "qword", 16: "xmmword"}


class Generator:
    def __init__(self, r):
        self.r = r

    operands = OPERANDS
    wide = [4, 8]                               # sizes of BMI operands
    sizes = [1, 2, 4, 8]

    def pick(self, s):
        return self.r.choice(s.split() if isinstance(s, str) else s)

    def reg(self, size, avoid=()):
        if size == 1 and self.r.random() < .15 and not avoid:
            return self.pick("ah bh ch dh")
        return reg(self.pick([n for n in self.operands if n not in avoid]), size)

    def mem(self, size, aligned=False):
        o = self.r.randrange(-100, 100)
        if aligned: o = o // 16 * 16
        a = self.pick([f"r14{o:+}", f"rip+scratch+{256 + o}"] +
                      ([] if aligned else [f"r14+r15*{self.pick([1, 2, 4, 8])}{o:+}", f"r14d+r15d*2{o:+}"]))
        return f"{WIDTH[size]} ptr [{a}]"

    def rm(self, size):
        return self.mem(size) if self.r.random() < .4 else self.reg(size)

    def pair(self, size):
        """Destination and source, of which at most one is memory. High bytes exclude REX."""
        while True:
            a, b = self.rm(size), self.reg(size)
            if self.r.random() < .3: a, b = b, a
            if encodable(a, b): return a, b

    def imm(self, size):
        v = self.pick([self.r.randrange(-128, 128), self.r.randrange(-1 << min(31, 8 * size - 1), 1 << min(31, 8 * size - 1))])
        return max(v, -128) if size == 1 else v

    def size(self, low=1):
        return self.pick([s for s in self.sizes if s >= low])

    def integer(self):
        """Return (assembly lines, undefined flags)."""
        r, s = self.r, self.size()
        w = self.size(2)
        d = self.pick(self.wide)
        kind = r.randrange(34)
        if kind <= 4:
            op = self.pick("add adc sub sbb cmp and or xor test")
            undefined = AF if op in ("and", "or", "xor", "test") else 0
            if r.random() < .4: return f"{op} {self.rm(s)}, {self.imm(s)}", undefined
            a, b = self.pair(s)
            if op == "test" and "[" in b: a, b = b, a
            return f"{op} {a}, {b}", undefined
        if kind == 5: return f"{self.pick('inc dec neg not')} {self.rm(s)}", 0
        if kind in (6, 7):
            op = self.pick("shl shr sar rol ror rcl rcr")
            undefined = AF if op[0] == "s" else 0
            if r.random() < .4:
                return f"{op} {self.rm(s)}, cl", undefined | OF | (CF if s < 4 and op != "sar" else 0)
            n = self.pick([1, r.randrange(64)])
            m = n & (63 if s == 8 else 31)
            if m > 1: undefined |= OF
            if m >= 8 * s and op in ("shl", "shr"): undefined |= CF
            return f"{op} {self.rm(s)}, {n}", undefined if m else 0
        if kind == 8:
            op = self.pick("shld shrd")
            if w == 2: return f"{op} {self.rm(2)}, {self.reg(2)}, {r.randrange(1, 17)}", AF | OF
            return f"{op} {self.rm(w)}, {self.reg(w)}, {self.pick(['cl', r.randrange(64)])}", AF | OF
        if kind == 9:
            lines = self.pick([f"{self.pick('mul imul')} {self.rm(s)}", f"imul {self.reg(w)}, {self.rm(w)}",
                               f"imul {self.reg(w)}, {self.rm(w)}, {self.imm(w)}"])
            return lines, SF | ZF | AF | PF
        if kind == 10:
            q = self.pick([n for n in self.operands if n not in ("rax", "rdx")])
            v = reg(q, s)
            a = {1: "al", 2: "ax", 4: "eax", 8: "rax"}[s]
            if r.random() < .5:                 # signed; avoid the most negative number over -1
                extend = {1: "cbw", 2: "cwd", 4: "cdq", 8: "cqo"}[s]
                return f"or {v}, 1\n sar {a}, 1\n {extend}\n idiv {v}", FLAGS & ~DF
            if s == 1: return f"or {v}, -128\n movzx eax, ax\n shr ax, 2\n div {v}", FLAGS & ~DF
            high = reg("rdx", s)
            return f"bts {v}, {8 * s - 1}\n mov {high}, {v}\n shr {high}, 1\n div {v}", FLAGS & ~DF
        if kind == 11:
            op = self.pick("bt bts btr btc")
            if r.random() < .5: return f"{op} {self.rm(w)}, {r.randrange(8 * w)}", OF | SF | AF | PF
            i = self.pick(self.operands)             # reaches 16 bytes either way
            return f"movsx {i}, {reg(i, 1)}\n {op} {self.rm(w)}, {reg(i, w)}", OF | SF | AF | PF
        if kind == 12:
            op = self.pick("bsf bsr tzcnt lzcnt popcnt")
            undefined = {"b": OF | SF | AF | PF | CF, "p": 0}.get(op[0], OF | SF | AF | PF)
            return f"{op} {self.reg(w)}, {self.rm(w)}", undefined
        if kind == 13: return self.pick([f"bswap {self.reg(d)}", f"movbe {self.reg(w)}, {self.mem(w)}", f"movbe {self.mem(w)}, {self.reg(w)}"]), 0
        if kind == 14:
            f = self.pick([1, 2])
            if r.random() < .3: return f"movsxd {self.reg(8)}, {self.rm(4)}", 0
            src = self.mem(f) if r.random() < .5 else reg(self.pick(self.operands), f)
            return f"{self.pick('movzx movsx')} {self.reg(max(w, 2 * f))}, {src}", 0
        if kind == 15: return self.pick("cbw cwde cdqe cwd cdq cqo lahf sahf clc stc cmc cld std").strip(), 0
        if kind == 16:
            c = self.pick("o no b ae e ne be a s ns p np l ge le g")
            return self.pick([f"set{c} {self.rm(1)}", f"cmov{c} {self.reg(w)}, {self.rm(w)}", f"j{c} 1f\n not rax\n1:"]), 0
        if kind == 17:
            a, b = self.pair(s)
            if self.r.random() < .4: return f"xchg {a}, {b}", 0
            if "[" in b: a, b = b, a
            return f"{self.pick('xadd cmpxchg')} {a}, {b}", 0
        if kind == 18:                          # make the comparison succeed half of the time
            a, b = self.pair(s)
            if "[" in b: a, b = b, a
            acc = reg("rax", s)
            if not encodable(a, acc): return "nop", 0
            return f"mov {acc}, {a}\n cmpxchg {a}, {b}", 0
        if kind == 19:
            m = f"[r14+{r.randrange(-6, 6) * 16}]"
            same = f"mov rax, qword ptr {m}\n mov rdx, qword ptr [r14+{m[5:-1]}+8]\n " if r.random() < .5 else ""
            return self.pick([f"{same}cmpxchg16b xmmword ptr {m}", f"mov eax, dword ptr {m}\n mov edx, dword ptr [r14+{m[5:-1]}+4]\n cmpxchg8b qword ptr {m}", f"cmpxchg8b qword ptr {m}"]), 0
        if kind == 20: return f"lea {self.reg(w)}, [{self.pick(self.operands)}+{self.pick(self.operands)}*{self.pick([1, 2, 4, 8])}{r.randrange(-1 << 31, 1 << 31):+}]", 0
        if kind == 21:
            return self.pick([f"push {self.reg(8)}", f"push {self.mem(8)}", f"push {self.imm(4)}", "push rsp", "push ax", "push r14\n pop rsp",
                              f"push {self.reg(8)}\n pop {self.mem(8)}", f"push {self.reg(8)}\n push {self.reg(8)}\n pop {self.reg(8)}",
                              "enter 24, 0", "push rsp\n mov rbp, rsp\n enter 8, 1", "mov rbp, rsp\n push rax\n push rbx\n enter 16, 3",
                              "lea rbp, [rsp-32]\n leave", "pushfq\n popfq", "sub rsp, 8"]), 0
        if kind == 22:
            t = {1: "b", 2: "w", 4: "d", 8: "q"}[s]
            op = self.pick("movs cmps stos lods scas")
            rep = self.pick(["", "rep "]) if op in ("movs", "stos", "lods") else self.pick(["", "repe ", "repne "])
            near = f"\n mov rax, [r14+{r.randrange(0, 20)}]" if op == "scas" else ""
            same = "\n movdqu xmm0, [rsi]\n movdqu [rdi], xmm0" if op == "cmps" and r.random() < .5 else ""
            return (f"lea rsi, [r14+{r.randrange(-60, 0)}]\n lea rdi, [r14+{r.randrange(-60, 60)}]{near}{same}\n"
                    f" and ecx, 7\n {self.pick(['cld', 'std'])}\n {rep}{op}{t}"), AF
        if kind == 23: return f"crc32 {self.reg(4 if s < 8 else 8)}, {self.mem(s) if r.random() < .5 else reg(self.pick(self.operands), s)}", 0
        if kind == 24: return f"{self.pick('adcx adox')} {self.reg(d)}, {self.rm(d)}", 0
        if kind == 25: return f"andn {self.reg(d)}, {self.reg(d)}, {self.rm(d)}", AF | PF
        if kind == 26: return f"{self.pick('blsr blsi blsmsk')} {self.reg(d)}, {self.rm(d)}", AF | PF
        if kind == 27: return f"bzhi {self.reg(d)}, {self.rm(d)}, {self.reg(d)}", AF | PF
        if kind == 28:
            c = self.pick(self.operands)
            return f"and {c}, 0x3f3f\n bextr {self.reg(d)}, {self.rm(d)}, {reg(c, d)}", AF | SF | PF
        if kind == 29: return f"{self.pick('pdep pext mulx')} {self.reg(d)}, {self.reg(d)}, {self.rm(d)}", 0
        if kind == 30: return self.pick([f"{self.pick('shlx shrx sarx')} {self.reg(d)}, {self.rm(d)}, {self.reg(d)}", f"rorx {self.reg(d)}, {self.rm(d)}, {r.randrange(64)}"]), 0
        if kind == 31:
            a, b = self.pair(s)
            return self.pick([f"mov {a}, {b}", f"mov {self.rm(s)}, {self.imm(s)}", f"movabs {self.reg(8)}, {r.randrange(1 << 64):#x}", f"mov {self.reg(1)}, {self.imm(1)}",
                              "movabs al, [scratch+9]", "movabs [scratch+17], rax", f"movnti {self.mem(d)}, {self.reg(d)}"]), 0
        if kind == 32:
            return self.pick(["mov ecx, 3\n1: add rax, rbx\n loop 1b",
                              "mov ecx, 5\n1: dec ax\n loopne 1b", "mov ecx, 5\n1: cmp rax, rax\n loope 1b", "and ecx, 1\n jrcxz 1f\n not rax\n1:",
                              "lea rax, [rip+1f]\n jmp rax\n not rbx\n1:", "call 1f\n not rbx\n1: pop rax", "call 1f\n jmp 2f\n1: ret\n2:",
                              "push 5\n call 1f\n jmp 2f\n1: ret 8\n2:", "lea rbx, [r14-100]\n and al, 63\n xlatb"]), AF
        return self.pick(["nop", f"lock {self.pick('add xor or and')} {self.mem(s)}, {self.imm(s)}", f"lock inc {self.mem(s)}",
                          f"lock xadd {self.mem(d)}, {self.reg(d)}"]), AF

    def x(self): return f"xmm{self.r.randrange(16)}"

    def xm(self, size=16):
        if self.r.random() < .3: return self.mem(size, aligned=size == 16)
        return self.x()

    def vector(self):
        r = self.r
        imm = r.randrange(256)
        kind = r.randrange(22)
        if kind <= 6:
            op = self.pick("""paddb paddw paddd paddq psubb psubw psubd psubq paddsb paddsw paddusb paddusw psubsb psubsw
                psubusb psubusw pminub pminsw pmaxub pmaxsw pminsb pminsd pminuw pminud pmaxsb pmaxsd pmaxuw pmaxud pand pandn
                por pxor pavgb pavgw pmullw pmulhuw pmulhw pmuludq pmaddwd psadbw pshufb phaddw phaddd phaddsw pmaddubsw phsubw
                phsubd phsubsw psignb psignw psignd pmulhrsw pmuldq pmulld phminposuw pcmpeqb pcmpeqw pcmpeqd pcmpeqq pcmpgtb
                pcmpgtw pcmpgtd pcmpgtq punpcklbw punpcklwd punpckldq punpcklqdq punpckhbw punpckhwd punpckhdq punpckhqdq
                packsswb packuswb packssdw packusdw pabsb pabsw pabsd ptest unpcklps unpckhps unpcklpd unpckhpd andps andnps
                orps xorps andpd andnpd orpd xorpd movsldup movshdup pblendvb blendvps blendvpd movaps movdqa""")
            return f"{op} {self.x()}, {self.xm()}", 0
        if kind <= 9:
            t = self.pick("ps pd ss sd")
            op = self.pick("add mul sub min div max sqrt")
            return f"{op}{t} {self.x()}, {self.xm({'s': {'s': 4, 'd': 8}[t[1]], 'p': 16}[t[0]])}", 0
        if kind == 10:
            t = self.pick("ps pd ss sd")
            return f"cmp{t} {self.x()}, {self.xm({'ps': 16, 'pd': 16, 'ss': 4, 'sd': 8}[t])}, {r.randrange(8)}", 0
        if kind == 11: return f"{self.pick('haddps haddpd hsubps hsubpd addsubps addsubpd')} {self.x()}, {self.xm()}", 0
        if kind == 12: return self.pick([f"{self.pick('ucomiss comiss')} {self.x()}, {self.xm(4)}", f"{self.pick('ucomisd comisd')} {self.x()}, {self.xm(8)}"]), 0
        if kind == 13:
            d = self.pick([4, 8])
            line = self.pick([f"cvtsi2ss {self.x()}, {self.rm(d)}", f"cvtsi2sd {self.x()}, {self.rm(d)}", f"cvtss2sd {self.x()}, {self.xm(4)}",
                              f"cvtsd2ss {self.x()}, {self.xm(8)}", f"cvtps2pd {self.x()}, {self.xm(8)}", f"cvtpd2ps {self.x()}, {self.xm()}",
                              f"cvtdq2ps {self.x()}, {self.xm()}", f"cvtdq2pd {self.x()}, {self.xm(8)}"])
            return line, 0
        if kind in (14, 15):                    # conversions to integers, in all rounding modes
            d = self.pick([4, 8])
            line = self.pick([f"{self.pick('cvtss2si cvttss2si')} {self.reg(d)}, {self.xm(4)}", f"{self.pick('cvtsd2si cvttsd2si')} {self.reg(d)}, {self.xm(8)}",
                              f"{self.pick('cvtps2dq cvttps2dq cvtpd2dq cvttpd2dq')} {self.x()}, {self.xm()}",
                              f"{self.pick('roundps roundpd')} {self.x()}, {self.xm()}, {r.randrange(16)}",
                              f"roundss {self.x()}, {self.xm(4)}, {r.randrange(16)}", f"roundsd {self.x()}, {self.xm(8)}, {r.randrange(16)}"])
            return f"ldmxcsr [rip+modes+{4 * r.randrange(4)}]\n {line}\n ldmxcsr [rip+modes]", 0
        if kind == 16:
            op = self.pick("""pshufd pshufhw pshuflw shufps shufpd palignr blendps blendpd pblendw dpps dppd mpsadbw pclmulqdq
                pcmpestrm pcmpestri pcmpistrm pcmpistri""")
            if op[:4] == "pcmp":
                imm &= 0x7f
                small = "pand xmm1, xmm2\n psrlw xmm3, 14\n " if r.random() < .5 else ""
                a, b = self.pick([("xmm1", "xmm3"), (self.x(), self.xm())])
                return f"{small}movsx eax, al\n movsx edx, dl\n {op} {a}, {b}, {imm}", 0
            return f"{op} {self.x()}, {self.xm()}, {imm}", 0
        if kind == 17:
            t = self.pick("psrlw psrld psrlq psraw psrad psllw pslld psllq")
            if r.random() < .3: return f"{self.pick('psrldq pslldq')} {self.x()}, {r.randrange(20)}", 0
            if r.random() < .5: return f"{t} {self.x()}, {r.randrange(70)}", 0
            c = self.x()
            return f"psrlq {c}, {r.randrange(56, 64)}\n {t} {self.x()}, {c}", 0
        if kind == 18:
            n, s = self.pick([("bw", 8), ("bd", 4), ("bq", 2), ("wd", 8), ("wq", 4), ("dq", 8)])
            return f"pmov{self.pick('s z')}x{n} {self.x()}, {self.xm(s)}", 0
        if kind == 19:
            n = self.pick(self.operands)
            return self.pick([f"pextrb {self.pick([reg(n, 4), self.mem(1)])}, {self.x()}, {imm}", f"pextrw {self.pick([reg(n, 4), self.mem(2)])}, {self.x()}, {imm}",
                              f"pextrd {self.rm(4)}, {self.x()}, {imm}", f"pextrq {self.rm(8)}, {self.x()}, {imm}", f"extractps {self.rm(4)}, {self.x()}, {imm}",
                              f"pinsrb {self.x()}, {self.pick([reg(n, 4), self.mem(1)])}, {imm}", f"pinsrw {self.x()}, {self.pick([reg(n, 4), self.mem(2)])}, {imm}",
                              f"pinsrd {self.x()}, {self.rm(4)}, {imm}", f"pinsrq {self.x()}, {self.rm(8)}, {imm}", f"insertps {self.x()}, {self.xm(4)}, {imm}",
                              f"{self.pick('movmskps movmskpd pmovmskb')} {self.reg(4)}, {self.x()}"]), 0
        if kind == 20:
            return self.pick([f"movss {self.x()}, {self.xm(4)}", f"movsd {self.x()}, {self.xm(8)}", f"movss {self.mem(4)}, {self.x()}", f"movsd {self.mem(8)}, {self.x()}",
                              f"{self.pick('movlps movlpd movhps movhpd')} {self.x()}, {self.mem(8)}", f"{self.pick('movlps movlpd movhps movhpd')} {self.mem(8)}, {self.x()}",
                              f"{self.pick('movhlps movlhps')} {self.x()}, {self.x()}", f"movddup {self.x()}, {self.xm(8)}"]), 0
        return self.pick([f"movd {self.x()}, {self.rm(4)}", f"movd {self.rm(4)}, {self.x()}", f"movq {self.x()}, {self.rm(8)}", f"movq {self.rm(8)}, {self.x()}",
                          f"movq {self.x()}, {self.x()}", f"{self.pick('movups movupd movdqu')} {self.x()}, {self.mem(16)}", f"{self.pick('movups movupd movdqu')} {self.mem(16)}, {self.x()}",
                          f"{self.pick('movaps movdqa movntps movntdq')} {self.mem(16, True)}, {self.x()}", f"{self.pick('lddqu')} {self.x()}, {self.mem(16)}",
                          f"movntdqa {self.x()}, {self.mem(16, True)}", f"lea rdi, [r14-40]\n maskmovdqu {self.x()}, {self.x()}"]), 0

    def rounded(self):
        """SSE arithmetic in some rounding mode."""
        while True:
            line, undefined = self.vector()
            if line.split()[0][:4] in ("adds", "addp", "subs", "subp", "muls", "mulp", "divs", "divp", "sqrt", "hadd", "hsub", "dpps", "dppd", "cvts", "cvtd", "cvtp"):
                return f"ldmxcsr [rip+modes+{4 * self.r.randrange(4)}]\n {line}\n ldmxcsr [rip+modes]", undefined

    def x87(self):
        """A sequence that loads two or three numbers, operates on them and stores the results."""
        def m(size): return f"[r14{self.r.randrange(-32, 31) * 8:+}]"
        def load():
            return self.pick([f"fld tbyte ptr {m(10)}", f"fld qword ptr {m(8)}", f"fld qword ptr {m(8)}", f"fld dword ptr {m(4)}",
                              f"fild word ptr {m(2)}", f"fild dword ptr {m(4)}", f"fild qword ptr {m(8)}",
                              self.pick("fld1 fldz fldpi fldl2e fldl2t fldlg2 fldln2")])
        ab = self.pick("fadd fsub fsubr fmul fdiv fdivr")
        test = "fnstsw ax\n and eax, 0x4500"
        op, left = self.pick([
            (f"{ab} st, st(1)", 2), (f"{ab} st(1), st", 2), (f"{ab}p st(1), st", 1), (f"{ab} {self.pick(['dword', 'qword'])} ptr {m(8)}", 2),
            (f"fi{ab[1:]} {self.pick(['word', 'dword'])} ptr {m(4)}", 2), ("fsqrt", 2), ("frndint", 2), ("fabs", 2), ("fchs", 2), ("fxch st(1)", 2),
            (f"{self.pick('fcom fucom')} st(1)\n {test}", 2), (f"{self.pick('fcomp fucomp')} st(1)\n {test}", 1), (f"{self.pick('fcompp fucompp')}\n {test}", 0),
            (f"fcom {self.pick(['dword', 'qword'])} ptr {m(8)}\n {test}", 2), (f"ficom {self.pick(['word', 'dword'])} ptr {m(8)}\n {test}", 2),
            (f"ftst\n {test}", 2), ("fxam\n fnstsw ax\n and eax, 0x4700", 2), (f"{self.pick('fcomi fucomi')} st, st(1)", 2), (f"{self.pick('fcomip fucomip')} st, st(1)", 1),
            (f"fcmov{self.pick('b e be u nb ne nbe nu')} st, st(1)", 2), (f"1: {self.pick('fprem fprem1')}\n fnstsw ax\n test ah, 4\n jnz 1b\n and eax, 0x4700", 2),
            ("fscale", 2), ("fxtract", 3), (f"fst dword ptr {m(4)}", 2), (f"fst qword ptr {m(8)}", 2), (f"fistp word ptr {m(2)}", 1), (f"fistp dword ptr {m(4)}", 1),
            (f"fistp qword ptr {m(8)}", 1), (f"fist dword ptr {m(4)}", 2), (f"fisttp {self.pick(['word', 'dword', 'qword'])} ptr {m(8)}", 1), ("fst st(1)", 2)])
        store = "".join(f"\n fstp tbyte ptr [r14-{16 * k + 32}]" for k in range(left))
        flags = 0 if "comi" in op or "fcmov" in op else AF
        return f"fninit\n fldcw [rip+modes+16+{2 * self.r.randrange(16)}]\n {load()}\n {load()}\n {op}{store}", flags

    def value(self):
        r = self.r
        return self.pick([r.getrandbits(64), self.pick(INTERESTING), r.getrandbits(64) >> r.randrange(64), -r.randrange(300) & (1 << 64) - 1])

    def lane(self):
        r = self.r
        k = r.randrange(6)
        if k == 0: return r.getrandbits(64)
        if k == 1: return self.pick(F64)
        if k == 2: return self.pick(F32) | self.pick(F32) << 32
        if k == 3: return struct.unpack("<Q", struct.pack("<ff", r.uniform(-100, 100), r.uniform(-1e10, 1e10)))[0]
        if k == 4: return struct.unpack("<Q", struct.pack("<d", r.uniform(-1e6, 1e6)))[0]
        return sum(self.pick([0, 1, 0x7f, 0x80, 0xff, r.randrange(256)]) << 8 * i for i in range(8))

    def state(self, scratch):
        out = struct.pack(f"<{SCRATCH // 8}Q", *(self.pick([self.lane, self.value])() for _ in range(SCRATCH // 8)))
        out += struct.pack("<32Q", *(self.lane() for _ in range(32)))
        regs = [self.value() for _ in OPERANDS] + [scratch + SCRATCH // 2, self.r.randrange(8)]
        return out + struct.pack("<16Q", *regs, 0x202 | self.r.getrandbits(12) & FLAGS & ~DF)


class Generator32(Generator):
    """Most cases are 64-bit ones translated. Those that do not exist are rejected by the assembler."""
    operands = [n for n in OPERANDS if n not in ("rbp", "rsi")]    # these two become addresses
    wide = [4]
    sizes = [1, 2, 4]
    REGISTERS = {"r8": "bx", "r9": "cx", "r10": "di", "r11": "bx", "r12": "cx", "r13": "di", "r14": "bp", "r15": "si"}
    BYTES = {"di": "dl", "si": "dl", "bp": "bl", "sp": "cl"}

    def register(self, m):
        name, size = m[0], "d"
        if m[1]:
            name, size = m[1], m[2] or "q"
            name = self.REGISTERS[name]
        elif m[3]: name = m[3]
        else: name, size = m[4], "b"
        if size == "b": return self.BYTES.get(name, name[0] + "l")
        return name if size == "w" else "e" + name

    def translate(self, text):
        text = re.sub(r"\b(r(?:8|9|1[0-5]))([bwd])?\b|\br([a-ds][xip]|[bd][pi])\b|\b([ds]i|[bs]p)l\b", self.register, text)
        text = re.sub(r"xmm(\d+)", lambda m: f"xmm{int(m[1]) % 8}", text)
        text = text.replace("[rip+", "[").replace("jrcxz", "jecxz").replace("popfq", "popfd").replace("pushfq", "pushfd")
        lines = text.split("\n")
        for k, l in enumerate(lines):
            if "xmm" not in l and l.split()[0][0] != "f" and "cmpxchg8b" not in l: lines[k] = l.replace("qword", "dword")
        return "\n".join(lines)

    def legacy(self):
        """Instructions and encodings that 64-bit mode does not have."""
        r = self.r
        s = self.pick([2, 4])
        n = reg(self.pick("rax rcx rdx rbx rdi"), s) if s == 2 else self.pick("eax ecx edx ebx edi")
        m = f"[ebp+{r.randrange(-100, 100)}]"
        segment = self.pick("es ds ss")
        return self.pick([
            (self.pick("daa das"), OF), (self.pick("aaa aas"), OF | SF | ZF | PF), (f"aam {r.randrange(1, 256)}", OF | AF | CF), (f"aad {r.randrange(256)}", OF | AF | CF),
            (self.pick("daa das"), OF), (self.pick("aaa aas"), OF | SF | ZF | PF), (f"add al, {r.randrange(256)}\n daa", OF), (f"sub al, {r.randrange(256)}\n das", OF),
            (self.pick(["pusha", "pushaw", "pusha\n popa", "pushaw\n popaw", "push edx\n push ecx\n push edx\n push ebx\n push eax\n push eax\n push edi\n push ecx\n popa"]), 0),
            (".byte 0xd6", 0), (f"{self.pick('inc dec')} {n}", 0), (f"arpl word ptr {m}, {self.pick('ax bx cx dx')}", 0), (f"arpl {self.pick('ax bx cx dx')}, {self.pick('ax bx cx dx')}", 0),
            (f"lea {n}, [{self.pick(['bx+si', 'bx+di', 'bp+si', 'bp+di', 'si', 'di', 'bp', 'bx'])}{r.randrange(-1 << 15, 1 << 15):+}]", 0),
            (f"mov {n}, {segment}", 0), (f"mov word ptr {m}, {segment}", 0), (f"push {segment}\n pop {self.pick('es ds')}\n mov eax, ds", 0),
            (f"push {self.pick('eax ecx')}\n push {segment}\n pop edx\n and edx, 0xffff", SF | ZF | PF | AF),
            (f"mov eax, ds\n mov es, ax\n mov ecx, es", 0), (f"mov word ptr [ebp+4], ds\n l{self.pick('es ds fs gs')} {self.pick('eax ecx ebx')}, [ebp]\n mov eax, ds\n mov es, ax\n mov ds, ax", 0),
            ("xor eax, eax\n into", AF), ("mov dword ptr [ebp], -5\n mov dword ptr [ebp+4], 9\n mov eax, 9\n bound eax, [ebp]", 0),
            ("mov cx, 3\n1: inc eax\n addr16 loop 1b", 0), ("mov ecx, 0x10000\n addr16 jcxz 1f\n not eax\n1:", 0),
            (f"mov al, byte ptr [scratch+{r.randrange(500)}]", 0), (f"mov dword ptr ds:[scratch+{r.randrange(500)}], eax", 0),
            (f"mov {n}, dword ptr [scratch+esi*{self.pick([1, 2, 4, 8])}]" if s == 4 else "nop", 0), (f"imul {n}, {n}, {r.randrange(-99, 99)}", SF | ZF | AF | PF),
            ("call 1f\n1: pop eax\n sub eax, 3", 0), (f"push {r.randrange(-1 << 15, 1 << 15)}\n popw ax\n popw cx", 0), ("fninit\n fld1\n fnstcw [ebp]\n fnstsw ax\n fninit", 0)])

    def state(self, scratch):
        data = super().state(scratch)
        regs = [self.value() & 0xffffffff for _ in range(5)] + [scratch + SCRATCH // 2, self.r.randrange(8)]
        return data[:SCRATCH + 128] + struct.pack("<8I", *regs, 0x202 | self.r.getrandbits(12) & FLAGS & ~DF)


def encodable(a, b):
    """High byte registers cannot be combined with operands that need REX."""
    high = {"ah", "bh", "ch", "dh"}
    plain = high | {"al", "bl", "cl", "dl"}
    return not ({a, b} & high) or (a in plain and b in plain)


def mnemonic(text):
    """What a case tests: the last instruction that is not part of a common ending."""
    lines = [l.strip() for l in text.split("\n")]
    if lines[0] == "fninit": return lines[4].removeprefix("1: ").split()[0]
    lines = [l for l in lines if not l.startswith("ldmxcsr")]
    return lines[-1].split()[0]


def fixup(line):
    """Replace a high byte register next to anything that needs REX."""
    words = line.replace(",", " ").split()
    for h in ("ah", "bh", "ch", "dh"):
        if h in words: line = line.replace(f" {h}", f" {h[0]}l")
    return line


class Layout:
    """Sizes and names that differ between the two modes."""
    def __init__(self, bits):
        self.bits = bits
        self.names = NAMES if bits == 64 else NAMES32
        self.word, self.vectors, self.letter = (8, 16, "Q") if bits == 64 else (4, 8, "I")
        self.registers = SCRATCH + 16 * self.vectors
        self.state = self.registers + self.word * (len(self.names) + 1)
        self.record = self.state + self.word

    def words(self, data):
        return struct.unpack(f"<{len(data[self.registers:]) // self.word}{self.letter}", data[self.registers:])


def build(directory, cases, layout):
    text = "\n".join(f" call load\n {c}\n call save" for c, _ in cases)
    harness = HARNESS if layout.bits == 64 else HARNESS32
    source = harness.format(cases=text, size=layout.record * len(cases), scratch=SCRATCH, names=",".join(layout.names), reversed=",".join(layout.names[::-1]))
    (directory / "t.s").write_text(source)
    r = subprocess.run(["as", f"--{layout.bits}", "-o", "t.o", "t.s"], cwd=directory, capture_output=True, text=True)
    if r.returncode:
        return r.stderr, source
    # Data at a fixed address lets the states contain the address of scratch memory.
    subprocess.run(["ld", "-m", "elf_x86_64" if layout.bits == 64 else "elf_i386", "-Tbss=0x10000000", "-z", "noexecstack", "-o", "t", "t.o"], cwd=directory, check=True)
    return None


def without_rejected(cases, errors, source):
    """Drop the cases that contain a line the assembler complained about."""
    owner, k = [], -1
    for line in source.split("\n"):
        k += line == " call load"
        owner.append(k)
    rejected = {owner[int(m[1]) - 1] for m in re.finditer(r"^t\.s:(\d+): Error", errors, re.M)}
    if not rejected or -1 in rejected: raise RuntimeError(errors)
    return [c for k, c in enumerate(cases) if k not in rejected]


def explain(case, state, native, ours, layout):
    lines = [f"{case[0]!r}"]
    for k in range(layout.vectors):
        a, b = (int.from_bytes(x[SCRATCH + 16 * k:SCRATCH + 16 * k + 16], "little") for x in (native, ours))
        if a != b: lines.append(f"  xmm{k}: native {a:032x}, ours {b:032x}")
    for name, a, b in zip(layout.names + ["flags", "stack pointer"], layout.words(native), layout.words(ours)):
        if a != b: lines.append(f"  {name}: native {a:x}, ours {b:x}")
    if native[:SCRATCH] != ours[:SCRATCH]:
        k = next(k for k in range(SCRATCH) if native[k] != ours[k])
        lines.append(f"  scratch memory at {k - SCRATCH // 2:+}: native {native[k:k + 16].hex()}, ours {ours[k:k + 16].hex()}")
    lines.append("  before: " + " ".join(f"{m}={v:x}" for m, v in zip(layout.names + ["flags"], layout.words(state))))
    if "fninit" in case[0]:
        lines.append("  before: memory " + " ".join(f"{k * 16 - SCRATCH // 2:+}:{state[k * 16:k * 16 + 16].hex()}" for k in range(SCRATCH // 16)))
    lines += [f"  before: xmm{k}={int.from_bytes(state[SCRATCH + 16 * k:SCRATCH + 16 * k + 16], 'little'):032x}"
              for k in range(layout.vectors) if f"xmm{k}" in case[0].replace(",", " ").split()]
    return "\n".join(lines)


def mask_flags(record, undefined, layout):
    at = layout.state - layout.word
    f = struct.unpack_from("<I", record, at)[0] & FLAGS & ~undefined
    return record[:at] + struct.pack("<I", f) + record[at + 4:]


def job(seed, count, only, bits):
    layout = Layout(bits)
    g = (Generator if bits == 64 else Generator32)(random.Random(seed))
    cases = []
    while len(cases) < count:
        text, undefined = g.r.choices([g.integer, g.vector, g.rounded, g.x87], [45, 35, 8, 12])[0]()
        if bits == 32:
            text, undefined = g.legacy() if g.r.random() < .2 else (g.translate(text), undefined)
        if only and only not in text.replace("\n", " ").split(): continue
        # Only the integer cases use high byte registers without regard for REX.
        lines = text.split("\n") if "fninit" not in text and bits == 64 else []
        if not lines:
            cases.append((text, undefined))
            continue
        cases.append(("\n".join(l if "," in l and l.count("h") and encodable(*[p.strip() for p in l.split(None, 1)[1].split(",")][:2])
                                or "," not in l else fixup(l) for l in lines), undefined))
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "states.bin").write_bytes(bytes(layout.state * count))
        if problems := build(d, cases, layout):
            # Some translated cases have no 32-bit form.
            if bits == 64: raise RuntimeError(problems[0])
            cases = without_rejected(cases, *problems)
            count = len(cases)
            (d / "states.bin").write_bytes(bytes(layout.state * count))
            if problems := build(d, cases, layout): raise RuntimeError(problems[0])
        nm = subprocess.run(["nm", "t"], cwd=d, capture_output=True, text=True, check=True).stdout
        scratch = next(int(l.split()[0], 16) for l in nm.splitlines() if l.endswith(" scratch"))
        states = [g.state(scratch) for _ in cases]
        (d / "states.bin").write_bytes(b"".join(states))
        build(d, cases, layout)
        native = subprocess.run([d / "t"], capture_output=True, timeout=60)
        ours = subprocess.run([RUN, d / "t"], capture_output=True, timeout=60)
    if native.returncode:
        return 0, [("native run failed", f"seed {seed}: status {native.returncode}")]
    if ours.returncode or len(ours.stdout) != layout.record * count:
        return 0, [("simulator failed", f"seed {seed}: {ours.stderr.decode()}")]
    failures = []
    for k, case in enumerate(cases):
        a, b = (mask_flags(x.stdout[k * layout.record:(k + 1) * layout.record], case[1], layout) for x in (native, ours))
        if a != b:
            failures.append((mnemonic(case[0]), explain(case, states[k], a, b, layout)))
    return count, failures


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bits", type=int, choices=[32, 64], default=64)
    p.add_argument("--cases", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--only", help="test a single mnemonic")
    a = p.parse_args()
    features = pathlib.Path("/proc/cpuinfo").read_text().split()
    if missing := [f for f in NEEDED.split() if f not in features]:
        sys.exit(f"this processor lacks {', '.join(missing)}")
    size, total = 1000, 0
    failures = collections.defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
        seeds = range(a.seed * 1_000_000, a.seed * 1_000_000 + max(1, a.cases // size))
        for count, result in pool.map(job, seeds, [size] * len(seeds), [a.only] * len(seeds), [a.bits] * len(seeds)):
            total += count
            for op, text in result: failures[op].append(text)
    for op, texts in sorted(failures.items(), key=lambda f: -len(f[1])):
        print(f"{op}: {len(texts)} failures, such as {texts[0]}")
    print(f"{total} cases, {sum(map(len, failures.values()))} failures")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
