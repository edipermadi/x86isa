#!/usr/bin/env python3
"""Compare the decoder and disassembler with GNU objdump on real machine code.

The .text section of each file, by default some system libraries, is disassembled as a
raw binary by both. Instruction boundaries and normalized text must agree. Random
bytes can be added with --random to exercise rare encodings.

usage: disasm_check.py [--bits 32] [--show N] [--random BYTES] [--seed S] [FILE...]   (after cargo build --release)
"""
import argparse, collections, concurrent.futures, os, pathlib, random, re, subprocess, sys, tempfile

RUN = pathlib.Path(__file__).resolve().parent.parent / "target/release/x86isa-run"
LIBRARIES = ["/lib/x86_64-linux-gnu/libc.so.6", "/lib/x86_64-linux-gnu/libm.so.6",
             "/lib/x86_64-linux-gnu/libcrypto.so.3", "/lib/x86_64-linux-gnu/libstdc++.so.6"]
STRING = {"byte": "b", "word": "w", "dword": "d", "qword": "q"}
CHUNK = 256 << 10
LIBRARIES32 = ["/lib/i386-linux-gnu/libc.so.6", "/lib32/libc.so.6", "/lib/i386-linux-gnu/libm.so.6", "/lib/i386-linux-gnu/libcrypto.so.3",
               "/lib/i386-linux-gnu/libstdc++.so.6"]
PREDICATES = "eq lt le unord neq nlt nle ord".split()


def objdump_text(t):
    """Reduce objdump's text to the conventions of our disassembler."""
    t = re.sub(r"\s*(#.*|<.*>)$", "", t.lower())
    t = re.sub(r"\s+", " ", t).strip()
    # Prefixes that have no effect here.
    t = re.sub(r"\b(cs|ds|es|ss|data16|bnd|notrack|repz(?= ret)|repz(?= \w+ .*xmm)|rex(\.\w+)?) (?=\w)", "", t)
    t = re.sub(r"\b[cde]s:(?=\[|0x)", "", t)
    m = re.match(r"((?:rep|repz|repnz) )?(movs|cmps|stos|lods|scas) (.*)", t)
    if m and "xmm" not in t:
        prefix = {"repz ": "repe ", "repnz ": "repne "}.get(m[1], m[1] or "")
        width = re.search(r"(byte|word|dword|qword) ptr", m[3])[1]
        return prefix + m[2] + STRING[width]
    t = re.sub(r"\+0x0\]", "]", t)
    t = t.replace("+eiz*1", "").replace("fword ptr ", "")
    t = re.sub(r"(ptr |, ?|^\w+ )((?:[fg]s:)?)(0x[0-9a-f]+)(?=,|$)",
               lambda m: f"{m[1]}{m[2]}[{m[3]}]" if "ptr" in m[1] or m[2] else m[0], t)
    m = re.match(r"cmp(%s)([ps][sd]) (.*)" % "|".join(PREDICATES), t)
    if m:
        t = f"cmp{m[2]} {m[3]},{PREDICATES.index(m[1]):#x}"
    m = re.match(r"pclmul(l|h)q(l|h)qdq (.*)", t)
    if m:
        t = f"pclmulqdq {m[3]},{(m[1] == 'h') + 16 * (m[2] == 'h'):#x}"
    t = re.sub(r"^((?:shl|shr|sar|rol|ror|rcl|rcr) .*,)1$", r"\g<1>0x1", t)
    t = re.sub(r"\[(rip|eip)\+0x(f{8}[0-9a-f]{8})\]",
               lambda m: f"[{m[1]}-{(1 << 4 * len(m[2])) - int(m[2], 16):#x}]", t)
    t = re.sub(r"^((?:rep[nz]+|[fg]s) )(?!movs|cmps|stos|lods|scas)", "", t)
    t = re.sub(r"^movabs ((?:[^,]*,)?)((?:[fg]s:)?)\[(0x\w+)\]", r"movabs \1\2\3", t)
    t = re.sub(r"^(lea \w+,)(0x\w+)$", r"\1[\2]", t)
    t = re.sub(r"^addr32 ", "", t)
    t = re.sub(r"^xlat .*", "xlat", t)
    t = re.sub(r"^(in|out)s? .*", r"\1", t)
    t = re.sub(r"st\(0\)", "st", t)
    return t.replace(", ", ",")


def disassemble(path, bits):
    out = subprocess.run(["objdump", "-D", "-b", "binary", "-m", "i386:x86-64" if bits == 64 else "i386", "-M", "intel", "-w",
                          "--insn-width=16", "--adjust-vma=0x400000", path], capture_output=True, text=True, check=True).stdout
    theirs = {}
    for line in out.splitlines():
        p = line.split("\t")
        if len(p) >= 2 and p[0].endswith(":"):
            theirs[int(p[0][:-1], 16)] = (p[1].strip(), p[2] if len(p) > 2 else "(bad)")
    ours = {}
    for line in subprocess.run([RUN, "--list", *(["--32"] if bits == 32 else []), path], capture_output=True, text=True, check=True).stdout.splitlines():
        m = re.match(r"\s*([0-9a-f]+)  ((?:[0-9a-f]{2} ?)+) +(.*)", line)
        ours[int(m[1], 16)] = (m[2].strip(), m[3])
    return theirs, ours


def compare(path, bits):
    """Counts of identical and unsupported instructions, and the differences by mnemonic."""
    theirs, ours = disassemble(path, bits)
    same = unsupported = 0
    bad = []
    end = max(theirs)
    for addr, (code, text) in theirs.items():
        if addr not in ours:
            continue                            # reported where the two diverged
        if addr + 15 > end:
            continue                            # possibly cut off by the end of the chunk
        mine_code, mine = ours[addr]
        want = objdump_text(text)
        mine = mine.replace("st(0)", "st")
        # The opcodes for MOV with an absolute address have a notation of their own.
        if re.match(r"((2e|36|3e|26|64|65|66) )*a[0-3] ", code) and "rep" not in want:
            want, mine = (re.sub(r"\w+ ptr |[\[\]]", "", t) for t in (want, mine))
        if mine == "<unsupported>" and mine_code == code:
            unsupported += 1
        elif mine == "fwait":                   # objdump joins it with the next instruction
            same += 1
        elif (mine == "<bad>" and "(bad)" in want) or (mine_code == code and mine.replace(", ", ",") == want):
            same += 1
        else:
            bad.append((want.split(" ")[0], f"{addr:x}: {code}: objdump '{want}', ours '{mine}' ({mine_code})"))
    return same, unsupported, bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bits", type=int, choices=[32, 64], default=64)
    p.add_argument("--show", type=int, default=20)
    p.add_argument("--random", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("files", nargs="*")
    a = p.parse_args()
    files = a.files or [f for f in (LIBRARIES if a.bits == 64 else LIBRARIES32) if pathlib.Path(f).exists()]
    failed = False
    with tempfile.TemporaryDirectory() as d, concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
        corpora = []
        for k, f in enumerate(files):
            subprocess.run(["objcopy", "-O", "binary", "-j", ".text", f, f"{d}/text"], check=True)
            corpora.append((f, pathlib.Path(f"{d}/text").read_bytes()))
        if a.random:
            corpora.append(("random bytes", random.Random(a.seed).randbytes(a.random)))
        jobs = []
        for name, data in corpora:
            # Both sides see the same chunks, so cutting an instruction in two is harmless.
            chunks = [data[k:k + CHUNK] for k in range(0, len(data), CHUNK)]
            paths = []
            for chunk in chunks:
                paths.append(f"{d}/{len(jobs)}-{len(paths)}.bin")
                pathlib.Path(paths[-1]).write_bytes(chunk)
            jobs.append((name, [pool.submit(compare, path, a.bits) for path in paths]))
        for name, futures in jobs:
            results = [f.result() for f in futures]
            bad = collections.defaultdict(list)
            for key, line in (b for r in results for b in r[2]):
                bad[key].append(line)
            n = sum(map(len, bad.values()))
            print(f"{name}: {sum(r[0] for r in results)} identical, {sum(r[1] for r in results)} unsupported, {n} different")
            for lines in sorted(bad.values(), key=len, reverse=True)[:a.show]:
                print(f"  {len(lines):6} {lines[0]}")
            failed |= n != 0 and name != "random bytes"
    sys.exit(failed)


if __name__ == "__main__":
    main()
