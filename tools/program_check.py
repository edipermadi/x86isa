#!/usr/bin/env python3
"""Run static C programs natively and on x86isa, and compare output and exit status.

The 32-bit programs bring their own runtime, as a 32-bit C library is rarely installed.
If the 32-bit dynamic loader is, which is a static program itself, it is run too.

usage: program_check.py [--jobs J]   (after cargo build --release)
Needs a C compiler and a static C library on an x86-64 Linux host.
"""
import argparse, concurrent.futures, os, pathlib, subprocess, sys, tempfile

RUN = pathlib.Path(__file__).resolve().parent.parent / "target/release/x86isa-run"
PROGRAMS = {
    "hello": 'int main(int c, char **v) { printf("hello %d %s\\n", c, v[1]); return 3; }',
    "printf": 'int main(void) { for (int i = -8; i < 9; i++) printf("%f %.3e %g %a %08x %lld|%-6s|\\n", i / 7.0, exp(i * 9.0), pow(10, i), i * 0.1, i, i * 1234567890123LL, "ab"); }',
    "math": """int main(void) { double s = 0; for (int i = 1; i < 3000; i++) { double x = i * 0.37;
        s += sin(x) * cos(x) + tan(x) + log(x) + atan2(x, 3) + sqrt(x) + cbrt(x) + fmod(1e6, x) + exp(-x) + sinf(x) + expf(-x) + floor(x) + rint(x);
        if (i % 100 == 0) printf("%.17g\\n", s); } }""",
    "heap": """static int cmp(const void *a, const void *b) { unsigned x = *(unsigned *)a, y = *(unsigned *)b; return x < y ? -1 : x > y; }
        int main(void) { unsigned n = 20000, seed = 1, *p = 0; for (unsigned i = 0; i < n; i++) { p = realloc(p, (i + 1) * 4); seed = seed * 1103515245 + 12345; p[i] = seed >> 3; }
        qsort(p, n, 4, cmp); unsigned long h = 0; for (unsigned i = 0; i < n; i++) h = h * 31 + p[i]; char *big = calloc(1, 5000000); big[4999999] = 7;
        printf("%lx %d\\n", h, big[4999999]); free(big); free(p); }""",
    "strings": """int main(void) { static char a[600], b[600]; unsigned long h = 5; for (int n = 0; n < 300; n += 7) for (int o = 0; o < 20; o += 3) {
        memset(a + o, 'a' + n % 26, n); a[o + n] = 0; strcpy(b + 3, a + o); strcat(b + 3, "xyz"); memmove(b + 9, b + 3, n);
        h = h * 33 + strlen(b + 3) + !!strstr(b + 3, "xyz") + (strchr(b + 3, 'x') != 0) + (memcmp(a + o, b + 3, n) > 0) + (strcmp(a + o, b + 3) < 0) + strspn(b + 3, "abc") + (memchr(b, 'z', 600) != 0); }
        printf("%lu %g %ld %s\\n", h, strtod("-12.5e-3x", 0), strtol("0x7fff", 0, 0), strerror(2)); }""",
    "input": 'int main(void) { char s[99]; int n, t = 0; while (fgets(s, 99, stdin)) if (sscanf(s, "%d", &n) == 1) t += n; printf("%d\\n", t); }',
    "jump": '#include <setjmp.h>\nint main(void) { jmp_buf b; volatile int n = 0; int r = setjmp(b); printf("%d\\n", r); if (n++ < 3) longjmp(b, n); return n; }',
    "integers": """typedef unsigned __int128 u128; int main(void) { u128 a = 1; unsigned long h = 0; for (int i = 1; i < 5000; i++) { a = a * 6364136223846793005u + i; long x = a >> 64;
        h ^= (unsigned long)(a % (i * 1000003ul)) + x / i + x % (i + 7) + __builtin_popcountl(x) + __builtin_clzl(x | 1) + __builtin_bswap64(x) + (x >> i % 64) + (short)x * (int)x + (unsigned long)(a / (x | 1)); }
        printf("%lx\\n", h); }""",
}
HEADERS = "".join(f"#include <{h}.h>\n" for h in "stdio stdlib string math".split())
# The last level lets the compiler use everything that is simulated, and vectorize.
LEVELS = [["-static", "-O0"], ["-static", "-O2"], ["-static", "-O3", "-march=x86-64-v2", "-mbmi", "-mbmi2", "-mlzcnt", "-mmovbe"], ["-O2", "-static-pie", "-fPIE"]]


RUNTIME32 = """
typedef unsigned u32; typedef unsigned long long u64;
static int sys(int n, int a, int b, int c) { int r; asm volatile("int $0x80" : "=a"(r) : "a"(n), "b"(a), "c"(b), "d"(c) : "memory"); return r; }
static void put(const char *s) { int n = 0; while (s[n]) n++; sys(4, 1, (int)s, n); }
static void hex(u64 v) { char b[18]; for (int i = 15; i >= 0; i--, v >>= 4) b[i] = "0123456789abcdef"[v & 15]; b[16] = '\\n'; b[17] = 0; put(b); }
static int ones(u32 x) { int n = 0; for (; x; x &= x - 1) n++; return n; }
int run(int argc, char **argv);
__attribute__((used)) static void start(int *sp) { sys(1, run(sp[0], (char **)(sp + 1)), 0, 0); }
asm(".globl _start\\n_start: xor %ebp,%ebp\\n mov %esp,%eax\\n and $-16,%esp\\n sub $12,%esp\\n push %eax\\n call start");
"""
PROGRAMS32 = {
    "arguments": 'int run(int c, char **v) { hex(c); put(v[1]); return 5; }',
    "input": "int run(int c, char **v) { char b[64]; int n, t = 0; while ((n = sys(3, 0, (int)b, 64)) > 0) for (int i = 0; i < n; i++) t = t * 31 + b[i]; hex((u32)t); return 0; }",
    "integers": """int run(int c, char **v) { u64 a = 1, h = 0; for (u32 i = 1; i < 20000; i++) { a = a * 6364136223846793005ull + i; u32 x = a >> 32; int y = a;
        h ^= a << (i & 63) ^ (long long)a >> (i & 31); h += (u64)x * i + x / i + y % (int)i + (short)y * (signed char)x + ones(x) + __builtin_clz(x | 1) + __builtin_bswap32(x) + (y > (int)x); }
        hex(h); return 0; }""",
    "floats": """int run(int c, char **v) { double d = 0; float f = 1; long double l = 1; for (int i = 1; i < 5000; i++) { d += __builtin_sqrt(i) / (i + 0.5); f = f * 1.01f - (float)d / i; l = l * 1.0001L + d - (long long)(d * 3);
        if (f > 1e6f || f < -1e6f) f = i; } union { double d; u64 u; } a = {d}, b = {f}, e = {(double)l}; hex(a.u); hex(b.u); hex(e.u); return 0; }""",
    "structures": """struct node { struct node *next; short key; char tag[5]; }; static struct node pool[600];
        static u32 sum(struct node *n) { return n ? n->key + 3 * sum(n->next) + n->tag[2] : 7; }
        int run(int c, char **v) { struct node *h = 0; u32 s = 9; for (int i = 0; i < 600; i++) { struct node *n = &pool[i], **p = &h; s = s * 1103515245 + 12345; n->key = s >> 16; for (int k = 0; k < 5; k++) n->tag[k] = s >> k;
        while (*p && (*p)->key < n->key) p = &(*p)->next; n->next = *p; *p = n; } hex(sum(h)); hex(h->key); return 0; }""",
    "tls": """int run(int c, char **v) { static int area[8] = {11, 22, 33}; u32 d[4]; d[0] = -1; d[1] = (u32)area; d[2] = 0xfffff; d[3] = 0x51; if (sys(243, (int)d, 0, 0)) return 1; int r;
        asm volatile("mov %w1, %%gs\\n mov %%gs:8, %0" : "=r"(r) : "r"(d[0] * 8 + 3)); hex(r); int *m = (int *)sys(45, 0, 0, 0); sys(45, (int)m + 8192, 0, 0); m[1000] = 77; hex(m[1000]); return d[0] == 12 ? 0 : 2; }""",
}
LEVELS32 = [["-O0", "-march=i686"], ["-O2", "-march=i686"], ["-O3", "-march=x86-64-v2", "-mfpmath=sse", "-mbmi", "-mbmi2"], ["-Os", "-march=i686", "-static-pie", "-fPIE"]]
LOADER32 = "/lib/ld-linux.so.2"


def compare(title, *command):
    run = lambda *prefix: subprocess.run([*prefix, *command], input=b"12\n-5\nx\n100", capture_output=True, timeout=50, env={})
    native, ours = run(), run(RUN)
    good = (native.stdout, native.returncode) == (ours.stdout, ours.returncode)
    return good, f"{title}: " + ("same" if good else
        f"DIFFERENT\n  native {native.returncode} {native.stdout[-300:]}\n  ours   {ours.returncode} {ours.stdout[-300:]} {ours.stderr.decode()}")


def check32(directory, name, level):
    exe = f"{directory}/{name}{level}-32"
    source = pathlib.Path(exe + ".c")
    source.write_text(RUNTIME32 + PROGRAMS32[name])
    link = [] if "-static-pie" in LEVELS32[level] else ["-static"]
    subprocess.run(["cc", "-m32", "-w", "-nostdlib", "-ffreestanding", "-fno-math-errno", "-fno-stack-protector", "-fno-tree-loop-distribute-patterns",
                    *link, *LEVELS32[level], "-o", exe, source], check=True)
    return compare(f"32-bit {name} {' '.join(LEVELS32[level])}", exe, "argument")


def check(directory, name, level):
    exe = f"{directory}/{name}{level}"
    source = pathlib.Path(exe + ".c")
    source.write_text(HEADERS + PROGRAMS[name])
    subprocess.run(["cc", "-w", *LEVELS[level], "-o", exe, source, "-lm"], check=True)
    return compare(f"{name} {' '.join(LEVELS[level])}", exe, "argument")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d, concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        futures = [pool.submit(check, d, n, k) for n in PROGRAMS for k in range(len(LEVELS))]
        futures += [pool.submit(check32, d, n, k) for n in PROGRAMS32 for k in range(len(LEVELS32))]
        if pathlib.Path(LOADER32).exists():
            futures += [pool.submit(compare, f"{LOADER32} {o}", LOADER32, o) for o in ("--version", "--help")]
        results = [f.result() for f in futures]
    print("\n".join(text for _, text in results))
    sys.exit(not all(good for good, _ in results))


if __name__ == "__main__":
    main()
