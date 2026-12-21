# Reads lines from standard input and prints them in upper case, using SSE2.

        .bss
        .balign 16
buffer: .skip   256

        .section .rodata
        .balign 16
below:  .fill   16, 1, 'a' - 1
above:  .fill   16, 1, 'z' + 1
case:   .fill   16, 1, 0x20

        .text
        .globl  _start
_start:
        xor     edi, edi            # read(0, buffer, 256)
        lea     rsi, [rip+buffer]
        mov     edx, 256
        xor     eax, eax
        syscall
        test    rax, rax
        jle     done
        mov     rdx, rax            # length

        xor     ecx, ecx
upper:  movdqa  xmm0, [rsi+rcx]
        movdqa  xmm1, xmm0
        pcmpgtb xmm1, [rip+below]
        movdqa  xmm2, [rip+above]
        pcmpgtb xmm2, xmm0
        pand    xmm1, xmm2          # which bytes are lower case letters
        pand    xmm1, [rip+case]
        pxor    xmm0, xmm1
        movdqa  [rsi+rcx], xmm0
        add     ecx, 16
        cmp     ecx, edx
        jb      upper

        mov     edi, 1              # write(1, buffer, length)
        mov     eax, 1
        syscall
        jmp     _start

done:   xor     edi, edi
        mov     eax, 60
        syscall
