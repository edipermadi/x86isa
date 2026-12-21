# Prints the first 20 Fibonacci numbers.
# Intel syntax; use .att_syntax to switch.

        .data
        .balign 16
buffer: .skip   24
buffer_end:

        .text
        .globl  _start
_start:
        xor     ebx, ebx            # a = 0
        mov     r12d, 1             # b = 1
        mov     r13d, 20            # numbers left
next:   mov     rdi, rbx
        call    print
        lea     rax, [rbx+r12]      # a, b = b, a + b
        mov     rbx, r12
        mov     r12, rax
        dec     r13d
        jnz     next

        xor     edi, edi            # exit(0)
        mov     eax, 60
        syscall

# Print RDI in decimal, followed by a newline.
print:  lea     rsi, [rip+buffer_end-1]
        mov     byte ptr [rsi], '\n'
        mov     rax, rdi
        mov     ecx, 10
digit:  xor     edx, edx
        div     rcx
        add     dl, '0'
        dec     rsi
        mov     [rsi], dl
        test    rax, rax
        jnz     digit

        lea     rdx, [rip+buffer_end]
        sub     rdx, rsi            # length
        mov     edi, 1              # write(1, rsi, rdx)
        mov     eax, 1
        syscall
        ret
