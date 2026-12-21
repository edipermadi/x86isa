# A 32-bit program. The .code32 directive selects 32-bit mode.
# Prints a number with packed decimal arithmetic, which 64-bit mode does not have.

        .code32
        .data
text:   .ascii  "2 to the 20th is "
digits: .ascii  "00000000\n"
        .equ    length, . - text
bcd:    .skip   4

        .text
        .globl  _start
_start:
        mov     byte ptr [bcd], 1
        mov     ecx, 20
double: xor     esi, esi            # bcd += bcd, two digits at a time
        push    ecx
        mov     ecx, 4
        clc
1:      mov     al, [bcd+esi]
        adc     al, al
        daa
        mov     [bcd+esi], al
        inc     esi                 # leaves the carry alone
        loop    1b
        pop     ecx
        loop    double

        mov     edi, offset digits
        mov     esi, 3
2:      mov     al, [bcd+esi]
        aam     16                  # split into two digits
        add     ax, 0x3030
        xchg    al, ah
        stosw
        dec     esi
        jns     2b

        mov     eax, 4              # write(1, text, length)
        mov     ebx, 1
        mov     ecx, offset text
        mov     edx, length
        int     0x80
        mov     eax, 1              # exit(0)
        xor     ebx, ebx
        int     0x80
