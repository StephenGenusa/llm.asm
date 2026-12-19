; tests/native_rtc.asm - drivers/usb_storage/rtc.inc as a Linux shared library.
; tests/test_rtc.py loads it. Enforces PIC safety (above 4 GiB, like UEFI).

default rel
bits 64

section .text

global t_reset, t_is_leap, t_days_in_month, t_efi_to_sec, t_efi_valid
global t_sec_to_dos, t_init_from_efi, t_stamp_at, t_sync_fat_stamp
global t_get_fat_stamp, t_set_fat_stamp, t_get_valid, t_get_boot_sec
global t_set_tsc_state, t_sync_preserves_regs, t_guard_ptr
global t_sec_to_ymd, t_sec_to_hms, t_now_ymd, t_now_hms

%include "drivers/usb_storage/rtc.inc"

t_reset:
    xor eax,eax
    mov [fat_stamp],eax
    mov [net_tsc_per_ms],rax
    mov [rtc_boot_sec],rax
    mov [rtc_boot_tsc],rax
    mov byte [rtc_valid],0
    mov qword [rtc_efi_time],rax
    mov qword [rtc_efi_time+8],rax
    ret

t_is_leap:              jmp rtc_is_leap
t_days_in_month:        jmp rtc_days_in_month

t_efi_to_sec:
    call rtc_efi_to_sec
    mov [last_valid],edx
    ret

t_efi_valid:
    mov eax,[last_valid]
    ret

t_sec_to_dos:           jmp rtc_sec_to_dos
t_init_from_efi:        jmp rtc_init_from_efi
t_stamp_at:             jmp rtc_stamp_at
t_sync_fat_stamp:       jmp rtc_sync_fat_stamp

t_sec_to_ymd:
    call rtc_sec_to_ymd_hms
    ret
t_sec_to_hms:
    call rtc_sec_to_ymd_hms
    mov eax,edx
    ret
t_now_ymd:              jmp rtc_now_ymd
t_now_hms:              jmp rtc_now_hms

t_get_fat_stamp:        mov eax,[fat_stamp]
                        ret
t_set_fat_stamp:        mov [fat_stamp],edi
                        ret
t_get_valid:            movzx eax,byte [rtc_valid]
                        ret
t_get_boot_sec:         mov rax,[rtc_boot_sec]
                        ret

t_set_tsc_state:
    ; (rdi = boot_tsc, rsi = tsc_per_ms)
    mov [rtc_boot_tsc],rdi
    mov [net_tsc_per_ms],rsi
    ret

; Verify rtc_sync_fat_stamp preserves rdi, rdx, rsi, rcx, r8-r11 and callee-saved regs!
; Returns 1 if all preserved, 0 if any register clobbered.
t_sync_preserves_regs:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax,0x1111111111111111
    mov rcx,0x2222222222222222
    mov rdx,0x3333333333333333
    mov rsi,0x4444444444444444
    mov rdi,0x5555555555555555
    mov r8, 0x6666666666666666
    mov r9, 0x7777777777777777
    mov r10,0x8888888888888888
    mov r11,0x9999999999999999
    mov rbx,0xaaaaaaaaaaaaaaaa
    mov r12,0xbbbbbbbbbbbbbbbb
    mov r13,0xcccccccccccccccc
    mov r14,0xdddddddddddddddd
    mov r15,0xeeeeeeeeeeeeeeee
    call rtc_sync_fat_stamp
    mov rbp,0x1111111111111111
    cmp rax,rbp
    jne .bad
    mov rbp,0x2222222222222222
    cmp rcx,rbp
    jne .bad
    mov rbp,0x3333333333333333
    cmp rdx,rbp
    jne .bad
    mov rbp,0x4444444444444444
    cmp rsi,rbp
    jne .bad
    mov rbp,0x5555555555555555
    cmp rdi,rbp
    jne .bad
    mov rbp,0x6666666666666666
    cmp r8,rbp
    jne .bad
    mov rbp,0x7777777777777777
    cmp r9,rbp
    jne .bad
    mov rbp,0x8888888888888888
    cmp r10,rbp
    jne .bad
    mov rbp,0x9999999999999999
    cmp r11,rbp
    jne .bad
    mov rbp,0xaaaaaaaaaaaaaaaa
    cmp rbx,rbp
    jne .bad
    mov rbp,0xbbbbbbbbbbbbbbbb
    cmp r12,rbp
    jne .bad
    mov rbp,0xcccccccccccccccc
    cmp r13,rbp
    jne .bad
    mov rbp,0xdddddddddddddddd
    cmp r14,rbp
    jne .bad
    mov rbp,0xeeeeeeeeeeeeeeee
    cmp r15,rbp
    jne .bad
    mov eax,1
    jmp .out
.bad:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

t_guard_ptr:
    lea rax,[guard_0]
    test edi,edi
    jz .ret
    lea rax,[guard_1]
.ret:
    ret

section .bss
alignb 8
last_valid:         resd 1
fat_stamp:          resd 1
net_tsc_per_ms:     resq 1
guard_0:            resb 64
%include "drivers/usb_storage/rtc_state.inc"
guard_1:            resb 64
