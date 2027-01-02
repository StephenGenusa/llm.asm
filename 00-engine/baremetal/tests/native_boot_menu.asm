; tests/native_boot_menu.asm - drivers/nvidia_ga10x/q35_menu.inc as a Linux shared library (tests/test_boot_menu.py).
default rel
bits 64

section .text
global t_menu_reset, t_menu_set_sb, t_menu_push_key, t_menu_run
global t_menu_out_ptr, t_menu_out_len, t_menu_stalls, t_menu_sb_ptr

%macro boot_call 1
    mov rax,[bs]
    mov rax,[rax+%1]
    call efi_call
%endmacro

%macro say 1
    lea rdi,[rel %1]
    call puts
%endmacro

; Mock efi_call: translate SysV -> MS-x64 ABI just like loader.asm
efi_call:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,48
    mov [rsp+32],r8
    mov [rsp+40],r9
    mov r9,rcx
    mov r8,rdx
    mov rdx,rsi
    mov rcx,rdi
    call rax
    leave
    ret

; Capture console output into out_buf
emit:
    push rax
    push rcx
    push rdx
    mov ecx,[out_len]
    cmp ecx,16380
    jae .full
    lea rdx,[out_buf]
    mov [rdx+rcx],al
    inc ecx
    mov [out_len],ecx
    mov byte [rdx+rcx],0
.full:
    pop rdx
    pop rcx
    pop rax
    ret

puts:
    push rdi
    push rax
.lp:
    movzx eax,byte [rdi]
    test al,al
    jz .done
    call emit
    inc rdi
    jmp .lp
.done:
    pop rax
    pop rdi
    ret

nl:
    push rax
    mov al,13
    call emit
    mov al,10
    call emit
    pop rax
    ret

; Mock ConIn->Reset(rcx=This, rdx=ExtendedVerification) -> 0
mock_conin_reset:
    xor eax,eax
    ret

; Mock ConIn->ReadKeyStroke(rcx=This, rdx=EFI_INPUT_KEY*) -> 0 or EFI_NOT_READY
; MS-x64 ABI: rcx=This, rdx=key_out
mock_conin_read:
    mov eax,[key_head]
    cmp eax,[key_tail]
    jae .not_ready
    lea r8,[key_queue]
    mov r9d,[r8+rax*4]              ; low16=ScanCode, high16=UnicodeChar
    inc eax
    mov [key_head],eax
    mov [rdx],r9d
    xor eax,eax
    ret
.not_ready:
    mov rax,0x8000000000000006      ; EFI_NOT_READY
    ret

; Mock BS->Stall(rcx=microseconds) -> 0 (also guards against infinite loop in tests)
mock_stall:
    mov eax,[stall_cnt]
    inc eax
    mov [stall_cnt],eax
    cmp eax,2000
    jb .ok
    ; Safety valve if test forgets to feed a terminating key after pausing countdown
    mov eax,[key_tail]
    cmp eax,255
    jae .ok
    lea r8,[key_queue]
    mov dword [r8+rax*4],(13 << 16) ; inject Enter
    inc eax
    mov [key_tail],eax
.ok:
    xor eax,eax
    ret

; Production boot menu under test!
%include "drivers/nvidia_ga10x/q35_menu.inc"

; --- Test API ---
t_menu_reset:
    mov dword [out_len],0
    mov byte [out_buf],0
    mov dword [key_head],0
    mov dword [key_tail],0
    mov dword [stall_cnt],0
    mov byte [serial_present],0
    ; Wire system_table -> ConIn mock, bs -> Stall mock
    lea rax,[mock_st]
    mov [system_table],rax
    lea rdx,[mock_conin]
    mov [rax+48],rdx
    lea rcx,[mock_conin_reset]
    mov [rdx+0],rcx
    lea rcx,[mock_conin_read]
    mov [rdx+8],rcx
    lea rax,[mock_bs]
    mov [bs],rax
    lea rcx,[mock_stall]
    mov [rax+248],rcx
    ; Zero superblock buffer
    lea rdi,[q35_sb_buf]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    ret

; t_menu_set_sb(rdi=src, esi=len)
t_menu_set_sb:
    mov ecx,esi
    cmp ecx,4096
    jbe .ok
    mov ecx,4096
.ok:
    mov rsi,rdi
    lea rdi,[q35_sb_buf]
    rep movsb
    ret

; t_menu_push_key(edi=scan_code, esi=unicode_char)
t_menu_push_key:
    mov eax,[key_tail]
    cmp eax,255
    jae .full
    shl esi,16
    and edi,0xffff
    or esi,edi
    lea rdx,[key_queue]
    mov [rdx+rax*4],esi
    inc eax
    mov [key_tail],eax
.full:
    ret

; t_menu_run() -> rax = byte offset of returned rcx inside q35_sb_buf
t_menu_run:
    call q35_pick_model
    lea rax,[q35_sb_buf]
    sub rcx,rax
    mov rax,rcx
    ret

t_menu_out_ptr:
    lea rax,[out_buf]
    ret

t_menu_out_len:
    mov eax,[out_len]
    ret

t_menu_stalls:
    mov eax,[stall_cnt]
    ret

t_menu_sb_ptr:
    lea rax,[q35_sb_buf]
    ret

%ifndef Q35_MENU_SELF_CONTAINED
section .rodata
k_q35_menu_head: db `\r\nModels on this drive:\r\n`,0
k_q35_menu_ask:  db `Press a number to choose. Enter or no key for 10 seconds starts 1.\r\n`,0
k_q35_menu_go:   db `Starting `,0
%endif

section .bss
alignb 4096
q35_sb_buf:     resb 4096
q35_menu_key:   resq 1
system_table:   resq 1
bs:             resq 1
serial_present: resb 1
alignb 8
mock_st:        resb 128
mock_conin:     resb 32
mock_bs:        resb 320
key_queue:      resd 256
key_head:       resd 1
key_tail:       resd 1
stall_cnt:      resd 1
out_len:        resd 1
out_buf:        resb 16384
