; tests/native_lib_fs.asm - os/lib_fs.inc as a Linux shared library.
; tests/test_lib_fs.py loads it. A shared library takes no absolute address,
; like the EFI image above 4 GiB.

default rel
bits 64

section .text

global t_lib_init, t_lib_find, t_lib_write, t_lib_err, t_lib_meta, t_lib_src
global t_lib_guard, t_lib_delete, t_lib_name_ok, t_lib_extract_api, t_lib_resolve

%include "os/lib_fs.inc"

t_lib_init:
    mov rax,-1
    mov rcx,-1
    jmp lib_fs_init

t_lib_find:                             ; (name, length) -> slot or -1
    jmp lib_fs_find

t_lib_write:                            ; (name, length, src, length) -> slot or -1
    push rbx
    lea rbx,[g_none]
    mov [g_err],rbx
    call lib_fs_write
    cmp eax,0
    jge .out
    mov [g_err],rsi
.out:
    pop rbx
    ret

t_lib_err:                              ; -> last refusal string ("" after success)
    mov rax,[g_err]
    ret

t_lib_name_ok:                          ; (name, length) -> 1 or 0
    mov rax,-1
    jmp lib_fs_name_ok

t_lib_delete:                           ; (slot)
    jmp lib_fs_delete

t_lib_meta:                             ; (slot)
    jmp lib_meta_ptr

t_lib_src:                              ; (slot)
    jmp lib_src_ptr

t_lib_extract_api:                      ; (src, src_len, out_buf, out_cap) -> bytes_written
    jmp lib_fs_extract_api

; t_lib_resolve(rdi=name, esi=len, rdx=out_len_u32_ptr, rcx=out_slot_u32_ptr) -> src_ptr or 0
t_lib_resolve:
    push r12
    push r13
    mov r12,rdx
    mov r13,rcx
    call tc_resolve_include
    test r12,r12
    jz .no_len
    mov [r12],edx
.no_len:
    test r13,r13
    jz .no_slot
    mov [r13],ecx
.no_slot:
    pop r13
    pop r12
    ret

t_lib_guard:                            ; (0 before pool, 1 after pool, 2 before meta, 3 after meta) -> 64B guard
    lea rax,[g_before]
    cmp edi,0
    je .out
    lea rax,[g_after]
    cmp edi,1
    je .out
    lea rax,[g_meta_before]
    cmp edi,2
    je .out
    lea rax,[g_meta_after]
.out:
    ret

section .data
g_none: db 0

section .bss
g_err:          resq 1
g_meta_before:  resb 64
lib_meta:       resb LIB_MAX_SLOTS * LIB_META_SZ
g_meta_after:   resb 64
g_before:       resb 64
lib_src_pool:   resb LIB_MAX_SLOTS * LIB_SRC_CAP
g_after:        resb 64
