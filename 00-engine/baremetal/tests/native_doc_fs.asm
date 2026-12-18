; tests/native_doc_fs.asm - os/doc_fs.inc as a Linux shared library.
; tests/test_doc_fs.py loads it. A shared library takes no absolute address,
; like the EFI image above 4 GiB.

default rel
bits 64

section .text

global t_doc_init, t_doc_find, t_doc_write, t_doc_err, t_doc_meta, t_doc_text, t_doc_guard, t_doc_delete, t_doc_rename, t_doc_name_ok

%include "os/doc_fs.inc"

t_doc_init:
    mov rax,-1                          ; it must not count on what a register held
    mov rcx,-1
    jmp doc_fs_init

t_doc_find:                             ; (name, length) -> slot or -1
    jmp doc_fs_find

t_doc_write:                            ; (name, length, text, length) -> slot or -1
    push rbx
    lea rbx,[g_none]
    mov [g_err],rbx
    call doc_fs_write
    cmp eax,0
    jge .out
    mov [g_err],rsi
.out:
    pop rbx
    ret

t_doc_err:                              ; -> the sentence of the last refusal ("" after a write that worked)
    mov rax,[g_err]
    ret

t_doc_rename:                           ; (slot, name, length)
    mov ecx,edx
    mov rdx,-1
    jmp doc_fs_rename

t_doc_name_ok:                          ; (name, length) -> 1 or 0
    mov rax,-1
    jmp doc_fs_name_ok

t_doc_delete:                           ; (slot)
    jmp doc_fs_delete

t_doc_meta:                             ; (slot)
    jmp doc_meta_ptr

t_doc_text:                             ; (slot)
    jmp doc_text_ptr

t_doc_guard:                            ; (0 before the texts, 1 after) -> 64 bytes that must stay zero
    lea rax,[g_before]
    test edi,edi
    jz .out
    lea rax,[g_after]
.out:
    ret

section .data
g_none: db 0

section .bss
g_err:      resq 1
doc_meta:   resb DOC_MAX_SLOTS * DOC_META_SZ
g_before:   resb 64
doc_pool:   resb DOC_MAX_SLOTS * DOC_TEXT_CAP
g_after:    resb 64
