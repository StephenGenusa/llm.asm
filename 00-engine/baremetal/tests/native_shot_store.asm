; tests/native_shot_store.asm - os/shot_store.inc as a Linux shared library
; over the real FAT driver and disk of tests/native_fat.asm (tests/test_shot_store.py).

%include "tests/native_fat.asm"

section .text

global t_shot_set_fb, t_shot_save_next, t_shot_fname, t_shot_err_text
global t_shot_set_fat_ok

%include "os/shot_store.inc"

; t_shot_set_fb(rdi=fb_ptr, esi=w, edx=h, ecx=stride, r8d=pixel_format, r9=fb_size)
; Also allows setting bitmasks via t_shot_set_masks.
t_shot_set_fb:
    mov [fb],rdi
    mov [width],esi
    mov [height],edx
    mov [stride],ecx
    mov [pixel_format],r8d
    mov [fb_size],r9
    ret

global t_shot_set_masks
t_shot_set_masks:
    mov [masks],edi
    mov [masks+4],esi
    mov [masks+8],edx
    ret

t_shot_set_fat_ok:
    mov [fat_ok],dil
    ret

t_shot_save_next:
    jmp shot_save_next

t_shot_fname:
    lea rax,[shot_store_fname]
    ret

t_shot_err_text:
    call shot_err_text
    mov rax,rsi
    ret

section .bss
alignb 8
fb:             resq 1
fb_size:        resq 1
width:          resd 1
height:         resd 1
stride:         resd 1
pixel_format:   resd 1
masks:          resd 4

%include "os/shot_store_state.inc"
