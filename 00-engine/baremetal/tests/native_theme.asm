; tests/native_theme.asm - os/theme.inc as a Linux shared library (tests/test_theme.py).
default rel
bits 64

section .text
global t_theme_init, t_parse_color, t_parse_ok

%include "os/theme.inc"

t_theme_init:
    jmp os_theme_init

t_parse_color:
    ; (rdi=ptr, esi=len) -> eax=rgb, stores edx=ok in last_ok
    call os_theme_parse_color
    mov [last_ok],edx
    ret

t_parse_ok:
    mov eax,[last_ok]
    ret

section .rodata
%define GPU_CARD 'TestGPU'
%define FAM_QWEN_CHATML 0
%define FAM_LLAMA3      1
%define FAM_GEMMA       2
%define FAM_DEEPSEEK    3
%define FAM_QWEN4       4
%define FAM_MUSE        5
%define CF_FLAG_IM_TOKS 1
%define CF_FLAG_THINK   2
%define CF_FLAG_QWEN4   4
%define CF_FLAG_MUSE    8
%include "os/os_data.inc"

section .bss
os_theme:   resb 96
last_ok:    resd 1
