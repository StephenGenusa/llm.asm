; native_suffix_draft.asm - Host shared-library test for suffix_draft.inc
bits 64
default rel

global t_suffix_reset
global t_suffix_propose
global t_suffix_hits
global t_suffix_toks

%include "suffix_draft.inc"

section .text
t_suffix_reset:
    jmp suffix_draft_reset

t_suffix_propose:
    jmp suffix_draft_propose

t_suffix_hits:
    mov rax,[suffix_hits]
    ret

t_suffix_toks:
    mov rax,[suffix_toks]
    ret
