; ============================================================================
; suffix_draft.inc - Pure x86-64 NASM CPU SuffixDrafter (6-gram + O(1) cursor)
;
; Zero VRAM, zero extra weights, bounded 4096-token lookback (< 3 us on CPU).
; Proposes 1..max_k continuation tokens from recent repeated code/JSON/edit
; spans in sample_history[0..hist_len) for speculative verification.
;
; SysV ABI, 100% PIC-safe:
;   suffix_draft_reset()
;   suffix_draft_propose(rdi=hist_ptr, rsi=hist_len, edx=max_k,
;                        rcx=out_drafts, r8=vocab_size) -> eax=num_drafted
; ============================================================================

%define SUFFIX_MAX_N        6
%define SUFFIX_MIN_N        2
%define SUFFIX_WINDOW       4096

section .bss
alignb 8
suffix_cursor:  resq 1                  ; previous match end index (-1 = none)
suffix_hits:    resq 1
suffix_toks:    resq 1

section .text
suffix_draft_reset:
    mov qword [suffix_cursor],-1
    mov qword [suffix_hits],0
    mov qword [suffix_toks],0
    ret

; suffix_draft_propose(rdi=hist, rsi=hist_len, edx=max_k, rcx=out, r8=vocab) -> eax=n
suffix_draft_propose:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    xor eax,eax
    test rdi,rdi
    jz .ret
    test rcx,rcx
    jz .ret
    cmp rsi,SUFFIX_MIN_N
    jb .ret
    test edx,edx
    jz .ret
    test r8,r8
    jz .ret

    mov r12,rdi                         ; hist_ptr
    mov r13,rsi                         ; hist_len (>= 2)
    mov r14d,edx                        ; max_k (> 0)
    mov r15,rcx                         ; out_drafts
    mov rbp,r8                          ; vocab_size
    lea rbx,[r13-1]                     ; end_pos = hist_len - 1
    mov r9d,[r12+rbx*4]                 ; last_tok  = hist[end_pos]
    mov r10d,[r12+rbx*4-4]              ; prev_tok  = hist[end_pos - 1]

    ; Compute lookback window floor: win_lo = max(1, end_pos - SUFFIX_WINDOW)
    mov r11,1
    cmp rbx,SUFFIX_WINDOW + 1
    jbe .win_ok
    lea r11,[rbx-SUFFIX_WINDOW]
.win_ok:

    ; 1. Fast O(1) cursor check: test offsets 0..3 from previous cursor so
    ;    consecutive accepted rounds continue without rescanning!
    mov rax,[suffix_cursor]
    test rax,rax
    js .scan_full
    xor ecx,ecx
.cur_lp:
    lea rdx,[rax+rcx]                   ; candidate p = cursor + offset
    cmp rdx,r11
    jb .cur_nxt
    cmp rdx,rbx
    jae .scan_full
    cmp [r12+rdx*4],r9d
    jne .cur_nxt
    cmp [r12+rdx*4-4],r10d
    jne .cur_nxt
    ; Cursor hit! Emit directly from rdx + 1
    mov rsi,rdx                         ; best_p = rdx
    jmp .emit
.cur_nxt:
    inc ecx
    cmp ecx,4
    jb .cur_lp

    ; 2. Bounded backwards scan for longest suffix match (2..6-gram, recent tiebreak)
.scan_full:
    xor r8d,r8d                         ; best_len = 0
    mov rsi,-1                          ; best_p = -1
    lea rdx,[rbx-1]                     ; p = end_pos - 1
.scan_lp:
    cmp rdx,r11
    jb .scan_done
    cmp [r12+rdx*4],r9d
    jne .scan_dec
    cmp [r12+rdx*4-4],r10d
    jne .scan_dec

    ; Extend match backwards up to min(SUFFIX_MAX_N, p + 1)
    mov ecx,2                           ; matched len = 2
    mov rax,SUFFIX_MAX_N
    lea rdi,[rdx+1]
    cmp rax,rdi
    cmova rax,rdi                       ; max_n for this p
.ext_lp:
    cmp rcx,rax
    jae .ext_done
    mov rdi,rdx
    sub rdi,rcx
    mov edi,[r12+rdi*4]
    push rdx
    mov rdx,rbx
    sub rdx,rcx
    cmp edi,[r12+rdx*4]
    pop rdx
    jne .ext_done
    inc ecx
    jmp .ext_lp
.ext_done:
    cmp ecx,r8d
    jbe .scan_dec                       ; strict > keeps most recent on ties
    mov r8d,ecx
    mov rsi,rdx
    cmp r8d,SUFFIX_MAX_N
    je .scan_done                       ; maximal length & most recent -> early exit!
.scan_dec:
    dec rdx
    jmp .scan_lp

.scan_done:
    cmp r8d,SUFFIX_MIN_N
    jb .no_match

    ; 3. Emit continuation tokens hist[best_p + 1 .. best_p + m] (vocab-checked)
.emit:
    xor eax,eax                         ; m = 0
    lea rdx,[rsi+1]                     ; src_idx = best_p + 1
.emit_lp:
    cmp eax,r14d
    jae .emit_done
    cmp rdx,r13
    jae .emit_done
    mov ecx,[r12+rdx*4]
    mov edi,ecx                         ; zero-extend u32 -> u64
    cmp rdi,rbp
    jae .emit_done                      ; reject out-of-vocab token
    mov [r15+rax*4],ecx
    inc eax
    inc rdx
    jmp .emit_lp

.emit_done:
    test eax,eax
    jz .no_match
    lea rdx,[rsi+1]
    mov [suffix_cursor],rdx
    inc qword [suffix_hits]
    mov ecx,eax
    add [suffix_toks],rcx
    jmp .ret

.no_match:
    mov qword [suffix_cursor],-1
    xor eax,eax

.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
