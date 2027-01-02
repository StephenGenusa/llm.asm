; ============================================================================
; qwen35/bm_prefix.inc - System-Prompt Prefix Snapshot for Bare-Metal Qwen
;
; Snapshots the DeltaNet linear-layer states (conv + ssm), Qwen4 PLE/HC
; history, and final residual (head_in) in optional leftover VRAM right at
; the largest 128-token chunk boundary inside the system prompt turn.
;
; Full-attention KV rows [0..bm_prefix_count) live in-place in the main KV
; cache and are never overwritten by clear_state() or by decode/suffix turns
; starting at >= bm_prefix_count. On /compact, /clear, or stateless HTTP
; turns with a matching system prompt, restoring the snapshot via one batched
; GPU copy skips ~900 tokens of transformer prefill while preserving bit-exact
; 128-token chunk boundaries and sample_history.
;
; Works on both Qwen3.5/3.6 (is_qwen4 == 0) and Qwen4 (is_qwen4 == 1, +/- MTP).
; Falls back silently to cold prefill if VRAM allocation returns 0.
; ============================================================================

%ifndef BM_PREFILL_STEP
%define BM_PREFILL_STEP 128
%endif
%define BM_PREFIX_STEP  BM_PREFILL_STEP
%define BM_PREFIX_MAX   4096

; ----------------------------------------------------------------------------
; bm_prefix_init() - Optional VRAM allocation after graph_alloc.
; ----------------------------------------------------------------------------
bm_prefix_init:
    xor eax,eax
    mov [bm_prefix_vram],rax
    mov [bm_prefix_count],rax
    mov [bm_prefix_prev],rax
    mov [bm_prefix_head],rax
    mov [bm_prefix_hits],rax
    mov [bm_prefix_saves],rax
    ; Muse-Glimmer SWA ring buffers wrap past 2048 tokens, so in-place KV rows
    ; [0..prefix) may be overwritten on long turns; cold re-prefill stays exact.
    cmp byte [is_muse],0
    jne .done

    ; bytes = (conv_bytes + ssm_bytes) * nlinear + tail_state
    mov rdi,[conv_bytes]
    add rdi,[ssm_bytes]
    imul rdi,[nlinear]
    cmp byte [is_qwen4],0
    je .q35_sz
    imul rax,[hc_dim],40                ; 9 PLE history rows (36) + final HC residual (4)
    add rdi,rax
    jmp .alloc
.q35_sz:
    mov rax,[dim]
    shl rax,2                           ; final residual head_in (dim * 4 bytes)
    add rdi,rax
.alloc:
    test rdi,rdi
    jz .done
    xor esi,esi                         ; VRAM (not sysmem)
    call gpu_alloc                      ; returns 0 on OOM -> graceful cold fallback
    mov [bm_prefix_vram],rax
.done:
    ret

; ----------------------------------------------------------------------------
; bm_prefix_pick_len(rsi = ids_ptr, rdx = count) -> rax = snap_n
; Finds the first tok_end (<|im_end|>) within min(count, BM_PREFIX_MAX) and
; aligns (idx + 1) down to a multiple of BM_PREFIX_STEP (128). Returns 0 if
; no system turn ends inside the cap or if it is shorter than 128 tokens.
; ----------------------------------------------------------------------------
bm_prefix_pick_len:
    xor eax,eax
    mov ecx,[tok_end]
    test ecx,ecx
    jz .ret
    mov r8,rdx
    mov r9,BM_PREFIX_MAX
    cmp r8,r9
    cmova r8,r9
    cmp r8,BM_PREFIX_STEP
    jb .ret
    xor r9d,r9d
.scan:
    cmp r9,r8
    jae .ret
    cmp [rsi+r9*4],ecx
    je .found
    inc r9
    jmp .scan
.found:
    inc r9                              ; include tok_end itself
    and r9,-BM_PREFIX_STEP              ; floor to exact 128-token chunk boundary
    mov rax,r9
.ret:
    ret

; ----------------------------------------------------------------------------
; bm_prefix_transfer(ebx = 0 save / 1 restore)
; Batches all bitwise VRAM copies in one GPU graph and flushes.
; ----------------------------------------------------------------------------
bm_prefix_transfer:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov r15,[bm_prefix_vram]
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    cmp r12,[nlayer]
    jae .tail
    cmp qword [r13+QKV],0
    je .next
    mov rsi,[r14]
    mov rdx,[conv_bytes]
    call .copy
    mov rsi,[r14+8]
    mov rdx,[ssm_bytes]
    call .copy
.next:
    inc r12
    add r13,320
    add r14,16
    jmp .layer
.tail:
    cmp byte [is_qwen4],0
    je .q35_head
    mov rsi,[s_ple_hist]
    imul rdx,[hc_dim],36
    call .copy
    mov rsi,[head_in]
    imul rdx,[hc_dim],4
    call .copy
    jmp .flush
.q35_head:
    mov rsi,[head_in]
    mov rdx,[dim]
    shl rdx,2
    call .copy
.flush:
    call flush_graph
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.copy:
    test rdx,rdx
    jz .copy_ret
    mov rdi,r15
    add r15,rdx
    shr rdx,2
    test ebx,ebx
    jz emit_vram_copy
    xchg rdi,rsi
    jmp emit_vram_copy
.copy_ret:
    ret

; ----------------------------------------------------------------------------
; bm_prefix_prefill(rsi = ids_ptr, rdx = count)
; Drop-in replacement for bm_prefill_ids in bm_llm_prefill.
; ----------------------------------------------------------------------------
bm_prefix_prefill:
    ; Continuation prefill (position > 0) or no VRAM buffer -> direct prefill
    cmp qword [position],0
    jne bm_prefill_ids
    cmp qword [bm_prefix_vram],0
    je bm_prefill_ids
    test rdx,rdx
    jz .ret_empty

    push rbx
    push rbp
    push r12
    push r13
    mov r12,rsi                         ; ids_ptr
    mov r13,rdx                         ; count

    ; Check for prefix cache HIT
    mov rcx,[bm_prefix_count]
    test rcx,rcx
    jz .cold
    cmp r13,rcx
    jb .cold
    lea rsi,[bm_prefix_ids]
    mov rdi,r12
    cld
    repe cmpsd
    jne .cold

    ; === HIT! Restore snapshot and skip [0..bm_prefix_count) ===
    mov rbx,[bm_prefix_count]
    ; Populate sample_history[0..bm_prefix_count) identically to cold prefill
    lea rsi,[bm_prefix_ids]
    mov rdx,rbx
    call bm_hist_put

    mov [position],rbx
    mov rax,[bm_prefix_head]
    mov [head_in],rax
    cmp byte [is_qwen4],0
    je .restore_vram
    mov rax,[bm_prefix_prev]
    mov [ple_prev],rax
    cmp byte [mtp_ready],0
    je .restore_vram
    lea rax,[rbx-1]
    mov [mtp_pos],rax
    mov byte [mtp_has_R],1
    mov byte [mtp_verify_snap],0
    mov dword [mtp_q_head],0
    mov dword [mtp_q_tail],0
    mov qword [mtp_draft_rounds],0
    mov qword [mtp_draft_acc],0

.restore_vram:
    mov ebx,1
    call bm_prefix_transfer
    inc qword [bm_prefix_hits]

    ; Prefill remaining suffix [bm_prefix_count..count) if any
    mov rbx,[bm_prefix_count]
    mov rdx,r13
    sub rdx,rbx
    jz .done
    lea rsi,[r12+rbx*4]
    call bm_prefill_ids
    jmp .done

    ; === MISS! Invalidate old prefix (KV rows 0..N will be overwritten) ===
.cold:
    mov qword [bm_prefix_count],0
    mov rsi,r12
    mov rdx,r13
    call bm_prefix_pick_len
    mov rbp,rax                         ; snap_n (0 or multiple of 128)
    test rbp,rbp
    jz .cold_all

    ; 1. Prefill exact [0..snap_n) prefix chunks
    mov rsi,r12
    mov rdx,rbp
    call bm_prefill_ids

    ; 2. Snapshot prefix token IDs + scalars + VRAM states
    mov rsi,r12
    lea rdi,[bm_prefix_ids]
    mov rcx,rbp
    cld
    rep movsd
    mov rax,[head_in]
    mov [bm_prefix_head],rax
    cmp byte [is_qwen4],0
    je .save_vram
    mov rax,[ple_prev]
    mov [bm_prefix_prev],rax
.save_vram:
    xor ebx,ebx
    call bm_prefix_transfer
    mov [bm_prefix_count],rbp
    inc qword [bm_prefix_saves]

    ; 3. Prefill remaining suffix [snap_n..count) if any
    mov rdx,r13
    sub rdx,rbp
    jz .done
    lea rsi,[r12+rbp*4]
    call bm_prefill_ids
    jmp .done

.cold_all:
    mov rsi,r12
    mov rdx,r13
    call bm_prefill_ids
.done:
    pop r13
    pop r12
    pop rbp
    pop rbx
.ret_empty:
    ret

section .bss
alignb 8
bm_prefix_vram:         resq 1
bm_prefix_count:        resq 1
bm_prefix_prev:         resq 1
bm_prefix_head:         resq 1
bm_prefix_hits:         resq 1
bm_prefix_saves:        resq 1
bm_prefix_ids:          resd BM_PREFIX_MAX
section .text
