; tests/native_bm_prefix.asm - qwen35/bm_prefix.inc as a Linux shared library.
; Drives the real prefix snapshot controller against a CPU-memory copy backend
; for both Qwen3.5/3.6 (is_qwen4=0) and Qwen4 (is_qwen4=1, mtp_ready=0|1).

default rel
bits 64

%define QKV             16
%define BM_PREFILL_STEP 128

section .text

global t_setup, t_prefix_init, t_prefix_pick_len, t_prefix_prefill
global t_set_position, t_get_position, t_get_prefix_vram, t_get_prefix_count
global t_get_prefix_hits, t_get_prefix_saves, t_get_head_in, t_get_ple_prev
global t_get_mtp_pos, t_get_mtp_has_r, t_get_mtp_q_tail
global t_set_alloc_fail, t_get_alloc_bytes, t_get_flush_calls
global t_get_pf_calls, t_get_pf_first_tok, t_get_pf_total_toks
global t_corrupt_live_state, t_check_live_state, t_get_hist_tok, t_guard_ptr

%include "qwen35/bm_prefix.inc"

; ----------------------------------------------------------------------------
; Mock engine backend (CPU memory copy + deterministic state fingerprint)
; ----------------------------------------------------------------------------
gpu_alloc:
    mov [mock_alloc_bytes],rdi
    cmp byte [mock_alloc_fail],0
    jne .oom
    cmp rdi,SAVED_CAP
    ja .oom
    lea rax,[saved_vram]
    ret
.oom:
    xor eax,eax
    ret

emit_vram_copy:
    ; rdi=dst, rsi=src, edx=ndwords (preserves rbx, rbp, r12-r15)
    push rcx
    push rsi
    push rdi
    mov ecx,edx
    cld
    rep movsd
    pop rdi
    pop rsi
    pop rcx
    ret

flush_graph:
    inc dword [mock_flush_calls]
    ret

bm_hist_put:
    ; rsi=ids, rdx=count -> copies into sample_history[position..] (preserves rsi, rdx)
    push rcx
    push rsi
    push rdi
    mov rdi,[position]
    lea rcx,[rdi+rdx]
    cmp rcx,8192
    ja .out
    lea rax,[sample_history]
    lea rdi,[rax+rdi*4]
    mov rcx,rdx
    cld
    rep movsd
.out:
    pop rdi
    pop rsi
    pop rcx
    ret

; Mock bm_prefill_ids(rsi=ids_ptr, rdx=count)
; Records call stats, updates sample_history & position, and fills live state
; with deterministic pattern derived from last prefilled token ID.
bm_prefill_ids:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13,rdx
    test r13,r13
    jz .done
    mov ebx,[mock_pf_calls]
    inc dword [mock_pf_calls]
    cmp ebx,8
    jae .no_rec
    mov eax,[r12]
    lea rcx,[mock_pf_first]
    mov [rcx+rbx*4],eax
.no_rec:
    add [mock_pf_total],r13
    mov rsi,r12
    mov rdx,r13
    call bm_hist_put
    add [position],r13

    ; Fill live state deterministically with seed = (last_tok & 0xff) ^ 0x5a
    mov eax,[r12+r13*4-4]
    xor eax,0x5a
    and eax,0xff
    lea rdi,[live_begin]
    mov ecx,LIVE_SIZE
.fill:
    mov [rdi],al
    inc al
    inc rdi
    dec ecx
    jnz .fill

    lea rax,[live_head_q35]
    cmp byte [is_qwen4],0
    je .hi_set
    lea rax,[live_head_q4]
    mov rcx,0xdeadbeef12345678
    mov [ple_prev],rcx
.hi_set:
    mov [head_in],rax
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Exported C-callable test helpers
; ----------------------------------------------------------------------------
t_setup:
    ; (edi = is_qwen4, esi = mtp_ready, edx = tok_end)
    push rbx
    mov [is_qwen4],dil
    mov [mtp_ready],sil
    mov [tok_end],edx

    mov qword [nlayer],3
    mov qword [nlinear],2
    mov qword [conv_bytes],16
    mov qword [ssm_bytes],32
    mov qword [dim],8                   ; 8 f32 = 32 bytes for Qwen3.5 head_in
    mov qword [hc_dim],4                ; 4 f32 = 16 bytes for Qwen4 head_in, 144 for s_ple_hist

    ; Zero layers & set linear markers on layer 0 and layer 2 (layer 1 = full attn)
    lea rdi,[layers]
    xor eax,eax
    mov ecx,(3 * 320) / 8
    rep stosq
    lea rax,[layers]
    mov qword [rax+QKV],1
    mov qword [rax+2*320+QKV],1

    ; Wire state_ptrs: layer 0 -> (live_c0, live_s0), layer 1 -> (0,0), layer 2 -> (live_c2, live_s2)
    lea rdi,[state_ptrs]
    lea rax,[live_c0]
    mov [rdi+0],rax
    lea rax,[live_s0]
    mov [rdi+8],rax
    mov qword [rdi+16],0
    mov qword [rdi+24],0
    lea rax,[live_c2]
    mov [rdi+32],rax
    lea rax,[live_s2]
    mov [rdi+40],rax

    lea rax,[live_ple]
    mov [s_ple_hist],rax

    ; Reset scalars & mock counters
    xor eax,eax
    mov [position],rax
    mov [head_in],rax
    mov [ple_prev],rax
    mov [mtp_pos],rax
    mov byte [mtp_has_R],0
    mov byte [mtp_verify_snap],1
    mov dword [mtp_q_head],3
    mov dword [mtp_q_tail],5
    mov qword [mtp_draft_rounds],9
    mov qword [mtp_draft_acc],4
    mov byte [mock_alloc_fail],0
    mov [mock_alloc_bytes],rax
    mov [mock_flush_calls],eax
    mov [mock_pf_calls],eax
    mov [mock_pf_total],rax
    mov [bm_prefix_vram],rax
    mov [bm_prefix_count],rax
    mov [bm_prefix_hits],rax
    mov [bm_prefix_saves],rax

    lea rdi,[sample_history]
    mov ecx,8192 / 2
    rep stosq
    lea rdi,[live_begin]
    mov ecx,LIVE_SIZE
    rep stosb
    lea rdi,[saved_vram]
    mov ecx,SAVED_CAP
    rep stosb
    pop rbx
    ret

t_prefix_init:          jmp bm_prefix_init
t_prefix_pick_len:      ; C ABI: (rdi=ids, rsi=count) -> bm_prefix_pick_len(rsi=ids, rdx=count)
                        mov rdx,rsi
                        mov rsi,rdi
                        jmp bm_prefix_pick_len
t_prefix_prefill:       ; C ABI: (rdi=ids, rsi=count) -> bm_prefix_prefill(rsi=ids, rdx=count)
                        mov rdx,rsi
                        mov rsi,rdi
                        jmp bm_prefix_prefill

t_set_position:         mov [position],rdi
                        ret
t_get_position:         mov rax,[position]
                        ret
t_get_prefix_vram:      mov rax,[bm_prefix_vram]
                        ret
t_get_prefix_count:     mov rax,[bm_prefix_count]
                        ret
t_get_prefix_hits:      mov rax,[bm_prefix_hits]
                        ret
t_get_prefix_saves:     mov rax,[bm_prefix_saves]
                        ret
t_get_head_in:          mov rax,[head_in]
                        ret
t_get_ple_prev:         mov rax,[ple_prev]
                        ret
t_get_mtp_pos:          mov rax,[mtp_pos]
                        ret
t_get_mtp_has_r:        movzx eax,byte [mtp_has_R]
                        ret
t_get_mtp_q_tail:       mov eax,[mtp_q_tail]
                        ret
t_set_alloc_fail:       mov [mock_alloc_fail],dil
                        ret
t_get_alloc_bytes:      mov rax,[mock_alloc_bytes]
                        ret
t_get_flush_calls:      mov eax,[mock_flush_calls]
                        ret
t_get_pf_calls:         mov eax,[mock_pf_calls]
                        ret
t_get_pf_first_tok:     lea rcx,[mock_pf_first]
                        mov eax,[rcx+rdi*4]
                        ret
t_get_pf_total_toks:    mov rax,[mock_pf_total]
                        ret

; Overwrite all live buffers with 0xcc and scramble scalars to prove restore works
t_corrupt_live_state:
    lea rdi,[live_begin]
    mov al,0xcc
    mov ecx,LIVE_SIZE
    cld
    rep stosb
    mov qword [head_in],0
    mov qword [ple_prev],0
    mov dword [mtp_q_tail],7
    mov byte [mtp_has_R],0
    lea rdi,[sample_history]
    xor eax,eax
    mov ecx,8192 / 2
    rep stosq
    ret

; Verify live buffers match the deterministic fill pattern for seed = (edi & 0xff) ^ 0x5a
; Checks c0, s0, c2, s2, plus (ple + head_q4 if is_qwen4!=0 else head_q35). Returns 1 ok / 0 bad.
t_check_live_state:
    mov eax,edi
    xor eax,0x5a
    and eax,0xff
    ; c0: offset 0..15, s0: 16..47, c2: 48..63, s2: 64..95
    lea rsi,[live_begin]
    xor ecx,ecx
.chk_gdn:
    cmp ecx,96
    jae .chk_tail
    mov dl,al
    add dl,cl
    cmp [rsi+rcx],dl
    jne .bad
    inc ecx
    jmp .chk_gdn
.chk_tail:
    cmp byte [is_qwen4],0
    je .chk_q35
    ; Qwen4: live_ple at +96..+239, live_head_q4 at +240..+255
    mov ecx,96
.q4_lp:
    cmp ecx,256
    jae .ok
    mov dl,al
    add dl,cl
    cmp [rsi+rcx],dl
    jne .bad
    inc ecx
    jmp .q4_lp
.chk_q35:
    ; Qwen3.5: live_head_q35 at +256..+287
    mov ecx,256
.q35_lp:
    cmp ecx,288
    jae .ok
    mov dl,al
    add dl,cl
    cmp [rsi+rcx],dl
    jne .bad
    inc ecx
    jmp .q35_lp
.ok:
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

t_get_hist_tok:
    lea rcx,[sample_history]
    mov eax,[rcx+rdi*4]
    ret

t_guard_ptr:
    cmp edi,0
    je .g0
    cmp edi,1
    je .g1
    lea rax,[guard_2]
    ret
.g0:
    lea rax,[guard_0]
    ret
.g1:
    lea rax,[guard_1]
    ret

section .bss
alignb 64
is_qwen4:           resb 1
is_muse:            resb 1
mtp_ready:          resb 1
mtp_has_R:          resb 1
mtp_verify_snap:    resb 1
mock_alloc_fail:    resb 1
resb 2
tok_end:            resd 1
mtp_q_head:         resd 1
mtp_q_tail:         resd 1
mock_flush_calls:   resd 1
mock_pf_calls:      resd 1
mock_pf_first:      resd 8
alignb 8
nlayer:             resq 1
nlinear:            resq 1
conv_bytes:         resq 1
ssm_bytes:          resq 1
dim:                resq 1
hc_dim:             resq 1
qmd_pool:           resq 1
target_pool:        resq 1
position:           resq 1
head_in:            resq 1
ple_prev:           resq 1
s_ple_hist:         resq 1
mtp_pos:            resq 1
mtp_draft_rounds:   resq 1
mtp_draft_acc:      resq 1
mock_alloc_bytes:   resq 1
mock_pf_total:      resq 1

layers:             resb 3 * 320
state_ptrs:         resq 6

; Live VRAM stand-in (total 288 bytes: c0=16, s0=32, c2=16, s2=32, ple=144, head_q4=16, head_q35=32)
guard_0:            resb 64
live_begin:
live_c0:            resb 16
live_s0:            resb 32
live_c2:            resb 16
live_s2:            resb 32
live_ple:           resb 144
live_head_q4:       resb 16
live_head_q35:      resb 32
LIVE_SIZE           equ ($ - live_begin)
guard_1:            resb 64
SAVED_CAP           equ 512
saved_vram:         resb SAVED_CAP
guard_2:            resb 64

sample_history:     resd 8192
