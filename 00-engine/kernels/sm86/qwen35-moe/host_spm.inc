; ============================================================================
; host_spm.inc - SentencePiece (LLAMA_VOCAB_TYPE_SPM) Tokenizer in Pure NASM
;   Included from host_tokenizer.asm. Overlays all working buffers onto the
;   unused 8 MiB BPE merge table (mtable), adding 0 extra BSS to bare-metal!
;
;   Memory layout inside mtable (8,388,608 bytes):
;     [0 .. 1 MiB)     : spm_text_buf  (escaped UTF-8 text, ' ' -> U+2581)
;     [1 MiB .. 3 MiB) : spm_syms      (131,072 * 16B: {u32 off, u32 len, i32 prev, i32 next})
;     [3 MiB .. 8 MiB) : spm_heap      (327,680 * 16B: {f32 score, u32 len, i32 left, i32 right})
;
;   Proof of zero heap overflow: N <= 131,072 -> initial <= N-1 entries, each
;   valid merge pops 1 and pushes <= 2 -> peak heap <= 2*(N-1) < 327,680.
; ============================================================================

%define SPM_TEXT_OFF     0
%define SPM_TEXT_CAP     (1048576 - 16)
%define SPM_SYMS_OFF     1048576
%define SPM_MAX_SYMS     131072
%define SPM_HEAP_OFF     3145728
%define SPM_MAX_HEAP     327680

section .rodata
tok_model_key:        db 'tokenizer.ggml.model',0
tok_scores_key:       db 'tokenizer.ggml.scores',0
tok_bos_id_key:       db 'tokenizer.ggml.bos_token_id',0
tok_eos_id_key:       db 'tokenizer.ggml.eos_token_id',0
tok_unk_id_key:       db 'tokenizer.ggml.unknown_token_id',0
tok_add_bos_key:      db 'tokenizer.ggml.add_bos_token',0
tok_add_sp_key:       db 'tokenizer.ggml.add_space_prefix',0
tok_model_llama:      db 'llama',0
tok_model_gemma:      db 'gemma',0
tok_model_spm:        db 'spm',0
gemma_sot_s:          db '<start_of_turn>'
gemma_eot_s:          db '<end_of_turn>'
harmony_end_s:        db '<|end|>'
gemma_bos_s:          db '<bos>'
gemma_eos_s:          db '<eos>'
llama3_sh_s:          db '<|start_header_id|>'
llama3_eh_s:          db '<|end_header_id|>'
llama3_eot_s:         db '<|eot_id|>'
mistral_inst_s:       db '[INST]'
mistral_einst_s:      db '[/INST]'
hex_upper:            db '0123456789ABCDEF'
hex_lower:            db '0123456789abcdef'

section .bss
spm_scores:           resq 1
spm_heap_n:           resq 1
spm_sym_n:            resq 1
tok_unk:              resd 1
tok_sot:              resd 1
tok_eot_gemma:        resd 1
tok_hdr_start:        resd 1
tok_hdr_end:          resd 1
tok_inst_start:       resd 1
tok_inst_end:         resd 1
tok_harmony_end:      resd 1
is_spm:               resb 1
tok_add_bos:          resb 1
spm_add_space_prefix: resb 1
spm_use_prefix:       resb 1
spm_raw_prefix:       resb 1
alignb 8

section .text

; Read optional u32/i32 GGUF scalar key (RDI) -> EAX = value (or default ESI if absent).
; Bounds-checks value < vsize when present.
tok_opt_u32_id:
    push rbx
    mov ebx,esi
    call gg_meta
    test rax,rax
    jz .def
    mov ecx,[rax]
    cmp ecx,4                       ; UINT32
    je .load
    cmp ecx,5                       ; INT32
    jne bad_vocab
.load:
    mov eax,[rax+4]
    cmp rax,[vsize]
    jae bad_vocab
    pop rbx
    ret
.def:
    mov eax,ebx
    pop rbx
    ret

; Read optional bool GGUF scalar key (RDI) -> AL = 0/1 (or default SIL if absent).
tok_opt_bool:
    push rbx
    movzx ebx,sil
    call gg_meta
    test rax,rax
    jz .def
    cmp dword [rax],7               ; BOOL
    jne bad_vocab
    movzx eax,byte [rax+4]
    test eax,eax
    setnz al
    pop rbx
    ret
.def:
    mov eax,ebx
    pop rbx
    ret

; Probe optional special token string (RSI, RDX) -> EAX = token_id or -1 if absent.
tok_probe_id:
    call vslot
    test edx,edx
    jz .absent
    lea eax,[rdx-1]
    ret
.absent:
    mov eax,-1
    ret

; ----------------------------------------------------------------------------
; spm_tokenizer_init: finish initializing SentencePiece vocab after tokens
; have been hashed into vstrings/vtable.
; ----------------------------------------------------------------------------
spm_tokenizer_init:
    ; 1. Require tokenizer.ggml.scores (f32 array, len == vsize)
    lea rdi,[tok_scores_key]
    call gg_meta
    test rax,rax
    jz bad_vocab
    cmp dword [rax],9               ; ARRAY
    jne bad_vocab
    cmp dword [rax+4],6             ; FLOAT32
    jne bad_vocab
    mov rcx,[rax+8]
    cmp rcx,[vsize]
    jne bad_vocab
    add rax,16
    mov [spm_scores],rax

    ; 2. Optional tokenizer.ggml.token_type (i32 array, len == vsize)
    mov qword [token_types],0
    lea rdi,[token_types_key]
    call gg_meta
    test rax,rax
    jz .no_types
    cmp dword [rax],9
    jne bad_vocab
    cmp dword [rax+4],5
    jne bad_vocab
    mov rcx,[rax+8]
    cmp rcx,[vsize]
    jne bad_vocab
    add rax,16
    mov [token_types],rax
.no_types:

    ; 3. Scalar metadata: unk, bos, eos, add_bos, add_space_prefix
    lea rdi,[tok_unk_id_key]
    xor esi,esi
    call tok_opt_u32_id
    mov [tok_unk],eax

    lea rdi,[tok_bos_id_key]
    mov esi,1
    cmp qword [vsize],1
    ja .bos_def_ok
    xor esi,esi
.bos_def_ok:
    call tok_opt_u32_id
    mov [tok_bos],eax

    lea rdi,[tok_eos_id_key]
    mov esi,2
    cmp qword [vsize],2
    ja .eos_def_ok
    xor esi,esi
.eos_def_ok:
    call tok_opt_u32_id
    mov [tok_eos],eax
    mov [tok_end],eax               ; default turn-end = eos

    lea rdi,[tok_add_bos_key]
    mov esi,1
    call tok_opt_bool
    mov [tok_add_bos],al

    lea rdi,[tok_add_sp_key]
    mov esi,1
    call tok_opt_bool
    mov [spm_add_space_prefix],al
    mov [spm_use_prefix],al

    ; 4. Build 256-entry byte fallback LUT (<0x00> .. <0xFF>) into byte_ids[]
    xor ebx,ebx
.bf_loop:
    mov byte [merge_buf+0],'<'
    mov byte [merge_buf+1],'0'
    mov byte [merge_buf+2],'x'
    mov eax,ebx
    shr eax,4
    mov cl,[hex_upper+rax]
    mov [merge_buf+3],cl
    mov eax,ebx
    and eax,15
    mov cl,[hex_upper+rax]
    mov [merge_buf+4],cl
    mov byte [merge_buf+5],'>'
    lea rsi,[merge_buf]
    mov edx,6
    call vslot
    test edx,edx
    jnz .bf_found
    ; Try lowercase hex (<0x0a>)
    mov eax,ebx
    shr eax,4
    mov cl,[hex_lower+rax]
    mov [merge_buf+3],cl
    mov eax,ebx
    and eax,15
    mov cl,[hex_lower+rax]
    mov [merge_buf+4],cl
    lea rsi,[merge_buf]
    mov edx,6
    call vslot
    test edx,edx
    jnz .bf_found
    mov eax,[tok_unk]
    jmp .bf_store
.bf_found:
    lea eax,[rdx-1]
.bf_store:
    mov [byte_ids+rbx*4],eax
    inc ebx
    cmp ebx,256
    jb .bf_loop

    ; 5. Probe optional special tokens (Gemma / Mistral / ChatML / Llama3)
    mov dword [tok_start],0
    mov dword [tok_think],0
    mov dword [tok_think_end],0
    mov dword [tok_eom],0
    mov dword [tok_message],0
    mov dword [tok_sot],-1
    mov dword [tok_eot_gemma],-1
    mov dword [tok_hdr_start],-1
    mov dword [tok_hdr_end],-1
    mov dword [tok_inst_start],-1
    mov dword [tok_inst_end],-1
    mov dword [tok_harmony_end],-1
    mov dword [tok_vis_start],-1
    mov dword [tok_vis_end],-1

    PROBE_OPT gemma_sot_s,15,tok_sot
    PROBE_OPT gemma_eot_s,13,tok_eot_gemma
    PROBE_OPT vis_start_g_s,16,tok_vis_start
    PROBE_OPT vis_end_g_s,14,tok_vis_end
    PROBE_OPT mistral_inst_s,6,tok_inst_start
    PROBE_OPT mistral_einst_s,7,tok_inst_end
    PROBE_OPT think,7,tok_think
    PROBE_OPT think_end,8,tok_think_end

    ; Prefer <end_of_turn> as tok_end for Gemma models
    cmp dword [tok_eot_gemma],-1
    je .chk_im
    mov eax,[tok_eot_gemma]
    mov [tok_end],eax
    mov eax,[tok_sot]
    cmp eax,-1
    je .spm_done
    mov [tok_start],eax
    jmp .spm_done
.chk_im:
    PROBE_OPT im_start,12,tok_start
    PROBE_OPT im_end,10,tok_end
.spm_done:
    ret

; ----------------------------------------------------------------------------
; spm_heap_better(rsi=entry_a*, rdi=entry_b*) -> CF=1 if A has higher priority
;   A > B iff (A.score > B.score) || (A.score == B.score && A.left < B.left)
; ----------------------------------------------------------------------------
spm_heap_better:
    movss xmm0,[rsi]
    movss xmm1,[rdi]
    ucomiss xmm0,xmm1
    jp .no
    ja .yes
    jb .no
    mov eax,[rsi+8]
    cmp eax,[rdi+8]
    jb .yes
.no:
    clc
    ret
.yes:
    stc
    ret

; ----------------------------------------------------------------------------
; spm_try_add_bigram(edi=left_idx, esi=right_idx)
;   Checks if concatenated symbols [left, right] exist in vocab (non-control).
;   If so, pushes {score, clen, left, right} onto max-heap.
; ----------------------------------------------------------------------------
spm_try_add_bigram:
    test edi,edi
    js .ret
    test esi,esi
    js .ret
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi                    ; left
    mov r13d,esi                    ; right
    lea rbx,[mtable+SPM_SYMS_OFF]
    mov rax,r12
    shl rax,4
    mov r8d,[rbx+rax+0]             ; left.off
    mov r9d,[rbx+rax+4]             ; left.len
    mov rax,r13
    shl rax,4
    mov r10d,[rbx+rax+4]            ; right.len
    test r9d,r9d
    jz .done
    test r10d,r10d
    jz .done
    lea r14d,[r9d+r10d]             ; combined_len
    cmp r14d,4096
    ja .done
    ; Adjacent symbols are always contiguous in spm_text_buf!
    lea rsi,[mtable+SPM_TEXT_OFF]
    add rsi,r8
    mov edx,r14d
    call vslot
    test edx,edx
    jz .done
    lea eax,[rdx-1]                 ; token_id
    ; Skip CONTROL (3) and UNUSED (5) tokens so normal text never synthesizes them
    mov rcx,[token_types]
    test rcx,rcx
    jz .type_ok
    mov ecx,[rcx+rax*4]
    cmp ecx,3
    je .done
    cmp ecx,5
    je .done
.type_ok:
    mov rcx,[spm_scores]
    movss xmm2,[rcx+rax*4]          ; score
    ; Push onto max-heap at index idx = spm_heap_n
    mov rcx,[spm_heap_n]
    cmp rcx,SPM_MAX_HEAP
    jae bad_vocab
    inc qword [spm_heap_n]
    lea rbx,[mtable+SPM_HEAP_OFF]
    mov rax,rcx
    shl rax,4
    movss [rbx+rax+0],xmm2
    mov [rbx+rax+4],r14d
    mov [rbx+rax+8],r12d
    mov [rbx+rax+12],r13d
    ; Sift up while idx > 0
.sift_up:
    test rcx,rcx
    jz .done
    lea rdx,[rcx-1]
    shr rdx,1                       ; parent = (idx - 1) >> 1
    mov rax,rcx
    shl rax,4
    lea rsi,[rbx+rax]               ; child*
    mov rax,rdx
    shl rax,4
    lea rdi,[rbx+rax]               ; parent*
    call spm_heap_better
    jnc .done
    ; Swap 16-byte entries [rsi] <-> [rdi]
    mov rax,[rsi]
    mov r8,[rsi+8]
    mov r9,[rdi]
    mov r10,[rdi+8]
    mov [rdi],rax
    mov [rdi+8],r8
    mov [rsi],r9
    mov [rsi+8],r10
    mov rcx,rdx
    jmp .sift_up
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; spm_encode_text(rsi=text, rdx=len, rdi=out_ids) -> rdi=out_end
;   Uses [spm_use_prefix] (0 or 1) to decide whether to prepend U+2581.
; ----------------------------------------------------------------------------
spm_encode_text:
    mov [out_end],rdi
    test rdx,rdx
    jz .empty
    cmp rdx,TEXT_CAP
    ja bad_vocab
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    ; Step 1: Escape ASCII space (0x20) -> U+2581 (0xE2 0x96 0x81) into spm_text_buf
    lea rdi,[mtable+SPM_TEXT_OFF]
    xor ecx,ecx                     ; dst_len
    cmp byte [spm_use_prefix],0
    je .esc_loop_init
    mov byte [rdi+0],0xe2
    mov byte [rdi+1],0x96
    mov byte [rdi+2],0x81
    mov ecx,3
.esc_loop_init:
    xor ebx,ebx                     ; src_idx
.esc_loop:
    cmp rbx,rdx
    jae .esc_done
    cmp rcx,SPM_TEXT_CAP
    jae bad_vocab
    movzx eax,byte [rsi+rbx]
    cmp al,' '
    jne .esc_lit
    mov byte [rdi+rcx+0],0xe2
    mov byte [rdi+rcx+1],0x96
    mov byte [rdi+rcx+2],0x81
    add rcx,3
    inc rbx
    jmp .esc_loop
.esc_lit:
    mov [rdi+rcx],al
    inc rcx
    inc rbx
    jmp .esc_loop
.esc_done:
    mov r12,rcx                     ; r12 = escaped byte length

    ; Step 2: Split spm_text_buf[0..r12) into UTF-8 codepoint symbols
    lea r13,[mtable+SPM_TEXT_OFF]
    lea r14,[mtable+SPM_SYMS_OFF]
    xor ebx,ebx                     ; byte offset
    xor r15d,r15d                   ; sym count N
.sym_loop:
    cmp rbx,r12
    jae .sym_done
    cmp r15,SPM_MAX_SYMS
    jae bad_vocab
    movzx eax,byte [r13+rbx]
    mov ecx,1                       ; default char byte len = 1
    cmp eax,0x80
    jb .sym_len_ok
    cmp eax,0xc2
    jb .sym_len_ok                  ; invalid leading byte -> 1 byte
    cmp eax,0xe0
    jb .utf8_2
    cmp eax,0xf0
    jb .utf8_3
    cmp eax,0xf4
    ja .sym_len_ok
    ; 4-byte UTF-8 check
    lea rdx,[rbx+4]
    cmp rdx,r12
    ja .sym_len_ok
    movzx edx,byte [r13+rbx+1]
    and edx,0xc0
    cmp edx,0x80
    jne .sym_len_ok
    movzx edx,byte [r13+rbx+2]
    and edx,0xc0
    cmp edx,0x80
    jne .sym_len_ok
    movzx edx,byte [r13+rbx+3]
    and edx,0xc0
    cmp edx,0x80
    jne .sym_len_ok
    mov ecx,4
    jmp .sym_len_ok
.utf8_3:
    lea rdx,[rbx+3]
    cmp rdx,r12
    ja .sym_len_ok
    movzx edx,byte [r13+rbx+1]
    and edx,0xc0
    cmp edx,0x80
    jne .sym_len_ok
    movzx edx,byte [r13+rbx+2]
    and edx,0xc0
    cmp edx,0x80
    jne .sym_len_ok
    mov ecx,3
    jmp .sym_len_ok
.utf8_2:
    lea rdx,[rbx+2]
    cmp rdx,r12
    ja .sym_len_ok
    movzx edx,byte [r13+rbx+1]
    and edx,0xc0
    cmp edx,0x80
    jne .sym_len_ok
    mov ecx,2
.sym_len_ok:
    mov rax,r15
    shl rax,4
    mov [r14+rax+0],ebx             ; off
    mov [r14+rax+4],ecx             ; len
    lea edx,[r15d-1]
    mov [r14+rax+8],edx             ; prev = i - 1
    lea edx,[r15d+1]
    mov [r14+rax+12],edx            ; next = i + 1
    add rbx,rcx
    inc r15
    jmp .sym_loop
.sym_done:
    mov [spm_sym_n],r15
    test r15,r15
    jz .finish
    ; Terminate linked list at last symbol
    lea rax,[r15-1]
    shl rax,4
    mov dword [r14+rax+12],-1

    ; Step 3: Seed max-heap with all adjacent pairs (0..N-2)
    mov qword [spm_heap_n],0
    xor ebx,ebx
.seed_loop:
    lea rax,[rbx+1]
    cmp rax,r15
    jae .merge_loop
    mov edi,ebx
    mov esi,eax
    call spm_try_add_bigram
    inc rbx
    jmp .seed_loop

    ; Step 4: Pop best bigram and merge until heap is empty
.merge_loop:
    mov rcx,[spm_heap_n]
    test rcx,rcx
    jz .emit_init
    lea rbx,[mtable+SPM_HEAP_OFF]
    ; Save top entry: ebp = expected_len, r12d = left, r13d = right
    mov ebp,[rbx+4]
    mov r12d,[rbx+8]
    mov r13d,[rbx+12]
    ; Move last element to root and sift down
    dec rcx
    mov [spm_heap_n],rcx
    test rcx,rcx
    jz .pop_done
    mov rax,rcx
    shl rax,4
    mov r8,[rbx+rax]
    mov r9,[rbx+rax+8]
    mov [rbx],r8
    mov [rbx+8],r9
    xor edx,edx                     ; cur = 0
.sift_down:
    lea r8,[rdx*2+1]                ; left_child = 2*cur + 1
    cmp r8,rcx
    jae .pop_done
    mov r9,r8                       ; best = left_child
    lea r10,[r8+1]                  ; right_child = 2*cur + 2
    cmp r10,rcx
    jae .cmp_cur
    mov rax,r10
    shl rax,4
    lea rsi,[rbx+rax]               ; right_child*
    mov rax,r8
    shl rax,4
    lea rdi,[rbx+rax]               ; left_child*
    call spm_heap_better
    cmovc r9,r10                    ; best = right_child if better
.cmp_cur:
    mov rax,r9
    shl rax,4
    lea rsi,[rbx+rax]               ; best*
    mov rax,rdx
    shl rax,4
    lea rdi,[rbx+rax]               ; cur*
    call spm_heap_better
    jnc .pop_done
    ; Swap cur <-> best
    mov rax,[rsi]
    mov r8,[rsi+8]
    mov r10,[rdi]
    mov r11,[rdi+8]
    mov [rdi],rax
    mov [rdi+8],r8
    mov [rsi],r10
    mov [rsi+8],r11
    mov rdx,r9
    jmp .sift_down
.pop_done:
    ; Stale check on (r12d=left, r13d=right, ebp=expected_len)
    mov rax,r12
    shl rax,4
    mov r8d,[r14+rax+4]             ; left.len
    test r8d,r8d
    jz .merge_loop
    cmp [r14+rax+12],r13d           ; left.next == right?
    jne .merge_loop
    mov rdx,r13
    shl rdx,4
    mov r9d,[r14+rdx+4]             ; right.len
    test r9d,r9d
    jz .merge_loop
    lea r10d,[r8d+r9d]
    cmp r10d,ebp
    jne .merge_loop
    ; Perform merge: left.len = clen, right.len = 0, unlink right
    mov [r14+rax+4],ebp
    mov dword [r14+rdx+4],0
    mov r10d,[r14+rdx+12]           ; rnext = right.next
    mov [r14+rax+12],r10d           ; left.next = rnext
    test r10d,r10d
    js .no_rnext
    mov rcx,r10
    shl rcx,4
    mov [r14+rcx+8],r12d            ; rnext.prev = left
.no_rnext:
    ; Add new neighbor bigrams: (left.prev, left) and (left, left.next)
    mov edi,[r14+rax+8]             ; left.prev
    mov esi,r12d
    call spm_try_add_bigram
    mov rax,r12
    shl rax,4
    mov edi,r12d
    mov esi,[r14+rax+12]            ; left.next
    call spm_try_add_bigram
    jmp .merge_loop

    ; Step 5: Emit surviving tokens (with byte fallback for unknown pieces)
.emit_init:
    lea r13,[mtable+SPM_TEXT_OFF]
    xor ebx,ebx                     ; cur_sym = 0
.emit_loop:
    test ebx,ebx
    js .finish
    mov rax,rbx
    shl rax,4
    mov r12d,[r14+rax+0]            ; off
    mov ebp,[r14+rax+4]             ; len
    mov r15d,[r14+rax+12]           ; next
    test ebp,ebp
    jz .emit_next
    lea rsi,[r13+r12]
    mov edx,ebp
    call vslot
    test edx,edx
    jz .emit_bytes
    lea eax,[rdx-1]
    mov rcx,[token_types]
    test rcx,rcx
    jz .emit_one
    cmp dword [rcx+rax*4],3         ; never emit CONTROL from normal text
    je .emit_bytes
.emit_one:
    mov rdi,[out_end]
    mov [rdi],eax
    add rdi,4
    mov [out_end],rdi
    jmp .emit_next
.emit_bytes:
    xor ecx,ecx
    mov rdi,[out_end]
.eb_lp:
    cmp ecx,ebp
    jae .eb_done
    movzx eax,byte [r13+r12]
    inc r12
    mov eax,[byte_ids+rax*4]
    stosd
    inc ecx
    jmp .eb_lp
.eb_done:
    mov [out_end],rdi
.emit_next:
    mov ebx,r15d
    jmp .emit_loop

.finish:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.empty:
    mov rdi,[out_end]
    ret

; ----------------------------------------------------------------------------
; spm_decode_token_piece(rdi=token_id) -> rsi=merge_buf, rdx=len
;   Decodes <0xXX> byte tokens to raw byte and replaces U+2581 (E2 96 81) -> ' '.
; ----------------------------------------------------------------------------
spm_decode_token_piece:
    mov rax,[vstrings+rdi*8]
    lea rsi,[rax+8]
    mov rdx,[rax]
    cmp rdx,4096
    ja bad_vocab
    ; Check for <0xXX> byte token (len == 6)
    cmp rdx,6
    jne .copy_text
    cmp byte [rsi+0],'<'
    jne .copy_text
    cmp byte [rsi+1],'0'
    jne .copy_text
    cmp byte [rsi+2],'x'
    jne .copy_text
    cmp byte [rsi+5],'>'
    jne .copy_text
    mov rcx,[token_types]
    test rcx,rcx
    jz .parse_hex
    cmp dword [rcx+rdi*4],6         ; LLAMA_TOKEN_TYPE_BYTE
    jne .copy_text
.parse_hex:
    movzx eax,byte [rsi+3]
    call .hex_nibble
    jc .copy_text
    shl eax,4
    mov ecx,eax
    movzx eax,byte [rsi+4]
    call .hex_nibble
    jc .copy_text
    or eax,ecx
    mov [merge_buf],al
    lea rsi,[merge_buf]
    mov edx,1
    ret
.hex_nibble:
    cmp al,'0'
    jb .hx_bad
    cmp al,'9'
    jbe .hx_num
    cmp al,'A'
    jb .hx_bad
    cmp al,'F'
    jbe .hx_up
    cmp al,'a'
    jb .hx_bad
    cmp al,'f'
    ja .hx_bad
    sub al,'a'-10
    clc
    ret
.hx_up:
    sub al,'A'-10
    clc
    ret
.hx_num:
    sub al,'0'
    clc
    ret
.hx_bad:
    stc
    ret
.copy_text:
    add rdx,rsi                     ; rdx = end_ptr
    xor ebx,ebx                     ; out_len
.cp_lp:
    cmp rsi,rdx
    jae .cp_done
    lea rax,[rsi+3]
    cmp rax,rdx
    ja .cp_one
    cmp byte [rsi+0],0xe2
    jne .cp_one
    cmp byte [rsi+1],0x96
    jne .cp_one
    cmp byte [rsi+2],0x81
    jne .cp_one
    mov byte [merge_buf+rbx],' '
    inc ebx
    add rsi,3
    jmp .cp_lp
.cp_one:
    mov al,[rsi]
    mov [merge_buf+rbx],al
    inc ebx
    inc rsi
    jmp .cp_lp
.cp_done:
    lea rsi,[merge_buf]
    mov rdx,rbx
    ret
