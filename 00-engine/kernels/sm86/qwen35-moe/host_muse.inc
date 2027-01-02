; ============================================================================
; host_muse.inc — Host metadata, VRAM tables, and forward pass for Muse-Glimmer
;   Included from host_graph.asm. Keeps Qwen3.5 / Qwen3.8 / Qwen4 paths untouched.
; ============================================================================

%xdefine FFN_NORM      (8*28)   ; reuses HC_AN slot when is_muse != 0
%xdefine FFN_POST_NORM (8*29)   ; reuses HC_AD slot when is_muse != 0

section .rodata
muse_swa_key:       db 'attention.sliding_window',0
muse_swa_pat_key:   db 'attention.sliding_window_pattern',0
muse_logit_sc_key:  db 'logit_scale',0
muse_softcap_key:   db 'final_logit_softcapping',0
muse_fn_name:       db 'ffn_norm.weight',0
muse_fpn_name:      db 'post_ffw_norm.weight',0
muse_post_eps_val:  dd 0x322bcc77       ; 1e-8f (post_norm_eps in muse-glimmer.cpp)
muse_inv_sqrt128:   dd 0x3db504f3       ; 1.0f / sqrt(128.0f)
muse_inv_128:       dd 0x3c000000       ; 1.0f / 128.0f
muse_iq4nl_16:      db -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113

align 16
; Exact GGML IQ3_S 512-entry magnitude codebook (2048 B, MIT, llama.cpp ggml-common.h)
muse_iq3s_grid_host:
    dd 0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305
    dd 0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905
    dd 0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09
    dd 0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b
    dd 0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b
    dd 0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d
    dd 0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03
    dd 0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505
    dd 0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03
    dd 0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901
    dd 0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d
    dd 0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303
    dd 0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501
    dd 0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105
    dd 0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505
    dd 0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101
    dd 0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707
    dd 0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b
    dd 0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01
    dd 0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f
    dd 0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305
    dd 0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103
    dd 0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509
    dd 0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503
    dd 0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b
    dd 0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f
    dd 0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f
    dd 0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f
    dd 0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109
    dd 0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f
    dd 0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509
    dd 0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501
    dd 0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303
    dd 0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f
    dd 0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907
    dd 0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703
    dd 0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03
    dd 0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01
    dd 0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01
    dd 0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903
    dd 0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505
    dd 0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b
    dd 0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107
    dd 0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509
    dd 0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303
    dd 0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103
    dd 0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05
    dd 0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b
    dd 0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f
    dd 0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701
    dd 0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909
    dd 0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305
    dd 0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d
    dd 0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b
    dd 0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d
    dd 0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307
    dd 0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09
    dd 0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309
    dd 0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709
    dd 0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f
    dd 0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303
    dd 0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503
    dd 0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b
    dd 0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101

section .bss
alignb 8
muse_window:        resq 1
muse_ring_cap:      resq 1
muse_n_swa:         resq 1
muse_kv_swa_bytes:  resq 1
muse_ones_va:       resq 1
muse_iq3s_grid_va:  resq 1
muse_iq4nl_lut_va:  resq 1
muse_logit_scale:   resd 1
muse_softcap:       resd 1
muse_inv_softcap:   resd 1
muse_swa_flags:     resb 65
alignb 8

section .text
; ----------------------------------------------------------------------------
; muse_compute_kv_swa_bytes: compute muse_kv_swa_bytes for current kv_half & muse_window.
; Safe to re-call from bare-metal after auto-sizing kv_half!
; ----------------------------------------------------------------------------
muse_compute_kv_swa_bytes:
    mov rax,[kvwidth]
    imul rax,[muse_ring_cap]
    cmp byte [kv_half],2
    je .q8
%ifdef SASS_SM89_FP8
    cmp byte [kv_half],3
    je .ok                          ; FP8: 1 byte/elem
%endif
    shl rax,2
    mov cl,[kv_half]
    shr rax,cl
    jmp .ok
.q8:
    shr rax,3
    imul rax,rax,9
.ok:
    mov [muse_kv_swa_bytes],rax
    ret

; ----------------------------------------------------------------------------
; muse_init_meta: parse muse-glimmer specific GGUF keys during graph_init.
; ----------------------------------------------------------------------------
muse_init_meta:
    ; sliding_window (must be power of 2, default 2048)
    lea rdi,[muse_swa_key]
    call parameter
    test rax,rax
    jnz .have_win
    mov eax,2048
.have_win:
    mov rcx,rax
    dec rcx
    test rax,rcx
    jnz bad_shape                   ; SWA ring buffer requires power-of-2 window
    mov [muse_window],rax
    ; SWA ring capacity must hold window + CHUNK live tokens simultaneously
    ; during parallel prefill so new writes never overwrite slots still needed
    ; by earlier tokens in the same chunk.
    lea rdx,[rax+CHUNK]
.ring_pow2:
    cmp rax,rdx
    jae .ring_ok
    shl rax,1
    jmp .ring_pow2
.ring_ok:
    mov [muse_ring_cap],rax

    ; sliding_window_pattern (bool array of length nlayer; default 3 local : 1 global)
    lea rdi,[muse_swa_pat_key]
    call parameter_address
    xor ecx,ecx
    xor r8d,r8d                     ; muse_n_swa count
    test rax,rax
    jz .default_pat
    cmp dword [rax],9
    jne bad_shape
    cmp dword [rax+4],7
    jne bad_shape
    mov rdx,[rax+8]
    cmp rdx,[nlayer]
    jb bad_shape
.pat_lp:
    cmp rcx,[nlayer]
    jae .pat_done
    movzx edx,byte [rax+16+rcx]
    test edx,edx
    setnz dl
    mov [muse_swa_flags+rcx],dl
    movzx edx,dl
    add r8,rdx
    inc rcx
    jmp .pat_lp
.default_pat:
    cmp rcx,[nlayer]
    jae .pat_done
    mov eax,ecx
    and eax,3
    cmp eax,3
    setne dl
    mov [muse_swa_flags+rcx],dl
    movzx edx,dl
    add r8,rdx
    inc rcx
    jmp .default_pat
.pat_done:
    mov [muse_n_swa],r8

    ; logit_scale (f32, default 1.0)
    lea rdi,[muse_logit_sc_key]
    call parameter
    test eax,eax
    jnz .have_lsc
    mov eax,0x3f800000              ; 1.0f
.have_lsc:
    mov [muse_logit_scale],eax

    ; final_logit_softcapping (f32, default 0.0)
    lea rdi,[muse_softcap_key]
    call parameter
    mov [muse_softcap],eax
    mov dword [muse_inv_softcap],0
    test eax,0x7fffffff
    jz .no_cap
    movss xmm0,[one]
    movd xmm1,eax
    divss xmm0,xmm1
    movss [muse_inv_softcap],xmm0
.no_cap:
    jmp muse_compute_kv_swa_bytes

; ----------------------------------------------------------------------------
; muse_alloc_tables: upload iq3s_grid (2 KiB), iq4nl pair LUT (512 B),
; and (when is_muse) unit [dim] 1.0f buffer for weightless embd_norm.
; Called once inside graph_alloc.
; ----------------------------------------------------------------------------
muse_alloc_tables:
    push rbx
    push r12
    push r13
    ; 1. IQ3_S 512x u32 grid (2048 B)
    mov edi,2048
    xor esi,esi
    call alloc_checked
    mov [muse_iq3s_grid_va],rax
    mov rdi,[stage]
    lea rsi,[muse_iq3s_grid_host]
    mov edx,2048
    call stream_to_gpu
    mov rdi,[muse_iq3s_grid_va]
    mov rsi,[stage]
    mov edx,2048
    call gpu_dma_copy

    ; 2. IQ4_NL 256x u16 pair LUT (512 B) for fast DP4A k_gemv_iq4xs_mmvq
    mov edi,512
    xor esi,esi
    call alloc_checked
    mov [muse_iq4nl_lut_va],rax
    ; Build 512B pair LUT in stage buffer: for high in 0..15, low in 0..15 -> (lut[low], lut[high])
    mov rdi,[stage]
    lea rsi,[muse_iq4nl_16]
    xor ecx,ecx
.hi_lp:
    movzx r8d,byte [rsi+rcx]
    xor edx,edx
.lo_lp:
    movzx r9d,byte [rsi+rdx]
    mov [rdi],r9b
    mov [rdi+1],r8b
    add rdi,2
    inc edx
    cmp edx,16
    jb .lo_lp
    inc ecx
    cmp ecx,16
    jb .hi_lp
    sfence
    mov rdi,[muse_iq4nl_lut_va]
    mov rsi,[stage]
    mov edx,512
    call gpu_dma_copy

    ; 3. Unit [dim] f32 ones vector for Muse-Glimmer weightless embd_norm
    mov qword [muse_ones_va],0
    cmp byte [is_muse],0
    je .done
    mov rdi,[dim]
    shl rdi,2
    xor esi,esi
    call alloc_checked
    mov [muse_ones_va],rax
    mov rdi,[stage]
    mov rcx,[dim]
    mov eax,0x3f800000              ; 1.0f
    rep stosd
    sfence
    mov rdi,[muse_ones_va]
    mov rsi,[stage]
    mov rdx,[dim]
    shl rdx,2
    call gpu_dma_copy
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; emit_rmsnorm_va(rdi=x_va, rsi=w_va, rdx=y_va, rcx=batch, r8d=eps_f32)
; Runs k_rmsnorm_256 with an explicit weight GPU VA and custom epsilon.
; ----------------------------------------------------------------------------
emit_rmsnorm_va:
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov qword [decode_q_input],0
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    mov eax,[dim]
    mov [args+0x18],eax
    mov [args+0x1c],r8d
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [dim]
    divss xmm0,xmm1
    movss [args+0x20],xmm0
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_rmsnorm_256,rcx,256,48,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; ----------------------------------------------------------------------------
; emit_muse_layer(r12=layer_idx, r13=&layers[l], r14=&state_ptrs[l*2])
; Exact llama.cpp src/models/muse-glimmer.cpp decoder block!
; ----------------------------------------------------------------------------
emit_muse_layer:
    push rbx
    ; 1. Pre-attention RMSNorm (eps = rms_norm_eps = 1e-5): sx -> sx_norm
    mov rdi,[sx]
    mov rsi,[r13+AN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm

    ; 2. Q, K, V, and separate attn_gate projections (all reading sx_norm)
    mov rdi,[r13+WQ]
    mov rsi,[sx_norm]
    mov rdx,[sq]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WK]
    mov rsi,[sx_norm]
    mov rdx,[sk]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WV]
    mov rsi,[sx_norm]
    mov rdx,[sv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+Z]
    mov rsi,[sx_norm]
    mov rdx,[sz]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; 3. Fused QK-Norm + optional NORM RoPE + KV cache store (ring-buffered on SWA)
    movzx eax,byte [muse_swa_flags+r12]
    mov ebx,eax                     ; ebx = is_swa (0 or 1)
    mov ecx,0xffffffff
    mov rdx,[muse_ring_cap]
    dec rdx
    test ebx,ebx
    cmovnz ecx,edx                  ; ecx = kv_mask (ring_cap-1 if SWA, else 0xffffffff)

    ARG64_AT 0x00,[sq]              ; sq_in (in-place -> sq_out)
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sq]              ; sq_out
    ARG64_AT 0x20,[r14]             ; k_cache
    ARG64_AT 0x28,[r14+8]           ; v_cache
    WEIGHT_VA 0x30,[r13+QN]
    WEIGHT_VA 0x38,[r13+KN]
    ARG64_AT 0x40,[state_va]
    ARG32_AT 0x48,[nhead]
    ARG32_AT 0x4c,[nkv]
    mov [args+0x50],ebx             ; do_rope = is_swa
    mov [args+0x54],ecx             ; kv_mask
    ARG32_AT 0x58,[epsilon]
    mov eax,[muse_inv_128]
    mov [args+0x5c],eax
    ARG32_AT 0x60,[rope_freq+4]     ; theta^(-2/128)
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[nkv]
    add rsi,rsi
    add rsi,[nhead]
    mov edi,k_qk_norm_rope_norm_128
    mov eax,k_qk_norm_rope_norm_128_half
    cmp byte [kv_half],1
    cmove edi,eax
    mov eax,k_qk_norm_rope_norm_128_q8
    cmp byte [kv_half],2
    cmove edi,eax
%ifdef SASS_SM89_FP8
    mov eax,k_qk_norm_rope_norm_128_fp8
    cmp byte [kv_half],3
    cmove edi,eax
%endif
    OP_EX edi,rsi,128,48,1024

    ; 4. 4-Warp SWA/Global FlashDecoding (hdim=128) + contiguous sigmoid(sz) gate -> snorm
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[r14]             ; k_cache
    ARG64_AT 0x10,[r14+8]           ; v_cache
    ARG64_AT 0x18,[sz]              ; contiguous gate
    ARG64_AT 0x20,[snorm]
    ARG64_AT 0x28,[state_va]
    ARG32_AT 0x30,[nhead]
    ARG32_AT 0x34,[nkv]
    ARG32_AT 0x38,[gqa_shift]
    mov eax,[muse_inv_sqrt128]
    mov [args+0x3c],eax
    xor ecx,ecx
    mov rax,[muse_window]
    test ebx,ebx
    cmovnz ecx,eax                  ; window = muse_window if SWA, else 0 (global)
    mov [args+0x40],ecx
    mov ecx,0xffffffff
    mov rax,[muse_ring_cap]
    dec rax
    test ebx,ebx
    cmovnz ecx,eax                  ; kv_mask = ring_cap-1 if SWA, else 0xffffffff
    mov [args+0x44],ecx
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov edi,k_attn_swa_128
    mov eax,k_attn_swa_128_half
    cmp byte [kv_half],1
    cmove edi,eax
    mov eax,k_attn_swa_128_q8
    cmp byte [kv_half],2
    cmove edi,eax
%ifdef SASS_SM89_FP8
    mov eax,k_attn_swa_128_fp8
    cmp byte [kv_half],3
    cmove edi,eax
%endif
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x1400
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov rsi,[nhead]
    call launch_ex

    ; 5. WO (snorm -> sdn, NO residual add), then post_attention_norm (eps=1e-8) + residual add
    mov rdi,[r13+WO]
    mov rsi,[snorm]
    mov rdx,[sdn]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    mov rdi,[sdn]
    mov rax,[r13+PN]
    mov rsi,[rax+tensor.offset]
    add rsi,[weights]
    mov rdx,[sdn]
    mov rcx,[batch]
    mov r8d,[muse_post_eps_val]
    call emit_rmsnorm_va

    mov rdi,[sx]
    mov rsi,[sdn]
    mov rdx,[sx]
    mov rcx,[batch]
    imul rcx,[dim]
    call emit_vec_add

    ; 6. Pre-FFN norm (ffn_norm.weight, eps=1e-5): sx -> sx_norm
    mov rdi,[sx]
    mov rsi,[r13+FFN_NORM]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm

    ; 7. Dense SwiGLU FFN: Gate + Up -> SwiGLU -> sup, then DDW (sup -> sdn, NO residual add)
    ;    Note: kq_ffn_pack fuses DDW+residual directly into sx (incompatible with post_ffw_norm),
    ;    so only kq_ffn_mv (Gate+Up+SwiGLU -> sup) is safe here.
%ifndef SASS_SM120
    call kq_ffn_mv
    test eax,eax
    jnz .muse_ffn_down
%endif
    mov rdi,[r13+DG]
    mov rsi,[sx_norm]
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+DU]
    mov rsi,[sx_norm]
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rax,[ffwidth]
    mov [temp],rax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]
.muse_ffn_down:
    mov rdi,[r13+DDW]
    mov rsi,[sup]
    mov rdx,[sdn]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; 8. Post-FFN norm (post_ffw_norm.weight, eps=1e-8) + residual add into sx
    mov rdi,[sdn]
    mov rax,[r13+FFN_POST_NORM]
    mov rsi,[rax+tensor.offset]
    add rsi,[weights]
    mov rdx,[sdn]
    mov rcx,[batch]
    mov r8d,[muse_post_eps_val]
    call emit_rmsnorm_va

    mov rdi,[sx]
    mov rsi,[sdn]
    mov rdx,[sx]
    mov rcx,[batch]
    imul rcx,[dim]
    call emit_vec_add
    pop rbx
    ret

; ----------------------------------------------------------------------------
; emit_muse_logit_post: apply logit_scale and final_logit_softcapping in-place.
; ----------------------------------------------------------------------------
emit_muse_logit_post:
    ARG64_AT 0x00,[logits]
    ARG32_AT 0x08,[vocab]
    ARG32_AT 0x0c,[muse_logit_scale]
    ARG32_AT 0x10,[muse_softcap]
    ARG32_AT 0x14,[muse_inv_softcap]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[vocab]
    add rsi,255
    shr rsi,8
    OP_EX k_logit_scale_softcap,rsi,256,32,1024
    ret
