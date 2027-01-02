; ============================================================================
; host_generic.inc — Unified Host Metadata, VRAM Tables & Forward Pass for
;   Tier 1 & Tier 2 General LLM Architectures:
;     Tier 1: llama (1), mistral3 (2), qwen2 (3), qwen3 (4), qwen3moe (5),
;             smollm3 (6), olmo2 (7), granite/granitemoe (8), cohere2 (9)
;     Tier 2: phi3 (10), gemma2 (11), gemma3 (12), glm4/glm4moe (13), gpt-oss (14)
;   Included from host_graph.asm. Keeps Qwen3.5 / Qwen3.8 / Qwen4 / Muse
;   paths 100% untouched when gen_arch == 0.
; ============================================================================

%define GEN_NONE        0
%define GEN_LLAMA       1
%define GEN_MISTRAL3    2
%define GEN_QWEN2       3
%define GEN_QWEN3       4
%define GEN_QWEN3MOE    5
%define GEN_SMOLLM3     6
%define GEN_OLMO2       7
%define GEN_GRANITE     8
%define GEN_COHERE2     9
%define GEN_PHI3        10
%define GEN_GEMMA2      11
%define GEN_GEMMA3      12
%define GEN_GLM4        13
%define GEN_GPTOSS      14

; Reuse slots 28..38 in layers[l] (free whenever !is_qwen4)
%xdefine GEN_BQ         (8*30)
%xdefine GEN_BK         (8*31)
%xdefine GEN_BV         (8*32)
%xdefine GEN_BO         (8*33)
%xdefine GEN_SINK       (8*34)
%xdefine GEN_BR         (8*35)
%xdefine GEN_BGE        (8*36)
%xdefine GEN_BUE        (8*37)
%xdefine GEN_BDE        (8*38)

section .rodata
gen_emb_scale_key:      db 'embedding_scale',0
gen_res_scale_key:      db 'residual_scale',0
gen_attn_scale_key:     db 'attention.scale',0
gen_logit_scale_key:    db 'logit_scale',0
gen_no_rope_key:        db 'rope.no_rope_layer',0
gen_rope_freqs_name:    db 'rope_freqs.weight',0
gen_bq_name:            db 'attn_q.bias',0
gen_bk_name:            db 'attn_k.bias',0
gen_bv_name:            db 'attn_v.bias',0
gen_bo_name:            db 'attn_output.bias',0
gen_sink_name:          db 'attn_sinks.weight',0
gen_br_name:            db 'ffn_gate_inp.bias',0
gen_bge_name:           db 'ffn_gate_exps.bias',0
gen_bue_name:           db 'ffn_up_exps.bias',0
gen_bde_name:           db 'ffn_down_exps.bias',0
gen_qpas_key:           db 'attention.query_pre_attn_scalar',0
gen_attn_sc_key:        db 'attn_logit_softcapping',0
gen_final_sc_key:       db 'final_logit_softcapping',0
gen_theta_loc_key:      db 'rope.freq_base_local',0
gen_theta_swa_key:      db 'rope.freq_base_swa',0
gen_rope_sc_type_key:   db 'rope.scaling.type',0
gen_rope_sc_fac_key:    db 'rope.scaling.factor',0
gen_rope_orig_ctx_key:  db 'rope.scaling.original_context_length',0
gen_rope_dim_sec_key:   db 'rope.dimension_sections',0
gen_str_linear:         db 'linear',0
gen_str_yarn:           db 'yarn',0
gen_dense_ff_key:       db 'feed_forward_length',0
gen_f_10000:            dd 10000.0
gen_f_gptoss_alpha:     dd 1.702
gen_f_gptoss_limit:     dd 7.0
gen_f_0p1:              dd 0.1
gen_f_0p5:              dd 0.5
gen_f_0p001:            dd 0.001
gen_f_2pi:              dd 6.28318530718
gen_f_64pi:             dd 201.061929830

section .bss
alignb 8
gen_gqa_ratio:          resq 1
gen_window:             resq 1
gen_ring_cap:           resq 1
gen_n_swa:              resq 1
gen_kv_swa_bytes:       resq 1
gen_dense_ffwidth:      resq 1
gen_rope_freqs_t:       resq 1
gen_inv_freq_va:        resq 1
gen_inv_freq_local_va:  resq 1
gen_inv_hdim:           resd 1
gen_attn_scale:         resd 1
gen_emb_scale:          resd 1
gen_res_scale:          resd 1
gen_logit_scale:        resd 1
gen_logit_softcap:      resd 1
gen_inv_logit_softcap:  resd 1
gen_attn_softcap:       resd 1
gen_inv_attn_softcap:   resd 1
gen_rope_mode:          resd 1
gen_theta_local:        resd 1
gen_rope_lin_scale:     resd 1
gen_rope_yarn_factor:   resd 1
gen_rope_orig_ctx:      resd 1
gen_swa_flags:          resb 65
gen_layer_rope:         resb 65
alignb 8
gen_tmp_f64:            resq 1
gen_tmp_i32:            resd 1
alignb 8

section .text

; ----------------------------------------------------------------------------
; gen_compute_kv_swa_bytes: compute gen_kv_swa_bytes for current kv_half & gen_ring_cap.
; Safe to re-call from bare-metal after auto-sizing kv_half!
; ----------------------------------------------------------------------------
gen_compute_kv_swa_bytes:
    mov rax,[kvwidth]
    imul rax,[gen_ring_cap]
    cmp byte [kv_half],2
    je .q8
%ifdef SASS_SM89_FP8
    cmp byte [kv_half],3
    je .ok
%endif
    shl rax,2
    mov cl,[kv_half]
    shr rax,cl
    jmp .ok
.q8:
    shr rax,3
    imul rax,rax,9
.ok:
    mov [gen_kv_swa_bytes],rax
    ret

; ----------------------------------------------------------------------------
; gen_fill_inv_freq(rdi=dst_f32, esi=rot, xmm0=theta_f32, rdx=rope_freqs_ptr_or_0)
;   Computes dst[k] = theta^(-2k/rot) / (rf ? rf[k] : 1.0) in 80-bit x87 precision.
; ----------------------------------------------------------------------------
gen_fill_inv_freq:
    push rbx
    push r12
    push r13
    mov r12,rdi                     ; dst_f32
    mov r13,rdx                     ; rope_freqs f32* or 0
    mov ecx,esi
    shr ecx,1                       ; half = rot / 2
    movss [gen_tmp_i32],xmm0        ; store theta f32
    mov [gen_tmp_f64],esi           ; store rot u32
    xor ebx,ebx                     ; k = 0
.lp:
    cmp ebx,ecx
    jae .done
    ; Compute exponent e = (-2.0 * k / rot) * log2(theta)
    mov eax,ebx
    add eax,eax
    neg eax
    mov [gen_tmp_f64+4],eax         ; -2*k (i32)
    fild dword [gen_tmp_f64+4]      ; st0 = -2*k
    fild dword [gen_tmp_f64]        ; st0 = rot, st1 = -2*k
    fdivp st1,st0                   ; st0 = -2*k / rot
    fld dword [gen_tmp_i32]         ; st0 = theta, st1 = -2*k / rot
    fyl2x                           ; st0 = (-2*k / rot) * log2(theta)
    ; Compute 2^st0 via frndint + f2xm1 + fscale
    fld st0                         ; st0 = e, st1 = e
    frndint                         ; st0 = int(e), st1 = e
    fsub st1,st0                    ; st1 = frac(e) in [-1, 1]
    fxch                            ; st0 = frac(e), st1 = int(e)
    f2xm1                           ; st0 = 2^frac - 1
    fld1
    faddp st1,st0                   ; st0 = 2^frac
    fscale                          ; st0 = 2^e, st1 = int(e)
    fstp st1                        ; st0 = 2^e
    test r13,r13
    jz .no_rf
    fld dword [r13+rbx*4]
    fdivp st1,st0                   ; st0 = 2^e / rope_freqs[k]
.no_rf:
    fstp dword [r12+rbx*4]
    inc ebx
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; gen_init_meta: parse architecture-specific metadata during graph_init.
; ----------------------------------------------------------------------------
gen_init_meta:
    ; inv_hdim = 1.0f / float(hdim)
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [hdim]
    divss xmm0,xmm1
    movss [gen_inv_hdim],xmm0

    ; Default attn_scale = 1.0f / sqrt(float(hdim))
    cvtsi2ss xmm1,qword [hdim]
    sqrtss xmm1,xmm1
    movss xmm0,[one]
    divss xmm0,xmm1
    movss [gen_attn_scale],xmm0

    ; Defaults
    mov eax,0x3f800000              ; 1.0f
    mov [gen_emb_scale],eax
    mov [gen_res_scale],eax
    mov [gen_logit_scale],eax
    mov dword [gen_logit_softcap],0
    mov dword [gen_inv_logit_softcap],0
    mov dword [gen_attn_softcap],0
    mov dword [gen_inv_attn_softcap],0
    mov dword [gen_theta_local],0
    mov dword [gen_rope_lin_scale],0x3f800000 ; 1.0f (divided if rope.scaling.type == "linear")
    mov dword [gen_rope_yarn_factor],0        ; 0.0f (disabled unless rope.scaling.type == "yarn")
    mov dword [gen_rope_orig_ctx],4096
    mov qword [gen_window],0
    mov qword [gen_ring_cap],0
    mov qword [gen_n_swa],0
    mov qword [gen_kv_swa_bytes],0
    ; Dense FFN width (for hybrid dense+MoE like glm4moe where leading layers are dense)
    lea rdi,[gen_dense_ff_key]
    call parameter
    test rax,rax
    jnz .have_dff
    mov rax,[ffwidth]
.have_dff:
    mov [gen_dense_ffwidth],rax

    ; Optional rope_freqs.weight tensor (Llama 3 / Phi-3 LongRoPE)
    lea rdi,[gen_rope_freqs_name]
    call gg_tensor
    mov [gen_rope_freqs_t],rax

    ; Optional linear or YaRN RoPE scaling
    lea rdi,[gen_rope_sc_type_key]
    call parameter_address
    test rax,rax
    jz .no_lin_rope
    cmp dword [rax],8
    jne .no_lin_rope
    lea rsi,[rax+4]
    lea rdi,[gen_str_linear]
    call gg_equal
    je .rope_is_linear
    lea rdi,[gen_str_yarn]
    call gg_equal
    jne .no_lin_rope
    ; YaRN scaling: factor + original_context_length + mscale = 0.1*ln(factor)+1
    lea rdi,[gen_rope_sc_fac_key]
    call parameter
    test eax,0x7fffffff
    jz .no_lin_rope
    mov [gen_rope_yarn_factor],eax
    lea rdi,[gen_rope_orig_ctx_key]
    call parameter
    test eax,eax
    jz .yarn_def_ctx
    mov [gen_rope_orig_ctx],eax
.yarn_def_ctx:
    ; If factor > 1.0, scale gen_attn_scale by mscale^2 (equivalent to Q*mscale, K*mscale)
    movss xmm0,[gen_rope_yarn_factor]
    ucomiss xmm0,[one]
    jbe .no_lin_rope
    fldln2
    fld dword [gen_rope_yarn_factor]
    fyl2x                           ; ln(factor)
    fmul dword [gen_f_0p1]
    fld1
    faddp st1,st0                   ; mscale = 0.1*ln(factor) + 1.0
    fmul st0,st0                    ; mscale^2
    fmul dword [gen_attn_scale]
    fstp dword [gen_attn_scale]
    jmp .no_lin_rope
.rope_is_linear:
    lea rdi,[gen_rope_sc_fac_key]
    call parameter
    test eax,0x7fffffff
    jz .no_lin_rope
    mov [gen_rope_lin_scale],eax
.no_lin_rope:

    ; Default RoPE mode by architecture
    movzx eax,byte [gen_arch]
    mov edx,1                       ; default NORM (2i, 2i+1)
    cmp eax,GEN_GLM4
    jne .chk_neox_arch
    ; GLM-4V / GLM-OCR with rope.dimension_sections (M-RoPE) uses NEOX
    lea rdi,[gen_rope_dim_sec_key]
    call parameter_address
    test rax,rax
    jnz .neox
.chk_neox_arch:
    cmp eax,GEN_QWEN2
    je .neox
    cmp eax,GEN_QWEN3
    je .neox
    cmp eax,GEN_QWEN3MOE
    je .neox
    cmp eax,GEN_PHI3
    je .neox
    cmp eax,GEN_GEMMA2
    je .neox
    cmp eax,GEN_GEMMA3
    je .neox
    cmp eax,GEN_GPTOSS
    je .neox
    jmp .mode_set
.neox:
    mov edx,2                       ; NEOX (i, i+rot/2)
.mode_set:
    mov [gen_rope_mode],edx

    ; Initialize per-layer swa=0, rope=gen_rope_mode
    xor ecx,ecx
.init_l:
    cmp rcx,[nlayer]
    jae .init_l_done
    mov byte [gen_swa_flags+rcx],0
    mov [gen_layer_rope+rcx],dl
    inc rcx
    jmp .init_l
.init_l_done:

    ; Architecture-specific overrides
    movzx eax,byte [gen_arch]
    cmp eax,GEN_SMOLLM3
    je .meta_smollm3
    cmp eax,GEN_GRANITE
    je .meta_granite
    cmp eax,GEN_COHERE2
    je .meta_cohere2
    cmp eax,GEN_GEMMA2
    je .meta_gemma2
    cmp eax,GEN_GEMMA3
    je .meta_gemma3
    cmp eax,GEN_GPTOSS
    je .meta_gptoss
    ret

.meta_smollm3:
    ; SmolLM3: rope.no_rope_layer array (0 = NoPE, non-zero = RoPE); default (l+1)%4 == 0 -> NoPE
    lea rdi,[gen_no_rope_key]
    call parameter_address
    xor ecx,ecx
    test rax,rax
    jz .smol_def
    cmp dword [rax],9
    jne bad_shape
    mov r8d,[rax+4]                 ; elem type: 4/5 (u32/i32) or 7 (bool)
    mov rdx,[rax+8]
    cmp rdx,[nlayer]
    jb bad_shape
.smol_arr:
    cmp rcx,[nlayer]
    jae .smol_done
    cmp r8d,7
    je .smol_bool
    mov edx,[rax+16+rcx*4]
    jmp .smol_set
.smol_bool:
    movzx edx,byte [rax+16+rcx]
.smol_set:
    test edx,edx
    setnz dl
    mov [gen_layer_rope+rcx],dl
    inc rcx
    jmp .smol_arr
.smol_def:
    cmp rcx,[nlayer]
    jae .smol_done
    lea eax,[ecx+1]
    and eax,3
    test eax,eax
    setnz dl
    mov [gen_layer_rope+rcx],dl
    inc rcx
    jmp .smol_def
.smol_done:
    ret

.meta_granite:
    ; Granite: embedding_scale, residual_scale, attention.scale, logit_scale (DIVIDE!)
    lea rdi,[gen_emb_scale_key]
    call parameter
    test eax,eax
    jz .gr_no_emb
    mov [gen_emb_scale],eax
.gr_no_emb:
    lea rdi,[gen_res_scale_key]
    call parameter
    test eax,eax
    jz .gr_no_res
    mov [gen_res_scale],eax
.gr_no_res:
    lea rdi,[gen_attn_scale_key]
    call parameter
    test eax,eax
    jz .gr_no_attn
    mov [gen_attn_scale],eax
.gr_no_attn:
    lea rdi,[gen_logit_scale_key]
    call parameter
    test eax,0x7fffffff
    jz .gr_done
    ; Granite divides logits by logit_scale -> store 1.0f / logit_scale!
    movss xmm0,[one]
    movd xmm1,eax
    divss xmm0,xmm1
    movss [gen_logit_scale],xmm0
.gr_done:
    ret

.meta_cohere2:
    ; Cohere2: sliding_window (default 4096), sliding_window_pattern (default 3:1),
    ; SWA layers use NORM RoPE (1), global layers use NoPE (0), logit_scale (MULTIPLY!)
    lea rdi,[muse_swa_key]
    call parameter
    test rax,rax
    jnz .c2_win
    mov eax,4096
.c2_win:
    mov [gen_window],rax
    lea rdx,[rax+CHUNK]
    mov rax,1
.c2_pow2:
    cmp rax,rdx
    jae .c2_ring_ok
    shl rax,1
    jmp .c2_pow2
.c2_ring_ok:
    mov [gen_ring_cap],rax

    lea rdi,[muse_swa_pat_key]
    call parameter_address
    xor ecx,ecx
    xor r8d,r8d
    test rax,rax
    jz .c2_def_pat
    cmp dword [rax],9
    jne bad_shape
    cmp dword [rax+4],7
    jne bad_shape
    mov rdx,[rax+8]
    cmp rdx,[nlayer]
    jb bad_shape
.c2_pat:
    cmp rcx,[nlayer]
    jae .c2_pat_done
    movzx edx,byte [rax+16+rcx]
    test edx,edx
    setnz dl
    mov [gen_swa_flags+rcx],dl
    mov [gen_layer_rope+rcx],dl     ; SWA -> NORM (1), Global -> NoPE (0)
    movzx edx,dl
    add r8,rdx
    inc rcx
    jmp .c2_pat
.c2_def_pat:
    cmp rcx,[nlayer]
    jae .c2_pat_done
    mov eax,ecx
    and eax,3
    cmp eax,3
    setne dl
    mov [gen_swa_flags+rcx],dl
    mov [gen_layer_rope+rcx],dl
    movzx edx,dl
    add r8,rdx
    inc rcx
    jmp .c2_def_pat
.c2_pat_done:
    mov [gen_n_swa],r8

    lea rdi,[gen_logit_scale_key]
    call parameter
    test eax,0x7fffffff
    jz .c2_no_ls
    mov [gen_logit_scale],eax
.c2_no_ls:
    jmp gen_compute_kv_swa_bytes

; Shared helper for Gemma 2 / Gemma 3: emb_scale=sqrt(dim), query_pre_attn_scalar, softcaps
.meta_gemma_common:
    cvtsi2ss xmm0,qword [dim]
    sqrtss xmm0,xmm0
    movss [gen_emb_scale],xmm0
    lea rdi,[gen_qpas_key]
    call parameter
    test eax,0x7fffffff
    jz .gm_chk_asc
    movd xmm1,eax
    sqrtss xmm1,xmm1
    movss xmm0,[one]
    divss xmm0,xmm1
    movss [gen_attn_scale],xmm0
    jmp .gm_chk_caps
.gm_chk_asc:
    lea rdi,[gen_attn_scale_key]
    call parameter
    test eax,0x7fffffff
    jz .gm_chk_caps
    mov [gen_attn_scale],eax
.gm_chk_caps:
    lea rdi,[gen_attn_sc_key]
    call parameter
    test eax,0x7fffffff
    jz .gm_no_asc
    mov [gen_attn_softcap],eax
    movss xmm0,[one]
    movd xmm1,eax
    divss xmm0,xmm1
    movss [gen_inv_attn_softcap],xmm0
.gm_no_asc:
    lea rdi,[gen_final_sc_key]
    call parameter
    test eax,0x7fffffff
    jz .gm_no_fsc
    mov [gen_logit_softcap],eax
    movss xmm0,[one]
    movd xmm1,eax
    divss xmm0,xmm1
    movss [gen_inv_logit_softcap],xmm0
.gm_no_fsc:
    ret

.meta_gemma2:
    call .meta_gemma_common
    ; Gemma 2: 1:1 SWA/global (even layers SWA), default window=4096
    lea rdi,[muse_swa_key]
    call parameter
    test rax,rax
    jnz .g2_win
    mov eax,4096
.g2_win:
    mov [gen_window],rax
    lea rdx,[rax+CHUNK]
    mov rax,1
.g2_pow2:
    cmp rax,rdx
    jae .g2_ring_ok
    shl rax,1
    jmp .g2_pow2
.g2_ring_ok:
    mov [gen_ring_cap],rax
    lea rdi,[muse_swa_pat_key]
    call parameter_address
    xor ecx,ecx
    xor r8d,r8d
    test rax,rax
    jz .g2_def_pat
    cmp dword [rax],9
    jne bad_shape
    cmp dword [rax+4],7
    jne bad_shape
    mov rdx,[rax+8]
    cmp rdx,[nlayer]
    jb bad_shape
.g2_pat:
    cmp rcx,[nlayer]
    jae .g2_pat_done
    movzx edx,byte [rax+16+rcx]
    test edx,edx
    setnz dl
    mov [gen_swa_flags+rcx],dl
    movzx edx,dl
    add r8,rdx
    inc rcx
    jmp .g2_pat
.g2_def_pat:
    cmp rcx,[nlayer]
    jae .g2_pat_done
    mov eax,ecx
    and eax,1
    xor eax,1                       ; even -> SWA (1), odd -> global (0)
    mov [gen_swa_flags+rcx],al
    add r8,rax
    inc rcx
    jmp .g2_def_pat
.g2_pat_done:
    mov [gen_n_swa],r8
    jmp gen_compute_kv_swa_bytes

.meta_gemma3:
    call .meta_gemma_common
    ; Gemma 3: 5:1 SWA/global (l % 6 != 5 -> SWA), default window=1024, dual RoPE theta_swa=10000
    lea rdi,[gen_theta_swa_key]
    call parameter
    test eax,0x7fffffff
    jnz .g3_tl_ok
    lea rdi,[gen_theta_loc_key]
    call parameter
    test eax,0x7fffffff
    jnz .g3_tl_ok
    mov eax,[gen_f_10000]
.g3_tl_ok:
    mov [gen_theta_local],eax
    lea rdi,[muse_swa_key]
    call parameter
    test rax,rax
    jnz .g3_win
    mov eax,1024
.g3_win:
    mov [gen_window],rax
    lea rdx,[rax+CHUNK]
    mov rax,1
.g3_pow2:
    cmp rax,rdx
    jae .g3_ring_ok
    shl rax,1
    jmp .g3_pow2
.g3_ring_ok:
    mov [gen_ring_cap],rax
    lea rdi,[muse_swa_pat_key]
    call parameter_address
    xor ecx,ecx
    xor r8d,r8d
    test rax,rax
    jz .g3_def_pat
    cmp dword [rax],9
    jne bad_shape
    cmp dword [rax+4],7
    jne bad_shape
    mov rdx,[rax+8]
    cmp rdx,[nlayer]
    jb bad_shape
.g3_pat:
    cmp rcx,[nlayer]
    jae .g3_pat_done
    movzx edx,byte [rax+16+rcx]
    test edx,edx
    setnz dl
    mov [gen_swa_flags+rcx],dl
    movzx edx,dl
    add r8,rdx
    inc rcx
    jmp .g3_pat
.g3_def_pat:
    cmp rcx,[nlayer]
    jae .g3_pat_done
    mov eax,ecx
    xor edx,edx
    mov r9d,6
    div r9d
    cmp edx,5
    setne al                        ; l % 6 != 5 -> SWA (1), l % 6 == 5 -> global (0)
    movzx eax,al
    mov [gen_swa_flags+rcx],al
    add r8,rax
    inc rcx
    jmp .g3_def_pat
.g3_pat_done:
    mov [gen_n_swa],r8
    jmp gen_compute_kv_swa_bytes

.meta_gptoss:
    ; GPT-OSS: 1:1 SWA/global (even -> SWA), default window=128
    lea rdi,[muse_swa_key]
    call parameter
    test rax,rax
    jnz .go_win
    mov eax,128
.go_win:
    mov [gen_window],rax
    lea rdx,[rax+CHUNK]
    mov rax,1
.go_pow2:
    cmp rax,rdx
    jae .go_ring_ok
    shl rax,1
    jmp .go_pow2
.go_ring_ok:
    mov [gen_ring_cap],rax
    lea rdi,[muse_swa_pat_key]
    call parameter_address
    xor ecx,ecx
    xor r8d,r8d
    test rax,rax
    jz .go_def_pat
    cmp dword [rax],9
    jne bad_shape
    cmp dword [rax+4],7
    jne bad_shape
    mov rdx,[rax+8]
    cmp rdx,[nlayer]
    jb bad_shape
.go_pat:
    cmp rcx,[nlayer]
    jae .go_pat_done
    movzx edx,byte [rax+16+rcx]
    test edx,edx
    setnz dl
    mov [gen_swa_flags+rcx],dl
    movzx edx,dl
    add r8,rdx
    inc rcx
    jmp .go_pat
.go_def_pat:
    cmp rcx,[nlayer]
    jae .go_pat_done
    mov eax,ecx
    and eax,1
    xor eax,1
    mov [gen_swa_flags+rcx],al
    add r8,rax
    inc rcx
    jmp .go_def_pat
.go_pat_done:
    mov [gen_n_swa],r8
    jmp gen_compute_kv_swa_bytes

; ----------------------------------------------------------------------------
; gen_init_layer: load & validate extra per-layer tensors for gen_arch != 0.
;   Called from graph_init .layer with r12=layer_idx, r13=&layers[l], r14=blk.N. suffix ptr.
; ----------------------------------------------------------------------------
gen_init_layer:
    ; Load optional ffn_norm.weight, post_ffw_norm.weight, attn_{q,k,v,output}.bias
    %macro GEN_OPT_FIELD 2
        mov rdi,r14
        lea rsi,[%2]
        call append_str
        lea rdi,[keybuf]
        call gg_tensor
        mov [r13+%1],rax
    %endmacro
    GEN_OPT_FIELD FFN_NORM,muse_fn_name
    GEN_OPT_FIELD FFN_POST_NORM,muse_fpn_name
    GEN_OPT_FIELD GEN_BQ,gen_bq_name
    GEN_OPT_FIELD GEN_BK,gen_bk_name
    GEN_OPT_FIELD GEN_BV,gen_bv_name
    GEN_OPT_FIELD GEN_BO,gen_bo_name
    GEN_OPT_FIELD GEN_SINK,gen_sink_name
    GEN_OPT_FIELD GEN_BR,gen_br_name
    GEN_OPT_FIELD GEN_BGE,gen_bge_name
    GEN_OPT_FIELD GEN_BUE,gen_bue_name
    GEN_OPT_FIELD GEN_BDE,gen_bde_name

    ; Optional fused attn_qkv.weight (Phi-3 / Phi-4): slice into WQ / WK / WV
    cmp qword [r13+WQ],0
    jne .have_qkv
    mov rdi,[r13+QKV]
    test rdi,rdi
    jz bad_shape
    mov rcx,[kvwidth]
    add rcx,rcx
    add rcx,[qwidth]
    SHAPE [r13+QKV],[dim],rcx,1
    mov rdi,[r13+QKV]
    xor esi,esi
    mov edx,[qwidth]
    call gg_make_slice
    mov [r13+WQ],rax
    mov rdi,[r13+QKV]
    mov esi,[qwidth]
    mov edx,[kvwidth]
    call gg_make_slice
    mov [r13+WK],rax
    mov rdi,[r13+QKV]
    mov esi,[qwidth]
    add esi,[kvwidth]
    mov edx,[kvwidth]
    call gg_make_slice
    mov [r13+WV],rax
    mov qword [r13+QKV],0           ; clear QKV so graph_alloc treats this as an attention layer!
.have_qkv:
    ; Validate core projection shapes
    SHAPE [r13+WQ],[dim],[qwidth],1
    SHAPE [r13+WK],[dim],[kvwidth],1
    SHAPE [r13+WV],[dim],[kvwidth],1
    SHAPE [r13+WO],[qwidth],[dim],1

    ; GPT-OSS real GGUFs store pre-FFN norm in post_attention_norm.weight with no ffn_norm.weight
    cmp byte [gen_arch],GEN_GPTOSS
    jne .not_gptoss_norm
    cmp qword [r13+FFN_NORM],0
    jne .not_gptoss_norm
    mov rax,[r13+PN]
    test rax,rax
    jz .not_gptoss_norm
    mov [r13+FFN_NORM],rax
    mov qword [r13+PN],0
.not_gptoss_norm:
    ; Validate norms depending on arch
    movzx eax,byte [gen_arch]
    cmp eax,GEN_OLMO2
    je .olmo2_norms
    ; Pre-attention norm required
    SHAPE [r13+AN],[dim],1,1,1
    ; Pre-FFN norm required except cohere2 (parallel attn+FFN shares attn_norm)
    cmp byte [gen_arch],GEN_COHERE2
    je .chk_opt_post
    SHAPE [r13+FFN_NORM],[dim],1,1,1
.chk_opt_post:
    cmp qword [r13+PN],0
    je .chk_opt_pfn
    SHAPE [r13+PN],[dim],1,1,1
.chk_opt_pfn:
    cmp qword [r13+FFN_POST_NORM],0
    je .chk_opt_qk
    SHAPE [r13+FFN_POST_NORM],[dim],1,1,1
    jmp .chk_opt_qk

.olmo2_norms:
    ; OLMo 2: post_attention_norm, post_ffw_norm, full-width Q/K norms ([qwidth], [kvwidth])
    SHAPE [r13+PN],[dim],1,1,1
    SHAPE [r13+FFN_POST_NORM],[dim],1,1,1
    SHAPE [r13+QN],[qwidth],1,1,1
    SHAPE [r13+KN],[kvwidth],1,1,1
    jmp .chk_biases

.chk_opt_qk:
    cmp qword [r13+QN],0
    je .chk_biases
    SHAPE [r13+QN],[hdim],1,1,1
    SHAPE [r13+KN],[hdim],1,1,1

.chk_biases:
    cmp qword [r13+GEN_BQ],0
    je .chk_bo
    SHAPE [r13+GEN_BQ],[qwidth],1,1,1
    SHAPE [r13+GEN_BK],[kvwidth],1,1,1
    SHAPE [r13+GEN_BV],[kvwidth],1,1,1
.chk_bo:
    cmp qword [r13+GEN_BO],0
    je .chk_sink
    SHAPE [r13+GEN_BO],[dim],1,1,1
.chk_sink:
    cmp qword [r13+GEN_SINK],0
    je .chk_ffn
    SHAPE [r13+GEN_SINK],[nhead],1,1,1

.chk_ffn:
    ; Per-layer MoE vs dense dispatch (supports hybrid dense+MoE like glm4moe!)
    cmp qword [r13+ROUTER],0
    je .dense_ffn
    SHAPE [r13+ROUTER],[dim],[experts],1
    cmp qword [r13+GEN_BR],0
    je .chk_exps
    SHAPE [r13+GEN_BR],[experts],1,1,1
.chk_exps:
    SHAPE [r13+EG],[dim],[ffwidth],[experts],0,expert_gate_up_types
    SHAPE [r13+EU],[dim],[ffwidth],[experts],0,expert_gate_up_types
    SHAPE [r13+ED],[ffwidth],[dim],[experts],0,expert_down_types
    cmp qword [r13+GEN_BGE],0
    je .chk_shared
    SHAPE [r13+GEN_BGE],[ffwidth],[experts],1,1
    SHAPE [r13+GEN_BUE],[ffwidth],[experts],1,1
    SHAPE [r13+GEN_BDE],[dim],[experts],1,1
.chk_shared:
    ; Optional shared expert
    cmp qword [sharedwidth],0
    je .done
    SHAPE [r13+SG],[dim],[sharedwidth],1
    SHAPE [r13+SU],[dim],[sharedwidth],1
    SHAPE [r13+SD],[sharedwidth],[dim],1
    ret
.dense_ffn:
    ; Optional fused ffn_up.weight (Phi-3 / Phi-4): [dim, 2*ffwidth] -> slice DG / DU
    mov rbx,[gen_dense_ffwidth]
    cmp qword [r13+DG],0
    jne .dense_split
    mov rdi,[r13+DU]
    test rdi,rdi
    jz bad_shape
    mov rcx,rbx
    add rcx,rcx
    SHAPE [r13+DU],[dim],rcx,1
    mov rdi,[r13+DU]
    xor esi,esi
    mov edx,ebx
    call gg_make_slice
    mov [r13+DG],rax
    mov rdi,[r13+DU]
    mov esi,ebx
    mov edx,ebx
    call gg_make_slice
    mov [r13+DU],rax
.dense_split:
    SHAPE [r13+DG],[dim],rbx,1
    SHAPE [r13+DU],[dim],rbx,1
    SHAPE [r13+DDW],rbx,[dim],1
.done:
    ret

; ----------------------------------------------------------------------------
; gen_alloc_tables: upload precomputed FP32 inv_freq table(s) to VRAM.
; ----------------------------------------------------------------------------
gen_alloc_tables:
    mov qword [gen_inv_freq_va],0
    mov qword [gen_inv_freq_local_va],0
    cmp byte [gen_arch],0
    je .done
    mov edi,1024                    ; 512 B global + 512 B optional local
    xor esi,esi
    call alloc_checked
    mov [gen_inv_freq_va],rax
    add rax,512
    mov [gen_inv_freq_local_va],rax
    ; Compute global inv_freq into stage[0..511]
    mov rdi,[stage]
    mov esi,[rope_dim]
    movss xmm0,[theta]
    xor edx,edx
    mov rax,[gen_rope_freqs_t]
    test rax,rax
    jz .no_rf
    mov rdx,[rax+tensor.offset]
    add rdx,[data_base]
.no_rf:
    call gen_fill_inv_freq
    ; Apply linear RoPE scaling factor (inv_freq[k] /= gen_rope_lin_scale) on global table
    cmp dword [gen_rope_lin_scale],0x3f800000
    je .no_lin_div
    mov rdi,[stage]
    mov ecx,[rope_dim]
    shr ecx,1
    movss xmm1,[gen_rope_lin_scale]
    xor eax,eax
.lin_div_lp:
    cmp eax,ecx
    jae .no_lin_div
    movss xmm0,[rdi+rax*4]
    divss xmm0,xmm1
    movss [rdi+rax*4],xmm0
    inc eax
    jmp .lin_div_lp
.no_lin_div:
    ; Optional YaRN frequency ramp interpolation on global inv_freq table
    movss xmm0,[gen_rope_yarn_factor]
    ucomiss xmm0,[one]
    jbe .no_yarn_div
    ; Compute corr_dim(beta_fast=32) -> low (floor, >= 0) and corr_dim(beta_slow=1) -> high (ceil, <= half-1)
    ; log2(theta) in st0 kept on stack? Compute sequentially cleanly into gen_tmp_i32.
    fild dword [gen_rope_orig_ctx]
    fdiv dword [gen_f_64pi]         ; orig_ctx / (32 * 2*pi)
    fld1
    fxch
    fyl2x                           ; log2(orig_ctx / 64pi)
    fld1
    fld dword [theta]
    fyl2x                           ; log2(theta)
    fdivp st1,st0                   ; ln(orig_ctx / 64pi) / ln(theta)
    fild dword [rope_dim]
    fmulp st1,st0
    fmul dword [gen_f_0p5]
    fstp dword [gen_tmp_i32]        ; raw_low (f32)
    movss xmm0,[gen_tmp_i32]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .yarn_low_zero
    cvttss2si r8d,xmm0              ; floor(raw_low) since raw_low > 0
    jmp .yarn_low_ok
.yarn_low_zero:
    xor r8d,r8d
.yarn_low_ok:
    fild dword [gen_rope_orig_ctx]
    fdiv dword [gen_f_2pi]          ; orig_ctx / (1 * 2*pi)
    fld1
    fxch
    fyl2x                           ; log2(orig_ctx / 2pi)
    fld1
    fld dword [theta]
    fyl2x                           ; log2(theta)
    fdivp st1,st0
    fild dword [rope_dim]
    fmulp st1,st0
    fmul dword [gen_f_0p5]
    fstp dword [gen_tmp_i32]        ; raw_high (f32)
    movss xmm0,[gen_tmp_i32]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .yarn_high_zero
    cvttss2si r9d,xmm0
    cvtsi2ss xmm1,r9d
    ucomiss xmm1,xmm0
    jae .yarn_high_clamp
    inc r9d                         ; ceil(raw_high)
    jmp .yarn_high_clamp
.yarn_high_zero:
    xor r9d,r9d
.yarn_high_clamp:
    mov ecx,[rope_dim]
    shr ecx,1                       ; half = rot / 2
    lea eax,[ecx-1]
    cmp r9d,eax
    jle .yarn_high_ok
    mov r9d,eax
.yarn_high_ok:
    ; span = max(float(high - low), 0.001f) -> xmm2
    mov eax,r9d
    sub eax,r8d
    cvtsi2ss xmm2,eax
    maxss xmm2,[gen_f_0p001]
    cvtsi2ss xmm3,r8d               ; float(low)
    movss xmm4,[one]
    divss xmm4,[gen_rope_yarn_factor] ; inv_factor = 1 / factor
    movss xmm5,[one]                ; 1.0f
    xorps xmm6,xmm6                 ; 0.0f
    mov rdi,[stage]
    xor eax,eax
.yarn_lp:
    cmp eax,ecx
    jae .no_yarn_div
    cvtsi2ss xmm0,eax
    subss xmm0,xmm3
    divss xmm0,xmm2
    maxss xmm0,xmm6
    minss xmm0,xmm5                 ; ramp in [0, 1]
    movss xmm1,xmm5
    subss xmm1,xmm0                 ; 1 - ramp
    mulss xmm0,xmm4                 ; ramp / factor
    addss xmm0,xmm1                 ; (1 - ramp) + ramp/factor
    mulss xmm0,[rdi+rax*4]
    movss [rdi+rax*4],xmm0
    inc eax
    jmp .yarn_lp
.no_yarn_div:
    ; Optional local theta (Gemma 3 SWA layers)
    cmp dword [gen_theta_local],0
    je .upload
    mov rdi,[stage]
    add rdi,512
    mov esi,[rope_dim]
    movss xmm0,[gen_theta_local]
    xor edx,edx
    call gen_fill_inv_freq
.upload:
    sfence
    mov rdi,[gen_inv_freq_va]
    mov rsi,[stage]
    mov edx,1024
    call gpu_dma_copy
.done:
    ret

; ----------------------------------------------------------------------------
; emit_rmsnorm_width(rdi=x_va, rsi=w_va, rdx=y_va, rcx=batch, r8d=width, r9d=eps)
; ----------------------------------------------------------------------------
emit_rmsnorm_width:
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov qword [decode_q_input],0
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    mov [args+0x18],r8d
    mov [args+0x1c],r9d
    movss xmm0,[one]
    cvtsi2ss xmm1,r8d
    divss xmm0,xmm1
    movss [args+0x20],xmm0
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_rmsnorm_256,rcx,256,48,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; ----------------------------------------------------------------------------
; emit_add_bias(rdi=y_va, rsi=bias_tensor*, edx=N)
; ----------------------------------------------------------------------------
emit_add_bias:
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov qword [decode_q_input],0
    mov [args+0x00],rdi
    mov rax,[rsi+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    mov [args+0x10],edx
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,edx
    add esi,255
    shr esi,8
    OP_EX k_add_bias_rows,rsi,256,24,1024
    ret

; ----------------------------------------------------------------------------
; emit_axpy_scale(rdi=dst_va, rsi=src_va, rdx=N, xmm0=a, xmm1=b)
; ----------------------------------------------------------------------------
emit_axpy_scale:
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov qword [decode_q_input],0
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],edx
    movss [args+0x14],xmm0
    movss [args+0x18],xmm1
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,rdx
    add rsi,255
    shr rsi,8
    OP_EX k_axpy_scale,rsi,256,24,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; ----------------------------------------------------------------------------
; gen_post_embed: apply embedding_scale if != 1.0f after embedding lookup.
; ----------------------------------------------------------------------------
gen_post_embed:
    cmp dword [gen_emb_scale],0x3f800000
    je .done
    mov rdi,[sx]
    mov rsi,[sx]
    mov rdx,[batch]
    imul rdx,[dim]
    movss xmm0,[gen_emb_scale]
    xorps xmm1,xmm1
    call emit_axpy_scale
.done:
    ret

; ----------------------------------------------------------------------------
; emit_gen_layer(r12=layer_idx, r13=&layers[l], r14=&state_ptrs[l*2])
; ----------------------------------------------------------------------------
emit_gen_layer:
    push rbx
    push r15

    ; 1. Pre-attention input: OLMo 2 skips pre-norm (reads sx directly into sx_norm?
    ;    Even simpler: r15 = attn input VA = sx if OLMo2 else sx_norm after attn_norm)
    cmp byte [gen_arch],GEN_OLMO2
    je .no_pre_norm
    mov rdi,[sx]
    mov rsi,[r13+AN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm
    mov r15,[sx_norm]
    jmp .proj_qkv
.no_pre_norm:
    mov r15,[sx]

.proj_qkv:
    ; 2. Q, K, V projections
    mov rdi,[r13+WQ]
    mov rsi,r15
    mov rdx,[sq]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WK]
    mov rsi,r15
    mov rdx,[sk]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WV]
    mov rsi,r15
    mov rdx,[sv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; Optional Q/K/V biases (Qwen2, GLM-4, GPT-OSS)
    cmp qword [r13+GEN_BQ],0
    je .no_qkv_bias
    mov rdi,[sq]
    mov rsi,[r13+GEN_BQ]
    mov edx,[qwidth]
    call emit_add_bias
    mov rdi,[sk]
    mov rsi,[r13+GEN_BK]
    mov edx,[kvwidth]
    call emit_add_bias
    mov rdi,[sv]
    mov rsi,[r13+GEN_BV]
    mov edx,[kvwidth]
    call emit_add_bias
.no_qkv_bias:

    ; OLMo 2: full-width QK-RMSNorm over [qwidth] and [kvwidth] BEFORE RoPE!
    cmp byte [gen_arch],GEN_OLMO2
    jne .no_olmo2_qk
    mov rdi,[sq]
    mov rax,[r13+QN]
    mov rsi,[rax+tensor.offset]
    add rsi,[weights]
    mov rdx,[sq]
    mov rcx,[batch]
    mov r8d,[qwidth]
    mov r9d,[epsilon]
    call emit_rmsnorm_width
    mov rdi,[sk]
    mov rax,[r13+KN]
    mov rsi,[rax+tensor.offset]
    add rsi,[weights]
    mov rdx,[sk]
    mov rcx,[batch]
    mov r8d,[kvwidth]
    mov r9d,[epsilon]
    call emit_rmsnorm_width
.no_olmo2_qk:

    ; 3. Fused optional per-head QK-Norm + NORM/NEOX/NoPE RoPE + KV cache store
    movzx ebx,byte [gen_swa_flags+r12] ; ebx = is_swa (0 or 1)
    mov ecx,0xffffffff
    mov rdx,[gen_ring_cap]
    dec rdx
    test ebx,ebx
    cmovnz ecx,edx                  ; ecx = kv_mask

    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[r14]             ; k_cache
    ARG64_AT 0x20,[r14+8]           ; v_cache
    ; Per-head QK-Norm pointers (0 if OLMo2 or no QN/KN)
    xor eax,eax
    xor edx,edx
    cmp byte [gen_arch],GEN_OLMO2
    je .qk_ptrs_set
    mov rsi,[r13+QN]
    test rsi,rsi
    jz .qk_ptrs_set
    mov rax,[rsi+tensor.offset]
    add rax,[weights]
    mov rsi,[r13+KN]
    mov rdx,[rsi+tensor.offset]
    add rdx,[weights]
.qk_ptrs_set:
    mov [args+0x28],rax             ; qn_va
    mov [args+0x30],rdx             ; kn_va
    ARG64_AT 0x38,[state_va]
    ; inv_freq_va: use local table if is_swa && gen_theta_local != 0
    mov rax,[gen_inv_freq_va]
    test ebx,ebx
    jz .invf_ok
    cmp dword [gen_theta_local],0
    je .invf_ok
    mov rax,[gen_inv_freq_local_va]
.invf_ok:
    mov [args+0x40],rax
    ARG32_AT 0x48,[nhead]
    ARG32_AT 0x4c,[nkv]
    ARG32_AT 0x50,[hdim]
    ARG32_AT 0x54,[rope_dim]
    movzx eax,byte [gen_layer_rope+r12]
    mov [args+0x58],eax             ; rope_mode (0/1/2)
    mov [args+0x5c],ecx             ; kv_mask
    ARG32_AT 0x60,[epsilon]
    mov eax,[gen_inv_hdim]
    mov [args+0x64],eax
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[nkv]
    add rsi,rsi
    add rsi,[nhead]
    mov edi,k_qk_rope_kv_gen
    mov eax,k_qk_rope_kv_gen_half
    cmp byte [kv_half],1
    cmove edi,eax
    mov eax,k_qk_rope_kv_gen_q8
    cmp byte [kv_half],2
    cmove edi,eax
%ifdef SASS_SM89_FP8
    mov eax,k_qk_rope_kv_gen_fp8
    cmp byte [kv_half],3
    cmove edi,eax
%endif
    mov eax,[hdim]
    mov [k_block_x],eax
    mov dword [k_regs],48
    mov dword [k_shmem],0x800
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    call launch_ex

    ; 4. 4-Warp General FlashDecoding (hdim = 64 / 128 / 256)
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[r14]             ; k_cache
    ARG64_AT 0x10,[r14+8]           ; v_cache
    ARG64_AT 0x18,[snorm]           ; out
    ARG64_AT 0x20,[state_va]
    ARG32_AT 0x28,[nhead]
    ARG32_AT 0x2c,[nkv]
    ARG32_AT 0x30,[gen_gqa_ratio]
    mov eax,[gen_attn_scale]
    mov [args+0x34],eax
    xor ecx,ecx
    mov rax,[gen_window]
    test ebx,ebx
    cmovnz ecx,eax                  ; window
    mov [args+0x38],ecx
    mov ecx,0xffffffff
    mov rax,[gen_ring_cap]
    dec rax
    test ebx,ebx
    cmovnz ecx,eax                  ; kv_mask
    mov [args+0x3c],ecx
    mov eax,[gen_attn_softcap]
    mov [args+0x40],eax
    mov eax,[gen_inv_attn_softcap]
    mov [args+0x44],eax
    xor eax,eax
    mov rsi,[r13+GEN_SINK]
    test rsi,rsi
    jz .no_sink
    mov rax,[rsi+tensor.offset]
    add rax,[weights]
.no_sink:
    mov [args+0x48],rax             ; sink_va
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1

    ; Select kernel by hdim (64/128/256) x kv_half (0/1/2/3)
    cmp qword [hdim],64
    je .attn_64
    cmp qword [hdim],256
    je .attn_256
    ; hdim == 128
    mov edi,k_attn_gen128
    mov eax,k_attn_gen128_half
    cmp byte [kv_half],1
    cmove edi,eax
    mov eax,k_attn_gen128_q8
    cmp byte [kv_half],2
    cmove edi,eax
%ifdef SASS_SM89_FP8
    mov eax,k_attn_gen128_fp8
    cmp byte [kv_half],3
    cmove edi,eax
%endif
    mov dword [k_regs],64
    mov dword [k_shmem],0x1400
    jmp .attn_go
.attn_64:
    mov edi,k_attn_gen64
    mov eax,k_attn_gen64_half
    cmp byte [kv_half],1
    cmove edi,eax
    mov eax,k_attn_gen64_q8
    cmp byte [kv_half],2
    cmove edi,eax
%ifdef SASS_SM89_FP8
    mov eax,k_attn_gen64_fp8
    cmp byte [kv_half],3
    cmove edi,eax
%endif
    mov dword [k_regs],64
    mov dword [k_shmem],0x1400
    jmp .attn_go
.attn_256:
    mov edi,k_attn_gen256
    mov eax,k_attn_gen256_half
    cmp byte [kv_half],1
    cmove edi,eax
    mov eax,k_attn_gen256_q8
    cmp byte [kv_half],2
    cmove edi,eax
%ifdef SASS_SM89_FP8
    mov eax,k_attn_gen256_fp8
    cmp byte [kv_half],3
    cmove edi,eax
%endif
    mov dword [k_regs],80
    mov dword [k_shmem],0x2400
.attn_go:
    mov dword [k_block_x],128
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov rsi,[nhead]
    call launch_ex

    ; 5. WO projection (snorm -> sdn) + optional output bias
    mov rdi,[r13+WO]
    mov rsi,[snorm]
    mov rdx,[sdn]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    cmp qword [r13+GEN_BO],0
    je .no_bo
    mov rdi,[sdn]
    mov rsi,[r13+GEN_BO]
    mov edx,[dim]
    call emit_add_bias
.no_bo:

    ; Cohere2: parallel FFN shares sx_norm (r15) BEFORE adding sdn to sx!
    cmp byte [gen_arch],GEN_COHERE2
    je .cohere2_parallel

    ; Optional post-attention norm (OLMo 2 / Gemma 2 / Gemma 3 / GLM-4)
    cmp qword [r13+PN],0
    je .no_post_an
    mov rdi,[sdn]
    mov rsi,[r13+PN]
    mov rdx,[sdn]
    mov rcx,[batch]
    call emit_rmsnorm
.no_post_an:

    ; Residual add: sx += res_scale * sdn
    mov rdi,[sx]
    mov rsi,[sdn]
    mov rdx,[batch]
    imul rdx,[dim]
    cmp dword [gen_res_scale],0x3f800000
    je .an_res_plain
    movss xmm0,[one]
    movss xmm1,[gen_res_scale]
    call emit_axpy_scale
    jmp .ffn_norm_stage
.an_res_plain:
    mov rcx,rdx
    mov rdx,[sx]
    call emit_vec_add

.ffn_norm_stage:
    ; 6. Pre-FFN norm (skipped on OLMo 2 -> reads sx directly)
    cmp qword [r13+FFN_NORM],0
    je .ffn_no_pre
    mov rdi,[sx]
    mov rsi,[r13+FFN_NORM]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm
    mov r15,[sx_norm]
    jmp .ffn_body
.ffn_no_pre:
    mov r15,[sx]
    jmp .ffn_body

.cohere2_parallel:
    ; Save attn_out (sdn) into sx first, while sx_norm (r15) STILL holds attn_norm(x)!
    mov rdi,[sx]
    mov rsi,[sdn]
    mov rdx,[sx]
    mov rcx,[batch]
    imul rcx,[dim]
    call emit_vec_add
    ; r15 still points to sx_norm = attn_norm(x_before_attn) -> fall straight into FFN!

.ffn_body:
    ; 7. Dense (SwiGLU / GeGLU) OR MoE FFN (per-layer ROUTER check supports glm4moe!)
    cmp qword [r13+ROUTER],0
    jne .ffn_moe

    ; Dense FFN: Gate + Up -> (GeGLU for Gemma 2/3, else SwiGLU) -> sup, Down -> sdn
    mov rdi,[r13+DG]
    mov rsi,r15
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+DU]
    mov rsi,r15
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rbx,[gen_dense_ffwidth]
    movzx eax,byte [gen_arch]
    cmp eax,GEN_GEMMA2
    je .dense_geglu
    cmp eax,GEN_GEMMA3
    je .dense_geglu
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov [temp],rbx
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]
    jmp .dense_down
.dense_geglu:
    ARG64_AT 0x00,[sup]
    ARG64_AT 0x08,[sgate]
    ARG64_AT 0x10,[sup]
    mov [args+0x18],ebx             ; stride
    mov [args+0x1c],ebx             ; N
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,rbx
    add rsi,255
    shr rsi,8
    OP_EX k_geglu,rsi,256,32,1024
.dense_down:
    mov rdi,[r13+DDW]
    mov rsi,[sup]
    mov rdx,[sdn]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    jmp .ffn_post

.ffn_moe:
    ; MoE Router: r15 -> sroute (+ optional router bias GEN_BR)
    mov rdi,[r13+ROUTER]
    mov rsi,r15
    mov rdx,[sroute]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    cmp qword [r13+GEN_BR],0
    je .no_br
    mov rdi,[sroute]
    mov rsi,[r13+GEN_BR]
    mov edx,[experts]
    call emit_add_bias
.no_br:
    ; Top-k softmax routing -> sids, sprob
    cmp qword [experts],256
    ja .moe_route_512
    ARG64_AT 0x00,[sroute]
    ARG64_AT 0x08,[sids]
    ARG64_AT 0x10,[sprob]
    ARG32_AT 0x18,[experts]
    ARG32_AT 0x1c,[topk]
    ARG32_AT 0x20,[expert_scale]
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_moe_router_topk_256,[batch],256,32,1024
    jmp .moe_exps
.moe_route_512:
    ARG 0,[sroute]
    ARG 1,[sids]
    ARG 2,[sprob]
    ARG 3,[experts]
    ARG 4,[topk]
    ARG 5,[expert_scale]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_moe_router_topk_sm86,1,32,40,0
.moe_exps:
    ; Routed experts Gate + Up + activation -> sup
    ; GPT-OSS (clamped SwiGLU) or expert biases force separate EG/EU path
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    cmp byte [gen_arch],GEN_GPTOSS
    je .moe_mixed_gu
    cmp qword [r13+GEN_BGE],0
    jne .moe_mixed_gu
    mov rdx,[r13+EU]
    mov rcx,[r13+EG]
    mov eax,[rdx+tensor.type]
    cmp eax,[rcx+tensor.type]
    jne .moe_mixed_gu
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args+80],rax
    GEMV [r13+EG],r15,[sup],[topk],1,1,expert_gate_up_types
    jmp .moe_down
.moe_mixed_gu:
    GEMV [r13+EG],r15,[sgate],[topk],1,1
    GEMV [r13+EU],r15,[sup],[topk],1,1
    ; Optional per-expert gate/up biases (GPT-OSS)
    cmp qword [r13+GEN_BGE],0
    je .moe_no_bge
    ARG64_AT 0x00,[sgate]
    mov rax,[r13+GEN_BGE]
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    ARG64_AT 0x10,[sids]
    ARG32_AT 0x18,[ffwidth]
    ARG32_AT 0x1c,[topk]
    mov rax,[batch]
    imul rax,[topk]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[ffwidth]
    add rsi,255
    shr rsi,8
    OP_EX k_moe_add_bias,rsi,256,24,1024
    ARG64_AT 0x00,[sup]
    mov rax,[r13+GEN_BUE]
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    ARG64_AT 0x10,[sids]
    ARG32_AT 0x18,[ffwidth]
    ARG32_AT 0x1c,[topk]
    mov rax,[batch]
    imul rax,[topk]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[ffwidth]
    add rsi,255
    shr rsi,8
    OP_EX k_moe_add_bias,rsi,256,24,1024
.moe_no_bge:
    cmp byte [gen_arch],GEN_GPTOSS
    je .moe_swiglu_clamp
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rax,[ffwidth]
    imul rax,[topk]
    mov [temp],rax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]
    jmp .moe_down
.moe_swiglu_clamp:
    mov rbx,[ffwidth]
    imul rbx,[topk]
    ARG64_AT 0x00,[sup]
    ARG64_AT 0x08,[sgate]
    ARG64_AT 0x10,[sup]
    mov [args+0x18],ebx             ; stride
    mov [args+0x1c],ebx             ; N
    mov eax,[gen_f_gptoss_alpha]
    mov [args+0x20],eax
    mov eax,[gen_f_gptoss_limit]
    mov [args+0x24],eax
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,rbx
    add rsi,255
    shr rsi,8
    OP_EX k_swiglu_clamp,rsi,256,32,1024
.moe_down:
    ; Routed experts Down + weighted sum -> sdn
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    ARG 10,[sprob]
    GEMV [r13+ED],[sup],[sdn],[topk],[topk],1,expert_down_types
    ; Optional weighted per-expert down bias (GPT-OSS)
    cmp qword [r13+GEN_BDE],0
    je .moe_no_bde
    ARG64_AT 0x00,[sdn]
    mov rax,[r13+GEN_BDE]
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    ARG64_AT 0x10,[sids]
    ARG64_AT 0x18,[sprob]
    ARG32_AT 0x20,[dim]
    ARG32_AT 0x24,[topk]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_moe_add_weighted_bias,rsi,256,32,1024
.moe_no_bde:
    ; Optional shared expert (if sharedwidth > 0): accumulate into sdn
    cmp qword [sharedwidth],0
    je .ffn_post
    mov rdi,[r13+SG]
    mov rsi,r15
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+SU]
    mov rsi,r15
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rax,[sharedwidth]
    mov [temp],rax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]
    mov rdi,[r13+SD]
    mov rsi,[sup]
    mov rdx,[srouted]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[sdn]
    mov rsi,[srouted]
    mov rdx,[sdn]
    mov rcx,[batch]
    imul rcx,[dim]
    call emit_vec_add

.ffn_post:
    ; 8. Optional post-FFN norm (OLMo 2 / Gemma 2 / Gemma 3 / GLM-4)
    cmp qword [r13+FFN_POST_NORM],0
    je .no_post_fn
    mov rdi,[sdn]
    mov rsi,[r13+FFN_POST_NORM]
    mov rdx,[sdn]
    mov rcx,[batch]
    call emit_rmsnorm
.no_post_fn:

    ; Residual add: sx += res_scale * sdn
    mov rdi,[sx]
    mov rsi,[sdn]
    mov rdx,[batch]
    imul rdx,[dim]
    cmp dword [gen_res_scale],0x3f800000
    je .fn_res_plain
    movss xmm0,[one]
    movss xmm1,[gen_res_scale]
    call emit_axpy_scale
    jmp .done
.fn_res_plain:
    mov rcx,rdx
    mov rdx,[sx]
    call emit_vec_add

.done:
    pop r15
    pop rbx
    ret

; ----------------------------------------------------------------------------
; emit_gen_logit_post: apply gen_logit_scale and/or gen_logit_softcap in-place.
; ----------------------------------------------------------------------------
emit_gen_logit_post:
    cmp dword [gen_logit_scale],0x3f800000
    jne .apply
    cmp dword [gen_logit_softcap],0
    je .done
.apply:
    ARG64_AT 0x00,[logits]
    ARG32_AT 0x08,[vocab]
    ARG32_AT 0x0c,[gen_logit_scale]
    ARG32_AT 0x10,[gen_logit_softcap]
    ARG32_AT 0x14,[gen_inv_logit_softcap]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[vocab]
    add rsi,255
    shr rsi,8
    OP_EX k_logit_scale_softcap,rsi,256,32,1024
.done:
    ret
