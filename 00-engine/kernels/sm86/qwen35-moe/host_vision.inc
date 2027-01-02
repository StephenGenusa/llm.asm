; ============================================================================
; host_vision.inc - Unified Vision Encoder (mmproj VLM) Loader & GPU Pipeline
;
; Shared identically between Linux CLI (qwen35) and Bare-Metal UEFI (BOOTX64).
; Supports:
;   - VIS_PROJ_GEMMA3  (1): SigLIP ViT + 4x4 avg pool + soft_emb_norm + transposed projection
;   - VIS_PROJ_QWEN3VL (2): Qwen3-VL (Qwen3.5/3.6/3.8/4) ViT + temporal patch sum
;                           + bilinear pos_emb + fused QKV + 2D RoPE + 2x2 merge MLP
;   - Weight types: F32 (0), F16 (1), BF16 (30), Q8_0 (8) -> auto-padded F16 HMMA!
;   - Image formats: BMP (24/32-bit), PPM (P6), PNG (8-bit Gray/GA/RGB/RGBA) via host_img.inc
;
; Public API:
;   vis_set_host_buf(rdi=buf, rsi=cap)              ; optional (Linux auto-mmaps 32 MiB)
;   vis_load_mmproj_mem(rdi=base, rsi=size)         ; parses mmproj GGUF & uploads to VRAM
;   vis_open_mmproj(rdi=path)                       ; Linux helper: mmap + vis_load_mmproj_mem
;   vis_encode_image_mem(rdi=bytes, rsi=len) -> rax=n_toks (or -1 on error), rdx=vis_emb_va
;   vis_encode_image_file(rdi=path) -> rax=n_toks (or -1), rdx=vis_emb_va (Linux)
; ============================================================================

%include "host_img.inc"

%define VIS_PROJ_NONE       0
%define VIS_PROJ_GEMMA3     1
%define VIS_PROJ_QWEN3VL    2
%define VIS_MAX_LAYERS      48
%define VIS_LAY_STRIDE      128
; Per-layer GPU VA offsets inside vis_layers[l * 128]
%define VL_LN1_W            0
%define VL_LN1_B            8
%define VL_LN2_W            16
%define VL_LN2_B            24
%define VL_Q_W              32      ; attn_q.weight (Gemma3) or attn_qkv.weight (Qwen3-VL)
%define VL_Q_B              40      ; attn_q.bias   (Gemma3) or attn_qkv.bias   (Qwen3-VL)
%define VL_K_W              48
%define VL_K_B              56
%define VL_V_W              64
%define VL_V_B              72
%define VL_O_W              80
%define VL_O_B              88
%define VL_UP_W             96
%define VL_UP_B             104
%define VL_DN_W             112
%define VL_DN_B             120

%define VIS_QWEN3VL_MAX_PATCHES 1024    ; 32x32 patches = 512x512 -> 256 merged tokens
%define VIS_HOST_BUF_SIZE       (32 << 20)
%define VIS_OFF_IMG_SCRATCH     0
%define VIS_CAP_IMG_SCRATCH     (8 << 20)
%define VIS_OFF_DEC_RGB         (8 << 20)
%define VIS_CAP_DEC_RGB         (8 << 20)
%define VIS_OFF_RES_RGB         (16 << 20)
%define VIS_CAP_RES_RGB         (4 << 20)
%define VIS_OFF_STAGE_F32       (20 << 20)
%define VIS_CAP_STAGE_F32       (12 << 20)

section .rodata
align 8
vis_d_neg2ln10k:    dq 0xc0326bb1bbb55516   ; -2.0 * ln(10000.0)
vis_f_one:          dd 0x3f800000
vis_f_half:         dd 0x3f000000
vis_f_eps_def:      dd 0x358637bd           ; 1e-6f

; GGUF metadata keys
vk_align:           db 'general.alignment',0
vk_proj_type1:      db 'clip.projector_type',0
vk_proj_type2:      db 'clip.vision.projector_type',0
vk_gemma3:          db 'gemma3',0
vk_qwen3vl:         db 'qwen3vl_merger',0
vk_blocks:          db 'clip.vision.block_count',0
vk_dim:             db 'clip.vision.embedding_length',0
vk_ffn:             db 'clip.vision.feed_forward_length',0
vk_heads:           db 'clip.vision.attention.head_count',0
vk_img_sz:          db 'clip.vision.image_size',0
vk_patch:           db 'clip.vision.patch_size',0
vk_proj_dim:        db 'clip.vision.projection_dim',0
vk_merge:           db 'clip.vision.spatial_merge_size',0
vk_eps:             db 'clip.vision.attention.layer_norm_epsilon',0
vk_mean:            db 'clip.vision.image_mean',0
vk_std:             db 'clip.vision.image_std',0

; Tensor names
vt_patch_w:         db 'v.patch_embd.weight',0
vt_patch_w1:        db 'v.patch_embd.weight.1',0
vt_patch_b:         db 'v.patch_embd.bias',0
vt_pos_w:           db 'v.position_embd.weight',0
vt_post_ln_w:       db 'v.post_ln.weight',0
vt_post_ln_b:       db 'v.post_ln.bias',0
vt_soft_norm:       db 'mm.soft_emb_norm.weight',0
vt_mm_inp:          db 'mm.input_projection.weight',0
vt_mm0_w:           db 'mm.0.weight',0
vt_mm0_b:           db 'mm.0.bias',0
vt_mm2_w:           db 'mm.2.weight',0
vt_mm2_b:           db 'mm.2.bias',0
vt_blk_pre:         db 'v.blk.',0
vt_s_ln1_w:         db 'ln1.weight',0
vt_s_ln1_b:         db 'ln1.bias',0
vt_s_ln2_w:         db 'ln2.weight',0
vt_s_ln2_b:         db 'ln2.bias',0
vt_s_q_w:           db 'attn_q.weight',0
vt_s_q_b:           db 'attn_q.bias',0
vt_s_qkv_w:         db 'attn_qkv.weight',0
vt_s_qkv_b:         db 'attn_qkv.bias',0
vt_s_k_w:           db 'attn_k.weight',0
vt_s_k_b:           db 'attn_k.bias',0
vt_s_v_w:           db 'attn_v.weight',0
vt_s_v_b:           db 'attn_v.bias',0
vt_s_o_w:           db 'attn_out.weight',0
vt_s_o_b:           db 'attn_out.bias',0
vt_s_up_w:          db 'ffn_up.weight',0
vt_s_up_b:          db 'ffn_up.bias',0
vt_s_dn_w:          db 'ffn_down.weight',0
vt_s_dn_b:          db 'ffn_down.bias',0

vis_bad_msg:        db 'Unsupported or invalid mmproj GGUF (expected gemma3 or qwen3vl_merger matching model dim)',10,0
vis_bad_img_msg:    db 'Failed to decode image (supported: 24/32-bit BMP, P6 PPM, 8-bit PNG)',10,0

section .bss
alignb 8
vis_host_buf:       resq 1
vis_host_cap:       resq 1
vis_mm_base:        resq 1
vis_mm_end:         resq 1
vis_mm_data:        resq 1
vis_inject_va:      resq 1      ; non-zero during prefill_embeds -> host_graph skips emit_embed

; Global mmproj GPU weight pointers
vis_patch_w_va:     resq 1
vis_patch_b_va:     resq 1
vis_pos_raw:        resq 1      ; host ptr to v.position_embd.weight inside mmproj
vis_pos_va:         resq 1      ; GPU VA for [max_patches, D_pad] f32 pos_emb
vis_post_ln_w_va:   resq 1
vis_post_ln_b_va:   resq 1
vis_soft_norm_va:   resq 1
vis_mm_inp_va:      resq 1
vis_mm0_w_va:       resq 1
vis_mm0_b_va:       resq 1
vis_mm2_w_va:       resq 1
vis_mm2_b_va:       resq 1
vis_invf_va:        resq 1
vis_coords_va:      resq 1

; Raw patch pointers during load (for summing v.patch_embd.weight + .1)
vis_pw0_raw:        resq 1
vis_pw1_raw:        resq 1
vis_pw0_type:       resd 1
vis_pw1_type:       resd 1
vis_pos_type:       resd 1
vis_align:          resd 1

; GPU activation scratch pointers
vis_x_va:           resq 1
vis_norm_va:        resq 1
vis_tmp_va:         resq 1
vis_big_va:         resq 1
vis_emb_va:         resq 1

; Model geometry & config
vis_proj_type:      resd 1
vis_L:              resd 1
vis_D:              resd 1
vis_D_pad:          resd 1
vis_H:              resd 1
vis_hdim:           resd 1
vis_FFN:            resd 1
vis_FFN_pad:        resd 1
vis_img_size:       resd 1
vis_patch:          resd 1
vis_k_patch:        resd 1
vis_k_patch_pad:    resd 1
vis_merge:          resd 1
vis_proj_dim:       resd 1
vis_proj_dim_pad:   resd 1
vis_n_pos:          resd 1
vis_orig_grid:      resd 1
vis_max_patches:    resd 1
vis_eps:            resd 1
vis_mean:           resd 3
vis_std:            resd 3

; Per-image dynamic state
vis_n_patches:      resd 1
vis_n_toks:         resd 1
vis_grid_h:         resd 1
vis_grid_w:         resd 1
vis_img_w:          resd 1
vis_img_h:          resd 1
vis_pending_toks:   resd 1
vis_ready:          resb 1
alignb 8

; Per-layer weight GPU VAs (48 * 128 = 6144 bytes)
vis_layers:         resb VIS_MAX_LAYERS * VIS_LAY_STRIDE

section .text

; void vis_set_host_buf(rdi=buf, rsi=cap)
vis_set_host_buf:
    mov [vis_host_buf],rdi
    mov [vis_host_cap],rsi
    ret

; Ensure 32 MiB cached host work buffer is allocated.
vis_ensure_host_buf:
    cmp qword [vis_host_buf],0
    jne .ok
%ifndef BAREMETAL_BRIDGE
    mov edi,VIS_HOST_BUF_SIZE
    call sys_mmap_anon
    test rax,rax
    js vis_fail
    mov [vis_host_buf],rax
    mov qword [vis_host_cap],VIS_HOST_BUF_SIZE
%else
    jmp vis_fail
%endif
.ok:
    ret

vis_fail:
    lea rdi,[vis_bad_msg]
    jmp fatal

; ============================================================================
; Scalar IEEE-754 F16 <-> F32 & Element-Read Helpers (zero F16C requirement)
; ============================================================================

; Convert F32 in xmm0 -> F16 in ax (round-to-nearest-even). Preserves all regs except eax, ecx, edx.
vis_f32_to_f16:
    movd eax,xmm0
    mov ecx,eax
    shr ecx,16
    and ecx,0x8000                  ; sign bit in bit 15
    and eax,0x7fffffff              ; abs bits
    cmp eax,0x47800000              ; >= 65536 -> Inf
    jae .inf
    cmp eax,0x38800000              ; < 2^-14 -> subnormal or 0
    jb .sub
    ; Normal: exp - 112, round mantissa bit 12
    sub eax,0x38000000              ; adjust exponent bias (127 -> 15)
    mov edx,eax
    shr edx,13
    and edx,1                       ; LSB for RNE tie-break
    add eax,0x00000fff
    add eax,edx
    shr eax,13
    or eax,ecx
    ret
.sub:
    cmp eax,0x33000000              ; < 2^-25 -> 0
    jb .zero
    ; Subnormal F16
    mov edx,eax
    shr edx,23                      ; exp (102..112)
    and eax,0x007fffff
    or eax,0x00800000               ; implicit 1
    push rcx
    mov ecx,113
    sub ecx,edx                     ; shift = 113 - exp (1..11) + 13 = 126 - exp
    add ecx,13
    shr eax,cl
    pop rcx
    or eax,ecx
    ret
.zero:
    mov eax,ecx
    ret
.inf:
    mov eax,ecx
    or eax,0x7c00
    ret

; Convert F16 in edi (low 16 bits) -> F32 in xmm0. Preserves rbx..r15, rdi, rsi.
vis_f16_to_f32:
    mov eax,edi
    mov ecx,eax
    and ecx,0x8000
    shl ecx,16                      ; sign in bit 31
    mov edx,eax
    and edx,0x7c00
    shr edx,10                      ; exp (0..31)
    and eax,0x03ff                  ; mant (0..1023)
    test edx,edx
    jz .zero_sub
    cmp edx,31
    je .inf_nan
    add edx,112                     ; 127 - 15
    shl edx,23
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm0,eax
    ret
.zero_sub:
    test eax,eax
    jz .z
    ; Subnormal: normalize by shifting mant left until bit 10 is set
    mov edx,113
.sub_lp:
    test eax,0x0400
    jnz .sub_done
    shl eax,1
    dec edx
    jmp .sub_lp
.sub_done:
    and eax,0x03ff
    shl edx,23
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm0,eax
    ret
.z:
    movd xmm0,ecx
    ret
.inf_nan:
    shl eax,13
    or eax,0x7f800000
    or eax,ecx
    movd xmm0,eax
    ret

; Read element rdx from raw tensor (rdi=base, esi=type: 0=F32, 1=F16, 30=BF16, 8=Q8_0) -> xmm0.
; Preserves rbx, rbp, r12..r15, rdi, rsi, rdx, r8..r11.
vis_read_elem:
    cmp esi,1
    je .f16
    cmp esi,0
    je .f32
    cmp esi,30
    je .bf16
    ; Q8_0 (type 8): 34 bytes per 32 elements (2B f16 scale + 32 x i8)
    push rdi
    push rdx
    mov rax,rdx
    shr rax,5
    imul rax,rax,34
    movzx edi,word [rdi+rax]        ; f16 scale
    call vis_f16_to_f32             ; xmm0 = scale
    pop rdx
    pop rdi
    mov rax,rdx
    shr rax,5
    imul rax,rax,34
    mov rcx,rdx
    and ecx,31
    add rax,rcx
    movsx eax,byte [rdi+rax+2]
    cvtsi2ss xmm1,eax
    mulss xmm0,xmm1
    ret
.f32:
    movss xmm0,[rdi+rdx*4]
    ret
.f16:
    push rdi
    movzx edi,word [rdi+rdx*2]
    call vis_f16_to_f32
    pop rdi
    ret
.bf16:
    movzx eax,word [rdi+rdx*2]
    shl eax,16
    movd xmm0,eax
    ret

; Upload host buffer (rsi, length rdx bytes) to GPU VA (rdi) in <=16 MiB chunks via [stage].
vis_upload_gpu:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                     ; gpu dst
    mov r13,rsi                     ; host src
    mov r14,rdx                     ; remaining bytes
.lp:
    test r14,r14
    jz .done
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rdx,r15
    call stream_to_gpu
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jmp .lp
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; Allocate & upload 1D F32 vector (padded with 0.0 to pad_N floats).
; rdi=raw_ptr, esi=src_type, edx=src_N, ecx=pad_N -> rax = gpu_va
vis_upload_vec_f32:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                     ; raw_ptr
    mov r13d,esi                    ; src_type
    mov r14d,edx                    ; src_N
    mov r15d,ecx                    ; pad_N
    mov rbx,[vis_host_buf]
    add rbx,VIS_OFF_STAGE_F32
    xor ebp,ebp
.lp:
    cmp ebp,r15d
    jae .up
    cmp ebp,r14d
    jae .zero
    mov rdi,r12
    mov esi,r13d
    mov rdx,rbp
    call vis_read_elem
    movss [rbx+rbp*4],xmm0
    jmp .next
.zero:
    mov dword [rbx+rbp*4],0
.next:
    inc ebp
    jmp .lp
.up:
    mov rdi,r15
    shl rdi,2
    xor esi,esi
    call alloc_checked
    mov rbp,rax
    mov rdi,rax
    mov rsi,rbx
    mov rdx,r15
    shl rdx,2
    call vis_upload_gpu
    mov rax,rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Allocate & upload 2D weight matrix as padded F16 [pad_N, pad_K] (row-major).
; Streams in <= 4 MiB chunks via vis_host_buf[VIS_OFF_STAGE_F32].
; rdi=raw_ptr, esi=src_type, edx=src_K, ecx=src_N, r8d=pad_K, r9d=pad_N, [rsp+8]=transpose (0 or 1)
; Note: if transpose==1, raw tensor is stored as [src_K rows of src_N cols] (Gemma3 mm.input_projection).
vis_upload_mat_f16:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    ; [rsp+0]  = raw_ptr
    ; [rsp+8]  = src_type (u32), [rsp+12] = transpose (u32)
    ; [rsp+16] = src_K (u32),    [rsp+20] = src_N (u32)
    ; [rsp+24] = pad_K (u32),    [rsp+28] = pad_N (u32)
    ; [rsp+32] = gpu_va,         [rsp+40] = chunk_rows (u32)
    ; [rsp+48] = cur_row (u32),  [rsp+56] = stage_host_ptr
    mov [rsp+0],rdi
    mov [rsp+8],esi
    mov eax,[rsp+64+48+8]           ; 7th arg on stack
    mov [rsp+12],eax
    mov [rsp+16],edx
    mov [rsp+20],ecx
    mov [rsp+24],r8d
    mov [rsp+28],r9d

    ; Allocate GPU buffer: pad_N * pad_K * 2 bytes
    mov eax,r9d
    imul rax,r8
    shl rax,1
    mov rdi,rax
    xor esi,esi
    call alloc_checked
    mov [rsp+32],rax

    ; chunk_rows = min(pad_N, (4 MiB) / (pad_K * 2))
    mov eax,4<<20
    xor edx,edx
    mov ecx,[rsp+24]
    shl ecx,1
    div ecx
    test eax,eax
    jnz .cr_ok
    mov eax,1
.cr_ok:
    mov [rsp+40],eax

    mov rax,[vis_host_buf]
    add rax,VIS_OFF_STAGE_F32
    mov [rsp+56],rax
    mov dword [rsp+48],0            ; cur_row = 0

.chunk_lp:
    mov r12d,[rsp+48]               ; r12 = chunk_start_row
    cmp r12d,[rsp+28]
    jae .done
    mov r13d,[rsp+28]
    sub r13d,r12d
    cmp r13d,[rsp+40]
    cmova r13d,[rsp+40]             ; r13 = n_rows in this chunk

    mov rbx,[rsp+56]                ; dst f16 cursor
    xor r14d,r14d                   ; dr = 0..r13-1
.row_lp:
    cmp r14d,r13d
    jae .upload_chunk
    lea ebp,[r12d+r14d]             ; out row r (0..pad_N-1)
    cmp ebp,[rsp+20]
    jae .zero_row
    xor r15d,r15d                   ; k = 0..pad_K-1
.col_lp:
    cmp r15d,[rsp+24]
    jae .row_next
    cmp r15d,[rsp+16]
    jae .zero_col
    ; Fast path: non-transposed F16 -> direct word copy!
    cmp dword [rsp+12],0
    jne .elem_trans
    cmp dword [rsp+8],1
    je .fast_f16
    mov eax,ebp
    imul rax,[rsp+16]               ; r * src_K (zero-extended src_K below!)
    ; Careful: imul rax, [rsp+16] reads 64 bits! Use 32-bit imul!
    mov edx,[rsp+16]
    mov eax,ebp
    imul rax,rdx
    add rax,r15
    mov rdx,rax
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    call vis_read_elem
    call vis_f32_to_f16
    mov [rbx],ax
    add rbx,2
    inc r15d
    jmp .col_lp
.fast_f16:
    mov edx,[rsp+16]
    mov eax,ebp
    imul rax,rdx
    add rax,r15
    mov rdi,[rsp+0]
    mov ax,[rdi+rax*2]
    mov [rbx],ax
    add rbx,2
    inc r15d
    jmp .col_lp
.elem_trans:
    ; Transposed raw [src_K, src_N]: element at (k * src_N + r)
    mov edx,[rsp+20]                ; src_N
    mov eax,r15d                    ; k
    imul rax,rdx
    add rax,rbp                     ; + r
    mov rdx,rax
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    cmp esi,1
    je .fast_trans_f16
    call vis_read_elem
    call vis_f32_to_f16
    mov [rbx],ax
    add rbx,2
    inc r15d
    jmp .col_lp
.fast_trans_f16:
    mov ax,[rdi+rdx*2]
    mov [rbx],ax
    add rbx,2
    inc r15d
    jmp .col_lp
.zero_col:
    mov word [rbx],0
    add rbx,2
    inc r15d
    jmp .col_lp
.zero_row:
    mov ecx,[rsp+24]
.zr_lp:
    mov word [rbx],0
    add rbx,2
    dec ecx
    jnz .zr_lp
.row_next:
    inc r14d
    jmp .row_lp

.upload_chunk:
    ; gpu_dst = gpu_va + cur_row * pad_K * 2, bytes = r13 * pad_K * 2
    mov edx,[rsp+24]
    mov eax,r12d
    imul rax,rdx
    shl rax,1
    add rax,[rsp+32]
    mov rdi,rax
    mov rsi,[rsp+56]
    mov eax,r13d
    imul rax,rdx
    shl rax,1
    mov rdx,rax
    call vis_upload_gpu
    add [rsp+48],r13d
    jmp .chunk_lp

.done:
    mov rax,[rsp+32]
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Upload v.patch_embd.weight (+ optional v.patch_embd.weight.1 summed!) -> F16 [D_pad, k_patch_pad].
vis_upload_patch_weights:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    cmp qword [vis_pw1_raw],0
    jne .sum_two
    ; Single temporal kernel (Gemma 3)
    push qword 0                    ; transpose = 0
    mov rdi,[vis_pw0_raw]
    mov esi,[vis_pw0_type]
    mov edx,[vis_k_patch]
    mov ecx,[vis_D]
    mov r8d,[vis_k_patch_pad]
    mov r9d,[vis_D_pad]
    call vis_upload_mat_f16
    add rsp,8
    mov [vis_patch_w_va],rax
    jmp .done
.sum_two:
    ; Sum pw0 + pw1 elementwise into F16 [D_pad, k_patch_pad] (<= 2 MiB, fits in stage buf!)
    mov r12,[vis_host_buf]
    add r12,VIS_OFF_STAGE_F32
    mov rbx,r12
    xor r13d,r13d                   ; r = 0..D_pad-1
.sr_lp:
    cmp r13d,[vis_D_pad]
    jae .sr_up
    cmp r13d,[vis_D]
    jae .sr_zrow
    xor r14d,r14d                   ; k = 0..k_patch_pad-1
.sc_lp:
    cmp r14d,[vis_k_patch_pad]
    jae .sr_next
    cmp r14d,[vis_k_patch]
    jae .sr_zcol
    mov edx,[vis_k_patch]
    mov eax,r13d
    imul rax,rdx
    add rax,r14
    mov r15,rax                     ; flat elem idx
    mov rdi,[vis_pw0_raw]
    mov esi,[vis_pw0_type]
    mov rdx,r15
    call vis_read_elem
    movss xmm2,xmm0
    mov rdi,[vis_pw1_raw]
    mov esi,[vis_pw1_type]
    mov rdx,r15
    call vis_read_elem
    addss xmm0,xmm2
    call vis_f32_to_f16
    mov [rbx],ax
    add rbx,2
    inc r14d
    jmp .sc_lp
.sr_zcol:
    mov word [rbx],0
    add rbx,2
    inc r14d
    jmp .sc_lp
.sr_zrow:
    mov ecx,[vis_k_patch_pad]
.srz_lp:
    mov word [rbx],0
    add rbx,2
    dec ecx
    jnz .srz_lp
.sr_next:
    inc r13d
    jmp .sr_lp
.sr_up:
    mov eax,[vis_D_pad]
    mov edx,[vis_k_patch_pad]
    imul rax,rdx
    shl rax,1
    mov r15,rax
    mov rdi,rax
    xor esi,esi
    call alloc_checked
    mov [vis_patch_w_va],rax
    mov rdi,rax
    mov rsi,r12
    mov rdx,r15
    call vis_upload_gpu
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; 1-Pass mmproj GGUF Parser & Weight Uploader
;   vis_load_mmproj_mem(rdi=base, rsi=size)
; ============================================================================
; Helper: compare length-prefixed GGUF string at rbx with NUL-terminated ASCII at rdi -> ZF=1 if equal.
vis_str_eq:
    push rcx
    push rsi
    mov rsi,rbx
    call gg_equal
    pop rsi
    pop rcx
    ret

; Helper: check if length-prefixed string at rbx starts with "v.blk." -> CF=0 if yes, eax=layer_idx, r8=suffix_ptr, r9=suffix_len
vis_parse_blk_name:
    mov rax,[rbx]
    cmp rax,8
    jb .no
    lea rsi,[rbx+8]
    cmp dword [rsi],'v.bl'
    jne .no
    cmp word [rsi+4],'k.'
    jne .no
    add rsi,6
    sub rax,6
    xor ecx,ecx                     ; layer idx
    xor edx,edx                     ; digits seen
.dig:
    test rax,rax
    jz .no
    movzx r10d,byte [rsi]
    cmp r10b,'.'
    je .dot
    sub r10d,'0'
    cmp r10d,9
    ja .no
    imul ecx,ecx,10
    add ecx,r10d
    inc rsi
    dec rax
    inc edx
    jmp .dig
.dot:
    test edx,edx
    jz .no
    inc rsi
    dec rax
    mov r8,rsi
    mov r9,rax
    mov eax,ecx
    clc
    ret
.no:
    stc
    ret

; Helper: compare slice (r8, r9) with NUL-terminated string at rdi -> ZF=1 if equal
vis_slice_eq:
    push rcx
    xor ecx,ecx
.lp:
    cmp rcx,r9
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .ne
    cmp al,[r8+rcx]
    jne .ne
    inc rcx
    jmp .lp
.end:
    cmp byte [rdi+rcx],0
    pop rcx
    ret
.ne:
    or al,1
    pop rcx
    ret

; Helper: skip 1 GGUF scalar/string/array metadata value at rsi (type in eax) -> updates rsi
vis_skip_meta_val:
    cmp eax,9
    je .arr
    cmp eax,8
    je .str
    cmp eax,12
    ja vis_fail
    lea rdx,[meta_width]
    movzx ecx,byte [rdx+rax]
    add rsi,rcx
    ret
.str:
    lodsq
    add rsi,rax
    ret
.arr:
    lodsd                           ; elem type
    mov r10d,eax
    lodsq                           ; count
    mov r11,rax
    cmp r10d,8
    je .arr_str
    lea rdx,[meta_width]
    movzx ecx,byte [rdx+r10]
    imul r11,rcx
    add rsi,r11
    ret
.arr_str:
    test r11,r11
    jz .arr_done
    lodsq
    add rsi,rax
    dec r11
    jmp .arr_str
.arr_done:
    ret

vis_load_mmproj_mem:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov [vis_mm_base],rdi
    lea rax,[rdi+rsi]
    mov [vis_mm_end],rax
    call vis_ensure_host_buf

    ; Defaults
    mov byte [vis_ready],0
    mov dword [vis_proj_type],VIS_PROJ_NONE
    mov dword [vis_align],32
    mov dword [vis_merge],1
    mov eax,[vis_f_eps_def]
    mov [vis_eps],eax
    mov eax,[vis_f_half]
    mov [vis_mean+0],eax
    mov [vis_mean+4],eax
    mov [vis_mean+8],eax
    mov [vis_std+0],eax
    mov [vis_std+4],eax
    mov [vis_std+8],eax
    mov qword [vis_pw0_raw],0
    mov qword [vis_pw1_raw],0
    mov qword [vis_pos_raw],0
    mov qword [vis_soft_norm_va],0
    mov qword [vis_mm_inp_va],0
    mov qword [vis_mm0_w_va],0
    mov qword [vis_mm0_b_va],0
    mov qword [vis_mm2_w_va],0
    mov qword [vis_mm2_b_va],0
    lea rdi,[vis_layers]
    xor eax,eax
    mov ecx,(VIS_MAX_LAYERS * VIS_LAY_STRIDE) / 8
    cld
    rep stosq

    ; Header check
    mov rsi,[vis_mm_base]
    cmp dword [rsi],0x46554747      ; "GGUF"
    jne vis_fail
    cmp dword [rsi+4],3
    jne vis_fail
    mov r12,[rsi+8]                 ; n_tensors
    mov r13,[rsi+16]                ; n_kv
    add rsi,24

    ; --- Pass 1: Scan Metadata KVs ---
.kv_lp:
    test r13,r13
    jz .kv_done
    mov rbx,rsi                     ; length-prefixed key
    lodsq
    add rsi,rax
    lodsd                           ; vtype
    mov r14d,eax
    mov r15,rsi                     ; value ptr

    lea rdi,[vk_align]
    call vis_str_eq
    jne .k1
    mov eax,[r15]
    mov [vis_align],eax
    jmp .kv_skip
.k1:
    lea rdi,[vk_proj_type1]
    call vis_str_eq
    je .k_pt
    lea rdi,[vk_proj_type2]
    call vis_str_eq
    jne .k2
.k_pt:
    cmp r14d,8
    jne .kv_skip
    push rbx
    mov rbx,r15
    lea rdi,[vk_gemma3]
    call vis_str_eq
    jne .k_pt_q3
    mov dword [vis_proj_type],VIS_PROJ_GEMMA3
    jmp .k_pt_done
.k_pt_q3:
    lea rdi,[vk_qwen3vl]
    call vis_str_eq
    jne .k_pt_done
    mov dword [vis_proj_type],VIS_PROJ_QWEN3VL
.k_pt_done:
    pop rbx
    jmp .kv_skip
.k2:
    lea rdi,[vk_blocks]
    call vis_str_eq
    jne .k3
    mov eax,[r15]
    mov [vis_L],eax
    jmp .kv_skip
.k3:
    lea rdi,[vk_dim]
    call vis_str_eq
    jne .k4
    mov eax,[r15]
    mov [vis_D],eax
    jmp .kv_skip
.k4:
    lea rdi,[vk_ffn]
    call vis_str_eq
    jne .k5
    mov eax,[r15]
    mov [vis_FFN],eax
    jmp .kv_skip
.k5:
    lea rdi,[vk_heads]
    call vis_str_eq
    jne .k6
    mov eax,[r15]
    mov [vis_H],eax
    jmp .kv_skip
.k6:
    lea rdi,[vk_img_sz]
    call vis_str_eq
    jne .k7
    mov eax,[r15]
    mov [vis_img_size],eax
    jmp .kv_skip
.k7:
    lea rdi,[vk_patch]
    call vis_str_eq
    jne .k8
    mov eax,[r15]
    mov [vis_patch],eax
    jmp .kv_skip
.k8:
    lea rdi,[vk_proj_dim]
    call vis_str_eq
    jne .k9
    mov eax,[r15]
    mov [vis_proj_dim],eax
    jmp .kv_skip
.k9:
    lea rdi,[vk_merge]
    call vis_str_eq
    jne .k10
    mov eax,[r15]
    mov [vis_merge],eax
    jmp .kv_skip
.k10:
    lea rdi,[vk_eps]
    call vis_str_eq
    jne .k11
    mov eax,[r15]
    mov [vis_eps],eax
    jmp .kv_skip
.k11:
    lea rdi,[vk_mean]
    call vis_str_eq
    jne .k12
    cmp r14d,9
    jne .kv_skip
    mov eax,[r15+12]
    mov [vis_mean+0],eax
    mov eax,[r15+16]
    mov [vis_mean+4],eax
    mov eax,[r15+20]
    mov [vis_mean+8],eax
    jmp .kv_skip
.k12:
    lea rdi,[vk_std]
    call vis_str_eq
    jne .kv_skip
    cmp r14d,9
    jne .kv_skip
    mov eax,[r15+12]
    mov [vis_std+0],eax
    mov eax,[r15+16]
    mov [vis_std+4],eax
    mov eax,[r15+20]
    mov [vis_std+8],eax

.kv_skip:
    mov rsi,r15
    mov eax,r14d
    call vis_skip_meta_val
    dec r13
    jmp .kv_lp

.kv_done:
    ; Validate metadata & compute padded dimensions
    cmp dword [vis_proj_type],VIS_PROJ_NONE
    je vis_fail
    cmp dword [vis_L],1
    jb vis_fail
    cmp dword [vis_L],VIS_MAX_LAYERS
    ja vis_fail
    mov eax,[vis_proj_dim]
    cmp rax,[dim]                   ; must match loaded LLM embedding_length!
    jne vis_fail
    mov eax,[vis_D]
    xor edx,edx
    div dword [vis_H]
    mov [vis_hdim],eax
    cmp eax,128
    ja vis_fail
    mov eax,[vis_D]
    add eax,63
    and eax,-64
    mov [vis_D_pad],eax
    mov eax,[vis_FFN]
    add eax,63
    and eax,-64
    mov [vis_FFN_pad],eax
    mov eax,[vis_proj_dim]
    add eax,63
    and eax,-64
    mov [vis_proj_dim_pad],eax
    mov eax,[vis_patch]
    imul eax,eax
    imul eax,eax,3
    mov [vis_k_patch],eax
    add eax,63
    and eax,-64
    mov [vis_k_patch_pad],eax

    ; --- Pass 2: Pre-scan tensor headers to locate data_base ---
    mov [rsp+0],rsi                 ; save tensor_hdr_start
    mov rcx,r12                     ; n_tensors
.tscan:
    test rcx,rcx
    jz .tscan_done
    lodsq
    add rsi,rax
    lodsd                           ; ndim
    shl rax,3
    add rsi,rax                     ; skip dims
    add rsi,12                      ; skip type + offset
    dec rcx
    jmp .tscan
.tscan_done:
    mov ecx,[vis_align]
    sub rsi,[vis_mm_base]
    lea rsi,[rsi+rcx-1]
    neg rcx
    and rsi,rcx
    add rsi,[vis_mm_base]
    mov [vis_mm_data],rsi

    ; --- Pass 3: Upload all ViT & Projector Tensors ---
    mov rsi,[rsp+0]                 ; tensor_hdr_start
    mov [rsp+8],r12                 ; remaining tensors
.tup_lp:
    cmp qword [rsp+8],0
    je .tup_done
    mov rbx,rsi                     ; name ptr
    lodsq
    add rsi,rax
    lodsd                           ; ndim
    mov ecx,eax
    mov qword [rsp+16],1            ; ne0
    mov qword [rsp+24],1            ; ne1
    xor edx,edx
.tdim:
    lodsq
    cmp edx,0
    jne .td1
    mov [rsp+16],rax
    jmp .tdn
.td1:
    cmp edx,1
    jne .tdn
    mov [rsp+24],rax
.tdn:
    inc edx
    dec ecx
    jnz .tdim
    lodsd                           ; dtype
    mov r14d,eax
    lodsq                           ; offset
    add rax,[vis_mm_data]
    mov r15,rax                     ; raw_ptr
    push rsi                        ; save next tensor hdr ptr

    ; Global tensors first
    lea rdi,[vt_patch_w]
    call vis_str_eq
    jne .t_pw1
    mov [vis_pw0_raw],r15
    mov [vis_pw0_type],r14d
    jmp .t_next
.t_pw1:
    lea rdi,[vt_patch_w1]
    call vis_str_eq
    jne .t_pb
    mov [vis_pw1_raw],r15
    mov [vis_pw1_type],r14d
    jmp .t_next
.t_pb:
    lea rdi,[vt_patch_b]
    call vis_str_eq
    jne .t_pos
    mov rdi,r15
    mov esi,r14d
    mov edx,[vis_D]
    mov ecx,[vis_D_pad]
    call vis_upload_vec_f32
    mov [vis_patch_b_va],rax
    jmp .t_next
.t_pos:
    lea rdi,[vt_pos_w]
    call vis_str_eq
    jne .t_pln_w
    mov [vis_pos_raw],r15
    mov [vis_pos_type],r14d
    mov eax,[rsp+8+24]              ; ne1 = n_pos (rsp shifted +8 by push rsi)
    mov [vis_n_pos],eax
    ; Compute isqrt(n_pos) -> vis_orig_grid
    cvtsi2ss xmm0,eax
    sqrtss xmm0,xmm0
    cvtss2si eax,xmm0
    mov [vis_orig_grid],eax
    jmp .t_next
.t_pln_w:
    lea rdi,[vt_post_ln_w]
    call vis_str_eq
    jne .t_pln_b
    mov rdi,r15
    mov esi,r14d
    mov edx,[vis_D]
    mov ecx,[vis_D_pad]
    call vis_upload_vec_f32
    mov [vis_post_ln_w_va],rax
    jmp .t_next
.t_pln_b:
    lea rdi,[vt_post_ln_b]
    call vis_str_eq
    jne .t_soft
    mov rdi,r15
    mov esi,r14d
    mov edx,[vis_D]
    mov ecx,[vis_D_pad]
    call vis_upload_vec_f32
    mov [vis_post_ln_b_va],rax
    jmp .t_next
.t_soft:
    lea rdi,[vt_soft_norm]
    call vis_str_eq
    jne .t_inp
    mov rdi,r15
    mov esi,r14d
    mov edx,[vis_D]
    mov ecx,[vis_D_pad]
    call vis_upload_vec_f32
    mov [vis_soft_norm_va],rax
    jmp .t_next
.t_inp:
    lea rdi,[vt_mm_inp]
    call vis_str_eq
    jne .t_mm0w
    ; Gemma 3 mm.input_projection.weight: stored transposed (proj_dim, D) -> transpose=1!
    push qword 1
    mov rdi,r15
    mov esi,r14d
    mov edx,[vis_D]                 ; src_K = D
    mov ecx,[vis_proj_dim]          ; src_N = proj_dim
    mov r8d,[vis_D_pad]             ; pad_K
    mov r9d,[vis_proj_dim_pad]      ; pad_N
    call vis_upload_mat_f16
    add rsp,8
    mov [vis_mm_inp_va],rax
    jmp .t_next
.t_mm0w:
    lea rdi,[vt_mm0_w]
    call vis_str_eq
    jne .t_mm0b
    mov eax,[vis_D]
    shl eax,2                       ; 4*D
    push qword 0
    mov rdi,r15
    mov esi,r14d
    mov edx,eax
    mov ecx,eax
    mov r8d,eax
    mov r9d,eax
    call vis_upload_mat_f16
    add rsp,8
    mov [vis_mm0_w_va],rax
    jmp .t_next
.t_mm0b:
    lea rdi,[vt_mm0_b]
    call vis_str_eq
    jne .t_mm2w
    mov eax,[vis_D]
    shl eax,2
    mov rdi,r15
    mov esi,r14d
    mov edx,eax
    mov ecx,eax
    call vis_upload_vec_f32
    mov [vis_mm0_b_va],rax
    jmp .t_next
.t_mm2w:
    lea rdi,[vt_mm2_w]
    call vis_str_eq
    jne .t_mm2b
    mov eax,[vis_D]
    shl eax,2
    push qword 0
    mov rdi,r15
    mov esi,r14d
    mov edx,eax                     ; K = 4*D
    mov ecx,[vis_proj_dim]          ; N = proj_dim
    mov r8d,eax                     ; pad_K = 4*D
    mov r9d,[vis_proj_dim_pad]      ; pad_N
    call vis_upload_mat_f16
    add rsp,8
    mov [vis_mm2_w_va],rax
    jmp .t_next
.t_mm2b:
    lea rdi,[vt_mm2_b]
    call vis_str_eq
    jne .t_blk
    mov rdi,r15
    mov esi,r14d
    mov edx,[vis_proj_dim]
    mov ecx,[vis_proj_dim_pad]
    call vis_upload_vec_f32
    mov [vis_mm2_b_va],rax
    jmp .t_next

.t_blk:
    call vis_parse_blk_name
    jc .t_next
    cmp eax,[vis_L]
    jae .t_next
    imul rbp,rax,VIS_LAY_STRIDE
    lea rax,[vis_layers]
    add rbp,rax                     ; rbp = &vis_layers[l]

    %macro VIS_BLK_VEC 3
        lea rdi,[%1]
        call vis_slice_eq
        jne %%skip
        mov rdi,r15
        mov esi,r14d
        mov edx,[%2]
        mov ecx,[%2 %+ _pad]
        call vis_upload_vec_f32
        mov [rbp+%3],rax
        jmp .t_next
    %%skip:
    %endmacro
    VIS_BLK_VEC vt_s_ln1_w, vis_D, VL_LN1_W
    VIS_BLK_VEC vt_s_ln1_b, vis_D, VL_LN1_B
    VIS_BLK_VEC vt_s_ln2_w, vis_D, VL_LN2_W
    VIS_BLK_VEC vt_s_ln2_b, vis_D, VL_LN2_B
    VIS_BLK_VEC vt_s_q_b,   vis_D, VL_Q_B
    VIS_BLK_VEC vt_s_k_b,   vis_D, VL_K_B
    VIS_BLK_VEC vt_s_v_b,   vis_D, VL_V_B
    VIS_BLK_VEC vt_s_o_b,   vis_D, VL_O_B
    VIS_BLK_VEC vt_s_up_b,  vis_FFN, VL_UP_B
    VIS_BLK_VEC vt_s_dn_b,  vis_D, VL_DN_B

    ; attn_qkv.bias (3*D)
    lea rdi,[vt_s_qkv_b]
    call vis_slice_eq
    jne .tb_qw
    mov eax,[vis_D]
    imul eax,eax,3
    mov ecx,[vis_D_pad]
    imul ecx,ecx,3
    mov rdi,r15
    mov esi,r14d
    mov edx,eax
    call vis_upload_vec_f32
    mov [rbp+VL_Q_B],rax
    jmp .t_next
.tb_qw:
    %macro VIS_BLK_MAT 4
        lea rdi,[%1]
        call vis_slice_eq
        jne %%skip
        push qword 0
        mov rdi,r15
        mov esi,r14d
        mov edx,[%2]
        mov ecx,[%3]
        mov r8d,[%2 %+ _pad]
        mov r9d,[%3 %+ _pad]
        call vis_upload_mat_f16
        add rsp,8
        mov [rbp+%4],rax
        jmp .t_next
    %%skip:
    %endmacro
    VIS_BLK_MAT vt_s_q_w,  vis_D,   vis_D,   VL_Q_W
    VIS_BLK_MAT vt_s_k_w,  vis_D,   vis_D,   VL_K_W
    VIS_BLK_MAT vt_s_v_w,  vis_D,   vis_D,   VL_V_W
    VIS_BLK_MAT vt_s_o_w,  vis_D,   vis_D,   VL_O_W
    VIS_BLK_MAT vt_s_up_w, vis_D,   vis_FFN, VL_UP_W
    VIS_BLK_MAT vt_s_dn_w, vis_FFN, vis_D,   VL_DN_W

    ; attn_qkv.weight (D -> 3*D)
    lea rdi,[vt_s_qkv_w]
    call vis_slice_eq
    jne .t_next
    push qword 0
    mov rdi,r15
    mov esi,r14d
    mov edx,[vis_D]
    mov ecx,[vis_D]
    imul ecx,ecx,3
    mov r8d,[vis_D_pad]
    mov r9d,[vis_D_pad]
    imul r9d,r9d,3
    call vis_upload_mat_f16
    add rsp,8
    mov [rbp+VL_Q_W],rax

.t_next:
    pop rsi
    dec qword [rsp+8]
    jmp .tup_lp

.tup_done:
    ; Upload patch weights (summing .weight + .weight.1 if Qwen3-VL)
    cmp qword [vis_pw0_raw],0
    je vis_fail
    call vis_upload_patch_weights

    ; Compute max_patches & allocate GPU scratch buffers
    cmp dword [vis_proj_type],VIS_PROJ_GEMMA3
    jne .sz_q3vl
    mov eax,[vis_img_size]
    xor edx,edx
    div dword [vis_patch]
    imul eax,eax                    ; grid_s * grid_s
    mov [vis_max_patches],eax
    jmp .alloc_scratch
.sz_q3vl:
    mov eax,[vis_orig_grid]
    imul eax,eax
    cmp eax,VIS_QWEN3VL_MAX_PATCHES
    jbe .q3_mp_ok
    mov eax,VIS_QWEN3VL_MAX_PATCHES
.q3_mp_ok:
    mov [vis_max_patches],eax

.alloc_scratch:
    ; vis_x_va, vis_norm_va, vis_tmp_va, vis_pos_va: [max_patches, D_pad] f32 each
    mov eax,[vis_max_patches]
    mov edx,[vis_D_pad]
    imul rax,rdx
    shl rax,2
    mov r12,rax
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    mov [vis_x_va],rax
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    mov [vis_norm_va],rax
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    mov [vis_tmp_va],rax
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    mov [vis_pos_va],rax

    ; vis_big_va = max(max_patches*FFN_pad, max_patches*3*D_pad, max_patches*k_patch_pad) * 4
    mov eax,[vis_max_patches]
    mov edx,[vis_FFN_pad]
    imul r13,rax,1                  ; r13 = max_patches
    imul rdx,r13
    mov ecx,[vis_D_pad]
    imul ecx,ecx,3
    imul rcx,r13
    cmp rdx,rcx
    cmovb rdx,rcx
    mov ecx,[vis_k_patch_pad]
    imul rcx,r13
    cmp rdx,rcx
    cmovb rdx,rcx
    shl rdx,2
    mov rdi,rdx
    xor esi,esi
    call alloc_checked
    mov [vis_big_va],rax

    ; vis_emb_va: [max_patches/4, proj_dim_pad] f32 (covers both Gemma3 /16 and Qwen3-VL /4)
    mov rax,r13
    shr rax,2
    test rax,rax
    jnz .emb_nt_ok
    mov eax,1
.emb_nt_ok:
    mov edx,[vis_proj_dim_pad]
    imul rax,rdx
    shl rax,2
    mov rdi,rax
    xor esi,esi
    call alloc_checked
    mov [vis_emb_va],rax

    ; Gemma 3: pre-upload fixed v.position_embd.weight to vis_pos_va in <=512-row chunks!
    cmp dword [vis_proj_type],VIS_PROJ_GEMMA3
    jne .init_q3vl_rope
    mov rbx,[vis_host_buf]
    add rbx,VIS_OFF_STAGE_F32
    mov r14,[vis_pos_raw]
    mov r15d,[vis_pos_type]
    xor r12d,r12d                   ; chunk_start p = 0..n_pos-1
.gp_chunk:
    cmp r12d,[vis_n_pos]
    jae .ready_ok
    mov r13d,[vis_n_pos]
    sub r13d,r12d
    cmp r13d,512
    jbe .gp_cn_ok
    mov r13d,512                    ; chunk_rows <= 512 (<= 2.4 MiB for D=1152)
.gp_cn_ok:
    xor ebp,ebp                     ; dr = 0..r13-1
.gp_pos_lp:
    cmp ebp,r13d
    jae .gp_pos_up
    xor ecx,ecx
.gp_pos_c:
    cmp ecx,[vis_D_pad]
    jae .gp_pos_n
    cmp ecx,[vis_D]
    jae .gp_pos_z
    mov edx,[vis_D]
    lea eax,[r12d+ebp]
    imul rax,rdx
    add rax,rcx
    push rcx
    mov rdi,r14
    mov esi,r15d
    mov rdx,rax
    call vis_read_elem
    pop rcx
    mov edx,[vis_D_pad]
    mov eax,ebp
    imul rax,rdx
    add rax,rcx
    movss [rbx+rax*4],xmm0
    inc ecx
    jmp .gp_pos_c
.gp_pos_z:
    mov edx,[vis_D_pad]
    mov eax,ebp
    imul rax,rdx
    add rax,rcx
    mov dword [rbx+rax*4],0
    inc ecx
    jmp .gp_pos_c
.gp_pos_n:
    inc ebp
    jmp .gp_pos_lp
.gp_pos_up:
    mov edx,[vis_D_pad]
    mov eax,r12d
    imul rax,rdx
    shl rax,2
    add rax,[vis_pos_va]
    mov rdi,rax
    mov rsi,rbx
    mov eax,r13d
    imul rax,rdx
    shl rax,2
    mov rdx,rax
    call vis_upload_gpu
    add r12d,r13d
    jmp .gp_chunk

.init_q3vl_rope:
    ; Allocate coords buffer ([max_patches, 2] u32) and inv_freq ([hdim/4] f32)
    mov eax,[vis_max_patches]
    shl rax,3
    mov rdi,rax
    xor esi,esi
    call alloc_checked
    mov [vis_coords_va],rax
    mov eax,[vis_hdim]
    shr eax,2                       ; quarter = hdim/4
    mov r12d,eax
    shl rax,2
    mov rdi,rax
    xor esi,esi
    call alloc_checked
    mov [vis_invf_va],rax
    ; Compute inv_freq[i] = 10000^(-2i / half) via ratio r = exp(-2*ln(10000)/half)
    mov eax,[vis_hdim]
    shr eax,1                       ; half
    cvtsi2sd xmm1,eax
    movsd xmm0,[vis_d_neg2ln10k]
    divsd xmm0,xmm1
    call exp_f64                    ; xmm0 = ratio r (f64)
    movsd xmm2,xmm0
    mov eax,1
    cvtsi2sd xmm3,eax               ; cur = 1.0 (f64)
    mov rbx,[vis_host_buf]
    add rbx,VIS_OFF_STAGE_F32
    xor ecx,ecx
.if_lp:
    cmp ecx,r12d
    jae .if_up
    cvtsd2ss xmm0,xmm3
    movss [rbx+rcx*4],xmm0
    mulsd xmm3,xmm2
    inc ecx
    jmp .if_lp
.if_up:
    mov rdi,[vis_invf_va]
    mov rsi,rbx
    mov rdx,r12
    shl rdx,2
    call vis_upload_gpu

.ready_ok:
    mov byte [vis_ready],1
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%ifndef BAREMETAL_BRIDGE
; Linux helper: mmap mmproj file at RDI and call vis_load_mmproj_mem
vis_open_mmproj:
    push r12
    push r13
    call sys_openat_ro
    test rax,rax
    js vis_fail
    mov r12,rax
    sub rsp,144
    mov edi,r12d
    mov rsi,rsp
    call sys_fstat
    test rax,rax
    js vis_fail
    mov r13,[rsp+48]
    add rsp,144
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js vis_fail
    push rax
    mov rdi,r12
    call sys_close
    pop rdi
    mov rsi,r13
    call vis_load_mmproj_mem
    pop r13
    pop r12
    ret
%endif

; ============================================================================
; GPU Op Emitters for ViT Forward Pass
; ============================================================================
; vis_emit_gemm_f16(rdi=Y_va, rsi=W_va, rdx=X_va, ecx=M, r8d=K, r9d=B, [rsp+8]=flags)
vis_emit_gemm_f16:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    mov qword [args+0x18],0
    mov [args+0x20],ecx             ; M
    mov [args+0x24],r8d             ; K
    shl r8d,1
    mov [args+0x28],r8d             ; W_row_stride = K * 2
    mov eax,[rsp+8]
    mov [args+0x2c],eax             ; flags (bit0 = add_res)
    mov [args+0x30],r9d             ; B
    lea eax,[r9d+63]
    shr eax,6
    mov [grid_y],eax
    mov dword [grid_z],1
    shr ecx,6                       ; M / 64
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,ecx
    mov edi,k_gemm_f16_hmma_sm86
    call launch_ex
    ret

; vis_emit_bias(rdi=Y_va, rsi=bias_va, edx=N, ecx=B)
vis_emit_bias:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],edx
    mov [grid_y],ecx
    mov dword [grid_z],1
    lea esi,[edx+255]
    shr esi,8
    OP_EX k_add_bias_rows,rsi,256,24,1024
    ret

; vis_emit_ln(rdi=x_va, rsi=w_va, rdx=b_va, rcx=y_va, r8d=M)
vis_emit_ln:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    mov [args+0x18],rcx
    mov eax,[vis_D]
    mov [args+0x20],eax
    mov edx,[vis_eps]
    mov [args+0x24],edx
    cvtsi2ss xmm0,eax
    movss xmm1,[vis_f_one]
    divss xmm1,xmm0
    movss [args+0x28],xmm1          ; 1.0f / D
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_layernorm_rows,r8,256,40,1024
    ret

; vis_emit_gelu(rdi=x_va, esi=N_total)
vis_emit_gelu:
    mov [args+0x00],rdi
    mov [args+0x08],esi
    mov dword [grid_y],1
    mov dword [grid_z],1
    add esi,255
    shr esi,8
    OP_EX k_gelu_rows,rsi,256,24,1024
    ret

; Build Qwen3-VL dynamic pos_emb (bilinear align_corners=True) & (y,x) coords in 2x2 merge order,
; and upload both to GPU VRAM.
vis_upload_qwen3vl_pos_and_coords:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    ; [rsp+0]  = gh, [rsp+4] = gw, [rsp+8] = orig_s, [rsp+12] = p_idx
    ; [rsp+16] = pos_buf_host, [rsp+24] = coords_buf_host
    ; [rsp+32] = scale_y (f32), [rsp+36] = scale_x (f32)
    ; [rsp+40] = by, [rsp+44] = bx, [rsp+48] = dy, [rsp+52] = dx
    mov eax,[vis_grid_h]
    mov [rsp+0],eax
    mov ecx,[vis_grid_w]
    mov [rsp+4],ecx
    mov edx,[vis_orig_grid]
    mov [rsp+8],edx
    dec edx
    cvtsi2ss xmm0,edx
    mov eax,[rsp+0]
    dec eax
    test eax,eax
    jnz .sy_nz
    mov eax,1
.sy_nz:
    cvtsi2ss xmm1,eax
    divss xmm0,xmm1
    movss [rsp+32],xmm0             ; scale_y = (orig_s - 1) / max(gh - 1, 1)
    mov edx,[rsp+8]
    dec edx
    cvtsi2ss xmm0,edx
    mov eax,[rsp+4]
    dec eax
    test eax,eax
    jnz .sx_nz
    mov eax,1
.sx_nz:
    cvtsi2ss xmm1,eax
    divss xmm0,xmm1
    movss [rsp+36],xmm0             ; scale_x = (orig_s - 1) / max(gw - 1, 1)

    mov rax,[vis_host_buf]
    add rax,VIS_OFF_STAGE_F32
    mov [rsp+16],rax                ; pos_buf (up to 1024 * 1152 * 4 = 4.7 MiB)
    add rax,8<<20
    mov [rsp+24],rax                ; coords_buf (up to 1024 * 8 = 8 KiB)
    mov dword [rsp+12],0            ; p_idx = 0

    mov dword [rsp+40],0
.by:
    mov eax,[rsp+0]
    shr eax,1
    cmp [rsp+40],eax
    jae .up
    mov dword [rsp+44],0
.bx:
    mov eax,[rsp+4]
    shr eax,1
    cmp [rsp+44],eax
    jae .by_n
    mov dword [rsp+48],0
.dy:
    cmp dword [rsp+48],2
    jae .bx_n
    mov dword [rsp+52],0
.dx:
    cmp dword [rsp+52],2
    jae .dy_n

    ; py = by*2 + dy, px = bx*2 + dx
    mov eax,[rsp+40]
    shl eax,1
    add eax,[rsp+48]
    mov r12d,eax                    ; py
    mov eax,[rsp+44]
    shl eax,1
    add eax,[rsp+52]
    mov r13d,eax                    ; px

    ; Store coords[p_idx] = (py, px)
    mov edx,[rsp+12]
    mov rax,[rsp+24]
    mov [rax+rdx*8],r12d
    mov [rax+rdx*8+4],r13d

    ; Bilinear weights in orig_s x orig_s
    cvtsi2ss xmm0,r12d
    mulss xmm0,[rsp+32]             ; fy
    cvttss2si r8d,xmm0              ; y0
    cvtsi2ss xmm1,r8d
    subss xmm0,xmm1                 ; wy
    movss xmm2,[vis_f_one]
    subss xmm2,xmm0                 ; 1 - wy
    lea r9d,[r8d+1]
    mov eax,[rsp+8]
    dec eax
    cmp r9d,eax
    cmova r9d,eax                   ; y1

    cvtsi2ss xmm3,r13d
    mulss xmm3,[rsp+36]             ; fx
    cvttss2si r10d,xmm3             ; x0
    cvtsi2ss xmm4,r10d
    subss xmm3,xmm4                 ; wx
    movss xmm4,[vis_f_one]
    subss xmm4,xmm3                 ; 1 - wx
    lea r11d,[r10d+1]
    cmp r11d,eax
    cmova r11d,eax                  ; x1

    ; 4 corner weights in xmm5..xmm8
    movaps xmm5,xmm2
    mulss xmm5,xmm4                 ; w00
    movaps xmm6,xmm2
    mulss xmm6,xmm3                 ; w01
    movaps xmm7,xmm0
    mulss xmm7,xmm4                 ; w10
    movaps xmm8,xmm0
    mulss xmm8,xmm3                 ; w11

    ; 4 corner base indices in orig_s grid: idx = (y * orig_s + x) * D
    mov ebp,[rsp+8]                 ; orig_s
    mov ecx,[vis_D]
    imul r8d,ebp
    add r8d,r10d
    imul r8,rcx                     ; base00 (elem idx)
    mov eax,[rsp+8]
    imul r8d,1                      ; (keep r8 full 64-bit)
    ; Recompute cleanly without clobbering:
    mov eax,[rsp+8]
    mov r12d,r9d                    ; save y1
    mov r13d,r11d                   ; save x1
    ; Wait: r8 already = (y0*orig_s + x0)*D; compute r9=(y0*orig_s+x1)*D, r10=(y1*orig_s+x0)*D, r11=(y1*orig_s+x1)*D
    mov r9,r8
    mov eax,r13d
    sub eax,r10d
    imul rax,rcx
    add r9,rax                      ; base01
    mov eax,r12d
    imul eax,ebp
    add eax,r10d
    imul rax,rcx
    mov r10,rax                     ; base10
    mov eax,r12d
    imul eax,ebp
    add eax,r13d
    imul rax,rcx
    mov r11,rax                     ; base11

    ; Output row pointer = pos_buf + p_idx * D_pad * 4
    mov eax,[rsp+12]
    mov edx,[vis_D_pad]
    imul rax,rdx
    shl rax,2
    add rax,[rsp+16]
    mov rbx,rax                     ; dst row ptr
    mov r14,[vis_pos_raw]
    mov r15d,[vis_pos_type]
    xor ebp,ebp                     ; d = 0..D_pad-1
.d_lp:
    cmp ebp,[vis_D_pad]
    jae .dx_n
    cmp ebp,[vis_D]
    jae .d_zero
    ; Blend 4 corners (fast F32 path if pos_type == 0)
    test r15d,r15d
    jnz .d_gen
    lea rax,[r8+rbp]
    movss xmm9,[r14+rax*4]
    mulss xmm9,xmm5
    lea rax,[r9+rbp]
    movss xmm10,[r14+rax*4]
    mulss xmm10,xmm6
    addss xmm9,xmm10
    lea rax,[r10+rbp]
    movss xmm10,[r14+rax*4]
    mulss xmm10,xmm7
    addss xmm9,xmm10
    lea rax,[r11+rbp]
    movss xmm10,[r14+rax*4]
    mulss xmm10,xmm8
    addss xmm9,xmm10
    movss [rbx+rbp*4],xmm9
    inc ebp
    jmp .d_lp
.d_gen:
    mov rdi,r14
    mov esi,r15d
    lea rdx,[r8+rbp]
    call vis_read_elem
    movaps xmm9,xmm0
    mulss xmm9,xmm5
    lea rdx,[r9+rbp]
    call vis_read_elem
    mulss xmm0,xmm6
    addss xmm9,xmm0
    lea rdx,[r10+rbp]
    call vis_read_elem
    mulss xmm0,xmm7
    addss xmm9,xmm0
    lea rdx,[r11+rbp]
    call vis_read_elem
    mulss xmm0,xmm8
    addss xmm9,xmm0
    movss [rbx+rbp*4],xmm9
    inc ebp
    jmp .d_lp
.d_zero:
    mov dword [rbx+rbp*4],0
    inc ebp
    jmp .d_lp

.dx_n:
    inc dword [rsp+12]
    inc dword [rsp+52]
    jmp .dx
.dy_n:
    inc dword [rsp+48]
    jmp .dy
.bx_n:
    inc dword [rsp+44]
    jmp .bx
.by_n:
    inc dword [rsp+40]
    jmp .by

.up:
    mov eax,[vis_n_patches]
    mov edx,[vis_D_pad]
    imul rax,rdx
    shl rax,2
    mov rdi,[vis_pos_va]
    mov rsi,[rsp+16]
    mov rdx,rax
    call vis_upload_gpu
    mov eax,[vis_n_patches]
    shl rax,3
    mov rdi,[vis_coords_va]
    mov rsi,[rsp+24]
    mov rdx,rax
    call vis_upload_gpu

    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; vis_encode_image_mem(rdi=img_bytes, rsi=img_len) -> rax=n_toks (or -1), rdx=vis_emb_va
; Decodes BMP/PPM/PNG, resizes, extracts patches, runs full GPU ViT + projector!
; ============================================================================
vis_encode_image_mem:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64                      ; [rsp+0..39] = patch_params_40b
    cmp byte [vis_ready],0
    je .err

    ; 1. Decode image into host_buf[VIS_OFF_DEC_RGB]
    mov r12,rdi
    mov r13,rsi
    mov rdi,[vis_host_buf]
    add rdi,VIS_OFF_IMG_SCRATCH
    mov esi,VIS_CAP_IMG_SCRATCH
    call img_set_scratch

    mov rdi,r12
    mov rsi,r13
    mov rdx,[vis_host_buf]
    add rdx,VIS_OFF_DEC_RGB
    mov ecx,VIS_CAP_DEC_RGB
    lea r8,[vis_img_w]
    lea r9,[vis_img_h]
    call img_decode
    test eax,eax
    js .err

    ; 2. Pick target (dw, dh)
    cmp dword [vis_proj_type],VIS_PROJ_GEMMA3
    jne .pick_q3vl
    mov r14d,[vis_img_size]         ; dw = image_size (e.g. 896 or 112)
    mov r15d,r14d                   ; dh = image_size
    jmp .do_resize
.pick_q3vl:
    ; Dynamic resize to multiples of step = patch * merge, keeping patches <= vis_max_patches
    mov ebx,[vis_patch]
    imul ebx,[vis_merge]            ; step (32)
    mov eax,[vis_img_w]
    mov ecx,ebx
    shr ecx,1
    add eax,ecx
    xor edx,edx
    div ebx
    test eax,eax
    jnz .qw_ok
    mov eax,1
.qw_ok:
    imul eax,ebx
    mov r14d,eax                    ; dw
    mov eax,[vis_img_h]
    add eax,ecx
    xor edx,edx
    div ebx
    test eax,eax
    jnz .qh_ok
    mov eax,1
.qh_ok:
    imul eax,ebx
    mov r15d,eax                    ; dh
    ; Scale down if (dw/P)*(dh/P) > vis_max_patches
.q3_clamp:
    mov eax,r14d
    xor edx,edx
    div dword [vis_patch]
    mov ecx,eax
    mov eax,r15d
    xor edx,edx
    div dword [vis_patch]
    imul eax,ecx
    cmp eax,[vis_max_patches]
    jbe .do_resize
    ; Shrink whichever dim is larger by 1 step (preserves aspect ratio cleanly!)
    cmp r14d,r15d
    jb .shrink_h
    cmp r14d,ebx
    jbe .shrink_h
    sub r14d,ebx
    jmp .q3_clamp
.shrink_h:
    cmp r15d,ebx
    jbe .do_resize
    sub r15d,ebx
    jmp .q3_clamp

.do_resize:
    ; Compute grid_w, grid_h, n_patches
    mov eax,r14d
    xor edx,edx
    div dword [vis_patch]
    mov [vis_grid_w],eax
    mov ecx,eax
    mov eax,r15d
    xor edx,edx
    div dword [vis_patch]
    mov [vis_grid_h],eax
    imul eax,ecx
    mov [vis_n_patches],eax

    ; Resize DEC_RGB -> RES_RGB (skip if already exact dimensions!)
    mov r12,[vis_host_buf]
    add r12,VIS_OFF_DEC_RGB         ; rgb_for_patches
    cmp r14d,[vis_img_w]
    jne .need_res
    cmp r15d,[vis_img_h]
    je .extract
.need_res:
    mov rdi,r12
    mov esi,[vis_img_w]
    mov edx,[vis_img_h]
    mov rcx,[vis_host_buf]
    add rcx,VIS_OFF_RES_RGB
    mov r12,rcx
    mov r8d,r14d
    mov r9d,r15d
    call img_resize_bilinear

.extract:
    ; Build params_40b on stack & extract normalized CHW patches -> STAGE_F32
    mov eax,[vis_patch]
    mov [rsp+0],eax
    mov eax,[vis_k_patch_pad]
    mov [rsp+4],eax
    mov eax,[vis_merge]
    mov [rsp+8],eax
    mov dword [rsp+12],0
    mov eax,[vis_mean+0]
    mov [rsp+16],eax
    mov eax,[vis_mean+4]
    mov [rsp+20],eax
    mov eax,[vis_mean+8]
    mov [rsp+24],eax
    mov eax,[vis_std+0]
    mov [rsp+28],eax
    mov eax,[vis_std+4]
    mov [rsp+32],eax
    mov eax,[vis_std+8]
    mov [rsp+36],eax

    mov rdi,r12                     ; rgb
    mov esi,r14d                    ; w
    mov edx,r15d                    ; h
    mov rcx,[vis_host_buf]
    add rcx,VIS_OFF_STAGE_F32
    mov r8,rsp
    call img_extract_patches

    ; Upload patches [n_patches, k_patch_pad] f32 -> vis_big_va
    mov eax,[vis_n_patches]
    mov edx,[vis_k_patch_pad]
    imul rax,rdx
    shl rax,2
    mov rdi,[vis_big_va]
    mov rsi,[vis_host_buf]
    add rsi,VIS_OFF_STAGE_F32
    mov rdx,rax
    call vis_upload_gpu

    ; For Qwen3-VL: build & upload interpolated pos_emb + (y, x) coords
    cmp dword [vis_proj_type],VIS_PROJ_QWEN3VL
    jne .run_gpu
    call vis_upload_qwen3vl_pos_and_coords

.run_gpu:
    ; Target main qmd_pool for vision graph submission
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov r14d,[vis_n_patches]        ; r14 = M (number of patches)

    ; Step 1: Patchify: vis_x = vis_big @ patch_w^T + patch_b + pos_emb
    push qword 0                    ; flags = 0
    mov rdi,[vis_x_va]
    mov rsi,[vis_patch_w_va]
    mov rdx,[vis_big_va]
    mov ecx,[vis_D_pad]
    mov r8d,[vis_k_patch_pad]
    mov r9d,r14d
    call vis_emit_gemm_f16
    add rsp,8
    mov rdi,[vis_x_va]
    mov rsi,[vis_patch_b_va]
    mov edx,[vis_D_pad]
    mov ecx,r14d
    call vis_emit_bias
    ; Add position_embd: vis_x += 1.0 * vis_pos_va
    mov rax,[vis_x_va]
    mov [args+0x00],rax
    mov rax,[vis_pos_va]
    mov [args+0x08],rax
    mov eax,[vis_D_pad]
    imul eax,r14d
    mov [args+0x10],eax
    mov edx,[vis_f_one]
    mov [args+0x14],edx
    mov [args+0x18],edx
    mov dword [grid_y],1
    mov dword [grid_z],1
    add eax,255
    shr eax,8
    OP_EX k_axpy_scale,rax,256,24,1024

    ; Precompute attn_scale = 1 / sqrt(hdim) in r15d
    cvtsi2ss xmm0,[vis_hdim]
    sqrtss xmm0,xmm0
    movss xmm1,[vis_f_one]
    divss xmm1,xmm0
    movd r15d,xmm1                  ; r15d = attn_scale (f32 bits)

    ; Step 2: ViT Layer Loop (l = 0..vis_L-1)
    xor r12d,r12d
    lea r13,[vis_layers]
.vit_blk:
    cmp r12d,[vis_L]
    jae .vit_post

    ; 2a. LayerNorm 1: vis_x -> vis_norm
    mov rdi,[vis_x_va]
    mov rsi,[r13+VL_LN1_W]
    mov rdx,[r13+VL_LN1_B]
    mov rcx,[vis_norm_va]
    mov r8d,r14d
    call vis_emit_ln

    ; 2b. Q/K/V projection + Attention
    cmp dword [vis_proj_type],VIS_PROJ_QWEN3VL
    je .blk_q3vl_attn

    ; Gemma 3: separate Q, K, V in vis_big_va[0], [M*D_pad], [2*M*D_pad]
    mov eax,[vis_D_pad]
    imul rax,r14
    shl rax,2                       ; q_bytes = M * D_pad * 4
    mov rbx,rax                     ; rbx = q_bytes

    push qword 0
    mov rdi,[vis_big_va]
    mov rsi,[r13+VL_Q_W]
    mov rdx,[vis_norm_va]
    mov ecx,[vis_D_pad]
    mov r8d,[vis_D_pad]
    mov r9d,r14d
    call vis_emit_gemm_f16
    add rsp,8
    mov rdi,[vis_big_va]
    mov rsi,[r13+VL_Q_B]
    mov edx,[vis_D_pad]
    mov ecx,r14d
    call vis_emit_bias

    push qword 0
    mov rdi,[vis_big_va]
    add rdi,rbx
    mov rsi,[r13+VL_K_W]
    mov rdx,[vis_norm_va]
    mov ecx,[vis_D_pad]
    mov r8d,[vis_D_pad]
    mov r9d,r14d
    call vis_emit_gemm_f16
    add rsp,8
    mov rdi,[vis_big_va]
    add rdi,rbx
    mov rsi,[r13+VL_K_B]
    mov edx,[vis_D_pad]
    mov ecx,r14d
    call vis_emit_bias

    push qword 0
    mov rdi,[vis_big_va]
    lea rdi,[rdi+rbx*2]
    mov rsi,[r13+VL_V_W]
    mov rdx,[vis_norm_va]
    mov ecx,[vis_D_pad]
    mov r8d,[vis_D_pad]
    mov r9d,r14d
    call vis_emit_gemm_f16
    add rsp,8
    mov rdi,[vis_big_va]
    lea rdi,[rdi+rbx*2]
    mov rsi,[r13+VL_V_B]
    mov edx,[vis_D_pad]
    mov ecx,r14d
    call vis_emit_bias

    ; Bidirectional attention (separate Q, K, V, stride = D_pad)
    mov rax,[vis_big_va]
    mov [args+0x00],rax
    lea rdx,[rax+rbx]
    mov [args+0x08],rdx
    lea rdx,[rax+rbx*2]
    mov [args+0x10],rdx
    mov rax,[vis_tmp_va]
    mov [args+0x18],rax
    mov [args+0x20],r14d            ; M
    mov eax,[vis_H]
    mov [args+0x24],eax             ; H
    mov ecx,[vis_hdim]
    mov [args+0x28],ecx             ; hdim
    mov ecx,[vis_D_pad]
    mov [args+0x2c],ecx             ; stride
    mov [args+0x30],r15d            ; scale
    mov [grid_y],r14d
    mov dword [grid_z],1
    OP_EX k_vit_attn_bidir,rax,32,56,1024
    jmp .blk_attn_out

.blk_q3vl_attn:
    ; Qwen3-VL: fused QKV [M, 3*D_pad] + 2D RoPE + bidirectional attention
    mov eax,[vis_D_pad]
    imul eax,eax,3
    push qword 0
    mov rdi,[vis_big_va]
    mov rsi,[r13+VL_Q_W]
    mov rdx,[vis_norm_va]
    mov ecx,eax                     ; M = 3*D_pad
    mov r8d,[vis_D_pad]             ; K = D_pad
    mov r9d,r14d                    ; B = n_patches
    call vis_emit_gemm_f16
    add rsp,8
    mov eax,[vis_D_pad]
    imul eax,eax,3
    mov rdi,[vis_big_va]
    mov rsi,[r13+VL_Q_B]
    mov edx,eax
    mov ecx,r14d
    call vis_emit_bias

    ; 2D RoPE in-place on Q (vis_big_va) and K (vis_big_va + D_pad*4)
    mov eax,[vis_D_pad]
    shl rax,2                       ; D_pad * 4 bytes
    mov rdx,[vis_big_va]
    mov [args+0x00],rdx
    lea rcx,[rdx+rax]
    mov [args+0x08],rcx
    mov rdx,[vis_coords_va]
    mov [args+0x10],rdx
    mov rdx,[vis_invf_va]
    mov [args+0x18],rdx
    mov edx,[vis_H]
    mov [args+0x20],edx
    mov ecx,[vis_hdim]
    mov [args+0x24],ecx
    mov ecx,[vis_D_pad]
    imul ecx,ecx,3
    mov [args+0x28],ecx             ; stride = 3*D_pad
    mov [grid_y],r14d
    mov dword [grid_z],1
    OP_EX k_vit_rope_2d,rdx,32,56,1024

    ; Bidirectional attention (fused QKV, stride = 3*D_pad)
    mov eax,[vis_D_pad]
    shl rax,2
    mov rdx,[vis_big_va]
    mov [args+0x00],rdx
    lea rcx,[rdx+rax]
    mov [args+0x08],rcx
    lea rcx,[rdx+rax*2]
    mov [args+0x10],rcx
    mov rdx,[vis_tmp_va]
    mov [args+0x18],rdx
    mov [args+0x20],r14d
    mov edx,[vis_H]
    mov [args+0x24],edx
    mov ecx,[vis_hdim]
    mov [args+0x28],ecx
    mov ecx,[vis_D_pad]
    imul ecx,ecx,3
    mov [args+0x2c],ecx
    mov [args+0x30],r15d
    mov [grid_y],r14d
    mov dword [grid_z],1
    OP_EX k_vit_attn_bidir,rdx,32,56,1024

.blk_attn_out:
    ; 2c. attn_out with fused residual add (flags=1): vis_x += vis_tmp @ W_o^T + b_o
    push qword 1                    ; flags = add_res!
    mov rdi,[vis_x_va]
    mov rsi,[r13+VL_O_W]
    mov rdx,[vis_tmp_va]
    mov ecx,[vis_D_pad]
    mov r8d,[vis_D_pad]
    mov r9d,r14d
    call vis_emit_gemm_f16
    add rsp,8
    mov rdi,[vis_x_va]
    mov rsi,[r13+VL_O_B]
    mov edx,[vis_D_pad]
    mov ecx,r14d
    call vis_emit_bias

    ; 2d. LayerNorm 2: vis_x -> vis_norm
    mov rdi,[vis_x_va]
    mov rsi,[r13+VL_LN2_W]
    mov rdx,[r13+VL_LN2_B]
    mov rcx,[vis_norm_va]
    mov r8d,r14d
    call vis_emit_ln

    ; 2e. FFN up + bias + GELU
    push qword 0
    mov rdi,[vis_big_va]
    mov rsi,[r13+VL_UP_W]
    mov rdx,[vis_norm_va]
    mov ecx,[vis_FFN_pad]
    mov r8d,[vis_D_pad]
    mov r9d,r14d
    call vis_emit_gemm_f16
    add rsp,8
    mov rdi,[vis_big_va]
    mov rsi,[r13+VL_UP_B]
    mov edx,[vis_FFN_pad]
    mov ecx,r14d
    call vis_emit_bias
    mov rdi,[vis_big_va]
    mov esi,[vis_FFN_pad]
    imul esi,r14d
    call vis_emit_gelu

    ; 2f. FFN down with fused residual add (flags=1) + bias
    push qword 1
    mov rdi,[vis_x_va]
    mov rsi,[r13+VL_DN_W]
    mov rdx,[vis_big_va]
    mov ecx,[vis_D_pad]
    mov r8d,[vis_FFN_pad]
    mov r9d,r14d
    call vis_emit_gemm_f16
    add rsp,8
    mov rdi,[vis_x_va]
    mov rsi,[r13+VL_DN_B]
    mov edx,[vis_D_pad]
    mov ecx,r14d
    call vis_emit_bias

    ; Flush every 4 layers to stay well inside HOST_QMDS (2048) budget!
    mov eax,r12d
    and eax,3
    cmp eax,3
    jne .vit_blk_n
    call flush_graph
.vit_blk_n:
    inc r12d
    add r13,VIS_LAY_STRIDE
    jmp .vit_blk

.vit_post:
    ; Step 3: Post LayerNorm: vis_x -> vis_x
    mov rdi,[vis_x_va]
    mov rsi,[vis_post_ln_w_va]
    mov rdx,[vis_post_ln_b_va]
    mov rcx,[vis_x_va]
    mov r8d,r14d
    call vis_emit_ln

    ; Step 4: Multimodal Projector
    cmp dword [vis_proj_type],VIS_PROJ_GEMMA3
    jne .proj_q3vl

    ; Gemma 3: 4x4 spatial avg pool + mm.soft_emb_norm -> vis_norm_va, then mm.input_projection -> vis_emb_va
    mov eax,[vis_grid_w]            ; grid_s (64 or 8)
    mov ecx,eax
    shr ecx,2                       ; out_s = grid_s / 4
    imul ecx,ecx                    ; n_vis_toks = out_s * out_s
    mov [vis_n_toks],ecx

    mov rdx,[vis_x_va]
    mov [args+0x00],rdx
    mov rdx,[vis_soft_norm_va]
    mov [args+0x08],rdx
    mov rdx,[vis_norm_va]
    mov [args+0x10],rdx
    mov edx,[vis_D]
    mov [args+0x18],edx
    mov [args+0x1c],eax             ; grid_s
    mov dword [args+0x20],4         ; pool_k = 4
    mov edx,[vis_eps]
    mov [args+0x24],edx
    cvtsi2ss xmm0,[vis_D]
    movss xmm1,[vis_f_one]
    divss xmm1,xmm0
    movss [args+0x28],xmm1          ; 1 / D
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_vit_pool_gemma3,rcx,256,40,1024

    ; Linear projection: vis_emb_va = vis_norm_va @ mm_inp^T
    push qword 0
    mov rdi,[vis_emb_va]
    mov rsi,[vis_mm_inp_va]
    mov rdx,[vis_norm_va]
    mov ecx,[vis_proj_dim_pad]
    mov r8d,[vis_D_pad]
    mov r9d,[vis_n_toks]
    call vis_emit_gemm_f16
    add rsp,8
    jmp .proj_done

.proj_q3vl:
    ; Qwen3-VL: vis_x_va is ALREADY in 2x2 merge order -> zero-copy [N/4, 4*D]!
    mov eax,r14d
    shr eax,2
    mov [vis_n_toks],eax
    mov ebx,[vis_D]
    shl ebx,2                       ; 4*D

    ; mm.0 + bias + GELU -> vis_big_va
    push qword 0
    mov rdi,[vis_big_va]
    mov rsi,[vis_mm0_w_va]
    mov rdx,[vis_x_va]
    mov ecx,ebx
    mov r8d,ebx
    mov r9d,[vis_n_toks]
    call vis_emit_gemm_f16
    add rsp,8
    mov rdi,[vis_big_va]
    mov rsi,[vis_mm0_b_va]
    mov edx,ebx
    mov ecx,[vis_n_toks]
    call vis_emit_bias
    mov rdi,[vis_big_va]
    mov esi,ebx
    imul esi,[vis_n_toks]
    call vis_emit_gelu

    ; mm.2 + bias -> vis_emb_va
    push qword 0
    mov rdi,[vis_emb_va]
    mov rsi,[vis_mm2_w_va]
    mov rdx,[vis_big_va]
    mov ecx,[vis_proj_dim_pad]
    mov r8d,ebx
    mov r9d,[vis_n_toks]
    call vis_emit_gemm_f16
    add rsp,8
    mov rdi,[vis_emb_va]
    mov rsi,[vis_mm2_b_va]
    mov edx,[vis_proj_dim_pad]
    mov ecx,[vis_n_toks]
    call vis_emit_bias

.proj_done:
    call flush_graph
    mov eax,[vis_n_toks]
    mov rdx,[vis_emb_va]
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.err:
    mov rax,-1
    xor edx,edx
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%ifndef BAREMETAL_BRIDGE
; Linux helper: open & mmap image file at RDI, call vis_encode_image_mem, munmap.
vis_encode_image_file:
    push r12
    push r13
    push r14
    call sys_openat_ro
    test rax,rax
    js .fail
    mov r12,rax
    sub rsp,144
    mov edi,r12d
    mov rsi,rsp
    call sys_fstat
    test rax,rax
    js .fail
    mov r13,[rsp+48]
    add rsp,144
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js .fail
    mov r14,rax
    mov rdi,r12
    call sys_close
    mov rdi,r14
    mov rsi,r13
    call vis_encode_image_mem
    push rax
    push rdx
    mov rdi,r14
    mov rsi,r13
    call sys_munmap
    pop rdx
    pop rax
    pop r14
    pop r13
    pop r12
    ret
.fail:
    mov rax,-1
    xor edx,edx
    pop r14
    pop r13
    pop r12
    ret

; Linux helper: dump [vis_n_toks, vis_proj_dim] F32 vision embeddings to file at RDI.
vis_dump_emb_file:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                     ; out path
    mov eax,[vis_n_toks]
    mov edx,[vis_proj_dim_pad]
    imul rax,rdx
    shl rax,2
    mov r13,rax                     ; total bytes (padded rows)
    ; DMA back from vis_emb_va -> [stage]
    mov rdi,[stage]
    mov rsi,[vis_emb_va]
    mov rdx,r13
    call gpu_dma_copy
    ; Open output file for writing
    mov rdi,r12
    call sys_openat_wr
    test rax,rax
    js vis_fail
    mov r14,rax
    ; Write row-by-row (trimming pad if proj_dim != proj_dim_pad)
    mov rbx,[stage]
    xor ecx,ecx                     ; row = 0..vis_n_toks-1
.w_lp:
    cmp ecx,[vis_n_toks]
    jae .w_done
    push rcx
    mov edi,r14d
    mov rsi,rbx
    mov edx,[vis_proj_dim]
    shl rdx,2
    call sys_write_all
    pop rcx
    mov eax,[vis_proj_dim_pad]
    shl rax,2
    add rbx,rax
    inc ecx
    jmp .w_lp
.w_done:
    mov rdi,r14
    call sys_close
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif
