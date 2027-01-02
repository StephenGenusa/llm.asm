; ============================================================================
; kernels_generic.asm — Additive SM86/SM89 SASS kernels for Tier 1 & Tier 2
;   General LLM Architectures (Llama, Mistral3, Qwen2/3/3-MoE, SmolLM3, OLMo2,
;   Granite, Cohere2, Phi-3/4, Gemma 2/3, GLM-4/4-MoE, GPT-OSS)
;
;   1. k_add_bias_rows                 (batched row bias add Y[b,i] += bias[i])
;   2. k_axpy_scale                    (dst[i] = dst[i]*a + src[i]*b)
;   3. k_qk_rope_kv_gen{,_half,_q8,_fp8}
;      (hdim=64/128/256, opt QK-RMSNorm, NoPE/NORM/NEOX + partial RoPE + inv_freq
;       table, SWA ring-buffer store)
;   4. k_attn_gen{64,128,256}{,_half,_q8,_fp8}
;      (4-warp FlashDecoding, non-pow2 GQA ratio, custom attn_scale, SWA ring,
;       optional attn logit softcap, optional GPT-OSS per-head attention sink)
; ============================================================================

; ----------------------------------------------------------------------------
; 1. k_add_bias_rows
;    grid = (ceil(N / 256), B, 1), block = 256, regs = 24, shmem = 0x400
;    c0[0x160] u64 y_va    ([B, N] f32, in-place)
;    c0[0x168] u64 bias_va ([N] f32)
;    c0[0x170] u32 N
; ----------------------------------------------------------------------------
KERNEL k_add_bias_rows
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; bias_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(4)          ; N
    S_IMAD_I            R3, R1, 256, R0, CTRL_WAIT(3, 6) ; i
    S_ISETP_U32_R       CMP_GE, P0, R3, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R9, R2, R8, R3, CTRL_WAIT(4, 6) ; b*N + i
    S_IMAD_WIDE_U32_I   R4, R9, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R3, 4, R6, CTRL_ALU(6)
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R11, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R10, R10, R11, CTRL_WAIT(3, 6)
    S_STG_E             R4, 0, R10, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 2. k_axpy_scale
;    grid = (ceil(N / 256), 1, 1), block = 256, regs = 24, shmem = 0x400
;    c0[0x160] u64 dst_va ([N] f32, in-place)
;    c0[0x168] u64 src_va ([N] f32, only read if b != 0.0f)
;    c0[0x170] u32 N
;    c0[0x174] f32 a
;    c0[0x178] f32 b
; ----------------------------------------------------------------------------
KERNEL k_axpy_scale
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; dst_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; src_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; N
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)          ; a
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; b
    S_IMAD_I            R2, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(6)
    S_LDG_E             R11, R4, 0, CTRL_WR(0, 4)
    S_FMUL_R            R11, R11, R9, CTRL_WAIT(1, 6)
    S_FSETP_R           CMP_EQ, P1, R10, RZ, CTRL_YLD(13)
    S_BRA               .axpy_st, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R2, 4, R6, CTRL_ALU(6)
    S_LDG_E             R12, R6, 0, CTRL_WR(1, 4)
    S_FFMA_R            R11, R12, R10, R11, CTRL_WAIT(2, 6)
.axpy_st:
    S_STG_E             R4, 0, R11, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 3. k_qk_rope_kv_gen{,_half,_q8,_fp8}
;    hdim in {64, 128, 256}, block = hdim, grid = (nhead + 2*nkv, T, 1),
;    regs = 48, shmem = 0x800.
;    c0[0x160] u64 sq_va        ([T, qwidth] in-place)
;    c0[0x168] u64 sk_va        ([T, kvwidth])
;    c0[0x170] u64 sv_va        ([T, kvwidth])
;    c0[0x178] u64 k_cache_va
;    c0[0x180] u64 v_cache_va
;    c0[0x188] u64 qn_va        (0 = no Q-norm, else [hdim] f32)
;    c0[0x190] u64 kn_va        (0 = no K-norm, else [hdim] f32)
;    c0[0x198] u64 state_va     ([+4] = u32 start_pos)
;    c0[0x1a0] u64 inv_freq_va  ([rot/2] f32 precomputed inv_freq)
;    c0[0x1a8] u32 nhead
;    c0[0x1ac] u32 nkv
;    c0[0x1b0] u32 hdim         (64, 128, or 256)
;    c0[0x1b4] u32 rot          (<= hdim, even)
;    c0[0x1b8] u32 rope_mode    (0 = NoPE, 1 = NORM (2i,2i+1), 2 = NEOX (i,i+rot/2))
;    c0[0x1bc] u32 kv_mask      (ring_cap-1 for SWA, 0xffffffff for global)
;    c0[0x1c0] f32 eps
;    c0[0x1c4] f32 inv_hdim     (1.0 / hdim)
; ----------------------------------------------------------------------------
%macro QK_ROPE_KV_GEN 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; tid (0..hdim-1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; head slot
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b (0..T-1)
    S_MOV_C0            R4,  0x198, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R5,  0x19c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1a8, CTRL_ALU(1)         ; nhead
    S_MOV_C0            R11, 0x1ac, CTRL_ALU(1)         ; nkv
    S_MOV_C0            R12, 0x1b0, CTRL_ALU(1)         ; hdim
    S_MOV_C0            R13, 0x1bc, CTRL_ALU(1)         ; kv_mask
    S_MOV_C0            R14, 0x1c0, CTRL_ALU(1)         ; eps
    S_MOV_C0            R15, 0x1c4, CTRL_ALU(4)         ; inv_hdim
    S_LDG_E             R3, R4, 4, CTRL_WR_RD_WAIT(3, 5, 0, 2) ; start_pos (wr=3, rd=5)

    S_IADD3_R           R16, R10, R11, RZ, CTRL_WAIT(39, 6) ; wait bars 0,1,2 + rd 5
    S_IMAD_R            R17, R11, R12, RZ, CTRL_ALU(6)  ; kvwidth = nkv * hdim
    S_ISETP_U32_R       CMP_GE, P0, R1, R16, CTRL_YLD(13)
    S_BRA               %%v_copy, PRED_P0, CTRL_ALU(5)

    ; Q (cta < nhead) or K (cta >= nhead)
    S_ISETP_U32_R       CMP_LT, P3, R1, R10, CTRL_YLD(13)
    S_BRA               %%is_k, PRED_NP3, CTRL_ALU(5)

    ; Q head: contiguous stride qwidth = nhead * hdim
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; sq_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)          ; qn_va
    S_MOV_C0            R9, 0x18c, CTRL_ALU(6)
    S_IMAD_R            R18, R10, R12, RZ, CTRL_ALU(6)  ; qwidth
    S_IMAD_R            R19, R2, R18, RZ, CTRL_ALU(6)
    S_IMAD_R            R19, R1, R12, R19, CTRL_ALU(6)
    S_IADD3_R           R19, R19, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(6)
    S_MOV_R             R6, R4, CTRL_ALU(1)
    S_MOV_R             R7, R5, CTRL_ALU(2)
    S_IADD3_R           R20, R3, R2, RZ, CTRL_WAIT(8, 6) ; abs_pos = start_pos + b
    S_BRA               %%norm_stage, PRED_PT, CTRL_ALU(5)

%%is_k:
    S_ISUB_R            R18, R1, R10, CTRL_ALU(6)       ; kh
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)          ; sk_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)          ; k_cache_va
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)          ; kn_va
    S_MOV_C0            R9, 0x194, CTRL_ALU(6)
    S_IMAD_R            R19, R2, R17, RZ, CTRL_ALU(6)
    S_IMAD_R            R19, R18, R12, R19, CTRL_ALU(6)
    S_IADD3_R           R19, R19, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(1)
    S_IADD3_R           R20, R3, R2, RZ, CTRL_WAIT(8, 6) ; abs_pos
    S_LOP3_R            R21, R20, R13, LOP3_AND, CTRL_ALU(6) ; kv_slot = abs_pos & kv_mask
    S_IMAD_R            R21, R21, R17, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R18, R12, R21, CTRL_ALU(6) ; head base element
%if %2 == 1
    S_SHF_R_U32_I       R21, R21, 3, CTRL_ALU(6)        ; / 8
    S_IMAD_WIDE_U32_I   R6, R21, 9, R6, CTRL_ALU(2)     ; head_base (hdim*9/8 B/head)
%elif %2 == 8
    S_IADD3_R           R21, R21, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R21, 1, R6, CTRL_ALU(2)
%else
    S_IADD3_R           R21, R21, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R21, %2, R6, CTRL_ALU(2)
%endif

%%norm_stage:
    S_LDG_E             R26, R4, 0, CTRL_WR(0, 1)       ; x[tid]
    S_LOP3_R            R22, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_YLD(13) ; uniform: norm_va == 0?
    S_BRA               %%skip_norm, PRED_P0, CTRL_ALU(5)

    ; Optional per-head RMSNorm over hdim (64=2w, 128=4w, 256=8w)
    ; Keep R22:R23 untouched while LDG.E R28, [R22:R23] is in flight!
    S_IMAD_WIDE_U32_I   R22, R0, 4, R8, CTRL_ALU(6)
    S_LDG_E             R28, R22, 0, CTRL_WR(1, 2)      ; w[tid]
    ; Clear SMEM[0..31] (8 warp slots)
    S_ISETP_U32_I       CMP_LT, P1, R0, 8, CTRL_YLD(13)
    S_SHL_I             R24, R0, 2, CTRL_ALU(6)
    S_STS               R24, 0, RZ, CTRL_RD(RB120(5), 4), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    S_FMUL_R            R30, R26, R26, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R31, R30, _d, CTRL_WR(2, 4)
        S_FADD_R        R30, R30, R31, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_LOP3_I            R25, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R24, R0, 5, CTRL_ALU(6)            ; warp (0..7)
    S_ISETP_U32_I       CMP_EQ, P1, R25, 0, CTRL_YLD(13)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_STS               R24, 0, R30, CTRL_RD(RB120(5), 4), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)
    S_LDS_128           R32, RZ, 0,  CTRL_WR(2, 1)
    S_LDS_128           R36, RZ, 16, CTRL_WR(3, 4)
    S_FADD_R            R30, R32, R33, CTRL_WAIT(4, 1)
    S_FADD_R            R31, R34, R35, CTRL_ALU(6)
    S_FADD_R            R30, R30, R31, CTRL_ALU(1)
    S_FADD_R            R32, R36, R37, CTRL_WAIT(8, 1)
    S_FADD_R            R33, R38, R39, CTRL_ALU(6)
    S_FADD_R            R32, R32, R33, CTRL_ALU(6)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6)
    S_FFMA_R            R30, R30, R15, R14, CTRL_ALU(6) ; mean(x^2) + eps
    S_MUFU              MUFU_RSQ, R30, R30, CTRL_WR(2, 4)
    S_FMUL_R            R26, R26, R30, CTRL_WAIT(6, 6)  ; wait bar 1 (w) + bar 2 (rsq)
    S_FMUL_R            R26, R26, R28, CTRL_ALU(6)
    S_BRA               %%rope_stage, PRED_PT, CTRL_ALU(5)

%%skip_norm:
    S_NOP               CTRL_WAIT(1, 1)                 ; ensure R26 load (bar 0) is ready

%%rope_stage:
    S_MOV_C0            R22, 0x1b8, CTRL_ALU(1)         ; rope_mode (0=NoPE, 1=NORM, 2=NEOX)
    S_MOV_C0            R23, 0x1b4, CTRL_ALU(1)         ; rot
    S_MOV_C0            R8,  0x1a0, CTRL_ALU(1)         ; inv_freq_va
    S_MOV_C0            R9,  0x1a4, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_YLD(13)
    S_BRA               %%store_qk, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P2, R0, R23, CTRL_ALU(1) ; P2 = (tid < rot)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 1, CTRL_YLD(13) ; P0 = NORM vs NEOX
    S_BRA               %%rope_neox, PRED_NP0, CTRL_ALU(5)

    ; NORM RoPE: interleaved pairs (2i, 2i+1)
    S_SHFL_BFLY         R28, R26, 1, CTRL_WR(0, 1)      ; partner = val[tid ^ 1]
    S_SHF_R_U32_I       R29, R0, 1, CTRL_ALU(6)         ; pair_idx = tid >> 1
    S_LOP3_I            R22, R0, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_ALU(1) ; P1 = first element of pair (even)
    S_SEL_R             R29, R29, RZ, P2, CTRL_ALU(6)   ; clamp pair_idx=0 if tid >= rot
    S_BRA               %%rope_apply, PRED_PT, CTRL_ALU(5)

%%rope_neox:
    ; NEOX RoPE: split-half pairs (i, i + rot/2) via uniform SMEM exchange
    ; Sync first so all warps finish %%norm_stage SMEM reads before overwriting SMEM[0..31].
    S_BAR_SYNC          CTRL_ALU(6)
    S_SHL_I             R24, R0, 2, CTRL_ALU(6)
    S_STS               R24, 0, R26, CTRL_RD(RB120(5), 4)
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)
    S_SHF_R_U32_I       R25, R23, 1, CTRL_ALU(6)        ; half = rot >> 1
    S_ISETP_U32_R       CMP_LT, P1, R0, R25, CTRL_ALU(1) ; P1 = first half (tid < half)
    S_IADD3_R           R27, R0, R25, RZ, CTRL_ALU(1)   ; tid + half
    S_ISUB_R            R29, R0, R25, CTRL_ALU(6)       ; tid - half
    S_SEL_R             R27, R27, R29, P1, CTRL_ALU(6)  ; partner_idx
    S_SEL_R             R27, R27, RZ, P2, CTRL_ALU(1)   ; clamp if tid >= rot
    S_SEL_R             R29, R0, R29, P1, CTRL_ALU(6)   ; pair_idx = P1 ? tid : tid-half
    S_SEL_R             R29, R29, RZ, P2, CTRL_ALU(1)
    S_SHL_I             R27, R27, 2, CTRL_ALU(6)
    S_LDS               R28, R27, 0, CTRL_WR(0, 4)      ; partner (bar 0)

%%rope_apply:
    ; Load inv_freq[pair_idx] (bar 1) and convert abs_pos to f32 (bar 3)
    S_IMAD_WIDE_U32_I   R34, R29, 4, R8, CTRL_ALU(6)
    S_LDG_E             R31, R34, 0, CTRL_WR(1, 1)      ; inv_freq
    S_I2F_S32           R24, R20, CTRL_WR(3, 4)         ; float(abs_pos)
    S_FMUL_R            R29, R24, R31, CTRL_WAIT(10, 6) ; angle = pos * inv_freq (wait bar 1+3)
    ; FMUL.RZ R29, R29, 1/(2*pi) (0x3e22f983)
    dq (0x0820 | (PRED_PT << 12) | (R29 << 16) | (R29 << 24) | (0x3e22f983 << 32))
    dq (0x000000000040c000 | CTRL_ALU(6))
    S_MUFU              MUFU_SIN, R30, R29, CTRL_WR(1, 2) ; sin (bar 1)
    S_MUFU              MUFU_COS, R32, R29, CTRL_WR(2, 4) ; cos (bar 2)
    ; First half / even (P1): val*cos - partner*sin; second / odd (!P1): val*cos + partner*sin
    S_FMUL_R            R31, R26, R32, CTRL_WAIT(4, 6)  ; wait bar 2 (cos)
    S_NOP               CTRL_WAIT(3, 1)                 ; wait bar 0 (partner) + bar 1 (sin)
    S_LOP3_I            R30, R30, 0x80000000, LOP3_XOR, CTRL_ALU(6), PRED_P1
    S_FFMA_R            R31, R28, R30, R31, CTRL_ALU(6)
    S_FSEL_R            R26, R31, R26, P2, CTRL_ALU(6)  ; keep unrotated if tid >= rot

%%store_qk:
%if %2 == 4
    S_STG_E             R6, 0, R26, CTRL_ALU(6)
    FINISH
%else
    S_BRA               %%store_q_f32, PRED_P3, CTRL_ALU(5)
%if %2 == 2
    S_F32_TO_F16_PACK   R32, RZ, R26, CTRL_WR(0, 6)
    S_STG_E_U16         R6, 0, R32, CTRL_WAIT(1, 6)
    FINISH
%elif %2 == 8
    S_F2FP_E4M3_PACK    R32, RZ, R26, RZ, CTRL_WR(0, 6)
    S_STG_E_U8          R6, 0, R32, CTRL_WAIT(1, 6)
    FINISH
%elif %2 == 1
    S_BRA               %%q8_store, PRED_PT, CTRL_ALU(5)
%endif
%%store_q_f32:
    S_STG_E             R6, 0, R26, CTRL_ALU(6)
    FINISH
%endif

%%v_copy:
    S_ISUB_R            R18, R1, R16, CTRL_ALU(6)       ; vh
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)          ; sv_va
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)          ; v_cache_va
    S_MOV_C0            R7, 0x184, CTRL_ALU(4)
    S_IMAD_R            R19, R2, R17, RZ, CTRL_ALU(6)
    S_IMAD_R            R19, R18, R12, R19, CTRL_ALU(6)
    S_IADD3_R           R19, R19, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(1)
    S_IADD3_R           R20, R3, R2, RZ, CTRL_WAIT(8, 6)
    S_LOP3_R            R21, R20, R13, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R            R21, R21, R17, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R18, R12, R21, CTRL_ALU(6)
%if %2 == 1
    S_SHF_R_U32_I       R21, R21, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R21, 9, R6, CTRL_ALU(6)
%elif %2 == 8
    S_IADD3_R           R21, R21, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R21, 1, R6, CTRL_ALU(6)
%else
    S_IADD3_R           R21, R21, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R21, %2, R6, CTRL_ALU(6)
%endif
    S_LDG_E             R26, R4, 0, CTRL_WR(0, 4)
%if %2 == 2
    S_F32_TO_F16_PACK   R32, RZ, R26, CTRL_WR_WAIT(0, 1, 6)
    S_STG_E_U16         R6, 0, R32, CTRL_WAIT(1, 6)
    FINISH
%elif %2 == 8
    S_F2FP_E4M3_PACK    R32, RZ, R26, RZ, CTRL_WR_WAIT(0, 1, 6)
    S_STG_E_U8          R6, 0, R32, CTRL_WAIT(1, 6)
    FINISH
%elif %2 == 1
    S_NOP               CTRL_WAIT(1, 1)
%%q8_store:
    ; hdim elements = (hdim/32) warps * 32 -> hdim s8 bytes at +0, (hdim/32) f32 scales at +hdim
    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R0, 5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_ALU(1)
    S_SHL_I             R21, R28, 2, CTRL_ALU(6)
    S_IADD3_R           R21, R21, R12, RZ, CTRL_ALU(6)  ; hdim + warp*4
    S_IMAD_WIDE_U32_I   R22, R0, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R21, 1, R6, CTRL_ALU(6)
    S_FMAX_ABS_R        R30, RZ, R26, CTRL_ALU(6)
    %assign _qd 16
    %rep 5
        S_SHFL_BFLY     R31, R30, _qd, CTRL_WR(2, 4)
        S_FMAX_R        R30, R30, R31, CTRL_WAIT(4, 6)
        %assign _qd (_qd >> 1)
    %endrep
    S_FSETP_R           CMP_GT, P2, R30, RZ, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R31, R30, CTRL_WR(2, 4)
    S_FMUL_I            R32, R30, F32_INV127, CTRL_ALU(6)
    S_STG_E             R24, 0, R32, CTRL_ALU(1), PRED_P0
    S_FMUL_I            R31, R31, F32_127, CTRL_WAIT(4, 6)
    S_FSEL_R            R31, R31, RZ, P2, CTRL_ALU(6)
    S_FMUL_R            R26, R26, R31, CTRL_ALU(6)
    S_F2I_S32_RN        R26, R26, CTRL_WR(0, 4)
    S_IMIN_S32_I        R26, R26, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R26, R26, -127, CTRL_ALU(6)
    S_STG_E_U8          R22, 0, R26, CTRL_ALU(6)
    FINISH
%else
    S_STG_E             R6, 0, R26, CTRL_WAIT(1, 6)
    FINISH
%endif
%endmacro

QK_ROPE_KV_GEN k_qk_rope_kv_gen, 4
QK_ROPE_KV_GEN k_qk_rope_kv_gen_half, 2
QK_ROPE_KV_GEN k_qk_rope_kv_gen_q8, 1
%ifdef SASS_SM89_FP8
QK_ROPE_KV_GEN k_qk_rope_kv_gen_fp8, 8
%endif

; ----------------------------------------------------------------------------
; Helper macros for 2-element KV loads (hdim = 64)
; ----------------------------------------------------------------------------
%macro KV_LOAD2 5
%if %5 == 4
    S_LDG_E_64          %1, %2, %3, %4
%elif %5 == 8
    S_LDG_E_U16         %1, %2, (%3 / 4), %4
%else
    S_LDG_E             %1, %2, (%3 / 2), %4
%endif
%endmacro

%macro KV_EXPAND2 2
    S_F16_TO_F32_H1     (%1+1), %1, CTRL_WAIT(%2, 1)
    S_F16_TO_F32_H0     %1,     %1, CTRL_ALU(6)
%endmacro

%macro KV_EXPAND2_FP8 2
    S_F2FP_E4M3_TO_F16X2 %1,    %1, CTRL_WR_WAIT(5, %2, 6)
    S_F16_TO_F32_H1     (%1+1), %1, CTRL_WAIT(32, 1)
    S_F16_TO_F32_H0     %1,     %1, CTRL_ALU(6)
%endmacro

%macro KV_EXPAND2_Q8 3
    S_PRMT_I            (%1+1), %1, 0x9991, RZ, CTRL_WAIT(%3, 6)
    S_I2F_S32           (%1+1), (%1+1), CTRL_WR(5, 6)
    S_FMUL_R            (%1+1), (%1+1), %2, CTRL_WAIT(32, 6)
    S_PRMT_I            %1,     %1, 0x8880, RZ, CTRL_ALU(6)
    S_I2F_S32           %1,     %1,     CTRL_WR(5, 6)
    S_FMUL_R            %1,     %1,     %2, CTRL_WAIT(32, 6)
%endmacro

; ----------------------------------------------------------------------------
; 4. k_attn_gen{64,128,256}{,_half,_q8,_fp8}
;    4-Warp FlashDecoding, HDIM in {64, 128, 256}, non-pow2 GQA ratio,
;    arbitrary scale, optional SWA ring buffer, optional attention softcap,
;    optional per-head attention sink (GPT-OSS).
;    grid = (nhead, T, 1), block = 128, regs = 64 (or 80 for 256),
;    shmem = 0x1400 (64/128) or 0x2400 (256).
;    c0[0x160] u64 sq_va
;    c0[0x168] u64 k_cache_va
;    c0[0x170] u64 v_cache_va
;    c0[0x178] u64 out_va
;    c0[0x180] u64 state_va      ([+4] = u32 start_pos)
;    c0[0x188] u32 nhead
;    c0[0x18c] u32 nkv
;    c0[0x190] u32 gqa_ratio     (nhead / nkv, any positive integer!)
;    c0[0x194] f32 scale
;    c0[0x198] u32 window        (0 = global, >0 = SWA window)
;    c0[0x19c] u32 kv_mask       (ring_cap-1 on SWA, 0xffffffff on global)
;    c0[0x1a0] f32 softcap       (0.0 = disabled, >0 = softcap*tanh(s/softcap))
;    c0[0x1a4] f32 inv_softcap   (1.0 / softcap)
;    c0[0x1a8] u64 sink_va       (0 = disabled, else [nhead] f32)
; ----------------------------------------------------------------------------
%macro ATTN_GEN 3
%assign _D %2
%assign _EPL (_D / 32)
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)   ; q_h
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)   ; b
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R5,  0x184, CTRL_ALU(1)
    S_MOV_C0            R10, 0x18c, CTRL_ALU(1)         ; nkv
    S_MOV_C0            R11, 0x194, CTRL_ALU(1)         ; scale
    S_MOV_I             R12, F32_NEG_BIG, CTRL_ALU(1)   ; m_w
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(1)      ; l_w
    S_MOV_I             R15, 1, CTRL_ALU(1)
    %assign _oi 40
    %rep _EPL
        S_MOV_I         _oi, F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep

    S_LDG_E             R9, R4, 4, CTRL_WR_RD_WAIT(3, 5, 0, 1) ; start_pos (wr=3, rd=5)

    S_SHF_R_U32_I       R1, R0, 5, CTRL_WAIT(7, 1)      ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)

    ; Load Q[b, q_h, lane*_EPL .. +_EPL-1] into R32..R(32+_EPL-1)
    S_MOV_C0            R4,  0x160, CTRL_WAIT(32, 1)    ; sq_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(6)         ; nhead
    S_IMAD_R            R16, R3, R14, R2, CTRL_ALU(6)   ; b*nhead + q_h
    S_IMAD_I            R16, R16, _D, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R0, _EPL, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(6)
%if _EPL == 2
    S_LDG_E_64          R32, R4, 0, CTRL_WR(4, 1)
%elif _EPL == 4
    S_LDG_E_128         R32, R4, 0, CTRL_WR(4, 1)
%else
    S_LDG_E_128         R32, R4, 0,  CTRL_WR(4, 1)
    S_LDG_E_128         R36, R4, 16, CTRL_WR(4, 1)
%endif

    ; kh = q_h / gqa_ratio (supports arbitrary non-pow2 ratios: 1, 2, 3, 5, 7, ...)
    S_MOV_C0            R17, 0x190, CTRL_ALU(1)         ; gqa_ratio
    S_MOV_R             R16, R2, CTRL_ALU(1)            ; rem = q_h
    S_MOV_I             R18, 0, CTRL_ALU(6)             ; kh = 0
%%div_lp:
    S_ISETP_U32_R       CMP_LT, P0, R16, R17, CTRL_YLD(13)
    S_BRA               %%div_done, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R16, R16, R17, CTRL_ALU(1)
    S_IADD3_I           R18, R18, 1, RZ, CTRL_ALU(6)
    S_BRA               %%div_lp, PRED_PT, CTRL_ALU(5)
%%div_done:

    ; max_t = start_pos + b (wait bar 3)
    S_IADD3_R           R9, R9, R3, RZ, CTRL_WAIT(8, 6)
    ; kv_tok_bytes = nkv * head_bytes
%if %3 == 1
    S_IMAD_I            R10, R10, (_D * 9 / 8), RZ, CTRL_ALU(6)
%elif %3 == 8
    S_IMAD_I            R10, R10, _D, RZ, CTRL_ALU(6)
%else
    S_IMAD_I            R10, R10, (_D * %3), RZ, CTRL_ALU(6)
%endif

    ; SWA start_t & kv_mask
    S_MOV_C0            R20, 0x198, CTRL_ALU(6)         ; window
    S_IADD3_I           R14, R20, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P2, R9, R20, CTRL_ALU(1)
    S_ISUB_R            R21, R9, R14, CTRL_ALU(6)
    S_SEL_R             R21, R21, RZ, P2, CTRL_ALU(6)
    S_SEL_R             R21, R21, RZ, P0, CTRL_ALU(6)
    S_MOV_C0            R14, 0x19c, CTRL_ALU(6)         ; kv_mask
    S_IADD3_R           R8, R21, R1, RZ, CTRL_ALU(6)    ; t = start_t + warp

    ; Wait Q load (bar 4 = mask 16) before branching
    S_NOP               CTRL_WAIT(16, 1)
    S_ISETP_U32_R       CMP_GT, P0, R8, R9, CTRL_YLD(13)
    S_BRA               %%merge, PRED_P0, CTRL_ALU(5)

    ; Precompute per-head+lane base pointers (R48:R49 = K, R50:R51 = V)
    S_MOV_C0            R48, 0x168, CTRL_ALU(1)
    S_MOV_C0            R49, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R50, 0x170, CTRL_ALU(1)
    S_MOV_C0            R51, 0x174, CTRL_ALU(4)
%if %3 == 1
    S_IMAD_I            R18, R18, (_D * 9 / 8), RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R0, _EPL, RZ, CTRL_ALU(1)  ; lane * _EPL
%if _EPL == 2
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)         ; lane >> 4 (0..1)
%elif _EPL == 4
    S_SHF_R_U32_I       R20, R0, 3, CTRL_ALU(6)         ; lane >> 3 (0..3)
%else
    S_SHF_R_U32_I       R20, R0, 2, CTRL_ALU(6)         ; lane >> 2 (0..7)
%endif
    S_SHL_I             R20, R20, 2, CTRL_ALU(6)
    S_IADD3_I           R20, R20, _D, RZ, CTRL_ALU(6)   ; _D + block*4
    S_IADD3_R           R21, R18, R19, RZ, CTRL_ALU(1)
    S_IADD3_R           R22, R18, R20, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R22, 1, R48, CTRL_ALU(1)   ; k_sc_base
    S_IMAD_WIDE_U32_I   R54, R22, 1, R50, CTRL_ALU(1)   ; v_sc_base
    S_IMAD_WIDE_U32_I   R48, R21, 1, R48, CTRL_ALU(1)   ; k_data_base
    S_IMAD_WIDE_U32_I   R50, R21, 1, R50, CTRL_ALU(6)   ; v_data_base
%else
    S_IMAD_I            R18, R18, _D, RZ, CTRL_ALU(6)
    S_IMAD_I            R18, R0, _EPL, R18, CTRL_ALU(6)
%if %3 != 8
    S_SHL_I             R18, R18, (%3 / 2), CTRL_ALU(6)
%endif
    S_IMAD_WIDE_U32_I   R48, R18, 1, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R18, 1, R50, CTRL_ALU(6)
%endif

%%kv_lp:
    S_LOP3_R            R20, R8, R14, LOP3_AND, CTRL_ALU(6) ; slot = t & kv_mask
    S_IMAD_R            R20, R20, R10, RZ, CTRL_ALU(6)      ; slot * kv_tok_bytes
    S_IMAD_WIDE_U32_I   R4, R20, 1, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R20, 1, R50, CTRL_ALU(1)
%if %3 == 1
    S_IMAD_WIDE_U32_I   R56, R20, 1, R52, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R58, R20, 1, R54, CTRL_ALU(6)
%if _EPL == 2
    S_LDG_E_U16         R16, R4,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R60, R56, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R24, R6,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R61, R58, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2)
    S_IADD3_I           R8, R8, 4, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_ALU(1)
    KV_EXPAND2_Q8       R16, R60, 2
    KV_EXPAND2_Q8       R24, R61, 4
%elif _EPL == 4
    S_LDG_E             R16, R4,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R60, R56, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R24, R6,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R61, R58, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2)
    S_IADD3_I           R8, R8, 4, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_ALU(1)
    KV_EXPAND4_Q8       R16, R60, 2
    KV_EXPAND4_Q8       R24, R61, 4
%else
    ; _EPL == 8: load 8 bytes K (R16:R17 -> R16..R23), 8 bytes V (R24:R25 -> R24..R31)
    S_LDG_E             R16, R4,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R20, R4,  4, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R60, R56, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R24, R6,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R28, R6,  4, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R61, R58, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2)
    S_IADD3_I           R8, R8, 4, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_ALU(1)
    KV_EXPAND4_Q8       R16, R60, 2
    KV_EXPAND4_Q8       R20, R60, 0
    KV_EXPAND4_Q8       R24, R61, 4
    KV_EXPAND4_Q8       R28, R61, 0
%endif
%else
%if _EPL == 2
    KV_LOAD2            R16, R4, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), %3
    KV_LOAD2            R24, R6, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2), %3
    S_IADD3_I           R8, R8, 4, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_ALU(1)
%if %3 == 2
    KV_EXPAND2          R16, 2
    KV_EXPAND2          R24, 4
%elif %3 == 8
    KV_EXPAND2_FP8      R16, 2
    KV_EXPAND2_FP8      R24, 4
%endif
%elif _EPL == 4
    KV_LOAD4            R16, R4, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), %3
    KV_LOAD4            R24, R6, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2), %3
    S_IADD3_I           R8, R8, 4, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_ALU(1)
%if %3 == 2
    KV_EXPAND4          R16, 2
    KV_EXPAND4          R24, 4
%elif %3 == 8
    KV_EXPAND4_FP8      R16, 2
    KV_EXPAND4_FP8      R24, 4
%endif
%else
    ; _EPL == 8: two 4-element loads
    KV_LOAD4            R16, R4, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1), %3
    KV_LOAD4            R20, R4, 16, CTRL_WR_RD_WAIT(1, 0, 0, 1), %3
    KV_LOAD4            R24, R6, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1), %3
    KV_LOAD4            R28, R6, 16, CTRL_WR_RD_WAIT(2, 0, 0, 2), %3
    S_IADD3_I           R8, R8, 4, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_ALU(1)
%if %3 == 2
    KV_EXPAND4          R16, 2
    KV_EXPAND4          R20, 0
    KV_EXPAND4          R24, 4
    KV_EXPAND4          R28, 0
%elif %3 == 8
    KV_EXPAND4_FP8      R16, 2
    KV_EXPAND4_FP8      R20, 0
    KV_EXPAND4_FP8      R24, 4
    KV_EXPAND4_FP8      R28, 0
%endif
%endif
%endif

    ; Dot product dot(Q, K)
    S_FMUL_R            R16, R16, R32, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R33, CTRL_ALU(4)
%if _EPL >= 4
    S_FFMA_R            R16, R18, R34, R16, CTRL_ALU(1)
    S_FFMA_R            R17, R19, R35, R17, CTRL_ALU(4)
%endif
%if _EPL == 8
    S_FFMA_R            R16, R20, R36, R16, CTRL_ALU(1)
    S_FFMA_R            R17, R21, R37, R17, CTRL_ALU(4)
    S_FFMA_R            R16, R22, R38, R16, CTRL_ALU(1)
    S_FFMA_R            R17, R23, R39, R17, CTRL_ALU(4)
%endif
    S_FADD_R            R16, R16, R17, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R17, R16, _d, CTRL_WR(3, 4)
        S_FADD_R        R16, R16, R17, CTRL_WAIT(8, 6)
        %assign _d (_d >> 1)
    %endrep

    ; Score = dot * scale, plus optional Gemma-2 attention logit softcapping
    S_FMUL_R            R16, R16, R11, CTRL_ALU(6)
    S_MOV_C0            R17, 0x1a0, CTRL_ALU(6)         ; softcap
    S_FSETP_R           CMP_GT, P2, R17, RZ, CTRL_YLD(13)
    S_BRA               %%no_sc, PRED_NP2, CTRL_ALU(5)
    S_MOV_C0            R18, 0x1a4, CTRL_ALU(6)         ; inv_softcap
    S_FMUL_R            R18, R16, R18, CTRL_ALU(6)      ; u = s / cap
    S_LOP3_I            R19, R18, 0x80000000, LOP3_AND, CTRL_ALU(1) ; sign
    S_LOP3_I            R20, R18, 0x7fffffff, LOP3_AND, CTRL_ALU(6) ; |u|
    S_FMUL_I            R20, R20, 0xc038aa3b, CTRL_ALU(6) ; -2*log2(e)*|u|
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(3, 4)
    S_MOV_I             R21, F32_ONE, CTRL_WAIT(8, 6)
    S_FSUB_R            R22, R21, R20, CTRL_ALU(1)      ; 1 - e
    S_FADD_R            R23, R21, R20, CTRL_ALU(6)      ; 1 + e
    S_MUFU              MUFU_RCP, R23, R23, CTRL_WR(3, 4)
    S_FMUL_R            R22, R22, R23, CTRL_WAIT(8, 6)
    S_LOP3_R            R22, R22, R19, LOP3_OR, CTRL_ALU(6)
    S_FMUL_R            R16, R22, R17, CTRL_ALU(6)
%%no_sc:

    ; Online softmax update
    S_FMAX_R            R17, R12, R16, CTRL_ALU(6)
    S_FSUB_R            R18, R12, R17, CTRL_ALU(1)
    S_FSUB_R            R19, R16, R17, CTRL_ALU(4)
    S_FMUL_I            R18, R18, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R19, R19, F32_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R19, R19, CTRL_WR(4, 4)
    S_MOV_R             R12, R17, CTRL_ALU(1)

    ; Wait V (bar 2) + alpha (bar 3) + p (bar 4) -> mask 28
    S_FFMA_R            R13, R13, R18, R19, CTRL_WAIT(28, 1)
    %assign _j 0
    %rep _EPL
        S_FMUL_R        (40+_j), (40+_j), R18, CTRL_ALU(1 + 3*(_j == (_EPL-1)))
        %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep _EPL
        S_FFMA_R        (40+_j), (24+_j), R19, (40+_j), CTRL_ALU(1 + 3*(_j == (_EPL-1)))
        %assign _j (_j + 1)
    %endrep
    S_BRA               %%kv_lp, PRED_P1, CTRL_ALU(5)

%%merge:
    ; Store warp (m_w, l_w) and warp partial output into SMEM
    ; Warp stride = _D * 4 bytes; header = 0x100 bytes
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R16, R1, 2, CTRL_ALU(1)
    S_IMAD_I            R17, R1, (_D * 4), RZ, CTRL_ALU(1)
    S_IMAD_I            R18, R0, (_EPL * 4), RZ, CTRL_ALU(4)
    S_STS               R16, 0,  R12, CTRL_RD(RB120(5), 1), PRED_P0
    S_STS               R16, 16, R13, CTRL_RD(RB120(5), 1), PRED_P0
    S_IADD3_I           R17, R17, 0x100, R18, CTRL_ALU(6)
%if _EPL == 2
    S_STS_64            R17, 0, R40, CTRL_RD(RB120(5), 4)
%elif _EPL == 4
    S_STS_128           R17, 0, R40, CTRL_RD(RB120(5), 4)
%else
    S_STS_128           R17, 0,  R40, CTRL_RD(RB120(5), 1)
    S_STS_128           R17, 16, R44, CTRL_RD(RB120(5), 4)
%endif
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    S_LDS_128           R20, RZ, 0,  CTRL_WR(0, 1)      ; m[0..3]
    S_LDS_128           R24, RZ, 16, CTRL_WR(1, 1)      ; l[0..3]
    S_IMAD_I            R16, R1, 32, R0, CTRL_ALU(4)    ; tid (0..127)

    ; Global max m_all across 4 warps
    S_FMAX_R            R17, R20, R21, CTRL_WAIT(1, 1)
    S_FMAX_R            R18, R22, R23, CTRL_ALU(6)
    S_FMAX_R            R17, R17, R18, CTRL_ALU(6)      ; m_all

    ; Optional GPT-OSS attention sink: include s_sink = sink_va[q_h] in m_all!
    S_MOV_C0            R4, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1ac, CTRL_ALU(6)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R6, 0, CTRL_YLD(13) ; P3 = has_sink (uniform)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)      ; sink_exp default 0
    S_BRA               %%no_sink, PRED_NP3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(6)
    S_LDG_E             R39, R4, 0, CTRL_WR(0, 4)       ; s_sink (bar 0)
    S_FMAX_R            R17, R17, R39, CTRL_WAIT(1, 6)  ; m_all = max(m_all, s_sink)
    S_FSUB_R            R38, R39, R17, CTRL_ALU(6)
    S_FMUL_I            R38, R38, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R38, R38, CTRL_WR(0, 4) ; sink_exp (bar 0)
%%no_sink:

    S_FSUB_R            R28, R20, R17, CTRL_ALU(1)
    S_FSUB_R            R29, R21, R17, CTRL_ALU(1)
    S_FSUB_R            R30, R22, R17, CTRL_ALU(1)
    S_FSUB_R            R31, R23, R17, CTRL_ALU(4)
    S_FMUL_I            R28, R28, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R29, R29, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R30, R30, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R31, R31, F32_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R29, R29, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R30, R30, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(5, 4)

    S_FSETP_R           CMP_GT, P0, R24, RZ, CTRL_WAIT(63, 1) ; wait bars 0..5
    S_FSETP_R           CMP_GT, P1, R25, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P2, R26, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P3, R27, RZ, CTRL_YLD(13)
    S_FSEL_R            R28, R28, RZ, P0, CTRL_ALU(1)
    S_FSEL_R            R29, R29, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            R30, R30, RZ, P2, CTRL_ALU(1)
    S_FSEL_R            R31, R31, RZ, P3, CTRL_ALU(4)

    S_FMUL_R            R18, R24, R28, CTRL_ALU(1)
    S_FMUL_R            R19, R25, R29, CTRL_ALU(4)
    S_FFMA_R            R18, R26, R30, R18, CTRL_ALU(1)
    S_FFMA_R            R19, R27, R31, R19, CTRL_ALU(6)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    S_FADD_R            R18, R18, R38, CTRL_ALU(6)      ; + sink_exp
    S_MUFU              MUFU_RCP, R19, R18, CTRL_WR(0, 4) ; inv_l

    ; Output base pointer for (b, q_h)
    S_MOV_C0            R4,  0x178, CTRL_ALU(1)         ; out_va
    S_MOV_C0            R5,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(6)         ; nhead
    S_IMAD_R            R20, R3, R14, R2, CTRL_ALU(6)   ; b*nhead + q_h
    S_IMAD_I            R20, R20, _D, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R20, 4, R4, CTRL_ALU(6)     ; out_head_va
    S_NOP               CTRL_WAIT(1, 1)                 ; wait inv_l (bar 0)

    ; Reduce each output element assigned to this thread (tid = 0..127):
    ;   _D = 64  -> tid < 64 writes 1 element (tid)
    ;   _D = 128 -> all 128 threads write 1 element (tid)
    ;   _D = 256 -> all 128 threads write 2 elements (tid, tid+128)
%if _D == 64
    S_ISETP_U32_I       CMP_GE, P0, R16, 64, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
%endif
    S_SHL_I             R21, R16, 2, CTRL_ALU(6)        ; tid * 4
    S_IADD3_I           R21, R21, 0x100, RZ, CTRL_ALU(6)
    S_LDS               R24, R21, 0,         CTRL_WR(1, 1)
    S_LDS               R25, R21, (_D * 4),  CTRL_WR(2, 1)
    S_LDS               R26, R21, (_D * 8),  CTRL_WR(3, 1)
    S_LDS               R27, R21, (_D * 12), CTRL_WR(4, 4)
    S_FMUL_R            R24, R24, R28, CTRL_WAIT(2, 1)
    S_FMUL_R            R25, R25, R29, CTRL_WAIT(4, 4)
    S_FFMA_R            R24, R26, R30, R24, CTRL_WAIT(8, 1)
    S_FFMA_R            R25, R27, R31, R25, CTRL_WAIT(16, 6)
    S_FADD_R            R24, R24, R25, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R16, 4, R4, CTRL_ALU(6)
    S_STG_E             R6, 0, R24, CTRL_ALU(6)
%if _D == 256
    ; Second half: element tid + 128
    S_IADD3_I           R21, R21, 512, RZ, CTRL_ALU(6)
    S_LDS               R24, R21, 0,         CTRL_WR(1, 1)
    S_LDS               R25, R21, (_D * 4),  CTRL_WR(2, 1)
    S_LDS               R26, R21, (_D * 8),  CTRL_WR(3, 1)
    S_LDS               R27, R21, (_D * 12), CTRL_WR(4, 4)
    S_FMUL_R            R24, R24, R28, CTRL_WAIT(2, 1)
    S_FMUL_R            R25, R25, R29, CTRL_WAIT(4, 4)
    S_FFMA_R            R24, R26, R30, R24, CTRL_WAIT(8, 1)
    S_FFMA_R            R25, R27, R31, R25, CTRL_WAIT(16, 6)
    S_FADD_R            R24, R24, R25, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R19, CTRL_ALU(6)
    S_IADD3_I           R16, R16, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R16, 4, R4, CTRL_ALU(6)
    S_STG_E             R6, 0, R24, CTRL_ALU(6)
%endif
    FINISH
%endmacro

ATTN_GEN k_attn_gen64,       64,  4
ATTN_GEN k_attn_gen64_half,  64,  2
ATTN_GEN k_attn_gen64_q8,    64,  1
ATTN_GEN k_attn_gen128,      128, 4
ATTN_GEN k_attn_gen128_half, 128, 2
ATTN_GEN k_attn_gen128_q8,   128, 1
ATTN_GEN k_attn_gen256,      256, 4
ATTN_GEN k_attn_gen256_half, 256, 2
ATTN_GEN k_attn_gen256_q8,   256, 1
%ifdef SASS_SM89_FP8
ATTN_GEN k_attn_gen64_fp8,   64,  8
ATTN_GEN k_attn_gen128_fp8,  128, 8
ATTN_GEN k_attn_gen256_fp8,  256, 8
%endif

; ----------------------------------------------------------------------------
; 5. k_geglu  (Gemma 2 / Gemma 3 exact GELU_tanh(gate) * up)
;    grid = (ceil(N / 256), B, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 out_va   ([B, stride] f32)
;    c0[0x168] u64 gate_va  ([B, stride] f32)
;    c0[0x170] u64 up_va    ([B, stride] f32)
;    c0[0x178] u32 stride
;    c0[0x17c] u32 N
; ----------------------------------------------------------------------------
KERNEL k_geglu
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; up_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; stride
    S_MOV_C0            R11, 0x17c, CTRL_ALU(6)         ; N
    S_IMAD_I            R3, R1, 256, R0, CTRL_WAIT(3, 6) ; i
    S_ISETP_U32_R       CMP_GE, P0, R3, R11, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R12, R2, R10, R3, CTRL_WAIT(4, 6) ; idx = b*stride + i
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(6)
    S_LDG_E             R14, R6, 0, CTRL_WR(0, 1)       ; g
    S_LDG_E             R15, R8, 0, CTRL_WR(1, 4)       ; u
    ; inner = sqrt(2/pi) * (g + 0.044715 * g^3)
    S_FMUL_R            R16, R14, R14, CTRL_WAIT(1, 6)  ; g^2
    S_FMUL_I            R16, R16, 0x3d372713, CTRL_ALU(6) ; 0.044715 * g^2
    S_FFMA_R            R16, R16, R14, R14, CTRL_ALU(6) ; g + 0.044715*g^3
    S_FMUL_I            R16, R16, 0x3f4c422a, CTRL_ALU(6) ; * sqrt(2/pi)
    ; tanh(x) = sign(x) * (1 - 2^(-2*log2(e)*|x|)) / (1 + 2^(-2*log2(e)*|x|))
    S_LOP3_I            R17, R16, 0x80000000, LOP3_AND, CTRL_ALU(1) ; sign
    S_LOP3_I            R18, R16, 0x7fffffff, LOP3_AND, CTRL_ALU(6) ; |x|
    S_FMUL_I            R18, R18, 0xc038aa3b, CTRL_ALU(6) ; -2*log2(e)*|x|
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(0, 4)
    S_MOV_I             R19, F32_ONE, CTRL_WAIT(1, 6)
    S_FSUB_R            R20, R19, R18, CTRL_ALU(1)      ; 1 - e
    S_FADD_R            R21, R19, R18, CTRL_ALU(6)      ; 1 + e
    S_MUFU              MUFU_RCP, R21, R21, CTRL_WR(0, 4)
    S_FMUL_R            R20, R20, R21, CTRL_WAIT(1, 6)  ; |tanh|
    S_LOP3_R            R20, R20, R17, LOP3_OR, CTRL_ALU(6) ; tanh
    S_FADD_R            R20, R20, R19, CTRL_ALU(6)      ; 1 + tanh
    S_FMUL_I            R14, R14, 0x3f000000, CTRL_ALU(6) ; 0.5 * g
    S_FMUL_R            R14, R14, R20, CTRL_ALU(6)      ; gelu(g)
    S_FMUL_R            R14, R14, R15, CTRL_WAIT(2, 6)  ; gelu(g) * u
    S_STG_E             R4, 0, R14, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 6. k_swiglu_clamp  (GPT-OSS ggml_swiglu_oai)
;    g_c = min(g, limit); u_c = clamp(u, -limit, limit);
;    out = g_c * sigmoid(alpha * g_c) * (u_c + 1.0)
;    grid = (ceil(N / 256), B, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 out_va
;    c0[0x168] u64 gate_va
;    c0[0x170] u64 up_va
;    c0[0x178] u32 stride
;    c0[0x17c] u32 N
;    c0[0x180] f32 alpha   (1.702f)
;    c0[0x184] f32 limit   (7.0f)
; ----------------------------------------------------------------------------
KERNEL k_swiglu_clamp
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; up_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; stride
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; N
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; alpha
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)         ; limit
    S_IMAD_I            R3, R1, 256, R0, CTRL_WAIT(3, 6) ; i
    S_ISETP_U32_R       CMP_GE, P0, R3, R11, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R16, R2, R10, R3, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R16, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R16, 4, R8, CTRL_ALU(6)
    S_LDG_E             R14, R6, 0, CTRL_WR(0, 1)       ; g
    S_LDG_E             R15, R8, 0, CTRL_WR(1, 1)       ; u
    S_LOP3_I            R17, R13, 0x80000000, LOP3_XOR, CTRL_ALU(4) ; -limit
    S_FMIN_R            R14, R14, R13, CTRL_WAIT(1, 6)  ; g_c = min(g, limit)
    S_FMUL_R            R18, R14, R12, CTRL_ALU(6)      ; alpha * g_c
    S_FMUL_I            R18, R18, 0xbfb8aa3b, CTRL_ALU(6) ; -log2(e) * alpha * g_c
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(0, 2)
    S_MOV_I             R19, F32_ONE, CTRL_ALU(1)
    S_FMIN_R            R15, R15, R13, CTRL_WAIT(2, 6)  ; min(u, limit)
    S_FMAX_R            R15, R15, R17, CTRL_ALU(6)      ; u_c = clamp(u, -limit, limit)
    S_FADD_R            R15, R15, R19, CTRL_ALU(1)      ; u_c + 1.0
    S_FADD_R            R18, R18, R19, CTRL_WAIT(1, 6)  ; 1 + exp(-alpha*g_c)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(0, 4) ; sigmoid(alpha*g_c)
    S_FMUL_R            R14, R14, R18, CTRL_WAIT(1, 6)  ; g_c * sigmoid
    S_FMUL_R            R14, R14, R15, CTRL_ALU(6)      ; * (u_c + 1.0)
    S_STG_E             R4, 0, R14, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 7. k_moe_add_bias  (in-place y[row, i] += bias[ids[row], i])
;    grid = (ceil(N / 256), B * topk, 1), block = 256, regs = 24, shmem = 0x400
;    c0[0x160] u64 y_va     ([B*topk, N] f32)
;    c0[0x168] u64 bias_va  ([E, N] f32)
;    c0[0x170] u64 ids_va   ([B*topk] i32)
;    c0[0x178] u32 N
;    c0[0x17c] u32 topk
; ----------------------------------------------------------------------------
KERNEL k_moe_add_bias
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; row = b*topk + k
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; bias_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; ids_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(6)         ; N
    S_IMAD_I            R3, R1, 256, R0, CTRL_WAIT(3, 6) ; i
    S_ISETP_U32_R       CMP_GE, P0, R3, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_WAIT(4, 6)
    S_LDG_E             R11, R8, 0, CTRL_WR(0, 1)       ; e = ids[row]
    S_IMAD_R            R12, R2, R10, R3, CTRL_ALU(6)   ; row*N + i
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_LDG_E             R14, R4, 0, CTRL_WR(1, 1)       ; y
    S_IMAD_R            R13, R11, R10, R3, CTRL_WAIT(1, 6) ; e*N + i
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(6)
    S_LDG_E             R15, R6, 0, CTRL_WR(0, 4)       ; bias[e, i]
    S_FADD_R            R14, R14, R15, CTRL_WAIT(3, 6)
    S_STG_E             R4, 0, R14, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 8. k_moe_add_weighted_bias  (dst[b, i] += sum_k probs[b, k] * bias[ids[b, k], i])
;    grid = (ceil(dim / 256), B, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 dst_va   ([B, dim] f32)
;    c0[0x168] u64 bias_va  ([E, dim] f32)
;    c0[0x170] u64 ids_va   ([B, topk] i32)
;    c0[0x178] u64 probs_va ([B, topk] f32)
;    c0[0x180] u32 dim
;    c0[0x184] u32 topk
; ----------------------------------------------------------------------------
KERNEL k_moe_add_weighted_bias
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; bias_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; ids_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; probs_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; dim
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)         ; topk
    S_IMAD_I            R3, R1, 256, R0, CTRL_WAIT(3, 6) ; i
    S_ISETP_U32_R       CMP_GE, P0, R3, R12, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R14, R2, R12, R3, CTRL_WAIT(4, 6) ; b*dim + i
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)
    S_IMAD_R            R15, R2, R13, RZ, CTRL_ALU(6)   ; b*topk
    S_IMAD_WIDE_U32_I   R8,  R15, 4, R8,  CTRL_ALU(1)   ; &ids[b, 0]
    S_IMAD_WIDE_U32_I   R10, R15, 4, R10, CTRL_ALU(6)   ; &probs[b, 0]
    S_LDG_E             R20, R4, 0, CTRL_WR(0, 1)       ; acc = dst[b, i]
    S_MOV_I             R16, 0, CTRL_ALU(6)             ; k = 0
.wb_lp:
    S_ISETP_U32_R       CMP_GE, P1, R16, R13, CTRL_YLD(13)
    S_BRA               .wb_done, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R18, R16, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R16, 4, R10, CTRL_ALU(6)
    S_LDG_E             R17, R18, 0, CTRL_WR(1, 1)      ; e = ids[b, k]
    S_LDG_E             R21, R22, 0, CTRL_WR(2, 4)      ; w = probs[b, k]
    S_IMAD_R            R24, R17, R12, R3, CTRL_WAIT(2, 6) ; e*dim + i
    S_IMAD_WIDE_U32_I   R24, R24, 4, R6, CTRL_ALU(6)
    S_LDG_E             R26, R24, 0, CTRL_WR(1, 4)      ; bias[e, i]
    S_IADD3_I           R16, R16, 1, RZ, CTRL_ALU(1)
    S_FFMA_R            R20, R26, R21, R20, CTRL_WAIT(7, 6) ; wait bar 0 (first iter) + 1 + 2
    S_BRA               .wb_lp, PRED_PT, CTRL_ALU(5)
.wb_done:
    S_STG_E             R4, 0, R20, CTRL_WAIT(1, 6)
    FINISH
