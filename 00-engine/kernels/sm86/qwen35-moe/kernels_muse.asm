; ============================================================================
; kernels_muse.asm — Additive SM86/SM89 SASS kernels for Muse-Glimmer (30B)
;   1. k_logit_scale_softcap              (logit_scale + overflow-free tanh softcap)
;   2. k_qk_norm_rope_norm_128{,_half,_q8,_fp8}
;      (contiguous Q/K/V, QK-RMSNorm, LLAMA_ROPE_TYPE_NORM / NoPE, SWA ring write)
;   3. k_attn_swa_128{,_half,_q8,_fp8}
;      (4-warp FlashDecoding, hdim=128, power-of-2 SWA ring-buffer + contiguous gate)
;   4. k_gemv_iq3s & k_embed_iq3s         (dense GGML IQ3_S GEMV & embedding lookup)
; ============================================================================

; ----------------------------------------------------------------------------
; 1. k_logit_scale_softcap
;    grid = (ceil(vocab / 256), 1, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 logits_va (in-place FP32 [vocab])
;    c0[0x168] u32 vocab
;    c0[0x16c] f32 scale
;    c0[0x170] f32 softcap (0.0 = scale only)
;    c0[0x174] f32 inv_softcap
; ----------------------------------------------------------------------------
KERNEL k_logit_scale_softcap
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; vocab
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)          ; scale
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; softcap
    S_MOV_C0            R9, 0x174, CTRL_ALU(4)          ; inv_softcap
    S_IMAD_I            R2, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R6, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(6)
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 4)
    S_FMUL_R            R10, R10, R7, CTRL_WAIT(1, 6)
    S_FSETP_R           CMP_GT, P1, R8, RZ, CTRL_YLD(13)
    S_BRA               .lss_store, PRED_NP1, CTRL_ALU(5)
    S_FMUL_R            R11, R10, R9, CTRL_ALU(6)       ; u = x / cap
    S_LOP3_I            R12, R11, 0x80000000, LOP3_AND, CTRL_ALU(1) ; sign bit
    S_LOP3_I            R13, R11, 0x7fffffff, LOP3_AND, CTRL_ALU(6) ; |u|
    S_FMUL_I            R13, R13, 0xc038aa3b, CTRL_ALU(6) ; -2 * log2(e) * |u| <= 0
    S_MUFU              MUFU_EX2, R14, R13, CTRL_WR(0, 4) ; e in [0, 1]
    S_MOV_I             R15, F32_ONE, CTRL_WAIT(1, 6)
    S_FSUB_R            R16, R15, R14, CTRL_ALU(1)      ; 1 - e
    S_FADD_R            R17, R15, R14, CTRL_ALU(6)      ; 1 + e
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(0, 4)
    S_FMUL_R            R16, R16, R17, CTRL_WAIT(1, 6)  ; |tanh(u)|
    S_LOP3_R            R16, R16, R12, LOP3_OR, CTRL_ALU(6) ; tanh(u)
    S_FMUL_R            R10, R16, R8, CTRL_ALU(6)       ; cap * tanh(u)
.lss_store:
    S_STG_E             R4, 0, R10, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 2. k_qk_norm_rope_norm_128{,_half,_q8,_fp8}
;    hdim = 128, contiguous Q/K/V, QK-RMSNorm, LLAMA_ROPE_TYPE_NORM (2i,2i+1)
;    when do_rope != 0 (NoPE when 0), SWA ring-buffer store via kv_mask.
;    grid = (nhead + 2 * nkv, T, 1), block = 128, regs = 48, shmem = 0x400
;    c0[0x160] u64 sq_in_va     ([T, qwidth] contiguous Q)
;    c0[0x168] u64 sk_in_va     ([T, kvwidth])
;    c0[0x170] u64 sv_in_va     ([T, kvwidth])
;    c0[0x178] u64 sq_out_va    ([T, qwidth])
;    c0[0x180] u64 k_cache_va
;    c0[0x188] u64 v_cache_va
;    c0[0x190] u64 qn_va        ([128] f32)
;    c0[0x198] u64 kn_va        ([128] f32)
;    c0[0x1a0] u64 state_va     ([+4] = u32 start_pos)
;    c0[0x1a8] u32 nhead
;    c0[0x1ac] u32 nkv
;    c0[0x1b0] u32 do_rope      (1 = NORM RoPE, 0 = NoPE)
;    c0[0x1b4] u32 kv_mask      (window-1 for SWA ring, 0xffffffff for global)
;    c0[0x1b8] f32 eps
;    c0[0x1bc] f32 inv_hdim     (1.0 / 128.0)
;    c0[0x1c0] f32 freq_base_step (theta^(-2/128))
; ----------------------------------------------------------------------------
%macro QK_NORM_ROPE_NORM_128 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; head slot
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b (0..T-1)
    S_MOV_C0            R4,  0x1a0, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R5,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1a8, CTRL_ALU(1)         ; nhead
    S_MOV_C0            R11, 0x1ac, CTRL_ALU(1)         ; nkv
    S_MOV_C0            R12, 0x1b0, CTRL_ALU(1)         ; do_rope
    S_MOV_C0            R13, 0x1b4, CTRL_ALU(1)         ; kv_mask
    S_MOV_C0            R14, 0x1b8, CTRL_ALU(1)         ; eps
    S_MOV_C0            R15, 0x1bc, CTRL_ALU(4)         ; inv_hdim
    S_LDG_E             R3, R4, 4, CTRL_WR_RD_WAIT(3, 5, 0, 2) ; start_pos (wr=3, rd=5)

    S_IADD3_R           R16, R10, R11, RZ, CTRL_WAIT(39, 6) ; wait bars 0,1,2 + rd 5
    S_SHL_I             R17, R11, 7, CTRL_ALU(1)        ; kvwidth = nkv * 128
    S_ISETP_U32_R       CMP_GE, P0, R1, R16, CTRL_YLD(13)
    S_BRA               .v_copy, PRED_P0, CTRL_ALU(5)

    ; Q (cta < nhead) or K (cta >= nhead)
    S_ISETP_U32_R       CMP_LT, P3, R1, R10, CTRL_YLD(13)
    S_BRA               .is_k, PRED_NP3, CTRL_ALU(5)

    ; Q head: contiguous stride qwidth = nhead * 128
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; sq_in_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)          ; sq_out_va
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)          ; qn_va
    S_MOV_C0            R9, 0x194, CTRL_ALU(4)
    S_SHL_I             R18, R10, 7, CTRL_ALU(6)        ; qwidth
    S_IMAD_R            R19, R2, R18, RZ, CTRL_ALU(6)   ; b * qwidth
    S_IMAD_I            R19, R1, 128, R19, CTRL_ALU(6)  ; + h * 128
    S_IADD3_R           R19, R19, R0, RZ, CTRL_ALU(6)   ; + tid
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R19, 4, R6, CTRL_ALU(2)
    S_IADD3_R           R20, R3, R2, RZ, CTRL_WAIT(8, 6) ; abs_pos = start_pos + b
    S_BRA               .norm_rope, PRED_PT, CTRL_ALU(5)

.is_k:
    S_ISUB_R            R18, R1, R10, CTRL_ALU(6)       ; kh
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)          ; sk_in_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)          ; k_cache_va
    S_MOV_C0            R7, 0x184, CTRL_ALU(1)
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)          ; kn_va
    S_MOV_C0            R9, 0x19c, CTRL_ALU(4)
    S_IMAD_R            R19, R2, R17, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R18, 128, R19, CTRL_ALU(6)
    S_IADD3_R           R19, R19, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(1)
    S_IADD3_R           R20, R3, R2, RZ, CTRL_WAIT(8, 6) ; abs_pos = start_pos + b
    S_LOP3_R            R21, R20, R13, LOP3_AND, CTRL_ALU(6) ; kv_slot = abs_pos & kv_mask
    S_IMAD_R            R21, R21, R17, RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R18, 128, R21, CTRL_ALU(6) ; head base element
%if %2 == 1
    S_SHF_R_U32_I       R21, R21, 3, CTRL_ALU(6)        ; / 8
    S_IMAD_WIDE_U32_I   R6, R21, 9, R6, CTRL_ALU(2)     ; head_base (144 B/head)
%elif %2 == 8
    S_IADD3_R           R21, R21, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R21, 1, R6, CTRL_ALU(2)
%else
    S_IADD3_R           R21, R21, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R21, %2, R6, CTRL_ALU(2)
%endif

.norm_rope:
    S_IMAD_WIDE_U32_I   R22, R0, 4, R8, CTRL_ALU(6)
    S_LDG_E             R26, R4, 0, CTRL_WR(0, 1)       ; x[tid]
    S_LDG_E             R28, R22, 0, CTRL_WR(1, 2)      ; w[tid]

    ; 4-warp RMS reduction over 128 floats
    S_FMUL_R            R30, R26, R26, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R31, R30, _d, CTRL_WR(2, 4)
        S_FADD_R        R30, R30, R31, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_LOP3_I            R22, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R23, R0, 5, CTRL_ALU(6)            ; warp (0..3)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_YLD(13)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_STS               R23, 0, R30, CTRL_RD(RB120(5), 4), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)
    S_LDS_128           R32, RZ, 0, CTRL_WR(2, 4)
    S_FADD_R            R30, R32, R33, CTRL_WAIT(4, 1)
    S_FADD_R            R31, R34, R35, CTRL_ALU(6)
    S_FADD_R            R30, R30, R31, CTRL_ALU(6)
    S_FFMA_R            R30, R30, R15, R14, CTRL_ALU(6) ; mean(x^2) + eps
    S_MUFU              MUFU_RSQ, R30, R30, CTRL_WR(2, 4)
    ; Apply inv_rms and norm weight (wait bar 1 for w + bar 2 for rsq = mask 6)
    S_FMUL_R            R26, R26, R30, CTRL_WAIT(6, 6)
    S_FMUL_R            R26, R26, R28, CTRL_ALU(6)

    ; Optional LLAMA_ROPE_TYPE_NORM (interleaved pairs 2i, 2i+1) when do_rope != 0
    S_ISETP_U32_I       CMP_EQ, P0, R12, 0, CTRL_YLD(13)
    S_BRA               .store_qk, PRED_P0, CTRL_ALU(5)

    S_SHFL_BFLY         R28, R26, 1, CTRL_WR(0, 1)      ; partner = val[tid ^ 1]
    S_SHF_R_U32_I       R29, R0, 1, CTRL_ALU(1)         ; pair_idx = tid >> 1 (0..63)
    S_MOV_C0            R33, 0x1c0, CTRL_ALU(4)         ; freq_base_step
    S_MUFU              MUFU_LG2, R31, R33, CTRL_WR(1, 2)
    S_I2F_S32           R29, R29, CTRL_WR(2, 1)
    S_I2F_S32           R24, R20, CTRL_WR(3, 4)         ; float(abs_pos)
    S_FMUL_R            R29, R29, R31, CTRL_WAIT(6, 6)  ; pair_idx * log2(step)
    S_MUFU              MUFU_EX2, R29, R29, CTRL_WR(1, 4) ; inv_freq
    S_FMUL_R            R29, R24, R29, CTRL_WAIT(10, 6) ; angle = pos * inv_freq
    ; FMUL.RZ R29, R29, 1/(2*pi) (0x3e22f983)
    dq (0x0820 | (PRED_PT << 12) | (R29 << 16) | (R29 << 24) | (0x3e22f983 << 32))
    dq (0x000000000040c000 | CTRL_ALU(6))
    S_MUFU              MUFU_SIN, R30, R29, CTRL_WR(1, 2) ; sin
    S_MUFU              MUFU_COS, R32, R29, CTRL_WR(2, 4) ; cos
    S_LOP3_I            R22, R0, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_YLD(13) ; P1 = even lane
    ; Even lane: val*cos - partner*sin; Odd lane: val*cos + partner*sin
    S_FMUL_R            R31, R26, R32, CTRL_WAIT(4, 6)
    S_NOP               CTRL_WAIT(3, 1)                 ; wait bar 0 (partner) + bar 1 (sin)
    S_LOP3_I            R30, R30, 0x80000000, LOP3_XOR, CTRL_ALU(6), PRED_P1
    S_FFMA_R            R26, R28, R30, R31, CTRL_ALU(6)

.store_qk:
%if %2 == 4
    S_STG_E             R6, 0, R26, CTRL_ALU(6)
    FINISH
%else
    S_BRA               .store_q_f32, PRED_P3, CTRL_ALU(5)
%if %2 == 2
    S_F32_TO_F16_PACK   R32, RZ, R26, CTRL_WR(0, 6)
    S_STG_E_U16         R6, 0, R32, CTRL_WAIT(1, 6)
    FINISH
%elif %2 == 8
    S_F2FP_E4M3_PACK    R32, RZ, R26, RZ, CTRL_WR(0, 6)
    S_STG_E_U8          R6, 0, R32, CTRL_WAIT(1, 6)
    FINISH
%elif %2 == 1
    S_BRA               .q8_store, PRED_PT, CTRL_ALU(5)
%endif
.store_q_f32:
    S_STG_E             R6, 0, R26, CTRL_ALU(6)
    FINISH
%endif

.v_copy:
    S_ISUB_R            R18, R1, R16, CTRL_ALU(6)       ; vh
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)          ; sv_in_va
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)          ; v_cache_va
    S_MOV_C0            R7, 0x18c, CTRL_ALU(4)
    S_IMAD_R            R19, R2, R17, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R18, 128, R19, CTRL_ALU(6)
    S_IADD3_R           R19, R19, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(1)
    S_IADD3_R           R20, R3, R2, RZ, CTRL_WAIT(8, 6)
    S_LOP3_R            R21, R20, R13, LOP3_AND, CTRL_ALU(6) ; kv_slot
    S_IMAD_R            R21, R21, R17, RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R18, 128, R21, CTRL_ALU(6)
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
.q8_store:
    ; 128 elements = 4 warps * 32 -> 128 s8 bytes at +0, 4 f32 scales at +128
    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R0, 5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_ALU(1)
    S_SHL_I             R21, R28, 2, CTRL_ALU(6)
    S_IADD3_I           R21, R21, 128, RZ, CTRL_ALU(6)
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

QK_NORM_ROPE_NORM_128 k_qk_norm_rope_norm_128, 4
QK_NORM_ROPE_NORM_128 k_qk_norm_rope_norm_128_half, 2
QK_NORM_ROPE_NORM_128 k_qk_norm_rope_norm_128_q8, 1
%ifdef SASS_SM89_FP8
QK_NORM_ROPE_NORM_128 k_qk_norm_rope_norm_128_fp8, 8
%endif

; ----------------------------------------------------------------------------
; 3. k_attn_swa_128{,_half,_q8,_fp8}
;    4-Warp FlashDecoding, hdim=128, power-of-2 SWA ring-buffer + contiguous gate.
;    grid = (nhead, T, 1), block = 128, regs = 64, shmem = 0x1400
;    c0[0x160] u64 sq_va          ([T, qwidth])
;    c0[0x168] u64 k_cache_va
;    c0[0x170] u64 v_cache_va
;    c0[0x178] u64 sz_va          ([T, qwidth] contiguous gate!)
;    c0[0x180] u64 out_va         ([T, qwidth])
;    c0[0x188] u64 state_va       ([+4] = u32 start_pos)
;    c0[0x190] u32 nhead
;    c0[0x194] u32 nkv
;    c0[0x198] u32 gqa_shift
;    c0[0x19c] f32 scale          (1.0 / sqrt(128))
;    c0[0x1a0] u32 window         (0 = global, >0 = power-of-2 SWA window)
; ----------------------------------------------------------------------------
%macro ATTN_SWA_128 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)   ; q_h
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)   ; b
    S_MOV_C0            R4,  0x188, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R5,  0x18c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x194, CTRL_ALU(1)         ; nkv
    S_MOV_C0            R11, 0x19c, CTRL_ALU(1)         ; scale
    S_MOV_I             R12, F32_NEG_BIG, CTRL_ALU(1)   ; m_w
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(1)      ; l_w
    S_MOV_I             R15, 1, CTRL_ALU(1)
    S_MOV_I             R40, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R41, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R42, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R43, F32_ZERO, CTRL_ALU(1)

    S_LDG_E             R9, R4, 4, CTRL_WR_RD_WAIT(3, 5, 0, 1) ; start_pos (wr=3, rd=5)

    S_SHF_R_U32_I       R1, R0, 5, CTRL_WAIT(7, 1)      ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)

    ; Load Q[b, q_h, lane*4..+3] into R32..R35 (wait rd 5 before reusing R4:R5)
    S_MOV_C0            R4,  0x160, CTRL_WAIT(32, 1)    ; sq_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x190, CTRL_ALU(6)         ; nhead
    S_IMAD_R            R16, R3, R14, R2, CTRL_ALU(6)   ; b*nhead + q_h
    S_IMAD_I            R16, R16, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R0, 4, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(6)
    S_LDG_E_128         R32, R4, 0, CTRL_WR(4, 1)

    ; kh = q_h >> gqa_shift
    S_MOV_C0            R17, 0x198, CTRL_ALU(6)
    S_MOV_R             R18, R2, CTRL_ALU(1)
%%sh_lp:
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_YLD(13)
    S_BRA               %%sh_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R18, R18, 1, CTRL_ALU(1)
    S_IADD3_I           R17, R17, -1, RZ, CTRL_ALU(6)
    S_BRA               %%sh_lp, PRED_PT, CTRL_ALU(5)
%%sh_done:

    ; max_t = start_pos + b (wait bar 3)
    S_IADD3_R           R9, R9, R3, RZ, CTRL_WAIT(8, 6)
    ; kv_tok_bytes = nkv * head_bytes
%if %2 == 1
    S_IMAD_I            R10, R10, 144, RZ, CTRL_ALU(6)
%elif %2 == 8
    S_IMAD_I            R10, R10, 128, RZ, CTRL_ALU(6)
%else
    S_IMAD_I            R10, R10, (128 * %2), RZ, CTRL_ALU(6)
%endif

    ; SWA start_t & kv_mask: window==0 -> start_t=0;
    ; window>0 -> start_t = (max_t>=window) ? (max_t-(window-1)) : 0
    ; kv_mask = c0[0x1a4] (ring_cap-1 on SWA, 0xffffffff on global)
    S_MOV_C0            R20, 0x1a0, CTRL_ALU(6)         ; window
    S_IADD3_I           R14, R20, -1, RZ, CTRL_ALU(6)   ; window - 1
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P2, R9, R20, CTRL_ALU(1)
    S_ISUB_R            R21, R9, R14, CTRL_ALU(6)
    S_SEL_R             R21, R21, RZ, P2, CTRL_ALU(6)
    S_SEL_R             R21, R21, RZ, P0, CTRL_ALU(6)
    S_MOV_C0            R14, 0x1a4, CTRL_ALU(6)         ; kv_mask
    S_IADD3_R           R8, R21, R1, RZ, CTRL_ALU(6)    ; t = start_t + warp

    ; Wait Q load (bar 4 = mask 16) before any branch!
    S_NOP               CTRL_WAIT(16, 1)
    S_ISETP_U32_R       CMP_GT, P0, R8, R9, CTRL_YLD(13)
    S_BRA               %%merge, PRED_P0, CTRL_ALU(5)

    ; Precompute per-head+lane base pointers (R44:R45 = K, R46:R47 = V)
    S_MOV_C0            R44, 0x168, CTRL_ALU(1)
    S_MOV_C0            R45, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R46, 0x170, CTRL_ALU(1)
    S_MOV_C0            R47, 0x174, CTRL_ALU(4)
%if %2 == 1
    S_IMAD_I            R18, R18, 144, RZ, CTRL_ALU(6)  ; kh * 144
    S_SHL_I             R19, R0, 2, CTRL_ALU(1)         ; lane * 4
    S_SHF_R_U32_I       R20, R0, 3, CTRL_ALU(6)
    S_SHL_I             R20, R20, 2, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)  ; 128 + (lane>>3)*4
    S_IADD3_R           R21, R18, R19, RZ, CTRL_ALU(1)
    S_IADD3_R           R22, R18, R20, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R22, 1, R44, CTRL_ALU(1)   ; k_sc_base
    S_IMAD_WIDE_U32_I   R50, R22, 1, R46, CTRL_ALU(1)   ; v_sc_base
    S_IMAD_WIDE_U32_I   R44, R21, 1, R44, CTRL_ALU(1)   ; k_data_base
    S_IMAD_WIDE_U32_I   R46, R21, 1, R46, CTRL_ALU(6)   ; v_data_base

%%kv_lp:
    S_LOP3_R            R20, R8, R14, LOP3_AND, CTRL_ALU(6) ; slot = t & kv_mask
    S_IMAD_R            R20, R20, R10, RZ, CTRL_ALU(6)      ; slot * kv_tok_bytes
    S_IMAD_WIDE_U32_I   R4,  R20, 1, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R20, 1, R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R20, 1, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R20, 1, R50, CTRL_ALU(6)
    S_LDG_E             R16, R4,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R56, R52, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R24, R6,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R57, R54, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2)
    S_IADD3_I           R8, R8, 4, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_ALU(1)
    KV_EXPAND4_Q8       R16, R56, 2
    KV_EXPAND4_Q8       R24, R57, 4
%else
    S_IMAD_I            R18, R18, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R18, R0, 4, R18, CTRL_ALU(6)
%if %2 != 8
    S_SHL_I             R18, R18, (%2 / 2), CTRL_ALU(6)
%endif
    S_IMAD_WIDE_U32_I   R44, R18, 1, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R18, 1, R46, CTRL_ALU(6)

%%kv_lp:
    S_LOP3_R            R20, R8, R14, LOP3_AND, CTRL_ALU(6) ; slot = t & kv_mask
    S_IMAD_R            R20, R20, R10, RZ, CTRL_ALU(6)      ; slot * kv_tok_bytes
    S_IMAD_WIDE_U32_I   R4, R20, 1, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R20, 1, R46, CTRL_ALU(6)
    KV_LOAD4            R16, R4, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), %2
    KV_LOAD4            R24, R6, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2), %2
    S_IADD3_I           R8, R8, 4, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_ALU(1)
%if %2 == 2
    KV_EXPAND4          R16, 2
    KV_EXPAND4          R24, 4
%elif %2 == 8
    KV_EXPAND4_FP8      R16, 2
    KV_EXPAND4_FP8      R24, 4
%endif
%endif

    ; Dot product dot(Q, K)
    S_FMUL_R            R16, R16, R32, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R33, CTRL_ALU(4)
    S_FFMA_R            R16, R18, R34, R16, CTRL_ALU(1)
    S_FFMA_R            R17, R19, R35, R17, CTRL_ALU(4)
    S_FADD_R            R16, R16, R17, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R17, R16, _d, CTRL_WR(3, 4)
        S_FADD_R        R16, R16, R17, CTRL_WAIT(8, 6)
        %assign _d (_d >> 1)
    %endrep

    ; Online softmax update
    S_FMUL_R            R16, R16, R11, CTRL_ALU(6)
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
    S_FMUL_R            R40, R40, R18, CTRL_ALU(1)
    S_FMUL_R            R41, R41, R18, CTRL_ALU(1)
    S_FMUL_R            R42, R42, R18, CTRL_ALU(1)
    S_FMUL_R            R43, R43, R18, CTRL_ALU(4)
    S_FFMA_R            R40, R24, R19, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R25, R19, R41, CTRL_ALU(1)
    S_FFMA_R            R42, R26, R19, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R27, R19, R43, CTRL_ALU(4)
    S_BRA               %%kv_lp, PRED_P1, CTRL_ALU(5)

%%merge:
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R16, R1, 2, CTRL_ALU(1)
    S_SHL_I             R17, R1, 10, CTRL_ALU(1)
    S_SHL_I             R18, R0, 4, CTRL_ALU(4)
    S_STS               R16, 0,  R12, CTRL_RD(RB120(5), 1), PRED_P0
    S_STS               R16, 16, R13, CTRL_RD(RB120(5), 1), PRED_P0
    S_IADD3_I           R17, R17, 0x100, R18, CTRL_ALU(6)
    S_STS_128           R17, 0, R40, CTRL_RD(RB120(5), 4)
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    S_LDS_128           R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_128           R24, RZ, 16, CTRL_WR(1, 1)
    S_IMAD_I            R16, R1, 32, R0, CTRL_ALU(4)    ; tid (0..127)

    S_FMAX_R            R17, R20, R21, CTRL_WAIT(1, 1)
    S_FMAX_R            R18, R22, R23, CTRL_ALU(6)
    S_FMAX_R            R17, R17, R18, CTRL_ALU(6)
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

    S_FSETP_R           CMP_GT, P0, R24, RZ, CTRL_WAIT(62, 1)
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
    S_FFMA_R            R19, R27, R31, R19, CTRL_ALU(4)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(0, 4)

    ; Load contiguous gate from sz_va at (b*nhead + q_h)*128 + tid
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)          ; sz_va
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R7, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x190, CTRL_ALU(6)         ; nhead
    S_IMAD_R            R19, R3, R14, R2, CTRL_ALU(6)
    S_IMAD_I            R20, R19, 128, R16, CTRL_ALU(6) ; (b*nhead+q_h)*128 + tid
    S_IMAD_WIDE_U32_I   R4, R20, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R20, 4, R6, CTRL_ALU(6)

    S_FMUL_R            R28, R28, R18, CTRL_WAIT(1, 1)
    S_FMUL_R            R29, R29, R18, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R18, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R18, CTRL_ALU(1)

    S_SHL_I             R17, R16, 2, CTRL_ALU(6)
    S_IADD3_I           R17, R17, 0x100, RZ, CTRL_ALU(6)
    S_LDS               R20, R17, 0x000, CTRL_WR(1, 1)
    S_LDS               R21, R17, 0x400, CTRL_WR(1, 1)
    S_LDS               R22, R17, 0x800, CTRL_WR(1, 1)
    S_LDS               R23, R17, 0xc00, CTRL_WR(1, 1)
    S_LDG_E             R24, R4,  0,     CTRL_WR(2, 2)  ; contiguous gate

    S_FMUL_I            R24, R24, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R24, R24, CTRL_WR(2, 1)

    S_FMUL_R            R32, R20, R28, CTRL_WAIT(2, 1)
    S_FMUL_R            R33, R21, R29, CTRL_ALU(4)
    S_FFMA_R            R32, R22, R30, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R23, R31, R33, CTRL_ALU(4)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)

    S_FADD_I            R24, R24, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R24, R24, CTRL_WR(2, 4)
    S_FMUL_R            R32, R32, R24, CTRL_WAIT(4, 6)
    S_STG_E             R6, 0, R32, CTRL_ALU(6)
    FINISH
%endmacro

ATTN_SWA_128 k_attn_swa_128, 4
ATTN_SWA_128 k_attn_swa_128_half, 2
ATTN_SWA_128 k_attn_swa_128_q8, 1
%ifdef SASS_SM89_FP8
ATTN_SWA_128 k_attn_swa_128_fp8, 8
%endif

; ----------------------------------------------------------------------------
; 4. k_gemv_iq3s — Dense GGML IQ3_S GEMV (1 warp / output row, any B >= 1)
;    grid = (N, B, 1), block = 32, regs = 48, shmem = 0
;    c0[0x160] u64 w_va       ([N, K/256] * 110 B)
;    c0[0x168] u64 x_va       ([B, K] f32)
;    c0[0x170] u64 y_va       ([B, N] f32)
;    c0[0x178] u64 grid_va    (512 x u32 iq3s_grid)
;    c0[0x180] u32 K          (multiple of 256)
;    c0[0x184] u32 row_stride ((K/256) * 110)
;    c0[0x188] u32 N
;    c0[0x194] u32 flags      (bit0 = add_res)
; ----------------------------------------------------------------------------
%macro IQ3S_ACC4 4
    ; Unpack 4 u8 magnitudes from %1, apply bits %2..%2+3 of R26 (signs),
    ; dot with %3..%3+3, accumulate into %4. Clobbers R36, R37.
    %assign %%j 0
    %rep 4
        %if %%j == 0
            S_LOP3_3I   R36, %1, 0xff, R18, LOP3_AB_OR_C, CTRL_ALU(6)
        %else
            S_SHF_R_U32_I R36, %1, (%%j * 8), CTRL_ALU(6)
            S_LOP3_3I   R36, R36, 0xff, R18, LOP3_AB_OR_C, CTRL_ALU(6)
        %endif
        S_FADD_I        R36, R36, F32_NEG_MAGIC_B0, CTRL_ALU(6)
        S_LOP3_I        R37, R26, (1 << (%2 + %%j)), LOP3_AND, CTRL_ALU(6)
        S_ISETP_U32_I   CMP_NE, P2, R37, 0, CTRL_YLD(13)
        S_LOP3_I        R36, R36, 0x80000000, LOP3_XOR, CTRL_ALU(6), PRED_P2
        S_FFMA_R        %4, R36, (%3 + %%j), %4, CTRL_ALU(6)
        %assign %%j %%j + 1
    %endrep
%endmacro

KERNEL k_gemv_iq3s
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; row (0..N-1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b (0..B-1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; w_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; grid_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; K
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R15, 0x194, CTRL_ALU(4)         ; flags
    S_NOP               CTRL_WAIT(7, 1)
    S_ISETP_U32_R       CMP_GE, P0, R1, R14, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    ; w_ptr = w_va + row * row_stride
    S_IMAD_WIDE_U32_R   R4, R1, R13, R4, CTRL_ALU(1)
    ; x_ptr = x_va + (b * K + lane * 8) * 4
    S_IMAD_R            R16, R2, R12, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R0, 8, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R16, 4, R6, CTRL_ALU(1)
    ; y_ptr = y_va + (b * N + row) * 4
    S_IMAD_R            R17, R2, R14, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R17, 4, R8, CTRL_ALU(1)

    ; Constants & lane offsets
    S_MOV_I             R18, F32_MAGIC_B0, CTRL_ALU(1)  ; 0x4b000000
    S_MOV_I             R39, 1, CTRL_ALU(1)             ; constant 1 for ptr advance & scale
    S_SHF_R_U32_I       R19, R12, 8, CTRL_ALU(1)        ; nblks = K / 256
    S_MOV_I             R20, F32_ZERO, CTRL_ALU(1)      ; acc = 0.0f
    S_SHF_R_U32_I       R21, R0, 2, CTRL_ALU(1)         ; ib32 = lane >> 2 (0..7)
    S_SHF_R_U32_I       R22, R0, 3, CTRL_ALU(1)         ; sc_idx = lane >> 3 (0..3)
    S_LOP3_I            R23, R0, 3, LOP3_AND, CTRL_ALU(1) ; l = lane & 3
    S_LOP3_I            R38, R0, 4, LOP3_AND, CTRL_ALU(4) ; sc_shift = (ib32 & 1) * 4
    S_SHL_I             R23, R23, 1, CTRL_ALU(6)        ; qh_shift = 2 * l

.iq3s_blk:
    ; Load X[0..7] (bar 0) + IQ3_S block fields (bar 1)
    S_LDG_E_128         R40, R6, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R44, R6, 16, CTRL_WR(0, 1)
    S_IMAD_WIDE_U32_I   R24, R0,  2, R4, CTRL_ALU(1)    ; qs ptr
    S_IMAD_WIDE_U32_I   R30, R0,  1, R4, CTRL_ALU(1)    ; signs ptr
    S_IMAD_WIDE_U32_I   R32, R21, 1, R4, CTRL_ALU(1)    ; qh ptr
    S_IMAD_WIDE_U32_I   R34, R22, 1, R4, CTRL_ALU(6)    ; scales ptr
    S_LDG_E_U16         R27, R4,  0,   CTRL_WR(1, 1)    ; d (f16)
    S_LDG_E_U16         R28, R24, 2,   CTRL_WR(1, 1)    ; qs[2*lane .. +1]
    S_LDG_E_U8          R26, R30, 74,  CTRL_WR(1, 1)    ; signs[lane]
    S_LDG_E_U8          R29, R32, 66,  CTRL_WR(1, 1)    ; qh[ib32]
    S_LDG_E_U8          R36, R34, 106, CTRL_WR(1, 4)    ; scales[ib32 >> 1] (disjoint from R24:R25)

    ; Wait bar 1 (block fields) before advancing w_ptr (+110) and decoding
    S_IMAD_WIDE_U32_I   R4, R39, 110, R4, CTRL_WAIT(2, 6)

    ; Decode scale db = f16(d) * (1 + 2 * sc_nib)
    S_F16_TO_F32_H0     R27, R27, CTRL_ALU(6)
    S_SHF_R_U32_R       R25, R36, R38, CTRL_ALU(6)
    S_LOP3_I            R25, R25, 15, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R25, R25, 2, R39, CTRL_ALU(6)   ; 1 + 2 * sc_nib (1..31)
    S_LOP3_3I           R25, R25, 0xff, R18, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(6)
    S_FMUL_R            R27, R27, R25, CTRL_ALU(6)      ; db

    ; Decode 9-bit grid indices idx1, idx2
    S_SHF_R_U32_R       R29, R29, R23, CTRL_ALU(6)      ; qh >> (2*l)
    S_SHF_R_U32_I       R31, R28, 8, CTRL_ALU(1)        ; q2
    S_LOP3_I            R28, R28, 255, LOP3_AND, CTRL_ALU(1) ; q1
    S_LOP3_I            R32, R29, 1, LOP3_AND, CTRL_ALU(1)   ; h1
    S_LOP3_I            R33, R29, 2, LOP3_AND, CTRL_ALU(6)   ; h2 << 1
    S_IMAD_I            R28, R32, 256, R28, CTRL_ALU(1) ; idx1
    S_IMAD_I            R31, R33, 128, R31, CTRL_ALU(6) ; idx2

    S_IMAD_WIDE_U32_I   R32, R28, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R31, 4, R10, CTRL_ALU(6)
    S_LDG_E             R24, R32, 0, CTRL_WR(2, 1)      ; g1
    S_LDG_E             R25, R34, 0, CTRL_WR(2, 4)      ; g2

    S_MOV_I             R28, F32_ZERO, CTRL_WAIT(5, 6)  ; wait bar 0 (X) + bar 2 (g1,g2)
    S_IMAD_WIDE_U32_I   R6, R39, 1024, R6, CTRL_ALU(6)  ; safe to advance x_ptr after bar 0
    IQ3S_ACC4           R24, 0, R40, R28
    IQ3S_ACC4           R25, 4, R44, R28
    S_FFMA_R            R20, R27, R28, R20, CTRL_ALU(6)

    S_IADD3_I           R19, R19, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R19, 0, CTRL_YLD(13)
    S_BRA               .iq3s_blk, PRED_P0, CTRL_ALU(5)

    ; Warp butterfly sum
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R21, R20, _d, CTRL_WR(0, 4)
        S_FADD_R        R20, R20, R21, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R15, R15, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R15, 0, CTRL_YLD(13)
    S_BRA               .iq3s_st, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R21, R8, 0, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
.iq3s_st:
    S_STG_E             R8, 0, R20, CTRL_ALU(6)
    FINISH
