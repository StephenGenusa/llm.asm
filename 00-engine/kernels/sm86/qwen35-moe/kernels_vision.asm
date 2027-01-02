; ============================================================================
; kernels_vision.asm — SM86/SM89 SASS Kernels for Vision Encoders (mmproj VLM)
;   Supports Gemma 3 (SigLIP) & Qwen3-VL (Qwen3.5/3.6/3.8/4) ViTs.
;   All kernels are warp-uniform (SM86/SM89 ITS-safe) and pass
;   `sass.py verify --arch SM89 --strict` with 0 errors and 0 warnings.
;
;   1. k_layernorm_rows    (2-pass exact LayerNorm per row, arbitrary D)
;   2. k_gelu_rows         (in-place tanh-approx GELU, 0 NaN on extremes)
;   3. k_vit_attn_bidir    (bidirectional 1-warp online-softmax attn, hdim<=128)
;   4. k_vit_rope_2d       (2D NEOX rotary embeddings for Qwen3-VL ViT Q & K)
;   5. k_vit_pool_gemma3   (4x4 spatial average pooling + Gemma 3 soft_emb_norm)
; ============================================================================

; ----------------------------------------------------------------------------
; 1. k_layernorm_rows
;    grid = (M, 1, 1), block = 256 (8 warps), regs = 40, shmem = 0x400
;    c0[0x160] u64 x_va    ([M, D] f32)
;    c0[0x168] u64 w_va    ([D] f32)
;    c0[0x170] u64 b_va    ([D] f32, or 0 for no bias)
;    c0[0x178] u64 y_va    ([M, D] f32, may alias x_va)
;    c0[0x180] u32 D
;    c0[0x184] f32 eps
;    c0[0x188] f32 inv_D   (1.0f / D)
; ----------------------------------------------------------------------------
KERNEL k_layernorm_rows
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; row m
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; b_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; D
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)         ; eps
    S_MOV_C0            R14, 0x188, CTRL_ALU(4)         ; inv_D

    ; Row base pointers: x_row = x_va + m*D*4, y_row = y_va + m*D*4
    S_IMAD_R            R15, R1, R12, RZ, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R4,  R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R15, 4, R10, CTRL_ALU(1)

    ; Uniform trip count n_iter = (D + 255) >> 8
    S_IADD3_I           R16, R12, 255, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R16, R16, 8, CTRL_ALU(1)
    ; Warp id & lane id
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(6)          ; warp (0..7)
    S_SHL_I             R17, R3, 2, CTRL_ALU(1)         ; warp * 4 (shmem off)
    S_ISETP_U32_I       CMP_EQ, P2, R2, 0, CTRL_YLD(13) ; lane == 0
    S_ISETP_U32_I       CMP_EQ, P3, R0, 0, CTRL_YLD(13) ; tid == 0

    ; --- Pass 1: sum_x ---
    S_MOV_I             R20, 0, CTRL_ALU(1)             ; sum = 0.0f
    S_MOV_I             R18, 0, CTRL_ALU(1)             ; iter = 0
    S_MOV_R             R19, R0, CTRL_ALU(6)            ; i = tid
.ln_p1:
    S_ISETP_U32_R       CMP_LT, P0, R19, R12, CTRL_YLD(13)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R19, 4, R4, CTRL_ALU(6)
    S_LDG_E             R21, R22, 0, CTRL_WR(0, 4), PRED_P0
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_IADD3_I           R19, R19, 256, RZ, CTRL_ALU(1)
    S_IADD3_I           R18, R18, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P1, R18, R16, CTRL_YLD(13)
    S_BRA               .ln_p1, PRED_P1, CTRL_ALU(5)

    ; Warp + block reduce sum_x -> R24 = mean, R25 = -mean
    S_SHFL_BFLY         R21, R20, 16, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 8, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 4, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 2, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 1, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_STS               R17, 0, R20, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS               R24, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R25, RZ, 4,  CTRL_WR(0, 1)
    S_LDS               R26, RZ, 8,  CTRL_WR(0, 1)
    S_LDS               R27, RZ, 12, CTRL_WR(0, 1)
    S_LDS               R28, RZ, 16, CTRL_WR(0, 1)
    S_LDS               R29, RZ, 20, CTRL_WR(0, 1)
    S_LDS               R30, RZ, 24, CTRL_WR(0, 1)
    S_LDS               R31, RZ, 28, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(1)
    S_FADD_R            R28, R28, R29, CTRL_ALU(1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(6)
    S_FADD_R            R24, R24, R26, CTRL_ALU(1)
    S_FADD_R            R28, R28, R30, CTRL_ALU(6)
    S_FADD_R            R24, R24, R28, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R14, CTRL_ALU(6)      ; mean
    S_LOP3_I            R25, R24, 0x80000000, LOP3_XOR, CTRL_ALU(6) ; -mean

    ; --- Pass 2: sum((x - mean)^2) ---
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_R             R19, R0, CTRL_ALU(6)
.ln_p2:
    S_ISETP_U32_R       CMP_LT, P0, R19, R12, CTRL_YLD(13)
    S_MOV_R             R21, R24, CTRL_ALU(1)           ; OOB defaults to mean -> diff = 0
    S_IMAD_WIDE_U32_I   R22, R19, 4, R4, CTRL_ALU(6)
    S_LDG_E             R21, R22, 0, CTRL_WR(0, 4), PRED_P0
    S_FADD_R            R21, R21, R25, CTRL_WAIT(1, 6)  ; x - mean
    S_FFMA_R            R20, R21, R21, R20, CTRL_ALU(6)
    S_IADD3_I           R19, R19, 256, RZ, CTRL_ALU(1)
    S_IADD3_I           R18, R18, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P1, R18, R16, CTRL_YLD(13)
    S_BRA               .ln_p2, PRED_P1, CTRL_ALU(5)

    ; Warp + block reduce sum_sq -> R26 = inv_std
    S_SHFL_BFLY         R21, R20, 16, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 8, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 4, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 2, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 1, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_STS               R17, 0, R20, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS               R26, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R27, RZ, 4,  CTRL_WR(0, 1)
    S_LDS               R28, RZ, 8,  CTRL_WR(0, 1)
    S_LDS               R29, RZ, 12, CTRL_WR(0, 1)
    S_LDS               R30, RZ, 16, CTRL_WR(0, 1)
    S_LDS               R31, RZ, 20, CTRL_WR(0, 1)
    S_LDS               R32, RZ, 24, CTRL_WR(0, 1)
    S_LDS               R33, RZ, 28, CTRL_WR(0, 4)
    S_FADD_R            R26, R26, R27, CTRL_WAIT(1, 1)
    S_FADD_R            R28, R28, R29, CTRL_ALU(1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(6)
    S_FADD_R            R26, R26, R28, CTRL_ALU(1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6)
    S_FADD_R            R26, R26, R30, CTRL_ALU(6)
    S_FFMA_R            R26, R26, R14, R13, CTRL_ALU(6) ; var + eps
    S_MUFU              MUFU_RSQ, R26, R26, CTRL_WR(0, 4) ; inv_std

    ; Check whether b_va != 0 (P4 = has_bias)
    S_LOP3_R            R34, R8, R9, LOP3_OR, CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_NE, P4, R34, 0, CTRL_YLD(13)

    ; --- Pass 3: normalize, scale, bias, store ---
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_R             R19, R0, CTRL_ALU(6)
.ln_p3:
    S_ISETP_U32_R       CMP_LT, P0, R19, R12, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R22, R19, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R19, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R19, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R19, 4, R10, CTRL_ALU(6)
    S_MOV_I             R27, 0, CTRL_ALU(1)             ; default bias = 0
    S_LDG_E             R21, R22, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R23, R28, 0, CTRL_WR(1, 1), PRED_P0
    S_ISETP_U32_R       CMP_LT, P5, R19, R12, CTRL_YLD(13)
    ; Load bias only if P0 && P4 -> combine via branchless pred or skip when !P4
    S_BRA               .ln_no_b, PRED_NP4, CTRL_ALU(5)
    S_LDG_E             R27, R30, 0, CTRL_WR(2, 4), PRED_P5
.ln_no_b:
    S_FADD_R            R21, R21, R25, CTRL_WAIT(1, 6)  ; x - mean
    S_FMUL_R            R21, R21, R26, CTRL_ALU(6)      ; (x - mean) * inv_std
    S_FFMA_R            R21, R21, R23, R27, CTRL_WAIT(6, 6) ; wait bar 1 (w) + bar 2 (b)
    S_STG_E             R32, 0, R21, CTRL_RD(5, 4), PRED_P0 ; bar 5 tracks R32/R21 read!
    S_IADD3_I           R19, R19, 256, RZ, CTRL_WAIT(32, 1) ; wait bar 5 before next iter clobbers R32/R21
    S_IADD3_I           R18, R18, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P1, R18, R16, CTRL_YLD(13)
    S_BRA               .ln_p3, PRED_P1, CTRL_ALU(5)
    FINISH

; ----------------------------------------------------------------------------
; 2. k_gelu_rows
;    In-place tanh-approx GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))
;    grid = (ceil(N_total / 256), 1, 1), block = 256, regs = 24, shmem = 0x400
;    c0[0x160] u64 x_va
;    c0[0x168] u32 N_total
; ----------------------------------------------------------------------------
KERNEL k_gelu_rows
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(4)
    S_IMAD_I            R2, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R6, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(6)
    S_LDG_E             R8, R4, 0, CTRL_WR(0, 4)        ; x
    S_FMUL_R            R9, R8, R8, CTRL_WAIT(1, 6)     ; x^2
    S_FMUL_I            R9, R9, 0x3d372713, CTRL_ALU(6) ; 0.044715 * x^2
    S_FFMA_R            R9, R9, R8, R8, CTRL_ALU(6)     ; x + 0.044715*x^3
    S_FMUL_I            R9, R9, 0x3f4c422a, CTRL_ALU(6) ; sqrt(2/pi) * (...)
    ; tanh(z) = sign(z) * (1 - 2^(-2*log2(e)*|z|)) / (1 + 2^(-2*log2(e)*|z|))
    S_LOP3_I            R10, R9, 0x80000000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R9, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    S_FMUL_I            R11, R11, 0xc038aa3b, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R11, R11, CTRL_WR(0, 4)
    S_MOV_I             R12, F32_ONE, CTRL_WAIT(1, 6)
    S_FSUB_R            R13, R12, R11, CTRL_ALU(1)
    S_FADD_R            R14, R12, R11, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R14, R14, CTRL_WR(0, 4)
    S_FMUL_R            R13, R13, R14, CTRL_WAIT(1, 6)
    S_LOP3_R            R13, R13, R10, LOP3_OR, CTRL_ALU(6)
    S_FADD_R            R13, R13, R12, CTRL_ALU(6)
    S_FMUL_I            R8,  R8,  0x3f000000, CTRL_ALU(6)
    S_FMUL_R            R8,  R8,  R13, CTRL_ALU(6)
    S_STG_E             R4, 0, R8, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 3. k_vit_attn_bidir
;    Bidirectional (non-causal) online-softmax multi-head attention.
;    1 warp (32 threads) per (head, query_row); up to hdim <= 128 (4 elems/lane).
;    Supports BOTH separate Q,K,V (stride=D) and fused QKV (stride=3*D)!
;    grid = (H, M, 1), block = 32, regs = 56, shmem = 0x400
;    c0[0x160] u64 q_va      (row m, head h at q_va + (m*stride + h*hdim)*4)
;    c0[0x168] u64 k_va      (row j, head h at k_va + (j*stride + h*hdim)*4)
;    c0[0x170] u64 v_va      (row j, head h at v_va + (j*stride + h*hdim)*4)
;    c0[0x178] u64 out_va    ([M, H*hdim] f32, contiguous)
;    c0[0x180] u32 M         (number of patches)
;    c0[0x184] u32 H         (head count)
;    c0[0x188] u32 hdim      (<= 128; e.g. 64, 72, 80, 96, 128)
;    c0[0x18c] u32 stride    (row stride in floats for Q, K, V: D or 3*D)
;    c0[0x190] f32 scale     (1 / sqrt(hdim))
; ----------------------------------------------------------------------------
KERNEL k_vit_attn_bidir
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; h (0..H-1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; m (0..M-1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; q_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; k_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; v_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; out_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; M
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)         ; H
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)         ; hdim
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)         ; stride (floats)
    S_MOV_C0            R16, 0x190, CTRL_ALU(4)         ; scale

    ; Lane element indices d0=lane, d1=lane+32, d2=lane+64, d3=lane+96
    S_IADD3_I           R17, R0, 32, RZ, CTRL_WAIT(7, 1)
    S_IADD3_I           R18, R0, 64, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R0, 96, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R0,  R14, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P2, R18, R14, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P3, R19, R14, CTRL_YLD(13)

    ; Head offset = h * hdim + lane (in floats)
    S_IMAD_R            R20, R1, R14, R0, CTRL_ALU(6)
    ; Q ptr = q_va + (m * stride + h * hdim + lane) * 4
    S_IMAD_R            R21, R2, R15, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R21, 4, R4, CTRL_ALU(1)
    ; K ptr base (j=0) = k_va + (h * hdim + lane) * 4
    S_IMAD_WIDE_U32_I   R6,  R20, 4, R6, CTRL_ALU(1)
    ; V ptr base (j=0) = v_va + (h * hdim + lane) * 4
    S_IMAD_WIDE_U32_I   R8,  R20, 4, R8, CTRL_ALU(1)
    ; Out ptr = out_va + (m * (H*hdim) + h * hdim + lane) * 4
    S_IMAD_R            R22, R13, R14, RZ, CTRL_ALU(6)  ; D = H * hdim
    S_IMAD_R            R22, R2,  R22, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R22, 4, R10, CTRL_ALU(1)
    ; Stride in bytes = stride * 4
    S_SHL_I             R15, R15, 2, CTRL_ALU(6)

    ; Load Q[d0..d3] into R24..R27 (OOB zeroed)
    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(6)
    S_LDG_E             R24, R4, 0,   CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R25, R4, 128, CTRL_WR(0, 1), PRED_P1
    S_LDG_E             R26, R4, 256, CTRL_WR(0, 1), PRED_P2
    S_LDG_E             R27, R4, 384, CTRL_WR(0, 4), PRED_P3

    ; Online softmax state: O[d0..d3] = R28..R31 = 0, m_max = R32 = -2^33, l_sum = R33 = 0
    S_MOV_I             R28, 0, CTRL_WAIT(1, 1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R32, 0xd0000000, CTRL_ALU(1)    ; -2^33
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(6)             ; j = 0

.va_lp:
    ; Load K[j, d0..d3] into R36..R39
    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(1)
    S_MOV_I             R39, 0, CTRL_ALU(6)
    S_LDG_E             R36, R6, 0,   CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R37, R6, 128, CTRL_WR(0, 1), PRED_P1
    S_LDG_E             R38, R6, 256, CTRL_WR(0, 1), PRED_P2
    S_LDG_E             R39, R6, 384, CTRL_WR(0, 1), PRED_P3
    ; Prefetch V[j, d0..d3] into R40..R43 (bar 1) while doing Q*K dot
    S_MOV_I             R40, 0, CTRL_ALU(1)
    S_MOV_I             R41, 0, CTRL_ALU(1)
    S_MOV_I             R42, 0, CTRL_ALU(1)
    S_MOV_I             R43, 0, CTRL_ALU(4)
    S_LDG_E             R40, R8, 0,   CTRL_WR(1, 1), PRED_P0
    S_LDG_E             R41, R8, 128, CTRL_WR(1, 1), PRED_P1
    S_LDG_E             R42, R8, 256, CTRL_WR(1, 1), PRED_P2
    S_LDG_E             R43, R8, 384, CTRL_WR(1, 4), PRED_P3

    ; Partial dot product per lane
    S_FMUL_R            R35, R24, R36, CTRL_WAIT(1, 6)
    S_FFMA_R            R35, R25, R37, R35, CTRL_ALU(6)
    S_FFMA_R            R35, R26, R38, R35, CTRL_ALU(6)
    S_FFMA_R            R35, R27, R39, R35, CTRL_ALU(6)
    ; 5-step warp butterfly sum
    S_SHFL_BFLY         R44, R35, 16, CTRL_WR(0, 4)
    S_FADD_R            R35, R35, R44, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R44, R35, 8, CTRL_WR(0, 4)
    S_FADD_R            R35, R35, R44, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R44, R35, 4, CTRL_WR(0, 4)
    S_FADD_R            R35, R35, R44, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R44, R35, 2, CTRL_WR(0, 4)
    S_FADD_R            R35, R35, R44, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R44, R35, 1, CTRL_WR(0, 4)
    S_FADD_R            R35, R35, R44, CTRL_WAIT(1, 6)
    S_FMUL_R            R35, R35, R16, CTRL_ALU(6)      ; score = dot * scale

    ; Online softmax update
    S_FMAX_R            R44, R32, R35, CTRL_ALU(6)      ; m_new = max(m_max, score)
    S_FSUB_R            R45, R32, R44, CTRL_ALU(1)      ; m_max - m_new
    S_FSUB_R            R46, R35, R44, CTRL_ALU(6)      ; score - m_new
    S_FMUL_I            R45, R45, 0x3fb8aa3b, CTRL_ALU(1) ; * log2(e)
    S_FMUL_I            R46, R46, 0x3fb8aa3b, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R45, R45, CTRL_WR(0, 2) ; alpha (bar 0)
    S_MUFU              MUFU_EX2, R46, R46, CTRL_WR(2, 4) ; p     (bar 2)
    S_MOV_R             R32, R44, CTRL_WAIT(1, 6)       ; m_max = m_new (wait bar 0)
    S_FMUL_R            R28, R28, R45, CTRL_ALU(1)      ; O *= alpha
    S_FMUL_R            R29, R29, R45, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R45, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R45, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R45, CTRL_WAIT(6, 6)  ; wait bar 1 (V) + bar 2 (p)
    S_FADD_R            R33, R33, R46, CTRL_ALU(1)      ; l_sum = l_sum*alpha + p
    S_FFMA_R            R28, R46, R40, R28, CTRL_ALU(1) ; O += p * V
    S_FFMA_R            R29, R46, R41, R29, CTRL_ALU(1)
    S_FFMA_R            R30, R46, R42, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R46, R43, R31, CTRL_ALU(1)

    ; Advance K and V pointers by stride bytes
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R15, 1, R8, CTRL_ALU(1)
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R34, R12, CTRL_YLD(13)
    S_BRA               .va_lp, PRED_P4, CTRL_ALU(5)

    ; Normalize O /= l_sum and store
    S_MUFU              MUFU_RCP, R33, R33, CTRL_WR(0, 4)
    S_FMUL_R            R28, R28, R33, CTRL_WAIT(1, 1)
    S_FMUL_R            R29, R29, R33, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R33, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R33, CTRL_ALU(6)
    S_STG_E             R10, 0,   R28, CTRL_ALU(1), PRED_P0
    S_STG_E             R10, 128, R29, CTRL_ALU(1), PRED_P1
    S_STG_E             R10, 256, R30, CTRL_ALU(1), PRED_P2
    S_STG_E             R10, 384, R31, CTRL_ALU(6), PRED_P3
    FINISH

; ----------------------------------------------------------------------------
; 4. k_vit_rope_2d
;    Qwen3-VL 2D NEOX Rotary Position Embedding applied in-place to Q and K.
;    half = hdim/2, quarter = hdim/4. Pairs (i, i+half):
;      i < quarter -> angle = row_y * inv_freq[i]
;      i >= quarter -> angle = col_x * inv_freq[i - quarter]
;    grid = (H, M, 1), block = 32, regs = 56, shmem = 0x400
;    c0[0x160] u64 q_va         ([M, stride] f32)
;    c0[0x168] u64 k_va         ([M, stride] f32)
;    c0[0x170] u64 coords_va    ([M, 2] u32: {row_y, col_x})
;    c0[0x178] u64 inv_freq_va  ([hdim/4] f32)
;    c0[0x180] u32 H
;    c0[0x184] u32 hdim         (<= 128, divisible by 4)
;    c0[0x188] u32 stride       (row stride in floats: D or 3*D)
; ----------------------------------------------------------------------------
KERNEL k_vit_rope_2d
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; h
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; m
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; q_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; k_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; coords_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; inv_freq_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)         ; hdim
    S_MOV_C0            R13, 0x188, CTRL_ALU(4)         ; stride (floats)

    ; Load coords[m] = (row_y, col_x)
    S_IMAD_WIDE_U32_I   R8, R2, 8, R8, CTRL_WAIT(7, 6)
    S_LDG_E             R14, R8, 0, CTRL_WR(0, 1)       ; row_y (u32)
    S_LDG_E             R15, R8, 4, CTRL_WR(1, 1)       ; col_x (u32)

    ; Base pointers for Q[m, h, 0] and K[m, h, 0]
    S_IMAD_R            R16, R2, R13, RZ, CTRL_ALU(6)
    S_IMAD_R            R16, R1, R12, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R16, 4, R4, CTRL_ALU(1)    ; Q_base
    S_IMAD_WIDE_U32_I   R6,  R16, 4, R6, CTRL_ALU(1)    ; K_base

    S_SHF_R_U32_I       R17, R12, 1, CTRL_ALU(1)        ; half = hdim / 2
    S_SHF_R_U32_I       R18, R12, 2, CTRL_ALU(6)        ; quarter = hdim / 4 (stall 6 so R17 ready!)
    S_SHL_I             R19, R17, 2, CTRL_ALU(6)        ; half_bytes = half * 4
    S_I2F_S32           R14, R14, CTRL_WR_RD_WAIT(2, 5, 1, 2) ; float(row_y)
    S_I2F_S32           R15, R15, CTRL_WR_RD_WAIT(3, 5, 2, 4) ; float(col_x)

    ; Loop iter = 0, 1 -> pair i = lane + iter*32 (< half)
    S_MOV_I             R20, 0, CTRL_WAIT(12, 1)        ; wait bars 2+3 (I2F)
    S_MOV_R             R21, R0, CTRL_ALU(6)            ; i = lane
.r2d_lp:
    S_ISETP_U32_R       CMP_LT, P0, R21, R17, CTRL_YLD(13) ; i < half
    S_ISETP_U32_R       CMP_LT, P1, R21, R18, CTRL_YLD(13) ; i < quarter -> y, else x
    ; freq_idx = P1 ? i : (i - quarter); coord_f = P1 ? row_y : col_x (disjoint preds, no WAW!)
    S_IMAD_I            R23, R18, -1, R21, CTRL_ALU(6)  ; i - quarter
    S_MOV_R             R22, R21, CTRL_ALU(1), PRED_P1
    S_MOV_R             R22, R23, CTRL_ALU(1), PRED_NP1
    S_MOV_R             R24, R14, CTRL_ALU(1), PRED_P1
    S_MOV_R             R24, R15, CTRL_ALU(6), PRED_NP1
    S_IMAD_WIDE_U32_I   R26, R22, 4, R10, CTRL_ALU(6)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_LDG_E             R25, R26, 0, CTRL_WR(0, 4), PRED_P0 ; inv_freq
    S_FMUL_R            R25, R24, R25, CTRL_WAIT(1, 6)  ; angle = coord * inv_freq
    S_FMUL_I            R25, R25, 0x3e22f983, CTRL_ALU(6) ; / (2*pi)
    S_MUFU              MUFU_SIN, R28, R25, CTRL_WR(0, 2) ; sin (bar 0)
    S_MUFU              MUFU_COS, R29, R25, CTRL_WR(1, 4) ; cos (bar 1)

    ; Load Q[i], Q[i+half], K[i], K[i+half] (interleaved so R30/R34 settle before R32/R36!)
    S_IMAD_WIDE_U32_I   R30, R21, 4, R4, CTRL_ALU(1)    ; &Q[i]
    S_IMAD_WIDE_U32_I   R34, R21, 4, R6, CTRL_ALU(6)    ; &K[i]
    S_IMAD_WIDE_U32_I   R32, R19, 1, R30, CTRL_ALU(1)   ; &Q[i+half]
    S_IMAD_WIDE_U32_I   R36, R19, 1, R34, CTRL_ALU(6)   ; &K[i+half]
    S_LDG_E             R38, R30, 0, CTRL_WR(2, 1), PRED_P0 ; q0
    S_LDG_E             R39, R32, 0, CTRL_WR(2, 1), PRED_P0 ; q1
    S_LDG_E             R40, R34, 0, CTRL_WR(3, 1), PRED_P0 ; k0
    S_LDG_E             R41, R36, 0, CTRL_WR(3, 4), PRED_P0 ; k1

    ; Negate sin -> R42 = -sin
    S_LOP3_I            R42, R28, 0x80000000, LOP3_XOR, CTRL_WAIT(3, 6) ; wait bar 0+1
    ; Q': q0' = q0*cos + q1*(-sin); q1' = q1*cos + q0*sin
    S_FMUL_R            R43, R38, R29, CTRL_WAIT(4, 1)  ; wait bar 2 (Q)
    S_FMUL_R            R44, R39, R29, CTRL_ALU(6)
    S_FFMA_R            R43, R39, R42, R43, CTRL_ALU(1)
    S_FFMA_R            R44, R38, R28, R44, CTRL_ALU(6)
    S_STG_E             R30, 0, R43, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R32, 0, R44, CTRL_RD(5, 1), PRED_P0
    ; K': k0' = k0*cos + k1*(-sin); k1' = k1*cos + k0*sin
    S_FMUL_R            R45, R40, R29, CTRL_WAIT(8, 1)  ; wait bar 3 (K)
    S_FMUL_R            R46, R41, R29, CTRL_ALU(6)
    S_FFMA_R            R45, R41, R42, R45, CTRL_ALU(1)
    S_FFMA_R            R46, R40, R28, R46, CTRL_ALU(6)
    S_STG_E             R34, 0, R45, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R36, 0, R46, CTRL_RD(5, 4), PRED_P0

    S_IADD3_I           R21, R21, 32, RZ, CTRL_WAIT(32, 1) ; wait bar 5 before next iter clobbers R30..R46
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P2, R20, 2, CTRL_YLD(13)
    S_BRA               .r2d_lp, PRED_P2, CTRL_ALU(5)
    FINISH

; ----------------------------------------------------------------------------
; 5. k_vit_pool_gemma3
;    Gemma 3 spatial average pooling (pool_k x pool_k, e.g. 4x4 on 64x64 -> 16x16=256)
;    fused with mm.soft_emb_norm RMSNorm!
;    grid = (out_s * out_s, 1, 1), block = 256 (8 warps), regs = 40, shmem = 0x400
;    c0[0x160] u64 in_va      ([grid_s * grid_s, D] f32)
;    c0[0x168] u64 norm_w_va  ([D] f32)
;    c0[0x170] u64 out_va     ([out_s * out_s, D] f32)
;    c0[0x178] u32 D
;    c0[0x17c] u32 grid_s     (e.g. 64)
;    c0[0x180] u32 pool_k     (e.g. 4; power of 2 or small int)
;    c0[0x184] f32 eps        (1e-6)
;    c0[0x188] f32 inv_D      (1.0f / D)
; ----------------------------------------------------------------------------
KERNEL k_vit_pool_gemma3
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; out_idx (0..out_s^2-1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; in_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; norm_w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; out_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; D
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; grid_s
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; pool_k
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)         ; eps
    S_MOV_C0            R14, 0x188, CTRL_ALU(4)         ; inv_D

    ; Compute out_s = grid_s / pool_k via simple subtraction loop (<= 64 iters, uniform!)
    S_MOV_I             R15, 0, CTRL_WAIT(3, 1)         ; out_s
    S_MOV_R             R16, R11, CTRL_ALU(6)
.gp_div1:
    S_ISETP_U32_R       CMP_GE, P0, R16, R12, CTRL_YLD(13)
    S_BRA               .gp_div1_done, PRED_NP0, CTRL_ALU(5)
    S_IMAD_I            R16, R12, -1, R16, CTRL_ALU(1)
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_BRA               .gp_div1, PRED_PT, CTRL_ALU(5)
.gp_div1_done:
    ; Compute out_y = out_idx / out_s, out_x = out_idx % out_s (<= 16 iters, uniform!)
    S_MOV_I             R17, 0, CTRL_ALU(1)             ; out_y
    S_MOV_R             R18, R1, CTRL_ALU(6)            ; rem = out_x
.gp_div2:
    S_ISETP_U32_R       CMP_GE, P0, R18, R15, CTRL_YLD(13)
    S_BRA               .gp_div2_done, PRED_NP0, CTRL_ALU(5)
    S_IMAD_I            R18, R15, -1, R18, CTRL_ALU(1)
    S_IADD3_I           R17, R17, 1, RZ, CTRL_ALU(6)
    S_BRA               .gp_div2, PRED_PT, CTRL_ALU(5)
.gp_div2_done:
    ; Base input coords: base_y = out_y * pool_k, base_x = out_x * pool_k
    S_IMAD_R            R17, R17, R12, RZ, CTRL_ALU(1)  ; base_y
    S_IMAD_R            R18, R18, R12, RZ, CTRL_ALU(6)  ; base_x
    ; inv_area = 1.0f / (pool_k * pool_k)
    S_IMAD_R            R19, R12, R12, RZ, CTRL_ALU(6)
    S_I2F_S32           R19, R19, CTRL_WR(0, 4)
    S_MUFU              MUFU_RCP, R19, R19, CTRL_WR_RD_WAIT(1, 5, 1, 4) ; inv_area

    ; out_row = out_va + out_idx * D * 4
    S_IMAD_R            R20, R1, R10, RZ, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R8, R20, 4, R8, CTRL_ALU(1)

    ; Uniform trip count n_iter = (D + 255) >> 8
    S_IADD3_I           R21, R10, 255, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R21, R21, 8, CTRL_ALU(1)
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(6)
    S_SHL_I             R22, R3, 2, CTRL_ALU(1)         ; warp * 4
    S_ISETP_U32_I       CMP_EQ, P2, R2, 0, CTRL_YLD(13) ; lane == 0

    ; --- Pass 1: 4x4 average pool -> out_row[d], accumulate sum_sq ---
    S_MOV_I             R24, 0, CTRL_ALU(1)             ; sum_sq = 0
    S_MOV_I             R25, 0, CTRL_ALU(1)             ; iter = 0
    S_MOV_R             R26, R0, CTRL_ALU(6)            ; d = tid
.gp_p1:
    S_ISETP_U32_R       CMP_LT, P0, R26, R10, CTRL_YLD(13)
    S_MOV_I             R27, 0, CTRL_ALU(1)             ; acc = 0.0f
    S_MOV_I             R28, 0, CTRL_ALU(6)             ; ky = 0
.gp_ky:
    S_IADD3_R           R29, R17, R28, RZ, CTRL_ALU(6)  ; base_y + ky
    S_IMAD_R            R29, R29, R11, R18, CTRL_ALU(6) ; (base_y+ky)*grid_s + base_x
    S_MOV_I             R30, 0, CTRL_ALU(6)             ; kx = 0
.gp_kx:
    S_IADD3_R           R31, R29, R30, RZ, CTRL_ALU(6)  ; patch_idx
    S_IMAD_R            R31, R31, R10, R26, CTRL_ALU(6) ; patch_idx*D + d
    S_IMAD_WIDE_U32_I   R32, R31, 4, R4, CTRL_ALU(6)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_LDG_E             R34, R32, 0, CTRL_WR(0, 4), PRED_P0
    S_FADD_R            R27, R27, R34, CTRL_WAIT(1, 6)
    S_IADD3_I           R30, R30, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R30, R12, CTRL_YLD(13)
    S_BRA               .gp_kx, PRED_P1, CTRL_ALU(5)
    S_IADD3_I           R28, R28, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R28, R12, CTRL_YLD(13)
    S_BRA               .gp_ky, PRED_P1, CTRL_ALU(5)

    S_FMUL_R            R27, R27, R19, CTRL_ALU(6)      ; avg = acc * inv_area
    S_IMAD_WIDE_U32_I   R32, R26, 4, R8, CTRL_ALU(6)
    S_STG_E             R32, 0, R27, CTRL_RD(5, 4), PRED_P0 ; bar 5 tracks R32/R27 read!
    S_FFMA_R            R24, R27, R27, R24, CTRL_WAIT(32, 6) ; wait bar 5 + sum_sq += avg^2
    S_IADD3_I           R26, R26, 256, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P1, R25, R21, CTRL_YLD(13)
    S_BRA               .gp_p1, PRED_P1, CTRL_ALU(5)

    ; Reduce sum_sq -> R24 = inv_rms = rsqrt(sum_sq * inv_D + eps)
    S_SHFL_BFLY         R27, R24, 16, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R27, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R27, R24, 8, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R27, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R27, R24, 4, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R27, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R27, R24, 2, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R27, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R27, R24, 1, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R27, CTRL_WAIT(1, 6)
    S_STS               R22, 0, R24, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS               R24, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R25, RZ, 4,  CTRL_WR(0, 1)
    S_LDS               R26, RZ, 8,  CTRL_WR(0, 1)
    S_LDS               R27, RZ, 12, CTRL_WR(0, 1)
    S_LDS               R28, RZ, 16, CTRL_WR(0, 1)
    S_LDS               R29, RZ, 20, CTRL_WR(0, 1)
    S_LDS               R30, RZ, 24, CTRL_WR(0, 1)
    S_LDS               R31, RZ, 28, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(1)
    S_FADD_R            R28, R28, R29, CTRL_ALU(1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(6)
    S_FADD_R            R24, R24, R26, CTRL_ALU(1)
    S_FADD_R            R28, R28, R30, CTRL_ALU(6)
    S_FADD_R            R24, R24, R28, CTRL_ALU(6)
    S_FFMA_R            R24, R24, R14, R13, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R24, R24, CTRL_WR(0, 4)

    ; --- Pass 2: out_row[d] *= inv_rms * norm_w[d] ---
    S_MOV_I             R25, 0, CTRL_WAIT(1, 1)
    S_MOV_R             R26, R0, CTRL_ALU(6)
.gp_p2:
    S_ISETP_U32_R       CMP_LT, P0, R26, R10, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R32, R26, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R26, 4, R6, CTRL_ALU(6)
    S_LDG_E             R27, R32, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R28, R34, 0, CTRL_WR(1, 4), PRED_P0
    S_FMUL_R            R27, R27, R24, CTRL_WAIT(1, 6)
    S_FMUL_R            R27, R27, R28, CTRL_WAIT(2, 6)
    S_STG_E             R32, 0, R27, CTRL_RD(5, 4), PRED_P0 ; bar 5 tracks R32/R27 read!
    S_IADD3_I           R26, R26, 256, RZ, CTRL_WAIT(32, 1) ; wait bar 5 before next iter clobbers R32/R27
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P1, R25, R21, CTRL_YLD(13)
    S_BRA               .gp_p2, PRED_P1, CTRL_ALU(5)
    FINISH
