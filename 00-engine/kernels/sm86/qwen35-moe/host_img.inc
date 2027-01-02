; ============================================================================
; host_img.inc - Pure x86-64 NASM Image Decoder (BMP / PPM / PNG) & VLM
;                Preprocessor (Bilinear Resize + Patch Extraction)
;
; Zero libc, zero external libraries, 100% PIC-safe, tiny static BSS (<2 KiB).
; Shared identically between Linux CLI (qwen35) and Bare-Metal UEFI (BOOTX64).
;
; Public API (SysV x86-64 ABI):
;   img_set_scratch(rdi=buf, rsi=cap)
;   img_decode(rdi=in, rsi=len, rdx=out_rgb, rcx=out_cap, r8=out_w_u32, r9=out_h_u32) -> eax=0/-1
;   img_resize_bilinear(rdi=src_rgb, esi=sw, edx=sh, rcx=dst_rgb, r8d=dw, r9d=dh)
;   img_extract_patches(rdi=rgb, esi=w, edx=h, rcx=out_f32, r8=params_40b)
; ============================================================================

%define IMG_MAX_DIM 4096

section .rodata
align 4
img_f_half:     dd 0x3f000000       ; 0.5f
img_f_one:      dd 0x3f800000       ; 1.0f
img_f_255:      dd 0x437f0000       ; 255.0f

; RFC 1951 length base (codes 257..285) & extra bits
inf_len_base:
    dw 3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31
    dw 35,43,51,59,67,83,99,115,131,163,195,227,258
inf_len_extra:
    db 0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2
    db 3,3,3,3,4,4,4,4,5,5,5,5,0

; RFC 1951 distance base (codes 0..29) & extra bits
inf_dist_base:
    dw 1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193
    dw 257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
inf_dist_extra:
    db 0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6
    db 7,7,8,8,9,9,10,10,11,11,12,12,13,13

; RFC 1951 code-length alphabet order (19 entries)
inf_cl_order:
    db 16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15

png_sig_bytes:
    db 0x89,'P','N','G',0x0d,0x0a,0x1a,0x0a

section .bss
alignb 8
img_scratch_ptr:    resq 1
img_scratch_cap:    resq 1
; Inflate bit-reader & output cursor state
inf_src:            resq 1
inf_src_end:        resq 1
inf_dst_start:      resq 1
inf_dst:            resq 1
inf_dst_end:        resq 1
inf_bitbuf:         resq 1
inf_bitcnt:         resd 1
alignb 4
; Canonical Huffman tables (< 1.5 KiB total)
inf_lit_cnt:        resw 16
inf_lit_sym:        resw 288
inf_dist_cnt:       resw 16
inf_dist_sym:       resw 32
inf_cl_cnt:         resw 16
inf_cl_sym:         resw 20
inf_lens:           resb 320
alignb 8

section .text

; void img_set_scratch(rdi=buf, rsi=cap)
img_set_scratch:
    mov [img_scratch_ptr],rdi
    mov [img_scratch_cap],rsi
    ret

; ============================================================================
; img_decode(rdi=in, rsi=len, rdx=out_rgb, rcx=out_cap, r8=out_w, r9=out_h)
; -> eax = 0 on success, -1 on error
; ============================================================================
img_decode:
    cmp rsi,8
    jb .bad
    ; Check BMP ("BM")
    cmp byte [rdi],'B'
    jne .chk_ppm
    cmp byte [rdi+1],'M'
    je img_decode_bmp
.chk_ppm:
    ; Check PPM ("P6")
    cmp byte [rdi],'P'
    jne .chk_png
    cmp byte [rdi+1],'6'
    je img_decode_ppm
.chk_png:
    ; Check 8-byte PNG signature
    mov rax,[rdi]
    cmp rax,[png_sig_bytes]
    je img_decode_png
.bad:
    mov eax,-1
    ret

; ----------------------------------------------------------------------------
; BMP decoder (24-bit BGR and 32-bit BGRA, uncompressed BI_RGB/BI_BITFIELDS,
; bottom-up or top-down)
; ----------------------------------------------------------------------------
img_decode_bmp:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    cmp rsi,54
    jb .fail
    mov eax,[rdi+14]                ; DIB header size
    cmp eax,40
    jb .fail
    mov r10d,[rdi+10]               ; pixel data offset (u32)
    cmp r10,rsi
    jae .fail
    mov eax,[rdi+18]                ; width (i32)
    cmp eax,1
    jl .fail
    cmp eax,IMG_MAX_DIM
    jg .fail
    mov r12d,eax                    ; r12 = W
    mov eax,[rdi+22]                ; height (i32; <0 means top-down)
    xor r14d,r14d                   ; r14 = top_down flag
    test eax,eax
    jz .fail
    jns .h_pos
    neg eax
    mov r14d,1
.h_pos:
    cmp eax,IMG_MAX_DIM
    jg .fail
    mov r13d,eax                    ; r13 = H
    movzx eax,word [rdi+28]         ; bpp
    cmp eax,24
    je .bpp_ok
    cmp eax,32
    jne .fail
.bpp_ok:
    shr eax,3
    mov r15d,eax                    ; r15 = bytes_per_px (3 or 4)
    mov eax,[rdi+30]                ; compression
    test eax,eax
    jz .comp_ok
    cmp eax,3                       ; BI_BITFIELDS (32-bit BGRA)
    jne .fail
    cmp r15d,4
    jne .fail
.comp_ok:
    ; Check output capacity: W * H * 3 <= out_cap (rcx)
    mov rax,r12
    imul rax,r13
    imul rax,rax,3
    cmp rax,rcx
    ja .fail
    ; Row stride in BMP = (W * bytes_per_px + 3) & ~3
    mov rax,r12
    imul rax,r15
    add rax,3
    and rax,-4
    mov rbp,rax                     ; rbp = src_stride
    imul rax,r13
    add rax,r10
    cmp rax,rsi
    ja .fail

    mov [r8],r12d
    mov [r9],r13d
    lea rbx,[rdi+r10]               ; rbx = pixel data base
    xor r10d,r10d                   ; dst y = 0..H-1
.row_lp:
    cmp r10,r13
    jae .ok
    ; Source row index = top_down ? y : (H - 1 - y)
    mov rax,r10
    test r14d,r14d
    jnz .src_y_ok
    mov rax,r13
    dec rax
    sub rax,r10
.src_y_ok:
    imul rax,rbp
    lea r11,[rbx+rax]               ; r11 = src row ptr
    xor ecx,ecx                     ; x = 0..W-1
.col_lp:
    cmp rcx,r12
    jae .row_next
    mov al,[r11+2]                  ; R
    mov [rdx],al
    mov al,[r11+1]                  ; G
    mov [rdx+1],al
    mov al,[r11]                    ; B
    mov [rdx+2],al
    add r11,r15
    add rdx,3
    inc rcx
    jmp .col_lp
.row_next:
    inc r10
    jmp .row_lp
.ok:
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.fail:
    mov eax,-1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; PPM (P6 binary RGB) decoder
; ----------------------------------------------------------------------------
; Helper: skip ASCII whitespace & '#' comments; r10=cur, r11=end -> r10 updated
ppm_skip_ws:
.lp:
    cmp r10,r11
    jae .done
    movzx eax,byte [r10]
    cmp al,'#'
    je .cmt
    cmp al,' '
    je .adv
    cmp al,9
    jb .done
    cmp al,13
    ja .done
.adv:
    inc r10
    jmp .lp
.cmt:
    inc r10
    cmp r10,r11
    jae .done
    cmp byte [r10],10
    jne .cmt
    inc r10
    jmp .lp
.done:
    ret

; Helper: parse positive decimal u32 from r10..r11 -> eax=val (or -1 on error)
ppm_parse_u32:
    call ppm_skip_ws
    cmp r10,r11
    jae .bad
    movzx eax,byte [r10]
    sub eax,'0'
    cmp eax,9
    ja .bad
    xor edx,edx
.lp:
    cmp r10,r11
    jae .ok
    movzx ecx,byte [r10]
    sub ecx,'0'
    cmp ecx,9
    ja .ok
    imul edx,edx,10
    add edx,ecx
    cmp edx,65536
    ja .bad
    inc r10
    jmp .lp
.ok:
    mov eax,edx
    ret
.bad:
    mov eax,-1
    ret

img_decode_ppm:
    push r12
    push r13
    push r14
    push r15
    mov r14,rdx                     ; out_rgb
    mov r15,rcx                     ; out_cap
    lea r10,[rdi+2]                 ; after "P6"
    lea r11,[rdi+rsi]               ; end
    call ppm_parse_u32
    cmp eax,1
    jl .fail
    cmp eax,IMG_MAX_DIM
    jg .fail
    mov r12d,eax                    ; W
    call ppm_parse_u32
    cmp eax,1
    jl .fail
    cmp eax,IMG_MAX_DIM
    jg .fail
    mov r13d,eax                    ; H
    call ppm_parse_u32
    cmp eax,255
    jne .fail
    ; Single whitespace byte separates header from binary pixel data
    cmp r10,r11
    jae .fail
    inc r10
    mov rax,r12
    imul rax,r13
    imul rax,rax,3
    cmp rax,r15
    ja .fail
    mov rdi,r11
    sub rdi,r10
    cmp rdi,rax
    jb .fail
    mov [r8],r12d
    mov [r9],r13d
    mov rdi,r14
    mov rsi,r10
    mov rcx,rax
    cld
    rep movsb
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    ret
.fail:
    mov eax,-1
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; ----------------------------------------------------------------------------
; RFC 1951 Inflate helpers (canonical Huffman, zero dynamic allocation)
; ----------------------------------------------------------------------------
; Read ecx bits (0..16) from inf_src..inf_src_end -> eax (or -1 on EOF).
; Preserves rbx, rbp, r12..r15, rdi, rsi, r8..r11.
inf_get_bits:
    push rdx
.fill:
    cmp [inf_bitcnt],ecx
    jae .have
    mov rdx,[inf_src]
    cmp rdx,[inf_src_end]
    jae .eof
    movzx eax,byte [rdx]
    inc rdx
    mov [inf_src],rdx
    push rcx
    mov ecx,[inf_bitcnt]
    shl rax,cl
    or [inf_bitbuf],rax
    add dword [inf_bitcnt],8
    pop rcx
    jmp .fill
.have:
    mov rax,[inf_bitbuf]
    mov edx,1
    shl edx,cl
    dec edx
    and eax,edx
    shr qword [inf_bitbuf],cl
    sub [inf_bitcnt],ecx
    pop rdx
    ret
.eof:
    mov eax,-1
    pop rdx
    ret

; Build canonical Huffman table:
; rdi=lengths_u8, esi=n_syms, rdx=counts_u16_16, rcx=syms_u16 -> eax=0/-1
inf_build_tree:
    push rbx
    push rbp
    push r12
    sub rsp,32                      ; offs[16] (u16)
    ; Zero counts[0..15]
    xor eax,eax
    mov r8d,16
.z:
    mov word [rdx+r8*2-2],0
    dec r8d
    jnz .z
    ; Count code lengths
    xor r8d,r8d
.c:
    cmp r8d,esi
    jae .offs
    movzx eax,byte [rdi+r8]
    cmp eax,15
    ja .bad
    inc word [rdx+rax*2]
    inc r8d
    jmp .c
.offs:
    mov word [rsp+2],0              ; offs[1] = 0
    mov r8d,1
.o:
    cmp r8d,15
    jae .fill
    movzx eax,word [rsp+r8*2]
    add ax,[rdx+r8*2]
    mov [rsp+r8*2+2],ax
    inc r8d
    jmp .o
.fill:
    xor r8d,r8d
.f:
    cmp r8d,esi
    jae .ok
    movzx eax,byte [rdi+r8]
    test eax,eax
    jz .f_next
    movzx ebx,word [rsp+rax*2]
    mov [rcx+rbx*2],r8w
    inc ebx
    mov [rsp+rax*2],bx
.f_next:
    inc r8d
    jmp .f
.ok:
    xor eax,eax
    add rsp,32
    pop r12
    pop rbp
    pop rbx
    ret
.bad:
    mov eax,-1
    add rsp,32
    pop r12
    pop rbp
    pop rbx
    ret

; Decode 1 canonical Huffman symbol: rdi=counts_u16_16, rsi=syms_u16 -> eax=sym or -1
inf_decode_sym:
    push rbx
    push r12
    push r13
    push r14
    xor ebx,ebx                     ; code = 0
    xor r12d,r12d                   ; first = 0
    xor r13d,r13d                   ; index = 0
    mov r14d,1                      ; len = 1..15
.lp:
    mov ecx,1
    call inf_get_bits
    test eax,eax
    js .bad
    or ebx,eax                      ; code |= bit
    movzx eax,word [rdi+r14*2]      ; count = counts[len]
    lea edx,[r12d+eax]              ; first + count
    cmp ebx,edx
    jb .found
    add r13d,eax                    ; index += count
    shl edx,1                       ; first = (first + count) << 1
    mov r12d,edx
    shl ebx,1                       ; code <<= 1
    inc r14d
    cmp r14d,15
    jbe .lp
.bad:
    mov eax,-1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.found:
    sub ebx,r12d
    add ebx,r13d
    movzx eax,word [rsi+rbx*2]
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Inflate a zlib stream: rdi=src, rsi=src_len, rdx=dst, rcx=dst_cap -> rax=out_len or -1
inf_zlib_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx                     ; dst
    mov r13,rcx                     ; dst_cap
    cmp rsi,6
    jb .fail
    movzx eax,byte [rdi]            ; CMF
    movzx ecx,byte [rdi+1]          ; FLG
    mov edx,eax
    and edx,0x0f
    cmp edx,8
    jne .fail
    shl eax,8
    or eax,ecx
    xor edx,edx
    mov r8d,31
    div r8d
    test edx,edx
    jnz .fail
    test cl,0x20
    jnz .fail

    lea rax,[rdi+2]
    mov [inf_src],rax
    lea rax,[rdi+rsi]
    mov [inf_src_end],rax
    mov [inf_dst_start],r12
    mov [inf_dst],r12
    lea rax,[r12+r13]
    mov [inf_dst_end],rax
    mov qword [inf_bitbuf],0
    mov dword [inf_bitcnt],0

.blk_lp:
    mov ecx,1
    call inf_get_bits
    test eax,eax
    js .fail
    mov r15d,eax                    ; BFINAL
    mov ecx,2
    call inf_get_bits
    test eax,eax
    js .fail
    cmp eax,0
    je .blk_stored
    cmp eax,1
    je .blk_fixed
    cmp eax,2
    je .blk_dynamic
    jmp .fail

.blk_stored:
    ; Discard remaining bits in current byte
    mov eax,[inf_bitcnt]
    and eax,7
    mov ecx,eax
    call inf_get_bits
    ; Read LEN and NLEN (16 bits each via inf_get_bits to drain bitbuf cleanly)
    mov ecx,16
    call inf_get_bits
    test eax,eax
    js .fail
    mov r12d,eax                    ; LEN
    mov ecx,16
    call inf_get_bits
    test eax,eax
    js .fail
    xor eax,0xffff
    cmp eax,r12d
    jne .fail
    ; Copy LEN bytes
.st_cp:
    test r12d,r12d
    jz .blk_next
    mov ecx,8
    call inf_get_bits
    test eax,eax
    js .fail
    mov rdi,[inf_dst]
    cmp rdi,[inf_dst_end]
    jae .fail
    mov [rdi],al
    inc qword [inf_dst]
    dec r12d
    jmp .st_cp

.blk_fixed:
    ; Build fixed Huffman lengths: 0..143=8, 144..255=9, 256..279=7, 280..287=8
    lea rdi,[inf_lens]
    mov ecx,144
    mov al,8
    cld
    rep stosb
    mov ecx,112
    mov al,9
    rep stosb
    mov ecx,24
    mov al,7
    rep stosb
    mov ecx,8
    mov al,8
    rep stosb
    lea rdi,[inf_lens]
    mov esi,288
    lea rdx,[inf_lit_cnt]
    lea rcx,[inf_lit_sym]
    call inf_build_tree
    test eax,eax
    js .fail
    lea rdi,[inf_lens]
    mov ecx,32
    mov al,5
    rep stosb
    lea rdi,[inf_lens]
    mov esi,32
    lea rdx,[inf_dist_cnt]
    lea rcx,[inf_dist_sym]
    call inf_build_tree
    test eax,eax
    js .fail
    jmp .huff_loop

.blk_dynamic:
    mov ecx,5
    call inf_get_bits
    test eax,eax
    js .fail
    lea r12d,[eax+257]              ; HLIT (257..286)
    cmp r12d,286
    ja .fail
    mov ecx,5
    call inf_get_bits
    test eax,eax
    js .fail
    lea r13d,[eax+1]                ; HDIST (1..32)
    cmp r13d,32
    ja .fail
    mov ecx,4
    call inf_get_bits
    test eax,eax
    js .fail
    lea r14d,[eax+4]                ; HCLEN (4..19)
    ; Zero 19 code-length lengths in inf_lens[0..18]
    lea rdi,[inf_lens]
    xor eax,eax
    mov ecx,19
    cld
    rep stosb
    xor ebx,ebx
.cl_rd:
    cmp ebx,r14d
    jae .cl_build
    mov ecx,3
    call inf_get_bits
    test eax,eax
    js .fail
    lea rdx,[inf_cl_order]
    movzx edx,byte [rdx+rbx]
    lea r8,[inf_lens]
    mov [r8+rdx],al
    inc ebx
    jmp .cl_rd
.cl_build:
    lea rdi,[inf_lens]
    mov esi,19
    lea rdx,[inf_cl_cnt]
    lea rcx,[inf_cl_sym]
    call inf_build_tree
    test eax,eax
    js .fail
    ; Decode HLIT + HDIST lengths into inf_lens[0..HLIT+HDIST-1]
    lea ebp,[r12d+r13d]             ; total_lens
    xor ebx,ebx                     ; i = 0
.ld_lp:
    cmp ebx,ebp
    jae .ld_done
    lea rdi,[inf_cl_cnt]
    lea rsi,[inf_cl_sym]
    call inf_decode_sym
    test eax,eax
    js .fail
    cmp eax,16
    jb .ld_lit
    je .ld_rep_prev
    cmp eax,17
    je .ld_rep_z3
    ; sym == 18: 7 extra bits -> repeat 0 (11..138 times)
    mov ecx,7
    call inf_get_bits
    test eax,eax
    js .fail
    lea ecx,[eax+11]
    xor eax,eax
    jmp .ld_fill
.ld_rep_z3:
    mov ecx,3
    call inf_get_bits
    test eax,eax
    js .fail
    lea ecx,[eax+3]
    xor eax,eax
    jmp .ld_fill
.ld_rep_prev:
    test ebx,ebx
    jz .fail
    mov ecx,2
    call inf_get_bits
    test eax,eax
    js .fail
    lea ecx,[eax+3]
    lea r8,[inf_lens]
    movzx eax,byte [r8+rbx-1]
.ld_fill:
    lea edx,[ebx+ecx]
    cmp edx,ebp
    ja .fail
    lea r8,[inf_lens]
.ld_flp:
    mov [r8+rbx],al
    inc ebx
    dec ecx
    jnz .ld_flp
    jmp .ld_lp
.ld_lit:
    lea r8,[inf_lens]
    mov [r8+rbx],al
    inc ebx
    jmp .ld_lp
.ld_done:
    lea rdi,[inf_lens]
    mov esi,r12d
    lea rdx,[inf_lit_cnt]
    lea rcx,[inf_lit_sym]
    call inf_build_tree
    test eax,eax
    js .fail
    lea rdi,[inf_lens]
    add rdi,r12
    mov esi,r13d
    lea rdx,[inf_dist_cnt]
    lea rcx,[inf_dist_sym]
    call inf_build_tree
    test eax,eax
    js .fail

.huff_loop:
    lea rdi,[inf_lit_cnt]
    lea rsi,[inf_lit_sym]
    call inf_decode_sym
    test eax,eax
    js .fail
    cmp eax,256
    je .blk_next
    ja .huff_match
    ; Literal byte
    mov rdi,[inf_dst]
    cmp rdi,[inf_dst_end]
    jae .fail
    mov [rdi],al
    inc qword [inf_dst]
    jmp .huff_loop
.huff_match:
    sub eax,257
    cmp eax,28
    ja .fail
    lea rdx,[inf_len_base]
    movzx r12d,word [rdx+rax*2]     ; base length
    lea rdx,[inf_len_extra]
    movzx ecx,byte [rdx+rax]
    test ecx,ecx
    jz .got_len
    call inf_get_bits
    test eax,eax
    js .fail
    add r12d,eax
.got_len:
    lea rdi,[inf_dist_cnt]
    lea rsi,[inf_dist_sym]
    call inf_decode_sym
    test eax,eax
    js .fail
    cmp eax,29
    ja .fail
    lea rdx,[inf_dist_base]
    movzx r13d,word [rdx+rax*2]     ; base dist
    lea rdx,[inf_dist_extra]
    movzx ecx,byte [rdx+rax]
    test ecx,ecx
    jz .got_dist
    call inf_get_bits
    test eax,eax
    js .fail
    add r13d,eax
.got_dist:
    ; Validate distance & output capacity
    mov rdi,[inf_dst]
    mov rax,rdi
    sub rax,[inf_dst_start]
    cmp rax,r13
    jb .fail
    lea rax,[rdi+r12]
    cmp rax,[inf_dst_end]
    ja .fail
    ; Byte-by-byte LZ77 copy (handles overlapping dist < len!)
    mov rsi,rdi
    sub rsi,r13
.lz_cp:
    mov al,[rsi]
    mov [rdi],al
    inc rsi
    inc rdi
    dec r12d
    jnz .lz_cp
    mov [inf_dst],rdi
    jmp .huff_loop

.blk_next:
    test r15d,r15d
    jz .blk_lp
    mov rax,[inf_dst]
    sub rax,[inf_dst_start]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.fail:
    mov rax,-1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; PNG decoder (8-bit non-interlaced Gray/RGB/GA/RGBA, all 5 scanline filters)
; ----------------------------------------------------------------------------
img_decode_png:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    ; Stack locals:
    ; [rsp+0]  = out_rgb
    ; [rsp+8]  = out_cap
    ; [rsp+16] = out_w_ptr
    ; [rsp+24] = out_h_ptr
    ; [rsp+32] = W (u32), [rsp+36] = H (u32)
    ; [rsp+40] = color_type (u32), [rsp+44] = bpp (u32: 1,2,3,4)
    ; [rsp+48] = idat_buf, [rsp+56] = idat_len
    mov [rsp+0],rdx
    mov [rsp+8],rcx
    mov [rsp+16],r8
    mov [rsp+24],r9
    mov dword [rsp+32],0
    mov dword [rsp+36],0

    ; Need scratch buffer (first half = IDAT concat, second half = inflated scanlines)
    mov r14,[img_scratch_ptr]
    mov r15,[img_scratch_cap]
    test r14,r14
    jz .fail
    cmp r15,65536
    jb .fail
    mov [rsp+48],r14                ; idat_buf = scratch[0 .. cap/2)
    mov qword [rsp+56],0            ; idat_len = 0
    shr r15,1                       ; r15 = half_cap

    lea r12,[rdi+8]                 ; chunk cursor after 8B signature
    lea r13,[rdi+rsi]               ; input end
.chunk_lp:
    mov rax,r13
    sub rax,r12
    cmp rax,12
    jb .chunks_done
    mov ebx,[r12]
    bswap ebx                       ; chunk data len (u32)
    mov eax,[r12+4]                 ; chunk type (little-endian 4CC)
    add r12,8
    mov rdx,r13
    sub rdx,r12
    lea rcx,[rbx+4]                 ; data + 4B CRC
    cmp rdx,rcx
    jb .fail

    cmp eax,0x52444849              ; "IHDR"
    je .do_ihdr
    cmp eax,0x54414449              ; "IDAT"
    je .do_idat
    cmp eax,0x444e4549              ; "IEND"
    je .chunks_done
    jmp .chunk_next

.do_ihdr:
    cmp ebx,13
    jne .fail
    mov eax,[r12]
    bswap eax
    cmp eax,1
    jb .fail
    cmp eax,IMG_MAX_DIM
    ja .fail
    mov [rsp+32],eax                ; W
    mov eax,[r12+4]
    bswap eax
    cmp eax,1
    jb .fail
    cmp eax,IMG_MAX_DIM
    ja .fail
    mov [rsp+36],eax                ; H
    cmp byte [r12+8],8              ; bit depth == 8
    jne .fail
    cmp byte [r12+10],0             ; compression == 0
    jne .fail
    cmp byte [r12+11],0             ; filter == 0
    jne .fail
    cmp byte [r12+12],0             ; interlace == 0
    jne .fail
    movzx eax,byte [r12+9]          ; color_type
    mov [rsp+40],eax
    mov ecx,1
    cmp eax,0
    je .bpp_set
    mov ecx,3
    cmp eax,2
    je .bpp_set
    mov ecx,2
    cmp eax,4
    je .bpp_set
    mov ecx,4
    cmp eax,6
    jne .fail
.bpp_set:
    mov [rsp+44],ecx
    jmp .chunk_next

.do_idat:
    mov rax,[rsp+56]
    lea rcx,[rax+rbx]
    cmp rcx,r15                     ; must fit in first half of scratch
    ja .fail
    mov rdi,[rsp+48]
    add rdi,rax
    mov rsi,r12
    mov rcx,rbx
    cld
    rep movsb
    add [rsp+56],rbx

.chunk_next:
    add r12,rbx
    add r12,4                       ; skip CRC
    jmp .chunk_lp

.chunks_done:
    mov eax,[rsp+32]
    mov ecx,[rsp+36]
    test eax,eax
    jz .fail
    test ecx,ecx
    jz .fail
    cmp qword [rsp+56],6
    jb .fail
    ; Check output RGB capacity
    mov rdx,rax
    imul rdx,rcx
    imul rdx,rdx,3
    cmp rdx,[rsp+8]
    ja .fail
    ; Expected inflated length = H * (1 + W * bpp)
    mov r12d,[rsp+44]               ; bpp
    imul eax,r12d                   ; row_bytes = W * bpp
    mov r13d,eax                    ; r13 = row_bytes
    inc eax                         ; 1 + row_bytes
    imul rax,rcx                    ; expected_inflated
    cmp rax,r15                     ; must fit in second half of scratch
    ja .fail
    mov rbp,rax                     ; rbp = expected_inflated

    ; Inflate IDAT into second half of scratch (idat_buf + half_cap)
    mov rdi,[rsp+48]
    mov rsi,[rsp+56]
    lea rdx,[rdi+r15]
    mov rcx,r15
    call inf_zlib_run
    cmp rax,rbp
    jb .fail

    ; Unfilter scanlines in-place inside second half of scratch and write RGB to out_rgb
    mov rsi,[rsp+48]
    add rsi,r15                     ; rsi = scanline cursor
    xor r14d,r14d                   ; prev_row ptr (0 on y=0)
    mov rdi,[rsp+0]                 ; rdi = out_rgb cursor
    xor r15d,r15d                   ; y = 0..H-1
.uf_row:
    cmp r15d,[rsp+36]
    jae .png_ok
    movzx ebx,byte [rsi]            ; filter type (0..4)
    inc rsi                         ; rsi = cur_row[0..row_bytes-1]
    cmp ebx,4
    ja .fail
    xor ecx,ecx                     ; i = 0..row_bytes-1
.uf_byte:
    cmp ecx,r13d
    jae .uf_convert
    movzx eax,byte [rsi+rcx]        ; raw byte
    test ebx,ebx
    jz .uf_store
    ; a = (i >= bpp) ? cur[i - bpp] : 0
    xor r8d,r8d
    cmp ecx,r12d
    jb .uf_no_a
    mov rdx,rcx
    sub rdx,r12
    movzx r8d,byte [rsi+rdx]
.uf_no_a:
    ; b = (prev_row != 0) ? prev[i] : 0
    xor r9d,r9d
    test r14,r14
    jz .uf_no_b
    movzx r9d,byte [r14+rcx]
.uf_no_b:
    cmp ebx,1
    je .uf_sub
    cmp ebx,2
    je .uf_up
    cmp ebx,3
    je .uf_avg
    ; Filter 4: Paeth(a, b, c)
    xor r10d,r10d                   ; c
    test r14,r14
    jz .uf_paeth
    cmp ecx,r12d
    jb .uf_paeth
    mov rdx,rcx
    sub rdx,r12
    movzx r10d,byte [r14+rdx]
.uf_paeth:
    ; p = a + b - c; pa = |p-a| = |b-c|; pb = |p-b| = |a-c|; pc = |p-c| = |a+b-2c|
    push rax
    mov eax,r9d
    sub eax,r10d
    mov edx,eax
    sar edx,31
    xor eax,edx
    sub eax,edx                     ; eax = pa = |b - c|
    mov r11d,r8d
    sub r11d,r10d
    mov edx,r11d
    sar edx,31
    xor r11d,edx
    sub r11d,edx                    ; r11d = pb = |a - c|
    lea edx,[r8d+r9d]
    sub edx,r10d
    sub edx,r10d                    ; a + b - 2c
    push rcx
    mov ecx,edx
    sar ecx,31
    xor edx,ecx
    sub edx,ecx                     ; edx = pc = |a + b - 2c|
    pop rcx
    cmp eax,r11d
    jg .p_not_a
    cmp eax,edx
    jg .p_not_a
    mov r10d,r8d                    ; pick a
    jmp .p_done
.p_not_a:
    cmp r11d,edx
    jg .p_done                      ; pick c (already in r10d)
    mov r10d,r9d                    ; pick b
.p_done:
    pop rax
    add eax,r10d
    jmp .uf_store
.uf_sub:
    add eax,r8d
    jmp .uf_store
.uf_up:
    add eax,r9d
    jmp .uf_store
.uf_avg:
    add r8d,r9d
    shr r8d,1
    add eax,r8d
.uf_store:
    mov [rsi+rcx],al
    inc ecx
    jmp .uf_byte

.uf_convert:
    ; Convert unfiltered row rsi[0..row_bytes-1] -> packed RGB at rdi
    mov eax,[rsp+40]                ; color_type
    mov ecx,[rsp+32]                ; W
    mov rdx,rsi
    cmp eax,2
    je .cv_rgb
    cmp eax,6
    je .cv_rgba
    cmp eax,0
    je .cv_gray
.cv_ga:
    mov al,[rdx]
    mov [rdi],al
    mov [rdi+1],al
    mov [rdi+2],al
    add rdx,2
    add rdi,3
    dec ecx
    jnz .cv_ga
    jmp .uf_next
.cv_gray:
    mov al,[rdx]
    mov [rdi],al
    mov [rdi+1],al
    mov [rdi+2],al
    inc rdx
    add rdi,3
    dec ecx
    jnz .cv_gray
    jmp .uf_next
.cv_rgb:
    mov al,[rdx]
    mov [rdi],al
    mov al,[rdx+1]
    mov [rdi+1],al
    mov al,[rdx+2]
    mov [rdi+2],al
    add rdx,3
    add rdi,3
    dec ecx
    jnz .cv_rgb
    jmp .uf_next
.cv_rgba:
    mov al,[rdx]
    mov [rdi],al
    mov al,[rdx+1]
    mov [rdi+1],al
    mov al,[rdx+2]
    mov [rdi+2],al
    add rdx,4
    add rdi,3
    dec ecx
    jnz .cv_rgba

.uf_next:
    mov r14,rsi                     ; prev_row = cur_row
    add rsi,r13                     ; advance to next scanline filter byte
    inc r15d
    jmp .uf_row

.png_ok:
    mov rax,[rsp+16]
    mov ecx,[rsp+32]
    mov [rax],ecx
    mov rax,[rsp+24]
    mov ecx,[rsp+36]
    mov [rax],ecx
    xor eax,eax
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.fail:
    mov eax,-1
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; img_resize_bilinear(rdi=src_rgb, esi=sw, edx=sh, rcx=dst_rgb, r8d=dw, r9d=dh)
; Align-corners=False bilinear resize on packed RGB uint8 images.
; ============================================================================
img_resize_bilinear:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    ; [rsp+0]  = src_rgb
    ; [rsp+8]  = sw (u32), [rsp+12] = sh (u32)
    ; [rsp+16] = dw (u32), [rsp+20] = dh (u32)
    ; [rsp+24] = scale_x (f32), [rsp+28] = scale_y (f32)
    ; [rsp+32] = max_sx (f32),  [rsp+36] = max_sy (f32)
    ; [rsp+40] = src_stride (u64 = sw * 3)
    mov [rsp+0],rdi
    mov [rsp+8],esi
    mov [rsp+12],edx
    mov [rsp+16],r8d
    mov [rsp+20],r9d
    mov eax,esi
    imul eax,eax,3
    mov [rsp+40],rax

    cvtsi2ss xmm0,esi
    cvtsi2ss xmm1,r8d
    divss xmm0,xmm1
    movss [rsp+24],xmm0             ; scale_x = sw / dw
    cvtsi2ss xmm0,edx
    cvtsi2ss xmm1,r9d
    divss xmm0,xmm1
    movss [rsp+28],xmm0             ; scale_y = sh / dh

    lea eax,[esi-1]
    cvtsi2ss xmm0,eax
    movss [rsp+32],xmm0             ; max_sx = sw - 1
    lea eax,[edx-1]
    cvtsi2ss xmm0,eax
    movss [rsp+36],xmm0             ; max_sy = sh - 1

    mov r12,rcx                     ; dst ptr
    xor r13d,r13d                   ; dy = 0..dh-1
.y_lp:
    cmp r13d,[rsp+20]
    jae .done
    ; sy = clamp((dy + 0.5) * scale_y - 0.5, 0, sh - 1)
    cvtsi2ss xmm0,r13d
    addss xmm0,[img_f_half]
    mulss xmm0,[rsp+28]
    subss xmm0,[img_f_half]
    xorps xmm1,xmm1
    maxss xmm0,xmm1
    minss xmm0,[rsp+36]
    cvttss2si eax,xmm0              ; y0 = floor(sy) (since sy >= 0)
    cvtsi2ss xmm1,eax
    subss xmm0,xmm1                 ; xmm0 = wy
    movss xmm2,[img_f_one]
    subss xmm2,xmm0                 ; xmm2 = 1 - wy
    lea edx,[eax+1]
    mov ecx,[rsp+12]
    dec ecx
    cmp edx,ecx
    cmova edx,ecx                   ; y1 = min(y0 + 1, sh - 1)
    imul rax,[rsp+40]
    add rax,[rsp+0]
    mov r14,rax                     ; r14 = row y0 ptr
    imul rdx,[rsp+40]
    add rdx,[rsp+0]
    mov r15,rdx                     ; r15 = row y1 ptr

    xor ebx,ebx                     ; dx = 0..dw-1
.x_lp:
    cmp ebx,[rsp+16]
    jae .y_next
    ; sx = clamp((dx + 0.5) * scale_x - 0.5, 0, sw - 1)
    cvtsi2ss xmm3,ebx
    addss xmm3,[img_f_half]
    mulss xmm3,[rsp+24]
    subss xmm3,[img_f_half]
    xorps xmm4,xmm4
    maxss xmm3,xmm4
    minss xmm3,[rsp+32]
    cvttss2si eax,xmm3              ; x0
    cvtsi2ss xmm4,eax
    subss xmm3,xmm4                 ; xmm3 = wx
    movss xmm4,[img_f_one]
    subss xmm4,xmm3                 ; xmm4 = 1 - wx
    lea edx,[eax+1]
    mov ecx,[rsp+8]
    dec ecx
    cmp edx,ecx
    cmova edx,ecx                   ; x1
    imul eax,eax,3
    imul edx,edx,3

    ; Weights: w00=(1-wy)*(1-wx), w01=(1-wy)*wx, w10=wy*(1-wx), w11=wy*wx
    movaps xmm5,xmm2
    mulss xmm5,xmm4                 ; w00
    movaps xmm6,xmm2
    mulss xmm6,xmm3                 ; w01
    movaps xmm7,xmm0
    mulss xmm7,xmm4                 ; w10
    movaps xmm8,xmm0
    mulss xmm8,xmm3                 ; w11

    lea r8,[r14+rax]
    lea r9,[r14+rdx]
    lea r10,[r15+rax]
    lea r11,[r15+rdx]

    xor ebp,ebp                     ; ch = 0, 1, 2
.ch_lp:
    movzx ecx,byte [r8+rbp]
    cvtsi2ss xmm9,ecx
    mulss xmm9,xmm5
    movzx ecx,byte [r9+rbp]
    cvtsi2ss xmm10,ecx
    mulss xmm10,xmm6
    addss xmm9,xmm10
    movzx ecx,byte [r10+rbp]
    cvtsi2ss xmm10,ecx
    mulss xmm10,xmm7
    addss xmm9,xmm10
    movzx ecx,byte [r11+rbp]
    cvtsi2ss xmm10,ecx
    mulss xmm10,xmm8
    addss xmm9,xmm10
    cvtss2si ecx,xmm9               ; round to nearest
    test ecx,ecx
    jns .c_nonneg
    xor ecx,ecx
.c_nonneg:
    cmp ecx,255
    jle .c_ok
    mov ecx,255
.c_ok:
    mov [r12+rbp],cl
    inc ebp
    cmp ebp,3
    jb .ch_lp

    add r12,3
    inc ebx
    jmp .x_lp
.y_next:
    inc r13d
    jmp .y_lp
.done:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; img_extract_patches(rdi=rgb, esi=w, edx=h, rcx=out_f32, r8=params_ptr)
; params: +0=patch_size(u32), +4=k_pad(u32), +8=merge_size(u32), +12=flags(u32),
;         +16=mean[3](f32), +28=std[3](f32)
; Extracts normalized CHW patches (in 2x2 spatial-merge order when merge_size=2)
; and zero-pads each patch row to k_pad floats.
; ============================================================================
img_extract_patches:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,96
    ; [rsp+0]  = rgb
    ; [rsp+8]  = w (u32), [rsp+12] = h (u32)
    ; [rsp+16] = P (u32), [rsp+20] = k_pad (u32), [rsp+24] = M (u32)
    ; [rsp+28] = grid_bx (u32), [rsp+32] = grid_by (u32)
    ; [rsp+36] = scale[3] (12B), [rsp+48] = bias[3] (12B)
    ; [rsp+64] = row_stride (u64 = w * 3)
    ; [rsp+72] = by, [rsp+76] = bx, [rsp+80] = dy, [rsp+84] = dx
    mov [rsp+0],rdi
    mov [rsp+8],esi
    mov [rsp+12],edx
    mov r12,rcx                     ; r12 = out_f32 cursor
    mov eax,[r8+0]                  ; P
    mov [rsp+16],eax
    mov eax,[r8+4]                  ; k_pad
    mov [rsp+20],eax
    mov eax,[r8+8]                  ; M (merge_size, 1 or 2)
    test eax,eax
    jnz .m_ok
    mov eax,1
.m_ok:
    mov [rsp+24],eax
    mov r9d,[rsp+16]
    imul r9d,eax                    ; block_px = P * M
    mov eax,esi
    xor edx,edx
    div r9d
    mov [rsp+28],eax                ; grid_bx = W / (P*M)
    mov eax,[rsp+12]
    xor edx,edx
    div r9d
    mov [rsp+32],eax                ; grid_by = H / (P*M)
    mov eax,esi
    imul eax,eax,3
    mov [rsp+64],rax                ; row_stride

    ; Precompute scale[c] = 1/(255*std[c]), bias[c] = -mean[c]/std[c]
    xor r10d,r10d
.sc_lp:
    movss xmm0,[img_f_one]
    movss xmm1,[r8+28+r10*4]        ; std[c]
    mulss xmm1,[img_f_255]
    divss xmm0,xmm1
    movss [rsp+36+r10*4],xmm0       ; scale[c]
    movss xmm0,[r8+16+r10*4]        ; mean[c]
    divss xmm0,[r8+28+r10*4]
    xorps xmm1,xmm1
    subss xmm1,xmm0
    movss [rsp+48+r10*4],xmm1       ; bias[c]
    inc r10d
    cmp r10d,3
    jb .sc_lp

    mov dword [rsp+72],0            ; by = 0
.by_lp:
    mov eax,[rsp+72]
    cmp eax,[rsp+32]
    jae .done
    mov dword [rsp+76],0            ; bx = 0
.bx_lp:
    mov eax,[rsp+76]
    cmp eax,[rsp+28]
    jae .by_next
    mov dword [rsp+80],0            ; dy = 0
.dy_lp:
    mov eax,[rsp+80]
    cmp eax,[rsp+24]
    jae .bx_next
    mov dword [rsp+84],0            ; dx = 0
.dx_lp:
    mov eax,[rsp+84]
    cmp eax,[rsp+24]
    jae .dy_next

    ; Patch pixel origin: y0 = (by*M + dy)*P, x0 = (bx*M + dx)*P
    mov eax,[rsp+72]
    imul eax,[rsp+24]
    add eax,[rsp+80]
    imul eax,[rsp+16]               ; y0
    mov r13,rax
    imul r13,[rsp+64]               ; y0 * row_stride
    mov eax,[rsp+76]
    imul eax,[rsp+24]
    add eax,[rsp+84]
    imul eax,[rsp+16]               ; x0
    imul eax,eax,3
    add r13,rax
    add r13,[rsp+0]                 ; r13 = top-left pixel ptr of patch

    ; Emit CHW: c=0..2, py=0..P-1, px=0..P-1
    mov r14,r12                     ; r14 = patch float cursor
    xor ebx,ebx                     ; c = 0..2
.c_lp:
    movss xmm2,[rsp+36+rbx*4]       ; scale[c]
    movss xmm3,[rsp+48+rbx*4]       ; bias[c]
    mov r15,r13                     ; row ptr
    mov r10d,[rsp+16]               ; py count = P
.py_lp:
    lea rsi,[r15+rbx]               ; pixel channel ptr
    mov r11d,[rsp+16]               ; px count = P
.px_lp:
    movzx eax,byte [rsi]
    cvtsi2ss xmm0,eax
    mulss xmm0,xmm2
    addss xmm0,xmm3
    movss [r14],xmm0
    add r14,4
    add rsi,3
    dec r11d
    jnz .px_lp
    add r15,[rsp+64]
    dec r10d
    jnz .py_lp
    inc ebx
    cmp ebx,3
    jb .c_lp

    ; Zero-pad remaining floats up to k_pad
    mov eax,[rsp+20]                ; k_pad
    shl rax,2
    add r12,rax                     ; r12 = next patch start
.pad_lp:
    cmp r14,r12
    jae .dx_next
    mov dword [r14],0
    add r14,4
    jmp .pad_lp

.dx_next:
    inc dword [rsp+84]
    jmp .dx_lp
.dy_next:
    inc dword [rsp+80]
    jmp .dy_lp
.bx_next:
    inc dword [rsp+76]
    jmp .bx_lp
.by_next:
    inc dword [rsp+72]
    jmp .by_lp

.done:
    add rsp,96
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
