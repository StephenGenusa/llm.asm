; ============================================================================
; os/shot_store.inc - Incremental framebuffer BMP screenshots to USB FAT32
;
; Saves the live UEFI GOP framebuffer as top-down 32-bit BI_RGB BMP files in
; /SHOTS/SHOT0001.BMP, SHOT0002.BMP, ... without overwriting existing files
; (even across reboots). Streams through a 4 KiB chunk buffer via
; fat_write_stream so zero multi-MiB BSS is required.
;
; All routines follow SysV ABI and are 100% PIC-safe.
; Every call restores the FAT driver directory to root before returning.
;
;   shot_save_next() -> eax = FAT_OK | FAT_E_* | SHOT_E_*
;       On success, [shot_store_fname] holds the 8.3 filename ("SHOT0001.BMP").
;   shot_err_text(eax = err) -> rsi = NUL-terminated error string
; ============================================================================

%define SHOT_E_NOFB             20
%define SHOT_E_FULL             21
%define SHOT_CHUNK_SECS         8       ; 4096 bytes per USB MSC write

; ----------------------------------------------------------------------------
; shot_save_next() -> eax = FAT_OK | FAT_E_* | SHOT_E_*
; ----------------------------------------------------------------------------
shot_save_next:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    ; 1. Validate framebuffer geometry & pixel format
    cmp qword [fb],0
    je .no_fb
    mov r12d,[width]
    mov r13d,[height]
    test r12d,r12d
    jz .no_fb
    test r13d,r13d
    jz .no_fb
    cmp r12d,16384
    ja .no_fb
    cmp r13d,16384
    ja .no_fb
    mov r14d,[stride]
    cmp r14d,r12d
    jb .no_fb
    mov rax,r14
    imul rax,r13
    shl rax,2                           ; stride * height * 4
    cmp qword [fb_size],0
    je .fb_sz_ok
    cmp rax,[fb_size]
    ja .no_fb
.fb_sz_ok:
    mov eax,[pixel_format]
    cmp eax,2
    ja .no_fb
    ; Classify pixel format into fast path: 1=direct BGRX, 0=RGBX, 2=BitMask
    cmp eax,2
    jne .fmt_set
    cmp dword [masks],0x00ff0000
    jne .fmt_set
    cmp dword [masks+4],0x0000ff00
    jne .fmt_set
    cmp dword [masks+8],0x000000ff
    jne .fmt_set
    mov eax,1                           ; BitMask is standard BGRX -> direct copy
.fmt_set:
    mov [shot_stream_fmt],eax
    mov [shot_stream_w],r12d
    mov [shot_stream_h],r13d
    mov [shot_stream_stride],r14d

    ; 2. Require mounted FAT volume, open/create /SHOTS
    cmp byte [fat_ok],0
    je .not_mounted
    lea rsi,[k_shot_dir]
    mov edi,1
    call fat_cd
    test eax,eax
    jnz .fail_root

    ; 3. Scan all pages of /SHOTS to find highest SHOTdddd.BMP index
    xor ebx,ebx                         ; ebx = max_num (0..9999)
    xor ebp,ebp                         ; ebp = skip offset for fat_list
.scan_page:
    lea rdi,[shot_dir_page]
    mov ecx,64
    mov esi,ebp
    call fat_list                       ; eax=rc, edx=recs
    test eax,eax
    jnz .fail_root
    test edx,edx
    jz .scan_done
    mov r14d,edx                        ; recs in this page
    lea r15,[shot_dir_page]
    xor ecx,ecx
.scan_rec:
    cmp ecx,r14d
    jae .scan_next_page
    ; Match exact 12-byte 8.3 name: "SHOT" + 4 ASCII digits + ".BMP"
    cmp dword [r15],'SHOT'
    jne .rec_skip
    cmp dword [r15+8],'.BMP'
    jne .rec_skip
    xor eax,eax
    xor edi,edi
.dig_lp:
    cmp edi,4
    jae .dig_ok
    movzx esi,byte [r15+4+rdi]
    sub esi,'0'
    cmp esi,9
    ja .rec_skip
    imul eax,eax,10
    add eax,esi
    inc edi
    jmp .dig_lp
.dig_ok:
    cmp eax,ebx
    cmova ebx,eax
.rec_skip:
    add r15,16
    inc ecx
    jmp .scan_rec
.scan_next_page:
    add ebp,r14d
    cmp r14d,64
    je .scan_page
.scan_done:
    cmp ebx,9999
    jae .shots_full
    inc ebx                             ; next screenshot number (1..9999)

    ; 4. Format "SHOTdddd.BMP\0" into shot_store_fname
    lea rdi,[shot_store_fname]
    mov dword [rdi],'SHOT'
    mov eax,ebx
    xor edx,edx
    mov ecx,1000
    div ecx
    add al,'0'
    mov [rdi+4],al
    mov eax,edx
    xor edx,edx
    mov ecx,100
    div ecx
    add al,'0'
    mov [rdi+5],al
    mov eax,edx
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    mov [rdi+6],al
    add dl,'0'
    mov [rdi+7],dl
    mov dword [rdi+8],'.BMP'
    mov byte [rdi+12],0

    ; 5. Build 54-byte top-down 32-bit BI_RGB BMP header in shot_hdr_buf
    mov r15,r12
    imul r15,r13
    shl r15,2                           ; pixel bytes = w * h * 4
    lea rdi,[shot_hdr_buf]
    mov word [rdi],'BM'
    lea eax,[r15+54]
    mov [rdi+2],eax                     ; total file size
    mov dword [rdi+6],0
    mov dword [rdi+10],54               ; pixel data offset
    mov dword [rdi+14],40               ; BITMAPINFOHEADER size
    mov [rdi+18],r12d                   ; width
    mov eax,r13d
    neg eax
    mov [rdi+22],eax                    ; -height (top-down)
    mov dword [rdi+26],1 | (32<<16)     ; 1 plane, 32 bpp
    mov dword [rdi+30],0                ; BI_RGB
    mov [rdi+34],r15d                   ; image size
    mov dword [rdi+38],2835             ; 72 dpi
    mov dword [rdi+42],2835
    mov qword [rdi+46],0                ; no palette

    ; 6. Stream BMP directly to /SHOTS/SHOTdddd.BMP via fat_write_stream
    mov qword [shot_stream_pos],0
    lea rsi,[shot_store_fname]
    lea rdi,[shot_bmp_fill]
    xor ecx,ecx
    lea edx,[r15+54]
    lea r8,[shot_chunk_buf]
    mov r9d,SHOT_CHUNK_SECS
    call fat_write_stream
    jmp .fail_root

.no_fb:
    mov eax,SHOT_E_NOFB
    jmp .ret
.not_mounted:
    mov eax,FAT_E_NOTMOUNTED
    jmp .ret
.shots_full:
    mov eax,SHOT_E_FULL
.fail_root:
    push rax
    xor esi,esi
    xor edi,edi
    call fat_cd                         ; always restore FAT CWD to root
    pop rax
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; shot_bmp_fill(rdi = dst, edx = nbytes, rcx = ctx)
; Streaming callback for fat_write_stream: emits the next nbytes of the BMP.
; Preserves rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
shot_bmp_fill:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; dst
    mov r13d,edx                        ; bytes remaining
.lp:
    test r13d,r13d
    jz .done
    mov rax,[shot_stream_pos]
    cmp rax,54
    jae .pixels
    ; Copy from 54-byte BMP header
    mov ecx,54
    sub ecx,eax
    cmp ecx,r13d
    cmova ecx,r13d
    lea rsi,[shot_hdr_buf]
    add rsi,rax
    mov rdi,r12
    mov edx,ecx
    rep movsb
    add [shot_stream_pos],rdx
    add r12,rdx
    sub r13d,edx
    jmp .lp

.pixels:
    sub rax,54                          ; byte offset into pixel array
    mov r14d,[shot_stream_w]
    mov r15d,r14d
    shl r15d,2                          ; row_bytes = width * 4
    xor edx,edx
    div r15                             ; rax = y, rdx = byte offset in row
    mov rbx,rax                         ; rbx = y
    mov r8d,edx                         ; r8d = row_off
    mov r9d,r8d
    shr r9d,2                           ; r9d = x (pixel index in row)
    and r8d,3                           ; r8d = byte within pixel (0..3)

    ; Pointer to pixel (y, x) in framebuffer: fb + (y * stride + x) * 4
    mov eax,[shot_stream_stride]
    imul rax,rbx
    add rax,r9
    shl rax,2
    mov rsi,[fb]
    add rsi,rax

    ; Fast whole-pixel path when byte_in_pix == 0 and nbytes >= 4
    test r8d,r8d
    jnz .single_byte
    cmp r13d,4
    jb .single_byte

    ; count = min(width - x, nbytes >> 2)
    mov ecx,r14d
    sub ecx,r9d
    mov eax,r13d
    shr eax,2
    cmp ecx,eax
    cmova ecx,eax
    mov ebp,ecx                         ; save pixel count
    mov eax,[shot_stream_fmt]
    cmp eax,1
    je .fast_bgrx
    test eax,eax
    jz .fast_rgbx

.fast_mask:
    push rcx
    mov edi,[rsi]
    call shot_mask_pixel
    pop rcx
    mov [r12],eax
    add rsi,4
    add r12,4
    dec ecx
    jnz .fast_mask
    jmp .fast_adv

.fast_rgbx:
    mov eax,[rsi]
    mov edx,eax
    and eax,0x0000ff00
    movzx r10d,dl
    shl r10d,16
    or eax,r10d
    shr edx,16
    movzx edx,dl
    or eax,edx
    mov [r12],eax
    add rsi,4
    add r12,4
    dec ecx
    jnz .fast_rgbx
    jmp .fast_adv

.fast_bgrx:
    mov rdi,r12
    rep movsd
    mov r12,rdi

.fast_adv:
    mov eax,ebp
    shl eax,2
    add [shot_stream_pos],rax
    sub r13d,eax
    jmp .lp

.single_byte:
    ; Convert single pixel at [rsi] into normalized BGRX in eax, emit byte r8d
    mov eax,[shot_stream_fmt]
    cmp eax,1
    je .sb_bgrx
    test eax,eax
    jz .sb_rgbx
    mov edi,[rsi]
    call shot_mask_pixel
    jmp .sb_emit
.sb_rgbx:
    mov eax,[rsi]
    mov edx,eax
    and eax,0x0000ff00
    movzx r10d,dl
    shl r10d,16
    or eax,r10d
    shr edx,16
    movzx edx,dl
    or eax,edx
    jmp .sb_emit
.sb_bgrx:
    mov eax,[rsi]
.sb_emit:
    mov ecx,r8d
    shl ecx,3
    shr eax,cl
    mov [r12],al
    inc qword [shot_stream_pos]
    inc r12
    dec r13d
    jmp .lp

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; shot_mask_pixel(edi = raw pixel) -> eax = normalized 0x00RRGGBB (BGRX bytes)
; Clobbers ecx, edx, r10, r11.
shot_mask_pixel:
    mov r10d,[masks]
    call .ch8
    mov r11d,eax
    shl r11d,16                         ; R -> byte 2
    mov r10d,[masks+4]
    call .ch8
    shl eax,8
    or r11d,eax                         ; G -> byte 1
    mov r10d,[masks+8]
    call .ch8
    or eax,r11d                         ; B -> byte 0
    ret
.ch8:
    xor eax,eax
    test r10d,r10d
    jz .ch8_ret
    bsf ecx,r10d
    mov eax,edi
    and eax,r10d
    shr eax,cl
    mov r10d,r10d
    shr r10d,cl
    cmp r10d,255
    je .ch8_ret
    imul rax,255
    xor edx,edx
    div r10
.ch8_ret:
    ret

; ----------------------------------------------------------------------------
; shot_err_text(eax = err) -> rsi = NUL-terminated error string
; ----------------------------------------------------------------------------
shot_err_text:
    cmp eax,SHOT_E_NOFB
    je .nofb
    cmp eax,SHOT_E_FULL
    je .full
    jmp fat_err_text
.nofb:
    lea rsi,[k_shot_err_nofb]
    ret
.full:
    lea rsi,[k_shot_err_full]
    ret

k_shot_dir:       db 'SHOTS',0
k_shot_err_nofb:  db 'no framebuffer available',0
k_shot_err_full:  db '/SHOTS is full (SHOT9999.BMP reached)',0
