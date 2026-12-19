; ============================================================================
; os/chat_store.inc - Compaction checkpoints (.CHK) & human transcripts (.TXT)
; stored in /CHATS on the USB FAT partition.
;
; All routines follow SysV ABI and are 100% PIC-safe.
; Every FAT routine leaves the FAT driver in the root directory.
;
;   chat_store_init()
;   chat_store_file(rsi=name, ecx=len, edx=kind) -> eax=0|FAT_E_NAME
;   chat_store_save_chk(rsi=name, ecx=name_len, rdx=body, r8d=body_len) -> eax
;   chat_store_load_chk(rsi=name, ecx=name_len, rdi=out, edx=cap) -> eax, edx=len
;   chat_store_save_txt(rsi=name, ecx=name_len, rdx=body, r8d=body_len) -> eax
;   chat_store_delete(rsi=name, ecx=name_len) -> eax, edx=mask(bit0=.CHK,bit1=.TXT)
;   chat_store_list(rdi=out_ents, ecx=max_ents) -> eax, edx=count
;   chat_store_extract_log(rdi=out_buf, esi=out_cap) -> eax=len
;   chat_store_fmt_date(edi=packed_stamp, rsi=out_buf)
;   chat_store_parse_cmd(rdi=zstr) -> eax=action, rdx=arg_ptr, ecx=arg_len
;   chat_store_err_text(eax=err) -> rsi=zstr
; ============================================================================

%ifndef CHAT_CHK_CAP
%define CHAT_CHK_CAP            12416   ; 12288B checkpoint body + 128B header
%define CHAT_TXT_CAP            65664   ; 65536B human transcript + 128B header
%define CHAT_LIST_MAX           24      ; max entries returned by chat_store_list
%define CHAT_ENT_SZ             128
%endif

%define CHAT_KIND_CHK           0
%define CHAT_KIND_TXT           1

%define CHAT_E_CLASH            20
%define CHAT_E_EMPTY            21

%define CHAT_ENT_KIND           0       ; db (0=checkpoint, 1=transcript)
%define CHAT_ENT_NLEN           1       ; db
%define CHAT_ENT_PLEN           2       ; db
%define CHAT_ENT_SIZE           4       ; dd
%define CHAT_ENT_STAMP          8       ; dd ((WrtDate<<16)|WrtTime)
%define CHAT_ENT_NAME           12      ; 32B NUL-terminated
%define CHAT_ENT_PREV           44      ; 84B NUL-terminated

%define CHAT_CMD_NONE           0
%define CHAT_CMD_LIST           1
%define CHAT_CMD_SAVE_ON        2
%define CHAT_CMD_SAVE_OFF       3
%define CHAT_CMD_SAVE           4
%define CHAT_CMD_LOAD           5
%define CHAT_CMD_DELETE         6
%define CHAT_CMD_USAGE          7
%define CHAT_CMD_TRANSCRIPT     8
%define CHAT_CMD_TR_USAGE       9

; ----------------------------------------------------------------------------
; chat_store_init() - Default: rolling checkpoint auto-save is OFF
; ----------------------------------------------------------------------------
chat_store_init:
    mov byte [chat_save_auto],0
    mov dword [chat_store_list_cnt],0
    ret

; ----------------------------------------------------------------------------
; chat_store_file(rsi=name, ecx=len, edx=kind) -> eax=0|FAT_E_NAME
; Maps 1..31 printable ASCII name (no < > / \) to 8.3 name in chat_store_fname.
; ----------------------------------------------------------------------------
chat_store_file:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13d,ecx
    mov ebx,edx
    cmp ebx,CHAT_KIND_TXT
    ja .bad
    test r13d,r13d
    jz .bad
    cmp r13d,31
    ja .bad

    xor eax,eax
.val_lp:
    movzx edx,byte [r12+rax]
    cmp dl,0x20
    jb .bad
    cmp dl,0x7E
    ja .bad
    cmp dl,'<'
    je .bad
    cmp dl,'>'
    je .bad
    cmp dl,'/'
    je .bad
    cmp dl,'\'
    je .bad
    inc eax
    cmp eax,r13d
    jb .val_lp

    lea rdi,[chat_store_fname]
    cmp r13d,8
    ja .hashed
    xor eax,eax
.plain_chk:
    movzx edx,byte [r12+rax]
    cmp dl,'_'
    je .plain_ok
    cmp dl,'-'
    je .plain_ok
    cmp dl,'0'
    jb .hashed
    cmp dl,'9'
    jbe .plain_ok
    cmp dl,'a'
    jb .hashed
    cmp dl,'z'
    ja .hashed
.plain_ok:
    inc eax
    cmp eax,r13d
    jb .plain_chk

    xor eax,eax
.plain_cp:
    movzx edx,byte [r12+rax]
    cmp dl,'a'
    jb .plain_st
    sub dl,32
.plain_st:
    mov [rdi],dl
    inc rdi
    inc eax
    cmp eax,r13d
    jb .plain_cp
    jmp .ext

.hashed:
    xor eax,eax
.four:
    mov dl,'_'
    cmp eax,r13d
    jae .four_st
    mov dl,[r12+rax]
    cmp dl,'0'
    jb .four_oth
    cmp dl,'9'
    jbe .four_st
    cmp dl,'A'
    jb .four_oth
    cmp dl,'Z'
    jbe .four_st
    cmp dl,'a'
    jb .four_oth
    cmp dl,'z'
    ja .four_oth
    sub dl,32
    jmp .four_st
.four_oth:
    mov dl,'_'
.four_st:
    mov [rdi],dl
    inc rdi
    inc eax
    cmp eax,4
    jb .four

    ; FNV-1a 32-bit folded to 16 bits -> 4 uppercase hex chars
    mov eax,0x811C9DC5
    xor ecx,ecx
.fnv:
    movzx edx,byte [r12+rcx]
    xor eax,edx
    imul eax,eax,0x01000193
    inc ecx
    cmp ecx,r13d
    jb .fnv
    mov edx,eax
    shr edx,16
    xor eax,edx
    mov ecx,4
.hex:
    rol ax,4
    mov edx,eax
    and edx,15
    cmp dl,10
    jb .dig
    add dl,7
.dig:
    add dl,'0'
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .hex

.ext:
    cmp ebx,CHAT_KIND_TXT
    je .ext_txt
    mov dword [rdi],'.CHK'
    jmp .ext_nul
.ext_txt:
    mov dword [rdi],'.TXT'
.ext_nul:
    mov byte [rdi+4],0
    xor eax,eax
    jmp .out
.bad:
    mov eax,FAT_E_NAME
.out:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: cs_parse_header(rsi=buf, ecx=len, edx=kind, rdi=out_name32)
;   -> eax=1 if valid header else 0, r8d=name_len, r9d=body_offset
; ----------------------------------------------------------------------------
cs_parse_header:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi                         ; buf
    mov r13d,ecx                        ; len
    mov r14,rdi                         ; out_name32
    mov ebx,edx                         ; kind

    cmp ebx,CHAT_KIND_TXT
    je .try_txt

    ; Check "<!-- llm.asm chat: " (19 bytes)
    cmp r13d,K_CS_HDR_CHK_LEN + 5
    jb .no
    mov rdi,r12
    lea rsi,[k_cs_hdr_chk]
    mov ecx,K_CS_HDR_CHK_LEN
    repe cmpsb
    jne .no
    ; Scan up to end of line for " -->"
    mov eax,K_CS_HDR_CHK_LEN
.chk_eol:
    cmp eax,r13d
    jae .chk_got_eol
    cmp byte [r12+rax],10
    je .chk_got_eol
    inc eax
    jmp .chk_eol
.chk_got_eol:
    mov r9d,eax
    cmp r9d,r13d
    jae .chk_trim_cr
    inc r9d                             ; skip '\n'
.chk_trim_cr:
    mov ecx,eax                         ; line end (excl '\n')
    cmp ecx,K_CS_HDR_CHK_LEN
    jbe .no
    cmp byte [r12+rcx-1],13
    jne .chk_suf
    dec ecx
.chk_suf:
    sub ecx,4
    cmp ecx,K_CS_HDR_CHK_LEN
    jbe .no
    lea rdi,[r12+rcx]
    lea rsi,[k_cs_hdr_chk_end]
    push rcx
    mov ecx,4
    repe cmpsb
    pop rcx
    jne .no
    sub ecx,K_CS_HDR_CHK_LEN            ; name_len
    cmp ecx,1
    jb .no
    cmp ecx,31
    ja .no
    mov r8d,ecx
    lea rsi,[r12+K_CS_HDR_CHK_LEN]
    mov rdi,r14
    rep movsb
    mov byte [rdi],0
    mov eax,1
    jmp .ret

.try_txt:
    ; Check "# llm.asm transcript: " (22 bytes)
    cmp r13d,K_CS_HDR_TXT_LEN + 1
    jb .no
    mov rdi,r12
    lea rsi,[k_cs_hdr_txt]
    mov ecx,K_CS_HDR_TXT_LEN
    repe cmpsb
    jne .no
    mov eax,K_CS_HDR_TXT_LEN
.txt_eol:
    cmp eax,r13d
    jae .txt_got_eol
    cmp byte [r12+rax],10
    je .txt_got_eol
    inc eax
    jmp .txt_eol
.txt_got_eol:
    mov r9d,eax
    cmp r9d,r13d
    jae .txt_trim_cr
    inc r9d
.txt_trim_cr:
    mov ecx,eax
    cmp ecx,K_CS_HDR_TXT_LEN
    jbe .no
    cmp byte [r12+rcx-1],13
    jne .txt_len
    dec ecx
.txt_len:
    sub ecx,K_CS_HDR_TXT_LEN
    cmp ecx,1
    jb .no
    cmp ecx,31
    ja .no
    mov r8d,ecx
    lea rsi,[r12+K_CS_HDR_TXT_LEN]
    mov rdi,r14
    rep movsb
    mov byte [rdi],0
    mov eax,1
    jmp .ret

.no:
    xor eax,eax
    xor r8d,r8d
    xor r9d,r9d
.ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: cs_bytes_eq(rsi=a, rdi=b, ecx=len) -> eax=1|0
; ----------------------------------------------------------------------------
cs_bytes_eq:
    push rsi
    push rdi
    push rcx
    repe cmpsb
    sete al
    movzx eax,al
    pop rcx
    pop rdi
    pop rsi
    ret

; ----------------------------------------------------------------------------
; Internal: cs_fname_base_lower(rsi=fname83, rdi=out32) -> eax=len
; Converts "NOTES.CHK" -> "notes" (NUL-terminated)
; ----------------------------------------------------------------------------
cs_fname_base_lower:
    xor eax,eax
.lp:
    mov dl,[rsi+rax]
    test dl,dl
    jz .done
    cmp dl,'.'
    je .done
    cmp eax,31
    jae .done
    cmp dl,'A'
    jb .st
    cmp dl,'Z'
    ja .st
    add dl,32
.st:
    mov [rdi+rax],dl
    inc eax
    jmp .lp
.done:
    mov byte [rdi+rax],0
    ret

; ----------------------------------------------------------------------------
; Internal: cs_verify_match(rsi=want_name, ecx=want_len, edx=kind, rdi=fname83,
;                           r8=buf, r9d=buf_len)
;   -> eax = 0 match (r10d=body_off), CHAT_E_CLASH mismatch
; ----------------------------------------------------------------------------
cs_verify_match:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                          ; [rsp+0..31] = parsed_name
    mov r12,rsi                         ; want_name
    mov r13d,ecx                        ; want_len
    mov r14,rdi                         ; fname83

    mov rsi,r8
    mov ecx,r9d
    mov rdi,rsp
    call cs_parse_header                ; eax=has_hdr, r8d=hdr_nlen, r9d=body_off
    mov r10d,r9d
    test eax,eax
    jz .no_hdr
    cmp r8d,r13d
    jne .clash
    mov rsi,rsp
    mov rdi,r12
    mov ecx,r13d
    call cs_bytes_eq
    test eax,eax
    jz .clash
    xor eax,eax
    jmp .ret
.no_hdr:
    ; External file with no header: matches only if lowercase basename == want_name
    mov rsi,r14
    mov rdi,rsp
    call cs_fname_base_lower
    cmp eax,r13d
    jne .clash
    mov rsi,rsp
    mov rdi,r12
    mov ecx,r13d
    call cs_bytes_eq
    test eax,eax
    jz .clash
    xor r10d,r10d
    xor eax,eax
    jmp .ret
.clash:
    mov eax,CHAT_E_CLASH
.ret:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: cs_leave_dir(eax=saved_rc) -> eax=saved_rc
; Always leaves FAT driver at root.
; ----------------------------------------------------------------------------
cs_leave_dir:
    push rax
    xor esi,esi
    xor edi,edi
    call fat_cd
    pop rax
    ret

; ----------------------------------------------------------------------------
; Internal: cs_save_common(rsi=name, ecx=name_len, rdx=body, r8d=body_len, r9d=kind) -> eax
; ----------------------------------------------------------------------------
cs_save_common:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi                         ; name
    mov r13d,ecx                        ; name_len
    mov r14,rdx                         ; body
    mov r15d,r8d                        ; body_len
    mov ebx,r9d                         ; kind

    cmp byte [fat_ok],0
    je .not_mounted
    test r15d,r15d
    jz .empty

    mov eax,CHAT_CHK_CAP - 128
    cmp ebx,CHAT_KIND_TXT
    jne .cap_chk
    mov eax,CHAT_TXT_CAP - 128
.cap_chk:
    cmp r15d,eax
    ja .too_big

    mov rsi,r12
    mov ecx,r13d
    mov edx,ebx
    call chat_store_file
    test eax,eax
    jnz .ret

    ; Enter or create /CHATS
    lea rsi,[k_cs_dir]
    mov edi,1
    call fat_cd
    test eax,eax
    jnz .ret

    ; Clash check against existing file (if present)
    lea rsi,[chat_store_fname]
    lea rdi,[chat_store_io]
    mov edx,CHAT_TXT_CAP
    call fat_read
    cmp eax,FAT_E_NOTFOUND
    je .write_new
    test eax,eax
    jnz .leave
    ; File exists: verify it belongs to this name
    mov r9d,edx                         ; read_len from fat_read
    mov rsi,r12
    mov ecx,r13d
    mov edx,ebx
    lea rdi,[chat_store_fname]
    lea r8,[chat_store_io]
    call cs_verify_match
    test eax,eax
    jnz .leave
    jmp .write_new

.not_mounted:
    mov eax,FAT_E_NOTMOUNTED
    jmp .ret
.empty:
    mov eax,CHAT_E_EMPTY
    jmp .ret
.too_big:
    mov eax,FAT_E_BIG
    jmp .ret
.write_new:
    ; Build header + body in chat_store_io
    lea rdi,[chat_store_io]
    cmp ebx,CHAT_KIND_TXT
    je .hdr_txt
    lea rsi,[k_cs_hdr_chk]
    mov ecx,K_CS_HDR_CHK_LEN
    rep movsb
    mov rsi,r12
    mov ecx,r13d
    rep movsb
    lea rsi,[k_cs_hdr_chk_end]
    mov ecx,4
    rep movsb
    mov byte [rdi],10
    inc rdi
    jmp .cp_body
.hdr_txt:
    lea rsi,[k_cs_hdr_txt]
    mov ecx,K_CS_HDR_TXT_LEN
    rep movsb
    mov rsi,r12
    mov ecx,r13d
    rep movsb
    mov byte [rdi],10
    inc rdi
.cp_body:
    mov rsi,r14
    mov ecx,r15d
    rep movsb
    lea rdx,[chat_store_io]
    sub rdi,rdx
    mov edx,edi                         ; total bytes
    lea rsi,[chat_store_fname]
    lea rdi,[chat_store_io]
    call fat_write
.leave:
    call cs_leave_dir
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; chat_store_save_chk(rsi=name, ecx=name_len, rdx=body, r8d=body_len) -> eax
; ----------------------------------------------------------------------------
chat_store_save_chk:
    mov r9d,CHAT_KIND_CHK
    jmp cs_save_common

; ----------------------------------------------------------------------------
; chat_store_save_txt(rsi=name, ecx=name_len, rdx=body, r8d=body_len) -> eax
; ----------------------------------------------------------------------------
chat_store_save_txt:
    mov r9d,CHAT_KIND_TXT
    jmp cs_save_common

; ----------------------------------------------------------------------------
; chat_store_load_chk(rsi=name, ecx=name_len, rdi=out_buf, edx=out_cap)
;   -> eax=0|err, edx=body_len
; ----------------------------------------------------------------------------
chat_store_load_chk:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi                         ; name
    mov r13d,ecx                        ; name_len
    mov r14,rdi                         ; out_buf
    mov r15d,edx                        ; out_cap
    xor ebx,ebx                         ; out body_len

    cmp byte [fat_ok],0
    jne .mounted
    mov eax,FAT_E_NOTMOUNTED
    jmp .ret
.mounted:
    mov rsi,r12
    mov ecx,r13d
    mov edx,CHAT_KIND_CHK
    call chat_store_file
    test eax,eax
    jnz .ret

    lea rsi,[k_cs_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .ret

    lea rsi,[chat_store_fname]
    lea rdi,[chat_store_io]
    mov edx,CHAT_CHK_CAP
    call fat_read                       ; eax=rc, edx=read_len
    test eax,eax
    jnz .leave

    mov r9d,edx                         ; read_len
    push r9
    mov rsi,r12
    mov ecx,r13d
    mov edx,CHAT_KIND_CHK
    lea rdi,[chat_store_fname]
    lea r8,[chat_store_io]
    call cs_verify_match                ; eax=0|CHAT_E_CLASH, r10d=body_off
    pop r9
    test eax,eax
    jnz .leave

    mov ebx,r9d
    sub ebx,r10d                        ; body_len
    cmp ebx,r15d
    jae .big
    lea rsi,[chat_store_io]
    add rsi,r10
    mov rdi,r14
    mov ecx,ebx
    rep movsb
    mov byte [rdi],0
    xor eax,eax
    jmp .leave
.big:
    xor ebx,ebx
    mov eax,FAT_E_BIG
.leave:
    call cs_leave_dir
.ret:
    mov edx,ebx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; chat_store_delete(rsi=name, ecx=name_len) -> eax=0|err, edx=mask(bit0=.CHK,bit1=.TXT)
; ----------------------------------------------------------------------------
chat_store_delete:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi                         ; name
    mov r13d,ecx                        ; name_len
    xor r14d,r14d                       ; deleted mask

    cmp byte [fat_ok],0
    jne .mounted
    mov eax,FAT_E_NOTMOUNTED
    jmp .ret
.mounted:
    ; Validate name once upfront
    mov rsi,r12
    mov ecx,r13d
    mov edx,CHAT_KIND_CHK
    call chat_store_file
    test eax,eax
    jnz .ret

    lea rsi,[k_cs_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .ret

    xor ebx,ebx                         ; kind = 0 (CHK), then 1 (TXT)
.kind_lp:
    mov rsi,r12
    mov ecx,r13d
    mov edx,ebx
    call chat_store_file
    test eax,eax
    jnz .nxt_kind

    lea rsi,[chat_store_fname]
    lea rdi,[chat_store_io]
    mov edx,CHAT_TXT_CAP
    call fat_read                       ; eax=rc, edx=read_len
    cmp eax,FAT_E_NOTFOUND
    je .nxt_kind
    test eax,eax
    jnz .leave

    mov r9d,edx
    mov rsi,r12
    mov ecx,r13d
    mov edx,ebx
    lea rdi,[chat_store_fname]
    lea r8,[chat_store_io]
    call cs_verify_match
    test eax,eax
    jnz .nxt_kind                       ; clash -> do not delete someone else's file

    lea rsi,[chat_store_fname]
    call fat_delete
    test eax,eax
    jnz .leave
    mov eax,1
    mov ecx,ebx
    shl eax,cl
    or r14d,eax
.nxt_kind:
    inc ebx
    cmp ebx,2
    jb .kind_lp

    mov eax,FAT_E_NOTFOUND
    test r14d,r14d
    jz .leave
    xor eax,eax
.leave:
    call cs_leave_dir
.ret:
    mov edx,r14d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: cs_extract_preview(rsi=body, ecx=body_len, rdi=out_prev84) -> eax=prev_len
; Picks the first meaningful non-boilerplate line (up to 79 chars); falls back
; to the first non-empty line if all lines are headings/tags.
; ----------------------------------------------------------------------------
cs_extract_preview:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi                         ; cur
    lea r13,[rsi+rcx]                   ; end
    mov r14,rdi                         ; out_prev84
    xor r15,r15                         ; fallback line ptr
    xor ebp,ebp                         ; fallback line len

.line_lp:
    cmp r12,r13
    jae .use_fallback
    ; Skip leading spaces / tabs / CR / LF
.skip_ws:
    cmp r12,r13
    jae .use_fallback
    mov al,[r12]
    cmp al,' '
    je .ws_inc
    cmp al,9
    je .ws_inc
    cmp al,10
    je .ws_inc
    cmp al,13
    je .ws_inc
    jmp .line_start
.ws_inc:
    inc r12
    jmp .skip_ws

.line_start:
    mov rbx,r12                         ; line start
.find_eol:
    cmp r12,r13
    jae .got_line
    cmp byte [r12],10
    je .got_line
    inc r12
    jmp .find_eol
.got_line:
    mov rdx,r12
    sub rdx,rbx                         ; line len
    ; Trim trailing CR / spaces
.trim_end:
    test rdx,rdx
    jz .line_lp
    mov al,[rbx+rdx-1]
    cmp al,13
    je .te_dec
    cmp al,' '
    je .te_dec
    cmp al,9
    je .te_dec
    jmp .chk_skip
.te_dec:
    dec rdx
    jmp .trim_end

.chk_skip:
    ; Record first non-empty line as fallback
    test r15,r15
    jnz .do_skip
    mov r15,rbx
    mov ebp,edx
.do_skip:
    ; Skip "<compacted-summary>", "</compacted-summary>", "This is an automatic handoff", "## "
    cmp edx,19
    jb .chk_hdg
    push rdi
    push rsi
    push rcx
    mov rdi,rbx
    lea rsi,[k_cs_skip_open]
    mov ecx,19
    repe cmpsb
    pop rcx
    pop rsi
    pop rdi
    je .line_lp
    cmp edx,20
    jb .chk_hdg
    push rdi
    push rsi
    push rcx
    mov rdi,rbx
    lea rsi,[k_cs_skip_close]
    mov ecx,20
    repe cmpsb
    pop rcx
    pop rsi
    pop rdi
    je .line_lp
    cmp edx,28
    jb .chk_hdg
    push rdi
    push rsi
    push rcx
    mov rdi,rbx
    lea rsi,[k_cs_skip_handoff]
    mov ecx,28
    repe cmpsb
    pop rcx
    pop rsi
    pop rdi
    je .line_lp
.chk_hdg:
    cmp edx,3
    jb .take_line
    cmp word [rbx],'##'
    jne .take_line
    cmp byte [rbx+2],' '
    je .line_lp

.take_line:
    mov r15,rbx
    mov ebp,edx
    jmp .copy_out

.use_fallback:
    test r15,r15
    jnz .copy_out
    mov byte [r14],0
    xor eax,eax
    jmp .ret

.copy_out:
    mov ecx,ebp
    cmp ecx,79
    jbe .cp_go
    mov ecx,79
.cp_go:
    xor eax,eax
.cp_lp:
    cmp eax,ecx
    jae .cp_done
    mov dl,[r15+rax]
    cmp dl,0x20
    jae .cp_st
    mov dl,' '
.cp_st:
    mov [r14+rax],dl
    inc eax
    jmp .cp_lp
.cp_done:
    mov byte [r14+rax],0
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: cs_classify_ext(rsi=fname83) -> eax = CHAT_KIND_CHK | CHAT_KIND_TXT | -1
; ----------------------------------------------------------------------------
cs_classify_ext:
    xor ecx,ecx
.find_dot:
    mov al,[rsi+rcx]
    test al,al
    jz .none
    cmp al,'.'
    je .got_dot
    inc ecx
    cmp ecx,12
    jb .find_dot
    jmp .none
.got_dot:
    mov eax,[rsi+rcx]
    cmp eax,'.CHK'
    je .is_chk
    cmp eax,'.TXT'
    je .is_txt
.none:
    mov eax,-1
    ret
.is_chk:
    xor eax,eax
    ret
.is_txt:
    mov eax,CHAT_KIND_TXT
    ret

; ----------------------------------------------------------------------------
; chat_store_list(rdi=out_ents, ecx=max_ents) -> eax=0|err, edx=count
; ----------------------------------------------------------------------------
chat_store_list:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    ; [rsp+0]  = out_ents_cur
    ; [rsp+8]  = max_ents (u32)
    ; [rsp+12] = skip (u32)
    ; [rsp+16] = count (u32)
    mov [rsp+0],rdi
    mov [rsp+8],ecx
    mov dword [rsp+12],0
    mov dword [rsp+16],0

    cmp byte [fat_ok],0
    jne .mounted
    mov eax,FAT_E_NOTMOUNTED
    jmp .ret
.mounted:
    lea rsi,[k_cs_dir]
    xor edi,edi
    call fat_cd
    cmp eax,FAT_E_NOTFOUND
    je .empty_ok
    test eax,eax
    jnz .ret

.page_lp:
    mov eax,[rsp+16]
    cmp eax,[rsp+8]
    jae .done_ok
    lea rdi,[chat_store_dir_page]
    mov ecx,64
    mov esi,[rsp+12]
    call fat_list                       ; eax=rc, edx=recs
    test eax,eax
    jnz .leave
    test edx,edx
    jz .done_ok
    add [rsp+12],edx

    lea r12,[chat_store_dir_page]       ; cur dir rec
    mov r13d,edx                        ; recs left
.rec_lp:
    test r13d,r13d
    jz .page_lp
    mov eax,[rsp+16]
    cmp eax,[rsp+8]
    jae .done_ok

    ; Copy 12-byte fat_list name field into NUL-terminated chat_store_fname
    ; (full 8.3 names fill all 12 bytes right up to the size dword at +12!)
    lea rdi,[chat_store_fname]
    mov rax,[r12]
    mov [rdi],rax
    mov eax,[r12+8]
    mov [rdi+8],eax
    mov byte [rdi+12],0

    lea rsi,[chat_store_fname]
    call cs_classify_ext
    cmp eax,0
    jl .nxt_rec
    mov ebx,eax                         ; kind

    ; Stat for real size & FAT WrtDate/WrtTime
    lea rsi,[chat_store_fname]
    call fat_stat                       ; eax=rc, edx=size, ecx=stamp
    test eax,eax
    jnz .nxt_rec
    mov r14d,edx                        ; size
    mov r15d,ecx                        ; stamp

    ; Zero destination entry (128B)
    mov rbp,[rsp+0]
    mov rdi,rbp
    xor eax,eax
    mov ecx,CHAT_ENT_SZ / 8
    rep stosq

    mov [rbp+CHAT_ENT_KIND],bl
    mov [rbp+CHAT_ENT_SIZE],r14d
    mov [rbp+CHAT_ENT_STAMP],r15d

    ; Read file content (if fits) to parse header name & preview
    lea rsi,[chat_store_fname]
    lea rdi,[chat_store_io]
    mov edx,CHAT_TXT_CAP
    call fat_read                       ; eax=rc, edx=read_len
    test eax,eax
    jnz .fallback_name

    mov r15d,edx                        ; read_len
    lea rsi,[chat_store_io]
    mov ecx,r15d
    mov edx,ebx
    lea rdi,[rbp+CHAT_ENT_NAME]
    call cs_parse_header                ; eax=has_hdr, r8d=nlen, r9d=body_off
    test eax,eax
    jnz .got_name
    ; No header -> lowercase basename + body_off = 0
    lea rsi,[chat_store_fname]
    lea rdi,[rbp+CHAT_ENT_NAME]
    call cs_fname_base_lower
    mov r8d,eax
    xor r9d,r9d
.got_name:
    mov [rbp+CHAT_ENT_NLEN],r8b
    ; Extract 1-line preview from body
    lea rsi,[chat_store_io]
    add rsi,r9
    mov ecx,r15d
    sub ecx,r9d
    lea rdi,[rbp+CHAT_ENT_PREV]
    call cs_extract_preview
    mov [rbp+CHAT_ENT_PLEN],al
    jmp .commit_ent

.fallback_name:
    lea rsi,[chat_store_fname]
    lea rdi,[rbp+CHAT_ENT_NAME]
    call cs_fname_base_lower
    mov [rbp+CHAT_ENT_NLEN],al

.commit_ent:
    add qword [rsp+0],CHAT_ENT_SZ
    inc dword [rsp+16]

.nxt_rec:
    add r12,16
    dec r13d
    jmp .rec_lp

.empty_ok:
    xor eax,eax
    jmp .ret
.done_ok:
    xor eax,eax
.leave:
    call cs_leave_dir
.ret:
    mov edx,[rsp+16]
    mov [chat_store_list_cnt],edx
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; chat_store_extract_log(rdi=out_buf, esi=out_cap) -> eax=len
; Extracts up to the most recent out_cap plain-text bytes from chat_log_buf.
; ----------------------------------------------------------------------------
chat_store_extract_log:
    push rbx
    push r12
    mov eax,[chat_log_count]
    test eax,eax
    jz .done
    test esi,esi
    jz .zero
    cmp eax,esi
    jbe .n_ok
    mov eax,esi
.n_ok:
    mov ecx,[chat_log_head]
    sub ecx,eax
    and ecx,CHAT_LOG_MASK               ; start ring index
    lea r12,[chat_log_buf]
    xor ebx,ebx
.lp:
    cmp ebx,eax
    jae .done
    mov dl,[r12+rcx*2]                  ; char byte (skip odd ctag byte)
    mov [rdi+rbx],dl
    inc ecx
    and ecx,CHAT_LOG_MASK
    inc ebx
    jmp .lp
.zero:
    xor eax,eax
.done:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: cs_put_dec2(eax=0..99, rdi=dst) -> rdi+=2
; ----------------------------------------------------------------------------
cs_put_dec2:
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    add dl,'0'
    mov [rdi],al
    mov [rdi+1],dl
    add rdi,2
    ret

; ----------------------------------------------------------------------------
; chat_store_fmt_date(edi=packed_stamp, rsi=out_buf)
; Formats (WrtDate<<16)|WrtTime as "YYYY-MM-DD HH:MM\0" (17 bytes).
; ----------------------------------------------------------------------------
chat_store_fmt_date:
    push rbx
    push r12
    mov ebx,edi                         ; stamp
    mov rdi,rsi                         ; dst

    ; Year = ((stamp >> 25) & 0x7F) + 1980
    mov eax,ebx
    shr eax,25
    and eax,0x7f
    add eax,1980
    xor edx,edx
    mov ecx,100
    div ecx                             ; eax=century, edx=yy
    mov r12d,edx
    call cs_put_dec2
    mov eax,r12d
    call cs_put_dec2
    mov byte [rdi],'-'
    inc rdi

    ; Month = (stamp >> 21) & 0x0F
    mov eax,ebx
    shr eax,21
    and eax,0x0f
    call cs_put_dec2
    mov byte [rdi],'-'
    inc rdi

    ; Day = (stamp >> 16) & 0x1F
    mov eax,ebx
    shr eax,16
    and eax,0x1f
    call cs_put_dec2
    mov byte [rdi],' '
    inc rdi

    ; Hour = (stamp >> 11) & 0x1F
    mov eax,ebx
    shr eax,11
    and eax,0x1f
    call cs_put_dec2
    mov byte [rdi],':'
    inc rdi

    ; Minute = (stamp >> 5) & 0x3F
    mov eax,ebx
    shr eax,5
    and eax,0x3f
    call cs_put_dec2
    mov byte [rdi],0

    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: cs_ieq_n(rdi=a, rsi=b, ecx=len) -> eax=1|0
; ----------------------------------------------------------------------------
cs_ieq_n:
    xor eax,eax
    test ecx,ecx
    jz .eq
.lp:
    mov dl,[rdi]
    mov r8b,[rsi]
    cmp dl,'A'
    jb .d1
    cmp dl,'Z'
    ja .d1
    add dl,32
.d1:
    cmp r8b,'A'
    jb .d2
    cmp r8b,'Z'
    ja .d2
    add r8b,32
.d2:
    cmp dl,r8b
    jne .ret
    inc rdi
    inc rsi
    dec ecx
    jnz .lp
.eq:
    mov eax,1
.ret:
    ret

; ----------------------------------------------------------------------------
; Internal: cs_trim_arg(rdi=start) -> rdx=trimmed_ptr, ecx=trimmed_len
; ----------------------------------------------------------------------------
cs_trim_arg:
.l_ws:
    cmp byte [rdi],' '
    je .l_inc
    cmp byte [rdi],9
    je .l_inc
    jmp .find_end
.l_inc:
    inc rdi
    jmp .l_ws
.find_end:
    mov rdx,rdi
    xor ecx,ecx
.end_lp:
    cmp byte [rdx+rcx],0
    je .r_ws
    inc ecx
    jmp .end_lp
.r_ws:
    test ecx,ecx
    jz .done
    cmp byte [rdx+rcx-1],' '
    je .r_dec
    cmp byte [rdx+rcx-1],9
    je .r_dec
    jmp .done
.r_dec:
    dec ecx
    jmp .r_ws
.done:
    ret

; ----------------------------------------------------------------------------
; chat_store_parse_cmd(rdi=input_zstr) -> eax=CHAT_CMD_*, rdx=arg_ptr, ecx=arg_len
; ----------------------------------------------------------------------------
chat_store_parse_cmd:
    push rbx
    push r12
    mov r12,rdi

    ; Check "/checkpoint" (11 chars)
    lea rsi,[k_cs_cmd_cp]
    mov ecx,11
    call cs_ieq_n
    test eax,eax
    jz .try_transcript
    mov al,[r12+11]
    test al,al
    jz .ret_list
    cmp al,' '
    jne .ret_none

    lea rdi,[r12+12]
    call cs_trim_arg                    ; rdx=sub, ecx=len
    test ecx,ecx
    jz .ret_list
    mov rbx,rdx                         ; subcommand start
    mov r12d,ecx                        ; remaining len

    ; Subcommand "list"
    cmp r12d,4
    jne .chk_save
    mov rdi,rbx
    lea rsi,[k_cs_sub_list]
    mov ecx,4
    call cs_ieq_n
    test eax,eax
    jnz .ret_list

.chk_save:
    cmp r12d,4
    jb .chk_load
    mov rdi,rbx
    lea rsi,[k_cs_sub_save]
    mov ecx,4
    call cs_ieq_n
    test eax,eax
    jz .chk_load
    cmp r12d,4
    je .ret_usage                       ; "/checkpoint save" missing arg
    cmp byte [rbx+4],' '
    jne .chk_load
    lea rdi,[rbx+5]
    call cs_trim_arg                    ; rdx=arg, ecx=len
    test ecx,ecx
    jz .ret_usage
    ; Check "on" / "off"
    cmp ecx,2
    jne .chk_save_off
    push rdx
    push rcx
    mov rdi,rdx
    lea rsi,[k_cs_k_on]
    mov ecx,2
    call cs_ieq_n
    pop rcx
    pop rdx
    test eax,eax
    jnz .ret_save_on
.chk_save_off:
    cmp ecx,3
    jne .ret_save_name
    push rdx
    push rcx
    mov rdi,rdx
    lea rsi,[k_cs_k_off]
    mov ecx,3
    call cs_ieq_n
    pop rcx
    pop rdx
    test eax,eax
    jnz .ret_save_off
.ret_save_name:
    mov eax,CHAT_CMD_SAVE
    jmp .done

.chk_load:
    cmp r12d,4
    jb .chk_del
    mov rdi,rbx
    lea rsi,[k_cs_sub_load]
    mov ecx,4
    call cs_ieq_n
    test eax,eax
    jz .chk_del
    cmp r12d,4
    je .ret_usage
    cmp byte [rbx+4],' '
    jne .chk_del
    lea rdi,[rbx+5]
    call cs_trim_arg
    test ecx,ecx
    jz .ret_usage
    mov eax,CHAT_CMD_LOAD
    jmp .done

.chk_del:
    cmp r12d,6
    jb .ret_usage
    mov rdi,rbx
    lea rsi,[k_cs_sub_del]
    mov ecx,6
    call cs_ieq_n
    test eax,eax
    jz .ret_usage
    cmp r12d,6
    je .ret_usage
    cmp byte [rbx+6],' '
    jne .ret_usage
    lea rdi,[rbx+7]
    call cs_trim_arg
    test ecx,ecx
    jz .ret_usage
    mov eax,CHAT_CMD_DELETE
    jmp .done

.try_transcript:
    mov rdi,r12
    lea rsi,[k_cs_cmd_tr]
    mov ecx,11
    call cs_ieq_n
    test eax,eax
    jz .ret_none
    mov al,[r12+11]
    test al,al
    jz .ret_tr_usage
    cmp al,' '
    jne .ret_none
    lea rdi,[r12+12]
    call cs_trim_arg
    cmp ecx,5
    jb .ret_tr_usage
    mov rbx,rdx
    mov rdi,rbx
    lea rsi,[k_cs_sub_save]
    mov ecx,4
    call cs_ieq_n
    test eax,eax
    jz .ret_tr_usage
    cmp byte [rbx+4],' '
    jne .ret_tr_usage
    lea rdi,[rbx+5]
    call cs_trim_arg
    test ecx,ecx
    jz .ret_tr_usage
    mov eax,CHAT_CMD_TRANSCRIPT
    jmp .done

.ret_none:
    xor eax,eax
    xor edx,edx
    xor ecx,ecx
    jmp .done
.ret_list:
    mov eax,CHAT_CMD_LIST
    xor edx,edx
    xor ecx,ecx
    jmp .done
.ret_save_on:
    mov eax,CHAT_CMD_SAVE_ON
    xor edx,edx
    xor ecx,ecx
    jmp .done
.ret_save_off:
    mov eax,CHAT_CMD_SAVE_OFF
    xor edx,edx
    xor ecx,ecx
    jmp .done
.ret_usage:
    mov eax,CHAT_CMD_USAGE
    xor edx,edx
    xor ecx,ecx
    jmp .done
.ret_tr_usage:
    mov eax,CHAT_CMD_TR_USAGE
    xor edx,edx
    xor ecx,ecx
.done:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; chat_store_err_text(eax=err) -> rsi=zstr
; ----------------------------------------------------------------------------
chat_store_err_text:
    cmp eax,CHAT_E_CLASH
    je .clash
    cmp eax,CHAT_E_EMPTY
    je .empty
    jmp fat_err_text
.clash:
    lea rsi,[k_cs_e_clash]
    ret
.empty:
    lea rsi,[k_cs_e_empty]
    ret

; ----------------------------------------------------------------------------
; Read-only strings
; ----------------------------------------------------------------------------
k_cs_dir:           db 'CHATS',0
k_cs_hdr_chk:       db '<!-- llm.asm chat: '
K_CS_HDR_CHK_LEN    equ ($ - k_cs_hdr_chk)
k_cs_hdr_chk_end:   db ' -->'
k_cs_hdr_txt:       db '# llm.asm transcript: '
K_CS_HDR_TXT_LEN    equ ($ - k_cs_hdr_txt)
k_cs_skip_open:     db '<compacted-summary>'
k_cs_skip_close:    db '</compacted-summary>'
k_cs_skip_handoff:  db 'This is an automatic handoff'
k_cs_cmd_cp:        db '/checkpoint',0
k_cs_cmd_tr:        db '/transcript',0
k_cs_sub_list:      db 'list',0
k_cs_sub_save:      db 'save',0
k_cs_sub_load:      db 'load',0
k_cs_sub_del:       db 'delete',0
k_cs_k_on:          db 'on',0
k_cs_k_off:         db 'off',0
k_cs_e_clash:       db 'another checkpoint already uses that short file name',0
k_cs_e_empty:       db 'nothing to save yet (no conversation or checkpoint)',0
