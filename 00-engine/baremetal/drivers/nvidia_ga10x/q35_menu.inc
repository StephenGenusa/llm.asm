; ----------------------------------------------------------------------------
; q35_pick_model() -> rcx = the chosen model's {gguf_size, gguf_off, ple_size, ple_off}
; in q35_sb_buf. Media with several models (pack_usb.sh --add) carry a table:
;   +64 "ASMLMENU", +72 u32 count, +128 entries of 128 bytes (the four qwords, name[96]).
; With two or more it lists them (single-column up to 14, compact two-column for
; 15..31 so all 31 fit on an 80x25 UEFI console) and waits for 1-9 or a-v (case-
; insensitive) on the firmware keyboard or COM1; Enter, or Q35_MENU_SECS without
; a key, starts entry 1. Any other key stops the countdown. Boot services are still
; up here. Preserves r12-r15.
; ----------------------------------------------------------------------------
%define Q35_MENU_SELF_CONTAINED 1
%define Q35_MENU_SECS       10
%define Q35_MENU_MAX        31                  ; keys 1-9, a-v (exact 4 KiB ASMLMENU capacity)
%define Q35_MENU_TWO_COL    14                  ; > 14 models switches to 2-column layout (<= 16 rows)
%define Q35_MENU_COL_L      34                  ; left col name width:  " k. " + 34 + "  " = 40 cols
%define Q35_MENU_COL_R      35                  ; right col name width: "k. " + 35 = 38 cols (<= 78 total)

q35_pick_model:
    lea rcx,[q35_sb_buf+8]
    mov rax,'ASMLMENU'
    cmp [q35_sb_buf+64],rax
    jne .ret
    mov eax,[q35_sb_buf+72]
    cmp eax,2
    jb .ret
    push rbx
    push rbp
    push r15
    mov ebp,Q35_MENU_MAX
    cmp eax,ebp
    cmova eax,ebp
    mov ebp,eax                         ; ebp = models offered (2..31)
    ; Drop keys typed earlier (the Enter that picked this drive in the firmware's
    ; boot menu) before printing the menu so a choice pressed during output survives.
    mov rax,[system_table]
    mov rdi,[rax+48]
    test rdi,rdi
    jz .drain_ser
    xor esi,esi
    mov rax,[rdi]                       ; ConIn->Reset(This, FALSE)
    call efi_call
.drain_ser:
    cmp byte [serial_present],0
    je .show_menu
    mov ecx,64
.drain_ser_lp:
    mov dx,0x3fd
    in al,dx
    cmp al,0xff
    je .show_menu
    test al,1
    jz .show_menu
    mov dx,0x3f8
    in al,dx
    dec ecx
    jnz .drain_ser_lp
.show_menu:
    say k_q35_menu_head
    cmp ebp,Q35_MENU_TWO_COL
    ja .show_two_col
    ; Single-column list (2..14 models)
    xor ebx,ebx
.list:
    mov al,' '
    call emit
    mov eax,ebx
    call .key_char
    call emit
    mov al,'.'
    call emit
    mov al,' '
    call emit
    call .name
    call nl
    inc ebx
    cmp ebx,ebp
    jb .list
    jmp .show_ask

.show_two_col:
    ; Two-column column-major list (15..31 models -> 8..16 rows, <= 78 cols/row)
    lea r15d,[ebp+1]
    shr r15d,1                          ; r15d = rows = ceil(ebp / 2)
    xor ebx,ebx                         ; ebx = row (0 .. rows-1)
.list2:
    mov al,' '
    call emit
    mov eax,ebx
    call .key_char
    call emit
    mov al,'.'
    call emit
    mov al,' '
    call emit
    mov ecx,Q35_MENU_COL_L
    mov edx,1                           ; pad right with spaces to Q35_MENU_COL_L
    call .name_trunc
    mov al,' '
    call emit
    mov al,' '
    call emit
    lea eax,[ebx+r15d]                  ; right entry index = row + rows
    cmp eax,ebp
    jae .list2_nl
    push rbx
    mov ebx,eax
    call .key_char
    call emit
    mov al,'.'
    call emit
    mov al,' '
    call emit
    mov ecx,Q35_MENU_COL_R
    xor edx,edx                         ; no trailing padding on right column
    call .name_trunc
    pop rbx
.list2_nl:
    call nl
    inc ebx
    cmp ebx,r15d
    jb .list2

.show_ask:
    cmp ebp,9
    ja .ask_alpha
    say k_q35_menu_ask_num
    lea eax,[ebp+'0']
    call emit
    jmp .ask_tail
.ask_alpha:
    cmp ebp,10
    je .ask_a_only
    say k_q35_menu_ask_alp
    lea eax,[ebp+'a'-10]
    call emit
    jmp .ask_tail
.ask_a_only:
    say k_q35_menu_ask_a10
.ask_tail:
    say k_q35_menu_ask_tail
    mov r15d,Q35_MENU_SECS*20           ; 50 ms polls
.poll:
    cmp byte [serial_present],0
    je .conin
    mov dx,0x3fd
    in al,dx
    cmp al,0xff
    je .conin
    test al,1
    jz .conin
    mov dx,0x3f8
    in al,dx
    movzx eax,al
    jmp .key
.conin:
    mov rax,[system_table]
    mov rdi,[rax+48]                    ; ConIn (EFI_SIMPLE_TEXT_INPUT_PROTOCOL)
    test rdi,rdi
    jz .tick
    lea rsi,[q35_menu_key]              ; EFI_INPUT_KEY { u16 ScanCode, u16 UnicodeChar }
    mov rax,[rdi+8]                     ; ReadKeyStroke
    call efi_call
    test rax,rax
    jnz .tick                           ; EFI_NOT_READY
    movzx eax,word [q35_menu_key+2]
.key:
    xor ebx,ebx
    cmp eax,13
    je .chosen
    cmp eax,10
    je .chosen
    cmp eax,127
    ja .other_key
    ; Digits '1'..'9' -> 0..8
    lea edx,[eax-'1']
    cmp edx,9
    jae .key_alpha
    cmp edx,ebp
    jae .other_key
    mov ebx,edx
    jmp .chosen
.key_alpha:
    ; Letters 'a'..'v' / 'A'..'V' -> 9..30
    lea edx,[eax-'A']
    cmp edx,26
    jae .key_lower
    or eax,0x20
.key_lower:
    sub eax,'a'
    cmp eax,22
    jae .other_key
    add eax,9
    cmp eax,ebp
    jae .other_key
    mov ebx,eax
    jmp .chosen
.other_key:
    mov r15d,-1                         ; some other key: wait for a choice, no countdown
.tick:
    mov edi,50000                       ; microseconds
    boot_call 248                       ; Stall
    cmp r15d,0
    jl .poll
    dec r15d
    jnz .poll
    xor ebx,ebx
.chosen:
    say k_q35_menu_go
    call .name
    call nl
    mov ecx,ebx
    shl ecx,7
    lea rax,[q35_sb_buf+128]
    add rcx,rax
    pop r15
    pop rbp
    pop rbx
.ret:
    ret

; .key_char(eax = index 0..30) -> al = '1'..'9' or 'a'..'v'
.key_char:
    cmp eax,9
    jae .kc_let
    add eax,'1'
    ret
.kc_let:
    add eax,('a' - 9)
    ret

; .name(ebx = entry index) -> prints full NUL-terminated name
.name:
    mov eax,ebx
    shl eax,7
    lea rdi,[q35_sb_buf+128+32]
    add rdi,rax
    mov byte [rdi+95],0
    jmp puts

; .name_trunc(ebx = entry index, ecx = max_width, edx = pad_flag)
; Prints at most ecx characters (replacing last with '~' if truncated), optionally
; padding with spaces to ecx characters. Preserves rbx, rbp, r12-r15.
.name_trunc:
    push rbx
    push rbp
    mov eax,ebx
    shl eax,7
    lea rdi,[q35_sb_buf+128+32]
    add rdi,rax
    mov byte [rdi+95],0
    mov ebx,ecx                         ; ebx = max_width
    mov ebp,edx                         ; ebp = pad_flag
    ; Measure length up to max_width + 1
    xor ecx,ecx
.nt_len:
    cmp byte [rdi+rcx],0
    je .nt_measured
    inc ecx
    cmp ecx,ebx
    jbe .nt_len
.nt_measured:
    cmp ecx,ebx
    jbe .nt_no_trunc
    ; Truncated: print max_width - 1 chars + '~'
    lea edx,[ebx-1]
    xor ecx,ecx
.nt_tp:
    cmp ecx,edx
    jae .nt_tilde
    mov al,[rdi+rcx]
    call emit
    inc ecx
    jmp .nt_tp
.nt_tilde:
    mov al,'~'
    call emit
    jmp .nt_done
.nt_no_trunc:
    xor edx,edx
.nt_p:
    cmp edx,ecx
    jae .nt_pad
    mov al,[rdi+rdx]
    call emit
    inc edx
    jmp .nt_p
.nt_pad:
    test ebp,ebp
    jz .nt_done
.nt_pad_lp:
    cmp ecx,ebx
    jae .nt_done
    mov al,' '
    call emit
    inc ecx
    jmp .nt_pad_lp
.nt_done:
    pop rbp
    pop rbx
    ret

k_q35_menu_head:     db `\r\nModels on this drive:\r\n`,0
k_q35_menu_ask_num:  db `Press 1-`,0
k_q35_menu_ask_a10:  db `Press 1-9 or a`,0
k_q35_menu_ask_alp:  db `Press 1-9 or a-`,0
k_q35_menu_ask_tail: db ` to choose. Enter or no key for 10 seconds starts 1.\r\n`,0
k_q35_menu_go:       db `Starting `,0
