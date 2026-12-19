; ============================================================================
; drivers/usb_storage/rtc.inc - UEFI RTC Wall-Clock to DOS FAT Timestamps
;
; Captures EFI_RUNTIME_SERVICES->GetTime() once before ExitBootServices, converts
; it to seconds since 1980-01-01 00:00:00 (the FAT DOS epoch), and keeps
; [fat_stamp] ticking via monotonic RDTSC elapsed seconds whenever FAT writes
; an entry. Falls back cleanly to 0 (FAT_STAMP_DEFAULT = 2026-01-01 0:00) if
; GetTime fails or returns an out-of-range/invalid calendar date.
;
; All routines are SysV ABI and 100% PIC-safe (no absolute symbol+reg*scale).
; ============================================================================

EFI_RT_GET_TIME     equ 24              ; EFI_RUNTIME_SERVICES.GetTime offset
RTC_MAX_SEC         equ 4039286399      ; 2107-12-31 23:59:59 since 1980-01-01 (46750*86400 + 86399)

; rtc_is_leap(edi = year) -> eax = 1 if leap year, 0 otherwise
rtc_is_leap:
    test edi,3
    jnz .no
    mov eax,edi
    xor edx,edx
    mov ecx,100
    div ecx
    test edx,edx
    jnz .yes
    mov eax,edi
    xor edx,edx
    mov ecx,400
    div ecx
    test edx,edx
    jnz .no
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; rtc_days_in_month(edi = year, esi = month 1..12) -> eax = days (0 if invalid month)
rtc_days_in_month:
    xor eax,eax
    cmp esi,1
    jb .ret
    cmp esi,12
    ja .ret
    cmp esi,2
    je .feb
    lea rcx,[k_rtc_mdays]
    movzx eax,byte [rcx+rsi-1]
    ret
.feb:
    call rtc_is_leap
    add eax,28
.ret:
    ret

; rtc_efi_to_sec(rdi = EFI_TIME* 16B) -> rax = sec_since_1980, edx = 1 valid / 0 invalid
rtc_efi_to_sec:
    push rbx
    push r12
    push r13
    push r14
    push r15
    movzx r12d,word [rdi+0]             ; year
    movzx r13d,byte [rdi+2]             ; month
    movzx r14d,byte [rdi+3]             ; day
    movzx r15d,byte [rdi+4]             ; hour
    movzx ebx,byte [rdi+5]              ; minute
    movzx r8d,byte [rdi+6]              ; second

    ; Validate FAT range: 1980..2107, month 1..12, valid day, 0..23:0..59:0..59
    cmp r12d,1980
    jb .bad
    cmp r12d,2107
    ja .bad
    cmp r13d,1
    jb .bad
    cmp r13d,12
    ja .bad
    push r8
    mov edi,r12d
    mov esi,r13d
    call rtc_days_in_month
    pop r8
    cmp r14d,1
    jb .bad
    cmp r14d,eax
    ja .bad
    cmp r15d,23
    ja .bad
    cmp ebx,59
    ja .bad
    cmp r8d,59
    ja .bad

    ; Accumulate full years 1980 .. year-1
    xor r9d,r9d                         ; total days
    mov r10d,1980
.y_lp:
    cmp r10d,r12d
    jae .m_init
    push r8
    push r9
    push r10
    mov edi,r10d
    call rtc_is_leap
    pop r10
    pop r9
    pop r8
    add r9d,365
    add r9d,eax
    inc r10d
    jmp .y_lp

.m_init:
    mov r10d,1
.m_lp:
    cmp r10d,r13d
    jae .add_day
    push r8
    push r9
    push r10
    mov edi,r12d
    mov esi,r10d
    call rtc_days_in_month
    pop r10
    pop r9
    pop r8
    add r9d,eax
    inc r10d
    jmp .m_lp

.add_day:
    lea rax,[r9+r14-1]                  ; days since 1980-01-01
    imul rax,rax,24
    add rax,r15
    imul rax,rax,60
    add rax,rbx
    imul rax,rax,60
    add rax,r8
    mov edx,1
    jmp .out
.bad:
    xor eax,eax
    xor edx,edx
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rtc_sec_to_dos(rdi = sec_since_1980) -> eax = (dos_date << 16) | dos_time
rtc_sec_to_dos:
    push rbx
    push r12
    push r13
    push r14
    mov rax,RTC_MAX_SEC
    cmp rdi,rax
    cmova rdi,rax

    ; Split into days (r12) and seconds-of-day (r13)
    mov rax,rdi
    xor edx,edx
    mov rcx,86400
    div rcx
    mov r12,rax                         ; days
    mov r13,rdx                         ; sec_of_day (0..86399)

    ; hour = sec_of_day / 3600, rem = sec_of_day % 3600
    mov rax,r13
    xor edx,edx
    mov ecx,3600
    div ecx
    mov r14d,eax                        ; hour (0..23)
    mov eax,edx
    xor edx,edx
    mov ecx,60
    div ecx                             ; eax = minute (0..59), edx = second (0..59)
    shl r14d,11
    shl eax,5
    or r14d,eax
    shr edx,1
    or r14d,edx                         ; r14d = dos_time (16-bit)

    ; Find year starting from 1980
    mov ebx,1980
.y_lp:
    mov edi,ebx
    call rtc_is_leap
    add eax,365
    cmp r12,rax
    jb .m_init
    sub r12,rax
    inc ebx
    jmp .y_lp

.m_init:
    mov r13d,1                          ; month = 1..12
.m_lp:
    mov edi,ebx
    mov esi,r13d
    call rtc_days_in_month
    cmp r12,rax
    jb .pack
    sub r12,rax
    inc r13d
    jmp .m_lp

.pack:
    ; dos_date = ((year - 1980) << 9) | (month << 5) | (day + 1)
    mov eax,ebx
    sub eax,1980
    shl eax,9
    mov ecx,r13d
    shl ecx,5
    or eax,ecx
    lea ecx,[r12+1]
    or eax,ecx
    shl eax,16
    or eax,r14d

    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rtc_init_from_efi(rdi = EFI_TIME*) -> eax = 1 valid / 0 invalid
rtc_init_from_efi:
    call rtc_efi_to_sec
    test edx,edx
    jz .bad
    mov [rtc_boot_sec],rax
    mov byte [rtc_valid],1
    mov rdi,rax
    call rtc_sec_to_dos
    mov [fat_stamp],eax
    mov eax,1
    ret
.bad:
    mov byte [rtc_valid],0
    mov dword [fat_stamp],0
    xor eax,eax
    ret

; rtc_stamp_at(rdi = elapsed_sec) -> eax = DOS stamp (or 0 if rtc_valid == 0)
rtc_stamp_at:
    xor eax,eax
    cmp byte [rtc_valid],0
    je .ret
    mov rax,[rtc_boot_sec]
    add rax,rdi
    jc .clamp
    mov rdi,rax
    jmp rtc_sec_to_dos
.clamp:
    mov rdi,RTC_MAX_SEC
    jmp rtc_sec_to_dos
.ret:
    ret

; rtc_sync_fat_stamp() - updates [fat_stamp] from boot RTC + RDTSC elapsed seconds.
; Preserves ALL general-purpose registers (safe to call from fat_ent_set).
rtc_sync_fat_stamp:
    cmp byte [rtc_valid],0
    je .fast_ret
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    rdtsc
    shl rdx,32
    or rax,rdx
    mov rcx,[rtc_boot_tsc]
    xor edi,edi                         ; elapsed_sec = 0 if TSC moved backward
    cmp rax,rcx
    jbe .conv
    sub rax,rcx                         ; delta_tsc
    mov rcx,[net_tsc_per_ms]
    test rcx,rcx
    jnz .have_hz
    mov rcx,2500000                     ; ~2.5 GHz nominal fallback before net_stack_init
.have_hz:
    imul rcx,rcx,1000                   ; ticks per second
    xor edx,edx
    div rcx                             ; rax = elapsed_sec
    mov rdi,rax
.conv:
    call rtc_stamp_at
    mov [fat_stamp],eax
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
.fast_ret:
    ret

; rtc_sec_to_ymd_hms(rdi = sec_since_1980) -> eax = YYYYMMDD, edx = HHMMSS (1-sec res)
rtc_sec_to_ymd_hms:
    push rbx
    push r12
    push r13
    push r14
    mov rax,RTC_MAX_SEC
    cmp rdi,rax
    cmova rdi,rax

    ; Split into days (r12) and seconds-of-day (r13)
    mov rax,rdi
    xor edx,edx
    mov rcx,86400
    div rcx
    mov r12,rax                         ; days
    mov r13,rdx                         ; sec_of_day (0..86399)

    ; HH*10000 + MM*100 + SS -> r14d
    mov rax,r13
    xor edx,edx
    mov ecx,3600
    div ecx                             ; eax = hour, edx = rem
    imul r14d,eax,10000
    mov eax,edx
    xor edx,edx
    mov ecx,60
    div ecx                             ; eax = minute, edx = second
    imul eax,eax,100
    add r14d,eax
    add r14d,edx                        ; r14d = HHMMSS

    ; Find year starting from 1980
    mov ebx,1980
.y_lp:
    mov edi,ebx
    call rtc_is_leap
    add eax,365
    cmp r12,rax
    jb .m_init
    sub r12,rax
    inc ebx
    jmp .y_lp

.m_init:
    mov r13d,1                          ; month = 1..12
.m_lp:
    mov edi,ebx
    mov esi,r13d
    call rtc_days_in_month
    cmp r12,rax
    jb .pack
    sub r12,rax
    inc r13d
    jmp .m_lp

.pack:
    ; YYYY*10000 + MM*100 + DD -> eax, HHMMSS -> edx
    imul eax,ebx,10000
    imul ecx,r13d,100
    add eax,ecx
    lea eax,[eax+r12d+1]
    mov edx,r14d

    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rtc_now_sec() -> rax = current sec since 1980 (clamped), edx = 1 valid / 0 invalid
rtc_now_sec:
    xor eax,eax
    xor edx,edx
    cmp byte [rtc_valid],0
    je .ret
    rdtsc
    shl rdx,32
    or rax,rdx
    mov rcx,[rtc_boot_tsc]
    xor edi,edi                         ; elapsed_sec = 0 if TSC moved backward
    cmp rax,rcx
    jbe .add
    sub rax,rcx
    mov rcx,[net_tsc_per_ms]
    test rcx,rcx
    jnz .have_hz
    mov rcx,2500000
.have_hz:
    imul rcx,rcx,1000
    xor edx,edx
    div rcx
    mov rdi,rax
.add:
    mov rax,[rtc_boot_sec]
    add rax,rdi
    jnc .ok
    mov rax,RTC_MAX_SEC
.ok:
    mov rcx,RTC_MAX_SEC
    cmp rax,rcx
    cmova rax,rcx
    mov edx,1
.ret:
    ret

; rtc_now_ymd() -> eax = YYYYMMDD (0 if rtc_valid == 0)
rtc_now_ymd:
    call rtc_now_sec
    test edx,edx
    jz .zero
    mov rdi,rax
    jmp rtc_sec_to_ymd_hms
.zero:
    xor eax,eax
    ret

; rtc_now_hms() -> eax = HHMMSS (0 if rtc_valid == 0)
rtc_now_hms:
    call rtc_now_sec
    test edx,edx
    jz .zero
    mov rdi,rax
    call rtc_sec_to_ymd_hms
    mov eax,edx
    ret
.zero:
    xor eax,eax
    ret

k_rtc_mdays:        db 31,28,31,30,31,30,31,31,30,31,30,31
