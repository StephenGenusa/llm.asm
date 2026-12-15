; ============================================================================
; bmlog.inc - persistent boot log in a UEFI variable (survives reboot)
;
; Every console/serial character (emit_serial_only) is copied into RAM: the
; first BMLOG_HEAD bytes are kept as-is and everything goes through a
; BMLOG_RING-byte ring. bmlog_flush writes "the head + the newest tail" to the
; non-volatile UEFI variable LlmAsmLog through runtime SetVariable, which still
; works after ExitBootServices (the runtime regions stay identity-mapped; see
; build_tables, which also maps runtime MMIO such as the SPI flash controller).
;
; Read it back from Linux with scripts/read_bm_log.sh.
;
; Variable layout: 32-byte header, then text.
;   +0  'LLMLOG01'   +8 u64 total bytes logged   +16 u64 flush number
;   +24 u32 head bytes included   +28 u32 1 if bytes were skipped after the head
;
; Automatic flushes (bmlog_auto_flush) only in builds with BM_LOG (make LOG=1 or
; DIAG=1); otherwise only the shell command `savelog` writes the variable.
; Automatic flushes happen at milestones (before the engine starts, after the engine's
; diag), on /reboot and /shutdown, and in halt (fail / CPU exception). In chat,
; /savelog saves on demand. At most BMLOG_MAX_FLUSHES per boot, to bound NVRAM
; flash writes. There is no periodic flush: SetVariable runs with interrupts off
; and a flash write can take seconds, which froze the keyboard mid-chat.
; ============================================================================
; BMLOG_HEAD, BMLOG_RING, BMLOG_CAP_BIG size the buffers in state.inc (defined there)
BMLOG_HDR           equ 32
BMLOG_CAP_SMALL     equ 7936                ; fallback that fits an 8 KiB variable limit
BMLOG_MAX_FLUSHES   equ 24
BMLOG_ATTRS         equ 7                   ; NON_VOLATILE | BOOTSERVICE | RUNTIME
EFI_RT_SET_VARIABLE equ 88

; al = character. Preserves everything.
bmlog_putc:
    cmp al,13
    je .ret
    push rcx
    push rdx
    mov rcx,[bmlog_total]
    cmp rcx,BMLOG_HEAD
    jae .ring
    lea rdx,[bmlog_head]
    mov [rdx+rcx],al
.ring:
    push rcx
    and ecx,BMLOG_RING-1
    lea rdx,[bmlog_ring]
    mov [rdx+rcx],al
    pop rcx
    inc rcx
    mov [bmlog_total],rcx
    pop rdx
    pop rcx
.ret:
    ret

; Milestone / failure flush: a no-op unless built with BM_LOG.
bmlog_auto_flush:
%ifdef BM_LOG
    jmp bmlog_flush
%else
    ret
%endif

; Shell command: save now and print the firmware status (0 = saved).
bmlog_cmd:
    call bmlog_flush
    say k_bmlog_st
    mov rax,[bmlog_status]
    call hex
    jmp nl

; Write the log to the LlmAsmLog UEFI variable. Preserves all registers and the
; FPU/SSE state; runs the firmware on its own stack with interrupts off.
bmlog_flush:
    cmp qword [bmlog_rt],0
    je .ret
    cmp byte [bmlog_busy],0
    jne .ret
    cmp dword [bmlog_flushes],BMLOG_MAX_FLUSHES
    jae .ret
    mov byte [bmlog_busy],1
    pushfq
    cli
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push rbp
    push r8
    push r9
    push r10
    push r11
    push r12
    push r13
    push r14
    push r15
    fxsave [bmlog_fx]
    mov [bmlog_saved_rsp],rsp
    lea rsp,[bmlog_stack_top]
    cld
    mov ebp,[bmlog_cap]
.again:
    call bmlog_compose                  ; rax = bytes in bmlog_out (cap ebp)
    lea rcx,[bmlog_var_name]
    lea rdx,[bmlog_var_guid]
    mov r8d,BMLOG_ATTRS
    mov r9,rax
    lea rax,[bmlog_out]
    sub rsp,48
    mov [rsp+32],rax
    mov rax,[bmlog_rt]
    call [rax+EFI_RT_SET_VARIABLE]
    add rsp,48
    mov [bmlog_status],rax
    test rax,rax
    jz .ok
    cmp ebp,BMLOG_CAP_SMALL             ; too big for this firmware? retry once smaller
    je .done
    mov ebp,BMLOG_CAP_SMALL
    mov [bmlog_cap],ebp
    jmp .again
.ok:
    mov rax,[bmlog_total]
    mov [bmlog_flushed_total],rax
.done:
    inc dword [bmlog_flushes]
    mov rsp,[bmlog_saved_rsp]
    fxrstor [bmlog_fx]
    pop r15
    pop r14
    pop r13
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rbp
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    popfq
    mov byte [bmlog_busy],0
.ret:
    ret

; ebp = capacity -> rax = bytes written to bmlog_out (header + head + tail).
bmlog_compose:
    lea rdi,[bmlog_out]
    mov rax,'LLMLOG01'
    mov [rdi],rax
    mov rax,[bmlog_total]
    mov [rdi+8],rax
    mov eax,[bmlog_flushes]
    inc eax
    mov [rdi+16],rax
    mov r12,[bmlog_total]               ; T
    mov r13,r12
    cmp r13,BMLOG_HEAD
    jbe .h
    mov r13d,BMLOG_HEAD                 ; head bytes = min(T, HEAD)
.h:
    mov eax,ebp
    sub eax,BMLOG_HDR
    cmp r13,rax
    jbe .h2
    mov r13,rax                         ; never more head than fits
.h2:
    mov [rdi+24],r13d
    mov r14,rax
    sub r14,r13                         ; room for the tail
    mov r15,r12
    sub r15,r13                         ; bytes after the head
    xor eax,eax
    cmp r15,r14
    jbe .fits
    mov r15,r14                         ; keep only the newest r15 bytes
    mov eax,1
.fits:
    mov [rdi+28],eax
    add rdi,BMLOG_HDR
    lea rsi,[bmlog_head]
    mov rcx,r13
    rep movsb
    mov rbx,r12
    sub rbx,r15                         ; first tail byte index
    lea rsi,[bmlog_ring]
.tail:
    cmp rbx,r12
    jae .end
    mov rdx,rbx
    and edx,BMLOG_RING-1
    mov al,[rsi+rdx]
    stosb
    inc rbx
    jmp .tail
.end:
    lea rax,[bmlog_out]
    sub rdi,rax
    mov rax,rdi
    ret
