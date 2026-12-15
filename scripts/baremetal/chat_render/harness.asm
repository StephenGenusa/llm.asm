; Host harness for the bare-metal chat pane: the real console.inc / theme.inc /
; wm_split.inc drawing into a RAM framebuffer, dumped as PPM frames. Build and run
; with run.sh next to this file (it generates macros.inc, fontdata.inc, stubs.inc).
bits 64
default rel
%define QWEN35_ENGINE
%include "macros.inc"
%define HM_CUR_TPS10 0
%define HM_CTX_POS 8
%define HM_CTX_MAX 16
%define HM_INFERRING 24
%include "net/tcp_layout.inc"
%include "hal/llm_ops.inc"
%include "os/chat_families.inc"
global _start
section .text
%include "console.inc"
%include "os/theme.inc"
%include "os/wm_split.inc"
%include "stubs.inc"

; fb_rect(edi=x, esi=y, edx=w, ecx=h, r8d=color)
fb_rect:
    push rbx
    mov r9d,esi
.row:
    mov eax,r9d
    imul eax,1280
    add eax,edi
    lea rbx,[fbmem]
    lea rbx,[rbx+rax*4]
    mov r10d,edx
.px:
    mov [rbx],r8d
    add rbx,4
    dec r10d
    jnz .px
    inc r9d
    dec ecx
    jnz .row
    pop rbx
    ret

; rsi = path
dump:
    push rbx
    mov eax,2
    mov rdi,rsi
    mov esi,0x241
    mov edx,0o644
    syscall
    mov rbx,rax
    mov eax,1
    mov rdi,rbx
    lea rsi,[ppm_hdr]
    mov edx,ppm_hdr_len
    syscall
    lea rsi,[fbmem]
    lea rdi,[rgb]
    mov ecx,1280*800
.cv:
    mov eax,[rsi]
    mov edx,eax
    shr edx,16
    mov [rdi],dl
    mov [rdi+1],ah
    mov [rdi+2],al
    add rsi,4
    add rdi,3
    dec ecx
    jnz .cv
    mov eax,1
    mov rdi,rbx
    lea rsi,[rgb]
    mov edx,1280*800*3
    syscall
    mov eax,3
    mov rdi,rbx
    syscall
    pop rbx
    ret

%macro KEY 2
    mov edi,%1
    call wm_chat_scroll_key
    lea rsi,[%2]
    call dump
%endmacro

_start:
    lea rax,[fbmem]
    mov [fb],rax
    mov dword [stride],1280
    mov dword [width],1280
    mov dword [height],800
    mov qword [fb_size],1280*800*4
    mov byte [draw_enabled],1
    mov byte [tui_active],1
    call os_theme_init
    mov byte [chat_font],CHAT_FONT_SMALL
    ; pane + live replay setup (like wm_redraw_all / wm_clear_chat)
    xor edi,edi
    xor esi,esi
    mov edx,1280
    mov ecx,800
    mov r8d,0x00303030
    call fb_rect
    call wm_clear_chat
    call wm_chat_replay
    ; 300 numbered lines, every 7th long enough to wrap
    mov r12d,1
.ln:
    mov edi,CTAG_TEXT
    test r12d,1
    jz .t
    mov edi,CTAG_AI
.t:
    call wm_chat_set_tag
    lea rdi,[k_line]
    call wm_chat_puts
    mov eax,r12d
    call put_dec
    mov eax,r12d
    xor edx,edx
    mov ecx,7
    div ecx
    test edx,edx
    jnz .short
    lea rdi,[k_long]
    call wm_chat_puts
.short:
    call wm_chat_nl
    inc r12d
    cmp r12d,300
    jbe .ln
    lea rsi,[p_live]
    call dump
    KEY KEY_PGUP, p_pgup1
    KEY KEY_PGUP, p_pgup2
    ; output while scrolled must not draw
    lea rdi,[k_new]
    call wm_chat_puts
    lea rsi,[p_newout]
    call dump
    KEY KEY_HOME, p_home
    KEY KEY_PGDN, p_pgdn
    KEY KEY_END, p_end
    mov byte [chat_font],CHAT_FONT_LARGE
    KEY KEY_PGUP, p_large
    mov eax,60
    xor edi,edi
    syscall

put_dec:
    sub rsp,24
    lea rdi,[rsp+20]
    mov byte [rdi],0
    mov ecx,10
.d:
    xor edx,edx
    div ecx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test eax,eax
    jnz .d
    call wm_chat_puts
    add rsp,24
    ret

section .data
%include "fontdata.inc"
chat_font_tab: db 1,1,8,10, 1,2,8,18, 2,2,16,18
%include "os/os_data.inc"
k_line: db "line ",0
k_long: db " - this one is long enough to wrap onto a second display line in the small font, and more in large",0
k_new: db "NEW OUTPUT WHILE SCROLLED",10,0
p_live: db "0_live.ppm",0
p_pgup1: db "1_pgup.ppm",0
p_pgup2: db "2_pgup2.ppm",0
p_newout: db "3_newout.ppm",0
p_home: db "4_home.ppm",0
p_pgdn: db "5_pgdn.ppm",0
p_end: db "6_end.ppm",0
p_large: db "7_large_pgup.ppm",0
ppm_hdr: db "P6",10,"1280 800",10,"255",10
ppm_hdr_len equ $-ppm_hdr
section .bss
fbmem: resd 1280*800
rgb: resb 1280*800*3
chat_log_buf: resb (1<<20)*2
