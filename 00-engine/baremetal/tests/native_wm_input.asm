; native_wm_input.asm — Host TDD shared library exercising the REAL os/wm_split.inc
; wm_read_chat_line (prompt history Up/Down + cursor line editing Left/Right/Home/End/Del/Ctrl+U/K).
bits 64
default rel

%define QWEN35_ENGINE
%define HM_CUR_TPS10        0
%define HM_CTX_POS          8
%define HM_CTX_MAX          16
%define HM_INFERRING        24
%include "net/tcp_layout.inc"
%include "hal/llm_ops.inc"
%include "os/chat_families.inc"

section .text
%include "os/theme.inc"
%include "os/tiny_c.inc"
%include "os/doc_fs.inc"
%include "os/lib_fs.inc"
%include "os/app_fs.inc"
%include "os/wm_split.inc"

; Exported C-callable test entry points
global test_wm_reset
global test_wm_feed_line
global test_wm_get_chat_log
global test_wm_get_view_off
global test_wm_push_chat_lines

; void test_wm_reset(void)
test_wm_reset:
    mov dword [width],1280
    mov dword [height],800
    mov byte [draw_enabled],0
    call wm_init
    mov dword [chat_log_head],0
    mov dword [chat_log_count],0
    mov dword [chat_view_off],0
    mov qword [chat_log_seq],0
    mov qword [chat_view_anchor],0
    mov byte [wm_focus],WM_FOCUS_CHAT
    ret

; void test_wm_push_chat_lines(int n) -- pushes n dummy lines so scrollback can scroll
test_wm_push_chat_lines:
    push rbx
    mov ebx,edi
.lp:
    test ebx,ebx
    jle .done
    mov al,'L'
    call wm_chat_log_push
    mov al,10
    call wm_chat_log_push
    dec ebx
    jmp .lp
.done:
    pop rbx
    ret

; int test_wm_feed_line(const uint8_t *keys, int nkeys, char *out_buf, int max_len)
; Feeds scripted keycodes through read_key_dual into REAL wm_read_chat_line.
test_wm_feed_line:
    push rbx
    mov [key_script_ptr],rdi
    mov [key_script_len],esi
    mov dword [key_script_pos],0
    mov rdi,rdx
    mov esi,ecx
    call wm_read_chat_line
    pop rbx
    ret

; int test_wm_get_chat_log(char *dst, int cap) -> copies chat_log_buf chars (NUL-terminated)
test_wm_get_chat_log:
    push rbx
    push r12
    mov r12,rdi
    mov ecx,[chat_log_count]
    dec esi
    cmp ecx,esi
    jbe .ok_c
    mov ecx,esi
.ok_c:
    mov ebx,[chat_log_head]
    sub ebx,ecx
    and ebx,CHAT_LOG_MASK
    xor eax,eax
    lea r8,[chat_log_buf]
.cp:
    cmp eax,ecx
    jae .done
    mov dl,[r8+rbx*2]
    mov [r12+rax],dl
    inc ebx
    and ebx,CHAT_LOG_MASK
    inc eax
    jmp .cp
.done:
    mov byte [r12+rax],0
    pop r12
    pop rbx
    ret

; int test_wm_get_view_off(void)
test_wm_get_view_off:
    mov eax,[chat_view_off]
    ret

; Scripted read_key_dual: returns next scripted key, or Enter (13) at EOF so tests never hang.
read_key_dual:
    mov ecx,[key_script_pos]
    cmp ecx,[key_script_len]
    jae .eof
    mov rdx,[key_script_ptr]
    movzx eax,byte [rdx+rcx]
    inc ecx
    mov [key_script_pos],ecx
    ret
.eof:
    mov eax,13
    ret

; Minimal display/network stubs (same as native_wm_abi.asm)
chat_font_cell:
    mov eax,8
    mov edx,16
    ret

fb_border_thick:
fb_box:
fb_glyph1x:
fb_rect:
fb_text1x:
fb_text1x_clip:
fb_text2x:
glyph:
emit:
emit_serial_only:
gpu_restore_bar1_fb:
tui_draw_hud_cards:
tui_hud_refresh:
tui_hud_refresh_cards:
tui_probe_hw_info:
http_buf_fixed1:
http_buf_u64:
tui_fmt_s64:
tui_fmt_u64:
    ret

http_buf_puts:
.lp:
    cmp rdi,r14
    jae .done
    mov al,[rsi]
    test al,al
    jz .done
    mov [rdi],al
    inc rdi
    inc rsi
    jmp .lp
.done:
    ret

net_fmt_ip:
    mov byte [rdi],'0'
    mov byte [rdi+1],0
    ret

net_now_ms:
try_read_key_dual:
http_slice_eq:
    xor eax,eax
    ret

section .rodata
k_tui_brand:        db 'llm.asm',0
k_st_online:        db 'ONLINE',0
k_st_prefill:       db 'PREFILL',0
k_st_decode:        db 'DECODE',0
k_web_ui_html:      db '<html></html>',0
K_WEB_UI_HTML_LEN   equ $ - k_web_ui_html - 1
%include "os/os_data.inc"

section .bss
alignb 8
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
key_script_ptr:     resq 1
key_script_len:     resd 1
key_script_pos:     resd 1
