; Host ABI test for os/wm_split.inc: verifies callee-saved register preservation
; across wm_draw_focus_borders and wm_render_right_pane (.show_web_info).
bits 64
default rel
global _start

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

; Stubs for display/network/engine helpers not linked in this host test
fb_border_thick:
fb_box:
fb_glyph1x:
fb_text1x:
fb_text1x_clip:
fb_text2x:
glyph:
chat_font_cell:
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

; Count pixels drawn via fb_rect and assert every draw stays inside canvas bounds!
fb_rect:
    cmp dword [track_canvas_draws],0
    je .done
    cmp edi,APP_CANVAS_X
    jl .oob
    lea eax,[edi+edx]
    cmp eax,APP_CANVAS_X + APP_CANVAS_W
    jg .oob
    cmp esi,APP_CANVAS_Y
    jl .oob
    lea eax,[esi+ecx]
    cmp eax,APP_CANVAS_Y + APP_CANVAS_H
    jg .oob
    inc dword [canvas_rect_cnt]
.done:
    ret
.oob:
    inc dword [canvas_oob_cnt]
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
read_key_dual:
try_read_key_dual:
http_slice_eq:
    xor eax,eax
    ret

%define SENTINEL_RBX 0x1111222233334444
%define SENTINEL_RBP 0x2222333344445555
%define SENTINEL_R12 0x3333444455556666
%define SENTINEL_R13 0x4444555566667777
%define SENTINEL_R14 0x5555666677778888
%define SENTINEL_R15 0x6666777788889999

load_sentinels:
    mov rbx,SENTINEL_RBX
    mov rbp,SENTINEL_RBP
    mov r12,SENTINEL_R12
    mov r13,SENTINEL_R13
    mov r14,SENTINEL_R14
    mov r15,SENTINEL_R15
    ret

check_sentinels:
    mov rax,SENTINEL_RBX
    cmp rbx,rax
    jne .bad
    mov rax,SENTINEL_RBP
    cmp rbp,rax
    jne .bad
    mov rax,SENTINEL_R12
    cmp r12,rax
    jne .bad
    mov rax,SENTINEL_R13
    cmp r13,rax
    jne .bad
    mov rax,SENTINEL_R14
    cmp r14,rax
    jne .bad
    mov rax,SENTINEL_R15
    cmp r15,rax
    jne .bad
    xor eax,eax
    ret
.bad:
    mov eax,1
    ret

_start:
    mov dword [width],1280
    mov dword [height],800

    ; 1. wm_draw_focus_borders must preserve all callee-saved registers (incl. r14)
    call load_sentinels
    call wm_draw_focus_borders
    call check_sentinels
    test eax,eax
    jnz .fail1

    ; 2. wm_render_right_pane (.show_web_info) must preserve all callee-saved registers (incl. r14)
    mov byte [wm_right_mode],WM_MODE_APP
    mov dword [wm_active_app],0
    lea rax,[app_meta]
    mov dword [rax+AM_NAME],'w'|('e'<<8)|('b'<<16)
    mov dword [rax+AM_LANG],APP_LANG_WEB
    mov dword [rax+AM_STATUS],APP_ST_READY
    call load_sentinels
    call wm_render_right_pane
    call check_sentinels
    test eax,eax
    jnz .fail2

    ; 3. app_clip_line: clipped huge-coordinate line stays in-bounds, bounded, and preserves ABI
    mov dword [track_canvas_draws],1
    mov dword [canvas_rect_cnt],0
    mov dword [canvas_oob_cnt],0
    call load_sentinels
    mov edi,-1000000
    mov esi,100
    mov edx,1000000
    mov ecx,100
    mov r8d,0x38bdf8
    call app_clip_line
    call check_sentinels
    test eax,eax
    jnz .fail3
    cmp dword [canvas_oob_cnt],0
    jne .fail3
    cmp dword [canvas_rect_cnt],APP_CANVAS_W
    jne .fail3

    ; 4. app_clip_circle: normal circle + huge/negative radius safety + ABI preservation
    mov dword [canvas_rect_cnt],0
    call load_sentinels
    mov edi,100
    mov esi,100
    mov edx,20
    mov ecx,0xf97316
    call app_clip_circle
    call check_sentinels
    test eax,eax
    jnz .fail4
    cmp dword [canvas_oob_cnt],0
    jne .fail4
    cmp dword [canvas_rect_cnt],0
    je .fail4

    ; Huge and negative radii must reject cleanly without hanging or drawing
    mov dword [canvas_rect_cnt],0
    mov edi,100
    mov esi,100
    mov edx,1000000
    mov ecx,0xffffff
    call app_clip_circle
    mov edi,100
    mov esi,100
    mov edx,-5
    mov ecx,0xffffff
    call app_clip_circle
    cmp dword [canvas_rect_cnt],0
    jne .fail4

    ; 5. app_clip_pixel: in-bounds draws 1, out-of-bounds draws 0, ABI preserved
    mov dword [canvas_rect_cnt],0
    mov dword [canvas_oob_cnt],0
    call load_sentinels
    mov edi,10
    mov esi,20
    mov edx,0x38bdf8
    call app_clip_pixel
    call check_sentinels
    test eax,eax
    jnz .fail5
    cmp dword [canvas_oob_cnt],0
    jne .fail5
    cmp dword [canvas_rect_cnt],1
    jne .fail5
    mov edi,-1
    mov esi,20
    mov edx,0xffffff
    call app_clip_pixel
    mov edi,APP_CANVAS_W
    mov esi,20
    mov edx,0xffffff
    call app_clip_pixel
    mov edi,10
    mov esi,APP_CANVAS_H
    mov edx,0xffffff
    call app_clip_pixel
    cmp dword [canvas_rect_cnt],1
    jne .fail5

    ; 6. app_clip_fill_circle: normal, clipped edge, huge/negative radius safety + ABI
    mov dword [canvas_rect_cnt],0
    mov dword [canvas_oob_cnt],0
    call load_sentinels
    mov edi,100
    mov esi,100
    mov edx,20
    mov ecx,0x4ade80
    call app_clip_fill_circle
    call check_sentinels
    test eax,eax
    jnz .fail6
    cmp dword [canvas_oob_cnt],0
    jne .fail6
    cmp dword [canvas_rect_cnt],0
    je .fail6
    ; Partially off-canvas circle must stay strictly in-bounds
    mov edi,-5
    mov esi,5
    mov edx,15
    mov ecx,0x4ade80
    call app_clip_fill_circle
    cmp dword [canvas_oob_cnt],0
    jne .fail6
    ; Huge and negative radii rejected cleanly
    mov dword [canvas_rect_cnt],0
    mov edi,100
    mov esi,100
    mov edx,1000000
    mov ecx,0xffffff
    call app_clip_fill_circle
    mov edi,100
    mov esi,100
    mov edx,-5
    mov ecx,0xffffff
    call app_clip_fill_circle
    cmp dword [canvas_rect_cnt],0
    jne .fail6

    ; 7. app_clip_fill_tri: normal, unsorted verts, flat, off-canvas, huge coords + ABI
    mov dword [canvas_rect_cnt],0
    mov dword [canvas_oob_cnt],0
    call load_sentinels
    push qword 0xf59e0b
    mov edi,50
    mov esi,80
    mov edx,10
    mov ecx,20
    mov r8d,90
    mov r9d,30
    call app_clip_fill_tri
    add rsp,8
    call check_sentinels
    test eax,eax
    jnz .fail7
    cmp dword [canvas_oob_cnt],0
    jne .fail7
    ; Scanlines y=20..80 => 61 horizontal spans
    cmp dword [canvas_rect_cnt],61
    jne .fail7

    ; Huge coordinates (+/- 1,000,000) must clip strictly to canvas height (<= APP_CANVAS_H)
    mov dword [canvas_rect_cnt],0
    push qword 0x38bdf8
    mov edi,-1000000
    mov esi,-1000000
    mov edx,1000000
    mov ecx,-1000000
    mov r8d,0
    mov r9d,1000000
    call app_clip_fill_tri
    add rsp,8
    cmp dword [canvas_oob_cnt],0
    jne .fail7
    cmp dword [canvas_rect_cnt],APP_CANVAS_H
    jne .fail7

    ; Completely off-canvas triangle draws 0 rects
    mov dword [canvas_rect_cnt],0
    push qword 0xffffff
    mov edi,-100
    mov esi,-100
    mov edx,-10
    mov ecx,-20
    mov r8d,-50
    mov r9d,-5
    call app_clip_fill_tri
    add rsp,8
    cmp dword [canvas_rect_cnt],0
    jne .fail7

    xor edi,edi
    jmp .exit
.fail1:
    mov edi,1
    jmp .exit
.fail2:
    mov edi,2
    jmp .exit
.fail3:
    mov edi,3
    jmp .exit
.fail4:
    mov edi,4
    jmp .exit
.fail5:
    mov edi,5
    jmp .exit
.fail6:
    mov edi,6
    jmp .exit
.fail7:
    mov edi,7
.exit:
    mov eax,60
    syscall

section .rodata
k_tui_brand:        db 'llm.asm',0
k_st_online:        db 'ONLINE',0
k_st_prefill:       db 'PREFILL',0
k_st_decode:        db 'DECODE',0
k_web_ui_html:      db '<html></html>',0
K_WEB_UI_HTML_LEN   equ $ - k_web_ui_html - 1
%include "os/os_data.inc"

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
track_canvas_draws: resd 1
canvas_rect_cnt:    resd 1
canvas_oob_cnt:     resd 1
