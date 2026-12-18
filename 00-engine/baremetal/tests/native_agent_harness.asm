; native_agent_harness.asm — Host test binary exercising the REAL os/agent_harness.inc
; (M5 JSON escaping for model/app/doc names in tool responses).
;
; Usage:
;   test_agent_harness inspect_os    -> writes agent_tool_resp JSON to stdout
;   test_agent_harness app_list      -> writes agent_tool_resp JSON to stdout
;   test_agent_harness app_read      -> writes agent_tool_resp JSON to stdout
;   test_agent_harness doc_read      -> writes agent_tool_resp JSON to stdout
;   test_agent_harness app_run       -> writes agent_tool_resp JSON to stdout
;   test_agent_harness app_write_web -> writes agent_tool_resp JSON to stdout
;   test_agent_harness app_write_c   -> writes agent_tool_resp JSON to stdout
bits 64
default rel
global _start

%define QWEN35_ENGINE
%define HM_CTX_POS          0
%define HM_CTX_MAX          8
%define HM_CUR_TPS10        16
%define HM_PEAK_TPS10       24
%define HM_TOTAL_GEN        32
%define HM_TURNS            40
%define HM_INFERRING        80
%define HM_THINK_ON         84
%define HM_IS_35B           88
%define CHAT_FONT_MEDIUM    1
%define CHAT_FONT_LARGE     2
%define WM_MODE_HUD         0
%define WM_MODE_APPS        1
%define WM_MODE_APP         2
%define WM_FOCUS_CHAT       0
%define WM_FOCUS_RIGHT      1
%define KEY_TAB             9
%define KEY_CTRL_W          23
%define KEY_ESC             27
%define KEY_F1              0x91
%define KEY_F2              0x92
%define KEY_F3              0x93
%define HREQ_MSGS_PTR       0
%define HREQ_MSG_COUNT      8
%define HREQ_MAX_TOKENS     16
%define HREQ_STREAM_CB      24
%define HREQ_CB_CTX         32
%define HREQ_TEMP_MILLI     40
%define HREQ_TOP_P_MILLI    44
%define HREQ_TOP_K          48
%define HREQ_SEED_SET       52
%define HREQ_SEED           56
%define HSTAT_PROMPT_TOKS   0
%define HSTAT_COMP_TOKS     8
%define HSTAT_TPS10         16
%define HSTAT_FINISH        24
%define WEB_UI_RAM_CAP      65536
%define TC_META_CODE_LEN    0

%include "build/app_fs_defs.inc"
%include "net/tcp_layout.inc"

section .text
%include "net/http_buf.inc"
%include "hal/llm_ops.inc"
%include "os/theme.inc"
%include "os/chat_families.inc"
%include "os/doc_fs.inc"
%include "os/agent_harness.inc"

; Minimal helpers normally in http_openai.inc / tiny_c.inc
http_slice_eq:
    push rsi
    push rdx
    push rcx
    mov rcx,rsi
    xor eax,eax
.lp:
    test rcx,rcx
    jz .end
    mov al,[rdi]
    cmp al,[rdx]
    jne .no
    test al,al
    jz .no
    inc rdi
    inc rdx
    dec rcx
    jmp .lp
.end:
    cmp byte [rdx],0
    jne .no
    mov eax,1
    pop rcx
    pop rdx
    pop rsi
    ret
.no:
    xor eax,eax
    pop rcx
    pop rdx
    pop rsi
    ret

http_istarts:
    xor eax,eax
    ret

tc_streq:
    xor eax,eax
    ret

json_skip_ws:
.lp:
    cmp rsi,r15
    jae .done
    mov al,[rsi]
    cmp al,' '
    je .adv
    cmp al,9
    je .adv
    cmp al,10
    je .adv
    cmp al,13
    je .adv
    ret
.adv:
    inc rsi
    jmp .lp
.done:
    ret

json_parse_string:
    mov rax,-1
    ret

json_skip_value:
    ret

; Minimal app_fs stand-in backed by app_meta + fixture_app_src
app_meta_ptr:
    mov eax,edi
    shl rax,8
    lea rcx,[app_meta]
    add rax,rcx
    ret

app_src_ptr:
    lea rax,[fixture_app_src]
    ret

app_fs_find:
    ; Return slot 0 if ag_arg_name matches app_meta[0]
    lea rcx,[app_meta]
    xor eax,eax
.lp:
    cmp eax,esi
    jae .end
    mov dl,[rdi+rax]
    cmp dl,[rcx+rax]
    jne .no
    inc eax
    jmp .lp
.end:
    cmp byte [rcx+rax],0
    jne .no
    xor eax,eax
    ret
.no:
    mov eax,-1
    ret

app_fs_write:
    ; Copy name (rdi, esi) into app_meta[0], set lang=r8d, status=READY, code_len=42
    push rbx
    lea rbx,[app_meta]
    mov ecx,esi
    cmp ecx,62
    jbe .ok_l
    mov ecx,62
.ok_l:
    push rdi
    push rsi
    mov rsi,rdi
    mov rdi,rbx
    rep movsb
    mov byte [rdi],0
    pop rsi
    pop rdi
    mov [rbx+AM_LANG],r8d
    mov dword [rbx+AM_STATUS],APP_ST_READY
    mov dword [rbx+AM_TC_META+TC_META_CODE_LEN],42
    xor eax,eax
    pop rbx
    ret

app_fs_delete_named:
    xor eax,eax
    xor edx,edx
    xor ecx,ecx
    ret

app_fs_init:
    ret

; Stubs for UI / OS / net / compaction hooks referenced by agent_harness.inc
net_fmt_ip:
    mov rax,'10.0.0.1'
    mov [rdi],rax
    mov byte [rdi+8],0
    ret

http_tools_allowed:
    mov eax,1
    ret

net_poll_rx_only:
    inc dword [net_poll_calls]
    ret

bmlog_flush:
compact_clear_tail:
compact_init:
compact_parse_cmd:
compact_run:
compact_should_auto:
compact_tail_append_asst:
compact_tail_begin_turn:
compact_tail_finish_turn:
hf_err_text:
hf_fetch:
hf_format:
http_apply_sampling:
http_register_engine:
http_restore_sampling:
net_arp_announce:
net_print_status:
poweroff:
reboot:
tui_hud_refresh:
wm_bg_pump:
wm_chat_emit:
wm_chat_nl:
wm_chat_print_u64:
wm_chat_putn:
wm_chat_puts:
wm_chat_set_tag:
wm_clear_chat:
wm_draw_chat_mode_chip:
wm_draw_focus_borders:
wm_draw_topbar:
wm_init:
wm_read_chat_line:
wm_redraw_all:
wm_render_right_pane:
wm_toggle_focus:
    xor eax,eax
    ret

mock_refresh_info:
    ; LLM_OPS_GET_INFO(rdi=out_info_ptr)
    lea rax,[hostile_model_name]
    mov [rdi+LLM_INFO_NAME_PTR],rax
    lea rax,[hostile_arch_name]
    mov [rdi+LLM_INFO_ARCH_PTR],rax
    ret

; Helper: copy NUL-terminated string rsi -> rdi, returns length in eax
copy_zstr:
    xor eax,eax
.lp:
    mov dl,[rsi+rax]
    mov [rdi+rax],dl
    test dl,dl
    jz .done
    inc eax
    jmp .lp
.done:
    ret

; Helper: exact C string compare rdi vs rsi -> eax = 1 equal / 0 not
cstr_eq:
    xor ecx,ecx
.lp:
    mov al,[rdi+rcx]
    cmp al,[rsi+rcx]
    jne .no
    test al,al
    jz .yes
    inc ecx
    jmp .lp
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

_start:
    cld
    cmp qword [rsp],2
    jb fail

    ; Set up mock LLM ops & theme & chat family
    call os_theme_init
    lea rax,[mock_refresh_info]
    mov [llm_ops_table+LLM_OPS_GET_INFO],rax
    lea rax,[chat_fam_table]
    mov [agent_fam_ptr],rax
    mov qword [m1_usable_fb], 1024 << 20

    ; Populate app slot 0 with hostile name: bad"app\1\n
    lea rdi,[app_meta]
    lea rsi,[hostile_app_name]
    call copy_zstr
    mov dword [app_meta+AM_LANG],APP_LANG_C
    mov dword [app_meta+AM_STATUS],APP_ST_READY
    mov dword [app_meta+AM_SRC_LEN],10
    mov byte [wm_right_mode],WM_MODE_APP
    mov dword [wm_active_app],0

    ; Populate doc slot 0 directly with hostile name: bad"doc\2\t
    lea rdi,[doc_meta]
    lea rsi,[hostile_doc_name]
    call copy_zstr
    mov dword [doc_meta+DM_LEN],8
    lea rdi,[doc_pool]
    lea rsi,[fixture_doc_text]
    mov ecx,8
    rep movsb

    ; Dispatch based on argv[1]
    mov r12,[rsp+16]

    mov rdi,r12
    lea rsi,[k_cmd_inspect]
    call cstr_eq
    test eax,eax
    jnz .run_inspect

    mov rdi,r12
    lea rsi,[k_cmd_applist]
    call cstr_eq
    test eax,eax
    jnz .run_applist

    mov rdi,r12
    lea rsi,[k_cmd_appread]
    call cstr_eq
    test eax,eax
    jnz .run_appread

    mov rdi,r12
    lea rsi,[k_cmd_docread]
    call cstr_eq
    test eax,eax
    jnz .run_docread

    mov rdi,r12
    lea rsi,[k_cmd_apprun]
    call cstr_eq
    test eax,eax
    jnz .run_apprun

    mov rdi,r12
    lea rsi,[k_cmd_appwrite_web]
    call cstr_eq
    test eax,eax
    jnz .run_appwrite_web

    mov rdi,r12
    lea rsi,[k_cmd_appwrite_c]
    call cstr_eq
    test eax,eax
    jnz .run_appwrite_c

    jmp fail

.run_inspect:
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_inspect]
    call copy_zstr
    mov [ag_tool_name_len],eax
    jmp .exec_and_dump

.run_applist:
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_app_list]
    call copy_zstr
    mov [ag_tool_name_len],eax
    jmp .exec_and_dump

.run_appread:
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_app_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_app_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    jmp .exec_and_dump

.run_docread:
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_doc_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_doc_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    jmp .exec_and_dump

.run_apprun:
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_app_run]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_app_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    jmp .exec_and_dump

.run_appwrite_web:
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_app_write]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_app_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_lang]
    lea rsi,[k_aj_web]
    call copy_zstr
    mov [ag_arg_lang_len],eax
    jmp .exec_and_dump

.run_appwrite_c:
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_app_write]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_app_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_lang]
    lea rsi,[k_lang_c]
    call copy_zstr
    mov [ag_arg_lang_len],eax
    jmp .exec_and_dump

.exec_and_dump:
    call agent_exec_tool
    mov rdx,rax                         ; length of JSON in agent_tool_resp
    mov eax,1                           ; sys_write
    mov edi,1                           ; stdout
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

fail:
    mov edi,1
    mov eax,60
    syscall

section .rodata
%include "os/os_data.inc"
hostile_model_name: db 'bad"model\3',13,10,1,0
hostile_arch_name:  db 'bad"arch\4',9,0
hostile_app_name:   db 'bad"app\1',10,0
hostile_doc_name:   db 'bad"doc\2',9,0
fixture_app_src:    db 'int x = 1;',0
fixture_doc_text:   db 'hello ok',0
k_cmd_inspect:      db 'inspect_os',0
k_cmd_applist:      db 'app_list',0
k_cmd_appread:      db 'app_read',0
k_cmd_docread:      db 'doc_read',0
k_cmd_apprun:       db 'app_run',0
k_cmd_appwrite_web: db 'app_write_web',0
k_cmd_appwrite_c:   db 'app_write_c',0
k_lang_c:           db 'c',0

section .bss
alignb 8
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
net_poll_calls:     resd 1
