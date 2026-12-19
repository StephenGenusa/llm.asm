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
;   test_agent_harness stream_ov_big -> tests >32 KiB <tool_call>...</tool_call> recovery
;   test_agent_harness stream_ov_bnd -> tests </tool_call> straddling 32767-byte boundary
;   test_agent_harness http_poll     -> tests net_poll_rx_only runs during HTTP <tool_call>
bits 64
default rel
global _start

%define QWEN35_ENGINE
%define USB_MSC
%define FAT_OK              0
%define FAT_E_NOTFOUND      4
%define FAT_E_NOTMOUNTED    11
%define APP_ST_SAVED        1
%define APP_STORE_ONLY_MAX  24
%define APP_STORE_ONLY_SZ   34
%define APP_STORE_CAP       16512
%define APP_STORE_PAGE      64
%define APP_E_COMPILE       22
%define CHAT_ENT_SZ         128
%define CHAT_LIST_MAX       24
%define CHAT_CHK_CAP        12416
%define CHAT_TXT_CAP        65664
%define CHAT_KIND_CHK       0
%define CHAT_KIND_TXT       1
%define CHAT_E_CLASH        20
%define CHAT_E_EMPTY        21
%define CHAT_ENT_KIND       0
%define CHAT_ENT_NLEN       1
%define CHAT_ENT_PLEN       2
%define CHAT_ENT_SIZE       4
%define CHAT_ENT_STAMP      8
%define CHAT_ENT_NAME       12
%define CHAT_ENT_PREV       44
%define CHAT_CMD_NONE       0
%define CHAT_CMD_LIST       1
%define CHAT_CMD_SAVE_ON    2
%define CHAT_CMD_SAVE_OFF   3
%define CHAT_CMD_SAVE       4
%define CHAT_CMD_LOAD       5
%define CHAT_CMD_DELETE     6
%define CHAT_CMD_USAGE      7
%define CHAT_CMD_TRANSCRIPT 8
%define CHAT_CMD_TR_USAGE   9
%define CHAT_LOG_CAP        1024
%define CHAT_LOG_MASK       1023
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
    cmp dword [use_large_fixture],0
    jne .large
    lea rax,[fixture_app_src]
    ret
.large:
    lea rax,[large_text_buf]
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
    ; Copy name (rdi, esi) into app_meta[0], save code (rdx, ecx) into written_code_buf,
    ; set lang=r8d, status=READY, code_len=42
    push rbx
    push r12
    push r13
    mov r12,rdx
    mov r13d,ecx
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
    ; Save written code bytes (up to 4095 bytes) for app_patch assertions
    mov ecx,r13d
    cmp ecx,4095
    jbe .wc_ok
    mov ecx,4095
.wc_ok:
    mov [written_code_len],ecx
    test ecx,ecx
    jz .wc_nul
    push rdi
    push rsi
    lea rdi,[written_code_buf]
    mov rsi,r12
    rep movsb
    mov byte [rdi],0
    pop rsi
    pop rdi
    jmp .wc_done
.wc_nul:
    mov byte [written_code_buf],0
.wc_done:
    mov [rbx+AM_LANG],r8d
    mov dword [rbx+AM_STATUS],APP_ST_READY
    mov dword [rbx+AM_TC_META+TC_META_CODE_LEN],42
    xor eax,eax
    pop r13
    pop r12
    pop rbx
    ret

app_fs_delete_named:
    xor eax,eax
    xor edx,edx
    xor ecx,ecx
    ret

app_fs_init:
    ret

; Stubs for UI / OS / net / compaction / app_store / chat_store hooks
app_store_err_text:
    lea rsi,[k_stub_err]
    ret
app_store_load:
app_store_load_doc:
app_store_rename:
app_store_save:
app_store_save_all:
app_store_save_doc:
app_store_scan:
app_store_unload:
    xor eax,eax
    xor edx,edx
    xor ecx,ecx
    ret

; Mock chat_store backend for testing agent_harness tool JSON serialization
chat_store_init:
    mov byte [chat_save_auto],0
    ret

chat_store_list:
    ; Populate 2 entries (checkpoint + transcript) with hostile quotes/backslashes & real date stamp
    push rbx
    mov rbx,rdi
    ; Entry 0: checkpoint
    mov byte [rbx+CHAT_ENT_KIND],CHAT_KIND_CHK
    mov dword [rbx+CHAT_ENT_SIZE],321
    ; 2026-12-18 23:15 -> ((46<<9)|(12<<5)|18)<<16 | ((23<<11)|(15<<5)) = 0x5D92B9E0
    mov dword [rbx+CHAT_ENT_STAMP],0x5D92B9E0
    lea rdi,[rbx+CHAT_ENT_NAME]
    lea rsi,[hostile_chk_name]
    call copy_zstr
    mov [rbx+CHAT_ENT_NLEN],al
    lea rdi,[rbx+CHAT_ENT_PREV]
    lea rsi,[hostile_chk_prev]
    call copy_zstr
    mov [rbx+CHAT_ENT_PLEN],al
    ; Entry 1: transcript
    add rbx,CHAT_ENT_SZ
    mov byte [rbx+CHAT_ENT_KIND],CHAT_KIND_TXT
    mov dword [rbx+CHAT_ENT_SIZE],4096
    mov dword [rbx+CHAT_ENT_STAMP],0x5D9343C0 ; 2026-12-19 08:30
    lea rdi,[rbx+CHAT_ENT_NAME]
    lea rsi,[k_tr_name]
    call copy_zstr
    mov [rbx+CHAT_ENT_NLEN],al
    lea rdi,[rbx+CHAT_ENT_PREV]
    lea rsi,[k_tr_prev]
    call copy_zstr
    mov [rbx+CHAT_ENT_PLEN],al
    xor eax,eax
    mov edx,2
    pop rbx
    ret

chat_store_load_chk:
    ; Copy fixture_chk_body (or large_text_buf when use_large_fixture!=0) into rdi
    push rdi
    cmp dword [use_large_fixture],0
    jne .large_chk
    lea rsi,[fixture_chk_body]
    call copy_zstr
    pop rdi
    mov edx,eax
    xor eax,eax
    ret
.large_chk:
    lea rsi,[large_text_buf]
    mov ecx,4000
    rep movsb
    mov byte [rdi],0
    pop rdi
    mov edx,4000
    xor eax,eax
    ret

chat_store_save_chk:
    ; Copy "SNAK1234.CHK" into chat_store_fname and return 0
    push rdi
    push rsi
    lea rdi,[chat_store_fname]
    lea rsi,[k_mock_chk_file]
    call copy_zstr
    pop rsi
    pop rdi
    xor eax,eax
    ret

chat_store_save_txt:
chat_store_delete:
chat_store_extract_log:
chat_store_parse_cmd:
    xor eax,eax
    xor edx,edx
    xor ecx,ecx
    ret

chat_store_err_text:
    lea rsi,[k_stub_err]
    ret

chat_store_fmt_date:
    ; Minimal stub formatter matching 2026-12-18 23:15 / 2026-12-19 08:30
    push rdi
    push rsi
    mov eax,edi
    mov rdi,rsi
    lea rsi,[k_fmt_d1]
    cmp eax,0x5D92B9E0
    je .cp_d
    lea rsi,[k_fmt_d2]
.cp_d:
    call copy_zstr
    pop rsi
    pop rdi
    ret

compact_build_checkpoint:
    ; Copy fixture_chk_body into rdi -> rax=len
    lea rsi,[fixture_chk_body]
    call copy_zstr
    ret

compact_restore_checkpoint:
    mov eax,1
    ret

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

    mov rdi,r12
    lea rsi,[k_cmd_stream_ov_big]
    call cstr_eq
    test eax,eax
    jnz run_stream_ov_big

    mov rdi,r12
    lea rsi,[k_cmd_stream_ov_bnd]
    call cstr_eq
    test eax,eax
    jnz run_stream_ov_bnd

    mov rdi,r12
    lea rsi,[k_cmd_http_poll]
    call cstr_eq
    test eax,eax
    jnz run_http_poll

    mov rdi,r12
    lea rsi,[k_cmd_chat_list]
    call cstr_eq
    test eax,eax
    jnz run_chat_list

    mov rdi,r12
    lea rsi,[k_cmd_chat_read]
    call cstr_eq
    test eax,eax
    jnz run_chat_read

    mov rdi,r12
    lea rsi,[k_cmd_chat_save]
    call cstr_eq
    test eax,eax
    jnz run_chat_save

    mov rdi,r12
    lea rsi,[k_cmd_sys_prompt]
    call cstr_eq
    test eax,eax
    jnz run_sys_prompt

    mov rdi,r12
    lea rsi,[k_cmd_budget_app_tight]
    call cstr_eq
    test eax,eax
    jnz run_budget_app_tight

    mov rdi,r12
    lea rsi,[k_cmd_budget_app_wide]
    call cstr_eq
    test eax,eax
    jnz run_budget_app_wide

    mov rdi,r12
    lea rsi,[k_cmd_budget_doc_utf8]
    call cstr_eq
    test eax,eax
    jnz run_budget_doc_utf8

    mov rdi,r12
    lea rsi,[k_cmd_budget_webui]
    call cstr_eq
    test eax,eax
    jnz run_budget_webui

    mov rdi,r12
    lea rsi,[k_cmd_budget_chat_read]
    call cstr_eq
    test eax,eax
    jnz run_budget_chat_read

    mov rdi,r12
    lea rsi,[k_cmd_think_cut_low]
    call cstr_eq
    test eax,eax
    jnz run_think_cut_low

    mov rdi,r12
    lea rsi,[k_cmd_think_cut_small]
    call cstr_eq
    test eax,eax
    jnz run_think_cut_small

    mov rdi,r12
    lea rsi,[k_cmd_think_natural]
    call cstr_eq
    test eax,eax
    jnz run_think_natural

    mov rdi,r12
    lea rsi,[k_cmd_app_patch_ok]
    call cstr_eq
    test eax,eax
    jnz run_app_patch_ok

    mov rdi,r12
    lea rsi,[k_cmd_app_patch_nf]
    call cstr_eq
    test eax,eax
    jnz run_app_patch_nf

    mov rdi,r12
    lea rsi,[k_cmd_app_patch_noapp]
    call cstr_eq
    test eax,eax
    jnz run_app_patch_noapp

    mov rdi,r12
    lea rsi,[k_cmd_app_patch_big]
    call cstr_eq
    test eax,eax
    jnz run_app_patch_big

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

run_chat_list:
    mov byte [fat_ok],1
    lea rdi,[ag_tool_name]
    lea rsi,[k_cmd_chat_list]
    call copy_zstr
    mov [ag_tool_name_len],eax
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_chat_read:
    mov byte [fat_ok],1
    lea rdi,[ag_tool_name]
    lea rsi,[k_cmd_chat_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_chk_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_chat_save:
    mov byte [fat_ok],1
    lea rdi,[compact_build_buf]
    lea rsi,[fixture_chk_body]
    call copy_zstr
    mov [compact_build_len],eax
    lea rdi,[ag_tool_name]
    lea rsi,[k_cmd_chat_save]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_chk_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_sys_prompt:
    mov eax,1
    mov edi,1
    lea rsi,[k_agent_sys_prompt]
    mov edx,K_AGENT_SYS_PROMPT_LEN
    syscall
    xor edi,edi
    mov eax,60
    syscall

fill_large_4000:
    lea rdi,[large_text_buf]
    mov al,'X'
    mov ecx,4000
    rep stosb
    mov byte [rdi],0
    ret

run_budget_app_tight:
    call fill_large_4000
    mov dword [use_large_fixture],1
    mov dword [app_meta+AM_SRC_LEN],4000
    mov qword [q35_hud_metrics+HM_CTX_POS],1024
    mov qword [q35_hud_metrics+HM_CTX_MAX],2048
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_app_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_app_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_budget_app_wide:
    call fill_large_4000
    mov dword [use_large_fixture],1
    mov dword [app_meta+AM_SRC_LEN],4000
    mov qword [q35_hud_metrics+HM_CTX_POS],1000
    mov qword [q35_hud_metrics+HM_CTX_MAX],16384
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_app_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_app_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_budget_doc_utf8:
    ; Fill doc_pool with 4000 'A's, placing 4-byte UTF-8 emoji F0 9F 98 80 at offset 766..769
    ; so a 768-byte budget would cut mid-codepoint unless rewound to 766!
    lea rdi,[doc_pool]
    mov al,'A'
    mov ecx,4000
    rep stosb
    lea rdi,[doc_pool]
    mov byte [rdi+766],0xF0
    mov byte [rdi+767],0x9F
    mov byte [rdi+768],0x98
    mov byte [rdi+769],0x80
    mov dword [doc_meta+DM_LEN],4000
    mov qword [q35_hud_metrics+HM_CTX_POS],1024
    mov qword [q35_hud_metrics+HM_CTX_MAX],2048
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_doc_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_doc_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_budget_webui:
    lea rdi,[web_ui_ram_buf]
    mov al,'H'
    mov ecx,4000
    rep stosb
    mov byte [rdi],0
    mov dword [web_ui_ram_len],4000
    mov qword [q35_hud_metrics+HM_CTX_POS],1024
    mov qword [q35_hud_metrics+HM_CTX_MAX],2048
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_read_webui]
    call copy_zstr
    mov [ag_tool_name_len],eax
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_budget_chat_read:
    call fill_large_4000
    mov dword [use_large_fixture],1
    mov byte [fat_ok],1
    mov qword [q35_hud_metrics+HM_CTX_POS],1024
    mov qword [q35_hud_metrics+HM_CTX_MAX],2048
    lea rdi,[ag_tool_name]
    lea rsi,[k_cmd_chat_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_chk_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

; ----------------------------------------------------------------------------
; M6 Test helpers: stream overflow & HTTP polling during <tool_call>
; ----------------------------------------------------------------------------
capture_out_cb:
    ; rdi=bytes, esi=len, rdx=ctx -> eax=1 (captures visible post-think output)
    cmp byte [ag_in_think],0
    jne .cap_ret
    push rcx
    push rsi
    push rdi
    mov eax,[cap_out_len]
    mov ecx,esi
    add eax,ecx
    cmp eax,256
    ja .cap_done
    mov rsi,rdi
    lea rdi,[cap_out_buf]
    mov edx,[cap_out_len]
    add rdi,rdx
    rep movsb
    mov [cap_out_len],eax
.cap_done:
    pop rdi
    pop rsi
    pop rcx
.cap_ret:
    mov eax,1
    ret

; init_stream_filter(): configures ag_stream_feed for Qwen <tool_call>...</tool_call>
init_stream_filter:
    mov byte [ag_step_tools],1
    mov byte [ag_tc_state],0
    mov byte [ag_tc_found],0
    mov dword [ag_tag_len],0
    mov dword [agent_tc_len],0
    mov dword [cap_out_len],0
    lea rax,[capture_out_cb]
    mov [ag_out_cb],rax
    mov qword [ag_out_ctx],0
    lea rax,[k_tc_open_str]
    mov [ag_tc_open_ptr],rax
    mov dword [ag_tc_open_len],11
    lea rax,[k_tc_close_str]
    mov [ag_tc_close_ptr],rax
    mov dword [ag_tc_close_len],12
    ret

; run_stream_ov(r13d = filler_count): feeds "pre<tool_call>" + 'A'*r13d + "</tool_call>"
; then verifies state==0, found==1, tc_len==0, resets found=0, feeds "post", outputs JSON summary!
run_stream_ov_big:
    mov r13d,40000
    jmp do_stream_ov
run_stream_ov_bnd:
    mov r13d,32762
do_stream_ov:
    call init_stream_filter
    ; Feed "pre<tool_call>"
    lea rdi,[k_pre_open]
    mov esi,14
    call ag_stream_feed
    cmp eax,1
    jne fail
    ; Feed r13d 'A' bytes in 1000-byte chunks
    lea rdi,[chunk_a_buf]
    mov al,'A'
    mov ecx,1000
    rep stosb
.fill_lp:
    test r13d,r13d
    jz .feed_close
    mov esi,1000
    cmp r13d,esi
    cmovb esi,r13d
    sub r13d,esi
    lea rdi,[chunk_a_buf]
    call ag_stream_feed
    cmp eax,1
    jne fail
    jmp .fill_lp
.feed_close:
    lea rdi,[k_tc_close_str]
    mov esi,12
    call ag_stream_feed
    cmp eax,1
    jne fail

    ; Snapshot state immediately after </tool_call>
    movzx eax,byte [ag_tc_state]
    mov [ov_state_snap],eax
    movzx eax,byte [ag_tc_found]
    mov [ov_found_snap],eax
    mov eax,[agent_tc_len]
    mov [ov_tclen_snap],eax

    ; Clear found and feed "post" to confirm output is unlocked
    mov byte [ag_tc_found],0
    lea rdi,[k_post_str]
    mov esi,4
    call ag_stream_feed
    cmp eax,1
    jne fail

    ; Emit JSON: {"state":N,"found":N,"tc_len":N,"out":"..."}
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+4096]
    lea rsi,[k_ov_j0]
    call http_buf_puts
    mov eax,[ov_state_snap]
    call http_buf_u64
    lea rsi,[k_ov_j1]
    call http_buf_puts
    mov eax,[ov_found_snap]
    call http_buf_u64
    lea rsi,[k_ov_j2]
    call http_buf_puts
    mov eax,[ov_tclen_snap]
    call http_buf_u64
    lea rsi,[k_ov_j3]
    call http_buf_puts
    lea rsi,[cap_out_buf]
    mov edx,[cap_out_len]
    call json_escape_append
    lea rsi,[k_ov_j4]
    call http_buf_puts
    lea rsi,[agent_tool_resp]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_http_poll:
    ; Configure mock HAL for agent_run_steps(is_http=1, tools_en=1)
    mov qword [llm_ops_table+LLM_OPS_PREFILL],mock_prefill_noop
    mov qword [llm_ops_table+LLM_OPS_GREEDY_HEAD],mock_greedy_0
    mov qword [llm_ops_table+LLM_OPS_DECODE_STEP],mock_decode_next
    mov qword [llm_ops_table+LLM_OPS_DECODE_PIECE],mock_decode_piece
    mov qword [llm_ops_table+LLM_OPS_COMMIT_LAST],mock_commit_noop
    mov dword [llm_info_cur+LLM_INFO_TOK_IM_END],99
    mov dword [llm_info_cur+LLM_INFO_TOK_THINK_E],0
    mov qword [q35_hud_metrics+HM_CTX_POS],0
    mov qword [q35_hud_metrics+HM_CTX_MAX],4096
    mov dword [mock_tok_idx],0
    mov dword [net_poll_calls],0
    mov dword [cap_out_len],0

    ; agent_run_steps(init_tok_cnt=1, max_gen=16, out_cb=capture_out_cb, ctx=0, tools_en=1, is_http=1)
    mov rdi,1
    mov rsi,16
    lea rdx,[capture_out_cb]
    xor ecx,ecx
    mov r8d,1
    mov r9d,1
    call agent_run_steps

    ; Emit JSON: {"polls":N}
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+512]
    lea rsi,[k_poll_j0]
    call http_buf_puts
    mov eax,[net_poll_calls]
    call http_buf_u64
    lea rsi,[k_poll_j1]
    call http_buf_puts
    lea rsi,[agent_tool_resp]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

mock_prefill_noop:
mock_commit_noop:
    ret

mock_greedy_0:
    mov dword [mock_tok_idx],1
    mov eax,1                           ; tok 1 = "<tool_call>"
    ret

mock_decode_next:
    mov eax,[mock_tok_idx]
    inc eax
    mov [mock_tok_idx],eax
    cmp eax,6
    jbe .ret_tok
    mov eax,99                          ; EOS after 6 tokens inside <tool_call>
.ret_tok:
    ret

mock_decode_piece:
    ; edi=tok_id -> rax=ptr, rdx=len
    cmp edi,1
    je .p1
    cmp edi,70
    je .p_think
    cmp edi,71
    je .p_done
    lea rax,[k_tok_body]
    mov edx,4
    ret
.p1:
    lea rax,[k_tc_open_str]
    mov edx,11
    ret
.p_think:
    lea rax,[k_tok_t]
    mov edx,1
    ret
.p_done:
    lea rax,[k_tok_done]
    mov edx,4
    ret

; ----------------------------------------------------------------------------
; Thinking-budget cutoff & app_patch TDD test runners
; ----------------------------------------------------------------------------
mock_encode_1per8:
    ; rdi=text, rsi=len, rdx=out_ids, rcx=max_ids -> rax=count (1 token per 8 bytes, min 1)
    test rsi,rsi
    jz .z
    test rcx,rcx
    jz .z
    mov rax,rsi
    add rax,7
    shr rax,3
    cmp rax,rcx
    cmova rax,rcx
    xor r8d,r8d
.lp:
    cmp r8,rax
    jae .out
    mov dword [rdx+r8*4],60             ; dummy nudge token id 60
    inc r8
    jmp .lp
.out:
    ret
.z:
    xor eax,eax
    ret

mock_thk_prefill:
    ; rdi=ids_ptr, rsi=count
    inc dword [thk_prefill_calls]
    add [q35_hud_metrics+HM_CTX_POS],rsi
    ; Scan ids for TOK_THINK_E (50)
    xor ecx,ecx
.lp:
    cmp rcx,rsi
    jae .done
    cmp dword [rdi+rcx*4],50
    jne .nxt
    mov dword [thk_saw_close_prefill],1
    mov dword [thk_phase],1             ; model now switches to post-</think> answer!
.nxt:
    inc rcx
    jmp .lp
.done:
    ret

mock_thk_commit:
    inc qword [q35_hud_metrics+HM_CTX_POS]
    ret

mock_thk_greedy:
    cmp dword [thk_phase],0
    jne .ans
    inc dword [thk_emitted]
    mov eax,70                          ; thinking token "t"
    ret
.ans:
    mov dword [thk_ans_idx],1
    mov eax,71                          ; "DONE"
    ret

mock_thk_decode:
    inc qword [q35_hud_metrics+HM_CTX_POS]
    cmp dword [thk_phase],0
    jne .ans
    ; Natural-close mode: emit </think> after 5 thinking tokens
    cmp dword [thk_natural_at],0
    je .more_t
    mov eax,[thk_emitted]
    cmp eax,[thk_natural_at]
    jb .more_t
    mov dword [thk_phase],1
    mov eax,50                          ; </think>
    ret
.more_t:
    inc dword [thk_emitted]
    mov eax,70                          ; thinking token "t"
    ret
.ans:
    mov eax,[thk_ans_idx]
    test eax,eax
    jnz .eos
    mov dword [thk_ans_idx],1
    mov eax,71                          ; "DONE"
    ret
.eos:
    mov eax,99                          ; <|im_end|>
    ret

run_think_common:
    ; r12d=effort, r13=max_gen, r14d=natural_at
    mov qword [llm_ops_table+LLM_OPS_PREFILL],mock_thk_prefill
    mov qword [llm_ops_table+LLM_OPS_GREEDY_HEAD],mock_thk_greedy
    mov qword [llm_ops_table+LLM_OPS_DECODE_STEP],mock_thk_decode
    mov qword [llm_ops_table+LLM_OPS_DECODE_PIECE],mock_decode_piece
    mov qword [llm_ops_table+LLM_OPS_COMMIT_LAST],mock_thk_commit
    mov qword [llm_ops_table+LLM_OPS_ENCODE],mock_encode_1per8
    mov dword [llm_info_cur+LLM_INFO_TOK_IM_END],99
    mov dword [llm_info_cur+LLM_INFO_TOK_THINK_E],50
    mov qword [q35_hud_metrics+HM_CTX_POS],100
    mov qword [q35_hud_metrics+HM_CTX_MAX],65536
    mov byte [agent_no_think],0
    mov [agent_effort],r12b
    mov dword [thk_prefill_calls],0
    mov dword [thk_saw_close_prefill],0
    mov dword [thk_phase],0
    mov dword [thk_emitted],0
    mov dword [thk_ans_idx],0
    mov [thk_natural_at],r14d
    mov dword [cap_out_len],0

    ; agent_run_steps(init_tok_cnt=1, max_gen=r13, out_cb=capture_out_cb, ctx=0, tools_en=1, is_http=0)
    mov rdi,1
    mov rsi,r13
    lea rdx,[capture_out_cb]
    xor ecx,ecx
    mov r8d,1
    xor r9d,r9d
    call agent_run_steps

    ; Emit JSON: {"prefills":N,"saw_close":N,"think_toks":N,"finish":N,"in_think":N,"out":"..."}
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+4096]
    lea rsi,[k_thk_j0]
    call http_buf_puts
    mov eax,[thk_prefill_calls]
    call http_buf_u64
    lea rsi,[k_thk_j1]
    call http_buf_puts
    mov eax,[thk_saw_close_prefill]
    call http_buf_u64
    lea rsi,[k_thk_j2]
    call http_buf_puts
    mov eax,[thk_emitted]
    call http_buf_u64
    lea rsi,[k_thk_j3]
    call http_buf_puts
    mov rax,[ag_finish_reason]
    call http_buf_u64
    lea rsi,[k_thk_j4]
    call http_buf_puts
    movzx eax,byte [ag_in_think]
    call http_buf_u64
    lea rsi,[k_thk_j5]
    call http_buf_puts
    lea rsi,[cap_out_buf]
    mov edx,[cap_out_len]
    call json_escape_append
    lea rsi,[k_ov_j4]
    call http_buf_puts
    lea rsi,[agent_tool_resp]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_think_cut_low:
    mov r12d,1                          ; effort=low -> budget 2048
    mov r13,12288
    xor r14d,r14d
    jmp run_think_common

run_think_cut_small:
    mov r12d,3                          ; effort=xhigh -> clamped to max_gen/2 = 32
    mov r13,64
    xor r14d,r14d
    jmp run_think_common

run_think_natural:
    mov r12d,1
    mov r13,12288
    mov r14d,5                          ; naturally closes after 5 think tokens
    jmp run_think_common

run_app_patch_ok:
    ; Fixture source in large_text_buf: "int x = 1;\nint y = 2;\n"
    lea rdi,[large_text_buf]
    lea rsi,[k_patch_src]
    call copy_zstr
    mov [app_meta+AM_SRC_LEN],eax
    mov dword [use_large_fixture],1
    lea rdi,[ag_tool_name]
    lea rsi,[k_cmd_app_patch]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_app_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_find]
    lea rsi,[k_patch_find]
    call copy_zstr
    mov [ag_arg_find_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_patch_rep]
    call copy_zstr
    mov [ag_arg_code_len],eax
    mov dword [ag_arg_open],1
    call agent_exec_tool
    ; Wrap tool response + written_code into one JSON: {"resp":<raw>,"written":"..."}
    lea rdi,[http_resp_buf]
    lea r14,[rdi+8192]
    lea rsi,[k_ap_j0]
    call http_buf_puts
    lea rsi,[agent_tool_resp]
    call http_buf_puts
    lea rsi,[k_ap_j1]
    call http_buf_puts
    lea rsi,[written_code_buf]
    mov edx,[written_code_len]
    call json_escape_append
    lea rsi,[k_ov_j4]
    call http_buf_puts
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_app_patch_nf:
    lea rdi,[large_text_buf]
    lea rsi,[k_patch_src]
    call copy_zstr
    mov [app_meta+AM_SRC_LEN],eax
    mov dword [use_large_fixture],1
    lea rdi,[ag_tool_name]
    lea rsi,[k_cmd_app_patch]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_app_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_find]
    lea rsi,[k_patch_missing]
    call copy_zstr
    mov [ag_arg_find_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_patch_rep]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_app_patch_noapp:
    lea rdi,[ag_tool_name]
    lea rsi,[k_cmd_app_patch]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_patch_missing]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_find]
    lea rsi,[k_patch_find]
    call copy_zstr
    mov [ag_arg_find_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_patch_rep]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_app_patch_big:
    call fill_large_4000
    mov dword [use_large_fixture],1
    mov dword [app_meta+AM_SRC_LEN],4000
    lea rdi,[ag_tool_name]
    lea rsi,[k_cmd_app_patch]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[hostile_app_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    mov byte [ag_arg_find],'X'
    mov byte [ag_arg_find+1],0
    mov dword [ag_arg_find_len],1
    ; Fill ag_arg_code with 14000 'Y' bytes so 4000 - 1 + 14000 = 17999 >= APP_SRC_CAP
    lea rdi,[ag_arg_code]
    mov al,'Y'
    mov ecx,14000
    rep stosb
    mov byte [rdi],0
    mov dword [ag_arg_code_len],14000
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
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
k_cmd_stream_ov_big: db 'stream_ov_big',0
k_cmd_stream_ov_bnd: db 'stream_ov_bnd',0
k_cmd_http_poll:    db 'http_poll',0
k_cmd_chat_list:    db 'chat_list',0
k_cmd_chat_read:    db 'chat_read',0
k_cmd_chat_save:    db 'chat_save',0
k_cmd_sys_prompt:   db 'sys_prompt',0
k_cmd_budget_app_tight: db 'budget_app_tight',0
k_cmd_budget_app_wide:  db 'budget_app_wide',0
k_cmd_budget_doc_utf8:  db 'budget_doc_utf8',0
k_cmd_budget_webui:     db 'budget_webui',0
k_cmd_budget_chat_read: db 'budget_chat_read',0
k_cmd_think_cut_low:    db 'think_cut_low',0
k_cmd_think_cut_small:  db 'think_cut_small',0
k_cmd_think_natural:    db 'think_natural',0
k_cmd_app_patch_ok:     db 'app_patch_ok',0
k_cmd_app_patch_nf:     db 'app_patch_nf',0
k_cmd_app_patch_noapp:  db 'app_patch_noapp',0
k_cmd_app_patch_big:    db 'app_patch_big',0
k_cmd_app_patch:        db 'app_patch',0
k_patch_src:            db 'int x = 1;',10,'int y = 2;',10,0
k_patch_find:           db 'int x = 1;',0
k_patch_rep:            db 'int x = 42;',0
k_patch_missing:        db 'no_such_thing',0
k_tok_t:                db 't',0
k_tok_done:             db 'DONE',0
k_thk_j0:               db '{"prefills":',0
k_thk_j1:               db ',"saw_close":',0
k_thk_j2:               db ',"think_toks":',0
k_thk_j3:               db ',"finish":',0
k_thk_j4:               db ',"in_think":',0
k_thk_j5:               db ',"out":"',0
k_ap_j0:                db '{"resp":',0
k_ap_j1:                db ',"written":"',0
hostile_chk_name:   db 'bad"chk\1',0
hostile_chk_prev:   db 'Goal: "fix" \ path',0
fixture_chk_body:   db '## Goal',10,'- keep "quotes" & \slashes',0
k_tr_name:          db 'session 1',0
k_tr_prev:          db 'You: hello',0
k_mock_chk_file:    db 'SNAK1234.CHK',0
k_fmt_d1:           db '2026-12-18 23:15',0
k_fmt_d2:           db '2026-12-19 08:30',0
k_stub_err:         db 'stub error',0
k_lang_c:           db 'c',0
k_pre_open:         db 'pre<tool_call>',0
k_tc_open_str:      db '<tool_call>',0
k_tc_close_str:     db '</tool_call>',0
k_post_str:         db 'post',0
k_tok_body:         db 'body',0
k_ov_j0:            db '{"state":',0
k_ov_j1:            db ',"found":',0
k_ov_j2:            db ',"tc_len":',0
k_ov_j3:            db ',"out":"',0
k_ov_j4:            db '"}',0
k_poll_j0:          db '{"polls":',0
k_poll_j1:          db '}',0

section .bss
alignb 8
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
net_poll_calls:     resd 1
mock_tok_idx:       resd 1
ov_state_snap:      resd 1
ov_found_snap:      resd 1
ov_tclen_snap:      resd 1
cap_out_len:        resd 1
cap_out_buf:        resb 256
chunk_a_buf:        resb 1024
use_large_fixture:  resd 1
large_text_buf:     resb 4096
written_code_len:   resd 1
written_code_buf:   resb 4096
thk_prefill_calls:  resd 1
thk_saw_close_prefill: resd 1
thk_phase:          resd 1
thk_emitted:        resd 1
thk_ans_idx:        resd 1
thk_natural_at:     resd 1
