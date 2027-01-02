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
%define APP_E_UNSAVED       23
%define APP_STORE_LIB       5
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

%include "build/app_fs_defs.inc"
%include "net/tcp_layout.inc"

section .text
%include "net/http_buf.inc"
%include "hal/llm_ops.inc"
%include "os/theme.inc"
%include "os/chat_families.inc"
%include "os/tiny_c.inc"
%include "os/doc_fs.inc"
%include "os/lib_fs.inc"
%include "os/agent_harness.inc"

tc_os_call:
    xor eax,eax
    ret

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
    push rbx
    xor eax,eax
.lp:
    test ecx,ecx
    jz .yes
    mov bl,[rdi]
    mov bh,[rsi]
    test bl,bl
    jz .no
    cmp bl,'A'
    jb .c1
    cmp bl,'Z'
    ja .c1
    add bl,32
.c1:
    cmp bh,'A'
    jb .c2
    cmp bh,'Z'
    ja .c2
    add bh,32
.c2:
    cmp bl,bh
    jne .no
    inc rdi
    inc rsi
    dec ecx
    jmp .lp
.yes:
    mov eax,1
.no:
    pop rbx
    ret

; Mock FAT32 directory + file reader/writer for /system load, /prompt & /export tests
fat_cd:
    test rsi,rsi
    jnz .dir
    mov dword [mock_fat_in_prompts],0
    mov byte [mock_fat_cwd],0
    xor eax,eax
    ret
.dir:
    ; If create=1 (edi != 0), accept and record directory name in mock_fat_cwd
    test edi,edi
    jnz .accept_dir
    push rdi
    push rsi
    mov rdi,rsi
    lea rsi,[k_os_prompts_dir]
    call cstr_eq
    pop rsi
    pop rdi
    test eax,eax
    jnz .in_prompts
    push rdi
    push rsi
    mov rdi,rsi
    lea rsi,[k_os_images_dir]
    call cstr_eq
    pop rsi
    pop rdi
    test eax,eax
    jz .nf
    mov dword [mock_fat_in_prompts],2
    jmp .accept_dir
.in_prompts:
    mov dword [mock_fat_in_prompts],1
.accept_dir:
    push rdi
    push rsi
    lea rdi,[mock_fat_cwd]
    call copy_zstr
    pop rsi
    pop rdi
    xor eax,eax
    ret
.nf:
    mov eax,FAT_E_NOTFOUND
    ret

fat_write:
    ; rsi = name, rdi = from, edx = bytes -> eax = 0
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,edx
    inc dword [mock_fat_write_cnt]
    ; Save cwd, filename, and body
    push rsi
    lea rdi,[mock_fat_w_dir]
    lea rsi,[mock_fat_cwd]
    call copy_zstr
    pop rsi
    lea rdi,[mock_fat_w_name]
    call copy_zstr
    mov ecx,r13d
    cmp ecx,4095
    jbe .w_ok
    mov ecx,4095
.w_ok:
    mov [mock_fat_w_len],ecx
    lea rdi,[mock_fat_w_body]
    mov rsi,r12
    rep movsb
    mov byte [rdi],0
    xor eax,eax
    pop r13
    pop r12
    pop rbx
    ret

fat_read:
    ; rsi = filename, rdi = dst, edx = room -> eax = FAT_OK/err, edx = size
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,edx
    cmp dword [mock_fat_in_prompts],2
    je .chk_img
    cmp dword [mock_fat_in_prompts],1
    jne .nf
    push rsi
    mov rdi,rsi
    lea rsi,[k_mock_sys_fname]
    call cstr_eq
    pop rsi
    test eax,eax
    jnz .do_sys
    push rsi
    mov rdi,rsi
    lea rsi,[k_mock_task_fname]
    call cstr_eq
    pop rsi
    test eax,eax
    jnz .do_task
    jmp .nf
.chk_img:
    push rsi
    mov rdi,rsi
    lea rsi,[k_mock_img_fname]
    call cstr_eq
    pop rsi
    test eax,eax
    jnz .do_img
.nf:
    mov eax,FAT_E_NOTFOUND
    xor edx,edx
    jmp .done
.do_img:
    lea rsi,[k_mock_img_body]
    mov ecx,K_MOCK_IMG_LEN
    jmp .copy
.do_sys:
    lea rsi,[k_mock_sys_body]
    mov ecx,K_MOCK_SYS_LEN
    jmp .copy
.do_task:
    lea rsi,[k_mock_task_body]
    mov ecx,K_MOCK_TASK_LEN
.copy:
    cmp ecx,r13d
    ja .nf
    mov edx,ecx
    mov rdi,r12
    rep movsb
    xor eax,eax
.done:
    pop r13
    pop r12
    pop rbx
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

app_code_ptr:
    mov eax,edi
    shl rax,16
    lea rcx,[app_code_pool]
    add rax,rcx
    ret

app_data_ptr:
    mov eax,edi
    shl rax,15
    lea rcx,[app_data_pool]
    add rax,rcx
    ret

app_fs_find:
    ; Scan all 16 app_meta slots
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    xor ebx,ebx
.slp:
    cmp ebx,APP_MAX_SLOTS
    jae .no
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_NONE
    je .nxt
    mov rdi,r12
    mov esi,r13d
    mov rdx,rax
    call http_slice_eq
    test eax,eax
    jnz .hit
.nxt:
    inc ebx
    jmp .slp
.hit:
    mov eax,ebx
    pop r13
    pop r12
    pop rbx
    ret
.no:
    mov eax,-1
    pop r13
    pop r12
    pop rbx
    ret

app_fs_write:
    ; When use_real_c_app != 0, allocate/find slot and compile via real tiny_c_compile!
    ; Otherwise preserve the legacy slot-0 mock behavior for existing M5/app_patch tests.
    cmp dword [use_real_c_app],0
    jne .real_c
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
    mov dword [rbx+AM_HAS_CODE],0
    mov dword [rbx+AM_TC_META+TC_META_CODE_LEN],42
    xor eax,eax
    pop r13
    pop r12
    pop rbx
    ret

.real_c:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; name
    mov r13d,esi                        ; name_len
    mov r14,rdx                         ; code
    mov r15d,ecx                        ; code_len
    call app_fs_find
    cmp eax,0
    jge .rc_slot
    xor ebx,ebx
.rc_free:
    cmp ebx,APP_MAX_SLOTS
    jae .rc_fail
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_NONE
    je .rc_got
    inc ebx
    jmp .rc_free
.rc_got:
    mov eax,ebx
.rc_slot:
    mov ebx,eax
    mov rdi,r14
    mov esi,r15d
    lea rdx,[app_tmp_code]
    lea rcx,[app_tmp_data]
    lea r8,[app_tmp_meta]
    lea r9,[app_last_err]
    call tiny_c_compile
    test eax,eax
    jz .rc_fail
    mov edi,ebx
    call app_meta_ptr
    mov rbp,rax
    mov rdi,rbp
    mov rsi,r12
    mov ecx,r13d
    rep movsb
    mov byte [rdi],0
    mov dword [rbp+AM_LANG],APP_LANG_C
    mov dword [rbp+AM_STATUS],APP_ST_READY
    mov dword [rbp+AM_HAS_CODE],1
    mov [rbp+AM_SRC_LEN],r15d
    mov edi,ebx
    call app_code_ptr
    mov rdi,rax
    lea rsi,[app_tmp_code]
    mov ecx,[app_tmp_meta+TC_META_CODE_LEN]
    rep movsq
    mov edi,ebx
    call app_data_ptr
    mov rdi,rax
    lea rsi,[app_tmp_data]
    mov ecx,APP_DATA_CAP / 8
    rep movsq
    lea rdi,[rbp+AM_TC_META]
    lea rsi,[app_tmp_meta]
    mov ecx,8
    rep movsq
    mov eax,ebx
    jmp .rc_out
.rc_fail:
    mov eax,-1
.rc_out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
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
    lea rsi,[k_stub_unsaved]
    cmp eax,APP_E_UNSAVED
    je .ret
    lea rsi,[k_stub_err]
.ret:
    ret
app_store_load:
app_store_load_doc:
app_store_rename:
app_store_save:
app_store_save_doc:
app_store_unload:
    xor eax,eax
    xor edx,edx
    xor ecx,ecx
    ret

app_store_save_all:
    mov eax,1                           ; 1 app saved
    mov ecx,2                           ; 2 docs saved
    mov dword [app_store_nlibs],3       ; 3 libs saved
    xor edx,edx
    ret

app_store_scan:
    ; Set app_store_st_lib[0] = SAVED when mock_lib_saved != 0, and optionally add 1 not_loaded lib
    lea rdi,[app_store_st_app]
    xor eax,eax
    mov ecx,16+16+16+4
    rep stosb
    mov al,[mock_lib_saved]
    mov [app_store_st_lib],al
    cmp byte [mock_lib_not_loaded],0
    je .sc_done
    mov dword [app_store_only_n],1
    mov byte [app_store_only+0],APP_STORE_LIB
    mov byte [app_store_only+1],6
    mov dword [app_store_only+2],'ext_'
    mov word [app_store_only+6],'h1'
.sc_done:
    xor eax,eax
    ret

app_store_save_lib:
    lea rdi,[app_store_fname]
    lea rsi,[k_mock_lib_file]
    call copy_zstr
    mov byte [mock_lib_saved],APP_ST_SAVED
    xor eax,eax
    ret

app_store_load_lib:
    ; Restore mock library into lib_fs
    lea rdi,[k_ml_name]
    mov esi,4
    lea rdx,[k_ml_code]
    mov ecx,K_ML_CODE_LEN
    call lib_fs_write
    xor eax,eax
    ret

app_store_unload_lib:
    cmp byte [mock_lib_saved],APP_ST_SAVED
    jne .ul_unsaved
    mov rdi,rsi
    mov esi,ecx
    call lib_fs_find
    cmp eax,0
    jl .ul_nf
    mov edi,eax
    call lib_fs_delete
    xor eax,eax
    ret
.ul_nf:
    mov eax,FAT_E_NOTFOUND
    ret
.ul_unsaved:
    mov eax,APP_E_UNSAVED
    ret

app_store_delete_lib:
    xor eax,eax
    movzx edx,byte [mock_lib_saved]
    test edx,edx
    jz .dl_done
    mov byte [mock_lib_saved],0
    mov edx,1
.dl_done:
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
shot_err_text:
    lea rsi,[k_stub_err]
    ret

shot_save_next:
    lea rdi,[shot_store_fname]
    mov dword [rdi],'SHOT'
    mov dword [rdi+4],'0001'
    mov dword [rdi+8],'.BMP'
    mov byte [rdi+12],0
    xor eax,eax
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
wm_chat_putn:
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

wm_chat_emit:
    cmp dword [wm_cap_on],0
    je .done
    mov ecx,[wm_cap_len]
    cmp ecx,4090
    jae .done
    lea rdx,[wm_cap_buf]
    mov [rdx+rcx],al
    inc ecx
    mov byte [rdx+rcx],0
    mov [wm_cap_len],ecx
.done:
    ret

wm_chat_nl:
    mov al,10
    jmp wm_chat_emit

wm_chat_puts:
    cmp dword [wm_cap_on],0
    je .done
    push rbx
    mov rbx,rdi
.lp:
    mov al,[rbx]
    test al,al
    jz .end
    call wm_chat_emit
    inc rbx
    jmp .lp
.end:
    pop rbx
.done:
    ret

wm_chat_print_u64:
    cmp dword [wm_cap_on],0
    je .done
    push rbx
    sub rsp,32
    mov rax,rdi
    lea rbx,[rsp+31]
    mov byte [rbx],0
    mov ecx,10
.dlp:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    test rax,rax
    jnz .dlp
    mov rdi,rbx
    call wm_chat_puts
    add rsp,32
    pop rbx
.done:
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

    mov rdi,r12
    lea rsi,[k_cmd_parse_api_only]
    call cstr_eq
    test eax,eax
    jnz run_parse_api_only

    mov rdi,r12
    lea rsi,[k_cmd_lib_write_ok]
    call cstr_eq
    test eax,eax
    jnz run_lib_write_ok

    mov rdi,r12
    lea rsi,[k_cmd_lib_write_fail]
    call cstr_eq
    test eax,eax
    jnz run_lib_write_fail

    mov rdi,r12
    lea rsi,[k_cmd_lib_patch]
    call cstr_eq
    test eax,eax
    jnz run_lib_patch

    mov rdi,r12
    lea rsi,[k_cmd_lib_read_budget]
    call cstr_eq
    test eax,eax
    jnz run_lib_read_budget

    mov rdi,r12
    lea rsi,[k_cmd_lib_usb]
    call cstr_eq
    test eax,eax
    jnz run_lib_usb

    mov rdi,r12
    lea rsi,[k_cmd_parse_arg]
    call cstr_eq
    test eax,eax
    jnz run_parse_arg

    mov rdi,r12
    lea rsi,[k_cmd_tool_run_e2e]
    call cstr_eq
    test eax,eax
    jnz run_tool_run_e2e

    mov rdi,r12
    lea rsi,[k_cmd_tool_run_errs]
    call cstr_eq
    test eax,eax
    jnz run_tool_run_errs

    mov rdi,r12
    lea rsi,[k_cmd_tool_run_budget]
    call cstr_eq
    test eax,eax
    jnz run_tool_run_budget

    mov rdi,r12
    lea rsi,[k_cmd_sys_inline]
    call cstr_eq
    test eax,eax
    jnz run_sys_cmd_inline

    mov rdi,r12
    lea rsi,[k_cmd_sys_load]
    call cstr_eq
    test eax,eax
    jnz run_sys_cmd_load

    mov rdi,r12
    lea rsi,[k_cmd_prompt_file]
    call cstr_eq
    test eax,eax
    jnz run_prompt_file_cmd

    mov rdi,r12
    lea rsi,[k_cmd_tui_ttft]
    call cstr_eq
    test eax,eax
    jnz run_tui_stats_ttft

    mov rdi,r12
    lea rsi,[k_cmd_undo_multi]
    call cstr_eq
    test eax,eax
    jnz run_undo_multi

    mov rdi,r12
    lea rsi,[k_cmd_retry_turn]
    call cstr_eq
    test eax,eax
    jnz run_retry_turn

    mov rdi,r12
    lea rsi,[k_cmd_exp_full]
    call cstr_eq
    test eax,eax
    jnz run_export_full_and_code

    mov rdi,r12
    lea rsi,[k_cmd_exp_edge]
    call cstr_eq
    test eax,eax
    jnz run_export_edge_cases

    mov rdi,r12
    lea rsi,[k_cmd_sampling]
    call cstr_eq
    test eax,eax
    jnz run_sampling_cmds

    mov rdi,r12
    lea rsi,[k_cmd_vis_cmds]
    call cstr_eq
    test eax,eax
    jnz run_vision_cmds

    mov rdi,r12
    lea rsi,[k_cmd_vis_splice]
    call cstr_eq
    test eax,eax
    jnz run_vision_turn_splice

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

; ---- Phase 1.4 Library Agent Tool Harness Drivers ----
; Helper: print zstr in rdi to stdout
out_zstr:
    push rdi
    call ag_zlen
    mov rdx,rax
    pop rsi
    mov eax,1
    mov edi,1
    syscall
    ret

; Helper: run agent_exec_tool and print agent_tool_resp to stdout
exec_and_print:
    call agent_exec_tool
    mov rdx,rax
    mov eax,1
    mov edi,1
    lea rsi,[agent_tool_resp]
    syscall
    ret

run_parse_api_only:
    mov byte [ag_arg_api_only],0
    lea rdi,[k_s_api_only]
    mov esi,8
    lea rdx,[k_s_true]
    mov ecx,4
    call ag_store_arg
    movzx r12d,byte [ag_arg_api_only]
    lea rdi,[k_s_api_only]
    mov esi,8
    lea rdx,[k_s_false]
    mov ecx,5
    call ag_store_arg
    movzx r13d,byte [ag_arg_api_only]
    lea rdi,[http_resp_buf]
    lea r14,[rdi+256]
    lea rsi,[k_po_j0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_po_j1]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_poll_j1]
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

run_lib_write_ok:
    call lib_fs_init
    mov byte [fat_ok],1
    mov byte [mock_lib_saved],APP_ST_SAVED
    mov byte [mock_lib_not_loaded],1
    lea rdi,[k_lw_j0]
    call out_zstr
    ; 1. lib_write("base.h", k_lib_base_src)
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_write]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_base_h]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_lib_base_src]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call exec_and_print

    lea rdi,[k_lw_j1]
    call out_zstr
    ; 2. lib_write("geo", k_lib_geo_src) (includes base.h + passes lib_selftest)
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_write]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_geo]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_lib_geo_src]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call exec_and_print

    lea rdi,[k_lw_j2]
    call out_zstr
    ; 3. lib_list()
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_list]
    call copy_zstr
    mov [ag_tool_name_len],eax
    mov dword [ag_arg_name_len],0
    call exec_and_print

    lea rdi,[k_lw_j3]
    call out_zstr
    ; 4. lib_read("geo.h", api_only=false)
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_geo_h]
    call copy_zstr
    mov [ag_arg_name_len],eax
    mov byte [ag_arg_api_only],0
    call exec_and_print

    lea rdi,[k_lw_j4]
    call out_zstr
    ; 5. lib_read("geo", api_only=true)
    mov byte [ag_arg_api_only],1
    call exec_and_print

    lea rdi,[k_lw_j5]
    call out_zstr
    ; 6. inspect_os()
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_inspect]
    call copy_zstr
    mov [ag_tool_name_len],eax
    call exec_and_print

    lea rdi,[k_poll_j1]
    call out_zstr
    xor edi,edi
    mov eax,60
    syscall

run_lib_write_fail:
    call lib_fs_init
    ; Seed working library "good"
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_write]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_good]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_lib_good_src]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call agent_exec_tool

    lea rdi,[k_lf_j0]
    call out_zstr
    ; 1. Syntax error
    lea rdi,[ag_arg_code]
    lea rsi,[k_lib_bad_syn]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call exec_and_print

    lea rdi,[k_lf_j1]
    call out_zstr
    ; 2. Self-include of stale version
    lea rdi,[ag_arg_code]
    lea rsi,[k_lib_bad_self]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call exec_and_print

    lea rdi,[k_lf_j2]
    call out_zstr
    ; 3. Non-zero lib_selftest
    lea rdi,[ag_arg_code]
    lea rsi,[k_lib_bad_ret]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call exec_and_print

    lea rdi,[k_lf_j3]
    call out_zstr
    ; 4. Div0 fault inside lib_selftest
    lea rdi,[ag_arg_code]
    lea rsi,[k_lib_bad_div0]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call exec_and_print

    lea rdi,[k_lf_j4]
    call out_zstr
    ; 5. Verify previous working "good" library is completely untouched!
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    mov byte [ag_arg_api_only],0
    call exec_and_print

    lea rdi,[k_poll_j1]
    call out_zstr
    xor edi,edi
    mov eax,60
    syscall

run_lib_patch:
    call lib_fs_init
    ; Seed library "good"
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_write]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_good]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_lib_good_src]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call agent_exec_tool

    lea rdi,[k_lp_j0]
    call out_zstr
    ; 1. Valid patch: return 10; -> return 20; (selftest checks good_val() >= 10)
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_patch]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_find]
    lea rsi,[k_lp_find_ok]
    call copy_zstr
    mov [ag_arg_find_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_lp_rep_ok]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call exec_and_print

    lea rdi,[k_lp_j1]
    call out_zstr
    ; 2. Missing find
    lea rdi,[ag_arg_find]
    lea rsi,[k_patch_missing]
    call copy_zstr
    mov [ag_arg_find_len],eax
    call exec_and_print

    lea rdi,[k_lp_j2]
    call out_zstr
    ; 3. Patch that breaks lib_selftest (return 20; -> return 1;)
    lea rdi,[ag_arg_find]
    lea rsi,[k_lp_rep_ok]
    call copy_zstr
    mov [ag_arg_find_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_lp_rep_bad]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call exec_and_print

    lea rdi,[k_lp_j3]
    call out_zstr
    ; 4. Confirm "good" still has return 20;
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    mov byte [ag_arg_api_only],0
    call exec_and_print

    lea rdi,[k_poll_j1]
    call out_zstr
    xor edi,edi
    mov eax,60
    syscall

run_lib_read_budget:
    call lib_fs_init
    call fill_large_4000
    lea rdi,[k_s_good]
    mov esi,4
    lea rdx,[large_text_buf]
    mov ecx,4000
    call lib_fs_write
    mov qword [q35_hud_metrics+HM_CTX_MAX],2048
    mov qword [q35_hud_metrics+HM_CTX_POS],1024
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_read]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_good]
    call copy_zstr
    mov [ag_arg_name_len],eax
    mov byte [ag_arg_api_only],0
    call exec_and_print
    xor edi,edi
    mov eax,60
    syscall

run_lib_usb:
    call lib_fs_init
    mov byte [fat_ok],1
    mov byte [mock_lib_saved],0
    lea rdi,[k_ml_name]
    mov esi,4
    lea rdx,[k_ml_code]
    mov ecx,K_ML_CODE_LEN
    call lib_fs_write

    lea rdi,[k_lu_j0]
    call out_zstr
    ; 1. Unload while unsaved -> refused!
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_unload]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_ml_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    call exec_and_print

    lea rdi,[k_lu_j1]
    call out_zstr
    ; 2. lib_save("vec3") -> ok + /LLMASM/VEC3.H
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_save]
    call copy_zstr
    mov [ag_tool_name_len],eax
    call exec_and_print

    lea rdi,[k_lu_j2]
    call out_zstr
    ; 3. lib_unload("vec3") now succeeds!
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_unload]
    call copy_zstr
    mov [ag_tool_name_len],eax
    call exec_and_print

    lea rdi,[k_lu_j3]
    call out_zstr
    ; 4. lib_load("vec3") restores it!
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_load]
    call copy_zstr
    mov [ag_tool_name_len],eax
    call exec_and_print

    lea rdi,[k_lu_j4]
    call out_zstr
    ; 5. app_save() with no name reports "libs":3
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_app_save]
    call copy_zstr
    mov [ag_tool_name_len],eax
    mov dword [ag_arg_name_len],0
    call exec_and_print

    lea rdi,[k_lu_j5]
    call out_zstr
    ; 6. lib_delete("vec3") removes from RAM and USB
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_delete]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_ml_name]
    call copy_zstr
    mov [ag_arg_name_len],eax
    call exec_and_print

    lea rdi,[k_poll_j1]
    call out_zstr
    xor edi,edi
    mov eax,60
    syscall

; ---- Phase 2.2 tool_run() Harness Drivers ----
run_parse_arg:
    ; 1. Normal arg "6*7"
    lea rdi,[k_s_arg]
    mov esi,3
    lea rdx,[k_s_6x7]
    mov ecx,3
    call ag_store_arg
    mov r12d,[ag_arg_arg_len]
    ; 2. Empty arg ""
    lea rdi,[k_s_arg]
    mov esi,3
    lea rdx,[k_s_6x7]
    xor ecx,ecx
    call ag_store_arg
    mov r13d,[ag_arg_arg_len]
    ; 3. Oversized 3000-byte arg -> clamped to 2047
    call fill_large_4000
    lea rdi,[k_s_arg]
    mov esi,3
    lea rdx,[large_text_buf]
    mov ecx,3000
    call ag_store_arg
    mov r15d,[ag_arg_arg_len]
    lea rdi,[http_resp_buf]
    lea r14,[rdi+256]
    lea rsi,[k_pa_j0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_pa_j1]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_pa_j2]
    call http_buf_puts
    mov eax,r15d
    call http_buf_u64
    lea rsi,[k_poll_j1]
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

run_tool_run_e2e:
    call lib_fs_init
    mov dword [use_real_c_app],1
    mov byte [wm_right_mode],WM_MODE_HUD
    mov dword [wm_active_app],0
    lea rdi,[k_tr_j0]
    call out_zstr
    ; 1. lib_write("mathx", ...)
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_lib_write]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_mathx]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_lib_mathx_src]
    call copy_zstr
    mov [ag_arg_code_len],eax
    call exec_and_print

    lea rdi,[k_tr_j1]
    call out_zstr
    ; 2. app_write("solver", ...)
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_app_write]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_solver]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_code]
    lea rsi,[k_app_solver_src]
    call copy_zstr
    mov [ag_arg_code_len],eax
    lea rdi,[ag_arg_lang]
    lea rsi,[k_lang_c]
    call copy_zstr
    mov [ag_arg_lang_len],eax
    mov dword [ag_arg_open],0
    call exec_and_print

    lea rdi,[k_tr_j2]
    call out_zstr
    ; 3. app_list()
    lea rdi,[ag_tool_name]
    lea rsi,[k_tn_app_list]
    call copy_zstr
    mov [ag_tool_name_len],eax
    call exec_and_print

    lea rdi,[k_tr_j3]
    call out_zstr
    ; 4. tool_run("solver", "6*7") #1
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_tool_run]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_solver]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_arg]
    lea rsi,[k_s_6x7]
    call copy_zstr
    mov [ag_arg_arg_len],eax
    call exec_and_print

    lea rdi,[k_tr_j4]
    call out_zstr
    ; 5. tool_run("solver", "6*7") #2 (verifies persistent globals!)
    call exec_and_print

    ; 6. Emit wm_right_mode and wm_active_app to confirm UI untouched
    lea rdi,[http_resp_buf]
    lea r14,[rdi+256]
    lea rsi,[k_tr_j5]
    call http_buf_puts
    movzx eax,byte [wm_right_mode]
    call http_buf_u64
    lea rsi,[k_tr_j6]
    call http_buf_puts
    mov eax,[wm_active_app]
    call http_buf_u64
    lea rsi,[k_poll_j1]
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

run_tool_run_errs:
    call lib_fs_init
    mov dword [use_real_c_app],1
    ; Compile plain app without on_tool ("plain") and faulting app ("faulty")
    lea rdi,[k_s_plain]
    mov esi,5
    lea rdx,[k_app_plain_src]
    mov ecx,K_APP_PLAIN_LEN
    mov r8d,APP_LANG_C
    xor r9d,r9d
    call app_fs_write

    lea rdi,[k_s_faulty]
    mov esi,6
    lea rdx,[k_app_faulty_src]
    mov ecx,K_APP_FAULTY_LEN
    mov r8d,APP_LANG_C
    xor r9d,r9d
    call app_fs_write
    mov ebx,eax                         ; faulty slot

    lea rdi,[k_te_j0]
    call out_zstr
    ; 1. tool_run("plain", "") -> ok:false (no on_tool)
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_tool_run]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_plain]
    call copy_zstr
    mov [ag_arg_name_len],eax
    mov dword [ag_arg_arg_len],0
    call exec_and_print

    lea rdi,[k_te_j1]
    call out_zstr
    ; 2. tool_run("faulty", "boom") -> ok:false + fault:2 + escaped partial output
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_faulty]
    call copy_zstr
    mov [ag_arg_name_len],eax
    lea rdi,[ag_arg_arg]
    lea rsi,[k_s_boom]
    call copy_zstr
    mov [ag_arg_arg_len],eax
    call exec_and_print

    lea rdi,[k_te_j2]
    call out_zstr
    ; 3. tool_run("faulty", "ok") -> STILL works because AM_STATUS stayed READY!
    lea rdi,[ag_arg_arg]
    lea rsi,[k_s_ok]
    call copy_zstr
    mov [ag_arg_arg_len],eax
    call exec_and_print

    lea rdi,[k_te_j3]
    call out_zstr
    ; 4. tool_run("missing", "") -> ok:false
    lea rdi,[ag_arg_name]
    lea rsi,[k_patch_missing]
    call copy_zstr
    mov [ag_arg_name_len],eax
    call exec_and_print

    lea rdi,[k_poll_j1]
    call out_zstr
    xor edi,edi
    mov eax,60
    syscall

run_tool_run_budget:
    call lib_fs_init
    mov dword [use_real_c_app],1
    lea rdi,[k_s_noisy]
    mov esi,5
    lea rdx,[k_app_noisy_src]
    mov ecx,K_APP_NOISY_LEN
    mov r8d,APP_LANG_C
    xor r9d,r9d
    call app_fs_write
    mov qword [q35_hud_metrics+HM_CTX_MAX],2048
    mov qword [q35_hud_metrics+HM_CTX_POS],1024
    lea rdi,[ag_tool_name]
    lea rsi,[k_s_tool_run]
    call copy_zstr
    mov [ag_tool_name_len],eax
    lea rdi,[ag_arg_name]
    lea rsi,[k_s_noisy]
    call copy_zstr
    mov [ag_arg_name_len],eax
    mov dword [ag_arg_arg_len],0
    call exec_and_print
    xor edi,edi
    mov eax,60
    syscall

; Mock HAL hooks for /system, /prompt, and TUI TTFT stats tests
mock_enc_one:
    ; LLM_OPS_ENCODE(rdi=text, rsi=len, rdx=out_ids, rcx=cap) -> rax=1
    mov dword [rdx],1
    mov eax,1
    ret

mock_reset_nop:
    ret

mock_prefill_nop:
    add [mock_prefill_toks],esi
    ret

mock_greedy_ttft:
    mov qword [ag_ttft_ms],42
    mov eax,151645                      ; IM_END
    ret

setup_sys_mock_hal:
    lea rax,[mock_enc_one]
    mov [llm_ops_table+LLM_OPS_ENCODE],rax
    lea rax,[mock_reset_nop]
    mov [llm_ops_table+LLM_OPS_RESET],rax
    lea rax,[mock_prefill_nop]
    mov [llm_ops_table+LLM_OPS_PREFILL],rax
    lea rax,[mock_greedy_ttft]
    mov [llm_ops_table+LLM_OPS_GREEDY_HEAD],rax
    mov dword [llm_info_cur+LLM_INFO_TOK_IM_END],151645
    mov qword [q35_hud_metrics+HM_CTX_POS],12
    mov qword [q35_hud_metrics+HM_CTX_MAX],4096
    ret

run_sys_cmd_inline:
    call setup_sys_mock_hal
    mov byte [agent_kv_started],1
    lea rdi,[k_t_sys_set]
    call agent_cmd_system
    mov r12d,eax                        ; handled_set
    movzx r13d,byte [agent_kv_started]  ; kv_after_set (must be 0)

    lea rdi,[http_resp_buf]
    lea r14,[rdi+65000]
    lea rsi,[k_sc_j0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_sc_j1]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64

    ; Emit system prompt with tools_en=1
    push rdi
    lea rdi,[agent_tok_ids]
    mov esi,1024
    mov edx,1
    call agent_emit_sys_prompt
    pop rdi
    lea rsi,[k_sc_j2]
    call http_buf_puts
    push rdi
    lea rdi,[agent_tool_resp]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[agent_tool_resp]
    call json_escape_append

    ; Emit system prompt with tools_en=0
    push rdi
    lea rdi,[agent_tok_ids]
    mov esi,1024
    xor edx,edx
    call agent_emit_sys_prompt
    pop rdi
    lea rsi,[k_sc_j3]
    call http_buf_puts
    push rdi
    lea rdi,[agent_tool_resp]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[agent_tool_resp]
    call json_escape_append

    ; Capture /system show output
    mov dword [wm_cap_len],0
    mov byte [wm_cap_buf],0
    mov dword [wm_cap_on],1
    push rdi
    lea rdi,[k_t_sys_show]
    call agent_cmd_system
    pop rdi
    mov dword [wm_cap_on],0
    lea rsi,[k_sc_j4]
    call http_buf_puts
    lea rsi,[wm_cap_buf]
    mov edx,[wm_cap_len]
    call json_escape_append

    ; Run /system clear and re-emit
    push rdi
    lea rdi,[k_t_sys_clear]
    call agent_cmd_system
    mov r12d,eax
    lea rdi,[agent_tok_ids]
    mov esi,1024
    mov edx,1
    call agent_emit_sys_prompt
    pop rdi
    lea rsi,[k_sc_j5]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_sc_j6]
    call http_buf_puts
    push rdi
    lea rdi,[agent_tool_resp]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[agent_tool_resp]
    call json_escape_append
    lea rsi,[k_ov_j4]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_sys_cmd_load:
    call setup_sys_mock_hal
    lea rdi,[k_t_sys_ld_ok]
    call agent_cmd_system
    mov r12d,eax
    lea rdi,[agent_tok_ids]
    mov esi,1024
    xor edx,edx
    call agent_emit_sys_prompt
    lea rdi,[http_resp_buf]
    lea r14,[rdi+32000]
    lea rsi,[k_sl_j0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_sl_j1]
    call http_buf_puts
    push rdi
    lea rdi,[agent_tool_resp]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[agent_tool_resp]
    call json_escape_append

    ; Failed load must preserve previous agent_custom_sys
    push rdi
    lea rdi,[k_t_sys_ld_miss]
    call agent_cmd_system
    mov r12d,eax
    lea rdi,[agent_tok_ids]
    mov esi,1024
    xor edx,edx
    call agent_emit_sys_prompt
    pop rdi
    lea rsi,[k_sl_j2]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_sl_j3]
    call http_buf_puts
    push rdi
    lea rdi,[agent_tool_resp]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[agent_tool_resp]
    call json_escape_append
    lea rsi,[k_ov_j4]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_prompt_file_cmd:
    call setup_sys_mock_hal
    lea rdi,[http_resp_buf]
    lea r14,[rdi+32000]

    ; 1. Explicit /PROMPTS/TASK.TXT
    push rdi
    lea rdi,[k_t_pf_path]
    call agent_cmd_prompt_file
    cmp eax,2
    sete al
    movzx r12d,al
    pop rdi
    lea rsi,[k_pf_j0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_pf_j1]
    call http_buf_puts
    push rdi
    lea rdi,[agent_prompt_file_buf]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[agent_prompt_file_buf]
    call json_escape_append

    ; 2. Bare TASK.TXT fallback into /PROMPTS
    mov byte [agent_prompt_file_buf],0
    push rdi
    lea rdi,[k_t_pf_bare]
    call agent_cmd_prompt_file
    cmp eax,2
    sete al
    movzx r12d,al
    pop rdi
    lea rsi,[k_pf_j2]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_pf_j3]
    call http_buf_puts
    push rdi
    lea rdi,[agent_prompt_file_buf]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[agent_prompt_file_buf]
    call json_escape_append

    ; 3. Missing file -> not loaded (rc != 2)
    push rdi
    lea rdi,[k_t_pf_miss]
    call agent_cmd_prompt_file
    cmp eax,2
    sete al
    movzx r12d,al
    pop rdi
    lea rsi,[k_pf_j4]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64

    ; 4. Bare /prompt -> usage (rc != 2)
    push rdi
    lea rdi,[k_os_c_prompt]
    call agent_cmd_prompt_file
    cmp eax,2
    sete al
    movzx r12d,al
    pop rdi
    lea rsi,[k_pf_j5]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_poll_j1]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_tui_stats_ttft:
    call setup_sys_mock_hal
    mov dword [wm_cap_len],0
    mov byte [wm_cap_buf],0
    mov dword [wm_cap_on],1
    lea rdi,[k_s_ok]
    mov esi,16
    xor edx,edx
    call agent_run_tui_turn
    mov dword [wm_cap_on],0
    lea rdi,[http_resp_buf]
    lea r14,[rdi+8192]
    lea rsi,[k_tt_j0]
    call http_buf_puts
    lea rsi,[wm_cap_buf]
    mov edx,[wm_cap_len]
    call json_escape_append
    lea rsi,[k_ov_j4]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_undo_multi:
    call setup_sys_mock_hal
    call agent_hist_reset
    mov byte [agent_kv_started],0

    ; 1. /undo on empty history
    lea rdi,[k_os_c_undo]
    call agent_cmd_undo
    mov r12d,eax                        ; empty_rc
    mov r13d,[agent_turn_cnt]           ; empty_turns

    ; 2. Run turn 1 ("first q")
    lea rdi,[k_t_q1]
    mov esi,16
    xor edx,edx
    call agent_run_tui_turn
    mov r15d,[agent_hist_len]           ; after_t1_hist

    ; 3. Run turn 2 ("second q")
    lea rdi,[k_t_q2]
    mov esi,16
    xor edx,edx
    call agent_run_tui_turn
    mov ebx,[agent_turn_cnt]            ; after_t2_turns
    mov ebp,[agent_hist_len]            ; after_t2_hist

    lea rdi,[http_resp_buf]
    lea r14,[rdi+16384]
    lea rsi,[k_um_j0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_um_j1]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_um_j2]
    call http_buf_puts
    mov eax,r15d
    call http_buf_u64
    lea rsi,[k_um_j3]
    call http_buf_puts
    mov eax,ebx
    call http_buf_u64
    lea rsi,[k_um_j4]
    call http_buf_puts
    mov eax,ebp
    call http_buf_u64

    ; 4. First /undo -> rewinds to turn 1 and replays via prefill
    mov dword [mock_prefill_toks],0
    push rdi
    lea rdi,[k_os_c_undo]
    call agent_cmd_undo
    pop rdi
    lea rsi,[k_um_j5]
    call http_buf_puts
    mov eax,[agent_turn_cnt]
    call http_buf_u64
    lea rsi,[k_um_j6]
    call http_buf_puts
    mov eax,[agent_hist_len]
    call http_buf_u64
    lea rsi,[k_um_j7]
    call http_buf_puts
    movzx eax,byte [agent_kv_started]
    call http_buf_u64
    lea rsi,[k_um_j8]
    call http_buf_puts
    mov eax,[mock_prefill_toks]
    call http_buf_u64

    ; 5. Second /undo -> rewinds to 0, kv_started=0
    push rdi
    lea rdi,[k_os_c_undo]
    call agent_cmd_undo
    pop rdi
    lea rsi,[k_um_j9]
    call http_buf_puts
    mov eax,[agent_turn_cnt]
    call http_buf_u64
    lea rsi,[k_um_j10]
    call http_buf_puts
    mov eax,[agent_hist_len]
    call http_buf_u64
    lea rsi,[k_um_j11]
    call http_buf_puts
    movzx eax,byte [agent_kv_started]
    call http_buf_u64
    lea rsi,[k_poll_j1]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_retry_turn:
    call setup_sys_mock_hal
    call agent_hist_reset
    mov dword [agent_last_prompt_len],0
    mov byte [agent_kv_started],0

    ; 1. /retry when empty -> rc=1
    lea rdi,[k_os_c_retry]
    call agent_cmd_retry
    mov r12d,eax                        ; rc_empty

    ; 2. Run 2 turns
    lea rdi,[k_t_q1]
    mov esi,16
    xor edx,edx
    call agent_run_tui_turn
    mov r15d,[agent_hist_len]           ; after_t1_hist

    lea rdi,[k_t_q_retry]
    mov esi,16
    xor edx,edx
    call agent_run_tui_turn

    ; 3. /retry -> rc=2, rewinds to turn 1, agent_last_prompt intact
    lea rdi,[k_os_c_retry]
    call agent_cmd_retry
    mov r13d,eax                        ; rc_retry
    mov ebx,[agent_turn_cnt]            ; turns_after_rewind
    mov ebp,[agent_hist_len]            ; hist_after_rewind

    ; 4. Re-run agent_last_prompt (simulating .os_lp dispatch)
    lea rdi,[agent_last_prompt]
    mov esi,16
    xor edx,edx
    call agent_run_tui_turn

    lea rdi,[http_resp_buf]
    lea r14,[rdi+16384]
    lea rsi,[k_rt_j0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_rt_j1]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_rt_j2]
    call http_buf_puts
    lea rsi,[agent_last_prompt]
    mov edx,[agent_last_prompt_len]
    call json_escape_append
    lea rsi,[k_rt_j3]
    call http_buf_puts
    mov eax,r15d
    call http_buf_u64
    lea rsi,[k_rt_j4]
    call http_buf_puts
    mov eax,ebx
    call http_buf_u64
    lea rsi,[k_rt_j5]
    call http_buf_puts
    mov eax,ebp
    call http_buf_u64
    lea rsi,[k_rt_j6]
    call http_buf_puts
    mov eax,[agent_turn_cnt]
    call http_buf_u64
    lea rsi,[k_poll_j1]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_export_full_and_code:
    mov dword [agent_last_reply_len],0
    mov dword [mock_fat_write_cnt],0

    ; 1. /export with empty reply -> handled=1, 0 writes
    lea rdi,[k_t_exp_full]
    call agent_cmd_export
    mov r12d,eax                        ; rc_empty
    mov r13d,[mock_fat_write_cnt]       ; writes_after_empty

    ; 2. Feed thinking chunk (must be excluded) + real reply with 2 code blocks
    mov byte [ag_in_think],1
    lea rdi,[k_t_exp_think]
    mov esi,K_T_EXP_THINK_LEN
    xor edx,edx
    call agent_tui_out_cb
    mov byte [ag_in_think],0
    mov byte [ag_tc_state],0
    lea rdi,[k_t_exp_reply]
    mov esi,K_T_EXP_REPLY_LEN
    xor edx,edx
    call agent_tui_out_cb

    lea rdi,[http_resp_buf]
    lea r14,[rdi+32000]
    lea rsi,[k_ex_j0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_ex_j1]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64

    ; 3. /export REPLY.TXT (defaults to /EXPORTS/REPLY.TXT)
    push rdi
    lea rdi,[k_t_exp_full]
    call agent_cmd_export
    mov r12d,eax
    pop rdi
    lea rsi,[k_ex_j2]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_ex_j3]
    call http_buf_puts
    push rdi
    lea rdi,[mock_fat_w_dir]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[mock_fat_w_dir]
    call json_escape_append
    lea rsi,[k_ex_j4]
    call http_buf_puts
    push rdi
    lea rdi,[mock_fat_w_name]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[mock_fat_w_name]
    call json_escape_append
    lea rsi,[k_ex_j5]
    call http_buf_puts
    lea rsi,[mock_fat_w_body]
    mov edx,[mock_fat_w_len]
    call json_escape_append

    ; 4. /export code FINAL.PY (extracts LAST fenced block)
    push rdi
    lea rdi,[k_t_exp_code]
    call agent_cmd_export
    mov r12d,eax
    pop rdi
    lea rsi,[k_ex_j6]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_ex_j7]
    call http_buf_puts
    push rdi
    lea rdi,[mock_fat_w_dir]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[mock_fat_w_dir]
    call json_escape_append
    lea rsi,[k_ex_j8]
    call http_buf_puts
    push rdi
    lea rdi,[mock_fat_w_name]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[mock_fat_w_name]
    call json_escape_append
    lea rsi,[k_ex_j9]
    call http_buf_puts
    lea rsi,[mock_fat_w_body]
    mov edx,[mock_fat_w_len]
    call json_escape_append

    ; 5. /export /CUSTOM/OUT.TXT (explicit subdir)
    push rdi
    lea rdi,[k_t_exp_sub]
    call agent_cmd_export
    mov r12d,eax
    pop rdi
    lea rsi,[k_ex_j10]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_ex_j11]
    call http_buf_puts
    push rdi
    lea rdi,[mock_fat_w_dir]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[mock_fat_w_dir]
    call json_escape_append
    lea rsi,[k_ex_j12]
    call http_buf_puts
    push rdi
    lea rdi,[mock_fat_w_name]
    call ag_zlen
    mov edx,eax
    pop rdi
    lea rsi,[mock_fat_w_name]
    call json_escape_append
    lea rsi,[k_ov_j4]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_export_edge_cases:
    mov dword [agent_last_reply_len],0
    mov dword [mock_fat_write_cnt],0
    mov byte [ag_in_think],0
    mov byte [ag_tc_state],0
    lea rdi,[k_t_q1]
    mov esi,14
    xor edx,edx
    call agent_tui_out_cb

    lea rdi,[k_t_exp_code]
    call agent_cmd_export
    mov r12d,eax
    lea rdi,[k_os_c_export]
    call agent_cmd_export
    mov r13d,eax
    lea rdi,[k_t_exp_code_only]
    call agent_cmd_export
    mov r15d,eax

    lea rdi,[http_resp_buf]
    lea r14,[rdi+4096]
    lea rsi,[k_ee_j0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_ee_j1]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_ee_j2]
    call http_buf_puts
    mov eax,r15d
    call http_buf_u64
    lea rsi,[k_ee_j3]
    call http_buf_puts
    mov eax,[mock_fat_write_cnt]
    call http_buf_u64
    lea rsi,[k_poll_j1]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

mock_set_sampling:
    mov [mock_samp_t],edi
    mov [mock_samp_p],esi
    mov [mock_samp_k],edx
    ret

mock_set_rp:
    mov [mock_samp_rp],edi
    ret

run_sampling_cmds:
    lea rax,[mock_set_sampling]
    mov [llm_ops_table+LLM_OPS_SET_SAMPLING],rax
    lea rax,[mock_set_rp]
    mov [llm_ops_table+LLM_OPS_SET_REPEAT_PEN],rax
    mov dword [agent_temp_milli],600
    mov dword [agent_top_p_milli],950
    mov dword [agent_top_k],20
    mov dword [agent_rp_milli],1050

    ; Valid updates
    lea rdi,[k_t_samp_k]
    call agent_cmd_sampling
    mov r12d,eax                        ; rc_k
    lea rdi,[k_t_samp_p]
    call agent_cmd_sampling
    mov r13d,eax                        ; rc_p
    lea rdi,[k_t_samp_rp]
    call agent_cmd_sampling
    mov r15d,eax                        ; rc_rp

    ; Snapshot values received by HAL
    mov ebx,[mock_samp_k]
    mov ebp,[mock_samp_p]

    ; Invalid updates must NOT mutate settings
    lea rdi,[k_t_samp_bad_k]
    call agent_cmd_sampling
    mov [mock_bad_k_rc],eax
    lea rdi,[k_t_samp_bad_p]
    call agent_cmd_sampling
    mov [mock_bad_p_rc],eax
    lea rdi,[k_t_samp_bad_rp]
    call agent_cmd_sampling
    mov [mock_bad_rp_rc],eax

    ; Capture show outputs
    mov dword [wm_cap_len],0
    mov byte [wm_cap_buf],0
    mov dword [wm_cap_on],1
    lea rdi,[k_os_c_topk]
    call agent_cmd_sampling
    lea rdi,[k_os_c_topp]
    call agent_cmd_sampling
    lea rdi,[k_os_c_rp]
    call agent_cmd_sampling
    mov dword [wm_cap_on],0

    lea rdi,[http_resp_buf]
    lea r14,[rdi+16384]
    lea rsi,[k_sm_j0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_sm_j1]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_sm_j2]
    call http_buf_puts
    mov eax,r15d
    call http_buf_u64
    lea rsi,[k_sm_j3]
    call http_buf_puts
    mov eax,ebx
    call http_buf_u64
    lea rsi,[k_sm_j4]
    call http_buf_puts
    mov eax,ebp
    call http_buf_u64
    lea rsi,[k_sm_j5]
    call http_buf_puts
    mov eax,[mock_samp_rp]
    call http_buf_u64
    lea rsi,[k_sm_j6]
    call http_buf_puts
    mov eax,[mock_bad_k_rc]
    call http_buf_u64
    lea rsi,[k_sm_j7]
    call http_buf_puts
    mov eax,[mock_bad_p_rc]
    call http_buf_u64
    lea rsi,[k_sm_j8]
    call http_buf_puts
    mov eax,[mock_bad_rp_rc]
    call http_buf_u64
    lea rsi,[k_sm_j9]
    call http_buf_puts
    mov eax,[agent_top_k]
    call http_buf_u64
    lea rsi,[k_sm_j10]
    call http_buf_puts
    mov eax,[agent_top_p_milli]
    call http_buf_u64
    lea rsi,[k_sm_j11]
    call http_buf_puts
    mov eax,[agent_rp_milli]
    call http_buf_u64
    lea rsi,[k_sm_j12]
    call http_buf_puts
    lea rsi,[wm_cap_buf]
    mov edx,[wm_cap_len]
    call json_escape_append
    lea rsi,[k_ov_j4]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

; Mock vision encode: records len, checks byte[8]==0 (NUL preserved!), returns 16 tokens @ 0x12345000
mock_vis_encode:
    mov [mock_vis_enc_len],esi
    xor eax,eax
    cmp esi,16
    jb .no_nul
    cmp byte [rdi+8],0
    jne .no_nul
    mov eax,1
.no_nul:
    mov [mock_vis_enc_nul_ok],eax
    mov eax,16
    mov edx,0x12345000
    ret

; Mock vision turn prefill tracker: records 'T' (text), 'S' (vis_start), 'X' (vis_end)
mock_vis_prefill:
    push rcx
    push rdx
    mov ecx,[mock_vis_trace_len]
    cmp ecx,30
    jae .done
    mov al,'T'
    cmp rsi,1
    jne .store
    mov edx,[rdi]
    cmp edx,255999
    jne .chk_e
    mov al,'S'
    mov [mock_vis_saw_s],edx
    jmp .store
.chk_e:
    cmp edx,256000
    jne .store
    mov al,'X'
    mov [mock_vis_saw_e],edx
.store:
    lea rdx,[mock_vis_trace]
    mov [rdx+rcx],al
    inc ecx
    mov byte [rdx+rcx],0
    mov [mock_vis_trace_len],ecx
.done:
    pop rdx
    pop rcx
    ret

mock_vis_prefill_embeds:
    mov [mock_vis_emb_va],rdi
    mov [mock_vis_emb_toks],esi
    mov ecx,[mock_vis_trace_len]
    cmp ecx,30
    jae .done
    lea rdx,[mock_vis_trace]
    mov byte [rdx+rcx],'E'
    inc ecx
    mov byte [rdx+rcx],0
    mov [mock_vis_trace_len],ecx
.done:
    ret

; Helper: copy wm_cap_buf to a local dest buffer (rdi) and reset wm_cap
snap_wm_cap:
    push rsi
    push rcx
    lea rsi,[wm_cap_buf]
    mov ecx,[wm_cap_len]
    cmp ecx,250
    jbe .ok
    mov ecx,250
.ok:
    rep movsb
    mov byte [rdi],0
    mov dword [wm_cap_len],0
    mov byte [wm_cap_buf],0
    pop rcx
    pop rsi
    ret

run_vision_cmds:
    mov dword [wm_cap_on],1
    mov dword [wm_cap_len],0
    mov dword [llm_info_cur+LLM_INFO_FLAGS],0
    mov dword [agent_vis_pending_toks],0
    mov qword [llm_ops_table+LLM_OPS_VISION_ENCODE],0

    ; 1. /vision when disabled
    lea rdi,[k_t_vis_cmd]
    call agent_cmd_vision
    mov [mock_vis_rc0],eax
    lea rdi,[mock_vis_out0]
    call snap_wm_cap

    ; 2. /image TEST.PNG when disabled
    lea rdi,[k_t_img_ok]
    call agent_cmd_vision
    mov [mock_vis_rc1],eax
    lea rdi,[mock_vis_out1]
    call snap_wm_cap

    ; Enable vision + mock encoder
    mov dword [llm_info_cur+LLM_INFO_FLAGS],LLM_FLAG_VISION
    lea rax,[mock_vis_encode]
    mov [llm_ops_table+LLM_OPS_VISION_ENCODE],rax

    ; 3. /image TEST.PNG (resolves via /IMAGES/TEST.PNG, preserves NUL bytes!)
    lea rdi,[k_t_img_ok]
    call agent_cmd_vision
    mov [mock_vis_rc2],eax
    mov eax,[agent_vis_pending_toks]
    mov [mock_vis_pend1],eax
    lea rdi,[mock_vis_out2]
    call snap_wm_cap

    ; 4. /vision when enabled with pending tokens
    lea rdi,[k_t_vis_cmd]
    call agent_cmd_vision
    mov [mock_vis_rc3],eax
    lea rdi,[mock_vis_out3]
    call snap_wm_cap

    ; 5. /image clear
    lea rdi,[k_t_img_clr]
    call agent_cmd_vision
    mov [mock_vis_rc4],eax
    mov eax,[agent_vis_pending_toks]
    mov [mock_vis_pend2],eax
    mov dword [wm_cap_len],0

    ; 6. /image MISSING.PNG
    lea rdi,[k_t_img_miss]
    call agent_cmd_vision
    mov [mock_vis_rc5],eax
    lea rdi,[mock_vis_out4]
    call snap_wm_cap

    ; Emit JSON report
    lea rdi,[http_resp_buf]
    lea r14,[rdi+16384]
    lea rsi,[k_vc_j0]
    call http_buf_puts
    mov eax,[mock_vis_rc0]
    call http_buf_u64
    lea rsi,[k_vc_j1]
    call http_buf_puts
    lea rsi,[mock_vis_out0]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_vc_j2]
    call http_buf_puts
    mov eax,[mock_vis_rc1]
    call http_buf_u64
    lea rsi,[k_vc_j3]
    call http_buf_puts
    lea rsi,[mock_vis_out1]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_vc_j4]
    call http_buf_puts
    mov eax,[mock_vis_rc2]
    call http_buf_u64
    lea rsi,[k_vc_j5]
    call http_buf_puts
    mov eax,[mock_vis_enc_len]
    call http_buf_u64
    lea rsi,[k_vc_j6]
    call http_buf_puts
    mov eax,[mock_vis_enc_nul_ok]
    call http_buf_u64
    lea rsi,[k_vc_j7]
    call http_buf_puts
    mov eax,[mock_vis_pend1]
    call http_buf_u64
    lea rsi,[k_vc_j8]
    call http_buf_puts
    lea rsi,[mock_vis_out2]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_vc_j9]
    call http_buf_puts
    mov eax,[mock_vis_rc3]
    call http_buf_u64
    lea rsi,[k_vc_j10]
    call http_buf_puts
    lea rsi,[mock_vis_out3]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_vc_j11]
    call http_buf_puts
    mov eax,[mock_vis_rc4]
    call http_buf_u64
    lea rsi,[k_vc_j12]
    call http_buf_puts
    mov eax,[mock_vis_pend2]
    call http_buf_u64
    lea rsi,[k_vc_j13]
    call http_buf_puts
    mov eax,[mock_vis_rc5]
    call http_buf_u64
    lea rsi,[k_vc_j14]
    call http_buf_puts
    lea rsi,[mock_vis_out4]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ov_j4]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

run_vision_turn_splice:
    ; Set up Gemma family + vision tokens + mock HAL hooks
    mov dword [llm_info_cur+LLM_INFO_FAMILY_ID],FAM_GEMMA
    mov dword [llm_info_cur+LLM_INFO_FLAGS],LLM_FLAG_VISION | LLM_FLAG_VIS_GEMMA3
    mov dword [llm_info_cur+LLM_INFO_TOK_IM_START],105
    mov dword [llm_info_cur+LLM_INFO_TOK_IM_END],106
    mov dword [llm_info_cur+LLM_INFO_TOK_BOS],2
    mov dword [llm_info_cur+LLM_INFO_TOK_VIS_S],255999
    mov dword [llm_info_cur+LLM_INFO_TOK_VIS_E],256000
    mov qword [llm_info_cur+LLM_INFO_CTX_POS],0
    mov qword [llm_info_cur+LLM_INFO_CTX_MAX],4096
    mov qword [q35_hud_metrics+HM_CTX_POS],0
    mov qword [q35_hud_metrics+HM_CTX_MAX],4096
    mov edi,FAM_GEMMA
    call chat_fam_by_id
    mov [agent_fam_ptr],rax
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    mov byte [agent_no_think],1
    mov byte [agent_tools_on],0
    mov dword [agent_vis_pending_toks],16
    mov qword [agent_vis_pending_va],0x12345000
    mov dword [mock_vis_trace_len],0
    mov byte [mock_vis_trace],0
    lea rax,[mock_encode_1per8]
    mov [llm_ops_table+LLM_OPS_ENCODE],rax
    lea rax,[mock_vis_prefill]
    mov [llm_ops_table+LLM_OPS_PREFILL],rax
    lea rax,[mock_vis_prefill_embeds]
    mov [llm_ops_table+LLM_OPS_PREFILL_EMBEDS],rax
    lea rax,[mock_greedy_eos]
    mov [llm_ops_table+LLM_OPS_GREEDY_HEAD],rax
    lea rax,[mock_decode_piece]
    mov [llm_ops_table+LLM_OPS_DECODE_PIECE],rax
    lea rax,[mock_commit_noop]
    mov [llm_ops_table+LLM_OPS_COMMIT_LAST],rax
    lea rax,[mock_get_info_cur]
    mov [llm_ops_table+LLM_OPS_GET_INFO],rax

    lea rdi,[k_t_q1]
    mov esi,16
    xor edx,edx
    call agent_run_tui_turn

    lea rdi,[http_resp_buf]
    lea r14,[rdi+16384]
    lea rsi,[k_vs_j0]
    call http_buf_puts
    lea rsi,[mock_vis_trace]
    call http_buf_puts
    lea rsi,[k_vs_j1]
    call http_buf_puts
    mov eax,[mock_vis_emb_toks]
    call http_buf_u64
    lea rsi,[k_vs_j2]
    call http_buf_puts
    mov rax,[mock_vis_emb_va]
    call http_buf_u64
    lea rsi,[k_vs_j3]
    call http_buf_puts
    mov eax,[mock_vis_saw_s]
    call http_buf_u64
    lea rsi,[k_vs_j4]
    call http_buf_puts
    mov eax,[mock_vis_saw_e]
    call http_buf_u64
    lea rsi,[k_vs_j5]
    call http_buf_puts
    mov eax,[agent_vis_pending_toks]
    call http_buf_u64
    lea rsi,[k_vc_end]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,1
    syscall
    xor edi,edi
    mov eax,60
    syscall

mock_greedy_eos:
    mov eax,106
    ret

mock_get_info_cur:
    push rsi
    push rcx
    lea rsi,[llm_info_cur]
    mov ecx,128
    rep movsb
    pop rcx
    pop rsi
    ret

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
k_cmd_parse_api_only:   db 'parse_api_only',0
k_cmd_lib_write_ok:     db 'lib_write_ok',0
k_cmd_lib_write_fail:   db 'lib_write_fail',0
k_cmd_lib_patch:        db 'lib_patch',0
k_cmd_lib_read_budget:  db 'lib_read_budget',0
k_cmd_lib_usb:          db 'lib_usb',0
k_s_api_only:           db 'api_only',0
k_s_true:               db 'true',0
k_s_false:              db 'false',0
k_s_lib_write:          db 'lib_write',0
k_s_lib_patch:          db 'lib_patch',0
k_s_lib_list:           db 'lib_list',0
k_s_lib_read:           db 'lib_read',0
k_s_lib_save:           db 'lib_save',0
k_s_lib_load:           db 'lib_load',0
k_s_lib_unload:         db 'lib_unload',0
k_s_lib_delete:         db 'lib_delete',0
k_s_base_h:             db 'base.h',0
k_s_geo:                db 'geo',0
k_s_geo_h:              db 'geo.h',0
k_s_good:               db 'good',0
k_ml_name:              db 'vec3',0
k_ml_code:              db '// @desc: 3D vectors',10,'int v3() { return 3; }',10,0
K_ML_CODE_LEN           equ ($ - k_ml_code - 1)
k_mock_lib_file:        db 'VEC3.H',0
k_stub_unsaved:         db 'not saved on drive',0
k_lib_base_src:         db '// @desc: base "math" \ helpers',10,'#define BASE_K 1',10,'int add1(int x) { return x + BASE_K; }',10,0
k_lib_geo_src:          db '// @desc: geometry helpers',10,'#include "base.h"',10,'#define GEO_TWO 2',10,'int hidden_g = 9;',10,'int geo_calc(int x) { return add1(x) * GEO_TWO; }',10,'int lib_selftest() { return geo_calc(4) == 10 ? 0 : 1; }',10,0
k_lib_good_src:         db '// @desc: good lib',10,'int good_val() { return 10; }',10,'int lib_selftest() { return good_val() >= 10 ? 0 : 1; }',10,0
k_lib_bad_syn:          db 'int broken( {',10,0
k_lib_bad_self:         db '#include "good.h"',10,'int x() { return good_val(); }',10,0
k_lib_bad_ret:          db 'int lib_selftest() { return 9; }',10,0
k_lib_bad_div0:         db 'int lib_selftest() { int z = 0; return 1 / z; }',10,0
k_lp_find_ok:           db 'return 10;',0
k_lp_rep_ok:            db 'return 20;',0
k_lp_rep_bad:           db 'return 1;',0
k_po_j0:                db '{"t":',0
k_po_j1:                db ',"f":',0
k_lw_j0:                db '{"w1":',0
k_lw_j1:                db ',"w2":',0
k_lw_j2:                db ',"list":',0
k_lw_j3:                db ',"read":',0
k_lw_j4:                db ',"api":',0
k_lw_j5:                db ',"inspect":',0
k_lf_j0:                db '{"syn":',0
k_lf_j1:                db ',"self":',0
k_lf_j2:                db ',"ret":',0
k_lf_j3:                db ',"div0":',0
k_lf_j4:                db ',"kept":',0
k_lp_j0:                db '{"ok":',0
k_lp_j1:                db ',"nf":',0
k_lp_j2:                db ',"bad":',0
k_lp_j3:                db ',"kept":',0
k_lu_j0:                db '{"ul_unsaved":',0
k_lu_j1:                db ',"save":',0
k_lu_j2:                db ',"ul_ok":',0
k_lu_j3:                db ',"load":',0
k_lu_j4:                db ',"app_save":',0
k_lu_j5:                db ',"del":',0
k_cmd_parse_arg:        db 'parse_arg',0
k_cmd_tool_run_e2e:     db 'tool_run_e2e',0
k_cmd_tool_run_errs:    db 'tool_run_errs',0
k_cmd_tool_run_budget:  db 'tool_run_budget',0
k_s_arg:                db 'arg',0
k_s_6x7:                db '6*7',0
k_s_mathx:              db 'mathx',0
k_s_solver:             db 'solver',0
k_s_tool_run:           db 'tool_run',0
k_s_plain:              db 'plain',0
k_s_faulty:             db 'faulty',0
k_s_noisy:              db 'noisy',0
k_s_boom:               db 'boom',0
k_s_ok:                 db 'ok',0
k_lib_mathx_src:        db 'int mul(int a, int b) { return a * b; }',10,0
k_app_solver_src:
db '#include "mathx.h"',10
db 'int calls = 0;',10
db 'int on_tool(char *arg) {',10
db '  char b[32];',10
db '  int a = arg[0] - 48;',10
db '  int c = arg[2] - 48;',10
db '  int r = mul(a, c);',10
db '  calls += 1;',10
db '  if (calls == 1) snprintf(b, 32, "%d", r);',10
db '  else snprintf(b, 32, "%d#%d", r, calls);',10
db '  tool_out(b);',10
db '  return calls - 1;',10
db '}',10,0
k_app_plain_src:        db 'void on_draw() { clear(0); }',10,0
K_APP_PLAIN_LEN         equ ($ - k_app_plain_src - 1)
k_app_faulty_src:
db 'int on_tool(char *arg) {',10
db '  if (arg[0] == 98) {',10
db '    tool_out("bad\"\\n\x01");',10
db '    int z = 0;',10
db '    return 1 / z;',10
db '  }',10
db '  tool_out("alive");',10
db '  return 0;',10
db '}',10,0
K_APP_FAULTY_LEN        equ ($ - k_app_faulty_src - 1)
k_app_noisy_src:
db 'int on_tool(char *arg) {',10
db '  tool_out("q\"\\s\n\r\t\x01");',10
db '  int i;',10
db '  for (i = 0; i < 200; i++) tool_out("0123456789");',10
db '  return 0;',10
db '}',10,0
K_APP_NOISY_LEN         equ ($ - k_app_noisy_src - 1)
k_pa_j0:                db '{"norm":',0
k_pa_j1:                db ',"empty":',0
k_pa_j2:                db ',"clamp":',0
k_tr_j0:                db '{"lib":',0
k_tr_j1:                db ',"app":',0
k_tr_j2:                db ',"list":',0
k_tr_j3:                db ',"run1":',0
k_tr_j4:                db ',"run2":',0
k_tr_j5:                db ',"wm_mode":',0
k_tr_j6:                db ',"wm_app":',0
k_te_j0:                db '{"plain":',0
k_te_j1:                db ',"fault":',0
k_te_j2:                db ',"recover":',0
k_te_j3:                db ',"missing":',0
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
k_cmd_sys_inline:   db 'sys_cmd_inline',0
k_cmd_sys_load:     db 'sys_cmd_load',0
k_cmd_prompt_file:  db 'prompt_file_cmd',0
k_cmd_tui_ttft:     db 'tui_stats_ttft',0
k_mock_sys_fname:   db 'SYS.TXT',0
k_mock_task_fname:  db 'TASK.TXT',0
k_mock_sys_body:    db 'System from FAT32 file.'
K_MOCK_SYS_LEN      equ ($ - k_mock_sys_body)
k_mock_task_body:   db 'Line 1',10,'Line',0,'2 ok'
K_MOCK_TASK_LEN     equ ($ - k_mock_task_body)
k_t_sys_set:        db '/system Be concise and factual.',0
k_t_sys_show:       db '/system show',0
k_t_sys_clear:      db '/system clear',0
k_t_sys_ld_ok:      db '/system load /PROMPTS/SYS.TXT',0
k_t_sys_ld_miss:    db '/system load /PROMPTS/NOPE.TXT',0
k_t_pf_path:        db '/prompt /PROMPTS/TASK.TXT',0
k_t_pf_bare:        db '/prompt TASK.TXT',0
k_t_pf_miss:        db '/prompt NOPE.TXT',0
k_sc_j0:            db '{"handled_set":',0
k_sc_j1:            db ',"kv_after_set":',0
k_sc_j2:            db ',"emitted_tools":"',0
k_sc_j3:            db '","emitted_notools":"',0
k_sc_j4:            db '","show_out":"',0
k_sc_j5:            db '","handled_clear":',0
k_sc_j6:            db ',"emitted_after_clear":"',0
k_sl_j0:            db '{"handled_ok":',0
k_sl_j1:            db ',"emitted":"',0
k_sl_j2:            db '","handled_miss":',0
k_sl_j3:            db ',"after_miss":"',0
k_pf_j0:            db '{"rc_path":',0
k_pf_j1:            db ',"buf_path":"',0
k_pf_j2:            db '","rc_fallback":',0
k_pf_j3:            db ',"buf_fallback":"',0
k_pf_j4:            db '","rc_miss":',0
k_pf_j5:            db ',"rc_usage":',0
k_tt_j0:            db '{"chat_out":"',0
k_cmd_undo_multi:   db 'undo_multi',0
k_cmd_retry_turn:   db 'retry_turn',0
k_t_q1:             db 'first question',0
k_t_q2:             db 'second question',0
k_t_q_retry:        db 'explain closures',0
k_um_j0:            db '{"empty_rc":',0
k_um_j1:            db ',"empty_turns":',0
k_um_j2:            db ',"after_t1_hist":',0
k_um_j3:            db ',"after_t2_turns":',0
k_um_j4:            db ',"after_t2_hist":',0
k_um_j5:            db ',"u1_turns":',0
k_um_j6:            db ',"u1_hist":',0
k_um_j7:            db ',"u1_kv_started":',0
k_um_j8:            db ',"u1_replayed":',0
k_um_j9:            db ',"u2_turns":',0
k_um_j10:           db ',"u2_hist":',0
k_um_j11:           db ',"u2_kv_started":',0
k_rt_j0:            db '{"rc_empty":',0
k_rt_j1:            db ',"rc_retry":',0
k_rt_j2:            db ',"retry_prompt":"',0
k_rt_j3:            db '","after_t1_hist":',0
k_rt_j4:            db ',"turns_after_rewind":',0
k_rt_j5:            db ',"hist_after_rewind":',0
k_rt_j6:            db ',"turns_after_rerun":',0
k_cmd_exp_full:     db 'export_full_and_code',0
k_cmd_exp_edge:     db 'export_edge_cases',0
k_t_exp_full:       db '/export REPLY.TXT',0
k_t_exp_code:       db '/export code FINAL.PY',0
k_t_exp_sub:        db '/export /CUSTOM/OUT.TXT',0
k_t_exp_code_only:  db '/export code',0
k_t_exp_think:      db 'secret thought'
K_T_EXP_THINK_LEN   equ ($ - k_t_exp_think)
k_t_exp_reply:      db 'Here is code:',10,'```c',10,'int a=1;',10,'```',10,'And final:',10,'```python',10,'def hi():',10,'    return 42',10,'```',10
K_T_EXP_REPLY_LEN   equ ($ - k_t_exp_reply)
k_ex_j0:            db '{"rc_empty":',0
k_ex_j1:            db ',"writes_after_empty":',0
k_ex_j2:            db ',"rc_full":',0
k_ex_j3:            db ',"full_dir":"',0
k_ex_j4:            db '","full_file":"',0
k_ex_j5:            db '","full_body":"',0
k_ex_j6:            db '","rc_code":',0
k_ex_j7:            db ',"code_dir":"',0
k_ex_j8:            db '","code_file":"',0
k_ex_j9:            db '","code_body":"',0
k_ex_j10:           db '","rc_subdir":',0
k_ex_j11:           db ',"sub_dir":"',0
k_ex_j12:           db '","sub_file":"',0
k_ee_j0:            db '{"rc_nocode":',0
k_ee_j1:            db ',"rc_usage1":',0
k_ee_j2:            db ',"rc_usage2":',0
k_ee_j3:            db ',"total_writes":',0
k_cmd_sampling:     db 'sampling_cmds',0
k_t_samp_k:         db '/top-k 40',0
k_t_samp_p:         db '/top-p 0.9',0
k_t_samp_rp:        db '/repeat-penalty 1.15',0
k_t_samp_bad_k:     db '/top-k 0',0
k_t_samp_bad_p:     db '/top-p 1.5',0
k_t_samp_bad_rp:    db '/repeat-penalty 0.2',0
k_sm_j0:            db '{"rc_k":',0
k_sm_j1:            db ',"rc_p":',0
k_sm_j2:            db ',"rc_rp":',0
k_sm_j3:            db ',"got_k":',0
k_sm_j4:            db ',"got_p_bits":',0
k_sm_j5:            db ',"got_rp_bits":',0
k_sm_j6:            db ',"bad_k_rc":',0
k_sm_j7:            db ',"bad_p_rc":',0
k_sm_j8:            db ',"bad_rp_rc":',0
k_sm_j9:            db ',"after_bad_k":',0
k_sm_j10:           db ',"after_bad_p_milli":',0
k_sm_j11:           db ',"after_bad_rp_milli":',0
k_sm_j12:           db ',"show_out":"',0
k_cmd_vis_cmds:     db 'vision_cmds',0
k_cmd_vis_splice:   db 'vision_turn_splice',0
k_mock_img_fname:   db 'TEST.PNG',0
k_mock_img_body:    db 0x89,'PNG',13,10,26,10,0,0,0,13,'IHDR'
K_MOCK_IMG_LEN      equ ($ - k_mock_img_body)
k_t_vis_cmd:        db '/vision',0
k_t_img_ok:         db '/image TEST.PNG',0
k_t_img_clr:        db '/image clear',0
k_t_img_miss:       db '/image MISSING.PNG',0
k_vc_j0:            db '{"rc_vis_off":',0
k_vc_j1:            db ',"out_off":"',0
k_vc_j2:            db '","rc_img_off":',0
k_vc_j3:            db ',"out_img_off":"',0
k_vc_j4:            db '","rc_img_ok":',0
k_vc_j5:            db ',"enc_len":',0
k_vc_j6:            db ',"enc_nul_ok":',0
k_vc_j7:            db ',"pending_after_load":',0
k_vc_j8:            db ',"out_img_ok":"',0
k_vc_j9:            db '","rc_vis_on":',0
k_vc_j10:           db ',"out_on":"',0
k_vc_j11:           db '","rc_img_clr":',0
k_vc_j12:           db ',"pending_after_clr":',0
k_vc_j13:           db ',"rc_img_miss":',0
k_vc_j14:           db ',"out_img_miss":"',0
k_vs_j0:            db '{"trace":"',0
k_vs_j1:            db '","emb_toks":',0
k_vs_j2:            db ',"emb_va":',0
k_vs_j3:            db ',"vis_start_tok":',0
k_vs_j4:            db ',"vis_end_tok":',0
k_vs_j5:            db ',"pending_after_turn":',0
k_vc_end:           db '}',10,0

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
mock_lib_saved:     resb 1
mock_lib_not_loaded: resb 1
alignb 4
use_real_c_app:     resd 1
thk_natural_at:     resd 1
mock_fat_in_prompts: resd 1
wm_cap_on:          resd 1
wm_cap_len:         resd 1
wm_cap_buf:         resb 4096
mock_prefill_toks:  resd 1
mock_fat_write_cnt: resd 1
mock_fat_w_len:     resd 1
mock_fat_cwd:       resb 64
mock_fat_w_dir:     resb 64
mock_fat_w_name:    resb 64
mock_fat_w_body:    resb 4096
mock_samp_t:        resd 1
mock_samp_p:        resd 1
mock_samp_k:        resd 1
mock_samp_rp:       resd 1
mock_bad_k_rc:      resd 1
mock_bad_p_rc:      resd 1
mock_bad_rp_rc:     resd 1
mock_vis_enc_len:   resd 1
mock_vis_enc_nul_ok: resd 1
mock_vis_trace_len: resd 1
mock_vis_saw_s:     resd 1
mock_vis_saw_e:     resd 1
mock_vis_emb_toks:  resd 1
mock_vis_rc0:       resd 1
mock_vis_rc1:       resd 1
mock_vis_rc2:       resd 1
mock_vis_rc3:       resd 1
mock_vis_rc4:       resd 1
mock_vis_rc5:       resd 1
mock_vis_pend1:     resd 1
mock_vis_pend2:     resd 1
alignb 8
mock_vis_emb_va:    resq 1
mock_vis_trace:     resb 32
mock_vis_out0:      resb 256
mock_vis_out1:      resb 256
mock_vis_out2:      resb 256
mock_vis_out3:      resb 256
mock_vis_out4:      resb 256
