; ============================================================================
; os/agent_harness.inc - Model-Agnostic Native Tool-Calling Loop & OS Entry
;
; Talks to the active LLM ONLY through hal/llm_ops.inc + os/chat_families.inc!
; Supports both JSON and Qwen3.5/3.6 XML (<function=...><parameter=...>) tool
; calls, multi-step execution (up to 6 steps) in the SAME KV cache, live theme
; edits, Ring-0 C app compilation + Right-Pane hot-reload, and Web UI patching,
; for BOTH local split-pane TUI and remote LAN HTTP/SSE clients!
; ============================================================================

%define AGENT_MAX_TOOL_STEPS    10
%define AGENT_CTX_TAIL          2       ; a cut-off reply still adds its last token and </think>
%define AGENT_TOK_CAP           16384   ; 16384 * 4 = 64 KiB token buffer
%define AGENT_TC_BUF_CAP        32768   ; 32 KiB raw <tool_call> payload
%define AGENT_RESP_CAP          16384   ; 16 KiB tool JSON response
%define AGENT_CODE_CAP          16384   ; 16 KiB decoded code/html argument
%define AGENT_FIND_CAP          4096    ; 4 KiB decoded find argument
%define AGENT_TOOL_ARG_CAP      2048    ; 2 KiB tool_run(name, arg) argument
%define AGENT_TOOL_OUT_CAP      4096    ; 4 KiB tool_run captured tool_out() buffer
%define AGENT_CUSTOM_SYS_CAP    4096    ; 4 KiB custom /system prompt buffer
%define AGENT_PROMPT_FILE_CAP   16384   ; 16 KiB /prompt <file> buffer
%define AGENT_HIST_TOK_CAP      65536   ; 64K token history for /undo & /retry
%define AGENT_LAST_REPLY_CAP    65536   ; 64 KiB last assistant reply for /export
%define AGENT_TURN_MAX          64
%define AGENT_MAX_KV_PAIRS      16
%ifndef COMPACT_BUILD_CAP
%define COMPACT_BUILD_CAP       12288
%endif

; ============================================================================
; Section 1: Dual-Format Tool-Call Parser (JSON + Qwen XML <function=...>)
; ============================================================================

; Helper: store parsed key/value pair into ag_arg_* AND ag_kv_pairs (for set_theme)
; rdi=key_ptr, esi=key_len, rdx=val_ptr, ecx=val_len
ag_store_arg:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; key_ptr
    mov r13d,esi                        ; key_len
    mov r14,rdx                         ; val_ptr
    mov r15d,ecx                        ; val_len

    ; Match "name"
    lea rdx,[k_aj_name]
    call http_slice_eq
    test eax,eax
    jz .chk_key
    mov ecx,r15d
    cmp ecx,62
    jbe .nm_l
    mov ecx,62
.nm_l:
    lea rdi,[ag_arg_name]
    mov rsi,r14
    mov [ag_arg_name_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_key:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_key]
    call http_slice_eq
    test eax,eax
    jz .chk_val
    mov ecx,r15d
    cmp ecx,62
    jbe .ky_l
    mov ecx,62
.ky_l:
    lea rdi,[ag_arg_key]
    mov rsi,r14
    mov [ag_arg_key_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_val:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_value]
    call http_slice_eq
    test eax,eax
    jnz .is_val
    mov rdi,r12                         ; "new_name" (app_rename) is kept where "value" is
    mov esi,r13d
    lea rdx,[k_aj_new_name]
    call http_slice_eq
    test eax,eax
.is_val:
    jz .chk_lang
    mov ecx,r15d
    cmp ecx,254
    jbe .vl_l
    mov ecx,254
.vl_l:
    lea rdi,[ag_arg_val]
    mov rsi,r14
    mov [ag_arg_val_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_lang:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_lang]
    call http_slice_eq
    test eax,eax
    jz .chk_open
    mov ecx,r15d
    cmp ecx,14
    jbe .lg_l
    mov ecx,14
.lg_l:
    lea rdi,[ag_arg_lang]
    mov rsi,r14
    mov [ag_arg_lang_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_open:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_open]
    call http_slice_eq
    test eax,eax
    jz .chk_api_only
    mov dword [ag_arg_open],1
    test r15d,r15d
    jz .done
    mov al,[r14]
    cmp al,'f'
    je .op_0
    cmp al,'F'
    je .op_0
    cmp al,'0'
    jne .done
.op_0:
    mov dword [ag_arg_open],0
    jmp .done

.chk_api_only:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_api_only]
    call http_slice_eq
    test eax,eax
    jz .chk_code
    mov byte [ag_arg_api_only],0
    test r15d,r15d
    jz .done
    mov al,[r14]
    cmp al,'t'
    je .ao_1
    cmp al,'T'
    je .ao_1
    cmp al,'1'
    jne .done
.ao_1:
    mov byte [ag_arg_api_only],1
    jmp .done

.chk_code:
    ; "code", "html", "text", or "replace" -> ag_arg_code
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_code]
    call http_slice_eq
    test eax,eax
    jnz .do_code
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_text]
    call http_slice_eq
    test eax,eax
    jnz .do_code
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_html]
    call http_slice_eq
    test eax,eax
    jnz .do_code
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_replace]
    call http_slice_eq
    test eax,eax
    jz .chk_find
.do_code:
    mov ecx,r15d
    cmp ecx,AGENT_CODE_CAP - 1
    jbe .cd_l
    mov ecx,AGENT_CODE_CAP - 1
.cd_l:
    lea rdi,[ag_arg_code]
    mov rsi,r14
    mov [ag_arg_code_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_find:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_find]
    call http_slice_eq
    test eax,eax
    jz .chk_url
    mov ecx,r15d
    cmp ecx,AGENT_FIND_CAP - 1
    jbe .fn_l
    mov ecx,AGENT_FIND_CAP - 1
.fn_l:
    lea rdi,[ag_arg_find]
    mov rsi,r14
    mov [ag_arg_find_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_url:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_url]
    call http_slice_eq
    test eax,eax
    jz .chk_arg
    mov ecx,r15d
    cmp ecx,1279
    jbe .url_l
    mov ecx,1279
.url_l:
    lea rdi,[ag_arg_url]
    mov rsi,r14
    mov [ag_arg_url_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_arg:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_arg]
    call http_slice_eq
    test eax,eax
    jz .store_kv
    mov ecx,r15d
    cmp ecx,AGENT_TOOL_ARG_CAP - 1
    jbe .arg_l
    mov ecx,AGENT_TOOL_ARG_CAP - 1
.arg_l:
    lea rdi,[ag_arg_arg]
    mov rsi,r14
    mov [ag_arg_arg_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.store_kv:
    ; Store direct key/value pair (e.g. {"accent":"#00ff88","background":"matrix dark"})
    mov eax,[ag_kv_cnt]
    cmp eax,AGENT_MAX_KV_PAIRS
    jae .done
    mov ebx,eax
    shl rax,5                           ; key slot = idx * 32
    lea rdi,[ag_kv_keys]
    add rdi,rax
    mov ecx,r13d
    cmp ecx,30
    jbe .kk_l
    mov ecx,30
.kk_l:
    mov rsi,r12
    rep movsb
    mov byte [rdi],0

    mov eax,ebx
    shl rax,6                           ; val slot = idx * 64
    lea rdi,[ag_kv_vals]
    add rdi,rax
    mov ecx,r15d
    cmp ecx,62
    jbe .kv_l
    mov ecx,62
.kv_l:
    mov rsi,r14
    rep movsb
    mov byte [rdi],0
    inc dword [ag_kv_cnt]

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Parse JSON object {...} of arguments: rsi=at_lbrace, r15=end -> rsi=after_rbrace
ag_parse_json_args_obj:
    push rbx
    push r12
    push r13
    cmp rsi,r15
    jae .done
    cmp byte [rsi],'{'
    jne .done
    inc rsi
.lp:
    call json_skip_ws
    cmp rsi,r15
    jae .done
    cmp byte [rsi],'}'
    je .close
    cmp byte [rsi],','
    jne .key
    inc rsi
    jmp .lp
.key:
    lea rdi,[ag_tmp_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .done
    mov r12,rax                         ; key_len
    lea rdi,[ag_tmp_key]
    mov byte [rdi+r12],0
    call json_skip_ws
    cmp rsi,r15
    jae .done
    cmp byte [rsi],':'
    jne .done
    inc rsi
    call json_skip_ws
    cmp rsi,r15
    jae .done
    cmp byte [rsi],'"'
    jne .prim_val

    ; String value: decode directly into ag_tmp_val (16 KiB)
    lea rdi,[ag_tmp_val]
    mov edx,AGENT_CODE_CAP - 1
    call json_parse_string
    cmp rax,-1
    je .done
    mov r13,rax
    lea rdi,[ag_tmp_val]
    mov byte [rdi+r13],0
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    lea rdx,[ag_tmp_val]
    mov ecx,r13d
    call ag_store_arg
    pop rsi
    jmp .lp

.prim_val:
    ; Boolean / number / null: capture slice up to delimiter
    mov rbx,rsi
    call json_skip_value
    mov r13,rsi
    sub r13,rbx
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    mov rdx,rbx
    mov ecx,r13d
    call ag_store_arg
    pop rsi
    jmp .lp

.close:
    inc rsi
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; agent_parse_tool_call(rdi=buf, esi=len) -> eax = 1 ok / 0 bad
; Supports BOTH JSON {"name":..., "arguments":{...}} AND Qwen XML <function=...>
; ----------------------------------------------------------------------------
agent_parse_tool_call:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    ; Reset parsed argument state
    mov byte [ag_tool_name],0
    mov dword [ag_tool_name_len],0
    mov byte [ag_arg_name],0
    mov dword [ag_arg_name_len],0
    mov byte [ag_arg_key],0
    mov dword [ag_arg_key_len],0
    mov byte [ag_arg_val],0
    mov dword [ag_arg_val_len],0
    mov word [ag_arg_lang],'c'          ; default lang = "c"
    mov dword [ag_arg_lang_len],1
    mov dword [ag_arg_open],1           ; default open = true
    mov byte [ag_arg_api_only],0        ; default api_only = false
    mov byte [ag_arg_code],0
    mov dword [ag_arg_code_len],0
    mov dword [ag_arg_url_len],0
    mov byte [ag_arg_arg],0
    mov dword [ag_arg_arg_len],0
    mov byte [ag_arg_find],0
    mov dword [ag_arg_find_len],0
    mov dword [ag_kv_cnt],0

    mov r15,rdi
    add r15,rsi                         ; r15 = end
    mov rsi,rdi                         ; rsi = cur
    call json_skip_ws
    cmp rsi,r15
    jae .fail

    cmp byte [rsi],'{'
    je .parse_json
    cmp byte [rsi],'<'
    je .parse_xml
    jmp .fail

; --- Format A: JSON {"name": "...", "arguments": {...}} ---
.parse_json:
    inc rsi
.jlp:
    call json_skip_ws
    cmp rsi,r15
    jae .jdone
    cmp byte [rsi],'}'
    je .jdone
    cmp byte [rsi],','
    jne .jkey
    inc rsi
    jmp .jlp
.jkey:
    lea rdi,[ag_tmp_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws

    ; Check "name"
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    lea rdx,[k_aj_name]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_jargs
    lea rdi,[ag_tool_name]
    mov edx,62
    call json_parse_string
    cmp rax,-1
    je .fail
    mov [ag_tool_name_len],eax
    lea rdi,[ag_tool_name]
    mov byte [rdi+rax],0
    jmp .jlp

.chk_jargs:
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    lea rdx,[k_aj_arguments]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .j_flat_arg
    cmp rsi,r15
    jae .jdone
    cmp byte [rsi],'{'
    jne .j_str_args
    call ag_parse_json_args_obj
    jmp .jlp
.j_str_args:
    ; Some models encode "arguments" as an escaped JSON string -> decode & parse!
    cmp byte [rsi],'"'
    jne .j_skip
    lea rdi,[ag_tmp_val]
    mov edx,AGENT_CODE_CAP - 1
    call json_parse_string
    cmp rax,-1
    je .jlp
    push rsi
    push r15
    lea rsi,[ag_tmp_val]
    lea r15,[rsi+rax]
    call json_skip_ws
    call ag_parse_json_args_obj
    pop r15
    pop rsi
    jmp .jlp
.j_flat_arg:
    ; Direct top-level argument fallback
    cmp byte [rsi],'"'
    jne .j_skip
    lea rdi,[ag_tmp_val]
    mov edx,AGENT_CODE_CAP - 1
    call json_parse_string
    cmp rax,-1
    je .jlp
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    lea rdx,[ag_tmp_val]
    mov ecx,eax
    call ag_store_arg
    pop rsi
    jmp .jlp
.j_skip:
    call json_skip_value
    jmp .jlp

.jdone:
    cmp dword [ag_tool_name_len],0
    jne .ok
    jmp .fail

; --- Format B: Qwen3.5/3.6 Native XML <function=NAME><parameter=K>V</parameter></function> ---
.parse_xml:
    ; Scan for "<function="
    lea rax,[rsi+10]
    cmp rax,r15
    ja .fail
    mov rdi,rsi
    lea rsi,[k_aj_func_tag]
    mov ecx,10
    call http_istarts
    test eax,eax
    jz .fail
    mov rsi,rdi
    add rsi,10
    ; Read function name up to '>'
    lea rdi,[ag_tool_name]
    xor ecx,ecx
.xfn:
    cmp rsi,r15
    jae .fail
    mov al,[rsi]
    inc rsi
    cmp al,'>'
    je .xfn_end
    cmp ecx,62
    jae .xfn
    mov [rdi+rcx],al
    inc ecx
    jmp .xfn
.xfn_end:
    mov byte [rdi+rcx],0
    mov [ag_tool_name_len],ecx

    ; Loop scanning for "<parameter="
.xparam_lp:
    lea rax,[rsi+11]
    cmp rax,r15
    ja .xdone
    cmp byte [rsi],'<'
    jne .xp_adv
    mov rdi,rsi
    push rsi
    lea rsi,[k_aj_param_tag]
    mov ecx,11
    call http_istarts
    pop rsi
    test eax,eax
    jnz .xgot_param
.xp_adv:
    inc rsi
    jmp .xparam_lp

.xgot_param:
    add rsi,11
    lea rdi,[ag_tmp_key]
    xor ecx,ecx
.xpk:
    cmp rsi,r15
    jae .xdone
    mov al,[rsi]
    inc rsi
    cmp al,'>'
    je .xpk_end
    cmp ecx,60
    jae .xpk
    mov [rdi+rcx],al
    inc ecx
    jmp .xpk
.xpk_end:
    mov byte [rdi+rcx],0
    mov r12d,ecx                        ; key_len
    ; Optional single leading '\n'
    cmp rsi,r15
    jae .xdone
    cmp byte [rsi],10
    jne .xpv_start
    inc rsi
.xpv_start:
    mov rbx,rsi                         ; val_start
.xpv_find:
    lea rax,[rsi+12]
    cmp rax,r15
    ja .xdone
    cmp byte [rsi],'<'
    jne .xpv_adv
    mov rdi,rsi
    push rsi
    lea rsi,[k_aj_param_end]
    mov ecx,12
    call http_istarts
    pop rsi
    test eax,eax
    jnz .xpv_found
.xpv_adv:
    inc rsi
    jmp .xpv_find
.xpv_found:
    mov r13,rsi
    sub r13,rbx                         ; val_len
    ; Strip optional single trailing '\n'
    test r13,r13
    jz .xpv_store
    cmp byte [rbx+r13-1],10
    jne .xpv_store
    dec r13
.xpv_store:
    add rsi,12                          ; skip "</parameter>"
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    mov rdx,rbx
    mov ecx,r13d
    call ag_store_arg
    pop rsi
    jmp .xparam_lp

.xdone:
    cmp dword [ag_tool_name_len],0
    jne .ok

.fail:
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Section 2: Tool Execution Engine (8 Self-Evolving OS Tools)
; ============================================================================

; Helper: append apps[] array items into rdi (bounds r14)
ag_append_apps_array:
    push rbx
    push r12
    push r13
    xor ebx,ebx                         ; slot = 0..15
    xor r12d,r12d                       ; emitted_count
.lp:
    cmp ebx,APP_MAX_SLOTS
    jae .done
    push rdi
    mov edi,ebx
    call app_meta_ptr
    mov r13,rax
    pop rdi
    cmp dword [r13+AM_LANG],APP_LANG_NONE
    je .nxt
    test r12d,r12d
    jz .no_comma
    cmp rdi,r14
    jae .done
    mov byte [rdi],','
    inc rdi
.no_comma:
    lea rsi,[k_ar_al_nm]
    call http_buf_puts
    mov rsi,r13
    call http_buf_json_puts
    lea rsi,[k_ar_al_lg]
    call http_buf_puts
    lea rsi,[k_ar_c]
    cmp dword [r13+AM_LANG],APP_LANG_WEB
    jne .chk_asm
    lea rsi,[k_ar_web]
    jmp .p_lg
.chk_asm:
    cmp dword [r13+AM_LANG],APP_LANG_ASM
    jne .p_lg
    lea rsi,[k_ar_asm]
.p_lg:
    call http_buf_puts
    lea rsi,[k_ar_al_st]
    call http_buf_puts
    lea rsi,[k_ar_ready]
    cmp dword [r13+AM_STATUS],APP_ST_ERROR
    jne .chk_flt
    lea rsi,[k_ar_error]
    jmp .p_st
.chk_flt:
    cmp dword [r13+AM_STATUS],APP_ST_FAULT
    jne .p_st
    lea rsi,[k_ar_fault]
.p_st:
    call http_buf_puts
    lea rsi,[k_ar_al_act]
    call http_buf_puts
    lea rsi,[k_ar_false]
    cmp byte [wm_right_mode],WM_MODE_APP
    jne .p_ac
    cmp ebx,[wm_active_app]
    jne .p_ac
    lea rsi,[k_ar_true]
.p_ac:
    call http_buf_puts
    cmp dword [r13+AM_LANG],APP_LANG_C
    jne .no_tool_flag
    cmp dword [r13+AM_HAS_CODE],1
    jne .no_tool_flag
    cmp dword [r13+AM_TC_META+TC_META_PC_TOOL],0
    jl .no_tool_flag
    lea rsi,[k_ar_al_tool]
    call http_buf_puts
.no_tool_flag:
%ifdef USB_MSC
    cmp byte [ag_list_saved],0          ; app_list, with the drive looked at: ,"saved":"yes"
    je .no_saved
    lea rax,[app_store_st_app]
    movzx eax,byte [rax+rbx]
    call ag_append_saved
.no_saved:
%endif
    lea rsi,[k_ar_close]
    call http_buf_puts
    inc r12d
.nxt:
    inc ebx
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbx
    ret

%ifdef USB_MSC
; Helper: ,"saved":"no|yes|changed" for a state of app_store_scan in eax (rdi = cursor -> rdi)
ag_append_saved:
    push rbx
    mov ebx,eax
    lea rsi,[k_ar_al_saved]
    call http_buf_puts
    lea rsi,[k_ar_sv_no]
    cmp ebx,APP_ST_SAVED
    jb .word
    lea rsi,[k_ar_sv_yes]
    je .word
    lea rsi,[k_ar_sv_changed]
.word:
    call http_buf_puts
    lea rsi,[k_ar_quote]
    call http_buf_puts
    pop rbx
    ret

; Helper: the app and doc files on the drive whose app or doc is not in RAM, after
; app_store_scan, as {"name":"x","kind":"c|web|doc"},... (rdi = cursor -> rdi)
ag_append_not_loaded:
    push rbx
    push r12
    push r13
    xor ebx,ebx
    xor r13d,r13d                       ; emitted count
.lp:
    cmp ebx,[app_store_only_n]
    jae .done
    imul eax,ebx,APP_STORE_ONLY_SZ
    lea r12,[app_store_only]
    add r12,rax
    cmp byte [r12],APP_STORE_LIB        ; libraries are listed by lib_list()
    je .nxt
    test r13d,r13d
    jz .name
    cmp rdi,r14
    jae .done
    mov byte [rdi],','
    inc rdi
.name:
    lea rsi,[k_ar_al_nm]
    call http_buf_puts
    lea rsi,[r12+2]
    movzx edx,byte [r12+1]
    call json_escape_append
    lea rsi,[k_ar_al_kind]
    call http_buf_puts
    lea rsi,[k_ar_c]
    cmp byte [r12],APP_LANG_WEB
    jb .kind
    lea rsi,[k_ar_web]
    je .kind
    lea rsi,[k_ar_doc]
.kind:
    call http_buf_puts
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    inc r13d
.nxt:
    inc ebx
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbx
    ret

; Helper: saved .H library names not in RAM, as "name1","name2",...
ag_append_libs_not_loaded:
    push rbx
    push r12
    push r13
    xor ebx,ebx
    xor r13d,r13d
.lp:
    cmp ebx,[app_store_only_n]
    jae .done
    imul eax,ebx,APP_STORE_ONLY_SZ
    lea r12,[app_store_only]
    add r12,rax
    cmp byte [r12],APP_STORE_LIB
    jne .nxt
    test r13d,r13d
    jz .name
    cmp rdi,r14
    jae .done
    mov byte [rdi],','
    inc rdi
.name:
    lea rsi,[k_ar_quote]
    call http_buf_puts
    lea rsi,[r12+2]
    movzx edx,byte [r12+1]
    call json_escape_append
    lea rsi,[k_ar_quote]
    call http_buf_puts
    inc r13d
.nxt:
    inc ebx
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbx
    ret
%endif

; Helper: libraries in RAM as {"name":"...","desc":"...","bytes":N[,"saved":"..."]},...
ag_append_libs_array:
    push rbx
    push r12
    push r13
    xor ebx,ebx
    xor r12d,r12d
.lp:
    cmp ebx,LIB_MAX_SLOTS
    jae .done
    push rdi
    mov edi,ebx
    call lib_meta_ptr
    mov r13,rax
    pop rdi
    cmp byte [r13+LM_NAME],0
    je .nxt
    test r12d,r12d
    jz .no_comma
    cmp rdi,r14
    jae .done
    mov byte [rdi],','
    inc rdi
.no_comma:
    lea rsi,[k_ar_al_nm]
    call http_buf_puts
    lea rsi,[r13+LM_NAME]
    call http_buf_json_puts
    lea rsi,[k_ar_lib_desc]
    call http_buf_puts
    lea rsi,[r13+LM_DESC]
    call http_buf_json_puts
    lea rsi,[k_ar_lib_bytes]
    call http_buf_puts
    mov eax,[r13+LM_LEN]
    call http_buf_u64
%ifdef USB_MSC
    cmp byte [ag_list_saved],0
    je .no_saved
    lea rax,[app_store_st_lib]
    movzx eax,byte [rax+rbx]
    call ag_append_saved
.no_saved:
%endif
    lea rsi,[k_ar_close]
    call http_buf_puts
    inc r12d
.nxt:
    inc ebx
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbx
    ret

; Helper: verify (compile + optional lib_selftest) and commit a library atomically.
; rdi=name_ptr, esi=name_len, rdx=code_ptr, ecx=code_len
; -> eax = slot (0..15), edx = selftest_ran (0|1), ecx = compiled_ops
;    OR eax = -1, rsi = error_zstr (existing library untouched)
ag_lib_verify_and_commit:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; name_ptr
    mov r14,rdx                         ; code_ptr
    mov r15d,ecx                        ; code_len

    call lib_fs_canon_len
    lea rsi,[k_lib_e_name]
    test eax,eax
    jz .fail
    mov r13d,eax                        ; canon_len

    lea rsi,[k_lib_e_empty]
    test r15d,r15d
    jz .fail
    lea rsi,[k_lib_e_big]
    cmp r15d,LIB_SRC_CAP - 1
    ja .fail

    ; If updating an existing slot, block self-include of its stale previous version;
    ; if creating a new slot, verify a free slot exists before compiling.
    mov rdi,r12
    mov esi,r13d
    call lib_fs_find
    cmp eax,0
    jl .chk_free
    mov ecx,eax
    and ecx,31
    mov edx,1
    shl edx,cl
    mov [tc_inc_deny_mask],edx
    jmp .do_compile
.chk_free:
    xor ebx,ebx
.free_lp:
    cmp ebx,LIB_MAX_SLOTS
    jae .full
    mov edi,ebx
    call lib_meta_ptr
    cmp byte [rax+LM_NAME],0
    je .has_free
    inc ebx
    jmp .free_lp
.full:
    lea rsi,[k_lib_e_full]
    jmp .fail
.has_free:
    mov dword [tc_inc_deny_mask],0

.do_compile:
    mov byte [app_last_err],0
    mov rdi,r14
    mov esi,r15d
    lea rdx,[app_tmp_code]
    lea rcx,[app_tmp_data]
    lea r8,[app_tmp_meta]
    lea r9,[app_last_err]
    call tiny_c_compile
    test eax,eax
    jnz .comp_ok
    lea rsi,[app_last_err]
    jmp .fail

.comp_ok:
    xor ebp,ebp                         ; selftest_ran = 0
    mov ecx,[app_tmp_meta+TC_META_PC_SELFTEST]
    cmp ecx,0
    jl .commit
    mov ebp,1
    lea rdi,[app_tmp_code]
    lea rsi,[app_tmp_data]
    lea rdx,[app_tmp_meta]
    xor r8d,r8d
    xor r9d,r9d
    call tiny_c_exec
    test edx,edx
    jnz .st_fault
    test rax,rax
    jz .commit

    ; Non-zero lib_selftest return
    push rax
    lea rdi,[app_last_err]
    lea r14,[rdi+APP_ERR_CAP-2]
    lea rsi,[k_ar_lib_st_ret0]
    call http_buf_puts
    pop rax
    test rax,rax
    jns .st_pos
    cmp rdi,r14
    jae .st_fin
    mov byte [rdi],'-'
    inc rdi
    neg rax
.st_pos:
    call http_buf_u64
.st_fin:
    lea rsi,[k_ar_lib_st_end]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[app_last_err]
    jmp .fail

.st_fault:
    lea rdi,[app_last_err]
    lea r14,[rdi+APP_ERR_CAP-2]
    lea rsi,[k_ar_lib_st_flt0]
    call http_buf_puts
    lea rsi,[tc_vm_err]
    call http_buf_puts
    lea rsi,[k_ar_lib_st_end]
    call http_buf_puts
    mov byte [rdi],0
    lea rsi,[app_last_err]
    jmp .fail

.commit:
    mov rdi,r12
    mov esi,r13d
    mov rdx,r14
    mov ecx,r15d
    call lib_fs_write
    cmp eax,0
    jl .fail
    mov edx,ebp
    mov ecx,[app_tmp_meta+TC_META_CODE_LEN]
    jmp .out

.fail:
    mov eax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Helper: the docs, as {"name":"a"},... and with "saved" where app_list looked at the
; drive (rdi = cursor, r14 = end -> rdi)
ag_append_docs_array:
    push rbx
    push r12
    xor ebx,ebx
    xor r12d,r12d                       ; docs written
.lp:
    push rdi
    mov edi,ebx
    call doc_meta_ptr
    pop rdi
    cmp byte [rax+DM_NAME],0
    je .nxt
    test r12d,r12d
    jz .name
    cmp rdi,r14
    jae .done
    mov byte [rdi],','
    inc rdi
.name:
    push rax
    lea rsi,[k_ar_al_nm]
    call http_buf_puts
    pop rsi
    call http_buf_json_puts
    lea rsi,[k_ar_quote]
    call http_buf_puts
%ifdef USB_MSC
    cmp byte [ag_list_saved],0
    je .no_saved
    lea rax,[app_store_st_doc]
    movzx eax,byte [rax+rbx]
    call ag_append_saved
.no_saved:
%endif
    lea rsi,[k_ar_close]
    call http_buf_puts
    inc r12d
.nxt:
    inc ebx
    cmp ebx,DOC_MAX_SLOTS
    jb .lp
.done:
    pop r12
    pop rbx
    ret

; Helper: print concise colored [TOOL] status line in Left Chat when TUI active
; rdi=ok_flag (1=ok, 2=hot-reloaded, 0=err), rsi=err_zstr_or_0
ag_log_tool_ui:
    push rbx
    push r12
    push r13
    cmp byte [tui_active],0
    je .done
    mov ebx,edi
    mov r12,rsi
    movzx r13d,byte [wm_cur_ctag]

    mov edi,CTAG_TEAL
    call wm_chat_set_tag
    lea rdi,[k_os_tool_pre]
    call wm_chat_puts
    lea rdi,[ag_tool_name]
    call wm_chat_puts
    cmp dword [ag_arg_name_len],0
    je .chk_key_log
    mov al,'('
    call wm_chat_emit
    lea rdi,[ag_arg_name]
    call wm_chat_puts
    mov al,')'
    call wm_chat_emit
    jmp .log_res
.chk_key_log:
    cmp dword [ag_arg_key_len],0
    je .chk_kv_log
    mov al,'('
    call wm_chat_emit
    lea rdi,[ag_arg_key]
    call wm_chat_puts
    mov al,'='
    call wm_chat_emit
    lea rdi,[ag_arg_val]
    call wm_chat_puts
    mov al,')'
    call wm_chat_emit
    jmp .log_res
.chk_kv_log:
    mov eax,[ag_kv_cnt]
    test eax,eax
    jz .log_res
    cmp eax,1
    ja .kv_many_log
    mov al,'('
    call wm_chat_emit
    lea rdi,[ag_kv_keys]
    call wm_chat_puts
    mov al,'='
    call wm_chat_emit
    lea rdi,[ag_kv_vals]
    call wm_chat_puts
    mov al,')'
    call wm_chat_emit
    jmp .log_res
.kv_many_log:
    mov al,'('
    call wm_chat_emit
    mov edi,[ag_kv_cnt]
    call wm_chat_print_u64
    lea rdi,[k_os_keys_suf]
    call wm_chat_puts
.log_res:
    cmp ebx,2
    je .l_hot
    cmp ebx,1
    je .l_ok
    mov edi,CTAG_RED
    call wm_chat_set_tag
    lea rdi,[k_os_tool_err]
    call wm_chat_puts
    test r12,r12
    jz .l_nl
    mov rdi,r12
    call wm_chat_puts
.l_nl:
    call wm_chat_nl
    jmp .rest
.l_hot:
    mov edi,CTAG_LIME
    call wm_chat_set_tag
    lea rdi,[k_os_tool_hot]
    call wm_chat_puts
    jmp .rest
.l_ok:
    mov edi,CTAG_LIME
    call wm_chat_set_tag
    lea rdi,[k_os_tool_ok]
    call wm_chat_puts
.rest:
    mov edi,r13d
    call wm_chat_set_tag
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; agent_exec_tool() -> rax = response_len written into agent_tool_resp
; Dispatches parsed ag_tool_name + ag_arg_* to the 9 OS tools!
; ----------------------------------------------------------------------------
agent_exec_tool:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    lea rdi,[agent_tool_resp]
    lea r14,[rdi+AGENT_RESP_CAP-4]

    ; 1. inspect_os
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_inspect]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_inspect_os

    ; 2. set_theme
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_set_theme]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_set_theme

    ; 3. app_list
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_list]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_list

    ; 4. app_read
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_read]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_read

    ; 5. app_write
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_write]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_write

    ; 5b. app_patch
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_patch]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_patch

    ; 6. app_run
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_run]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_run

    ; 6b. tool_run(name, arg="")
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_tool_run]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_tool_run

    ; 7. read_web_ui
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_read_webui]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_read_webui

    ; 8. patch_web_ui
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_patch_webui]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_patch_webui

    ; 9. http_get
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_http_get]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_http_get

    ; 10. doc_write, 11. doc_read (os/doc_fs.inc)
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_doc_write]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_doc_write
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_doc_read]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_doc_read
    ; Library tools (os/lib_fs.inc)
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_lib_list]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_lib_list
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_lib_read]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_lib_read
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_lib_write]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_lib_write
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_lib_patch]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_lib_patch
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_lib_delete]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_lib_delete
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_delete]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_delete
%ifdef USB_MSC
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_lib_save]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_lib_save
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_lib_load]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_lib_load
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_lib_unload]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_lib_unload
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_unload]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_unload
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_rename]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_rename
    ; 12. app_save, 13. app_load (os/app_store.inc)
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_save]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_save
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_load]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_load
    ; 14. chat_list, 15. chat_read, 16. chat_save (os/chat_store.inc)
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_chat_list]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_chat_list
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_chat_read]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_chat_read
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_chat_save]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_chat_save
%endif

    lea rsi,[k_ar_unknown_tool]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_unknown_tool]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 1: inspect_os ---
.t_inspect_os:
    push rdi
    call llm_hal_refresh_info
    pop rdi
    lea rsi,[k_io_0]
    call http_buf_puts
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .io_m
    lea rsi,[k_wm_def_model]
.io_m:
    call http_buf_json_puts
    lea rsi,[k_io_arch]
    call http_buf_puts
    mov rsi,[llm_info_cur+LLM_INFO_ARCH_PTR]
    test rsi,rsi
    jnz .io_a
    lea rsi,[k_cf_qwen_name]
.io_a:
    call http_buf_json_puts
    lea rsi,[k_io_fam]
    call http_buf_puts
    push rdi
    mov rdi,[agent_fam_ptr]
    mov esi,CF_NAME_OFF
    call chat_fam_str
    mov rsi,rax
    pop rdi
    call http_buf_json_puts
    lea rsi,[k_io_pane]
    call http_buf_puts
    lea rsi,[k_io_hud]
    cmp byte [wm_right_mode],WM_MODE_APPS
    jne .io_p2
    lea rsi,[k_io_apps]
    jmp .io_pgo
.io_p2:
    cmp byte [wm_right_mode],WM_MODE_APP
    jne .io_pgo
    lea rsi,[k_io_app]
.io_pgo:
    call http_buf_puts
    lea rsi,[k_io_act]
    call http_buf_puts
    mov eax,[wm_active_app]
    cmp eax,0
    jl .io_th
    push rdi
    mov edi,eax
    call app_meta_ptr
    mov rsi,rax
    pop rdi
    call http_buf_json_puts
.io_th:
    lea rsi,[k_io_th]
    call http_buf_puts
    ; accent, bg_canvas, bg_chat, bg_panel, text
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_ACCENT]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_io_bgc]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_BG_CANVAS]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_io_bgt]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_BG_CHAT]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_io_bgp]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_BG_PANEL]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_io_txt]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_TEXT]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts

    lea rsi,[k_io_gpu]
    call http_buf_puts
    mov eax,[hud_temp_c]
    call http_buf_u64
    lea rsi,[k_io_vu]
    call http_buf_puts
    mov r12,[m1_usable_fb]
    shr r12,20
    mov rax,[m2_vram_limit]
    sub rax,[m2_vram_cur]
    shr rax,20
    mov r13,r12
    sub r13,rax
    jns .io_vuok
    xor r13d,r13d
.io_vuok:
    mov rax,r13
    call http_buf_u64
    lea rsi,[k_io_vt]
    call http_buf_puts
    mov rax,r12
    call http_buf_u64
    lea rsi,[k_io_tps]
    call http_buf_puts
    mov rax,[q35_hud_metrics+HM_CUR_TPS10]
    call http_buf_fixed1
    lea rsi,[k_io_ip]
    call http_buf_puts
    push rdi
    lea rdi,[net_fmt_buf]
    mov esi,[net_ip]
    call net_fmt_ip
    pop rdi
    lea rsi,[net_fmt_buf]
    call http_buf_puts
    lea rsi,[k_io_port]
    call http_buf_puts
    call ag_append_apps_array
    lea rsi,[k_io_libs]
    call http_buf_puts
    call ag_append_libs_array
    lea rsi,[k_ar_al_end]
    call http_buf_puts

    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 2: set_theme ---
.t_set_theme:
    push rdi
    xor r12d,r12d                       ; applied_count

    ; Pass 1: apply any direct "preset"/"theme" pair first
    xor ebx,ebx
.st_p1:
    cmp ebx,[ag_kv_cnt]
    jae .st_p2
    mov rax,rbx
    shl rax,5
    lea rdi,[ag_kv_keys]
    add rdi,rax
    call ag_zlen
    mov r13d,eax
    lea rdx,[k_th_k_preset]
    mov esi,r13d
    call th_slice_ieq
    test eax,eax
    jnz .st_p1_apply
    mov esi,r13d
    lea rdx,[k_th_k_theme]
    call th_slice_ieq
    test eax,eax
    jz .st_p1_nxt
.st_p1_apply:
    mov rax,rbx
    shl rax,6
    lea rdx,[ag_kv_vals]
    add rdx,rax
    push rdi
    mov rdi,rdx
    call ag_zlen
    mov ecx,eax
    pop rdi
    mov esi,r13d
    call os_theme_set_key
    add r12d,eax
.st_p1_nxt:
    inc ebx
    jmp .st_p1

.st_p2:
    ; Pass 2: apply explicit (key, value) pair if provided
    cmp dword [ag_arg_key_len],0
    je .st_p3
    lea rdi,[ag_arg_key]
    mov esi,[ag_arg_key_len]
    lea rdx,[ag_arg_val]
    mov ecx,[ag_arg_val_len]
    call os_theme_set_key
    add r12d,eax

.st_p3:
    ; Pass 3: apply all remaining direct key/value pairs (e.g. {"accent":"#00ff88","background":"matrix dark"})
    xor ebx,ebx
.st_p3_lp:
    cmp ebx,[ag_kv_cnt]
    jae .st_apply_done
    mov rax,rbx
    shl rax,5
    lea rdi,[ag_kv_keys]
    add rdi,rax
    call ag_zlen
    mov r13d,eax
    mov esi,r13d
    lea rdx,[k_th_k_preset]
    call th_slice_ieq
    test eax,eax
    jnz .st_p3_nxt
    mov esi,r13d
    lea rdx,[k_th_k_theme]
    call th_slice_ieq
    test eax,eax
    jnz .st_p3_nxt
    mov rax,rbx
    shl rax,6
    lea rdx,[ag_kv_vals]
    add rdx,rax
    push rdi
    mov rdi,rdx
    call ag_zlen
    mov ecx,eax
    pop rdi
    mov esi,r13d
    call os_theme_set_key
    add r12d,eax
.st_p3_nxt:
    inc ebx
    jmp .st_p3_lp

.st_apply_done:
    ; Fallback: if model passed {"name":"matrix"} to set_theme, try preset by name
    test r12d,r12d
    jnz .st_have_cnt
    cmp dword [ag_arg_name_len],0
    je .st_have_cnt
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call os_theme_apply_preset
    add r12d,eax
.st_have_cnt:
    pop rdi
    test r12d,r12d
    jnz .st_ok
    lea rsi,[k_ar_bad_args]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_bad_args]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.st_ok:
    ; Immediately redraw the entire 1280x800 bare-metal screen in the new theme!
    push rdi
    call wm_redraw_all
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi

    lea rsi,[k_ar_ok_true]
    call http_buf_puts
    lea rsi,[k_ar_th_acc]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_ACCENT]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_ar_th_bgc]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_BG_CANVAS]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_ar_th_bgt]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_BG_CHAT]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_ar_th_end]
    call http_buf_puts
    jmp .finish

; --- Tool 3: app_list ---
.t_app_list:
%ifdef USB_MSC
    mov byte [ag_list_saved],0          ; with a drive in use: each one against what is saved
    cmp byte [fat_ok],0
    je .al_go
    push rdi
    call app_store_scan
    pop rdi
    test eax,eax                        ; the drive did not read: listed without
    jnz .al_go
    mov byte [ag_list_saved],1
.al_go:
%endif
    lea rsi,[k_ar_al_0]
    call http_buf_puts
    call ag_append_apps_array
    lea rsi,[k_ar_al_docs]              ; and the docs (os/doc_fs.inc)
    call http_buf_puts
    call ag_append_docs_array
%ifdef USB_MSC
    cmp byte [ag_list_saved],0
    je .al_end
    lea rsi,[k_ar_al_only]              ; and what is saved but not in RAM
    call http_buf_puts
    call ag_append_not_loaded
    mov byte [ag_list_saved],0          ; (inspect_os lists the apps too, without)
.al_end:
%endif
    lea rsi,[k_ar_al_end]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool: doc_write(name, text) ---
.t_doc_write:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    lea rdx,[ag_arg_code]
    mov ecx,[ag_arg_code_len]
    call doc_fs_write
    pop rdi
    cmp eax,0
    jge .dw_ok
    mov r12,rsi                         ; why not
.doc_fail:                              ; r12 = a sentence
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    push rdi
    mov rdi,r12
    call ag_zlen
    mov edx,eax
    pop rdi
    mov rsi,r12
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    xor edi,edi
    mov rsi,r12
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.dw_ok:
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    mov edx,[ag_arg_name_len]
    call json_escape_append
    lea rsi,[k_ar_dw_bytes]
    call http_buf_puts
    mov eax,[ag_arg_code_len]
    call http_buf_u64
    lea rsi,[k_ar_close]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool: app_delete(name): the app, the doc and the saved files of that name ---
.t_app_delete:
    lea r12,[k_ar_del_noname]
    cmp dword [ag_arg_name_len],0
    je .doc_fail
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call app_fs_delete_named
    pop rdi
    mov ebx,edx                         ; out of RAM: bit 0 the app, bit 1 the doc
    mov r13d,ecx                        ; files off the drive
    test eax,eax
    jz .del_done
%ifdef USB_MSC
    push rdi
    call app_store_err_text
    pop rdi
    mov r12,rsi
%else
    lea r12,[k_ar_del_none]
%endif
    jmp .doc_fail
.del_done:
    lea r12,[k_ar_del_none]
    mov eax,ebx
    or eax,r13d
    jz .doc_fail
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    mov edx,[ag_arg_name_len]
    call json_escape_append
    lea rsi,[k_ar_del_app]
    call http_buf_puts
    lea rsi,[k_ar_false]
    test ebx,1
    jz .del_app
    lea rsi,[k_ar_true]
.del_app:
    call http_buf_puts
    lea rsi,[k_ar_del_doc]
    call http_buf_puts
    lea rsi,[k_ar_false]
    test ebx,2
    jz .del_doc
    lea rsi,[k_ar_true]
.del_doc:
    call http_buf_puts
    cmp r13d,0                          ; app_unload: no file is removed
    jl .del_close
    lea rsi,[k_ar_del_files]
    call http_buf_puts
    xor eax,eax                         ; how many of the three files
    bt r13d,0
    adc eax,0
    bt r13d,1
    adc eax,0
    bt r13d,2
    adc eax,0
    call http_buf_u64
.del_close:
    lea rsi,[k_ar_close]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

%ifdef USB_MSC
; --- Tool: app_unload(name): the app and the doc of that name out of RAM, their files kept ---
.t_app_unload:
    lea r12,[k_ar_unl_noname]
    cmp dword [ag_arg_name_len],0
    je .doc_fail
    push rdi
    lea rsi,[ag_arg_name]
    mov ecx,[ag_arg_name_len]
    call app_store_unload
    pop rdi
    mov ebx,edx
    mov r13d,-1
    test eax,eax
    jz .del_done
    lea r12,[k_ar_unl_none]
    cmp eax,FAT_E_NOTFOUND
    je .doc_fail
    push rdi
    call app_store_err_text
    pop rdi
    mov r12,rsi
    jmp .doc_fail

; --- Tool: app_rename(name, new_name): the app, the doc and their files under another name ---
.t_app_rename:
    lea r12,[k_ar_ren_args]
    cmp dword [ag_arg_name_len],0
    je .doc_fail
    cmp dword [ag_arg_val_len],0
    je .doc_fail
    push rdi
    lea rsi,[ag_arg_name]
    mov ecx,[ag_arg_name_len]
    lea rdi,[ag_arg_val]
    mov edx,[ag_arg_val_len]
    call app_store_rename
    pop rdi
    mov ebx,edx
    test eax,eax
    jz .ren_done
    lea r12,[k_ar_unl_none]
    cmp eax,FAT_E_NOTFOUND
    je .doc_fail
    push rdi
    call app_store_err_text
    pop rdi
    mov r12,rsi
    jmp .doc_fail
.ren_done:                              ; answered under the new name
    lea rsi,[ag_arg_val]
    lea rdx,[ag_arg_name]
    mov ecx,[ag_arg_val_len]
    mov [ag_arg_name_len],ecx
.ren_copy:
    mov al,[rsi]
    mov [rdx],al
    inc rsi
    inc rdx
    dec ecx
    jnz .ren_copy
    mov byte [rdx],0
    mov r13d,-1
    jmp .del_done
%endif

; --- Tool: doc_read(name) ---
.t_doc_read:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call doc_fs_find
    pop rdi
    lea r12,[k_ar_doc_none]
    cmp eax,0
    jl .doc_fail
    mov ebx,eax
    push rdi
    mov edi,ebx
    call doc_meta_ptr
    mov r12,rax
    mov edi,ebx
    call doc_text_ptr
    mov r13,rax
    pop rdi
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    mov rsi,r12
    call http_buf_json_puts
    lea rsi,[k_ar_dr_text]
    call http_buf_puts
    mov rsi,r13
    mov edx,[r12+DM_LEN]
    call ag_append_budgeted_text
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool: lib_list() ---
.t_lib_list:
%ifdef USB_MSC
    mov byte [ag_list_saved],0
    cmp byte [fat_ok],0
    je .ll_go
    push rdi
    call app_store_scan
    pop rdi
    test eax,eax
    jnz .ll_go
    mov byte [ag_list_saved],1
.ll_go:
%endif
    lea rsi,[k_ar_lib_list0]
    call http_buf_puts
    call ag_append_libs_array
%ifdef USB_MSC
    cmp byte [ag_list_saved],0
    je .ll_end
    lea rsi,[k_ar_al_only]
    call http_buf_puts
    call ag_append_libs_not_loaded
    mov byte [ag_list_saved],0
.ll_end:
%endif
    lea rsi,[k_ar_al_end]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool: lib_read(name, api_only=false) ---
.t_lib_read:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call lib_fs_find
    pop rdi
    lea r12,[k_ar_lib_none]
    cmp eax,0
    jl .doc_fail
    mov ebx,eax
    push rdi
    mov edi,ebx
    call lib_meta_ptr
    mov r12,rax
    mov edi,ebx
    call lib_src_ptr
    mov r13,rax
    pop rdi
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[r12+LM_NAME]
    call http_buf_json_puts
    lea rsi,[k_ar_lib_code]
    call http_buf_puts
    cmp byte [ag_arg_api_only],0
    je .lr_full
    push rdi
    mov rdi,r13
    mov esi,[r12+LM_LEN]
    lea rdx,[http_resp_buf]
    mov ecx,LIB_SRC_CAP
    call lib_fs_extract_api
    mov edx,eax
    pop rdi
    lea rsi,[http_resp_buf]
    call ag_append_budgeted_text
    jmp .lr_done
.lr_full:
    mov rsi,r13
    mov edx,[r12+LM_LEN]
    call ag_append_budgeted_text
.lr_done:
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool: lib_write(name, code) ---
.t_lib_write:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    lea rdx,[ag_arg_code]
    mov ecx,[ag_arg_code_len]
    call ag_lib_verify_and_commit
    pop rdi
.lw_after:
    cmp eax,0
    jge .lw_ok
    mov r12,rsi
    jmp .doc_fail
.lw_ok:
    mov ebx,eax                         ; slot
    mov r13d,edx                        ; selftest_ran
    mov r15d,ecx                        ; compiled_ops
    push rdi
    mov edi,ebx
    call lib_meta_ptr
    mov r12,rax
    pop rdi
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[r12+LM_NAME]
    call http_buf_json_puts
    lea rsi,[k_ar_dw_bytes]
    call http_buf_puts
    mov eax,[r12+LM_LEN]
    call http_buf_u64
    lea rsi,[k_ar_lib_ops]
    call http_buf_puts
    mov eax,r15d
    call http_buf_u64
    lea rsi,[k_ar_lib_st]
    call http_buf_puts
    lea rsi,[k_ar_false]
    test r13d,r13d
    jz .lw_st
    lea rsi,[k_ar_true]
.lw_st:
    call http_buf_puts
    lea rsi,[k_ar_close]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool: lib_patch(name, find, replace) ---
.t_lib_patch:
    push rdi
    cmp dword [ag_arg_find_len],0
    je .lp_bad_args
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call lib_fs_find
    cmp eax,0
    jl .lp_no_lib
    mov ebx,eax
    mov edi,ebx
    call lib_meta_ptr
    mov ebp,[rax+LM_LEN]
    mov edi,ebx
    call lib_src_ptr
    mov r15,rax                         ; src_ptr

    mov r10d,[ag_arg_find_len]
    cmp r10d,ebp
    ja .lp_find_nf
    mov r9d,ebp
    sub r9d,r10d
    xor r8d,r8d
.lp_scan:
    cmp r8d,r9d
    ja .lp_find_nf
    lea rdi,[r15+r8]
    lea rsi,[ag_arg_find]
    mov ecx,r10d
    repe cmpsb
    je .lp_hit
    inc r8d
    jmp .lp_scan

.lp_hit:
    mov eax,ebp
    sub eax,r10d
    mov ecx,[ag_arg_code_len]
    add rax,rcx
    cmp rax,LIB_SRC_CAP - 1
    ja .lp_too_big
    push rax                            ; new_len
    lea rdi,[http_resp_buf]
    mov rsi,r15
    mov ecx,r8d
    rep movsb
    lea rsi,[ag_arg_code]
    mov ecx,[ag_arg_code_len]
    rep movsb
    lea rsi,[r15+r8]
    add rsi,r10
    mov ecx,ebp
    sub ecx,r8d
    sub ecx,r10d
    rep movsb
    mov byte [rdi],0
    pop rcx                             ; ecx = new_len
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    lea rdx,[http_resp_buf]
    call ag_lib_verify_and_commit
    pop rdi
    jmp .lw_after

.lp_bad_args:
    pop rdi
    lea r12,[k_ar_lib_lp_args]
    jmp .doc_fail
.lp_no_lib:
    pop rdi
    lea r12,[k_ar_lib_none]
    jmp .doc_fail
.lp_find_nf:
    pop rdi
    lea r12,[k_ar_lib_lp_nf]
    jmp .doc_fail
.lp_too_big:
    pop rdi
    lea r12,[k_lib_e_big]
    jmp .doc_fail

; --- Tool: lib_delete(name) ---
.t_lib_delete:
    lea r12,[k_ar_lib_noname]
    cmp dword [ag_arg_name_len],0
    je .doc_fail
    xor r13d,r13d                       ; file_removed = 0
%ifdef USB_MSC
    cmp byte [fat_ok],0
    je .ld_ram
    push rdi
    lea rsi,[ag_arg_name]
    mov ecx,[ag_arg_name_len]
    call app_store_delete_lib
    pop rdi
    mov r13d,edx
    test eax,eax
    jz .ld_ram
    push rdi
    call app_store_err_text
    pop rdi
    mov r12,rsi
    jmp .doc_fail
.ld_ram:
%endif
    xor ebx,ebx                         ; ram_removed = 0
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call lib_fs_find
    pop rdi
    cmp eax,0
    jl .ld_chk
    push rdi
    mov edi,eax
    call lib_fs_delete
    pop rdi
    mov ebx,1
.ld_chk:
    mov eax,ebx
    or eax,r13d
    lea r12,[k_ar_lib_none]
    jz .doc_fail
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    mov edx,[ag_arg_name_len]
    call json_escape_append
    lea rsi,[k_ar_lib_del_ram]
    call http_buf_puts
    lea rsi,[k_ar_false]
    test ebx,ebx
    jz .ld_p_ram
    lea rsi,[k_ar_true]
.ld_p_ram:
    call http_buf_puts
    lea rsi,[k_ar_lib_del_file]
    call http_buf_puts
    lea rsi,[k_ar_false]
    test r13d,r13d
    jz .ld_p_file
    lea rsi,[k_ar_true]
.ld_p_file:
    call http_buf_puts
    lea rsi,[k_ar_close]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

%ifdef USB_MSC
; --- Tool: lib_save(name) (no name = save all libs) ---
.t_lib_save:
    mov eax,FAT_E_NOTMOUNTED
    cmp byte [fat_ok],0
    je .as_fail
    cmp dword [ag_arg_name_len],0
    jne .ls_one
    xor ebx,ebx
    xor r12d,r12d                       ; saved
    xor r13d,r13d                       ; failed
.ls_all_lp:
    cmp ebx,LIB_MAX_SLOTS
    jae .ls_all_done
    push rdi
    mov edi,ebx
    call lib_meta_ptr
    pop rdi
    cmp byte [rax+LM_NAME],0
    je .ls_all_nxt
    push rdi
    mov edi,ebx
    call app_store_save_lib
    pop rdi
    test eax,eax
    jz .ls_all_ok
    inc r13d
    jmp .ls_all_nxt
.ls_all_ok:
    inc r12d
.ls_all_nxt:
    inc ebx
    jmp .ls_all_lp
.ls_all_done:
    lea rsi,[k_ar_sv_all]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_ar_sv_not]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_ar_close]
    call http_buf_puts
    jmp .as_logged
.ls_one:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call lib_fs_find
    pop rdi
    lea r12,[k_ar_lib_none]
    cmp eax,0
    jl .doc_fail
    mov ebx,eax
    push rdi
    mov edi,ebx
    call app_store_save_lib
    pop rdi
    test eax,eax
    jnz .as_fail
    push rdi
    mov edi,ebx
    call lib_meta_ptr
    mov r12,rax
    pop rdi
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[r12+LM_NAME]
    call http_buf_json_puts
    lea rsi,[k_ar_sv_file]
    call http_buf_puts
    lea rsi,[app_store_fname]
    call http_buf_json_puts
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .as_logged

; --- Tool: lib_load(name) ---
.t_lib_load:
    mov eax,FAT_E_NOTMOUNTED
    cmp byte [fat_ok],0
    je .as_fail
    lea r12,[k_ar_lib_noname]
    cmp dword [ag_arg_name_len],0
    je .doc_fail
    push rdi
    lea rsi,[ag_arg_name]
    mov ecx,[ag_arg_name_len]
    call app_store_load_lib
    pop rdi
    test eax,eax
    jnz .as_fail
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    mov edx,[ag_arg_name_len]
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .as_logged

; --- Tool: lib_unload(name) ---
.t_lib_unload:
    mov eax,FAT_E_NOTMOUNTED
    cmp byte [fat_ok],0
    je .as_fail
    lea r12,[k_ar_lib_noname]
    cmp dword [ag_arg_name_len],0
    je .doc_fail
    push rdi
    lea rsi,[ag_arg_name]
    mov ecx,[ag_arg_name_len]
    call app_store_unload_lib
    pop rdi
    test eax,eax
    jnz .as_fail
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    mov edx,[ag_arg_name_len]
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .as_logged
%endif

; --- Tool 4: app_read ---
.t_app_read:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call app_fs_find
    pop rdi
    cmp eax,0
    jge .rd_found
    lea rsi,[k_ar_not_found]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_not_found]
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.rd_found:
    mov ebx,eax
    push rdi
    mov edi,ebx
    call app_meta_ptr
    mov r12,rax
    mov edi,ebx
    call app_src_ptr
    mov r13,rax
    pop rdi
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    mov rsi,r12
    call http_buf_json_puts
    lea rsi,[k_ar_rd_1]
    call http_buf_puts
    lea rsi,[k_ar_c]
    cmp dword [r12+AM_LANG],APP_LANG_WEB
    jne .rd_lg
    lea rsi,[k_ar_web]
.rd_lg:
    call http_buf_puts
    lea rsi,[k_ar_rd_2]
    call http_buf_puts
    mov rsi,r13
    mov edx,[r12+AM_SRC_LEN]
    call ag_append_budgeted_text
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 5: app_write ---
.t_app_write:
    ; Determine lang enum (do NOT keep APP_LANG_C in caller-saved r8d across th_slice_ieq!)
    push rdi
    lea rdi,[ag_arg_lang]
    mov esi,[ag_arg_lang_len]
    lea rdx,[k_aj_web]
    call th_slice_ieq
    test eax,eax
    jz .wr_c_chk
    mov r8d,APP_LANG_WEB
    jmp .wr_go
.wr_c_chk:
    lea rdi,[ag_arg_lang]
    mov esi,[ag_arg_lang_len]
    lea rdx,[k_aj_asm]
    call th_slice_ieq
    test eax,eax
    jz .wr_is_c
    mov r8d,APP_LANG_ASM
    jmp .wr_go
.wr_is_c:
    mov r8d,APP_LANG_C
.wr_go:
    mov r12d,r8d                        ; save lang
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    lea rdx,[ag_arg_code]
    mov ecx,[ag_arg_code_len]
    mov r9d,[ag_arg_open]
    call app_fs_write
    pop rdi
.wr_after_call:
    cmp eax,0
    jge .wr_ok

    ; Compile or validation failed -> return exact "Line N: ..." to model!
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[app_last_err]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[app_last_err]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.wr_ok:
    mov ebx,eax                         ; slot_idx
    push rdi
    mov edi,ebx
    call app_meta_ptr
    mov r13,rax
    pop rdi
    ; Check if on_init() hit a runtime fault
    cmp dword [r13+AM_STATUS],APP_ST_FAULT
    jne .wr_clean
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[r13+AM_LAST_ERR]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[r13+AM_LAST_ERR]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.wr_clean:
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    mov rsi,r13
    call http_buf_json_puts
    cmp r12d,APP_LANG_WEB
    je .wr_web_resp
    lea rsi,[k_ar_wr_1]
    call http_buf_puts
    mov eax,[r13+AM_TC_META+TC_META_CODE_LEN]
    call http_buf_u64
    lea rsi,[k_ar_close]
    call http_buf_puts
    push rdi
    mov edi,2                           ; hot-reloaded!
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.wr_web_resp:
    lea rsi,[k_ar_wr_web]
    call http_buf_puts
    mov rsi,r13
    call http_buf_json_puts
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 5b: app_patch(name, find, replace, open=true) ---
.t_app_patch:
    push rdi                            ; save response output cursor
    cmp dword [ag_arg_find_len],0
    je .ap_bad_args
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call app_fs_find
    cmp eax,0
    jl .ap_no_app
    mov ebx,eax                         ; slot_idx
    mov edi,ebx
    call app_meta_ptr
    mov r13,rax                         ; meta_ptr
    mov r12d,[r13+AM_LANG]              ; preserve existing lang
    mov ebp,[r13+AM_SRC_LEN]            ; src_len
    mov edi,ebx
    call app_src_ptr
    mov r15,rax                         ; src_ptr

    mov r10d,[ag_arg_find_len]          ; find_len (> 0)
    cmp r10d,ebp
    ja .ap_find_nf
    mov r9d,ebp
    sub r9d,r10d                        ; max start offset
    xor r8d,r8d                         ; match offset
.ap_scan:
    cmp r8d,r9d
    ja .ap_find_nf
    lea rdi,[r15+r8]
    lea rsi,[ag_arg_find]
    mov ecx,r10d
    repe cmpsb
    je .ap_hit
    inc r8d
    jmp .ap_scan

.ap_hit:
    ; new_len = src_len - find_len + ag_arg_code_len (64-bit safe)
    mov eax,ebp
    sub eax,r10d
    mov ecx,[ag_arg_code_len]
    add rax,rcx
    cmp rax,APP_SRC_CAP - 1
    jae .ap_too_big
    push rax                            ; save new_len

    ; Assemble patched source in http_resp_buf (64 KiB scratch, safe here)
    lea rdi,[http_resp_buf]
    mov rsi,r15
    mov ecx,r8d                         ; prefix [0..match_off)
    rep movsb
    lea rsi,[ag_arg_code]
    mov ecx,[ag_arg_code_len]           ; replacement bytes
    rep movsb
    lea rsi,[r15+r8]
    add rsi,r10                         ; suffix [match_off+find_len..src_len)
    mov ecx,ebp
    sub ecx,r8d
    sub ecx,r10d
    rep movsb
    mov byte [rdi],0

    pop rcx                             ; ecx = new_len
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    lea rdx,[http_resp_buf]
    mov r8d,r12d                        ; lang
    mov r9d,[ag_arg_open]
    call app_fs_write
    pop rdi                             ; restore response output cursor
    jmp .wr_after_call

.ap_bad_args:
    pop rdi
    lea rsi,[k_ar_ap_args]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_ap_args]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.ap_no_app:
    pop rdi
    lea rsi,[k_ar_not_found]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_not_found]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.ap_find_nf:
    pop rdi
    lea rsi,[k_ar_ap_nf]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_ap_nf]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.ap_too_big:
    pop rdi
    lea rsi,[k_ar_ap_big]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_ap_big]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 6: app_run ---
.t_app_run:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call app_fs_find
    pop rdi
    cmp eax,0
    jge .run_found
    lea rsi,[k_ar_not_found]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_not_found]
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.run_found:
    mov [wm_active_app],eax
    mov byte [wm_right_mode],WM_MODE_APP
    push rdi
    cmp byte [tui_active],0
    je .run_no_ui
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
.run_no_ui:
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    call http_buf_json_puts
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish

; --- Tool 6b: tool_run(name, arg="") ---
; Headlessly runs int on_tool(char *arg) in the app's live sandbox without
; touching wm_right_mode, wm_active_app, or AM_STATUS on transient faults.
.t_tool_run:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call app_fs_find
    pop rdi
    cmp eax,0
    jge .tr_found
    lea rsi,[k_ar_not_found]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_not_found]
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.tr_found:
    mov ebx,eax                         ; slot_idx
    push rdi
    mov edi,ebx
    call app_meta_ptr
    mov r12,rax                         ; meta_ptr
    pop rdi
    lea r13,[k_ar_tr_notc]
    cmp dword [r12+AM_LANG],APP_LANG_C
    jne .tr_err_r13
    cmp dword [r12+AM_STATUS],APP_ST_READY
    jne .tr_err_r13
    cmp dword [r12+AM_HAS_CODE],1
    jne .tr_err_r13
    lea r13,[k_ar_tr_noent]
    cmp dword [r12+AM_TC_META+TC_META_PC_TOOL],0
    jl .tr_err_r13

    push rdi
    mov edi,ebx
    call app_code_ptr
    mov r15,rax
    mov edi,ebx
    call app_data_ptr
    mov rsi,rax                         ; data_buf
    mov rdi,r15                         ; code_buf
    lea rdx,[r12+AM_TC_META]            ; meta64
    lea rcx,[ag_arg_arg]                ; arg_ptr
    mov r8d,[ag_arg_arg_len]            ; arg_len
    lea r9,[tc_tool_out_buf]            ; out_buf
    mov r10d,AGENT_TOOL_OUT_CAP         ; out_cap
    call tiny_c_exec_tool               ; -> rax=ret, rdx=fault, rcx=out_len
    pop rdi
    mov r12,rax                         ; ret_val
    mov r13d,edx                        ; fault_code
    mov r15d,ecx                        ; out_len
    test r13d,r13d
    jnz .tr_fault

    lea rsi,[k_ar_tr_ok]
    call http_buf_puts
    mov rax,r12
    test rax,rax
    jns .tr_pos
    cmp rdi,r14
    jae .tr_after_ret
    mov byte [rdi],'-'
    inc rdi
    neg rax
.tr_pos:
    call http_buf_u64
.tr_after_ret:
    lea rsi,[k_ar_tr_out]
    call http_buf_puts
    lea rsi,[tc_tool_out_buf]
    mov edx,r15d
    call ag_append_budgeted_text
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.tr_fault:
    lea rsi,[k_ar_tr_flt0]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_ar_tr_flte]
    call http_buf_puts
    lea rsi,[tc_vm_err]
    call http_buf_json_puts
    lea rsi,[k_ar_tr_flto]
    call http_buf_puts
    lea rsi,[tc_tool_out_buf]
    mov edx,r15d
    call ag_append_budgeted_text
    push rdi
    xor edi,edi
    lea rsi,[tc_vm_err]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.tr_err_r13:
    mov r12,r13
    jmp .doc_fail

%ifdef USB_MSC
; --- Tool 9: app_save ---
.t_app_save:
    mov eax,FAT_E_NOTMOUNTED
    cmp byte [fat_ok],0
    je .as_fail
    cmp dword [ag_arg_name_len],0
    jne .sv_one
    push rdi                            ; no name: all of them, and the docs
    call app_store_save_all
    pop rdi
    mov r12d,eax
    mov r13d,edx
    mov ebx,ecx
    lea rsi,[k_ar_sv_all]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_ar_sv_docs]
    call http_buf_puts
    mov eax,ebx
    call http_buf_u64
    lea rsi,[k_ar_sv_libs]
    call http_buf_puts
    mov eax,[app_store_nlibs]
    call http_buf_u64
    lea rsi,[k_ar_sv_not]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_ar_close]
    call http_buf_puts
    jmp .as_logged
.sv_one:                                ; the app of that name, the doc of that name, or both
    xor ebx,ebx                         ; bit 0: an app was saved, bit 1: a doc
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call app_fs_find
    pop rdi
    cmp eax,0
    jl .sv_doc
    push rdi
    mov edi,eax
    call app_store_save
    pop rdi
    test eax,eax
    jnz .as_fail
    or ebx,1
    mov rax,[app_store_fname]           ; the doc's file takes its place
    mov [app_store_fname2],rax
    mov rax,[app_store_fname+8]
    mov [app_store_fname2+8],rax
.sv_doc:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call doc_fs_find
    pop rdi
    cmp eax,0
    jl .sv_answer
    push rdi
    mov edi,eax
    call app_store_save_doc
    pop rdi
    test eax,eax
    jnz .as_fail
    or ebx,2
.sv_answer:
    test ebx,ebx
    jz .as_none
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    mov edx,[ag_arg_name_len]
    call json_escape_append
    test ebx,1
    jz .sv_doc_file
    lea rsi,[k_ar_sv_file]
    call http_buf_puts
    lea rsi,[app_store_fname2]
    call http_buf_json_puts
.sv_doc_file:
    test ebx,2
    jz .sv_close
    lea rsi,[k_ar_sv_doc]
    call http_buf_puts
    lea rsi,[app_store_fname]
    call http_buf_json_puts
.sv_close:
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .as_logged

; --- Tool 10: app_load ---
.t_app_load:
    mov eax,FAT_E_NOTMOUNTED
    cmp byte [fat_ok],0
    je .as_fail
    lea r12,[k_ar_sv_noname]
    cmp dword [ag_arg_name_len],0
    je .as_fail_text
    push rdi
    lea rsi,[ag_arg_name]
    mov ecx,[ag_arg_name_len]
    mov r9d,[ag_arg_open]
    call app_store_load
    pop rdi
    mov ebx,eax                         ; 0: the app is loaded
    test eax,eax
    jz .ld_doc
    cmp eax,FAT_E_NOTFOUND              ; no app of that name is saved: a doc may be
    jne .as_fail
.ld_doc:
    push rdi
    lea rsi,[ag_arg_name]
    mov ecx,[ag_arg_name_len]
    call app_store_load_doc
    pop rdi
    mov r13d,eax                        ; 0: the doc is loaded
    test eax,eax
    jz .ld_answer
    cmp eax,FAT_E_NOTFOUND
    jne .as_fail
    test ebx,ebx                        ; neither
    jnz .as_fail
.ld_answer:
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    mov edx,[ag_arg_name_len]
    call json_escape_append
    lea rsi,[k_ar_close_q]
    test r13d,r13d
    jnz .ld_close
    lea rsi,[k_ar_ld_doc]
.ld_close:
    call http_buf_puts
.as_logged:
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.as_none:
    lea rsi,[k_ar_not_found]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_not_found]
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.as_fail:                               ; eax = FAT_E_* or APP_E_*
    lea r12,[app_last_err]              ; the compiler's own words, when it has any
    cmp eax,APP_E_COMPILE
    jne .as_text
    cmp byte [r12],0
    jne .as_fail_text
.as_text:
    push rdi
    call app_store_err_text
    pop rdi
    mov r12,rsi
.as_fail_text:                          ; r12 = the sentence
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    push rdi
    mov rdi,r12
    call ag_zlen
    mov edx,eax
    pop rdi
    mov rsi,r12
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    xor edi,edi
    mov rsi,r12
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 14: chat_list() -> {"checkpoints":[{"name":...,"kind":...,"date":...,"bytes":...,"preview":...},...]} ---
.t_chat_list:
    push rdi
    lea rdi,[chat_store_ents]
    mov ecx,CHAT_LIST_MAX
    call chat_store_list                ; eax=rc, edx=count
    pop rdi
    test eax,eax
    jnz .cs_fail
    mov r12d,edx                        ; count
    lea rsi,[k_ar_cl_0]
    call http_buf_puts
    lea rbx,[chat_store_ents]
    xor r13d,r13d                       ; idx
.cl_lp:
    cmp r13d,r12d
    jae .cl_done
    test r13d,r13d
    jz .cl_no_comma
    cmp rdi,r14
    jae .cl_done
    mov byte [rdi],','
    inc rdi
.cl_no_comma:
    lea rsi,[k_ar_al_nm]
    call http_buf_puts
    lea rsi,[rbx+CHAT_ENT_NAME]
    call http_buf_json_puts
    lea rsi,[k_ar_cl_kind]
    call http_buf_puts
    lea rsi,[k_ar_cl_chk]
    cmp byte [rbx+CHAT_ENT_KIND],CHAT_KIND_TXT
    jne .cl_kind_put
    lea rsi,[k_ar_cl_txt]
.cl_kind_put:
    call http_buf_puts
    lea rsi,[k_ar_cl_date]
    call http_buf_puts
    push rdi
    mov edi,[rbx+CHAT_ENT_STAMP]
    lea rsi,[chat_store_date_buf]
    call chat_store_fmt_date
    pop rdi
    lea rsi,[chat_store_date_buf]
    call http_buf_puts
    lea rsi,[k_ar_cl_bytes]
    call http_buf_puts
    mov eax,[rbx+CHAT_ENT_SIZE]
    call http_buf_u64
    lea rsi,[k_ar_cl_prev]
    call http_buf_puts
    lea rsi,[rbx+CHAT_ENT_PREV]
    call http_buf_json_puts
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    add rbx,CHAT_ENT_SZ
    inc r13d
    jmp .cl_lp
.cl_done:
    lea rsi,[k_ar_cl_end]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 15: chat_read(name) -> {"ok":true,"name":"...","text":"..."} (non-destructive) ---
.t_chat_read:
    lea r12,[k_ar_cs_noname]
    cmp dword [ag_arg_name_len],0
    je .as_fail_text
    push rdi
    lea rsi,[ag_arg_name]
    mov ecx,[ag_arg_name_len]
    lea rdi,[http_resp_buf]             ; scratch buffer for reading checkpoint body
    mov edx,CHAT_CHK_CAP
    call chat_store_load_chk            ; eax=rc, edx=body_len
    pop rdi
    test eax,eax
    jnz .cs_fail
    mov r12d,edx                        ; body_len
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    call http_buf_json_puts
    lea rsi,[k_ar_dr_text]
    call http_buf_puts
    lea rsi,[http_resp_buf]
    mov edx,r12d
    call ag_append_budgeted_text
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 16: chat_save(name) -> {"ok":true,"name":"...","file":"/CHATS/..."} ---
.t_chat_save:
    lea r12,[k_ar_cs_noname]
    cmp dword [ag_arg_name_len],0
    je .as_fail_text
    ; Use existing compact_build_buf if populated, else build anchor+summary checkpoint now
    mov eax,[compact_build_len]
    test eax,eax
    jnz .cs_have_body
    push rdi
    lea rdi,[compact_build_buf]
    mov esi,COMPACT_BUILD_CAP
    lea rdx,[compact_sum_buf]
    mov ecx,[compact_sum_len]
    movzx r8d,byte [agent_tools_on]
    call compact_build_checkpoint
    mov [compact_build_len],eax
    pop rdi
.cs_have_body:
    push rdi
    lea rsi,[ag_arg_name]
    mov ecx,[ag_arg_name_len]
    lea rdx,[compact_build_buf]
    mov r8d,[compact_build_len]
    call chat_store_save_chk
    pop rdi
    test eax,eax
    jnz .cs_fail
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    call http_buf_json_puts
    lea rsi,[k_ar_cs_file]
    call http_buf_puts
    lea rsi,[chat_store_fname]
    call http_buf_json_puts
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.cs_fail:
    push rdi
    call chat_store_err_text
    pop rdi
    mov r12,rsi
    jmp .as_fail_text
%endif

; --- Tool 7: read_web_ui ---
.t_read_webui:
    lea rsi,[k_ar_wu_0]
    call http_buf_puts
    mov eax,[web_ui_ram_len]
    call http_buf_u64
    lea rsi,[k_ar_wu_1]
    call http_buf_puts
    lea rsi,[web_ui_ram_buf]
    mov edx,[web_ui_ram_len]
    call ag_append_budgeted_text
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 8: patch_web_ui ---
.t_patch_webui:
    cmp dword [ag_arg_find_len],0
    jne .pwu_find_rep
    cmp dword [ag_arg_code_len],0
    je .pwu_bad
    ; Full HTML replacement
    push rdi
    lea rdi,[web_ui_ram_buf]
    lea rsi,[ag_arg_code]
    mov ecx,[ag_arg_code_len]
    mov [web_ui_ram_len],ecx
    rep movsb
    mov byte [rdi],0
    pop rdi
    jmp .pwu_ok

.pwu_find_rep:
    ; Substring search ag_arg_find in web_ui_ram_buf
    push rdi
    mov r12d,[web_ui_ram_len]
    mov r13d,[ag_arg_find_len]
    cmp r13d,r12d
    ja .pwu_notfound
    mov ebx,r12d
    sub ebx,r13d                        ; max start offset
    xor ebp,ebp
.f_lp:
    cmp ebp,ebx
    ja .pwu_notfound
    lea rdi,[web_ui_ram_buf+rbp]
    lea rsi,[ag_arg_find]
    mov ecx,r13d
    repe cmpsb
    je .f_hit
    inc ebp
    jmp .f_lp
.f_hit:
    ; Build patched HTML in ag_tmp_val? Wait: web_ui can be up to 64K; use http_resp_buf as scratch!
    ; Copy [0..ebp) + ag_arg_code[0..code_len) + [ebp+find_len..web_ui_ram_len)
    mov eax,r12d
    sub eax,r13d
    add eax,[ag_arg_code_len]
    cmp eax,WEB_UI_RAM_CAP - 1
    jae .pwu_notfound
    push rax                            ; new_len
    lea rdi,[http_resp_buf]
    lea rsi,[web_ui_ram_buf]
    mov ecx,ebp
    rep movsb
    lea rsi,[ag_arg_code]
    mov ecx,[ag_arg_code_len]
    rep movsb
    lea rsi,[web_ui_ram_buf+rbp]
    add rsi,r13
    mov ecx,r12d
    sub ecx,ebp
    sub ecx,r13d
    rep movsb
    mov byte [rdi],0
    pop rcx                             ; new_len
    mov [web_ui_ram_len],ecx
    lea rdi,[web_ui_ram_buf]
    lea rsi,[http_resp_buf]
    inc ecx
    rep movsb
    pop rdi
    jmp .pwu_ok

.pwu_notfound:
    pop rdi
    lea rsi,[k_ar_find_nf]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_find_nf]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.pwu_bad:
    lea rsi,[k_ar_bad_args]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_bad_args]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.pwu_ok:
    lea rsi,[k_ar_wu_0]
    call http_buf_puts
    mov eax,[web_ui_ram_len]
    call http_buf_u64
    lea rsi,[k_ar_close]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 9: http_get ---
; Fetches for the person at the console only: a remote API caller could
; otherwise use this machine to reach the rest of the LAN.
.t_http_get:
    cmp byte [ag_step_http],0
    je .hg_local
    lea rsi,[k_ar_hg_console]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_hg_console_ui]
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.hg_local:
    push rdi
    lea rdi,[ag_arg_url]
    mov esi,[ag_arg_url_len]
    call hf_fetch                       ; net/http_fetch.inc: blocks until done
    pop rdi
    mov ebx,eax                         ; HF_* result
%ifdef NET_HTTP_FETCH
    test ebx,ebx
    jnz .hg_fmt
    call ag_tool_text_budget
    cmp [hf_body_len],eax
    jbe .hg_fmt
    mov [hf_body_len],eax
    mov byte [hf_truncated],1
.hg_fmt:
    mov eax,ebx
%endif
    call hf_format                      ; the JSON for the model
    push rdi
    mov edi,1
    xor esi,esi
    test ebx,ebx
    jz .hg_log
    mov eax,ebx
    call hf_err_text
    xor edi,edi
.hg_log:
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.finish:
    mov byte [rdi],0
    lea rax,[agent_tool_resp]
    sub rdi,rax
    mov rax,rdi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Tool-output budgeting helpers (keep large tool outputs from blowing tight KV!)
; ----------------------------------------------------------------------------
; ag_tool_text_budget() -> eax = raw payload byte cap for one tool response field
ag_tool_text_budget:
    mov rax,[q35_hud_metrics+HM_CTX_MAX]
    test rax,rax
    jz .max_cap
    mov rcx,[q35_hud_metrics+HM_CTX_POS]
    sub rax,rcx
    jbe .min_cap
    cmp rax,256
    jbe .min_cap
    sub rax,256                         ; reserve >=256 tokens for reply & framing
    cmp rax,256
    jb .min_cap
    cmp rax,AGENT_RESP_CAP - 512
    ja .max_cap
    ret
.min_cap:
    mov eax,256
    ret
.max_cap:
    mov eax,AGENT_RESP_CAP - 512
    ret

; ag_append_budgeted_text(rdi=dst, r14=dst_end, rsi=src, edx=src_len) -> rdi
; Emits JSON-escaped string + closing `"}` when within context budget, or
; UTF-8-safe truncated string + `","truncated":true,"shown_bytes":N,"total_bytes":M}`.
ag_append_budgeted_text:
    push rbx
    push r12
    push r13
    push r15
    mov r12,rsi                         ; src
    mov r13d,edx                        ; total_len
    call ag_tool_text_budget            ; eax = budget_bytes
    cmp r13d,eax
    ja .do_trunc
    mov rsi,r12
    mov edx,r13d
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .done
.do_trunc:
    mov ebx,eax                         ; cut_len = budget
    ; Rewind past any UTF-8 continuation bytes (0x80..0xBF) at cut point
.utf8_back:
    test ebx,ebx
    jz .utf8_ok
    movzx eax,byte [r12+rbx]
    and al,0xc0
    cmp al,0x80
    jne .utf8_ok
    dec ebx
    jmp .utf8_back
.utf8_ok:
    ; Reserve 80 bytes at r14 so closing JSON metadata always fits
    mov r15,r14
    sub r14,80
    mov rsi,r12
    mov edx,ebx
    call json_escape_append
    mov r14,r15
    lea rsi,[k_ar_trunc_a]
    call http_buf_puts
    mov eax,ebx
    call http_buf_u64
    lea rsi,[k_ar_trunc_b]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_ar_close]
    call http_buf_puts
.done:
    pop r15
    pop r13
    pop r12
    pop rbx
    ret

; Helper: zstr length (rdi=zstr -> eax=len)
ag_zlen:
    xor eax,eax
.lp:
    cmp byte [rdi+rax],0
    je .done
    inc eax
    jmp .lp
.done:
    ret

; ============================================================================
; Section 3: Streaming <tool_call> Detector + Multi-Step Generation Engine
; ============================================================================

; Flush any held-back ag_tag_buf bytes to active output callback
ag_flush_tag:
    mov esi,[ag_tag_len]
    test esi,esi
    jz .ok
    mov dword [ag_tag_len],0
    lea rdi,[ag_tag_buf]
    mov rdx,[ag_out_ctx]
    call [ag_out_cb]
    ret
.ok:
    mov eax,1
    ret

; Feed decoded bytes (rdi=ptr, esi=len) through <tool_call>...</tool_call> filter!
; Sets [ag_tc_found]=1 when complete tool call captured in agent_tc_buf!
; Returns eax = 1 continue / 0 abort (client disconnected).
ag_stream_feed:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; src ptr
    mov r13d,esi                        ; src len

    ; If tools disabled -> pass straight through to output callback!
    cmp byte [ag_step_tools],0
    jne .filter_lp
    mov rdx,[ag_out_ctx]
    call [ag_out_cb]
    jmp .out

.filter_lp:
    test r13d,r13d
    jz .ok
    cmp byte [ag_tc_found],0
    jne .ok
    movzx ebx,byte [r12]
    inc r12
    dec r13d

    cmp byte [ag_tc_state],0
    je .state_normal
    cmp byte [ag_tc_state],1
    je .in_tc
    jmp .in_tc_ov

.state_normal:
    ; === State 0: Normal text (watch for fam's TC_OPEN, e.g. "<tool_call>") ===
    mov r14,[ag_tc_open_ptr]
    mov r15d,[ag_tc_open_len]
    mov eax,[ag_tag_len]
    test eax,eax
    jnz .tag_cont
    cmp bl,[r14]                        ; first char '<'
    je .tag_push
    ; Fast emit single normal byte
    mov [ag_one_ch],bl
    lea rdi,[ag_one_ch]
    mov esi,1
    mov rdx,[ag_out_ctx]
    call [ag_out_cb]
    cmp eax,1
    jne .abort
    jmp .filter_lp

.tag_cont:
    cmp bl,[r14+rax]
    je .tag_push
    ; Mismatch! Flush held tag bytes, then re-evaluate current byte bl!
    call ag_flush_tag
    cmp eax,1
    jne .abort
    ; Check if bl starts a fresh "<tool_call>"
    cmp bl,[r14]
    je .tag_push_zero
    mov [ag_one_ch],bl
    lea rdi,[ag_one_ch]
    mov esi,1
    mov rdx,[ag_out_ctx]
    call [ag_out_cb]
    cmp eax,1
    jne .abort
    jmp .filter_lp

.tag_push_zero:
    xor eax,eax
.tag_push:
    lea rcx,[ag_tag_buf]
    mov [rcx+rax],bl
    inc eax
    mov [ag_tag_len],eax
    cmp eax,r15d
    jb .filter_lp
    ; Exact match of "<tool_call>"! Enter State 1!
    mov dword [ag_tag_len],0
    mov byte [ag_tc_state],1
    mov dword [agent_tc_len],0
    jmp .filter_lp

    ; === State 1: Inside <tool_call>...</tool_call> ===
.in_tc:
    mov eax,[agent_tc_len]
    cmp eax,AGENT_TC_BUF_CAP - 1
    jae .enter_tc_ov
    lea rcx,[agent_tc_buf]
    mov [rcx+rax],bl
    inc eax
    mov [agent_tc_len],eax
    mov byte [rcx+rax],0

    ; Check if agent_tc_buf now ends with TC_CLOSE ("</tool_call>")!
    mov r14,[ag_tc_close_ptr]
    mov r15d,[ag_tc_close_len]
    cmp eax,r15d
    jb .filter_lp
    mov edx,eax
    sub edx,r15d
    lea rdi,[rcx+rdx]
    mov rsi,r14
    mov ecx,r15d
    repe cmpsb
    jne .filter_lp
    ; Matched "</tool_call>"! Strip closing tag & trigger tool execution!
    mov [agent_tc_len],edx
    lea rcx,[agent_tc_buf]
    mov byte [rcx+rdx],0
    mov byte [ag_tc_state],0
    mov byte [ag_tc_found],1
    jmp .ok

.enter_tc_ov:
    ; Payload exceeded AGENT_TC_BUF_CAP - 1: switch to overflow drain state (2)
    ; so we never lock ag_tc_state=1 and never execute a truncated tool call.
    ; Seed ag_tag_buf with up to (ag_tc_close_len - 1) tail bytes from
    ; agent_tc_buf so a </tool_call> straddling the cap still matches.
    mov byte [ag_tc_state],2
    mov dword [ag_tag_len],0
    mov r15d,[ag_tc_close_len]
    cmp r15d,32
    jbe .ov_cap_ok
    mov r15d,32
.ov_cap_ok:
    cmp r15d,1
    jbe .ov_seed_done
    dec r15d                            ; k = close_len - 1
    cmp eax,r15d
    jae .ov_k_ok
    mov r15d,eax
.ov_k_ok:
    sub eax,r15d                        ; src_off = agent_tc_len - k
    lea rsi,[agent_tc_buf]
    add rsi,rax
    lea rdi,[ag_tag_buf]
    mov ecx,r15d
    mov [ag_tag_len],r15d
    rep movsb
.ov_seed_done:
    mov dword [agent_tc_len],0
    mov byte [agent_tc_buf],0

    ; === State 2: Overflowed <tool_call>, rolling window scan for TC_CLOSE ===
.in_tc_ov:
    mov r14,[ag_tc_close_ptr]
    mov r15d,[ag_tc_close_len]
    test r15d,r15d
    jz .ov_matched
    cmp r15d,32
    ja .filter_lp
    mov eax,[ag_tag_len]
    cmp eax,r15d
    jb .ov_append
    ; Shift ag_tag_buf[1..r15d) left by 1 byte
    mov ecx,r15d
    dec ecx
    jz .ov_put_last
    lea rdi,[ag_tag_buf]
    lea rsi,[rdi+1]
    rep movsb
.ov_put_last:
    lea rcx,[ag_tag_buf]
    mov edx,r15d
    dec edx
    mov [rcx+rdx],bl
    jmp .ov_cmp
.ov_append:
    lea rcx,[ag_tag_buf]
    mov [rcx+rax],bl
    inc eax
    mov [ag_tag_len],eax
    cmp eax,r15d
    jb .filter_lp
.ov_cmp:
    lea rdi,[ag_tag_buf]
    mov rsi,r14
    mov ecx,r15d
    repe cmpsb
    jne .filter_lp
.ov_matched:
    mov dword [ag_tag_len],0
    mov dword [agent_tc_len],0
    mov byte [agent_tc_buf],0
    mov byte [ag_tc_state],0
    mov byte [ag_tc_found],1
    jmp .ok

.ok:
    mov eax,1
    jmp .out
.abort:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; TUI output callback: streams model text directly into Left Chat + COM1
; agent_apply_temp: send [agent_temp_milli] / 1000 to the engine's sampler.
%ifdef BM_GSQ_MTP
%define AGENT_DEFAULT_TEMP 0            ; greedy decode enables the speculative graph
%else
%define AGENT_DEFAULT_TEMP 600
%endif
%define AGENT_DEFAULT_TOP_P 950         ; 0.95
%define AGENT_DEFAULT_TOP_K 20
%define AGENT_DEFAULT_RP    1050        ; 1.05
agent_apply_temp:
agent_apply_sampling:
    cvtsi2ss xmm0,dword [agent_temp_milli]
    divss xmm0,[k_os_f1000]
    movd edi,xmm0
    cvtsi2ss xmm1,dword [agent_top_p_milli]
    divss xmm1,[k_os_f1000]
    movd esi,xmm1
    mov edx,[agent_top_k]
    xor ecx,ecx
    call llm_hal_set_sampling
    cvtsi2ss xmm0,dword [agent_rp_milli]
    divss xmm0,[k_os_f1000]
    movd edi,xmm0
    jmp llm_hal_set_repeat_penalty

agent_tui_out_cb:
    ; rdi=bytes, esi=len, rdx=ctx -> eax=1
    push rdi
    push rsi
    mov esi,esi
    call wm_chat_putn
    pop rsi
    pop rdi
    cmp byte [ag_in_think],0
    jne .done
    cmp byte [ag_tc_state],0
    jne .done
    push rdi
    push rsi
    call compact_tail_append_asst
    pop rsi
    pop rdi
    ; Also capture full user-visible assistant reply into agent_last_reply for /export
    mov eax,[agent_last_reply_len]
    mov ecx,AGENT_LAST_REPLY_CAP
    sub ecx,eax
    jbe .done
    cmp esi,ecx
    cmova esi,ecx
    test esi,esi
    jz .done
    push rsi
    mov rcx,rsi
    mov rsi,rdi
    lea rdi,[agent_last_reply]
    add rdi,rax
    rep movsb
    pop rsi
    add [agent_last_reply_len],esi
.done:
    mov eax,1
    ret

; agent_think_budget(edi=effort, rsi=max_gen_per_step) -> rax = max thinking tokens
; Caps thinking well below max_gen_per_step so at least half the step budget remains
; for emitting the actual <tool_call> and user-visible reply.
agent_think_budget:
    xor eax,eax
    test edi,edi
    jz .ret
    cmp rsi,2
    jb .ret
    mov eax,2048                        ; effort 1 (low)
    cmp edi,2
    jb .clamp
    mov eax,4096                        ; effort 2 (high)
    je .clamp
    mov eax,8192                        ; effort 3 (xhigh)
.clamp:
    mov rcx,rsi
    shr rcx,1                           ; cap at max_gen_per_step / 2
    cmp rax,rcx
    cmova rax,rcx
.ret:
    ret

; ----------------------------------------------------------------------------
; agent_run_steps(rdi=init_tok_cnt, rsi=max_gen_per_step, rdx=out_cb,
;                 rcx=out_ctx, r8d=tools_en, r9d=is_http)
; Runs prefill + greedy decode + up to 6 native tool-call steps in SAME KV!
; Populates: ag_tot_prompt_toks, ag_tot_comp_toks, ag_final_tps10, ag_finish_reason.
; ----------------------------------------------------------------------------
agent_run_steps:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,88
    ; [rsp+0]  = cur_prefill_cnt
    ; [rsp+8]  = max_gen_per_step
    ; [rsp+16] = gen_ticks_total (u64)
    ; [rsp+24] = last_pm_tick (u32)
    ; [rsp+28] = step_idx (u32)
    ; [rsp+32] = step_gen_cnt (u64)
    ; [rsp+40] = is_http (u32)
    ; [rsp+48] = timed_dec_toks (u64: full llm_hal_decode_step count only)
    ; [rsp+56] = think_budget (u64)
    ; [rsp+64] = think_cnt (u64)
    ; [rsp+72] = ttft_pm_t0 (u32)

    mov [rsp+0],rdi
    mov [rsp+8],rsi
    mov [ag_out_cb],rdx
    mov [ag_out_ctx],rcx
    mov [ag_step_tools],r8b
    mov [rsp+40],r9d
    mov [ag_step_http],r9b

    mov [ag_tot_prompt_toks],rdi
    mov byte [ag_stop_req],0
    mov qword [ag_tot_comp_toks],0
    mov qword [ag_final_tps10],0
    mov qword [ag_ttft_ms],0
    mov qword [ag_finish_reason],0
    mov qword [rsp+16],0
    mov dword [rsp+28],0
    mov qword [rsp+48],0
    mov dword [rsp+72],0

    ; Cache active family's TC_OPEN / TC_CLOSE pointers & lengths
    mov rdi,[agent_fam_ptr]
    mov esi,CF_TC_OPEN_OFF
    call chat_fam_str
    mov [ag_tc_open_ptr],rax
    mov rdi,rax
    call ag_zlen
    mov [ag_tc_open_len],eax

    mov rdi,[agent_fam_ptr]
    mov esi,CF_TC_CLOSE_OFF
    call chat_fam_str
    mov [ag_tc_close_ptr],rax
    mov rdi,rax
    call ag_zlen
    mov [ag_tc_close_len],eax

.step_lp:
    mov byte [ag_tc_state],0
    mov byte [ag_tc_found],0
    mov byte [ag_in_think],0
    mov byte [ag_coding_shown],0
    mov dword [ag_tag_len],0
    mov dword [agent_tc_len],0
    mov qword [rsp+32],0
    mov qword [rsp+64],0
    movzx edi,byte [agent_effort]
    mov rsi,[rsp+8]
    call agent_think_budget
    mov [rsp+56],rax

    ; 1. Prefill current agent_tok_ids[0..cur_prefill_cnt)
    mov r12,[rsp+0]
    test r12,r12
    jz .fin_all
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    lea rax,[rax+r12+AGENT_CTX_TAIL]
    cmp rax,[q35_hud_metrics+HM_CTX_MAX]
    ja .no_room

    mov dword [q35_hud_metrics+HM_INFERRING],1
    xor edi,edi
    call tui_hud_refresh

    cmp dword [rsp+28],0
    jne .no_ttft_t0
    mov dx,[timer_port]
    test dx,dx
    jz .no_ttft_t0
    in eax,dx
    mov [rsp+72],eax
.no_ttft_t0:
    lea rdi,[agent_tok_ids]
    mov rsi,r12
    call agent_hist_append_slice
    call llm_hal_prefill

    mov dword [q35_hud_metrics+HM_INFERRING],2
    xor edi,edi
    call tui_hud_refresh

    ; 2. Sample token 0 from prefill hidden state (excluded from decode tok/s timer
    ;    so 0.7 ms greedy_head never spikes PEAK tok/s on 1-token turns!)
    call llm_hal_greedy_head
    mov r13d,eax
    cmp dword [rsp+28],0
    jne .no_ttft_t1
    mov dx,[timer_port]
    test dx,dx
    jz .no_ttft_t1
    in eax,dx
    sub eax,[rsp+72]
    and eax,0xffffff
    imul rax,rax,1000
    xor edx,edx
    mov ecx,3579545
    div rcx
    mov [ag_ttft_ms],rax
.no_ttft_t1:

    ; In TUI with thinking enabled, show live violet [THINK] header if model didn't immediately close </think>
    cmp dword [rsp+40],0
    jne .dec_lp
    cmp byte [agent_no_think],0
    jne .dec_lp
    mov eax,[llm_info_cur+LLM_INFO_TOK_THINK_E]
    test eax,eax
    jz .dec_lp
    cmp r13d,eax
    je .dec_lp
    cmp r13d,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .dec_lp
    mov byte [ag_in_think],1
    mov edi,CTAG_VIOLET
    call wm_chat_set_tag
    lea rdi,[k_os_think_hdr]
    call wm_chat_puts

.dec_lp:
    cmp r13d,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .step_eos
    mov eax,[llm_info_cur+LLM_INFO_TOK_EOS]
    test eax,eax
    jz .dec_not_eos
    cmp r13d,eax
    je .step_eos
.dec_not_eos:

    ; In TUI mode: cleanly close visible violet [THINK] block on </think> token!
    cmp dword [rsp+40],0
    jne .dec_emit
    mov eax,[llm_info_cur+LLM_INFO_TOK_THINK_E]
    test eax,eax
    jz .dec_emit
    cmp r13d,eax
    jne .dec_emit
    cmp byte [ag_in_think],0
    je .dec_skip_thke
    mov byte [ag_in_think],0
    call wm_chat_nl
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.dec_skip_thke:
    inc qword [rsp+32]
    inc qword [ag_tot_comp_toks]
    jmp .cb_ok

.dec_emit:
    ; Decode token bytes via HAL
    mov edi,r13d
    call llm_hal_decode_piece           ; rax=bytes_ptr, rdx=len
    mov rdi,rax
    mov esi,edx
    call ag_stream_feed
    inc qword [rsp+32]
    inc qword [ag_tot_comp_toks]
    cmp byte [ag_in_think],0
    je .de_no_thk
    inc qword [rsp+64]
.de_no_thk:
    cmp eax,1
    je .cb_ok
    ; Client aborted (HTTP disconnect)
    mov qword [ag_finish_reason],2
    jmp .fin_all

.cb_ok:
    ; Show live "[coding...]" indicator in TUI while model writes code inside <tool_call>
    cmp dword [rsp+40],0
    jne .no_coding_ui
    cmp byte [ag_tc_state],0
    je .no_coding_ui
    cmp byte [ag_coding_shown],0
    jne .chk_coding_dot
    cmp byte [ag_in_think],0
    je .show_coding_s
    mov byte [ag_in_think],0
    call wm_chat_nl
.show_coding_s:
    mov byte [ag_coding_shown],1
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_coding_s]
    call wm_chat_puts
    jmp .no_coding_ui
.chk_coding_dot:
    mov rax,[rsp+32]
    test al,63
    jnz .no_coding_ui
    mov al,'.'
    call wm_chat_emit
.no_coding_ui:
    ; Keep bare-metal LAN ARP/ICMP/TCP alive (safe during HTTP inference:
    ; net_poll_rx_only never dispatches new HTTP requests while net_in_infer!=0)
    ; AND pump interactive keyboard + live C app at ~22 Hz!
    call wm_bg_pump
    call net_poll_rx_only
    cmp dword [rsp+40],0
    jne .no_tui_poll
    cmp byte [ag_stop_req],0            ; Esc in the chat pane: stop this reply
    jne .user_stop
.no_tui_poll:
    ; If a complete </tool_call> was just captured -> execute tool & continue KV!
    cmp byte [ag_tc_found],0
    jne .handle_tool

    ; Live HUD refresh every 16 tokens (using pure decode_step ticks only)
    mov rax,[ag_tot_comp_toks]
    test al,15
    jnz .no_hud
    mov rcx,[rsp+16]
    test rcx,rcx
    jz .do_hud
    mov rax,[rsp+48]
    test rax,rax
    jz .do_hud
    mov rdx,35795450
    mul rdx
    div rcx
    mov [q35_hud_metrics+HM_CUR_TPS10],rax
    cmp qword [rsp+48],4
    jb .do_hud
    cmp rax,[q35_hud_metrics+HM_PEAK_TPS10]
    jbe .do_hud
    mov [q35_hud_metrics+HM_PEAK_TPS10],rax
.do_hud:
    xor edi,edi
    call tui_hud_refresh
.no_hud:
    ; Thinking-budget cutoff (TUI): if the model spends think_budget tokens inside
    ; <think> without closing </think>, inject a concise wrap-up + </think> into KV
    ; and continue generating in the SAME turn so it still emits <tool_call>/reply!
    cmp dword [rsp+40],0
    jne .no_think_cut
    cmp byte [ag_in_think],0
    je .no_think_cut
    cmp byte [ag_tc_state],0
    jne .no_think_cut
    mov rax,[rsp+56]
    test rax,rax
    jz .no_think_cut
    cmp [rsp+64],rax
    jb .no_think_cut
    ; Ensure context headroom before committing r13d + </think>
    mov rax,[q35_hud_metrics+HM_CTX_MAX]
    test rax,rax
    jz .ftc_commit
    mov rcx,[q35_hud_metrics+HM_CTX_POS]
    add rcx,3
    cmp rcx,rax
    jae .step_len_lim
.ftc_commit:
    mov edi,r13d
    call agent_hist_append_one
    call llm_hal_commit_last
    xor ebx,ebx
    mov rax,[q35_hud_metrics+HM_CTX_MAX]
    test rax,rax
    jz .ftc_nudge
    mov rcx,[q35_hud_metrics+HM_CTX_POS]
    add rcx,32
    cmp rcx,rax
    jae .ftc_close_tok
.ftc_nudge:
    lea rdi,[k_os_think_nudge]
    mov esi,K_OS_THINK_NUDGE_LEN
    lea rdx,[agent_tok_ids]
    mov ecx,24
    call llm_hal_encode
    mov rbx,rax
.ftc_close_tok:
    mov eax,[llm_info_cur+LLM_INFO_TOK_THINK_E]
    lea rcx,[agent_tok_ids]
    mov [rcx+rbx*4],eax
    inc rbx
    lea rdi,[agent_tok_ids]
    mov rsi,rbx
    call agent_hist_append_slice
    call llm_hal_prefill
    add [ag_tot_prompt_toks],rbx
    mov byte [ag_in_think],0
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_think_lim]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    call llm_hal_greedy_head
    mov r13d,eax
    jmp .dec_lp

.no_think_cut:
    ; Check step token limit & context limit
    mov rax,[rsp+32]
    cmp rax,[rsp+8]
    jae .step_len_lim
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    add rax,AGENT_CTX_TAIL
    cmp rax,[q35_hud_metrics+HM_CTX_MAX]
    jae .step_len_lim

    ; Time ONLY the full 40-layer GPU decode step (excludes HUD blit & greedy_head)
    mov dx,[timer_port]
    test dx,dx
    jz .no_t0
    in eax,dx
    mov [rsp+24],eax
.no_t0:
    mov edi,r13d
    call agent_hist_append_one
    call llm_hal_decode_step
    mov r13d,eax
    mov dx,[timer_port]
    test dx,dx
    jz .dec_lp
    in eax,dx
    mov ecx,eax
    sub ecx,[rsp+24]
    and ecx,0xffffff
    add [rsp+16],rcx
    inc qword [rsp+48]
    jmp .dec_lp

.handle_tool:
    ; Commit last token (end of </tool_call>) into KV cache!
    mov edi,r13d
    call agent_hist_append_one
    call llm_hal_commit_last
.handle_tool_nocommit:
    cmp byte [ag_coding_shown],0
    je .ht_no_cod
    mov byte [ag_coding_shown],0
    lea rdi,[k_os_coding_e]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.ht_no_cod:
    cmp byte [ag_tc_passthru],0
    je .ht_local
    lea rax,[agent_tc_buf]              ; the API caller runs this one
    mov [http_tc_ptr],rax
    mov eax,[agent_tc_len]
    mov [http_tc_len],rax
    mov qword [ag_finish_reason],4
    jmp .fin_all
.ht_local:

    ; Check tool step cap (max 10): NEVER exit silently with a dangling <tool_call>!
    ; Inject a clean <tool_response>, disable tool interception, and run ONE final
    ; plain-text reply turn so KV stays balanced and user always gets a reply.
    mov eax,[rsp+28]
    cmp eax,AGENT_MAX_TOOL_STEPS
    jae .step_cap_reply
    inc dword [rsp+28]

    ; Parse & execute tool!
    lea rdi,[agent_tc_buf]
    mov esi,[agent_tc_len]
    call agent_parse_tool_call
    test eax,eax
    jz .bad_tc_json
    call agent_exec_tool
    mov r14,rax                         ; resp_len
    jmp .inject_tr
.step_cap_reply:
    mov byte [ag_step_tools],0
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+AGENT_RESP_CAP-4]
    lea rsi,[k_ar_step_limit]
    call http_buf_puts
    mov byte [rdi],0
    lea rax,[agent_tool_resp]
    sub rdi,rax
    mov r14,rdi
    jmp .inject_tr
.bad_tc_json:
    ; Log parse error visibly in TUI so malformed/unclosed tool_calls never vanish silently
    lea rdi,[ag_tool_name]
    lea r14,[rdi+60]
    lea rsi,[k_os_tc_parse]
    call http_buf_puts
    mov byte [rdi],0
    mov dword [ag_arg_name_len],0
    mov dword [ag_arg_key_len],0
    mov dword [ag_kv_cnt],0
    xor edi,edi
    lea rsi,[k_os_tc_bad_err]
    call ag_log_tool_ui
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+AGENT_RESP_CAP-4]
    lea rsi,[k_ar_bad_args]
    call http_buf_puts
    mov byte [rdi],0
    lea rax,[agent_tool_resp]
    sub rdi,rax
    mov r14,rdi

.inject_tr:
    ; Format <tool_response> tokens continuing directly in SAME KV cache!
    ; Clamp token budget to remaining ctx headroom so prefill never overflows ctx_max.
    mov r8,AGENT_TOK_CAP
    mov rax,[q35_hud_metrics+HM_CTX_MAX]
    test rax,rax
    jz .inj_cap_ok
    mov rcx,[q35_hud_metrics+HM_CTX_POS]
    sub rax,rcx
    jbe .inj_min_cap
    cmp rax,128
    jbe .inj_min_cap
    sub rax,64
    cmp rax,r8
    cmovb r8,rax
    jmp .inj_cap_ok
.inj_min_cap:
    mov r8,64
.inj_cap_ok:
    mov rdi,[agent_fam_ptr]
    lea rsi,[agent_tool_resp]
    mov rdx,r14
    lea rcx,[agent_tok_ids]
    movzx r9d,byte [agent_no_think]
    call chat_fam_emit_tool_resp
    mov [rsp+0],rax
    add [ag_tot_prompt_toks],rax
    jmp .step_lp

.no_room:
    ; A prompt or tool result that does not fit. The turn is incomplete in the KV
    ; cache, so the next one starts afresh.
    call llm_hal_reset
    call agent_hist_reset
    mov byte [agent_kv_started],0
    cmp dword [rsp+40],0
    jne .llp_no_ui
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_no_room]
    jmp .llp_say

.step_len_lim:
    mov edi,r13d
    call agent_hist_append_one
    call llm_hal_commit_last
    cmp byte [ag_coding_shown],0
    je .ll_no_cod
    mov byte [ag_coding_shown],0
    lea rdi,[k_os_coding_e]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.ll_no_cod:
    ; If we hit max_gen_per_step mid-<tool_call>, NEVER drop it silently!
    cmp byte [ag_tc_state],0
    je .len_lim_plain
    mov byte [ag_tc_state],0
    mov dword [ag_tag_len],0
    cmp byte [ag_tc_passthru],0
    je .ll_local_retry
    ; Caller tools hit max_tokens mid-<tool_call>: emit the captured partial block as
    ; text and finish with "length" instead of entering the appliance retry loop.
    mov rdi,[ag_tc_open_ptr]
    mov esi,[ag_tc_open_len]
    mov rdx,[ag_out_ctx]
    call [ag_out_cb]
    cmp eax,1
    jne .ll_tc_done
    lea r12,[agent_tc_buf]
    mov r13d,[agent_tc_len]
.ll_tc_lp:
    test r13d,r13d
    jz .ll_tc_done
    mov esi,128
    cmp r13d,esi
    cmovb esi,r13d
    mov rdi,r12
    add r12,rsi
    sub r13d,esi
    mov rdx,[ag_out_ctx]
    call [ag_out_cb]
    cmp eax,1
    je .ll_tc_lp
.ll_tc_done:
    mov dword [agent_tc_len],0
    jmp .len_lim_plain
.ll_local_retry:
    lea rdi,[ag_tool_name]
    lea r14,[rdi+60]
    lea rsi,[k_os_tc_parse]
    call http_buf_puts
    mov byte [rdi],0
    mov dword [ag_arg_name_len],0
    mov dword [ag_arg_key_len],0
    mov dword [ag_kv_cnt],0
    xor edi,edi
    lea rsi,[k_os_tc_trunc_err]
    call ag_log_tool_ui
    ; If KV still has headroom and tool steps remain, inject truncation feedback so model retries concisely!
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    add rax,512
    cmp rax,[q35_hud_metrics+HM_CTX_MAX]
    jae .len_lim_plain
    mov eax,[rsp+28]
    cmp eax,AGENT_MAX_TOOL_STEPS
    jae .step_cap_reply
    inc dword [rsp+28]
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+AGENT_RESP_CAP-4]
    lea rsi,[k_ar_tc_trunc]
    call http_buf_puts
    mov byte [rdi],0
    lea rax,[agent_tool_resp]
    sub rdi,rax
    mov r14,rdi
    jmp .inject_tr
.len_lim_plain:
    call ag_flush_tag
    ; If we hit max_toks while still inside <think>, close </think> in KV so next turn stays clean!
    cmp byte [ag_in_think],0
    je .llp_not_thk
    mov edi,[llm_info_cur+LLM_INFO_TOK_THINK_E]
    test edi,edi
    jz .llp_not_thk
    call agent_hist_append_one
    call llm_hal_commit_last
.llp_not_thk:
    cmp dword [rsp+40],0
    jne .llp_no_ui
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_len_lim]
.llp_say:
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.llp_no_ui:
    mov qword [ag_finish_reason],1
    mov byte [agent_need_im_end],1
    jmp .fin_all

.step_eos:
    ; If model emitted <|im_end|> while still inside <tool_call> (forgot </tool_call>),
    ; attempt to parse & execute agent_tc_buf instead of silently discarding the turn!
    cmp byte [ag_tc_state],0
    je .eos_plain
    mov byte [ag_tc_state],0
    mov dword [ag_tag_len],0
    cmp dword [agent_tc_len],0
    jne .handle_tool_nocommit
.eos_plain:
    call ag_flush_tag
    mov qword [ag_finish_reason],0
    mov byte [agent_need_im_end],1
    jmp .fin_all

.user_stop:
    ; The reply so far stays in the KV cache (minus the token just shown);
    ; the next turn closes it with the end-of-turn marker like a normal stop.
    call ag_flush_tag
    mov byte [ag_tc_state],0
    mov dword [ag_tag_len],0
    mov byte [agent_need_im_end],1
    mov qword [ag_finish_reason],3
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_stopped]
    call wm_chat_puts
    mov byte [ag_in_think],0
    mov edi,CTAG_TEXT
    call wm_chat_set_tag

.fin_all:
    cmp byte [ag_coding_shown],0
    je .fa_no_cod
    mov byte [ag_coding_shown],0
    lea rdi,[k_os_coding_e]
    call wm_chat_puts
.fa_no_cod:
    cmp byte [ag_in_think],0
    je .fa_no_thk
    mov byte [ag_in_think],0
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.fa_no_thk:
    ; Compute final tenths of tok/s from pure decode_step ticks & update HUD/sparklines!
    xor r14d,r14d
    mov rcx,[rsp+16]
    test rcx,rcx
    jz .upd_hud
    mov rax,[rsp+48]
    test rax,rax
    jz .upd_hud
    mov rdx,35795450
    mul rdx
    div rcx
    mov r14,rax
.upd_hud:
    mov [ag_final_tps10],r14
    mov rax,[ag_tot_comp_toks]
    add [q35_hud_metrics+HM_TOTAL_GEN],rax
    inc qword [q35_hud_metrics+HM_TURNS]
    mov dword [q35_hud_metrics+HM_INFERRING],0
    test r14,r14
    jz .hud_ref
    mov [q35_hud_metrics+HM_CUR_TPS10],r14
    cmp qword [rsp+48],4
    jb .hud_ref
    cmp r14,[q35_hud_metrics+HM_PEAK_TPS10]
    jbe .hud_ref
    mov [q35_hud_metrics+HM_PEAK_TPS10],r14
.hud_ref:
    mov edi,3
    call tui_hud_refresh

    add rsp,88
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Section 4: Local TUI Turn + Remote LAN HTTP OpenAI Endpoint
; ============================================================================

; agent_emit_sys_prompt(rdi=out_ids, rsi=rem_cap, edx=tools_en) -> rax=tokens_written
; Shared by agent_run_tui_turn and os/compaction.inc (compact_run).
agent_emit_sys_prompt:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                         ; out_ids
    mov r13,rsi                         ; rem_cap
    mov ebx,edx                         ; tools_en
    ; Build system prompt in agent_tool_resp scratch buffer (16 KiB)
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+AGENT_RESP_CAP-4]
    lea rsi,[k_q4_eff_off]
    movzx eax,byte [agent_effort]
    cmp al,1
    jne .sp_e2
    lea rsi,[k_q4_eff_low]
    jmp .sp_put_e
.sp_e2:
    cmp al,2
    jne .sp_e3
    lea rsi,[k_q4_eff_high]
    jmp .sp_put_e
.sp_e3:
    cmp al,3
    jne .sp_put_e
    lea rsi,[k_q4_eff_xhigh]
.sp_put_e:
    call http_buf_puts
    test ebx,ebx
    jz .sp_custom
    lea rsi,[k_agent_sys_prompt]
    call http_buf_puts
.sp_custom:
    cmp byte [agent_custom_sys],0
    je .sp_emit
    lea rax,[agent_tool_resp]
    cmp rdi,rax
    je .sp_c_put
    lea rsi,[k_os_sys_nl2]
    call http_buf_puts
.sp_c_put:
    lea rsi,[agent_custom_sys]
    call http_buf_puts
.sp_emit:
    mov byte [rdi],0
    lea rdx,[agent_tool_resp]
    mov rcx,rdi
    sub rcx,rdx
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_SYSTEM
    mov r8,r12
    mov r9,r13
    call chat_fam_emit_turn
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; agent_print_compact_status(edi=mode(1=summary,2=fallback), esi=is_auto)
agent_print_compact_status:
    push rbx
    push r12
    mov ebx,edi
    mov r12d,esi
    mov edi,CTAG_AMBER
    call wm_chat_set_tag
    lea rdi,[k_os_cmp_fb]
    cmp ebx,2
    je .hdr
    lea rdi,[k_os_cmp_done]
    test r12d,r12d
    jz .hdr
    lea rdi,[k_os_cmp_auto]
.hdr:
    call wm_chat_puts
    mov rdi,[compact_before_pos]
    call wm_chat_print_u64
    lea rdi,[k_os_cmp_arrow]
    call wm_chat_puts
    mov rdi,[compact_after_pos]
    call wm_chat_print_u64
    lea rdi,[k_os_slash]
    call wm_chat_puts
    mov rdi,[q35_hud_metrics+HM_CTX_MAX]
    call wm_chat_print_u64
    lea rdi,[k_os_cmp_tok]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    pop r12
    pop rbx
    ret

; agent_run_tui_turn(rdi=prompt_zstr, esi=max_toks, edx=tools_en)
agent_run_tui_turn:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; prompt_zstr
    mov r13d,esi                        ; max_toks
    mov r14d,edx                        ; tools_en

    ; Auto-compact before context overflows (replaces silent amnesia wipe)
    mov rdi,[q35_hud_metrics+HM_CTX_POS]
    mov rsi,[q35_hud_metrics+HM_CTX_MAX]
    call compact_should_auto
    test eax,eax
    jz .chk_hard_cap
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cmp_start]
    call wm_chat_puts
    xor edi,edi
    mov esi,r14d
    call compact_run
    test eax,eax
    jz .ctx_ok
    mov edi,eax
    mov esi,1
    call agent_print_compact_status
    jmp .ctx_ok
.chk_hard_cap:
    ; Hard safety ceiling when auto-compact is OFF: reset visibly rather than crash/hang
    mov rcx,[q35_hud_metrics+HM_CTX_MAX]
    test rcx,rcx
    jz .ctx_ok
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    add rax,256
    cmp rax,rcx
    jb .ctx_ok
    mov edi,CTAG_AMBER
    call wm_chat_set_tag
    lea rdi,[k_os_ctx_full]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    call llm_hal_reset
    call agent_hist_reset
    call compact_clear_tail
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
.ctx_ok:
    cmp byte [agent_kv_started],0
    jne .save_turn_meta
    call agent_hist_reset
.save_turn_meta:
    mov rdi,r12
    call agent_hist_begin_turn
    lea rbx,[agent_tok_ids]             ; cur out_ids
    mov r15,AGENT_TOK_CAP               ; rem cap

    ; If fresh KV -> emit System Prompt with native Qwen4 Reasoning effort line (+ OS tools when tools_en == 1)!
    cmp byte [agent_kv_started],0
    jne .cont_kv
    call llm_hal_reset                  ; an HTTP chat may have left its conversation
    mov byte [agent_kv_started],1
    mov byte [agent_need_im_end],0
    mov rdi,rbx
    mov rsi,r15
    mov edx,r14d
    call agent_emit_sys_prompt
    sub r15,rax
    shl rax,2
    add rbx,rax
    ; Post-prefix dynamic library catalog (after static system prompt so bm_prefix stays valid!)
    test r14d,r14d
    jz .emit_user
    push rbx
    push r15
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+AGENT_RESP_CAP-64]
    xor ebx,ebx
    xor r15d,r15d
.lib_cat_lp:
    cmp ebx,LIB_MAX_SLOTS
    jae .lib_cat_done
    push rdi
    mov edi,ebx
    call lib_meta_ptr
    pop rdi
    cmp byte [rax+LM_NAME],0
    je .lib_cat_nxt
    push rax
    test r15d,r15d
    jnz .lib_cat_sep
    lea rsi,[k_ag_libs_pre]
    call http_buf_puts
    jmp .lib_cat_nm
.lib_cat_sep:
    lea rsi,[k_ag_libs_sep]
    call http_buf_puts
.lib_cat_nm:
    pop rax
    push rax
    lea rsi,[rax+LM_NAME]
    call http_buf_puts
    pop rax
    cmp byte [rax+LM_DESC],0
    je .lib_cat_inc
    push rax
    lea rsi,[k_ag_libs_lp]
    call http_buf_puts
    pop rax
    lea rsi,[rax+LM_DESC]
    call http_buf_puts
    lea rsi,[k_ag_libs_rp]
    call http_buf_puts
.lib_cat_inc:
    inc r15d
.lib_cat_nxt:
    inc ebx
    jmp .lib_cat_lp
.lib_cat_done:
    test r15d,r15d
    jz .lib_cat_none
    lea rsi,[k_ag_libs_end]
    call http_buf_puts
    mov rsi,r12
    call http_buf_puts
    mov byte [rdi],0
    mov rcx,rdi
    lea rdx,[agent_tool_resp]
    sub rcx,rdx
    pop r15
    pop rbx
    mov r14d,1                          ; restore tools_en = 1
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_USER
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax
    jmp .after_user
.lib_cat_none:
    pop r15
    pop rbx
    mov r14d,1
    jmp .emit_user

.cont_kv:
    ; Close previous assistant turn if needed (<|im_end|>\n)
    cmp byte [agent_need_im_end],0
    je .emit_user
    mov rdi,[agent_fam_ptr]
    mov rsi,rbx
    mov rdx,r15
    call chat_fam_emit_turn_close
    sub r15,rax
    shl rax,2
    add rbx,rax
    mov byte [agent_need_im_end],0

.emit_user:
    ; Check if a vision image is queued for this turn!
    cmp dword [agent_vis_pending_toks],0
    jne .emit_user_vision

    ; Emit text-only user message turn
    mov rdi,r12
    call ag_zlen
    mov rcx,rax
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_USER
    mov rdx,r12
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax
    jmp .after_user

.emit_user_vision:
    ; Multimodal user turn:
    ;   1. Append user turn open header to agent_tok_ids and prefill everything so far
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_USER
    mov rdx,rbx
    mov rcx,r15
    call chat_fam_emit_turn_open
    sub r15,rax
    shl rax,2
    add rbx,rax
    lea rdi,[agent_tok_ids]
    mov rsi,rbx
    sub rsi,rdi
    shr rsi,2
    test rsi,rsi
    jz .vis_open_tok
    call llm_hal_prefill
.vis_open_tok:
    ;   2. Optional <start_of_image> / <|vision_start|> special token
    mov eax,[llm_info_cur+LLM_INFO_TOK_VIS_S]
    test eax,eax
    jz .vis_do_embeds
    mov [agent_vis_tok_tmp],eax
    lea rdi,[agent_vis_tok_tmp]
    mov esi,1
    call llm_hal_prefill
.vis_do_embeds:
    ;   3. Prefill precomputed GPU vision embeddings!
    mov rdi,[agent_vis_pending_va]
    mov esi,[agent_vis_pending_toks]
    call llm_hal_prefill_embeds
    ;   4. Optional <end_of_image> / <|vision_end|> special token
    mov eax,[llm_info_cur+LLM_INFO_TOK_VIS_E]
    test eax,eax
    jz .vis_after_emb
    mov [agent_vis_tok_tmp],eax
    lea rdi,[agent_vis_tok_tmp]
    mov esi,1
    call llm_hal_prefill
.vis_after_emb:
    ; Consume pending image & mark history overflow (cannot text-replay vision embeddings)
    mov dword [agent_vis_pending_toks],0
    mov qword [agent_vis_pending_va],0
    mov byte [agent_hist_overflow],1
    ;   5. Reset agent_tok_ids cursor and emit user text body + turn close!
    lea rbx,[agent_tok_ids]
    mov r15d,32768
    mov rdi,r12
    call ag_zlen
    mov rcx,rax
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_USER
    mov rdx,r12
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn_body_close
    sub r15,rax
    shl rax,2
    add rbx,rax

.after_user:
    ; Open assistant turn
    mov rdi,[agent_fam_ptr]
    movzx esi,byte [agent_no_think]
    mov rdx,rbx
    mov rcx,r15
    call chat_fam_emit_asst_open
    shl rax,2
    add rbx,rax

    lea rax,[agent_tok_ids]
    sub rbx,rax
    shr rbx,2                           ; total tokens to prefill
    test rbx,rbx
    jz .done

    ; Print dynamic model prefix "<ShortName>> " in accent color
    mov edi,CTAG_AI
    call wm_chat_set_tag
    mov rdi,[llm_info_cur+LLM_INFO_SHORT_PTR]
    test rdi,rdi
    jnz .have_sh
    lea rdi,[k_wm_def_model]
.have_sh:
    call wm_chat_puts
    lea rdi,[k_os_gt_sp]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag

    ; Run prefill + decode + multi-step tool loop!
    mov dword [agent_last_reply_len],0
    mov rdi,r12
    call compact_tail_begin_turn
    mov rdi,rbx
    mov esi,r13d
    lea rdx,[agent_tui_out_cb]
    xor ecx,ecx
    mov r8d,r14d
    xor r9d,r9d                         ; is_http = 0
    call agent_run_steps
    call compact_tail_finish_turn

    call wm_chat_nl
    ; Print compact amber stats: [XX tok | XXX.X tok/s | ttft YYY ms | ctx=ZZZ/65536]
    mov edi,CTAG_AMBER
    call wm_chat_set_tag
    lea rdi,[k_os_stat0]
    call wm_chat_puts
    mov rdi,[ag_tot_comp_toks]
    call wm_chat_print_u64
    lea rdi,[k_os_stat1]
    call wm_chat_puts
    mov rax,[ag_final_tps10]
    xor edx,edx
    mov ecx,10
    div rcx
    push rdx
    mov rdi,rax
    call wm_chat_print_u64
    mov al,'.'
    call wm_chat_emit
    pop rdi
    call wm_chat_print_u64
    lea rdi,[k_os_stat_ttft]
    call wm_chat_puts
    mov rdi,[ag_ttft_ms]
    call wm_chat_print_u64
    lea rdi,[k_os_stat2]
    call wm_chat_puts
    mov rdi,[q35_hud_metrics+HM_CTX_POS]
    call wm_chat_print_u64
    lea rdi,[k_os_slash]
    call wm_chat_puts
    mov rdi,[q35_hud_metrics+HM_CTX_MAX]
    call wm_chat_print_u64
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; agent_http_generate(rdi=req_ptr, rsi=out_stats_ptr) -> eax = 1
; A local opt-in and the absence of a caller system message permit HTTP tools.
; ----------------------------------------------------------------------------
agent_http_generate:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov [rsp+0],rdi                     ; req_ptr
    mov [rsp+8],rsi                     ; out_stats_ptr
    call http_apply_sampling
    movzx edi,byte [http_req_json]
    test edi,edi
    jz .no_json
    call llm_hal_set_json               ; the reply can only be one JSON object
.no_json:

    ; Fresh KV state for stateless HTTP request; mark TUI KV reset needed next turn
    call llm_hal_reset
    call compact_clear_tail
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0

    mov rax,[rsp+0]
    mov r12,[rax+HREQ_MSGS_PTR]
    mov r13,[rax+HREQ_MSG_COUNT]
    lea rbx,[agent_tok_ids]
    mov r15,AGENT_TOK_CAP

    ; Check if caller already supplied a role=system (0) message
    xor r14d,r14d                       ; has_sys = 0
    xor ecx,ecx
.chk_sys:
    cmp rcx,r13
    jae .chk_sys_done
    imul rax,rcx,24
    cmp qword [r12+rax],0
    jne .cs_nxt
    mov r14d,1
    jmp .chk_sys_done
.cs_nxt:
    inc rcx
    jmp .chk_sys
.chk_sys_done:
    mov edi,r14d
    call http_tools_allowed
    mov [rsp+16],eax                    ; shared prompt and execution decision
    test eax,eax
    jz .enc_msgs
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_SYSTEM
    lea rdx,[k_agent_sys_prompt]
    mov rcx,K_AGENT_SYS_PROMPT_LEN
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax

.enc_msgs:
    xor ebp,ebp                         ; msg idx
.msg_lp:
    cmp rbp,r13
    jae .enc_open
    imul rax,rbp,24
    mov esi,[r12+rax+0]                 ; role
    mov rdx,[r12+rax+8]                 ; text_ptr
    mov rcx,[r12+rax+16]                ; text_len
    mov rdi,[agent_fam_ptr]
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax
    inc rbp
    jmp .msg_lp

.enc_open:
    mov rdi,[agent_fam_ptr]
    movzx esi,byte [agent_no_think]
    or sil,[http_req_json]              ; JSON mode: straight to the answer, no <think> block
    mov rdx,rbx
    mov rcx,r15
    call chat_fam_emit_asst_open
    shl rax,2
    add rbx,rax

    lea rax,[agent_tok_ids]
    sub rbx,rax
    shr rbx,2                           ; prompt token count

    mov rax,[rsp+0]                     ; req_ptr
    mov rdi,rbx
    mov rsi,[rax+HREQ_MAX_TOKENS]
    mov rdx,[rax+HREQ_STREAM_CB]
    mov rcx,[rax+HREQ_CB_CTX]
    mov r8d,[rsp+16]
    ; Tools the caller defined: watch for the call like for an OS tool, but hand it back
    movzx eax,byte [http_req_tools]
    mov [ag_tc_passthru],al
    or r8d,eax
    mov r9d,1                           ; is_http = 1
    call agent_run_steps
    cmp byte [http_req_json],0
    je .json_off
    xor edi,edi
    call llm_hal_set_json
.json_off:
    call http_restore_sampling
    mov byte [ag_tc_passthru],0

    ; Populate HTTP out_stats
    mov rbx,[rsp+8]
    test rbx,rbx
    jz .ret
    mov rax,[ag_tot_prompt_toks]
    mov [rbx+HSTAT_PROMPT_TOKS],rax
    mov rax,[ag_tot_comp_toks]
    mov [rbx+HSTAT_COMP_TOKS],rax
    mov rax,[ag_final_tps10]
    mov [rbx+HSTAT_TPS10],rax
    mov rax,[ag_finish_reason]
    mov [rbx+HSTAT_FINISH],rax
.ret:
    mov eax,1
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Section 5: Model-Agnostic Bare-Metal OS Main Entry (os_main_run)
; ============================================================================
os_main_run:
    push rbx
    push r12

    ; 1. Query dynamic GGUF metadata & select model family adapter!
    call llm_hal_refresh_info
    mov rdi,[llm_info_cur+LLM_INFO_ARCH_PTR]
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    mov edx,[llm_info_cur+LLM_INFO_FAMILY_ID]
    call chat_fam_select
    mov [agent_fam_ptr],rax

    mov byte [agent_effort],1           ; Default: reasoning ON at effort=low (/effort off|low|high|xhigh)
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    mov byte [agent_tools_on],1
    mov byte [agent_http_tools],0
    mov dword [agent_temp_milli],AGENT_DEFAULT_TEMP
    mov dword [agent_top_p_milli],AGENT_DEFAULT_TOP_P
    mov dword [agent_top_k],AGENT_DEFAULT_TOP_K
    mov dword [agent_rp_milli],AGENT_DEFAULT_RP
    call agent_apply_temp
    call compact_init
%ifdef USB_MSC
    call chat_store_init
%endif
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0

    ; 2. Boot Split-Pane Window Manager (Theme + RAM-FS + starter "sysmon" + HUD)!
    call wm_init

    ; 3. Register model-agnostic OpenAI HTTP/SSE handler & refresh LAN ARP!
    lea rdi,[agent_http_generate]
    call http_register_engine
    call net_arp_announce

    ; 4. Print dynamic OS startup banner in Left Chat Pane
    mov edi,CTAG_LIME
    call wm_chat_set_tag
    lea rdi,[k_os_ban0]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rdi,rdi
    jnz .ban_m
    lea rdi,[k_wm_def_model]
.ban_m:
    call wm_chat_puts
    lea rdi,[k_os_ban1]
    call wm_chat_puts
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_ban2]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    call wm_chat_nl

    ; 5. Quick 1-prompt boot smoke test (raw mode + effort=off so boot is instant, then reset KV
    ;    and restore default effort=low for interactive session!)
    mov edi,CTAG_YOU
    call wm_chat_set_tag
    lea rdi,[k_os_you]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    lea rdi,[k_os_smoke]
    call wm_chat_puts
    call wm_chat_nl
    mov byte [agent_effort],0
    mov byte [agent_no_think],1
    lea rdi,[k_os_smoke]
    mov esi,96
    xor edx,edx                         ; tools_en = 0 for fast boot smoke test
    call agent_run_tui_turn
    call llm_hal_reset
    call compact_clear_tail
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    mov byte [agent_custom_sys],0
    mov dword [agent_last_reply_len],0
    mov byte [agent_effort],1
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    call wm_draw_chat_mode_chip

    ; 6. Interactive Split-Pane OS Event Loop!
.os_lp:
    mov edi,CTAG_YOU
    call wm_chat_set_tag
    lea rdi,[k_os_you]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag

    lea rdi,[agent_input_buf]
    mov esi,1020
    call wm_read_chat_line
    test rax,rax
    jz .os_lp

    cmp byte [agent_input_buf],'/'
    jne .run_prompt

    ; Slash commands
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_reset]
    call tc_streq
    test eax,eax
    jz .chk_clear
    ; Full factory reset: KV, theme, all RAM-FS apps & Web UI, effort/tools, HUD, chat!
    call llm_hal_reset
    call agent_hist_reset
    call compact_init
%ifdef USB_MSC
    call chat_store_init
%endif
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    mov byte [agent_custom_sys],0
    mov dword [agent_last_reply_len],0
    mov byte [agent_effort],1
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    mov byte [agent_tools_on],1
    mov byte [agent_http_tools],0
    mov dword [agent_temp_milli],AGENT_DEFAULT_TEMP
    mov dword [agent_top_p_milli],AGENT_DEFAULT_TOP_P
    mov dword [agent_top_k],AGENT_DEFAULT_TOP_K
    mov dword [agent_rp_milli],AGENT_DEFAULT_RP
    call agent_apply_temp
    call os_theme_init
    call app_fs_init
    mov byte [wm_right_mode],WM_MODE_HUD
    mov byte [wm_focus],WM_FOCUS_CHAT
    mov dword [wm_apps_sel],0
    call wm_clear_chat
    call wm_redraw_all
    mov edi,1
    call tui_hud_refresh
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_reset_msg]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.chk_clear:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_clear]
    call tc_streq
    test eax,eax
    jz .chk_compact
    call llm_hal_reset
    call agent_hist_reset
    call compact_clear_tail
    mov dword [agent_last_reply_len],0
    mov dword [agent_vis_pending_toks],0
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    call wm_clear_chat
    jmp .os_lp

.chk_compact:
    lea rdi,[agent_input_buf]
    call compact_parse_cmd
    test eax,eax
    jz .chk_checkpoint
    cmp eax,2
    je .cmp_auto_show
    cmp eax,3
    je .cmp_auto_on
    cmp eax,4
    je .cmp_auto_off
    cmp eax,5
    je .cmp_auto_usage
    ; action == 1: manual /compact [optional focus]
    push rdx
    push rcx
    cmp byte [agent_kv_started],0
    je .cmp_none_pop
    cmp qword [q35_hud_metrics+HM_CTX_POS],0
    je .cmp_none_pop
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cmp_start]
    call wm_chat_puts
    pop rcx
    pop rdx
    xor edi,edi
    test rdx,rdx
    jz .cmp_go
    test ecx,ecx
    jz .cmp_go
    mov byte [rdx+rcx],0                ; safe: inside agent_input_buf
    mov rdi,rdx
.cmp_go:
    movzx esi,byte [agent_tools_on]
    call compact_run
    test eax,eax
    jz .cmp_none
    mov edi,eax
    xor esi,esi                         ; manual
    call agent_print_compact_status
    jmp .os_lp
.cmp_none_pop:
    add rsp,16
.cmp_none:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cmp_none]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp
.cmp_auto_on:
    mov byte [compact_auto_en],1
    jmp .cmp_auto_show
.cmp_auto_off:
    mov byte [compact_auto_en],0
.cmp_auto_show:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cmp_a_on]
    cmp byte [compact_auto_en],0
    jne .cmp_ap
    lea rdi,[k_os_cmp_a_off]
.cmp_ap:
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp
.cmp_auto_usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cmp_a_use]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.chk_checkpoint:
%ifdef USB_MSC
    lea rdi,[agent_input_buf]
    call chat_store_parse_cmd           ; eax=CHAT_CMD_*, rdx=arg_ptr, ecx=arg_len
    test eax,eax
    jz .chk_think
    mov r12,rdx                         ; arg_ptr
    mov r13d,ecx                        ; arg_len
    cmp eax,CHAT_CMD_LIST
    je .cp_list
    cmp eax,CHAT_CMD_SAVE_ON
    je .cp_save_on
    cmp eax,CHAT_CMD_SAVE_OFF
    je .cp_save_off
    cmp eax,CHAT_CMD_SAVE
    je .cp_save_name
    cmp eax,CHAT_CMD_LOAD
    je .cp_load_name
    cmp eax,CHAT_CMD_DELETE
    je .cp_del_name
    cmp eax,CHAT_CMD_TRANSCRIPT
    je .cp_tr_save
    cmp eax,CHAT_CMD_TR_USAGE
    je .cp_tr_usage
    ; CHAT_CMD_USAGE
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cp_usage]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.cp_tr_usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_tr_usage]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.cp_save_on:
    mov byte [chat_save_auto],1
    jmp .cp_show_auto
.cp_save_off:
    mov byte [chat_save_auto],0
.cp_show_auto:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cp_auto_on]
    cmp byte [chat_save_auto],0
    jne .cp_sa_put
    lea rdi,[k_os_cp_auto_off]
.cp_sa_put:
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.cp_list:
    lea rdi,[chat_store_ents]
    mov ecx,CHAT_LIST_MAX
    call chat_store_list                ; eax=rc, edx=count
    test eax,eax
    jnz .cp_err_eax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    test edx,edx
    jnz .cp_list_have
    lea rdi,[k_os_cp_empty]
    call wm_chat_puts
    jmp .cp_show_auto
.cp_list_have:
    mov r14d,edx                        ; count
    lea rdi,[k_os_cp_hdr]
    call wm_chat_puts
    lea rbx,[chat_store_ents]
    xor r15d,r15d
.cp_list_lp:
    cmp r15d,r14d
    jae .cp_show_auto
    lea rdi,[rbx+CHAT_ENT_NAME]
    call wm_chat_puts
    lea rdi,[k_os_cp_sp2]
    call wm_chat_puts
    mov edi,[rbx+CHAT_ENT_STAMP]
    lea rsi,[chat_store_date_buf]
    call chat_store_fmt_date
    lea rdi,[chat_store_date_buf]
    call wm_chat_puts
    lea rdi,[k_os_cp_sp2]
    call wm_chat_puts
    mov eax,[rbx+CHAT_ENT_SIZE]
    call wm_chat_print_u64
    lea rdi,[k_os_cp_b]
    call wm_chat_puts
    lea rdi,[k_ar_cl_chk]
    cmp byte [rbx+CHAT_ENT_KIND],CHAT_KIND_TXT
    jne .cp_lk
    lea rdi,[k_ar_cl_txt]
.cp_lk:
    call wm_chat_puts
    lea rdi,[k_os_cp_rb]
    call wm_chat_puts
    lea rdi,[rbx+CHAT_ENT_PREV]
    call wm_chat_puts
    call wm_chat_nl
    add rbx,CHAT_ENT_SZ
    inc r15d
    jmp .cp_list_lp

.cp_save_name:
    ; If KV has conversation and no checkpoint has been compacted yet, compact first
    cmp dword [compact_build_len],0
    jne .cp_save_do
    cmp byte [agent_kv_started],0
    je .cp_save_empty
    cmp qword [q35_hud_metrics+HM_CTX_POS],0
    je .cp_save_empty
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cmp_start]
    call wm_chat_puts
    xor edi,edi
    movzx esi,byte [agent_tools_on]
    call compact_run
    test eax,eax
    jz .cp_save_empty
    mov edi,eax
    xor esi,esi
    call agent_print_compact_status
.cp_save_do:
    mov rsi,r12
    mov ecx,r13d
    lea rdx,[compact_build_buf]
    mov r8d,[compact_build_len]
    call chat_store_save_chk
    test eax,eax
    jnz .cp_err_eax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cp_saved_0]
    call wm_chat_puts
    mov rdi,r12
    mov esi,r13d
    call wm_chat_putn
    lea rdi,[k_os_cp_saved_1]
    call wm_chat_puts
    lea rdi,[chat_store_fname]
    call wm_chat_puts
    lea rdi,[k_os_cp_saved_2]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp
.cp_save_empty:
    mov eax,CHAT_E_EMPTY
    jmp .cp_err_eax

.cp_load_name:
    mov rsi,r12
    mov ecx,r13d
    lea rdi,[compact_build_buf]
    mov edx,COMPACT_BUILD_CAP
    call chat_store_load_chk            ; eax=rc, edx=body_len
    test eax,eax
    jnz .cp_err_eax
    lea rdi,[compact_build_buf]
    mov esi,edx
    movzx edx,byte [agent_tools_on]
    call compact_restore_checkpoint
    test eax,eax
    jz .cp_save_empty
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cp_load_0]
    call wm_chat_puts
    mov rdi,r12
    mov esi,r13d
    call wm_chat_putn
    lea rdi,[k_os_cp_load_1]
    call wm_chat_puts
    mov rax,[compact_after_pos]
    call wm_chat_print_u64
    lea rdi,[k_os_cp_load_2]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.cp_del_name:
    mov rsi,r12
    mov ecx,r13d
    call chat_store_delete
    test eax,eax
    jnz .cp_err_eax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cp_del_0]
    call wm_chat_puts
    mov rdi,r12
    mov esi,r13d
    call wm_chat_putn
    lea rdi,[k_os_cp_del_1]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.cp_tr_save:
    lea rdi,[http_resp_buf]
    mov esi,65536
    call chat_store_extract_log         ; eax=len
    test eax,eax
    jz .cp_save_empty
    mov rsi,r12
    mov ecx,r13d
    lea rdx,[http_resp_buf]
    mov r8d,eax
    call chat_store_save_txt
    test eax,eax
    jnz .cp_err_eax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cp_tr_0]
    call wm_chat_puts
    mov rdi,r12
    mov esi,r13d
    call wm_chat_putn
    lea rdi,[k_os_cp_saved_1]
    call wm_chat_puts
    lea rdi,[chat_store_fname]
    call wm_chat_puts
    lea rdi,[k_os_cp_saved_2]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.cp_err_eax:
    push rax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_cp_err]
    call wm_chat_puts
    pop rax
    call chat_store_err_text
    mov rdi,rsi
    call wm_chat_puts
    lea rdi,[k_os_cp_saved_2]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp
%endif

.chk_think:
    ; Check "/effort [off|low|high|xhigh]" first!
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_effort]
    mov ecx,7
    call http_istarts
    test eax,eax
    jz .chk_think_cmd
    mov al,[agent_input_buf+7]
    test al,al
    jz .eff_usage
    cmp al,' '
    jne .chk_think_cmd
    lea rbx,[agent_input_buf+8]
.eff_skip_sp:
    cmp byte [rbx],' '
    jne .eff_parse
    inc rbx
    jmp .eff_skip_sp
.eff_parse:
    mov rdi,rbx
    lea rsi,[k_os_eff_k_off]
    call tc_streq
    test eax,eax
    jnz .set_eff_off
    mov rdi,rbx
    lea rsi,[k_os_eff_k_low]
    call tc_streq
    test eax,eax
    jnz .set_eff_low
    mov rdi,rbx
    lea rsi,[k_os_eff_k_high]
    call tc_streq
    test eax,eax
    jnz .set_eff_high
    mov rdi,rbx
    lea rsi,[k_os_eff_k_xhigh]
    call tc_streq
    test eax,eax
    jnz .set_eff_xhigh
.eff_usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_eff_usage]
    call wm_chat_puts
    jmp .os_lp
.set_eff_off:
    mov byte [agent_effort],0
    mov byte [agent_no_think],1
    mov dword [q35_hud_metrics+HM_THINK_ON],0
    lea rbx,[k_os_eff_off]
    jmp .eff_apply
.set_eff_low:
    mov byte [agent_effort],1
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    lea rbx,[k_os_eff_low]
    jmp .eff_apply
.set_eff_high:
    mov byte [agent_effort],2
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    lea rbx,[k_os_eff_high]
    jmp .eff_apply
.set_eff_xhigh:
    mov byte [agent_effort],3
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    lea rbx,[k_os_eff_xhigh]
.eff_apply:
    ; Keep live KV conversation intact when toggling /effort or /think!
    ; (<think> vs <think></think> applies immediately on the next turn; /clear starts fresh.)
    call wm_draw_chat_mode_chip
    xor edi,edi
    call tui_hud_refresh
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    mov rdi,rbx
    call wm_chat_puts
    jmp .os_lp

.chk_think_cmd:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_think]
    call tc_streq
    test eax,eax
    jz .chk_tools
    cmp byte [agent_effort],0
    jne .thk_to_off
    mov byte [agent_effort],1
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    lea rbx,[k_os_thk_on]
    jmp .eff_apply
.thk_to_off:
    mov byte [agent_effort],0
    mov byte [agent_no_think],1
    mov dword [q35_hud_metrics+HM_THINK_ON],0
    lea rbx,[k_os_thk_off]
    jmp .eff_apply

.chk_tools:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_http_on]
    call tc_streq
    test eax,eax
    jnz .set_http_on
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_http_off]
    call tc_streq
    test eax,eax
    jz .local_tools
    mov byte [agent_http_tools],0
    lea rdi,[k_os_http_off]
    jmp .http_changed
.set_http_on:
    mov byte [agent_http_tools],1
    lea rdi,[k_os_http_on]
.http_changed:
    call wm_chat_puts
    call wm_chat_nl
    jmp .os_lp
.local_tools:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_tools]
    call tc_streq
    test eax,eax
    jz .chk_apps
    xor byte [agent_tools_on],1
    call llm_hal_reset
    call compact_clear_tail
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    xor edi,edi
    call tui_hud_refresh
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_tls_on]
    cmp byte [agent_tools_on],0
    jne .tlp
    lea rdi,[k_os_tls_off]
.tlp:
    call wm_chat_puts
    jmp .os_lp

.chk_apps:
    ; "/temp [T]": sampling temperature 0..2 (0 = greedy), shown with no argument
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_temp]
    mov ecx,5
    call http_istarts
    test eax,eax
    jz .chk_apps_cmd
    lea rbx,[agent_input_buf+5]
    mov al,[rbx]
    test al,al
    jz .temp_show
    cmp al,' '
    jne .chk_apps_cmd
.temp_sp:
    inc rbx
    cmp byte [rbx],' '
    je .temp_sp
    cmp byte [rbx],0
    je .temp_show
    ; parse D[.DDD] -> thousandths in r8d
    xor r8d,r8d
    xor ecx,ecx                         ; integer digits seen
.temp_int:
    movzx eax,byte [rbx]
    sub eax,'0'
    cmp eax,9
    ja .temp_int_end
    imul r8d,r8d,10
    add r8d,eax
    inc ecx
    inc rbx
    cmp r8d,100
    ja .temp_usage
    jmp .temp_int
.temp_int_end:
    imul r8d,r8d,1000
    mov r9d,100                         ; place value of the next fraction digit
    cmp byte [rbx],'.'
    jne .temp_end
    inc rbx
.temp_frac:
    movzx eax,byte [rbx]
    sub eax,'0'
    cmp eax,9
    ja .temp_end
    inc ecx
    imul eax,r9d
    add r8d,eax
    mov eax,r9d
    xor edx,edx
    mov r10d,10
    div r10d
    mov r9d,eax
    inc rbx
    jmp .temp_frac
.temp_end:
    test ecx,ecx
    jz .temp_usage
.temp_trail:
    cmp byte [rbx],' '
    jne .temp_chk
    inc rbx
    jmp .temp_trail
.temp_chk:
    cmp byte [rbx],0
    jne .temp_usage
    cmp r8d,2000
    ja .temp_usage
    mov [agent_temp_milli],r8d
    call agent_apply_temp
.temp_show:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_temp_0]
    call wm_chat_puts
    mov eax,[agent_temp_milli]
    xor edx,edx
    mov ecx,1000
    div ecx
    push rdx
    mov edi,eax
    call wm_chat_print_u64
    lea rdi,[k_os_dot]
    call wm_chat_puts
    pop rax                             ; thousandths 0..999 -> ".DDD"
    mov ecx,10
    xor edx,edx
    div ecx
    add dl,'0'
    mov [wm_str_buf+2],dl
    xor edx,edx
    div ecx
    add dl,'0'
    mov [wm_str_buf+1],dl
    add al,'0'
    mov [wm_str_buf+0],al
    mov byte [wm_str_buf+3],0
    lea rdi,[wm_str_buf]
    call wm_chat_puts
    lea rdi,[k_os_temp_1]
    cmp dword [agent_temp_milli],0
    jne .temp_tail
    lea rdi,[k_os_temp_greedy]
.temp_tail:
    call wm_chat_puts
    jmp .os_lp
.temp_usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_temp_usage]
    call wm_chat_puts
    jmp .os_lp

.chk_apps_cmd:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_apps]
    call tc_streq
    test eax,eax
    jz .chk_hud
    mov byte [wm_right_mode],WM_MODE_APPS
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .os_lp

.chk_hud:
    ; "/font [small|medium|large]": chat font size (redraws the chat history)
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_font]
    mov ecx,5
    call http_istarts
    test eax,eax
    jz .chk_hud_cmd
    mov al,[agent_input_buf+5]
    test al,al
    jz .font_usage
    cmp al,' '
    jne .chk_hud_cmd
    lea rbx,[agent_input_buf+6]
.font_skip_sp:
    cmp byte [rbx],' '
    jne .font_parse
    inc rbx
    jmp .font_skip_sp
.font_parse:
    xor r8d,r8d                         ; CHAT_FONT_SMALL
    mov rdi,rbx
    lea rsi,[k_os_font_small]
    call tc_streq
    test eax,eax
    jnz .font_set
    mov r8d,CHAT_FONT_MEDIUM
    mov rdi,rbx
    lea rsi,[k_os_font_medium]
    call tc_streq
    test eax,eax
    jnz .font_set
    mov r8d,CHAT_FONT_LARGE
    mov rdi,rbx
    lea rsi,[k_os_font_large]
    call tc_streq
    test eax,eax
    jnz .font_set
.font_usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_font_usage]
    call wm_chat_puts
    jmp .os_lp
.font_set:
    mov [chat_font],r8b
    call wm_redraw_all                  ; replays the chat history at the new size
    jmp .os_lp

.chk_hud_cmd:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_hud]
    call tc_streq
    test eax,eax
    jz .chk_focus
    mov byte [wm_right_mode],WM_MODE_HUD
    mov byte [wm_focus],WM_FOCUS_CHAT
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .os_lp

.chk_focus:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_focus]
    call tc_streq
    test eax,eax
    jz .chk_stats
    call wm_toggle_focus
    jmp .os_lp

.chk_stats:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_stats]
    call tc_streq
    test eax,eax
    jz .chk_net
    call llm_hal_refresh_info
    mov edi,CTAG_AMBER
    call wm_chat_set_tag
    lea rdi,[k_os_st_0]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_NAME_PTR]
    call wm_chat_puts
    lea rdi,[k_os_st_1]
    call wm_chat_puts
    mov rdi,[agent_fam_ptr]
    mov esi,CF_NAME_OFF
    call chat_fam_str
    mov rdi,rax
    call wm_chat_puts
    lea rdi,[k_os_st_2]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_CTX_POS]
    call wm_chat_print_u64
    lea rdi,[k_os_slash]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_CTX_MAX]
    call wm_chat_print_u64
    lea rdi,[k_os_st_3]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_N_LAYERS]
    call wm_chat_print_u64
    lea rdi,[k_os_st_4]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_N_EXPERTS]
    call wm_chat_print_u64
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    jmp .os_lp

.chk_net:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_net]
    call tc_streq
    test eax,eax
    jz .chk_help
    mov edi,CTAG_TEAL
    call wm_chat_set_tag
    call net_print_status
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.chk_help:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_help]
    call tc_streq
    test eax,eax
    jz .chk_shell
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_help]
    call wm_chat_puts
    jmp .os_lp

.chk_shell:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_shell]
    call tc_streq
    test eax,eax
    jz .chk_reboot
    jmp .os_exit

.chk_reboot:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_savelog]
    call tc_streq
    test eax,eax
    jz .chk_reboot_cmd
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_savelog_0]
    call wm_chat_puts
    mov qword [bmlog_status],-1         ; stays -1 if the flush was skipped
    call bmlog_flush
    lea rdi,[k_os_savelog_ok]
    cmp qword [bmlog_status],0
    je .savelog_msg
    lea rdi,[k_os_savelog_bad]
.savelog_msg:
    call wm_chat_puts
    jmp .os_lp

.chk_reboot_cmd:
%ifdef USB_MSC
    ; Hidden local /screenshot command: incremental BMP capture to /SHOTS/SHOTdddd.BMP
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_screenshot]
    call tc_streq
    test eax,eax
    jz .chk_rename_cmd
    call shot_save_next
    push rax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    pop rax
    test eax,eax
    jnz .shot_cmd_err
    lea rdi,[k_os_shot_ok_pre]
    call wm_chat_puts
    lea rdi,[shot_store_fname]
    call wm_chat_puts
    lea rdi,[k_os_shot_ok_suf]
    call wm_chat_puts
    jmp .os_lp
.shot_cmd_err:
    push rax
    lea rdi,[k_os_shot_err_pre]
    call wm_chat_puts
    pop rax
    call shot_err_text
    mov rdi,rsi
    call wm_chat_puts
    lea rdi,[k_os_shot_ok_suf]
    call wm_chat_puts
    jmp .os_lp
.chk_rename_cmd:
    ; "/rename old > new": the app, the doc and their saved files under another name
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_rename]
    mov ecx,8                           ; with the space
    call http_istarts
    test eax,eax
    jz .chk_delete_cmd
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rbx,[agent_input_buf+8]
.ren_sp:                                ; the old name: from the first character that is no space
    cmp byte [rbx],' '
    jne .ren_old
    inc rbx
    jmp .ren_sp
.ren_old:
    xor ecx,ecx                         ; to the '>'
.ren_gt:
    mov al,[rbx+rcx]
    test al,al
    jz .ren_usage
    cmp al,'>'
    je .ren_new
    inc ecx
    jmp .ren_gt
.ren_new:
    lea rdi,[rbx+rcx+1]                 ; the new name: after the '>' and the spaces,
.ren_new_sp:
    cmp byte [rdi],' '
    jne .ren_old_trim
    inc rdi
    jmp .ren_new_sp
.ren_old_trim:                          ; the old one without the spaces before the '>'
    test ecx,ecx
    jz .ren_usage
    cmp byte [rbx+rcx-1],' '
    jne .ren_new_len
    dec ecx
    jmp .ren_old_trim
.ren_new_len:
    xor edx,edx                         ; to the end of the line, without the spaces there
.ren_new_end:
    cmp byte [rdi+rdx],0
    je .ren_new_trim
    inc edx
    jmp .ren_new_end
.ren_new_trim:
    test edx,edx
    jz .ren_usage
    cmp byte [rdi+rdx-1],' '
    jne .ren_go
    dec edx
    jmp .ren_new_trim
.ren_go:
    mov rsi,rbx
    call app_store_rename
    test eax,eax
    jnz .ren_fail
    lea rdi,[k_os_ren_ok]
    call wm_chat_puts
    jmp .del_nl
.ren_fail:
    push rax
    lea rdi,[k_os_ren_fail]
    call wm_chat_puts
    pop rax
    lea rdi,[k_os_unl_none]
    cmp eax,FAT_E_NOTFOUND
    je .ren_why
    call app_store_err_text
    mov rdi,rsi
.ren_why:
    call wm_chat_puts
    jmp .del_nl
.ren_usage:
    lea rdi,[k_os_ren_usage]
    call wm_chat_puts
    jmp .del_nl
.chk_delete_cmd:
%endif
    ; "/delete name": the app, the doc and the saved files of that name
    mov byte [os_cmd_unload],0
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_delete]
    mov ecx,7
    call http_istarts
    test eax,eax
    jnz .del_cmd
%ifdef USB_MSC
    ; "/unload name": the same out of RAM only, when it is saved (as long a word, parsed alike)
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_unload]
    mov ecx,7
    call http_istarts
    test eax,eax
    jz .chk_save_cmd
    mov byte [os_cmd_unload],1
%else
    jmp .chk_save_cmd
%endif
.del_cmd:
    lea rbx,[agent_input_buf+7]
    cmp byte [rbx],0
    je .del_usage
    cmp byte [rbx],' '
    jne .chk_save_cmd
.del_sp:
    inc rbx
    cmp byte [rbx],' '
    je .del_sp
    xor esi,esi                         ; the name: to the end of the line, without spaces after it
.del_len:
    cmp byte [rbx+rsi],0
    je .del_trim
    inc esi
    jmp .del_len
.del_trim:
    test esi,esi
    jz .del_usage
    cmp byte [rbx+rsi-1],' '
    jne .del_go
    dec esi
    mov byte [rbx+rsi],0
    jmp .del_trim
.del_go:
    push rsi
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    pop rsi
%ifdef USB_MSC
    cmp byte [os_cmd_unload],0
    je .del_call
    mov ecx,esi
    mov rsi,rbx
    call app_store_unload
    mov ecx,-1                          ; no file is removed
    cmp eax,FAT_E_NOTFOUND
    jne .del_called
    xor eax,eax                         ; nothing of the name in RAM: said as for /delete
    xor edx,edx
    xor ecx,ecx
    jmp .del_called
.del_call:
%endif
    mov rdi,rbx
    call app_fs_delete_named
.del_called:
    test eax,eax
    jz .del_report
    push rax                            ; the drive failed, or it is not saved: why
    lea rdi,[k_os_del_fail]
    cmp byte [os_cmd_unload],0
    je .del_fail_put
    lea rdi,[k_os_unl_fail]
.del_fail_put:
    call wm_chat_puts
    pop rax
%ifdef USB_MSC
    call app_store_err_text
    mov rdi,rsi
    call wm_chat_puts
%endif
    jmp .del_nl
.del_report:
    mov eax,edx
    or eax,ecx
    jnz .del_some
    lea rdi,[k_os_del_none]
    cmp byte [os_cmd_unload],0
    je .del_none_put
    lea rdi,[k_os_unl_none]
.del_none_put:
    call wm_chat_puts
    jmp .del_nl
.del_some:
    push rcx                            ; files
    push rdx                            ; what left RAM
    lea rdi,[k_os_del_0]
    cmp byte [os_cmd_unload],0
    je .del_word
    lea rdi,[k_os_unl_0]
.del_word:
    call wm_chat_puts
    mov rdi,rbx
    call wm_chat_puts
    lea rdi,[k_os_del_1]
    call wm_chat_puts
    test dword [rsp],1
    jz .del_r_doc
    lea rdi,[k_os_del_app]
    call wm_chat_puts
.del_r_doc:
    pop rdx
    test edx,2
    jz .del_r_files
    lea rdi,[k_os_del_doc]
    call wm_chat_puts
.del_r_files:
    pop rcx
    lea rdi,[k_os_unl_kept]
    cmp ecx,0
    jl .del_r_tail
    xor edi,edi
    bt ecx,0
    adc edi,0
    bt ecx,1
    adc edi,0
    bt ecx,2
    adc edi,0
    call wm_chat_print_u64
    lea rdi,[k_os_del_files]
.del_r_tail:
    call wm_chat_puts
    jmp .del_nl
.del_usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_del_usage]
    cmp byte [os_cmd_unload],0
    je .del_usage_put
    lea rdi,[k_os_unl_usage]
.del_usage_put:
    call wm_chat_puts
.del_nl:
    lea rdi,[k_os_del_nl]
    call wm_chat_puts
    jmp .os_lp
.chk_save_cmd:
%ifdef USB_MSC
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_save]
    call tc_streq
    test eax,eax
    jz .chk_reboot_cmd2
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    cmp byte [fat_ok],0
    jne .save_go
    lea rdi,[k_os_save_none]
    call wm_chat_puts
    mov eax,FAT_E_NOTMOUNTED
    call app_store_err_text
    mov rdi,rsi
    call wm_chat_puts
    jmp .save_nl
.save_go:
    lea rdi,[k_os_save_0]
    call wm_chat_puts
    call app_store_save_all
    mov ebx,edx
    push rcx                            ; docs saved
    mov edi,eax
    call wm_chat_print_u64
    lea rdi,[k_os_save_apps]
    call wm_chat_puts
    pop rdi
    call wm_chat_print_u64
    lea rdi,[k_os_save_docs]
    call wm_chat_puts
    mov edi,[app_store_nlibs]
    call wm_chat_print_u64
    lea rdi,[k_os_save_1]
    call wm_chat_puts
    test ebx,ebx
    jz .save_nl
    lea rdi,[k_os_save_2]
    call wm_chat_puts
    mov edi,ebx
    call wm_chat_print_u64
    lea rdi,[k_os_save_3]
    call wm_chat_puts
.save_nl:
    lea rdi,[k_os_save_nl]
    call wm_chat_puts
    jmp .os_lp
.chk_reboot_cmd2:
%endif
    lea rdi,[agent_input_buf]
    call agent_cmd_system
    test eax,eax
    jnz .os_lp

    lea rdi,[agent_input_buf]
    call agent_cmd_sampling
    test eax,eax
    jnz .os_lp

    lea rdi,[agent_input_buf]
    call agent_cmd_vision
    test eax,eax
    jnz .os_lp

    lea rdi,[agent_input_buf]
    call agent_cmd_undo
    test eax,eax
    jnz .os_lp

    lea rdi,[agent_input_buf]
    call agent_cmd_retry
    cmp eax,1
    je .os_lp
    cmp eax,2
    jne .chk_prompt_file
    lea rdi,[agent_last_prompt]
    mov esi,12288
    movzx edx,byte [agent_tools_on]
    call agent_run_tui_turn
    jmp .os_lp
.chk_prompt_file:

%ifdef USB_MSC
    lea rdi,[agent_input_buf]
    call agent_cmd_prompt_file
    cmp eax,1
    je .os_lp
    cmp eax,2
    jne .chk_reboot_cmd3
    lea rdi,[agent_prompt_file_buf]
    mov esi,12288
    movzx edx,byte [agent_tools_on]
    call agent_run_tui_turn
    jmp .os_lp
.chk_reboot_cmd3:
    lea rdi,[agent_input_buf]
    call agent_cmd_export
    test eax,eax
    jnz .os_lp
%endif
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_reboot]
    call tc_streq
    test eax,eax
    jz .chk_shut
    call reboot
    jmp .os_lp

.chk_shut:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_shutdown]
    call tc_streq
    test eax,eax
    jz .run_prompt
    call poweroff
    jmp .os_lp

.run_prompt:
    lea rdi,[agent_input_buf]
    mov esi,12288
    movzx edx,byte [agent_tools_on]
    call agent_run_tui_turn
    jmp .os_lp

.os_exit:
    pop r12
    pop rbx
    ret

%ifdef USB_MSC
; ----------------------------------------------------------------------------
; agent_fat_read_path(rdi=path_zstr, rsi=dst, edx=cap) -> eax=FAT_OK/err, edx=len
; Reads a UTF-8 file from USB FAT32 into dst (NUL-terminated, embedded NULs
; scrubbed to spaces). Supports root names, /DIR/FILE paths, and automatic
; fallback to /PROMPTS/<name> when path has no directory separator.
; Always restores FAT cwd to root before returning.
; ----------------------------------------------------------------------------
agent_fat_read_path:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                          ; [rsp+0..31] segment scratch, [rsp+32] has_slash
    mov r12,rdi                         ; path_zstr
    mov r13,rsi                         ; dst
    mov r14d,edx                        ; cap (must be >= 2)
    xor r15d,r15d                       ; out len
    cmp r14d,2
    jb .bad_name

    ; Skip leading spaces
.skip_sp:
    mov al,[r12]
    cmp al,' '
    je .sp_inc
    cmp al,9
    jne .sp_done
.sp_inc:
    inc r12
    jmp .skip_sp
.sp_done:
    cmp byte [r12],0
    je .bad_name

    ; Compute trimmed end in rbx
    mov rdi,r12
    call ag_zlen
    mov rbx,rax
.trim_r:
    test rbx,rbx
    jz .bad_name
    mov al,[r12+rbx-1]
    cmp al,' '
    je .trim_dec
    cmp al,9
    jne .trim_ok
.trim_dec:
    dec rbx
    jmp .trim_r
.trim_ok:
    ; Check whether path contains any '/' or '\'
    mov dword [rsp+32],0
    xor ecx,ecx
.chk_sl:
    cmp rcx,rbx
    jae .walk_start
    mov al,[r12+rcx]
    cmp al,'/'
    je .mark_sl
    cmp al,'\'
    jne .nxt_sl
.mark_sl:
    mov dword [rsp+32],1
    jmp .walk_start
.nxt_sl:
    inc rcx
    jmp .chk_sl

.walk_start:
    ; Always start from FAT root
    xor esi,esi
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .out_err

    ; Skip leading slashes
    mov rbp,r12
    lea r15,[r12+rbx]
.lead_sl:
    cmp rbp,r15
    jae .bad_name_root
    mov al,[rbp]
    cmp al,'/'
    je .lead_inc
    cmp al,'\'
    jne .seg_lp
.lead_inc:
    inc rbp
    jmp .lead_sl

.seg_lp:
    ; Copy next path segment [rbp..sep) into [rsp+0..31]
    xor ecx,ecx
.seg_cp:
    cmp rbp,r15
    jae .seg_end
    mov al,[rbp]
    cmp al,'/'
    je .seg_end
    cmp al,'\'
    je .seg_end
    cmp ecx,30
    jae .bad_name_root
    mov [rsp+rcx],al
    inc ecx
    inc rbp
    jmp .seg_cp
.seg_end:
    test ecx,ecx
    jz .bad_name_root
    mov byte [rsp+rcx],0
    ; Skip any slashes after this segment
    xor edx,edx
.after_sl:
    cmp rbp,r15
    jae .seg_dispatch
    mov al,[rbp]
    cmp al,'/'
    je .asl_inc
    cmp al,'\'
    jne .seg_dispatch
.asl_inc:
    mov edx,1
    inc rbp
    jmp .after_sl
.seg_dispatch:
    cmp rbp,r15
    jae .final_file
    ; Intermediate directory: cd without creating
    mov rsi,rsp
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .out_root
    jmp .seg_lp

.final_file:
    test edx,edx
    jnz .bad_name_root                  ; trailing slash = directory, not file
    mov rsi,rsp
    mov rdi,r13
    lea edx,[r14d-1]
    call fat_read
    test eax,eax
    jz .read_ok
    ; Fallback: bare filename without '/' not found in root -> try /PROMPTS/<name>
    cmp eax,FAT_E_NOTFOUND
    jne .out_root
    cmp dword [rsp+32],0
    jne .out_root
    lea rsi,[k_os_prompts_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .fallback_nf
    mov rsi,rsp
    mov rdi,r13
    lea edx,[r14d-1]
    call fat_read
    test eax,eax
    jz .read_ok
    jmp .out_root
.fallback_nf:
    mov eax,FAT_E_NOTFOUND
    jmp .out_root

.read_ok:
    mov r15d,edx                        ; bytes read
    ; Scrub embedded NUL bytes to spaces and NUL-terminate
    xor ecx,ecx
.scrub:
    cmp ecx,r15d
    jae .term
    cmp byte [r13+rcx],0
    jne .scrub_nxt
    mov byte [r13+rcx],' '
.scrub_nxt:
    inc ecx
    jmp .scrub
.term:
    mov byte [r13+r15],0
    xor eax,eax
    jmp .out_root

.bad_name:
    mov eax,FAT_E_NOTFOUND
.out_err:
    xor edx,edx
    jmp .ret
.bad_name_root:
    mov eax,FAT_E_NOTFOUND
.out_root:
    push rax
    xor esi,esi
    xor edi,edi
    call fat_cd
    pop rax
    mov edx,r15d
.ret:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

; ----------------------------------------------------------------------------
; agent_cmd_system(rdi=cmd_zstr) -> eax = 1 if /system handled, 0 otherwise
; Supports:
;   /system                  | /system show
;   /system clear
;   /system load <file>      (when USB_MSC enabled)
;   /system <text>
; ----------------------------------------------------------------------------
agent_cmd_system:
    push rbx
    push r12
    push r13
    mov r12,rdi
    lea rsi,[k_os_c_system]
    call tc_streq
    test eax,eax
    jnz .do_show
    mov rdi,r12
    lea rsi,[k_os_c_system_sp]
    mov ecx,8
    call http_istarts
    test eax,eax
    jz .not_mine

    lea rbx,[r12+8]
.sp:
    cmp byte [rbx],' '
    je .sp_inc
    cmp byte [rbx],9
    jne .sp_done
.sp_inc:
    inc rbx
    jmp .sp
.sp_done:
    cmp byte [rbx],0
    je .do_show
    mov rdi,rbx
    lea rsi,[k_os_c_sys_show]
    call tc_streq
    test eax,eax
    jnz .do_show
    mov rdi,rbx
    lea rsi,[k_os_c_sys_clear]
    call tc_streq
    test eax,eax
    jnz .do_clear

%ifdef USB_MSC
    mov rdi,rbx
    lea rsi,[k_os_c_sys_load]
    mov ecx,5
    call http_istarts
    test eax,eax
    jnz .do_load
%endif

    ; Set custom system prompt from inline text at rbx
    mov rdi,rbx
    call ag_zlen
    cmp rax,AGENT_CUSTOM_SYS_CAP-1
    jbe .cp_ok
    mov eax,AGENT_CUSTOM_SYS_CAP-1
.cp_ok:
    mov r13,rax
    lea rdi,[agent_custom_sys]
    mov rsi,rbx
    mov rcx,r13
    rep movsb
    mov byte [rdi],0
    ; Reset KV cleanly so the new system prompt takes effect on the next turn
    call llm_hal_reset
    call agent_hist_reset
    call compact_clear_tail
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_sys_set0]
    call wm_chat_puts
    mov rdi,r13
    call wm_chat_print_u64
    lea rdi,[k_os_sys_set1]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret

.do_show:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    cmp byte [agent_custom_sys],0
    jne .show_custom
    lea rdi,[k_os_sys_def]
    call wm_chat_puts
    jmp .show_end
.show_custom:
    lea rdi,[agent_custom_sys]
    call ag_zlen
    mov r13,rax
    lea rdi,[k_os_sys_hdr0]
    call wm_chat_puts
    mov rdi,r13
    call wm_chat_print_u64
    lea rdi,[k_os_sys_hdr1]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    lea rdi,[agent_custom_sys]
    call wm_chat_puts
    call wm_chat_nl
.show_end:
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret

.do_clear:
    mov byte [agent_custom_sys],0
    call llm_hal_reset
    call agent_hist_reset
    call compact_clear_tail
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_sys_clr]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret

%ifdef USB_MSC
.do_load:
    lea rbx,[rbx+5]
.ld_sp:
    cmp byte [rbx],' '
    je .ld_sp_inc
    cmp byte [rbx],9
    jne .ld_sp_done
.ld_sp_inc:
    inc rbx
    jmp .ld_sp
.ld_sp_done:
    cmp byte [rbx],0
    je .do_usage
    ; Load into staging buffer first so errors never clobber existing agent_custom_sys
    mov rdi,rbx
    lea rsi,[agent_prompt_file_buf]
    mov edx,AGENT_CUSTOM_SYS_CAP
    call agent_fat_read_path
    test eax,eax
    jnz .ld_err
    mov r13d,edx
    lea rdi,[agent_custom_sys]
    lea rsi,[agent_prompt_file_buf]
    mov ecx,r13d
    rep movsb
    mov byte [rdi],0
    call llm_hal_reset
    call agent_hist_reset
    call compact_clear_tail
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_sys_ld0]
    call wm_chat_puts
    mov rdi,r13
    call wm_chat_print_u64
    lea rdi,[k_os_sys_ld1]
    call wm_chat_puts
    mov rdi,rbx
    call wm_chat_puts
    lea rdi,[k_os_sys_ld2]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.ld_err:
    push rax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_sys_err]
    call wm_chat_puts
    pop rax
    call app_store_err_text
    mov rdi,rsi
    call wm_chat_puts
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.do_usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_sys_use]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
%endif

.not_mine:
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret

%ifdef USB_MSC
; ----------------------------------------------------------------------------
; agent_cmd_prompt_file(rdi=cmd_zstr) -> eax: 0=not /prompt, 1=handled (err/usage),
;                                             2=loaded into agent_prompt_file_buf
; ----------------------------------------------------------------------------
agent_cmd_prompt_file:
    push rbx
    push r12
    push r13
    mov r12,rdi
    lea rsi,[k_os_c_prompt]
    call tc_streq
    test eax,eax
    jnz .usage
    mov rdi,r12
    lea rsi,[k_os_c_prompt_sp]
    mov ecx,8
    call http_istarts
    test eax,eax
    jz .not_mine
    lea rbx,[r12+8]
.sp:
    cmp byte [rbx],' '
    je .sp_inc
    cmp byte [rbx],9
    jne .sp_done
.sp_inc:
    inc rbx
    jmp .sp
.sp_done:
    cmp byte [rbx],0
    je .usage
    mov rdi,rbx
    lea rsi,[agent_prompt_file_buf]
    mov edx,AGENT_PROMPT_FILE_CAP
    call agent_fat_read_path
    test eax,eax
    jnz .err
    test edx,edx
    jz .empty
    mov r13d,edx
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_pf_ok0]
    call wm_chat_puts
    mov rdi,r13
    call wm_chat_print_u64
    lea rdi,[k_os_pf_ok1]
    call wm_chat_puts
    mov rdi,rbx
    call wm_chat_puts
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,2
    jmp .ret
.empty:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_pf_empty]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.err:
    push rax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_pf_err]
    call wm_chat_puts
    pop rax
    call app_store_err_text
    mov rdi,rsi
    call wm_chat_puts
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_pf_use]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.not_mine:
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret
%endif

; ----------------------------------------------------------------------------
; Turn Token History & /undo, /retry Support (works with hybrid DeltaNet + KV)
; ----------------------------------------------------------------------------
agent_hist_reset:
    mov dword [agent_hist_len],0
    mov dword [agent_turn_cnt],0
    mov byte [agent_hist_overflow],0
    ret

; agent_hist_begin_turn(rdi=prompt_zstr): saves last prompt & pushes pre-turn boundary
agent_hist_begin_turn:
    push rbx
    push rcx
    push rsi
    push rdi
    lea rbx,[agent_last_prompt]
    cmp rdi,rbx
    je .push_bound
    xor ecx,ecx
.cp_lp:
    cmp ecx,4095
    jae .cp_end
    mov al,[rdi+rcx]
    mov [rbx+rcx],al
    test al,al
    jz .cp_done
    inc ecx
    jmp .cp_lp
.cp_end:
    mov byte [rbx+rcx],0
.cp_done:
    mov [agent_last_prompt_len],ecx
.push_bound:
    mov eax,[agent_turn_cnt]
    cmp eax,AGENT_TURN_MAX
    jb .store_b
    xor ecx,ecx
.sh_lp:
    cmp ecx,AGENT_TURN_MAX-1
    jae .sh_done
    lea rbx,[agent_turn_starts]
    mov edx,[rbx+rcx*4+4]
    mov [rbx+rcx*4],edx
    lea rbx,[agent_turn_need_end]
    mov dl,[rbx+rcx+1]
    mov [rbx+rcx],dl
    inc ecx
    jmp .sh_lp
.sh_done:
    mov eax,AGENT_TURN_MAX-1
.store_b:
    mov edx,[agent_hist_len]
    lea rbx,[agent_turn_starts]
    mov [rbx+rax*4],edx
    mov dl,[agent_need_im_end]
    lea rbx,[agent_turn_need_end]
    mov [rbx+rax],dl
    inc eax
    mov [agent_turn_cnt],eax
    pop rdi
    pop rsi
    pop rcx
    pop rbx
    ret

; agent_hist_append_one(edi=tok_id): preserves all registers; no-op in HTTP mode
agent_hist_append_one:
    cmp byte [ag_step_http],0
    jne .ret
    cmp byte [agent_hist_overflow],0
    jne .ret
    push rax
    push rdx
    mov eax,[agent_hist_len]
    cmp eax,AGENT_HIST_TOK_CAP
    jae .ovf
    lea rdx,[agent_hist_toks]
    mov [rdx+rax*4],edi
    inc eax
    mov [agent_hist_len],eax
    pop rdx
    pop rax
.ret:
    ret
.ovf:
    mov byte [agent_hist_overflow],1
    pop rdx
    pop rax
    ret

; agent_hist_append_slice(rdi=ids_ptr, rsi=cnt): preserves all registers; no-op in HTTP mode
agent_hist_append_slice:
    cmp byte [ag_step_http],0
    jne .ret
    cmp byte [agent_hist_overflow],0
    jne .ret
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    mov eax,[agent_hist_len]
    mov rdx,rsi
    add rax,rdx
    cmp rax,AGENT_HIST_TOK_CAP
    ja .ovf
    mov eax,[agent_hist_len]
    mov rcx,rsi
    mov rsi,rdi
    lea rdi,[agent_hist_toks]
    lea rdi,[rdi+rax*4]
    rep movsd
    add [agent_hist_len],edx
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
.ret:
    ret
.ovf:
    mov byte [agent_hist_overflow],1
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

; agent_rewind_last_turn() -> eax: 1=rewound (r8d=old_len, r9d=new_len), 0=none, -1=overflow
agent_rewind_last_turn:
    push rbx
    push r12
    push r13
    cmp byte [agent_hist_overflow],0
    jne .ovf
    mov eax,[agent_turn_cnt]
    test eax,eax
    jz .none
    dec eax
    mov [agent_turn_cnt],eax
    lea rbx,[agent_turn_starts]
    mov r12d,[rbx+rax*4]
    lea rbx,[agent_turn_need_end]
    movzx r13d,byte [rbx+rax]
    mov ebx,[agent_hist_len]
    mov [agent_hist_len],r12d

    call llm_hal_reset
    call compact_clear_tail
    test r12d,r12d
    jz .to_empty
    xor ecx,ecx
.rp_lp:
    cmp ecx,r12d
    jae .rp_done
    mov eax,r12d
    sub eax,ecx
    cmp eax,512
    jbe .rp_sz
    mov eax,512
.rp_sz:
    push rcx
    push rax
    lea rdi,[agent_hist_toks]
    lea rdi,[rdi+rcx*4]
    mov rsi,rax
    call llm_hal_prefill
    pop rax
    pop rcx
    add ecx,eax
    jmp .rp_lp
.rp_done:
    mov byte [agent_kv_started],1
    mov [agent_need_im_end],r13b
    jmp .ok
.to_empty:
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
.ok:
    mov r8d,ebx
    mov r9d,r12d
    mov eax,1
    jmp .ret
.none:
    xor eax,eax
    jmp .ret
.ovf:
    mov eax,-1
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; agent_cmd_undo(rdi=cmd_zstr) -> eax = 1 if /undo handled, 0 otherwise
agent_cmd_undo:
    push rbx
    push r12
    lea rsi,[k_os_c_undo]
    call tc_streq
    test eax,eax
    jz .no
    call agent_rewind_last_turn
    mov ebx,r8d
    mov r12d,r9d
    push rax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    pop rax
    test eax,eax
    jz .none
    js .ovf
    lea rdi,[k_os_undo_ok0]
    call wm_chat_puts
    mov edi,ebx
    call wm_chat_print_u64
    lea rdi,[k_os_undo_ok1]
    call wm_chat_puts
    mov edi,r12d
    call wm_chat_print_u64
    lea rdi,[k_os_undo_ok2]
    call wm_chat_puts
    jmp .done
.none:
    lea rdi,[k_os_undo_none]
    call wm_chat_puts
    jmp .done
.ovf:
    lea rdi,[k_os_undo_ovf]
    call wm_chat_puts
.done:
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.no:
    xor eax,eax
.ret:
    pop r12
    pop rbx
    ret

; agent_cmd_retry(rdi=cmd_zstr) -> eax: 0=not /retry, 1=handled (nothing/err), 2=rewound & ready to rerun
agent_cmd_retry:
    lea rsi,[k_os_c_retry]
    call tc_streq
    test eax,eax
    jz .no
    cmp dword [agent_last_prompt_len],0
    je .none
    call agent_rewind_last_turn
    test eax,eax
    jz .none
    js .ovf
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_retry_go]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,2
    ret
.none:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_retry_none]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    ret
.ovf:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_undo_ovf]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; /export [code] <file> — Save last assistant reply or fenced code block
; ----------------------------------------------------------------------------
; agent_extract_last_code_block(rdi=src, esi=len) -> rax=ptr (0 if none), edx=len
agent_extract_last_code_block:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13d,esi
    xor r14d,r14d
    xor ebp,ebp
    xor ebx,ebx
.find_open:
    lea eax,[ebx+3]
    cmp eax,r13d
    ja .done
    cmp byte [r12+rbx],'`'
    jne .fo_nxt
    cmp byte [r12+rbx+1],'`'
    jne .fo_nxt
    cmp byte [r12+rbx+2],'`'
    jne .fo_nxt
    add ebx,3
.skip_lang:
    cmp ebx,r13d
    jae .done
    mov al,[r12+rbx]
    inc ebx
    cmp al,10
    jne .skip_lang
    mov ecx,ebx
.find_close:
    lea eax,[ebx+3]
    cmp eax,r13d
    ja .done
    cmp byte [r12+rbx],'`'
    jne .fc_nxt
    cmp byte [r12+rbx+1],'`'
    jne .fc_nxt
    cmp byte [r12+rbx+2],'`'
    jne .fc_nxt
    lea r14,[r12+rcx]
    mov ebp,ebx
    sub ebp,ecx
    add ebx,3
    jmp .find_open
.fc_nxt:
    inc ebx
    jmp .find_close
.fo_nxt:
    inc ebx
    jmp .find_open
.done:
    mov rax,r14
    mov edx,ebp
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%ifdef USB_MSC
; agent_fat_write_path(rdi=path_zstr, rsi=data, edx=len) -> eax = FAT_OK/err
agent_fat_write_path:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx

.skip_sp:
    mov al,[r12]
    cmp al,' '
    je .sp_inc
    cmp al,9
    jne .sp_done
.sp_inc:
    inc r12
    jmp .skip_sp
.sp_done:
    cmp byte [r12],0
    je .bad_name

    mov rdi,r12
    call ag_zlen
    mov rbx,rax
.trim_r:
    test rbx,rbx
    jz .bad_name
    mov al,[r12+rbx-1]
    cmp al,' '
    je .trim_dec
    cmp al,9
    jne .trim_ok
.trim_dec:
    dec rbx
    jmp .trim_r
.trim_ok:
    mov dword [rsp+32],0
    xor ecx,ecx
.chk_sl:
    cmp rcx,rbx
    jae .walk_start
    mov al,[r12+rcx]
    cmp al,'/'
    je .mark_sl
    cmp al,'\'
    jne .nxt_sl
.mark_sl:
    mov dword [rsp+32],1
    jmp .walk_start
.nxt_sl:
    inc rcx
    jmp .chk_sl

.walk_start:
    xor esi,esi
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .ret

    cmp dword [rsp+32],0
    jne .walk_path
    lea rsi,[k_os_exports_dir]
    mov edi,1
    call fat_cd
    test eax,eax
    jnz .out_root

.walk_path:
    mov rbp,r12
    lea r15,[r12+rbx]
.lead_sl:
    cmp rbp,r15
    jae .bad_name_root
    mov al,[rbp]
    cmp al,'/'
    je .lead_inc
    cmp al,'\'
    jne .seg_lp
.lead_inc:
    inc rbp
    jmp .lead_sl

.seg_lp:
    xor ecx,ecx
.seg_cp:
    cmp rbp,r15
    jae .seg_end
    mov al,[rbp]
    cmp al,'/'
    je .seg_end
    cmp al,'\'
    je .seg_end
    cmp ecx,30
    jae .bad_name_root
    mov [rsp+rcx],al
    inc ecx
    inc rbp
    jmp .seg_cp
.seg_end:
    test ecx,ecx
    jz .bad_name_root
    mov byte [rsp+rcx],0
    xor edx,edx
.after_sl:
    cmp rbp,r15
    jae .seg_dispatch
    mov al,[rbp]
    cmp al,'/'
    je .asl_inc
    cmp al,'\'
    jne .seg_dispatch
.asl_inc:
    mov edx,1
    inc rbp
    jmp .after_sl
.seg_dispatch:
    cmp rbp,r15
    jae .final_file
    mov rsi,rsp
    mov edi,1
    call fat_cd
    test eax,eax
    jnz .out_root
    jmp .seg_lp

.final_file:
    test edx,edx
    jnz .bad_name_root
    mov rsi,rsp
    mov rdi,r13
    mov edx,r14d
    call fat_write
    jmp .out_root

.bad_name:
    mov eax,FAT_E_NOTFOUND
    jmp .ret
.bad_name_root:
    mov eax,FAT_E_NOTFOUND
.out_root:
    push rax
    xor esi,esi
    xor edi,edi
    call fat_cd
    pop rax
.ret:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; agent_cmd_export(rdi=cmd_zstr) -> eax = 1 if /export handled, 0 otherwise
agent_cmd_export:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    lea rsi,[k_os_c_export]
    call tc_streq
    test eax,eax
    jnz .usage
    mov rdi,r12
    lea rsi,[k_os_c_export_sp]
    mov ecx,8
    call http_istarts
    test eax,eax
    jz .not_mine

    lea rbx,[r12+8]
.sp1:
    cmp byte [rbx],' '
    je .sp1_inc
    cmp byte [rbx],9
    jne .sp1_done
.sp1_inc:
    inc rbx
    jmp .sp1
.sp1_done:
    cmp byte [rbx],0
    je .usage

    xor r14d,r14d
    mov rdi,rbx
    lea rsi,[k_os_exp_code_eq]
    call tc_streq
    test eax,eax
    jnz .usage
    mov rdi,rbx
    lea rsi,[k_os_exp_code]
    mov ecx,5
    call http_istarts
    test eax,eax
    jz .have_path
    mov r14d,1
    lea rbx,[rbx+5]
.sp2:
    cmp byte [rbx],' '
    je .sp2_inc
    cmp byte [rbx],9
    jne .sp2_done
.sp2_inc:
    inc rbx
    jmp .sp2
.sp2_done:
    cmp byte [rbx],0
    je .usage

.have_path:
    mov r13d,[agent_last_reply_len]
    test r13d,r13d
    jz .empty
    lea r12,[agent_last_reply]
    test r14d,r14d
    jz .do_write
    mov rdi,r12
    mov esi,r13d
    call agent_extract_last_code_block
    test rax,rax
    jz .nocode
    mov r12,rax
    mov r13d,edx
.do_write:
    mov rdi,rbx
    mov rsi,r12
    mov edx,r13d
    call agent_fat_write_path
    test eax,eax
    jnz .err
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_exp_ok0]
    call wm_chat_puts
    mov edi,r13d
    call wm_chat_print_u64
    lea rdi,[k_os_exp_ok1]
    call wm_chat_puts
    mov rdi,rbx
    call wm_chat_puts
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret

.empty:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_exp_empty]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.nocode:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_exp_nocode]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.err:
    push rax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_exp_err]
    call wm_chat_puts
    pop rax
    call app_store_err_text
    mov rdi,rsi
    call wm_chat_puts
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_exp_use]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.not_mine:
    xor eax,eax
.ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif

; ----------------------------------------------------------------------------
; In-Session Sampling Controls: /top-k, /top-p, /repeat-penalty
; ----------------------------------------------------------------------------
; agent_parse_milli(rdi=zstr) -> eax = value*1000 (0..999999), or -1 on invalid
; Accepts non-negative decimals like "0", "1", "0.95", ".9", "1.05", "1.250".
agent_parse_milli:
    push rbx
    xor eax,eax                         ; integer part
    xor ecx,ecx                         ; total digits seen
    mov rbx,rdi
.int_lp:
    movzx edx,byte [rbx]
    sub edx,'0'
    cmp edx,9
    ja .chk_dot
    imul eax,eax,10
    add eax,edx
    cmp eax,999
    ja .bad
    inc ecx
    inc rbx
    jmp .int_lp
.chk_dot:
    imul eax,eax,1000
    cmp byte [rbx],'.'
    jne .tail
    inc rbx
    mov r8d,100
.frac_lp:
    movzx edx,byte [rbx]
    sub edx,'0'
    cmp edx,9
    ja .tail
    inc ecx
    test r8d,r8d
    jz .frac_nxt
    imul edx,r8d
    add eax,edx
    ; r8d = r8d / 10 (100 -> 10 -> 1 -> 0)
    cmp r8d,100
    jne .f10
    mov r8d,10
    jmp .frac_nxt
.f10:
    cmp r8d,10
    jne .f0
    mov r8d,1
    jmp .frac_nxt
.f0:
    xor r8d,r8d
.frac_nxt:
    inc rbx
    jmp .frac_lp
.tail:
    test ecx,ecx
    jz .bad
.sp_lp:
    mov dl,[rbx]
    test dl,dl
    jz .ok
    cmp dl,' '
    je .sp_inc
    cmp dl,9
    jne .bad
.sp_inc:
    inc rbx
    jmp .sp_lp
.ok:
    pop rbx
    ret
.bad:
    mov eax,-1
    pop rbx
    ret

; agent_print_milli(edi=milli): prints e.g. 950 -> "0.95", 1050 -> "1.05", 1000 -> "1.0"
agent_print_milli:
    push rbx
    mov eax,edi
    xor edx,edx
    mov ecx,1000
    div ecx
    mov ebx,edx                         ; frac 0..999
    mov edi,eax
    call wm_chat_print_u64
    mov al,'.'
    call wm_chat_emit
    mov eax,ebx
    xor edx,edx
    mov ecx,100
    div ecx                             ; eax = tenths, edx = rem 0..99
    mov ebx,edx
    add al,'0'
    call wm_chat_emit
    mov eax,ebx
    test eax,eax
    jz .done
    xor edx,edx
    mov ecx,10
    div ecx                             ; eax = hundredths, edx = thousandths
    mov ebx,edx
    add al,'0'
    call wm_chat_emit
    test ebx,ebx
    jz .done
    mov al,bl
    add al,'0'
    call wm_chat_emit
.done:
    pop rbx
    ret

; agent_cmd_sampling(rdi=cmd_zstr) -> eax = 1 if /top-k, /top-p, or /repeat-penalty handled
agent_cmd_sampling:
    push rbx
    push r12
    mov r12,rdi

    ; --- /top-k [1..1000] ---
    lea rsi,[k_os_c_topk]
    mov ecx,6
    call http_istarts
    test eax,eax
    jz .chk_topp
    lea rbx,[r12+6]
    mov al,[rbx]
    test al,al
    jz .topk_show
    cmp al,' '
    jne .chk_topp
.tk_sp:
    inc rbx
    cmp byte [rbx],' '
    je .tk_sp
    cmp byte [rbx],0
    je .topk_show
    ; Parse positive integer 1..1000
    xor eax,eax
    xor ecx,ecx
.tk_num:
    movzx edx,byte [rbx]
    sub edx,'0'
    cmp edx,9
    ja .tk_tail
    imul eax,eax,10
    add eax,edx
    cmp eax,1000
    ja .tk_use
    inc ecx
    inc rbx
    jmp .tk_num
.tk_tail:
    test ecx,ecx
    jz .tk_use
.tk_tsp:
    mov dl,[rbx]
    test dl,dl
    jz .tk_apply
    cmp dl,' '
    je .tk_tinc
    cmp dl,9
    jne .tk_use
.tk_tinc:
    inc rbx
    jmp .tk_tsp
.tk_apply:
    cmp eax,1
    jb .tk_use
    mov [agent_top_k],eax
    call agent_apply_sampling
.topk_show:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_topk_pre]
    call wm_chat_puts
    mov edi,[agent_top_k]
    call wm_chat_print_u64
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.tk_use:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_topk_use]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret

    ; --- /top-p [0.01..1.0] ---
.chk_topp:
    mov rdi,r12
    lea rsi,[k_os_c_topp]
    mov ecx,6
    call http_istarts
    test eax,eax
    jz .chk_rp
    lea rbx,[r12+6]
    mov al,[rbx]
    test al,al
    jz .topp_show
    cmp al,' '
    jne .chk_rp
.tp_sp:
    inc rbx
    cmp byte [rbx],' '
    je .tp_sp
    cmp byte [rbx],0
    je .topp_show
    mov rdi,rbx
    call agent_parse_milli
    cmp eax,10
    jl .tp_use
    cmp eax,1000
    jg .tp_use
    mov [agent_top_p_milli],eax
    call agent_apply_sampling
.topp_show:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_topp_pre]
    call wm_chat_puts
    mov edi,[agent_top_p_milli]
    call agent_print_milli
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.tp_use:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_topp_use]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret

    ; --- /repeat-penalty [0.5..2.0] ---
.chk_rp:
    mov rdi,r12
    lea rsi,[k_os_c_rp]
    mov ecx,15
    call http_istarts
    test eax,eax
    jz .no
    lea rbx,[r12+15]
    mov al,[rbx]
    test al,al
    jz .rp_show
    cmp al,' '
    jne .no
.rp_sp:
    inc rbx
    cmp byte [rbx],' '
    je .rp_sp
    cmp byte [rbx],0
    je .rp_show
    mov rdi,rbx
    call agent_parse_milli
    cmp eax,500
    jl .rp_use
    cmp eax,2000
    jg .rp_use
    mov [agent_rp_milli],eax
    call agent_apply_sampling
.rp_show:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_rp_pre]
    call wm_chat_puts
    mov edi,[agent_rp_milli]
    call agent_print_milli
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.rp_use:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_rp_use]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    jmp .ret
.no:
    xor eax,eax
.ret:
    pop r12
    pop rbx
    ret

%ifdef USB_MSC
; ----------------------------------------------------------------------------
; agent_fat_read_bin_path(rdi=path_zstr, rsi=dst, edx=cap) -> eax=FAT_OK/err, edx=len
; Exact binary read from USB FAT32 (NO NUL scrubbing!). For bare filenames
; without '/', tries root -> /IMAGES/<name> -> /SHOTS/<name>.
; Always restores FAT cwd to root before returning.
; ----------------------------------------------------------------------------
agent_fat_read_bin_path:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                          ; [rsp+0..31] segment scratch, [rsp+32] has_slash
    mov r12,rdi                         ; path_zstr
    mov r13,rsi                         ; dst
    mov r14d,edx                        ; cap
    xor r15d,r15d                       ; out len
    test r14d,r14d
    jz .bad_name

.skip_sp:
    mov al,[r12]
    cmp al,' '
    je .sp_inc
    cmp al,9
    jne .sp_done
.sp_inc:
    inc r12
    jmp .skip_sp
.sp_done:
    cmp byte [r12],0
    je .bad_name
    mov rdi,r12
    call ag_zlen
    mov r15,rax
.trim_end:
    test r15,r15
    jz .bad_name
    mov al,[r12+r15-1]
    cmp al,' '
    je .te_dec
    cmp al,9
    je .te_dec
    cmp al,13
    je .te_dec
    cmp al,10
    jne .te_done
.te_dec:
    dec r15
    jmp .trim_end
.te_done:
    ; Check if path contains any '/' or '\'
    mov dword [rsp+32],0
    xor ecx,ecx
.chk_sl:
    cmp rcx,r15
    jae .chk_sl_done
    mov al,[r12+rcx]
    cmp al,'/'
    je .mark_sl
    cmp al,'\'
    jne .chk_sl_n
.mark_sl:
    mov dword [rsp+32],1
    jmp .chk_sl_done
.chk_sl_n:
    inc rcx
    jmp .chk_sl
.chk_sl_done:
    xor esi,esi
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .out_err

    xor ebp,ebp
.lead_sl:
    cmp rbp,r15
    jae .bad_name_root
    mov al,[r12+rbp]
    cmp al,'/'
    je .ls_inc
    cmp al,'\'
    jne .seg_lp
.ls_inc:
    inc rbp
    jmp .lead_sl

.seg_lp:
    xor ecx,ecx
.seg_cp:
    cmp rbp,r15
    jae .seg_end
    mov al,[r12+rbp]
    cmp al,'/'
    je .seg_end
    cmp al,'\'
    je .seg_end
    cmp ecx,31
    jae .bad_name_root
    mov [rsp+rcx],al
    inc ecx
    inc rbp
    jmp .seg_cp
.seg_end:
    test ecx,ecx
    jz .bad_name_root
    mov byte [rsp+rcx],0
    xor edx,edx
.after_sl:
    cmp rbp,r15
    jae .seg_dispatch
    mov al,[r12+rbp]
    cmp al,'/'
    je .asl_inc
    cmp al,'\'
    jne .seg_dispatch
.asl_inc:
    mov edx,1
    inc rbp
    jmp .after_sl
.seg_dispatch:
    cmp rbp,r15
    jae .final_file
    mov rsi,rsp
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .out_root
    jmp .seg_lp

.final_file:
    test edx,edx
    jnz .bad_name_root
    mov rsi,rsp
    mov rdi,r13
    mov edx,r14d
    call fat_read
    test eax,eax
    jz .read_ok
    cmp eax,FAT_E_NOTFOUND
    jne .out_root
    cmp dword [rsp+32],0
    jne .out_root
    ; Fallback 1: /IMAGES/<name>
    lea rsi,[k_os_images_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .try_shots
    mov rsi,rsp
    mov rdi,r13
    mov edx,r14d
    call fat_read
    test eax,eax
    jz .read_ok
    ; Reset to root before trying /SHOTS
    xor esi,esi
    xor edi,edi
    call fat_cd
.try_shots:
    ; Fallback 2: /SHOTS/<name>
    lea rsi,[k_os_shots_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .nf_root
    mov rsi,rsp
    mov rdi,r13
    mov edx,r14d
    call fat_read
    test eax,eax
    jz .read_ok
.nf_root:
    mov eax,FAT_E_NOTFOUND
    xor r15d,r15d
    jmp .out_root

.read_ok:
    mov r15d,edx
    xor eax,eax
    jmp .out_root

.bad_name:
    mov eax,FAT_E_NOTFOUND
.out_err:
    xor edx,edx
    jmp .ret
.bad_name_root:
    mov eax,FAT_E_NOTFOUND
    xor r15d,r15d
.out_root:
    push rax
    xor esi,esi
    xor edi,edi
    call fat_cd
    pop rax
    mov edx,r15d
.ret:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

; ----------------------------------------------------------------------------
; agent_cmd_vision(rdi=cmd_zstr) -> eax = 1 if /vision or /image handled, 0 else
; Supports:
;   /vision           -> show vision projector status + pending image tokens
;   /image clear      -> discard pending image
;   /image <file>     -> read PNG/BMP/PPM from USB FAT32 and encode on GPU
; ----------------------------------------------------------------------------
agent_cmd_vision:
    push rbx
    push r12
    mov r12,rdi

    ; Check "/vision"
    lea rsi,[k_os_c_vision]
    call tc_streq
    test eax,eax
    jz .chk_img
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    test dword [llm_info_cur+LLM_INFO_FLAGS],LLM_FLAG_VISION
    jnz .vis_on
    lea rdi,[k_os_vis_off]
    call wm_chat_puts
    jmp .done_ok
.vis_on:
    lea rdi,[k_os_vis_on]
    call wm_chat_puts
    mov eax,[agent_vis_pending_toks]
    test eax,eax
    jz .vis_none
    lea rdi,[k_os_vis_pend0]
    call wm_chat_puts
    mov edi,[agent_vis_pending_toks]
    call wm_chat_print_u64
    lea rdi,[k_os_vis_pend1]
    call wm_chat_puts
    jmp .done_ok
.vis_none:
    lea rdi,[k_os_vis_on_end]
    call wm_chat_puts
    jmp .done_ok

.chk_img:
    mov rdi,r12
    lea rsi,[k_os_c_image]
    call tc_streq
    test eax,eax
    jnz .img_usage
    mov rdi,r12
    lea rsi,[k_os_c_image_sp]
    mov ecx,7
    call http_istarts
    test eax,eax
    jz .no

    ; Trim leading spaces after "/image "
    lea rbx,[r12+7]
.skip_sp:
    cmp byte [rbx],' '
    jne .got_arg
    inc rbx
    jmp .skip_sp
.got_arg:
    cmp byte [rbx],0
    je .img_usage

    ; Check "/image clear"
    mov rdi,rbx
    lea rsi,[k_os_c_sys_clear]
    call tc_streq
    test eax,eax
    jz .img_load
    mov dword [agent_vis_pending_toks],0
    mov qword [agent_vis_pending_va],0
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_img_clr]
    call wm_chat_puts
    jmp .done_ok

.img_load:
    test dword [llm_info_cur+LLM_INFO_FLAGS],LLM_FLAG_VISION
    jnz .img_has_vis
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_img_nomm]
    call wm_chat_puts
    jmp .done_ok

.img_has_vis:
%ifdef USB_MSC
    mov rdi,rbx
    lea rsi,[agent_img_buf]
    mov edx,4*1024*1024
    call agent_fat_read_bin_path
    test eax,eax
    jnz .img_fat_err
    test edx,edx
    jz .img_dec_err
    lea rdi,[agent_img_buf]
    mov esi,edx
    call llm_hal_vision_encode
    test rax,rax
    jle .img_dec_err
    mov [agent_vis_pending_toks],eax
    mov [agent_vis_pending_va],rdx
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_img_ok0]
    call wm_chat_puts
    mov rdi,rbx
    call wm_chat_puts
    lea rdi,[k_os_img_ok1]
    call wm_chat_puts
    mov edi,[agent_vis_pending_toks]
    call wm_chat_print_u64
    lea rdi,[k_os_img_ok2]
    call wm_chat_puts
    jmp .done_ok

.img_fat_err:
    push rax
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_img_err]
    call wm_chat_puts
    pop rax
    call app_store_err_text
    mov rdi,rsi
    call wm_chat_puts
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    jmp .done_ok

.img_dec_err:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_img_dec_err]
    call wm_chat_puts
    jmp .done_ok
%else
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_img_nomm]
    call wm_chat_puts
    jmp .done_ok
%endif

.img_usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_img_use]
    call wm_chat_puts

.done_ok:
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    mov eax,1
    pop r12
    pop rbx
    ret
.no:
    xor eax,eax
    pop r12
    pop rbx
    ret
