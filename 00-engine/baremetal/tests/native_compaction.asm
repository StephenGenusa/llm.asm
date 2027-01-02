; tests/native_compaction.asm - os/compaction.inc + chat_families.inc + hal/llm_ops.inc
; + os/doc_fs.inc as a Linux shared library for strict host TDD (tests/test_compaction.py).

default rel
bits 64

; HUD metrics offsets (matches ui/tui_hud.inc & bm_qwen35_main.asm)
%define HM_CTX_POS          0
%define HM_CTX_MAX          8
%define HM_TURNS            40
%define HM_INFERRING        80
%define HM_STRUCT_SZ        96

; Agent buffer capacities (matches os/agent_harness.inc)
%define AGENT_TOK_CAP       16384

; App registry constants extracted from os/app_fs.inc
%define USB_MSC
%include "build/app_fs_defs.inc"

section .text

global t_setup, t_compact_init, t_compact_clear_tail
global t_compact_threshold, t_compact_should_auto, t_compact_gen_budget
global t_compact_parse_cmd, t_parse_focus_ptr, t_parse_focus_len
global t_tail_begin, t_tail_append, t_tail_finish
global t_tail_has, t_tail_usr_ptr, t_tail_usr_len, t_tail_ast_ptr, t_tail_ast_len
global t_build_anchor, t_build_req, t_build_checkpoint
global t_compact_run, t_restore_checkpoint, t_get_build_len
global t_set_chat_save_auto, t_set_fat_ok, t_mock_save_calls, t_mock_save_name, t_mock_save_body, t_mock_save_len
global t_set_ctx, t_get_ctx_pos, t_set_kv_started, t_set_need_im_end, t_set_auto_en, t_get_auto_en
global t_set_user_settings, t_get_no_think, t_get_temp_milli, t_get_turns
global t_set_app, t_set_app_tool, t_set_active_app, t_doc_write, t_lib_write
global t_mock_set_reply, t_mock_set_esc_at, t_mock_set_emit_think_e
global t_mock_reset_calls, t_mock_prefill_calls, t_mock_temp_count, t_mock_temp_at
global t_mock_prefill_len, t_mock_prefill_buf
global t_get_before_pos, t_get_after_pos, t_get_count, t_get_last_mode, t_get_sum_ptr, t_get_sum_len
global t_get_kv_started, t_get_need_im_end, t_get_stop_req
global t_guard_ptr

%include "hal/llm_ops.inc"
%include "os/theme.inc"
%include "os/chat_families.inc"
%include "os/doc_fs.inc"
%include "os/lib_fs.inc"
%include "os/compaction.inc"

; ----------------------------------------------------------------------------
; Minimal app_meta_ptr (matches os/app_fs.inc) and stubs for UI/engine hooks
; ----------------------------------------------------------------------------
app_meta_ptr:
    mov eax,edi
    shl rax,8
    lea rcx,[app_meta]
    add rax,rcx
    ret

; Production helper normally in agent_harness.inc: emits system prompt turn
agent_emit_sys_prompt:
    ; rdi=out_ids, rsi=rem_cap, edx=tools_en -> rax=tokens_written
    push rbx
    mov r8,rdi
    mov r9,rsi
    mov eax,edx
    lea rdx,[k_test_sys_tools]
    mov ecx,K_TEST_SYS_TOOLS_LEN
    test eax,eax
    jnz .go
    lea rdx,[k_test_sys_notools]
    mov ecx,K_TEST_SYS_NOTOOLS_LEN
.go:
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_SYSTEM
    call chat_fam_emit_turn
    pop rbx
    ret

agent_apply_temp:
    cvtsi2ss xmm0,dword [agent_temp_milli]
    divss xmm0,[k_f1000]
    movd edi,xmm0
    jmp llm_hal_set_temp

wm_bg_pump:
    inc dword [mock_pump_steps]
    mov eax,[mock_esc_at]
    test eax,eax
    jz .ret
    cmp eax,[mock_pump_steps]
    jne .ret
    mov byte [ag_stop_req],1
.ret:
    ret

tui_hud_refresh:
    ret

; Mock chat_store_save_chk(rsi=name, ecx=name_len, rdx=body, r8d=body_len) -> eax=0
chat_store_save_chk:
    push rbx
    push r12
    inc dword [mock_save_calls]
    mov r12d,ecx
    cmp r12d,31
    jbe .nm_ok
    mov r12d,31
.nm_ok:
    lea rdi,[mock_save_name]
    mov ecx,r12d
    rep movsb
    mov byte [rdi],0
    mov r12d,r8d
    cmp r12d,4095
    jbe .bd_ok
    mov r12d,4095
.bd_ok:
    mov [mock_save_len],r12d
    lea rdi,[mock_save_body]
    mov rsi,rdx
    mov ecx,r12d
    rep movsb
    mov byte [rdi],0
    xor eax,eax
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Mock LLM HAL implementation (1 token = 1 ASCII byte for ids < 256;
; special tokens >= 1000 so tests can inspect exact ChatML / Qwen framing!)
; ----------------------------------------------------------------------------
%define MOCK_TOK_IM_START   1000
%define MOCK_TOK_IM_END     1001
%define MOCK_TOK_THINK_S    1002
%define MOCK_TOK_THINK_E    1003

mock_reset:
    inc dword [mock_resets]
    mov qword [q35_hud_metrics+HM_CTX_POS],0
    ret

; u64 mock_encode(rdi=text, rsi=len, rdx=out_ids, rcx=max_ids) -> rax=count
mock_encode:
    xor eax,eax
    test rsi,rsi
    jz .done
    test rcx,rcx
    jz .done
    cmp rsi,rcx
    cmova rsi,rcx
.lp:
    movzx r8d,byte [rdi+rax]
    mov [rdx+rax*4],r8d
    inc rax
    cmp rax,rsi
    jb .lp
.done:
    ret

; (rax=bytes_ptr, rdx=len) mock_decode_piece(edi=tok_id)
mock_decode_piece:
    cmp edi,256
    jae .special
    mov [mock_piece_b],dil
    lea rax,[mock_piece_b]
    mov edx,1
    ret
.special:
    lea rax,[mock_piece_b]
    xor edx,edx
    ret

; void mock_prefill(rdi=ids_ptr, rsi=count)
; Records each prefill call's decoded bytes into mock_pf_buf[call_idx] (up to 4 calls)
mock_prefill:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    add [q35_hud_metrics+HM_CTX_POS],rsi
    mov ebx,[mock_prefills]
    inc dword [mock_prefills]
    cmp ebx,4
    jae .done
    ; Store decoded bytes into slot ebx (each slot = 16384 bytes)
    mov eax,ebx
    shl rax,14
    lea rdi,[mock_pf_bufs]
    add rdi,rax
    xor ecx,ecx                         ; out byte count
    xor edx,edx                         ; tok idx
.lp:
    cmp rdx,r13
    jae .fin
    cmp ecx,16380
    jae .fin
    mov eax,[r12+rdx*4]
    cmp eax,256
    jb .ascii
    ; Encode special tokens visibly: <S>, <E>, <T>, </T>
    cmp eax,MOCK_TOK_IM_START
    je .sp_s
    cmp eax,MOCK_TOK_IM_END
    je .sp_e
    cmp eax,MOCK_TOK_THINK_S
    je .sp_ts
    cmp eax,MOCK_TOK_THINK_E
    je .sp_te
    jmp .nxt
.sp_s:
    mov byte [rdi+rcx],'<'
    mov byte [rdi+rcx+1],'S'
    mov byte [rdi+rcx+2],'>'
    add ecx,3
    jmp .nxt
.sp_e:
    mov byte [rdi+rcx],'<'
    mov byte [rdi+rcx+1],'E'
    mov byte [rdi+rcx+2],'>'
    add ecx,3
    jmp .nxt
.sp_ts:
    mov byte [rdi+rcx],'<'
    mov byte [rdi+rcx+1],'T'
    mov byte [rdi+rcx+2],'>'
    add ecx,3
    jmp .nxt
.sp_te:
    mov byte [rdi+rcx],'<'
    mov byte [rdi+rcx+1],'/'
    mov byte [rdi+rcx+2],'T'
    mov byte [rdi+rcx+3],'>'
    add ecx,4
    jmp .nxt
.ascii:
    mov [rdi+rcx],al
    inc ecx
.nxt:
    inc rdx
    jmp .lp
.fin:
    mov byte [rdi+rcx],0
    lea rax,[mock_pf_lens]
    mov [rax+rbx*4],ecx
.done:
    pop r13
    pop r12
    pop rbx
    ret

mock_next_tok:
    ; If mock_emit_think_e != 0, emit MOCK_TOK_THINK_E once before reply bytes
    cmp byte [mock_emit_think_e],0
    je .from_reply
    mov byte [mock_emit_think_e],0
    mov eax,MOCK_TOK_THINK_E
    ret
.from_reply:
    mov ecx,[mock_reply_pos]
    cmp ecx,[mock_reply_len]
    jae .eos
    lea rax,[mock_reply_buf]
    movzx eax,byte [rax+rcx]
    inc dword [mock_reply_pos]
    ret
.eos:
    mov eax,MOCK_TOK_IM_END
    ret

mock_greedy_head:
    jmp mock_next_tok

mock_decode_step:
    inc qword [q35_hud_metrics+HM_CTX_POS]
    jmp mock_next_tok

mock_commit_last:
    inc qword [q35_hud_metrics+HM_CTX_POS]
    ret

mock_get_info:
    ret

mock_set_temp:
    mov eax,[mock_temp_cnt]
    cmp eax,16
    jae .done
    lea rcx,[mock_temps]
    mov [rcx+rax*4],edi
    inc dword [mock_temp_cnt]
.done:
    ret

; ----------------------------------------------------------------------------
; Exported C-callable test harness helpers
; ----------------------------------------------------------------------------
t_setup:
    push rbx
    ; Clear mock counters & state
    xor eax,eax
    mov [mock_resets],eax
    mov [mock_prefills],eax
    mov [mock_temp_cnt],eax
    mov [mock_reply_len],eax
    mov [mock_reply_pos],eax
    mov [mock_esc_at],eax
    mov [mock_pump_steps],eax
    mov byte [mock_emit_think_e],0
    mov byte [ag_stop_req],0
    mov byte [ag_tc_passthru],0
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    mov byte [agent_no_think],0
    mov byte [agent_effort],1
    mov dword [agent_temp_milli],600
    mov dword [wm_active_app],-1
    mov byte [chat_save_auto],0
    mov byte [fat_ok],1
    mov dword [mock_save_calls],0
    mov dword [mock_save_len],0
    mov byte [mock_save_name],0

    ; Zero q35_hud_metrics & app_meta
    lea rdi,[q35_hud_metrics]
    mov ecx,HM_STRUCT_SZ / 8
    rep stosq
    lea rdi,[app_meta]
    mov ecx,(APP_MAX_SLOTS * APP_META_SZ) / 8
    rep stosq

    ; Populate llm_ops_table
    lea rax,[mock_reset]
    mov [llm_ops_table+LLM_OPS_RESET],rax
    lea rax,[mock_encode]
    mov [llm_ops_table+LLM_OPS_ENCODE],rax
    lea rax,[mock_decode_piece]
    mov [llm_ops_table+LLM_OPS_DECODE_PIECE],rax
    lea rax,[mock_prefill]
    mov [llm_ops_table+LLM_OPS_PREFILL],rax
    lea rax,[mock_greedy_head]
    mov [llm_ops_table+LLM_OPS_GREEDY_HEAD],rax
    lea rax,[mock_decode_step]
    mov [llm_ops_table+LLM_OPS_DECODE_STEP],rax
    lea rax,[mock_commit_last]
    mov [llm_ops_table+LLM_OPS_COMMIT_LAST],rax
    lea rax,[mock_get_info]
    mov [llm_ops_table+LLM_OPS_GET_INFO],rax
    lea rax,[mock_set_temp]
    mov [llm_ops_table+LLM_OPS_SET_TEMP],rax

    ; Populate llm_info_cur with Qwen ChatML special tokens
    mov dword [llm_info_cur+LLM_INFO_TOK_IM_START],MOCK_TOK_IM_START
    mov dword [llm_info_cur+LLM_INFO_TOK_IM_END],MOCK_TOK_IM_END
    mov dword [llm_info_cur+LLM_INFO_TOK_THINK_S],MOCK_TOK_THINK_S
    mov dword [llm_info_cur+LLM_INFO_TOK_THINK_E],MOCK_TOK_THINK_E
    mov dword [llm_info_cur+LLM_INFO_FAMILY_ID],FAM_QWEN_CHATML
    mov dword [llm_info_cur+LLM_INFO_FLAGS],1

    ; Select Qwen ChatML family
    lea rdi,[k_test_arch]
    lea rsi,[k_test_name]
    xor edx,edx
    call chat_fam_select
    mov [agent_fam_ptr],rax

    call doc_fs_init
    call lib_fs_init
    call compact_init
    pop rbx
    ret

t_compact_init:         jmp compact_init
t_compact_clear_tail:   jmp compact_clear_tail
t_compact_threshold:    jmp compact_threshold
t_compact_should_auto:  jmp compact_should_auto
t_compact_gen_budget:   jmp compact_gen_budget

t_compact_parse_cmd:
    call compact_parse_cmd
    mov [last_focus_ptr],rdx
    mov [last_focus_len],ecx
    ret

t_parse_focus_ptr:
    mov rax,[last_focus_ptr]
    ret

t_parse_focus_len:
    mov eax,[last_focus_len]
    ret

t_tail_begin:           jmp compact_tail_begin_turn
t_tail_append:          jmp compact_tail_append_asst
t_tail_finish:          jmp compact_tail_finish_turn
t_tail_has:             movzx eax,byte [compact_tail_has]
                        ret
t_tail_usr_ptr:         lea rax,[compact_tail_usr]
                        ret
t_tail_usr_len:         mov eax,[compact_tail_usr_len]
                        ret
t_tail_ast_ptr:         lea rax,[compact_tail_ast]
                        ret
t_tail_ast_len:         mov eax,[compact_tail_ast_len]
                        ret

t_build_anchor:         jmp compact_build_anchor
t_build_req:            jmp compact_build_req
t_build_checkpoint:     jmp compact_build_checkpoint
t_compact_run:          jmp compact_run
t_restore_checkpoint:   jmp compact_restore_checkpoint
t_get_build_len:        mov eax,[compact_build_len]
                        ret
t_set_chat_save_auto:   mov [chat_save_auto],dil
                        ret
t_set_fat_ok:           mov [fat_ok],dil
                        ret
t_mock_save_calls:      mov eax,[mock_save_calls]
                        ret
t_mock_save_name:       lea rax,[mock_save_name]
                        ret
t_mock_save_body:       lea rax,[mock_save_body]
                        ret
t_mock_save_len:        mov eax,[mock_save_len]
                        ret

t_set_ctx:
    mov [q35_hud_metrics+HM_CTX_POS],rdi
    mov [q35_hud_metrics+HM_CTX_MAX],rsi
    ret

t_get_ctx_pos:
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    ret

t_set_kv_started:
    mov [agent_kv_started],dil
    ret

t_get_kv_started:
    movzx eax,byte [agent_kv_started]
    ret

t_set_need_im_end:
    mov [agent_need_im_end],dil
    ret

t_get_need_im_end:
    movzx eax,byte [agent_need_im_end]
    ret

t_get_stop_req:
    movzx eax,byte [ag_stop_req]
    ret

t_set_auto_en:
    mov [compact_auto_en],dil
    ret

t_get_auto_en:
    movzx eax,byte [compact_auto_en]
    ret

t_set_user_settings:
    ; (edi=no_think, esi=temp_milli, rdx=turns)
    mov [agent_no_think],dil
    mov [agent_temp_milli],esi
    mov [q35_hud_metrics+HM_TURNS],rdx
    ret

t_get_no_think:
    movzx eax,byte [agent_no_think]
    ret

t_get_temp_milli:
    mov eax,[agent_temp_milli]
    ret

t_get_turns:
    mov rax,[q35_hud_metrics+HM_TURNS]
    ret

t_set_app:
    ; (edi=slot, rsi=name_zstr, edx=lang)
    push rbx
    mov ebx,edx
    push rsi
    call app_meta_ptr
    mov rdi,rax
    xor eax,eax
    mov ecx,APP_META_SZ / 8
    rep stosq
    sub rdi,APP_META_SZ
    pop rsi
    mov [rdi+AM_LANG],ebx
    mov dword [rdi+AM_STATUS],APP_ST_READY
    xor ecx,ecx
.cp:
    cmp ecx,31
    jae .done
    mov al,[rsi+rcx]
    mov [rdi+AM_NAME+rcx],al
    test al,al
    jz .done
    inc ecx
    jmp .cp
.done:
    pop rbx
    ret

t_set_active_app:
    mov [wm_active_app],edi
    ret

t_set_app_tool:
    ; (edi=slot, esi=is_tool)
    push rbx
    mov ebx,esi
    call app_meta_ptr
    mov dword [rax+AM_HAS_CODE],1
    mov dword [rax+AM_TC_META+36],-1
    test ebx,ebx
    jz .not_t
    mov dword [rax+AM_TC_META+36],0
.not_t:
    pop rbx
    ret

t_doc_write:
    jmp doc_fs_write

t_lib_write:
    jmp lib_fs_write

t_mock_set_reply:
    ; (rdi=ptr, esi=len)
    cmp esi,8191
    jbe .ok
    mov esi,8191
.ok:
    mov [mock_reply_len],esi
    mov dword [mock_reply_pos],0
    mov ecx,esi
    mov rsi,rdi
    lea rdi,[mock_reply_buf]
    rep movsb
    mov byte [rdi],0
    ret

t_mock_set_esc_at:
    mov [mock_esc_at],edi
    mov dword [mock_pump_steps],0
    ret

t_mock_set_emit_think_e:
    mov [mock_emit_think_e],dil
    ret

t_mock_reset_calls:     mov eax,[mock_resets]
                        ret
t_mock_prefill_calls:   mov eax,[mock_prefills]
                        ret
t_mock_temp_count:      mov eax,[mock_temp_cnt]
                        ret
t_mock_temp_at:         lea rcx,[mock_temps]
                        mov eax,[rcx+rdi*4]
                        ret
t_mock_prefill_len:     lea rcx,[mock_pf_lens]
                        mov eax,[rcx+rdi*4]
                        ret
t_mock_prefill_buf:
    mov eax,edi
    shl rax,14
    lea rcx,[mock_pf_bufs]
    add rax,rcx
    ret

t_get_before_pos:       mov rax,[compact_before_pos]
                        ret
t_get_after_pos:        mov rax,[compact_after_pos]
                        ret
t_get_count:            mov rax,[compact_count]
                        ret
t_get_last_mode:        mov eax,[compact_last_mode]
                        ret
t_get_sum_ptr:          lea rax,[compact_sum_buf]
                        ret
t_get_sum_len:          mov eax,[compact_sum_len]
                        ret

t_guard_ptr:
    ; edi = 0..2
    cmp edi,0
    je .g0
    cmp edi,1
    je .g1
    lea rax,[guard_2]
    ret
.g0:
    lea rax,[guard_0]
    ret
.g1:
    lea rax,[guard_1]
    ret

section .rodata
%define GPU_CARD 'TestGPU'
%include "os/os_data.inc"
k_test_arch:            db 'qwen35moe',0
k_test_name:            db 'Qwen3.5-Test',0
k_test_sys_tools:       db 'SYS_TOOLS',0
K_TEST_SYS_TOOLS_LEN    equ ($ - k_test_sys_tools - 1)
k_test_sys_notools:     db 'SYS_PLAIN',0
K_TEST_SYS_NOTOOLS_LEN  equ ($ - k_test_sys_notools - 1)
align 4
k_f1000:                dd 1000.0

section .bss
alignb 64
llm_ops_table:          resb LLM_OPS_TABLE_SIZE
llm_info_cur:           resb 128
os_theme:               resb 96
q35_hud_metrics:        resb HM_STRUCT_SZ
agent_fam_ptr:          resq 1
wm_active_app:          resd 1
agent_temp_milli:       resd 1
agent_no_think:         resb 1
agent_effort:           resb 1
agent_kv_started:       resb 1
agent_need_im_end:      resb 1
ag_stop_req:            resb 1
ag_tc_passthru:         resb 1
mock_emit_think_e:      resb 1
mock_piece_b:           resb 1

alignb 8
last_focus_ptr:         resq 1
last_focus_len:         resd 1
mock_resets:            resd 1
mock_prefills:          resd 1
mock_temp_cnt:          resd 1
mock_temps:             resd 16
mock_reply_len:         resd 1
mock_reply_pos:         resd 1
mock_esc_at:            resd 1
mock_pump_steps:        resd 1
mock_pf_lens:           resd 4

app_meta:               resb APP_MAX_SLOTS * APP_META_SZ
doc_meta:               resb DOC_MAX_SLOTS * DOC_META_SZ
doc_pool:               resb DOC_MAX_SLOTS * DOC_TEXT_CAP
lib_meta:               resb LIB_MAX_SLOTS * LIB_META_SZ
lib_src_pool:           resb LIB_MAX_SLOTS * LIB_SRC_CAP

guard_0:                resb 64
%include "os/compaction_state.inc"
guard_1:                resb 64
agent_tok_ids:          resd AGENT_TOK_CAP
guard_2:                resb 64

mock_reply_buf:         resb 8192
mock_pf_bufs:           resb 4 * 16384
chat_save_auto:         resb 1
fat_ok:                 resb 1
alignb 4
mock_save_calls:        resd 1
mock_save_len:          resd 1
mock_save_name:         resb 32
mock_save_body:         resb 4096
