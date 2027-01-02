; ============================================================================
; os/compaction.inc - Anchored Context Compaction & Last-Turn Tail Buffer
;
; Solves context overflow on VRAM-bounded bare-metal models (2K..64K max_seq),
; including hybrid Gated DeltaNet + Full Attention architectures (Qwen3.5/3.6/4)
; whose recurrent state requires a clean reset + re-prefill.
;
; Routines (all SysV ABI, 100% PIC-safe):
;   compact_init()
;   compact_clear_tail()
;   compact_threshold(rdi=ctx_max) -> rax
;   compact_should_auto(rdi=ctx_pos, rsi=ctx_max) -> eax (0|1)
;   compact_gen_budget(rdi=ctx_pos, rsi=ctx_max, rdx=prompt_toks) -> rax
;   compact_parse_cmd(rdi=input_zstr) -> eax=action(0..5), rdx=focus_ptr, ecx=focus_len
;   compact_tail_begin_turn(rdi=user_zstr)
;   compact_tail_append_asst(rdi=bytes_ptr, esi=len)
;   compact_tail_finish_turn()
;   compact_build_anchor(rdi=out_buf, esi=cap) -> eax=len
;   compact_build_req(rdi=out_buf, esi=cap, rdx=focus_ptr, ecx=focus_len) -> eax=len
;   compact_build_checkpoint(rdi=out_buf, esi=cap, rdx=sum_ptr, ecx=sum_len, r8d=tools_en) -> eax=len
;   compact_out_cb(rdi=bytes_ptr, esi=len, rdx=ctx) -> eax (1=cont, 0=abort)
;   compact_run(rdi=focus_zstr_or_null, esi=tools_en) -> eax (0=none, 1=summary, 2=fallback)
; ============================================================================

%define COMPACT_SUM_CAP         4096
%define COMPACT_BUILD_CAP       12288
%define COMPACT_TAIL_USR_CAP    2048
%define COMPACT_TAIL_AST_CAP    6144
%define COMPACT_RESERVE_MAX     1536
%define COMPACT_GEN_CAP         768
%define COMPACT_GEN_SMALL       384
%define COMPACT_TEMP_F32        0x3e4ccccd  ; 0.2f (low-temp sampling, avoids greedy loops)
%ifndef TC_META_PC_TOOL
%define TC_META_PC_TOOL         36
%endif

; ----------------------------------------------------------------------------
; Internal bounded buffer helpers (rdi=dst, r14=end_excl, preserve r14)
; ----------------------------------------------------------------------------
cmp_put_bytes:
    ; rdi=dst, r14=end_excl, rsi=src, rcx=len -> rdi=new_dst
    cmp rdi,r14
    jae .done
    mov rax,r14
    sub rax,rdi
    cmp rcx,rax
    cmova rcx,rax
    test rcx,rcx
    jz .done
    cld
    rep movsb
.done:
    ret

cmp_put_zstr:
    ; rdi=dst, r14=end_excl, rsi=zstr -> rdi=new_dst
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

; Case-insensitive ASCII prefix match: rdi=a, rsi=b, ecx=len -> eax=1|0
cmp_ieq_n:
    xor eax,eax
    test ecx,ecx
    jz .eq
.lp:
    mov dl,[rdi]
    mov r8b,[rsi]
    cmp dl,'A'
    jb .d1
    cmp dl,'Z'
    ja .d1
    add dl,32
.d1:
    cmp r8b,'A'
    jb .d2
    cmp r8b,'Z'
    ja .d2
    add r8b,32
.d2:
    cmp dl,r8b
    jne .ret
    inc rdi
    inc rsi
    dec ecx
    jnz .lp
.eq:
    mov eax,1
.ret:
    ret

; ----------------------------------------------------------------------------
; Initialization & tail management
; ----------------------------------------------------------------------------
compact_init:
    mov byte [compact_auto_en],1
    mov byte [compact_in_progress],0
    mov dword [compact_sum_len],0
    mov dword [compact_build_len],0
    mov dword [compact_last_mode],0
    mov qword [compact_before_pos],0
    mov qword [compact_after_pos],0
    mov qword [compact_count],0
    mov byte [compact_sum_buf],0
    jmp compact_clear_tail

compact_clear_tail:
    mov byte [compact_tail_has],0
    mov byte [compact_tail_capturing],0
    mov dword [compact_tail_usr_len],0
    mov dword [compact_tail_ast_len],0
    mov byte [compact_tail_usr],0
    mov byte [compact_tail_ast],0
    ret

compact_tail_begin_turn:
    ; rdi = user_zstr
    push rbx
    mov byte [compact_tail_has],0
    mov byte [compact_tail_capturing],1
    mov dword [compact_tail_ast_len],0
    mov byte [compact_tail_ast],0
    xor ecx,ecx
    lea rbx,[compact_tail_usr]
    test rdi,rdi
    jz .fin
.lp:
    cmp ecx,COMPACT_TAIL_USR_CAP - 1
    jae .fin
    mov al,[rdi+rcx]
    test al,al
    jz .fin
    mov [rbx+rcx],al
    inc ecx
    jmp .lp
.fin:
    mov byte [rbx+rcx],0
    mov [compact_tail_usr_len],ecx
    pop rbx
    ret

compact_tail_append_asst:
    ; rdi = bytes_ptr, esi = len
    cmp byte [compact_tail_capturing],0
    je .ret
    test rdi,rdi
    jz .ret
    test esi,esi
    jz .ret
    mov eax,[compact_tail_ast_len]
    cmp eax,COMPACT_TAIL_AST_CAP - 1
    jae .ret
    mov edx,COMPACT_TAIL_AST_CAP - 1
    sub edx,eax
    cmp esi,edx
    cmova esi,edx
    mov ecx,esi
    mov rsi,rdi
    lea rdi,[compact_tail_ast]
    add rdi,rax
    add eax,ecx
    mov [compact_tail_ast_len],eax
    cld
    rep movsb
    mov byte [rdi],0
.ret:
    ret

compact_tail_finish_turn:
    mov byte [compact_tail_capturing],0
    mov byte [compact_tail_has],0
    cmp dword [compact_tail_usr_len],0
    je .ret
    cmp dword [compact_tail_ast_len],0
    je .ret
    mov byte [compact_tail_has],1
.ret:
    ret

; ----------------------------------------------------------------------------
; Watermark & generation budget math
; ----------------------------------------------------------------------------
compact_threshold:
    ; rdi = ctx_max -> rax = auto-compact trigger threshold
    xor eax,eax
    test rdi,rdi
    jz .ret
    ; pct80 = (ctx_max * 4) / 5
    mov rax,rdi
    shl rax,2
    xor edx,edx
    mov ecx,5
    div rcx
    ; resv = (ctx_max > COMPACT_RESERVE_MAX) ? (ctx_max - COMPACT_RESERVE_MAX) : (ctx_max / 2)
    mov rdx,rdi
    shr rdx,1
    cmp rdi,COMPACT_RESERVE_MAX
    jbe .cmp_min
    mov rcx,rdi
    sub rcx,COMPACT_RESERVE_MAX
    cmp rcx,rdx
    cmova rdx,rcx
.cmp_min:
    cmp rdx,rax
    cmovb rax,rdx
    ; Floor at ctx_max / 2
    mov rcx,rdi
    shr rcx,1
    cmp rax,rcx
    cmovb rax,rcx
.ret:
    ret

compact_should_auto:
    ; rdi = ctx_pos, rsi = ctx_max -> eax = 1 or 0
    xor eax,eax
    cmp byte [compact_auto_en],0
    je .ret
    cmp byte [agent_kv_started],0
    je .ret
    test rdi,rdi
    jz .ret
    test rsi,rsi
    jz .ret
    push rdi
    mov rdi,rsi
    call compact_threshold
    pop rdi
    cmp rdi,rax
    setae al
    movzx eax,al
.ret:
    ret

compact_gen_budget:
    ; rdi = ctx_pos, rsi = ctx_max, rdx = prompt_toks -> rax = max summary tokens (0 = fallback)
    xor eax,eax
    test rsi,rsi
    jz .ret
    mov rcx,rdi
    add rcx,rdx
    jc .ret
    add rcx,64
    jc .ret
    cmp rcx,rsi
    jae .ret
    mov rax,rsi
    sub rax,rcx
    cmp rax,96
    jb .zero
    mov ecx,COMPACT_GEN_CAP
    cmp rsi,4096
    ja .clamp
    mov ecx,COMPACT_GEN_SMALL
.clamp:
    cmp rax,rcx
    cmova rax,rcx
    ret
.zero:
    xor eax,eax
.ret:
    ret

; ----------------------------------------------------------------------------
; Slash command parser: /compact [auto [on|off] | <focus>]
; rdi = input_zstr -> eax = action (0=none,1=compact,2=auto-show,3=auto-on,4=auto-off,5=auto-usage)
;                     rdx = focus_ptr (or 0), ecx = focus_len
; ----------------------------------------------------------------------------
compact_parse_cmd:
    push rbx
    push r12
    mov r12,rdi
    lea rsi,[k_cmp_cmd]
    mov ecx,8
    call cmp_ieq_n
    test eax,eax
    jz .no_match
    mov al,[r12+8]
    test al,al
    jz .plain
    cmp al,' '
    jne .no_match

    ; Skip leading spaces after "/compact"
    lea rbx,[r12+8]
.sp1:
    cmp byte [rbx],' '
    jne .got_arg
    inc rbx
    jmp .sp1
.got_arg:
    ; Measure length & trim trailing spaces
    xor ecx,ecx
.len_lp:
    cmp byte [rbx+rcx],0
    je .trim_lp
    inc ecx
    jmp .len_lp
.trim_lp:
    test ecx,ecx
    jz .plain
    cmp byte [rbx+rcx-1],' '
    jne .chk_auto
    dec ecx
    jmp .trim_lp

.chk_auto:
    ; Check "auto" or "auto ..."
    cmp ecx,4
    jb .focus
    push rcx
    mov rdi,rbx
    lea rsi,[k_cmp_k_auto]
    mov ecx,4
    call cmp_ieq_n
    pop rcx
    test eax,eax
    jz .focus
    cmp ecx,4
    je .auto_show
    cmp byte [rbx+4],' '
    jne .focus

    ; Sub-argument after "auto "
    lea rdx,[rbx+4]
    sub ecx,4
.sp2:
    test ecx,ecx
    jz .auto_show
    cmp byte [rdx],' '
    jne .chk_onoff
    inc rdx
    dec ecx
    jmp .sp2
.chk_onoff:
    cmp ecx,2
    jne .chk_off
    push rcx
    push rdx
    mov rdi,rdx
    lea rsi,[k_cmp_k_on]
    mov ecx,2
    call cmp_ieq_n
    pop rdx
    pop rcx
    test eax,eax
    jz .auto_usage
    mov eax,3
    xor edx,edx
    xor ecx,ecx
    jmp .out
.chk_off:
    cmp ecx,3
    jne .auto_usage
    push rcx
    push rdx
    mov rdi,rdx
    lea rsi,[k_cmp_k_off]
    mov ecx,3
    call cmp_ieq_n
    pop rdx
    pop rcx
    test eax,eax
    jz .auto_usage
    mov eax,4
    xor edx,edx
    xor ecx,ecx
    jmp .out
.auto_show:
    mov eax,2
    xor edx,edx
    xor ecx,ecx
    jmp .out
.auto_usage:
    mov eax,5
    xor edx,edx
    xor ecx,ecx
    jmp .out

.focus:
    mov eax,1
    mov rdx,rbx
    jmp .out
.plain:
    mov eax,1
    xor edx,edx
    xor ecx,ecx
    jmp .out
.no_match:
    xor eax,eax
    xor edx,edx
    xor ecx,ecx
.out:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Deterministic RAM-FS anchor builder
; compact_build_anchor(rdi=out_buf, esi=cap) -> eax = bytes_written
; ----------------------------------------------------------------------------
compact_build_anchor:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    xor eax,eax
    test esi,esi
    jz .ret
    mov rbp,rdi                         ; orig out_buf
    mov eax,esi
    lea r14,[rdi+rax-1]                 ; end_excl (reserve 1 byte for NUL)

    lea rsi,[k_cmp_anc_apps]
    call cmp_put_zstr

    xor ebx,ebx                         ; slot = 0..15
    xor r12d,r12d                       ; app count
.app_lp:
    cmp ebx,APP_MAX_SLOTS
    jae .app_done
    push rdi
    mov edi,ebx
    call app_meta_ptr
    pop rdi
    cmp dword [rax+AM_LANG],0
    je .app_nxt
    test r12d,r12d
    jz .app_nm
    push rax
    lea rsi,[k_cmp_comma]
    call cmp_put_zstr
    pop rax
.app_nm:
    push rax
    lea rsi,[rax+AM_NAME]
    call cmp_put_zstr
    pop rax
    cmp dword [rax+AM_LANG],APP_LANG_C
    jne .app_inc
    cmp dword [rax+AM_HAS_CODE],1
    jne .app_inc
    cmp dword [rax+AM_TC_META+TC_META_PC_TOOL],0
    jl .app_inc
    lea rsi,[k_cmp_tool_tag]
    call cmp_put_zstr
.app_inc:
    inc r12d
.app_nxt:
    inc ebx
    jmp .app_lp
.app_done:
    test r12d,r12d
    jnz .chk_active
    lea rsi,[k_cmp_none]
    call cmp_put_zstr
    jmp .do_docs
.chk_active:
    mov eax,[wm_active_app]
    cmp eax,0
    jl .do_docs
    cmp eax,APP_MAX_SLOTS
    jae .do_docs
    push rdi
    mov edi,eax
    call app_meta_ptr
    pop rdi
    cmp dword [rax+AM_LANG],0
    je .do_docs
    push rax
    lea rsi,[k_cmp_active_pre]
    call cmp_put_zstr
    pop rax
    lea rsi,[rax+AM_NAME]
    call cmp_put_zstr
    lea rsi,[k_cmp_rparen]
    call cmp_put_zstr

.do_docs:
    lea rsi,[k_cmp_anc_docs]
    call cmp_put_zstr
    xor ebx,ebx
    xor r12d,r12d
.doc_lp:
    cmp ebx,DOC_MAX_SLOTS
    jae .doc_done
    push rdi
    mov edi,ebx
    call doc_meta_ptr
    pop rdi
    cmp byte [rax+DM_NAME],0
    je .doc_nxt
    test r12d,r12d
    jz .doc_nm
    push rax
    lea rsi,[k_cmp_comma]
    call cmp_put_zstr
    pop rax
.doc_nm:
    lea rsi,[rax+DM_NAME]
    call cmp_put_zstr
    inc r12d
.doc_nxt:
    inc ebx
    jmp .doc_lp
.doc_done:
    test r12d,r12d
    jnz .doc_nl
    lea rsi,[k_cmp_none]
    call cmp_put_zstr
.doc_nl:
    lea rsi,[k_cmp_nl]
    call cmp_put_zstr

    ; Optional Libs in RAM line (emitted only when at least one library exists)
    xor ebx,ebx
    xor r12d,r12d
.lib_lp:
    cmp ebx,LIB_MAX_SLOTS
    jae .lib_done
    push rdi
    mov edi,ebx
    call lib_meta_ptr
    pop rdi
    cmp byte [rax+LM_NAME],0
    je .lib_nxt
    push rax
    test r12d,r12d
    jnz .lib_sep
    lea rsi,[k_cmp_anc_libs]
    call cmp_put_zstr
    jmp .lib_nm
.lib_sep:
    lea rsi,[k_cmp_comma]
    call cmp_put_zstr
.lib_nm:
    pop rax
    push rax
    lea rsi,[rax+LM_NAME]
    call cmp_put_zstr
    pop rax
    cmp byte [rax+LM_DESC],0
    je .lib_inc
    push rax
    lea rsi,[k_cmp_lparen]
    call cmp_put_zstr
    pop rax
    lea rsi,[rax+LM_DESC]
    call cmp_put_zstr
    lea rsi,[k_cmp_rparen]
    call cmp_put_zstr
.lib_inc:
    inc r12d
.lib_nxt:
    inc ebx
    jmp .lib_lp
.lib_done:
    test r12d,r12d
    jz .anc_fin
    lea rsi,[k_cmp_nl]
    call cmp_put_zstr
.anc_fin:
    mov byte [rdi],0
    mov rax,rdi
    sub rax,rbp
.ret:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ----------------------------------------------------------------------------
; Compaction request & resumption checkpoint builders
; ----------------------------------------------------------------------------
compact_build_req:
    ; rdi=out_buf, esi=cap, rdx=focus_ptr, ecx=focus_len -> eax=len
    push rbx
    push rbp
    push r12
    push r13
    push r14
    xor eax,eax
    test esi,esi
    jz .ret
    mov rbp,rdi
    mov eax,esi
    lea r14,[rdi+rax-1]
    mov r12,rdx
    mov r13d,ecx

    lea rsi,[k_cmp_req_prompt]
    call cmp_put_zstr

    test r12,r12
    jz .fin
    test r13d,r13d
    jz .fin
    lea rsi,[k_cmp_focus_pre]
    call cmp_put_zstr
    mov rsi,r12
    mov ecx,r13d
    call cmp_put_bytes
    lea rsi,[k_cmp_nl]
    call cmp_put_zstr
.fin:
    mov byte [rdi],0
    mov rax,rdi
    sub rax,rbp
.ret:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


compact_build_checkpoint:
    ; rdi=out_buf, esi=cap, rdx=sum_ptr, ecx=sum_len, r8d=include_anchor(tools_en) -> eax=len
    push rbx
    push rbp
    push r12
    push r13
    push r14
    xor eax,eax
    test esi,esi
    jz .ret
    mov rbp,rdi
    mov eax,esi
    lea r14,[rdi+rax-1]
    mov r12,rdx
    mov r13d,ecx
    mov ebx,r8d                         ; include_anchor (tools_en)

    lea rsi,[k_cmp_cp_open]
    test ebx,ebx
    jnz .put_open
    lea rsi,[k_cmp_cp_open_chat]
.put_open:
    call cmp_put_zstr

    ; Append deterministic RAM-FS anchor only when tools are enabled
    test ebx,ebx
    jz .put_sum
    mov rax,r14
    sub rax,rdi
    inc rax                             ; include NUL slot for compact_build_anchor
    mov esi,eax
    push rdi
    call compact_build_anchor
    pop rdi
    add rdi,rax

    lea rsi,[k_cmp_nl]
    call cmp_put_zstr

.put_sum:
    test r12,r12
    jz .fb
    test r13d,r13d
    jz .fb
    mov rsi,r12
    mov ecx,r13d
    call cmp_put_bytes
    jmp .close
.fb:
    lea rsi,[k_cmp_fallback_note]
    test ebx,ebx
    jnz .put_fb
    lea rsi,[k_cmp_fallback_chat]
.put_fb:
    call cmp_put_zstr
.close:
    lea rsi,[k_cmp_cp_close]
    call cmp_put_zstr
    mov byte [rdi],0
    mov rax,rdi
    sub rax,rbp
.ret:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ----------------------------------------------------------------------------
; Silent output callback for summary capture (aborts if Esc sets ag_stop_req)
; ----------------------------------------------------------------------------
compact_out_cb:
    ; rdi=bytes_ptr, esi=len, rdx=ctx -> eax=1 continue / 0 abort
    cmp byte [ag_stop_req],0
    jne .abort
    test rdi,rdi
    jz .ok
    test esi,esi
    jz .ok
    mov eax,[compact_sum_len]
    cmp eax,COMPACT_SUM_CAP - 1
    jae .ok
    mov edx,COMPACT_SUM_CAP - 1
    sub edx,eax
    cmp esi,edx
    cmova esi,edx
    mov ecx,esi
    mov rsi,rdi
    lea rdi,[compact_sum_buf]
    add rdi,rax
    add eax,ecx
    mov [compact_sum_len],eax
    cld
    rep movsb
    mov byte [rdi],0
.ok:
    mov eax,1
    ret
.abort:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; Internal helper: trim leading/trailing ASCII whitespace in compact_sum_buf.
; Sets compact_sum_len to trimmed length (0 if whitespace-only).
; ----------------------------------------------------------------------------
cmp_trim_summary:
    push rbx
    mov ecx,[compact_sum_len]
    lea rbx,[compact_sum_buf]
    ; Trim trailing whitespace
.tr_lp:
    test ecx,ecx
    jz .empty
    mov al,[rbx+rcx-1]
    cmp al,' '
    je .tr_dec
    cmp al,9
    je .tr_dec
    cmp al,10
    je .tr_dec
    cmp al,13
    je .tr_dec
    jmp .lead
.tr_dec:
    dec ecx
    jmp .tr_lp
.lead:
    xor edx,edx
.ld_lp:
    cmp edx,ecx
    jae .empty
    mov al,[rbx+rdx]
    cmp al,' '
    je .ld_inc
    cmp al,9
    je .ld_inc
    cmp al,10
    je .ld_inc
    cmp al,13
    je .ld_inc
    jmp .shift
.ld_inc:
    inc edx
    jmp .ld_lp
.shift:
    sub ecx,edx
    test edx,edx
    jz .fin
    lea rsi,[rbx+rdx]
    mov rdi,rbx
    push rcx
    cld
    rep movsb
    pop rcx
.fin:
    mov byte [rbx+rcx],0
    mov [compact_sum_len],ecx
    pop rbx
    ret
.empty:
    mov dword [compact_sum_len],0
    mov byte [rbx],0
    pop rbx
    ret

; ----------------------------------------------------------------------------
; compact_run(rdi=focus_zstr_or_null, esi=tools_en) -> eax:
;   0 = nothing to compact (KV not started or empty)
;   1 = compacted with model-generated anchored summary
;   2 = compacted via deterministic fallback (no headroom / empty / Esc abort)
; ----------------------------------------------------------------------------
compact_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    ; [rsp+0]  = focus_zstr
    ; [rsp+8]  = tools_en (u32)
    ; [rsp+12] = saved agent_no_think (u8), ag_tc_passthru (u8), tail_capturing (u8)
    ; [rsp+16] = saved HM_TURNS (u64)
    ; [rsp+24] = before_pos (u64)
    ; [rsp+32] = ctx_max (u64)
    ; [rsp+40] = gen_budget (u64)
    ; [rsp+48] = temp_changed (u32)
    ; [rsp+56] = gen_count (u64)

    xor eax,eax
    cmp byte [compact_in_progress],0
    jne .ret
    cmp byte [agent_kv_started],0
    je .ret
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    test rax,rax
    jz .ret

    mov byte [compact_in_progress],1
    mov [rsp+0],rdi
    mov [rsp+8],esi
    mov [rsp+24],rax
    mov [compact_before_pos],rax
    mov rcx,[q35_hud_metrics+HM_CTX_MAX]
    mov [rsp+32],rcx

    mov al,[agent_no_think]
    mov [rsp+12],al
    mov al,[ag_tc_passthru]
    mov [rsp+13],al
    mov al,[compact_tail_capturing]
    mov [rsp+14],al
    mov rax,[q35_hud_metrics+HM_TURNS]
    mov [rsp+16],rax
    mov dword [rsp+48],0
    mov byte [compact_tail_capturing],0
    mov byte [ag_stop_req],0
    mov dword [compact_sum_len],0
    mov byte [compact_sum_buf],0

    ; Measure optional focus string length
    xor ecx,ecx
    mov rdx,[rsp+0]
    test rdx,rdx
    jz .req_build
.foc_len:
    cmp byte [rdx+rcx],0
    je .req_build
    inc ecx
    jmp .foc_len

.req_build:
    ; Build Phase 1 compaction request prompt in compact_build_buf
    lea rdi,[compact_build_buf]
    mov esi,COMPACT_BUILD_CAP
    call compact_build_req
    mov r12,rax                         ; req_len

    ; Encode Phase 1 prompt into agent_tok_ids
    lea rbx,[agent_tok_ids]
    mov r15,AGENT_TOK_CAP
    cmp byte [agent_need_im_end],0
    je .p1_user
    mov rdi,[agent_fam_ptr]
    mov rsi,rbx
    mov rdx,r15
    call chat_fam_emit_turn_close
    sub r15,rax
    shl rax,2
    add rbx,rax
.p1_user:
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_USER
    lea rdx,[compact_build_buf]
    mov rcx,r12
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax

    ; Open assistant turn with thinking FORCED OFF (no_think = 1)
    mov rdi,[agent_fam_ptr]
    mov esi,1
    mov rdx,rbx
    mov rcx,r15
    call chat_fam_emit_asst_open
    shl rax,2
    add rbx,rax

    lea rax,[agent_tok_ids]
    sub rbx,rax
    shr rbx,2                           ; prompt_toks

    ; Check headroom for Phase 1 LLM summarization
    mov rdi,[rsp+24]                    ; before_pos
    mov rsi,[rsp+32]                    ; ctx_max
    mov rdx,rbx                         ; prompt_toks
    call compact_gen_budget
    test rax,rax
    jz .phase2                          ; insufficient headroom -> deterministic fallback!
    mov [rsp+40],rax                    ; gen_budget

    ; Apply temporary low sampling temperature & disable thinking/passthru
    mov byte [agent_no_think],1
    mov byte [ag_tc_passthru],0
    mov edi,COMPACT_TEMP_F32
    call llm_hal_set_temp
    mov dword [rsp+48],1

    ; Prefill Phase 1 summarization prompt in live KV
    mov dword [q35_hud_metrics+HM_INFERRING],1
    xor edi,edi
    call tui_hud_refresh

    lea rdi,[agent_tok_ids]
    mov rsi,rbx
    call llm_hal_prefill

    mov dword [q35_hud_metrics+HM_INFERRING],2
    xor edi,edi
    call tui_hud_refresh

    ; Decode summary tokens into compact_sum_buf (bounded by gen_budget & ctx_max)
    mov qword [rsp+56],0
    call llm_hal_greedy_head
    mov r13d,eax
.dec_lp:
    cmp r13d,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .dec_done
    mov eax,[llm_info_cur+LLM_INFO_TOK_EOS]
    test eax,eax
    jz .chk_te
    cmp r13d,eax
    je .dec_done
.chk_te:
    mov eax,[llm_info_cur+LLM_INFO_TOK_THINK_E]
    test eax,eax
    jz .emit_tok
    cmp r13d,eax
    je .next_tok                        ; skip any stray </think> token
.emit_tok:
    mov edi,r13d
    call llm_hal_decode_piece           ; rax=ptr, rdx=len
    mov rdi,rax
    mov esi,edx
    xor edx,edx
    call compact_out_cb
    test eax,eax
    jz .dec_abort
.next_tok:
    inc qword [rsp+56]
    call wm_bg_pump
    cmp byte [ag_stop_req],0
    jne .dec_abort
    mov rax,[rsp+56]
    cmp rax,[rsp+40]
    jae .dec_done
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    inc rax
    cmp rax,[q35_hud_metrics+HM_CTX_MAX]
    jae .dec_done
    mov edi,r13d
    call llm_hal_decode_step
    mov r13d,eax
    jmp .dec_lp

.dec_abort:
    ; Esc pressed during compaction: discard partial summary & clear stop flag
    mov dword [compact_sum_len],0
    mov byte [compact_sum_buf],0
    mov byte [ag_stop_req],0
.dec_done:
    call cmp_trim_summary

.phase2:
    ; Restore temporary temperature / flags immediately
    mov al,[rsp+12]
    mov [agent_no_think],al
    mov al,[rsp+13]
    mov [ag_tc_passthru],al
    cmp dword [rsp+48],0
    je .no_t_rest
    call agent_apply_temp
.no_t_rest:
    mov dword [q35_hud_metrics+HM_INFERRING],0

    ; Determine mode: 1 if non-empty summary captured, else 2 (deterministic fallback)
    mov r14d,2
    cmp dword [compact_sum_len],0
    je .do_reset
    mov r14d,1
.do_reset:
    call llm_hal_reset
    mov byte [agent_kv_started],1
    mov byte [agent_need_im_end],0

    ; Build checkpoint text in compact_build_buf
    lea rdi,[compact_build_buf]
    mov esi,COMPACT_BUILD_CAP
    lea rdx,[compact_sum_buf]
    mov ecx,[compact_sum_len]
    mov r8d,[rsp+8]                     ; include_anchor = tools_en
    call compact_build_checkpoint
    mov r12,rax                         ; cp_len
    mov [compact_build_len],eax

    ; Compute safe prefill cap = min(AGENT_TOK_CAP, ctx_max - 64)
    mov r15,AGENT_TOK_CAP
    mov rax,[rsp+32]                    ; ctx_max
    cmp rax,128
    jbe .cap_ok
    sub rax,64
    cmp rax,r15
    cmovb r15,rax
.cap_ok:
    lea rbx,[agent_tok_ids]
    mov rbp,r15                         ; total cap saved in rbp

    ; 1. System prompt (same builder as agent_run_tui_turn)
    mov rdi,rbx
    mov rsi,r15
    mov edx,[rsp+8]                     ; tools_en
    call agent_emit_sys_prompt
    sub r15,rax
    shl rax,2
    add rbx,rax

    ; 2. Checkpoint as CHAT_ROLE_USER
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_USER
    lea rdx,[compact_build_buf]
    mov rcx,r12
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax

    ; 3. Brief CHAT_ROLE_ASSISTANT acknowledgement ("Understood.") for clean role alternation
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_ASSISTANT
    lea rdx,[k_cmp_ack]
    mov ecx,K_CMP_ACK_LEN
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax

    ; 4. Optional verbatim last-turn tail (only if ctx_max >= 4096 and total stays <= 60% of ctx_max)
    cmp byte [compact_tail_has],0
    je .do_prefill
    mov rax,[rsp+32]                    ; ctx_max
    cmp rax,4096
    jb .do_prefill
    ; Save rollback pointer in case tail would exceed 60% of ctx_max
    push rbx
    push r15
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_USER
    lea rdx,[compact_tail_usr]
    mov ecx,[compact_tail_usr_len]
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax

    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_ASSISTANT
    lea rdx,[compact_tail_ast]
    mov ecx,[compact_tail_ast_len]
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax

    ; Check total_toks <= (ctx_max * 3) / 5 (60%)
    lea rcx,[agent_tok_ids]
    mov rdx,rbx
    sub rdx,rcx
    shr rdx,2                           ; candidate total_toks
    mov rax,[rsp+32+16]                 ; ctx_max (2 pushes above rsp)
    imul rax,rax,3
    push rdx
    xor edx,edx
    mov ecx,5
    div rcx                             ; rax = 60% of ctx_max
    pop rdx
    cmp rdx,rax
    jbe .keep_tail
    ; Tail too big -> roll back to checkpoint-only
    pop r15
    pop rbx
    jmp .do_prefill
.keep_tail:
    add rsp,16

.do_prefill:
    lea rax,[agent_tok_ids]
    sub rbx,rax
    shr rbx,2                           ; total tokens to prefill
    mov dword [q35_hud_metrics+HM_INFERRING],1
    xor edi,edi
    call tui_hud_refresh

    lea rdi,[agent_tok_ids]
    mov rsi,rbx
    call llm_hal_prefill

    mov dword [q35_hud_metrics+HM_INFERRING],0
    mov rax,[rsp+16]                    ; restore HM_TURNS (compaction is not a chat turn)
    mov [q35_hud_metrics+HM_TURNS],rax
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    mov [compact_after_pos],rax
    inc qword [compact_count]
    mov [compact_last_mode],r14d

%ifdef USB_MSC
    ; If /checkpoint save on: update rolling 'latest' checkpoint on USB FAT
    cmp byte [chat_save_auto],0
    je .no_auto_save
    cmp byte [fat_ok],0
    je .no_auto_save
    mov r8d,[compact_build_len]
    test r8d,r8d
    jz .no_auto_save
    lea rsi,[k_cmp_latest]
    mov ecx,6
    lea rdx,[compact_build_buf]
    call chat_store_save_chk
.no_auto_save:
%endif

    xor edi,edi
    call tui_hud_refresh

    mov al,[rsp+14]
    mov [compact_tail_capturing],al
    mov byte [compact_in_progress],0
    mov eax,r14d
.ret:
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ----------------------------------------------------------------------------
; compact_restore_checkpoint(rdi=text_ptr, esi=text_len, edx=tools_en) -> eax=1|0
; Resets KV cache, restores a saved checkpoint into compact_build_buf, and
; prefills [system prompt] + [USER: checkpoint] + [ASSISTANT: "Understood."].
; ----------------------------------------------------------------------------
compact_restore_checkpoint:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    ; [rsp+0] = saved HM_TURNS
    ; [rsp+8] = tools_en (u32)
    ; [rsp+16] = ctx_max (u64)

    test rdi,rdi
    jz .fail
    test esi,esi
    jz .fail
    cmp esi,COMPACT_BUILD_CAP - 1
    jbe .len_ok
    mov esi,COMPACT_BUILD_CAP - 1
.len_ok:
    mov r12d,esi                        ; text_len
    mov [rsp+8],edx
    mov rax,[q35_hud_metrics+HM_TURNS]
    mov [rsp+0],rax
    mov rax,[q35_hud_metrics+HM_CTX_MAX]
    mov [rsp+16],rax

    ; Copy into compact_build_buf (skip copy if already aliased)
    lea rcx,[compact_build_buf]
    cmp rdi,rcx
    je .aliased
    mov rsi,rdi
    mov rdi,rcx
    mov ecx,r12d
    cld
    rep movsb
    mov byte [rdi],0
    jmp .copied
.aliased:
    mov byte [rcx+r12],0
.copied:
    mov [compact_build_len],r12d
    mov dword [compact_sum_len],0

    ; Reset KV and clear stale last-turn tail
    call llm_hal_reset
    call compact_clear_tail
    mov byte [agent_kv_started],1
    mov byte [agent_need_im_end],0

    ; Safe prefill cap = min(AGENT_TOK_CAP, ctx_max - 64)
    mov r15,AGENT_TOK_CAP
    mov rax,[rsp+16]
    cmp rax,128
    jbe .cap_ok
    sub rax,64
    cmp rax,r15
    cmovb r15,rax
.cap_ok:
    lea rbx,[agent_tok_ids]

    ; 1. System prompt
    mov rdi,rbx
    mov rsi,r15
    mov edx,[rsp+8]
    call agent_emit_sys_prompt
    sub r15,rax
    shl rax,2
    add rbx,rax

    ; 2. Loaded checkpoint as CHAT_ROLE_USER
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_USER
    lea rdx,[compact_build_buf]
    mov ecx,r12d
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax

    ; 3. Brief CHAT_ROLE_ASSISTANT acknowledgement
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_ASSISTANT
    lea rdx,[k_cmp_ack]
    mov ecx,K_CMP_ACK_LEN
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    shl rax,2
    add rbx,rax

    lea rax,[agent_tok_ids]
    sub rbx,rax
    shr rbx,2
    mov dword [q35_hud_metrics+HM_INFERRING],1
    xor edi,edi
    call tui_hud_refresh

    lea rdi,[agent_tok_ids]
    mov rsi,rbx
    call llm_hal_prefill

    mov dword [q35_hud_metrics+HM_INFERRING],0
    mov rax,[rsp+0]
    mov [q35_hud_metrics+HM_TURNS],rax
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    mov [compact_after_pos],rax
    xor edi,edi
    call tui_hud_refresh
    mov eax,1
    jmp .ret
.fail:
    xor eax,eax
.ret:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

k_cmp_latest:       db 'latest',0

; ----------------------------------------------------------------------------
; Read-only strings for compaction prompt, resumption checkpoint, and parser
; ----------------------------------------------------------------------------
k_cmp_cmd:          db '/compact',0
k_cmp_k_auto:       db 'auto',0
k_cmp_k_on:         db 'on',0
k_cmp_k_off:        db 'off',0
k_cmp_anc_apps:     db 'Apps in RAM: ',0
k_cmp_anc_docs:     db 10,'Docs in RAM: ',0
k_cmp_anc_libs:     db 'Libs in RAM: ',0
k_cmp_tool_tag:     db ' [tool]',0
k_cmp_active_pre:   db ' (active: ',0
k_cmp_lparen:       db ' (',0
k_cmp_rparen:       db ')',0
k_cmp_comma:        db ', ',0
k_cmp_none:         db 'none',0
k_cmp_nl:           db 10,0
k_cmp_focus_pre:    db 10,'Focus especially on: ',0
k_cmp_ack:          db 'Understood.',0
K_CMP_ACK_LEN       equ ($ - k_cmp_ack - 1)

k_cmp_req_prompt:
db 'CONTEXT COMPACTION - DO NOT continue the conversation, answer prior questions, or call any tools.',10
db 'Write ONLY a concise technical handoff for resuming this session. Keep older turns brief and recent turns detailed. If an earlier <compacted-summary> exists above, merge and update it (preserve still-relevant constraints; move finished items to Done). Do not write concluding remarks.',10,10
db 'Use these exact headings (write "none" if empty):',10
db '## Goal & Constraints',10
db '- User objective, explicit rules, and preferences.',10
db '## Progress',10
db '- Done: completed changes/apps/fixes.',10
db '- In Progress / Blocked: unfinished work or blockers.',10
db '## Decisions & Fixes',10
db '- Key choices, compiler/runtime errors hit, and what fixed or ruled them out.',10
db '## Active State',10
db '- App/doc/preview names, key functions, variables, or layout details currently in play.',10
db '## Next Steps',10
db '- Exact immediate next action to continue seamlessly.',10,0

k_cmp_cp_open:
db '<compacted-summary>',10
db 'This is an automatic handoff summarizing the earlier conversation to free context. Treat it as established background and continue naturally without mentioning this checkpoint. Before editing an app or doc, inspect it with app_read/doc_read if exact lines are needed.',10,10,0

k_cmp_cp_open_chat:
db '<compacted-summary>',10
db 'This is an automatic handoff summarizing the earlier conversation to free context. Treat it as established background and continue naturally without mentioning this checkpoint.',10,10,0

k_cmp_fallback_note:
db 'Summary unavailable (context limit or cancelled). Live RAM-FS state is listed above; use app_list, doc_read, and app_read to inspect existing apps or notes before modifying them.',0

k_cmp_fallback_chat:
db 'Summary unavailable (context limit or cancelled). Continue naturally from the user request and recent context.',0

k_cmp_cp_close:
db 10,'</compacted-summary>',0
