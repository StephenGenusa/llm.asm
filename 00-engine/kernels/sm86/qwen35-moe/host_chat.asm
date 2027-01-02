section .rodata
system_role: db 'system',10
user_role: db 'user',10
assistant_role: db 'assistant',10
muse_sys_role: db 'system'
muse_usr_role: db 'user'
muse_ast_role: db 'assistant'
muse_to_user: db ' to=user'
gemma_model_role: db 'model',10
lf: db 10
double_lf: db 10,10
prompt_default: db 'Name the capital of France.',0
clear_cmd: db '/clear',0
quit_cmd: db '/quit',0
stats_cmd: db '/stats',0
vision_cmd: db '/vision',0
img_clear_cmd: db '/image clear',0
img_cmd_prefix: db '/image ',0
vis_loaded_msg: db '[vision: encoded ',0
vis_toks_msg: db ' tokens]',10,0
vis_cleared_msg: db '[vision: cleared pending image]',10,0
vis_stat_off: db '[vision: disabled (pass --mmproj FILE)]',10,0
vis_stat_on: db '[vision: enabled | pending tokens = ',0
vis_stat_end: db ']',10,0
vis_err_msg: db '[vision: failed to encode image (load --mmproj first; supports BMP/PPM/PNG)]',10,0
stats_pos: db 'position = ',0
stats_max: db ' / ',0
stats_linear: db ', DeltaNet layers = ',0
stats_full: db ', KV layers = ',0
stats_bytes: db ', cache bytes reserved = ',0
stats_mtp: db ', mtp_acc = ',0
%ifdef ADAPTIVE_MTP
stats_skipped: db ', mtp_skipped = ',0
stats_end: db ', mtp_end_checks = ',0
%endif
stats_slash: db ' / ',0
capacity_msg: db 'Context capacity reached',10,0
file_open_err: db 'Cannot open input text file',10,0
file_read_err: db 'Failed reading input text file',10,0
file_big_err: db 'Input text file exceeds maximum size',10,0
turn_stats_hdr: db '[stats: ',0
turn_stats_tok: db ' tok | ',0
turn_stats_ttft: db ' tok/s | ttft ',0
turn_stats_ctx: db ' ms | ctx ',0
turn_stats_slash: db '/',0
turn_stats_end: db ']',10,0
ms_scale: dq 1.0e6
section .data
prefill_limit: dq 512
section .bss
ids_file: resq 1
prompt_text: resq 1
prompt_file: resq 1
system_text: resq 1
system_file: resq 1
sys_len_cur: resq 1
chat_mode: resb 1
raw_mode: resb 1
no_think: resb 1
encode_mode: resb 1
show_ids: resb 1
bench_mode: resb 1
dump_mode: resb 1
stats_mode: resb 1
input_line: resb TEXT_CAP+1
prompt_file_buf: resb TEXT_CAP
system_file_buf: resb TEXT_CAP
remaining: resq 1
next_id: resd 1
processed: resq 1
vis_split_off: resq 1
vis_wrap_ids: resd 8
chunk_input: resq 1
chunk_remaining: resq 1
chunk_sz: resq 1
timer: resq 1
turn_t0: resq 1
turn_t1: resq 1
turn_gen: resq 1
section .text
%macro PUSH_ID 1
    mov eax,[%1]
    stosd
%endmacro
%macro LITERAL 2
    mov esi,%1
    mov edx,%2
    call encode_text
%endmacro
; Read UTF-8 text file RDI into RSI (at most RDX bytes), NUL-terminate.
; Exits via fatal on open/read error or size > RDX.
read_text_file:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov r13,rsi
    mov r14,rdx
    call sys_openat_ro
    test rax,rax
    js .open_err
    mov r12,rax
    xor ebx,ebx
.read:
    mov rdx,r14
    inc rdx
    sub rdx,rbx
    lea rsi,[r13+rbx]
    mov rdi,r12
    xor eax,eax
    syscall
    cmp rax,-4
    je .read
    test rax,rax
    js .read_err
    jz .eof
    add rbx,rax
    cmp rbx,r14
    ja .too_big
    jmp .read
.eof:
    mov byte [r13+rbx],0
    mov rdi,r12
    call sys_close
    mov rax,rbx
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.too_big:
    mov rdi,r12
    call sys_close
    lea rdi,[file_big_err]
    jmp fatal
.read_err:
    mov rdi,r12
    call sys_close
    lea rdi,[file_read_err]
    jmp fatal
.open_err:
    lea rdi,[file_open_err]
    jmp fatal

load_cli_text_files:
    mov rdi,[prompt_file]
    test rdi,rdi
    jz .no_prompt_file
    lea rsi,[prompt_file_buf]
    mov edx,TEXT_CAP-64
    call read_text_file
    mov qword [prompt_text],prompt_file_buf
.no_prompt_file:
    mov rdi,[system_file]
    test rdi,rdi
    jz .no_system_file
    lea rsi,[system_file_buf]
    mov edx,TEXT_CAP-64
    call read_text_file
    mov qword [system_text],system_file_buf
.no_system_file:
    ret

build_turn:
    mov qword [sys_len_cur],0
    mov rdi,[ids_file]
    test rdi,rdi
    jnz read_ids
    lea rdi,[text_ids]
    cmp byte [raw_mode],0
    jne .content
    cmp byte [is_muse],0
    jne .muse_hdr
    cmp byte [gen_arch],0
    jne .gen_hdr
    cmp qword [position],0
    je .first
    PUSH_ID tok_end
    LITERAL lf,1
    jmp .user_hdr
.gen_hdr:
    ; Dispatch generic architecture chat template by probed special tokens
    cmp dword [tok_hdr_start],-1
    jne .gen_llama3_hdr
    cmp dword [tok_sot],-1
    jne .gen_gemma_hdr
    cmp dword [tok_inst_start],-1
    jne .gen_mistral_hdr
    cmp dword [tok_harmony_end],-1
    jne .gen_harmony_hdr
    cmp dword [tok_start],0
    jne .gen_chatml_hdr
    ; Plain/base model fallback (e.g. Llama 2 SPM): optional BOS on first turn
    cmp qword [position],0
    jne .gen_plain_go
    cmp byte [tok_add_bos],0
    je .gen_plain_go
    PUSH_ID tok_bos
.gen_plain_go:
    mov [out_end],rdi
    jmp .content
.gen_chatml_hdr:
    cmp qword [position],0
    je .first
    PUSH_ID tok_end
    LITERAL lf,1
    jmp .user_hdr
.gen_llama3_hdr:
    cmp qword [position],0
    je .gen_l3_first
    PUSH_ID tok_end
    jmp .gen_l3_usr
.gen_l3_first:
    cmp dword [tok_bos],0
    je .gen_l3_nosys_bos
    PUSH_ID tok_bos
.gen_l3_nosys_bos:
    mov rax,[system_text]
    test rax,rax
    jz .gen_l3_usr
    cmp byte [rax],0
    je .gen_l3_usr
    push rdi
    mov rdi,rax
    call str_len
    pop rdi
    cmp rax,TEXT_CAP-64
    ja bad_vocab
    mov [sys_len_cur],rax
    PUSH_ID tok_hdr_start
    LITERAL muse_sys_role,6
    PUSH_ID tok_hdr_end
    LITERAL double_lf,2
    mov rsi,[system_text]
    mov rdx,[sys_len_cur]
    call encode_text
    PUSH_ID tok_end
.gen_l3_usr:
    PUSH_ID tok_hdr_start
    LITERAL muse_usr_role,4
    PUSH_ID tok_hdr_end
    LITERAL double_lf,2
    mov [out_end],rdi
    jmp .content
.gen_gemma_hdr:
    cmp qword [position],0
    je .gen_gm_first
    PUSH_ID tok_eot_gemma
    LITERAL lf,1
    jmp .gen_gm_usr
.gen_gm_first:
    cmp dword [tok_bos],0
    je .gen_gm_usr
    PUSH_ID tok_bos
.gen_gm_usr:
    PUSH_ID tok_sot
    LITERAL user_role,5
    cmp qword [position],0
    jne .gen_gm_done
    mov rax,[system_text]
    test rax,rax
    jz .gen_gm_done
    cmp byte [rax],0
    je .gen_gm_done
    push rdi
    mov rdi,rax
    call str_len
    pop rdi
    cmp rax,TEXT_CAP-64
    ja bad_vocab
    mov [sys_len_cur],rax
    mov rsi,[system_text]
    mov rdx,[sys_len_cur]
    call encode_text
    LITERAL double_lf,2
.gen_gm_done:
    mov [out_end],rdi
    jmp .content
.gen_mistral_hdr:
    cmp qword [position],0
    je .gen_mi_first
    PUSH_ID tok_eos
    jmp .gen_mi_usr
.gen_mi_first:
    cmp dword [tok_bos],0
    je .gen_mi_usr
    PUSH_ID tok_bos
.gen_mi_usr:
    PUSH_ID tok_inst_start
    cmp qword [position],0
    jne .gen_mi_done
    mov rax,[system_text]
    test rax,rax
    jz .gen_mi_done
    cmp byte [rax],0
    je .gen_mi_done
    push rdi
    mov rdi,rax
    call str_len
    pop rdi
    cmp rax,TEXT_CAP-64
    ja bad_vocab
    mov [sys_len_cur],rax
    mov rsi,[system_text]
    mov rdx,[sys_len_cur]
    call encode_text
    LITERAL double_lf,2
.gen_mi_done:
    mov [out_end],rdi
    jmp .content
.gen_harmony_hdr:
    ; OpenAI Harmony format (gpt-oss): <|start|>user<|message|>{prompt}<|end|><|start|>assistant
    cmp qword [position],0
    je .gen_hm_first
    PUSH_ID tok_harmony_end
    jmp .gen_hm_usr
.gen_hm_first:
    mov rax,[system_text]
    test rax,rax
    jz .gen_hm_usr
    cmp byte [rax],0
    je .gen_hm_usr
    push rdi
    mov rdi,rax
    call str_len
    pop rdi
    cmp rax,TEXT_CAP-64
    ja bad_vocab
    mov [sys_len_cur],rax
    PUSH_ID tok_start
    LITERAL muse_sys_role,6
    PUSH_ID tok_message
    mov rsi,[system_text]
    mov rdx,[sys_len_cur]
    call encode_text
    PUSH_ID tok_harmony_end
.gen_hm_usr:
    PUSH_ID tok_start
    LITERAL muse_usr_role,4
    PUSH_ID tok_message
    mov [out_end],rdi
    jmp .content
.muse_hdr:
    cmp qword [position],0
    je .muse_first
    PUSH_ID tok_end
    jmp .muse_user_hdr
.muse_first:
    PUSH_ID tok_bos
    mov rax,[system_text]
    test rax,rax
    jz .muse_user_hdr
    cmp byte [rax],0
    je .muse_user_hdr
    mov rdi,rax
    call str_len
    cmp rax,TEXT_CAP-64
    ja bad_vocab
    mov [sys_len_cur],rax
    lea rdi,[text_ids]
    PUSH_ID tok_bos
    PUSH_ID tok_start
    LITERAL muse_sys_role,6
    PUSH_ID tok_message
    mov rsi,[system_text]
    mov rdx,[sys_len_cur]
    call encode_text
    PUSH_ID tok_end
.muse_user_hdr:
    PUSH_ID tok_start
    LITERAL muse_usr_role,4
    PUSH_ID tok_message
    mov [out_end],rdi
    jmp .content
.first:
    mov rax,[system_text]
    test rax,rax
    jz .user_hdr
    cmp byte [rax],0
    je .user_hdr
    mov rdi,rax
    call str_len
    cmp rax,TEXT_CAP-64
    ja bad_vocab
    mov [sys_len_cur],rax
    lea rdi,[text_ids]
    PUSH_ID tok_start
    LITERAL system_role,7
    mov rsi,[system_text]
    mov rdx,[sys_len_cur]
    call encode_text
    PUSH_ID tok_end
    LITERAL lf,1
.user_hdr:
    PUSH_ID tok_start
    LITERAL user_role,5
.content:
%ifdef Q4_MIXED
    ; BEGIN carries a counted byte string in both slot protocols.
    mov eax,[slot_req+8]
    cmp byte [slots_on],0
    jne .have_length
%endif
    mov rdi,[prompt_text]
    call str_len
%ifdef Q4_MIXED
.have_length:
%endif
    cmp rax,TEXT_CAP-64
    ja bad_vocab
    mov rcx,rax
    add rcx,[sys_len_cur]
    cmp rcx,TEXT_CAP-64
    ja bad_vocab
    mov rdx,rax
    lea rdi,[text_ids]
    mov qword [vis_split_off],0
    cmp byte [raw_mode],0
    je .user_content
    mov rsi,[prompt_text]
    call encode_raw
    jmp .done
.user_content:
    mov rdi,[out_end]
    mov rax,rdi
    lea rcx,[text_ids]
    sub rax,rcx
    shr rax,2
    mov [vis_split_off],rax
.encode:
    mov rsi,[prompt_text]
    call encode_text
    cmp byte [raw_mode],0
    jne .done
    cmp byte [is_muse],0
    jne .muse_close
    cmp byte [gen_arch],0
    jne .gen_close
    PUSH_ID tok_end
    LITERAL lf,1
    PUSH_ID tok_start
    LITERAL assistant_role,10
    PUSH_ID tok_think
    cmp byte [no_think],0
    je .think
    LITERAL double_lf,2
    PUSH_ID tok_think_end
    LITERAL double_lf,2
    jmp .done
.gen_close:
    cmp dword [tok_hdr_start],-1
    jne .gen_l3_close
    cmp dword [tok_sot],-1
    jne .gen_gm_close
    cmp dword [tok_inst_start],-1
    jne .gen_mi_close
    cmp dword [tok_harmony_end],-1
    jne .gen_hm_close
    cmp dword [tok_start],0
    je .done
    ; ChatML generic (only push <think> if both tokens exist in vocab)
    PUSH_ID tok_end
    LITERAL lf,1
    PUSH_ID tok_start
    LITERAL assistant_role,10
    cmp dword [tok_think],0
    je .done
    cmp dword [tok_think_end],0
    je .done
    PUSH_ID tok_think
    cmp byte [no_think],0
    je .think
    LITERAL double_lf,2
    PUSH_ID tok_think_end
    LITERAL double_lf,2
    jmp .done
.gen_l3_close:
    PUSH_ID tok_end
    PUSH_ID tok_hdr_start
    LITERAL muse_ast_role,9
    PUSH_ID tok_hdr_end
    LITERAL double_lf,2
    jmp .done
.gen_gm_close:
    PUSH_ID tok_eot_gemma
    LITERAL lf,1
    PUSH_ID tok_sot
    LITERAL gemma_model_role,6
    jmp .done
.gen_mi_close:
    PUSH_ID tok_inst_end
    jmp .done
.gen_hm_close:
    PUSH_ID tok_harmony_end
    PUSH_ID tok_start
    LITERAL muse_ast_role,9
    jmp .done
.think:
    LITERAL lf,1
    jmp .done
.muse_close:
    PUSH_ID tok_end
    PUSH_ID tok_start
    LITERAL muse_ast_role,9
    cmp byte [no_think],0
    je .done
    LITERAL muse_to_user,8
    PUSH_ID tok_message
.done:
    sub rdi,text_ids
    shr rdi,2
    mov [processed],rdi
    ret
; Preserve the exact final state after every complete chunk.
prefill_ids:
    mov [chunk_input],rsi
    mov [chunk_remaining],rdx
%ifdef PAGED_KV
    ; The whole prompt is known. Cover it once without changing the
    ; arithmetic chunk boundaries; forward still checks every chunk.
    cmp rdx,[prefill_limit]
    jbe .loop
    mov rdi,[position]
    add rdi,rdx
    jc .loop
    cmp rdi,[max_seq]
    ja .loop
    call kv_cover
%endif
.loop:
    mov rdx,[chunk_remaining]
    test rdx,rdx
    jz .done
    mov rax,[prefill_limit]
    cmp rdx,rax
    cmova rdx,rax
    mov [chunk_sz],rdx
    mov rsi,[chunk_input]
    call forward
    mov rax,[chunk_sz]
    sub [chunk_remaining],rax
    shl rax,2
    add [chunk_input],rax
    jmp .loop
.done:
    ret

; Prefill precomputed GPU vision embeddings: RSI = gpu_va ([RDX, dim] f32), RDX = n_toks
prefill_embeds:
    push rbx
    push r12
    push r13
    mov r12,rsi                     ; cur_va
    mov r13,rdx                     ; remaining toks
.pe_lp:
    test r13,r13
    jz .pe_done
    mov rbx,[prefill_limit]
    cmp r13,rbx
    cmovb rbx,r13                   ; chunk_toks
    mov [vis_inject_va],r12
    xor esi,esi
    mov rdx,rbx
    call forward
    mov qword [vis_inject_va],0
    sub r13,rbx
    mov rax,rbx
    imul rax,[dim]
    shl rax,2
    add r12,rax
    jmp .pe_lp
.pe_done:
    mov qword [vis_inject_va],0
    pop r13
    pop r12
    pop rbx
    ret

; Prefill current turn (text_ids[0..processed]), splicing pending vision embeddings at vis_split_off.
prefill_turn_with_vision:
    cmp dword [vis_pending_toks],0
    jne .with_vis
    lea rsi,[text_ids]
    mov rdx,[processed]
    jmp prefill_ids
.with_vis:
    ; 1. Prefill turn header text_ids[0..vis_split_off)
    mov rdx,[vis_split_off]
    test rdx,rdx
    jz .vis_open
    lea rsi,[text_ids]
    call prefill_ids
.vis_open:
    ; 2. Emit <start_of_image> or <|vision_start|> wrapper
    lea rdi,[vis_wrap_ids]
    cmp dword [vis_proj_type],VIS_PROJ_GEMMA3
    jne .vo_q3
    ; Gemma 3: "\n\n" + <start_of_image>
    LITERAL double_lf,2
    cmp dword [tok_vis_start],-1
    je .vo_send
    PUSH_ID tok_vis_start
    jmp .vo_send
.vo_q3:
    cmp dword [tok_vis_start],-1
    je .vo_send
    PUSH_ID tok_vis_start
.vo_send:
    lea rsi,[vis_wrap_ids]
    mov rdx,rdi
    sub rdx,rsi
    shr rdx,2
    test rdx,rdx
    jz .vis_emb
    call prefill_ids
.vis_emb:
    ; 3. Prefill GPU vision embeddings!
    mov rsi,[vis_emb_va]
    mov edx,[vis_pending_toks]
    call prefill_embeds
    mov dword [vis_pending_toks],0
    ; 4. Emit <end_of_image>\n\n or <|vision_end|> wrapper
    lea rdi,[vis_wrap_ids]
    cmp dword [tok_vis_end],-1
    je .vc_nl
    PUSH_ID tok_vis_end
.vc_nl:
    cmp dword [vis_proj_type],VIS_PROJ_GEMMA3
    jne .vc_send
    LITERAL double_lf,2
.vc_send:
    lea rsi,[vis_wrap_ids]
    mov rdx,rdi
    sub rdx,rsi
    shr rdx,2
    test rdx,rdx
    jz .vis_tail
    call prefill_ids
.vis_tail:
    ; 5. Prefill remaining user text + turn close + assistant open
    mov rcx,[vis_split_off]
    mov rdx,[processed]
    sub rdx,rcx
    test rdx,rdx
    jz .vt_done
    lea rsi,[text_ids+rcx*4]
    call prefill_ids
.vt_done:
    ret
run_turn:
    cmp dword [temperature],0
    jne run_sampled_turn
%macro RUN_TURN 1
    call build_turn
    mov qword [turn_t0],0
    mov qword [turn_t1],0
    mov qword [turn_gen],0
    mov rax,[max_seq]
    sub rax,[position]
    mov rcx,[processed]
    mov edx,[vis_pending_toks]
    add rcx,rdx
    add rcx,8
    cmp rax,rcx
    jb .full
    cmp qword [processed],0
    je .end
    ; Always populate sample_history[position..] (clamped to 131072) for repeat_penalty & SuffixDrafter
    cmp dword [vis_pending_toks],0
    jne .skip_hist_pf
    mov rdi,[position]
    mov rcx,[processed]
    lea rax,[rdi+rcx]
    cmp rax,131072
    ja .skip_hist_pf
    lea rdi,[sample_history+rdi*4]
    mov rsi,text_ids
    rep movsd
.skip_hist_pf:
    call sys_clock_ns
    mov [turn_t0],rax
    call prefill_turn_with_vision
    mov rax,[gen_count]
    mov [remaining],rax
    test rax,rax
    jz .end
    mov rax,[position]
    cmp rax,[max_seq]
    jae .full
%if %1
    call project_head
%ifdef RESIDENT_TOP2
    cmp qword [resident_pairs],0
    je .no_draw
    call emit_resident_top2
.no_draw:
%endif
    call flush_graph
    call sample_logits
%else
    call greedy_head
%endif
.decode_got:
    mov [next_id],eax
    cmp qword [turn_t1],0
    jne .got_t1
    call sys_clock_ns
    mov [turn_t1],rax
    mov eax,[next_id]
.got_t1:
    cmp eax,[tok_end]
    je .end
    cmp byte [is_muse],0
    jne .chk_eos_stop
    cmp byte [gen_arch],0
    je .not_muse_eos
    cmp dword [tok_eot_gemma],-1
    je .chk_eos_stop
    cmp eax,[tok_eot_gemma]
    je .end
.chk_eos_stop:
    cmp eax,[tok_eos]
    je .end
.not_muse_eos:
    inc qword [turn_gen]
    cmp byte [show_ids],0
    jne .id
    mov edi,eax
    call write_token
    jmp .commit
.id:
    mov edi,eax
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
.commit:
    mov rcx,[position]
    cmp rcx,131072
    jae .skip_hist_tok
    mov eax,[next_id]
    mov [sample_history+rcx*4],eax
.skip_hist_tok:
    dec qword [remaining]
    jz .commit_last
    mov rax,[position]
    inc rax
    cmp rax,[max_seq]
    jae .commit_full
    mov edi,[next_id]
    call decode_step_and_head
%if %1
    call sample_logits
%endif
    jmp .decode_got
.commit_last:
    lea rsi,[next_id]
    mov edx,1
    call forward
    jmp .end
.commit_full:
    lea rsi,[next_id]
    mov edx,1
    call forward
.full:
    lea rdi,[capacity_msg]
    call sys_write_str
.end:
    lea rdi,[newline]
    call sys_write_str
    cmp byte [stats_mode],0
    jne print_turn_stats
    ret
%endmacro
    RUN_TURN 0
run_sampled_turn:
    RUN_TURN 1

print_turn_stats:
    push rbx
    push r12
    push r13
    call sys_clock_ns
    mov rbx,rax
    mov edi,2
    lea rsi,[turn_stats_hdr]
    call write_cstr
    mov edi,2
    mov rsi,[turn_gen]
    call write_u64
    mov edi,2
    lea rsi,[turn_stats_tok]
    call write_cstr
    mov r12,[turn_gen]
    xorpd xmm0,xmm0
    test r12,r12
    jz .emit_tps
    mov r13,rbx
    sub r13,[turn_t1]
    cmp r13,1
    jge .dt_ok
    mov r13d,1
.dt_ok:
    cvtsi2sd xmm0,r12
    mulsd xmm0,[seconds_scale]
    cvtsi2sd xmm1,r13
    divsd xmm0,xmm1
.emit_tps:
    mov edi,2
    call write_f64_2dp
    mov edi,2
    lea rsi,[turn_stats_ttft]
    call write_cstr
    xorpd xmm0,xmm0
    mov rax,[turn_t0]
    test rax,rax
    jz .emit_ttft
    mov r13,[turn_t1]
    test r13,r13
    cmovz r13,rbx
    sub r13,rax
    js .emit_ttft
    cvtsi2sd xmm0,r13
    divsd xmm0,[ms_scale]
.emit_ttft:
    mov edi,2
    call write_f64_2dp
    mov edi,2
    lea rsi,[turn_stats_ctx]
    call write_cstr
    mov edi,2
    mov rsi,[position]
    call write_u64
    mov edi,2
    lea rsi,[turn_stats_slash]
    call write_cstr
    mov edi,2
    mov rsi,[max_seq]
    call write_u64
    mov edi,2
    lea rsi,[turn_stats_end]
    call write_cstr
    pop r13
    pop r12
    pop rbx
    ret
chat_loop:
    mov qword [prompt_text],input_line
.read:
    xor ebx,ebx
.byte:
    xor eax,eax
    xor edi,edi
    lea rsi,[input_line+rbx]
    mov edx,1
    syscall
    cmp eax,-4
    je .byte
    test eax,eax
    js bad_vocab
    jz .eof
    cmp byte [rsi],10
    je .line
    inc ebx
    cmp ebx,TEXT_CAP-32
    jae bad_vocab
    jmp .byte
.eof:
    test ebx,ebx
    jz success
.line:
    mov byte [input_line+rbx],0
    test ebx,ebx
    jz .read
%macro COMMAND 2
    mov edi,input_line
    mov esi,%1
    call str_eq
    test eax,eax
    jnz %2
%endmacro
    COMMAND quit_cmd,success
    COMMAND clear_cmd,.clear
    COMMAND stats_cmd,.stats
    COMMAND vision_cmd,.vision
    COMMAND img_clear_cmd,.img_clear
    ; Check "/image <path>" prefix in interactive --chat
    cmp ebx,8
    jb .chat_turn
    lea rsi,[input_line]
    cmp dword [rsi],'/ima'
    jne .chat_turn
    cmp word [rsi+4],'ge'
    jne .chat_turn
    cmp byte [rsi+6],' '
    jne .chat_turn
    lea rdi,[input_line+7]
    call vis_encode_image_file
    test rax,rax
    js .img_fail
    mov [vis_pending_toks],eax
    lea rdi,[vis_loaded_msg]
    call sys_write_str
    mov edi,[vis_pending_toks]
    call sys_print_u64
    lea rdi,[vis_toks_msg]
    call sys_write_str
    jmp .read
.img_fail:
    lea rdi,[vis_err_msg]
    call sys_write_str
    jmp .read
.img_clear:
    mov dword [vis_pending_toks],0
    lea rdi,[vis_cleared_msg]
    call sys_write_str
    jmp .read
.vision:
    cmp byte [vis_ready],0
    jne .vis_on
    lea rdi,[vis_stat_off]
    call sys_write_str
    jmp .read
.vis_on:
    lea rdi,[vis_stat_on]
    call sys_write_str
    mov edi,[vis_pending_toks]
    call sys_print_u64
    lea rdi,[vis_stat_end]
    call sys_write_str
    jmp .read
.chat_turn:
    call run_turn
    jmp .read
.clear:
    call clear_state
.stats:
    lea rdi,[stats_pos]
    call sys_write_str
    mov rdi,[position]
    call sys_print_u64
    mov edi,stats_max
    call sys_write_str
    mov rdi,[max_seq]
    call sys_print_u64
    mov edi,stats_linear
    call sys_write_str
    mov rdi,[nlinear]
    call sys_print_u64
    mov edi,stats_full
    call sys_write_str
    mov r12,[nlayer]
    sub r12,[nlinear]
    mov rdi,r12
    call sys_print_u64
    mov edi,stats_bytes
    call sys_write_str
    mov rax,[kv_bytes]
%ifdef PAGED_KV
    cmp qword [kv_span],0
    cmovne rax,[kv_backed]
%endif
    imul rax,r12
    lea r12,[rax*2]
    mov rdi,[ssm_bytes]
    add rdi,[conv_bytes]
    imul rdi,[nlinear]
    add rdi,r12
%ifndef SASS_SM120
    add rdi,[q4_idx_state_bytes]
%endif
    call sys_print_u64
    cmp byte [mtp_ready],0
    je .stats_nl
    lea rdi,[stats_mtp]
    call sys_write_str
    mov rdi,[mtp_draft_acc]
    call sys_print_u64
    lea rdi,[stats_slash]
    call sys_write_str
    mov rdi,[mtp_draft_rounds]
    call sys_print_u64
%ifdef ADAPTIVE_MTP
    mov edi,stats_skipped
    call sys_write_str
    mov rdi,[mtp_skipped]
    call sys_print_u64
    mov edi,stats_end
    call sys_write_str
    mov rdi,[mtp_end_checks]
    call sys_print_u64
%endif
.stats_nl:
    lea rdi,[newline]
    call sys_write_str
    jmp .read
tokenize_only:
    call build_turn
    xor r12d,r12d
.loop:
    cmp r12,[processed]
    je success
    mov edi,[text_ids+r12*4]
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
    inc r12
    jmp .loop
section .rodata
test_pp128: db 'pp128 ',0
test_pp512: db 'pp512 ',0
test_tg64: db 'tg64 ',0
test_tg128: db 'tg128 ',0
elapsed_label: db ' ns, ',0
rate_label: db ' tok/s',10,0
seconds_scale: dq 1.0e9
section .text
; Separate the timed runs from model loading, cache reset and warmup.
benchmark:
    mov rdi,text_ids
    mov r8d,1
    mov ecx,512
    ; Sample the full vocabulary so prefill exercises diverse expert routes.
.random_id:
    imul r8d,r8d,1664525
    add r8d,1013904223
    mov eax,r8d
    mul dword [vocab]
    mov eax,edx
    stosd
    loop .random_id
    mov rsi,text_ids
    mov edx,1
    call forward
    call greedy_head
%macro PP 2
    call clear_state
    call sys_clock_ns
    mov [timer],rax
    mov rsi,text_ids
    mov edx,%1
    call prefill_ids
    call greedy_head
    mov edi,%2
    mov esi,%1
    call bench_elapsed
%endmacro
%macro TG 2
    call clear_state
    mov qword [remaining],%1
    call sys_clock_ns
    mov [timer],rax
%%step:
    mov eax,%1
    sub rax,[remaining]
    mov edi,[text_ids+rax*4]
    call decode_step_and_head
    dec qword [remaining]
    jnz %%step
    mov edi,%2
    mov esi,%1
    call bench_elapsed
%endmacro
    PP 128,test_pp128
    PP 512,test_pp512
    TG 64,test_tg64
    TG 128,test_tg128
    jmp success
bench_elapsed:
    mov r13,rsi
    push rdi
    call sys_clock_ns
    sub rax,[timer]
    mov r12,rax
    pop rdi
    call sys_write_str
    mov rdi,r12
    call sys_print_u64
    mov edi,elapsed_label
    call sys_write_str
    cvtsi2sd xmm0,r13
    mulsd xmm0,[seconds_scale]
    cvtsi2sd xmm1,r12
    divsd xmm0,xmm1
    mov edi,1
    call write_f64_2dp
    mov edi,rate_label
    jmp sys_write_str

; Emit the final prompt logits as little-endian FP32 for parity diagnostics.
dump_logits:
    cmp byte [token_mode],1
    jne .prompt
    lea rsi,[first_id]
    mov edx,1
    call prefill_ids
    jmp .do_head
.prompt:
    call build_turn
    mov rdx,[processed]
    test rdx,rdx
    jz bad_vocab
    call prefill_turn_with_vision
.do_head:
    call project_head
    call flush_graph
    mov rdi,[stage]
    mov rsi,[logits]
    mov rdx,[vocab]
    shl rdx,2
    call gpu_dma_copy
    mov edi,1
    mov rsi,[stage]
    mov rdx,[vocab]
    shl rdx,2
    call sys_write_all
    jmp success

; Read exact little-endian u32 token IDs for replay without retokenizing a
; previous assistant response. Validate every ID before it enters a device VA.
read_ids:
    call sys_openat_ro
    test rax,rax
    js bad_vocab
    mov r12,rax
    xor ebx,ebx
.read:
    mov edx,65536*4+1
    sub rdx,rbx
    lea rsi,[text_ids+rbx]
    mov rdi,r12
    xor eax,eax
    syscall
    cmp eax,-4
    je .read
    test rax,rax
    js bad_vocab
    jz .close
    add rbx,rax
    cmp rbx,65536*4
    ja bad_vocab
    jmp .read
.close:
    mov rdi,r12
    call sys_close
    test ebx,3
    jnz bad_vocab
    shr ebx,2
    test ebx,ebx
    jz bad_vocab
    mov [processed],rbx
    xor ecx,ecx
.validate:
    mov eax,[text_ids+rcx*4]
    cmp rax,[vsize]
    jae bad_vocab
    inc ecx
    cmp ecx,ebx
    jb .validate
    ret

detokenize_only:
    mov rdi,[ids_file]
    test rdi,rdi
    jz usage_error
    call read_ids
    xor r12d,r12d
.loop:
    mov edi,[text_ids+r12*4]
    call write_token
    inc r12
    cmp r12,[processed]
    jb .loop
    jmp success
