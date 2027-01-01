section .bss
alignb 8
prompt: resb ABI_MAX_PROMPT
prompt_len: resq 1
max_tokens: resd 1
temperature: resd 1
streaming: resd 1
include_usage: resd 1
stop_count: resq 1
stops: resq 4
chat: resd 1
json_mode: resd 1
tools_active: resd 1
tool_choice_none: resd 1
append_tools_first: resd 1
alignb 8
tools_node: resq 1
msg_tool_calls: resq 1
msg_is_tool: resd 1
msg_is_dev: resd 1
alignb 8
last_query: resq 1
reason_ptr: resq 1
reason_len: resq 1
section .rodata
k_prompt: db 'prompt',0
k_messages: db 'messages',0
k_role: db 'role',0
k_content: db 'content',0
k_reasoning: db 'reasoning_content',0
k_model: db 'model',0
k_max: db 'max_tokens',0
k_temperature: db 'temperature',0
k_stream: db 'stream',0
k_options: db 'stream_options',0
k_usage: db 'include_usage',0
k_stop: db 'stop',0
k_response_format: db 'response_format',0
k_type: db 'type',0
k_tools: db 'tools',0
k_tool_choice: db 'tool_choice',0
k_tool_calls: db 'tool_calls',0
k_function: db 'function',0
k_name: db 'name',0
k_arguments: db 'arguments',0
v_text: db 'text',0
v_json_object: db 'json_object',0
v_function: db 'function',0
v_auto: db 'auto',0
v_none: db 'none',0
v_required: db 'required',0
r_system: db 'system',0
r_developer: db 'developer',0
r_user: db 'user',0
r_assistant: db 'assistant',0
r_tool: db 'tool',0
empty_obj: db '{}'
ten: dq 10.0
two: dq 2.0
section .text
schedule_request:
%ifdef Q4_HTTP
    cmp dword [outstanding], 0
    jne .wait
    call q4_available
    jc .wait
%else
    cmp qword [active], 0
    jne .ret
    cmp dword [engine_busy], 0
    jne .ret
%endif
    mov edi, clients
    call oldest_queued
    cmp qword [queue_timeout_ns], 0
    je .dispatch
    test rbx, rbx
    jz .ret
    call monotonic_ns
    cmp rax, [rbx+Client.deadline]
    jb .dispatch
    call timeout_client
    jmp schedule_request
.dispatch:
    test rbx, rbx
    jz .ret
%ifdef Q4_HTTP
    cmp dword [q4_max_overtakes], 0
    je .selected
    call q4_select
.selected:
%else
    mov [active], rbx
%endif
    mov dword [rbx+Client.state], INFERRING
    cmp qword [rbx+Client.route], 4
    sete al
    movzx eax, al
    mov [chat], eax
    mov rdi, [rbx+Client.header]
    lea rdi, [rbx+Client.input+rdi]
    mov rsi, [rbx+Client.body]
    call json_parse
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '{'
    jne .bad
%ifdef Q4_HTTP
    call q4_validate
    test eax, eax
    jnz .error
%endif
    call parameters
    test eax, eax
    jnz .error
    jmp begin_inference
.bad:
    mov eax, 400
.error:
    call http_error
    jmp schedule_request
.ret:
%ifdef Q4_HTTP
    jmp q4_step
.wait:
%endif
    ret

oldest_queued:
    mov rdx, -1
    xor ebx, ebx
.find:
    cmp dword [rdi+Client.state], QUEUED
    jne .next
    mov rcx, [rdi+Client.ticket]
    cmp rcx, rdx
    cmovb rbx, rdi
    cmovb rdx, rcx
.next:
    add rdi, Client_size
    cmp rdi, clients_end
    jb .find
    ret

%macro getkey 2
    mov rdi, %1
    mov esi, %2
    call field
%endmacro
; Invalid limits sort after valid ones and fail validation at dispatch.
token_budget:
    getkey nodes,k_max
    test rax, rax
    jnz .number
    mov eax, 64
    ret
.number:
    cmp byte [rax+J_TYPE], '#'
    jne .bad
    mov rdi, [rax+J_DATA]
    mov rsi, [rax+J_LEN]
    call unsigned
    test eax, eax
    jz .bad
    cmp eax, MAX_GEN
    jbe .ret
.bad:
    mov eax, MAX_GEN+1
.ret:
    ret

parameters:
    mov dword [temperature], 0x3f800000
    mov dword [streaming], 0
    mov dword [include_usage], 0
    mov qword [stop_count], 0
    mov dword [json_mode], 0
    mov dword [tools_active], 0
    mov dword [tool_choice_none], 0
    mov dword [append_tools_first], 0
    mov qword [tools_node], 0
    getkey nodes,k_model
    test rax, rax
    jz .max
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov rcx, [model_len]
    cmp rcx, [rax+J_LEN]
    jne .model_error
    mov rdi, [rax+J_DATA]
    mov rsi, [model]
    repe cmpsb
    jne .model_error
.max:
    call token_budget
    cmp eax, MAX_GEN
    ja .bad
    mov [max_tokens], eax
    getkey nodes,k_temperature
    test rax, rax
    jz .stream
    cmp byte [rax+J_TYPE], '#'
    jne .bad
    call read_temperature
    jc .bad
    movss [temperature], xmm0
.stream:
    getkey nodes,k_stream
    test rax, rax
    jz .options
    call json_bool
    jc .bad
    mov [streaming], eax
.options:
    getkey nodes,k_options
    test rax, rax
    jz .stop
    cmp byte [rax+J_TYPE], 'n'
    je .stop
    cmp byte [rax+J_TYPE], '{'
    jne .bad
    getkey rax,k_usage
    test rax, rax
    jz .stop
    call json_bool
    jc .bad
    mov [include_usage], eax
.stop:
    getkey nodes,k_stop
    test rax, rax
    jz .input
    cmp byte [rax+J_TYPE], 'n'
    je .input
    cmp byte [rax+J_TYPE], '['
    jne .single_stop
    mov rbp, [rax+J_NEXT]
    lea r12, [rax+J_SIZE]
.stops:
    cmp r12, rbp
    jae .input
    mov rax, r12
    call register_stop
    jc .bad
    mov r12, [r12+J_NEXT]
    jmp .stops
.single_stop:
    call register_stop
    jc .bad
.input:
    cmp dword [chat], 0
    jne .chat_opts
    getkey nodes,k_prompt
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov rsi, [rax+J_DATA]
    mov rcx, [rax+J_LEN]
    mov edi, prompt
    rep movsb
    jmp .rendered
.chat_opts:
    ; Parse response_format: null | {"type": "text" | "json_object"}
    getkey nodes,k_response_format
    test rax, rax
    jz .opt_tools
    cmp byte [rax+J_TYPE], 'n'
    je .opt_tools
    cmp byte [rax+J_TYPE], '{'
    jne .bad
    getkey rax,k_type
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov r14, rax
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, v_text
    call equal_bytes
    je .opt_tools
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, v_json_object
    call equal_bytes
    jne .bad
    mov dword [json_mode], 1
.opt_tools:
    ; Parse tools: null | [] | [{"type":"function","function":{"name":"...",...}}, ...]
    getkey nodes,k_tools
    test rax, rax
    jz .opt_tool_choice
    cmp byte [rax+J_TYPE], 'n'
    je .opt_tool_choice
    cmp byte [rax+J_TYPE], '['
    jne .bad
    mov rbp, [rax+J_NEXT]
    lea r12, [rax+J_SIZE]
    cmp r12, rbp
    jae .opt_tool_choice
    mov r15, rax
.chk_tool:
    cmp byte [r12+J_TYPE], '{'
    jne .bad
    getkey r12,k_type
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov rsi, [rax+J_DATA]
    mov rcx, [rax+J_LEN]
    mov edi, v_function
    call equal_bytes
    jne .bad
    getkey r12,k_function
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '{'
    jne .bad
    getkey rax,k_name
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    cmp qword [rax+J_LEN], 0
    je .bad
    mov r12, [r12+J_NEXT]
    cmp r12, rbp
    jb .chk_tool
    mov [tools_node], r15
.opt_tool_choice:
    ; Parse tool_choice: null | "auto" | "none" | "required" | {"type":"function","function":{"name":"..."}}
    getkey nodes,k_tool_choice
    test rax, rax
    jz .opt_compat
    cmp byte [rax+J_TYPE], 'n'
    je .opt_compat
    cmp byte [rax+J_TYPE], '"'
    je .tc_str
    cmp byte [rax+J_TYPE], '{'
    jne .bad
    mov r14, rax
    getkey r14,k_type
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov rsi, [rax+J_DATA]
    mov rcx, [rax+J_LEN]
    mov edi, v_function
    call equal_bytes
    jne .bad
    getkey r14,k_function
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '{'
    jne .bad
    getkey rax,k_name
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    cmp qword [rax+J_LEN], 0
    je .bad
    jmp .opt_compat
.tc_str:
    mov r14, rax
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, v_none
    call equal_bytes
    jne .tc_auto
    mov dword [tool_choice_none], 1
    jmp .opt_compat
.tc_auto:
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, v_auto
    call equal_bytes
    je .opt_compat
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, v_required
    call equal_bytes
    jne .bad
.opt_compat:
    cmp qword [tools_node], 0
    je .chat
    cmp dword [tool_choice_none], 0
    jne .chat
    mov dword [tools_active], 1
    cmp dword [json_mode], 0
    jne .bad                          ; JSON mode cannot emit <tool_call> tags
.chat:
    getkey nodes,k_messages
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '['
    jne .bad
    mov rbp, [rax+J_NEXT]
    lea r12, [rax+J_SIZE]
    cmp r12, rbp
    jae .bad
    cmp dword [template_id], 1
    jne .render
    mov qword [last_query], -1
    mov r13, r12
.query:
    cmp byte [r13+J_TYPE], '{'
    jne .bad
    getkey r13,k_role
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov rsi, [rax+J_DATA]
    cmp qword [rax+J_LEN], 4
    jne .next_query
    cmp dword [rsi], 'user'
    je .mark_query
    cmp dword [rsi], 'tool'
    jne .next_query
.mark_query:
    mov [last_query], r13
.next_query:
    mov r13, [r13+J_NEXT]
    cmp r13, rbp
    jb .query
.render:
    mov edi, prompt
    cmp dword [template_id], 2
    jne .check_tools_hdr
    put '<|begin_of_text|>'
.check_tools_hdr:
    cmp dword [tools_active], 0
    je .message
    ; Check whether first message is system/developer; if so append tools there, else prepend system turn.
    cmp byte [r12+J_TYPE], '{'
    jne .bad
    push rdi
    getkey r12,k_role
    pop rdi
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov r14, rax
    push rdi
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, r_system
    call equal_bytes
    pop rdi
    je .tools_in_first
    push rdi
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, r_developer
    call equal_bytes
    pop rdi
    je .tools_in_first
    ; No leading system message: emit a standalone system turn with <tools>
    lea rax, [rdi+256]
    cmp rax, prompt+ABI_MAX_PROMPT
    ja .large
    cmp dword [template_id], 2
    je .prepend_llama
    put '<|im_start|>system',10
    mov edx, prompt+ABI_MAX_PROMPT-256
    call emit_tools_block
    jc .large
    put '<|im_end|>',10
    jmp .message
.prepend_llama:
    put '<|start_header_id|>system<|end_header_id|>',10,10
    mov edx, prompt+ABI_MAX_PROMPT-256
    call emit_tools_block
    jc .large
    put '<|eot_id|>'
    jmp .message
.tools_in_first:
    mov dword [append_tools_first], 1
.message:
    mov r13, rdi
    mov dword [msg_is_tool], 0
    mov dword [msg_is_dev], 0
    mov qword [msg_tool_calls], 0
    cmp byte [r12+J_TYPE], '{'
    jne .bad
    getkey r12,k_role
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov r14, rax
%macro role 1
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, %1
    call equal_bytes
    je .role_ok
%endmacro
    role r_system
    role r_user
    role r_assistant
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, r_developer
    call equal_bytes
    jne .chk_tool_role
    mov dword [msg_is_dev], 1
    jmp .role_ok
.chk_tool_role:
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, r_tool
    call equal_bytes
    jne .bad
    mov dword [msg_is_tool], 1
.role_ok:
    ; Optional assistant tool_calls array
    cmp qword [r14+J_LEN], 9
    jne .get_content
    getkey r12,k_tool_calls
    test rax, rax
    jz .get_content
    cmp byte [rax+J_TYPE], 'n'
    je .get_content
    cmp byte [rax+J_TYPE], '['
    jne .bad
    mov rdx, [rax+J_NEXT]
    lea rcx, [rax+J_SIZE]
    cmp rcx, rdx
    jae .get_content
    mov [msg_tool_calls], rax
.get_content:
    getkey r12,k_content
    xor r15d, r15d
    test rax, rax
    jz .content_missing
    cmp byte [rax+J_TYPE], 'n'
    je .content_missing
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov r15, rax
    jmp .content_checked
.content_missing:
    cmp dword [msg_is_tool], 0
    jne .content_checked              ; role "tool" allows null content -> empty
    cmp qword [msg_tool_calls], 0
    je .bad                           ; non-tool message without tool_calls needs string content
.content_checked:
    mov rax, 0
    test r15, r15
    jz .len_ready
    mov rax, [r15+J_LEN]
.len_ready:
    mov rdi, r13
    add rdi, rax
    add rdi, 224                      ; role + punctuation + tool_response + assistant suffix
    cmp rdi, prompt+ABI_MAX_PROMPT
    ja .large
    mov rdi, r13
    cmp dword [template_id], 2
    je .llama
    put '<|im_start|>'
    call copy_role
    mov al, 10
    stosb
    cmp dword [msg_is_tool], 0
    je .chatml_not_tool
    put '<tool_response>',10
.chatml_not_tool:
    xor ecx, ecx
    mov esi, empty_obj
    test r15, r15
    jz .chatml_no_text
    mov rsi, [r15+J_DATA]
    mov rcx, [r15+J_LEN]
.chatml_no_text:
    cmp dword [template_id], 1
    jne .chatml_body
    cmp qword [r14+J_LEN], 9          ; only "assistant" has length nine
    jne .chatml_body
    call qwen_assistant
    jc .large
.chatml_body:
    push rcx
    rep movsb
    pop rcx
    cmp dword [msg_is_tool], 0
    je .chatml_chk_tc
    put 10,'</tool_response>'
    jmp .chatml_end
.chatml_chk_tc:
    cmp qword [msg_tool_calls], 0
    je .chatml_chk_tools
    mov edx, prompt+ABI_MAX_PROMPT-256
    mov rsi, [msg_tool_calls]
    call emit_history_tool_calls
    jc .large
    test eax, eax
    jnz .bad
    jmp .chatml_end
.chatml_chk_tools:
    cmp dword [append_tools_first], 0
    je .chatml_end
    mov dword [append_tools_first], 0
    put 10,10
    mov edx, prompt+ABI_MAX_PROMPT-256
    call emit_tools_block
    jc .large
.chatml_end:
    put '<|im_end|>',10
    jmp .next
.llama:
    put '<|start_header_id|>'
    call copy_role
    put '<|end_header_id|>',10,10
    cmp dword [msg_is_tool], 0
    je .llama_not_tool
    put '<tool_response>',10
.llama_not_tool:
    xor ecx, ecx
    mov esi, empty_obj
    test r15, r15
    jz .copied
    mov rsi, [r15+J_DATA]
    mov rcx, [r15+J_LEN]
.left:
    test rcx, rcx
    jz .copied
    call template_space
    test eax, eax
    jz .right
    add rsi, rax
    sub rcx, rax
    jmp .left
.right:
    test rcx, rcx
    jz .copied
    mov r10, rsi
    lea rsi, [rsi+rcx-1]
.lead:
    mov al, [rsi]
    and al, 0xc0
    cmp al, 0x80
    jne .last_char
    dec rsi
    jmp .lead
.last_char:
    call template_space
    mov rsi, r10
    test eax, eax
    jz .copy
    sub rcx, rax
    jmp .right
.copy:
    push rcx
    rep movsb
    pop rcx
.copied:
    cmp dword [msg_is_tool], 0
    je .llama_chk_tc
    put 10,'</tool_response>'
    jmp .llama_end
.llama_chk_tc:
    cmp qword [msg_tool_calls], 0
    je .llama_chk_tools
    mov edx, prompt+ABI_MAX_PROMPT-256
    mov rsi, [msg_tool_calls]
    call emit_history_tool_calls
    jc .large
    test eax, eax
    jnz .bad
    jmp .llama_end
.llama_chk_tools:
    cmp dword [append_tools_first], 0
    je .llama_end
    mov dword [append_tools_first], 0
    put 10,10
    mov edx, prompt+ABI_MAX_PROMPT-256
    call emit_tools_block
    jc .large
.llama_end:
    put '<|eot_id|>'
.next:
    mov r12, [r12+J_NEXT]
    cmp r12, rbp
    jb .message
    cmp dword [template_id], 2
    je .llama_suffix
    put '<|im_start|>assistant',10
    cmp dword [template_id], 1
    jne .rendered
    put '<think>',10,10,'</think>',10,10
    jmp .rendered
.llama_suffix:
    put '<|start_header_id|>assistant<|end_header_id|>',10,10
.rendered:
    sub rdi, prompt
    mov [prompt_len], rdi
    xor eax, eax
    ret
.bad:
    mov eax, 400
    ret
.large:
    mov eax, 413
    ret
.model_error:
    mov eax, 1004                      ; model_not_found (HTTP 404)
    ret
copy_role:
    cmp dword [msg_is_tool], 0
    je .not_tool
    put 'user'
    ret
.not_tool:
    cmp dword [msg_is_dev], 0
    je .literal
    put 'system'
    ret
.literal:
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    rep movsb
    ret

; Serialize a parsed JSON node tree back to compact canonical JSON.
; Input: rdi = dst, rsi = node, rdx = limit (exclusive).
; Output: rdi = advanced dst, CF = 1 on buffer overflow.
json_serialize:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rsi
    mov r13, rdx
    mov al, [r12+J_TYPE]
    cmp al, '"'
    je .str
    cmp al, '{'
    je .obj
    cmp al, '['
    je .arr
    ; scalar (#, t, f, n): copy raw slice
    mov rcx, [r12+J_LEN]
    lea rax, [rdi+rcx]
    cmp rax, r13
    ja .ovf
    mov rsi, [r12+J_DATA]
    rep movsb
    jmp .ok
.str:
    mov rcx, [r12+J_LEN]
    lea rax, [rcx+rcx*2]
    shl rax, 1
    add rax, 2
    lea rbx, [rdi+rax]
    cmp rbx, r13
    ja .ovf
    mov byte [rdi], '"'
    inc rdi
    mov rsi, [r12+J_DATA]
    lea rdx, [rsi+rcx]
    mov r10d, 1
    call escape_span
    mov byte [rdi], '"'
    inc rdi
    jmp .ok
.arr:
    lea rax, [rdi+2]
    cmp rax, r13
    ja .ovf
    mov byte [rdi], '['
    inc rdi
    mov rbx, [r12+J_NEXT]
    lea r14, [r12+J_SIZE]
    xor r15d, r15d
.arr_lp:
    cmp r14, rbx
    jae .arr_end
    test r15d, r15d
    jz .arr_elem
    cmp rdi, r13
    jae .ovf
    mov byte [rdi], ','
    inc rdi
.arr_elem:
    mov rsi, r14
    mov rdx, r13
    call json_serialize
    jc .ovf
    mov r14, [r14+J_NEXT]
    mov r15d, 1
    jmp .arr_lp
.arr_end:
    cmp rdi, r13
    jae .ovf
    mov byte [rdi], ']'
    inc rdi
    jmp .ok
.obj:
    lea rax, [rdi+2]
    cmp rax, r13
    ja .ovf
    mov byte [rdi], '{'
    inc rdi
    mov rbx, [r12+J_NEXT]
    lea r14, [r12+J_SIZE]
    xor r15d, r15d
.obj_lp:
    cmp r14, rbx
    jae .obj_end
    test r15d, r15d
    jz .obj_pair
    cmp rdi, r13
    jae .ovf
    mov byte [rdi], ','
    inc rdi
.obj_pair:
    mov rsi, r14
    mov rdx, r13
    call json_serialize
    jc .ovf
    cmp rdi, r13
    jae .ovf
    mov byte [rdi], ':'
    inc rdi
    lea rsi, [r14+J_SIZE]
    mov rdx, r13
    call json_serialize
    jc .ovf
    mov r14, [r14+J_SIZE+J_NEXT]
    mov r15d, 1
    jmp .obj_lp
.obj_end:
    cmp rdi, r13
    jae .ovf
    mov byte [rdi], '}'
    inc rdi
.ok:
    clc
    jmp .ret
.ovf:
    stc
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit Qwen/ChatML # Tools block for [tools_node] at rdi (limit rdx). CF=1 if overflow.
emit_tools_block:
    push rbx
    push r12
    push r13
    mov r13, rdx
    lea rax, [rdi+200]
    cmp rax, r13
    ja .ovf
    put '# Tools',10,10,'You may call one or more functions to assist with the user query.',10,10
    put 'You are provided with function signatures within <tools></tools> XML tags:',10,'<tools>',10
    mov rax, [tools_node]
    mov rbx, [rax+J_NEXT]
    lea r12, [rax+J_SIZE]
.lp:
    cmp r12, rbx
    jae .post
    mov rsi, r12
    mov rdx, r13
    call json_serialize
    jc .ovf
    cmp rdi, r13
    jae .ovf
    mov byte [rdi], 10
    inc rdi
    mov r12, [r12+J_NEXT]
    jmp .lp
.post:
    lea rax, [rdi+220]
    cmp rax, r13
    ja .ovf
    put '</tools>',10,10,'For each function call, return a json object with function name and arguments '
    put 'within <tool_call></tool_call> XML tags:',10,'<tool_call>',10
    put '{"name": <function-name>, "arguments": <args-json-object>}',10,'</tool_call>'
    clc
    jmp .ret
.ovf:
    stc
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; Append assistant history tool_calls array (rsi) at rdi (limit rdx).
; rcx = nonzero if prior text preceded the calls.
; Output: CF=1 on overflow; else eax=0 ok, eax=1 malformed tool_call entry.
emit_history_tool_calls:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r13, rdx
    mov rbp, rcx
    mov rbx, [rsi+J_NEXT]
    lea r12, [rsi+J_SIZE]
.lp:
    cmp r12, rbx
    jae .ok
    cmp byte [r12+J_TYPE], '{'
    jne .bad
    push rdi
    getkey r12,k_function
    pop rdi
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '{'
    jne .bad
    mov r14, rax
    push rdi
    getkey r14,k_name
    pop rdi
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    cmp qword [rax+J_LEN], 0
    je .bad
    mov r15, rax                      ; name node
    push rdi
    getkey r14,k_arguments
    pop rdi
    mov r14, rax                      ; arguments node (optional)
    test rbp, rbp
    jz .no_sep
    cmp rdi, r13
    jae .ovf
    mov byte [rdi], 10
    inc rdi
.no_sep:
    lea rax, [rdi+64]
    cmp rax, r13
    ja .ovf
    put '<tool_call>',10,'{"name": "'
    mov rcx, [r15+J_LEN]
    lea rax, [rcx+rcx*2]
    shl rax, 1
    add rax, 32
    add rax, rdi
    cmp rax, r13
    ja .ovf
    mov rsi, [r15+J_DATA]
    lea rdx, [rsi+rcx]
    mov r10d, 1
    call escape_span
    put '", "arguments": '
    test r14, r14
    jz .empty_args
    cmp byte [r14+J_TYPE], 'n'
    je .empty_args
    cmp byte [r14+J_TYPE], '"'
    jne .json_args
    mov rcx, [r14+J_LEN]
    test rcx, rcx
    jz .empty_args
    lea rax, [rdi+rcx+32]
    cmp rax, r13
    ja .ovf
    mov rsi, [r14+J_DATA]
    rep movsb
    jmp .close_tc
.json_args:
    mov rsi, r14
    mov rdx, r13
    call json_serialize
    jc .ovf
    jmp .close_tc
.empty_args:
    lea rax, [rdi+32]
    cmp rax, r13
    ja .ovf
    put '{}'
.close_tc:
    lea rax, [rdi+16]
    cmp rax, r13
    ja .ovf
    put '}',10,'</tool_call>'
    mov ebp, 1
    mov r12, [r12+J_NEXT]
    jmp .lp
.ok:
    xor eax, eax
    clc
    jmp .ret
.bad:
    mov eax, 1
    clc
    jmp .ret
.ovf:
    xor eax, eax
    stc
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
template_space:
    ; Width of Unicode whitespace at a validated scalar boundary, including
    ; the ASCII separators stripped by the Llama template's Jinja trim filter.
    movzx edx, byte [rsi]
    mov eax, 1
    cmp edx, 32
    ja .utf8
    cmp edx, 28
    jae .ret
    sub edx, 9
    cmp edx, 4
    jbe .ret
    jmp .no
.utf8:
    cmp edx, 0xc2
    jne .three
    mov eax, 2
    cmp byte [rsi+1], 0x85
    je .ret
    cmp byte [rsi+1], 0xa0
    je .ret
    jmp .no
.three:
    mov eax, 3
    cmp edx, 0xe1
    jne .general
    cmp word [rsi+1], 0x809a          ; U+1680
    je .ret
    jmp .no
.general:
    cmp edx, 0xe3
    jne .punct
    cmp word [rsi+1], 0x8080          ; U+3000
    je .ret
    jmp .no
.punct:
    cmp edx, 0xe2
    jne .no
    cmp word [rsi+1], 0x9f81          ; U+205F
    je .ret
    cmp byte [rsi+1], 0x80
    jne .no
    movzx edx, byte [rsi+2]
    cmp edx, 0x8a                     ; U+2000..U+200A
    jbe .ret
    cmp edx, 0xa8
    je .ret
    cmp edx, 0xa9
    je .ret
    cmp edx, 0xaf
    je .ret
.no:
    xor eax, eax
.ret:
    ret

; Text-only Qwen3 template. Drop reasoning from previous turns and preserve
; it for assistant messages following the latest user query. The public
; OpenAI fields and the inline <think> form use the same rendering path.
qwen_assistant:
    push rdi
    getkey r12,k_reasoning
    pop rdi
    xor ecx, ecx
    mov esi, empty_obj
    test r15, r15
    jz .have_base
    mov rsi, [r15+J_DATA]
    mov rcx, [r15+J_LEN]
.have_base:
    mov qword [reason_len], 0
    test rax, rax
    jz .inline
    cmp byte [rax+J_TYPE], '"'
    jne .inline
    mov rdx, [rax+J_DATA]
    mov [reason_ptr], rdx
    mov rdx, [rax+J_LEN]
    mov [reason_len], rdx
    jmp .format
.inline:
    test rcx, rcx
    jz .format
    mov r8, rsi
    lea r9, [rsi+rcx]
    xor r10d, r10d
    mov r11, '</think>'
.scan_close:
    lea rax, [r8+8]
    cmp rax, r9
    ja .scanned
    cmp [r8], r11
    jne .next_close
    test r10, r10
    cmovz r10, r8                     ; reasoning ends at first closing tag
    mov rsi, rax                      ; content begins after the last one
.next_close:
    inc r8
    jmp .scan_close
.scanned:
    test r10, r10
    jz .format
    mov r8, [r15+J_DATA]
    mov [reason_ptr], r8
.scan_open:
    lea rax, [r8+7]
    cmp rax, r10
    ja .reason
    cmp dword [r8], '<thi'
    jne .next_open
    cmp word [r8+4], 'nk'
    jne .next_open
    cmp byte [r8+6], '>'
    jne .next_open
    mov [reason_ptr], rax
.next_open:
    inc r8
    jmp .scan_open
.reason:
    mov rcx, r9
    sub rcx, rsi
    sub r10, [reason_ptr]
    mov [reason_len], r10
    call .strip_content
.format:
    cmp r12, [last_query]
    jbe .ok
    mov rax, [r12+J_NEXT]
    cmp rax, rbp
    je .wrap
    cmp qword [reason_len], 0
    je .ok
.wrap:
    mov rax, [reason_len]
    add rax, rdi
    add rax, rcx
    add rax, 128
    cmp rax, prompt+ABI_MAX_PROMPT
    ja .large
    call .strip_content
    push rsi
    push rcx
    put '<think>',10
    mov rsi, [reason_ptr]
    mov rcx, [reason_len]
    call .strip_content
.rstrip:
    test rcx, rcx
    jz .wrapped
    cmp byte [rsi+rcx-1], 10
    jne .wrapped
    dec rcx
    jmp .rstrip
.wrapped:
    rep movsb
    put 10,'</think>',10,10
    pop rcx
    pop rsi
.ok:
    clc
    ret
.large:
    stc
    ret
.strip_content:
    test rcx, rcx
    jz .ret
    cmp byte [rsi], 10
    jne .ret
    inc rsi
    dec rcx
    jmp .strip_content
.ret:
    ret
json_bool:
    mov dl, [rax+J_TYPE]
    cmp dl, 't'
    je .yes
    cmp dl, 'f'
    jne .bad
    xor eax, eax
    ret
.yes:
    mov eax, 1
    clc
    ret
.bad:
    stc
    ret
register_stop:
    cmp byte [rax+J_TYPE], '"'
    jne json_bool.bad
    cmp qword [rax+J_LEN], 0
    je json_bool.bad
    cmp qword [rax+J_LEN], 256
    ja json_bool.bad
    mov rcx, [stop_count]
    cmp ecx, 4
    jae json_bool.bad
    mov [stops+rcx*8], rax
    inc qword [stop_count]
    clc
    ret

; JSON grammar is already validated. Retain 16 significant digits and track
; decimal shifts separately so long mantissas/exponents cannot overflow.
read_temperature:
    mov rsi, [rax+J_DATA]
    mov rcx, [rax+J_LEN]
    lea rdi, [rsi+rcx]
    xor r8d, r8d                      ; decimal power
    xor r9d, r9d                      ; significant digits retained
    xor r10d, r10d                    ; in fraction
    xor edx, edx                      ; significand
    xor r11d, r11d                    ; negative
    cmp byte [rsi], '-'
    jne .digits
    inc rsi
    inc r11d
.digits:
    cmp rsi, rdi
    jae .convert
    lodsb
    cmp al, '.'
    je .dot
    or al, 32
    cmp al, 'e'
    je .power
    sub al, '0'
    movzx eax, al
    cmp r9d, 16
    jae .extra
    imul rdx, 10
    add rdx, rax
    test rdx, rdx
    jz .shift
    inc r9d
.shift:
    sub r8d, r10d
    jmp .digits
.extra:
    inc r8d
    jmp .shift
.dot:
    mov r10d, 1
    jmp .digits
.power:
    xor ecx, ecx
    mov r10d, 1
    cmp byte [rsi], '-'
    jne .plus
    neg r10d
    inc rsi
    jmp .ex
.plus:
    cmp byte [rsi], '+'
    jne .ex
    inc rsi
.ex:
    cmp rsi, rdi
    jae .apply
    lodsb
    sub al, '0'
    movzx eax, al
    cmp ecx, 1000000
    jae .ex
    imul ecx, 10
    add ecx, eax
    jmp .ex
.apply:
    imul ecx, r10d
    add r8d, ecx
.convert:
    pxor xmm0, xmm0
    test rdx, rdx
    jz .ok
    test r11d, r11d
    jnz .bad
    cmp r8d, -64
    jl .ok
    cmp r8d, 1
    jg .bad
    cvtsi2sd xmm0, rdx
    test r8d, r8d
    js .div
    jz .range
    mulsd xmm0, [ten]
    jmp .range
.div:
    divsd xmm0, [ten]
    inc r8d
    jnz .div
.range:
    ucomisd xmm0, [two]
    ja .bad
.ok:
    cvtsd2ss xmm0, xmm0
    clc
    ret
.bad:
    stc
    ret
