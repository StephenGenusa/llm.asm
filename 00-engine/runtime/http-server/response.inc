section .bss
alignb 8
%ifndef Q4_HTTP
%define MAX_TOOL_CALLS 16
raw: resb ABI_MAX_PIECE * MAX_GEN
; JSON escapes use at most 6 bytes per input byte; malformed UTF-8 uses 3.
wire: resb ABI_MAX_PIECE * MAX_GEN * 6 + 8192
tc_active_tag: resd 1
alignb 8
tc_start_off: resq 1
tc_prefix_end: resq 1
tc_count: resq 1
tc_names_ptr: resq MAX_TOOL_CALLS
tc_names_len: resq MAX_TOOL_CALLS
tc_args_ptr: resq MAX_TOOL_CALLS
tc_args_len: resq MAX_TOOL_CALLS
tc_scratch: resb 65536
tc_scratch_end:
%endif
raw_len: resq 1
emitted: resq 1
safe_end: resq 1
created: resq 1
prompt_tokens: resq 1
cached_tokens: resq 1
completion_tokens: resq 1
finished: resd 1                       ; 0 generating, 1 stop, 2 length, 3 tool_calls
section .rodata
hex_digits: db '0123456789abcdef'
tc_open_tag: db '<tool_call>'
TC_OPEN_LEN equ $-tc_open_tag
tc_close_tag: db '</tool_call>'
TC_CLOSE_LEN equ $-tc_close_tag
section .text
; Copy a JSON string's contents. Input rsi..rdx, output rdi. At a streaming
; boundary r10d=0 leaves an incomplete trailing UTF-8 scalar for the next token.
escape_span:
    cmp rsi, rdx
    jae .ret
    movzx eax, byte [rsi]
    cmp eax, 128
    jae .unicode
    inc rsi
    cmp al, '"'
    je .slash
    cmp al, 92
    je .slash
    cmp al, 32
    jae .byte
    mov r11d, eax
    mov eax, 0x3030755c                ; \u00
    stosd
    mov eax, r11d
    shr eax, 4
    mov al, [hex_digits+rax]
    stosb
    and r11d, 15
    mov al, [hex_digits+r11]
    jmp .byte
.slash:
    mov byte [rdi], 92
    inc rdi
.byte:
    stosb
    jmp escape_span
.unicode:
    call utf8_width
    test eax, eax
    js .replace
    jnz .valid
    test r10d, r10d
    jz .ret
    mov rsi, rdx
    jmp .replacement
.replace:
    inc rsi
.replacement:
    mov word [rdi], 0xbfef
    mov byte [rdi+2], 0xbd
    add rdi, 3
    jmp escape_span
.valid:
    mov ecx, eax
    rep movsb
    jmp escape_span
.ret:
    ret
json_model:
    mov rsi, [model]
    mov rdx, [model_len]
    add rdx, rsi
    mov r10d, 1
    jmp escape_span
%macro http_ok 1
    put 'HTTP/1.1 200 OK',13,10,'Content-Type: ',%1,13,10
    call connection_header
    put 'Content-Length: '
    mov [rbx+Client.length_field], rdi
    put '00000000',13,10,13,10
%endmacro
connection_header:
    cmp dword [rbx+Client.keep], 0
    je .close
    put 'Connection: keep-alive',13,10
    ret
.close:
    put 'Connection: close',13,10
    ret
seal_length:
    mov rsi, [rbx+Client.length_field]
    test rsi, rsi
    jz .ret
    lea rcx, [rsi+12]
    mov rax, rdi
    sub rax, rcx
    add rsi, 8
    mov ecx, 10
.digit:
    xor edx, edx
    div rcx
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test rax, rax
    jnz .digit
.ret:
    ret
get_response:
    lea rdi, [rbx+Client.small]
    cmp eax, 3
    je .metrics
    http_ok 'application/json'
    cmp qword [rbx+Client.route], 1
    je .health
    put '{"object":"list","data":[{"id":"'
    call json_model
    put '","object":"model","created":0,"owned_by":"local"}]}'
    jmp small_response
.health:
    put '{"status":"ok"}'
    jmp small_response
.metrics:
    http_ok 'text/plain; version=0.0.4'
%macro metric 2
    put %1,' '
    mov rax, [%2]
    call decimal
    mov al, 10
    stosb
%endmacro
    metric 'http_requests_total',requests
    metric 'queue_timeouts_total',queue_timeouts
    metric 'prefix_cache_hit_tokens_total',cache_hits
    metric 'completion_tokens_total',generated
    metric 'client_aborts_total',aborted
%ifdef Q4_HTTP
    metric 'q4_live_mask',q4_live
    metric 'q4_parked_mask',q4_parked
    metric 'q4_peak_live',q4_peak_live
    metric 'q4_paired_steps_total',q4_paired
    metric 'q4_cancels_total',q4_cancels
    metric 'q4_ready',q4_ready
    metric 'q4_overtakes_total',q4_overtakes
%endif
    jmp small_response

too_large:
    mov eax, 413
    jmp http_error
bad_request:
    mov eax, 400
http_error:
    mov dword [rbx+Client.keep], 0
    mov qword [rbx+Client.length_field], 0
    lea rdi, [rbx+Client.small]
    mov ebp, eax
    put 'HTTP/1.1 '
    mov eax, ebp
%ifdef Q4_HTTP
    cmp eax, Q4_CONTEXT_ERROR
    jne .ordinary
    mov eax, 400
    call decimal
    put ' Bad Request'
    jmp .body
.ordinary:
%endif
    cmp eax, 1004
    jne .status
    mov eax, 404
.status:
    call decimal
    cmp ebp, 400
    jne .not_found
    put ' Bad Request'
    jmp .body
.not_found:
    cmp ebp, 1004
    je .missing
    cmp ebp, 404
    jne .method
.missing:
    put ' Not Found'
    jmp .body
.method:
    cmp ebp, 405
    jne .length
    put ' Method Not Allowed'
    put 13,10,'Allow: '
    cmp qword [rbx+Client.route], 0
    je .all_methods
    cmp qword [rbx+Client.route], 4
    jb .get_method
    put 'POST'
    jmp .body
.get_method:
    put 'GET'
    jmp .body
.all_methods:
    put 'GET, POST'
    jmp .body
.length:
    cmp ebp, 411
    jne .large
    put ' Length Required'
    jmp .body
.large:
    cmp ebp, 413
    jne .expect
    put ' Content Too Large'
    jmp .body
.expect:
    cmp ebp, 417
    jne .engine
    put ' Expectation Failed'
    jmp .body
.engine:
    put ' Bad Gateway'
.body:
    put 13,10,'Connection: close',13,10,'Content-Type: application/json',13,10,13,10
    cmp ebp, 1004
    jne .generic
    put '{"error":{"message":"Unknown model","type":"invalid_request_error","code":"model_not_found"}}'
    jmp small_response
.generic:
%ifdef Q4_HTTP
    cmp ebp, Q4_CONTEXT_ERROR
    jne .request
    put '{"error":{"message":"Prompt and max_tokens exceed the engine context length.","type":"invalid_request_error","code":400}}'
    jmp small_response
.request:
    cmp ebp, 400
    jne .standard
    put '{"error":{"message":"Invalid or unsupported request. Use /v1/completions with a nonempty prompt, temperature 0.","type":"invalid_request_error","code":400}}'
    jmp small_response
.standard:
%endif
    cmp ebp, 502
    je .backend_error
    put '{"error":{"message":"Invalid or unsupported request","type":"invalid_request_error","code":'
    jmp .code
.backend_error:
    put '{"error":{"message":"Inference backend failed","type":"server_error","code":'
.code:
    mov eax, ebp
    call decimal
    put '}}'
small_response:
    call seal_length
    lea rsi, [rbx+Client.small]
    mov eax, SEND_FINAL
    jmp queue_bytes

; OpenAI envelope shared by text/chat, ordinary/streaming, and usage events.
envelope:
    put '{"id":"'
    cmp dword [chat], 0
    je .text_id
    put 'chat'
.text_id:
    put 'cmpl-'
    mov rax, [rbx+Client.ticket]
    call decimal
    put '","object":"'
    cmp dword [chat], 0
    je .text
    put 'chat.completion'
    cmp dword [streaming], 0
    je .metadata
    put '.chunk'
    jmp .metadata
.text:
    put 'text_completion'
.metadata:
    put '","created":'
    mov rax, [created]
    call decimal
    put ',"model":"'
    call json_model
    put '","choices":['
    ret
usage_fields:
    put '"usage":{"prompt_tokens":'
    mov rax, [prompt_tokens]
    call decimal
    put ',"completion_tokens":'
    mov rax, [completion_tokens]
    call decimal
    put ',"total_tokens":'
    mov rax, [prompt_tokens]
    add rax, [completion_tokens]
    call decimal
    put ',"prompt_tokens_details":{"cached_tokens":'
    mov rax, [cached_tokens]
    call decimal
    put '}}'
    ret
reason:
    cmp dword [finished], 3
    je .tool_calls
    cmp dword [finished], 2
    je .length
    put '"stop"'
    ret
.length:
    put '"length"'
    ret
.tool_calls:
    put '"tool_calls"'
    ret
%ifndef Q4_HTTP
start_response:
    cmp dword [streaming], 0
    je ask_token
    mov edi, wire
    call sse_headers
    call open_chunk
    cmp dword [chat], 0
    je stream_next
    put 'data: '
    call envelope
    put '{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]'
    call close_event
stream_next:
    call seal_chunk
    mov esi, wire
    mov eax, SEND_NEXT
    jmp queue_bytes
%endif

sse_headers:
    put 'HTTP/1.1 200 OK',13,10,'Content-Type: text/event-stream',13,10,'Cache-Control: no-cache',13,10
    call connection_header
    cmp dword [rbx+Client.keep], 0
    je .header_end
    put 'Transfer-Encoding: chunked',13,10
.header_end:
    put 13,10
    ret

; Chunk framing is orthogonal to the SSE event boundaries. Reservations are
; private to the active client and remain valid across partial socket writes.
open_chunk:
    cmp dword [rbx+Client.keep], 0
    je .ret
    mov [rbx+Client.chunk_field], rdi
    add rdi, 10                        ; 8 hex digits and CRLF
.ret:
    ret
seal_chunk:
    cmp dword [rbx+Client.keep], 0
    je .ret
    mov rsi, [rbx+Client.chunk_field]
    mov rax, rdi
    sub rax, rsi
    sub rax, 10
    jz .empty
    mov ecx, 8
.hex:
    mov edx, eax
    and edx, 15
    mov dl, [hex_digits+rdx]
    mov [rsi+rcx-1], dl
    shr eax, 4
    loop .hex
    mov word [rsi+8], 0x0a0d
    put 13,10
.ret:
    ret
.empty:
    mov rdi, rsi                       ; header-only write for text streaming
    ret
last_chunk:
    call seal_chunk
    cmp dword [rbx+Client.keep], 0
    je .ret
    put '0',13,10,13,10
.ret:
    ret

close_event:
    cmp dword [include_usage], 0
    je .end
    put ',"usage":null'
.end:
    put '}',10,10
    ret

%ifndef Q4_HTTP
token_received:
    inc qword [completion_tokens]
    inc qword [generated]
    mov r14, [raw_len]
    lea rdi, [raw+r14]
    mov rsi, ipc_rx+ABI_HEADER
    mov ecx, [ipc_rx+4]
    add r14, rcx
    rep movsb
    mov [raw_len], r14
    call scan_stops
    jc finish_stop
    mov eax, [completion_tokens]
    cmp eax, [max_tokens]
    jae finish_length
    cmp dword [streaming], 0
    jne .stream
    mov rax, [safe_end]
    mov [emitted], rax
    jmp ask_token
.stream:
    cmp dword [chat], 0
    je .stream_emit
    cmp dword [tools_active], 0
    je .stream_emit
    cmp dword [tc_active_tag], 0
    jne ask_token
    call scan_tool_call_tag
.stream_emit:
    mov edi, wire
    call open_chunk
    mov r15, rdi
    call content_event
    cmp rdi, r15
    je ask_token
    jmp stream_next

; Hold back a full or trailing partial "<tool_call>" prefix during SSE streaming
; so raw XML tags never leak into delta.content.
scan_tool_call_tag:
    mov r14, [safe_end]
    mov r12, [emitted]
.off:
    cmp r12, r14
    jae .done
    mov rdx, r14
    sub rdx, r12
    mov ecx, TC_OPEN_LEN
    cmp rcx, rdx
    cmova rcx, rdx
    lea rdi, [raw+r12]
    mov esi, tc_open_tag
    repe cmpsb
    jne .next
    cmp rdx, TC_OPEN_LEN
    jae .full_match
    mov [safe_end], r12
    ret
.full_match:
    mov dword [tc_active_tag], 1
    mov [tc_start_off], r12
    mov [safe_end], r12
    ret
.next:
    inc r12
    jmp .off
.done:
    ret

; Scan raw[0..raw_len) for <tool_call>...</tool_call> JSON blocks.
; Populates tc_count, tc_prefix_end, tc_names_{ptr,len}, tc_args_{ptr,len}.
extract_tool_calls:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov qword [tc_count], 0
    mov qword [tc_prefix_end], 0
    mov r14, [raw_len]
    xor r12d, r12d                    ; scan offset in raw
    mov r15d, tc_scratch              ; bump allocator in tc_scratch
.find_open:
    mov rax, [tc_count]
    cmp rax, MAX_TOOL_CALLS
    jae .done
    lea rax, [r12+TC_OPEN_LEN]
    cmp rax, r14
    ja .done
    lea rdi, [raw+r12]
    mov esi, tc_open_tag
    mov ecx, TC_OPEN_LEN
    repe cmpsb
    je .got_open
    inc r12
    jmp .find_open
.got_open:
    cmp qword [tc_count], 0
    jne .search_close
    mov [tc_prefix_end], r12
.search_close:
    lea r13, [r12+TC_OPEN_LEN]        ; start of inner JSON
    mov rbx, r13
.find_close:
    lea rax, [rbx+TC_CLOSE_LEN]
    cmp rax, r14
    ja .done                          ; unclosed <tool_call>
    lea rdi, [raw+rbx]
    mov esi, tc_close_tag
    mov ecx, TC_CLOSE_LEN
    repe cmpsb
    je .got_close
    inc rbx
    jmp .find_close
.got_close:
    mov rcx, rbx
    sub rcx, r13                      ; inner byte length
    jz .done
    lea rax, [r15+rcx+1]
    cmp rax, tc_scratch_end
    ja .done
    ; Copy inner JSON into tc_scratch so json_parse never mutates raw[]
    mov rbp, r15
    mov rdi, r15
    lea rsi, [raw+r13]
    push rcx
    rep movsb
    pop rcx
    mov r15, rdi
    mov rdi, rbp
    mov rsi, rcx
    call json_parse
    test rax, rax
    jz .done
    cmp byte [rax+J_TYPE], '{'
    jne .done
    getkey nodes,k_name
    test rax, rax
    jz .done
    cmp byte [rax+J_TYPE], '"'
    jne .done
    cmp qword [rax+J_LEN], 0
    je .done
    mov r8, [tc_count]
    mov rdx, [rax+J_DATA]
    mov [tc_names_ptr+r8*8], rdx
    mov rdx, [rax+J_LEN]
    mov [tc_names_len+r8*8], rdx
    getkey nodes,k_arguments
    mov r8, [tc_count]
    test rax, rax
    jz .default_args
    cmp byte [rax+J_TYPE], 'n'
    je .default_args
    cmp byte [rax+J_TYPE], '"'
    jne .ser_args
    mov rdx, [rax+J_DATA]
    mov [tc_args_ptr+r8*8], rdx
    mov rdx, [rax+J_LEN]
    mov [tc_args_len+r8*8], rdx
    jmp .accept
.ser_args:
    mov rdi, r15
    mov rsi, rax
    mov edx, tc_scratch_end
    call json_serialize
    jc .done
    mov r8, [tc_count]
    mov [tc_args_ptr+r8*8], r15
    mov rax, rdi
    sub rax, r15
    mov [tc_args_len+r8*8], rax
    mov r15, rdi
    jmp .accept
.default_args:
    mov qword [tc_args_ptr+r8*8], empty_obj
    mov qword [tc_args_len+r8*8], 2
.accept:
    inc qword [tc_count]
    lea r12, [rbx+TC_CLOSE_LEN]
    jmp .find_open
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Emit one tool_call JSON object at rdi. r12 = index (0..tc_count-1), edx = 1 to include "index".
emit_one_tool_call:
    push rdx
    put '{'
    pop rdx
    test edx, edx
    jz .no_idx
    put '"index":'
    mov rax, r12
    call decimal
    mov byte [rdi], ','
    inc rdi
.no_idx:
    put '"id":"call_'
    mov rax, [rbx+Client.ticket]
    call decimal
    mov byte [rdi], '_'
    inc rdi
    mov rax, r12
    call decimal
    put '","type":"function","function":{"name":"'
    mov rsi, [tc_names_ptr+r12*8]
    mov rdx, [tc_names_len+r12*8]
    add rdx, rsi
    mov r10d, 1
    call escape_span
    put '","arguments":"'
    mov rsi, [tc_args_ptr+r12*8]
    mov rdx, [tc_args_len+r12*8]
    add rdx, rsi
    mov r10d, 1
    call escape_span
    put '"}}'
    ret
%endif

; CF marks a complete match. Withhold partial matches until another
; piece disproves them or generation ends.
scan_stops:
    mov r14, [raw_len]
    mov [safe_end], r14
    mov r12, [emitted]
    cmp qword [stop_count], 0
    je .tested
.offset:
    cmp r12, r14
    jae .tested
    xor r13d, r13d
.stop:
    mov rax, [stops+r13*8]
    mov rcx, [rax+J_LEN]
    mov rsi, [rax+J_DATA]
%ifdef Q4_HTTP
    mov rdi, [r15+Q4Slot.raw]
    add rdi, r12
%else
    lea rdi, [raw+r12]
%endif
    mov rdx, r14
    sub rdx, r12
    cmp rcx, rdx
    cmova rcx, rdx
    repe cmpsb
    jne .advance
    cmp rdx, [rax+J_LEN]
    jae .matched
    cmp r12, [safe_end]
    jae .advance
    mov [safe_end], r12
.advance:
    inc r13d
    cmp r13, [stop_count]
    jb .stop
    inc r12
    jmp .offset
.matched:
    mov [raw_len], r12
    stc
    ret
.tested:
    clc
    ret

; Append a data frame only if at least one complete scalar can be emitted.
content_event:
    mov rbp, rdi
    mov rax, [emitted]
    cmp rax, [safe_end]
    jae .ret
    put 'data: '
    call envelope
    cmp dword [chat], 0
    je .text
    put '{"index":0,"delta":{"content":"'
    jmp .bytes
.text:
    put '{"index":0,"logprobs":null,"text":"'
.bytes:
%ifdef Q4_HTTP
    mov rsi, [r15+Q4Slot.raw]
%else
    mov esi, raw
%endif
    mov rdx, rsi
    add rsi, [emitted]
    add rdx, [safe_end]
    mov r10d, [finished]
    call escape_span
%ifdef Q4_HTTP
    sub rsi, [r15+Q4Slot.raw]
%else
    sub rsi, raw
%endif
    cmp rsi, [emitted]
    je .empty
    mov [emitted], rsi
    cmp dword [chat], 0
    je .text_end
    put '"}'
    jmp .choice
.text_end:
    put '"'
.choice:
    put ',"finish_reason":null}]'
    call close_event
.ret:
    ret
.empty:
    mov rdi, rbp
    ret

%ifndef Q4_HTTP
finish_length:
    mov dword [finished], 2
    jmp finish_response
finish_stop:
    mov dword [finished], 1
finish_response:
    call cancel_if_idle                ; EOS already released the engine
    mov qword [tc_count], 0
    cmp dword [chat], 0
    je .no_tc_extract
    cmp dword [tools_active], 0
    je .no_tc_extract
    call extract_tool_calls
.no_tc_extract:
    mov rax, [raw_len]
    mov [safe_end], rax
    mov edi, wire
    cmp dword [streaming], 0
    jne .sse
%else
finish_response:
    mov rdi, [r15+Q4Slot.wire]
%endif
    http_ok 'application/json'
    call envelope
    cmp dword [chat], 0
    je .text
%ifndef Q4_HTTP
    cmp qword [tc_count], 0
    jne .chat_tc
%endif
    put '{"index":0,"message":{"role":"assistant","content":"'
    jmp .body
%ifndef Q4_HTTP
.chat_tc:
    put '{"index":0,"message":{"role":"assistant","content":'
    cmp qword [tc_prefix_end], 0
    jne .chat_tc_prefix
    put 'null'
    jmp .chat_tc_arr
.chat_tc_prefix:
    mov byte [rdi], '"'
    inc rdi
    mov esi, raw
    mov rdx, [tc_prefix_end]
    add rdx, rsi
    mov r10d, 1
    call escape_span
    mov byte [rdi], '"'
    inc rdi
.chat_tc_arr:
    put ',"tool_calls":['
    xor r12d, r12d
.chat_tc_lp:
    test r12, r12
    jz .chat_tc_item
    mov byte [rdi], ','
    inc rdi
.chat_tc_item:
    xor edx, edx
    call emit_one_tool_call
    inc r12
    cmp r12, [tc_count]
    jb .chat_tc_lp
    put ']}'
    mov dword [finished], 3
    jmp .choice
%endif
.text:
    put '{"index":0,"logprobs":null,"text":"'
.body:
%ifdef Q4_HTTP
    mov rsi, [r15+Q4Slot.raw]
%else
    mov esi, raw
%endif
    mov rdx, [raw_len]
    add rdx, rsi
    mov r10d, 1
    call escape_span
    put '"'
    cmp dword [chat], 0
    je .choice
    put '}'
.choice:
    put ',"finish_reason":'
    call reason
    put '}],'
    call usage_fields
    put '}'
    call seal_length
%ifdef Q4_HTTP
    mov rsi, [r15+Q4Slot.wire]
%else
    jmp .send
.sse:
    call open_chunk
    cmp qword [tc_count], 0
    jne .sse_tc
    call content_event
    call finish_events
    jmp .send
.sse_tc:
    mov rax, [tc_prefix_end]
    mov [safe_end], rax
    call content_event
    xor r12d, r12d
.sse_tc_lp:
    put 'data: '
    call envelope
    put '{"index":0,"delta":{"tool_calls":['
    mov edx, 1
    call emit_one_tool_call
    put ']},"finish_reason":null}]'
    call close_event
    inc r12
    cmp r12, [tc_count]
    jb .sse_tc_lp
    mov dword [finished], 3
    call finish_events
.send:
    mov esi, wire
%endif
    mov eax, SEND_FINAL
    jmp queue_bytes

finish_events:
    put 'data: '
    call envelope
    cmp dword [chat], 0
    je .text_end
    put '{"index":0,"delta":{},"finish_reason":'
    jmp .end_reason
.text_end:
    put '{"index":0,"logprobs":null,"text":"","finish_reason":'
.end_reason:
    call reason
    put '}]'
    call close_event
    cmp dword [include_usage], 0
    je .done
    put 'data: '
    call envelope
    put '],'
    call usage_fields
    put '}',10,10
.done:
    put 'data: [DONE]',10,10
    jmp last_chunk
