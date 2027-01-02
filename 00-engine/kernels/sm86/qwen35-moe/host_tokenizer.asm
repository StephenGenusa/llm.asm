%include "constants.inc"
extern tok_encode_bpe
global g_ctx
%define TEXT_CAP 262144
section .rodata
token_types_key: db 'tokenizer.ggml.token_type',0
tokens_key: db 'tokenizer.ggml.tokens',0
merges_key: db 'tokenizer.ggml.merges',0
pre_tok_key: db 'tokenizer.ggml.pre',0
pre_inkling2: db 'inkling2',0
pre_o200k_harmony: db 'o200k_harmony',0
pre_gpt4o: db 'gpt-4o',0
im_start: db '<|im_start|>'
im_end: db '<|im_end|>'
phi4_im_sep_s: db '<|im_sep|>'
think: db '<think>'
think_end: db '</think>'
muse_bos_s: db '<|begin_of_text|>'
muse_eos_s: db '<|end_of_text|>'
muse_eom_s: db '<|eom|>'
muse_eot_s: db '<|eot|>'
muse_start_s: db '<|start|>'
muse_msg_s: db '<|message|>'
vis_start_q_s: db '<|vision_start|>'
vis_end_q_s: db '<|vision_end|>'
vis_start_g_s: db '<start_of_image>'
vis_end_g_s: db '<end_of_image>'
tok_err: db 'Unsupported GGUF vocabulary or input length',10,0
align 4
%include "unicode.inc"
section .bss
g_ctx: resb CTX_SIZE
vstrings: resq 266240
vtable: resd 524288
mtable: resb 524288*16
byte_ids: resd 256
reverse_bytes: resb 512
merge_buf: resb 4096
text_ids: resd TEXT_CAP+32
classes: resb TEXT_CAP+1
offsets: resd TEXT_CAP+1
text_base: resq 1
nchar: resq 1
out_end: resq 1
vsize: resq 1
token_types: resq 1
tok_start: resd 1
tok_end: resd 1
tok_think: resd 1
tok_think_end: resd 1
tok_bos: resd 1
tok_eos: resd 1
tok_eom: resd 1
tok_message: resd 1
tok_vis_start: resd 1
tok_vis_end: resd 1
is_inkling2: resb 1
alignb 8
section .text
bad_vocab:
    lea rdi,[tok_err]
    jmp fatal
; Address a vocabulary hash slot for the byte string RSI, length RDX.
; Return slot index in EAX and stored token id plus one in EDX.
vslot:
    mov eax,2166136261
    xor ecx,ecx
.hash:
    cmp rcx,rdx
    jae .probe
    movzx edi,byte [rsi+rcx]
    xor eax,edi
    imul eax,eax,16777619
    inc rcx
    jmp .hash
.probe:
    and eax,524287
    mov r8d,[vtable+rax*4]
    test r8d,r8d
    jz .done
    mov rdi,[vstrings+r8*8-8]
    cmp [rdi],rdx
    jne .next
    push rsi
    add rdi,8
    mov rcx,rdx
    repe cmpsb
    pop rsi
    je .done
.next:
    inc eax
    jmp .probe
.done:
    mov edx,r8d
    ret
vid:
    call vslot
    test edx,edx
    jz bad_vocab
    lea eax,[rdx-1]
    ret

tok_ggstr_eq:
    ; rsi -> {u64 len, bytes}, rdi -> NUL-terminated ASCII; preserves rsi, sets ZF on equal
    push rsi
    push rcx
    mov rcx,[rsi]
    add rsi,8
.lp:
    test rcx,rcx
    jz .end
    mov al,[rdi]
    test al,al
    jz .ne
    cmp al,[rsi]
    jne .ne
    inc rdi
    inc rsi
    dec rcx
    jmp .lp
.end:
    cmp byte [rdi],0
    pop rcx
    pop rsi
    ret
.ne:
    or al,1
    pop rcx
    pop rsi
    ret
tokenizer_init:
    lea rdi,[tokens_key]
    call gg_meta
    call string_array
    cmp r12,266240
    ja bad_vocab
    cmp qword [vocab],0
    je .size_ok
    cmp r12,[vocab]
    jne bad_vocab
.size_ok:
    mov [vsize],r12
    xor ebx,ebx
.vocab:
    mov [vstrings+rbx*8],r13
    mov rdx,[r13]
    lea rsi,[r13+8]
    lea r13,[rsi+rdx]
    call vslot
    test edx,edx
    jnz .already
    lea ecx,[rbx+1]
    mov [vtable+rax*4],ecx
.already:
    inc rbx
    cmp rbx,r12
    jb .vocab
    ; Detect SentencePiece (LLAMA_VOCAB_TYPE_SPM): tokenizer.ggml.model in
    ; {"llama", "gemma", "spm"}, OR merges absent while scores is present.
    mov byte [is_spm],0
    mov byte [is_inkling2],0
    lea rdi,[tok_model_key]
    call gg_meta
    test rax,rax
    jz .chk_no_merges
    cmp dword [rax],8
    jne .chk_no_merges
    lea rsi,[rax+4]
    lea rdi,[tok_model_llama]
    call tok_ggstr_eq
    je .enter_spm
    lea rdi,[tok_model_gemma]
    call tok_ggstr_eq
    je .enter_spm
    lea rdi,[tok_model_spm]
    call tok_ggstr_eq
    je .enter_spm
.chk_no_merges:
    lea rdi,[merges_key]
    call gg_meta
    test rax,rax
    jnz .enter_bpe
    lea rdi,[tok_scores_key]
    call gg_meta
    test rax,rax
    jz bad_vocab
.enter_spm:
    mov byte [is_spm],1
    jmp spm_tokenizer_init
.enter_bpe:
    mov edi,mtable
    mov rcx,524288*2
    mov rax,-1
    rep stosq
    lea rdi,[merges_key]
    call gg_meta
    call string_array
    cmp r12,450000
    ja bad_vocab
    xor ebx,ebx
.merge:
    mov r15,[r13]
    cmp r15,4096
    ja bad_vocab
    lea rsi,[r13+8]
    mov rdi,rsi
    mov rcx,r15
    mov al,' '
    repne scasb
    jne bad_vocab
    mov r14,rdi
    mov rdx,rdi
    sub rdx,rsi
    dec rdx
    call vslot
    test edx,edx
    jz .merge_skip_adv
    lea rax,[rdx-1]
    shl rax,32
    push rax
    mov rsi,r14
    lea rdx,[r13+8+r15]
    sub rdx,rsi
    call vslot
    pop r10
    test edx,edx
    jz .merge_skip_adv
    lea rax,[rdx-1]
    or r10,rax
    push r10
    lea rsi,[r13+8]
    mov rcx,r14
    sub rcx,rsi
    dec rcx
    lea rdi,[merge_buf]
    rep movsb
    mov rsi,r14
    lea r13,[r13+8+r15]
    mov rcx,r13
    sub rcx,rsi
    rep movsb
    lea rdx,[r15-1]
    lea rsi,[merge_buf]
    call vslot
    pop r10
    test edx,edx
    jz .merge_next
    lea eax,[rdx-1]
    mov rdx,FIB_MULT_64
    imul rdx,r10
    shr rdx,HT_SHIFT
.probe:
    mov rcx,rdx
    shl rcx,4
    cmp dword [mtable+rcx+HT_RANK],-1
    je .insert
    inc edx
    and edx,524287
    jmp .probe
.insert:
    mov [mtable+rcx],r10
    mov [mtable+rcx+HT_RANK],ebx
    mov [mtable+rcx+HT_MERGED],eax
    jmp .merge_next
.merge_skip_adv:
    lea r13,[r13+8+r15]
.merge_next:
    inc rbx
    cmp rbx,r12
    jb .merge
    lea rdi,[token_types_key]
    call gg_meta
    test rax,rax
    jz bad_vocab
    cmp dword [rax],9
    jne bad_vocab
    cmp dword [rax+4],5
    jne bad_vocab
    mov rcx,[rax+8]
    cmp rcx,[vsize]
    jne bad_vocab
    add rax,16
    mov [token_types],rax
    xor ebx,ebx
    mov r12d,256
.bytes:
    mov eax,ebx
    cmp eax,33
    jb .remap
    cmp eax,126
    jbe .byte
    cmp eax,161
    jb .remap
    cmp eax,172
    jbe .byte
    cmp eax,174
    jae .byte
.remap:
    mov eax,r12d
    inc r12d
.byte:
    mov [reverse_bytes+rax],bl
    lea rsi,[merge_buf]
    mov edx,1
    cmp eax,128
    jb .ascii
    mov ecx,eax
    shr ecx,6
    or ecx,0xc0
    mov [rsi],cl
    and eax,63
    or eax,128
    mov edx,2
.ascii:
    mov [rsi+rdx-1],al
    call vid
    mov [byte_ids+rbx*4],eax
    inc ebx
    cmp ebx,256
    jb .bytes
    mov qword [g_ctx+CTX_B2T_PTR],byte_ids
    mov qword [g_ctx+CTX_HT_PTR],mtable
    mov qword [g_ctx+CTX_HT_MASK],524287
%macro SPECIAL_ID 3
    mov esi,%1
    mov edx,%2
    call vid
    mov [%3],eax
%endmacro
%macro PROBE_OPT 3
    lea rsi,[%1]
    mov edx,%2
    call tok_probe_id
    cmp eax,-1
    je %%skip
    mov [%3],eax
%%skip:
%endmacro
    mov byte [is_inkling2],0
    mov dword [tok_bos],0
    mov dword [tok_eos],0
    mov dword [tok_eom],0
    mov dword [tok_message],0
    mov dword [tok_start],0
    mov dword [tok_end],0
    mov dword [tok_think],0
    mov dword [tok_think_end],0
    mov dword [tok_sot],-1
    mov dword [tok_eot_gemma],-1
    mov dword [tok_hdr_start],-1
    mov dword [tok_hdr_end],-1
    mov dword [tok_inst_start],-1
    mov dword [tok_inst_end],-1
    mov dword [tok_harmony_end],-1
    mov dword [tok_vis_start],-1
    mov dword [tok_vis_end],-1
    mov byte [tok_add_bos],0
    mov byte [spm_add_space_prefix],0
    mov byte [spm_use_prefix],0
    ; Read generic GGUF BOS/EOS/add_bos defaults (overridden below for Qwen/Muse)
    lea rdi,[tok_bos_id_key]
    xor esi,esi
    call tok_opt_u32_id
    mov [tok_bos],eax
    lea rdi,[tok_eos_id_key]
    xor esi,esi
    call tok_opt_u32_id
    mov [tok_eos],eax
    mov [tok_end],eax
    lea rdi,[tok_add_bos_key]
    xor esi,esi
    call tok_opt_bool
    mov [tok_add_bos],al
    ; Check tokenizer.ggml.pre (inkling2 / o200k_harmony / gpt-4o 3-digit grouping)
    lea rdi,[pre_tok_key]
    call gg_meta
    test rax,rax
    jz .no_pre
    cmp dword [rax],8
    jne .no_pre
    lea rsi,[rax+4]
    lea rdi,[pre_inkling2]
    call tok_ggstr_eq
    je .set_o200k
    lea rdi,[pre_o200k_harmony]
    call tok_ggstr_eq
    je .set_o200k
    lea rdi,[pre_gpt4o]
    call tok_ggstr_eq
    jne .no_pre
.set_o200k:
    mov byte [is_inkling2],1
.no_pre:
    ; Distinguish Muse-Glimmer (<|eot|>) from GPT-OSS Harmony (<|start|> + <|end|>)
    lea rsi,[muse_eot_s]
    mov edx,7
    call vslot
    test edx,edx
    jnz .muse_specials
    lea rsi,[im_start]
    mov edx,12
    call vslot
    test edx,edx
    jnz .qwen_specials
    ; Generic BPE specials (Llama 3 / Mistral Tekken / Phi-4 / OLMo2 / Granite / Cohere / GLM-4 / GPT-OSS Harmony)
    PROBE_OPT llama3_sh_s,19,tok_hdr_start
    PROBE_OPT llama3_eh_s,17,tok_hdr_end
    PROBE_OPT llama3_eot_s,10,tok_end
    PROBE_OPT mistral_inst_s,6,tok_inst_start
    PROBE_OPT mistral_einst_s,7,tok_inst_end
    PROBE_OPT gemma_sot_s,15,tok_sot
    PROBE_OPT gemma_eot_s,13,tok_eot_gemma
    PROBE_OPT muse_start_s,9,tok_start
    PROBE_OPT muse_msg_s,11,tok_message
    PROBE_OPT harmony_end_s,7,tok_harmony_end
    PROBE_OPT think,7,tok_think
    PROBE_OPT think_end,8,tok_think_end
    PROBE_OPT vis_start_q_s,16,tok_vis_start
    PROBE_OPT vis_end_q_s,14,tok_vis_end
    PROBE_OPT vis_start_g_s,16,tok_vis_start
    PROBE_OPT vis_end_g_s,14,tok_vis_end
    ret
.qwen_specials:
    SPECIAL_ID im_start,12,tok_start
    SPECIAL_ID im_end,10,tok_end
    PROBE_OPT phi4_im_sep_s,10,tok_message
    PROBE_OPT think,7,tok_think
    PROBE_OPT think_end,8,tok_think_end
    PROBE_OPT vis_start_q_s,16,tok_vis_start
    PROBE_OPT vis_end_q_s,14,tok_vis_end
    ret
.muse_specials:
    SPECIAL_ID muse_bos_s,17,tok_bos
    SPECIAL_ID muse_eos_s,15,tok_eos
    SPECIAL_ID muse_eom_s,7,tok_eom
    SPECIAL_ID muse_eot_s,7,tok_end
    SPECIAL_ID muse_start_s,9,tok_start
    SPECIAL_ID muse_msg_s,11,tok_message
    mov dword [tok_think],0
    mov dword [tok_think_end],0
    ret
string_array:
    test rax,rax
    jz bad_vocab
    cmp dword [rax],9
    jne bad_vocab
    cmp dword [rax+4],8
    jne bad_vocab
    mov r12,[rax+8]
    test r12,r12
    jz bad_vocab
    lea r13,[rax+16]
    ret
; Decode one UTF-8 scalar. Input RSI/ RDX bound the byte range.
; Invalid sequences consume one byte, preserving the byte-level encoding.
utf8:
    movzx eax,byte [rsi]
    inc rsi
    cmp eax,128
    jb .ret
    mov edi,eax
    mov ecx,1
    and eax,31
    cmp edi,0xc2
    jb .invalid
    cmp edi,0xe0
    jb .more
    and eax,15
    inc ecx
    cmp edi,0xf0
    jb .more
    cmp edi,0xf4
    ja .invalid
    and eax,7
    inc ecx
.more:
    mov r9,rsi
.loop:
    cmp rsi,rdx
    jae .rewind
    movzx r8d,byte [rsi]
    xor r8d,128
    cmp r8d,63
    ja .rewind
    shl eax,6
    or eax,r8d
    inc rsi
    loop .loop
.ret:
    ret
.rewind:
    mov rsi,r9
.invalid:
    mov eax,0xfffd
    ret
; Encode RSI, RDX bytes to RDI (caller reserves one ID per byte).
encode_text:
    cmp byte [is_spm],0
    jne spm_encode_text
    mov [text_base],rsi
    mov [out_end],rdi
    cmp rdx,TEXT_CAP
    ja bad_vocab
    add rdx,rsi
    xor ebx,ebx
.class:
    mov rax,rsi
    sub rax,[text_base]
    mov [offsets+rbx*4],eax
    cmp rsi,rdx
    jae .split
    call utf8
    shl eax,3
    or eax,7
    xor ecx,ecx
    mov edi,N_RANGES
.search:
    lea r8,[rcx+rdi]
    shr r8,1
    cmp r8,rcx
    je .found
    cmp [char_ranges+r8*4],eax
    cmovbe rcx,r8
    cmova rdi,r8
    jmp .search
.found:
    mov eax,[char_ranges+rcx*4]
    and eax,7
    mov [classes+rbx],al
    inc rbx
    jmp .class
.split:
    mov [nchar],rbx
    mov byte [classes+rbx],0
    xor r12d,r12d
.piece:
    cmp r12,[nchar]
    jae .done
    lea r13,[r12+1]
    mov rdx,[text_base]
    mov ecx,[offsets+r12*4]
    lea r14,[rdx+rcx]
    cmp byte [r14],39
    jne .word
    cmp r13,[nchar]
    jae .word
    movzx eax,byte [r14+1]
    or eax,32
    cmp al,'s'
    je .short
    cmp al,'t'
    je .short
    cmp al,'m'
    je .short
    cmp al,'d'
    je .short
    lea rcx,[r13+1]
    cmp rcx,[nchar]
    jae .word
    movzx eax,word [r14+1]
    or eax,0x2020
    cmp ax,'re'
    je .long
    cmp ax,'ve'
    je .long
    cmp ax,'ll'
    jne .word
.long:
    inc r13
.short:
    inc r13
    jmp .emit
.word:
    movzx eax,byte [classes+r12]
    cmp eax,3
    jne .not_digit
    cmp byte [is_inkling2],0
    je .emit
    ; inkling2 (o200k): \p{N}{1,3} — group up to 3 consecutive digits
    cmp r13,[nchar]
    jae .emit
    cmp byte [classes+r13],3
    jne .emit
    inc r13
    cmp r13,[nchar]
    jae .emit
    cmp byte [classes+r13],3
    jne .emit
    inc r13
    jmp .emit
.not_digit:
    cmp eax,5
    je .whitespace
    movzx ecx,byte [classes+r13]
    dec ecx
    cmp ecx,1
    jbe .letters
    cmp eax,2
    jbe .emit
    cmp eax,6
    je .punct
    cmp byte [r14],32
    jne .whitespace
    cmp byte [classes+r13],6
    jne .whitespace
.punct:
    cmp byte [classes+r13],6
    jne .lineend
    inc r13
    jmp .punct
.lineend:
    cmp byte [classes+r13],5
    jne .emit
    inc r13
    jmp .lineend
.letters:
    inc r13
    movzx eax,byte [classes+r13]
    dec eax
    cmp eax,1
    jbe .letters
    jmp .emit
.whitespace:
    xor ecx,ecx
    mov r13,r12
.space_loop:
    movzx eax,byte [classes+r13]
    sub eax,4
    cmp eax,1
    ja .space_end
    inc r13
    cmp eax,1
    cmove rcx,r13
    jmp .space_loop
.space_end:
    test rcx,rcx
    jz .trailing
    mov r13,rcx
    jmp .emit
.trailing:
    cmp r13,[nchar]
    je .emit
    lea rcx,[r12+1]
    cmp r13,rcx
    jbe .emit
    dec r13
.emit:
    mov edi,[offsets+r12*4]
    mov esi,[offsets+r13*4]
    sub rsi,rdi
    add rdi,[text_base]
    ; inkling2 ignore_merges: if whole GPT-2 byte-mapped piece is in vocab, emit directly!
    cmp byte [is_inkling2],0
    je .emit_bpe
    cmp rsi,512
    ja .emit_bpe
    push rdi
    push rsi
    ; Map raw bytes [rdi..rdi+rsi) -> GPT-2 UTF-8 in merge_buf
    xor ecx,ecx                     ; src idx
    xor r8d,r8d                     ; dst len
.im_map:
    cmp rcx,rsi
    jae .im_probe
    movzx eax,byte [rdi+rcx]
    mov eax,[byte_ids+rax*4]
    mov r9,[vstrings+rax*8]
    mov r10,[r9]                    ; byte len (1 or 2)
    add r9,8
    lea r11,[r8+r10]
    cmp r11,4096
    ja .im_miss
.im_cp:
    mov al,[r9]
    mov [merge_buf+r8],al
    inc r9
    inc r8
    dec r10
    jnz .im_cp
    inc rcx
    jmp .im_map
.im_probe:
    lea rsi,[merge_buf]
    mov rdx,r8
    call vslot
    test edx,edx
    jz .im_miss
    pop rsi
    pop rdi
    dec edx
    mov rax,[out_end]
    mov [rax],edx
    add qword [out_end],4
    mov r12,r13
    jmp .piece
.im_miss:
    pop rsi
    pop rdi
.emit_bpe:
    mov rdx,[out_end]
    mov rcx,rsi
    call tok_encode_bpe
    shl rax,2
    add [out_end],rax
    mov r12,r13
    jmp .piece
.done:
    mov rdi,[out_end]
    ret
; Decode one token to stdout. Vocabulary symbols use the GPT byte mapping
; (or U+2581 / <0xXX> decoding for SentencePiece models).
decode_token_piece:
    cmp byte [is_spm],0
    jne spm_decode_token_piece
    mov rax,[vstrings+rdi*8]
    lea rsi,[rax+8]
    mov rdx,[rax]
    cmp rdx,4096
    ja bad_vocab
    add rdx,rsi
    xor ebx,ebx
.loop:
    cmp rsi,rdx
    jae .done
    call utf8
    cmp eax,511
    ja bad_vocab
    mov al,[reverse_bytes+rax]
    mov [merge_buf+rbx],al
    inc ebx
    jmp .loop
.done:
    lea rsi,[merge_buf]
    mov rdx,rbx
    ret
write_token:
    call decode_token_piece
    mov edi,1
    jmp sys_write_all

section .bss
raw_cursor: resq 1
raw_start: resq 1
raw_end: resq 1
raw_out: resq 1
raw_id: resd 1
section .text
; Tokenize an explicitly formatted raw string (ChatML, Gemma, Llama3, Mistral).
; Chat user messages use encode_text directly, so literal markers stay text.
encode_raw:
    mov [raw_cursor],rsi
    mov [raw_start],rsi
    add rdx,rsi
    mov [raw_end],rdx
    mov [raw_out],rdi
    mov al,[spm_add_space_prefix]
    mov [spm_raw_prefix],al
.scan:
    mov rsi,[raw_cursor]
    cmp rsi,[raw_end]
    jae .tail
    inc qword [raw_cursor]
    movzx eax,byte [rsi]
    cmp al,'<'
    je .scan_angle
    cmp al,'['
    jne .scan
    mov al,']'
    jmp .scan_close
.scan_angle:
    mov al,'>'
.scan_close:
    mov rdi,rsi
    mov rcx,[raw_end]
    sub rcx,rsi
    mov edx,256
    cmp rcx,rdx
    cmova rcx,rdx
    repne scasb
    jne .scan
    mov rdx,rdi
    sub rdx,rsi
    push rdi
    push rsi
    call vslot
    pop rsi
    pop rdi
    test edx,edx
    jz .scan
    dec edx
    cmp dword [tok_think],0
    je .not_think_tok
    cmp edx,[tok_think]
    je .marker
.not_think_tok:
    cmp dword [tok_think_end],0
    je .not_think_end_tok
    cmp edx,[tok_think_end]
    je .marker
.not_think_end_tok:
    mov rcx,[token_types]
    test rcx,rcx
    jz .scan
    mov ecx,[rcx+rdx*4]
    sub ecx,3
    cmp ecx,1
    ja .scan
.marker:
    mov [raw_id],edx
    mov [raw_cursor],rdi
    mov rdx,rsi
    mov rsi,[raw_start]
    sub rdx,rsi
    test rdx,rdx
    jz .emit_marker
    mov al,[spm_raw_prefix]
    mov [spm_use_prefix],al
    mov byte [spm_raw_prefix],0
    mov rdi,[raw_out]
    call encode_text
    mov [raw_out],rdi
.emit_marker:
    mov rdi,[raw_out]
    mov eax,[raw_id]
    stosd
    mov [raw_out],rdi
    ; After any non-BOS special token (e.g. [INST]), do not prepend an extra ▁
    cmp eax,[tok_bos]
    je .after_marker
    mov byte [spm_raw_prefix],0
.after_marker:
    mov rax,[raw_cursor]
    mov [raw_start],rax
    jmp .scan
.tail:
    mov rsi,[raw_start]
    mov rdx,[raw_end]
    sub rdx,rsi
    mov al,[spm_raw_prefix]
    mov [spm_use_prefix],al
    mov rdi,[raw_out]
    call encode_text
    mov al,[spm_add_space_prefix]
    mov [spm_use_prefix],al
    ret

%include "host_spm.inc"
