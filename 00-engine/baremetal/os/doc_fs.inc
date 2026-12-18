; ============================================================================
; os/doc_fs.inc - Markdown notes in RAM
;
; Up to 16 named texts of up to 8191 bytes: what the model writes down about
; its work (tools doc_write and doc_read of os/agent_harness.inc). A doc with
; the name of an app is that app's notes; a doc needs no app.
;
;   doc_fs_init()                           every doc forgotten
;   doc_fs_find(rdi = name, esi = length)   -> eax = slot (0 to 15) or -1
;   doc_fs_write(rdi = name, esi = length, rdx = text, ecx = length)
;       -> eax = slot, or -1 and rsi = a sentence that says why not.
;       Replaces the doc of that name. A refusal changes nothing.
;   doc_fs_delete(edi = slot)               the doc forgotten, its slot free
;   doc_fs_rename(edi = slot, rsi = name, ecx = length)   the caller has checked the name
;   doc_fs_name_ok(rdi = name, esi = length) -> eax = 1: a name a doc can have
;   doc_meta_ptr(edi = slot) -> rax        DM_NAME, DM_LEN
;   doc_text_ptr(edi = slot) -> rax        the text, a zero after it
;
; Names: 1 to 31 printable ASCII characters without < > " and \.
;
; Needs doc_meta (DOC_MAX_SLOTS * DOC_META_SZ bytes) and doc_pool
; (DOC_MAX_SLOTS * DOC_TEXT_CAP bytes).
; ============================================================================

%define DOC_MAX_SLOTS       16
%define DOC_META_SZ         64
%define DOC_TEXT_CAP        8192

%define DM_NAME             0           ; 32 bytes, zeros after the name; first byte 0: the slot is free
%define DM_LEN              32          ; dd: bytes of text

doc_meta_ptr:
    mov eax,edi
    shl rax,6                           ; * 64
    lea rcx,[doc_meta]
    add rax,rcx
    ret

doc_text_ptr:
    mov eax,edi
    shl rax,13                          ; * 8192
    lea rcx,[doc_pool]
    add rax,rcx
    ret

doc_fs_init:
    lea rdi,[doc_meta]
    xor eax,eax
    mov ecx,(DOC_MAX_SLOTS * DOC_META_SZ) / 8
    rep stosq
    ret

; doc_fs_name_ok(rdi = name, esi = length) -> eax = 1 or 0
doc_fs_name_ok:
    xor eax,eax
    test esi,esi
    jz .ret
    cmp esi,31
    ja .ret
    xor ecx,ecx
.char:
    mov dl,[rdi+rcx]
    cmp dl,0x20
    jb .ret
    cmp dl,0x7e
    ja .ret
    cmp dl,'<'
    je .ret
    cmp dl,'>'
    je .ret
    cmp dl,'"'
    je .ret
    cmp dl,'\'
    je .ret
    inc ecx
    cmp ecx,esi
    jb .char
    mov eax,1
.ret:
    ret

; doc_fs_rename(edi = slot, rsi = name, ecx = length): the text stays
doc_fs_rename:
    push rsi
    push rcx
    call doc_meta_ptr
    mov rdi,rax
    xor eax,eax
    mov ecx,4
    rep stosq                           ; the 32 bytes of the name
    sub rdi,32
    pop rcx
    pop rsi
    rep movsb
    ret

; doc_fs_delete(edi = slot)
doc_fs_delete:
    call doc_meta_ptr
    mov rdi,rax
    xor eax,eax
    mov ecx,DOC_META_SZ / 8
    rep stosq
    ret

; ----------------------------------------------------------------------------
; doc_fs_find(rdi = name, esi = length) -> eax = slot or -1
; ----------------------------------------------------------------------------
doc_fs_find:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    test esi,esi
    jz .none
    cmp esi,31
    ja .none
    xor ebx,ebx
.slot:
    mov edi,ebx
    call doc_meta_ptr
    cmp byte [rax+r13],0                ; the same length,
    jne .next
    cmp byte [rax+r13-1],0              ; and not shorter: no match for a free slot, nor for a
    je .next                            ; name asked for with a zero at its end
    mov rdi,rax
    mov rsi,r12
    mov ecx,r13d
    repe cmpsb                          ; the same bytes
    jne .next
    mov eax,ebx
    jmp .out
.next:
    inc ebx
    cmp ebx,DOC_MAX_SLOTS
    jb .slot
.none:
    mov eax,-1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; doc_fs_write(rdi = name, esi = length, rdx = text, ecx = length)
;   -> eax = slot, or -1 and rsi = why not
; ----------------------------------------------------------------------------
doc_fs_write:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,esi
    mov r14,rdx
    mov r15d,ecx
    call doc_fs_name_ok
    lea rsi,[k_doc_e_name]
    test eax,eax
    jz .refuse
    lea rsi,[k_doc_e_empty]
    test r15d,r15d
    jz .refuse
    lea rsi,[k_doc_e_big]
    cmp r15d,DOC_TEXT_CAP - 1
    ja .refuse
    mov rdi,r12
    mov esi,r13d
    call doc_fs_find
    cmp eax,0
    jge .have
    xor ebx,ebx                         ; a new doc: the first free slot
.free:
    mov edi,ebx
    call doc_meta_ptr
    cmp byte [rax+DM_NAME],0
    je .take
    inc ebx
    cmp ebx,DOC_MAX_SLOTS
    jb .free
    lea rsi,[k_doc_e_full]
    jmp .refuse
.take:
    mov rdi,rax                         ; its name; the slot is zeros
    mov rsi,r12
    mov ecx,r13d
    rep movsb
    mov eax,ebx
.have:
    mov ebx,eax
    mov edi,ebx
    call doc_meta_ptr
    mov [rax+DM_LEN],r15d
    mov edi,ebx
    call doc_text_ptr
    mov rdi,rax
    mov rsi,r14
    mov ecx,r15d
    rep movsb
    mov byte [rdi],0
    mov eax,ebx
    jmp .out
.refuse:
    mov eax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

k_doc_e_name:   db 'a doc name is 1 to 31 printable ASCII characters, without < > " and \',0
k_doc_e_empty:  db 'the text is empty',0
k_doc_e_big:    db 'the text is too long: 8191 bytes at most',0
k_doc_e_full:   db 'there are 16 docs already: write to one of them',0
