; ============================================================================
; os/app_store.inc - apps kept on the USB drive's data partition (or boot partition)
;
; The apps of os/app_fs.inc live in RAM. These calls write them to files in
; the directory LLMASM of the partition drivers/usb_storage/usb_msc.inc chose
; (LLM_ASM_DATA when present, else the boot partition) via drivers/usb_storage/fat.inc
; and read them back, so that an app is still there after the power was off.
;
;   app_store_save(edi = slot, 0 to 15) -> eax = 0, FAT_E_* or APP_E_*
;   app_store_save_all()                -> eax = apps saved, edx = apps not saved
;       All but the built-in starter app, while that is unchanged.
;   app_store_load(rsi = name, ecx = length, r9d = 1 open it) -> eax
;       The saved app into the registry, in place of what RAM holds.
;   app_store_load_all()                -> eax = apps loaded, edx = files that
;       are app files but could not be loaded. Writes nothing. For boot.
;   app_store_err_text(eax)             -> rsi = a sentence
;
; The docs of os/doc_fs.inc go the same way, as Markdown files:
;   app_store_save_doc(edi = slot)      -> eax
;   app_store_load_doc(rsi = name, ecx = length) -> eax
;   app_store_delete(rsi = name, ecx = length) -> eax, edx = files removed
;       Every file of that name: its source in either language and its doc
;       (edx: bit 0 the .C, bit 1 the .HTM, bit 2 the .MD). RAM is not touched.
;   app_store_scan()                    -> eax
;       RAM against the drive, writing nothing: app_store_st_app and
;       app_store_st_doc say of each slot whether it is not saved, saved, or
;       changed since; app_store_only lists the app and doc files whose app
;       or doc is not in RAM (the first APP_STORE_ONLY_MAX of them).
;   app_store_unload(rsi = name, ecx = length) -> eax, edx = what left RAM
;       The app and the doc of that name out of RAM, their files kept: only
;       when each is on the drive as it is in RAM (APP_E_UNSAVED otherwise).
;   app_store_rename(rsi = name, ecx = length, rdi = new name, edx = length)
;       -> eax, edx = what was renamed
;       The app and the doc of that name in RAM get the new name, and so do
;       their files. With no file system in use: RAM alone.
; app_store_save_all saves them after the apps (ecx = docs saved; edx counts
; the docs not saved too) and app_store_load_all loads them (ecx = docs loaded,
; edx counts the .MD files that could not be).
;
; A file is the app's source under one line with its name:
;       // llm.asm app: <name>                  in NAME.C   (lang "c")
;       <!-- llm.asm app: <name> -->            in NAME.HTM (lang "web")
;       <!-- llm.asm doc: <name> -->            in NAME.MD  (a doc)
; A .C or .HTM file without that line is an app too, and a .MD file a doc,
; named as the file is, in lower case: one written or edited on another
; computer.
;
; The file's name is the app's name in upper case if that is 1 to 8 of
; a-z 0-9 _ -. Any other name gives four characters of it (letters and digits,
; _ for the rest) and four hex digits of a hash of all of it. Two apps can so
; ask for one file: a file whose first line names another app is not
; overwritten (APP_E_CLASH), nor loaded as this one.
;
; Names that can be saved: 1 to 31 printable ASCII characters, without < and >.
;
; Every call leaves the FAT driver in the root directory.
;
; Needs os/app_fs.inc (app_meta_ptr, app_src_ptr, app_fs_write, app_fs_is_builtin, app_fs_delete,
; app_fs_rename, AM_*, APP_*),
; os/doc_fs.inc and drivers/usb_storage/fat.inc.
; ============================================================================

%define APP_E_CLASH     20              ; the file belongs to another app
%define APP_E_LANG      21              ; not a C or web app
%define APP_E_COMPILE   22              ; loaded, and the registry refused it (app_last_err says why)
%define APP_STORE_DOC   4               ; where a language is asked for: a doc's file (no app language)
%define APP_STORE_LIB   5               ; reusable Tiny-C library file (.H)
%define APP_E_UNSAVED   23              ; not on the drive as it is in RAM
%define APP_E_EXISTS    24              ; the name is taken
%define APP_STORE_CAP   (APP_SRC_CAP+128)   ; the largest file of ours
%define APP_STORE_PAGE  64              ; files listed at a time
%define APP_STORE_ONLY_MAX 24           ; app_store_scan: files not in RAM that it lists
%define APP_STORE_ONLY_SZ  34
%define APP_ST_NOT_SAVED 0
%define APP_ST_SAVED     1
%define APP_ST_CHANGED   2

k_as_dir:       db 'LLMASM',0
k_as_hdr_c:     db '// llm.asm app: '
K_AS_HDR_C_LEN  equ $-k_as_hdr_c
k_as_hdr_web:   db '<!-- llm.asm app: '
K_AS_HDR_WEB_LEN equ $-k_as_hdr_web
k_as_hdr_doc:   db '<!-- llm.asm doc: '
K_AS_HDR_DOC_LEN equ $-k_as_hdr_doc
k_as_hdr_lib:   db '// llm.asm lib: '
K_AS_HDR_LIB_LEN equ $-k_as_hdr_lib

; app_store_hdr(eax = language) -> rsi = the words its first line starts with, ecx = their length
app_store_hdr:
    lea rsi,[k_as_hdr_c]
    mov ecx,K_AS_HDR_C_LEN
    cmp eax,APP_LANG_C
    je .ret
    lea rsi,[k_as_hdr_lib]
    mov ecx,K_AS_HDR_LIB_LEN
    cmp eax,APP_STORE_LIB
    je .ret
    lea rsi,[k_as_hdr_web]
    mov ecx,K_AS_HDR_WEB_LEN
    cmp eax,APP_LANG_WEB
    je .ret
    lea rsi,[k_as_hdr_doc]
    mov ecx,K_AS_HDR_DOC_LEN
.ret:
    ret

; ----------------------------------------------------------------------------
; app_store_file(rsi = name, ecx = length, edx = language) -> eax = 0 and
; app_store_fname, or FAT_E_NAME, APP_E_LANG
; ----------------------------------------------------------------------------
app_store_file:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13d,ecx
    mov ebx,edx
    cmp ebx,APP_LANG_C
    je .lang_ok
    cmp ebx,APP_STORE_DOC
    je .lang_ok
    cmp ebx,APP_STORE_LIB
    je .lang_ok
    cmp ebx,APP_LANG_WEB
    jne .lang
.lang_ok:
    test r13d,r13d
    jz .bad
    cmp r13d,31
    ja .bad
    xor eax,eax
.printable:
    movzx edx,byte [r12+rax]
    cmp dl,0x20
    jb .bad
    cmp dl,0x7E
    ja .bad
    cmp dl,'<'
    je .bad
    cmp dl,'>'
    je .bad
    inc eax
    cmp eax,r13d
    jb .printable
    lea rdi,[app_store_fname]
    cmp r13d,8
    ja .hashed
    xor eax,eax                         ; all of a-z 0-9 _ - : the name itself
.plain:
    movzx edx,byte [r12+rax]
    cmp dl,'_'
    je .plain_next
    cmp dl,'-'
    je .plain_next
    cmp dl,'0'
    jb .hashed
    cmp dl,'9'
    jbe .plain_next
    cmp dl,'a'
    jb .hashed
    cmp dl,'z'
    ja .hashed
.plain_next:
    inc eax
    cmp eax,r13d
    jb .plain
    xor eax,eax
.copy:
    movzx edx,byte [r12+rax]
    cmp dl,'a'
    jb .store
    sub dl,32
.store:
    mov [rdi],dl
    inc rdi
    inc eax
    cmp eax,r13d
    jb .copy
    jmp .ext
.hashed:
    xor eax,eax                         ; four characters of it
.four:
    mov dl,'_'
    cmp eax,r13d
    jae .four_store
    mov dl,[r12+rax]
    cmp dl,'0'
    jb .four_other
    cmp dl,'9'
    jbe .four_store
    cmp dl,'A'
    jb .four_other
    cmp dl,'Z'
    jbe .four_store
    cmp dl,'a'
    jb .four_other
    cmp dl,'z'
    ja .four_other
    sub dl,32
    jmp .four_store
.four_other:
    mov dl,'_'
.four_store:
    mov [rdi],dl
    inc rdi
    inc eax
    cmp eax,4
    jb .four
    mov eax,0x811C9DC5                  ; FNV-1a of all of it, folded to 16 bits
    xor ecx,ecx
.hash:
    movzx edx,byte [r12+rcx]
    xor eax,edx
    imul eax,eax,0x01000193
    inc ecx
    cmp ecx,r13d
    jb .hash
    mov edx,eax
    shr edx,16
    xor eax,edx
    mov ecx,4
.hex:
    rol ax,4
    mov edx,eax
    and edx,15
    cmp dl,10
    jb .digit
    add dl,7
.digit:
    add dl,'0'
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .hex
.ext:
    cmp ebx,APP_LANG_WEB
    je .web
    mov dword [rdi],'.MD'
    cmp ebx,APP_STORE_DOC
    je .ok
    mov dword [rdi],'.H'
    cmp ebx,APP_STORE_LIB
    je .ok
    mov dword [rdi],'.C'
    jmp .ok
.web:
    mov dword [rdi],'.HTM'
    mov byte [rdi+4],0
.ok:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov eax,FAT_E_NAME
    jmp .out
.lang:
    mov eax,APP_E_LANG
    jmp .out

; ----------------------------------------------------------------------------
; app_store_ext(rsi = "NAME.EXT",0) -> eax = the language of an app file,
; APP_STORE_DOC for a doc's, 0 = neither; ecx = the length of NAME
; ----------------------------------------------------------------------------
app_store_ext:
    xor ecx,ecx
.dot:
    mov al,[rsi+rcx]
    test al,al
    jz .none
    inc ecx
    cmp al,'.'
    jne .dot
    mov eax,APP_LANG_C
    cmp word [rsi+rcx],'C'              ; with the zero
    je .ret
    mov eax,APP_STORE_LIB
    cmp word [rsi+rcx],'H'              ; with the zero
    je .ret
    mov eax,APP_LANG_WEB
    cmp dword [rsi+rcx],'HTM'
    je .ret
    mov eax,APP_STORE_DOC
    cmp word [rsi+rcx],'MD'
    jne .none
    cmp byte [rsi+rcx+2],0
    je .ret
.none:
    xor eax,eax
.ret:
    dec ecx
    ret

; ----------------------------------------------------------------------------
; app_store_parse(rsi = the name of an app file, edx = bytes of it in
; app_store_buf) -> eax = language; app_store_name/_nlen, app_store_src/_slen
; ----------------------------------------------------------------------------
app_store_parse:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov r13d,edx
    call app_store_ext
    mov ebx,eax
    mov r14d,ecx                        ; length of the file's base name
    lea rdi,[app_store_buf]
    mov eax,ebx
    call app_store_hdr
    cmp r13d,ecx
    jb .unnamed
    mov edx,ecx
    repe cmpsb
    jne .unnamed
    mov ecx,r13d                        ; rdi = after the words; ecx = bytes from there
    sub ecx,edx
    xor eax,eax                         ; length of the name
.name:
    cmp eax,ecx
    jae .unnamed                        ; the file ends in the line
    movzx esi,byte [rdi+rax]
    cmp ebx,APP_LANG_C
    je .name_c_or_lib
    cmp ebx,APP_STORE_LIB
    jne .name_web
.name_c_or_lib:
    cmp sil,10
    je .name_c_lf
    cmp sil,13
    jne .name_char
    lea r8d,[rax+2]
    cmp r8d,ecx
    ja .unnamed
    cmp byte [rdi+rax+1],10
    jne .unnamed
    jmp .named
.name_c_lf:
    lea r8d,[rax+1]
    jmp .named
.name_web:
    lea r8d,[rax+5]
    cmp r8d,ecx
    ja .name_char
    cmp dword [rdi+rax],' -->'
    jne .name_char
    cmp byte [rdi+rax+4],10
    je .named
    cmp byte [rdi+rax+4],13
    jne .name_char
    lea r8d,[rax+6]
    cmp r8d,ecx
    ja .name_char
    cmp byte [rdi+rax+5],10
    je .named
.name_char:
    cmp sil,0x20
    jb .unnamed
    cmp sil,0x7E
    ja .unnamed
    inc eax
    cmp eax,32
    jb .name
    jmp .unnamed
.named:                                 ; eax = length of the name, r8d = of the rest of the line
    test eax,eax
    jz .unnamed
    mov [app_store_nlen],eax
    lea rdx,[rdi+r8]
    mov [app_store_src],rdx
    sub ecx,r8d
    mov [app_store_slen],ecx
    mov rsi,rdi
    lea rdi,[app_store_name]
    mov ecx,eax
    rep movsb
    jmp .done
.unnamed:                               ; no first line of ours: named as the file is
    mov [app_store_nlen],r14d
    lea rax,[app_store_buf]
    mov [app_store_src],rax
    mov [app_store_slen],r13d
    lea rdi,[app_store_name]
    xor ecx,ecx
.lower:
    mov al,[r12+rcx]
    cmp al,'A'
    jb .lower_store
    cmp al,'Z'
    ja .lower_store
    add al,32
.lower_store:
    mov [rdi+rcx],al
    inc ecx
    cmp ecx,r14d
    jb .lower
.done:
    mov eax,ebx
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; app_store_same(rsi = name, ecx = length) -> ZF = 1: the name app_store_parse found
app_store_same:
    cmp [app_store_nlen],ecx
    jne .ret
    lea rdi,[app_store_name]
    repe cmpsb
.ret:
    ret

; app_store_root() : the FAT driver back in the root directory. Keeps rax.
app_store_root:
    push rax
    xor esi,esi
    call fat_cd
    pop rax
    ret

; ----------------------------------------------------------------------------
; app_store_save(edi = slot) -> eax
; ----------------------------------------------------------------------------
app_store_save:
    push rbx
    mov ebx,edi
    call app_meta_ptr
    mov rsi,rax
    mov edx,[rax+AM_LANG]
    mov r9d,[rax+AM_SRC_LEN]
    test edx,edx
    jz .none
    push rsi
    push rdx
    push r9
    mov edi,ebx
    call app_src_ptr
    mov r8,rax
    pop r9
    pop rdx
    pop rsi
    pop rbx
    jmp app_store_put
.none:
    mov eax,FAT_E_NOTFOUND
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_save_doc(edi = slot of os/doc_fs.inc) -> eax
; ----------------------------------------------------------------------------
app_store_save_doc:
    push rbx
    mov ebx,edi
    call doc_meta_ptr
    mov rsi,rax
    mov r9d,[rax+DM_LEN]
    cmp byte [rax+DM_NAME],0
    je .none
    push rsi
    push r9
    mov edi,ebx
    call doc_text_ptr
    mov r8,rax
    pop r9
    pop rsi
    mov edx,APP_STORE_DOC
    pop rbx
    jmp app_store_put
.none:
    mov eax,FAT_E_NOTFOUND
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_save_lib(edi = slot of os/lib_fs.inc) -> eax
; ----------------------------------------------------------------------------
app_store_save_lib:
    push rbx
    mov ebx,edi
    call lib_meta_ptr
    mov rsi,rax
    mov r9d,[rax+LM_LEN]
    cmp byte [rax+LM_NAME],0
    je .none
    push rsi
    push r9
    mov edi,ebx
    call lib_src_ptr
    mov r8,rax
    pop r9
    pop rsi
    mov edx,APP_STORE_LIB
    pop rbx
    jmp app_store_put
.none:
    mov eax,FAT_E_NOTFOUND
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_put(rsi = name and a zero, edx = language or APP_STORE_DOC,
;               r8 = the text, r9d = its length) -> eax
; The file of that name and kind, written or replaced.
; ----------------------------------------------------------------------------
app_store_put:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi
    mov r13d,edx
    mov r15,r8
    mov ebx,r9d
    xor r14d,r14d                       ; length of its name
.length:
    cmp byte [r12+r14],0
    je .file
    inc r14d
    jmp .length
.file:
    mov rsi,r12
    mov ecx,r14d
    mov edx,r13d
    call app_store_file
    test eax,eax
    jnz .out
    lea rsi,[k_as_dir]
    mov edi,1
    call fat_cd
    test eax,eax
    jnz .out
    lea rsi,[app_store_fname]           ; is the file there, and whose?
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    cmp eax,FAT_E_NOTFOUND
    je .build
    cmp eax,FAT_E_BIG                   ; larger than any of ours
    je .clash
    test eax,eax
    jnz .back
    lea rsi,[app_store_fname]
    call app_store_parse
    mov rsi,r12
    mov ecx,r14d
    call app_store_same
    jne .clash
.build:
    lea rdi,[app_store_buf]
    mov eax,r13d
    call app_store_hdr
    rep movsb
    mov rsi,r12
    mov ecx,r14d
    rep movsb
    cmp r13d,APP_LANG_C
    je .line_end
    cmp r13d,APP_STORE_LIB
    je .line_end
    mov dword [rdi],' -->'
    add rdi,4
.line_end:
    mov byte [rdi],10
    inc rdi
    mov rsi,r15
    mov ecx,ebx
    rep movsb
    lea rax,[app_store_buf]
    mov rdx,rdi
    sub rdx,rax
    lea rsi,[app_store_fname]
    mov rdi,rax
    call fat_write
.back:
    call app_store_root
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.clash:
    mov eax,APP_E_CLASH
    jmp .back

; ----------------------------------------------------------------------------
; app_store_save_all() -> eax = apps saved, ecx = docs saved,
;                         edx = apps and docs not saved
; ----------------------------------------------------------------------------
app_store_save_all:
    push rbx
    push r12
    push r13
    push r14
    xor ebx,ebx
    xor r12d,r12d
    xor r13d,r13d
    xor r14d,r14d                       ; docs saved
.slot:
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_NONE
    je .next
    mov edi,ebx
    call app_fs_is_builtin              ; comes with every boot: a copy on the drive would only
    test eax,eax                        ; keep a newer release's version from showing
    jnz .next
    mov edi,ebx
    call app_store_save
    test eax,eax
    jz .saved
    inc r13d
    jmp .next
.saved:
    inc r12d
.next:
    inc ebx
    cmp ebx,APP_MAX_SLOTS
    jb .slot
    xor ebx,ebx
.doc:
    mov edi,ebx
    call doc_meta_ptr
    cmp byte [rax+DM_NAME],0
    je .doc_next
    mov edi,ebx
    call app_store_save_doc
    test eax,eax
    jz .doc_saved
    inc r13d
    jmp .doc_next
.doc_saved:
    inc r14d
.doc_next:
    inc ebx
    cmp ebx,DOC_MAX_SLOTS
    jb .doc
    mov dword [app_store_nlibs],0
    xor ebx,ebx
.lib:
    mov edi,ebx
    call lib_meta_ptr
    cmp byte [rax+LM_NAME],0
    je .lib_next
    mov edi,ebx
    call app_store_save_lib
    test eax,eax
    jz .lib_saved
    inc r13d
    jmp .lib_next
.lib_saved:
    inc dword [app_store_nlibs]
.lib_next:
    inc ebx
    cmp ebx,LIB_MAX_SLOTS
    jb .lib
    mov eax,r12d
    mov edx,r13d
    mov ecx,r14d
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_load(rsi = name, ecx = length, r9d = 1 open it) -> eax
; ----------------------------------------------------------------------------
app_store_load:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov r13d,ecx
    mov r14d,r9d
    mov ebx,APP_LANG_C
.language:
    mov rsi,r12
    mov ecx,r13d
    mov edx,ebx
    call app_store_file
    test eax,eax
    jnz .out
    lea rsi,[k_as_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .out
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    test eax,eax
    jz .have
    cmp eax,FAT_E_NOTFOUND
    je .other
    cmp eax,FAT_E_BIG
    je .other
    jmp .back
.have:
    lea rsi,[app_store_fname]
    call app_store_parse
    mov rsi,r12
    mov ecx,r13d
    call app_store_same
    jne .other                          ; another app's file
    call app_store_root
    mov rdi,r12
    mov esi,r13d
    mov rdx,[app_store_src]
    mov ecx,[app_store_slen]
    mov r8d,ebx
    mov r9d,r14d
    call app_fs_write
    cmp eax,0
    mov eax,0
    jge .out
    mov eax,APP_E_COMPILE
    jmp .out
.other:
    cmp ebx,APP_LANG_WEB
    je .none
    mov ebx,APP_LANG_WEB
    jmp .language
.none:
    mov eax,FAT_E_NOTFOUND
.back:
    call app_store_root
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_load_doc(rsi = name, ecx = length) -> eax
; The saved doc into os/doc_fs.inc, in place of what RAM holds.
; ----------------------------------------------------------------------------
app_store_load_doc:
    push r12
    push r13
    mov r12,rsi
    mov r13d,ecx
    mov edx,APP_STORE_DOC
    call app_store_file
    test eax,eax
    jnz .out
    lea rsi,[k_as_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .out
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    cmp eax,FAT_E_BIG                   ; no doc of ours is that large
    je .none
    test eax,eax
    jnz .back
    lea rsi,[app_store_fname]
    call app_store_parse
    mov rsi,r12
    mov ecx,r13d
    call app_store_same
    jne .none                           ; another doc's file
    mov rdi,r12
    mov esi,r13d
    mov rdx,[app_store_src]
    mov ecx,[app_store_slen]
    call doc_fs_write
    cmp eax,0
    mov eax,0
    jge .back
.none:
    mov eax,FAT_E_NOTFOUND
.back:
    call app_store_root
.out:
    pop r13
    pop r12
    ret

; ----------------------------------------------------------------------------
; app_store_load_lib(rsi = name, ecx = length) -> eax
; Reloads a saved /LLMASM/<8.3>.H library into os/lib_fs.inc.
; ----------------------------------------------------------------------------
app_store_load_lib:
    push r12
    push r13
    mov r12,rsi
    mov rdi,rsi
    mov esi,ecx
    call lib_fs_canon_len
    test eax,eax
    jz .bad_name
    mov r13d,eax
    mov rsi,r12
    mov ecx,r13d
    mov edx,APP_STORE_LIB
    call app_store_file
    test eax,eax
    jnz .out
    lea rsi,[k_as_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .out
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    cmp eax,FAT_E_BIG
    je .none
    test eax,eax
    jnz .back
    lea rsi,[app_store_fname]
    call app_store_parse
    mov rsi,r12
    mov ecx,r13d
    call app_store_same
    jne .none
    mov rdi,r12
    mov esi,r13d
    mov rdx,[app_store_src]
    mov ecx,[app_store_slen]
    call lib_fs_write
    cmp eax,0
    mov eax,0
    jge .back
.none:
    mov eax,FAT_E_NOTFOUND
.back:
    call app_store_root
.out:
    pop r13
    pop r12
    ret
.bad_name:
    mov eax,FAT_E_NAME
    jmp .out

; ----------------------------------------------------------------------------
; app_store_unload_lib(rsi = name, ecx = length) -> eax
; Removes a saved library from RAM while keeping /LLMASM/<8.3>.H on disk.
; Refuses with APP_E_UNSAVED unless RAM matches the saved file.
; ----------------------------------------------------------------------------
app_store_unload_lib:
    push rbx
    mov rdi,rsi
    mov esi,ecx
    call lib_fs_find
    cmp eax,0
    jl .nf
    mov ebx,eax
    call app_store_scan
    test eax,eax
    jnz .out
    lea rdx,[app_store_st_lib]
    cmp byte [rdx+rbx],APP_ST_SAVED
    jne .unsaved
    mov edi,ebx
    call lib_fs_delete
    xor eax,eax
    jmp .out
.nf:
    mov eax,FAT_E_NOTFOUND
    jmp .out
.unsaved:
    mov eax,APP_E_UNSAVED
.out:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_delete_lib(rsi = name, ecx = length) -> eax = 0 or FAT_E_*,
;                                                   edx = 1 if removed else 0
; Deletes only the matching /LLMASM/<8.3>.H file. RAM is not touched.
; ----------------------------------------------------------------------------
app_store_delete_lib:
    push r12
    push r13
    push r14
    mov r12,rsi
    xor r14d,r14d
    mov rdi,rsi
    mov esi,ecx
    call lib_fs_canon_len
    test eax,eax
    jz .done_no_cd
    mov r13d,eax
    mov rsi,r12
    mov ecx,r13d
    mov edx,APP_STORE_LIB
    call app_store_file
    test eax,eax
    jnz .done_no_cd
    lea rsi,[k_as_dir]
    xor edi,edi
    call fat_cd
    cmp eax,FAT_E_NOTFOUND
    je .done_no_cd
    test eax,eax
    jnz .out
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    cmp eax,FAT_E_NOTFOUND
    je .done_ok
    cmp eax,FAT_E_BIG
    je .done_ok
    cmp eax,FAT_E_TYPE
    je .done_ok
    test eax,eax
    jnz .back
    lea rsi,[app_store_fname]
    call app_store_parse
    mov rsi,r12
    mov ecx,r13d
    call app_store_same
    jne .done_ok
    lea rsi,[app_store_fname]
    call fat_delete
    test eax,eax
    jnz .back
    mov r14d,1
.done_ok:
    xor eax,eax
.back:
    call app_store_root
.out:
    mov edx,r14d
    pop r14
    pop r13
    pop r12
    ret
.done_no_cd:
    xor eax,eax
    jmp .out

; ----------------------------------------------------------------------------
; app_store_load_all() -> eax = apps loaded, ecx = docs loaded,
;                         edx = files not loaded; [app_store_nlibs] = libs loaded
; Strict two-pass boot loader:
;   Pass 1: load ALL .H libraries into os/lib_fs.inc
;   Pass 2: load & compile .C/.HTM apps (now able to #include saved libs) + .MD docs
; ----------------------------------------------------------------------------
app_store_load_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d                       ; apps loaded
    xor r13d,r13d                       ; not loaded
    xor r14d,r14d                       ; files listed so far
    mov dword [app_store_ndocs],0
    mov dword [app_store_nlibs],0
    lea rsi,[k_as_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .done

    ; --- Pass 1: Load all .H libraries first ---
.p1_page:
    lea rdi,[app_store_list]
    mov ecx,APP_STORE_PAGE
    mov esi,r14d
    call fat_list
    test eax,eax
    jnz .done
    mov ebp,edx
    xor ebx,ebx
.p1_file:
    cmp ebx,ebp
    jae .p1_paged
    mov eax,ebx
    shl eax,4
    lea r15,[app_store_list]
    add r15,rax
    mov rax,[r15]
    mov [app_store_fname],rax
    mov eax,[r15+8]
    mov [app_store_fname+8],eax
    lea rsi,[app_store_fname]
    call app_store_ext
    cmp eax,APP_STORE_LIB
    jne .p1_next
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    test eax,eax
    jnz .p1_failed
    lea rsi,[app_store_fname]
    call app_store_parse
    lea rdi,[app_store_name]
    mov esi,[app_store_nlen]
    mov rdx,[app_store_src]
    mov ecx,[app_store_slen]
    call lib_fs_write
    cmp eax,0
    jl .p1_failed
    inc dword [app_store_nlibs]
    jmp .p1_next
.p1_failed:
    inc r13d
.p1_next:
    inc ebx
    jmp .p1_file
.p1_paged:
    add r14d,ebp
    cmp ebp,APP_STORE_PAGE
    je .p1_page

    ; --- Pass 2: Load apps (.C/.HTM) and docs (.MD) ---
    xor r14d,r14d
.page:
    lea rdi,[app_store_list]
    mov ecx,APP_STORE_PAGE
    mov esi,r14d
    call fat_list
    test eax,eax
    jnz .done
    mov ebp,edx
    xor ebx,ebx
.file:
    cmp ebx,ebp
    jae .paged
    mov eax,ebx
    shl eax,4
    lea r15,[app_store_list]
    add r15,rax
    mov rax,[r15]                       ; "NAME.EXT" and a zero: the byte after the 12 is never
    mov [app_store_fname],rax           ; written to
    mov eax,[r15+8]
    mov [app_store_fname+8],eax
    lea rsi,[app_store_fname]
    call app_store_ext
    test eax,eax
    jz .next
    cmp eax,APP_STORE_LIB
    je .next
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    test eax,eax
    jnz .failed
    lea rsi,[app_store_fname]
    call app_store_parse
    mov r8d,eax
    lea rdi,[app_store_name]
    mov esi,[app_store_nlen]
    mov rdx,[app_store_src]
    mov ecx,[app_store_slen]
    cmp r8d,APP_STORE_DOC
    je .is_doc
    xor r9d,r9d
    call app_fs_write
    cmp eax,0
    jl .failed
    inc r12d
    jmp .next
.is_doc:
    call doc_fs_write
    cmp eax,0
    jl .failed
    inc dword [app_store_ndocs]
    jmp .next
.failed:
    inc r13d
.next:
    inc ebx
    jmp .file
.paged:
    add r14d,ebp
    cmp ebp,APP_STORE_PAGE
    je .page
.done:
    call app_store_root
    mov eax,r12d
    mov edx,r13d
    mov ecx,[app_store_ndocs]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_scan() -> eax = 0, or FAT_E_* and the states are not to be used
; ----------------------------------------------------------------------------
app_store_scan:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    lea rdi,[app_store_st_app]          ; the states and the count: nothing is saved
    xor eax,eax
    mov ecx,16+16+16+4
    rep stosb
    xor r14d,r14d                       ; files listed so far
    lea rsi,[k_as_dir]
    xor edi,edi
    call fat_cd
    cmp eax,FAT_E_NOTFOUND
    je .ok
    test eax,eax
    jnz .out
.page:
    lea rdi,[app_store_list]
    mov ecx,APP_STORE_PAGE
    mov esi,r14d
    call fat_list
    test eax,eax
    jnz .back
    mov ebp,edx
    xor ebx,ebx
.file:
    cmp ebx,ebp
    jae .paged
    mov eax,ebx
    shl eax,4
    lea r15,[app_store_list]
    add r15,rax
    mov rax,[r15]
    mov [app_store_fname],rax
    mov eax,[r15+8]
    mov [app_store_fname+8],eax
    lea rsi,[app_store_fname]
    call app_store_ext
    test eax,eax
    jz .next
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    cmp eax,FAT_E_BIG                   ; no file of ours
    je .next
    test eax,eax
    jnz .back
    lea rsi,[app_store_fname]
    call app_store_parse
    mov r12d,eax                        ; its kind
    cmp eax,APP_STORE_DOC
    je .doc
    cmp eax,APP_STORE_LIB
    je .lib
    lea rdi,[app_store_name]
    mov esi,[app_store_nlen]
    call app_fs_find
    cmp eax,0
    jl .only
    mov r13d,eax
    mov edi,eax
    call app_meta_ptr
    cmp [rax+AM_LANG],r12d              ; in RAM in the other language: not this file's app
    jne .only
    mov r15d,[rax+AM_SRC_LEN]
    mov edi,r13d
    call app_src_ptr
    lea rdx,[app_store_st_app]
    jmp .compare
.lib:
    lea rdi,[app_store_name]
    mov esi,[app_store_nlen]
    call lib_fs_find
    cmp eax,0
    jl .only
    mov r13d,eax
    mov edi,eax
    call lib_meta_ptr
    mov r15d,[rax+LM_LEN]
    mov edi,r13d
    call lib_src_ptr
    lea rdx,[app_store_st_lib]
    jmp .compare
.doc:
    lea rdi,[app_store_name]
    mov esi,[app_store_nlen]
    call doc_fs_find
    cmp eax,0
    jl .only
    mov r13d,eax
    mov edi,eax
    call doc_meta_ptr
    mov r15d,[rax+DM_LEN]
    mov edi,r13d
    call doc_text_ptr
    lea rdx,[app_store_st_doc]
.compare:                               ; rax = the text in RAM, r15d = its length, rdx + r13 = its state
    add rdx,r13
    mov byte [rdx],APP_ST_CHANGED
    cmp r15d,[app_store_slen]
    jne .next
    mov rsi,rax
    mov rdi,[app_store_src]
    mov ecx,r15d
    repe cmpsb                          ; (no bytes: the flags of the lengths stand)
    jne .next
    mov byte [rdx],APP_ST_SAVED
    jmp .next
.only:
    mov eax,[app_store_only_n]
    cmp eax,APP_STORE_ONLY_MAX
    jae .next
    imul edi,eax,APP_STORE_ONLY_SZ
    lea rdx,[app_store_only]
    add rdi,rdx
    inc eax
    mov [app_store_only_n],eax
    mov [rdi],r12b
    mov ecx,[app_store_nlen]
    mov [rdi+1],cl
    add rdi,2
    lea rsi,[app_store_name]
    rep movsb
.next:
    inc ebx
    jmp .file
.paged:
    add r14d,ebp
    cmp ebp,APP_STORE_PAGE
    je .page
.ok:
    xor eax,eax
.back:
    call app_store_root
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_rename(rsi = name, ecx = length, rdi = new name, edx = length)
;   -> eax = 0, FAT_E_NAME (the new name is none a doc can have),
;      FAT_E_NOTFOUND (no app and no doc of the name in RAM), APP_E_EXISTS
;      (an app, a doc or a file has the new name) or FAT_E_*;
;      edx = what was renamed: bit 0 the app, bit 1 the doc
; The files: what was saved is saved again under the new name, from RAM, and
; then every file of the old name is removed. If the new files cannot be
; written the names in RAM go back and nothing is left under the new name. If
; the old ones cannot be removed the call fails with the rename done (edx).
; ----------------------------------------------------------------------------
app_store_rename:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rax                            ; [rsp]: bit 0 the app has a file, bit 1 the doc, bit 2 a drive is in use
    mov r12,rsi
    mov r13d,ecx
    mov r14,rdi
    mov r15d,edx
    mov dword [rsp],0
    mov rdi,r14
    mov esi,r15d
    call doc_fs_name_ok
    test eax,eax
    mov eax,FAT_E_NAME
    jz .fail
    mov rdi,r12
    mov esi,r13d
    call app_fs_find
    mov ebx,eax                         ; the app's slot or -1
    mov rdi,r12
    mov esi,r13d
    call doc_fs_find
    mov ebp,eax                         ; the doc's
    and eax,ebx
    cmp eax,-1
    mov eax,FAT_E_NOTFOUND
    je .fail
    mov rdi,r14                         ; the new name: free in RAM,
    mov esi,r15d
    call app_fs_find
    cmp eax,0
    jge .exists
    mov rdi,r14
    mov esi,r15d
    call doc_fs_find
    cmp eax,0
    jge .exists
    cmp byte [fat_ok],0
    je .ram
    call app_store_scan                 ; what of the old name is saved,
    test eax,eax
    jnz .fail
    mov dword [rsp],4
    cmp ebx,0
    jl .doc_file
    lea rdx,[app_store_st_app]
    cmp byte [rdx+rbx],APP_ST_NOT_SAVED
    je .doc_file
    or dword [rsp],1
.doc_file:
    cmp ebp,0
    jl .free
    lea rdx,[app_store_st_doc]
    cmp byte [rdx+rbp],APP_ST_NOT_SAVED
    je .free
    or dword [rsp],2
.free:                                  ; and free on the drive: no file where one of its three would be
    mov edx,APP_LANG_C
.free_kind:
    push rdx
    mov rsi,r14
    mov ecx,r15d
    call app_store_file
    test eax,eax
    jnz .free_fail
    lea rsi,[k_as_dir]
    xor edi,edi
    call fat_cd
    cmp eax,FAT_E_NOTFOUND              ; nothing was ever saved
    je .free_done
    test eax,eax
    jnz .free_fail
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    call app_store_root
    cmp eax,FAT_E_NOTFOUND
    je .free_next
    cmp eax,FAT_E_BIG                   ; whatever it is, it is there
    je .free_taken
    cmp eax,FAT_E_TYPE
    je .free_taken
    test eax,eax
    jnz .free_fail
.free_taken:
    pop rdx
.exists:
    mov eax,APP_E_EXISTS
    jmp .fail
.free_fail:
    pop rdx
    jmp .fail
.free_next:
    pop rdx
    cmp edx,APP_STORE_DOC
    je .ram
    inc edx
    cmp edx,APP_LANG_ASM
    jne .free_kind
    inc edx
    jmp .free_kind
.free_done:
    pop rdx
.ram:
    mov rsi,r14
    mov ecx,r15d
    call .name
    test dword [rsp],4
    jz .ok
    test dword [rsp],1
    jz .save_doc
    mov edi,ebx
    call app_store_save
    test eax,eax
    jnz .undo
.save_doc:
    test dword [rsp],2
    jz .old
    mov edi,ebp
    call app_store_save_doc
    test eax,eax
    jnz .undo
.old:
    mov rsi,r12
    mov ecx,r13d
    call app_store_delete
    test eax,eax
    jnz .renamed
.ok:
    xor eax,eax
.renamed:
    xor edx,edx
    cmp ebx,0
    jl .renamed_doc
    or edx,1
.renamed_doc:
    cmp ebp,0
    jl .out
    or edx,2
    jmp .out
.undo:                                  ; eax = why: the old names back, nothing left under the new one
    push rax
    mov rsi,r12
    mov ecx,r13d
    call .name
    mov rsi,r14
    mov ecx,r15d
    call app_store_delete
    pop rax
.fail:
    xor edx,edx
.out:
    pop rcx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.name:                                  ; rsi, ecx = the name the app and the doc in RAM get
    push rsi
    push rcx
    cmp ebx,0
    jl .name_doc
    mov edi,ebx
    call app_fs_rename
.name_doc:
    pop rcx
    pop rsi
    cmp ebp,0
    jl .name_ret
    mov edi,ebp
    call doc_fs_rename
.name_ret:
    ret

; ----------------------------------------------------------------------------
; app_store_unload(rsi = name, ecx = length) -> eax = 0, FAT_E_NOTFOUND (no
; app and no doc of that name in RAM), APP_E_UNSAVED or FAT_E_*;
; edx = what left RAM: bit 0 the app, bit 1 the doc
; Nothing leaves unless all of it can. The drive is read, not written.
; ----------------------------------------------------------------------------
app_store_unload:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov r13d,ecx
    mov rdi,r12
    mov esi,r13d
    call app_fs_find
    mov ebx,eax                         ; the app's slot or -1
    mov rdi,r12
    mov esi,r13d
    call doc_fs_find
    mov r14d,eax                        ; the doc's
    mov eax,ebx
    and eax,r14d
    cmp eax,-1
    mov eax,FAT_E_NOTFOUND
    je .fail
    call app_store_scan
    test eax,eax
    jnz .fail
    mov eax,APP_E_UNSAVED
    cmp ebx,0
    jl .doc_saved
    lea rdx,[app_store_st_app]
    cmp byte [rdx+rbx],APP_ST_SAVED
    jne .fail
.doc_saved:
    cmp r14d,0
    jl .go
    lea rdx,[app_store_st_doc]
    cmp byte [rdx+r14],APP_ST_SAVED
    jne .fail
.go:
    xor r12d,r12d
    cmp ebx,0
    jl .doc
    mov edi,ebx
    call app_fs_delete
    or r12d,1
.doc:
    cmp r14d,0
    jl .done
    mov edi,r14d
    call doc_fs_delete
    or r12d,2
.done:
    xor eax,eax
    mov edx,r12d
    jmp .out
.fail:
    xor edx,edx
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_delete(rsi = name, ecx = length) -> eax = 0 or FAT_E_*,
;                                               edx = the files removed
; A file is removed when it is this name's: the one app_store_file gives for
; it, with a first line that names it or none of ours. An error ends the
; call; edx then says what was removed before it.
; ----------------------------------------------------------------------------
app_store_delete:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov r13d,ecx
    xor r14d,r14d                       ; removed
    mov ebx,APP_LANG_C
.kind:
    mov rsi,r12
    mov ecx,r13d
    mov edx,ebx
    call app_store_file
    test eax,eax                        ; no file can have this name
    jnz .done
    lea rsi,[k_as_dir]
    xor edi,edi
    call fat_cd
    cmp eax,FAT_E_NOTFOUND              ; nothing was ever saved
    je .done
    test eax,eax
    jnz .out
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    cmp eax,FAT_E_NOTFOUND
    je .next
    cmp eax,FAT_E_BIG                   ; larger than any of ours
    je .next
    cmp eax,FAT_E_TYPE                  ; a directory
    je .next
    test eax,eax
    jnz .back
    lea rsi,[app_store_fname]
    call app_store_parse
    mov rsi,r12
    mov ecx,r13d
    call app_store_same
    jne .next                           ; another name's file
    lea rsi,[app_store_fname]
    call fat_delete
    test eax,eax
    jnz .back
    lea ecx,[rbx-1]                     ; C: 1, web: 2, doc: 4
    cmp ebx,APP_STORE_DOC
    jne .bit
    mov ecx,2
.bit:
    bts r14d,ecx
.next:
    cmp ebx,APP_STORE_DOC
    je .done
    inc ebx
    cmp ebx,APP_LANG_ASM
    jne .kind
    inc ebx
    jmp .kind
.done:
    xor eax,eax
.back:
    call app_store_root
.out:
    mov edx,r14d
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_err_text(eax = FAT_E_* or APP_E_*) -> rsi = a sentence
; ----------------------------------------------------------------------------
app_store_err_text:
    lea rsi,[k_as_e_clash]
    cmp eax,APP_E_CLASH
    je .ret
    lea rsi,[k_as_e_lang]
    cmp eax,APP_E_LANG
    je .ret
    lea rsi,[k_as_e_compile]
    cmp eax,APP_E_COMPILE
    je .ret
    lea rsi,[k_as_e_unsaved]
    cmp eax,APP_E_UNSAVED
    je .ret
    lea rsi,[k_as_e_exists]
    cmp eax,APP_E_EXISTS
    je .ret
    lea rsi,[k_as_e_name]
    cmp eax,FAT_E_NAME
    je .ret
    lea rsi,[k_as_e_notfound]
    cmp eax,FAT_E_NOTFOUND
    je .ret
    lea rsi,[k_as_e_nodrive]
    cmp eax,FAT_E_NOTMOUNTED
    je .ret
    jmp fat_err_text
.ret:
    ret

k_as_e_clash:    db `another app or doc is saved in the same file; use a different name`,0
k_as_e_unsaved:  db `it is not on the boot drive as it is in RAM: save it first (app_save), or delete it (app_delete)`,0
k_as_e_exists:   db `that name is taken: an app, a doc or a saved file has it`,0
k_as_e_lang:     db `only C and web apps can be saved`,0
k_as_e_compile:  db `the saved app was read but could not be installed`,0
k_as_e_name:     db `an app with this name cannot be saved: use 1 to 31 plain ASCII characters, no < or >`,0
k_as_e_notfound: db `no app or doc of that name is saved on the boot drive`,0
k_as_e_nodrive:  db `no USB boot drive with a usable file system; apps stay in RAM only`,0
