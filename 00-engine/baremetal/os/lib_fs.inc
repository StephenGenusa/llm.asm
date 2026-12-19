; ============================================================================
; os/lib_fs.inc - Reusable Tiny-C Library Registry in RAM
;
; Up to 16 named C header libraries of up to 8191 bytes each, included by
; Tiny-C apps and other libraries via `#include "name.h"`.
;
;   lib_fs_init()                           every library forgotten
;   lib_fs_canon_len(rdi = name, esi = len) -> eax = canonical len (1..31) or 0
;   lib_fs_name_ok(rdi = name, esi = len)   -> eax = 1 valid / 0 invalid
;   lib_fs_find(rdi = name, esi = len)      -> eax = slot (0..15) or -1
;   lib_fs_write(rdi = name, esi = len, rdx = src, ecx = src_len)
;       -> eax = slot (0..15), or -1 and rsi = error zstr (no state mutated)
;   lib_fs_delete(edi = slot)               slot cleared
;   lib_fs_extract_api(rdi = src, esi = len, rdx = out, ecx = cap) -> eax = len
;   lib_meta_ptr(edi = slot) -> rax         LM_NAME, LM_LEN, LM_FLAGS, LM_DESC
;   lib_src_ptr(edi = slot) -> rax          NUL-terminated source bytes
;   tc_resolve_include(rdi = name, esi = len)
;       -> rax = src_ptr (0 if missing), rdx = src_len, ecx = slot_id
;
; Canonicalization strips an optional trailing ".h" or ".H" suffix so that
; "vec3.h", "vec3.H", and "vec3" map to the exact same slot.
;
; Needs lib_meta (LIB_MAX_SLOTS * LIB_META_SZ bytes) and lib_src_pool
; (LIB_MAX_SLOTS * LIB_SRC_CAP bytes).
; ============================================================================

%define LIB_MAX_SLOTS       16
%define LIB_META_SZ         128
%define LIB_SRC_CAP         8192

%define LM_NAME             0           ; 32 bytes, NUL-terminated; first byte 0 = free
%define LM_LEN              32          ; dd: source byte length (1..8191)
%define LM_FLAGS            36          ; dd: bit 0 = verified
%define LM_DESC             40          ; 80 bytes, NUL-terminated 1-line summary
; 120..127 reserved

%define LIB_FLAG_VERIFIED   1

lib_meta_ptr:
    mov eax,edi
    shl rax,7                           ; * 128
    lea rcx,[lib_meta]
    add rax,rcx
    ret

lib_src_ptr:
    mov eax,edi
    shl rax,13                          ; * 8192
    lea rcx,[lib_src_pool]
    add rax,rcx
    ret

lib_fs_init:
    lea rdi,[lib_meta]
    xor eax,eax
    mov ecx,(LIB_MAX_SLOTS * LIB_META_SZ) / 8
    rep stosq
    ret

; ----------------------------------------------------------------------------
; lib_fs_canon_len(rdi = name, esi = length) -> eax = canonical len (1..31) or 0
; Strips optional trailing ".h" or ".H", then checks 1..31 printable ASCII
; characters without < > " \ /
; ----------------------------------------------------------------------------
lib_fs_canon_len:
    xor eax,eax
    test esi,esi
    jz .ret
    mov edx,esi
    cmp edx,2
    jb .chk_len
    cmp byte [rdi+rdx-2],'.'
    jne .chk_len
    mov cl,[rdi+rdx-1]
    cmp cl,'h'
    je .strip
    cmp cl,'H'
    jne .chk_len
.strip:
    sub edx,2
.chk_len:
    test edx,edx
    jz .ret
    cmp edx,31
    ja .ret
    xor ecx,ecx
.char:
    mov r8b,[rdi+rcx]
    cmp r8b,0x20
    jb .ret
    cmp r8b,0x7e
    ja .ret
    cmp r8b,'<'
    je .ret
    cmp r8b,'>'
    je .ret
    cmp r8b,'"'
    je .ret
    cmp r8b,'\'
    je .ret
    cmp r8b,'/'
    je .ret
    inc ecx
    cmp ecx,edx
    jb .char
    mov eax,edx
.ret:
    ret

; lib_fs_name_ok(rdi = name, esi = length) -> eax = 1 or 0
lib_fs_name_ok:
    call lib_fs_canon_len
    test eax,eax
    setnz al
    movzx eax,al
    ret

; lib_fs_delete(edi = slot)
lib_fs_delete:
    call lib_meta_ptr
    mov rdi,rax
    xor eax,eax
    mov ecx,LIB_META_SZ / 8
    rep stosq
    ret

; ----------------------------------------------------------------------------
; lib_fs_find(rdi = name, esi = length) -> eax = slot (0..15) or -1
; ----------------------------------------------------------------------------
lib_fs_find:
    push rbx
    push r12
    push r13
    mov r12,rdi
    call lib_fs_canon_len
    test eax,eax
    jz .none
    mov r13d,eax                        ; canonical length (1..31)
    xor ebx,ebx
.slot:
    mov edi,ebx
    call lib_meta_ptr
    cmp byte [rax+r13],0
    jne .next
    cmp byte [rax+r13-1],0
    je .next
    mov rdi,rax
    mov rsi,r12
    mov ecx,r13d
    repe cmpsb
    jne .next
    mov eax,ebx
    jmp .out
.next:
    inc ebx
    cmp ebx,LIB_MAX_SLOTS
    jb .slot
.none:
    mov eax,-1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: lib_fs_extract_desc(rdi = src, esi = src_len, rdx = dst80)
; Scans leading blank/comment lines for `// @desc: <text>` and copies up to
; 79 chars + NUL into dst80 (zeroing dst80 first).
; ----------------------------------------------------------------------------
lib_fs_extract_desc:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                         ; cur
    mov eax,esi
    lea r13,[rdi+rax]                   ; end
    mov r14,rdx                         ; dst80
    ; Zero dst80
    mov rdi,r14
    xor eax,eax
    mov ecx,10
    rep stosq

.line:
    cmp r12,r13
    jae .done
    ; Skip leading spaces/tabs on line
.ws:
    cmp r12,r13
    jae .done
    mov al,[r12]
    cmp al,' '
    je .ws_adv
    cmp al,9
    je .ws_adv
    jmp .chk_eol
.ws_adv:
    inc r12
    jmp .ws
.chk_eol:
    cmp al,10
    je .blank_nl
    cmp al,13
    je .blank_cr
    ; Must start with "//" to keep scanning
    lea rcx,[r12+2]
    cmp rcx,r13
    ja .done
    cmp byte [r12],'/'
    jne .done
    cmp byte [r12+1],'/'
    jne .done
    add r12,2
    ; Skip spaces/tabs after "//"
.ws2:
    cmp r12,r13
    jae .done
    mov al,[r12]
    cmp al,' '
    je .ws2_adv
    cmp al,9
    je .ws2_adv
    jmp .chk_tag
.ws2_adv:
    inc r12
    jmp .ws2
.chk_tag:
    lea rcx,[r12+6]
    cmp rcx,r13
    ja .skip_line
    mov rdi,r12
    lea rsi,[k_lib_desc_tag]
    mov ecx,6
    repe cmpsb
    jne .skip_line
    ; Found "@desc:"!
    add r12,6
.ws3:
    cmp r12,r13
    jae .done
    mov al,[r12]
    cmp al,' '
    je .ws3_adv
    cmp al,9
    je .ws3_adv
    jmp .find_end
.ws3_adv:
    inc r12
    jmp .ws3
.find_end:
    mov rbx,r12                         ; desc start
.scan_end:
    cmp r12,r13
    jae .trim_end
    mov al,[r12]
    cmp al,10
    je .trim_end
    cmp al,13
    je .trim_end
    inc r12
    jmp .scan_end
.trim_end:
    cmp r12,rbx
    jbe .done
    mov al,[r12-1]
    cmp al,' '
    je .trim_dec
    cmp al,9
    je .trim_dec
    jmp .copy_desc
.trim_dec:
    dec r12
    jmp .trim_end
.copy_desc:
    mov rcx,r12
    sub rcx,rbx
    cmp rcx,79
    jbe .do_copy
    mov rcx,79
.do_copy:
    mov rdi,r14
    mov rsi,rbx
    rep movsb
    mov byte [rdi],0
    jmp .done

.blank_cr:
    inc r12
    cmp r12,r13
    jae .done
    cmp byte [r12],10
    jne .line
.blank_nl:
    inc r12
    jmp .line

.skip_line:
    cmp r12,r13
    jae .done
    mov al,[r12]
    inc r12
    cmp al,10
    jne .skip_line
    jmp .line

.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; lib_fs_write(rdi = name, esi = length, rdx = src, ecx = src_len)
;   -> eax = slot (0..15), or -1 and rsi = error zstr
; Atomic: on any refusal, existing slots are untouched.
; ----------------------------------------------------------------------------
lib_fs_write:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r14,rdx
    mov r15d,ecx
    call lib_fs_canon_len
    lea rsi,[k_lib_e_name]
    test eax,eax
    jz .refuse
    mov r13d,eax                        ; canonical name length
    lea rsi,[k_lib_e_empty]
    test r15d,r15d
    jz .refuse
    lea rsi,[k_lib_e_big]
    cmp r15d,LIB_SRC_CAP - 1
    ja .refuse

    mov rdi,r12
    mov esi,r13d
    call lib_fs_find
    cmp eax,0
    jge .have
    ; Find first free slot
    xor ebx,ebx
.free:
    mov edi,ebx
    call lib_meta_ptr
    cmp byte [rax+LM_NAME],0
    je .take
    inc ebx
    cmp ebx,LIB_MAX_SLOTS
    jb .free
    lea rsi,[k_lib_e_full]
    jmp .refuse

.take:
    mov rdi,rax
    mov rsi,r12
    mov ecx,r13d
    rep movsb
    mov eax,ebx

.have:
    mov ebx,eax
    mov edi,ebx
    call lib_meta_ptr
    mov rbp,rax                         ; meta_ptr
    mov [rbp+LM_LEN],r15d
    mov dword [rbp+LM_FLAGS],LIB_FLAG_VERIFIED
    mov edi,ebx
    call lib_src_ptr
    mov rdi,rax
    mov rsi,r14
    mov ecx,r15d
    rep movsb
    mov byte [rdi],0

    ; Extract leading `// @desc:` into LM_DESC
    mov rdi,r14
    mov esi,r15d
    lea rdx,[rbp+LM_DESC]
    call lib_fs_extract_desc

    mov eax,ebx
    jmp .out

.refuse:
    mov eax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; lib_fs_extract_api(rdi = src, esi = src_len, rdx = out_buf, ecx = out_cap)
;   -> eax = bytes written (NUL-terminated when out_cap > 0)
; Extracts `// @desc:` lines, `#define` lines, and top-level non-indented
; function signatures (lines containing `(` before `{` and no `=` before `(`).
; ----------------------------------------------------------------------------
lib_fs_extract_api:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor eax,eax
    test ecx,ecx
    jz .ret

    mov r12,rdi                         ; cur
    mov eax,esi
    lea r13,[rdi+rax]                   ; src_end
    mov rbp,rdx                         ; out_start
    mov rdi,rdx                         ; out_cur
    mov eax,ecx
    lea r14,[rdx+rax-1]                 ; out_end (reserve 1B for NUL)

.line_lp:
    cmp r12,r13
    jae .done
    mov rbx,r12                         ; line_start
    mov r15,r12
.find_nl:
    cmp r15,r13
    jae .got_nl
    cmp byte [r15],10
    je .got_nl
    inc r15
    jmp .find_nl
.got_nl:
    mov r8,r15                          ; line_end
    cmp r15,r13
    jae .no_adv
    inc r15                             ; next_cur
.no_adv:
    mov r12,r15
    ; Strip trailing '\r'
.strip_cr:
    cmp r8,rbx
    jbe .line_lp
    cmp byte [r8-1],13
    jne .classify
    dec r8
    jmp .strip_cr

.classify:
    ; Category 1: `// @desc:` (allowing optional leading spaces/tabs)
    mov r9,rbx
.c1_ws:
    cmp r9,r8
    jae .line_lp
    mov al,[r9]
    cmp al,' '
    je .c1_ws_a
    cmp al,9
    je .c1_ws_a
    jmp .c1_chk
.c1_ws_a:
    inc r9
    jmp .c1_ws
.c1_chk:
    lea rcx,[r9+2]
    cmp rcx,r8
    ja .chk_define
    cmp byte [r9],'/'
    jne .chk_define
    cmp byte [r9+1],'/'
    jne .chk_define
    add r9,2
.c1_ws2:
    cmp r9,r8
    jae .line_lp
    mov al,[r9]
    cmp al,' '
    je .c1_ws2_a
    cmp al,9
    je .c1_ws2_a
    jmp .c1_tag
.c1_ws2_a:
    inc r9
    jmp .c1_ws2
.c1_tag:
    lea rcx,[r9+6]
    cmp rcx,r8
    ja .line_lp
    push rdi
    mov rdi,r9
    lea rsi,[k_lib_desc_tag]
    mov ecx,6
    repe cmpsb
    pop rdi
    jne .line_lp
    mov r9,r8
    jmp .emit_line

.chk_define:
    ; Category 2: `#define ` or `#define\t` at col 0
    mov rax,r8
    sub rax,rbx
    cmp rax,8
    jb .chk_func
    push rdi
    mov rdi,rbx
    lea rsi,[k_lib_define_tag]
    mov ecx,7
    repe cmpsb
    pop rdi
    jne .chk_func
    mov al,[rbx+7]
    cmp al,' '
    je .emit_full
    cmp al,9
    jne .line_lp
.emit_full:
    mov r9,r8
    jmp .emit_line

.chk_func:
    ; Category 3: Top-level non-indented line starting with [A-Za-z_]
    ; containing '(' before '{' (and no '=' before '(')
    mov al,[rbx]
    cmp al,'_'
    je .f_start_ok
    cmp al,'A'
    jb .line_lp
    cmp al,'Z'
    jbe .f_start_ok
    cmp al,'a'
    jb .line_lp
    cmp al,'z'
    ja .line_lp
.f_start_ok:
    mov r9,rbx
    xor edx,edx                         ; saw_paren = 0
.f_scan:
    cmp r9,r8
    jae .f_end_scan
    mov al,[r9]
    cmp al,'{'
    je .f_brace
    cmp al,'='
    je .f_eq
    cmp al,'('
    jne .f_next
    mov edx,1
.f_next:
    inc r9
    jmp .f_scan
.f_eq:
    test edx,edx
    jz .line_lp                         ; '=' before '(' -> global var init
    jmp .f_next
.f_brace:
    test edx,edx
    jz .line_lp                         ; '{' before '(' -> skip
    jmp .f_trim                         ; emit up to '{'
.f_end_scan:
    test edx,edx
    jz .line_lp                         ; no '(' on line
.f_trim:
    ; Trim trailing spaces/tabs before r9
    cmp r9,rbx
    jbe .line_lp
    mov al,[r9-1]
    cmp al,' '
    je .f_trim_d
    cmp al,9
    je .f_trim_d
    jmp .emit_line
.f_trim_d:
    dec r9
    jmp .f_trim

.emit_line:
    ; Emit [rbx, r9) + '\n' into rdi, clamped to r14
    cmp rdi,r14
    jae .done
    mov rcx,r9
    sub rcx,rbx
    mov rax,r14
    sub rax,rdi
    cmp rcx,rax
    jbe .do_emit
    mov rcx,rax
.do_emit:
    mov rsi,rbx
    rep movsb
    cmp rdi,r14
    jae .done
    mov byte [rdi],10
    inc rdi
    jmp .line_lp

.done:
    mov byte [rdi],0
    mov rax,rdi
    sub rax,rbp
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tc_resolve_include(rdi = name_ptr, esi = name_len)
;   -> rax = src_ptr (0 if missing), rdx = src_len, ecx = slot_id (0..15)
; Host include-resolver hook called by os/tiny_c.inc for `#include "name.h"`.
; ----------------------------------------------------------------------------
tc_resolve_include:
    push rbx
    call lib_fs_find
    cmp eax,0
    jl .missing
    mov ebx,eax
    mov edi,ebx
    call lib_meta_ptr
    mov edx,[rax+LM_LEN]
    mov edi,ebx
    call lib_src_ptr
    mov ecx,ebx
    pop rbx
    ret
.missing:
    xor eax,eax
    xor edx,edx
    xor ecx,ecx
    pop rbx
    ret

k_lib_desc_tag:   db '@desc:'
k_lib_define_tag: db '#define'
k_lib_e_name:     db 'a lib name is 1 to 31 printable ASCII characters, without < > " \ /',0
k_lib_e_empty:    db 'the library source is empty',0
k_lib_e_big:      db 'the library source is too long: 8191 bytes at most',0
k_lib_e_full:     db 'there are 16 libraries already: update or delete one first',0
