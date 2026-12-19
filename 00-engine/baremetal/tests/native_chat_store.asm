; tests/native_chat_store.asm - os/chat_store.inc as a Linux shared library
; over the real FAT driver and disk of tests/native_fat.asm (tests/test_chat_store.py).

%define CHAT_LOG_CAP            1024    ; small ring in test to exercise wrap-around
%define CHAT_LOG_MASK           (CHAT_LOG_CAP - 1)

%include "tests/native_fat.asm"

section .text

global t_cs_init, t_cs_get_auto, t_cs_set_auto, t_cs_file, t_cs_fname
global t_cs_save_chk, t_cs_load_chk, t_cs_save_txt, t_cs_delete
global t_cs_list, t_cs_ents, t_cs_fmt_date, t_cs_err_text
global t_cs_log_reset, t_cs_log_push, t_cs_extract_log
global t_cs_parse_cmd, t_cs_parsed_arg_ptr, t_cs_parsed_arg_len
global t_cs_set_fat_ok, t_cs_set_stamp

%include "os/chat_store.inc"

; Note: native_fat.asm defines fat_stamp_now via its own RTC hook or FAT_STAMP_DEFAULT;
; let's check if native_fat.asm defines rtc_fat_timestamp or not — handled cleanly!

t_cs_init:
    jmp chat_store_init

t_cs_get_auto:
    movzx eax,byte [chat_save_auto]
    ret

t_cs_set_auto:
    mov [chat_save_auto],dil
    ret

t_cs_set_fat_ok:
    mov [fat_ok],dil
    ret

t_cs_set_stamp:
    mov [t_mock_stamp],edi
    ret

; t_cs_file(rdi=name, esi=len, edx=kind) -> eax
t_cs_file:
    mov ecx,esi
    mov rsi,rdi
    jmp chat_store_file

t_cs_fname:
    lea rax,[chat_store_fname]
    ret

; t_cs_save_chk(rdi=name, esi=name_len, rdx=body, ecx=body_len) -> eax
t_cs_save_chk:
    mov r8d,ecx
    mov ecx,esi
    mov rsi,rdi
    jmp chat_store_save_chk

; t_cs_load_chk(rdi=name, esi=name_len, rdx=out_buf, ecx=out_cap, r8=out_len_ptr) -> eax
t_cs_load_chk:
    push r8
    mov r9d,ecx
    mov ecx,esi
    mov rsi,rdi
    mov rdi,rdx
    mov edx,r9d
    call chat_store_load_chk
    pop r8
    test r8,r8
    jz .ret
    mov [r8],edx
.ret:
    ret

; t_cs_save_txt(rdi=name, esi=name_len, rdx=body, ecx=body_len) -> eax
t_cs_save_txt:
    mov r8d,ecx
    mov ecx,esi
    mov rsi,rdi
    jmp chat_store_save_txt

; t_cs_delete(rdi=name, esi=name_len, rdx=out_mask_ptr) -> eax
t_cs_delete:
    push rdx
    mov ecx,esi
    mov rsi,rdi
    call chat_store_delete
    pop r8
    test r8,r8
    jz .ret
    mov [r8],edx
.ret:
    ret

; t_cs_list(rdi=out_cnt_ptr) -> eax
t_cs_list:
    push rdi
    lea rdi,[chat_store_ents]
    mov ecx,CHAT_LIST_MAX
    call chat_store_list
    pop r8
    test r8,r8
    jz .ret
    mov [r8],edx
.ret:
    ret

t_cs_ents:
    lea rax,[chat_store_ents]
    ret

; t_cs_fmt_date(edi=packed_stamp, rsi=out_buf)
t_cs_fmt_date:
    jmp chat_store_fmt_date

t_cs_err_text:
    mov eax,edi
    call chat_store_err_text
    mov rax,rsi
    ret

t_cs_log_reset:
    mov dword [chat_log_head],0
    mov dword [chat_log_count],0
    ret

; t_cs_log_push(edi=ch, esi=ctag)
t_cs_log_push:
    mov ecx,[chat_log_head]
    lea rdx,[chat_log_buf]
    mov [rdx+rcx*2],dil
    mov [rdx+rcx*2+1],sil
    inc ecx
    and ecx,CHAT_LOG_MASK
    mov [chat_log_head],ecx
    mov eax,[chat_log_count]
    cmp eax,CHAT_LOG_CAP
    jae .done
    inc dword [chat_log_count]
.done:
    ret

; t_cs_extract_log(rdi=out_buf, esi=out_cap) -> eax=len
t_cs_extract_log:
    jmp chat_store_extract_log

; t_cs_parse_cmd(rdi=zstr) -> eax=action
t_cs_parse_cmd:
    call chat_store_parse_cmd
    mov [t_parsed_ptr],rdx
    mov [t_parsed_len],ecx
    ret

t_cs_parsed_arg_ptr:
    mov rax,[t_parsed_ptr]
    ret

t_cs_parsed_arg_len:
    mov eax,[t_parsed_len]
    ret

section .bss
alignb 8
%include "os/chat_store_state.inc"
alignb 4
chat_log_head:      resd 1
chat_log_count:     resd 1
chat_log_buf:       resb CHAT_LOG_CAP * 2
t_mock_stamp:       resd 1
alignb 8
t_parsed_ptr:       resq 1
t_parsed_len:       resd 1
