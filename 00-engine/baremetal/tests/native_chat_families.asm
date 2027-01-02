; tests/native_chat_families.asm - os/chat_families.inc + os/os_data.inc + hal/llm_ops.inc
; compiled as a Linux shared library for strict TDD unit tests (tests/test_chat_families.py).
default rel
bits 64

%define QWEN35_ENGINE

section .text
global t_cf_reset_info, t_cf_set_field
global t_cf_select, t_cf_by_id, t_cf_fam_id, t_cf_fam_name
global t_cf_emit_turn, t_cf_emit_asst_open, t_cf_emit_turn_close, t_cf_emit_tool_resp

%include "hal/llm_ops.inc"
%include "os/theme.inc"
%include "os/chat_families.inc"

; Deterministic mock encoder: each input byte b -> token ID (0x10000 + b).
; Keeps plain-text bytes unambiguously distinct from special token IDs.
; (rdi=text, rsi=len, rdx=out_ids, rcx=max_ids) -> rax=count
mock_encode:
    xor eax,eax
.lp:
    cmp rax,rsi
    jae .done
    cmp rax,rcx
    jae .done
    movzx r8d,byte [rdi+rax]
    add r8d,0x10000
    mov [rdx+rax*4],r8d
    inc rax
    jmp .lp
.done:
    ret

; void t_cf_reset_info(void)
t_cf_reset_info:
    lea rdi,[llm_info_cur]
    xor eax,eax
    mov ecx,LLM_INFO_SIZE/4
    rep stosd
    lea rdi,[llm_ops_table]
    xor eax,eax
    mov ecx,LLM_OPS_TABLE_SIZE/4
    rep stosd
    lea rax,[mock_encode]
    mov [llm_ops_table+LLM_OPS_ENCODE],rax
    ret

; void t_cf_set_field(uint32_t offset, uint32_t value)
t_cf_set_field:
    cmp edi,LLM_INFO_SIZE-4
    ja .bad
    lea rax,[llm_info_cur]
    mov [rax+rdi],esi
.bad:
    ret

; void* t_cf_select(const char* arch, const char* name, uint32_t hint_id)
t_cf_select:
    jmp chat_fam_select

; void* t_cf_by_id(uint32_t family_id)
t_cf_by_id:
    jmp chat_fam_by_id

; uint32_t t_cf_fam_id(void* fam_desc)
t_cf_fam_id:
    mov eax,[rdi+CF_ID]
    ret

; const char* t_cf_fam_name(void* fam_desc)
t_cf_fam_name:
    mov esi,CF_NAME_OFF
    jmp chat_fam_str

; uint64_t t_cf_emit_turn(void* fam, uint32_t role, const char* txt, uint64_t len, uint32_t* out, uint64_t max)
t_cf_emit_turn:
    jmp chat_fam_emit_turn

; uint64_t t_cf_emit_asst_open(void* fam, uint32_t no_think, uint32_t* out, uint64_t max)
t_cf_emit_asst_open:
    jmp chat_fam_emit_asst_open

; uint64_t t_cf_emit_turn_close(void* fam, uint32_t* out, uint64_t max)
t_cf_emit_turn_close:
    jmp chat_fam_emit_turn_close

; uint64_t t_cf_emit_tool_resp(void* fam, const char* resp, uint64_t len, uint32_t* out, uint64_t max, uint32_t no_think)
t_cf_emit_tool_resp:
    jmp chat_fam_emit_tool_resp

section .rodata
%define GPU_CARD 'TestGPU'
%include "os/os_data.inc"

section .bss
os_theme:       resb 96
llm_ops_table:  resb LLM_OPS_TABLE_SIZE
llm_info_cur:   resb LLM_INFO_SIZE
