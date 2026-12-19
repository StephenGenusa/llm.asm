; native_sm_count.asm - Host shared-library test for hal/gpu_ops.inc + pci_ids.inc
; Compiled twice: once with -DGPU_TARGET_AD10X and once with -DGPU_TARGET_GA10X.
bits 64
default rel

global t_match_sm_count

section .text
%include "hal/gpu_ops.inc"

; int t_match_sm_count(uint32_t dev_vendor) -> SM count at +20 (or -1 if not found)
t_match_sm_count:
    mov eax,edi
    call gpu_match_pci_id
    test rax,rax
    jz .nf
    mov eax,[rax+20]
    ret
.nf:
    mov eax,-1
    ret

section .rodata
%ifdef GPU_TARGET_AD10X
%include "drivers/nvidia_ad10x/pci_ids.inc"
%else
%include "drivers/nvidia_ga10x/pci_ids.inc"
%endif
