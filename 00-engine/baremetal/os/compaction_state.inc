; ============================================================================
; os/compaction_state.inc - BSS state for os/compaction.inc
; Included inside state.inc (%ifdef QWEN35_ENGINE) and tests/native_compaction.asm.
; ============================================================================

%ifndef COMPACT_SUM_CAP
%define COMPACT_SUM_CAP         4096
%define COMPACT_BUILD_CAP       12288
%define COMPACT_TAIL_USR_CAP    2048
%define COMPACT_TAIL_AST_CAP    6144
%endif

compact_auto_en:        resb 1          ; 1 = auto-compact enabled (default), 0 = off
compact_tail_has:       resb 1          ; 1 = valid last-turn tail stored
compact_tail_capturing: resb 1          ; 1 = capturing assistant plain-text output into tail
compact_in_progress:    resb 1          ; 1 = re-entrancy guard inside compact_run
compact_sum_len:        resd 1          ; bytes captured in compact_sum_buf
compact_tail_usr_len:   resd 1          ; bytes in compact_tail_usr
compact_tail_ast_len:   resd 1          ; bytes in compact_tail_ast
compact_last_mode:      resd 1          ; 0=none, 1=summarized, 2=fallback
compact_build_len:      resd 1          ; bytes currently stored in compact_build_buf
resd 1
compact_before_pos:     resq 1          ; ctx_pos before last compaction
compact_after_pos:      resq 1          ; ctx_pos after last compaction
compact_count:          resq 1          ; total compactions performed this session
compact_sum_buf:        resb COMPACT_SUM_CAP
compact_build_buf:      resb COMPACT_BUILD_CAP
compact_tail_usr:       resb COMPACT_TAIL_USR_CAP
compact_tail_ast:       resb COMPACT_TAIL_AST_CAP
