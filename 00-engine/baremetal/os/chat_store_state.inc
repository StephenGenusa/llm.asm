; ============================================================================
; os/chat_store_state.inc - BSS state for os/chat_store.inc
; Included inside state.inc (%ifdef USB_MSC) and tests/native_chat_store.asm.
; ============================================================================

%ifndef CHAT_CHK_CAP
%define CHAT_CHK_CAP            12416   ; 12288B checkpoint body + 128B header
%define CHAT_TXT_CAP            65664   ; 65536B human transcript + 128B header
%define CHAT_LIST_MAX           24      ; max entries returned by chat_store_list
%define CHAT_ENT_SZ             128     ; { kind:1, name_len:1, prev_len:1, pad:1, size:4, stamp:4, name:32, preview:84 }
%endif

chat_save_auto:         resb 1          ; 0 = off (default), 1 = auto-save rolling 'latest' on compaction
resb 3
chat_store_list_cnt:    resd 1
chat_store_fname:       resb 16         ; 8.3 name ("LATEST.CHK\0")
chat_store_date_buf:    resb 24         ; "YYYY-MM-DD HH:MM\0" (padded to 8B align)
chat_store_ents:        resb CHAT_LIST_MAX * CHAT_ENT_SZ
chat_store_dir_page:    resb 64 * 16    ; fat_list page (64 records * 16B)
chat_store_io:          resb CHAT_TXT_CAP
