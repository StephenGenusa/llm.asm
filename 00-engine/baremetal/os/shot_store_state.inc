; ============================================================================
; os/shot_store_state.inc - BSS state for os/shot_store.inc
; Included inside state.inc (%ifdef USB_MSC) and tests/native_shot_store.asm.
; Zero large buffers: streams arbitrary-resolution BMPs through a 4 KiB chunk.
; ============================================================================

alignb 8
shot_stream_pos:        resq 1          ; current byte offset in BMP stream
shot_stream_w:          resd 1
shot_stream_h:          resd 1
shot_stream_stride:     resd 1
shot_stream_fmt:        resd 1          ; 0=RGBX, 1=BGRX direct, 2=BitMask
shot_store_fname:       resb 16         ; "SHOT0001.BMP\0"
shot_hdr_buf:           resb 56         ; 54-byte BMP header (+2B pad)
shot_dir_page:          resb 64 * 16    ; fat_list page (64 records * 16B)
shot_chunk_buf:         resb 4096       ; 8-sector streaming write chunk
