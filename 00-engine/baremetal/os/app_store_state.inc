; os/app_store_state.inc - state of os/app_store.inc
app_store_src:      resq 1              ; app_store_parse: where the source starts,
app_store_slen:     resd 1              ;   its length,
app_store_nlen:     resd 1              ;   and the app's name
app_store_ndocs:    resd 1              ; app_store_load_all: docs loaded
app_store_nlibs:    resd 1              ; app_store_load_all / save_all: libs loaded/saved
app_store_name:     resb 32
app_store_fname:    resb 16             ; the file, as "NAME.EXT",0
app_store_fname2:   resb 16             ; the app's file, while app_save goes on to its doc
ag_list_saved:      resb 1              ; app_list: the states below are to be shown
app_store_st_app:   resb 16             ; app_store_scan: each app in RAM: 0 not saved, 1 saved, 2 changed since
app_store_st_doc:   resb 16             ;   and each doc
app_store_st_lib:   resb 16             ;   and each lib
app_store_only_n:   resd 1              ;   files that are not in RAM,
app_store_only:     resb APP_STORE_ONLY_MAX*APP_STORE_ONLY_SZ   ;   each: kind, length of the name, name
app_store_list:     resb APP_STORE_PAGE*16
app_store_buf:      resb APP_STORE_CAP+8 ; one file
