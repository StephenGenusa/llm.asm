; ============================================================================
; os/os_data.inc - Read-Only Data Tables, Theme Presets, Chat Families,
;                  System Prompt, and Built-In Starter C App ("sysmon")
; Included from data.inc under %ifdef QWEN35_ENGINE. 100% PIC-safe!
; ============================================================================

%include "gpu_strings.inc"

; ============================================================================
; 1. Chat Family Descriptors (os/chat_families.inc) - 48 bytes each, PIC-safe!
; ============================================================================
align 4, db 0
chat_fam_table:
    ; Entry 0: FAM_QWEN_CHATML (Qwen3 / Qwen3.5 / Qwen3.6)
    dd FAM_QWEN_CHATML
    dd CF_FLAG_IM_TOKS | CF_FLAG_THINK
    dd k_cf_qwen_name  - chat_fam_table
    dd k_cf_qwen_sys   - chat_fam_table
    dd k_cf_qwen_usr   - chat_fam_table
    dd k_cf_qwen_ast   - chat_fam_table
    dd k_cf_nl         - chat_fam_table
    dd k_cf_tc_open    - chat_fam_table
    dd k_cf_tc_close   - chat_fam_table
    dd k_cf_tr_open    - chat_fam_table
    dd k_cf_tr_close   - chat_fam_table
    dd k_cf_nl2        - chat_fam_table

    ; Entry 1: FAM_LLAMA3
    dd FAM_LLAMA3
    dd CF_FLAG_IM_TOKS | CF_FLAG_SEP_TOK | CF_FLAG_LLAMA3 | CF_FLAG_BOS_SYS
    dd k_cf_llama_name - chat_fam_table
    dd k_cf_llama_sys  - chat_fam_table
    dd k_cf_llama_usr  - chat_fam_table
    dd k_cf_llama_ast  - chat_fam_table
    dd k_cf_empty      - chat_fam_table
    dd k_cf_tc_open    - chat_fam_table
    dd k_cf_tc_close   - chat_fam_table
    dd k_cf_tr_open    - chat_fam_table
    dd k_cf_tr_close   - chat_fam_table
    dd k_cf_nl2        - chat_fam_table

    ; Entry 2: FAM_GEMMA
    dd FAM_GEMMA
    dd CF_FLAG_IM_TOKS | CF_FLAG_BOS_SYS
    dd k_cf_gemma_name - chat_fam_table
    dd k_cf_gemma_sys  - chat_fam_table
    dd k_cf_gemma_usr  - chat_fam_table
    dd k_cf_gemma_ast  - chat_fam_table
    dd k_cf_nl         - chat_fam_table
    dd k_cf_tc_open    - chat_fam_table
    dd k_cf_tc_close   - chat_fam_table
    dd k_cf_tr_open    - chat_fam_table
    dd k_cf_tr_close   - chat_fam_table
    dd k_cf_nl2        - chat_fam_table

    ; Entry 3: FAM_DEEPSEEK
    dd FAM_DEEPSEEK
    dd CF_FLAG_IM_TOKS | CF_FLAG_THINK
    dd k_cf_ds_name    - chat_fam_table
    dd k_cf_qwen_sys   - chat_fam_table
    dd k_cf_qwen_usr   - chat_fam_table
    dd k_cf_qwen_ast   - chat_fam_table
    dd k_cf_nl         - chat_fam_table
    dd k_cf_tc_open    - chat_fam_table
    dd k_cf_tc_close   - chat_fam_table
    dd k_cf_tr_open    - chat_fam_table
    dd k_cf_tr_close   - chat_fam_table
    dd k_cf_nl2        - chat_fam_table

    ; Entry 4: FAM_QWEN4 (see CF_FLAG_QWEN4)
    dd FAM_QWEN4
    dd CF_FLAG_IM_TOKS | CF_FLAG_THINK | CF_FLAG_QWEN4
    dd k_cf_qwen4_name - chat_fam_table
    dd k_cf_qwen_sys   - chat_fam_table
    dd k_cf_qwen_usr   - chat_fam_table
    dd k_cf_qwen_ast   - chat_fam_table
    dd k_cf_nl         - chat_fam_table
    dd k_cf_tc_open    - chat_fam_table
    dd k_cf_tc_close   - chat_fam_table
    dd k_cf_tr_open    - chat_fam_table
    dd k_cf_tr_close   - chat_fam_table
    dd k_cf_empty      - chat_fam_table

    ; Entry 5: FAM_MUSE (Muse-Glimmer / Muse Spark Open)
    dd FAM_MUSE
    dd CF_FLAG_IM_TOKS | CF_FLAG_MUSE | CF_FLAG_BOS_SYS
    dd k_cf_muse_name  - chat_fam_table
    dd k_cf_muse_sys   - chat_fam_table
    dd k_cf_muse_usr   - chat_fam_table
    dd k_cf_muse_ast   - chat_fam_table
    dd k_cf_empty      - chat_fam_table
    dd k_cf_tc_open    - chat_fam_table
    dd k_cf_tc_close   - chat_fam_table
    dd k_cf_tr_open    - chat_fam_table
    dd k_cf_tr_close   - chat_fam_table
    dd k_cf_empty      - chat_fam_table

    ; Entry 6: FAM_HARMONY (OpenAI Harmony / gpt-oss)
    dd FAM_HARMONY
    dd CF_FLAG_IM_TOKS | CF_FLAG_HARMONY | CF_FLAG_SEP_TOK
    dd k_cf_harm_name  - chat_fam_table
    dd k_cf_muse_sys   - chat_fam_table
    dd k_cf_muse_usr   - chat_fam_table
    dd k_cf_muse_ast   - chat_fam_table
    dd k_cf_empty      - chat_fam_table
    dd k_cf_tc_open    - chat_fam_table
    dd k_cf_tc_close   - chat_fam_table
    dd k_cf_tr_open    - chat_fam_table
    dd k_cf_tr_close   - chat_fam_table
    dd k_cf_empty      - chat_fam_table

    ; Entry 7: FAM_MISTRAL (Mistral Instruct / Tekken)
    dd FAM_MISTRAL
    dd CF_FLAG_MISTRAL | CF_FLAG_BOS_SYS
    dd k_cf_mist_name  - chat_fam_table
    dd k_cf_mist_sys   - chat_fam_table
    dd k_cf_empty      - chat_fam_table
    dd k_cf_empty      - chat_fam_table
    dd k_cf_empty      - chat_fam_table
    dd k_cf_tc_open    - chat_fam_table
    dd k_cf_tc_close   - chat_fam_table
    dd k_cf_tr_open    - chat_fam_table
    dd k_cf_tr_close   - chat_fam_table
    dd k_cf_empty      - chat_fam_table

    ; Entry 8: FAM_PHI4 (Microsoft Phi-4 <|im_start|>role<|im_sep|>body<|im_end|>)
    dd FAM_PHI4
    dd CF_FLAG_IM_TOKS | CF_FLAG_SEP_TOK
    dd k_cf_phi4_name  - chat_fam_table
    dd k_cf_muse_sys   - chat_fam_table
    dd k_cf_muse_usr   - chat_fam_table
    dd k_cf_muse_ast   - chat_fam_table
    dd k_cf_empty      - chat_fam_table
    dd k_cf_tc_open    - chat_fam_table
    dd k_cf_tc_close   - chat_fam_table
    dd k_cf_tr_open    - chat_fam_table
    dd k_cf_tr_close   - chat_fam_table
    dd k_cf_empty      - chat_fam_table

k_cf_harm_name:   db 'harmony',0
k_cf_mist_name:   db 'mistral',0
k_cf_mist_sys:    db '[System] ',0
k_cf_phi4_name:   db 'phi4',0
k_cf_muse_name:   db 'muse_spark',0
k_cf_muse_sys:    db 'system',0
k_cf_muse_usr:    db 'user',0
k_cf_muse_ast:    db 'assistant',0
k_cf_muse_to_usr: db ' to=user',0
k_cf_match_muse:  db 'muse',0
k_cf_match_gptoss: db 'gpt-oss',0
k_cf_match_harm:  db 'harmony',0
k_cf_match_mist:  db 'mistral',0
k_cf_match_phi4a: db 'phi-4',0
k_cf_match_phi4b: db 'phi 4',0
k_cf_match_phi4c: db 'phi4',0
k_cf_qwen4_name:  db 'qwen4_chatml',0
k_cf_qwen4_tool:  db 'tool',10,0
k_cf_match_qwen4: db 'qwen4',0
k_cf_qwen_name:   db 'qwen3_chatml',0
k_cf_llama_name:  db 'llama3',0
k_cf_gemma_name:  db 'gemma',0
k_cf_ds_name:     db 'deepseek',0
k_cf_qwen_sys:    db 'system',10,0
k_cf_qwen_usr:    db 'user',10,0
k_cf_qwen_ast:    db 'assistant',10,0
k_cf_llama_sys:   db 'system',0
k_cf_llama_usr:   db 'user',0
k_cf_llama_ast:   db 'assistant',0
k_cf_gemma_sys:   db 'user',10,'[System] ',0
k_cf_gemma_usr:   db 'user',10,0
k_cf_gemma_ast:   db 'model',10,0
k_cf_nl:          db 10,0
k_cf_nl2:         db 10,10,0
k_cf_empty:       db 0
k_cf_tc_open:     db '<tool_call>',0
k_cf_tc_close:    db '</tool_call>',0
k_cf_tr_open:     db '<tool_response>',10,0
k_cf_tr_close:    db 10,'</tool_response>',0
k_cf_match_qwen:  db 'qwen',0
k_cf_match_llama: db 'llama',0
k_cf_match_gemma: db 'gemma',0
k_cf_match_ds:    db 'deepseek',0

; ============================================================================
; 2. Theme Presets & Color Tables (os/theme.inc)
; Order matches TH_BG_CANVAS..TH_TPS_BODY (24 dwords)
; ============================================================================
align 4, db 0
k_th_preset_default:
    dd 0x00090d14, 0x000f1520, 0x000d1117, 0x00131b29  ; canvas, panel, chat, bar
    dd 0x000a1019, 0x00162032, 0x00243247, 0x0038bdf8  ; plot, track, border, focus
    dd 0x00182436, 0x0038bdf8, 0x0022d3ee, 0x0022c55e  ; grid, accent, teal, green
    dd 0x004ade80, 0x00f59e0b, 0x00f43f5e, 0x00a78bfa  ; lime, amber, red, violet
    dd 0x00e6edf3, 0x007d8ea3, 0x00475569, 0x004ade80  ; text, muted, dim, you_fg
    dd 0x0038bdf8, 0x001a2639, 0x00125b78, 0x007c4a03  ; ai_fg, pill_bg, spark, tps

k_th_preset_matrix:
    dd 0x00020a04, 0x00061a0b, 0x00041207, 0x0008220f
    dd 0x00030e06, 0x000a2812, 0x0014532d, 0x0000ff88
    dd 0x000c3318, 0x0000ff88, 0x0022ff99, 0x0000e676
    dd 0x004ade80, 0x00a3e635, 0x00ff4466, 0x0034d399
    dd 0x00d1fae5, 0x004ade80, 0x00166534, 0x0000ff88
    dd 0x006ee7b7, 0x000b2d16, 0x00065f36, 0x003f6212

k_th_preset_doom:
    dd 0x00120608, 0x001d0b0e, 0x0017080b, 0x00260e12
    dd 0x00140709, 0x002e1217, 0x005c1c24, 0x00ff2a40
    dd 0x00381218, 0x00ff2a40, 0x00ff6b35, 0x00f97316
    dd 0x00facc15, 0x00fb923c, 0x00ff1744, 0x00e879f9
    dd 0x00fde8e8, 0x00c08088, 0x006e353d, 0x00facc15
    dd 0x00ff4d5e, 0x00361117, 0x007f1d1d, 0x007c2d12

k_th_preset_cyberpunk:
    dd 0x000b0618, 0x00140c29, 0x00100921, 0x001b1038
    dd 0x000d081c, 0x0024154a, 0x004c1d95, 0x00ff2a9d
    dd 0x002a1454, 0x00ff2a9d, 0x0000f0ff, 0x0022d3ee
    dd 0x0000ffaa, 0x00facc15, 0x00ff3366, 0x00c084fc
    dd 0x00f5f3ff, 0x00a78bfa, 0x005b21b6, 0x0000f0ff
    dd 0x00ff2a9d, 0x0028144f, 0x00831843, 0x00713f12

k_th_preset_amber:
    dd 0x00100b02, 0x001b1305, 0x00150e03, 0x00241906
    dd 0x00120c03, 0x002d1f08, 0x00593d0d, 0x00ffb000
    dd 0x00362508, 0x00ffb000, 0x00ffcc33, 0x00eab308
    dd 0x00fde047, 0x00f59e0b, 0x00ef4444, 0x00d97706
    dd 0x00fef3c7, 0x00b48a38, 0x006b4c14, 0x00fde047
    dd 0x00ffb000, 0x00332308, 0x00784d06, 0x00713f12

k_th_preset_solar:
    dd 0x00002b36, 0x00073642, 0x00032f3a, 0x000a3c4a
    dd 0x00002630, 0x00114654, 0x00245966, 0x002aa198
    dd 0x000e3d4a, 0x002aa198, 0x00268bd2, 0x00859900
    dd 0x00b58900, 0x00cb4b16, 0x00dc322f, 0x006c71c4
    dd 0x00eee8d5, 0x0093a1a1, 0x00586e75, 0x00859900
    dd 0x002aa198, 0x000d424f, 0x00165b56, 0x006b440d

k_th_n_default:     db 'default',0
k_th_n_matrix:      db 'matrix',0
k_th_n_matrix_dark: db 'matrix dark',0
k_th_n_doom:        db 'doom',0
k_th_n_cyber:       db 'cyberpunk',0
k_th_n_amber:       db 'amber',0
k_th_n_solar:       db 'solar',0

k_th_k_preset:      db 'preset',0
k_th_k_theme:       db 'theme',0
k_th_k_accent:      db 'accent',0
k_th_k_primary:     db 'primary',0
k_th_k_cyan:        db 'cyan',0
k_th_k_background:  db 'background',0
k_th_k_bg:          db 'bg',0

align 4, db 0
k_th_key_map:
    dd TH_BG_CANVAS,    k_tk_bg_canvas - k_th_key_map
    dd TH_BG_PANEL,     k_tk_bg_panel  - k_th_key_map
    dd TH_BG_CHAT,      k_tk_bg_chat   - k_th_key_map
    dd TH_BG_BAR,       k_tk_bg_bar    - k_th_key_map
    dd TH_BG_PLOT,      k_tk_bg_plot   - k_th_key_map
    dd TH_BG_TRACK,     k_tk_bg_track  - k_th_key_map
    dd TH_BORDER,       k_tk_border    - k_th_key_map
    dd TH_BORDER_FOCUS, k_tk_bfocus    - k_th_key_map
    dd TH_GRID,         k_tk_grid      - k_th_key_map
    dd TH_TEAL,         k_tk_teal      - k_th_key_map
    dd TH_GREEN,        k_tk_green     - k_th_key_map
    dd TH_LIME,         k_tk_lime      - k_th_key_map
    dd TH_AMBER,        k_tk_amber     - k_th_key_map
    dd TH_RED,          k_tk_red       - k_th_key_map
    dd TH_VIOLET,       k_tk_violet    - k_th_key_map
    dd TH_TEXT,         k_tk_text      - k_th_key_map
    dd TH_MUTED,        k_tk_muted     - k_th_key_map
    dd TH_DIM,          k_tk_dim       - k_th_key_map
    dd TH_YOU_FG,       k_tk_you_fg    - k_th_key_map
    dd TH_AI_FG,        k_tk_ai_fg     - k_th_key_map
    dd -1, 0
k_tk_bg_canvas: db 'bg_canvas',0
k_tk_bg_panel:  db 'bg_panel',0
k_tk_bg_chat:   db 'bg_chat',0
k_tk_bg_bar:    db 'bg_bar',0
k_tk_bg_plot:   db 'bg_plot',0
k_tk_bg_track:  db 'bg_track',0
k_tk_border:    db 'border',0
k_tk_bfocus:    db 'border_focus',0
k_tk_grid:      db 'grid',0
k_tk_teal:      db 'teal',0
k_tk_green:     db 'green',0
k_tk_lime:      db 'lime',0
k_tk_amber:     db 'amber',0
k_tk_red:       db 'red',0
k_tk_violet:    db 'violet',0
k_tk_text:      db 'text',0
k_tk_muted:     db 'muted',0
k_tk_dim:       db 'dim',0
k_tk_you_fg:    db 'you_fg',0
k_tk_ai_fg:     db 'ai_fg',0

align 4, db 0
k_th_named_colors:
    dd 0x0000ff88, k_nc_ngrn  - k_th_named_colors
    dd 0x0000ff66, k_nc_grn   - k_th_named_colors
    dd 0x00020a04, k_nc_mdrk  - k_th_named_colors
    dd 0x00020a04, k_nc_mat   - k_th_named_colors
    dd 0x00ff2a40, k_nc_red   - k_th_named_colors
    dd 0x0038bdf8, k_nc_cyan  - k_th_named_colors
    dd 0x003b82f6, k_nc_blue  - k_th_named_colors
    dd 0x00f59e0b, k_nc_amb   - k_th_named_colors
    dd 0x00ff8800, k_nc_org   - k_th_named_colors
    dd 0x00ff2a9d, k_nc_mag   - k_th_named_colors
    dd 0x00ec4899, k_nc_pink  - k_th_named_colors
    dd 0x00a78bfa, k_nc_purp  - k_th_named_colors
    dd 0x00ffffff, k_nc_wht   - k_th_named_colors
    dd 0x0005070b, k_nc_blk   - k_th_named_colors
    dd 0x00090d14, k_nc_drk   - k_th_named_colors
    dd -1, 0
k_nc_ngrn: db 'neon green',0
k_nc_grn:  db 'green',0
k_nc_mdrk: db 'matrix dark',0
k_nc_mat:  db 'matrix',0
k_nc_red:  db 'red',0
k_nc_cyan: db 'cyan',0
k_nc_blue: db 'blue',0
k_nc_amb:  db 'amber',0
k_nc_org:  db 'orange',0
k_nc_mag:  db 'magenta',0
k_nc_pink: db 'pink',0
k_nc_purp: db 'purple',0
k_nc_wht:  db 'white',0
k_nc_blk:  db 'black',0
k_nc_drk:  db 'dark',0

; ============================================================================
; 3. Split-Pane Window Manager Strings (os/wm_split.inc)
; ============================================================================
k_wm_chat_pre:   db ' CHAT :: ',0
k_wm_def_model:  db 'llm.asm',0
k_wm_sp:         db ' ',0
k_wm_chip_pre:   db 'K | EFF:',0
k_wm_chip_mid:   db ' | TOOLS:',0
k_wm_on:         db 'ON',0
k_wm_off:        db 'OFF',0
k_wm_eff_low:    db 'LOW',0
k_wm_eff_high:   db 'HIGH',0
k_wm_eff_xhigh:  db 'XHIGH',0
k_tb_gpu:        db 'GPU ',0
k_tb_cp:         db 'C P',0
k_tb_bar:        db ' | ',0
k_tb_g_bar:      db 'G | ',0
k_tb_ts:         db ' t/s',0
k_tb_8080:       db ':8080',0
k_tb_offline:    db 'OFFLINE',0
k_tb_ctx:        db ' | CTX ',0
k_tab_f1:        db 'F1:HUD',0
k_tab_f2:        db 'F2:APPS',0
k_tab_f3_pre:    db 'F3:',0
k_tab_f3_none:   db 'APP',0
k_foc_chat:      db 'FOCUS:CHAT',0
k_foc_app:       db 'FOCUS:APP ',0
k_rhdr_hud:      db 'GPU HUD :: nvtop (', GPU_CARD, ' ', GPU_CHIP, ')',0
k_rhdr_apps:     db 'APPS :: RAM-FS [1-9 / Enter]',0
k_rhdr_app_pre:  db 'APP :: ',0
k_rhdr_app_c:    db ' [C] ',0
k_rhdr_app_web:  db ' [WEB] ',0
k_rhdr_app_live: db '[LIVE]',0
k_rhdr_app_flt:  db '[FAULT]',0
k_rhdr_noapp:    db 'No app open. Press F2 or ask AI to build one!',0
k_apps_title:    db 'INSTALLED APPS (RAM-FS)',0
k_apps_hint:     db 'TAB:Focus  Up/Down+Enter or 1-9:Run  ESC:Chat',0
k_apps_rb_sp:    db '] ',0
k_apps_sp2:      db '  ',0
k_apps_tag_c:    db '[C] ',0
k_apps_tag_web:  db '[WEB] ',0
k_apps_ok:       db 'READY',0
k_apps_err:      db 'ERR',0
k_apps_tip1:     db 'TIP: Chat stays visible on the left!',0
k_apps_tip2:     db 'Ask AI: "Write a calculator app named calc"',0
k_web_app_hdr:   db 'WEB APP LIVE',0
k_web_app_url0:  db 'Open: http://',0
k_web_app_url1:  db ':8080/apps/',0
k_app_flt_hdr:   db 'APP SANDBOX FAULT (OS SAFE):',0
k_wm_foot_l:     db 'TAB:Switch Focus  F1:HUD  F2:Apps  F3:App  ESC:Chat',0
k_wm_foot_r:     db '/reset /clear /effort /tools /apps /net /help',0

; ============================================================================
; 4. App-FS Diagnostics & Starter Built-In C App ("sysmon")
; ============================================================================
k_app_err_name:  db 'Invalid app name',0
k_app_err_big:   db 'Source exceeds 16 KiB limit',0
k_app_err_full:  db 'App registry full (max 16 slots)',0

k_app_sysmon_name: db 'sysmon',0
k_app_sysmon_code:
db '#include <os.h>',10
db 'int accent = 0x38bdf8;',10
db 'int phase = 0;',10
db 'void on_init() { accent = 0x38bdf8; phase = 0; }',10
db 'void on_key(int k) {',10
db '  if (k == 99 || k == 67) {',10
db '    if (accent == 0x38bdf8) accent = 0x4ade80;',10
db '    else if (accent == 0x4ade80) accent = 0xf59e0b;',10
db '    else accent = 0x38bdf8;',10
db '  }',10
db '}',10
db 'void on_tick() { phase = (phase + 8) % 380; }',10
db 'void on_draw() {',10
db '  int t = gpu_temp();',10
db '  int vu = vram_used();',10
db '  int vt = vram_total();',10
db '  int tp = last_tps();',10
db '  int sec = time_ms() / 1000;',10
db '  clear(0x0d1117);',10
db '  box(16, 16, 432, 48, 0x131b29, accent);',10
db '  text2(28, 32, "SYSMON", accent);',10
db '  text(180, 36, "RING-0 C APP", 0x7d8ea3);',10
db '  box(16, 80, 432, 92, 0x0f1520, 0x243247);',10
db '  text(30, 96, "GPU DIE TEMP (C)", 0x7d8ea3);',10
db '  num2(30, 118, t, (t > 70) ? 0xf43f5e : 0x4ade80);',10
db '  text(230, 96, "SPEED (TOK/S)", 0x7d8ea3);',10
db '  num2(230, 118, tp, 0xf59e0b);',10
db '  box(16, 188, 432, 92, 0x0f1520, 0x243247);',10
db '  text(30, 204, "VRAM USED (MiB)", 0x7d8ea3);',10
db '  num2(30, 226, vu, accent);',10
db '  text(230, 204, "UPTIME (SEC)", 0x7d8ea3);',10
db '  num2(230, 226, sec, 0x22d3ee);',10
db '  box(16, 296, 432, 56, 0x0f1520, 0x243247);',10
db '  text(30, 308, "LIVE HEARTBEAT (15 Hz)", 0x7d8ea3);',10
db '  rect(30, 326, 404, 12, 0x162032);',10
db '  rect(30 + phase, 326, 24, 12, accent);',10
db '  text(20, 380, "Press c to cycle accent color", 0x7d8ea3);',10
db '  text(20, 400, "Press TAB to chat & edit me live!", 0x4ade80);',10
db '}',10,0
K_APP_SYSMON_CODE_LEN equ ($ - k_app_sysmon_code - 1)

; ============================================================================
; 5. Agent Harness System Prompt, Tool Names, JSON Keys, & TUI Strings
; ============================================================================
k_q4_eff_off:    db 'Reasoning effort is set to off.',10,0
k_q4_eff_low:    db 'Reasoning effort is set to low.',10,0
k_q4_eff_high:   db 'Reasoning effort is set to high.',10,0
k_q4_eff_xhigh:  db 'Reasoning effort is set to xhigh.',10,0
k_agent_sys_prompt:
db 'You are llm.asm, a self-evolving bare-metal OS running directly on ', GPU_CARD, ' (Zero Linux).',10
db 'Left pane = Chat. Right pane (464x664 px) = HUD / Apps / Live C App.',10
db 'To call a tool, output ONLY:',10
db '<tool_call>',10
db '{"name": "tool_name", "arguments": {...}}',10
db '</tool_call>',10
db 'Tools:',10
db '- inspect_os(): returns live theme, GPU, IP, active pane/app, installed apps.',10
db '- set_theme({...}): update theme in ONE call, e.g. {"preset":"matrix"} or {"accent":"#ff00ff","bg_canvas":"#0a0014","bg_chat":"#140024","bg_panel":"#1a0032","bg_bar":"#140024","text":"#f0e6ff","border_focus":"#ff00ff"}. Presets: default,matrix,doom,cyberpunk,amber,solar. Keys: preset,accent,background,bg_canvas,bg_chat,bg_panel,bg_bar,text,border_focus.',10
%ifdef USB_MSC
db '- app_list(): list apps and docs in RAM-FS; "saved" says whether each is on the boot drive as it is in RAM.',10
%else
db '- app_list(): list apps and docs in RAM-FS.',10
%endif
db '- app_read(name): read source code of an app.',10
db '- app_write(name, code, lang="c", open=true): save, compile & hot-reload C app live in Right Pane (or lang="web" HTML at /apps/<name>).',10
db '- app_patch(name, find, replace, open=true): replace a snippet in an existing app, recompile & hot-reload.',10
db '- app_run(name): open an existing app in Right Pane.',10
db '- tool_run(name, arg=""): run int on_tool(char *arg) of a C app headlessly (captures tool_out(char *s) output up to 4 KiB; globals persist across calls).',10
%ifdef USB_MSC
db '- app_save(name): save an app and the doc of that name to the boot drive, so they are still there after a reboot. Without a name: all apps and docs.',10
db '- app_load(name, open=true): bring back the saved version of an app and its doc.',10
db '- app_rename(name, new_name): give an app, its doc and their saved files another name.',10
db '- app_unload(name): take a saved app and its doc out of RAM to make room; the files stay and app_load brings them back.',10
db '- chat_list(): list saved conversation checkpoints and transcripts on the boot drive (with date and preview).',10
db '- chat_read(name): read a saved checkpoint into the current chat without resetting context.',10
db '- chat_save(name): save the current conversation checkpoint to the boot drive.',10
%endif
db '- doc_write(name, text): keep Markdown notes (what an app does, what is left to do); for notes about an app use the app name.',10
db '- doc_read(name): read notes back. To continue earlier work: app_list, then doc_read and app_read.',10
db '- lib_list(), lib_read(name, api_only=false), lib_write(name, code), lib_patch(name, find, replace), lib_delete(name): reusable Tiny-C libraries (8 KiB max; include via #include "name.h"; optional int lib_selftest() must return 0).',10
%ifdef USB_MSC
db '- lib_save(name), lib_load(name), lib_unload(name): save, reload, or unload saved libraries in /LLMASM/*.H (loaded before apps on boot and /reset; app_save() also saves libs).',10
%endif
db '- app_delete(name): delete an app and the doc of that name, from RAM and from the boot drive. Only when the user asks for it.',10
db '- read_web_ui(): read the editable :8080/preview HTML.',10
db '- patch_web_ui(find, replace) or patch_web_ui(html): edit the sandboxed :8080/preview page.',10
db '- http_get(url): fetch a web page or LAN service over plain http:// (https does NOT work) and return its status and the first 8 KB of the body. Redirects are not followed.',10
db 'Standard C <os.h> API for lang="c" apps (464x664 canvas, colors 0xRRGGBB):',10
db '#include <os.h> is optional; both apps and libraries call built-in <os.h> functions directly by name without prototypes.',10
db 'void clear(int rgb);',10
db 'void rect(int x,int y,int w,int h,int rgb);',10
db 'void box(int x,int y,int w,int h,int fill,int border); // paints fill (0 = black, never transparent), then the border: draw a box before what goes inside it',10
db 'void line(int x0,int y0,int x1,int y1,int rgb);',10
db 'void circle(int cx,int cy,int r,int rgb); void fill_circle(int cx,int cy,int r,int rgb);',10
db 'void fill_tri(int x0,int y0,int x1,int y1,int x2,int y2,int rgb); void pixel(int x,int y,int rgb);',10
db 'int rgb(int r,int g,int b); // clamps 0..255',10
db 'void text(int x,int y,char *s,int rgb);  // 8x8',10
db 'void text2(int x,int y,char *s,int rgb); // 16x16',10
db 'void num(int x,int y,int v,int rgb);     // 8x8 int',10
db 'void num2(int x,int y,int v,int rgb);    // 16x16 int',10
db 'int strlen(char *s); int atoi(char *s); char *itoa(int v,char *buf); int strcmp(char *a,char *b); int strncmp(char *a,char *b,int n); char *strcpy(char *d,char *s); char *strcat(char *d,char *s); char *memcpy(char *d,char *s,int n); int memcmp(char *a,char *b,int n); void memset(char *d,int v,int n);',10
db 'int snprintf(char *buf,int cap,char *fmt,...); // %d %i %u %x %X %c %s %% + width/0/- (max 8 args)',10
db 'int abs(int x); int min(int a,int b); int max(int a,int b); int rand(); int clamp(int v,int lo,int hi); int isqrt(int x); int fp_mul(int a,int b); int fp_div(int a,int b); // Q16.16 fixed-point',10
db 'int sin256(int a); int cos256(int a); int atan2_256(int dy,int dx); // angle 0..255 (full circle), sin/cos -> -256..256',10
db 'int win_w(); int win_h(); int time_ms(); int rtc_hms(); int rtc_ymd(); // HHMMSS, YYYYMMDD (0 if unset)',10
db 'int gpu_temp();    // degrees C',10
db 'int vram_used();   // MiB (not bytes)',10
db 'int vram_total();  // MiB (not bytes)',10
db 'int last_tps();    // tokens/s of the last reply',10
db 'int mouse_x(); int mouse_y(); // pointer on the canvas, -1 when outside',10
db 'int mouse_b();     // buttons held: 1=left 2=right 4=middle',10
db 'Callbacks: void on_init(), void on_key(int k), void on_tick(), void on_draw(), void on_mouse(int b) (a button went down or up; b as mouse_b()).',10
db 'Keys: ASCII (0-9, + - * / = c, 13=Enter, 8=BS), 0x81=Up,0x82=Down,0x83=Left,0x84=Right.',10
db 'Example C app:',10
db '#include <os.h>',10
db 'int n=0;',10
db 'void on_init(){n=0;}',10
db 'void on_key(int k){if(k==43)n++; if(k==45)n--;}',10
db 'void on_mouse(int b){int x=mouse_x(); int y=mouse_y(); if(b==1 && x>=20 && x<100 && y>=110 && y<140)n++;} // click inside the button',10
db 'void on_draw(){clear(0x0d1117);text2(20,20,"CNT",0x38bdf8);num2(20,60,n,0x4ade80);rect(20,110,80,30,0x1f6feb);text(52,121,"+1",0xffffff);}',10
db 'For clickable buttons: draw each with rect()+text() in on_draw and test mouse_x()/mouse_y() against the same rectangles in on_mouse.',10
db 'Use tools ONLY when asked to inspect/change the OS, theme, apps, or Web UI, or to fetch a URL. For greetings or casual chat (hi, hey, dude, general questions), reply directly in plain text with NO tool calls. After tools finish, always give a brief plain-text reply. Keep reasoning brief: outline the plan in a few bullets, NEVER write full C code listings inside thinking, and emit the tool call right away. For complex apps, write a minimal working v1 with app_write first, then expand it with app_patch. Write concise, complete C using ONLY int/char/void/bool/struct (NO float, NO double, NO typedef; pass structs by pointer, use fp_mul/fp_div Q16.16 fixed-point math) and fix any compiler line error if reported.',0
K_AGENT_SYS_PROMPT_LEN equ ($ - k_agent_sys_prompt - 1)

; Tool names & argument JSON keys
k_tn_inspect:      db 'inspect_os',0
k_tn_set_theme:    db 'set_theme',0
k_tn_app_list:     db 'app_list',0
k_tn_app_read:     db 'app_read',0
k_tn_app_write:    db 'app_write',0
k_tn_app_patch:    db 'app_patch',0
k_tn_app_run:      db 'app_run',0
k_tn_tool_run:     db 'tool_run',0
k_tn_read_webui:   db 'read_web_ui',0
k_tn_patch_webui:  db 'patch_web_ui',0
k_tn_http_get:     db 'http_get',0
k_tn_doc_write:    db 'doc_write',0
k_tn_doc_read:     db 'doc_read',0
k_tn_lib_list:     db 'lib_list',0
k_tn_lib_read:     db 'lib_read',0
k_tn_lib_write:    db 'lib_write',0
k_tn_lib_patch:    db 'lib_patch',0
k_tn_lib_delete:   db 'lib_delete',0
k_tn_app_delete:   db 'app_delete',0
k_ar_del_noname:   db 'app_delete needs the name of the app or doc',0
k_ar_del_none:     db 'nothing has that name: no app, no doc, no saved file',0
k_ar_del_app:      db '","app":',0
k_ar_del_doc:      db ',"doc":',0
k_ar_del_files:    db ',"files":',0
k_os_c_delete:     db '/delete',0
k_os_del_usage:    db 'Usage: /delete name (the app, the doc and the saved files of that name)',0
k_os_del_none:     db 'Nothing has that name: no app, no doc, no saved file',0
k_os_del_fail:     db 'not deleted: ',0
k_os_del_0:        db 'Deleted ',0
k_os_del_1:        db ': ',0
k_os_del_app:      db 'the app, ',0
k_os_del_doc:      db 'its doc, ',0
k_os_del_files:    db ' saved files',0
k_os_del_nl:       db 10,0
k_os_unl_0:        db 'Unloaded ',0
k_os_unl_kept:     db 'the saved files stay (app_load brings them back)',0
k_os_unl_none:     db 'Nothing in RAM has that name: no app, no doc',0
k_os_unl_fail:     db 'not unloaded: ',0
k_os_unl_usage:    db 'Usage: /unload name (the app and the doc of that name out of RAM; their saved files stay)',0
%ifdef USB_MSC
k_os_c_unload:     db '/unload',0
k_tn_app_unload:   db 'app_unload',0
k_tn_app_rename:   db 'app_rename',0
k_ar_ren_args:     db 'app_rename needs name and new_name',0
k_os_c_rename:     db '/rename ',0
k_os_ren_ok:       db 'Renamed, in RAM and on the drive',0
k_os_ren_fail:     db 'not renamed: ',0
k_os_ren_usage:    db 'Usage: /rename old name > new name',0
k_ar_unl_noname:   db 'app_unload needs the name of the app or doc',0
k_ar_unl_none:     db 'nothing in RAM has that name: no app, no doc',0
%endif
%ifdef USB_MSC
k_tn_app_save:     db 'app_save',0
k_tn_app_load:     db 'app_load',0
k_tn_lib_save:     db 'lib_save',0
k_tn_lib_load:     db 'lib_load',0
k_tn_lib_unload:   db 'lib_unload',0
k_tn_chat_list:    db 'chat_list',0
k_tn_chat_read:    db 'chat_read',0
k_tn_chat_save:    db 'chat_save',0
k_ar_cl_0:         db '{"checkpoints":[',0
k_ar_cl_kind:      db '","kind":"',0
k_ar_cl_chk:       db 'checkpoint',0
k_ar_cl_txt:       db 'transcript',0
k_ar_cl_date:      db '","date":"',0
k_ar_cl_bytes:     db '","bytes":',0
k_ar_cl_prev:      db ',"preview":"',0
k_ar_cl_end:       db ']}',0
k_ar_cs_file:      db '","file":"/CHATS/',0
k_ar_cs_noname:    db 'a checkpoint name is required',0
k_os_cp_hdr:       db '[Saved checkpoints in /CHATS]',10,0
k_os_cp_empty:     db '[No saved checkpoints in /CHATS]',10,0
k_os_cp_sp2:       db '  ',0
k_os_cp_b:         db 'B  [',0
k_os_cp_rb:        db ']  ',0
k_os_cp_auto_on:   db '[Checkpoint auto-save on compaction: ON (rolling "latest")]',10,0
k_os_cp_auto_off:  db '[Checkpoint auto-save on compaction: OFF]',10,0
k_os_cp_saved_0:   db '[Saved checkpoint "',0
k_os_cp_saved_1:   db '" to /CHATS/',0
k_os_cp_saved_2:   db ']',10,0
k_os_cp_tr_0:      db '[Saved transcript "',0
k_os_cp_load_0:    db '[Loaded checkpoint "',0
k_os_cp_load_1:    db '" (',0
k_os_cp_load_2:    db ' toks in context)]',10,0
k_os_cp_del_0:     db '[Deleted saved chat "',0
k_os_cp_del_1:     db '"]',10,0
k_os_cp_err:       db '[Checkpoint error: ',0
k_os_cp_usage:     db 'Usage: /checkpoint [list | save on|off | save <name> | load <name> | delete <name>]',10,0
k_os_tr_usage:     db 'Usage: /transcript save <name>',10,0
k_ar_sv_file:      db '","file":"/LLMASM/',0
k_ar_sv_all:       db '{"ok":true,"saved":',0
k_ar_sv_not:       db ',"not_saved":',0
k_ar_sv_docs:      db ',"docs":',0
k_ar_sv_libs:      db ',"libs":',0
k_ar_sv_doc:       db '","doc":"/LLMASM/',0
k_ar_ld_doc:       db '","doc":true}',0
k_ar_sv_noname:    db 'app_load needs the name of the app',0
k_ar_lib_noname:   db 'library name is required',0
k_os_c_save:       db '/save',0
k_os_save_0:       db 'Saving apps, docs, and libs to the boot drive... ',0
k_os_save_apps:    db ' apps, ',0
k_os_save_docs:    db ' docs, ',0
k_os_save_1:       db ' libs saved in /LLMASM',0
k_os_save_2:       db ', ',0
k_os_save_3:       db ' could not be saved (ask for app_save of one app to see why)',0
k_os_save_nl:      db 10,0
k_os_save_none:    db 'not saved: ',0
%endif

k_aj_name:         db 'name',0
k_aj_arguments:    db 'arguments',0
k_aj_key:          db 'key',0
k_aj_value:        db 'value',0
k_aj_code:         db 'code',0
k_aj_text:         db 'text',0
k_aj_new_name:     db 'new_name',0
k_aj_lang:         db 'lang',0
k_aj_open:         db 'open',0
k_aj_api_only:     db 'api_only',0
k_aj_arg:          db 'arg',0
k_aj_url:          db 'url',0
k_aj_html:         db 'html',0
k_aj_find:         db 'find',0
k_aj_replace:      db 'replace',0
k_aj_web:          db 'web',0
k_aj_asm:          db 'asm',0
k_aj_func_tag:     db '<function=',0
k_aj_param_tag:    db '<parameter=',0
k_aj_param_end:    db '</parameter>',0

; Agent JSON response fragments
k_ar_ok_true:      db '{"ok":true',0
k_ar_ok_false:     db '{"ok":false,"error":"',0
k_ar_close_q:      db '"}',0
k_ar_trunc_a:      db '","truncated":true,"shown_bytes":',0
k_ar_trunc_b:      db ',"total_bytes":',0
k_ar_close:        db '}',0
k_ar_unknown_tool: db '{"ok":false,"error":"Unknown tool"}',0
k_ar_bad_args:     db '{"ok":false,"error":"Invalid or malformed tool call; retry with valid JSON and closing </tool_call>."}',0
k_ar_tc_trunc:     db '{"ok":false,"error":"Tool call truncated at token limit before </tool_call>. Make the C code shorter and retry."}',0
k_ar_step_limit:   db '{"ok":false,"error":"Tool step limit reached; reply to the user in plain text now."}',0
k_ar_not_found:    db '{"ok":false,"error":"App not found"}',0
k_ar_hg_console:   db '{"ok":false,"error":"http_get only works from the local console"}',0
k_ar_hg_console_ui: db 'local console only',0
k_ar_find_nf:      db '{"ok":false,"error":"find substring not found in web_ui"}',0
k_ar_ap_args:      db '{"ok":false,"error":"app_patch needs name and find"}',0
k_ar_ap_nf:        db '{"ok":false,"error":"find substring not found in app"}',0
k_ar_ap_big:       db '{"ok":false,"error":"Source exceeds 16 KiB limit"}',0
k_ar_th_acc:       db ',"accent":"',0
k_ar_th_bgc:       db '","bg_canvas":"',0
k_ar_th_bgt:       db '","bg_chat":"',0
k_ar_th_end:       db '"}',0
k_ar_al_0:         db '{"apps":[',0
k_ar_al_nm:        db '{"name":"',0
k_ar_al_lg:        db '","lang":"',0
k_ar_al_st:        db '","status":"',0
k_ar_al_act:       db '","active":',0
k_ar_al_tool:      db ',"tool":true',0
k_ar_al_end:       db ']}',0
k_ar_al_docs:      db '],"docs":[',0
k_ar_al_saved:     db ',"saved":"',0
k_ar_sv_no:        db 'no',0
k_ar_sv_yes:       db 'yes',0
k_ar_sv_changed:   db 'changed',0
k_ar_al_only:      db '],"not_loaded":[',0
k_ar_al_kind:      db '","kind":"',0
k_ar_doc:          db 'doc',0
k_ar_quote:        db '"',0
k_ar_dw_bytes:     db '","bytes":',0
k_ar_dr_text:      db '","text":"',0
k_ar_doc_none:     db 'Doc not found',0
k_ar_lib_none:     db 'Library not found',0
k_ar_lib_list0:    db '{"libs":[',0
k_ar_lib_desc:     db '","desc":"',0
k_ar_lib_bytes:    db '","bytes":',0
k_ar_lib_ops:      db ',"ops":',0
k_ar_lib_st:       db ',"selftest":',0
k_ar_lib_code:     db '","code":"',0
k_ar_lib_lp_args:  db 'lib_patch needs name and find',0
k_ar_lib_lp_nf:    db 'find substring not found in library',0
k_ar_lib_del_ram:  db '","ram":',0
k_ar_lib_del_file: db ',"file":',0
k_ar_lib_st_flt0:  db 'lib_selftest failed (fault: ',0
k_ar_lib_st_ret0:  db 'lib_selftest failed (returned ',0
k_ar_lib_st_end:   db ')',0
k_ar_tr_ok:        db '{"ok":true,"ret":',0
k_ar_tr_out:       db ',"output":"',0
k_ar_tr_flt0:      db '{"ok":false,"fault":',0
k_ar_tr_flte:      db ',"error":"',0
k_ar_tr_flto:      db '","output":"',0
k_ar_tr_notc:      db 'App is not a compiled C app',0
k_ar_tr_noent:     db 'App does not define int on_tool(char *arg)',0
k_io_libs:         db '],"libs":[',0
k_ag_libs_pre:     db '[Libs in RAM: ',0
k_ag_libs_sep:     db ', ',0
k_ag_libs_lp:      db ' (',0
k_ag_libs_rp:      db ')',0
k_ag_libs_end:     db ']',10,0
k_ar_c:            db 'c',0
k_ar_web:          db 'web',0
k_ar_asm:          db 'asm',0
k_ar_ready:        db 'ready',0
k_ar_error:        db 'error',0
k_ar_fault:        db 'fault',0
k_ar_true:         db 'true',0
k_ar_false:        db 'false',0
k_ar_rd_0:         db '{"ok":true,"name":"',0
k_ar_rd_1:         db '","lang":"',0
k_ar_rd_2:         db '","code":"',0
k_ar_wr_1:         db '","opened":true,"ops":',0
k_ar_wr_web:       db '","url":"/apps/',0
k_ar_wu_0:         db '{"ok":true,"len":',0
k_ar_wu_1:         db ',"html":"',0

; inspect_os JSON fragments
k_io_0:            db '{"model":"',0
k_io_arch:         db '","arch":"',0
k_io_fam:          db '","family":"',0
k_io_pane:         db '","right_pane":"',0
k_io_hud:          db 'hud',0
k_io_apps:         db 'apps',0
k_io_app:          db 'app',0
k_io_act:          db '","active_app":"',0
k_io_th:           db '","theme":{"accent":"',0
k_io_bgc:          db '","bg_canvas":"',0
k_io_bgt:          db '","bg_chat":"',0
k_io_bgp:          db '","bg_panel":"',0
k_io_txt:          db '","text":"',0
k_io_gpu:          db '"},"gpu_temp_c":',0
k_io_vu:           db ',"vram_used_mib":',0
k_io_vt:           db ',"vram_total_mib":',0
k_io_tps:          db ',"tps":',0
k_io_ip:           db ',"ip":"',0
k_io_port:         db '","port":8080,"apps":[',0

; TUI OS interactive strings & commands
k_os_ban0:         db 'llm.asm OS :: ',0
k_os_ban1:         db ' Online (', GPU_CARD, ')',10,0
k_os_ban2:         db 'Self-Evolving Ring-0 OS | FP16 KV | C Compiler | TAB:Focus F1-F3:Pane',10,0
k_os_smoke:        db 'Explain in two short sentences what a GPU is.',0
k_os_you:          db 'You> ',0
k_os_gt_sp:        db '> ',0
k_os_tool_pre:     db '[TOOL] ',0
k_os_tool_ok:      db ' -> OK',10,0
k_os_tool_hot:     db ' -> OK (hot-reloaded)',10,0
k_os_tool_err:     db ' -> ERR: ',0
k_os_tc_parse:     db 'tool_call',0
k_os_tc_bad_err:   db 'malformed/unclosed <tool_call>, retrying',0
k_os_tc_trunc_err: db 'truncated at token limit, retrying',0
k_os_keys_suf:     db ' keys)',0
k_os_stat0:        db '[',0
k_os_stat1:        db ' tok | ',0
k_os_stat_ttft:    db ' tok/s | ttft ',0
k_os_stat2:        db ' ms | ctx=',0
k_os_stat3:        db ']',10,0
k_os_slash:        db '/',0
k_os_thk_on:       db '[Thinking: ON (effort=low)]',10,0
k_os_thk_off:      db '[Thinking: OFF (effort=off)]',10,0
k_os_eff_off:      db '[Reasoning effort: OFF]',10,0
k_os_eff_low:      db '[Reasoning effort: LOW]',10,0
k_os_eff_high:     db '[Reasoning effort: HIGH]',10,0
k_os_eff_xhigh:    db '[Reasoning effort: XHIGH]',10,0
k_os_eff_usage:    db 'Usage: /effort off|low|high|xhigh',10,0
k_os_think_hdr:    db '[THINK] ',0
k_os_think_lim:    db ' [think limit]',10,0
k_os_think_nudge:  db 10,'Okay, I have a clear plan. Let me act now.',10,0
K_OS_THINK_NUDGE_LEN equ ($ - k_os_think_nudge - 1)
k_os_coding_s:     db '[coding',0
k_os_coding_e:     db ']',10,0
k_os_reset_msg:    db '[OS reset to factory defaults]',10,0
k_os_len_lim:      db 10,'[token limit reached]',0
k_os_no_room:      db 10,'[too long for the context: conversation cleared]',0
k_os_tls_on:       db '[Agent Tools: ON]',10,0
k_os_c_temp:       db '/temp',0
k_os_temp_0:       db 'Temperature ',0
k_os_temp_1:       db ' (sampling; /temp 0 = greedy)',10,0
k_os_temp_greedy:  db ' (greedy: always the most likely token; may loop)',10,0
k_os_temp_usage:   db 'Usage: /temp 0..2  (e.g. /temp 0.6; 0 = greedy)',10,0
k_os_stopped:      db ' [stopped]',0
k_os_dot:          db '.',0
align 4
k_os_f1000:        dd 1000.0
k_os_tls_off:      db '[Agent Tools: OFF]',10,0
k_os_st_0:         db '[model=',0
k_os_st_1:         db ' | fam=',0
k_os_st_2:         db ' | ctx=',0
k_os_st_3:         db ' | layers=',0
k_os_st_4:         db ' | experts=',0
k_os_help:         db 'Keys: TAB/Ctrl+W (focus) F1(HUD) F2(Apps) F3(App) ESC(stop reply / back to Chat) PgUp/PgDn/Home/End (chat history) [live during gen!]',10
                   db 'Mouse: click a pane to focus it, the F1/F2/F3 tabs or the hints at the bottom to switch, an app in the launcher to run it; wheel scrolls the chat',10
                   db 'Cmds: /reset /clear /compact [focus|auto on|off] /effort off|low|high|xhigh /think /temp 0..2 /top-k /top-p /repeat-penalty /font small|medium|large /tools /httptools on|off /apps /hud /focus /stats /net /shell /savelog /reboot /shutdown',10
                   db '      /system [show|clear|<text>|load <file>]  /undo  /retry  /delete name (the app, the doc and the saved files of that name)',10
%ifdef USB_MSC
                   db '      /prompt <file>  /export [code] <file>  /image <file|clear>  /vision (prompts, exports & vision on USB FAT32)',10
                   db '      /save (the apps and docs, to the boot drive: they are loaded again at every boot)',10
                   db '      /unload name (out of RAM when it is saved; the files stay)  /rename old > new',10
                   db '      /checkpoint [list|save on|off|save <name>|load <name>|delete <name>]  /transcript save <name>',10
%endif
                   db 0

k_os_c_reset:      db '/reset',0
k_os_c_clear:      db '/clear',0
k_os_c_effort:     db '/effort',0
k_os_c_think:      db '/think',0
k_os_eff_k_off:    db 'off',0
k_os_eff_k_low:    db 'low',0
k_os_eff_k_high:   db 'high',0
k_os_eff_k_xhigh:  db 'xhigh',0
k_os_http_on:      db '/httptools on',0
k_os_http_off:     db '/httptools off',0
k_os_c_tools:      db '/tools',0
k_os_c_apps:       db '/apps',0
k_os_c_hud:        db '/hud',0
k_os_c_font:       db '/font',0
k_wm_sb_a:         db '[history ',0
k_wm_sb_b:         db '] PgUp PgDn Home End=live',0
k_os_font_small:   db 'small',0
k_os_font_medium:  db 'medium',0
k_os_font_large:   db 'large',0
k_os_font_usage:   db 'Usage: /font small|medium|large  (small 8x8, medium 8x16, large 16x16)',10,0
k_os_c_focus:      db '/focus',0
k_os_c_stats:      db '/stats',0
k_os_c_net:        db '/net',0
k_os_c_help:       db '/help',0
k_os_c_shell:      db '/shell',0
k_os_c_reboot:     db '/reboot',0
k_os_c_savelog:    db '/savelog',0
k_os_c_screenshot: db '/screenshot',0
k_os_c_system:     db '/system',0
k_os_c_system_sp:  db '/system ',0
k_os_c_sys_show:   db 'show',0
k_os_c_sys_clear:  db 'clear',0
k_os_c_sys_load:   db 'load ',0
k_os_sys_def:      db '[system prompt: default]',10,0
k_os_sys_hdr0:     db '[system prompt: ',0
k_os_sys_hdr1:     db ' bytes]',10,0
k_os_sys_set0:     db '[system prompt: set (',0
k_os_sys_set1:     db ' bytes, KV reset)]',10,0
k_os_sys_clr:      db '[system prompt: cleared (KV reset)]',10,0
k_os_sys_use:      db 'Usage: /system [show | clear | <text> | load <file>]',10,0
%ifdef USB_MSC
k_os_prompts_dir:  db 'PROMPTS',0
k_os_c_prompt:     db '/prompt',0
k_os_c_prompt_sp:  db '/prompt ',0
k_os_sys_ld0:      db '[system prompt: loaded ',0
k_os_sys_ld1:      db ' bytes from ',0
k_os_sys_ld2:      db ' (KV reset)]',10,0
k_os_sys_err:      db '[system load error: ',0
k_os_pf_use:       db 'Usage: /prompt <file>  (e.g. /PROMPTS/TASK.TXT or TASK.TXT)',10,0
k_os_pf_ok0:       db '[prompt: loaded ',0
k_os_pf_ok1:       db ' bytes from ',0
k_os_pf_err:       db '[prompt file error: ',0
k_os_pf_empty:     db '[prompt file is empty]',10,0
k_os_exports_dir:  db 'EXPORTS',0
k_os_c_export:     db '/export',0
k_os_c_export_sp:  db '/export ',0
k_os_exp_code:     db 'code ',0
k_os_exp_code_eq:  db 'code',0
k_os_exp_use:      db 'Usage: /export [code] <file>  (saves last reply or fenced code block to /EXPORTS/<file>)',10,0
k_os_exp_empty:    db '[export: no reply to export]',10,0
k_os_exp_nocode:   db '[export: no fenced code block in last reply]',10,0
k_os_exp_ok0:      db '[exported ',0
k_os_exp_ok1:      db ' bytes -> ',0
k_os_exp_err:      db '[export error: ',0
k_os_images_dir:   db 'IMAGES',0
k_os_shots_dir:    db 'SHOTS',0
%endif
k_os_c_vision:     db '/vision',0
k_os_c_image:      db '/image',0
k_os_c_image_sp:   db '/image ',0
k_os_vis_off:      db '[vision: disabled (no mmproj loaded)]',10,0
k_os_vis_on:       db '[vision: enabled',0
k_os_vis_pend0:    db ' | pending image: ',0
k_os_vis_pend1:    db ' tokens]',10,0
k_os_vis_on_end:   db ' | no pending image]',10,0
k_os_img_nomm:     db '[vision: no mmproj loaded]',10,0
k_os_img_use:      db 'Usage: /image <file.png|bmp|ppm> | /image clear',10,0
k_os_img_clr:      db '[vision: cleared pending image]',10,0
k_os_img_ok0:      db '[vision: loaded ',0
k_os_img_ok1:      db ' (',0
k_os_img_ok2:      db ' tokens)]',10,0
k_os_img_err:      db '[vision: error loading image: ',0
k_os_img_dec_err:  db '[vision: failed to decode/encode image]',10,0
k_os_sys_nl2:      db 10,10,0
k_os_c_undo:       db '/undo',0
k_os_c_retry:      db '/retry',0
k_os_undo_none:    db '[nothing to undo]',10,0
k_os_undo_ovf:     db '[undo unavailable: history > 64K tok; use /clear]',10,0
k_os_undo_ok0:     db '[undone turn: ',0
k_os_undo_ok1:     db ' -> ',0
k_os_undo_ok2:     db ' tok]',10,0
k_os_retry_none:   db '[nothing to retry]',10,0
k_os_retry_go:     db '[retrying last prompt...]',10,0
k_os_c_topk:       db '/top-k',0
k_os_c_topp:       db '/top-p',0
k_os_c_rp:         db '/repeat-penalty',0
k_os_topk_pre:     db '[top-k: ',0
k_os_topp_pre:     db '[top-p: ',0
k_os_rp_pre:       db '[repeat-penalty: ',0
k_os_topk_use:     db 'Usage: /top-k [1..1000]',10,0
k_os_topp_use:     db 'Usage: /top-p [0.01..1.0]',10,0
k_os_rp_use:       db 'Usage: /repeat-penalty [0.5..2.0]',10,0
k_os_shot_ok_pre:  db '[saved /SHOTS/',0
k_os_shot_ok_suf:  db ']',10,0
k_os_shot_err_pre: db '[screenshot: ',0
k_os_savelog_0:    db 'Saving the boot log to NVRAM (input pauses a few seconds)... ',0
k_os_savelog_ok:   db 'saved. Read it in Linux with scripts/read_bm_log.sh',10,0
k_os_savelog_bad:  db 'not saved (no runtime services, or the per-boot save limit was reached).',10,0
k_os_c_shutdown:   db '/shutdown',0
k_os_cmp_start:    db '[compacting context...]',10,0
k_os_cmp_done:     db '[compacted: ',0
k_os_cmp_auto:     db '[auto-compacted: ',0
k_os_cmp_fb:       db '[compacted (state only): ',0
k_os_cmp_arrow:    db ' -> ',0
k_os_cmp_tok:      db ' tok]',10,0
k_os_cmp_none:     db '[nothing to compact]',10,0
k_os_cmp_a_on:     db '[Auto-compact: ON]',10,0
k_os_cmp_a_off:    db '[Auto-compact: OFF]',10,0
k_os_cmp_a_use:    db 'Usage: /compact [focus | auto on|off]',10,0
k_os_ctx_full:     db '[context full - reset]',10,0
