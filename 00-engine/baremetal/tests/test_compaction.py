"""os/compaction.inc: anchored context compaction, /compact parser, and last-turn tail.

Runs the real assembly implementation in-process (build/libcompaction_test.so)
against a deterministic mock HAL engine.

    python3 tests/test_compaction.py build/libcompaction_test.so
"""
import ctypes
import struct
import sys
import unittest

LIB = ctypes.CDLL(sys.argv.pop(1))

LIB.t_compact_threshold.argtypes = [ctypes.c_uint64]
LIB.t_compact_threshold.restype = ctypes.c_uint64
LIB.t_compact_should_auto.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
LIB.t_compact_should_auto.restype = ctypes.c_int
LIB.t_compact_gen_budget.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
LIB.t_compact_gen_budget.restype = ctypes.c_uint64

LIB.t_compact_parse_cmd.argtypes = [ctypes.c_char_p]
LIB.t_compact_parse_cmd.restype = ctypes.c_int
LIB.t_parse_focus_ptr.restype = ctypes.c_void_p
LIB.t_parse_focus_len.restype = ctypes.c_uint

LIB.t_tail_begin.argtypes = [ctypes.c_char_p]
LIB.t_tail_append.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_tail_usr_ptr.restype = ctypes.c_void_p
LIB.t_tail_usr_len.restype = ctypes.c_uint
LIB.t_tail_ast_ptr.restype = ctypes.c_void_p
LIB.t_tail_ast_len.restype = ctypes.c_uint

LIB.t_build_anchor.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_build_anchor.restype = ctypes.c_uint
LIB.t_build_req.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]
LIB.t_build_req.restype = ctypes.c_uint
LIB.t_build_checkpoint.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint, ctypes.c_int]
LIB.t_build_checkpoint.restype = ctypes.c_uint

LIB.t_compact_run.argtypes = [ctypes.c_char_p, ctypes.c_int]
LIB.t_compact_run.restype = ctypes.c_int
LIB.t_restore_checkpoint.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
LIB.t_restore_checkpoint.restype = ctypes.c_int
LIB.t_get_build_len.restype = ctypes.c_uint32
LIB.t_set_chat_save_auto.argtypes = [ctypes.c_int]
LIB.t_set_fat_ok.argtypes = [ctypes.c_int]
LIB.t_mock_save_calls.restype = ctypes.c_uint32
LIB.t_mock_save_name.restype = ctypes.c_char_p
LIB.t_mock_save_body.restype = ctypes.c_void_p
LIB.t_mock_save_len.restype = ctypes.c_uint32

LIB.t_set_ctx.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
LIB.t_get_ctx_pos.restype = ctypes.c_uint64
LIB.t_set_kv_started.argtypes = [ctypes.c_int]
LIB.t_set_need_im_end.argtypes = [ctypes.c_int]
LIB.t_set_auto_en.argtypes = [ctypes.c_int]
LIB.t_set_user_settings.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
LIB.t_get_turns.restype = ctypes.c_uint64

LIB.t_set_app.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
LIB.t_set_app_tool.argtypes = [ctypes.c_int, ctypes.c_int]
LIB.t_set_active_app.argtypes = [ctypes.c_int]
LIB.t_doc_write.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]
LIB.t_lib_write.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]

LIB.t_mock_set_reply.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_mock_set_esc_at.argtypes = [ctypes.c_int]
LIB.t_mock_set_emit_think_e.argtypes = [ctypes.c_int]
LIB.t_mock_temp_at.argtypes = [ctypes.c_int]
LIB.t_mock_temp_at.restype = ctypes.c_uint32
LIB.t_mock_prefill_len.argtypes = [ctypes.c_int]
LIB.t_mock_prefill_len.restype = ctypes.c_uint
LIB.t_mock_prefill_buf.argtypes = [ctypes.c_int]
LIB.t_mock_prefill_buf.restype = ctypes.c_void_p

LIB.t_get_before_pos.restype = ctypes.c_uint64
LIB.t_get_after_pos.restype = ctypes.c_uint64
LIB.t_get_count.restype = ctypes.c_uint64
LIB.t_get_sum_ptr.restype = ctypes.c_void_p
LIB.t_get_sum_len.restype = ctypes.c_uint
LIB.t_guard_ptr.argtypes = [ctypes.c_int]
LIB.t_guard_ptr.restype = ctypes.c_void_p


def prefill_text(idx):
    n = LIB.t_mock_prefill_len(idx)
    return ctypes.string_at(LIB.t_mock_prefill_buf(idx), n)


def parse_cmd(s):
    act = LIB.t_compact_parse_cmd(s)
    fl = LIB.t_parse_focus_len()
    fp = LIB.t_parse_focus_ptr()
    focus = ctypes.string_at(fp, fl) if (fp and fl) else b""
    return act, focus


def f32_bits(val):
    return struct.unpack("<I", struct.pack("<f", val))[0]


class CompactionTests(unittest.TestCase):
    def setUp(self):
        LIB.t_setup()

    def tearDown(self):
        for i in range(3):
            self.assertEqual(
                ctypes.string_at(LIB.t_guard_ptr(i), 64),
                bytes(64),
                f"guard_{i} corrupted",
            )

    def test_thresholds_across_all_vram_tiers(self):
        self.assertEqual(LIB.t_compact_threshold(0), 0)
        # 2K window must leave 1024 tokens headroom (never trigger at pos 0)
        self.assertEqual(LIB.t_compact_threshold(2048), 1024)
        # 4K window reserves 1536 -> 2560
        self.assertEqual(LIB.t_compact_threshold(4096), 2560)
        # 8K..64K hit 80% watermark
        self.assertEqual(LIB.t_compact_threshold(8192), 6553)
        self.assertEqual(LIB.t_compact_threshold(16384), 13107)
        self.assertEqual(LIB.t_compact_threshold(32768), 26214)
        self.assertEqual(LIB.t_compact_threshold(65536), 52428)

    def test_should_auto_guards_and_boundaries(self):
        self.assertEqual(LIB.t_get_auto_en(), 1)
        # KV not started -> never auto-compact
        self.assertEqual(LIB.t_compact_should_auto(15000, 16384), 0)
        LIB.t_set_kv_started(1)
        self.assertEqual(LIB.t_compact_should_auto(0, 2048), 0)
        self.assertEqual(LIB.t_compact_should_auto(1023, 2048), 0)
        self.assertEqual(LIB.t_compact_should_auto(1024, 2048), 1)
        self.assertEqual(LIB.t_compact_should_auto(13106, 16384), 0)
        self.assertEqual(LIB.t_compact_should_auto(13107, 16384), 1)
        # Auto disabled -> 0
        LIB.t_set_auto_en(0)
        self.assertEqual(LIB.t_compact_should_auto(16000, 16384), 0)

    def test_gen_budget_caps_and_underflow_safety(self):
        self.assertEqual(LIB.t_compact_gen_budget(13107, 16384, 180), 768)
        self.assertEqual(LIB.t_compact_gen_budget(2560, 4096, 180), 384)
        self.assertEqual(LIB.t_compact_gen_budget(1024, 2048, 180), 384)
        # Tight headroom: 4096 - (3700 + 180) - 64 = 152 (>= 96)
        self.assertEqual(LIB.t_compact_gen_budget(3700, 4096, 180), 152)
        # Too tight: 4096 - (3800 + 180) - 64 = 52 (< 96 -> 0 fallback)
        self.assertEqual(LIB.t_compact_gen_budget(3800, 4096, 180), 0)
        # Past max_seq must return 0 without unsigned wrap
        self.assertEqual(LIB.t_compact_gen_budget(5000, 4096, 180), 0)
        self.assertEqual(LIB.t_compact_gen_budget(4000, 4096, 500), 0)

    def test_parse_cmd(self):
        self.assertEqual(parse_cmd(b"/compact"), (1, b""))
        self.assertEqual(parse_cmd(b"/COMPACT   "), (1, b""))
        self.assertEqual(parse_cmd(b"/compact   keep snake physics   "), (1, b"keep snake physics"))
        self.assertEqual(parse_cmd(b"/compact auto"), (2, b""))
        self.assertEqual(parse_cmd(b"/compact auto on"), (3, b""))
        self.assertEqual(parse_cmd(b"/compact AUTO ON  "), (3, b""))
        self.assertEqual(parse_cmd(b"/compact auto off"), (4, b""))
        self.assertEqual(parse_cmd(b"/compact auto maybe"), (5, b""))
        # Non-matches
        self.assertEqual(parse_cmd(b"/compaction"), (0, b""))
        self.assertEqual(parse_cmd(b"/clear"), (0, b""))
        self.assertEqual(parse_cmd(b"hello /compact"), (0, b""))

    def test_build_anchor_deterministic(self):
        buf = ctypes.create_string_buffer(512)
        n = LIB.t_build_anchor(buf, 512)
        self.assertEqual(buf.value, b"Apps in RAM: none\nDocs in RAM: none\n")
        self.assertEqual(n, len(buf.value))

        LIB.t_set_app(0, b"sysmon", 1)
        LIB.t_set_app(2, b"snake", 1)
        LIB.t_set_active_app(2)
        LIB.t_doc_write(b"snake", 5, b"# notes", 7)
        LIB.t_doc_write(b"plan", 4, b"# plan", 6)

        n = LIB.t_build_anchor(buf, 512)
        self.assertEqual(
            buf.value,
            b"Apps in RAM: sysmon, snake (active: snake)\nDocs in RAM: snake, plan\n",
        )
        self.assertEqual(n, len(buf.value))

        # Tight cap truncates cleanly and NUL-terminates
        tiny = ctypes.create_string_buffer(20)
        n = LIB.t_build_anchor(tiny, 20)
        self.assertLessEqual(n, 19)
        self.assertEqual(tiny.raw[n], 0)

    def test_build_anchor_includes_libs_when_present(self):
        LIB.t_lib_write(b"vec3.h", 6, b"// @desc: 3D vectors\nint v3() { return 3; }\n", 44)
        LIB.t_lib_write(b"raw", 3, b"int r() { return 1; }\n", 22)
        buf = ctypes.create_string_buffer(512)
        n = LIB.t_build_anchor(buf, 512)
        self.assertEqual(n, len(buf.value))
        self.assertIn(b"Libs in RAM: vec3 (3D vectors), raw\n", buf.value)

        # Stays bounded under tight buffer cap
        tiny = ctypes.create_string_buffer(52)
        n2 = LIB.t_build_anchor(tiny, 52)
        self.assertLessEqual(n2, 51)
        self.assertEqual(tiny.raw[n2], 0)

    def test_build_anchor_tags_tool_apps(self):
        LIB.t_set_app(0, b"sysmon", 1)
        LIB.t_set_app_tool(0, 0)
        LIB.t_set_app(1, b"calc", 1)
        LIB.t_set_app_tool(1, 1)
        LIB.t_set_active_app(0)
        buf = ctypes.create_string_buffer(512)
        n = LIB.t_build_anchor(buf, 512)
        self.assertEqual(n, len(buf.value))
        self.assertEqual(
            buf.value,
            b"Apps in RAM: sysmon, calc [tool] (active: sysmon)\nDocs in RAM: none\n",
        )

    def test_build_req_and_checkpoint_structure(self):
        buf = ctypes.create_string_buffer(4096)
        n = LIB.t_build_req(buf, 4096, None, 0)
        req = buf.value
        self.assertEqual(n, len(req))
        for must in (
            b"DO NOT continue",
            b"<compacted-summary>",
            b"## Goal & Constraints",
            b"## Progress",
            b"## Decisions & Fixes",
            b"## Active State",
            b"## Next Steps",
        ):
            self.assertIn(must, req)
        self.assertNotIn(b"Focus especially on:", req)

        focus = b"preserve the collision constants"
        n2 = LIB.t_build_req(buf, 4096, focus, len(focus))
        self.assertEqual(n2, len(buf.value))
        self.assertIn(b"Focus especially on: preserve the collision constants", buf.value)

        # Checkpoint with summary (tools ON -> includes Apps/Docs anchor & app_read hint)
        LIB.t_set_app(0, b"calc", 1)
        LIB.t_set_active_app(0)
        summary = b"## Goal & Constraints\n- Build a calculator"
        nc = LIB.t_build_checkpoint(buf, 4096, summary, len(summary), 1)
        cp = buf.value
        self.assertEqual(nc, len(cp))
        self.assertTrue(cp.startswith(b"<compacted-summary>\n"))
        self.assertTrue(cp.endswith(b"\n</compacted-summary>"))
        self.assertIn(b"Apps in RAM: calc (active: calc)", cp)
        self.assertIn(b"app_read", cp)
        self.assertIn(summary, cp)

        # Checkpoint with empty summary (tools ON -> deterministic anchor + app_read fallback)
        nc2 = LIB.t_build_checkpoint(buf, 4096, None, 0, 1)
        cp2 = buf.value
        self.assertEqual(nc2, len(cp2))
        self.assertIn(b"Apps in RAM: calc (active: calc)", cp2)
        self.assertIn(b"app_read", cp2)

        # Checkpoint with tools OFF -> pure chat, NO Apps/Docs anchor and NO app_read/doc_read
        nc3 = LIB.t_build_checkpoint(buf, 4096, summary, len(summary), 0)
        cp3 = buf.value
        self.assertEqual(nc3, len(cp3))
        self.assertTrue(cp3.startswith(b"<compacted-summary>\n"))
        self.assertTrue(cp3.endswith(b"\n</compacted-summary>"))
        self.assertNotIn(b"Apps in RAM:", cp3)
        self.assertNotIn(b"Docs in RAM:", cp3)
        self.assertNotIn(b"app_read", cp3)
        self.assertIn(summary, cp3)

        # Fallback checkpoint with tools OFF -> clean chat fallback, no app_read mention
        nc4 = LIB.t_build_checkpoint(buf, 4096, None, 0, 0)
        cp4 = buf.value
        self.assertEqual(nc4, len(cp4))
        self.assertNotIn(b"Apps in RAM:", cp4)
        self.assertNotIn(b"app_read", cp4)
        self.assertIn(b"Summary unavailable", cp4)

    def test_tail_buffer_capture_bounds_and_clear(self):
        # Ignored before begin
        LIB.t_tail_append(b"stray", 5)
        self.assertEqual(LIB.t_tail_has(), 0)
        self.assertEqual(LIB.t_tail_ast_len(), 0)

        LIB.t_tail_begin(b"fix line 12 of snake")
        LIB.t_tail_append(b"Updated ", 8)
        LIB.t_tail_append(b"snake.c!", 8)
        LIB.t_tail_finish()
        self.assertEqual(LIB.t_tail_has(), 1)
        self.assertEqual(
            ctypes.string_at(LIB.t_tail_usr_ptr(), LIB.t_tail_usr_len()),
            b"fix line 12 of snake",
        )
        self.assertEqual(
            ctypes.string_at(LIB.t_tail_ast_ptr(), LIB.t_tail_ast_len()),
            b"Updated snake.c!",
        )

        # Oversized user + assistant clamp cleanly without overflowing guards
        big_u = b"U" * 5000
        big_a = b"A" * 10000
        LIB.t_tail_begin(big_u)
        LIB.t_tail_append(big_a, len(big_a))
        LIB.t_tail_finish()
        self.assertEqual(LIB.t_tail_usr_len(), 2047)
        self.assertEqual(LIB.t_tail_ast_len(), 6143)
        self.assertEqual(ctypes.string_at(LIB.t_tail_usr_ptr(), 2048)[-1], 0)
        self.assertEqual(ctypes.string_at(LIB.t_tail_ast_ptr(), 6144)[-1], 0)

        LIB.t_compact_clear_tail()
        self.assertEqual(LIB.t_tail_has(), 0)
        self.assertEqual(LIB.t_tail_usr_len(), 0)
        self.assertEqual(LIB.t_tail_ast_len(), 0)

    def test_compact_run_nothing_to_compact(self):
        LIB.t_set_ctx(0, 16384)
        self.assertEqual(LIB.t_compact_run(None, 1), 0)
        self.assertEqual(LIB.t_mock_reset_calls(), 0)
        self.assertEqual(LIB.t_mock_prefill_calls(), 0)

        LIB.t_set_ctx(5000, 16384)  # kv_started still 0
        self.assertEqual(LIB.t_compact_run(None, 1), 0)
        self.assertEqual(LIB.t_mock_reset_calls(), 0)

    def test_compact_run_full_happy_path_with_tail_and_settings_restore(self):
        LIB.t_set_ctx(13200, 16384)
        LIB.t_set_kv_started(1)
        LIB.t_set_need_im_end(1)
        LIB.t_set_user_settings(0, 800, 7)  # thinking ON, temp 0.8, 7 turns

        LIB.t_set_app(0, b"sysmon", 1)
        LIB.t_set_app(1, b"snake", 1)
        LIB.t_set_active_app(1)
        LIB.t_doc_write(b"snake", 5, b"# Snake notes", 13)

        # Last exchange in tail buffer
        LIB.t_tail_begin(b"make snake green")
        LIB.t_tail_append(b"Changed snake color to 0x4ade80.", 32)
        LIB.t_tail_finish()

        # Mock model emits stray </think> then structured summary
        summary = b"## Goal & Constraints\n- Green snake game\n## Next Steps\n- Add high score"
        LIB.t_mock_set_emit_think_e(1)
        LIB.t_mock_set_reply(summary, len(summary))

        rc = LIB.t_compact_run(b"keep snake colors", 1)
        self.assertEqual(rc, 1)
        self.assertEqual(LIB.t_mock_reset_calls(), 1)
        self.assertEqual(LIB.t_mock_prefill_calls(), 2)

        # Phase 1 prefill closed previous turn, sent compaction prompt + focus, forced no_think
        pf0 = prefill_text(0)
        self.assertTrue(pf0.startswith(b"<E>\n"))
        self.assertIn(b"CONTEXT COMPACTION", pf0)
        self.assertIn(b"Focus especially on: keep snake colors", pf0)
        self.assertIn(b"<T>\n\n</T>\n\n", pf0)

        # Phase 2 prefill rebuilt sys prompt + deterministic anchor + summary + ack + verbatim tail
        pf1 = prefill_text(1)
        self.assertIn(b"SYS_TOOLS", pf1)
        self.assertIn(b"<compacted-summary>", pf1)
        self.assertIn(b"Apps in RAM: sysmon, snake (active: snake)", pf1)
        self.assertIn(b"Docs in RAM: snake", pf1)
        self.assertIn(summary, pf1)
        self.assertIn(b"Understood.", pf1)
        self.assertIn(b"make snake green", pf1)
        self.assertIn(b"Changed snake color to 0x4ade80.", pf1)

        # Temp was set to 0.2f during compaction, then restored to 0.8f
        self.assertEqual(LIB.t_mock_temp_count(), 2)
        self.assertEqual(LIB.t_mock_temp_at(0), f32_bits(0.2))
        self.assertEqual(LIB.t_mock_temp_at(1), f32_bits(0.8))

        # User settings & metrics preserved cleanly
        self.assertEqual(LIB.t_get_no_think(), 0)
        self.assertEqual(LIB.t_get_temp_milli(), 800)
        self.assertEqual(LIB.t_get_turns(), 7)
        self.assertEqual(LIB.t_get_kv_started(), 1)
        self.assertEqual(LIB.t_get_need_im_end(), 0)
        self.assertEqual(LIB.t_get_before_pos(), 13200)
        self.assertEqual(LIB.t_get_after_pos(), LIB.t_get_ctx_pos())
        self.assertLess(LIB.t_get_after_pos(), 2000)
        self.assertEqual(LIB.t_get_count(), 1)
        self.assertEqual(LIB.t_get_last_mode(), 1)

    def test_compact_run_no_headroom_fallback(self):
        LIB.t_set_ctx(4050, 4096)  # only 46 tokens left -> cannot summarize
        LIB.t_set_kv_started(1)
        LIB.t_set_need_im_end(1)
        LIB.t_set_app(0, b"calc", 1)
        LIB.t_set_active_app(0)

        # tools_en = 0 -> pure chat fallback (no Apps/Docs anchor, no app_read hint)
        rc = LIB.t_compact_run(None, 0)
        self.assertEqual(rc, 2)
        self.assertEqual(LIB.t_mock_reset_calls(), 1)
        # Only Phase 2 prefill ran (Phase 1 skipped!)
        self.assertEqual(LIB.t_mock_prefill_calls(), 1)
        pf = prefill_text(0)
        self.assertIn(b"SYS_PLAIN", pf)
        self.assertNotIn(b"Apps in RAM:", pf)
        self.assertNotIn(b"app_read", pf)
        self.assertIn(b"Summary unavailable", pf)
        self.assertEqual(LIB.t_get_last_mode(), 2)

        # tools_en = 1 -> includes deterministic Apps/Docs anchor and app_read hint
        LIB.t_set_ctx(4050, 4096)
        rc2 = LIB.t_compact_run(None, 1)
        self.assertEqual(rc2, 2)
        pf_tools = prefill_text(1)
        self.assertIn(b"SYS_TOOLS", pf_tools)
        self.assertIn(b"Apps in RAM: calc (active: calc)", pf_tools)
        self.assertIn(b"app_read", pf_tools)

    def test_compact_run_whitespace_summary_falls_back(self):
        LIB.t_set_ctx(13200, 16384)
        LIB.t_set_kv_started(1)
        LIB.t_mock_set_reply(b"   \n\t \n  ", 9)

        rc = LIB.t_compact_run(None, 1)
        self.assertEqual(rc, 2)
        self.assertEqual(LIB.t_mock_reset_calls(), 1)
        self.assertEqual(LIB.t_mock_prefill_calls(), 2)
        pf1 = prefill_text(1)
        self.assertIn(b"app_read", pf1)

    def test_compact_run_esc_abort_falls_back_cleanly(self):
        LIB.t_set_ctx(13200, 16384)
        LIB.t_set_kv_started(1)
        LIB.t_set_user_settings(0, 600, 3)
        rep = b"partial summary that should be discarded on Esc"
        LIB.t_mock_set_reply(rep, len(rep))
        LIB.t_mock_set_esc_at(3)

        rc = LIB.t_compact_run(None, 1)
        self.assertEqual(rc, 2)
        self.assertEqual(LIB.t_get_stop_req(), 0)
        self.assertEqual(LIB.t_get_temp_milli(), 600)
        self.assertEqual(LIB.t_get_no_think(), 0)
        pf1 = prefill_text(1)
        self.assertNotIn(b"partial summary", pf1)
        self.assertIn(b"app_read", pf1)

    def test_compact_run_2k_window_skips_tail_to_preserve_space(self):
        # 1-byte mock tokenizer expands ~850B request to ~850 tokens (real BPE is ~175),
        # so pos=900 leaves >200 tokens of headroom in a 2048 window.
        LIB.t_set_ctx(900, 2048)
        LIB.t_set_kv_started(1)
        LIB.t_tail_begin(b"tail user prompt")
        LIB.t_tail_append(b"tail assistant reply", 20)
        LIB.t_tail_finish()
        rep = b"## Goal & Constraints\n- Short goal"
        LIB.t_mock_set_reply(rep, len(rep))

        rc = LIB.t_compact_run(None, 1)
        self.assertEqual(rc, 1)
        pf1 = prefill_text(1)
        self.assertIn(rep, pf1)
        self.assertNotIn(b"tail user prompt", pf1)
        self.assertLess(LIB.t_get_after_pos(), 1024)

    def test_compact_run_drops_oversized_tail_to_keep_60pct_cap(self):
        LIB.t_set_ctx(3000, 4096)
        LIB.t_set_kv_started(1)
        # 2500-byte tail exceeds 60% of 4096 (2457) in 1-byte mock tokens -> must roll back tail
        LIB.t_tail_begin(b"U" * 1000)
        LIB.t_tail_append(b"A" * 2000, 2000)
        LIB.t_tail_finish()
        rep = b"## Goal & Constraints\n- Keep small"
        LIB.t_mock_set_reply(rep, len(rep))

        rc = LIB.t_compact_run(None, 1)
        self.assertEqual(rc, 1)
        pf1 = prefill_text(1)
        self.assertIn(rep, pf1)
        self.assertNotIn(b"UUUUUUUUUU", pf1)
        self.assertLessEqual(LIB.t_get_after_pos(), (4096 * 3) // 5)

    def test_compact_run_second_compaction_and_summary_clamp(self):
        # First compaction with >4096-byte reply (must clamp cleanly without touching guards)
        LIB.t_set_ctx(13200, 16384)
        LIB.t_set_kv_started(1)
        huge = b"X" * 5000
        LIB.t_mock_set_reply(huge, len(huge))
        rc1 = LIB.t_compact_run(None, 1)
        self.assertEqual(rc1, 1)
        # Budget on 16K is 768 tokens (so 768 bytes in 1-byte mock); verify clamp & count
        self.assertEqual(LIB.t_get_sum_len(), 768)
        self.assertEqual(LIB.t_get_count(), 1)

        # Second compaction increments count cleanly
        LIB.t_set_ctx(14000, 16384)
        rep2 = b"## Goal & Constraints\n- Updated goal"
        LIB.t_mock_set_reply(rep2, len(rep2))
        rc2 = LIB.t_compact_run(None, 1)
        self.assertEqual(rc2, 1)
        self.assertEqual(LIB.t_get_count(), 2)
        self.assertEqual(LIB.t_get_before_pos(), 14000)
        self.assertIn(rep2, prefill_text(3))
        self.assertGreater(LIB.t_get_build_len(), 0)

    def test_restore_checkpoint_resets_kv_and_prefills_anchor(self):
        LIB.t_set_ctx(2000, 16384)
        LIB.t_set_kv_started(1)
        LIB.t_set_user_settings(0, 600, 7)
        LIB.t_tail_begin(b"stale turn")
        LIB.t_tail_append(b"stale reply", 11)
        LIB.t_tail_finish()
        cp = b"<compacted-summary>\n## Goal & Constraints\n- Resume retro snake.\n</compacted-summary>"

        rc = LIB.t_restore_checkpoint(cp, len(cp), 1)
        self.assertEqual(rc, 1)
        self.assertEqual(LIB.t_get_kv_started(), 1)
        self.assertEqual(LIB.t_get_need_im_end(), 0)
        self.assertEqual(LIB.t_tail_has(), 0)
        self.assertEqual(LIB.t_get_turns(), 7)
        self.assertEqual(LIB.t_get_build_len(), len(cp))
        self.assertGreater(LIB.t_get_after_pos(), 0)
        self.assertEqual(LIB.t_mock_prefill_calls(), 1)
        pf = prefill_text(0)
        self.assertIn(b"SYS_TOOLS", pf)
        self.assertIn(cp, pf)
        self.assertIn(b"Understood.", pf)

    def test_rolling_latest_auto_save_respects_toggle_and_fat_ok(self):
        LIB.t_set_ctx(13200, 16384)
        LIB.t_set_kv_started(1)
        rep = b"## Goal & Constraints\n- Save rolling latest"
        LIB.t_mock_set_reply(rep, len(rep))

        # 1. Default (chat_save_auto = 0): compaction must NOT write 'latest'
        LIB.t_set_chat_save_auto(0)
        LIB.t_set_fat_ok(1)
        self.assertEqual(LIB.t_compact_run(None, 1), 1)
        self.assertEqual(LIB.t_mock_save_calls(), 0)

        # 2. Toggle ON + unmounted (fat_ok = 0): must NOT call save
        LIB.t_set_ctx(13200, 16384)
        LIB.t_mock_set_reply(rep, len(rep))
        LIB.t_set_chat_save_auto(1)
        LIB.t_set_fat_ok(0)
        self.assertEqual(LIB.t_compact_run(None, 1), 1)
        self.assertEqual(LIB.t_mock_save_calls(), 0)

        # 3. Toggle ON + mounted (fat_ok = 1): saves rolling 'latest' with checkpoint body
        LIB.t_set_ctx(13200, 16384)
        LIB.t_mock_set_reply(rep, len(rep))
        LIB.t_set_chat_save_auto(1)
        LIB.t_set_fat_ok(1)
        self.assertEqual(LIB.t_compact_run(None, 1), 1)
        self.assertEqual(LIB.t_mock_save_calls(), 1)
        self.assertEqual(LIB.t_mock_save_name(), b"latest")
        saved = ctypes.string_at(LIB.t_mock_save_body(), LIB.t_mock_save_len())
        self.assertIn(rep, saved)
        self.assertTrue(saved.startswith(b"<compacted-summary>\n"))


if __name__ == "__main__":
    unittest.main()
