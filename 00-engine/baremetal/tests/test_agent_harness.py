#!/usr/bin/env python3
"""Host TDD tests for os/agent_harness.inc (M5 JSON escaping)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

BIN = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build/test_agent_harness").resolve()

HOSTILE_MODEL = 'bad"model\\3\r\n\x01'
HOSTILE_ARCH = 'bad"arch\\4\t'
HOSTILE_APP = 'bad"app\\1\n'
HOSTILE_DOC = 'bad"doc\\2\t'


class AgentHarnessJsonTests(unittest.TestCase):
    def run_tool(self, cmd):
        out = subprocess.run(
            [str(BIN), cmd], stdout=subprocess.PIPE, check=True, timeout=5
        ).stdout
        return json.loads(out.decode("utf-8"))

    def test_inspect_os_escapes_model_arch_and_app(self):
        data = self.run_tool("inspect_os")
        self.assertEqual(data["model"], HOSTILE_MODEL)
        self.assertEqual(data["arch"], HOSTILE_ARCH)
        self.assertEqual(data["active_app"], HOSTILE_APP)
        self.assertEqual(data["apps"][0]["name"], HOSTILE_APP)

    def test_app_list_escapes_app_and_doc_names(self):
        data = self.run_tool("app_list")
        self.assertEqual(data["apps"][0]["name"], HOSTILE_APP)
        self.assertEqual(data["docs"][0]["name"], HOSTILE_DOC)

    def test_app_read_escapes_app_name(self):
        data = self.run_tool("app_read")
        self.assertTrue(data["ok"])
        self.assertEqual(data["name"], HOSTILE_APP)
        self.assertEqual(data["code"], "int x = 1;")

    def test_doc_read_escapes_doc_name(self):
        data = self.run_tool("doc_read")
        self.assertTrue(data["ok"])
        self.assertEqual(data["name"], HOSTILE_DOC)
        self.assertEqual(data["text"], "hello ok")

    def test_app_run_escapes_app_name(self):
        data = self.run_tool("app_run")
        self.assertTrue(data["ok"])
        self.assertEqual(data["name"], HOSTILE_APP)

    def test_app_write_escapes_app_name_and_web_url(self):
        data_c = self.run_tool("app_write_c")
        self.assertTrue(data_c["ok"])
        self.assertEqual(data_c["name"], HOSTILE_APP)

        data_web = self.run_tool("app_write_web")
        self.assertTrue(data_web["ok"])
        self.assertEqual(data_web["name"], HOSTILE_APP)
        self.assertEqual(data_web["url"], "/apps/" + HOSTILE_APP)

    def test_tool_call_overflow_does_not_lock_in(self):
        # M6: >32 KiB <tool_call>...</tool_call> must still detect </tool_call>,
        # unlock ag_tc_state back to 0, discard truncated payload, and allow
        # subsequent plain text ("post") to stream out.
        data = self.run_tool("stream_ov_big")
        self.assertEqual(data["state"], 0)
        self.assertEqual(data["found"], 1)
        self.assertEqual(data["tc_len"], 0)
        self.assertEqual(data["out"], "prepost")

    def test_tool_call_overflow_closing_tag_straddling_cap(self):
        # M6: </tool_call> straddling the 32767-byte boundary must still match cleanly.
        data = self.run_tool("stream_ov_bnd")
        self.assertEqual(data["state"], 0)
        self.assertEqual(data["found"], 1)
        self.assertEqual(data["tc_len"], 0)
        self.assertEqual(data["out"], "prepost")

    def test_http_mode_polls_network_during_tool_call(self):
        # M6: agent_run_steps with is_http=1 must still call net_poll_rx_only while
        # buffering <tool_call> tokens (where ag_out_cb / tcp_send is silent).
        data = self.run_tool("http_poll")
        self.assertGreaterEqual(data["polls"], 6)

    def test_chat_list_tool_json_and_escaping(self):
        data = self.run_tool("chat_list")
        cps = data["checkpoints"]
        self.assertEqual(len(cps), 2)
        self.assertEqual(cps[0]["name"], 'bad"chk\\1')
        self.assertEqual(cps[0]["kind"], "checkpoint")
        self.assertEqual(cps[0]["date"], "2026-12-18 23:15")
        self.assertEqual(cps[0]["bytes"], 321)
        self.assertEqual(cps[0]["preview"], 'Goal: "fix" \\ path')
        self.assertEqual(cps[1]["name"], "session 1")
        self.assertEqual(cps[1]["kind"], "transcript")
        self.assertEqual(cps[1]["date"], "2026-12-19 08:30")
        self.assertEqual(cps[1]["bytes"], 4096)

    def test_chat_read_tool_json_and_escaping(self):
        data = self.run_tool("chat_read")
        self.assertTrue(data["ok"])
        self.assertEqual(data["name"], 'bad"chk\\1')
        self.assertEqual(data["text"], '## Goal\n- keep "quotes" & \\slashes')

    def test_chat_save_tool_json_and_escaping(self):
        data = self.run_tool("chat_save")
        self.assertTrue(data["ok"])
        self.assertEqual(data["name"], 'bad"chk\\1')
        self.assertEqual(data["file"], "/CHATS/SNAK1234.CHK")

    def test_sys_prompt_documents_chat_tools(self):
        out = subprocess.run(
            [str(BIN), "sys_prompt"], stdout=subprocess.PIPE, check=True, timeout=5
        ).stdout.decode("utf-8")
        self.assertIn("chat_list()", out)
        self.assertIn("chat_read(name)", out)
        self.assertIn("chat_save(name)", out)

    def test_tool_output_budget_tight_and_wide_app_read(self):
        # On 2K window at pos=1024 -> budget = 768 bytes
        tight = self.run_tool("budget_app_tight")
        self.assertTrue(tight["ok"])
        self.assertTrue(tight["truncated"])
        self.assertEqual(tight["shown_bytes"], 768)
        self.assertEqual(tight["total_bytes"], 4000)
        self.assertEqual(len(tight["code"]), 768)

        # On 16K window at pos=1000 -> 4000 bytes fits without truncation
        wide = self.run_tool("budget_app_wide")
        self.assertTrue(wide["ok"])
        self.assertNotIn("truncated", wide)
        self.assertEqual(len(wide["code"]), 4000)

    def test_tool_output_budget_utf8_safe_cut_doc_read(self):
        # 4-byte emoji at offset 766..769 straddling 768-byte budget must rewind to 766
        data = self.run_tool("budget_doc_utf8")
        self.assertTrue(data["ok"])
        self.assertTrue(data["truncated"])
        self.assertEqual(data["shown_bytes"], 766)
        self.assertEqual(data["total_bytes"], 4000)
        self.assertEqual(data["text"], "A" * 766)

    def test_tool_output_budget_webui_and_chat_read(self):
        wu = self.run_tool("budget_webui")
        self.assertTrue(wu["ok"])
        self.assertTrue(wu["truncated"])
        self.assertEqual(wu["shown_bytes"], 768)
        self.assertEqual(wu["total_bytes"], 4000)
        self.assertEqual(len(wu["html"]), 768)

        cr = self.run_tool("budget_chat_read")
        self.assertTrue(cr["ok"])
        self.assertTrue(cr["truncated"])
        self.assertEqual(cr["shown_bytes"], 768)
        self.assertEqual(cr["total_bytes"], 4000)
        self.assertEqual(len(cr["text"]), 768)

    def test_think_budget_forces_close_and_completes_reply(self):
        # effort=low (2048 budget) with max_gen=12288: endless thinking must be
        # cut off at 2048 tokens by prefilling wrap-up + </think>, allowing the
        # model to emit "DONE" and finish cleanly with finish_reason=0 (stop).
        data = self.run_tool("think_cut_low")
        self.assertEqual(data["prefills"], 2)
        self.assertEqual(data["saw_close"], 1)
        self.assertEqual(data["think_toks"], 2048)
        self.assertEqual(data["finish"], 0)
        self.assertEqual(data["in_think"], 0)
        self.assertIn("DONE", data["out"])

    def test_think_budget_clamps_to_half_small_max_gen(self):
        # effort=xhigh (8192) on small max_gen=64 must clamp think budget to 32.
        data = self.run_tool("think_cut_small")
        self.assertEqual(data["prefills"], 2)
        self.assertEqual(data["saw_close"], 1)
        self.assertEqual(data["think_toks"], 32)
        self.assertEqual(data["finish"], 0)
        self.assertEqual(data["in_think"], 0)
        self.assertIn("DONE", data["out"])

    def test_think_natural_close_does_not_trigger_cutoff(self):
        # Model closing </think> naturally at 5 tokens must NOT trigger cutoff prefill.
        data = self.run_tool("think_natural")
        self.assertEqual(data["prefills"], 1)
        self.assertEqual(data["saw_close"], 0)
        self.assertEqual(data["think_toks"], 5)
        self.assertEqual(data["finish"], 0)
        self.assertEqual(data["in_think"], 0)
        self.assertIn("DONE", data["out"])

    def test_app_patch_replaces_snippet_and_recompiles(self):
        data = self.run_tool("app_patch_ok")
        self.assertTrue(data["resp"]["ok"])
        self.assertEqual(data["resp"]["name"], HOSTILE_APP)
        self.assertEqual(data["written"], "int x = 42;\nint y = 2;\n")

    def test_app_patch_errors_on_missing_snippet_app_or_overflow(self):
        nf = self.run_tool("app_patch_nf")
        self.assertFalse(nf["ok"])
        self.assertIn("not found", nf["error"].lower())

        noapp = self.run_tool("app_patch_noapp")
        self.assertFalse(noapp["ok"])
        self.assertIn("not found", noapp["error"].lower())

        big = self.run_tool("app_patch_big")
        self.assertFalse(big["ok"])
        self.assertIn("16 kib", big["error"].lower())

    def test_sys_prompt_documents_app_patch_and_concise_thinking(self):
        out = subprocess.run(
            [str(BIN), "sys_prompt"], stdout=subprocess.PIPE, check=True, timeout=5
        ).stdout.decode("utf-8")
        self.assertIn("app_patch(", out)
        self.assertIn("line(", out)
        self.assertIn("circle(", out)
        self.assertIn("sin256(", out)
        self.assertIn("cos256(", out)
        for fn in (
            "pixel(", "fill_circle(", "fill_tri(", "rgb(", "clamp(",
            "isqrt(", "atan2_256(", "strcat(", "memcpy(", "snprintf(",
            "rtc_hms()", "rtc_ymd()",
        ):
            self.assertIn(fn, out)
        self.assertIn("NEVER write full C code", out)

    def test_parse_api_only_flag(self):
        data = self.run_tool("parse_api_only")
        self.assertEqual(data["t"], 1)
        self.assertEqual(data["f"], 0)

    def test_lib_write_list_read_api_only_and_inspect_os(self):
        data = self.run_tool("lib_write_ok")
        self.assertTrue(data["w1"]["ok"])
        self.assertEqual(data["w1"]["name"], "base")
        self.assertTrue(data["w2"]["ok"])
        self.assertEqual(data["w2"]["name"], "geo")
        self.assertTrue(data["w2"]["selftest"])

        libs = data["list"]["libs"]
        self.assertEqual(len(libs), 2)
        self.assertEqual(libs[0]["name"], "base")
        self.assertEqual(libs[0]["desc"], 'base "math" \\ helpers')
        self.assertEqual(libs[0]["saved"], "yes")
        self.assertEqual(libs[1]["name"], "geo")
        self.assertEqual(libs[1]["desc"], "geometry helpers")
        self.assertEqual(data["list"]["not_loaded"], ["ext_h1"])

        self.assertTrue(data["read"]["ok"])
        self.assertIn("hidden_g", data["read"]["code"])
        self.assertTrue(data["api"]["ok"])
        self.assertIn("// @desc: geometry helpers", data["api"]["code"])
        self.assertIn("#define GEO_TWO 2", data["api"]["code"])
        self.assertIn("int geo_calc(int x)", data["api"]["code"])
        self.assertNotIn("hidden_g", data["api"]["code"])

        self.assertEqual(len(data["inspect"]["libs"]), 2)
        self.assertEqual(data["inspect"]["libs"][1]["name"], "geo")

    def test_lib_write_failures_are_atomic(self):
        data = self.run_tool("lib_write_fail")
        self.assertFalse(data["syn"]["ok"])
        self.assertIn("Line 1:", data["syn"]["error"])
        self.assertFalse(data["self"]["ok"])
        self.assertIn("Self-include", data["self"]["error"])
        self.assertFalse(data["ret"]["ok"])
        self.assertIn("lib_selftest failed", data["ret"]["error"])
        self.assertFalse(data["div0"]["ok"])
        self.assertIn("lib_selftest failed", data["div0"]["error"])
        self.assertTrue(data["kept"]["ok"])
        self.assertIn("return 10;", data["kept"]["code"])

    def test_lib_patch_and_atomic_rejection(self):
        data = self.run_tool("lib_patch")
        self.assertTrue(data["ok"]["ok"])
        self.assertFalse(data["nf"]["ok"])
        self.assertIn("not found", data["nf"]["error"].lower())
        self.assertFalse(data["bad"]["ok"])
        self.assertIn("lib_selftest failed", data["bad"]["error"])
        self.assertTrue(data["kept"]["ok"])
        self.assertIn("return 20;", data["kept"]["code"])

    def test_lib_read_respects_budget(self):
        data = self.run_tool("lib_read_budget")
        self.assertTrue(data["ok"])
        self.assertTrue(data["truncated"])
        self.assertEqual(data["shown_bytes"], 768)
        self.assertEqual(data["total_bytes"], 4000)
        self.assertEqual(len(data["code"]), 768)

    def test_lib_usb_tools_and_app_save_libs_count(self):
        data = self.run_tool("lib_usb")
        self.assertFalse(data["ul_unsaved"]["ok"])
        self.assertTrue(data["save"]["ok"])
        self.assertEqual(data["save"]["file"], "/LLMASM/VEC3.H")
        self.assertTrue(data["ul_ok"]["ok"])
        self.assertTrue(data["load"]["ok"])
        self.assertTrue(data["app_save"]["ok"])
        self.assertEqual(data["app_save"]["libs"], 3)
        self.assertTrue(data["del"]["ok"])
        self.assertTrue(data["del"]["ram"])
        self.assertTrue(data["del"]["file"])

    def test_sys_prompt_documents_lib_tools(self):
        out = subprocess.run(
            [str(BIN), "sys_prompt"], stdout=subprocess.PIPE, check=True, timeout=5
        ).stdout.decode("utf-8")
        for token in (
            "lib_list()", "lib_read(name, api_only=false)", "lib_write(name, code)",
            "lib_patch(name, find, replace)", "lib_delete(name)",
            "lib_save(name)", "lib_load(name)", "lib_unload(name)",
            '#include "name.h"', "#include <os.h> is optional",
        ):
            self.assertIn(token, out)

    def test_parse_arg_field(self):
        data = self.run_tool("parse_arg")
        self.assertEqual(data["norm"], 3)
        self.assertEqual(data["empty"], 0)
        self.assertEqual(data["clamp"], 2047)

    def test_tool_run_e2e_with_library_stateful_globals_and_ui_untouched(self):
        data = self.run_tool("tool_run_e2e")
        self.assertTrue(data["lib"]["ok"])
        self.assertTrue(data["app"]["ok"])
        solver_entries = [a for a in data["list"]["apps"] if a["name"] == "solver"]
        self.assertEqual(len(solver_entries), 1)
        self.assertTrue(solver_entries[0].get("tool"))
        self.assertEqual(data["run1"], {"ok": True, "ret": 0, "output": "42"})
        self.assertEqual(data["run2"], {"ok": True, "ret": 1, "output": "42#2"})
        # UI state untouched (still HUD mode=0, active_app=0)
        self.assertEqual(data["wm_mode"], 0)
        self.assertEqual(data["wm_app"], 0)

    def test_tool_run_errors_and_fault_isolation(self):
        data = self.run_tool("tool_run_errs")
        self.assertFalse(data["plain"]["ok"])
        self.assertIn("on_tool", data["plain"]["error"])
        self.assertFalse(data["fault"]["ok"])
        self.assertEqual(data["fault"]["fault"], 2)
        self.assertIn("Division by zero", data["fault"]["error"])
        self.assertEqual(data["fault"]["output"], 'bad"\\n\x01')
        # Subsequent call still succeeds because AM_STATUS stayed READY!
        self.assertEqual(data["recover"], {"ok": True, "ret": 0, "output": "alive"})
        self.assertFalse(data["missing"]["ok"])

    def test_tool_run_respects_budget_and_escapes_control_chars(self):
        data = self.run_tool("tool_run_budget")
        self.assertTrue(data["ok"])
        self.assertTrue(data["truncated"])
        self.assertEqual(data["shown_bytes"], 768)
        self.assertEqual(data["total_bytes"], 2008)
        self.assertTrue(data["output"].startswith('q"\\s\n\r\t\x010123456789'))

    def test_sys_prompt_documents_tool_run(self):
        out = subprocess.run(
            [str(BIN), "sys_prompt"], stdout=subprocess.PIPE, check=True, timeout=5
        ).stdout.decode("utf-8")
        self.assertIn('tool_run(name, arg="")', out)
        self.assertIn("on_tool(char *arg)", out)
        self.assertIn("tool_out(char *s)", out)

    def test_slash_system_inline_show_clear_and_emit(self):
        data = self.run_tool("sys_cmd_inline")
        self.assertEqual(data["handled_set"], 1)
        self.assertEqual(data["kv_after_set"], 0)
        self.assertIn("Be concise and factual.", data["emitted_tools"])
        self.assertIn("Be concise and factual.", data["emitted_notools"])
        self.assertIn("Be concise and factual.", data["show_out"])
        self.assertEqual(data["handled_clear"], 1)
        self.assertNotIn("Be concise and factual.", data["emitted_after_clear"])

    def test_slash_system_load_from_fat_and_missing_preserves_prev(self):
        data = self.run_tool("sys_cmd_load")
        self.assertEqual(data["handled_ok"], 1)
        self.assertIn("System from FAT32 file.", data["emitted"])
        self.assertEqual(data["handled_miss"], 1)
        # Failed load must NOT clobber the previous custom system prompt
        self.assertIn("System from FAT32 file.", data["after_miss"])

    def test_slash_prompt_file_root_subdir_and_missing(self):
        data = self.run_tool("prompt_file_cmd")
        self.assertEqual(data["rc_path"], 1)
        self.assertEqual(data["buf_path"], "Line 1\nLine 2 ok")
        self.assertEqual(data["rc_fallback"], 1)
        self.assertEqual(data["buf_fallback"], "Line 1\nLine 2 ok")
        self.assertEqual(data["rc_miss"], 0)
        self.assertEqual(data["rc_usage"], 0)

    def test_tui_turn_stats_includes_ttft(self):
        data = self.run_tool("tui_stats_ttft")
        self.assertIn("| ttft 42 ms | ctx=", data["chat_out"])

    def test_slash_undo_multi_turn_and_empty(self):
        data = self.run_tool("undo_multi")
        # Initially empty -> undo returns handled=1, undone=0
        self.assertEqual(data["empty_rc"], 1)
        self.assertEqual(data["empty_turns"], 0)
        # After 2 turns: turn 1 recorded N1 tokens, turn 2 recorded N2 > N1 tokens
        self.assertEqual(data["after_t2_turns"], 2)
        self.assertGreater(data["after_t2_hist"], data["after_t1_hist"])
        # First /undo rewinds back to exact turn-1 token count and replays via prefill
        self.assertEqual(data["u1_turns"], 1)
        self.assertEqual(data["u1_hist"], data["after_t1_hist"])
        self.assertEqual(data["u1_kv_started"], 1)
        self.assertEqual(data["u1_replayed"], data["after_t1_hist"])
        # Second /undo rewinds to 0 tokens and resets kv_started=0 (no replay needed)
        self.assertEqual(data["u2_turns"], 0)
        self.assertEqual(data["u2_hist"], 0)
        self.assertEqual(data["u2_kv_started"], 0)

    def test_slash_retry_rewinds_and_reruns_last_prompt(self):
        data = self.run_tool("retry_turn")
        self.assertEqual(data["rc_empty"], 1)
        self.assertEqual(data["rc_retry"], 2)
        self.assertEqual(data["retry_prompt"], "explain closures")
        self.assertEqual(data["turns_after_rewind"], 1)
        self.assertEqual(data["hist_after_rewind"], data["after_t1_hist"])
        # Re-running the turn with retry_prompt restores 2 turns cleanly
        self.assertEqual(data["turns_after_rerun"], 2)

    def test_slash_export_full_reply_and_code_block(self):
        data = self.run_tool("export_full_and_code")
        self.assertEqual(data["rc_empty"], 1)
        self.assertEqual(data["writes_after_empty"], 0)
        self.assertEqual(data["rc_full"], 1)
        self.assertEqual(data["full_dir"], "EXPORTS")
        self.assertEqual(data["full_file"], "REPLY.TXT")
        self.assertNotIn("secret thought", data["full_body"])
        self.assertIn("Here is code:", data["full_body"])
        self.assertEqual(data["rc_code"], 1)
        self.assertEqual(data["code_dir"], "EXPORTS")
        self.assertEqual(data["code_file"], "FINAL.PY")
        self.assertEqual(data["code_body"], "def hi():\n    return 42\n")
        self.assertEqual(data["rc_subdir"], 1)
        self.assertEqual(data["sub_dir"], "CUSTOM")
        self.assertEqual(data["sub_file"], "OUT.TXT")

    def test_slash_export_code_missing_and_usage(self):
        data = self.run_tool("export_edge_cases")
        self.assertEqual(data["rc_nocode"], 1)
        self.assertEqual(data["rc_usage1"], 1)
        self.assertEqual(data["rc_usage2"], 1)
        self.assertEqual(data["total_writes"], 0)

    def test_slash_sampling_top_k_top_p_and_repeat_penalty(self):
        import struct
        data = self.run_tool("sampling_cmds")
        self.assertEqual(data["rc_k"], 1)
        self.assertEqual(data["rc_p"], 1)
        self.assertEqual(data["rc_rp"], 1)
        self.assertEqual(data["got_k"], 40)
        self.assertAlmostEqual(struct.unpack("<f", struct.pack("<I", data["got_p_bits"]))[0], 0.9, places=5)
        self.assertAlmostEqual(struct.unpack("<f", struct.pack("<I", data["got_rp_bits"]))[0], 1.15, places=5)
        # Invalid values must be rejected without mutating settings
        self.assertEqual(data["bad_k_rc"], 1)
        self.assertEqual(data["bad_p_rc"], 1)
        self.assertEqual(data["bad_rp_rc"], 1)
        self.assertEqual(data["after_bad_k"], 40)
        self.assertEqual(data["after_bad_p_milli"], 900)
        self.assertEqual(data["after_bad_rp_milli"], 1150)
        # Show commands print current values
        self.assertIn("40", data["show_out"])
        self.assertIn("0.9", data["show_out"])
        self.assertIn("1.15", data["show_out"])

    def test_slash_vision_and_image_commands(self):
        data = self.run_tool("vision_cmds")
        # Vision disabled -> /vision reports disabled, /image reports no mmproj
        self.assertEqual(data["rc_vis_off"], 1)
        self.assertIn("disabled", data["out_off"])
        self.assertEqual(data["rc_img_off"], 1)
        self.assertIn("no mmproj", data["out_img_off"])
        # Vision enabled -> /image TEST.PNG loads from /IMAGES fallback preserving NUL bytes!
        self.assertEqual(data["rc_img_ok"], 1)
        self.assertEqual(data["enc_len"], 16)
        self.assertEqual(data["enc_nul_ok"], 1)
        self.assertEqual(data["pending_after_load"], 16)
        self.assertIn("16 tokens", data["out_img_ok"])
        # /vision reports enabled + 16 pending tokens
        self.assertEqual(data["rc_vis_on"], 1)
        self.assertIn("enabled", data["out_on"])
        self.assertIn("16", data["out_on"])
        # /image clear clears pending vision tokens
        self.assertEqual(data["rc_img_clr"], 1)
        self.assertEqual(data["pending_after_clr"], 0)
        # Missing file leaves pending untouched & prints error
        self.assertEqual(data["rc_img_miss"], 1)
        self.assertIn("error", data["out_img_miss"])

    def test_vision_turn_splicing_prefill_order(self):
        data = self.run_tool("vision_turn_splice")
        # Exact HAL call trace: T(header+sys), S(tok_vis_start), E(embeds), X(tok_vis_end), T(user_text+close+asst)
        self.assertEqual(data["trace"], "TSEXT")
        self.assertEqual(data["emb_toks"], 16)
        self.assertEqual(data["emb_va"], 0x12345000)
        self.assertEqual(data["vis_start_tok"], 255999)
        self.assertEqual(data["vis_end_tok"], 256000)
        self.assertEqual(data["pending_after_turn"], 0)


if __name__ == "__main__":
    unittest.main()
