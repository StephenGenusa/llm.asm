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


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
