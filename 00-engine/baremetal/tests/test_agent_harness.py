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


if __name__ == "__main__":
    unittest.main()
