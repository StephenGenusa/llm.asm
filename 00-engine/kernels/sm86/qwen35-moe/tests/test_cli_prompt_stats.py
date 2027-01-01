#!/usr/bin/env python3
"""TDD tests for --system, --system-file, -f/--prompt-file, and --stats in qwen35."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_model import fixture


class CliPromptStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="cli_prompt_stats_")
        cls.dir = Path(cls.tmp.name)
        cls.gguf = cls.dir / "tiny.gguf"
        fixture(cls.gguf, (8, 8, 8))
        cls.trace_bin = ROOT / "build" / "qwen35-trace"
        subprocess.run(
            ["make", "-s", "-C", str(ROOT), "build/qwen35-trace"],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_q(self, *args, stdin=None):
        env = os.environ.copy()
        env["TRACE_OUT"] = str(self.dir / "trace.bin")
        return subprocess.run(
            [str(self.trace_bin), "-m", str(self.gguf), *args],
            input=stdin,
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )

    def tok_ids(self, *args):
        r = self.run_q("--tokenize", *args)
        self.assertEqual(r.returncode, 0, f"tokenize failed: stdout={r.stdout!r} stderr={r.stderr!r}")
        return [int(x) for x in r.stdout.split()]

    def test_system_prompt_chatml_layout(self):
        sys_msg = "You are concise."
        usr_msg = "Hi there"
        got = self.tok_ids("--no-think", "--system", sys_msg, "-p", usr_msg)
        # Exact expected ChatML sequence built with --raw --tokenize
        raw = (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{usr_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        exp = self.tok_ids("--raw", "-p", raw)
        self.assertEqual(got, exp)

    def test_prompt_file_and_system_file_multiline(self):
        sys_text = "Rule 1: be brief.\nRule 2: keep quotes \"like this\" & 'single'.\n"
        usr_text = "Line A\n\nLine B with `backticks` and $vars!\n"
        sf = self.dir / "sys.txt"
        pf = self.dir / "prompt.txt"
        sf.write_text(sys_text)
        pf.write_text(usr_text)

        ids_inline = self.tok_ids("--no-think", "--system", sys_text, "-p", usr_text)
        ids_files_short = self.tok_ids("--no-think", "--system-file", str(sf), "-f", str(pf))
        ids_files_long = self.tok_ids("--no-think", "--system-file", str(sf), "--prompt-file", str(pf))
        self.assertEqual(ids_files_short, ids_inline)
        self.assertEqual(ids_files_long, ids_inline)

    def test_missing_and_oversized_files_fail_cleanly(self):
        r_miss_p = self.run_q("--tokenize", "-f", str(self.dir / "nope.txt"))
        self.assertNotEqual(r_miss_p.returncode, 0)
        self.assertIn("Cannot open input text file", r_miss_p.stdout)

        r_miss_s = self.run_q("--tokenize", "--system-file", str(self.dir / "nope.txt"), "-p", "hi")
        self.assertNotEqual(r_miss_s.returncode, 0)
        self.assertIn("Cannot open input text file", r_miss_s.stdout)

        big = self.dir / "huge.txt"
        big.write_bytes(b"a" * (262144 - 63))
        r_big = self.run_q("--tokenize", "-f", str(big))
        self.assertNotEqual(r_big.returncode, 0)
        self.assertIn("exceeds maximum size", r_big.stdout)

        # Passing a directory fails cleanly on read (EISDIR)
        r_dir = self.run_q("--tokenize", "-f", str(self.dir))
        self.assertNotEqual(r_dir.returncode, 0)
        self.assertIn("Failed reading input text file", r_dir.stdout)

        # Combined system + prompt > TEXT_CAP - 64 fails cleanly instead of overflowing text_ids
        half_big = self.dir / "half_big.txt"
        half_big.write_bytes(b"x" * 140000)
        r_sum = self.run_q("--tokenize", "--system-file", str(half_big), "-f", str(half_big))
        self.assertNotEqual(r_sum.returncode, 0)

    def test_precedence_empty_system_and_raw_file(self):
        pf = self.dir / "p_over.txt"
        sf = self.dir / "s_over.txt"
        pf.write_text("from file")
        sf.write_text("sys from file")

        # Last flag wins: -f overridden by -p, --system-file overridden by --system
        self.assertEqual(
            self.tok_ids("--no-think", "-f", str(pf), "-p", "from inline"),
            self.tok_ids("--no-think", "-p", "from inline"),
        )
        self.assertEqual(
            self.tok_ids("--no-think", "--system-file", str(sf), "--system", "inline sys", "-p", "hi"),
            self.tok_ids("--no-think", "--system", "inline sys", "-p", "hi"),
        )
        # Empty --system omits the system block
        self.assertEqual(
            self.tok_ids("--no-think", "--system", "", "-p", "hi"),
            self.tok_ids("--no-think", "-p", "hi"),
        )
        # --raw with -f does not wrap with system/user ChatML tags
        self.assertEqual(
            self.tok_ids("--raw", "--system", "ignored in raw", "-f", str(pf)),
            self.tok_ids("--raw", "-p", "from file"),
        )

    def test_per_turn_stats_stderr_single_and_chat(self):
        pat = re.compile(
            r"\[stats: \d+ tok \| \d+\.\d{2} tok/s \| ttft \d+\.\d{2} ms \| ctx \d+/4096\]"
        )
        # 1. Single-shot without --stats -> empty stderr
        r_quiet = self.run_q("--gpu", "0", "--no-think", "-n", "4", "-p", "hello")
        self.assertEqual(r_quiet.returncode, 0, r_quiet.stdout + r_quiet.stderr)
        self.assertEqual(r_quiet.stderr, "")

        # 2. Single-shot with --stats -> one stats line on stderr, clean stdout
        r_one = self.run_q("--gpu", "0", "--no-think", "--stats", "-n", "4", "-p", "hello")
        self.assertEqual(r_one.returncode, 0, r_one.stdout + r_one.stderr)
        self.assertNotIn("[stats:", r_one.stdout)
        lines = [ln for ln in r_one.stderr.splitlines() if ln.startswith("[stats:")]
        self.assertEqual(len(lines), 1, r_one.stderr)
        self.assertRegex(lines[0], pat)

        # 2b. Sampled mode (--temp > 0) with --stats also emits stats on stderr
        r_samp = self.run_q(
            "--gpu", "0", "--no-think", "--temp", "0.7", "--seed", "42",
            "--stats", "-n", "4", "-p", "hello",
        )
        self.assertEqual(r_samp.returncode, 0, r_samp.stdout + r_samp.stderr)
        self.assertNotIn("[stats:", r_samp.stdout)
        samp_lines = [ln for ln in r_samp.stderr.splitlines() if ln.startswith("[stats:")]
        self.assertEqual(len(samp_lines), 1, r_samp.stderr)
        self.assertRegex(samp_lines[0], pat)

        # 3. Multi-turn --chat with --system and --stats (2 turns + /clear + 1 turn = 3 stats lines)
        script = "first turn\nsecond turn\n/clear\nthird turn\n/quit\n"
        r_chat = self.run_q(
            "--gpu", "0", "--no-think", "--stats", "--system", "Be helpful.",
            "--chat", "-n", "3",
            stdin=script,
        )
        self.assertEqual(r_chat.returncode, 0, r_chat.stdout + r_chat.stderr)
        self.assertNotIn("[stats:", r_chat.stdout)
        chat_stats = [ln for ln in r_chat.stderr.splitlines() if ln.startswith("[stats:")]
        self.assertEqual(len(chat_stats), 3, r_chat.stderr)
        for ln in chat_stats:
            self.assertRegex(ln, pat)
        # Turn 2 ctx must exceed Turn 1 ctx; Turn 3 (after /clear) must reset back down
        ctxs = [int(re.search(r"ctx (\d+)/4096", ln).group(1)) for ln in chat_stats]
        self.assertGreater(ctxs[1], ctxs[0], ctxs)
        self.assertLess(ctxs[2], ctxs[1], ctxs)

        # Verify --system actually added tokens on turn 1 and was re-injected after /clear
        r_nosys = self.run_q(
            "--gpu", "0", "--no-think", "--stats", "--chat", "-n", "3",
            stdin="first turn\n/clear\nthird turn\n/quit\n",
        )
        self.assertEqual(r_nosys.returncode, 0, r_nosys.stdout + r_nosys.stderr)
        nosys_ctxs = [
            int(re.search(r"ctx (\d+)/4096", ln).group(1))
            for ln in r_nosys.stderr.splitlines()
            if ln.startswith("[stats:")
        ]
        self.assertEqual(len(nosys_ctxs), 2, r_nosys.stderr)
        self.assertGreater(ctxs[0], nosys_ctxs[0])
        self.assertGreater(ctxs[2], nosys_ctxs[1])


if __name__ == "__main__":
    unittest.main()
