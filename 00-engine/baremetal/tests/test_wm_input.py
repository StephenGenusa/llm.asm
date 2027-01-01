#!/usr/bin/env python3
"""Host TDD tests for os/wm_split.inc prompt history & cursor line editing."""
import ctypes
import sys
import unittest
from pathlib import Path

LIB_PATH = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build/libwm_input_test.so").resolve()
lib = ctypes.CDLL(str(LIB_PATH))

lib.test_wm_reset.argtypes = []
lib.test_wm_reset.restype = None

lib.test_wm_push_chat_lines.argtypes = [ctypes.c_int]
lib.test_wm_push_chat_lines.restype = None

lib.test_wm_feed_line.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
lib.test_wm_feed_line.restype = ctypes.c_int

lib.test_wm_get_chat_log.argtypes = [ctypes.c_char_p, ctypes.c_int]
lib.test_wm_get_chat_log.restype = ctypes.c_int

lib.test_wm_get_view_off.argtypes = []
lib.test_wm_get_view_off.restype = ctypes.c_int

KEY_CTRL_A = 1
KEY_CTRL_E = 5
KEY_BS = 8
KEY_CTRL_K = 11
KEY_ENTER = 13
KEY_CTRL_U = 21
KEY_UP = 0x81
KEY_DOWN = 0x82
KEY_LEFT = 0x83
KEY_RIGHT = 0x84
KEY_PGUP = 0x85
KEY_HOME = 0x87
KEY_END = 0x88
KEY_DEL = 0x8B


def feed(keys: bytes, max_len: int = 1023) -> str:
    out = ctypes.create_string_buffer(max_len + 1)
    n = lib.test_wm_feed_line(keys, len(keys), out, max_len)
    val = out.raw[:n].decode("ascii")
    assert out.raw[n] == 0, "buffer not NUL-terminated"
    return val


def chat_log() -> str:
    buf = ctypes.create_string_buffer(65536)
    n = lib.test_wm_get_chat_log(buf, 65536)
    return buf.raw[:n].decode("ascii")


class WmLineEditingTests(unittest.TestCase):
    def setUp(self):
        lib.test_wm_reset()

    def test_midline_insert_backspace_and_delete(self):
        # Type "hllo", Left x3 -> before 'l', insert 'e' -> "hello",
        # Right x1 -> after first 'l', Del -> "helo", End, '!', Enter -> "helo!"
        seq = (
            b"hllo"
            + bytes([KEY_LEFT, KEY_LEFT, KEY_LEFT])
            + b"e"
            + bytes([KEY_RIGHT, KEY_DEL, KEY_END])
            + b"!"
            + bytes([KEY_ENTER])
        )
        self.assertEqual(feed(seq), "helo!")
        self.assertTrue(chat_log().endswith("helo!\n"), repr(chat_log()))

    def test_home_end_ctrl_a_e_u_k(self):
        # Type "world", Home, insert "hello " -> "hello world"
        seq1 = b"world" + bytes([KEY_HOME]) + b"hello " + bytes([KEY_ENTER])
        self.assertEqual(feed(seq1), "hello world")

        # Type "abcdef", Ctrl+A, Right x2, Ctrl+K -> "ab"
        seq2 = b"abcdef" + bytes([KEY_CTRL_A, KEY_RIGHT, KEY_RIGHT, KEY_CTRL_K, KEY_ENTER])
        self.assertEqual(feed(seq2), "ab")

        # Type "scrap", Ctrl+U, type "fresh", Ctrl+E, '!', Enter -> "fresh!"
        seq3 = b"scrap" + bytes([KEY_CTRL_U]) + b"fresh" + bytes([KEY_CTRL_E]) + b"!" + bytes([KEY_ENTER])
        self.assertEqual(feed(seq3), "fresh!")

    def test_backspace_midline_and_edges(self):
        # Backspace at pos 0 is safe no-op; Del at end is safe no-op; mid-line BS deletes left of cursor
        seq = (
            bytes([KEY_BS, KEY_DEL])
            + b"abcde"
            + bytes([KEY_LEFT, KEY_LEFT, KEY_BS, KEY_END, KEY_DEL, KEY_ENTER])
        )
        self.assertEqual(feed(seq), "abde")
        self.assertTrue(chat_log().endswith("abde\n"), repr(chat_log()))

    def test_prompt_history_up_down_draft_and_dedup(self):
        self.assertEqual(feed(b"first prompt\r"), "first prompt")
        self.assertEqual(feed(b"second prompt\r"), "second prompt")
        # Consecutive duplicate should not create a duplicate history entry
        self.assertEqual(feed(b"second prompt\r"), "second prompt")

        # Start typing draft "wip", press Up -> "second prompt", Up -> "first prompt",
        # Down -> "second prompt", Down -> restores "wip", append "2" -> "wip2"
        seq = b"wip" + bytes([KEY_UP, KEY_UP, KEY_DOWN, KEY_DOWN]) + b"2\r"
        self.assertEqual(feed(seq), "wip2")
        self.assertTrue(chat_log().endswith("wip2\n"), repr(chat_log()))

        # Recall "second prompt" via Up x2, edit mid-line, submit
        seq2 = bytes([KEY_UP, KEY_UP, KEY_HOME]) + b"my " + bytes([KEY_ENTER])
        self.assertEqual(feed(seq2), "my second prompt")

    def test_history_ring_wraparound_and_max_len(self):
        # Push 40 distinct prompts (ring holds 32); newest 32 must be reachable cleanly
        for i in range(40):
            self.assertEqual(feed(f"cmd{i}\r".encode()), f"cmd{i}")
        # Pressing Up 40 times clamps at oldest retained entry (cmd8)
        seq = bytes([KEY_UP] * 40 + [KEY_ENTER])
        self.assertEqual(feed(seq), "cmd8")
        # Enforces max_len on mid-line insert
        seq_cap = b"abcd" + bytes([KEY_LEFT, KEY_LEFT]) + b"XYZ" + bytes([KEY_ENTER])
        self.assertEqual(feed(seq_cap, max_len=5), "abXcd")

    def test_scrollback_home_end_preserved_when_scrolled(self):
        # Populate enough lines to scroll back, press PgUp (scrolls), then Home (stays scrolled at top)
        lib.test_wm_push_chat_lines(100)
        seq = bytes([KEY_PGUP, KEY_HOME, KEY_END]) + b"live\r"
        self.assertEqual(feed(seq), "live")
        self.assertEqual(lib.test_wm_get_view_off(), 0)


if __name__ == "__main__":
    unittest.main()
