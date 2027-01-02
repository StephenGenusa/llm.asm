"""drivers/nvidia_ga10x/q35_menu.inc: bare-metal UEFI boot menu tests (up to 31 models)."""
import ctypes
import struct
import sys
import unittest

LIB = ctypes.CDLL(sys.argv.pop(1))
LIB.t_menu_reset.argtypes = []
LIB.t_menu_set_sb.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_menu_push_key.argtypes = [ctypes.c_uint, ctypes.c_uint]
LIB.t_menu_run.argtypes = []
LIB.t_menu_run.restype = ctypes.c_int64
LIB.t_menu_out_ptr.restype = ctypes.c_void_p
LIB.t_menu_out_len.restype = ctypes.c_uint
LIB.t_menu_stalls.restype = ctypes.c_uint


def make_sb(names, claimed_count=None):
    sb = bytearray(4096)
    struct.pack_into("<8sQQQQ", sb, 0, b"ASMLGGUF", 1000, 0x10000, 0, 0)
    if names is not None:
        cnt = len(names) if claimed_count is None else claimed_count
        struct.pack_into("<8sI", sb, 64, b"ASMLMENU", cnt)
        for i, name in enumerate(names[:31]):
            label = name.encode("ascii")[:95]
            struct.pack_into(
                "<QQQQ96s", sb, 128 + i * 128,
                (i + 1) * 1000, 0x10000 + i * 0x10000, 0, 0, label,
            )
    return bytes(sb)


def run_menu(names, keys=(), claimed_count=None):
    LIB.t_menu_reset()
    sb = make_sb(names, claimed_count=claimed_count)
    LIB.t_menu_set_sb(sb, len(sb))
    for k in keys:
        if isinstance(k, tuple):
            scan, uni = k
        elif isinstance(k, str):
            scan, uni = 0, ord(k)
        else:
            scan, uni = 0, int(k)
        LIB.t_menu_push_key(scan, uni)
    off = LIB.t_menu_run()
    out_len = LIB.t_menu_out_len()
    out = ctypes.string_at(LIB.t_menu_out_ptr(), out_len).decode("ascii", "replace")
    stalls = LIB.t_menu_stalls()
    return off, out, stalls


class BootMenuTests(unittest.TestCase):
    def test_single_or_legacy_media_skips_menu(self):
        off, out, stalls = run_menu(None)
        self.assertEqual(off, 8)
        self.assertEqual(out, "")
        self.assertEqual(stalls, 0)

        off, out, stalls = run_menu(["OnlyModel"])
        self.assertEqual(off, 8)
        self.assertEqual(out, "")

    def test_small_menu_digits_and_timeout(self):
        names = [f"Model-{i}" for i in range(1, 6)]
        off, out, _ = run_menu(names, keys=["3"])
        self.assertEqual(off, 128 + 2 * 128)
        self.assertIn(" 1. Model-1\r\n", out)
        self.assertIn(" 5. Model-5\r\n", out)
        self.assertIn("Press 1-5 to choose.", out)
        self.assertIn("Starting Model-3\r\n", out)

        # Enter selects entry 0
        off, out, _ = run_menu(names, keys=["\r"])
        self.assertEqual(off, 128)
        self.assertIn("Starting Model-1\r\n", out)

        # Timeout (no keys) selects entry 0 after 200 x 50ms polls
        off, out, stalls = run_menu(names, keys=[])
        self.assertEqual(off, 128)
        self.assertEqual(stalls, 200)

        # Out-of-range digit pauses countdown, then valid digit chooses
        off, _, stalls = run_menu(names, keys=["9", "2"])
        self.assertEqual(off, 128 + 1 * 128)
        self.assertGreaterEqual(stalls, 1)

    def test_ten_to_fourteen_models_single_column_with_letters(self):
        names = [f"Model-{i:02d}" for i in range(1, 15)]  # 14 models -> 1..9, a..e
        # Lowercase 'a' -> index 9 (10th model)
        off, out, _ = run_menu(names, keys=["a"])
        self.assertEqual(off, 128 + 9 * 128)
        self.assertIn(" 9. Model-09\r\n", out)
        self.assertIn(" a. Model-10\r\n", out)
        self.assertIn(" e. Model-14\r\n", out)
        self.assertIn("Press 1-9 or a-e to choose.", out)
        self.assertIn("Starting Model-10\r\n", out)

        # Uppercase 'E' -> index 13 (14th model)
        off, out, _ = run_menu(names, keys=["E"])
        self.assertEqual(off, 128 + 13 * 128)
        self.assertIn("Starting Model-14\r\n", out)

        # '0' is NOT a valid selection (pauses countdown); 'f' is out of range (14 models -> max 'e')
        off, _, _ = run_menu(names, keys=["0", "f", "F", " ", (0x17, 0), "c"])
        self.assertEqual(off, 128 + 11 * 128)

        # Exactly 10 models -> prompt shows "a" cleanly (Press 1-9 or a to choose. or Press 1-9 or a-a)
        off, out, _ = run_menu(names[:10], keys=["a"])
        self.assertEqual(off, 128 + 9 * 128)
        self.assertIn("Starting Model-10\r\n", out)

    def test_fifteen_to_thirty_one_models_two_column_compact_layout(self):
        # 31 models with some long (>40 char) names -> must fit in <= 16 rows and < 80 cols/line
        names = [
            f"VeryLongModelNameFamily-Quantization-Variant-{i:02d}-ExtraSuffix"
            if i % 3 == 0 else f"Short-{i:02d}"
            for i in range(1, 32)
        ]
        # Pick 31st model with 'v' and 'V'
        for key in ("v", "V"):
            off, out, _ = run_menu(names, keys=[key])
            self.assertEqual(off, 128 + 30 * 128, key)
            self.assertIn(f"Starting {names[30]}\r\n", out)

        # Verify 2-column layout geometry on 80x25 UEFI console
        self.assertIn("Press 1-9 or a-v to choose.", out)
        lines = out.split("\r\n")
        # Extract menu rows between header and prompt
        hdr_idx = lines.index("Models on this drive:")
        ask_idx = next(i for i, ln in enumerate(lines) if ln.startswith("Press "))
        menu_rows = lines[hdr_idx + 1:ask_idx]
        self.assertEqual(len(menu_rows), 16, f"Expected 16 rows for 31 models, got {len(menu_rows)}:\n" + "\n".join(menu_rows))
        for ln in menu_rows:
            self.assertLess(len(ln), 80, f"Menu row exceeds 79 cols ({len(ln)}): {ln!r}")
        # Row 0 has '1.' on left and 'h.' (index 16 = 9 + 7 -> 'h') on right
        self.assertTrue(menu_rows[0].startswith(" 1. "), menu_rows[0])
        self.assertIn(" h. ", menu_rows[0])
        # Last row (row 15) has 'g.' (index 15 = 9 + 6 -> 'g') on left and nothing on right
        self.assertTrue(menu_rows[15].startswith(" g. "), menu_rows[15])
        # Long names truncated cleanly with '~'
        self.assertIn("~", menu_rows[2])

        # Also test 15 models (first two-column count: 8 rows, left 1..8, right 9, a..f)
        off15, out15, _ = run_menu(names[:15], keys=["f"])
        self.assertEqual(off15, 128 + 14 * 128)
        lines15 = out15.split("\r\n")
        hdr15 = lines15.index("Models on this drive:")
        ask15 = next(i for i, ln in enumerate(lines15) if ln.startswith("Press "))
        self.assertEqual(len(lines15[hdr15 + 1:ask15]), 8)

    def test_corrupted_count_above_31_clamped_safely(self):
        names = [f"Safe-{i:02d}" for i in range(1, 32)]
        # Claim 99 entries in superblock -> must clamp to 31 ('v'), reject 'w'
        off, out, _ = run_menu(names, keys=["w", "z", "v"], claimed_count=99)
        self.assertEqual(off, 128 + 30 * 128)
        self.assertIn("Press 1-9 or a-v to choose.", out)
        self.assertIn("Starting Safe-31\r\n", out)


if __name__ == "__main__":
    unittest.main()
