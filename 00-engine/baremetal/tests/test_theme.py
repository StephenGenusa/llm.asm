"""os/theme.inc: color parser tests (hex, 3-char & 6-char named colors, whitespace, rejects)."""
import ctypes
import sys
import unittest

LIB = ctypes.CDLL(sys.argv.pop(1))
LIB.t_parse_color.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_parse_color.restype = ctypes.c_uint32


def parse(s):
    rgb = LIB.t_parse_color(s, len(s))
    return LIB.t_parse_ok(), rgb


class ThemeTests(unittest.TestCase):
    def setUp(self):
        LIB.t_theme_init()

    def test_hex_colors(self):
        self.assertEqual(parse(b"#ff00aa"), (1, 0xFF00AA))
        self.assertEqual(parse(b"0x123456"), (1, 0x123456))
        self.assertEqual(parse(b"  #0f8  "), (1, 0x00FF88))
        self.assertEqual(parse(b"0Xabc"), (1, 0xAABBCC))
        self.assertEqual(parse(b"deadbe"), (1, 0xDEADBE))

    def test_named_colors_including_3_and_6_char(self):
        # Regression for M1: 3-char ("red") and 6-char ("matrix", "orange", "purple")
        # previously clobbered ecx in .hex3/.hex6 before falling back to .try_names.
        cases = [
            (b"red", 0xFF2A40),
            (b"RED", 0xFF2A40),
            (b"  red  ", 0xFF2A40),
            (b"matrix", 0x020A04),
            (b"orange", 0xFF8800),
            (b"purple", 0xA78BFA),
            (b"cyan", 0x38BDF8),
            (b"green", 0x00FF66),
            (b"neon green", 0x00FF88),
            (b"matrix dark", 0x020A04),
            (b"magenta", 0xFF2A9D),
            (b"white", 0xFFFFFF),
            (b"black", 0x05070B),
        ]
        for name, want in cases:
            self.assertEqual(parse(name), (1, want), name)

    def test_invalid_colors_rejected(self):
        for bad in (b"", b"   ", b"#gggggg", b"0x12", b"nope", b"#red", b"#orange"):
            self.assertEqual(parse(bad)[0], 0, bad)


if __name__ == "__main__":
    unittest.main()
