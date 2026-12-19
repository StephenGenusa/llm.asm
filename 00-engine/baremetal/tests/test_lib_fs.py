"""os/lib_fs.inc: reusable Tiny-C libraries in RAM.

Runs it in this process (build/liblib_fs_test.so).

    python3 tests/test_lib_fs.py build/liblib_fs_test.so
"""
import ctypes
import sys
import unittest

LIB = ctypes.CDLL(sys.argv.pop(1))
SLOTS, CAP, META = 16, 8192, 128

LIB.t_lib_find.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_lib_find.restype = ctypes.c_int
LIB.t_lib_write.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]
LIB.t_lib_write.restype = ctypes.c_int
LIB.t_lib_err.restype = ctypes.c_char_p
LIB.t_lib_name_ok.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_lib_name_ok.restype = ctypes.c_int
LIB.t_lib_delete.argtypes = [ctypes.c_uint]
LIB.t_lib_extract_api.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]
LIB.t_lib_extract_api.restype = ctypes.c_uint
LIB.t_lib_resolve.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
LIB.t_lib_resolve.restype = ctypes.c_void_p

for f in (LIB.t_lib_meta, LIB.t_lib_src, LIB.t_lib_guard):
    f.argtypes, f.restype = [ctypes.c_uint], ctypes.c_void_p


def write(name, src):
    return LIB.t_lib_write(name, len(name), src, len(src))


def find(name):
    return LIB.t_lib_find(name, len(name))


def lib_slot(slot):
    """(name, src, flags, desc) of a slot as the registry holds it."""
    meta = ctypes.string_at(LIB.t_lib_meta(slot), META)
    name = meta[:32].split(b"\0")[0]
    n = int.from_bytes(meta[32:36], "little")
    flags = int.from_bytes(meta[36:40], "little")
    desc = meta[40:120].split(b"\0")[0]
    src = ctypes.string_at(LIB.t_lib_src(slot), n + 1)
    assert src[-1] == 0 and meta[len(name):32] == bytes(32 - len(name)), (meta, n)
    assert meta[40 + len(desc)] == 0, meta[40:120]
    return name, src[:-1], flags, desc


def blob(n, seed=0):
    return bytes((i * 31 + seed * 7) % 95 + 32 for i in range(n))


class Libs(unittest.TestCase):
    def setUp(self):
        LIB.t_lib_init()

    def tearDown(self):
        for idx in range(4):
            self.assertEqual(ctypes.string_at(LIB.t_lib_guard(idx), 64), bytes(64), f"guard {idx}")

    def test_init_clears_all_slots(self):
        for i in range(SLOTS):
            self.assertEqual(write(b"lib%d" % i, b"int f() { return 1; }\n"), i)
        LIB.t_lib_init()
        for i in range(SLOTS):
            self.assertEqual(find(b"lib%d" % i), -1)
            self.assertEqual(ctypes.string_at(LIB.t_lib_meta(i), META), bytes(META))

    def test_name_ok_and_canonicalization(self):
        for good in (b"vec3", b"vec3.h", b"vec3.H", b"math_ext.h", b"a-b_1.2", b"n" * 31, b"n" * 31 + b".h"):
            self.assertEqual(LIB.t_lib_name_ok(good, len(good)), 1, good)
        for bad in (
            b"", b".h", b".H", b"n" * 32, b"n" * 32 + b".h",
            b"a<b", b"a>b", b'a"b', b"a\\b", b"a/b", b"dir/vec3.h",
            b"a\nb", b"a\x1fb", b"a\x7fb", b"a\x80b", b"\0", b"a\0b",
        ):
            self.assertEqual(LIB.t_lib_name_ok(bad, len(bad)), 0, bad)
            self.assertEqual(write(bad, b"int x;"), -1, bad)

        s = write(b"vec3.h", b"int v3() { return 3; }\n")
        self.assertEqual(s, 0)
        self.assertEqual(lib_slot(0)[0], b"vec3")
        self.assertEqual(find(b"vec3"), 0)
        self.assertEqual(find(b"vec3.h"), 0)
        self.assertEqual(find(b"vec3.H"), 0)
        # Writing with canonical name updates same slot
        self.assertEqual(write(b"vec3", b"int v3() { return 4; }\n"), 0)
        self.assertEqual(lib_slot(0)[1], b"int v3() { return 4; }\n")
        self.assertEqual(write(b"vec3.H", b"int v3() { return 5; }\n"), 0)
        self.assertEqual(lib_slot(0)[1], b"int v3() { return 5; }\n")

    def test_write_limits_and_atomic_rejection(self):
        big_ok = blob(CAP - 1, 1)
        self.assertEqual(write(b"big", big_ok), 0)
        self.assertEqual(lib_slot(0)[1], big_ok)
        # Reject > 8191 bytes without corrupting existing slot
        self.assertEqual(write(b"big", blob(CAP, 2)), -1)
        self.assertIn(b"8191", LIB.t_lib_err())
        self.assertEqual(lib_slot(0)[1], big_ok)
        # Reject empty source without corrupting existing slot
        self.assertEqual(write(b"big", b""), -1)
        self.assertEqual(lib_slot(0)[1], big_ok)

        # Fill remaining 15 slots, reject 17th
        for i in range(1, SLOTS):
            self.assertEqual(write(b"l%d" % i, b"int f%d(){return %d;}\n" % (i, i)), i)
        self.assertEqual(write(b"extra", b"int z;"), -1)
        self.assertIn(b"16", LIB.t_lib_err())
        self.assertEqual(find(b"extra"), -1)
        # Updating existing slot still works when full
        self.assertEqual(write(b"l7.h", b"int updated;"), 7)
        self.assertEqual(lib_slot(7)[1], b"int updated;")

    def test_desc_extraction(self):
        src = b"// @desc: 3D fixed-point vector helpers\n#define SCALE 256\nint dot(int a, int b) { return a*b; }\n"
        self.assertEqual(write(b"vec3", src), 0)
        self.assertEqual(lib_slot(0)[3], b"3D fixed-point vector helpers")

        # Leading blank line + comment before @desc
        src2 = b"\n// vec2 header\n  //  @desc:   2D math utils   \r\nint x;\n"
        self.assertEqual(write(b"vec2", src2), 1)
        self.assertEqual(lib_slot(1)[3], b"2D math utils")

        # Truncated cleanly to 79 chars + NUL
        long_desc = b"A" * 120
        src3 = b"// @desc: " + long_desc + b"\nint y;\n"
        self.assertEqual(write(b"longd", src3), 2)
        self.assertEqual(lib_slot(2)[3], b"A" * 79)

        # No @desc -> empty string (and overwrites previous desc on update)
        self.assertEqual(write(b"vec3", b"int plain() { return 1; }\n"), 0)
        self.assertEqual(lib_slot(0)[3], b"")

        # @desc inside code after non-comment line is ignored
        src4 = b"int a = 1;\n// @desc: should be ignored\n"
        self.assertEqual(write(b"late", src4), 3)
        self.assertEqual(lib_slot(3)[3], b"")

    def test_extract_api(self):
        src = (
            b"// @desc: Geometry helpers\n"
            b"#define GEO_SCALE 256\n"
            b"#define GEO_HALF (GEO_SCALE / 2)\n"
            b"int hidden_global = 42;\n"
            b"int clamp_val(int v, int lo, int hi) {\n"
            b"    int t = v;\n"
            b"    if (t < lo) return lo;\n"
            b"    return t;\n"
            b"}\n"
            b"void draw_btn(int x, int y, char *label)\n"
            b"{\n"
            b"    rect(x, y, 80, 24, 0x112233);\n"
            b"}\n"
            b"int inline_add(int a, int b) { return a + b; }\n"
            b"int proto_only(int x);\n"
        )
        buf = ctypes.create_string_buffer(1024)
        n = LIB.t_lib_extract_api(src, len(src), buf, 1024)
        out = buf.raw[:n]
        self.assertEqual(buf.raw[n], 0)
        self.assertIn(b"// @desc: Geometry helpers", out)
        self.assertIn(b"#define GEO_SCALE 256", out)
        self.assertIn(b"#define GEO_HALF (GEO_SCALE / 2)", out)
        self.assertIn(b"int clamp_val(int v, int lo, int hi)", out)
        self.assertIn(b"void draw_btn(int x, int y, char *label)", out)
        self.assertIn(b"int inline_add(int a, int b)", out)
        self.assertIn(b"int proto_only(int x);", out)
        self.assertNotIn(b"hidden_global", out)
        self.assertNotIn(b"rect(x, y", out)
        self.assertNotIn(b"return a + b", out)

        # Bounded output buffer
        small = ctypes.create_string_buffer(32)
        n2 = LIB.t_lib_extract_api(src, len(src), small, 32)
        self.assertLessEqual(n2, 31)
        self.assertEqual(small.raw[n2], 0)

    def test_delete_and_resolve_include(self):
        write(b"a.h", b"int fa() { return 1; }\n")
        write(b"b.h", b"int fb() { return 2; }\n")
        out_len = ctypes.c_uint(0)
        out_slot = ctypes.c_uint(99)
        ptr = LIB.t_lib_resolve(b"b.h", 3, ctypes.byref(out_len), ctypes.byref(out_slot))
        self.assertTrue(ptr)
        self.assertEqual(out_slot.value, 1)
        self.assertEqual(ctypes.string_at(ptr, out_len.value), b"int fb() { return 2; }\n")

        LIB.t_lib_delete(1)
        self.assertEqual(find(b"b"), -1)
        self.assertEqual(find(b"a"), 0)
        ptr2 = LIB.t_lib_resolve(b"b.h", 3, ctypes.byref(out_len), ctypes.byref(out_slot))
        self.assertFalse(ptr2)
        self.assertEqual(out_len.value, 0)
        # Reuses freed slot
        self.assertEqual(write(b"c", b"int fc() { return 3; }\n"), 1)


if __name__ == "__main__":
    unittest.main()
