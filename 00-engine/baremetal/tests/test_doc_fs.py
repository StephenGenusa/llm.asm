"""os/doc_fs.inc: the Markdown notes the model keeps in RAM.

Runs it in this process (build/libdoc_fs_test.so).

    python3 tests/test_doc_fs.py build/libdoc_fs_test.so
"""
import ctypes
import sys
import unittest

LIB = ctypes.CDLL(sys.argv.pop(1))
SLOTS, CAP, META = 16, 8192, 64
LIB.t_doc_find.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_doc_write.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]
LIB.t_doc_err.restype = ctypes.c_char_p
LIB.t_doc_rename.argtypes = [ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]
LIB.t_doc_name_ok.argtypes = [ctypes.c_char_p, ctypes.c_uint]
for f in (LIB.t_doc_meta, LIB.t_doc_text, LIB.t_doc_guard):
    f.argtypes, f.restype = [ctypes.c_uint], ctypes.c_void_p


def write(name, text):
    return LIB.t_doc_write(name, len(name), text, len(text))


def find(name):
    return LIB.t_doc_find(name, len(name))


def doc(slot):
    """(name, text) of a slot as the registry holds it; the byte after the text must be the zero."""
    meta = ctypes.string_at(LIB.t_doc_meta(slot), META)
    name = meta[:32].split(b"\0")[0]
    n = int.from_bytes(meta[32:36], "little")
    text = ctypes.string_at(LIB.t_doc_text(slot), n + 1)
    assert text[-1] == 0 and meta[len(name):32] == bytes(32 - len(name)), (meta, n)
    return name, text[:-1]


def blob(n, seed=0):
    return bytes((i * 31 + seed * 7) % 95 + 32 for i in range(n))


class Docs(unittest.TestCase):
    def setUp(self):
        LIB.t_doc_init()

    def tearDown(self):                 # nothing is ever written past the texts or before them
        self.assertEqual(ctypes.string_at(LIB.t_doc_guard(0), 64), bytes(64))
        self.assertEqual(ctypes.string_at(LIB.t_doc_guard(1), 64), bytes(64))

    def test_what_is_written_is_read_back(self):
        s = write(b"snake", b"# Snake\n\nNext: add a score.\n")
        self.assertEqual(s, 0)
        self.assertEqual(LIB.t_doc_err(), b"")
        self.assertEqual(find(b"snake"), 0)
        self.assertEqual(doc(0), (b"snake", b"# Snake\n\nNext: add a score.\n"))

    def test_any_byte_of_text_is_kept(self):
        text = bytes(range(256)) * 3
        self.assertEqual(write(b"bytes", text), 0)
        self.assertEqual(doc(0), (b"bytes", text))

    def test_a_second_doc_takes_the_next_slot_and_leaves_the_first(self):
        write(b"one", blob(CAP - 1, 1))
        self.assertEqual(write(b"two", blob(CAP - 1, 2)), 1)
        self.assertEqual(doc(0), (b"one", blob(CAP - 1, 1)))
        self.assertEqual(doc(1), (b"two", blob(CAP - 1, 2)))

    def test_writing_again_replaces_it_where_it_is(self):
        write(b"one", blob(5000, 1))
        write(b"two", blob(300, 2))
        self.assertEqual(write(b"one", b"short"), 0)
        self.assertEqual(doc(0), (b"one", b"short"))
        self.assertEqual(doc(1), (b"two", blob(300, 2)))
        self.assertEqual(find(b"two"), 1)

    def test_the_longest_text_and_one_byte_more(self):
        self.assertEqual(write(b"big", blob(CAP - 1)), 0)
        self.assertEqual(write(b"big", blob(CAP, 5)), -1)
        self.assertIn(b"8191", LIB.t_doc_err())
        self.assertEqual(doc(0), (b"big", blob(CAP - 1)))            # what was there stays
        self.assertEqual(write(b"new", blob(CAP, 5)), -1)
        self.assertEqual(find(b"new"), -1)                           # and a refused doc takes no slot

    def test_no_text_is_refused_and_keeps_what_was_there(self):
        write(b"a", b"kept")
        self.assertEqual(write(b"a", b""), -1)
        self.assertIn(b"empty", LIB.t_doc_err())
        self.assertEqual(doc(0), (b"a", b"kept"))
        self.assertEqual(write(b"b", b""), -1)
        self.assertEqual(find(b"b"), -1)

    def test_names(self):
        self.assertEqual(write(b"", b"x"), -1)
        self.assertIn(b"name", LIB.t_doc_err())
        self.assertEqual(LIB.t_doc_write(b"abc", 0, b"x", 1), -1)   # no name, whatever the bytes there are
        self.assertEqual(ctypes.string_at(LIB.t_doc_meta(0), META), bytes(META))    # and no slot is taken
        self.assertEqual(write(b"n" * 31, b"x"), 0)
        self.assertEqual(doc(0)[0], b"n" * 31)
        self.assertEqual(write(b"n" * 32, b"x"), -1)
        self.assertEqual(find(b"n" * 32), -1)
        for bad in (b"a<b", b"a>b", b'a"b', b"a\\b", b"a\nb", b"a\x1fb", b"a\x7fb", b"a\x80b", b"\0", b"a\0b"):
            self.assertEqual(write(bad, b"x"), -1, bad)
            self.assertIn(b"name", LIB.t_doc_err())
        for good in (b"My Notes", b"a.b-c_d!", b" ", b"~", b"snake.md"):
            self.assertGreaterEqual(write(good, b"x"), 0, good)
            self.assertEqual(doc(find(good))[0], good)

    def test_only_the_whole_name_finds_it(self):
        write(b"abc", b"1")
        write(b"ab", b"2")
        self.assertEqual((find(b"abc"), find(b"ab")), (0, 1))
        for other in (b"a", b"abcd", b"ABC", b"abd", b"", b"abc" + b"\0"):
            self.assertEqual(find(other), -1, other)
        self.assertEqual(LIB.t_doc_find(b"abcdef", 3), 0)            # the length says where a name ends

    def test_full(self):
        for i in range(SLOTS):
            self.assertEqual(write(b"doc%d" % i, blob(100 + i, i)), i)
        self.assertEqual(write(b"one more", b"x"), -1)
        self.assertIn(b"16", LIB.t_doc_err())
        self.assertEqual(write(b"doc7", b"still writable"), 7)       # full is no bar to the ones that are there
        for i in range(SLOTS):
            self.assertEqual(doc(i), (b"doc%d" % i, b"still writable" if i == 7 else blob(100 + i, i)))

    def test_a_refusal_after_a_write_is_told_apart(self):
        self.assertEqual(write(b"a", b""), -1)
        self.assertNotEqual(LIB.t_doc_err(), b"")
        self.assertEqual(write(b"a", b"x"), 0)
        self.assertEqual(LIB.t_doc_err(), b"")

    def test_delete_frees_the_slot_and_only_that(self):
        for name in (b"a", b"b", b"c"):
            write(name, name * 100)
        LIB.t_doc_delete(1)
        self.assertEqual((find(b"a"), find(b"b"), find(b"c")), (0, -1, 2))
        self.assertEqual(ctypes.string_at(LIB.t_doc_meta(1), META), bytes(META))
        self.assertEqual((doc(0), doc(2)), ((b"a", b"a" * 100), (b"c", b"c" * 100)))
        self.assertEqual(write(b"new", b"x"), 1)                     # the freed slot is the next one taken
        self.assertEqual(doc(1), (b"new", b"x"))
        LIB.t_doc_delete(9)                                          # a free slot: nothing happens
        self.assertEqual((find(b"a"), find(b"new"), find(b"c")), (0, 1, 2))
        for i in range(3, SLOTS):
            write(b"d%d" % i, b"x")
        self.assertEqual(write(b"full", b"x"), -1)
        LIB.t_doc_delete(SLOTS - 1)                                  # the last slot
        self.assertEqual(write(b"fits", b"y"), SLOTS - 1)

    def test_rename_keeps_the_text_and_the_slot(self):
        write(b"a", b"first")
        write(b"a long name that is 31 chars!!!", b"second")
        write(b"c", b"third")
        LIB.t_doc_rename(1, b"b", 1)                                 # shorter: nothing of the old name is left
        self.assertEqual(doc(1), (b"b", b"second"))
        self.assertEqual((find(b"a"), find(b"b"), find(b"c"), find(b"a long name that is 31 chars!!!")), (0, 1, 2, -1))
        LIB.t_doc_rename(0, b"another name that is 31 chars!!", 31)
        self.assertEqual(doc(0), (b"another name that is 31 chars!!", b"first"))
        self.assertEqual((doc(1), doc(2)), ((b"b", b"second"), (b"c", b"third")))
        LIB.t_doc_rename(2, b"cdefgh", 2)                            # the length says where the name ends
        self.assertEqual(doc(2), (b"cd", b"third"))

    def test_which_names_a_doc_can_have(self):
        for good in (b"a", b"n" * 31, b"My Notes", b" ", b"~", b"a.b-c_d!"):
            self.assertEqual(LIB.t_doc_name_ok(good, len(good)), 1, good)
        for bad in (b"", b"n" * 32, b"a<b", b"a>b", b'a"b', b"a\\b", b"a\nb", b"a\x1fb", b"a\x7fb", b"a\x80b", b"ab\0"):
            self.assertEqual(LIB.t_doc_name_ok(bad, len(bad)), 0, bad)
        self.assertEqual(LIB.t_doc_name_ok(b"ok<", 2), 1)
        self.assertEqual(LIB.t_doc_name_ok(b"ok", 0), 0)

    def test_init_forgets_every_doc(self):
        for i in range(SLOTS):
            write(b"doc%d" % i, b"x")
        LIB.t_doc_init()
        self.assertEqual([find(b"doc%d" % i) for i in range(SLOTS)], [-1] * SLOTS)
        self.assertEqual(write(b"fresh", b"y"), 0)


if __name__ == "__main__":
    unittest.main()
