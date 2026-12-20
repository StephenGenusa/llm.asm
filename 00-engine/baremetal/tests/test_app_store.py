"""os/app_store.inc: apps saved on the boot partition and loaded again.

Runs it in this process (build/libapp_store_test.so) over the real FAT driver
and volumes that mkfs.fat made, with a stand-in for the app registry. mtools
and fsck.fat read what it saved; it loads what they put there.

    python3 tests/test_app_store.py build/libapp_store_test.so
"""
import ctypes
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_fat as T                    # the disk, the volumes, mtools and fsck.fat (takes the library from argv)

T.WORK = T.Path("build/app_store_test")  # its own files: the two can run at the same time
T.WORK.mkdir(parents=True, exist_ok=True)

LIB = T.LIB
OK, E_IO, E_NOFS, E_CORRUPT, E_NOTFOUND, E_FULL, E_NAME, E_BIG, E_TYPE, E_DIRFULL, E_WP, E_NOTMOUNTED = range(12)
E_CLASH, E_LANG, E_COMPILE, E_UNSAVED, E_EXISTS = 20, 21, 22, 23, 24
C, WEB, ASM, DOC, HLIB = 1, 2, 3, 4, 5  # DOC: doc file, HLIB: .H library file
DOC_CAP = 8192
LIB_CAP = 8192
READY, ERROR = 1, 2
SRC_CAP, SLOTS = 16384, 16

LIB.t_as_put.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
LIB.t_as_meta.argtypes = [ctypes.c_uint]
LIB.t_as_meta.restype = ctypes.c_void_p
LIB.t_as_src.argtypes = [ctypes.c_uint]
LIB.t_as_src.restype = ctypes.c_void_p
LIB.t_as_fname.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_char_p]
LIB.t_as_save.argtypes = [ctypes.c_uint]
LIB.t_as_save_all.argtypes = [ctypes.POINTER(ctypes.c_uint)] * 2
LIB.t_as_load.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint]
LIB.t_as_load_all.argtypes = [ctypes.POINTER(ctypes.c_uint)] * 2
LIB.t_ds_put.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]
for f in (LIB.t_ds_meta, LIB.t_ds_text):
    f.argtypes, f.restype = [ctypes.c_uint], ctypes.c_void_p
LIB.t_as_save_doc.argtypes = [ctypes.c_uint]
LIB.t_as_load_doc.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_ls_put.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]
for f in (LIB.t_ls_meta, LIB.t_ls_src):
    f.argtypes, f.restype = [ctypes.c_uint], ctypes.c_void_p
LIB.t_as_save_lib.argtypes = [ctypes.c_uint]
LIB.t_as_load_lib.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_as_unload_lib.argtypes = [ctypes.c_char_p, ctypes.c_uint]
LIB.t_as_delete_lib.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
LIB.t_as_nlibs.restype = ctypes.c_uint
LIB.t_as_delete.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
DEL_C, DEL_WEB, DEL_DOC = 1, 2, 4       # app_store_delete: the files it removed
LIB.t_as_scan_out.argtypes, LIB.t_as_scan_out.restype = [ctypes.c_uint], ctypes.c_void_p
LIB.t_as_unload.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
LIB.t_as_rename.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
NOT_SAVED, SAVED, CHANGED = 0, 1, 2     # app_store_scan: an app or doc in RAM against the drive
ONLY_MAX, ONLY_SZ = 24, 34
LIB.t_as_text.argtypes = [ctypes.c_int]
LIB.t_as_text.restype = ctypes.c_char_p
LIB.t_as_ext.argtypes = [ctypes.c_char_p]


def fnv16(name):
    h = 0x811C9DC5
    for b in name:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return (h ^ h >> 16) & 0xFFFF


def file_of(name, lang=C):
    """The file an app is saved in, worked out here."""
    name = name.encode() if isinstance(name, str) else name
    ext = {C: "C", WEB: "HTM", DOC: "MD", HLIB: "H"}[lang]
    if len(name) <= 8 and all(chr(b) in "abcdefghijklmnopqrstuvwxyz0123456789_-" for b in name):
        return f"{name.decode().upper()}.{ext}"
    four = "".join(chr(b).upper() if chr(b).isascii() and chr(b).isalnum() else "_" for b in name[:4]).ljust(4, "_")
    return f"{four}{fnv16(name):04X}.{ext}"


def header(name, lang=C):
    name = name.encode() if isinstance(name, str) else name
    if lang == DOC:
        return b"<!-- llm.asm doc: " + name + b" -->\n"
    if lang == HLIB:
        return b"// llm.asm lib: " + name + b"\n"
    return b"// llm.asm app: " + name + b"\n" if lang == C else b"<!-- llm.asm app: " + name + b" -->\n"


def fname(name, lang=C, length=None):
    name = name.encode() if isinstance(name, str) else name
    out = ctypes.create_string_buffer(13)
    rc = LIB.t_as_fname(name, len(name) if length is None else length, lang, out)
    return rc, out.value.decode()


def put(name, src, lang=C, open_=0):
    name = name.encode() if isinstance(name, str) else name
    return LIB.t_as_put(name, len(name), src, len(src), lang, open_)


def apps():
    """The registry: {name: (language, status, source, open)}."""
    out = {}
    for slot in range(SLOTS):
        meta = ctypes.string_at(LIB.t_as_meta(slot), 256)
        lang, status, length = struct.unpack_from("<III", meta, 32)
        if lang:
            out[meta[:32].split(b"\0")[0].decode("latin-1")] = (
                lang, status, ctypes.string_at(LIB.t_as_src(slot), length), struct.unpack_from("<I", meta, 240)[0])
    return out


def slot_of(name):
    for slot in range(SLOTS):
        if ctypes.string_at(LIB.t_as_meta(slot), 32).split(b"\0")[0] == name.encode():
            return slot
    raise KeyError(name)


def dput(name, text):
    name = name.encode() if isinstance(name, str) else name
    return LIB.t_ds_put(name, len(name), text, len(text))


def docs():
    """The docs in RAM: {name: text}."""
    out = {}
    for slot in range(SLOTS):
        meta = ctypes.string_at(LIB.t_ds_meta(slot), 64)
        if meta[0]:
            out[meta[:32].split(b"\0")[0].decode("latin-1")] = ctypes.string_at(LIB.t_ds_text(slot), struct.unpack_from("<I", meta, 32)[0])
    return out


def dslot(name):
    for slot in range(SLOTS):
        if ctypes.string_at(LIB.t_ds_meta(slot), 32).split(b"\0")[0] == name.encode():
            return slot
    raise KeyError(name)


def dload(name):
    return LIB.t_as_load_doc(name.encode(), len(name))


def lput(name, src):
    name = name.encode() if isinstance(name, str) else name
    return LIB.t_ls_put(name, len(name), src, len(src))


def libs():
    """The libraries in RAM: {name: src}."""
    out = {}
    for slot in range(SLOTS):
        meta = ctypes.string_at(LIB.t_ls_meta(slot), 128)
        if meta[0]:
            out[meta[:32].split(b"\0")[0].decode("latin-1")] = ctypes.string_at(
                LIB.t_ls_src(slot), struct.unpack_from("<I", meta, 32)[0]
            )
    return out


def lslot(name):
    for slot in range(SLOTS):
        if ctypes.string_at(LIB.t_ls_meta(slot), 32).split(b"\0")[0] == name.encode():
            return slot
    raise KeyError(name)


def lload(name):
    name = name.encode() if isinstance(name, str) else name
    return LIB.t_as_load_lib(name, len(name))


def lunload(name):
    name = name.encode() if isinstance(name, str) else name
    return LIB.t_as_unload_lib(name, len(name))


def ldelete(name):
    name = name.encode() if isinstance(name, str) else name
    rem = ctypes.c_uint(99)
    return LIB.t_as_delete_lib(name, len(name), ctypes.byref(rem)), rem.value


def scan_libs():
    code = LIB.t_as_scan()
    st_lib = ctypes.string_at(LIB.t_as_scan_out(4), SLOTS)
    n = struct.unpack("<I", ctypes.string_at(LIB.t_as_scan_out(2), 4))[0]
    raw = ctypes.string_at(LIB.t_as_scan_out(3), ONLY_MAX * ONLY_SZ)
    only = [(raw[i * ONLY_SZ], raw[i * ONLY_SZ + 2:i * ONLY_SZ + 2 + raw[i * ONLY_SZ + 1]].decode("latin-1")) for i in range(n)]
    ll = {}
    for slot in range(SLOTS):
        name = ctypes.string_at(LIB.t_ls_meta(slot), 32).split(b"\0")[0]
        if name:
            ll[name.decode("latin-1")] = st_lib[slot]
        else:
            assert st_lib[slot] == 0, slot
    return code, ll, sorted(only)


def delete(name):
    """(code, the kinds of file removed)"""
    name = name.encode() if isinstance(name, str) else name
    kinds = ctypes.c_uint(99)
    return LIB.t_as_delete(name, len(name), ctypes.byref(kinds)), kinds.value


def scan():
    """(code, {app: state}, {doc: state}, [(kind, name) of files that are not in RAM])"""
    code = LIB.t_as_scan()
    st_app, st_doc = ctypes.string_at(LIB.t_as_scan_out(0), SLOTS), ctypes.string_at(LIB.t_as_scan_out(1), SLOTS)
    n = struct.unpack("<I", ctypes.string_at(LIB.t_as_scan_out(2), 4))[0]
    raw = ctypes.string_at(LIB.t_as_scan_out(3), ONLY_MAX * ONLY_SZ)
    only = [(raw[i * ONLY_SZ], raw[i * ONLY_SZ + 2:i * ONLY_SZ + 2 + raw[i * ONLY_SZ + 1]].decode("latin-1")) for i in range(n)]
    a, dd = {}, {}
    for slot in range(SLOTS):
        meta = ctypes.string_at(LIB.t_as_meta(slot), 36)
        if struct.unpack_from("<I", meta, 32)[0]:
            a[meta[:32].split(b"\0")[0].decode("latin-1")] = st_app[slot]
        else:
            assert st_app[slot] == 0, slot
        name = ctypes.string_at(LIB.t_ds_meta(slot), 32).split(b"\0")[0]
        if name:
            dd[name.decode("latin-1")] = st_doc[slot]
        else:
            assert st_doc[slot] == 0, slot
    return code, a, dd, sorted(only)


def unload(name):
    """(code, what left RAM: 1 the app, 2 the doc)"""
    what = ctypes.c_uint(99)
    return LIB.t_as_unload(name.encode(), len(name), ctypes.byref(what)), what.value


def rename(old, new):
    """(code, what was renamed: 1 the app, 2 the doc)"""
    old = old.encode() if isinstance(old, str) else old
    new = new.encode() if isinstance(new, str) else new
    what = ctypes.c_uint(99)
    return LIB.t_as_rename(old, len(old), new, len(new), ctypes.byref(what)), what.value


def save_all3():
    """(apps saved, docs saved, apps and docs not saved)"""
    failed, ndocs = ctypes.c_uint(99), ctypes.c_uint(99)
    return LIB.t_as_save_all(ctypes.byref(failed), ctypes.byref(ndocs)), ndocs.value, failed.value


def load_all3():
    failed, ndocs = ctypes.c_uint(99), ctypes.c_uint(99)
    return LIB.t_as_load_all(ctypes.byref(failed), ctypes.byref(ndocs)), ndocs.value, failed.value


def save_all():
    apps_, ndocs, failed = save_all3()
    assert ndocs == 0, ndocs
    return apps_, failed


def load_all():
    apps_, ndocs, failed = load_all3()
    assert ndocs == 0, ndocs
    return apps_, failed


def load(name, open_=0):
    return LIB.t_as_load(name.encode(), len(name), open_)


class Case(T.Case):
    def setUp(self):
        LIB.t_as_reset()

    def reboot(self, d):
        """The registry is empty again, and the volume is as the disk left it."""
        LIB.t_as_reset()
        return self.disk(d.vol())


class FileNames(Case):
    def test_table(self):
        for name, lang, want in (
            ("calc", C, "CALC.C"), ("calc", WEB, "CALC.HTM"), ("a", C, "A.C"), ("snake_42", C, "SNAKE_42.C"),
            ("my-app", WEB, "MY-APP.HTM"), ("12345678", C, "12345678.C"),
            ("123456789", C, None), ("Calc", C, None), ("snake_game", C, None), ("my app", C, None),
            ("a.b", C, None), ("x~1", C, None), ("ab", WEB, "AB.HTM"), ("A", C, None), ("!", C, None),
            ("a" * 31, C, None), ("a:b@c", C, None), ("a[b`c", C, None), ("9/z{", WEB, None), ("Zz09", C, None),
        ):
            with self.subTest(name=name):
                want = want or file_of(name, lang)
                self.assertEqual(fname(name, lang), (OK, want))
                self.assertEqual(file_of(name, lang), want)
                base, ext = want.split(".")
                self.assertTrue(1 <= len(base) <= 8 and base.replace("_", "").replace("-", "").isalnum() and base == base.upper(), want)
        self.assertEqual(fname("Calc")[1], f"CALC{fnv16(b'Calc'):04X}.C")
        self.assertEqual(fname("my app")[1], f"MY_A{fnv16(b'my app'):04X}.C")
        self.assertEqual(fname("!")[1], f"____{fnv16(b'!'):04X}.C")
        self.assertEqual(fname("a:b@c")[1], f"A_B_{fnv16(b'a:b@c'):04X}.C")
        self.assertEqual(fname("a[b`c")[1], f"A_B_{fnv16(b'a[b`c'):04X}.C")
        self.assertEqual(fname("9/z{", WEB)[1], f"9_Z_{fnv16(b'9/z{'):04X}.HTM")
        self.assertEqual(fname("Zz09")[1], f"ZZ09{fnv16(b'Zz09'):04X}.C")
        self.assertEqual(fname(b"Azzz", length=1), (OK, f"A___{fnv16(b'A'):04X}.C"))   # the length counts, not what follows
        self.assertEqual(fname(b"abc", length=0)[0], E_NAME)

    def test_which_files_are_apps(self):
        for file, lang in (("A.C", C), ("ABCDEFGH.C", C), ("A.HTM", WEB), ("ABCDEFGH.HTM", WEB), ("A.H", HLIB), ("A.CC", 0),
                           ("A.CPP", 0), ("A.HT", 0), ("A.HTX", 0), ("A.XTM", 0), ("A.HXM", 0), ("A.TXT", 0), ("C", 0),
                           ("HTM", 0), ("ABCDEFGH", 0), ("A.D", 0), ("A.B", 0), ("C.TXT", 0), ("HTM.BIN", 0),
                           ("A.MD", DOC), ("ABCDEFGH.MD", DOC), ("A.M", 0), ("A.MDX", 0), ("A.MC", 0), ("A.XD", 0), ("MD", 0), ("MD.TXT", 0)):
            with self.subTest(file=file):
                self.assertEqual(LIB.t_as_ext(file.encode()), lang)

    def test_names_that_cannot_be_saved(self):
        for bad in (b"", b"a" * 32, b"a\nb", b"a\x00b", b"tab\there", b"\x7f", b"caf\xc3\xa9", b"a<b", b"a>b", b"\x1f"):
            with self.subTest(name=bad):
                self.assertEqual(fname(bad)[0], E_NAME)
        self.assertEqual(fname("calc", ASM)[0], E_LANG)
        self.assertEqual(fname("calc", 0)[0], E_LANG)

    def test_different_names_different_files(self):
        names = ["calc", "Calc", "CALC", "calc ", "calc2", "calculator", "calculator2", "calc.c", "cal", "c", "calc_", "calc-"]
        files = {fname(n)[1] for n in names}
        self.assertEqual(len(files), len(names), sorted(files))


class SaveAndLoad(Case):
    APPS = {
        "calc": (C, b"int main(){return 0;}\n"),
        "page": (WEB, b"<!DOCTYPE html><html><body>hi</body></html>"),
        "Snake Game 2": (C, b"void on_draw(){clear(0);}\n"),
        "a much longer name, 31 chars!!!": (WEB, b"<p>x</p>"),
        "empty": (C, b""),
        "big": (C, T.blob(SRC_CAP - 2).replace(b"#", b"*")),      # the largest the registry takes
        "tricky": (C, b"// llm.asm app: other\nint x;\n"),      # its own first line looks like ours
        "trickyw": (WEB, b"<!-- llm.asm app: other -->\n<p>"),
        "nolf": (C, b"int x;"),
        "crlf": (C, b"int x;\r\nint y;\r\n"),
    }

    def fill(self):
        for name, (lang, src) in self.APPS.items():
            self.assertGreaterEqual(put(name, src, lang), 0, name)

    def test_saved_files_are_the_source_under_one_line(self):
        for label, make in (("FAT16", T.F16), ("FAT32 as the USB image has it", T.ESP)):
            LIB.t_as_reset()
            d = self.disk(make())
            self.fill()
            self.assertEqual(save_all(), (len(self.APPS), 0))
            img = self.clean(d)
            with self.subTest(volume=label):
                self.assertEqual(img.names("LLMASM"), sorted(file_of(n, lang) for n, (lang, _) in self.APPS.items()))
                for name, (lang, src) in self.APPS.items():
                    self.assertEqual(img.get("LLMASM/" + file_of(name, lang)), header(name, lang) + src, name)

    def test_after_a_reboot_the_apps_are_back(self):
        for label, make in (("FAT16", T.F16), ("FAT32", T.F32)):
            LIB.t_as_reset()
            d = self.disk(make())
            self.fill()
            self.assertEqual(save_all(), (len(self.APPS), 0))
            d = self.reboot(d)
            self.assertEqual(apps(), {})
            writes = LIB.t_get(T.S_WCALLS)
            with self.subTest(volume=label):
                self.assertEqual(load_all(), (len(self.APPS), 0))
                self.assertEqual(apps(), {n: (lang, READY, src, 0) for n, (lang, src) in self.APPS.items()})
                self.assertEqual(LIB.t_get(T.S_WCALLS), writes)     # loading writes nothing
                self.assertEqual(d.read("CALC.C"), (E_NOTFOUND, 0))  # and is back in the root when done

    def test_saving_again_replaces(self):
        d = self.disk(T.F16())
        put("calc", b"int v1;")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        put("calc", b"int version_two;")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        img = self.clean(d)
        self.assertEqual(img.names("LLMASM"), ["CALC.C"])
        self.assertEqual(img.get("LLMASM/CALC.C"), header("calc") + b"int version_two;")
        put("calc", b"<p>now a page</p>", WEB)                  # another language: another file
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.C", "CALC.HTM"])

    def test_load_one_brings_the_saved_version_back(self):
        d = self.disk(T.F16())
        put("calc", b"int saved;")
        put("page", b"<p>saved</p>", WEB)
        self.assertEqual(save_all(), (2, 0))
        put("calc", b"int changed_in_ram;")
        put("page", b"<p>changed</p>", WEB)
        self.assertEqual(load("calc", open_=1), OK)
        self.assertEqual(d.read("CALC.C"), (E_NOTFOUND, 0))     # back in the root
        self.assertEqual(apps()["calc"], (C, READY, b"int saved;", 1))
        self.assertEqual(apps()["page"], (WEB, READY, b"<p>changed</p>", 0))
        self.assertEqual(load("page"), OK)
        self.assertEqual(apps()["page"], (WEB, READY, b"<p>saved</p>", 0))
        self.assertEqual(load("none"), E_NOTFOUND)
        self.assertEqual(load("a\nb"), E_NAME)
        self.assertEqual(d.read("CALC.C"), (E_NOTFOUND, 0))     # back in the root

    def test_nothing_saved_yet(self):
        d = self.disk(T.Img(T.ESP()).put(b"x", "A.C").bytes())
        before = d.vol()
        self.assertEqual(load_all(), (0, 0))
        self.assertEqual(load("calc"), E_NOTFOUND)
        self.assertEqual(apps(), {})
        self.assertEqual(d.vol(), before)                       # booting makes no directory
        self.assertEqual(LIB.t_get(T.S_WCALLS), 0)

    def test_the_untouched_built_in_app_is_not_saved_with_the_rest(self):
        d = self.disk(T.F16())
        put("sysmon", b"int builtin;")
        put("calc", b"int a;")
        self.assertEqual(save_all(), (1, 0))
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.C"])
        put("sysmon", b"int changed;")                          # changed: it is the user's now
        self.assertEqual(save_all(), (2, 0))
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.C", "SYSMON.C"])
        put("sysmon", b"int builtin;")
        put("other", b"int builtin;")                           # the same source under another name is not it
        self.assertEqual(LIB.t_as_save(slot_of("sysmon")), OK)  # and asked for by name, it is saved
        self.assertEqual(save_all(), (2, 0))
        self.assertEqual(self.clean(d).get("LLMASM/SYSMON.C"), header("sysmon") + b"int builtin;")

    def test_save_an_empty_slot(self):
        self.disk(T.F16())
        self.assertEqual(LIB.t_as_save(3), E_NOTFOUND)
        self.assertEqual(save_all(), (0, 0))


class FilesFromElsewhere(Case):
    def volume(self, files, make=T.F16):
        img = T.Img(make())
        img.run("mmd", "::/LLMASM")
        for name, data in files.items():
            img.put(data, "LLMASM/" + name)
        return img

    def test_a_file_put_there_by_hand_is_an_app(self):
        img = self.volume({"HELLO.C": b"int main(){}\n", "PAGE.HTM": b"<p>hi</p>", "My Program.c": b"int p;\n",
                           "NOTES.TXT": b"not an app", "DATA.BIN": b"\x00\x01", "NOEXT": b"x", "X.CPP": b"x", "C": b"x", "HTM": b"x",
                           "X.CC": b"x", "X.H": b"x", "X.HT": b"x"})
        img.run("mmd", "::/LLMASM/SUB.C")                       # a directory, whatever its name
        self.disk(img.bytes())
        self.assertEqual(load_all(), (3, 0))
        self.assertEqual(apps(), {"hello": (C, READY, b"int main(){}\n", 0), "page": (WEB, READY, b"<p>hi</p>", 0),
                                  "myprog~1": (C, READY, b"int p;\n", 0)})

    def test_edited_on_a_pc_keeps_its_name(self):
        d = self.disk(T.F16())
        put("Snake Game 2", b"int old;")
        self.assertEqual(save_all(), (1, 0))
        img = d.img()
        file = "LLMASM/" + file_of("Snake Game 2")
        img.put(img.get(file).replace(b"int old;", b"int edited_elsewhere;\n"), file)
        self.reboot(Case.disk(self, img.bytes()))
        self.assertEqual(load_all(), (1, 0))
        self.assertEqual(apps(), {"Snake Game 2": (C, READY, b"int edited_elsewhere;\n", 0)})

    def test_crlf_headers_keep_identity(self):
        d = self.disk(T.F16())
        put("Self Test", b"int a;\n", C)
        put("Web Dash", b"<p>hi</p>\n", WEB)
        self.assertEqual(save_all(), (2, 0))
        img = d.img()
        for name, lang in (("Self Test", C), ("Web Dash", WEB)):
            p = "LLMASM/" + file_of(name, lang)
            img.put(img.get(p).replace(b"\n", b"\r\n"), p)
        d = self.reboot(Case.disk(self, img.bytes()))
        self.assertEqual(load_all(), (2, 0))
        self.assertEqual(apps()["Self Test"], (C, READY, b"int a;\r\n", 0))
        self.assertEqual(apps()["Web Dash"], (WEB, READY, b"<p>hi</p>\r\n", 0))
        self.assertEqual(load("Self Test"), OK)
        self.assertEqual(load("Web Dash"), OK)
        self.assertEqual(LIB.t_as_save(slot_of("Self Test")), OK)
        self.assertEqual(LIB.t_as_save(slot_of("Web Dash")), OK)

    def test_first_lines_that_are_not_ours(self):
        for first, why in ((b"// llm.asm app: \n", "no name"), (b"// llm.asm app: " + b"n" * 32 + b"\n", "name too long"),
                           (b"// llm.asm app: no line end", "no line end"), (b"// llm.asm app: a\tb\n", "control character"),
                           (b"//llm.asm app: x\n", "not the words"), (b"// llm.asm APP: x\n", "not the words, by one letter"),
                           (b"// llm.asm app: caf\xc3\xa9\n", "not ASCII"), (b"// llm.asm app: x", "ends in the name"),
                           (b"// llm", "ends in the words"), (b"<!-- llm.asm app: x -->\n", "the other language's")):
            with self.subTest(why=why):
                LIB.t_as_reset()
                self.disk(self.volume({"FILE.C": first + b"int x;"}).bytes())
                self.assertEqual(load_all(), (1, 0))
                self.assertEqual(apps(), {"file": (C, READY, first + b"int x;", 0)})     # the line is source
        for first, why in ((b"<!-- llm.asm app: x\n", "no end"), (b"<!-- llm.asm app:  -->\n", "no name"),
                           (b"<!-- llm.asm app: a bcd\n", "no end, a line end where it could be"),
                           (b"<!-- llm.asm app: x --", "ends in the end"),
                           (b"<!-- llm.asm app: x -->", "no line end"), (b"// llm.asm app: x\n", "the other language's")):
            with self.subTest(why=why, lang="web"):
                LIB.t_as_reset()
                self.disk(self.volume({"FILE.HTM": first + b"<p>"}).bytes())
                self.assertEqual(load_all(), (1, 0))
                self.assertEqual(apps(), {"file": (WEB, READY, first + b"<p>", 0)})
        LIB.t_as_reset()                                        # and the shortest that are
        self.disk(self.volume({"A.C": b"// llm.asm app: x\n", "B.HTM": b"<!-- llm.asm app: y -->\n"}).bytes())
        self.assertEqual(load_all(), (2, 0))
        self.assertEqual(apps(), {"x": (C, READY, b"", 0), "y": (WEB, READY, b"", 0)})

    def test_a_short_file_is_not_read_past_its_end(self):
        # What the file before it left in memory must not become part of it. Directory order is as copied.
        for a, b, lang, ext in ((b"// llm.asm app: x1234\nint q;", b"// llm.asm app: ab", C, "C"),
                                (b"// llm.asm app: x\nint q;", b"// llm", C, "C"),
                                (b"<!-- llm.asm app: x -->\n<p>", b"<!-- llm.asm app: x -->", WEB, "HTM"),
                                (b"<!-- llm.asm app: x -->\n<p>", b"<!-- llm.asm app: x", WEB, "HTM")):
            with self.subTest(short=b):
                LIB.t_as_reset()
                self.disk(self.volume({"A." + ext: a, "B." + ext: b}).bytes())
                self.assertEqual(load_all(), (2, 0))
                got = apps()
                self.assertEqual(got["b"], (lang, READY, b, 0))
                self.assertEqual(len(got), 2)

    def test_the_directory_is_a_file(self):
        img = T.Img(T.F16()).put(b"not a directory", "LLMASM").put(header("calc") + b"int root;", "CALC.C")
        d = self.disk(img.bytes())
        before = d.vol()
        put("calc", b"int a;")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), E_TYPE)
        self.assertEqual(save_all(), (0, 1))
        self.assertEqual(load("calc"), E_TYPE)
        self.assertEqual(load_all(), (0, 0))
        self.assertEqual(apps(), {"calc": (C, READY, b"int a;", 0)})    # the file of that name in the root is no app
        self.assertEqual(d.vol(), before)

    def test_load_by_name(self):
        files = {"HAND.C": b"int by_hand;", "BROKEN.C": header("broken") + b"#error\n", "CALC.C": bytes(SRC_CAP + 500),
                 "TWO.C": header("other one") + b"int a;", "TWO.HTM": header("other two", WEB) + b"<p>"}
        d = self.disk(self.volume(files).bytes())
        self.assertEqual(load("hand"), OK)                      # no first line: the file's name
        self.assertEqual(apps(), {"hand": (C, READY, b"int by_hand;", 0)})
        self.assertEqual(load("broken"), E_COMPILE)
        self.assertEqual(apps()["broken"][1], ERROR)
        self.assertEqual(load("calc"), E_NOTFOUND)              # too large to be an app
        self.assertEqual(load("two"), E_NOTFOUND)               # both files are other apps'
        self.assertEqual(len(apps()), 2)
        r0 = LIB.t_get(T.S_READS)
        put("hand", b"int in_ram;")
        self.assertEqual(load("hand"), OK)
        reads = LIB.t_get(T.S_READS) - r0
        for n in range(1, reads + 1):                           # a read that fails: said so, RAM as it was
            put("hand", b"int in_ram;")
            d = self.disk(d.vol())
            LIB.t_set(T.S_RFAIL, n)
            self.assertEqual(load("hand"), E_IO, n)
            self.assertEqual(apps()["hand"][2], b"int in_ram;", n)

    def test_files_that_cannot_be_apps_are_counted_and_the_rest_load(self):
        files = {"GOOD1.C": b"int a;", "BROKEN.C": b"int a;\n#error\n", "HUGE.C": bytes(SRC_CAP + 200),
                 "EDGE.C": b"x" * (SRC_CAP - 2), "OVER.C": b"x" * (SRC_CAP - 1), "GOOD2.HTM": b"<p>"}
        self.disk(self.volume(files).bytes())
        self.assertEqual(load_all(), (3, 3))
        got = apps()
        self.assertEqual({n: v[:3] for n, v in got.items() if v[1] == READY},
                         {"good1": (C, READY, b"int a;"), "good2": (WEB, READY, b"<p>"), "edge": (C, READY, b"x" * (SRC_CAP - 2))})
        self.assertEqual(got["broken"][1], ERROR)               # there to be read and repaired
        self.assertNotIn("huge", got)
        self.assertNotIn("over", got)

    def test_more_files_than_the_registry_holds(self):
        files = {f"APP{i}.C": b"int a%d;" % i for i in range(SLOTS + 6)}
        self.disk(self.volume(files).bytes())
        put("sysmon", b"int builtin;")                          # one is taken at boot
        self.assertEqual(load_all(), (SLOTS - 1, 7))
        self.assertEqual(len(apps()), SLOTS)

    def test_a_saved_app_replaces_the_built_in_one_of_its_name(self):
        self.disk(self.volume({"SYSMON.C": header("sysmon") + b"int mine;"}).bytes())
        put("sysmon", b"int builtin;")
        self.assertEqual(load_all(), (1, 0))
        self.assertEqual(apps(), {"sysmon": (C, READY, b"int mine;", 0)})

    def test_more_files_than_one_listing_holds(self):
        big = T.blob(9000).replace(b"#", b"*")
        files = {"FIRST.C": big}
        files.update({f"N{i}.TXT": b"x" for i in range(70)})    # 70 files that are no apps
        files.update({"LAST.C": b"int last;", "LAST2.HTM": b"<p>"})
        d = self.disk(self.volume(files).put(b"in the root", "ROOT.TXT").bytes())
        self.assertEqual(load_all(), (3, 0))
        self.assertEqual(apps(), {"first": (C, READY, big, 0), "last": (C, READY, b"int last;", 0), "last2": (WEB, READY, b"<p>", 0)})
        self.assertEqual(d.read("ROOT.TXT"), (OK, b"in the root"))      # back in the root when done

    def test_another_apps_file_is_not_overwritten(self):
        taken = header("someone else") + b"int theirs;"
        d = self.disk(self.volume({"CALC.C": taken, "PLAIN.C": b"int by_hand;", "SAME.C": header("sama") + b"int s;",
                                   "LONGER.C": header("longer2") + b"int l;", "SHORTER.C": header("shorte") + b"int l;"}).bytes())
        put("calc", b"int mine;")
        before = d.vol()
        self.assertEqual(LIB.t_as_save(slot_of("calc")), E_CLASH)
        for name in ("same", "longer", "shorter"):              # a name of the same length, one that goes on, one that stops
            put(name, b"int mine;")
            self.assertEqual(LIB.t_as_save(slot_of(name)), E_CLASH, name)
        self.assertEqual(d.vol(), before)
        LIB.t_as_reset()
        put("calc", b"int mine;")
        put("plain", b"int mine;")
        self.assertEqual(LIB.t_as_save(slot_of("plain")), OK)   # that one is this app: no first line, its name
        img = self.clean(d)
        self.assertEqual(img.get("LLMASM/CALC.C"), taken)
        self.assertEqual(img.get("LLMASM/PLAIN.C"), header("plain") + b"int mine;")
        self.assertEqual(save_all(), (1, 1))
        self.assertEqual(load("calc"), E_NOTFOUND)              # nor loaded as this app
        self.assertEqual(apps()["calc"][2], b"int mine;")
        huge = self.volume({"CALC.C": bytes(SRC_CAP + 500)})    # nor is a file that cannot be one of ours
        d = self.disk(huge.bytes())
        self.assertEqual(LIB.t_as_save(slot_of("calc")), E_CLASH)
        self.assertEqual(d.img().get("LLMASM/CALC.C"), bytes(SRC_CAP + 500))


class Docs(Case):
    """The model's notes (os/doc_fs.inc) go to the drive with the apps, as NAME.MD."""
    DOCS = {
        "calc": b"# calc\n\nAdds. Next: subtract.\n",                  # an app has this name too
        "Self Test": b"notes without a line end",
        "plan": b"\xe2\x9c\x93 done\r\n- [ ] more\r\n",
        "tricky": b"<!-- llm.asm doc: other -->\nits own first line looks like ours\n",
        "big": T.blob(DOC_CAP - 1),                                     # the largest there is
        "one": b"x",
    }

    def fill(self):
        put("calc", b"int a;")
        put("page", b"<p>", WEB)
        for name, text in self.DOCS.items():
            self.assertGreaterEqual(dput(name, text), 0, name)

    def test_a_doc_is_saved_as_its_text_under_one_line(self):
        self.assertEqual(fname("calc", DOC), (OK, "CALC.MD"))
        self.assertEqual(fname("Self Test", DOC), (OK, file_of("Self Test", DOC)))
        for label, make in (("FAT16", T.F16), ("FAT32 as the USB image has it", T.ESP)):
            LIB.t_as_reset()
            d = self.disk(make())
            self.fill()
            self.assertEqual(save_all3(), (2, len(self.DOCS), 0))
            self.assertEqual(d.read("CALC.MD"), (E_NOTFOUND, 0))     # back in the root
            img = self.clean(d)
            with self.subTest(volume=label):
                self.assertEqual(img.names("LLMASM"), sorted(["CALC.C", "PAGE.HTM"] + [file_of(n, DOC) for n in self.DOCS]))
                for name, text in self.DOCS.items():
                    self.assertEqual(img.get("LLMASM/" + file_of(name, DOC)), header(name, DOC) + text, name)
                self.assertEqual(img.get("LLMASM/CALC.C"), header("calc") + b"int a;")

    def test_after_a_reboot_the_docs_are_back(self):
        d = self.disk(T.F32())
        self.fill()
        self.assertEqual(save_all3(), (2, len(self.DOCS), 0))
        d = self.reboot(d)
        self.assertEqual(docs(), {})
        self.assertEqual(load_all3(), (2, len(self.DOCS), 0))
        self.assertEqual(docs(), {n: t for n, t in self.DOCS.items()})
        self.assertEqual(apps(), {"calc": (C, READY, b"int a;", 0), "page": (WEB, READY, b"<p>", 0)})   # and no doc became an app
        self.assertEqual(LIB.t_get(T.S_WCALLS), 0)
        self.assertEqual(d.read("CALC.MD"), (E_NOTFOUND, 0))

    def test_saving_again_replaces(self):
        d = self.disk(T.F16())
        dput("plan", b"first, and the longer of the two")
        self.assertEqual(save_all3(), (0, 1, 0))
        dput("plan", b"second")
        self.assertEqual(save_all3(), (0, 1, 0))
        img = self.clean(d)
        self.assertEqual(img.names("LLMASM"), ["PLAN.MD"])
        self.assertEqual(img.get("LLMASM/PLAN.MD"), header("plan", DOC) + b"second")

    def test_one_doc_saved_and_brought_back(self):
        d = self.disk(T.F16())
        self.fill()
        self.assertEqual(LIB.t_as_save_doc(dslot("plan")), OK)
        self.assertEqual(LIB.t_as_save_doc(dslot("calc")), OK)
        self.assertEqual(d.read("PLAN.MD"), (E_NOTFOUND, 0))
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.MD", "PLAN.MD"])      # the doc, not the app of its name
        dput("plan", b"changed in RAM")
        dput("calc", b"changed too")
        self.assertEqual(dload("plan"), OK)
        self.assertEqual(docs()["plan"], self.DOCS["plan"])
        self.assertEqual(docs()["calc"], b"changed too")
        self.assertEqual(apps()["calc"][2], b"int a;")
        self.assertEqual(d.read("PLAN.MD"), (E_NOTFOUND, 0))
        self.assertEqual(dload("one"), E_NOTFOUND)              # in RAM, not saved
        self.assertEqual(dload("page"), E_NOTFOUND)             # an app is saved under that name, no doc
        self.assertEqual(load("plan"), E_NOTFOUND)              # and a doc is no app
        self.assertEqual(dload("a\nb"), E_NAME)
        self.assertEqual(d.read("PLAN.MD"), (E_NOTFOUND, 0))
        self.assertEqual(LIB.t_as_save_doc(11), E_NOTFOUND)     # an empty slot

    def test_loading_one_doc_that_is_not_there_to_load(self):
        img = T.Img(T.F16())
        img.put(header("plan", DOC) + b"in the root, not ours", "PLAN.MD")
        d = self.disk(img.bytes())
        before = d.vol()
        self.assertEqual(dload("plan"), E_NOTFOUND)             # no /LLMASM: none is made, and the root is not searched
        self.assertEqual(docs(), {})
        self.assertEqual(d.vol(), before)
        self.assertEqual(LIB.t_get(T.S_WCALLS), 0)
        img.run("mmd", "::/LLMASM")
        files = {"HUGE.MD": bytes(SRC_CAP + 500), "BARE.MD": header("bare", DOC), "OVER.MD": b"o" * DOC_CAP,
                 "MINE.MD": b"by hand", "FIRST.MD": header("first", DOC) + b"1"}
        for name, data in files.items():
            img.put(data, "LLMASM/" + name)
        vol = img.bytes()
        d = self.disk(vol)
        self.assertEqual(dload("first"), OK)                    # into the first slot
        self.assertEqual(dload("mine"), OK)                     # no line of ours: the file's name, all of its text
        self.assertEqual(docs(), {"first": b"1", "mine": b"by hand"})
        dput("huge", b"kept")
        dput("bare", b"kept")
        dput("over", b"kept")
        for name in ("huge", "bare", "over"):                   # too large to be one, no text, more text than a doc holds
            self.assertEqual(dload(name), E_NOTFOUND, name)
            self.assertEqual(docs()[name], b"kept")
        self.assertEqual(d.vol(), vol)
        self.assertEqual(LIB.t_get(T.S_READS) > 0, True)
        d = self.disk(vol)
        dput("mine", b"in RAM")
        k = 0
        while True:                                             # a read that fails: said so, and the doc in RAM stays
            k += 1
            LIB.t_set(T.S_RFAIL, k)
            rc = dload("mine")
            fired = LIB.t_get(T.S_RFAIL) == 0
            LIB.t_set(T.S_RFAIL, 0)
            if not fired:
                break
            self.assertEqual(rc, E_IO, k)
            self.assertEqual(docs()["mine"], b"in RAM")
            self.assertEqual(d.read("MINE.MD"), (E_NOTFOUND, 0))
        self.assertGreater(k, 2)

    def test_markdown_written_on_another_computer_is_a_doc(self):
        img = T.Img(T.F16())
        img.run("mmd", "::/LLMASM")
        img.put(b"# Read me\n\nBy hand.\n", "LLMASM/README.MD")
        img.put(header("Snake Game 2", DOC) + b"edited elsewhere\n", "LLMASM/SNAKXXXX.MD")
        img.put(b"<!-- llm.asm app: page -->\nan app's line makes no doc name\n", "LLMASM/ODD.MD")
        img.put(b"int a;", "LLMASM/README.C")
        img.put(b"text", "LLMASM/NOTES.TXT")
        img.run("mmd", "::/LLMASM/DIR.MD")
        self.disk(img.bytes())
        self.assertEqual(load_all3(), (1, 3, 0))
        self.assertEqual(docs(), {"readme": b"# Read me\n\nBy hand.\n", "Snake Game 2": b"edited elsewhere\n",
                                  "odd": b"<!-- llm.asm app: page -->\nan app's line makes no doc name\n"})
        self.assertEqual(apps(), {"readme": (C, READY, b"int a;", 0)})

    def test_files_that_cannot_be_docs_are_counted_and_the_rest_load(self):
        img = T.Img(T.F16())
        img.run("mmd", "::/LLMASM")
        files = {"GOOD.MD": b"ok", "EMPTY.MD": b"", "BARE.MD": header("bare", DOC), "EDGE.MD": b"e" * (DOC_CAP - 1),
                 "OVER.MD": b"o" * DOC_CAP, "HUGE.MD": bytes(SRC_CAP + 500), "NAMED.MD": header('a"b', DOC) + b"x", "LAST.MD": b"last"}
        for name, data in files.items():
            img.put(data, "LLMASM/" + name)
        d = self.disk(img.bytes())
        before = d.vol()
        self.assertEqual(load_all3(), (0, 3, 5))
        self.assertEqual(docs(), {"good": b"ok", "edge": b"e" * (DOC_CAP - 1), "last": b"last"})
        self.assertEqual(d.vol(), before)

    def test_more_docs_on_the_drive_than_ram_holds(self):
        img = T.Img(T.F16())
        img.run("mmd", "::/LLMASM")
        for i in range(SLOTS + 3):
            img.put(b"doc %d" % i, "LLMASM/D%d.MD" % i)
        img.put(b"int a;", "LLMASM/APP.C")
        self.disk(img.bytes())
        self.assertEqual(load_all3(), (1, SLOTS, 3))
        self.assertEqual(len(docs()), SLOTS)

    def test_another_docs_file_is_not_overwritten(self):
        img = T.Img(T.F16())
        img.run("mmd", "::/LLMASM")
        taken = header("someone else", DOC) + b"theirs"
        img.put(taken, "LLMASM/PLAN.MD")
        img.put(b"by hand", "LLMASM/MINE.MD")
        d = self.disk(img.bytes())
        dput("plan", b"mine")
        dput("mine", b"mine")
        before = d.vol()
        self.assertEqual(LIB.t_as_save_doc(dslot("plan")), E_CLASH)
        self.assertEqual(d.vol(), before)
        self.assertEqual(dload("plan"), E_NOTFOUND)             # nor loaded as this doc
        self.assertEqual(save_all3(), (0, 1, 1))                # the one without a line is this doc: its name
        img = self.clean(d)
        self.assertEqual(img.get("LLMASM/PLAN.MD"), taken)
        self.assertEqual(img.get("LLMASM/MINE.MD"), header("mine", DOC) + b"mine")

    def test_an_app_and_its_doc_fail_apart(self):
        d = self.disk(T.F16())
        put("calc", b"int a;")
        dput("calc", b"notes")
        LIB.t_set(T.S_WP, 1)
        before = d.vol()
        self.assertEqual(LIB.t_as_save_doc(dslot("calc")), E_WP)
        self.assertEqual(save_all3(), (0, 0, 2))
        self.assertEqual(d.vol(), before)
        self.assertEqual(docs(), {"calc": b"notes"})
        self.disk(bytes(1 << 20), mount=False)
        self.assertEqual(LIB.t_as_save_doc(dslot("calc")), E_NOTMOUNTED)
        self.assertEqual(dload("calc"), E_NOTMOUNTED)
        self.assertEqual(save_all3(), (0, 0, 2))
        self.assertEqual(load_all3(), (0, 0, 0))

    def test_read_errors_while_loading_docs(self):
        img = T.Img(T.F16())
        img.run("mmd", "::/LLMASM")
        img.put(b"a" * 3000, "LLMASM/A.MD")
        img.put(b"b" * 3000, "LLMASM/B.MD")
        vol = img.bytes()
        self.disk(vol)
        self.assertEqual(load_all3(), (0, 2, 0))
        reads = LIB.t_get(T.S_READS)
        for k in range(1, reads + 1):
            LIB.t_as_reset()
            d = self.disk(vol)
            LIB.t_set(T.S_RFAIL, k)
            napps, ndocs, failed = load_all3()
            LIB.t_set(T.S_RFAIL, 0)                             # (the last ones are past what a load reads)
            got = docs()
            with self.subTest(read=k):
                self.assertEqual((napps, ndocs), (0, len(got)))
                self.assertLessEqual(ndocs + failed, 2)
                for name, text in got.items():                  # what is loaded is whole
                    self.assertEqual(text, name.encode() * 3000)
                self.assertEqual(d.read("A.MD"), (E_NOTFOUND, 0))


class Delete(Case):
    """Every file on the drive that belongs to a name: its source in either language, and its doc."""

    def saved(self):
        d = self.disk(T.F16())
        for name in ("calc", "calc2", "Self Test"):
            put(name, b"int a;")
            dput(name, b"notes on " + name.encode())
        put("page", b"<p>", WEB)
        self.assertEqual(save_all3(), (4, 3, 0))
        put("calc", b"<p>now a page</p>", WEB)                  # written again in the other language: both files stay
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        self.others = sorted(["CALC2.C", "CALC2.MD", "PAGE.HTM", file_of("Self Test"), file_of("Self Test", DOC)])
        self.assertEqual(self.clean(d).names("LLMASM"), sorted(self.others + ["CALC.C", "CALC.HTM", "CALC.MD"]))
        return d

    def test_all_the_files_of_the_name_and_no_other(self):
        d = self.saved()
        self.assertEqual(delete("calc"), (OK, DEL_C | DEL_WEB | DEL_DOC))
        self.assertEqual(d.read("CALC2.C"), (E_NOTFOUND, 0))    # back in the root
        img = self.clean(d)
        self.assertEqual(img.names("LLMASM"), self.others)
        self.assertEqual(img.get("LLMASM/CALC2.C"), header("calc2") + b"int a;")
        self.assertEqual(delete("calc"), (OK, 0))               # again: nothing left of it
        self.assertEqual(delete("Self Test"), (OK, DEL_C | DEL_DOC))
        self.assertEqual(delete("page"), (OK, DEL_WEB))
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC2.C", "CALC2.MD"])
        self.assertEqual(apps()["Self Test"][2], b"int a;")     # RAM is not its business
        self.assertEqual(docs()["Self Test"], b"notes on Self Test")
        d = self.reboot(d)
        self.assertEqual(load_all3(), (1, 1, 0))                # and what was deleted does not come back
        self.assertEqual((list(apps()), list(docs())), (["calc2"], ["calc2"]))

    def test_nothing_saved(self):
        d = self.disk(T.Img(T.F16()).put(b"int a;", "CALC.C").bytes())
        before = d.vol()
        self.assertEqual(delete("calc"), (OK, 0))               # no /LLMASM: none is made, the root is not touched
        self.assertEqual(d.vol(), before)
        self.assertEqual(LIB.t_get(T.S_WCALLS), 0)
        for name in ("a\nb", "", "x" * 32):                     # names nothing can be saved under
            self.assertEqual(delete(name), (OK, 0), name)
        self.assertEqual(LIB.t_get(T.S_WCALLS), 0)

    def test_files_of_other_names_stay(self):
        img = T.Img(T.F16())
        img.run("mmd", "::/LLMASM")
        files = {"CALC.C": header("someone else") + b"int theirs;", "CALC.HTM": bytes(SRC_CAP + 500),
                 "CALC.MD": header("calculator", DOC) + b"theirs", "CALC.TXT": b"no file of ours", "CALC.H": b"nor this",
                 "HAND.C": b"int by_hand;", "HAND.MD": b"by hand"}
        for name, data in files.items():
            img.put(data, "LLMASM/" + name)
        img.run("mmd", "::/LLMASM/PLAN.MD")                     # a directory with a doc's name
        d = self.disk(img.bytes())
        before = d.vol()
        self.assertEqual(delete("calc"), (OK, 0))
        self.assertEqual(d.vol(), before)
        self.assertEqual(LIB.t_get(T.S_WCALLS), 0)
        self.assertEqual(delete("hand"), (OK, DEL_C | DEL_DOC))  # without a line of ours a file is its name's
        left = ["CALC.C", "CALC.H", "CALC.HTM", "CALC.MD", "CALC.TXT", "PLAN.MD"]
        self.assertEqual(self.clean(d).names("LLMASM"), left)
        self.assertEqual(delete("plan"), (OK, 0))               # the directory is no doc
        self.assertEqual(self.clean(d).names("LLMASM"), left)

    def test_when_the_drive_cannot(self):
        d = self.saved()
        LIB.t_set(T.S_WP, 1)
        before = d.vol()
        self.assertEqual(delete("calc"), (E_WP, 0))
        self.assertEqual(d.vol(), before)
        self.assertEqual(d.read("CALC.C"), (E_NOTFOUND, 0))
        self.disk(bytes(1 << 20), mount=False)
        self.assertEqual(delete("calc"), (E_NOTMOUNTED, 0))

    def test_read_and_write_errors(self):
        vol = self.saved().vol()
        for knob in (T.S_RFAIL, T.S_WFAIL):
            k = 0
            while True:
                k += 1
                d = self.disk(vol)
                LIB.t_set(knob, k)
                code, kinds = delete("calc")
                fired = LIB.t_get(knob) == 0
                LIB.t_set(knob, 0)
                if not fired:
                    break
                with self.subTest(knob=knob, call=k):
                    self.assertEqual(code, E_IO)
                    self.assertEqual(d.read("CALC2.C"), (E_NOTFOUND, 0))
                    left = d.img().names("LLMASM")
                    self.assertEqual([f for f in left if not f.startswith("CALC.")], self.others)
                    gone = {"CALC.C": DEL_C, "CALC.HTM": DEL_WEB, "CALC.MD": DEL_DOC}
                    for f, bit in gone.items():                 # a file it says it removed is gone
                        if kinds & bit:
                            self.assertNotIn(f, left)
                    self.assertEqual(delete("calc")[0], OK)     # and asked again, the rest goes
                    img = d.img()
                    self.assertEqual(img.names("LLMASM"), self.others)
                    self.assertEqual(T.damage(img.fsck()[1]), [])   # (a failed write can leave a cluster no file owns)
            self.assertGreater(k, 3)


class WhatIsSaved(Case):
    """RAM against the drive: what is saved, what has changed since, and what is on the drive only."""

    def test_states(self):
        d = self.disk(T.F16())
        put("same", b"int a;")
        put("changed", b"int a;")
        put("shorter", b"int abc;")
        put("page", b"<p>", WEB)
        dput("same", b"notes")
        dput("changed", b"notes")
        dput("Self Test", b"notes")
        self.assertEqual(scan(), (OK, dict.fromkeys(["same", "changed", "shorter", "page"], NOT_SAVED),
                                  dict.fromkeys(["same", "changed", "Self Test"], NOT_SAVED), []))    # no /LLMASM yet
        self.assertEqual(LIB.t_get(T.S_WCALLS), 0)
        self.assertEqual(save_all3(), (4, 3, 0))
        writes = LIB.t_get(T.S_WCALLS)
        put("changed", b"int b;")                               # the same length, another byte
        put("shorter", b"int abc")                              # one byte less
        dput("changed", b"notes!")
        put("new", b"int n;")
        dput("new", b"n")
        self.assertEqual(scan(), (OK, {"same": SAVED, "changed": CHANGED, "shorter": CHANGED, "page": SAVED, "new": NOT_SAVED},
                                  {"same": SAVED, "changed": CHANGED, "Self Test": SAVED, "new": NOT_SAVED}, []))
        self.assertEqual(LIB.t_get(T.S_WCALLS), writes)         # looking writes nothing
        self.assertEqual(d.read("SAME.C"), (E_NOTFOUND, 0))     # back in the root
        self.assertEqual(apps()["changed"][2], b"int b;")       # and RAM is as it was
        self.assertEqual(docs()["changed"], b"notes!")

    def test_what_is_on_the_drive_and_not_in_ram(self):
        d = self.disk(T.F16())
        put("calc", b"int a;")
        put("page", b"<p>", WEB)
        put("Self Test", b"int s;")
        dput("calc", b"notes")
        dput("plan", b"p")
        self.assertEqual(save_all3(), (3, 2, 0))
        img = d.img()
        img.put(b"int h;", "LLMASM/HAND.C")
        img.put(b"by hand", "LLMASM/README.MD")
        img.put(b"text", "LLMASM/NOTES.TXT")
        img.put(bytes(SRC_CAP + 500), "LLMASM/HUGE.C")          # no file of ours
        d = self.reboot(Case.disk(self, img.bytes()))
        put("calc", b"int a;")                                  # two of the five are in RAM
        dput("plan", b"p")
        self.assertEqual(scan(), (OK, {"calc": SAVED}, {"plan": SAVED},
                                  sorted([(WEB, "page"), (C, "Self Test"), (DOC, "calc"), (C, "hand"), (DOC, "readme")])))
        put("page", b"int now_c;")                              # the name in RAM in the other language: the file is not its
        self.assertEqual(scan()[1:3], ({"calc": SAVED, "page": NOT_SAVED}, {"plan": SAVED}))
        self.assertEqual(scan()[3], sorted([(WEB, "page"), (C, "Self Test"), (DOC, "calc"), (C, "hand"), (DOC, "readme")]))

    def test_more_files_than_the_list_holds(self):
        img = T.Img(T.F16())
        img.run("mmd", "::/LLMASM")
        for i in range(ONLY_MAX + 5):
            img.put(b"int a;", "LLMASM/A%d.C" % i)
        for i in range(70):                                     # and more files than one listing holds
            img.put(b"x", "LLMASM/N%d.TXT" % i)
        img.put(b"int z;", "LLMASM/ZLAST.C")
        self.disk(img.bytes())
        put("zlast", b"int z;")
        code, a, dd, only = scan()
        self.assertEqual((code, a, len(only)), (OK, {"zlast": SAVED}, ONLY_MAX))    # the list is full; the states are right

    def test_when_the_drive_cannot_be_read(self):
        d = self.disk(T.F16())
        put("calc", b"int a;")
        dput("calc", b"n")
        self.assertEqual(save_all3(), (1, 1, 0))
        vol = d.vol()
        d = self.disk(vol)
        self.assertEqual(scan()[0], OK)
        k = 0
        while True:
            k += 1
            d = self.disk(vol)
            LIB.t_set(T.S_RFAIL, k)
            code = scan()[0]
            fired = LIB.t_get(T.S_RFAIL) == 0
            LIB.t_set(T.S_RFAIL, 0)
            if not fired:
                break
            self.assertEqual(code, E_IO, k)                     # said so: the states are not to be believed
            self.assertEqual(d.read("CALC.C"), (E_NOTFOUND, 0))
        self.assertGreater(k, 2)
        self.disk(bytes(1 << 20), mount=False)
        self.assertEqual(scan()[0], E_NOTMOUNTED)


class Unload(Case):
    """Out of RAM, the files kept: only what is on the drive as it is in RAM."""

    def test_what_is_saved_leaves_ram_and_stays_on_the_drive(self):
        d = self.disk(T.F16())
        put("calc", b"int a;")
        dput("calc", b"notes")
        put("page", b"<p>", WEB)
        dput("plan", b"p")
        put("other", b"int o;")
        self.assertEqual(save_all3(), (3, 2, 0))
        before = d.vol()
        self.assertEqual(unload("calc"), (OK, 3))
        self.assertEqual(unload("page"), (OK, 1))
        self.assertEqual(unload("plan"), (OK, 2))
        self.assertEqual((list(apps()), list(docs())), (["other"], []))
        self.assertEqual(d.vol(), before)                       # not a byte of the drive
        self.assertEqual(unload("calc"), (E_NOTFOUND, 0))       # not in RAM any more
        self.assertEqual(scan()[3], sorted([(C, "calc"), (DOC, "calc"), (WEB, "page"), (DOC, "plan")]))
        self.assertEqual(load("calc"), OK)                      # and back from there
        self.assertEqual(dload("calc"), OK)
        self.assertEqual((apps()["calc"][2], docs()["calc"]), (b"int a;", b"notes"))

    def test_what_would_be_lost_stays_in_ram(self):
        d = self.disk(T.F16())
        put("never", b"int a;")
        put("calc", b"int a;")
        dput("calc", b"notes")
        put("both", b"int a;")
        dput("both", b"notes")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        self.assertEqual(LIB.t_as_save_doc(dslot("calc")), OK)
        self.assertEqual(LIB.t_as_save(slot_of("both")), OK)    # its doc is not saved
        ram = (apps(), docs())
        self.assertEqual(unload("never"), (E_UNSAVED, 0))
        self.assertEqual(unload("both"), (E_UNSAVED, 0))        # neither goes when one cannot
        dput("calc", b"notes, changed")
        self.assertEqual(unload("calc"), (E_UNSAVED, 0))
        self.assertEqual((apps(), docs()), (ram[0], dict(ram[1], calc=b"notes, changed")))
        self.assertEqual(LIB.t_as_save_doc(dslot("calc")), OK)
        put("calc", b"int changed;")
        self.assertEqual(unload("calc"), (E_UNSAVED, 0))
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        self.assertEqual(unload("calc"), (OK, 3))
        self.assertEqual(unload("nobody"), (E_NOTFOUND, 0))
        self.assertIn(b"save", LIB.t_as_text(E_UNSAVED))

    def test_when_the_drive_cannot_be_read_nothing_leaves(self):
        d = self.disk(T.F16())
        put("calc", b"int a;")
        dput("calc", b"notes")
        self.assertEqual(save_all3(), (1, 1, 0))
        vol = d.vol()
        k = 0
        while True:
            k += 1
            self.disk(vol)
            LIB.t_set(T.S_RFAIL, k)
            code, what = unload("calc")
            fired = LIB.t_get(T.S_RFAIL) == 0
            LIB.t_set(T.S_RFAIL, 0)
            if not fired:
                break
            self.assertEqual((code, what), (E_IO, 0), k)
            self.assertEqual((list(apps()), list(docs())), (["calc"], ["calc"]))
        self.assertGreater(k, 2)
        self.assertEqual((code, what), (OK, 3))
        put("calc", b"int a;")
        self.disk(bytes(1 << 20), mount=False)
        self.assertEqual(unload("calc"), (E_NOTMOUNTED, 0))
        self.assertEqual(list(apps()), ["calc"])


class Rename(Case):
    """A name changed everywhere at once: the app and the doc in RAM, and their files."""

    def saved(self, make=T.F16):
        d = self.disk(make())
        put("calc", b"int a;")
        dput("calc", b"notes")
        put("Self Test", b"<p>", WEB)
        dput("plan", b"p")
        put("other", b"int o;")
        dput("other", b"o")
        self.assertEqual(save_all3(), (3, 3, 0))
        return d

    def test_ram_and_the_files_get_the_new_name(self):
        d = self.saved()
        self.assertEqual(rename("calc", "adder"), (OK, 3))
        self.assertEqual(d.read("ADDER.C"), (E_NOTFOUND, 0))    # back in the root
        self.assertEqual(rename("Self Test", "Self Test 2"), (OK, 1))
        self.assertEqual(rename("plan", "todo"), (OK, 2))
        self.assertEqual(apps(), {"adder": (C, READY, b"int a;", 0), "Self Test 2": (WEB, READY, b"<p>", 0), "other": (C, READY, b"int o;", 0)})
        self.assertEqual(docs(), {"adder": b"notes", "todo": b"p", "other": b"o"})
        img = self.clean(d)
        self.assertEqual(img.names("LLMASM"), sorted(["ADDER.C", "ADDER.MD", file_of("Self Test 2", WEB), "TODO.MD", "OTHER.C", "OTHER.MD"]))
        self.assertEqual(img.get("LLMASM/ADDER.C"), header("adder") + b"int a;")
        self.assertEqual(img.get("LLMASM/ADDER.MD"), header("adder", DOC) + b"notes")
        self.assertEqual(img.get("LLMASM/" + file_of("Self Test 2", WEB)), header("Self Test 2", WEB) + b"<p>")
        self.assertEqual(scan()[1:], (dict.fromkeys(["adder", "Self Test 2", "other"], SAVED), dict.fromkeys(["adder", "todo", "other"], SAVED), []))
        self.reboot(d)
        self.assertEqual(load_all3(), (3, 3, 0))                # and that is what the next boot finds
        self.assertEqual(sorted(apps()), sorted(["adder", "Self Test 2", "other"]))

    def test_what_was_not_saved_is_not_saved_by_it(self):
        d = self.saved()
        put("fresh", b"int f;")
        dput("fresh", b"f")
        dput("calc", b"notes, changed")                         # changed since: the file gets what RAM holds
        writes = LIB.t_get(T.S_WCALLS)
        self.assertEqual(rename("fresh", "fresher"), (OK, 3))
        self.assertEqual(LIB.t_get(T.S_WCALLS), writes)         # RAM only
        self.assertEqual((apps()["fresher"][2], docs()["fresher"]), (b"int f;", b"f"))
        self.assertEqual(rename("calc", "adder"), (OK, 3))
        img = self.clean(d)
        self.assertEqual(img.get("LLMASM/ADDER.MD"), header("adder", DOC) + b"notes, changed")
        self.assertNotIn("FRESHER.C", img.names("LLMASM"))
        self.assertNotIn("CALC.MD", img.names("LLMASM"))

    def test_a_name_that_is_taken_or_cannot_be(self):
        d = self.saved()
        img = d.img()
        img.put(b"int h;", "LLMASM/HAND.C")                     # on the drive, not in RAM
        img.put(header("someone", DOC) + b"x", "LLMASM/TAKEN.MD")   # the file a doc of that name would get
        img.put(bytes(SRC_CAP + 500), "LLMASM/HUGE.HTM")
        img.run("mmd", "::/LLMASM/DIR.C")
        d = self.disk(img.bytes())
        before, ram = d.vol(), (apps(), docs())
        writes = LIB.t_get(T.S_WCALLS)
        for new in ("other", "plan", "Self Test", "calc", "hand", "taken", "huge", "dir"):
            self.assertEqual(rename("calc", new), (E_EXISTS, 0), new)
        for new in ("", "n" * 32, "a<b", "a>b", 'a"b', "a\\b", "a\nb"):
            self.assertEqual(rename("calc", new), (E_NAME, 0), new)
        self.assertEqual(rename("nobody", "somebody"), (E_NOTFOUND, 0))
        self.assertEqual(rename("hand", "hand2"), (E_NOTFOUND, 0))   # on the drive only: load it first
        self.assertEqual((apps(), docs()), ram)
        self.assertEqual(d.vol(), before)
        self.assertEqual(LIB.t_get(T.S_WCALLS), writes)
        self.assertEqual(d.read("CALC.C"), (E_NOTFOUND, 0))
        self.assertIn(b"taken", LIB.t_as_text(E_EXISTS))

    def test_without_a_file_system_ram_alone(self):
        self.disk(bytes(1 << 20), mount=False)
        put("calc", b"int a;")
        dput("calc", b"n")
        put("other", b"int o;")
        self.assertEqual(rename("calc", "other"), (E_EXISTS, 0))
        self.assertEqual(rename("calc", "adder"), (OK, 3))
        self.assertEqual((sorted(apps()), list(docs())), (["adder", "other"], ["adder"]))
        self.assertEqual(rename("other", "another"), (OK, 1))   # an app without a doc
        self.assertEqual(rename("adder", "another"), (E_EXISTS, 0))
        LIB.t_as_reset()
        put("first", b"int a;")                                 # each in the first slot of its kind
        dput("note", b"n")
        put("second", b"int b;")
        self.assertEqual(rename("second", "first"), (E_EXISTS, 0))
        self.assertEqual(rename("second", "note"), (E_EXISTS, 0))
        self.assertEqual(rename("note", "first"), (E_EXISTS, 0))
        self.assertEqual((sorted(apps()), list(docs())), (["first", "second"], ["note"]))
        self.assertEqual(LIB.t_get(T.S_WCALLS) + LIB.t_get(T.S_READS), 0)

    def test_a_drive_nothing_was_saved_on_is_not_written_to(self):
        d = self.disk(T.F16())
        put("calc", b"int a;")
        before = d.vol()
        self.assertEqual(rename("calc", "adder"), (OK, 1))      # no /LLMASM: none is made
        self.assertEqual(list(apps()), ["adder"])
        self.assertEqual(d.vol(), before)
        self.assertEqual(LIB.t_get(T.S_WCALLS), 0)

    def test_the_app_saved_and_its_doc_not_and_the_reverse(self):
        d = self.disk(T.F16())
        for name in ("pad", "one", "two"):                      # (so that the two are in different slots of their kinds)
            put(name, b"int a;")
        dput("two", b"notes two")
        dput("one", b"notes one")
        self.assertEqual(LIB.t_as_save(slot_of("one")), OK)
        self.assertEqual(LIB.t_as_save_doc(dslot("two")), OK)
        self.assertEqual(rename("one", "uno"), (OK, 3))
        self.assertEqual(rename("two", "dos"), (OK, 3))
        self.assertEqual(self.clean(d).names("LLMASM"), ["DOS.MD", "UNO.C"])
        self.assertEqual(scan()[1:3], ({"pad": NOT_SAVED, "uno": SAVED, "dos": NOT_SAVED}, {"uno": NOT_SAVED, "dos": SAVED}))

    def test_read_and_write_errors(self):
        vol = self.saved().vol()
        for knob in (T.S_RFAIL, T.S_WFAIL):
            k = 0
            while True:
                k += 1
                LIB.t_as_reset()
                put("calc", b"int a;")
                dput("calc", b"notes")
                d = self.disk(vol)
                LIB.t_set(knob, k)
                code, what = rename("calc", "adder")
                fired = LIB.t_get(knob) == 0
                LIB.t_set(knob, 0)
                if not fired:
                    break
                with self.subTest(knob=knob, call=k):
                    self.assertEqual(code, E_IO)
                    self.assertEqual(d.read("ADDER.C"), (E_NOTFOUND, 0))
                    img = d.img()
                    self.assertEqual(T.damage(img.fsck()[1]), [])
                    left = img.names("LLMASM")
                    for f in (file_of("Self Test", WEB), "PLAN.MD", "OTHER.C", "OTHER.MD"):
                        self.assertIn(f, left)
                    if what == 0:                               # not renamed: RAM as it was, the old files there,
                        self.assertEqual((list(apps()), list(docs())), (["calc"], ["calc"]))
                        self.assertIn("CALC.C", left)           # and nothing under the new name
                        self.assertIn("CALC.MD", left)
                        self.assertNotIn("ADDER.C", left)
                        self.assertNotIn("ADDER.MD", left)
                    else:                                       # renamed, and the old files could not all be removed:
                        self.assertEqual(what, 3)               # the new ones are whole
                        self.assertEqual((list(apps()), list(docs())), (["adder"], ["adder"]))
                        self.assertEqual(img.get("LLMASM/ADDER.C"), header("adder") + b"int a;")
                        self.assertEqual(img.get("LLMASM/ADDER.MD"), header("adder", DOC) + b"notes")
            self.assertGreater(k, 5)
            self.assertEqual((code, what), (OK, 3))


class WhenItCannot(Case):
    def test_apps_that_cannot_be_saved_do_not_stop_the_others(self):
        d = self.disk(T.F16())
        put("good", b"int a;")
        put("bad\tname", b"int b;")
        put("asm", b"mov eax,1", ASM)
        put("also good", b"<p>", WEB)
        self.assertEqual(save_all(), (2, 2))
        self.assertEqual(LIB.t_as_save(slot_of("bad\tname")), E_NAME)
        self.assertEqual(LIB.t_as_save(slot_of("asm")), E_LANG)
        self.assertEqual(self.clean(d).names("LLMASM"), sorted([file_of("good"), file_of("also good", WEB)]))

    def test_no_file_system(self):
        self.disk(bytes(1 << 20), mount=False)
        put("calc", b"int a;")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), E_NOTMOUNTED)
        self.assertEqual(save_all(), (0, 1))
        self.assertEqual(load_all(), (0, 0))
        self.assertEqual(load("calc"), E_NOTMOUNTED)
        self.assertEqual(LIB.t_get(T.S_WCALLS) + LIB.t_get(T.S_READS), 0)
        self.assertEqual(apps(), {"calc": (C, READY, b"int a;", 0)})

    def test_write_protected_and_full(self):
        d = self.disk(T.F16())
        put("calc", b"int a;")
        LIB.t_set(T.S_WP, 1)
        before = d.vol()
        self.assertEqual(LIB.t_as_save(slot_of("calc")), E_WP)
        self.assertEqual(save_all(), (0, 1))
        self.assertEqual(d.vol(), before)
        img = T.Img(T.F16())
        img.put(bytes(img.free() * 512 - 1024), "FILL.BIN")     # two clusters left: the directory and one more
        d = self.disk(img.bytes())
        put("big", b"x" * 3000)
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        self.assertEqual(LIB.t_as_save(slot_of("big")), E_FULL)
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.C"])
        self.assertEqual(d.read("FILL.BIN", cap=16)[0], E_BIG)  # back in the root after a failure, too

    def test_read_errors_while_saving_again(self):
        d = self.disk(T.F16())
        put("calc", b"int v1;")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        vol = d.vol()
        put("calc", b"int v2;")
        d = self.disk(vol)
        r0 = LIB.t_get(T.S_READS)
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        reads = LIB.t_get(T.S_READS) - r0
        for n in range(1, reads + 1):
            d = self.disk(vol)
            LIB.t_set(T.S_RFAIL, n)
            self.assertEqual(LIB.t_as_save(slot_of("calc")), E_IO, n)
            img = d.img()
            self.assertEqual(T.damage(img.fsck()[1]), [], n)        # nothing worse than clusters to reclaim
            self.assertEqual(img.get("LLMASM/CALC.C"), header("calc") + b"int v1;", n)

    def test_read_errors_while_loading(self):
        d = self.disk(T.F16())
        for i in range(5):
            put(f"app{i}", b"int a%d;" % i)
        self.assertEqual(save_all(), (5, 0))
        vol = d.vol()
        d = self.reboot(d)
        r0 = LIB.t_get(T.S_READS)
        self.assertEqual(load_all(), (5, 0))
        reads = LIB.t_get(T.S_READS) - r0
        for n in range(1, reads + 1):
            LIB.t_as_reset()
            d = self.disk(vol)
            LIB.t_set(T.S_RFAIL, n)
            loaded, failed = load_all()
            self.assertLessEqual(loaded, 5, n)
            for name, (lang, status, src, _) in apps().items():  # what did load is exact
                self.assertEqual((lang, status, src), (C, READY, b"int a%s;" % name[3:].encode()), n)
            self.assertEqual(d.vol(), vol)
            self.assertEqual(d.read("NONE.C"), (E_NOTFOUND, 0))  # back in the root

    def test_every_error_has_a_sentence(self):
        texts = {code: LIB.t_as_text(code) for code in list(range(1, 12)) + [E_CLASH, E_LANG, E_COMPILE, E_UNSAVED, E_EXISTS]}
        self.assertEqual(len(set(texts.values())), len(texts))
        self.assertTrue(all(len(t) > 10 for t in texts.values()))
        self.assertIn(b"saved", texts[E_NOTFOUND])              # its own words where the driver's would mislead
        self.assertIn(b"31", texts[E_NAME])
        self.assertIn(b"RAM", texts[E_NOTMOUNTED])


class LibsStore(Case):
    """Reusable Tiny-C libraries (os/lib_fs.inc) saved as /LLMASM/<8.3>.H with two-pass boot load."""

    def test_save_and_reload_lib_fat32(self):
        self.assertEqual(fname("vec3", HLIB), (OK, "VEC3.H"))
        d = self.disk(T.F32())
        src = b"// @desc: 3D math\nint dot3(int a, int b) { return a * b; }\n"
        self.assertEqual(lput("vec3.h", src), 0)
        self.assertEqual(LIB.t_as_save_lib(lslot("vec3")), OK)
        img = self.clean(d)
        self.assertEqual(img.names("LLMASM"), ["VEC3.H"])
        self.assertEqual(img.get("LLMASM/VEC3.H"), header("vec3", HLIB) + src)

        d = self.reboot(d)
        self.assertEqual(libs(), {})
        self.assertEqual(load_all3(), (0, 0, 0))
        self.assertEqual(LIB.t_as_nlibs(), 1)
        self.assertEqual(libs(), {"vec3": src})

    def test_two_pass_boot_loads_libs_before_apps(self):
        d = self.disk(T.F32())
        # Deliberately write CUBE.C BEFORE VEC3.H on disk so single-pass boot would fail!
        cube_src = b'#include "vec3.h"\nint main() { return dot3(2, 3); }\n'
        vec3_src = b"// @desc: vec3 helpers\nint dot3(int a, int b) { return a * b; }\n"
        lput("vec3", vec3_src)
        put("cube", cube_src, C)
        self.assertEqual(LIB.t_as_save(slot_of("cube")), OK)
        self.assertEqual(LIB.t_as_save_lib(lslot("vec3")), OK)
        img = self.clean(d)
        self.assertEqual(img.names("LLMASM"), ["CUBE.C", "VEC3.H"])

        # Reboot / /reset simulation
        d = self.reboot(d)
        self.assertEqual(load_all3(), (1, 0, 0))
        self.assertEqual(LIB.t_as_nlibs(), 1)
        self.assertEqual(libs(), {"vec3": vec3_src})
        self.assertEqual(apps()["cube"], (C, READY, cube_src, 0))

    def test_save_all_saves_apps_docs_and_libs(self):
        d = self.disk(T.F32())
        put("calc", b"int a;")
        dput("plan", b"notes")
        lput("vec3", b"int v3() { return 3; }\n")
        lput("ui_kit", b"int ui() { return 1; }\n")
        self.assertEqual(save_all3(), (1, 1, 0))
        self.assertEqual(LIB.t_as_nlibs(), 2)
        img = self.clean(d)
        self.assertEqual(img.names("LLMASM"), ["CALC.C", "PLAN.MD", "UI_KIT.H", "VEC3.H"])

    def test_headerless_host_h_file_loads(self):
        img = T.Img(T.F16())
        img.run("mmd", "::/LLMASM")
        img.put(b"int host_helper() { return 42; }\n", "LLMASM/HELPER.H")
        self.disk(img.bytes())
        self.assertEqual(load_all3(), (0, 0, 0))
        self.assertEqual(LIB.t_as_nlibs(), 1)
        self.assertEqual(libs(), {"helper": b"int host_helper() { return 42; }\n"})

    def test_clash_protection_for_h_files(self):
        img = T.Img(T.F16())
        img.run("mmd", "::/LLMASM")
        taken = header("other_lib", HLIB) + b"int theirs;\n"
        img.put(taken, "LLMASM/VEC3.H")
        d = self.disk(img.bytes())
        lput("vec3", b"int mine;\n")
        before = d.vol()
        self.assertEqual(LIB.t_as_save_lib(lslot("vec3")), E_CLASH)
        self.assertEqual(d.vol(), before)
        self.assertEqual(lload("vec3"), E_NOTFOUND)

    def test_scan_unload_load_and_delete_lib(self):
        d = self.disk(T.F32())
        lput("vec3", b"int v1;\n")
        lput("unsaved", b"int u1;\n")
        self.assertEqual(LIB.t_as_save_lib(lslot("vec3")), OK)
        self.assertEqual(scan_libs(), (OK, {"vec3": SAVED, "unsaved": NOT_SAVED}, []))

        # Modify vec3 -> CHANGED, unload must be refused with E_UNSAVED
        lput("vec3", b"int v2;\n")
        self.assertEqual(scan_libs(), (OK, {"vec3": CHANGED, "unsaved": NOT_SAVED}, []))
        self.assertEqual(lunload("vec3"), E_UNSAVED)
        self.assertEqual(lunload("unsaved"), E_UNSAVED)
        self.assertIn("vec3", libs())

        # Re-save vec3 -> SAVED, unload succeeds, file stays on USB and appears in only
        self.assertEqual(LIB.t_as_save_lib(lslot("vec3")), OK)
        self.assertEqual(lunload("vec3.h"), OK)
        self.assertNotIn("vec3", libs())
        self.assertEqual(scan_libs(), (OK, {"unsaved": NOT_SAVED}, [(HLIB, "vec3")]))

        # Reload restores vec3 cleanly
        self.assertEqual(lload("vec3.h"), OK)
        self.assertEqual(libs()["vec3"], b"int v2;\n")

        # Delete removes only matching .H (does not touch CALC.C or other_lib's .H)
        put("vec3", b"int app_not_lib;\n")
        self.assertEqual(LIB.t_as_save(slot_of("vec3")), OK)
        self.assertEqual(ldelete("vec3.h"), (OK, 1))
        self.assertEqual(self.clean(d).names("LLMASM"), ["VEC3.C"])
        self.assertEqual(ldelete("vec3"), (OK, 0))


if __name__ == "__main__":
    unittest.main(verbosity=1)
