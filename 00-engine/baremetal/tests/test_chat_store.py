#!/usr/bin/env python3
"""Host TDD suite for os/chat_store.inc over real FAT32 images (fsck.fat + mtools)."""
import ctypes
import mmap
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LIB_PATH = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build/libchat_store_test.so").resolve()

CHAT_KIND_CHK = 0
CHAT_KIND_TXT = 1
CHAT_E_CLASH = 20
CHAT_E_EMPTY = 21
FAT_OK = 0
FAT_E_NOTFOUND = 4
FAT_E_NAME = 6
FAT_E_NOTMOUNTED = 11

CHAT_ENT_SZ = 128

CHAT_CMD_NONE = 0
CHAT_CMD_LIST = 1
CHAT_CMD_SAVE_ON = 2
CHAT_CMD_SAVE_OFF = 3
CHAT_CMD_SAVE = 4
CHAT_CMD_LOAD = 5
CHAT_CMD_DELETE = 6
CHAT_CMD_USAGE = 7
CHAT_CMD_TRANSCRIPT = 8
CHAT_CMD_TR_USAGE = 9


def pack_fat_stamp(year, month, day, hour, minute, second=0):
    date = ((year - 1980) << 9) | (month << 5) | day
    time = (hour << 11) | (minute << 5) | (second // 2)
    return (date << 16) | time


class ChatStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ctypes.CDLL(str(LIB_PATH))
        L = cls.lib
        L.t_setup.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        L.t_stamp.argtypes = [ctypes.c_uint32]
        L.t_mount.argtypes = []
        L.t_mount.restype = ctypes.c_int

        L.t_cs_init.argtypes = []
        L.t_cs_get_auto.restype = ctypes.c_int
        L.t_cs_set_auto.argtypes = [ctypes.c_int]
        L.t_cs_set_fat_ok.argtypes = [ctypes.c_int]
        L.t_cs_file.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        L.t_cs_file.restype = ctypes.c_int
        L.t_cs_fname.restype = ctypes.c_char_p
        L.t_cs_save_chk.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        L.t_cs_save_chk.restype = ctypes.c_int
        L.t_cs_load_chk.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32)
        ]
        L.t_cs_load_chk.restype = ctypes.c_int
        L.t_cs_save_txt.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        L.t_cs_save_txt.restype = ctypes.c_int
        L.t_cs_delete.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32)]
        L.t_cs_delete.restype = ctypes.c_int
        L.t_cs_list.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
        L.t_cs_list.restype = ctypes.c_int
        L.t_cs_ents.restype = ctypes.c_void_p
        L.t_cs_fmt_date.argtypes = [ctypes.c_uint32, ctypes.c_char_p]
        L.t_cs_err_text.argtypes = [ctypes.c_int]
        L.t_cs_err_text.restype = ctypes.c_char_p
        L.t_cs_log_reset.argtypes = []
        L.t_cs_log_push.argtypes = [ctypes.c_int, ctypes.c_int]
        L.t_cs_extract_log.argtypes = [ctypes.c_char_p, ctypes.c_int]
        L.t_cs_extract_log.restype = ctypes.c_int
        L.t_cs_parse_cmd.argtypes = [ctypes.c_char_p]
        L.t_cs_parse_cmd.restype = ctypes.c_int
        L.t_cs_parsed_arg_ptr.restype = ctypes.c_void_p
        L.t_cs_parsed_arg_len.restype = ctypes.c_int

    def open_img(self):
        self.fd = open(self.img, "r+b")
        self.mm = mmap.mmap(self.fd.fileno(), 0)
        self.buf_arr = (ctypes.c_char * len(self.mm)).from_buffer(self.mm)
        secs = len(self.mm) // 512
        self.lib.t_setup(ctypes.addressof(self.buf_arr), secs, 0, secs)
        self.assertEqual(self.lib.t_mount(), FAT_OK)
        self.lib.t_cs_set_fat_ok(1)

    def close_img(self):
        if getattr(self, "buf_arr", None) is not None:
            del self.buf_arr
            self.buf_arr = None
        if getattr(self, "mm", None) is not None:
            self.mm.flush()
            self.mm.close()
            self.mm = None
        if getattr(self, "fd", None) is not None:
            self.fd.close()
            self.fd = None

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="chat_store_"))
        self.img = self.tmpdir / "disk.img"
        # 40 MiB FAT32 volume
        with open(self.img, "wb") as f:
            f.truncate(40 * 1024 * 1024)
        subprocess.run(
            ["mkfs.fat", "-F", "32", "-n", "LLMASMDATA", str(self.img)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.open_img()
        self.lib.t_cs_init()

    def tearDown(self):
        self.close_img()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def fsck(self):
        self.mm.flush()
        res = subprocess.run(["fsck.fat", "-n", str(self.img)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"fsck.fat failed:\n{res.stdout}\n{res.stderr}")

    def list_entries(self):
        cnt = ctypes.c_uint32(0)
        rc = self.lib.t_cs_list(ctypes.byref(cnt))
        self.assertEqual(rc, FAT_OK)
        base = self.lib.t_cs_ents()
        raw = ctypes.string_at(base, cnt.value * CHAT_ENT_SZ)
        out = []
        for i in range(cnt.value):
            rec = raw[i * CHAT_ENT_SZ : (i + 1) * CHAT_ENT_SZ]
            kind, nlen, plen, _ = struct.unpack_from("<BBBB", rec, 0)
            size, stamp = struct.unpack_from("<II", rec, 4)
            name = rec[12 : 12 + nlen].decode("utf-8")
            prev = rec[44 : 44 + plen].decode("utf-8")
            date_buf = ctypes.create_string_buffer(20)
            self.lib.t_cs_fmt_date(stamp, date_buf)
            out.append({
                "kind": kind,
                "name": name,
                "size": size,
                "stamp": stamp,
                "date": date_buf.value.decode("ascii"),
                "preview": prev,
            })
        return out

    def test_defaults_save_auto_off(self):
        self.assertEqual(self.lib.t_cs_get_auto(), 0)

    def test_filename_mapping_and_validation(self):
        self.assertEqual(self.lib.t_cs_file(b"latest", 6, CHAT_KIND_CHK), FAT_OK)
        self.assertEqual(self.lib.t_cs_fname(), b"LATEST.CHK")

        self.assertEqual(self.lib.t_cs_file(b"my_run-1", 8, CHAT_KIND_TXT), FAT_OK)
        self.assertEqual(self.lib.t_cs_fname(), b"MY_RUN-1.TXT")

        # Longer / spaced name -> 4 sanitized chars + 4 hex hash + .CHK
        self.assertEqual(self.lib.t_cs_file(b"snake game v2", 13, CHAT_KIND_CHK), FAT_OK)
        fn = self.lib.t_cs_fname().decode("ascii")
        self.assertTrue(fn.startswith("SNAK") and fn.endswith(".CHK") and len(fn) == 12, fn)

        # Invalid names rejected
        for bad in (b"", b"a" * 32, b"bad<name", b"bad>name", b"a/b", b"a\\b", b"x\ny"):
            self.assertEqual(self.lib.t_cs_file(bad, len(bad), CHAT_KIND_CHK), FAT_E_NAME, bad)

    def test_save_load_roundtrip_and_overwrite(self):
        body1 = (
            b"<compacted-summary>\n"
            b"This is an automatic handoff summarizing the earlier conversation to free context.\n\n"
            b"## Goal & Constraints\n"
            b"- Build a retro snake game with neon colors.\n"
            b"## Progress\n"
            b"- Done: grid renderer.\n"
            b"</compacted-summary>"
        )
        self.assertEqual(self.lib.t_cs_save_chk(b"snake game", 10, body1, len(body1)), FAT_OK)
        self.fsck()

        # Verify file on FAT image contains our header line
        self.assertEqual(self.lib.t_cs_file(b"snake game", 10, CHAT_KIND_CHK), FAT_OK)
        fname = self.lib.t_cs_fname().decode("ascii")
        raw_disk = subprocess.run(
            ["mtype", "-i", str(self.img), f"::/CHATS/{fname}"],
            check=True, capture_output=True,
        ).stdout
        self.assertTrue(raw_disk.startswith(b"<!-- llm.asm chat: snake game -->\n"))
        self.assertEqual(raw_disk.split(b"\n", 1)[1], body1)

        # Load back via chat_store_load_chk
        out = ctypes.create_string_buffer(16384)
        out_len = ctypes.c_uint32(0)
        rc = self.lib.t_cs_load_chk(b"snake game", 10, out, 16384, ctypes.byref(out_len))
        self.assertEqual(rc, FAT_OK)
        self.assertEqual(out.raw[: out_len.value], body1)

        # Overwrite with updated checkpoint of same name
        body2 = b"<compacted-summary>\n## Goal & Constraints\n- Snake v2 with sound.\n</compacted-summary>"
        self.assertEqual(self.lib.t_cs_save_chk(b"snake game", 10, body2, len(body2)), FAT_OK)
        rc = self.lib.t_cs_load_chk(b"snake game", 10, out, 16384, ctypes.byref(out_len))
        self.assertEqual(rc, FAT_OK)
        self.assertEqual(out.raw[: out_len.value], body2)
        self.fsck()

    def test_error_conditions(self):
        # Listing before /CHATS exists returns 0 entries cleanly
        self.assertEqual(self.list_entries(), [])

        # Empty body refused
        self.assertEqual(self.lib.t_cs_save_chk(b"latest", 6, b"", 0), CHAT_E_EMPTY)
        self.assertEqual(self.lib.t_cs_save_txt(b"latest", 6, b"", 0), CHAT_E_EMPTY)

        # Loading nonexistent returns FAT_E_NOTFOUND
        out = ctypes.create_string_buffer(1024)
        out_len = ctypes.c_uint32(0)
        self.assertEqual(
            self.lib.t_cs_load_chk(b"missing", 7, out, 1024, ctypes.byref(out_len)),
            FAT_E_NOTFOUND,
        )

        # Unmounted returns FAT_E_NOTMOUNTED
        self.lib.t_cs_set_fat_ok(0)
        self.assertEqual(self.lib.t_cs_save_chk(b"latest", 6, b"hi", 2), FAT_E_NOTMOUNTED)
        cnt = ctypes.c_uint32(99)
        self.assertEqual(self.lib.t_cs_list(ctypes.byref(cnt)), FAT_E_NOTMOUNTED)

    def test_clash_protection(self):
        # Seed /CHATS/LATEST.CHK with a header naming a DIFFERENT checkpoint ("other")
        self.close_img()
        subprocess.run(["mmd", "-i", str(self.img), "::/CHATS"], check=True)
        foreign = self.tmpdir / "foreign.chk"
        foreign.write_bytes(b"<!-- llm.asm chat: other -->\nkeep me safe\n")
        subprocess.run(["mcopy", "-i", str(self.img), str(foreign), "::/CHATS/LATEST.CHK"], check=True)
        self.open_img()

        # Saving "latest" must refuse with CHAT_E_CLASH and NOT overwrite foreign file
        self.assertEqual(self.lib.t_cs_save_chk(b"latest", 6, b"overwrite", 9), CHAT_E_CLASH)

        # Loading "latest" must refuse with CHAT_E_CLASH
        out = ctypes.create_string_buffer(1024)
        out_len = ctypes.c_uint32(0)
        self.assertEqual(
            self.lib.t_cs_load_chk(b"latest", 6, out, 1024, ctypes.byref(out_len)),
            CHAT_E_CLASH,
        )

        # Deleting "latest" must NOT delete the clashing file
        mask = ctypes.c_uint32(0)
        self.assertEqual(self.lib.t_cs_delete(b"latest", 6, ctypes.byref(mask)), FAT_E_NOTFOUND)
        self.assertEqual(mask.value, 0)
        self.fsck()

    def test_list_extracts_names_dates_kinds_and_previews(self):
        chk1 = (
            b"<compacted-summary>\n"
            b"This is an automatic handoff summarizing the earlier conversation to free context.\n\n"
            b"## Goal & Constraints\n"
            b"- Optimize bare-metal GPU attention kernel.\n"
            b"</compacted-summary>"
        )
        chk2 = b"## Goal & Constraints\n- Fix TCP window bug.\n"
        txt1 = b"You: hello\nModel: world!\n"

        self.lib.t_stamp(pack_fat_stamp(2026, 12, 18, 23, 15, 0))
        self.assertEqual(self.lib.t_cs_save_chk(b"gpu work", 8, chk1, len(chk1)), FAT_OK)
        self.lib.t_stamp(pack_fat_stamp(2026, 12, 19, 8, 30, 0))
        self.assertEqual(self.lib.t_cs_save_chk(b"latest", 6, chk2, len(chk2)), FAT_OK)
        self.assertEqual(self.lib.t_cs_save_txt(b"session 1", 9, txt1, len(txt1)), FAT_OK)

        # Add an external headerless .CHK and an unrelated .BIN file in /CHATS
        self.close_img()
        ext = self.tmpdir / "notes.chk"
        ext.write_bytes(b"External hand-edited checkpoint\nLine 2\n")
        subprocess.run(["mcopy", "-i", str(self.img), str(ext), "::/CHATS/NOTES.CHK"], check=True)
        other = self.tmpdir / "ignore.bin"
        other.write_bytes(b"\x00\x01\x02")
        subprocess.run(["mcopy", "-i", str(self.img), str(other), "::/CHATS/IGNORE.BIN"], check=True)
        self.open_img()

        entries = { (e["name"], e["kind"]): e for e in self.list_entries() }
        self.assertEqual(len(entries), 4, entries)
        self.assertIn(("gpu work", CHAT_KIND_CHK), entries)
        self.assertIn(("latest", CHAT_KIND_CHK), entries)
        self.assertIn(("session 1", CHAT_KIND_TXT), entries)
        self.assertIn(("notes", CHAT_KIND_CHK), entries)

        self.assertEqual(entries[("gpu work", CHAT_KIND_CHK)]["date"], "2026-12-18 23:15")
        self.assertEqual(entries[("latest", CHAT_KIND_CHK)]["date"], "2026-12-19 08:30")

        self.assertEqual(
            entries[("gpu work", CHAT_KIND_CHK)]["preview"],
            "- Optimize bare-metal GPU attention kernel.",
        )
        self.assertEqual(
            entries[("latest", CHAT_KIND_CHK)]["preview"],
            "- Fix TCP window bug.",
        )
        self.assertEqual(
            entries[("session 1", CHAT_KIND_TXT)]["preview"],
            "You: hello",
        )
        self.assertEqual(
            entries[("notes", CHAT_KIND_CHK)]["preview"],
            "External hand-edited checkpoint",
        )
        # Date formatting check (FAT_STAMP_DEFAULT = 2026-01-01 00:00 in native_fat)
        for e in entries.values():
            self.assertRegex(e["date"], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")

        # Direct fat date formatting verification
        buf = ctypes.create_string_buffer(20)
        self.lib.t_cs_fmt_date(pack_fat_stamp(2026, 12, 18, 23, 15, 0), buf)
        self.assertEqual(buf.value, b"2026-12-18 23:15")
        self.fsck()

    def test_delete_both_chk_and_txt(self):
        self.assertEqual(self.lib.t_cs_save_chk(b"demo", 4, b"chk body", 8), FAT_OK)
        self.assertEqual(self.lib.t_cs_save_txt(b"demo", 4, b"txt body", 8), FAT_OK)
        self.assertEqual(self.lib.t_cs_save_chk(b"keep", 4, b"keep body", 9), FAT_OK)

        mask = ctypes.c_uint32(0)
        self.assertEqual(self.lib.t_cs_delete(b"demo", 4, ctypes.byref(mask)), FAT_OK)
        self.assertEqual(mask.value, 3)

        names = [e["name"] for e in self.list_entries()]
        self.assertEqual(names, ["keep"])
        self.fsck()

    def test_extract_chat_log_ring_wrap_and_save_txt(self):
        self.lib.t_cs_log_reset()
        # Push > 1024 entries (ring cap in test is 1024) to force wrap-around
        prefix = b"OLD_" * 100          # 400 bytes (will be partially overwritten)
        body = b"You: hi\nModel: hello!\n" * 40  # 880 bytes -> total 1280 > 1024
        full = prefix + body
        for i, ch in enumerate(full):
            self.lib.t_cs_log_push(ch, (i % 5) + 1)

        out = ctypes.create_string_buffer(2048)
        n = self.lib.t_cs_extract_log(out, 2048)
        self.assertEqual(n, 1024)
        self.assertEqual(out.raw[:n], full[-1024:])

        # Smaller cap keeps the most recent cap bytes
        small = ctypes.create_string_buffer(64)
        n2 = self.lib.t_cs_extract_log(small, 64)
        self.assertEqual(n2, 64)
        self.assertEqual(small.raw[:n2], full[-64:])

        # Save extracted transcript to FAT and verify human-readable format
        self.assertEqual(self.lib.t_cs_save_txt(b"my chat", 7, out.raw[:n], n), FAT_OK)
        self.assertEqual(self.lib.t_cs_file(b"my chat", 7, CHAT_KIND_TXT), FAT_OK)
        fname = self.lib.t_cs_fname().decode("ascii")
        raw_disk = subprocess.run(
            ["mtype", "-i", str(self.img), f"::/CHATS/{fname}"],
            check=True, capture_output=True,
        ).stdout
        self.assertTrue(raw_disk.startswith(b"# llm.asm transcript: my chat\n"))
        self.assertEqual(raw_disk.split(b"\n", 1)[1], full[-1024:])
        self.fsck()

    def test_command_parser(self):
        def parse(s):
            act = self.lib.t_cs_parse_cmd(s.encode("utf-8"))
            ptr = self.lib.t_cs_parsed_arg_ptr()
            ln = self.lib.t_cs_parsed_arg_len()
            arg = ctypes.string_at(ptr, ln).decode("utf-8") if ptr and ln else ""
            return act, arg

        self.assertEqual(parse("/checkpoint"), (CHAT_CMD_LIST, ""))
        self.assertEqual(parse("/checkpoint   "), (CHAT_CMD_LIST, ""))
        self.assertEqual(parse("/checkpoint list"), (CHAT_CMD_LIST, ""))
        self.assertEqual(parse("/checkpoint save on"), (CHAT_CMD_SAVE_ON, ""))
        self.assertEqual(parse("/checkpoint save off"), (CHAT_CMD_SAVE_OFF, ""))
        self.assertEqual(parse("/checkpoint save   my plan  "), (CHAT_CMD_SAVE, "my plan"))
        self.assertEqual(parse("/checkpoint load latest"), (CHAT_CMD_LOAD, "latest"))
        self.assertEqual(parse("/checkpoint delete old run"), (CHAT_CMD_DELETE, "old run"))
        self.assertEqual(parse("/checkpoint save"), (CHAT_CMD_USAGE, ""))
        self.assertEqual(parse("/checkpoint load"), (CHAT_CMD_USAGE, ""))
        self.assertEqual(parse("/checkpoint bogus"), (CHAT_CMD_USAGE, ""))
        self.assertEqual(parse("/transcript save day 1"), (CHAT_CMD_TRANSCRIPT, "day 1"))
        self.assertEqual(parse("/transcript"), (CHAT_CMD_TR_USAGE, ""))
        self.assertEqual(parse("/transcript save"), (CHAT_CMD_TR_USAGE, ""))
        self.assertEqual(parse("/compact"), (CHAT_CMD_NONE, ""))
        self.assertEqual(parse("/checkpointx"), (CHAT_CMD_NONE, ""))
        self.assertEqual(parse("hello"), (CHAT_CMD_NONE, ""))


if __name__ == "__main__":
    unittest.main()
