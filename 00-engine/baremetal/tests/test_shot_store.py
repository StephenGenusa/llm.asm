#!/usr/bin/env python3
"""Host TDD suite for os/shot_store.inc (/screenshot + F12 incremental USB FAT32 BMPs)."""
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

LIB_PATH = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build/libshot_store_test.so").resolve()
BM_DIR = Path(__file__).resolve().parents[1]

FAT_OK = 0
FAT_E_WP = 10
FAT_E_NOTMOUNTED = 11
SHOT_E_NOFB = 20
SHOT_E_FULL = 21


def parse_bmp(data: bytes):
    assert len(data) >= 54, f"BMP too short: {len(data)}"
    assert data[:2] == b"BM", f"bad magic: {data[:2]!r}"
    file_sz, resv, pix_off = struct.unpack_from("<III", data, 2)
    hdr_sz, w, h_signed, planes, bpp, comp, img_sz = struct.unpack_from("<IiiHHII", data, 14)
    assert file_sz == len(data), (file_sz, len(data))
    assert resv == 0 and pix_off == 54
    assert hdr_sz == 40 and planes == 1 and bpp == 32 and comp == 0
    assert h_signed < 0, f"expected top-down negative height, got {h_signed}"
    h = -h_signed
    assert img_sz == w * h * 4 and len(data) == 54 + img_sz
    return w, h, data[54:]


class ShotStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ctypes.CDLL(str(LIB_PATH))
        L = cls.lib
        L.t_setup.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        L.t_set.argtypes = [ctypes.c_int, ctypes.c_uint64]
        L.t_mount.argtypes = []
        L.t_mount.restype = ctypes.c_int
        L.t_cd.argtypes = [ctypes.c_char_p, ctypes.c_int]
        L.t_cd.restype = ctypes.c_int
        L.t_write.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        L.t_write.restype = ctypes.c_int
        L.t_read.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        L.t_read.restype = ctypes.c_int

        L.t_shot_set_fb.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64
        ]
        L.t_shot_set_masks.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        L.t_shot_set_fat_ok.argtypes = [ctypes.c_int]
        L.t_shot_save_next.argtypes = []
        L.t_shot_save_next.restype = ctypes.c_int
        L.t_shot_fname.restype = ctypes.c_char_p
        L.t_shot_err_text.argtypes = [ctypes.c_int]
        L.t_shot_err_text.restype = ctypes.c_char_p

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shot_store_"))
        self.img = self.tmp / "fat32.img"
        self.size_mb = 40
        with open(self.img, "wb") as f:
            f.truncate(self.size_mb * 1024 * 1024)
        subprocess.run(
            ["mkfs.fat", "-F", "32", "-n", "LLMASM_DATA", str(self.img)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.fd = open(self.img, "r+b")
        self.mm = mmap.mmap(self.fd.fileno(), 0)
        self.buf_arr = (ctypes.c_char * len(self.mm)).from_buffer(self.mm)
        nsecs = len(self.mm) // 512
        self.lib.t_setup(ctypes.addressof(self.buf_arr), nsecs, 0, nsecs)
        self.lib.t_set(9, 0)
        self.assertEqual(self.lib.t_mount(), FAT_OK)

    def tearDown(self):
        del self.buf_arr
        self.mm.close()
        self.fd.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fsck_clean(self):
        self.mm.flush()
        r = subprocess.run(["fsck.fat", "-n", str(self.img)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"fsck.fat failed:\n{r.stdout}\n{r.stderr}")

    def read_shot_file(self, name: str, max_bytes: int = 5 * 1024 * 1024) -> bytes:
        self.assertEqual(self.lib.t_cd(b"SHOTS", 0), FAT_OK)
        out = ctypes.create_string_buffer(max_bytes)
        got = ctypes.c_uint32(0)
        rc = self.lib.t_read(name.encode(), out, max_bytes, ctypes.byref(got))
        self.lib.t_cd(None, 0)
        self.assertEqual(rc, FAT_OK, f"t_read({name}) -> {rc}")
        return out.raw[:got.value]

    def test_incremental_numbering_and_bgrx_stride(self):
        # Padded stride > width (33x19, stride=40) to verify non-512-aligned BMP rows
        w, h, stride = 33, 19, 40
        fb = bytearray(stride * h * 4)
        expected_pix = bytearray()
        for y in range(h):
            for x in range(w):
                b = (x * 7 + y * 3) & 0xFF
                g = (x * 5 + y * 11) & 0xFF
                r = (x * 13 + y * 2) & 0xFF
                off = (y * stride + x) * 4
                fb[off:off + 4] = bytes((b, g, r, 0))
                expected_pix.extend((b, g, r, 0))
            for x in range(w, stride):
                off = (y * stride + x) * 4
                fb[off:off + 4] = b"\xde\xad\xbe\xef"

        fb_arr = (ctypes.c_char * len(fb)).from_buffer(fb)
        self.lib.t_shot_set_fb(ctypes.addressof(fb_arr), w, h, stride, 1, len(fb))

        for i in range(1, 4):
            rc = self.lib.t_shot_save_next()
            self.assertEqual(rc, FAT_OK)
            self.assertEqual(self.lib.t_shot_fname(), f"SHOT{i:04d}.BMP".encode())

        self.fsck_clean()
        for i in range(1, 4):
            bw, bh, pix = parse_bmp(self.read_shot_file(f"SHOT{i:04d}.BMP"))
            self.assertEqual((bw, bh), (w, h))
            self.assertEqual(pix, bytes(expected_pix))

    def test_rgbx_and_bitmask_conversion(self):
        w, h = 17, 7
        # 1. RGBX (pixel_format = 0)
        fb = bytearray(w * h * 4)
        exp = bytearray()
        for y in range(h):
            for x in range(w):
                r, g, b = (x * 15) & 0xFF, (y * 31) & 0xFF, ((x + y) * 9) & 0xFF
                off = (y * w + x) * 4
                fb[off:off + 4] = bytes((r, g, b, 0xFF))
                exp.extend((b, g, r, 0))
        fb_arr = (ctypes.c_char * len(fb)).from_buffer(fb)
        self.lib.t_shot_set_fb(ctypes.addressof(fb_arr), w, h, w, 0, len(fb))
        self.assertEqual(self.lib.t_shot_save_next(), FAT_OK)
        self.assertEqual(self.lib.t_shot_fname(), b"SHOT0001.BMP")
        _, _, pix = parse_bmp(self.read_shot_file("SHOT0001.BMP"))
        self.assertEqual(pix, bytes(exp))

        # 2. PixelBitMask (pixel_format = 2) with RGB565-in-32bit-like shifted masks
        # R in bits 24..31, G in bits 16..23, B in bits 8..15
        fb2 = bytearray(w * h * 4)
        exp2 = bytearray()
        for y in range(h):
            for x in range(w):
                r, g, b = (x * 11 + 1) & 0xFF, (y * 23 + 2) & 0xFF, (x * 3 + y * 7) & 0xFF
                val = (r << 24) | (g << 16) | (b << 8)
                struct.pack_into("<I", fb2, (y * w + x) * 4, val)
                exp2.extend((b, g, r, 0))
        fb2_arr = (ctypes.c_char * len(fb2)).from_buffer(fb2)
        self.lib.t_shot_set_masks(0xFF000000, 0x00FF0000, 0x0000FF00)
        self.lib.t_shot_set_fb(ctypes.addressof(fb2_arr), w, h, w, 2, len(fb2))
        self.assertEqual(self.lib.t_shot_save_next(), FAT_OK)
        self.assertEqual(self.lib.t_shot_fname(), b"SHOT0002.BMP")
        _, _, pix2 = parse_bmp(self.read_shot_file("SHOT0002.BMP"))
        self.assertEqual(pix2, bytes(exp2))
        self.fsck_clean()

    def test_full_1280x800_streaming(self):
        w, h = 1280, 800
        fb = bytearray(w * h * 4)
        # Stamp recognizable pattern across start, middle, and final pixels
        for y in (0, 1, 399, 799):
            for x in range(w):
                off = (y * w + x) * 4
                fb[off:off + 4] = bytes(((x + y) & 0xFF, (x ^ y) & 0xFF, (y & 0xFF), 0))
        fb_arr = (ctypes.c_char * len(fb)).from_buffer(fb)
        self.lib.t_shot_set_fb(ctypes.addressof(fb_arr), w, h, w, 1, len(fb))
        self.assertEqual(self.lib.t_shot_save_next(), FAT_OK)
        self.assertEqual(self.lib.t_shot_fname(), b"SHOT0001.BMP")
        self.fsck_clean()
        raw = self.read_shot_file("SHOT0001.BMP")
        bw, bh, pix = parse_bmp(raw)
        self.assertEqual((bw, bh), (w, h))
        self.assertEqual(pix, bytes(fb))

    def test_resumes_after_gaps_and_multipage_dir(self):
        self.assertEqual(self.lib.t_cd(b"SHOTS", 1), FAT_OK)
        self.assertEqual(self.lib.t_write(b"NOTES.TXT", b"hello", 5), FAT_OK)
        self.assertEqual(self.lib.t_write(b"SHOT0002.BMP", b"x", 1), FAT_OK)
        self.assertEqual(self.lib.t_write(b"SHOT0005.BMP", b"y", 1), FAT_OK)
        # Add 70 entries to span >1 fat_list page (64 records/page)
        for i in range(10, 80):
            self.assertEqual(self.lib.t_write(f"SHOT{i:04d}.BMP".encode(), b"z", 1), FAT_OK)
        self.assertEqual(self.lib.t_cd(None, 0), FAT_OK)

        fb = bytearray(4 * 4 * 4)
        fb_arr = (ctypes.c_char * len(fb)).from_buffer(fb)
        self.lib.t_shot_set_fb(ctypes.addressof(fb_arr), 4, 4, 4, 1, len(fb))
        self.assertEqual(self.lib.t_shot_save_next(), FAT_OK)
        self.assertEqual(self.lib.t_shot_fname(), b"SHOT0080.BMP")
        self.fsck_clean()

    def test_error_conditions_and_root_cwd_restore(self):
        fb = bytearray(4 * 4 * 4)
        fb_arr = (ctypes.c_char * len(fb)).from_buffer(fb)

        # 1. No framebuffer -> SHOT_E_NOFB
        self.lib.t_shot_set_fb(0, 0, 0, 0, 1, 0)
        self.assertEqual(self.lib.t_shot_save_next(), SHOT_E_NOFB)
        self.assertTrue(len(self.lib.t_shot_err_text(SHOT_E_NOFB)) > 0)

        # 2. Not mounted -> FAT_E_NOTMOUNTED
        self.lib.t_shot_set_fb(ctypes.addressof(fb_arr), 4, 4, 4, 1, len(fb))
        self.lib.t_shot_set_fat_ok(0)
        self.assertEqual(self.lib.t_shot_save_next(), FAT_E_NOTMOUNTED)
        self.lib.t_shot_set_fat_ok(1)

        # 3. Write-protected disk -> FAT_E_WP
        self.lib.t_set(9, 1)
        self.assertEqual(self.lib.t_shot_save_next(), FAT_E_WP)
        self.lib.t_set(9, 0)

        # 4. SHOT9999.BMP exists -> SHOT_E_FULL (never overwrites!)
        self.assertEqual(self.lib.t_cd(b"SHOTS", 1), FAT_OK)
        self.assertEqual(self.lib.t_write(b"SHOT9999.BMP", b"keep", 4), FAT_OK)
        self.assertEqual(self.lib.t_cd(None, 0), FAT_OK)
        self.assertEqual(self.lib.t_shot_save_next(), SHOT_E_FULL)
        self.assertEqual(self.read_shot_file("SHOT9999.BMP"), b"keep")

        # 5. Root CWD restored (can write file in root)
        self.assertEqual(self.lib.t_write(b"ROOTCHK.TXT", b"ok", 2), FAT_OK)
        self.fsck_clean()

    def test_hidden_command_not_in_help(self):
        os_data = (BM_DIR / "os" / "os_data.inc").read_text()
        self.assertIn("k_os_c_screenshot:", os_data)
        # Must NOT appear in k_os_help or k_agent_sys_prompt
        for line in os_data.splitlines():
            if "/screenshot" in line:
                self.assertIn("k_os_c_screenshot", line, f"/screenshot leaked into visible text: {line}")


if __name__ == "__main__":
    unittest.main()
