#!/usr/bin/env python3
"""Strict TDD unit tests for pure-NASM host_img.inc (BMP, PPM, PNG, resize, patches)."""
import ctypes
import struct
import subprocess
import sys
import unittest
import zlib
from pathlib import Path
import numpy as np

DIR = Path(__file__).resolve().parent.parent
SO = DIR / "build" / "libimg_test.so"


def build_so():
    (DIR / "build").mkdir(parents=True, exist_ok=True)
    obj = DIR / "build" / "native_img_test.o"
    r = subprocess.run(
        ["nasm", "-Werror", "-f", "elf64", f"-I{DIR}/", str(DIR / "tests/native_img_test.asm"), "-o", str(obj)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"nasm failed:\n{r.stderr}")
    r = subprocess.run(
        ["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", "-o", str(SO), str(obj)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ld failed:\n{r.stderr}")


def make_bmp(rgb: np.ndarray, bpp: int = 24, top_down: bool = False) -> bytes:
    h, w, _ = rgb.shape
    bytes_per_px = bpp // 8
    stride = (w * bytes_per_px + 3) & ~3
    img_bytes = bytearray()
    rows = range(h) if top_down else range(h - 1, -1, -1)
    for y in rows:
        row = bytearray()
        for x in range(w):
            r, g, b = int(rgb[y, x, 0]), int(rgb[y, x, 1]), int(rgb[y, x, 2])
            if bpp == 24:
                row.extend((b, g, r))
            else:
                row.extend((b, g, r, 255))
        row.extend(b"\x00" * (stride - len(row)))
        img_bytes.extend(row)
    dib_h = -h if top_down else h
    file_size = 14 + 40 + len(img_bytes)
    hdr = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, 54)
    dib = struct.pack("<IiiHHIIiiII", 40, w, dib_h, 1, bpp, 0, len(img_bytes), 2835, 2835, 0, 0)
    return hdr + dib + bytes(img_bytes)


def make_ppm(rgb: np.ndarray, comment: bool = True) -> bytes:
    h, w, _ = rgb.shape
    hdr = f"P6\n# test comment\n{w} {h}\n255\n" if comment else f"P6 {w} {h} 255\n"
    return hdr.encode("ascii") + rgb.astype(np.uint8).tobytes()


def png_chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


def make_png(arr: np.ndarray, color_type: int = 2, filt_mode: str = "all", compress_level: int = 6, split_idat: bool = False) -> bytes:
    """Build valid 8-bit PNG (color_type: 0=Gray, 2=RGB, 4=GA, 6=RGBA) exercising all 5 filters & zlib modes."""
    h, w = arr.shape[:2]
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    raw_rows = arr.reshape(h, w * bpp).astype(np.uint8)
    filtered = bytearray()
    prev = np.zeros(w * bpp, dtype=np.uint8)

    def paeth(a, b, c):
        p = int(a) + int(b) - int(c)
        pa, pb, pc = abs(p - int(a)), abs(p - int(b)), abs(p - int(c))
        if pa <= pb and pa <= pc:
            return int(a)
        return int(b) if pb <= pc else int(c)

    for y in range(h):
        row = raw_rows[y]
        ftype = (y % 5) if filt_mode == "all" else int(filt_mode)
        filtered.append(ftype)
        for i in range(w * bpp):
            x = int(row[i])
            a = int(row[i - bpp]) if i >= bpp else 0
            b = int(prev[i])
            c = int(prev[i - bpp]) if i >= bpp else 0
            if ftype == 0:
                filtered.append(x)
            elif ftype == 1:
                filtered.append((x - a) & 0xFF)
            elif ftype == 2:
                filtered.append((x - b) & 0xFF)
            elif ftype == 3:
                filtered.append((x - ((a + b) >> 1)) & 0xFF)
            elif ftype == 4:
                filtered.append((x - paeth(a, b, c)) & 0xFF)
        prev = row

    if compress_level == 0:
        # Stored zlib stream (BTYPE=0)
        z = zlib.compress(bytes(filtered), level=0)
    elif compress_level == -1:
        # Fixed Huffman (Z_FIXED)
        co = zlib.compressobj(level=6, strategy=zlib.Z_FIXED)
        z = co.compress(bytes(filtered)) + co.flush()
    else:
        z = zlib.compress(bytes(filtered), level=compress_level)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    out.extend(png_chunk(b"IHDR", ihdr))
    if split_idat and len(z) > 16:
        mid = len(z) // 2
        out.extend(png_chunk(b"IDAT", z[:mid]))
        out.extend(png_chunk(b"IDAT", z[mid:]))
    else:
        out.extend(png_chunk(b"IDAT", z))
    out.extend(png_chunk(b"IEND", b""))
    return bytes(out)


class TestHostImg(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_so()
        lib = ctypes.CDLL(str(SO))
        lib.t_img_set_scratch.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.t_img_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.t_img_decode.restype = ctypes.c_int32
        lib.t_img_resize_bilinear.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.t_img_extract_patches.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.lib = lib
        cls.scratch = (ctypes.c_uint8 * (4 * 1024 * 1024))()
        lib.t_img_set_scratch(cls.scratch, len(cls.scratch))

    def decode_bytes(self, data: bytes, cap: int = 1024 * 1024):
        in_buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        out_buf = (ctypes.c_uint8 * cap)()
        w = ctypes.c_uint32(0)
        h = ctypes.c_uint32(0)
        rc = self.lib.t_img_decode(in_buf, len(data), out_buf, cap, ctypes.byref(w), ctypes.byref(h))
        if rc != 0:
            return rc, 0, 0, None
        arr = np.ctypeslib.as_array(out_buf)[: w.value * h.value * 3].reshape(h.value, w.value, 3).copy()
        return 0, w.value, h.value, arr

    def test_bmp_24_and_32_top_and_bottom(self):
        rng = np.random.default_rng(1)
        # Odd width (17) exercises 4-byte row padding!
        img = rng.integers(0, 256, size=(13, 17, 3), dtype=np.uint8)
        for bpp in (24, 32):
            for td in (False, True):
                raw = make_bmp(img, bpp=bpp, top_down=td)
                rc, w, h, got = self.decode_bytes(raw)
                self.assertEqual((rc, w, h), (0, 17, 13), f"bpp={bpp} td={td}")
                np.testing.assert_array_equal(got, img)

    def test_ppm_p6_with_comments(self):
        rng = np.random.default_rng(2)
        img = rng.integers(0, 256, size=(19, 23, 3), dtype=np.uint8)
        for cmt in (False, True):
            rc, w, h, got = self.decode_bytes(make_ppm(img, comment=cmt))
            self.assertEqual((rc, w, h), (0, 23, 19))
            np.testing.assert_array_equal(got, img)

    def test_png_all_filters_color_types_and_huffman_modes(self):
        rng = np.random.default_rng(3)
        # Large enough (64x48) to force dynamic Huffman trees + LZ77 back-references > 258
        base_rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        for y in range(48):
            for x in range(64):
                base_rgb[y, x] = [(x * 4 + y) & 255, (y * 5) & 255, ((x ^ y) * 3) & 255]
        # Add random block to exercise literal & dynamic length/dist codes
        base_rgb[10:26, 20:44] = rng.integers(0, 256, size=(16, 24, 3), dtype=np.uint8)

        # RGB across stored (0), fixed (-1), dynamic (6), and split IDAT chunks
        for lvl, split in [(0, False), (-1, False), (6, False), (9, True)]:
            raw = make_png(base_rgb, color_type=2, filt_mode="all", compress_level=lvl, split_idat=split)
            rc, w, h, got = self.decode_bytes(raw)
            self.assertEqual((rc, w, h), (0, 64, 48), f"lvl={lvl} split={split}")
            np.testing.assert_array_equal(got, base_rgb)

        # RGBA -> drops alpha cleanly
        rgba = np.concatenate([base_rgb, np.full((48, 64, 1), 180, dtype=np.uint8)], axis=2)
        rc, w, h, got = self.decode_bytes(make_png(rgba, color_type=6, filt_mode="all", compress_level=6))
        self.assertEqual((rc, w, h), (0, 64, 48))
        np.testing.assert_array_equal(got, base_rgb)

        # Grayscale -> expands to R=G=B
        gray = base_rgb[:, :, 0]
        rc, w, h, got = self.decode_bytes(make_png(gray, color_type=0, filt_mode="all", compress_level=6))
        self.assertEqual((rc, w, h), (0, 64, 48))
        np.testing.assert_array_equal(got, np.repeat(gray[:, :, None], 3, axis=2))

        # Grayscale + Alpha -> expands to R=G=B, drops alpha
        ga = np.stack([gray, np.full_like(gray, 200)], axis=2)
        rc, w, h, got = self.decode_bytes(make_png(ga, color_type=4, filt_mode="all", compress_level=6))
        self.assertEqual((rc, w, h), (0, 64, 48))
        np.testing.assert_array_equal(got, np.repeat(gray[:, :, None], 3, axis=2))

    def test_malformed_inputs_rejected_safely(self):
        for bad in [b"", b"NOTANIMG", b"BM\x00\x00", b"\x89PNG\r\n\x1a\n\x00\x00", b"P6\n999999 999999\n255\n"]:
            rc, _, _, _ = self.decode_bytes(bad, cap=1024)
            self.assertEqual(rc, -1)
        # Capacity too small
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        rc, _, _, _ = self.decode_bytes(make_bmp(img), cap=100)
        self.assertEqual(rc, -1)

    def test_bilinear_resize_parity(self):
        rng = np.random.default_rng(7)
        src = rng.integers(0, 256, size=(25, 37, 3), dtype=np.uint8)
        dst_w, dst_h = 32, 32
        dst = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)
        self.lib.t_img_resize_bilinear(src.ctypes.data, 37, 25, dst.ctypes.data, dst_w, dst_h)

        # Reference align_corners=False bilinear
        ref = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)
        for dy in range(dst_h):
            sy = (dy + 0.5) * 25 / dst_h - 0.5
            sy = max(0.0, min(24.0, sy))
            y0 = int(np.floor(sy))
            y1 = min(y0 + 1, 24)
            wy = sy - y0
            for dx in range(dst_w):
                sx = (dx + 0.5) * 37 / dst_w - 0.5
                sx = max(0.0, min(36.0, sx))
                x0 = int(np.floor(sx))
                x1 = min(x0 + 1, 36)
                wx = sx - x0
                v = (
                    src[y0, x0] * (1 - wy) * (1 - wx)
                    + src[y0, x1] * (1 - wy) * wx
                    + src[y1, x0] * wy * (1 - wx)
                    + src[y1, x1] * wy * wx
                )
                ref[dy, dx] = np.clip(np.round(v), 0, 255).astype(np.uint8)
        self.assertLessEqual(int(np.abs(dst.astype(int) - ref.astype(int)).max()), 1)

    def test_patch_extraction_gemma3_and_qwen3vl_merge_order(self):
        rng = np.random.default_rng(11)
        # 1. Gemma 3 style: 28x28, patch=14, k_pad=640, merge=1
        img = rng.integers(0, 256, size=(28, 28, 3), dtype=np.uint8)
        out = np.full((4, 640), -99.0, dtype=np.float32)
        params = struct.pack("<IIIIffffff", 14, 640, 1, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
        pbuf = (ctypes.c_uint8 * len(params)).from_buffer_copy(params)
        self.lib.t_img_extract_patches(img.ctypes.data, 28, 28, out.ctypes.data, pbuf)
        ref = np.zeros((4, 640), dtype=np.float32)
        idx = 0
        for py in range(2):
            for px in range(2):
                patch = img[py * 14 : (py + 1) * 14, px * 14 : (px + 1) * 14, :].astype(np.float32)
                patch = (patch / 255.0 - 0.5) / 0.5
                ref[idx, :588] = patch.transpose(2, 0, 1).reshape(-1)  # CHW!
                idx += 1
        np.testing.assert_allclose(out, ref, atol=1e-5)

        # 2. Qwen3-VL style: 64x64, patch=16, k_pad=768, merge=2 -> 4 merge blocks x 4 patches = 16 patches
        img2 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        out2 = np.full((16, 768), -99.0, dtype=np.float32)
        params2 = struct.pack("<IIIIffffff", 16, 768, 2, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
        pbuf2 = (ctypes.c_uint8 * len(params2)).from_buffer_copy(params2)
        self.lib.t_img_extract_patches(img2.ctypes.data, 64, 64, out2.ctypes.data, pbuf2)
        ref2 = np.zeros((16, 768), dtype=np.float32)
        idx = 0
        for by in range(2):
            for bx in range(2):
                for dy in range(2):
                    for dx in range(2):
                        py, px = by * 2 + dy, bx * 2 + dx
                        patch = img2[py * 16 : (py + 1) * 16, px * 16 : (px + 1) * 16, :].astype(np.float32)
                        patch = (patch / 255.0 - 0.5) / 0.5
                        ref2[idx, :768] = patch.transpose(2, 0, 1).reshape(-1)
                        idx += 1
        np.testing.assert_allclose(out2, ref2, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
