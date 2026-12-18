#!/usr/bin/env python3
"""TDD test for M7: `make -C 00-engine/baremetal clean` must remove build
outputs while preserving user-downloaded NVIDIA drivers, kernel-module trees,
and GSP.DAT / MODEL.DAT links inside build/."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

BAREMETAL_DIR = Path(__file__).resolve().parent.parent
MAKEFILE = BAREMETAL_DIR / "Makefile"
TARGET_MK = BAREMETAL_DIR.parent / "targets" / "nvidia-ga10x.mk"


class MakefileCleanTest(unittest.TestCase):
    def make_sandbox(self, tmp):
        root = Path(tmp)
        bm = root / "baremetal"
        targets = root / "targets"
        q35 = bm / "qwen35"
        bm.mkdir()
        targets.mkdir()
        q35.mkdir()
        shutil.copy2(MAKEFILE, bm / "Makefile")
        shutil.copy2(TARGET_MK, targets / "nvidia-ga10x.mk")
        (q35 / "Makefile").write_text(
            "clean:\n\t@touch .qwen35_cleaned\n", encoding="utf-8"
        )
        return bm

    def test_clean_preserves_nvidia_downloads_and_removes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            bm = self.make_sandbox(tmp)
            b = bm / "build"
            b.mkdir()

            # User-downloaded NVIDIA drivers / kernel sources / firmware & model links
            nv_fw = b / "NVIDIA-Linux-x86_64-610.43.02" / "firmware" / "gsp_ga10x.bin"
            nv_fw.parent.mkdir(parents=True)
            nv_fw.write_bytes(b"gsp-blob")

            nv_run = b / "NVIDIA-Linux-x86_64-610.43.02.run"
            nv_run.write_bytes(b"installer")

            ogkm = b / "open-gpu-kernel-modules-610.43.02" / "README"
            ogkm.parent.mkdir(parents=True)
            ogkm.write_text("ogkm", encoding="utf-8")

            gsp_link = b / "GSP.DAT"
            gsp_link.symlink_to(nv_fw)
            model_link = b / "MODEL.DAT"
            model_link.symlink_to(ogkm)

            # Generated build outputs (files, dotfiles, and subdirs)
            outputs = [
                b / "BOOTX64.EFI",
                b / "BOOTX64_QWEN35.EFI",
                b / "r610_rpc.o",
                b / "libgpu.so",
                b / "test_arp",
                b / "ga102_blobs.inc",
                b / "nasm.flags",
                b / ".gsp-chip-GA102",
                b / "usbmsc" / "BOOTX64.EFI",
            ]
            for p in outputs:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"generated")

            subprocess.run(["make", "-C", str(bm), "clean"], check=True)

            # qwen35 clean must have been invoked
            self.assertTrue((bm / "qwen35" / ".qwen35_cleaned").exists())

            # Every generated output must be gone
            for p in outputs:
                self.assertFalse(p.exists(), f"Expected clean to remove {p}")
            self.assertFalse((b / "usbmsc").exists())

            # Every user-downloaded NVIDIA artifact & firmware/model link must survive
            self.assertTrue(nv_fw.exists(), "clean deleted NVIDIA-Linux-* firmware")
            self.assertEqual(nv_fw.read_bytes(), b"gsp-blob")
            self.assertTrue(nv_run.exists(), "clean deleted NVIDIA *.run installer")
            self.assertTrue(ogkm.exists(), "clean deleted open-gpu-kernel-modules-*")
            self.assertTrue(gsp_link.is_symlink(), "clean deleted GSP.DAT")
            self.assertTrue(model_link.is_symlink(), "clean deleted MODEL.DAT")

    def test_clean_when_build_missing_and_distclean(self):
        with tempfile.TemporaryDirectory() as tmp:
            bm = self.make_sandbox(tmp)
            # Clean with no build/ directory should succeed cleanly
            subprocess.run(["make", "-C", str(bm), "clean"], check=True)
            self.assertTrue((bm / "qwen35" / ".qwen35_cleaned").exists())

            # distclean removes build/ completely including downloaded artifacts
            b = bm / "build"
            (b / "NVIDIA-Linux-x86_64-610.43.02").mkdir(parents=True)
            subprocess.run(["make", "-C", str(bm), "distclean"], check=True)
            self.assertFalse(b.exists())


if __name__ == "__main__":
    unittest.main()
