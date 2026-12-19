#!/usr/bin/env python3
"""Host TDD tests for per-SKU SM counts in AD10x (RTX 40xx) and GA10x (RTX 30xx) PCI tables."""
import ctypes
import sys
import unittest
from pathlib import Path

LIB_AD10X = ctypes.CDLL(str(Path(sys.argv.pop(1)).resolve()))
LIB_GA10X = ctypes.CDLL(str(Path(sys.argv.pop(1)).resolve()))

for lib in (LIB_AD10X, LIB_GA10X):
    lib.t_match_sm_count.argtypes = [ctypes.c_uint32]
    lib.t_match_sm_count.restype = ctypes.c_int32


def pci_id(dev_id, vendor_id=0x10DE):
    return (dev_id << 16) | vendor_id


class BaremetalSmCountTests(unittest.TestCase):
    def test_ad10x_sm_counts(self):
        expected = {
            0x2684: 128,  # RTX 4090 (AD102)
            0x26B9: 142,  # L40S (AD102)
            0x27B8: 58,   # L4 (AD104)
        }
        for dev, sms in expected.items():
            self.assertEqual(LIB_AD10X.t_match_sm_count(pci_id(dev)), sms, f"AD10x 0x{dev:04x}")
        self.assertEqual(LIB_AD10X.t_match_sm_count(pci_id(0xFFFF)), -1)

    def test_ga10x_sm_counts(self):
        expected = {
            0x2204: 82,   # RTX 3090
            0x2203: 84,   # RTX 3090 Ti
            0x2208: 80,   # RTX 3080 Ti
            0x220A: 70,   # RTX 3080 12G
            0x2206: 68,   # RTX 3080
            0x2216: 68,   # RTX 3080 LHR
            0x2230: 84,   # RTX A6000
            0x2231: 64,   # RTX A5000
            0x2232: 56,   # RTX A4500
            0x2235: 84,   # NVIDIA A40
            0x2482: 48,   # RTX 3070 Ti
            0x2484: 46,   # RTX 3070
            0x2488: 46,   # RTX 3070 LHR
            0x2486: 38,   # RTX 3060 Ti
            0x2489: 38,   # RTX 3060 Ti LHR
            0x24B0: 48,   # RTX A4000
            0x2503: 28,   # RTX 3060
            0x2504: 28,   # RTX 3060 LHR
            0x25A2: 16,   # RTX 3050 Mobile
            0x249C: 48,   # RTX 3080 Laptop
        }
        for dev, sms in expected.items():
            self.assertEqual(LIB_GA10X.t_match_sm_count(pci_id(dev)), sms, f"GA10x 0x{dev:04x}")
        self.assertEqual(LIB_GA10X.t_match_sm_count(pci_id(0xFFFF)), -1)


if __name__ == "__main__":
    unittest.main()
