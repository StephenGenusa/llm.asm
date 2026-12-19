"""drivers/usb_storage/rtc.inc: UEFI RTC wall-clock -> DOS FAT timestamps.

Runs the real assembly implementation in-process (build/librtc_test.so).

    python3 tests/test_rtc.py build/librtc_test.so
"""
import ctypes
import datetime
import struct
import sys
import unittest

LIB = ctypes.CDLL(sys.argv.pop(1))

LIB.t_is_leap.argtypes = [ctypes.c_uint]
LIB.t_days_in_month.argtypes = [ctypes.c_uint, ctypes.c_uint]
LIB.t_efi_to_sec.argtypes = [ctypes.c_char_p]
LIB.t_efi_to_sec.restype = ctypes.c_uint64
LIB.t_sec_to_dos.argtypes = [ctypes.c_uint64]
LIB.t_sec_to_dos.restype = ctypes.c_uint32
LIB.t_init_from_efi.argtypes = [ctypes.c_char_p]
LIB.t_stamp_at.argtypes = [ctypes.c_uint64]
LIB.t_stamp_at.restype = ctypes.c_uint32
LIB.t_get_fat_stamp.restype = ctypes.c_uint32
LIB.t_set_fat_stamp.argtypes = [ctypes.c_uint32]
LIB.t_get_boot_sec.restype = ctypes.c_uint64
LIB.t_set_tsc_state.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
LIB.t_guard_ptr.argtypes = [ctypes.c_int]
LIB.t_guard_ptr.restype = ctypes.c_void_p
LIB.t_sec_to_ymd.argtypes = [ctypes.c_uint64]
LIB.t_sec_to_ymd.restype = ctypes.c_uint32
LIB.t_sec_to_hms.argtypes = [ctypes.c_uint64]
LIB.t_sec_to_hms.restype = ctypes.c_uint32
LIB.t_now_ymd.restype = ctypes.c_uint32
LIB.t_now_hms.restype = ctypes.c_uint32

EPOCH_1980 = datetime.datetime(1980, 1, 1, 0, 0, 0)


def make_efi_time(year, month, day, hour, minute, second, ns=0, tz=2047, dst=0):
    raw = struct.pack("<HBBBBBBIhBB", year, month, day, hour, minute, second, 0, ns, tz, dst, 0)
    assert len(raw) == 16
    return raw


def expected_dos(year, month, day, hour, minute, second):
    date = ((year - 1980) << 9) | (month << 5) | day
    time = (hour << 11) | (minute << 5) | (second // 2)
    return (date << 16) | time


def decode_dos(stamp):
    date = stamp >> 16
    time = stamp & 0xFFFF
    return (
        ((date >> 9) & 0x7F) + 1980,
        (date >> 5) & 0x0F,
        date & 0x1F,
        (time >> 11) & 0x1F,
        (time >> 5) & 0x3F,
        (time & 0x1F) * 2,
    )


class RtcTests(unittest.TestCase):
    def setUp(self):
        LIB.t_reset()

    def tearDown(self):
        for i in (0, 1):
            self.assertEqual(ctypes.string_at(LIB.t_guard_ptr(i), 64), bytes(64))

    def test_leap_years_and_days_in_month(self):
        for y, want in ((1980, 1), (1999, 0), (2000, 1), (2024, 1), (2026, 0), (2028, 1), (2100, 0), (2104, 1)):
            self.assertEqual(LIB.t_is_leap(y), want, y)
        self.assertEqual(LIB.t_days_in_month(2026, 2), 28)
        self.assertEqual(LIB.t_days_in_month(2028, 2), 29)
        self.assertEqual(LIB.t_days_in_month(2000, 2), 29)
        self.assertEqual(LIB.t_days_in_month(2100, 2), 28)
        self.assertEqual(LIB.t_days_in_month(2026, 4), 30)
        self.assertEqual(LIB.t_days_in_month(2026, 12), 31)
        self.assertEqual(LIB.t_days_in_month(2026, 0), 0)
        self.assertEqual(LIB.t_days_in_month(2026, 13), 0)

    def test_efi_to_sec_roundtrip_and_boundaries(self):
        cases = [
            (1980, 1, 1, 0, 0, 0),
            (1980, 2, 29, 12, 34, 56),
            (2000, 2, 29, 23, 59, 58),
            (2000, 3, 1, 0, 0, 0),
            (2026, 12, 18, 16, 20, 41),
            (2028, 2, 29, 8, 15, 30),
            (2100, 2, 28, 23, 59, 59),
            (2100, 3, 1, 0, 0, 0),
            (2107, 12, 31, 23, 59, 59),
        ]
        for y, mo, d, h, mi, s in cases:
            raw = make_efi_time(y, mo, d, h, mi, s)
            sec = LIB.t_efi_to_sec(raw)
            self.assertEqual(LIB.t_efi_valid(), 1, (y, mo, d))
            want_sec = int((datetime.datetime(y, mo, d, h, mi, s) - EPOCH_1980).total_seconds())
            self.assertEqual(sec, want_sec, (y, mo, d, h, mi, s))
            dos = LIB.t_sec_to_dos(sec)
            self.assertEqual(dos, expected_dos(y, mo, d, h, mi, s), (y, mo, d, h, mi, s))
            self.assertEqual(decode_dos(dos), (y, mo, d, h, mi, s & ~1))

    def test_invalid_efi_times_rejected(self):
        bad = [
            (1979, 12, 31, 23, 59, 59),  # before FAT epoch
            (2108, 1, 1, 0, 0, 0),       # past 7-bit DOS year
            (2026, 0, 1, 0, 0, 0),
            (2026, 13, 1, 0, 0, 0),
            (2026, 1, 0, 0, 0, 0),
            (2026, 2, 29, 0, 0, 0),      # 2026 is not leap
            (2100, 2, 29, 0, 0, 0),      # 2100 is not leap
            (2026, 4, 31, 0, 0, 0),
            (2026, 1, 1, 24, 0, 0),
            (2026, 1, 1, 0, 60, 0),
            (2026, 1, 1, 0, 0, 60),
        ]
        for tup in bad:
            LIB.t_set_fat_stamp(0x12345678)
            rc = LIB.t_init_from_efi(make_efi_time(*tup))
            self.assertEqual(rc, 0, tup)
            self.assertEqual(LIB.t_get_valid(), 0, tup)
            self.assertEqual(LIB.t_get_fat_stamp(), 0, tup)

    def test_rollovers_across_midnight_leap_day_year_and_clamp(self):
        # 2028-02-28 23:59:50 + 20s -> 2028-02-29 00:00:10; + 86420s -> 2028-03-01 00:00:10
        self.assertEqual(LIB.t_init_from_efi(make_efi_time(2028, 2, 28, 23, 59, 50)), 1)
        self.assertEqual(decode_dos(LIB.t_stamp_at(20)), (2028, 2, 29, 0, 0, 10))
        self.assertEqual(decode_dos(LIB.t_stamp_at(86420)), (2028, 3, 1, 0, 0, 10))

        # 2100-02-28 23:59:58 + 2s -> 2100-03-01 00:00:00 (2100 is non-leap!)
        self.assertEqual(LIB.t_init_from_efi(make_efi_time(2100, 2, 28, 23, 59, 58)), 1)
        self.assertEqual(decode_dos(LIB.t_stamp_at(2)), (2100, 3, 1, 0, 0, 0))

        # Year rollover: 2026-12-31 23:59:58 + 4s -> 2027-01-01 00:00:02
        self.assertEqual(LIB.t_init_from_efi(make_efi_time(2026, 12, 31, 23, 59, 58)), 1)
        self.assertEqual(decode_dos(LIB.t_stamp_at(4)), (2027, 1, 1, 0, 0, 2))

        # Clamp at 2107-12-31 23:59:58 even on huge elapsed_sec / u64 wrap
        self.assertEqual(decode_dos(LIB.t_sec_to_dos(1 << 60)), (2107, 12, 31, 23, 59, 58))
        self.assertEqual(decode_dos(LIB.t_stamp_at((1 << 64) - 1)), (2107, 12, 31, 23, 59, 58))

    def test_sync_fat_stamp_preserves_regs_and_handles_invalid_or_backward_tsc(self):
        # When rtc_valid == 0, sync must leave fat_stamp untouched
        LIB.t_set_fat_stamp(0x5C210000)
        self.assertEqual(LIB.t_sync_preserves_regs(), 1)
        self.assertEqual(LIB.t_get_fat_stamp(), 0x5C210000)

        # Valid RTC with boot_tsc way in the future (backward TSC) -> clamps elapsed to 0
        self.assertEqual(LIB.t_init_from_efi(make_efi_time(2026, 12, 18, 16, 30, 12)), 1)
        LIB.t_set_tsc_state((1 << 64) - 1, 2500000)
        self.assertEqual(LIB.t_sync_preserves_regs(), 1)
        self.assertEqual(decode_dos(LIB.t_get_fat_stamp()), (2026, 12, 18, 16, 30, 12))

        # Valid RTC with boot_tsc = 0 -> real RDTSC advances past boot_sec cleanly
        LIB.t_set_tsc_state(0, 2500000)
        LIB.t_sync_fat_stamp()
        self.assertGreaterEqual(LIB.t_get_fat_stamp(), expected_dos(2026, 12, 18, 16, 30, 12))

    def test_every_month_boundary_1980_to_2107(self):
        for y in range(1980, 2108):
            for mo in range(1, 13):
                raw = make_efi_time(y, mo, 1, 12, 30, 44)
                sec = LIB.t_efi_to_sec(raw)
                self.assertEqual(LIB.t_efi_valid(), 1, (y, mo))
                want = int((datetime.datetime(y, mo, 1, 12, 30, 44) - EPOCH_1980).total_seconds())
                self.assertEqual(sec, want, (y, mo))
                self.assertEqual(decode_dos(LIB.t_sec_to_dos(sec)), (y, mo, 1, 12, 30, 44))

    def test_ymd_and_hms_exact_one_second_resolution(self):
        # Invalid RTC returns 0 for both rtc_now_ymd and rtc_now_hms
        self.assertEqual(LIB.t_now_ymd(), 0)
        self.assertEqual(LIB.t_now_hms(), 0)

        cases = [
            (1980, 1, 1, 0, 0, 0),
            (2026, 12, 19, 12, 53, 41),  # odd second preserved!
            (2028, 2, 29, 23, 59, 59),
            (2100, 3, 1, 0, 0, 1),
            (2107, 12, 31, 23, 59, 59),
        ]
        for y, mo, d, h, mi, s in cases:
            sec = LIB.t_efi_to_sec(make_efi_time(y, mo, d, h, mi, s))
            self.assertEqual(LIB.t_sec_to_ymd(sec), y * 10000 + mo * 100 + d)
            self.assertEqual(LIB.t_sec_to_hms(sec), h * 10000 + mi * 100 + s)

        # Clamp past 2107-12-31 23:59:59
        self.assertEqual(LIB.t_sec_to_ymd(1 << 60), 21071231)
        self.assertEqual(LIB.t_sec_to_hms(1 << 60), 235959)

        # Backward TSC clamps elapsed_sec to 0, returning exact boot time
        self.assertEqual(LIB.t_init_from_efi(make_efi_time(2026, 12, 19, 9, 5, 7)), 1)
        LIB.t_set_tsc_state((1 << 64) - 1, 2500000)
        self.assertEqual(LIB.t_now_ymd(), 20261219)
        self.assertEqual(LIB.t_now_hms(), 90507)


if __name__ == "__main__":
    unittest.main()
