#!/usr/bin/env python3
"""Host TDD tests for suffix_draft.inc (6-gram + cursor CPU SuffixDrafter)."""
import ctypes
import sys
import unittest
from pathlib import Path

LIB = ctypes.CDLL(str(Path(sys.argv.pop(1)).resolve()))
LIB.t_suffix_reset.argtypes = []
LIB.t_suffix_reset.restype = None
LIB.t_suffix_propose.argtypes = [
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint64,
]
LIB.t_suffix_propose.restype = ctypes.c_uint32
LIB.t_suffix_hits.argtypes = []
LIB.t_suffix_hits.restype = ctypes.c_uint64
LIB.t_suffix_toks.argtypes = []
LIB.t_suffix_toks.restype = ctypes.c_uint64


def propose(hist, max_k=3, vocab=248320):
    arr = (ctypes.c_uint32 * len(hist))(*hist) if hist else None
    out = (ctypes.c_uint32 * max(1, max_k))()
    n = LIB.t_suffix_propose(arr, len(hist), max_k, out, vocab)
    return [out[i] for i in range(n)]


class SuffixDrafterTests(unittest.TestCase):
    def setUp(self):
        LIB.t_suffix_reset()

    def test_empty_and_short_history(self):
        self.assertEqual(propose([], 3), [])
        self.assertEqual(propose([10], 3), [])
        self.assertEqual(propose([10, 20, 30], 0), [])
        self.assertEqual(propose([10, 20, 30], 3, vocab=0), [])

    def test_basic_2gram_and_6gram_code_repetition(self):
        # Code pattern repeated: [1,2,3,4,5,6, 77,88,99, ..., 1,2,3,4,5,6] -> drafts [77,88,99]
        hist = [1, 2, 3, 4, 5, 6, 77, 88, 99, 500, 501, 1, 2, 3, 4, 5, 6]
        self.assertEqual(propose(hist, 3), [77, 88, 99])
        self.assertEqual(LIB.t_suffix_hits(), 1)
        self.assertEqual(LIB.t_suffix_toks(), 3)

    def test_prefers_longest_match_over_shorter_recent_match(self):
        # Earlier 4-gram [10,20,30,40] -> [111,112]; later 2-gram [30,40] -> [222,223]
        hist = [10, 20, 30, 40, 111, 112, 999, 30, 40, 222, 223, 888, 10, 20, 30, 40]
        self.assertEqual(propose(hist, 2), [111, 112])

    def test_tiebreaks_equal_length_by_most_recent(self):
        # Two 3-grams [10,20,30]: older -> [111], newer -> [222]
        hist = [10, 20, 30, 111, 999, 10, 20, 30, 222, 888, 10, 20, 30]
        self.assertEqual(propose(hist, 1), [222])

    def test_cursor_continuation_across_rounds(self):
        # First round matches [1,2,3] -> [4,5,6]; after accepting [4,5], next round continues [6,7,8]
        base = [1, 2, 3, 4, 5, 6, 7, 8, 9, 500, 501]
        self.assertEqual(propose(base + [1, 2, 3], 3), [4, 5, 6])
        self.assertEqual(propose(base + [1, 2, 3, 4, 5], 3), [6, 7, 8])
        self.assertEqual(LIB.t_suffix_hits(), 2)

    def test_window_bound_4096_ignores_ancient_match(self):
        # Pattern buried > 4096 tokens ago must not exceed bounded lookback window
        ancient = [11, 22, 33, 44, 55, 66, 777]
        filler = [1000 + (i % 900) for i in range(4200)]
        hist = ancient + filler + [11, 22, 33, 44, 55, 66]
        self.assertEqual(propose(hist, 1), [])

    def test_vocab_bounds_stops_before_invalid_token(self):
        # Continuation contains out-of-vocab token 999999 -> must stop before it
        hist = [1, 2, 3, 42, 999999, 43, 500, 1, 2, 3]
        self.assertEqual(propose(hist, 3, vocab=1000), [42])


if __name__ == "__main__":
    unittest.main()
