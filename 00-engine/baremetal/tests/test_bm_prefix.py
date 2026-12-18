"""qwen35/bm_prefix.inc: bare-metal system-prompt prefix snapshot controller.

Runs the real assembly implementation in-process (build/libbm_prefix_test.so)
against a CPU-memory copy backend for both Qwen3.5/3.6 and Qwen4 (with MTP).

    python3 tests/test_bm_prefix.py build/libbm_prefix_test.so
"""
import ctypes
import sys
import unittest

LIB = ctypes.CDLL(sys.argv.pop(1))

LIB.t_setup.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint32]
LIB.t_prefix_pick_len.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
LIB.t_prefix_pick_len.restype = ctypes.c_uint64
LIB.t_prefix_prefill.argtypes = [ctypes.c_void_p, ctypes.c_uint64]

LIB.t_set_position.argtypes = [ctypes.c_uint64]
LIB.t_get_position.restype = ctypes.c_uint64
LIB.t_get_prefix_vram.restype = ctypes.c_uint64
LIB.t_get_prefix_count.restype = ctypes.c_uint64
LIB.t_get_prefix_hits.restype = ctypes.c_uint64
LIB.t_get_prefix_saves.restype = ctypes.c_uint64
LIB.t_get_head_in.restype = ctypes.c_uint64
LIB.t_get_ple_prev.restype = ctypes.c_uint64
LIB.t_get_mtp_pos.restype = ctypes.c_uint64
LIB.t_set_alloc_fail.argtypes = [ctypes.c_int]
LIB.t_get_alloc_bytes.restype = ctypes.c_uint64
LIB.t_get_pf_first_tok.argtypes = [ctypes.c_int]
LIB.t_get_pf_first_tok.restype = ctypes.c_uint32
LIB.t_get_pf_total_toks.restype = ctypes.c_uint64
LIB.t_check_live_state.argtypes = [ctypes.c_uint32]
LIB.t_get_hist_tok.argtypes = [ctypes.c_int]
LIB.t_get_hist_tok.restype = ctypes.c_uint32
LIB.t_guard_ptr.argtypes = [ctypes.c_int]
LIB.t_guard_ptr.restype = ctypes.c_void_p

TOK_END = 151645


def u32_arr(seq):
    return (ctypes.c_uint32 * len(seq))(*seq)


def make_chat(sys_len, user_toks):
    """Build [sys_toks..., TOK_END, user_toks...]."""
    sys_part = [1000 + i for i in range(sys_len - 1)] + [TOK_END]
    return sys_part + list(user_toks)


class BmPrefixTests(unittest.TestCase):
    def tearDown(self):
        for i in range(3):
            self.assertEqual(
                ctypes.string_at(LIB.t_guard_ptr(i), 64),
                bytes(64),
                f"guard_{i} corrupted",
            )

    def test_pick_len_finds_system_turn_and_aligns_to_128(self):
        LIB.t_setup(1, 1, TOK_END)
        # 300-token system prompt -> floor(300/128)*128 = 256
        ids = u32_arr(make_chat(300, [50, 51, 52]))
        self.assertEqual(LIB.t_prefix_pick_len(ids, len(ids)), 256)

        # Exact multiple (256-token system prompt) -> 256
        ids2 = u32_arr(make_chat(256, [50, 51]))
        self.assertEqual(LIB.t_prefix_pick_len(ids2, len(ids2)), 256)

        # Short system prompt (< 128, e.g. boot smoke test / tools off) -> 0
        ids3 = u32_arr(make_chat(40, [10] * 300))
        self.assertEqual(LIB.t_prefix_pick_len(ids3, len(ids3)), 0)

        # No TOK_END at all -> 0 (non-chat prompt)
        raw = u32_arr([7] * 400)
        self.assertEqual(LIB.t_prefix_pick_len(raw, len(raw)), 0)

        # Capped at BM_PREFIX_MAX (4096)
        huge = u32_arr([10] * 5000 + [TOK_END])
        self.assertEqual(LIB.t_prefix_pick_len(huge, len(huge)), 0)  # TOK_END past 4096

    def test_qwen4_cold_save_and_warm_hit_with_suffix(self):
        LIB.t_setup(1, 1, TOK_END)  # Qwen4 + MTP
        LIB.t_prefix_init()
        # 2 linear layers * (16 + 32) + hc_dim(4) * 40 = 96 + 160 = 256 bytes
        self.assertEqual(LIB.t_get_alloc_bytes(), 256)
        self.assertNotEqual(LIB.t_get_prefix_vram(), 0)

        # Turn 1 (cold): 300-token system prompt + 40-token user turn = 340 tokens
        t1 = u32_arr(make_chat(300, [2000 + i for i in range(40)]))
        LIB.t_prefix_prefill(t1, len(t1))
        self.assertEqual(LIB.t_get_position(), 340)
        self.assertEqual(LIB.t_get_prefix_count(), 256)
        self.assertEqual(LIB.t_get_prefix_saves(), 1)
        self.assertEqual(LIB.t_get_prefix_hits(), 0)
        # Split into 2 bm_prefill_ids calls: [0..256) then [256..340)
        self.assertEqual(LIB.t_get_pf_calls(), 2)
        self.assertEqual(LIB.t_get_pf_first_tok(0), t1[0])
        self.assertEqual(LIB.t_get_pf_first_tok(1), t1[256])
        self.assertEqual(LIB.t_get_pf_total_toks(), 340)

        # Simulate /compact or /clear: reset position=0 and scramble live VRAM state
        LIB.t_set_position(0)
        LIB.t_corrupt_live_state()

        # Turn 2 after /compact: SAME 300-token system prompt + DIFFERENT 60-token checkpoint!
        t2 = u32_arr(make_chat(300, [9000 + i for i in range(60)]))
        LIB.t_prefix_prefill(t2, len(t2))
        self.assertEqual(LIB.t_get_prefix_hits(), 1)
        self.assertEqual(LIB.t_get_position(), 360)
        # Only suffix [256..360) = 104 tokens were prefilled (NOT the 256 cached tokens!)
        self.assertEqual(LIB.t_get_pf_calls(), 3)
        self.assertEqual(LIB.t_get_pf_first_tok(2), t2[256])
        self.assertEqual(LIB.t_get_pf_total_toks(), 340 + 104)
        # sample_history[0..255] restored identically + suffix [256..359] appended
        self.assertEqual(LIB.t_get_hist_tok(0), t2[0])
        self.assertEqual(LIB.t_get_hist_tok(255), t2[255])
        self.assertEqual(LIB.t_get_hist_tok(256), t2[256])
        self.assertEqual(LIB.t_get_hist_tok(359), t2[359])

    def test_qwen4_exact_length_hit_restores_all_state_and_mtp(self):
        LIB.t_setup(1, 1, TOK_END)
        LIB.t_prefix_init()
        exact = u32_arr(make_chat(256, []))
        LIB.t_prefix_prefill(exact, 256)
        self.assertEqual(LIB.t_get_prefix_count(), 256)
        self.assertEqual(LIB.t_get_pf_calls(), 1)

        LIB.t_set_position(0)
        LIB.t_corrupt_live_state()
        LIB.t_prefix_prefill(exact, 256)

        self.assertEqual(LIB.t_get_prefix_hits(), 1)
        self.assertEqual(LIB.t_get_pf_calls(), 1)  # ZERO prefill calls on exact hit!
        self.assertEqual(LIB.t_get_position(), 256)
        self.assertEqual(LIB.t_get_ple_prev(), 0xdeadbeef12345678)
        self.assertEqual(LIB.t_get_mtp_pos(), 255)
        self.assertEqual(LIB.t_get_mtp_has_r(), 1)
        self.assertEqual(LIB.t_get_mtp_q_tail(), 0)
        self.assertEqual(LIB.t_check_live_state(exact[255]), 1)

    def test_qwen35_non_qwen4_save_and_restore(self):
        LIB.t_setup(0, 0, TOK_END)  # Qwen3.5 / 3.6 (is_qwen4=0)
        LIB.t_prefix_init()
        # 2 linear layers * (16 + 32) + dim(8) * 4 = 96 + 32 = 128 bytes
        self.assertEqual(LIB.t_get_alloc_bytes(), 128)
        self.assertNotEqual(LIB.t_get_prefix_vram(), 0)

        exact = u32_arr(make_chat(256, []))
        LIB.t_prefix_prefill(exact, 256)
        self.assertEqual(LIB.t_get_prefix_count(), 256)

        LIB.t_set_position(0)
        LIB.t_corrupt_live_state()
        LIB.t_prefix_prefill(exact, 256)
        self.assertEqual(LIB.t_get_prefix_hits(), 1)
        self.assertEqual(LIB.t_get_pf_calls(), 1)
        self.assertEqual(LIB.t_check_live_state(exact[255]), 1)

    def test_miss_invalidates_stale_prefix_and_resaves_new_prompt(self):
        LIB.t_setup(1, 0, TOK_END)
        LIB.t_prefix_init()
        p1 = u32_arr(make_chat(300, [1, 2, 3]))
        LIB.t_prefix_prefill(p1, len(p1))
        self.assertEqual(LIB.t_get_prefix_count(), 256)

        # Short cold prompt (<128 sys) overwrites KV rows 0..N -> MUST invalidate cached prefix!
        LIB.t_set_position(0)
        short = u32_arr(make_chat(30, [9, 9]))
        LIB.t_prefix_prefill(short, len(short))
        self.assertEqual(LIB.t_get_prefix_count(), 0)
        self.assertEqual(LIB.t_get_prefix_hits(), 0)

        # New long system prompt (e.g. after /effort high) saves fresh snapshot
        LIB.t_set_position(0)
        p2 = u32_arr([5555] + make_chat(300, [4, 5])[1:])
        LIB.t_prefix_prefill(p2, len(p2))
        self.assertEqual(LIB.t_get_prefix_count(), 256)
        self.assertEqual(LIB.t_get_prefix_saves(), 2)

        # Next turn with p2 hits!
        LIB.t_set_position(0)
        p2b = u32_arr(list(p2[:300]) + [77, 78, 79])
        LIB.t_prefix_prefill(p2b, len(p2b))
        self.assertEqual(LIB.t_get_prefix_hits(), 1)

    def test_continuation_prefill_and_oom_fallback(self):
        # Continuation (position > 0) must bypass prefix logic completely
        LIB.t_setup(1, 0, TOK_END)
        LIB.t_prefix_init()
        LIB.t_set_position(500)
        cont = u32_arr(make_chat(300, [1]))
        LIB.t_prefix_prefill(cont, len(cont))
        self.assertEqual(LIB.t_get_position(), 500 + len(cont))
        self.assertEqual(LIB.t_get_prefix_saves(), 0)
        self.assertEqual(LIB.t_get_prefix_hits(), 0)

        # OOM during prefix_init -> graceful cold fallback
        LIB.t_setup(1, 0, TOK_END)
        LIB.t_set_alloc_fail(1)
        LIB.t_prefix_init()
        self.assertEqual(LIB.t_get_prefix_vram(), 0)
        p = u32_arr(make_chat(300, [1, 2]))
        LIB.t_prefix_prefill(p, len(p))
        self.assertEqual(LIB.t_get_position(), len(p))
        self.assertEqual(LIB.t_get_prefix_saves(), 0)


if __name__ == "__main__":
    unittest.main()
