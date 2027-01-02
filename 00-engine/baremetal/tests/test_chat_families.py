#!/usr/bin/env python3
"""Unit tests for os/chat_families.inc (all 9 bare-metal chat families)."""
import ctypes
import sys

# LLM_INFO_* offsets (hal/llm_ops.inc)
LLM_INFO_TOK_IM_START = 48
LLM_INFO_TOK_IM_END   = 52
LLM_INFO_TOK_THINK_S  = 56
LLM_INFO_TOK_THINK_E  = 60
LLM_INFO_TOK_TR_OPEN  = 96
LLM_INFO_TOK_TR_CLOSE = 100
LLM_INFO_TOK_BOS      = 104
LLM_INFO_TOK_EOS      = 108
LLM_INFO_TOK_MESSAGE  = 112
LLM_INFO_TOK_TURN_END = 116

# Family IDs
FAM_QWEN_CHATML = 0
FAM_LLAMA3      = 1
FAM_GEMMA       = 2
FAM_DEEPSEEK    = 3
FAM_QWEN4       = 4
FAM_MUSE        = 5
FAM_HARMONY     = 6
FAM_MISTRAL     = 7
FAM_PHI4        = 8

# Roles
ROLE_SYSTEM    = 0
ROLE_USER      = 1
ROLE_ASSISTANT = 2


def enc(s: str) -> list[int]:
    """Mirror native_chat_families.asm mock_encode (ASCII byte b -> 0x10000 + b)."""
    return [0x10000 + b for b in s.encode("utf-8")]


def fmt_toks(toks: list[int]) -> str:
    out = []
    buf = []
    for t in toks:
        if 0x10000 <= t <= 0x100FF:
            buf.append(chr(t - 0x10000))
        else:
            if buf:
                out.append(repr("".join(buf)))
                buf.clear()
            out.append(f"<{t}>")
    if buf:
        out.append(repr("".join(buf)))
    return "[" + ", ".join(out) + "]"


class Harness:
    def __init__(self, so_path: str):
        lib = ctypes.CDLL(so_path)
        self.lib = lib

        lib.t_cf_reset_info.argtypes = []
        lib.t_cf_reset_info.restype = None

        lib.t_cf_set_field.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        lib.t_cf_set_field.restype = None

        lib.t_cf_select.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        lib.t_cf_select.restype = ctypes.c_void_p

        lib.t_cf_by_id.argtypes = [ctypes.c_uint32]
        lib.t_cf_by_id.restype = ctypes.c_void_p

        lib.t_cf_fam_id.argtypes = [ctypes.c_void_p]
        lib.t_cf_fam_id.restype = ctypes.c_uint32

        lib.t_cf_fam_name.argtypes = [ctypes.c_void_p]
        lib.t_cf_fam_name.restype = ctypes.c_char_p

        lib.t_cf_emit_turn.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p,
            ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64,
        ]
        lib.t_cf_emit_turn.restype = ctypes.c_uint64

        lib.t_cf_emit_asst_open.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64,
        ]
        lib.t_cf_emit_asst_open.restype = ctypes.c_uint64

        lib.t_cf_emit_turn_close.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64,
        ]
        lib.t_cf_emit_turn_close.restype = ctypes.c_uint64

        lib.t_cf_emit_tool_resp.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64, ctypes.c_uint32,
        ]
        lib.t_cf_emit_tool_resp.restype = ctypes.c_uint64

    def set_toks(self, **kw):
        self.lib.t_cf_reset_info()
        mapping = {
            "im_start": LLM_INFO_TOK_IM_START,
            "im_end": LLM_INFO_TOK_IM_END,
            "think_s": LLM_INFO_TOK_THINK_S,
            "think_e": LLM_INFO_TOK_THINK_E,
            "tr_open": LLM_INFO_TOK_TR_OPEN,
            "tr_close": LLM_INFO_TOK_TR_CLOSE,
            "bos": LLM_INFO_TOK_BOS,
            "eos": LLM_INFO_TOK_EOS,
            "message": LLM_INFO_TOK_MESSAGE,
            "turn_end": LLM_INFO_TOK_TURN_END,
        }
        for k, v in kw.items():
            self.lib.t_cf_set_field(mapping[k], v)

    def select(self, arch: str, name: str, hint: int = 0):
        ptr = self.lib.t_cf_select(arch.encode(), name.encode(), hint)
        return ptr, self.lib.t_cf_fam_id(ptr), self.lib.t_cf_fam_name(ptr).decode()

    def by_id(self, fid: int):
        ptr = self.lib.t_cf_by_id(fid)
        return ptr, self.lib.t_cf_fam_id(ptr), self.lib.t_cf_fam_name(ptr).decode()

    def emit_turn(self, fam, role: int, text: str, cap: int = 256) -> list[int]:
        buf = (ctypes.c_uint32 * (cap + 4))(*([0xDEADBEEF] * (cap + 4)))
        b = text.encode("utf-8")
        n = self.lib.t_cf_emit_turn(fam, role, b, len(b), buf, cap)
        assert n <= cap, f"overflow: {n} > {cap}"
        for i in range(cap, cap + 4):
            assert buf[i] == 0xDEADBEEF, f"guard canary clobbered at {i}"
        return [buf[i] for i in range(n)]

    def emit_asst_open(self, fam, no_think: int = 0, cap: int = 256) -> list[int]:
        buf = (ctypes.c_uint32 * (cap + 4))(*([0xDEADBEEF] * (cap + 4)))
        n = self.lib.t_cf_emit_asst_open(fam, no_think, buf, cap)
        assert n <= cap, f"overflow: {n} > {cap}"
        for i in range(cap, cap + 4):
            assert buf[i] == 0xDEADBEEF, f"guard canary clobbered at {i}"
        return [buf[i] for i in range(n)]

    def emit_turn_close(self, fam, cap: int = 256) -> list[int]:
        buf = (ctypes.c_uint32 * (cap + 4))(*([0xDEADBEEF] * (cap + 4)))
        n = self.lib.t_cf_emit_turn_close(fam, buf, cap)
        assert n <= cap, f"overflow: {n} > {cap}"
        for i in range(cap, cap + 4):
            assert buf[i] == 0xDEADBEEF, f"guard canary clobbered at {i}"
        return [buf[i] for i in range(n)]

    def emit_tool_resp(self, fam, resp: str, no_think: int = 0, cap: int = 256) -> list[int]:
        buf = (ctypes.c_uint32 * (cap + 4))(*([0xDEADBEEF] * (cap + 4)))
        b = resp.encode("utf-8")
        n = self.lib.t_cf_emit_tool_resp(fam, b, len(b), buf, cap, no_think)
        assert n <= cap, f"overflow: {n} > {cap}"
        for i in range(cap, cap + 4):
            assert buf[i] == 0xDEADBEEF, f"guard canary clobbered at {i}"
        return [buf[i] for i in range(n)]


def check_eq(label: str, got: list[int], exp: list[int]):
    assert got == exp, f"{label}:\n  got: {fmt_toks(got)}\n  exp: {fmt_toks(exp)}"


def test_select(h: Harness):
    cases = [
        ("qwen35moe", "Qwen3.6-35B-A3B", 0, FAM_QWEN_CHATML, "qwen3_chatml"),
        ("qwen35", "OrcaSAQ-2-27B-Uncensored", 0, FAM_QWEN_CHATML, "qwen3_chatml"),
        ("qwen4exp", "Qwen4-35B-A3B", 0, FAM_QWEN4, "qwen4_chatml"),
        ("muse-glimmer", "Muse-Glimmer-1.5-30B-Uncensored", 5, FAM_MUSE, "muse_spark"),
        ("gpt-oss", "Gpt-Oss-20B", 6, FAM_HARMONY, "harmony"),
        ("gpt-oss", "Gpt-Oss-20B", 0, FAM_HARMONY, "harmony"),
        ("llama", "Mistral Small 3.2 24B Instruct 2506", 7, FAM_MISTRAL, "mistral"),
        ("llama", "Mistral Small 3.2 24B Instruct 2506", 0, FAM_MISTRAL, "mistral"),
        ("mistral3", "Mistral-Small-3.1-24B", 0, FAM_MISTRAL, "mistral"),
        ("llama", "Phi 4", 8, FAM_PHI4, "phi4"),
        ("llama", "Phi 4", 0, FAM_PHI4, "phi4"),
        ("llama", "phi-4-Q4_K_M", 0, FAM_PHI4, "phi4"),
        ("llama", "Llama-3.1-8B-Instruct", 1, FAM_LLAMA3, "llama3"),
        ("llama", "Llama-3.2-3B-Instruct", 0, FAM_LLAMA3, "llama3"),
        ("gemma3", "Medgemma-27B-It", 2, FAM_GEMMA, "gemma"),
        ("deepseek2", "DeepSeek-R1-Distill", 3, FAM_DEEPSEEK, "deepseek"),
        # Vocab-detected hint overrides generic arch="llama" on custom fine-tunes
        ("llama", "Custom-FineTune", FAM_HARMONY, FAM_HARMONY, "harmony"),
        ("llama", "Custom-FineTune", FAM_MISTRAL, FAM_MISTRAL, "mistral"),
        ("llama", "Custom-FineTune", FAM_PHI4, FAM_PHI4, "phi4"),
    ]
    for arch, name, hint, exp_id, exp_name in cases:
        _, fid, fname = h.select(arch, name, hint)
        assert (fid, fname) == (exp_id, exp_name), (
            f"select({arch!r}, {name!r}, {hint}) -> ({fid}, {fname!r}), expected ({exp_id}, {exp_name!r})"
        )

    # Out-of-bounds by_id defaults cleanly to FAM_QWEN_CHATML
    _, fid, fname = h.by_id(99)
    assert (fid, fname) == (FAM_QWEN_CHATML, "qwen3_chatml")


def test_harmony(h: Harness):
    """OpenAI Harmony (gpt-oss-20b): <|start|>=200006, <|message|>=200008, <|end|>=200007, <|return|>=200002."""
    h.set_toks(im_start=200006, im_end=200002, eos=200002, message=200008, turn_end=200007)
    fam, fid, _ = h.select("gpt-oss", "Gpt-Oss-20B", FAM_HARMONY)
    assert fid == FAM_HARMONY

    check_eq("harmony sys",
             h.emit_turn(fam, ROLE_SYSTEM, "sys"),
             [200006] + enc("system") + [200008] + enc("sys") + [200007])
    check_eq("harmony usr",
             h.emit_turn(fam, ROLE_USER, "hi"),
             [200006] + enc("user") + [200008] + enc("hi") + [200007])
    check_eq("harmony ast",
             h.emit_turn(fam, ROLE_ASSISTANT, "ok"),
             [200006] + enc("assistant") + [200008] + enc("ok") + [200007])
    # Assistant open leaves channel open for <|channel|>analysis/final (no <|message|>)
    check_eq("harmony asst_open think",
             h.emit_asst_open(fam, no_think=0),
             [200006] + enc("assistant"))
    check_eq("harmony asst_open no_think",
             h.emit_asst_open(fam, no_think=1),
             [200006] + enc("assistant"))
    # Turn close MUST emit <|end|> (200007), NOT <|return|> (200002)
    check_eq("harmony turn_close",
             h.emit_turn_close(fam),
             [200007])
    check_eq("harmony tool_resp",
             h.emit_tool_resp(fam, '{"ok":1}', no_think=1),
             [200007, 200006] + enc("user") + [200008] + enc('<tool_response>\n{"ok":1}\n</tool_response>') + [200007, 200006] + enc("assistant"))


def test_mistral(h: Harness):
    """Mistral Instruct (Mistral-Small-3.2): <s>=1, </s>=2, [INST]=3, [/INST]=4."""
    h.set_toks(bos=1, eos=2, im_end=2, im_start=3, turn_end=4)
    fam, fid, _ = h.select("llama", "Mistral Small 3.2 24B Instruct 2506", FAM_MISTRAL)
    assert fid == FAM_MISTRAL

    check_eq("mistral sys",
             h.emit_turn(fam, ROLE_SYSTEM, "be brief"),
             [1, 3] + enc("[System] be brief") + [4, 2])
    check_eq("mistral usr",
             h.emit_turn(fam, ROLE_USER, "hello"),
             [3] + enc("hello") + [4])
    check_eq("mistral ast",
             h.emit_turn(fam, ROLE_ASSISTANT, "world"),
             enc("world") + [2])
    # User turn already ended with [/INST], so asst_open emits 0 tokens
    check_eq("mistral asst_open",
             h.emit_asst_open(fam, no_think=0),
             [])
    check_eq("mistral turn_close",
             h.emit_turn_close(fam),
             [2])
    check_eq("mistral tool_resp",
             h.emit_tool_resp(fam, '{"x":2}', no_think=0),
             [2, 3] + enc('<tool_response>\n{"x":2}\n</tool_response>') + [4])


def test_phi4(h: Harness):
    """Phi-4: <|im_start|>=100264, <|im_end|>=100265, <|im_sep|>=100266."""
    h.set_toks(im_start=100264, im_end=100265, eos=100265, message=100266)
    fam, fid, _ = h.select("llama", "Phi 4", FAM_PHI4)
    assert fid == FAM_PHI4

    check_eq("phi4 sys",
             h.emit_turn(fam, ROLE_SYSTEM, "sys"),
             [100264] + enc("system") + [100266] + enc("sys") + [100265])
    check_eq("phi4 usr",
             h.emit_turn(fam, ROLE_USER, "hi"),
             [100264] + enc("user") + [100266] + enc("hi") + [100265])
    check_eq("phi4 ast",
             h.emit_turn(fam, ROLE_ASSISTANT, "yo"),
             [100264] + enc("assistant") + [100266] + enc("yo") + [100265])
    check_eq("phi4 asst_open",
             h.emit_asst_open(fam, no_think=1),
             [100264] + enc("assistant") + [100266])
    check_eq("phi4 turn_close",
             h.emit_turn_close(fam),
             [100265])
    check_eq("phi4 tool_resp",
             h.emit_tool_resp(fam, "ok", no_think=0),
             [100265, 100264] + enc("user") + [100266] + enc("<tool_response>\nok\n</tool_response>") + [100265, 100264] + enc("assistant") + [100266])


def test_llama3(h: Harness):
    """Llama 3: BOS=128000, <|start_header_id|>=128006, <|end_header_id|>=128007, <|eot_id|>=128009."""
    h.set_toks(bos=128000, im_start=128006, message=128007, im_end=128009, eos=128009)
    fam, fid, _ = h.select("llama", "Llama-3.1-8B-Instruct", FAM_LLAMA3)
    assert fid == FAM_LLAMA3

    check_eq("llama3 sys",
             h.emit_turn(fam, ROLE_SYSTEM, "sys"),
             [128000, 128006] + enc("system") + [128007] + enc("\n\nsys") + [128009])
    check_eq("llama3 usr",
             h.emit_turn(fam, ROLE_USER, "hi"),
             [128006] + enc("user") + [128007] + enc("\n\nhi") + [128009])
    check_eq("llama3 asst_open",
             h.emit_asst_open(fam, no_think=0),
             [128006] + enc("assistant") + [128007] + enc("\n\n"))
    check_eq("llama3 turn_close",
             h.emit_turn_close(fam),
             [128009])
    check_eq("llama3 tool_resp",
             h.emit_tool_resp(fam, "res", no_think=0),
             [128009, 128006] + enc("user") + [128007] + enc("\n\n<tool_response>\nres\n</tool_response>") + [128009, 128006] + enc("assistant") + [128007] + enc("\n\n"))

    # Llama 2 / Fimbulvetr (no <|start_header_id|> -> im_start=0, message=0): MUST NOT push token 0 (<unk>)!
    h.set_toks(bos=1, im_start=0, message=0, im_end=2, eos=2)
    got_l2 = h.emit_turn(fam, ROLE_USER, "hi")
    assert 0 not in got_l2, f"Llama2 fallback emitted token 0 (<unk>): {fmt_toks(got_l2)}"
    check_eq("llama2 fallback usr", got_l2, enc("user\n\nhi") + [2])


def test_gemma(h: Harness):
    """Gemma 2/3 / MedGemma: <bos>=2, <start_of_turn>=105, <end_of_turn>=106."""
    h.set_toks(bos=2, im_start=105, im_end=106, eos=1)
    fam, fid, _ = h.select("gemma3", "Medgemma-27B-It", FAM_GEMMA)
    assert fid == FAM_GEMMA

    check_eq("gemma sys",
             h.emit_turn(fam, ROLE_SYSTEM, "med"),
             [2, 105] + enc("user\n[System] med") + [106] + enc("\n"))
    check_eq("gemma usr",
             h.emit_turn(fam, ROLE_USER, "q"),
             [105] + enc("user\nq") + [106] + enc("\n"))
    check_eq("gemma asst_open",
             h.emit_asst_open(fam, no_think=0),
             [105] + enc("model\n"))
    check_eq("gemma turn_close",
             h.emit_turn_close(fam),
             [106] + enc("\n"))


def test_existing_regressions(h: Harness):
    """Zero regressions on Qwen3/3.5/3.6, Qwen4, and Muse-Glimmer."""
    # Qwen3/3.5/3.6
    h.set_toks(im_start=151644, im_end=151645, think_s=151667, think_e=151668, tr_open=151657, tr_close=151658)
    fam, _, _ = h.by_id(FAM_QWEN_CHATML)
    check_eq("qwen usr",
             h.emit_turn(fam, ROLE_USER, "hi"),
             [151644] + enc("user\nhi") + [151645] + enc("\n"))
    check_eq("qwen asst_open think=1",
             h.emit_asst_open(fam, no_think=0),
             [151644] + enc("assistant\n") + [151667] + enc("\n"))
    check_eq("qwen asst_open no_think=1",
             h.emit_asst_open(fam, no_think=1),
             [151644] + enc("assistant\n") + [151667] + enc("\n\n") + [151668] + enc("\n\n"))
    check_eq("qwen tool_resp native",
             h.emit_tool_resp(fam, "r", no_think=1),
             [151645] + enc("\n") + [151644] + enc("user\n") + [151657] + enc("\nr\n") + [151658, 151645] + enc("\n") + [151644] + enc("assistant\n") + [151667] + enc("\n\n") + [151668] + enc("\n\n"))

    # Qwen4
    fam4, _, _ = h.by_id(FAM_QWEN4)
    check_eq("qwen4 asst_open think=1",
             h.emit_asst_open(fam4, no_think=0),
             [151644] + enc("assistant\n") + [151667])
    check_eq("qwen4 asst_open no_think=1",
             h.emit_asst_open(fam4, no_think=1),
             [151644] + enc("assistant\n") + [151667, 151668])
    check_eq("qwen4 tool_resp",
             h.emit_tool_resp(fam4, "r", no_think=1),
             [151645] + enc("\n") + [151644] + enc("tool\nr\n") + [151645] + enc("\n") + [151644] + enc("assistant\n") + [151667, 151668])

    # Muse-Glimmer
    h.set_toks(bos=200000, im_start=200001, message=200002, im_end=200003, eos=200004)
    famm, _, _ = h.by_id(FAM_MUSE)
    check_eq("muse sys",
             h.emit_turn(famm, ROLE_SYSTEM, "s"),
             [200000, 200001] + enc("system") + [200002] + enc("s") + [200003])
    check_eq("muse asst_open think=1",
             h.emit_asst_open(famm, no_think=0),
             [200001] + enc("assistant"))
    check_eq("muse asst_open no_think=1",
             h.emit_asst_open(famm, no_think=1),
             [200001] + enc("assistant to=user") + [200002])


def test_capacity_bounds(h: Harness):
    """Buffer-capacity truncation never overflows out_ids."""
    h.set_toks(im_start=200006, im_end=200002, eos=200002, message=200008, turn_end=200007)
    fam, _, _ = h.by_id(FAM_HARMONY)
    for cap in (0, 1, 3, 7):
        toks = h.emit_turn(fam, ROLE_USER, "hello world", cap=cap)
        assert len(toks) <= cap
        toks2 = h.emit_tool_resp(fam, "payload", no_think=0, cap=cap)
        assert len(toks2) <= cap


def main():
    if len(sys.argv) != 2:
        sys.exit(f"Usage: {sys.argv[0]} build/libchat_families_test.so")
    h = Harness(sys.argv[1])
    tests = [
        test_select,
        test_harmony,
        test_mistral,
        test_phi4,
        test_llama3,
        test_gemma,
        test_existing_regressions,
        test_capacity_bounds,
    ]
    for fn in tests:
        fn(h)
        print(f"  OK {fn.__name__}")
    print(f"chat_families: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    main()
