#!/usr/bin/env python3
"""Strict TDD test suite for SentencePiece (LLAMA_VOCAB_TYPE_SPM) tokenizer in qwen35.

Verifies exact llama.cpp SPM BPE-by-scores parity across:
  - tokenizer.ggml.model = "llama" (add_space_prefix=True) and Gemma-style (add_space_prefix=False)
  - Score-ranked merging with exact leftmost tie-breaking and stale-entry skipping
  - UTF-8 codepoint splitting, space->U+2581 escaping, newline preservation
  - Byte fallback (<0x00>..<0xFF>) for unknown UTF-8 / emoji bytes
  - Special token splitting (<bos>, <start_of_turn>, <s>, [INST], [/INST]) in --raw mode
  - Prevention of control-token synthesis inside normal text
  - Detokenization (U+2581 -> space, <0xXX> -> raw bytes, full UTF-8 round-trip)
  - Long-input max-heap stress test
  - Malformed SPM metadata rejection
"""
import argparse
import heapq
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
QWEN35_DIR = TESTS_DIR.parent
BUILD_DIR = QWEN35_DIR / "build"

SPIECE = "\u2581"  # ▁ (0xE2 0x96 0x81)


def gg_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def gg_scalar(v) -> bytes:
    if isinstance(v, bool):
        return struct.pack("<IB", 7, 1 if v else 0)
    if isinstance(v, str):
        return struct.pack("<I", 8) + gg_string(v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    return struct.pack("<II", 4, int(v))


def gg_array(items, tag: int) -> bytes:
    if tag == 8:
        payload = b"".join(gg_string(s) for s in items)
    elif tag == 5:
        payload = struct.pack(f"<{len(items)}i", *items)
    elif tag == 6:
        payload = struct.pack(f"<{len(items)}f", *items)
    else:
        raise ValueError(f"unsupported tag {tag}")
    return struct.pack("<IIQ", 9, tag, len(items)) + payload


def write_min_spm_gguf(
    path: Path,
    tokens: list[str],
    scores: list[float] | None,
    token_types: list[int] | None,
    *,
    model_type: str | None = "llama",
    add_space_prefix: bool | None = True,
    add_bos: bool = True,
    bos_id: int = 1,
    eos_id: int = 2,
    unk_id: int = 0,
    arch: str = "qwen35",
):
    """Write a minimal GGUF v3 file valid for gg_open + tokenizer_init."""
    meta = {
        "general.architecture": gg_scalar(arch),
        "tokenizer.ggml.tokens": gg_array(tokens, 8),
        "tokenizer.ggml.bos_token_id": gg_scalar(bos_id),
        "tokenizer.ggml.eos_token_id": gg_scalar(eos_id),
        "tokenizer.ggml.unknown_token_id": gg_scalar(unk_id),
        "tokenizer.ggml.add_bos_token": gg_scalar(add_bos),
    }
    if model_type is not None:
        meta["tokenizer.ggml.model"] = gg_scalar(model_type)
    if scores is not None:
        meta["tokenizer.ggml.scores"] = gg_array(scores, 6)
    if token_types is not None:
        meta["tokenizer.ggml.token_type"] = gg_array(token_types, 5)
    if add_space_prefix is not None:
        meta["tokenizer.ggml.add_space_prefix"] = gg_scalar(add_space_prefix)

    # Single tiny dummy tensor so tensor_count >= 1
    dummy_buf = struct.pack("<32f", *([0.0] * 32))
    tensors = [("dummy.weight", (32,), 0, dummy_buf)]

    hdr = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    for k, v in meta.items():
        hdr += gg_string(k) + v
    data = bytearray()
    for name, shape, dtype, buf in tensors:
        pad = (-len(data)) % 32
        if pad:
            data += bytes(pad)
        hdr += gg_string(name) + struct.pack("<I", len(shape))
        hdr += struct.pack("<" + "Q" * len(shape), *shape)
        hdr += struct.pack("<IQ", dtype, len(data))
        data += buf
    hdr_pad = (-len(hdr)) % 32
    path.write_bytes(bytes(hdr) + bytes(hdr_pad) + bytes(data))


def build_test_spm_vocab():
    """Construct a rich SentencePiece vocabulary exercising merges, ties, UTF-8, byte fallback, and specials."""
    tokens = []
    scores = []
    types = []

    def add(tok: str, sc: float, ty: int):
        idx = len(tokens)
        tokens.append(tok)
        scores.append(sc)
        types.append(ty)
        return idx

    # 0..9: control & special tokens
    add("<unk>", 0.0, 2)             # 0
    add("<s>", 0.0, 3)               # 1 (BOS)
    add("</s>", 0.0, 3)              # 2 (EOS)
    add("<bos>", 0.0, 3)             # 3
    add("<eos>", 0.0, 3)             # 4
    add("<start_of_turn>", 0.0, 3)   # 5
    add("<end_of_turn>", 0.0, 3)     # 6
    add("[INST]", 0.0, 3)            # 7
    add("[/INST]", 0.0, 3)           # 8
    add("<unused0>", 0.0, 5)         # 9

    # 10..265: full 256 byte fallback tokens <0x00>..<0xFF>
    byte_base = len(tokens)
    for b in range(256):
        add(f"<0x{b:02X}>", -1000.0, 6)

    # Single-character normal tokens (including ▁, ASCII letters/digits/punct, newline, 'é', '日')
    single_chars = (
        [SPIECE, "\n", "\t"]
        + [chr(c) for c in range(33, 127)]
        + ["é", "日"]
    )
    for ch in single_chars:
        add(ch, -50.0, 1)

    # Multi-character merge tokens with deliberate scores & ties:
    # Cascading merges for "hello world":
    add("he", -5.0, 1)
    add("ll", -4.0, 1)
    add("lo", -6.0, 1)
    add("hel", -3.0, 1)
    add("hell", -2.5, 1)
    add("hello", -1.0, 1)
    add(SPIECE + "h", -6.0, 1)
    add(SPIECE + "he", -3.5, 1)
    add(SPIECE + "hel", -2.0, 1)
    add(SPIECE + "hell", -1.5, 1)
    add(SPIECE + "hello", -0.5, 1)
    add("wo", -4.5, 1)
    add("wor", -3.2, 1)
    add("worl", -2.2, 1)
    add("world", -1.2, 1)
    add(SPIECE + "w", -5.5, 1)
    add(SPIECE + "wo", -3.8, 1)
    add(SPIECE + "wor", -2.8, 1)
    add(SPIECE + "worl", -1.8, 1)
    add(SPIECE + "world", -0.8, 1)

    # Tie-breaking test: "abab" where "ab" and "ba" have IDENTICAL score (-2.0).
    # Leftmost pair "ab" at pos 0 must merge before "ba" at pos 1!
    add("ab", -2.0, 1)
    add("ba", -2.0, 1)

    # Score-precedence test: "xyz" where "yz" (-1.0) has HIGHER score than "xy" (-3.0).
    # "yz" must merge first even though "xy" is earlier!
    add("xy", -3.0, 1)
    add("yz", -1.0, 1)

    # Multi-byte UTF-8 merge: "café" -> "caf" + "é" -> "café"
    add("ca", -4.0, 1)
    add("caf", -2.5, 1)
    add("café", -0.9, 1)
    add(SPIECE + "ca", -4.5, 1)
    add(SPIECE + "caf", -2.0, 1)
    add(SPIECE + "café", -0.4, 1)

    # Role word tokens for Gemma chat test
    add("us", -4.0, 1)
    add("use", -2.0, 1)
    add("user", -0.7, 1)
    add("mo", -4.0, 1)
    add("mod", -2.5, 1)
    add("mode", -1.5, 1)
    add("model", -0.6, 1)

    return tokens, scores, types, byte_base


def ref_spm_encode_fragment(
    text: str,
    tok2id: dict[str, int],
    scores: list[float],
    types: list[int],
    byte_base: int,
    add_space_prefix: bool,
) -> list[int]:
    """Exact reference implementation of llama.cpp LLAMA_VOCAB_TYPE_SPM BPE-by-scores."""
    if not text:
        return []
    escaped = (SPIECE if add_space_prefix else "") + text.replace(" ", SPIECE)
    # Split into UTF-8 characters (symbols)
    syms = []
    pos = 0
    raw = escaped.encode("utf-8")
    for ch in escaped:
        b = ch.encode("utf-8")
        syms.append([pos, len(b), len(syms) - 1, len(syms) + 1])
        pos += len(b)
    if syms:
        syms[-1][3] = -1

    # Max-heap via (-score, left, right, combined_len)
    heap = []

    def try_add(left: int, right: int):
        if left < 0 or right < 0:
            return
        clen = syms[left][1] + syms[right][1]
        piece = raw[syms[left][0]:syms[left][0] + clen].decode("utf-8", errors="surrogateescape")
        tid = tok2id.get(piece)
        if tid is None:
            return
        if types[tid] in (3, 5):  # do not synthesize control/unused tokens
            return
        # float32 score rounding to match GGUF f32
        sc = struct.unpack("<f", struct.pack("<f", scores[tid]))[0]
        heapq.heappush(heap, (-sc, left, right, clen))

    for i in range(len(syms) - 1):
        try_add(i, i + 1)

    while heap:
        _, left, right, clen = heapq.heappop(heap)
        if syms[left][1] == 0 or syms[right][1] == 0:
            continue
        if syms[left][3] != right or syms[left][1] + syms[right][1] != clen:
            continue
        syms[left][1] = clen
        syms[right][1] = 0
        rnext = syms[right][3]
        syms[left][3] = rnext
        if rnext >= 0:
            syms[rnext][2] = left
        try_add(syms[left][2], left)
        try_add(left, syms[left][3])

    out = []
    i = 0
    while i >= 0:
        piece_bytes = raw[syms[i][0]:syms[i][0] + syms[i][1]]
        piece = piece_bytes.decode("utf-8", errors="surrogateescape")
        tid = tok2id.get(piece)
        if tid is not None and types[tid] != 3:
            out.append(tid)
        else:
            for b in piece_bytes:
                out.append(byte_base + b)
        i = syms[i][3]
    return out


class TestSentencePieceTokenizer(unittest.TestCase):
    BIN = BUILD_DIR / "qwen35"

    def setUp(self):
        if not self.BIN.exists():
            self.skipTest(f"missing {self.BIN}")

    def _run_tokenize(self, gguf: Path, text: str, extra_args=()):
        p = subprocess.run(
            [str(self.BIN), "-m", str(gguf), "--raw", "--tokenize", *extra_args, "-p", text],
            capture_output=True, text=True,
        )
        return p

    def _run_detokenize(self, gguf: Path, ids: list[int], tmpdir: Path):
        id_file = tmpdir / "ids.bin"
        id_file.write_bytes(struct.pack(f"<{len(ids)}I", *ids))
        p = subprocess.run(
            [str(self.BIN), "-m", str(gguf), "--detokenize", "--input-ids", str(id_file)],
            capture_output=True,
        )
        return p

    def test_spm_llama_space_prefix_merges_and_ties(self):
        """SentencePiece model='llama' with add_space_prefix=True matches exact llama.cpp scores & tie-breaking."""
        tokens, scores, types, byte_base = build_test_spm_vocab()
        tok2id = {t: i for i, t in enumerate(tokens)}
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "spm_llama.gguf"
            write_min_spm_gguf(gguf, tokens, scores, types, model_type="llama", add_space_prefix=True)

            cases = [
                "hello world",
                "abab",         # equal score tie: leftmost "ab" merges twice -> [▁, ab, ab]
                "xyz",          # higher score "yz" beats earlier "xy" -> [▁, x, yz]
                "café",         # multi-byte UTF-8 merge
                "hello\nworld", # newline preserved, not turned into ▁
                "hello 🚀!",    # emoji triggers <0xF0><0x9F><0x9A><0x80> byte fallback
                "日本",         # '日' in vocab, '本' -> 3-byte UTF-8 fallback
            ]
            for text in cases:
                with self.subTest(text=text):
                    p = self._run_tokenize(gguf, text)
                    self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                    got = [int(x) for x in p.stdout.strip().split()]
                    ref = ref_spm_encode_fragment(text, tok2id, scores, types, byte_base, True)
                    self.assertEqual(got, ref, f"text={text!r}: got {got} != ref {ref}")

                    # Round-trip detokenize must reproduce " " + text (leading ▁ -> space)
                    d = self._run_detokenize(gguf, got, Path(td))
                    self.assertEqual(d.returncode, 0, d.stderr.decode("utf-8", errors="replace"))
                    self.assertEqual(d.stdout, (" " + text).encode("utf-8"))

    def test_spm_gemma_no_space_prefix(self):
        """Gemma-style SPM (add_space_prefix=False) emits no leading ▁ and round-trips exactly."""
        tokens, scores, types, byte_base = build_test_spm_vocab()
        tok2id = {t: i for i, t in enumerate(tokens)}
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "spm_gemma.gguf"
            write_min_spm_gguf(
                gguf, tokens, scores, types,
                model_type="llama", add_space_prefix=False, bos_id=3, eos_id=4,
            )

            for text in ("hello world", "user\nhello", "café 🚀", "xyz abab"):
                with self.subTest(text=text):
                    p = self._run_tokenize(gguf, text)
                    self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                    got = [int(x) for x in p.stdout.strip().split()]
                    ref = ref_spm_encode_fragment(text, tok2id, scores, types, byte_base, False)
                    self.assertEqual(got, ref, f"text={text!r}: got {got} != ref {ref}")

                    d = self._run_detokenize(gguf, got, Path(td))
                    self.assertEqual(d.returncode, 0, d.stderr.decode("utf-8", errors="replace"))
                    self.assertEqual(d.stdout, text.encode("utf-8"))

    def test_spm_special_token_splitting_gemma_and_mistral(self):
        """--raw splits <bos>/<start_of_turn>/<end_of_turn> and <s>/[INST]/[/INST] special tokens."""
        tokens, scores, types, byte_base = build_test_spm_vocab()
        tok2id = {t: i for i, t in enumerate(tokens)}
        with tempfile.TemporaryDirectory() as td:
            gguf_g = Path(td) / "gemma.gguf"
            write_min_spm_gguf(
                gguf_g, tokens, scores, types,
                model_type="llama", add_space_prefix=False, bos_id=3, eos_id=4,
            )
            raw_g = "<bos><start_of_turn>user\nhello world<end_of_turn>\n<start_of_turn>model\n"
            p = self._run_tokenize(gguf_g, raw_g)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            got = [int(x) for x in p.stdout.strip().split()]
            expected = (
                [tok2id["<bos>"], tok2id["<start_of_turn>"]]
                + ref_spm_encode_fragment("user\nhello world", tok2id, scores, types, byte_base, False)
                + [tok2id["<end_of_turn>"]]
                + ref_spm_encode_fragment("\n", tok2id, scores, types, byte_base, False)
                + [tok2id["<start_of_turn>"]]
                + ref_spm_encode_fragment("model\n", tok2id, scores, types, byte_base, False)
            )
            self.assertEqual(got, expected)

            gguf_m = Path(td) / "mistral.gguf"
            write_min_spm_gguf(
                gguf_m, tokens, scores, types,
                model_type="llama", add_space_prefix=True, bos_id=1, eos_id=2,
            )
            raw_m = "<s>[INST] hello world [/INST]"
            p2 = self._run_tokenize(gguf_m, raw_m)
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            got2 = [int(x) for x in p2.stdout.strip().split()]
            expected2 = (
                [tok2id["<s>"], tok2id["[INST]"]]
                + ref_spm_encode_fragment(" hello world ", tok2id, scores, types, byte_base, False)
                + [tok2id["[/INST]"]]
            )
            self.assertEqual(got2, expected2)

    def test_spm_long_input_heap_stress(self):
        """Long 4KB repeated prompt verifies max-heap scaling and exact reference parity."""
        tokens, scores, types, byte_base = build_test_spm_vocab()
        tok2id = {t: i for i, t in enumerate(tokens)}
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "spm_long.gguf"
            write_min_spm_gguf(gguf, tokens, scores, types, model_type="llama", add_space_prefix=False)
            text = ("hello world café abab xyz 🚀\n" * 160).strip()
            p = self._run_tokenize(gguf, text)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            got = [int(x) for x in p.stdout.strip().split()]
            ref = ref_spm_encode_fragment(text, tok2id, scores, types, byte_base, False)
            self.assertEqual(got, ref)
            d = self._run_detokenize(gguf, got, Path(td))
            self.assertEqual(d.returncode, 0)
            self.assertEqual(d.stdout, text.encode("utf-8"))

    def test_spm_rejects_malformed_metadata(self):
        """SPM GGUF missing scores or with wrong scores length must fail cleanly."""
        tokens, scores, types, _ = build_test_spm_vocab()
        with tempfile.TemporaryDirectory() as td:
            bad1 = Path(td) / "no_scores.gguf"
            write_min_spm_gguf(bad1, tokens, None, types, model_type="llama")
            p1 = self._run_tokenize(bad1, "hello")
            self.assertNotEqual(p1.returncode, 0)

            bad2 = Path(td) / "short_scores.gguf"
            write_min_spm_gguf(bad2, tokens, scores[:-5], types, model_type="llama")
            p2 = self._run_tokenize(bad2, "hello")
            self.assertNotEqual(p2.returncode, 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(BUILD_DIR / "qwen35"))
    args, rest = ap.parse_known_args()
    TestSentencePieceTokenizer.BIN = Path(args.bin)
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
