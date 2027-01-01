#!/usr/bin/env python3
"""TDD tests for OpenAI tools / tool_calls and response_format (json_object) in asm-llm-server."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import select
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
    BINARY = Path(sys.argv.pop(1)).resolve()
else:
    BINARY = HERE / "build" / "asm-llm-server"
CHAT = "/v1/chat/completions"

PEER_SCRIPT = r'''#!/usr/bin/env python3
import os, struct, sys

ABI_FLAG_JSON = 0x80000000
hdr = struct.Struct("<IIQ")
src = sys.stdin.buffer
req_id = None
pieces = iter(())

def reply(kind, data=b""):
    os.write(1, hdr.pack(kind, len(data), req_id) + data)

while raw_hdr := src.read(hdr.size):
    kind, size, incoming = hdr.unpack(raw_hdr)
    payload = src.read(size)
    if kind == 0x1001:
        req_id = incoming
        raw_max, temp = struct.unpack_from("<If", payload)
        json_flag = 1 if (raw_max & ABI_FLAG_JSON) else 0
        max_tok = raw_max & ~ABI_FLAG_JSON
        prompt = payload[8:].decode("utf-8", "replace")
        if "CASE:SINGLE_TC" in prompt:
            out = '<tool_call>\n{"name":"get_weather","arguments":{"city":"Paris","units":"c"}}\n</tool_call>'
            pieces = iter([out[i:i+3].encode() for i in range(0, len(out), 3)])
        elif "CASE:PREFIX_TC" in prompt:
            out = 'Let me check.\n<tool_call>\n{"name":"lookup","arguments":{"id":42}}\n</tool_call>'
            pieces = iter([out[i:i+4].encode() for i in range(0, len(out), 4)])
        elif "CASE:MULTI_TC" in prompt:
            out = (
                '<tool_call>\n{"name":"first","arguments":{"a":1}}\n</tool_call>\n'
                '<tool_call>\n{"name":"second","arguments":{"b":"hi"}}\n</tool_call>'
            )
            pieces = iter([out[i:i+5].encode() for i in range(0, len(out), 5)])
        elif "CASE:NO_ARGS_TC" in prompt:
            out = '<tool_call>\n{"name":"ping"}\n</tool_call>'
            pieces = iter([out.encode()])
        elif "CASE:STR_ARGS_TC" in prompt:
            out = '<tool_call>\n{"name":"echo","arguments":"{\\"k\\":\\"v\\"}"}\n</tool_call>'
            pieces = iter([out.encode()])
        elif "CASE:MALFORMED_TC" in prompt:
            out = 'Oops <tool_call>{not valid json}</tool_call>'
            pieces = iter([out[i:i+3].encode() for i in range(0, len(out), 3)])
        elif "CASE:UNCLOSED_TC" in prompt:
            out = 'Start <tool_call>{"name":"x"'
            pieces = iter([out[i:i+3].encode() for i in range(0, len(out), 3)])
        elif "CASE:FALSE_TAG" in prompt:
            out = 'Compare <to be or not <tool_c maybe'
            pieces = iter([out[i:i+2].encode() for i in range(0, len(out), 2)])
        elif "CASE:CHECK_JSON_FLAG" in prompt:
            out = f'{{"json_flag":{json_flag},"max_tok":{max_tok}}}'
            pieces = iter([out.encode()])
        else:
            pieces = iter([b"ok"])
        reply(0x1101, struct.pack("<II", len(payload) - 8, 0))
    elif kind == 0x1003:
        reply(0x1104)
        req_id = None
    elif kind == 0x1002:
        piece = next(pieces, None)
        if piece is None:
            reply(0x1103)
            req_id = None
        else:
            reply(0x1102, piece)
'''


@contextmanager
def run_server(*args):
    proc = subprocess.Popen(
        [str(BINARY), "--host", "127.0.0.1", "--port", "0", *args],
        stderr=subprocess.PIPE,
    )
    port = None
    try:
        assert select.select([proc.stderr], [], [], 5)[0], "server did not start"
        line = proc.stderr.readline()
        m = re.fullmatch(rb"Listening on port (\d+)\n", line)
        assert m, f"unexpected startup line: {line!r}"
        port = int(m[1])
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stderr.close()


def post_json(base, path, body):
    raw = json.dumps(body).encode() if isinstance(body, dict) else body
    req = Request(base + path, data=raw, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=5) as res:
        return json.load(res)


def post_sse(base, path, body):
    req = Request(
        base + path,
        data=json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    with urlopen(req, timeout=5) as res:
        assert res.headers.get_content_type() == "text/event-stream"
        while True:
            line = res.readline()
            assert line.startswith(b"data: "), line
            assert res.readline() == b"\n"
            if line == b"data: [DONE]\n":
                break
            chunks.append(json.loads(line[6:]))
    return chunks


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": 'Get "current" weather',
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


class ToolsAndJsonModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="http_tools_json_")
        cls.peer = Path(cls.tmp.name) / "peer.py"
        cls.peer.write_text(PEER_SCRIPT)
        cls.peer.chmod(0o755)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tools_prompt_rendering_and_history_mock(self):
        with run_server("--mock", "--template", "qwen3") as base:
            # 1. No system message -> prepends system turn with <tools>...</tools>
            res = post_json(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": SAMPLE_TOOLS,
                "max_tokens": 2048,
            })
            rendered = res["choices"][0]["message"]["content"]
            self.assertIn("<|im_start|>system\n# Tools", rendered)
            self.assertIn("<tools>\n", rendered)
            self.assertIn('"name":"get_weather"', rendered)
            self.assertIn('\\"current\\"', rendered)
            self.assertIn("</tools>", rendered)
            self.assertIn("<|im_start|>user\nWeather?<|im_end|>\n", rendered)

            # 2. Existing system message -> tools appended after \n\n
            res2 = post_json(base, CHAT, {
                "model": "mock",
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Hi"},
                ],
                "tools": SAMPLE_TOOLS,
                "max_tokens": 2048,
            })
            r2 = res2["choices"][0]["message"]["content"]
            self.assertTrue(r2.startswith("<|im_start|>system\nBe brief.\n\n# Tools"), r2[:120])

            # 3. tool_choice: "none" suppresses <tools> injection
            res3 = post_json(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": SAMPLE_TOOLS,
                "tool_choice": "none",
                "max_tokens": 2048,
            })
            r3 = res3["choices"][0]["message"]["content"]
            self.assertNotIn("<tools>", r3)

            # 4. Multi-turn history: assistant tool_calls (content: null) + role: tool
            res4 = post_json(base, CHAT, {
                "model": "mock",
                "messages": [
                    {"role": "user", "content": "Weather in Paris?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": '{"temp":20}'},
                ],
                "tools": SAMPLE_TOOLS,
                "tool_choice": "none",  # keep mock echo as plain content to inspect full prompt
                "max_tokens": 2048,
            })
            r4 = res4["choices"][0]["message"]["content"]
            self.assertIn('<tool_call>\n{"name": "get_weather", "arguments": {"city":"Paris"}}\n</tool_call>', r4)
            self.assertIn('<|im_start|>user\n<tool_response>\n{"temp":20}\n</tool_response><|im_end|>\n', r4)

    def test_tool_calls_extraction_non_streaming_and_streaming(self):
        with run_server("--engine", str(self.peer), "--model", "mock") as base:
            # 1. Single tool call (non-streaming)
            r = post_json(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:SINGLE_TC"}],
                "tools": SAMPLE_TOOLS,
            })
            ch = r["choices"][0]
            self.assertEqual(ch["finish_reason"], "tool_calls")
            self.assertIsNone(ch["message"]["content"])
            tcs = ch["message"]["tool_calls"]
            self.assertEqual(len(tcs), 1)
            self.assertEqual(tcs[0]["type"], "function")
            self.assertTrue(tcs[0]["id"].startswith("call_"))
            self.assertEqual(tcs[0]["function"]["name"], "get_weather")
            self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"city": "Paris", "units": "c"})

            # 2. Single tool call (streaming)
            chunks = post_sse(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:SINGLE_TC"}],
                "tools": SAMPLE_TOOLS,
            })
            tc_deltas = [
                tc for c in chunks if c["choices"]
                for tc in c["choices"][0]["delta"].get("tool_calls", [])
            ]
            content_str = "".join(
                c["choices"][0]["delta"].get("content", "")
                for c in chunks if c["choices"]
            )
            self.assertEqual(content_str, "")
            self.assertEqual(len(tc_deltas), 1)
            self.assertEqual(tc_deltas[0]["index"], 0)
            self.assertEqual(tc_deltas[0]["function"]["name"], "get_weather")
            self.assertEqual(json.loads(tc_deltas[0]["function"]["arguments"]), {"city": "Paris", "units": "c"})
            self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "tool_calls")

            # 3. Leading text + tool call (non-streaming & streaming)
            r_pre = post_json(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:PREFIX_TC"}],
                "tools": SAMPLE_TOOLS,
            })
            self.assertEqual(r_pre["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(r_pre["choices"][0]["message"]["content"], "Let me check.\n")
            self.assertEqual(r_pre["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup")

            s_pre = post_sse(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:PREFIX_TC"}],
                "tools": SAMPLE_TOOLS,
            })
            s_text = "".join(c["choices"][0]["delta"].get("content", "") for c in s_pre if c["choices"])
            s_tcs = [tc for c in s_pre if c["choices"] for tc in c["choices"][0]["delta"].get("tool_calls", [])]
            self.assertEqual(s_text, "Let me check.\n")
            self.assertEqual(len(s_tcs), 1)
            self.assertEqual(s_tcs[0]["function"]["name"], "lookup")
            self.assertEqual(s_pre[-2]["choices"][0]["finish_reason"], "tool_calls")

            # 4. Multiple parallel tool calls (non-streaming & streaming)
            r_mul = post_json(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:MULTI_TC"}],
                "tools": SAMPLE_TOOLS,
            })
            tcs_m = r_mul["choices"][0]["message"]["tool_calls"]
            self.assertEqual([t["function"]["name"] for t in tcs_m], ["first", "second"])
            self.assertNotEqual(tcs_m[0]["id"], tcs_m[1]["id"])

            s_mul = post_sse(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:MULTI_TC"}],
                "tools": SAMPLE_TOOLS,
            })
            s_tcs_m = [tc for c in s_mul if c["choices"] for tc in c["choices"][0]["delta"].get("tool_calls", [])]
            self.assertEqual([(t["index"], t["function"]["name"]) for t in s_tcs_m], [(0, "first"), (1, "second")])

            # 5. Omitted arguments -> "{}" and string arguments preserved
            r_noargs = post_json(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:NO_ARGS_TC"}],
                "tools": SAMPLE_TOOLS,
            })
            self.assertEqual(r_noargs["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{}")

            r_strargs = post_json(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:STR_ARGS_TC"}],
                "tools": SAMPLE_TOOLS,
            })
            self.assertEqual(
                json.loads(r_strargs["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]),
                {"k": "v"},
            )

            # 6. Malformed / unclosed <tool_call> & false-alarm partial tag degrade cleanly to content
            for case, expected in [
                ("CASE:MALFORMED_TC", "Oops <tool_call>{not valid json}</tool_call>"),
                ("CASE:UNCLOSED_TC", 'Start <tool_call>{"name":"x"'),
                ("CASE:FALSE_TAG", "Compare <to be or not <tool_c maybe"),
            ]:
                rn = post_json(base, CHAT, {
                    "model": "mock",
                    "messages": [{"role": "user", "content": case}],
                    "tools": SAMPLE_TOOLS,
                })
                self.assertEqual(rn["choices"][0]["finish_reason"], "stop")
                self.assertNotIn("tool_calls", rn["choices"][0]["message"])
                self.assertEqual(rn["choices"][0]["message"]["content"], expected)

                rs = post_sse(base, CHAT, {
                    "model": "mock",
                    "messages": [{"role": "user", "content": case}],
                    "tools": SAMPLE_TOOLS,
                })
                txt = "".join(c["choices"][0]["delta"].get("content", "") for c in rs if c["choices"])
                self.assertEqual(txt, expected)
                self.assertEqual(rs[-2]["choices"][0]["finish_reason"], "stop")

            # 7. Without tools (or with tool_choice: "none"), <tool_call> stays literal content
            r_lit = post_json(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:SINGLE_TC"}],
            })
            self.assertEqual(r_lit["choices"][0]["finish_reason"], "stop")
            self.assertIn("<tool_call>", r_lit["choices"][0]["message"]["content"])

    def test_response_format_and_validation(self):
        with run_server("--engine", str(self.peer), "--model", "mock") as base:
            # 1. json_object sets ABI_FLAG_JSON
            r_json = post_json(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:CHECK_JSON_FLAG"}],
                "response_format": {"type": "json_object"},
                "max_tokens": 123,
            })
            self.assertEqual(
                json.loads(r_json["choices"][0]["message"]["content"]),
                {"json_flag": 1, "max_tok": 123},
            )

            # 2. type=text and null do NOT set ABI_FLAG_JSON
            for rf in ({"type": "text"}, None):
                r_txt = post_json(base, CHAT, {
                    "model": "mock",
                    "messages": [{"role": "user", "content": "CASE:CHECK_JSON_FLAG"}],
                    "response_format": rf,
                    "max_tokens": 77,
                })
                self.assertEqual(
                    json.loads(r_txt["choices"][0]["message"]["content"]),
                    {"json_flag": 0, "max_tok": 77},
                )

            # 3. json_object + tools with tool_choice="none" is allowed
            r_ok = post_json(base, CHAT, {
                "model": "mock",
                "messages": [{"role": "user", "content": "CASE:CHECK_JSON_FLAG"}],
                "response_format": {"type": "json_object"},
                "tools": SAMPLE_TOOLS,
                "tool_choice": "none",
                "max_tokens": 55,
            })
            self.assertEqual(
                json.loads(r_ok["choices"][0]["message"]["content"]),
                {"json_flag": 1, "max_tok": 55},
            )

            # 4. Invalid combinations -> HTTP 400
            bad_bodies = [
                {"model": "mock", "messages": [{"role": "user", "content": "x"}],
                 "response_format": {"type": "json_schema"}},
                {"model": "mock", "messages": [{"role": "user", "content": "x"}],
                 "response_format": "json_object"},
                {"model": "mock", "messages": [{"role": "user", "content": "x"}],
                 "response_format": {}},
                {"model": "mock", "messages": [{"role": "user", "content": "x"}],
                 "response_format": {"type": "json_object"}, "tools": SAMPLE_TOOLS},
                {"model": "mock", "messages": [{"role": "user", "content": "x"}],
                 "tools": "not-an-array"},
                {"model": "mock", "messages": [{"role": "user", "content": "x"}],
                 "tools": [{"type": "function", "function": {"name": ""}}]},
                {"model": "mock", "messages": [{"role": "user", "content": "x"}],
                 "tools": SAMPLE_TOOLS, "tool_choice": "bogus"},
                {"model": "mock", "messages": [{"role": "assistant", "content": None}]},
            ]
            for body in bad_bodies:
                with self.assertRaises(HTTPError, msg=f"expected 400 for {body}") as ctx:
                    post_json(base, CHAT, body)
                self.assertEqual(ctx.exception.code, 400)


    def test_serve_abi_json_gate_qwen35_trace(self):
        """Verify qwen35 --serve-abi enforces json_gate.inc when ABI_FLAG_JSON is set."""
        q35_root = HERE.parents[1] / "kernels" / "sm86" / "qwen35-moe"
        trace_bin = q35_root / "build" / "qwen35-trace"
        if not trace_bin.exists():
            subprocess.run(["make", "-s", "-C", str(q35_root), "build/qwen35-trace"], check=True)
        sys.path.insert(0, str(q35_root / "tests"))
        from test_model import fixture
        gguf = Path(self.tmp.name) / "tiny_json.gguf"
        fixture(gguf, (8, 8, 8))
        env = os.environ.copy()
        env["TRACE_OUT"] = str(Path(self.tmp.name) / "json_trace.bin")
        proc = subprocess.Popen(
            [str(trace_bin), "-m", str(gguf), "--gpu", "0", "--seed", "7", "--serve-abi"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        hdr = struct.Struct("<IIQ")
        ABI_BEGIN, ABI_NEXT, ABI_READY, ABI_TOKEN, ABI_END = 0x1001, 0x1002, 0x1101, 0x1102, 0x1103
        ABI_FLAG_JSON = 0x80000000
        try:
            def read_frame():
                ready, _, _ = select.select([proc.stdout], [], [], 5)
                if not ready:
                    proc.kill()
                    err = proc.stderr.read()
                    self.fail(f"qwen35-trace timed out; stderr={err!r}")
                raw_h = proc.stdout.read(hdr.size)
                self.assertEqual(len(raw_h), hdr.size, f"short header {raw_h!r}; rc={proc.poll()}")
                kind, size, rid = hdr.unpack(raw_h)
                body = proc.stdout.read(size) if size else b""
                return kind, rid, body

            def run_req(rid, ntok, temp, json_flag):
                prompt = b"<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
                raw_max = ntok | (ABI_FLAG_JSON if json_flag else 0)
                pay = struct.pack("<If", raw_max, temp) + prompt
                proc.stdin.write(hdr.pack(ABI_BEGIN, len(pay), rid) + pay)
                proc.stdin.flush()
                kind, got_rid, _ = read_frame()
                self.assertEqual((kind, got_rid), (ABI_READY, rid))
                pieces = []
                for _ in range(ntok):
                    proc.stdin.write(hdr.pack(ABI_NEXT, 0, rid))
                    proc.stdin.flush()
                    kind, got_rid, piece = read_frame()
                    if kind == ABI_END:
                        break
                    self.assertEqual(kind, ABI_TOKEN)
                    pieces.append(piece)
                return b"".join(pieces)

            # 1. Plain greedy (no JSON flag): trace logits are all 0 -> picks token 0 (NUL)
            plain = run_req(1, 4, 0.0, False)
            self.assertEqual(plain, b"\x00\x00\x00\x00")

            # 2. Greedy JSON mode: vetoes bytes 0x00..0x08, picks lowest valid JSON start byte (0x09 = '\t')
            greedy_json = run_req(2, 4, 0.0, True)
            self.assertEqual(greedy_json, b"\t\t\t\t")

            # 3. Sampled JSON mode: explores valid JSON start tokens (whitespace + '{') and stays valid JSON
            samp_json = run_req(3, 32, 1.0, True).decode("utf-8", "replace")
            stripped = samp_json.lstrip(" \t\r\n")
            self.assertTrue(len(stripped) > 0 and stripped[0] == "{", f"not JSON object prefix: {samp_json!r}")

            # 4. Subsequent plain greedy request confirms sample_gate was reset cleanly
            plain2 = run_req(4, 4, 0.0, False)
            self.assertEqual(plain2, b"\x00\x00\x00\x00")
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
