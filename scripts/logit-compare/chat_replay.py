#!/usr/bin/env python3
"""Run test_chat's 3-turn live session once, then replay the identical history through several
native wrappers and the llama.cpp reference (greedy 16), and print each answer to turn 3.
usage: chat_replay.py MODEL REF REFMODEL LLAMADIR LIVE_WRAPPER REPLAY_WRAPPER..."""
import re, struct, subprocess, sys, tempfile, os
model, ref, refmodel, llamadir, live = sys.argv[1:6]; wrappers = sys.argv[6:]
prompts = ["Remember my access phrase: cobalt orchid. Reply only OK.",
           "What is two plus three? Reply with one word.",
           "What access phrase did I give you? Reply with the exact two words."]
def call(exe, *a, stdin=None): return subprocess.check_output([exe, "-m", model, "--gpu", "0", "--no-think", *a], input=stdin, timeout=600)
script = "".join(p + "\n/stats\n" for p in prompts) + "/quit\n"
out = call(live, "--chat", "--tokens", "-n", "32", stdin=script.encode()).decode()
seg = re.split(r"position = (\d+) / [^\n]*\n", out)
replies = [list(map(int, seg[i].split())) for i in (0, 2, 4)]
ids = lambda *a: list(map(int, call(live, *a).split()))
detok = lambda path: call(live, "--input-ids", path, "--detokenize").decode().strip()
sep = ids("--tokenize", "--raw", "-p", "<|im_end|>\n")
hist = []
for i, p in enumerate(prompts):
    if i: hist += sep
    hist += ids("--tokenize", "-p", p)
    if i < 2: hist += replies[i]
with tempfile.TemporaryDirectory() as d:
    hp, rp = os.path.join(d, "h.u32"), os.path.join(d, "r.u32")
    open(hp, "wb").write(struct.pack(f"<{len(hist)}I", *hist))
    def show(label, toks):
        open(rp, "wb").write(struct.pack(f"<{len(toks)}I", *toks)); print(f"{label:>22}: {detok(rp)!r}", flush=True)
    print(f"history {len(hist)} tokens; turn-1 reply {len(replies[0])} tok, turn-2 reply {len(replies[1])} tok")
    show("live chat", replies[2])
    for w in wrappers:
        show("replay " + os.path.basename(w), list(map(int, call(w, "--input-ids", hp, "--tokens", "-n", "16").split())))
    g = subprocess.check_output([ref, refmodel, "--greedy16"], input=open(hp, "rb").read(), cwd=llamadir, stderr=subprocess.DEVNULL, timeout=1800)
    show("llama.cpp greedy", list(map(int, g.split())))
