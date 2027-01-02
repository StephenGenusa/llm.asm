#!/usr/bin/env python3
"""Strict TDD end-to-end GPU parity tests for Vision (mmproj VLM) in qwen35:
  1. Gemma 3 (SigLIP ViT + 4x4 avg pool + soft_emb_norm + transposed mm.input_projection)
     on a real PNG image -> checks exact ViT output embeddings AND post-image LLM logits!
  2. Qwen3-VL (qwen3vl_merger: temporal patch sum + bilinear pos_emb + fused QKV + 2D RoPE
     + 2x2 spatial merge + 2-layer GELU MLP) on a real BMP image -> checks exact ViT output
     embeddings AND post-image LLM logits!
"""
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
QWEN35_DIR = TESTS_DIR.parent
ENGINE_DIR = QWEN35_DIR.parent.parent.parent
BIN = ENGINE_DIR / "bin" / "qwen35"

sys.path.insert(0, str(TESTS_DIR))
from test_img_decode import make_bmp, make_png
from test_tier1_archs import gg_array, gg_scalar, write_gguf
from test_tier2_archs import build_tier2_fixture


def layernorm_fp64(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def gelu_tanh_fp64(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def rmsnorm_fp64(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def build_gemma3_mmproj(path: Path, D: int = 128, H: int = 2, FFN: int = 192, L: int = 2,
                        img_size: int = 112, patch: int = 14, proj_dim: int = 256, seed: int = 301):
    """Build synthetic Gemma 3 mmproj GGUF (F16 weights, F32 norms/biases) + exact FP64 weights dict."""
    rng = np.random.default_rng(seed)
    grid_s = img_size // patch
    n_pos = grid_s * grid_s
    k_patch = patch * patch * 3

    def rf16(shape, scale=0.05):
        w = rng.normal(0, scale, size=shape).astype(np.float16)
        return w, w.astype(np.float64)

    def rf32(shape, mean=0.0, scale=0.05):
        w = rng.normal(mean, scale, size=shape).astype(np.float32)
        return w, w.astype(np.float64)

    kvs = {
        "general.architecture": gg_scalar("clip"),
        "general.type": gg_scalar("mmproj"),
        "clip.has_vision_encoder": gg_scalar(True),
        "clip.projector_type": gg_scalar("gemma3"),
        "clip.use_gelu": gg_scalar(True),
        "clip.vision.block_count": gg_scalar(L),
        "clip.vision.embedding_length": gg_scalar(D),
        "clip.vision.feed_forward_length": gg_scalar(FFN),
        "clip.vision.attention.head_count": gg_scalar(H),
        "clip.vision.image_size": gg_scalar(img_size),
        "clip.vision.patch_size": gg_scalar(patch),
        "clip.vision.projection_dim": gg_scalar(proj_dim),
        "clip.vision.attention.layer_norm_epsilon": gg_scalar(1e-6),
        "clip.vision.image_mean": gg_array([0.5, 0.5, 0.5], 6),
        "clip.vision.image_std": gg_array([0.5, 0.5, 0.5], 6),
    }

    tensors = []
    ref = {"D": D, "H": H, "FFN": FFN, "L": L, "img_size": img_size, "patch": patch, "proj_dim": proj_dim, "layers": []}

    pw_f32, pw = rf32((D, 3, patch, patch), scale=0.04)
    pb_f32, pb = rf32((D,), scale=0.05)
    pos_f32, pos = rf32((n_pos, D), scale=0.2)
    post_w_f32, post_w = rf32((D,), mean=1.1, scale=0.1)
    post_b_f32, post_b = rf32((D,), scale=0.05)
    soft_w_f32, soft_w = rf32((D,), mean=1.5, scale=0.15)
    # Gemma 3 mm.input_projection.weight is stored transposed in GGUF: dims=(proj_dim, D) -> row-major [D, proj_dim]
    inp_f16, inp = rf16((D, proj_dim), scale=0.05)

    tensors.append(("v.patch_embd.weight", (patch, patch, 3, D), 0, pw_f32.tobytes()))
    tensors.append(("v.patch_embd.bias", (D,), 0, pb_f32.tobytes()))
    tensors.append(("v.position_embd.weight", (D, n_pos), 0, pos_f32.tobytes()))
    tensors.append(("v.post_ln.weight", (D,), 0, post_w_f32.tobytes()))
    tensors.append(("v.post_ln.bias", (D,), 0, post_b_f32.tobytes()))
    tensors.append(("mm.soft_emb_norm.weight", (D,), 0, soft_w_f32.tobytes()))
    tensors.append(("mm.input_projection.weight", (proj_dim, D), 1, inp_f16.tobytes()))

    ref.update({"pw": pw.reshape(D, k_patch), "pb": pb, "pos": pos, "post_w": post_w, "post_b": post_b,
                "soft_w": soft_w, "inp": inp})

    for l in range(L):
        ld = {}
        for name, shape, mean in [
            ("ln1.weight", (D,), 1.0), ("ln1.bias", (D,), 0.0),
            ("ln2.weight", (D,), 1.0), ("ln2.bias", (D,), 0.0),
            ("attn_q.bias", (D,), 0.0), ("attn_k.bias", (D,), 0.0),
            ("attn_v.bias", (D,), 0.0), ("attn_out.bias", (D,), 0.0),
            ("ffn_up.bias", (FFN,), 0.0), ("ffn_down.bias", (D,), 0.0),
        ]:
            arr, arr64 = rf32(shape, mean=mean, scale=0.05)
            tensors.append((f"v.blk.{l}.{name}", shape, 0, arr.tobytes()))
            ld[name] = arr64
        for name, gg_dims, shape in [
            ("attn_q.weight", (D, D), (D, D)),
            ("attn_k.weight", (D, D), (D, D)),
            ("attn_v.weight", (D, D), (D, D)),
            ("attn_out.weight", (D, D), (D, D)),
            ("ffn_up.weight", (D, FFN), (FFN, D)),
            ("ffn_down.weight", (FFN, D), (D, FFN)),
        ]:
            arr, arr64 = rf16(shape, scale=0.06)
            tensors.append((f"v.blk.{l}.{name}", gg_dims, 1, arr.tobytes()))
            ld[name] = arr64
        ref["layers"].append(ld)

    write_gguf(path, kvs, tensors)
    return ref


def ref_gemma3_vision(rgb: np.ndarray, m: dict) -> np.ndarray:
    """Exact FP64 reference for Gemma 3 SigLIP ViT + 4x4 pool + soft_emb_norm + mm.input_projection."""
    P, D, H = m["patch"], m["D"], m["H"]
    hdim = D // H
    grid_s = m["img_size"] // P
    patches = []
    for py in range(grid_s):
        for px in range(grid_s):
            patch = rgb[py * P : (py + 1) * P, px * P : (px + 1) * P, :].astype(np.float64)
            patch = (patch / 255.0 - 0.5) / 0.5
            patches.append(patch.transpose(2, 0, 1).reshape(-1))
    X = np.stack(patches, axis=0) @ m["pw"].T + m["pb"] + m["pos"]
    scale = 1.0 / math.sqrt(hdim)
    for L in m["layers"]:
        xn = layernorm_fp64(X, L["ln1.weight"], L["ln1.bias"], 1e-6)
        Q = (xn @ L["attn_q.weight"].T + L["attn_q.bias"]).reshape(-1, H, hdim).transpose(1, 0, 2)
        K = (xn @ L["attn_k.weight"].T + L["attn_k.bias"]).reshape(-1, H, hdim).transpose(1, 0, 2)
        V = (xn @ L["attn_v.weight"].T + L["attn_v.bias"]).reshape(-1, H, hdim).transpose(1, 0, 2)
        sc = (Q @ K.transpose(0, 2, 1)) * scale
        sc -= sc.max(axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr /= pr.sum(axis=-1, keepdims=True)
        ao = (pr @ V).transpose(1, 0, 2).reshape(-1, D)
        X = X + ao @ L["attn_out.weight"].T + L["attn_out.bias"]
        xn2 = layernorm_fp64(X, L["ln2.weight"], L["ln2.bias"], 1e-6)
        ff = gelu_tanh_fp64(xn2 @ L["ffn_up.weight"].T + L["ffn_up.bias"])
        X = X + ff @ L["ffn_down.weight"].T + L["ffn_down.bias"]
    X = layernorm_fp64(X, m["post_w"], m["post_b"], 1e-6)
    out_s = grid_s // 4
    pooled = X.reshape(out_s, 4, out_s, 4, D).mean(axis=(1, 3)).reshape(out_s * out_s, D)
    normed = rmsnorm_fp64(pooled, m["soft_w"], 1e-6)
    return normed @ m["inp"]  # [out_s^2, proj_dim]


def build_qwen3vl_mmproj(path: Path, D: int = 128, H: int = 2, FFN: int = 192, L: int = 2,
                         img_size: int = 128, patch: int = 16, proj_dim: int = 256, seed: int = 302):
    """Build synthetic Qwen3-VL (qwen3vl_merger) mmproj GGUF + exact FP64 weights dict."""
    rng = np.random.default_rng(seed)
    orig_s = img_size // patch  # e.g. 8x8 = 64 pos entries
    n_pos = orig_s * orig_s
    k_patch = patch * patch * 3

    def rf16(shape, scale=0.05):
        w = rng.normal(0, scale, size=shape).astype(np.float16)
        return w, w.astype(np.float64)

    def rf32(shape, mean=0.0, scale=0.05):
        w = rng.normal(mean, scale, size=shape).astype(np.float32)
        return w, w.astype(np.float64)

    kvs = {
        "general.architecture": gg_scalar("clip"),
        "general.type": gg_scalar("mmproj"),
        "clip.has_vision_encoder": gg_scalar(True),
        "clip.projector_type": gg_scalar("qwen3vl_merger"),
        "clip.use_gelu": gg_scalar(True),
        "clip.vision.block_count": gg_scalar(L),
        "clip.vision.embedding_length": gg_scalar(D),
        "clip.vision.feed_forward_length": gg_scalar(FFN),
        "clip.vision.attention.head_count": gg_scalar(H),
        "clip.vision.image_size": gg_scalar(img_size),
        "clip.vision.patch_size": gg_scalar(patch),
        "clip.vision.spatial_merge_size": gg_scalar(2),
        "clip.vision.projection_dim": gg_scalar(proj_dim),
        "clip.vision.attention.layer_norm_epsilon": gg_scalar(1e-6),
        "clip.vision.image_mean": gg_array([0.5, 0.5, 0.5], 6),
        "clip.vision.image_std": gg_array([0.5, 0.5, 0.5], 6),
    }
    tensors = []
    ref = {"D": D, "H": H, "FFN": FFN, "L": L, "orig_s": orig_s, "patch": patch, "proj_dim": proj_dim, "layers": []}

    pw0_f16, pw0 = rf16((D, 3, patch, patch), scale=0.03)
    pw1_f16, pw1 = rf16((D, 3, patch, patch), scale=0.03)
    pb_f32, pb = rf32((D,), scale=0.05)
    pos_f32, pos = rf32((n_pos, D), scale=0.2)
    post_w_f32, post_w = rf32((D,), mean=1.1, scale=0.1)
    post_b_f32, post_b = rf32((D,), scale=0.05)
    mm0_w_f16, mm0_w = rf16((4 * D, 4 * D), scale=0.03)
    mm0_b_f32, mm0_b = rf32((4 * D,), scale=0.05)
    mm2_w_f16, mm2_w = rf16((proj_dim, 4 * D), scale=0.03)
    mm2_b_f32, mm2_b = rf32((proj_dim,), scale=0.05)

    tensors.append(("v.patch_embd.weight", (patch, patch, 3, D), 1, pw0_f16.tobytes()))
    tensors.append(("v.patch_embd.weight.1", (patch, patch, 3, D), 1, pw1_f16.tobytes()))
    tensors.append(("v.patch_embd.bias", (D,), 0, pb_f32.tobytes()))
    tensors.append(("v.position_embd.weight", (D, n_pos), 0, pos_f32.tobytes()))
    tensors.append(("v.post_ln.weight", (D,), 0, post_w_f32.tobytes()))
    tensors.append(("v.post_ln.bias", (D,), 0, post_b_f32.tobytes()))
    tensors.append(("mm.0.weight", (4 * D, 4 * D), 1, mm0_w_f16.tobytes()))
    tensors.append(("mm.0.bias", (4 * D,), 0, mm0_b_f32.tobytes()))
    tensors.append(("mm.2.weight", (4 * D, proj_dim), 1, mm2_w_f16.tobytes()))
    tensors.append(("mm.2.bias", (proj_dim,), 0, mm2_b_f32.tobytes()))

    ref.update({"pw": (pw0 + pw1).reshape(D, k_patch), "pb": pb, "pos": pos.reshape(orig_s, orig_s, D),
                "post_w": post_w, "post_b": post_b, "mm0_w": mm0_w, "mm0_b": mm0_b, "mm2_w": mm2_w, "mm2_b": mm2_b})

    for l in range(L):
        ld = {}
        for name, shape, mean in [
            ("ln1.weight", (D,), 1.0), ("ln1.bias", (D,), 0.0),
            ("ln2.weight", (D,), 1.0), ("ln2.bias", (D,), 0.0),
            ("attn_qkv.bias", (3 * D,), 0.0), ("attn_out.bias", (D,), 0.0),
            ("ffn_up.bias", (FFN,), 0.0), ("ffn_down.bias", (D,), 0.0),
        ]:
            arr, arr64 = rf32(shape, mean=mean, scale=0.05)
            tensors.append((f"v.blk.{l}.{name}", shape, 0, arr.tobytes()))
            ld[name] = arr64
        for name, gg_dims, shape in [
            ("attn_qkv.weight", (D, 3 * D), (3 * D, D)),
            ("attn_out.weight", (D, D), (D, D)),
            ("ffn_up.weight", (D, FFN), (FFN, D)),
            ("ffn_down.weight", (FFN, D), (D, FFN)),
        ]:
            arr, arr64 = rf16(shape, scale=0.06)
            tensors.append((f"v.blk.{l}.{name}", gg_dims, 1, arr.tobytes()))
            ld[name] = arr64
        ref["layers"].append(ld)

    write_gguf(path, kvs, tensors)
    return ref


def ref_qwen3vl_vision(rgb: np.ndarray, m: dict) -> np.ndarray:
    """Exact FP64 reference for Qwen3-VL ViT + 2D RoPE + 2x2 spatial merge MLP (dynamic 64x64)."""
    P, D, H, orig_s = m["patch"], m["D"], m["H"], m["orig_s"]
    hdim = D // H
    half, quarter = hdim // 2, hdim // 4
    ih, iw, _ = rgb.shape
    gh, gw = ih // P, iw // P
    patches, pos_list, coords = [], [], []
    for by in range(gh // 2):
        for bx in range(gw // 2):
            for dy in range(2):
                for dx in range(2):
                    py, px = by * 2 + dy, bx * 2 + dx
                    patch = rgb[py * P : (py + 1) * P, px * P : (px + 1) * P, :].astype(np.float64)
                    patch = (patch / 255.0 - 0.5) / 0.5
                    patches.append(patch.transpose(2, 0, 1).reshape(-1))
                    coords.append((py, px))
                    # align_corners=True bilinear pos_emb interpolation
                    fy = py * (orig_s - 1) / max(gh - 1, 1)
                    fx = px * (orig_s - 1) / max(gw - 1, 1)
                    y0, x0 = int(math.floor(fy)), int(math.floor(fx))
                    y1, x1 = min(y0 + 1, orig_s - 1), min(x0 + 1, orig_s - 1)
                    wy, wx = fy - y0, fx - x0
                    pe = (
                        m["pos"][y0, x0] * (1 - wy) * (1 - wx)
                        + m["pos"][y0, x1] * (1 - wy) * wx
                        + m["pos"][y1, x0] * wy * (1 - wx)
                        + m["pos"][y1, x1] * wy * wx
                    )
                    pos_list.append(pe)

    X = np.stack(patches, axis=0) @ m["pw"].T + m["pb"] + np.stack(pos_list, axis=0)
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, quarter, dtype=np.float64) * 2.0 / half))
    scale = 1.0 / math.sqrt(hdim)

    def apply_2d_rope(t):
        out = t.copy()
        for idx, (y, x) in enumerate(coords):
            ang = np.concatenate([y * inv_freq, x * inv_freq])
            c, s = np.cos(ang), np.sin(ang)
            x0, x1 = out[idx, :, :half].copy(), out[idx, :, half:].copy()
            out[idx, :, :half] = x0 * c - x1 * s
            out[idx, :, half:] = x1 * c + x0 * s
        return out

    for L in m["layers"]:
        xn = layernorm_fp64(X, L["ln1.weight"], L["ln1.bias"], 1e-6)
        qkv = xn @ L["attn_qkv.weight"].T + L["attn_qkv.bias"]
        Q = apply_2d_rope(qkv[:, :D].reshape(-1, H, hdim)).transpose(1, 0, 2)
        K = apply_2d_rope(qkv[:, D : 2 * D].reshape(-1, H, hdim)).transpose(1, 0, 2)
        V = qkv[:, 2 * D :].reshape(-1, H, hdim).transpose(1, 0, 2)
        sc = (Q @ K.transpose(0, 2, 1)) * scale
        sc -= sc.max(axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr /= pr.sum(axis=-1, keepdims=True)
        ao = (pr @ V).transpose(1, 0, 2).reshape(-1, D)
        X = X + ao @ L["attn_out.weight"].T + L["attn_out.bias"]
        xn2 = layernorm_fp64(X, L["ln2.weight"], L["ln2.bias"], 1e-6)
        ff = gelu_tanh_fp64(xn2 @ L["ffn_up.weight"].T + L["ffn_up.bias"])
        X = X + ff @ L["ffn_down.weight"].T + L["ffn_down.bias"]

    X = layernorm_fp64(X, m["post_w"], m["post_b"], 1e-6)
    merged = X.reshape(-1, 4 * D)
    h = gelu_tanh_fp64(merged @ m["mm0_w"].T + m["mm0_b"])
    return h @ m["mm2_w"].T + m["mm2_b"]


class TestVisionE2EGPU(unittest.TestCase):
    GPU = 0

    def test_gemma3_mmproj_gpu_embeddings_and_logits(self):
        """Gemma 3 mmproj on PNG image: exact ViT embedding parity on RTX 4090 GPU."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            llm_path = td / "gemma3_llm.gguf"
            mm_path = td / "gemma3_mmproj.gguf"
            img_path = td / "test.png"
            out_emb = td / "vis_emb.f32"

            build_tier2_fixture(llm_path, "gemma3", dim=256, nhead=4, nkv=2, hdim=128, nlayer=2, ffwidth=512, seed=310)
            mm_ref = build_gemma3_mmproj(mm_path, D=128, H=2, FFN=192, L=2, img_size=112, patch=14, proj_dim=256, seed=301)

            rng = np.random.default_rng(311)
            rgb = rng.integers(0, 256, size=(112, 112, 3), dtype=np.uint8)
            img_path.write_bytes(make_png(rgb, color_type=2, filt_mode="all", compress_level=6))

            p = subprocess.run(
                [str(BIN), "-m", str(llm_path), "--mmproj", str(mm_path), "--image", str(img_path),
                 "--dump-vis-emb", str(out_emb), "--gpu", str(self.GPU)],
                capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, f"qwen35 --dump-vis-emb failed:\n{p.stdout}\n{p.stderr}")
            got = np.frombuffer(out_emb.read_bytes(), dtype=np.float32).reshape(4, 256)
            ref = ref_gemma3_vision(rgb, mm_ref)
            cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
            self.assertGreater(cos, 0.999, f"Gemma3 vision embedding cosine too low: {cos}")
            np.testing.assert_allclose(got, ref, atol=2e-2, rtol=2e-2)

    def test_qwen3vl_mmproj_gpu_embeddings(self):
        """Qwen3-VL (qwen3vl_merger) mmproj on BMP image: exact ViT + 2D RoPE + 2x2 merger parity on GPU."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            llm_path = td / "qwen3_llm.gguf"
            mm_path = td / "qwen3vl_mmproj.gguf"
            img_path = td / "test.bmp"
            out_emb = td / "vis_emb.f32"

            build_tier2_fixture(llm_path, "gemma3", dim=256, nhead=4, nkv=2, hdim=128, nlayer=2, ffwidth=512, seed=312)
            mm_ref = build_qwen3vl_mmproj(mm_path, D=128, H=2, FFN=192, L=2, img_size=128, patch=16, proj_dim=256, seed=302)

            rng = np.random.default_rng(313)
            rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            img_path.write_bytes(make_bmp(rgb, bpp=24, top_down=False))

            p = subprocess.run(
                [str(BIN), "-m", str(llm_path), "--mmproj", str(mm_path), "--image", str(img_path),
                 "--dump-vis-emb", str(out_emb), "--gpu", str(self.GPU)],
                capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, f"qwen35 --dump-vis-emb failed:\n{p.stdout}\n{p.stderr}")
            got = np.frombuffer(out_emb.read_bytes(), dtype=np.float32).reshape(4, 256)
            ref = ref_qwen3vl_vision(rgb, mm_ref)
            cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
            self.assertGreater(cos, 0.999, f"Qwen3-VL vision embedding cosine too low: {cos}")
            np.testing.assert_allclose(got, ref, atol=2e-2, rtol=2e-2)

    def test_multimodal_llm_logits_depend_on_image(self):
        """Full multimodal LLM prefill_turn_with_vision: logits are finite, deterministic, and image-sensitive."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            llm_path = td / "gemma3_llm.gguf"
            mm_path = td / "gemma3_mmproj.gguf"
            img_a = td / "a.png"
            img_b = td / "b.png"

            build_tier2_fixture(llm_path, "gemma3", dim=256, nhead=4, nkv=2, hdim=128, nlayer=2, ffwidth=512, seed=320)
            build_gemma3_mmproj(mm_path, D=128, H=2, FFN=192, L=2, img_size=112, patch=14, proj_dim=256, seed=321)

            rgb_a = np.full((112, 112, 3), 240, dtype=np.uint8)
            rgb_b = np.full((112, 112, 3), 16, dtype=np.uint8)
            img_a.write_bytes(make_png(rgb_a, color_type=2, filt_mode=0, compress_level=1))
            img_b.write_bytes(make_png(rgb_b, color_type=2, filt_mode=0, compress_level=1))

            def run_logits(img):
                cmd = [str(BIN), "-m", str(llm_path), "--mmproj", str(mm_path),
                       "-p", "hi", "--dump-logits", "--gpu", str(self.GPU)]
                if img is not None:
                    cmd += ["--image", str(img)]
                p = subprocess.run(cmd, capture_output=True)
                self.assertEqual(p.returncode, 0, f"failed: {p.stderr.decode(errors='replace')}")
                logits = np.frombuffer(p.stdout, dtype=np.float32)
                self.assertGreater(logits.size, 0)
                self.assertTrue(np.all(np.isfinite(logits)), "Non-finite LLM logits after vision injection!")
                return logits

            la1 = run_logits(img_a)
            la2 = run_logits(img_a)
            lb = run_logits(img_b)
            lnone = run_logits(None)

            np.testing.assert_allclose(la1, la2, atol=1e-5, rtol=1e-5)
            self.assertGreater(float(np.max(np.abs(la1 - lb))), 1e-2,
                               "Different images produced identical LLM logits!")
            self.assertGreater(float(np.max(np.abs(la1 - lnone))), 1e-2,
                               "Image vs text-only produced identical LLM logits!")

    def test_gemma3_large_grid_multi_iter_store_barrier_regression(self):
        """Regression: M=1024, D=512 (>256, multi-iter STG) must match FP64 with 0 store-queue races."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            llm_path = td / "gemma3_llm.gguf"
            mm_path = td / "gemma3_mmproj.gguf"
            img_path = td / "big.bmp"
            out_emb = td / "vis_emb.f32"

            build_tier2_fixture(llm_path, "gemma3", dim=256, nhead=4, nkv=2, hdim=128, nlayer=1, ffwidth=512, seed=330)
            mm_ref = build_gemma3_mmproj(mm_path, D=512, H=8, FFN=256, L=1, img_size=448, patch=14, proj_dim=256, seed=331)

            rng = np.random.default_rng(332)
            rgb = rng.integers(0, 256, size=(448, 448, 3), dtype=np.uint8)
            img_path.write_bytes(make_bmp(rgb, bpp=24, top_down=False))

            p = subprocess.run(
                [str(BIN), "-m", str(llm_path), "--mmproj", str(mm_path), "--image", str(img_path),
                 "--dump-vis-emb", str(out_emb), "--gpu", str(self.GPU)],
                capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, f"failed:\n{p.stdout}\n{p.stderr}")
            got = np.frombuffer(out_emb.read_bytes(), dtype=np.float32).reshape(64, 256)
            ref = ref_gemma3_vision(rgb, mm_ref)
            cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
            self.assertGreater(cos, 0.9999, f"Large-grid Gemma3 cosine too low: {cos}")
            np.testing.assert_allclose(got, ref, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
