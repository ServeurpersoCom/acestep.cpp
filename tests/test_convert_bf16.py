#!/usr/bin/env python3
"""Unit and regression tests for F32 -> BF16 conversion in convert.py."""

import json
import struct
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import gguf  # type: ignore

    HAS_REAL_GGUF = hasattr(gguf, "GGUFWriter") and hasattr(gguf, "GGUFReader")
except ImportError:
    HAS_REAL_GGUF = False
    _gguf_stub = types.ModuleType("gguf")
    _gguf_stub.GGMLQuantizationType = types.SimpleNamespace(BF16=30, F16=1)
    sys.modules["gguf"] = _gguf_stub

try:
    import torch  # type: ignore

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import convert  # noqa: E402


def _ref_f32_to_bf16_rne_finite_u16(u32_val):
    """Pure-Python IEEE-754 round-to-nearest-even reference for finite float32 patterns."""
    abs_u32 = u32_val & 0x7FFFFFFF
    if abs_u32 == 0x7F800000:
        return (u32_val >> 16) & 0xFFFF
    if abs_u32 > 0x7F800000:
        return ((u32_val >> 16) | 0x0040) & 0xFFFF
    lsb = (u32_val >> 16) & 1
    return ((u32_val + 0x7FFF + lsb) >> 16) & 0xFFFF


def _write_safetensors(path, tensors):
    """Write a minimal safetensors file from {name: (dtype_str, ndarray)}."""
    header = {}
    payload = bytearray()
    offset = 0
    for name, (dtype_str, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(payload)


class TestF32ToBF16RNE(unittest.TestCase):
    def test_edge_cases(self):
        cases = [
            ("pos_zero", 0x00000000, 0x0000),
            ("neg_zero", 0x80000000, 0x8000),
            ("smallest_subnormal_pos", 0x00000001, 0x0000),
            ("smallest_subnormal_neg", 0x80000001, 0x8000),
            ("subnormal_tie_even_down", 0x00008000, 0x0000),
            ("subnormal_tie_odd_up", 0x00018000, 0x0002),
            ("subnormal_above_halfway", 0x00008001, 0x0001),
            ("subnormal_to_normal_tie_pos", 0x007F8000, 0x0080),
            ("subnormal_to_normal_tie_neg", 0x807F8000, 0x8080),
            ("normal_one_exact", 0x3F800000, 0x3F80),
            ("normal_one_below_tie", 0x3F807FFF, 0x3F80),
            ("normal_one_tie_even_down", 0x3F808000, 0x3F80),
            ("normal_one_above_tie", 0x3F808001, 0x3F81),
            ("normal_tie_odd_up", 0x3F818000, 0x3F82),
            ("neg_tie_even_toward_zero", 0xBF808000, 0xBF80),
            ("neg_tie_odd_away_from_zero", 0xBF818000, 0xBF82),
            ("max_bf16_exact_pos", 0x7F7F0000, 0x7F7F),
            ("max_bf16_below_tie_pos", 0x7F7F7FFF, 0x7F7F),
            ("overflow_tie_pos_inf", 0x7F7F8000, 0x7F80),
            ("overflow_max_f32_pos_inf", 0x7F7FFFFF, 0x7F80),
            ("overflow_tie_neg_inf", 0xFF7F8000, 0xFF80),
            ("overflow_max_f32_neg_inf", 0xFF7FFFFF, 0xFF80),
            ("pos_inf", 0x7F800000, 0x7F80),
            ("neg_inf", 0xFF800000, 0xFF80),
        ]
        u32 = np.array([c[1] for c in cases], dtype=np.uint32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = convert.f32_to_bf16_rne(u32)
        self.assertEqual(caught, [], f"Unexpected warnings: {[str(w.message) for w in caught]}")
        self.assertEqual(got.dtype, np.uint16)
        for idx, (label, _, expected) in enumerate(cases):
            self.assertEqual(int(got[idx]), expected, f"{label}: got 0x{int(got[idx]):04X}, expected 0x{expected:04X}")

    def test_nan_remains_quiet_nan_never_inf(self):
        nan_inputs = [
            ("snan_low_payload_pos", 0x7F800001, 0x7FC0),
            ("snan_low_payload_neg", 0xFF800001, 0xFFC0),
            ("snan_low_all_ones_pos", 0x7F80FFFF, 0x7FC0),
            ("snan_low_all_ones_neg", 0xFF80FFFF, 0xFFC0),
            ("qnan_canonical_pos", 0x7FC00000, 0x7FC0),
            ("qnan_canonical_neg", 0xFFC00000, 0xFFC0),
            ("qnan_all_ones_neg", 0xFFFFFFFF, 0xFFFF),
        ]
        u32 = np.array([c[1] for c in nan_inputs], dtype=np.uint32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = convert.f32_to_bf16_rne(u32)
        self.assertEqual(caught, [], f"Unexpected warnings: {[str(w.message) for w in caught]}")
        for idx, (label, _, expected) in enumerate(nan_inputs):
            val = int(got[idx])
            self.assertGreater(val & 0x7FFF, 0x7F80, f"{label} collapsed to non-NaN: 0x{val:04X}")
            self.assertNotIn(val, (0x7F80, 0xFF80), f"{label} collapsed to Inf")
            self.assertNotEqual(val & 0x0040, 0, f"{label} is not a quiet NaN: 0x{val:04X}")
            self.assertEqual(val, expected, f"{label}: got 0x{val:04X}, expected 0x{expected:04X}")

    def test_shapes_contiguity_and_endianness(self):
        base = np.array(
            [
                [0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000],
                [0x00000000, 0x80000000, 0x7F7FFFFF, 0x7F800001],
                [0x007F8000, 0xFF800000, 0x3F800000, 0x3F808001],
            ],
            dtype=np.uint32,
        )
        expected = np.array(
            [[_ref_f32_to_bf16_rne_finite_u16(int(v)) for v in row] for row in base],
            dtype=np.uint16,
        )

        # 0-D scalar
        got_0d = convert.f32_to_bf16_rne(np.uint32(0x3F818000))
        self.assertEqual(got_0d.shape, ())
        self.assertEqual(int(got_0d), 0x3F82)

        # 1-D, 2-D, 3-D
        for shaped, exp in [
            (base.reshape(-1), expected.reshape(-1)),
            (base, expected),
            (base.reshape(2, 3, 2), expected.reshape(2, 3, 2)),
        ]:
            got = convert.f32_to_bf16_rne(shaped)
            self.assertEqual(got.shape, shaped.shape)
            self.assertEqual(got.dtype, np.uint16)
            np.testing.assert_array_equal(got, exp)

        # Non-contiguous slice
        sliced = base[:, ::2]
        self.assertFalse(sliced.flags["C_CONTIGUOUS"])
        got_sliced = convert.f32_to_bf16_rne(sliced)
        self.assertEqual(got_sliced.shape, sliced.shape)
        np.testing.assert_array_equal(got_sliced, expected[:, ::2])

        # Empty shapes
        for empty_shape in [(0,), (2, 0)]:
            empty_arr = np.empty(empty_shape, dtype=np.uint32)
            got_empty = convert.f32_to_bf16_rne(empty_arr)
            self.assertEqual(got_empty.shape, empty_shape)
            self.assertEqual(got_empty.dtype, np.uint16)

        # Explicit little-endian and big-endian uint32 inputs
        for endian_dtype in ("<u4", ">u4"):
            arr_e = base.astype(endian_dtype)
            got_e = convert.f32_to_bf16_rne(arr_e)
            self.assertEqual(got_e.dtype, np.uint16)
            np.testing.assert_array_equal(got_e, expected)

    def test_exhaustive_low16_grid_and_deterministic_random_finite(self):
        uppers = np.array(
            [0x0000, 0x007F, 0x3F80, 0x3F81, 0x7F7F, 0xBF80, 0xBF81, 0xFF7F],
            dtype=np.uint32,
        )
        lows = np.arange(65536, dtype=np.uint32)
        grid_u32 = ((uppers[:, None] << np.uint32(16)) | lows[None, :]).reshape(-1)
        got_grid = convert.f32_to_bf16_rne(grid_u32)

        # Vectorized reference check matching IEEE-754 RNE for all finite values
        lsb_grid = (grid_u32 >> np.uint32(16)) & np.uint32(1)
        ref_grid = ((grid_u32 + np.uint32(0x7FFF) + lsb_grid) >> np.uint32(16)).astype(np.uint16)
        np.testing.assert_array_equal(got_grid, ref_grid)

        rng = np.random.default_rng(20261213)
        rand_u32 = rng.integers(0, 0x100000000, size=100_000, dtype=np.uint32)
        rand_u32 = rand_u32[(rand_u32 & np.uint32(0x7F800000)) < np.uint32(0x7F800000)]
        got_rand = convert.f32_to_bf16_rne(rand_u32)
        lsb_rand = (rand_u32 >> np.uint32(16)) & np.uint32(1)
        ref_rand = ((rand_u32 + np.uint32(0x7FFF) + lsb_rand) >> np.uint32(16)).astype(np.uint16)
        np.testing.assert_array_equal(got_rand, ref_rand)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this Python environment")
    def test_torch_bfloat16_bitwise_parity_finite(self):
        uppers = np.array(
            [0x0000, 0x0001, 0x007F, 0x0080, 0x3F80, 0x3F81, 0x7F7F, 0x8000, 0x807F, 0xBF80, 0xBF81, 0xFF7F],
            dtype=np.uint32,
        )
        lows = np.arange(65536, dtype=np.uint32)
        grid_u32 = ((uppers[:, None] << np.uint32(16)) | lows[None, :]).reshape(-1)

        rng = np.random.default_rng(20261213)
        rand_u32 = rng.integers(0, 0x100000000, size=100_000, dtype=np.uint32)
        rand_u32 = rand_u32[(rand_u32 & np.uint32(0x7F800000)) < np.uint32(0x7F800000)]

        specials = np.array([0x7F800000, 0xFF800000, 0x00000000, 0x80000000], dtype=np.uint32)
        all_u32 = np.concatenate([specials, grid_u32, rand_u32])

        got = convert.f32_to_bf16_rne(all_u32)
        pt_bf16 = torch.from_numpy(all_u32.view(np.float32).copy()).to(torch.bfloat16)
        pt_u16 = pt_bf16.view(torch.int16).numpy().view(np.uint16)
        np.testing.assert_array_equal(got, pt_u16)

    @unittest.skipUnless(HAS_REAL_GGUF, "gguf package is not installed in this Python environment")
    def test_convert_model_gguf_f32_rne_bf16_passthrough_and_f16(self):
        bf16_src = np.array(
            [[0x3F80, 0xBF80, 0x0001, 0x8000], [0x7F7F, 0x7F80, 0x7FC0, 0x0000]],
            dtype=np.uint16,
        )
        f16_src = np.array([[1.5, -0.25, 0.0], [3.25, -4.5, 65504.0]], dtype=np.float16)
        f32_u32 = np.array(
            [
                [0x3F808000, 0x3F808001, 0x3F818000, 0xBF808000],
                [0xBF818000, 0x7F7FFFFF, 0x80000000, 0x7F800001],
            ],
            dtype=np.uint32,
        )
        expected_f32_bf16 = np.array(
            [
                [0x3F80, 0x3F81, 0x3F82, 0xBF80],
                [0xBF82, 0x7F80, 0x8000, 0x7FC0],
            ],
            dtype=np.uint16,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ckpt = root / "acestep-v15-synthetic"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(
                json.dumps({"num_hidden_layers": 1, "hidden_size": 4}),
                encoding="utf-8",
            )
            _write_safetensors(
                ckpt / "model.safetensors",
                {
                    "bf16_weight": ("BF16", bf16_src),
                    "f16_weight": ("F16", f16_src),
                    "f32_weight": ("F32", f32_u32.astype("<u4")),
                },
            )
            out_gguf = root / "out.gguf"
            ok = convert.convert_model("acestep-v15-synthetic", str(ckpt), str(out_gguf), "dit")
            self.assertTrue(ok)

            reader = gguf.GGUFReader(str(out_gguf), "r")
            tensors = {t.name: t for t in reader.tensors}

            self.assertEqual(tensors["bf16_weight"].tensor_type, gguf.GGMLQuantizationType.BF16)
            got_bf16 = np.array(tensors["bf16_weight"].data, copy=False).view(np.uint16).reshape(bf16_src.shape)
            np.testing.assert_array_equal(got_bf16, bf16_src)

            self.assertEqual(tensors["f16_weight"].tensor_type, gguf.GGMLQuantizationType.F16)
            got_f16 = np.array(tensors["f16_weight"].data, copy=False).view(np.float16).reshape(f16_src.shape)
            np.testing.assert_array_equal(got_f16, f16_src)

            self.assertEqual(tensors["f32_weight"].tensor_type, gguf.GGMLQuantizationType.BF16)
            got_f32 = np.array(tensors["f32_weight"].data, copy=False).view(np.uint16).reshape(f32_u32.shape)
            np.testing.assert_array_equal(got_f32, expected_f32_bf16)

            # Verify LM "model." prefix normalization remains intact
            lm_ckpt = root / "acestep-5Hz-lm-synthetic"
            lm_ckpt.mkdir()
            (lm_ckpt / "config.json").write_text(
                json.dumps({"num_hidden_layers": 1, "hidden_size": 4}),
                encoding="utf-8",
            )
            _write_safetensors(
                lm_ckpt / "model.safetensors",
                {"embed_tokens.weight": ("BF16", bf16_src)},
            )
            lm_gguf = root / "lm.gguf"
            self.assertTrue(convert.convert_model("acestep-5Hz-lm-synthetic", str(lm_ckpt), str(lm_gguf), "lm"))
            lm_reader = gguf.GGUFReader(str(lm_gguf), "r")
            lm_names = {t.name for t in lm_reader.tensors}
            self.assertIn("model.embed_tokens.weight", lm_names)

    def test_chunk_boundaries_non_contiguous_and_non_mutation(self):
        rng = np.random.default_rng(20261213)
        specials = np.array(
            [
                0x00000000, 0x80000000, 0x00008000, 0x00018000,
                0x007F8000, 0x3F808000, 0x3F818000, 0xBF818000,
                0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                0x7F800001, 0xFF800001, 0x7FC00000, 0xFFFFFFFF,
            ],
            dtype=np.uint32,
        )

        # Small chunk size boundaries: chunk-1, chunk, chunk+1, 2*chunk+13
        chunk = 16
        for size in (chunk - 1, chunk, chunk + 1, 2 * chunk + 13):
            base_vals = rng.integers(0, 0x100000000, size=size, dtype=np.uint32)
            base_vals[: min(size, len(specials))] = specials[: min(size, len(specials))]
            base_vals.flags.writeable = False
            snapshot = base_vals.copy()

            got = convert.f32_to_bf16_rne(base_vals, chunk_elems=chunk)
            exp = np.array([_ref_f32_to_bf16_rne_finite_u16(int(v)) for v in snapshot], dtype=np.uint16)
            self.assertEqual(got.dtype, np.uint16)
            self.assertEqual(got.shape, snapshot.shape)
            np.testing.assert_array_equal(got, exp)
            np.testing.assert_array_equal(base_vals, snapshot)

        # Non-contiguous 2D slice & explicit big-endian >u4 across multiple chunks
        mat = rng.integers(0, 0x100000000, size=(9, 10), dtype=np.uint32)
        mat[0, ::2] = specials[:5]
        sliced = mat[:, ::2]
        self.assertFalse(sliced.flags["C_CONTIGUOUS"])
        sliced_snap = sliced.copy()
        got_nc = convert.f32_to_bf16_rne(sliced, chunk_elems=chunk)
        exp_nc = np.array([[_ref_f32_to_bf16_rne_finite_u16(int(v)) for v in row] for row in sliced_snap], dtype=np.uint16)
        self.assertEqual(got_nc.shape, sliced.shape)
        np.testing.assert_array_equal(got_nc, exp_nc)
        np.testing.assert_array_equal(sliced, sliced_snap)

        be_arr = mat.astype(">u4")
        be_arr.flags.writeable = False
        got_be = convert.f32_to_bf16_rne(be_arr, chunk_elems=chunk)
        exp_be = np.array([[_ref_f32_to_bf16_rne_finite_u16(int(v)) for v in row] for row in mat], dtype=np.uint16)
        np.testing.assert_array_equal(got_be, exp_be)

        # Default chunk boundary (_RNE_CHUNK_ELEMS + 7) + non-mutation
        default_chunk = convert._RNE_CHUNK_ELEMS
        large = rng.integers(0, 0x100000000, size=default_chunk + 7, dtype=np.uint32)
        large[: len(specials)] = specials
        large[-len(specials) :] = specials
        large.flags.writeable = False
        got_large = convert.f32_to_bf16_rne(large)
        self.assertEqual(got_large.shape, large.shape)
        self.assertEqual(got_large.dtype, np.uint16)
        exp_head = np.array([_ref_f32_to_bf16_rne_finite_u16(int(v)) for v in large[:32]], dtype=np.uint16)
        exp_tail = np.array([_ref_f32_to_bf16_rne_finite_u16(int(v)) for v in large[-32:]], dtype=np.uint16)
        exp_mid = np.array(
            [_ref_f32_to_bf16_rne_finite_u16(int(v)) for v in large[default_chunk - 8 : default_chunk + 7]],
            dtype=np.uint16,
        )
        np.testing.assert_array_equal(got_large[:32], exp_head)
        np.testing.assert_array_equal(got_large[-32:], exp_tail)
        np.testing.assert_array_equal(got_large[default_chunk - 8 : default_chunk + 7], exp_mid)


if __name__ == "__main__":
    unittest.main()
