"""CPU checks of the ROCm Muse Spark SP last-layer attention tail glue (SGLANG_ROCM_MUSE_LAST_LAYER_ATTN_TAIL):
which query rows ``sp_attn_tail_rows`` keeps for ragged requests (shorter than, exactly, longer than one tile), the
kept rows' cu_seqlens_q, their alignment to the extend kernel's query blocks, and the refusals (no GPU)."""

import unittest
import unittest.mock
from types import SimpleNamespace

import torch

from sglang.srt.rocm_muse_spark import sequence_parallel as sp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

TILE = sp.ATTN_TAIL_Q_TILE
BLOCK_Q = 16  # muse_extend_gfx1250.CONFIG["BLOCK_Q"]


def _reference(lens, tile=TILE):
    """Each request's rows from the last multiple of ``tile`` (counted from its first row) to its end."""
    rows, cu, start = [], [0], 0
    for n in lens:
        first = start + (n - 1) // tile * tile
        rows.extend(range(first, start + n))
        cu.append(cu[-1] + (start + n - first))
        start += n
    return rows, cu


class TestMuseSparkAttnTailRows(CustomTestCase):
    def test_tile_is_a_multiple_of_the_kernel_block(self):
        self.assertEqual(TILE, 128)
        self.assertEqual(TILE % BLOCK_Q, 0)

    def test_ragged_requests(self):
        lens = (300, 128, 5, 257, 129, 1024)
        rows, cu = sp.sp_attn_tail_rows(lens)
        self.assertEqual((rows, cu), _reference(lens))
        # kept per request: 44, 128, 5, 1, 1, 128
        self.assertEqual([b - a for a, b in zip(cu, cu[1:])], [44, 128, 5, 1, 1, 128])
        self.assertEqual(cu[-1], len(rows))
        self.assertEqual(rows, sorted(rows))
        self.assertEqual(len(set(rows)), len(rows))
        # every kept range starts on a tile (hence BLOCK_Q) boundary from its request's
        # first row
        start = 0
        for n, a, b in zip(lens, cu, cu[1:]):
            first = rows[a] - start
            self.assertEqual(first % TILE, 0)
            self.assertEqual(first % BLOCK_Q, 0)
            # the request's last row is kept
            self.assertEqual(rows[b - 1], start + n - 1)
            start += n

    def test_short_requests_keep_everything(self):
        for lens in ((3,), (128,), (1, 7, 128), (TILE, TILE)):
            with self.subTest(lens=lens):
                self.assertIsNone(sp.sp_attn_tail_rows(lens))

    def test_one_row_past_a_tile(self):
        rows, cu = sp.sp_attn_tail_rows((129,))
        self.assertEqual(rows, [128])
        self.assertEqual(cu, [0, 1])
        rows, cu = sp.sp_attn_tail_rows((257, 2))
        self.assertEqual(rows, [256, 257, 258])
        self.assertEqual(cu, [0, 1, 3])

    def test_empty_request_refuses(self):
        self.assertIsNone(sp.sp_attn_tail_rows((300, 0, 5)))
        self.assertIsNone(sp.sp_attn_tail_rows(()))

    def test_other_tile(self):
        rows, cu = sp.sp_attn_tail_rows((40, 16, 17), tile=16)
        self.assertEqual((rows, cu), _reference((40, 16, 17), tile=16))
        self.assertEqual([b - a for a, b in zip(cu, cu[1:])], [8, 16, 1])

    def test_device_tensors(self):
        lens = [300, 5, 257]
        fb = SimpleNamespace(
            extend_seq_lens=torch.tensor(lens, dtype=torch.int64),
            extend_seq_lens_cpu=lens,
        )
        rows, cu = sp.sp_attn_tail(fb)
        ref_rows, ref_cu = _reference(lens)
        self.assertEqual(rows.dtype, torch.int64)
        self.assertEqual(cu.dtype, torch.int32)
        self.assertEqual(rows.tolist(), ref_rows)
        self.assertEqual(cu.tolist(), ref_cu)
        self.assertIsNone(sp.sp_attn_tail(SimpleNamespace(extend_seq_lens_cpu=None)))
        self.assertIsNone(sp.sp_attn_tail(SimpleNamespace(extend_seq_lens_cpu=[])))
        fb.extend_seq_lens_cpu = [128, 64]
        self.assertIsNone(sp.sp_attn_tail(fb))

    def test_attend_without_tail_calls_the_layer(self):
        calls = []

        def attn(q, k, v, fb, save_kv_cache=True):
            calls.append(save_kv_cache)
            return q * 2

        q = torch.ones(4, 6)
        out = sp.sp_attend(attn, q, None, None, None, None, save_kv_cache=False)
        self.assertTrue(torch.equal(out, q * 2))
        self.assertEqual(calls, [False])

    def test_attend_with_tail_zero_fills_the_other_rows(self):
        rows = torch.tensor([2, 5, 6])
        cu = torch.tensor([0, 1, 3], dtype=torch.int32)
        seen = {}

        class Backend:
            def forward_extend_trailing_rows(
                self, q, k, v, attn, fb, rows_, cu_, save_kv_cache=True
            ):
                seen["rows"], seen["cu"], seen["kv"] = rows_, cu_, save_kv_cache
                return q.index_select(0, rows_) + 1

        q = torch.arange(7, dtype=torch.float32).view(7, 1).expand(7, 3).contiguous()
        with unittest.mock.patch.object(sp, "get_attn_backend", return_value=Backend()):
            out = sp.sp_attend(
                None, q, None, None, None, (rows, cu), save_kv_cache=False
            )
        self.assertIs(seen["rows"], rows)
        self.assertIs(seen["cu"], cu)
        self.assertFalse(seen["kv"])
        self.assertEqual(out.shape, q.shape)
        self.assertTrue(torch.equal(out[rows], q[rows] + 1))
        other = torch.tensor([0, 1, 3, 4])
        self.assertEqual(out[other].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
