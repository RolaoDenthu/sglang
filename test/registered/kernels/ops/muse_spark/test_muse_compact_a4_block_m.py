"""Muse compact A4 verify experts (gfx950): the 32-slot blocks used from LARGE_ROWS give the same per-slot bits as
16-slot blocks, including experts that span several blocks under skewed EP4 routing.

One GPU: python3 -m pytest -q test/registered/kernels/ops/muse_spark/test_muse_compact_a4_block_m.py
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.moe import mxfp4_compact_a4_moe as C
from sglang.srt.rocm_muse_spark import mxfp4_moe
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

E, START, TOPK = 64, 64, 8

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    ),
    reason="scaled fp4 MFMA needs gfx950",
)


@pytest.fixture(scope="module")
def weights():
    g = torch.Generator(device="cuda").manual_seed(0)
    experts = SimpleNamespace(
        w13_weight=torch.randint(
            0, 256, (E, 8192, 2048), dtype=torch.uint8, device="cuda", generator=g
        ),
        w2_weight=torch.randint(
            0, 256, (E, 4096, 2048), dtype=torch.uint8, device="cuda", generator=g
        ),
        w13_weight_scale=torch.randint(
            118, 125, (E, 8192, 128), dtype=torch.uint8, device="cuda", generator=g
        ),
        w2_weight_scale=torch.randint(
            118, 125, (E, 4096, 128), dtype=torch.uint8, device="cuda", generator=g
        ),
        num_local_experts=E,
        expert_hidden_size=4096,
        intermediate_size=4096,
        native_dropped=False,
    )
    mxfp4_moe.prepare_a4w4_weights(experts, keep_native=False)
    return mxfp4_moe._compact_a4_operands(experts)


def test_the_32_slot_blocks_start_at_the_verify_widths():
    # TP4 / EP4 verify with 8 draft tokens: batch 16 (128 rows) and up
    assert (C.BLOCK_M, C.BLOCK_M_LARGE, C.LARGE_ROWS) == (16, 32, 128)


@torch.no_grad()
@pytest.mark.parametrize("m", [C.LARGE_ROWS, 160, 192, 256, 384])
# 0: uniform routing; 0.08: about 34 of the 64 local experts routed at 160 rows; 0.3: about 15
@pytest.mark.parametrize("sigma", [0.0, 0.08, 0.3])
def test_block_sizes_bit_identical(weights, m, sigma):
    g = torch.Generator(device="cuda").manual_seed(m)
    x = (torch.randn(m, 4096, device="cuda", generator=g) * 0.5).bfloat16()
    logits = (
        torch.rand(m, 256, device="cuda", generator=g)
        + torch.randn(256, device="cuda", generator=g) * sigma
    )
    ids = torch.topk(logits, TOPK, dim=1)[1].int()
    flat = ids.flatten()
    loc = (flat >= START) & (flat < START + E)
    default = C.compact_a4_experts(x, ids, *weights, local_start=START, shuffled=True)
    small = C.compact_a4_experts(
        x, ids, *weights, local_start=START, shuffled=True, block_m=C.BLOCK_M
    )
    assert torch.equal(default[loc], small[loc])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
