import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe.mega_moe_flydsl import (
    _config_tokens,
    _forward_accepts_config_tokens,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _TakesConfigTokens:
    def forward(self, x, wts, ids, *, slice_output=True, config_tokens=None):
        pass


class _NoConfigTokens:
    def forward(self, x, wts, ids, *, slice_output=True):
        pass


_FLASH = (5120, 2304, 384)
_PRO = (7168, 3072, 384)


def test_flash_ranks_pick_the_config_of_the_widest_source_rank(monkeypatch):
    path = "sglang.srt.layers.moe.mega_moe_flydsl.get_dp_global_num_tokens"
    # Busy ranks, an idle rank with zero rows, and the MTPR clamp.
    monkeypatch.setattr(path, lambda: [16384, 10542, 0, 16384])
    for run_tokens in (16384, 10542, 0):
        assert _config_tokens(_TakesConfigTokens, _FLASH, run_tokens, 16384) == 16384
    assert _config_tokens(_TakesConfigTokens, _FLASH, 0, 8192) == 8192
    # Without synced DP counts every rank runs the same rows.
    monkeypatch.setattr(path, lambda: None)
    assert _config_tokens(_TakesConfigTokens, _FLASH, 64, 512) == 64


def test_other_shapes_and_older_aiter_keep_the_per_rank_config(monkeypatch):
    monkeypatch.setattr(
        "sglang.srt.layers.moe.mega_moe_flydsl.get_dp_global_num_tokens",
        lambda: [300, 0],
    )
    assert _config_tokens(_TakesConfigTokens, _PRO, 0, 512) is None
    assert _config_tokens(_NoConfigTokens, _FLASH, 0, 512) is None
    assert _forward_accepts_config_tokens(_TakesConfigTokens)
    assert not _forward_accepts_config_tokens(_NoConfigTokens)


def test_idle_flash_rank_enters_with_the_widest_rank_config(monkeypatch):
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    seen = {}

    class Op:
        def forward(self, x, wts, ids, *, slice_output=True, config_tokens=None):
            seen.update(rows=x.shape[0], config_tokens=config_tokens)
            return x

    monkeypatch.setattr(mega, "get_dp_global_num_tokens", lambda: [16384, 0, 9000])
    monkeypatch.setattr(mega, "_select_mtpr", lambda forward_batch: 16384)
    monkeypatch.setattr(mega, "_get_or_build_mega_moe", lambda *a, **k: Op())
    monkeypatch.setattr(mega, "_swap_layer_weights", lambda op, layer: None)
    moe = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=_FLASH[0],
            num_experts_per_tok=6,
            moe_intermediate_size=_FLASH[1],
            swiglu_limit=0.0,
        ),
        num_fused_shared_experts=0,
        experts=SimpleNamespace(num_experts=_FLASH[2]),
        routed_scaling_factor=1.0,
        routed_scaling_factor_fused_in_topk=True,
    )
    mega._run_mega_routed(moe, torch.zeros(0, _FLASH[0]), None, None)
    assert seen == {"rows": 0, "config_tokens": 16384}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
