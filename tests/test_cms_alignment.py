"""Check token alignment when a middle CMS level fires before a slower level."""
from unittest.mock import patch

import pytest
import torch

from nested_learning.levels import LevelSpec
from nested_learning.model import HOPEModel, ModelConfig


@pytest.mark.parametrize("variant", ["hope_attention", "hope_hybrid", "hope_selfmod"])
@pytest.mark.parametrize("use_fast_state", [False, True])
def test_cms_levels_keep_temporal_alignment(variant: str, use_fast_state: bool) -> None:
    torch.manual_seed(0)
    model = HOPEModel(
        ModelConfig(
            vocab_size=32,
            dim=8,
            num_layers=1,
            heads=1,
            block_variant=variant,
            titan_level=LevelSpec(name="titan", update_period=1),
            cms_levels=(
                LevelSpec(name="fast", update_period=2),
                LevelSpec(name="mid", update_period=4),
                LevelSpec(name="slow", update_period=8),
            ),
        )
    ).eval()
    block = model.blocks[0]
    x = torch.randn(1, 8, 8)
    # Each position has a unique signal. Masked boundaries must also survive.
    signals = torch.arange(1, 9, dtype=torch.float32).view(1, 8, 1).expand_as(x).clone()
    signals[:, 3::4] = 0
    expected_mask = signals.abs().sum(dim=-1) > 0

    method = "_update_cms_chunk_fast" if use_fast_state else "_update_cms_chunk"
    with torch.no_grad(), patch.object(block, method, return_value=1.0) as update:
        if use_fast_state:
            state = model.init_fast_state().blocks[0]
            for start in (0, 4):
                block._cms_forward_online_fast(
                    x[:, start : start + 4],
                    state,
                    signals[:, start : start + 4],
                    None,
                    finalize_updates=False,
                )
        else:
            block._cms_forward_online(x, signals, None, finalize_updates=False)

    offset = int(use_fast_state)
    for level, count in (("fast", 4), ("mid", 2), ("slow", 1)):
        calls = [c.args[offset:] for c in update.call_args_list if c.args[offset] == level]
        assert len(calls) == count
        actual_signals = torch.cat([c[2] for c in calls], dim=1)
        actual_mask = torch.cat([c[3] for c in calls], dim=1)
        assert torch.equal(actual_signals, signals), level
        assert torch.equal(actual_mask, expected_mask), level
