# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for persistent GDN replay binding and commit ordering."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import recoverssm_gdn as gdn_context
from vllm_ascend.models.gdn_replay_layout import GDNReplayLayout


def make_layer(*, deferred=True, page_gap=0, checkpoint_dtype=torch.float32):
    pages, hk, hv, dk, dv, query_len, history = 5, 2, 6, 4, 4, 8, 4
    layout = GDNReplayLayout(hv, query_len - 1, dv, dk) if deferred else None
    if layout is not None:
        storage = torch.zeros(pages, layout.storage_elements + page_gap)
        replay = storage[:, : layout.storage_elements]
    else:
        replay = torch.zeros(pages, hv, query_len, dv + dk + 1)
    return SimpleNamespace(
        kv_cache=(
            torch.zeros(pages, 2 * hk * dk + hv * dv, query_len + history - 1, dtype=torch.bfloat16),
            torch.zeros(pages, hv, dv, dk, dtype=checkpoint_dtype),
            replay,
        ),
        _gdn_replay_layout=layout,
        num_k_heads=hk,
        tp_size=1,
    )


@pytest.fixture
def create_context(monkeypatch):
    monkeypatch.setattr(gdn_context, "is_conv_state_dim_first", lambda: True)

    def create(*layers, query_len=8):
        return gdn_context.GDNRecoverSSMCommitContext.create(layers, spec_query_len=query_len, max_num_reqs=3)

    return create


@pytest.fixture
def launches(monkeypatch):
    calls = Mock()
    for name in ("prepare_commit_plan", "gdn_recoverssm_commit", "compact_conv_state"):
        monkeypatch.setattr(gdn_context, name, getattr(calls, name))
    return calls


def request_tensors():
    return (
        torch.tensor([3, 1], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor([0, 8, 9], dtype=torch.int32),
    )


def test_binding_preserves_page_local_counters_and_physical_strides(create_context):
    layers = [make_layer(page_gap=gap) for gap in (8, 16)]
    for layer in layers:
        pending, _ = layer._gdn_replay_layout.unpack(layer.kv_cache[2])
        pending[2] = 3
    context = create_context(*layers)

    assert context.defer_flush
    for index, (layer, cache) in enumerate(zip(layers, context.layer_caches)):
        assert cache.pending_lens[2] == 3
        assert cache.pending_lens.data_ptr() == layer.kv_cache[2].data_ptr()
        assert cache.replay.data_ptr() == layer.kv_cache[2].data_ptr() + 32
        assert cache.replay_block_stride == layer.kv_cache[2].stride(0)
        assert context._pending_cache_address_stride_table[:, index].tolist() == [
            cache.pending_lens.data_ptr(),
            cache.pending_lens.stride(0),
        ]
    assert context.commit_plan.commit_lens.untyped_storage().nbytes() == 9 * 3 * 4


@pytest.mark.parametrize("align_mode", [False, True])
def test_deferred_commits_cumulative_ssm_before_publishing_current_round_conv(
    create_context, launches, monkeypatch, align_mode
):
    context = create_context(make_layer(), make_layer(page_gap=8))
    accepted, indices, starts = request_tensors()
    plan = context.commit_plan
    original_plan_storage = plan.commit_lens.untyped_storage().data_ptr()
    alignment = (
        {
            "block_table": torch.tensor([[1, 3], [2, 4]], dtype=torch.int32),
            "num_computed_tokens": torch.tensor([15, 7], dtype=torch.int32),
            "mamba_block_size": 16,
        }
        if align_mode
        else {}
    )

    # No per-step tensor storage may be allocated by the orchestration layer.
    monkeypatch.setattr(torch, "empty", Mock(side_effect=AssertionError("unexpected per-step allocation")))
    for _ in range(2):
        context.commit(accepted, indices, starts, **alignment)
    assert [entry[0] for entry in launches.mock_calls] == [
        "prepare_commit_plan",
        "gdn_recoverssm_commit",
        "compact_conv_state",
    ] * 2
    assert plan.commit_lens.untyped_storage().data_ptr() == original_plan_storage
    prepared = launches.prepare_commit_plan.call_args
    assert prepared.kwargs["pending_lens"] is context.layer_caches[0].pending_lens
    assert prepared.kwargs["flush_lens"] is plan.flush_lens
    assert prepared.kwargs["next_pending_lens"] is plan.next_pending_lens
    assert prepared.kwargs["state_boundary_recovery_lens"] is plan.state_boundary_recovery_lens
    assert prepared.kwargs["flush_threshold"] == 7
    committed = launches.gdn_recoverssm_commit.call_args
    assert committed.args[4] is plan.flush_lens
    assert committed.args[7] is plan.state_boundary_recovery_lens
    assert committed.kwargs == {"spec_query_len": 8, "align_mode": align_mode, "replay_capacity": 14}
    compacted = launches.compact_conv_state.call_args
    assert compacted.args[6] is plan.commit_lens
    assert compacted.args[9] is plan.boundary_recovery_lens
    assert compacted.kwargs["next_pending_lens"] is plan.next_pending_lens
    assert (
        compacted.kwargs["pending_base_addrs"].data_ptr() == context._pending_cache_address_stride_table[0].data_ptr()
    )
    assert (
        compacted.kwargs["pending_block_strides"].data_ptr()
        == context._pending_cache_address_stride_table[1].data_ptr()
    )


@pytest.mark.parametrize("commit_conv", [False, True])
def test_immediate_mode_retains_original_plan_and_kernel_contract(create_context, launches, commit_conv):
    context = create_context(make_layer(deferred=False))
    context.commit(*request_tensors(), commit_conv=commit_conv)

    assert not context.defer_flush
    assert context.commit_plan.commit_lens.untyped_storage().nbytes() == 6 * 3 * 4
    assert context.commit_plan.flush_lens is None
    assert context._pending_cache_address_stride_table is None
    expected = ["prepare_commit_plan", "gdn_recoverssm_commit"]
    if commit_conv:
        expected.insert(1, "compact_conv_state")
    assert [entry[0] for entry in launches.mock_calls] == expected
    assert "pending_lens" not in launches.prepare_commit_plan.call_args.kwargs
    committed = launches.gdn_recoverssm_commit.call_args
    assert committed.args[4] is context.commit_plan.commit_lens
    assert committed.args[7] is context.commit_plan.boundary_recovery_lens
    assert committed.kwargs == {"spec_query_len": 8, "align_mode": False}


def test_deferred_mode_cannot_skip_pending_publication(create_context, launches):
    context = create_context(make_layer())
    with pytest.raises(ValueError, match="requires convolution finalization"):
        context.commit(*request_tensors(), commit_conv=False)
    assert launches.mock_calls == []


def test_deferred_context_validates_policy_dtype_and_window(create_context):
    with pytest.raises(ValueError, match="share the replay policy"):
        create_context(make_layer(), make_layer(deferred=False))
    with pytest.raises(ValueError, match="requires FP32"):
        create_context(make_layer(checkpoint_dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="match the speculative window"):
        create_context(make_layer(), query_len=7)


def test_deferred_empty_batch_does_not_launch(create_context, launches):
    context = create_context(make_layer())
    empty = torch.empty(0, dtype=torch.int32)
    context.commit(empty, empty, torch.tensor([0], dtype=torch.int32))
    assert launches.mock_calls == []
