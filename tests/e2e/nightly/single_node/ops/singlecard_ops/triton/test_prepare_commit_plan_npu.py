# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integer reference checks for the RecoverSSM commit planner."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.ops.triton.mamba.prepare_commit_plan import prepare_commit_plan  # noqa: E402


@pytest.fixture
def npu():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    return torch.device("npu")


def assert_plan(plan, rows):
    expected = torch.tensor(rows, dtype=plan.dtype, device=plan.device).T
    batch = len(rows)
    torch.testing.assert_close(plan[:, :batch], expected, atol=0, rtol=0)
    torch.testing.assert_close(plan[1, :batch] + plan[2, :batch], plan[0, :batch], atol=0, rtol=0)
    assert not (plan[1, :batch].bool() & plan[2, :batch].bool()).any()
    torch.testing.assert_close(plan[:, batch:], torch.full_like(plan[:, batch:], -1), atol=0, rtol=0)


def test_prepare_commit_plan_clamps_accepted_prefix(npu):
    indices = torch.tensor([1, 2, 3, 4, 0, 6], dtype=torch.int32, device=npu)
    offsets = torch.tensor([0, 6, 8, 10, 12, 14, 14], dtype=torch.int32, device=npu)
    counts = torch.tensor([9, 9, -1, 0, 2, 2], dtype=torch.int32, device=npu)
    plan = torch.full((6, 8), -1, dtype=torch.int32, device=npu)
    prepare_commit_plan(counts, indices, offsets, *plan.unbind(), spec_query_len=5, null_block_id=0)
    # Accepted, state-only, boundary, final page, boundary page, boundary prefix.
    assert_plan(plan, [(5, 5, 0, 1, 0, 0), (2, 2, 0, 2, 0, 0), *([(0, 0, 0, 0, 0, 0)] * 4)])


def test_prepare_commit_plan_routes_aligned_pages(npu):
    indices = torch.tensor([1, 2, 3, 4, 0], dtype=torch.int32, device=npu)
    offsets = torch.tensor([0, -1, 5, -1, 10, -1, 15, -1, 20, -1, 25], dtype=torch.int64, device=npu)[::2]
    mapping = torch.tensor([1, -1, 3, -1, 0, -1, 4, -1, 2], dtype=torch.int32, device=npu)[::2]
    counts = torch.tensor([2, 4, 4, 2, 0], dtype=torch.int32, device=npu)
    computed = torch.tensor([1, 6, 6, 6, 6], dtype=torch.int32, device=npu)
    table = torch.tensor([[11, 12], [21, 22], [31, 32], [41, 42], [51, 52]], dtype=torch.int64, device=npu)
    table = table.repeat_interleave(2, dim=1)[:, ::2]
    plan = torch.full((6, 6), -1, dtype=torch.int32, device=npu)
    prepare_commit_plan(
        counts,
        indices,
        offsets,
        *plan.unbind(),
        spec_query_len=5,
        null_block_id=0,
        request_indices=mapping,
        block_table=table,
        num_computed_tokens=computed,
        mamba_block_size=8,
    )
    assert_plan(
        plan,
        [
            (4, 0, 4, 22, 21, 2),  # Crosses the boundary.
            (2, 0, 2, 41, 41, 2),  # Exactly ends at the boundary.
            (2, 2, 0, 11, 0, 7),  # No boundary page, with seven tokens to the next boundary.
            (0, 0, 0, 0, 0, 0),  # Zero acceptance.
            (0, 0, 0, 0, 0, 0),  # Null source page.
        ],
    )


def test_deferred_plan_covers_every_pending_and_acceptance_length(npu):
    # D=7: all 63 valid combinations, including zero acceptance and the
    # maximal 6 old + 8 current records. Reverse the sampler row mapping.
    pairs = [(pending, accepted) for pending in range(7) for accepted in range(9)]
    batch = len(pairs)
    indices = torch.arange(1, batch + 1, dtype=torch.int32, device=npu)
    starts = torch.arange(0, (batch + 1) * 8, 8, dtype=torch.int32, device=npu)
    counts = torch.tensor([c for _, c in reversed(pairs)], dtype=torch.int32, device=npu)
    mapping = torch.arange(batch - 1, -1, -1, dtype=torch.int32, device=npu)
    pending_storage = torch.zeros(batch + 1, 8, dtype=torch.int32, device=npu)
    pending_storage[1:, 0] = torch.tensor([p for p, _ in pairs], dtype=torch.int32, device=npu)
    plan = torch.full((9, batch), -1, dtype=torch.int32, device=npu)
    prepare_commit_plan(
        counts,
        indices,
        starts,
        *plan[:6].unbind(),
        spec_query_len=8,
        null_block_id=0,
        request_indices=mapping,
        pending_lens=pending_storage[:, 0],
        flush_lens=plan[6],
        next_pending_lens=plan[7],
        state_boundary_recovery_lens=plan[8],
        flush_threshold=7,
    )
    expected_flush = [p + c if c > 0 and p + c >= 7 else 0 for p, c in pairs]
    expected_pending = [p + c if c > 0 and p + c < 7 else 0 for p, c in pairs]
    torch.testing.assert_close(plan[6], torch.tensor(expected_flush, dtype=torch.int32, device=npu))
    torch.testing.assert_close(plan[7], torch.tensor(expected_pending, dtype=torch.int32, device=npu))
    torch.testing.assert_close(plan[8], torch.zeros_like(plan[8]))
    torch.testing.assert_close(plan[0], counts.flip(0))


def test_deferred_plan_separates_conv_and_ssm_boundary_lengths(npu):
    # pending=3, accepted=3: threshold is not reached, but the 1024 boundary
    # requires SSM replay lengths 3+2 and 3+3; conv still uses 2 and 3.
    # Row 1 changes page without crossing a boundary and must also flush.
    indices = torch.tensor([1, 2, 0, 4], dtype=torch.int32, device=npu)
    starts = torch.tensor([0, 8, 16, 24, 24], dtype=torch.int32, device=npu)
    counts = torch.tensor([3, 1, 8, 8], dtype=torch.int32, device=npu)
    pending = torch.tensor([0, 3, 2, 0, 4], dtype=torch.int32, device=npu)
    table = torch.tensor([[5, 6], [7, 8], [0, 0], [4, 9]], dtype=torch.int32, device=npu)
    computed = torch.tensor([1022, 1, 0, 1], dtype=torch.int32, device=npu)
    plan = torch.full((9, 4), -1, dtype=torch.int32, device=npu)
    prepare_commit_plan(
        counts,
        indices,
        starts,
        *plan[:6].unbind(),
        spec_query_len=8,
        null_block_id=0,
        block_table=table,
        num_computed_tokens=computed,
        mamba_block_size=1024,
        pending_lens=pending,
        flush_lens=plan[6],
        next_pending_lens=plan[7],
        state_boundary_recovery_lens=plan[8],
        flush_threshold=7,
    )
    expected = torch.tensor(
        [
            [3, 0, 3, 6, 5, 2, 6, 0, 5],
            [1, 1, 0, 7, 0, 1023, 3, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
        device=npu,
    ).T
    torch.testing.assert_close(plan, expected)
