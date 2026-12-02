# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred GDN operator tests against an independent token recurrence."""

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (  # noqa: E402
    check_accuracy,
    cpu_reference,
    model_inputs,
    npu_device,
    replay_commit,
)
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit import (  # noqa: E402
    gather_gdn_pending_state,
    gdn_recoverssm_commit,
    materialize_gdn_pending_state,
    reset_gdn_pending_state,
)
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify  # noqa: E402

npu = pytest.fixture(npu_device, name="npu")


def address_table(state, records):
    return torch.tensor(
        [[[state.data_ptr()], [state.stride(0)]], [[records.data_ptr()], [records.stride(0)]]],
        dtype=torch.int64,
        device=state.device,
    )


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("hk,hv,key,value", [(2, 6, 33, 47), (8, 24, 128, 128)])
@pytest.mark.parametrize("accepted", [(3, 3, 3, 1, 6, 8), (6, 8), (1, 1, 1, 1, 1, 1, 1)])
@torch.inference_mode()
def test_deferred_verify_and_flush(npu, record_property, graph_mode, hk, hv, key, value, accepted):
    """Reuse one graph with changing counts, page order, and poisoned tails."""
    query_len, threshold, capacity = 8, 7, 14
    pages = 4
    state = torch.randn(pages, hv, value, key, device=npu) * 0.02
    width = value + key + 1
    # Two FP32 padding lanes per head reproduce the production 128x128
    # record-head padding at capacity 14. Count rows are strided as a header.
    storage = torch.full((pages, hv, capacity * width + 2), -7.0, device=npu)
    records = storage[..., :-2].unflatten(-1, (capacity, width))
    records.fill_(float("nan"))
    count_storage = torch.full((pages, 8), -91, dtype=torch.int32, device=npu)
    pending = count_storage[:, 0]
    pending.zero_()
    pending[0] = 999  # Null rows must not read this invalid header.
    indices = torch.tensor([1, 2, 0, 3], dtype=torch.int32, device=npu)
    starts = torch.tensor([0, 8, 16, 24, 24], dtype=torch.int32, device=npu)
    inputs = model_inputs(npu, 24, hk, hv, key, value)
    output = torch.empty_like(inputs[-1])
    table = address_table(state, records)
    zero = torch.zeros(4, dtype=torch.int32, device=npu)
    flush_lens = torch.zeros_like(zero)
    golden = state.detach().cpu().double()
    pending_cpu = [0] * pages

    def launch():
        return gdn_recoverssm_verify(
            *inputs,
            checkpoint_state=state,
            replay_cache=records,
            query_start_loc=starts,
            state_indices=indices,
            spec_query_len=query_len,
            pending_lens=pending,
            replay_capacity=capacity,
            out=output,
        )

    graph = None
    if graph_mode:
        launch()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            launch()

    for step, count in enumerate(accepted):
        order = [1, 2, 0, 3] if step % 2 == 0 else [2, 1, 0, 3]
        indices.copy_(torch.tensor(order, dtype=indices.dtype, device=npu))
        for destination, source in zip(inputs, model_inputs(npu, 24, hk, hv, key, value)):
            destination.copy_(source)
        checkpoint_before = state.clone()
        counts_before = count_storage.clone()
        prefixes_before = {page: records[page, :, : pending_cpu[page]].clone() for page in order[:2]}
        expected, histories, expected_records = cpu_reference(inputs, golden, [0, 8, 16, 24, 24], order)
        if graph is None:
            launch()
        else:
            graph.replay()

        check_accuracy(output, expected, record_property, f"step{step}/verify")
        torch.testing.assert_close(state, checkpoint_before, atol=0, rtol=0)
        torch.testing.assert_close(count_storage, counts_before, atol=0, rtol=0)
        for row, page in enumerate(order[:2]):
            prior = pending_cpu[page]
            torch.testing.assert_close(records[page, :, :prior], prefixes_before[page], atol=0, rtol=0)
            check_accuracy(
                records[page, :, prior : prior + query_len],
                expected_records[page],
                record_property,
                f"step{step}/page{page}/records",
            )
            golden[page] = histories[row][count]
            # Poison every rejected/unwritten slot before either next verify
            # or flush can read it. A wrong effective length becomes NaN.
            records[page, :, prior + count :].fill_(float("nan"))

        totals = [pending_cpu[page] + count for page in order[:2]]
        should_flush = [total >= threshold for total in totals]
        flush_lens.copy_(torch.tensor([totals[i] if should_flush[i] else 0 for i in range(2)] + [0, 0], device=npu))
        gdn_recoverssm_commit(
            state,
            records,
            table,
            indices,
            flush_lens,
            indices,
            zero,
            zero,
            spec_query_len=query_len,
            replay_capacity=capacity,
            align_mode=False,
        )
        for row, page in enumerate(order[:2]):
            if should_flush[row]:
                check_accuracy(state[page], golden[page], record_property, f"step{step}/page{page}/flush")
                pending_cpu[page] = 0
            else:
                torch.testing.assert_close(state[page], checkpoint_before[page], atol=0, rtol=0)
                pending_cpu[page] = totals[row]
            # The caller publishes metadata only after commit has completed.
            pending[page] = pending_cpu[page]
        torch.testing.assert_close(state[[0, 3]], checkpoint_before[[0, 3]], atol=0, rtol=0)
        assert torch.all(storage[..., -2:] == -7)
        assert torch.all(count_storage[:, 1:] == -91)


@pytest.mark.parametrize("boundary_len,total_len", [(5, 6), (7, 14)])
@torch.inference_mode()
def test_deferred_commit_cumulative_boundary(npu, record_property, boundary_len, total_len):
    """Boundary lengths count from the old checkpoint, not this query start."""
    hk, hv, dim, capacity = 8, 24, 128, 14
    state = torch.randn(4, hv, dim, dim, device=npu) * 0.02
    replay = torch.full((4, hv, capacity, 2 * dim + 1), float("nan"), device=npu)
    inputs = model_inputs(npu, total_len, hk, hv, dim, dim)
    _, histories, records = cpu_reference(inputs, state, [0, total_len], [1])
    replay[1, :, :total_len].copy_(records[1])
    before = state.clone()
    one = torch.ones(1, dtype=torch.int32, device=npu)
    gdn_recoverssm_commit(
        state,
        replay,
        address_table(state, replay),
        one,
        torch.full_like(one, total_len),
        torch.full_like(one, 2),
        one,
        torch.full_like(one, boundary_len),
        spec_query_len=8,
        replay_capacity=capacity,
        align_mode=True,
    )
    check_accuracy(state[1], histories[0][boundary_len], record_property, "boundary")
    check_accuracy(state[2], histories[0][total_len], record_property, "final")
    torch.testing.assert_close(state[[0, 3]], before[[0, 3]], atol=0, rtol=0)


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("hk,hv,key,value", [(2, 6, 33, 47), (8, 24, 128, 128)])
@torch.inference_mode()
def test_materialize_before_prefill(npu, record_property, graph_mode, hk, hv, key, value):
    state = torch.randn(4, hv, value, key, device=npu) * 0.02
    replay = torch.full((4, hv, 14, value + key + 1), float("nan"), device=npu)
    inputs = model_inputs(npu, 12, hk, hv, key, value)
    _, histories, records = cpu_reference(inputs, state, [0, 6, 12], [1, 2])
    replay[1, :, :3].copy_(records[1][:, :3])
    replay[2, :, :6].copy_(records[2])
    count_storage = torch.full((4, 8), -91, dtype=torch.int32, device=npu)
    pending = count_storage[:, 0]
    pending.copy_(torch.tensor([999, 3, 6, 999], dtype=torch.int32, device=npu))
    # Page 3 belongs to a new request: stale headers and poisoned records must
    # be ignored, while its header must be initialized before future verify.
    indices = torch.tensor([1, 2, 3, 0, -1], dtype=torch.int32, device=npu)
    initial = torch.tensor([True, True, False, True, True], device=npu)
    before = state.clone()
    records_before = replay.clone()

    def launch():
        materialize_gdn_pending_state(
            state,
            replay,
            pending,
            indices,
            spec_query_len=8,
            replay_capacity=14,
            has_initial_state=initial,
        )

    replay_commit(launch, [state, count_storage], graph_mode)
    check_accuracy(state[1], histories[0][3], record_property, "materialize/page1")
    check_accuracy(state[2], histories[1][6], record_property, "materialize/page2")
    torch.testing.assert_close(state[[0, 3]], before[[0, 3]], atol=0, rtol=0)
    torch.testing.assert_close(replay, records_before, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(pending, torch.tensor([999, 0, 0, 0], dtype=torch.int32, device=npu))
    assert torch.all(count_storage[:, 1:] == -91)


@torch.inference_mode()
def test_reset_exported_checkpoint_headers(npu):
    storage = torch.full((4, 8), -91, dtype=torch.int32, device=npu)
    pending = storage[:, 0]
    pending.copy_(torch.tensor([999, 3, 4, 5], dtype=torch.int32, device=npu))
    indices = torch.tensor([1, 2, 3, 0, -1], dtype=torch.int32, device=npu)
    offsets = torch.tensor([0, 7, 0, 5, 5], dtype=torch.int32, device=npu)
    reset_gdn_pending_state(pending, indices, valid_offsets=offsets)
    torch.testing.assert_close(pending, torch.tensor([999, 3, 0, 5], dtype=torch.int32, device=npu))
    assert torch.all(storage[:, 1:] == -91)


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("hk,hv,key,value", [(2, 6, 33, 47), (8, 24, 128, 128)])
@pytest.mark.parametrize("output_dtype", [None, torch.bfloat16])
@torch.inference_mode()
def test_gather_pending_state_without_cache_writes(npu, record_property, graph_mode, hk, hv, key, value, output_dtype):
    """Replay graph counts 0/1/6 while preserving padded caches and headers."""
    pages, rows, capacity = 5, 8, 14
    state_storage = torch.full((pages, hv, value * key + 16), -5.0, device=npu)
    state = state_storage[..., :-16].unflatten(-1, (value, key))
    state.copy_(torch.randn_like(state) * 0.02)
    state[0].fill_(float("nan"))
    state[4].fill_(float("nan"))
    width = value + key + 1
    replay_storage = torch.full((pages, hv, capacity * width + 2), -7.0, device=npu)
    replay = replay_storage[..., :-2].unflatten(-1, (capacity, width))
    replay.fill_(float("nan"))
    inputs = model_inputs(npu, 18, hk, hv, key, value)
    _, histories, reference_records = cpu_reference(inputs, state, [0, 6, 12, 18], [1, 2, 3])
    count_storage = torch.full((pages, 8), -91, dtype=torch.int32, device=npu)
    pending = count_storage[:, 0]
    pending.copy_(torch.tensor([999, 0, 1, 6, 999], dtype=torch.int32, device=npu))
    page_order = [1, 2, 3, 4, 0, -1, 2, 1]
    index_storage = torch.zeros(rows, 2, dtype=torch.int32, device=npu)
    indices = index_storage[:, 0]
    indices.copy_(torch.tensor(page_order, dtype=indices.dtype, device=npu))
    mask_storage = torch.zeros(rows, 2, dtype=torch.bool, device=npu)
    initial = mask_storage[:, 0]
    initial.copy_(torch.tensor([True, True, True, False, True, True, True, True], device=npu))
    for page, count in enumerate((0, 1, 6), start=1):
        replay[page, :, :count].copy_(reference_records[page][:, :count])

    def launch():
        return gather_gdn_pending_state(
            state,
            indices,
            initial,
            replay_state=replay,
            pending_lens=pending,
            spec_query_len=8,
            replay_capacity=capacity,
            output_dtype=output_dtype,
        )

    graph = None
    captured_output = None
    if graph_mode:
        launch()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured_output = launch()

    for step, counts in enumerate(((0, 1, 6), (6, 0, 1), (1, 6, 0))):
        for page, count in enumerate(counts, start=1):
            pending[page] = count
            replay[page].fill_(float("nan"))
            replay[page, :, :count].copy_(reference_records[page][:, :count])
        before = [tensor.clone() for tensor in (state_storage, replay_storage, count_storage)]
        if graph is None:
            actual = launch()
        else:
            graph.replay()
            actual = captured_output
        assert actual is not None
        assert actual.is_contiguous()
        assert actual.dtype == (torch.float32 if output_dtype is None else output_dtype)
        expected = torch.zeros(rows, hv, value, key, dtype=torch.float64)
        for row, page in enumerate(page_order):
            if 0 < page < 4:
                expected[row] = histories[page - 1][counts[page - 1]]
        check_accuracy(actual, expected, record_property, f"gather/step{step}")

        # Also check the exact old FP32 materialize -> output cast sequence.
        # Unique source indices avoid races in the in-place reference path.
        materialized = state.clone()
        materialize_gdn_pending_state(
            materialized,
            replay,
            pending.clone(),
            torch.tensor([1, 2, 3], dtype=torch.int32, device=npu),
            spec_query_len=8,
            replay_capacity=capacity,
        )
        old_output = torch.zeros_like(actual)
        for row, page in enumerate(page_order):
            if 0 < page < 4:
                old_output[row].copy_(materialized[page].to(actual.dtype))
        torch.testing.assert_close(actual, old_output, atol=0, rtol=0)
        for tensor, original in zip((state_storage, replay_storage, count_storage), before):
            torch.testing.assert_close(tensor, original, atol=0, rtol=0, equal_nan=True)


@torch.inference_mode()
def test_gather_pending_state_empty_batch(npu):
    state = torch.empty(2, 2, 4, 4, device=npu)
    actual = gather_gdn_pending_state(
        state,
        torch.empty(0, dtype=torch.int32, device=npu),
        torch.empty(0, dtype=torch.bool, device=npu),
        replay_state=torch.empty(2, 2, 14, 9, device=npu),
        pending_lens=torch.empty(2, dtype=torch.int32, device=npu),
        spec_query_len=8,
        replay_capacity=14,
    )
    assert actual.shape == (0, 2, 4, 4)
    assert actual.dtype == torch.float32
    assert actual.is_contiguous()
