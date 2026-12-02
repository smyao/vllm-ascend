# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mamba.state_index import (
    STATE_IO_BLOCK_SIZE,
    gather_ssm_states,
    scatter_ssm_states_,
)

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="Mamba state index tests require an Ascend NPU",
)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "state_shape,index_dtype,padding",
    [
        pytest.param(shape, index_dtype, padding, id=f"state_shape{shape_id}-index_dtype{dtype_id}-{padding}")
        for shape_id, (shape, paddings) in enumerate(
            [
                ((1, 1, STATE_IO_BLOCK_SIZE - 1), (13,)),
                ((1, 1, STATE_IO_BLOCK_SIZE), (0,)),
                ((1, 1, STATE_IO_BLOCK_SIZE + 1), (0, 13)),
                ((8, 128, 128), (0, 13)),
            ]
        )
        for dtype_id, index_dtype in enumerate((torch.int32, torch.int64))
        for padding in paddings
    ],
)
def test_gather_and_scatter_ssm_states(
    padding: int,
    index_dtype: torch.dtype,
    state_shape: tuple[int, ...],
) -> None:
    num_states = 5
    row_size = math.prod(state_shape)
    state_stride = row_size + padding
    storage_size = (num_states - 1) * state_stride + row_size
    inner_strides = []
    running_stride = 1
    for dim in reversed(state_shape):
        inner_strides.append(running_stride)
        running_stride *= dim
    inner_strides.reverse()

    storage = torch.full(
        (storage_size,),
        -1.0,
        dtype=torch.float32,
        device="npu",
    )
    state = torch.as_strided(
        storage,
        size=(num_states, *state_shape),
        stride=(state_stride, *inner_strides),
    )
    for state_idx in range(num_states):
        state[state_idx].fill_(state_idx + 0.25)

    indices = torch.tensor([3, 0, 2], dtype=index_dtype, device="npu")
    has_initial_state = torch.tensor([True, False, True], device="npu")

    gathered = gather_ssm_states(
        state,
        indices,
        has_initial_state,
        output_dtype=torch.bfloat16,
    )
    expected_gather = torch.stack([state[3], torch.zeros_like(state[0]), state[2]]).to(torch.bfloat16)
    torch.testing.assert_close(gathered, expected_gather, rtol=0, atol=0)

    source = (
        torch.arange(
            indices.numel() * row_size,
            dtype=torch.float32,
            device="npu",
        )
        .reshape(indices.numel(), *state_shape)
        .to(torch.bfloat16)
    )
    scatter_ssm_states_(state, indices, source)

    for source_idx, state_idx in enumerate((3, 0, 2)):
        torch.testing.assert_close(
            state[state_idx],
            source[source_idx].to(state.dtype),
            rtol=0,
            atol=0,
        )
    torch.testing.assert_close(
        state[1],
        torch.full_like(state[1], 1.25),
        rtol=0,
        atol=0,
    )

    if padding:
        storage_cpu = storage.cpu()
        for state_idx in range(num_states - 1):
            padding_start = state_idx * state_stride + row_size
            padding_end = (state_idx + 1) * state_stride
            torch.testing.assert_close(
                storage_cpu[padding_start:padding_end],
                torch.full((padding,), -1.0),
                rtol=0,
                atol=0,
            )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_rejects_empty_state_cache() -> None:
    state = torch.empty((0, 8), dtype=torch.float32, device="npu")
    indices = torch.empty((0,), dtype=torch.int32, device="npu")
    has_initial_state = torch.empty((0,), dtype=torch.bool, device="npu")

    with pytest.raises(ValueError, match="at least one row"):
        gather_ssm_states(state, indices, has_initial_state)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_rejects_overlapping_state_rows() -> None:
    row_size = 8
    storage = torch.zeros((2 * row_size,), dtype=torch.float32, device="npu")
    state = torch.as_strided(
        storage,
        size=(2, row_size),
        stride=(row_size - 1, 1),
    )
    indices = torch.tensor([0], dtype=torch.int32, device="npu")
    has_initial_state = torch.tensor([True], device="npu")

    with pytest.raises(ValueError, match=r"stride\(0\)"):
        gather_ssm_states(state, indices, has_initial_state)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("use_graph", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("pending_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("state_shape", [(2, 1, 513), (24, 128, 128)], ids=["tile-tail", "qwen27b-tp2"])
def test_scatter_clears_only_selected_nonzero_page_headers(
    use_graph: bool, pending_dtype: torch.dtype, state_shape: tuple[int, ...]
) -> None:
    num_states = 6
    batch_size = 3
    row_size = math.prod(state_shape)
    state_offset = 8
    header_offset = state_offset + row_size
    header_elements = 8
    record_elements = 32
    page_padding = 18
    page_elements = header_offset + header_elements + record_elements + page_padding
    pending_elements = (
        torch.empty((), dtype=pending_dtype).element_size() // torch.empty((), dtype=torch.float32).element_size()
    )

    initial = torch.full((num_states, page_elements), -113.0, dtype=torch.float32)
    initial_states = initial[:, state_offset:header_offset].view(num_states, *state_shape)
    for page_idx in range(num_states):
        initial_states[page_idx].fill_(page_idx + 0.25)
    initial_pending = initial[:, header_offset : header_offset + pending_elements].view(pending_dtype)[:, 0]
    initial_pending.copy_(torch.arange(1, num_states + 1, dtype=pending_dtype))

    storage = initial.to("npu")
    state = storage[:, state_offset:header_offset].view(num_states, *state_shape)
    pending = storage[:, header_offset : header_offset + pending_elements].view(pending_dtype)[:, 0]
    indices_storage = torch.tensor([[4, -1], [0, -1], [2, -1]], dtype=torch.int64, device="npu")
    indices = indices_storage[:, 0]
    source_storage = torch.zeros(batch_size, row_size + 16, dtype=torch.bfloat16, device="npu")
    source = source_storage[:, :row_size].view(batch_size, *state_shape)

    def scatter():
        scatter_ssm_states_(state, indices, source, pending_lens=pending)

    graph = None
    if use_graph:
        # Compile before capture; each replay must read updated device metadata.
        scatter()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            scatter()

    for step, selected_pages in enumerate(((4, 0, 2), (5, 0, 1))):
        source_cpu = (
            (torch.arange(batch_size * row_size, dtype=torch.float32) % 31 - 15 + step)
            .reshape(batch_size, *state_shape)
            .to(torch.bfloat16)
        )
        storage.copy_(initial)
        source.copy_(source_cpu)
        indices.copy_(torch.tensor(selected_pages, dtype=indices.dtype))
        if graph is None:
            scatter()
        else:
            graph.replay()

        expected = initial.clone()
        expected_states = expected[:, state_offset:header_offset].view(num_states, *state_shape)
        expected_pending = expected[:, header_offset : header_offset + pending_elements].view(pending_dtype)[:, 0]
        for row, page_idx in enumerate(selected_pages):
            expected_states[page_idx].copy_(source_cpu[row])
            if page_idx > 0:
                expected_pending[page_idx] = 0
        # Whole-allocation comparison covers untouched pages, null-page header,
        # header reservation, replay records, conv prefix, and page-tail padding.
        torch.testing.assert_close(storage.cpu().view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
