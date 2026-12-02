# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU metadata and launch-contract tests; kernels are covered by NPU tests."""

from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.triton.mamba import state_index


@pytest.fixture
def scatter_kernel(monkeypatch):
    launch = Mock()
    kernel = Mock()
    kernel.__getitem__ = Mock(return_value=launch)
    monkeypatch.setattr(state_index, "_scatter_ssm_states_kernel", kernel)
    return kernel, launch


@pytest.mark.parametrize("pending_dtype", [None, torch.int32, torch.int64])
def test_scatter_uses_one_launch_with_optional_strided_headers(scatter_kernel, pending_dtype):
    kernel, launch = scatter_kernel
    row_size = state_index.STATE_IO_BLOCK_SIZE + 1
    state = torch.zeros(5, row_size + 13)[:, :row_size]
    indices = torch.tensor([[3, -1], [0, -1], [2, -1]], dtype=torch.int64)[:, 0]
    source = torch.zeros(3, row_size + 7, dtype=torch.bfloat16)[:, :row_size]
    pending = None if pending_dtype is None else torch.ones(5, 8, dtype=pending_dtype)[:, 2]

    state_index.scatter_ssm_states_(state, indices, source, pending_lens=pending)

    kernel.__getitem__.assert_called_once_with((2, 3))
    launch.assert_called_once()
    args = launch.call_args.args
    assert args[0] is state
    assert args[1] is indices
    assert args[2] is source
    assert args[3] is pending
    assert args[4:] == (state.stride(0), indices.stride(0), source.stride(0), 0 if pending is None else 8)
    assert launch.call_args.kwargs == {
        "row_size": row_size,
        "HAS_PENDING": pending is not None,
        "BLOCK_SIZE": state_index.STATE_IO_BLOCK_SIZE,
        "num_warps": 8,
    }


@pytest.mark.parametrize("with_pending", [False, True])
def test_empty_scatter_does_not_launch(scatter_kernel, with_pending):
    kernel, launch = scatter_kernel
    state = torch.empty(5, 8)
    pending = torch.ones(5, dtype=torch.int32) if with_pending else None
    state_index.scatter_ssm_states_(state, torch.empty(0, dtype=torch.int32), torch.empty(0, 8), pending_lens=pending)
    kernel.__getitem__.assert_not_called()
    launch.assert_not_called()
    if pending is not None:
        torch.testing.assert_close(pending, torch.ones_like(pending))


@pytest.mark.parametrize(
    "invalid,error,message",
    [
        ("ndim", ValueError, "1D with one entry"),
        ("length", ValueError, "1D with one entry"),
        ("dtype", TypeError, "int32 or int64"),
        ("device", ValueError, "same device"),
        ("stride", ValueError, "must be positive"),
    ],
)
def test_scatter_rejects_invalid_header_metadata(scatter_kernel, invalid, error, message):
    kernel, launch = scatter_kernel
    pending = torch.ones(5, dtype=torch.int32)
    if invalid == "ndim":
        pending = pending[:, None]
    elif invalid == "length":
        pending = pending[:-1]
    elif invalid == "dtype":
        pending = pending.float()
    elif invalid == "device":
        pending = pending.to("meta")
    elif invalid == "stride":
        pending = pending[:1].expand(5)
    with pytest.raises(error, match=message):
        state_index.scatter_ssm_states_(
            torch.empty(5, 8), torch.tensor([2], dtype=torch.int32), torch.empty(1, 8), pending_lens=pending
        )
    kernel.__getitem__.assert_not_called()
    launch.assert_not_called()
