# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page ownership, capacity and aliasing for deferred GDN replay storage."""

import pytest
import torch

from vllm_ascend.models.gdn_replay_layout import GDNReplayLayout


def test_qwen_27b_deferred_records_fit_existing_page():
    layout = GDNReplayLayout(24, 7, 128, 128)
    assert (layout.query_len, layout.flush_threshold, layout.capacity) == (8, 7, 14)
    assert layout.head_stride_bytes == 14400
    assert layout.storage_shape == (86408,)
    component_bytes = layout.storage_elements * 4
    assert component_bytes == 345632
    state_bytes = 102400 + 1572864
    kernel_page_bytes = 128 * 2048
    page_bytes = ((state_bytes + component_bytes + kernel_page_bytes - 1) // kernel_page_bytes) * kernel_page_bytes
    assert page_bytes == 2097152
    assert page_bytes - state_bytes - component_bytes == 76256


@pytest.mark.parametrize("num_spec", [1, 2, 7, 8, 15])
def test_pending_prefix_and_full_verify_window_fit(num_spec):
    layout = GDNReplayLayout(24, num_spec, 128, 128)
    for pending in range(layout.flush_threshold):
        assert pending + layout.query_len <= layout.capacity
        for accepted in range(layout.query_len + 1):
            total = pending + accepted
            after = 0 if total >= layout.flush_threshold else total
            assert 0 <= after < layout.flush_threshold


@pytest.mark.parametrize("shape", [(0, 7, 128, 128), (24, 0, 128, 128), (24, 7, 0, 128), (24, 7, 128, -1)])
def test_layout_rejects_nonpositive_geometry(shape):
    with pytest.raises(ValueError, match="must be positive"):
        GDNReplayLayout(*shape)


@pytest.mark.parametrize("num_spec,key_dim,value_dim", [(7, 128, 128), (2, 7, 9), (1, 1, 1)])
def test_unpack_preserves_page_offset_and_all_padding(num_spec, key_dim, value_dim):
    layout = GDNReplayLayout(3, num_spec, value_dim, key_dim)
    prefix = 16
    page_stride = layout.storage_elements + 32
    backing = torch.full((prefix + 3 * page_stride,), -123.0, dtype=torch.float32)
    original = backing.view(torch.int32).clone()
    storage = torch.as_strided(backing, (3, layout.storage_elements), (page_stride, 1), storage_offset=prefix)
    pending, records = layout.unpack(storage)

    assert pending.shape == (3,) and pending.dtype == torch.int32
    assert records.shape == (3, 3, layout.capacity, layout.record_width)
    assert records.stride() == (page_stride, layout.head_stride_elements, layout.record_width, 1)
    pending[1] = num_spec - 1
    records[1].fill_(5.0)

    expected = original.clone()
    expected[prefix + page_stride] = num_spec - 1
    record_bits = torch.tensor(5.0, dtype=torch.float32).view(torch.int32)
    for head in range(3):
        start = prefix + page_stride + layout.header_elements + head * layout.head_stride_elements
        expected[start : start + layout.capacity * layout.record_width] = record_bits
    torch.testing.assert_close(backing.view(torch.int32), expected, rtol=0, atol=0)
    assert pending.data_ptr() == storage.data_ptr()
    assert records.data_ptr() == storage.data_ptr() + 32


def test_unpack_rejects_wrong_storage_without_touching_memory():
    layout = GDNReplayLayout(3, 7, 128, 128)
    with pytest.raises(ValueError, match="two-dimensional FP32"):
        layout.unpack(torch.zeros(2, layout.storage_elements, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="incompatible page geometry"):
        layout.unpack(torch.zeros(2, layout.storage_elements - 1))
    with pytest.raises(ValueError, match="must not overlap"):
        layout.unpack(torch.zeros(1, layout.storage_elements).expand(2, -1))
