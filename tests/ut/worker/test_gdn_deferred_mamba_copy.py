# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_copy_spec, get_temporal_copy_spec
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from vllm_ascend.models.gdn_replay_layout import GDNReplayLayout
from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace
from vllm_ascend.worker.v2.model_states import mamba_hybrid
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


@pytest.fixture
def copy_state(monkeypatch):
    gdn_type = MambaAttentionBackendEnum.GDN_ATTN
    conv_type = MambaAttentionBackendEnum.SHORT_CONV
    model_copy_funcs = {
        gdn_type: (get_conv_copy_spec, get_temporal_copy_spec),
        conv_type: (get_conv_copy_spec,),
    }
    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    state._align_mode = True
    state._use_flashinfer_replayssm = False
    state._mamba_ctx = None
    state._mamba_state_copy_funcs = None
    state._layer_state_ranges = None
    state.max_num_reqs = 4
    state.device = torch.device("cpu")
    state.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    state.model = SimpleNamespace(get_mamba_state_copy_funcs=Mock(return_value=model_copy_funcs))
    monkeypatch.setattr(mamba_hybrid, "use_gdn_deferred_flush", lambda config: True)
    monkeypatch.setattr(
        mamba_hybrid,
        "get_mamba_groups",
        lambda config: [SimpleNamespace(mamba_type=gdn_type), SimpleNamespace(mamba_type=conv_type)],
    )
    monkeypatch.setattr(mamba_hybrid, "validate_mamba_state_copy_funcs", Mock())
    return state, model_copy_funcs


def _assert_deferred_copy_funcs(state, original):
    gdn_type = MambaAttentionBackendEnum.GDN_ATTN
    assert state._mamba_state_copy_funcs[gdn_type] == (
        get_conv_copy_spec,
        get_temporal_copy_spec,
        get_temporal_copy_spec,
    )
    # Model-level defaults may also be used by other workers or configurations.
    assert len(original[gdn_type]) == 2
    assert (
        state._mamba_state_copy_funcs[MambaAttentionBackendEnum.SHORT_CONV]
        is original[MambaAttentionBackendEnum.SHORT_CONV]
    )


def test_initialize_installs_pending_record_copy_before_context_allocation(copy_state, monkeypatch):
    state, original = copy_state
    kv_cache_config, block_tables = object(), object()

    def initialize_upstream(self, config, tables):
        assert self is state
        assert config is kv_cache_config
        assert tables is block_tables
        _assert_deferred_copy_funcs(state, original)

    monkeypatch.setattr(MambaHybridModelState, "initialize_kv_cache", initialize_upstream)
    state.initialize_kv_cache(kv_cache_config, block_tables)
    # Reinitialization must not append another descriptor.
    state.initialize_kv_cache(kv_cache_config, block_tables)
    state.model.get_mamba_state_copy_funcs.assert_called_once()
    mamba_hybrid.validate_mamba_state_copy_funcs.assert_called_once()


def test_lazy_context_includes_pending_records_and_keeps_persistent_tables(copy_state, monkeypatch):
    state, original = copy_state
    ctx = Mock(is_initialized=False)
    create = Mock(return_value=ctx)
    monkeypatch.setattr(mamba_hybrid.MambaSpecDecodeGPUContext, "create", create)
    block_table = torch.zeros((4, 3), dtype=torch.int32)
    kv_cache_config = object()

    assert state._ensure_align_ctx(kv_cache_config, [0], (block_table,)) is ctx
    _assert_deferred_copy_funcs(state, original)
    assert create.call_args.kwargs["copy_funcs"] is state._mamba_state_copy_funcs
    ctx.initialize_from_forward_context.assert_called_once_with(
        kv_cache_config,
        state.vllm_config.compilation_config.static_forward_context,
        state._mamba_state_copy_funcs,
        [block_table],
    )
    ctx.is_initialized = True
    assert state._ensure_align_ctx(kv_cache_config, [0], (torch.ones_like(block_table),)) is ctx
    create.assert_called_once()
    ctx.initialize_from_forward_context.assert_called_once()


def test_deferred_copy_ranges_include_third_component(copy_state, monkeypatch):
    state, _ = copy_state
    gdn = SimpleNamespace(mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
    conv = SimpleNamespace(mamba_type=MambaAttentionBackendEnum.SHORT_CONV)
    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["gdn.0", "gdn.1"], kv_cache_spec=gdn),
            SimpleNamespace(layer_names=["conv.0"], kv_cache_spec=conv),
        ]
    )
    state._mamba_spec = gdn
    state._mamba_group_ids = [0, 1]
    state._ensure_mamba_state_copy_funcs(config)
    monkeypatch.setattr(mamba_hybrid.mamba_utils, "_get_mamba_spec_for_layer", lambda group, name: group.kv_cache_spec)
    assert state._get_layer_state_ranges(config) == {"gdn.0": (0, 3), "gdn.1": (3, 6), "conv.0": (6, 7)}


def test_disabled_deferred_flush_preserves_existing_copy_prefix(copy_state, monkeypatch):
    state, original = copy_state
    monkeypatch.setattr(mamba_hybrid, "use_gdn_deferred_flush", lambda config: False)
    state._ensure_mamba_state_copy_funcs(object())
    assert state._mamba_state_copy_funcs is original
    assert len(state._mamba_state_copy_funcs[MambaAttentionBackendEnum.GDN_ATTN]) == 2


def test_flat_pending_component_descriptor_copies_header_records_and_head_padding():
    # Components are views into padded physical KV pages, not a contiguous
    # [num_pages, component_size] allocation. Copy only the component payload.
    backing = torch.zeros((3, 128), dtype=torch.float32)
    replay = backing[:, 32:96]
    replay[1] = torch.arange(64, dtype=torch.float32)
    descriptor = get_temporal_copy_spec(replay, [1, 2], 0, 1)
    assert descriptor.start_addr == replay[1].data_ptr()
    assert descriptor.num_elements == replay.shape[1]
    assert descriptor.num_elements < replay.stride(0)


def test_prefix_copy_on_write_preserves_the_complete_deferred_state():
    layout = GDNReplayLayout(num_value_heads=2, num_speculative_tokens=7, value_dim=4, key_dim=4)
    backing = torch.zeros((3, 64 + layout.storage_elements))
    conv = backing[:, :12].view(3, 3, 4)
    checkpoint = backing[:, 16:48].view(3, 2, 4, 4)
    replay = backing[:, 64:]
    pending, records = layout.unpack(replay)
    conv[1].fill_(2)
    checkpoint[1].fill_(3)
    pending[1] = 6
    records[1].fill_(4)

    copy_kv_cache_blocks_inplace(
        [(conv, checkpoint, replay)],
        3,
        [SimpleNamespace(src_block_id=1, dst_block_id=2)],
    )

    torch.testing.assert_close(conv[2], conv[1])
    torch.testing.assert_close(checkpoint[2], checkpoint[1])
    torch.testing.assert_close(replay[2].view(torch.int32), replay[1].view(torch.int32))
    assert pending.tolist() == [0, 6, 6]
    # A new request may overwrite its candidate records without changing the
    # shared prefix page or its accepted pending record count.
    records[2].zero_()
    pending[2] = 0
    assert pending[1] == 6
    assert torch.all(records[1] == 4)
