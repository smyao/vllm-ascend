# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise deferred state restoration through the production layer dispatch."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.forward_context import ForwardContext, override_forward_context

from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention
from vllm_ascend.attention.gdn_attn_builder import GDNSpecCausalConv1dMetadata, GDNSpecDecodeMetadata
from vllm_ascend.models.gdn_replay_layout import GDNReplayLayout

from .test_gdn_mixed_batch import _make_layer, _make_mixed_metadata


@pytest.mark.parametrize("spec", [False, True])
@pytest.mark.parametrize("has_initial_state", [False, True])
@pytest.mark.parametrize("prefill_backend", ["triton", "fla", "checkpoint"])
def test_deferred_dispatch_restores_only_non_spec_rows_and_preserves_page_views(
    spec, has_initial_state, prefill_backend
):
    layer = _make_layer()
    layout = GDNReplayLayout(1, 7, 2, 2)
    layer.use_gdn_recoverssm = True
    layer._gdn_replay_layout = layout
    layer.num_spec = 7
    layer._ascend_internal_checkpoint_enabled = prefill_backend == "checkpoint"
    layer._exports_checkpoints = prefill_backend == "checkpoint"
    raw_records = torch.zeros(3, layout.storage_elements + 16)[:, : layout.storage_elements]
    layer.kv_cache = (torch.zeros(3, 6, 10), torch.zeros(3, 1, 2, 2), raw_records)
    pending, records = layout.unpack(raw_records)
    pending[1] = 2
    pending[2] = 3 if has_initial_state else 999  # recycled, uninitialized header
    prefill_pending = int(pending[2])
    metadata = _make_mixed_metadata()
    metadata.non_spec_state_indices_tensor = torch.tensor([1, 2], dtype=torch.int32)
    metadata.prefill_state_indices = torch.tensor([2], dtype=torch.int32)
    metadata.prefill_has_initial_state = torch.tensor([has_initial_state])
    if spec:
        metadata.num_spec_decodes = metadata.num_spec_decode_tokens = 1
        metadata.num_decodes = metadata.num_decode_tokens = 0
        metadata.spec_token_indx = torch.tensor([0])
        metadata.non_spec_token_indx = torch.tensor([1, 2])
        metadata.spec_state_indices_tensor = torch.tensor([[1]], dtype=torch.int32)
        metadata.spec_sequence_masks = torch.tensor([True, False])
        metadata.spec_decode_metadata = GDNSpecDecodeMetadata(
            spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                cache_indices=torch.tensor([1], dtype=torch.int32),
                num_accepted_tokens=torch.ones(1, dtype=torch.int32),
            ),
            actual_seq_lengths=None,
        )

    events = []

    def materialize(state, replay, counts, indices, **kwargs):
        assert replay.data_ptr() == records.data_ptr()
        assert replay.stride() == records.stride()
        assert counts.data_ptr() == pending.data_ptr()
        assert kwargs["spec_query_len"] == 8
        assert kwargs["replay_capacity"] == 14
        assert "has_initial_state" not in kwargs, "prefill must fuse recovery into its gather"
        torch.testing.assert_close(indices, torch.tensor([1], dtype=torch.int32))
        events.append("restore_decode")
        # Kernels are mocked here: validate ordering and aliasing, not recurrence.
        counts[indices.long()] = 0

    def gather(state, indices, initial, **kwargs):
        assert state is layer.kv_cache[1]
        assert indices is metadata.prefill_state_indices
        assert initial is metadata.prefill_has_initial_state
        assert kwargs["replay_state"].data_ptr() == records.data_ptr()
        assert kwargs["replay_state"].stride() == records.stride()
        assert kwargs["pending_lens"].data_ptr() == pending.data_ptr()
        assert kwargs["spec_query_len"] == 8
        assert kwargs["replay_capacity"] == 14
        assert pending[2] == prefill_pending
        events.append("gather_prefill")
        return torch.full((1, 1, 2, 2), 5.0 if has_initial_state else 0.0)

    def scatter(state, indices, source, **kwargs):
        assert state is layer.kv_cache[1]
        assert indices is metadata.prefill_state_indices
        assert kwargs["pending_lens"].data_ptr() == pending.data_ptr()
        assert pending[2] == prefill_pending
        events.append("scatter_prefill")
        state[indices.long()] = source
        pending[indices.long()] = 0

    def verify(*args, **kwargs):
        assert kwargs["replay_cache"].data_ptr() == records.data_ptr()
        assert kwargs["pending_lens"].data_ptr() == pending.data_ptr()
        assert kwargs["replay_capacity"] == 14
        assert kwargs["spec_query_len"] == 8
        assert pending[1] == 2
        events.append("verify")
        return args[6].clone()

    def recurrent(q, k, v, state, **kwargs):
        assert pending[1] == 0
        events.append("decode")
        return v.clone()

    def prefill(**kwargs):
        assert pending[2] == prefill_pending
        torch.testing.assert_close(kwargs["initial_state"], torch.full((1, 1, 2, 2), 5.0 if has_initial_state else 0.0))
        events.append("prefill")
        return kwargs["v"].clone(), torch.full_like(kwargs["initial_state"], 7.0)

    def checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial_state):
        return prefill(v=v, initial_state=initial_state)

    context = ForwardContext(
        no_compile_layers={layer.prefix: layer}, attn_metadata={layer.prefix: metadata}, slot_mapping={}
    )
    with ExitStack() as stack:
        stack.enter_context(override_forward_context(context))
        replacements = {
            "get_pcp_group": {"return_value": SimpleNamespace(world_size=1)},
            "get_current_hardware_profile": {
                "return_value": SimpleNamespace(supports=lambda _: prefill_backend == "fla")
            },
            "_get_fla_gdn_prefill_op": {"return_value": object() if prefill_backend == "fla" else None},
            "DeviceOperator.fused_gdn_gating": {
                "side_effect": lambda log, a, b, bias: (torch.zeros_like(a)[None], torch.ones_like(b)[None])
            },
            "materialize_gdn_pending_state": {"side_effect": materialize},
            "gather_gdn_pending_state": {"side_effect": gather},
            "scatter_ssm_states_": {"side_effect": scatter},
            "gdn_recoverssm_verify": {"side_effect": verify},
            "recurrent_gated_delta_rule": {"side_effect": recurrent},
            "chunk_gated_delta_rule": {"side_effect": prefill},
            "DeviceOperator.fla_gdn_prefill": {"side_effect": prefill},
            "run_gdn_checkpoint_prefill": {"side_effect": checkpoint_prefill},
            "ensure_gdn_checkpoint_workspace": {},
            "causal_conv1d_update": {"side_effect": lambda x, *args, **kwargs: x.clone()},
            "causal_conv1d_fn": {"side_effect": lambda x, *args, **kwargs: x.clone()},
            "l2norm_fwd": {"side_effect": lambda x: x},
            "clear_ssm_states": {},
            "wait_for_kv_layer_from_connector": {},
            "record_attention_compute_start": {},
            "maybe_save_kv_layer_to_connector": {},
        }
        for name, kwargs in replacements.items():
            stack.enter_context(patch(f"vllm_ascend.attention.gdn.{name}", **kwargs))
        AscendGatedDeltaNetAttention._forward_core(
            layer,
            torch.zeros(3, 6, dtype=torch.bfloat16),
            torch.zeros(3, 1),
            torch.zeros(3, 1),
            torch.empty(3, 1, 2),
        )
    expected = ["verify"] if spec else ["restore_decode", "decode"]
    assert events == [*expected, "gather_prefill", "prefill", "scatter_prefill"]
    assert layer.kv_cache[2] is raw_records
    assert pending[1] == (2 if spec else 0)
    assert pending[2] == 0
    torch.testing.assert_close(layer.kv_cache[1][2], torch.full((1, 2, 2), 7.0))
