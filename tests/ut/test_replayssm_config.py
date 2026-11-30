# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Typed early parsing for the opt-in deferred ReplaySSM policy."""

from types import SimpleNamespace as NS

import pytest

from vllm_ascend.ascend_config import ReplaySSMConfig


@pytest.mark.parametrize("additional", [None, {}, {"replayssm_config": {}}])
def test_deferred_flush_defaults_off(additional):
    assert not ReplaySSMConfig.from_vllm_config(NS(additional_config=additional)).defer_flush
    assert not ReplaySSMConfig.from_vllm_config(NS()).defer_flush


@pytest.mark.parametrize("raw,expected", [(True, True), (False, False), ("true", True), ("false", False)])
def test_early_parser_uses_the_typed_bool_policy(raw, expected):
    value = ReplaySSMConfig.from_vllm_config(NS(additional_config={"replayssm_config": {"defer_flush": raw}}))
    assert value.defer_flush is expected


@pytest.mark.parametrize("value", [None, [], True, "true", {"defer_flush": []}, {"defer_flsh": True}])
def test_malformed_config_is_rejected_before_cache_sizing(value):
    with pytest.raises(ValueError):
        ReplaySSMConfig.from_vllm_config(NS(additional_config={"replayssm_config": value}))


def test_disabled_policy_does_not_require_a_gdn_model():
    ReplaySSMConfig().validate(NS())


@pytest.mark.parametrize("enabled,model_type", [(False, "qwen3_5_text"), (True, "llama")])
def test_deferred_flush_rejects_incompatible_base_mode(enabled, model_type):
    config = NS(
        cache_config=NS(use_replayssm=enabled),
        speculative_config=NS(num_speculative_tokens=7),
        model_config=NS(hf_text_config=NS(model_type=model_type)),
    )
    with pytest.raises(ValueError, match="requires --use-replayssm"):
        ReplaySSMConfig(defer_flush=True).validate(config)


@pytest.mark.parametrize("connector", ["MooncakeConnectorV2", "MooncakePullConnector", "MultiConnector"])
def test_deferred_flush_rejects_transfer_before_export_can_observe_stale_state(connector):
    config = NS(
        cache_config=NS(use_replayssm=True, mamba_ssm_cache_dtype="float32"),
        speculative_config=NS(num_speculative_tokens=7),
        model_config=NS(hf_text_config=NS(model_type="qwen3_5_text")),
        kv_transfer_config=NS(kv_connector=connector),
    )
    with pytest.raises(ValueError, match="does not support KV transfer"):
        ReplaySSMConfig(defer_flush=True).validate(config)


@pytest.mark.parametrize("ssm_dtype,hf_dtype", [("float32", None), ("auto", "float32")])
def test_deferred_flush_accepts_only_resolved_fp32_checkpoints(ssm_dtype, hf_dtype):
    config = NS(
        cache_config=NS(use_replayssm=True, mamba_ssm_cache_dtype=ssm_dtype),
        speculative_config=NS(num_speculative_tokens=7),
        model_config=NS(hf_text_config=NS(model_type="qwen3_5_text", mamba_ssm_dtype=hf_dtype)),
    )
    ReplaySSMConfig(defer_flush=True).validate(config)
    config.cache_config.mamba_ssm_cache_dtype = "bfloat16"
    with pytest.raises(ValueError, match="requires FP32"):
        ReplaySSMConfig(defer_flush=True).validate(config)


@pytest.mark.parametrize("num_spec", [None, 0, -1])
def test_deferred_flush_rejects_absent_or_nonpositive_speculation(num_spec):
    config = NS(
        cache_config=NS(use_replayssm=True),
        speculative_config=NS(num_speculative_tokens=num_spec) if num_spec is not None else None,
        model_config=NS(hf_text_config=NS(model_type="qwen3_5_text")),
    )
    with pytest.raises(ValueError, match="at least one speculative token"):
        ReplaySSMConfig(defer_flush=True).validate(config)
