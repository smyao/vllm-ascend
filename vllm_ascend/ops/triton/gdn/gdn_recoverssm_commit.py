# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reconstruct accepted GDN checkpoints from paged replay records on Ascend."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import validate_gdn_state_replay
from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes

RECOVERSSM_COMMIT_HEAD_TILE = 2
# Conservative UB budgets in BV x BK FP32 matrix equivalents. The GDN
# align path commits final and boundary states in one kernel, so it uses the
# larger boundary budget for the whole launch.
RECOVERSSM_COMMIT_UB_MATRICES = 2
RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES = 6
# Reserve tile rows for FP32 vectors and other temporary workspace.
RECOVERSSM_COMMIT_UB_HEADROOM_ROWS = 2
RECOVERSSM_VALUE_TILE = 64
RECOVERSSM_METADATA_TILE = 128


@triton.jit
def _load_gdn_commit_record(
    record_ptr,
    offs_k,
    offs_v,
    mask_k,
    mask_v,
    stride_replay_dim,
    K: tl.constexpr,
    V: tl.constexpr,
):
    # record_ptr already selects the layer, block, value head and token.
    normalized_k = tl.load(
        record_ptr + (V + offs_k) * stride_replay_dim,
        mask=mask_k,
        other=0.0 if mask_k is not None else None,
    ).to(tl.float32)
    correction = tl.load(
        record_ptr + offs_v * stride_replay_dim,
        mask=mask_v,
        other=0.0 if mask_v is not None else None,
    ).to(tl.float32)
    decay = tl.load(record_ptr + (V + K) * stride_replay_dim)
    return correction, normalized_k, decay


@triton.jit
def _accumulate_gdn_commit_step(
    replay_ptr,
    token_record_pos,
    offs_k,
    offs_v,
    mask_k,
    mask_v,
    stride_replay_pos,
    stride_replay_dim,
    boundary_recovery_len,
    need_boundary,
    final_decay,
    final_correction,
    boundary_decay,
    boundary_correction,
    ALIGN_MODE: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    correction, normalized_k, decay = _load_gdn_commit_record(
        record_ptr=replay_ptr + token_record_pos * stride_replay_pos,
        offs_k=offs_k,
        offs_v=offs_v,
        mask_k=mask_k,
        mask_v=mask_v,
        stride_replay_dim=stride_replay_dim,
        K=K,
        V=V,
    )
    weighted_k = normalized_k * final_decay
    final_correction = tl.fma(correction[:, None], weighted_k[None, :], final_correction)
    final_decay *= decay
    if ALIGN_MODE:
        # A scalar branch skips the FMA; tl.where evaluates both operands.
        if need_boundary & (token_record_pos < boundary_recovery_len):
            boundary_k = normalized_k * boundary_decay
            boundary_correction = tl.fma(correction[:, None], boundary_k[None, :], boundary_correction)
            boundary_decay *= decay
    return final_decay, final_correction, boundary_decay, boundary_correction


@triton.jit(do_not_specialize=["num_layers"])
def _commit_gdn_state_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    replay_ref_ptr,
    replay_base_addrs_ptr,
    replay_block_strides_ptr,
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_replay_head,
    stride_replay_pos,
    stride_replay_dim,
    stride_state_indices,
    num_layers,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    UNROLL_COMMIT: tl.constexpr,
):
    # Explicit one-dimensional indexing gives the same request-major order
    # across Ascend Triton backends with different 3-D grid flattening orders.
    pid = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    pid_v = pid % value_tiles
    pid_lh = pid // value_tiles
    layer_head_tiles = num_layers * NUM_HEADS
    pid_b = pid_lh // layer_head_tiles
    pid_lh %= layer_head_tiles
    # Walk accepted records backwards, composing decay-weighted rank-one
    # updates before combining them with the unchanged initial checkpoint.
    pid_l = pid_lh // NUM_HEADS
    pid_h = pid_lh % NUM_HEADS

    commit_len = tl.load(commit_lens_ptr + pid_b)
    if commit_len == 0:
        return
    valid_length = (commit_len > 0) & (commit_len <= SPEC_QUERY_LEN)
    tl.device_assert(valid_length, "GDN RecoverSSM commit length exceeds replay capacity")
    if not valid_length:
        return
    source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    if source_state_idx <= null_block_id:
        return
    final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
    boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
    boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b)
    # The final write already covers an identical prefix at the same page.
    boundary_and_final_are_same = (boundary_state_idx == final_state_idx) & (boundary_recovery_len == commit_len)
    need_boundary = (boundary_state_idx > null_block_id) & ~boundary_and_final_are_same

    if final_state_idx <= null_block_id:
        return

    state_base_addr = tl.load(state_base_addrs_ptr + pid_l)
    state_block_stride = tl.load(state_block_strides_ptr + pid_l)
    state_ptr = state_base_addr.to(tl.pointer_type(state_ref_ptr.dtype.element_ty))
    source_state_ptr = state_ptr + source_state_idx * state_block_stride + pid_h * stride_state_head

    replay_base_addr = tl.load(replay_base_addrs_ptr + pid_l)
    replay_block_stride = tl.load(replay_block_strides_ptr + pid_l)
    replay_ptr = replay_base_addr.to(tl.pointer_type(replay_ref_ptr.dtype.element_ty))
    replay_ptr += source_state_idx * replay_block_stride + pid_h * stride_replay_head

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = None if K == BK else offs_k < K
    mask_v = None if V % BV == 0 else offs_v < V
    if K == BK and V % BV == 0:
        mask_state = None
    elif K == BK:
        mask_state = tl.broadcast_to((offs_v < V)[:, None], (BV, BK))
    elif V % BV == 0:
        mask_state = tl.broadcast_to((offs_k < K)[None, :], (BV, BK))
    else:
        mask_state = (offs_v < V)[:, None] & (offs_k < K)[None, :]
    state_ptrs = source_state_ptr + offs_v[:, None] * stride_state_v + offs_k[None, :] * stride_state_k
    final_decay = tl.full([BK], 1.0, tl.float32)
    final_correction = tl.zeros([BV, BK], tl.float32)
    boundary_decay = tl.full([BK], 1.0, tl.float32)
    boundary_correction = tl.zeros([BV, BK], tl.float32)

    # A3 runtime iteration bounds UB use; A5 retains its faster static expansion.
    if UNROLL_COMMIT:
        for token_offset in tl.static_range(SPEC_QUERY_LEN):
            if token_offset < commit_len:
                final_decay, final_correction, boundary_decay, boundary_correction = _accumulate_gdn_commit_step(
                    replay_ptr,
                    commit_len - token_offset - 1,
                    offs_k,
                    offs_v,
                    mask_k,
                    mask_v,
                    stride_replay_pos,
                    stride_replay_dim,
                    boundary_recovery_len,
                    need_boundary,
                    final_decay,
                    final_correction,
                    boundary_decay,
                    boundary_correction,
                    ALIGN_MODE,
                    K,
                    V,
                )
    else:
        for token_offset in range(tl.minimum(commit_len, SPEC_QUERY_LEN)):
            if token_offset < commit_len:
                final_decay, final_correction, boundary_decay, boundary_correction = _accumulate_gdn_commit_step(
                    replay_ptr,
                    commit_len - token_offset - 1,
                    offs_k,
                    offs_v,
                    mask_k,
                    mask_v,
                    stride_replay_pos,
                    stride_replay_dim,
                    boundary_recovery_len,
                    need_boundary,
                    final_decay,
                    final_correction,
                    boundary_decay,
                    boundary_correction,
                    ALIGN_MODE,
                    K,
                    V,
                )
    initial_state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(tl.float32)
    state = initial_state * final_decay[None, :] + final_correction
    if ALIGN_MODE:
        if need_boundary:
            boundary_ptrs = (
                state_ptr
                + boundary_state_idx * state_block_stride
                + pid_h * stride_state_head
                + offs_v[:, None] * stride_state_v
                + offs_k[None, :] * stride_state_k
            )
            boundary_state = initial_state * boundary_decay[None, :] + boundary_correction
            tl.store(boundary_ptrs, boundary_state, mask=mask_state)

    final_ptrs = (
        state_ptr
        + final_state_idx * state_block_stride
        + pid_h * stride_state_head
        + offs_v[:, None] * stride_state_v
        + offs_k[None, :] * stride_state_k
    )
    tl.store(final_ptrs, state, mask=mask_state)


@triton.jit(do_not_specialize=["num_layers"])
def _commit_gdn_state_grouped_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    replay_ref_ptr,
    replay_base_addrs_ptr,
    replay_block_strides_ptr,
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_replay_head,
    stride_replay_pos,
    stride_replay_dim,
    stride_state_indices,
    num_layers,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    BH: tl.constexpr = 2,
):
    # Commit two independent heads per program.
    tl.static_assert(K == 128)
    tl.static_assert(V == 128)
    tl.static_assert(BK == 128)
    tl.static_assert(BV <= 64)
    pid = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    pid_v = pid % value_tiles
    pid_lh = pid // value_tiles
    layer_head_tiles = num_layers * (NUM_HEADS // BH)
    pid_b = pid_lh // layer_head_tiles
    pid_lh %= layer_head_tiles
    tl.static_assert(NUM_HEADS % BH == 0)
    pid_l = pid_lh // (NUM_HEADS // BH)
    pid_h = pid_lh % (NUM_HEADS // BH) * BH + tl.arange(0, BH)
    commit_len = tl.load(commit_lens_ptr + pid_b)
    if commit_len == 0:
        return
    valid_length = (commit_len > 0) & (commit_len <= SPEC_QUERY_LEN)
    tl.device_assert(valid_length, "GDN RecoverSSM commit length exceeds replay capacity")
    if not valid_length:
        return
    source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    if source_state_idx <= null_block_id:
        return
    final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
    if final_state_idx <= null_block_id:
        return
    if ALIGN_MODE:
        boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
        boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b)
        # The final write already covers an identical prefix at the same page.
        boundary_and_final_are_same = (boundary_state_idx == final_state_idx) & (boundary_recovery_len == commit_len)
        need_boundary = (boundary_state_idx > null_block_id) & ~boundary_and_final_are_same
    state_base_addr = tl.load(state_base_addrs_ptr + pid_l)
    state_block_stride = tl.load(state_block_strides_ptr + pid_l)
    state_ptr = state_base_addr.to(tl.pointer_type(state_ref_ptr.dtype.element_ty))
    source_state_ptr = state_ptr + source_state_idx * state_block_stride + pid_h * stride_state_head
    replay_base_addr = tl.load(replay_base_addrs_ptr + pid_l)
    replay_block_stride = tl.load(replay_block_strides_ptr + pid_l)
    replay_ptr = replay_base_addr.to(tl.pointer_type(replay_ref_ptr.dtype.element_ty))
    replay_ptr += source_state_idx * replay_block_stride + pid_h * stride_replay_head

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = None if K == BK else offs_k < K
    mask_v = None if V % BV == 0 else offs_v < V
    if K == BK and V % BV == 0:
        mask_state = None
    elif K == BK:
        mask_state = tl.broadcast_to((offs_v < V)[:, None], (BV, BK))
    elif V % BV == 0:
        mask_state = tl.broadcast_to((offs_k < K)[None, :], (BV, BK))
    else:
        mask_state = (offs_v < V)[:, None] & (offs_k < K)[None, :]
    if mask_state is not None:
        mask_state = tl.broadcast_to(mask_state[None, :, :], (BH, BV, BK))
    if mask_k is not None:
        mask_k = tl.broadcast_to(mask_k[None, :], (BH, BK))
    if mask_v is not None:
        mask_v = tl.broadcast_to(mask_v[None, :], (BH, BV))
    state_ptrs = (
        source_state_ptr[:, None, None]
        + offs_v[None, :, None] * stride_state_v
        + offs_k[None, None, :] * stride_state_k
    )
    final_decay = tl.full([BH, BK], 1.0, tl.float32)
    final_correction = tl.zeros([BH, BV, BK], tl.float32)
    if ALIGN_MODE:
        boundary_decay = tl.full([BH, BK], 1.0, tl.float32)
        boundary_correction = tl.zeros([BH, BV, BK], tl.float32)
    for token_offset in range(tl.minimum(commit_len, SPEC_QUERY_LEN)):
        # Reverse token access order from commit_len.
        token_record_pos = commit_len - token_offset - 1
        record_ptr = replay_ptr + token_record_pos * stride_replay_pos
        correction, normalized_k, decay = _load_gdn_commit_record(
            record_ptr=record_ptr[:, None],
            offs_k=offs_k[None, :],
            offs_v=offs_v[None, :],
            mask_k=mask_k,
            mask_v=mask_v,
            stride_replay_dim=stride_replay_dim,
            K=K,
            V=V,
        )
        weighted_k = normalized_k * final_decay
        final_correction = tl.fma(correction[:, :, None], weighted_k[:, None, :], final_correction)
        final_decay *= decay
        if ALIGN_MODE:
            # Non-crossing requests can still have a positive boundary length.
            # Check the destination as well, and skip unused matrix updates.
            if need_boundary & (token_record_pos < boundary_recovery_len):
                boundary_k = normalized_k * boundary_decay
                boundary_correction = tl.fma(correction[:, :, None], boundary_k[:, None, :], boundary_correction)
                boundary_decay *= decay
    initial_state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(tl.float32)
    state = initial_state * final_decay[:, None, :] + final_correction
    if ALIGN_MODE:
        if need_boundary:
            boundary_ptrs = (
                state_ptr
                + boundary_state_idx * state_block_stride
                + pid_h[:, None, None] * stride_state_head
                + offs_v[None, :, None] * stride_state_v
                + offs_k[None, None, :] * stride_state_k
            )
            boundary_state = initial_state * boundary_decay[:, None, :] + boundary_correction
            tl.store(boundary_ptrs, boundary_state, mask=mask_state)
    final_ptrs = (
        state_ptr
        + final_state_idx * state_block_stride
        + pid_h[:, None, None] * stride_state_head
        + offs_v[None, :, None] * stride_state_v
        + offs_k[None, None, :] * stride_state_k
    )
    tl.store(final_ptrs, state, mask=mask_state)


def gdn_recoverssm_commit(
    state: torch.Tensor,
    replay: torch.Tensor,
    state_commit_cache_address_stride_table: torch.Tensor,
    state_indices: torch.Tensor,
    commit_lens: torch.Tensor,
    final_state_indices: torch.Tensor,
    boundary_state_indices: torch.Tensor,
    boundary_recovery_lens: torch.Tensor,
    *,
    spec_query_len: int,
    align_mode: bool,
    replay_capacity: int | None = None,
) -> None:
    """Reconstruct accepted checkpoints using a prepared commit plan.

    Deferred recovery lengths include both prior accepted records and this
    step's accepted prefix. ``replay_capacity`` bounds those lengths without
    changing the current speculative query window. Zero flush lengths skip
    checkpoint reads and writes; metadata publication remains caller-owned.
    """
    capacity = spec_query_len if replay_capacity is None else replay_capacity
    if spec_query_len < 1 or capacity < spec_query_len:
        raise ValueError("GDN RecoverSSM replay capacity must cover the speculative window")
    if replay.ndim != 4 or replay.shape[2] != capacity:
        raise ValueError("GDN RecoverSSM replay has incompatible capacity")
    batch = state_indices.numel()
    num_layers = state_commit_cache_address_stride_table.shape[2]
    _, hv, dv, dk = state.shape
    block_k = triton.next_power_of_2(dk)
    matrix_element_size = replay.element_size()
    is_a5 = is_950()
    grouped = is_a5 and dk == dv == 128 and hv >= 2 and hv % RECOVERSSM_COMMIT_HEAD_TILE == 0
    value_tile = RECOVERSSM_VALUE_TILE
    if grouped:
        head_groups = hv // RECOVERSSM_COMMIT_HEAD_TILE
        commit_kernel = _commit_gdn_state_grouped_kernel
        options = {}
    else:
        # Match KDA's larger A5 ordinary-commit tile when the launch does
        # not also carry boundary accumulators.
        if is_a5 and not align_mode:
            value_tile *= 2
        head_groups = hv
        commit_kernel = _commit_gdn_state_kernel
        options = {"UNROLL_COMMIT": is_a5}

    # KDA launches ordinary and boundary commits separately. GDN keeps one
    # launch, so every aligned program is compiled with the final/boundary
    # accumulators and must use the boundary UB budget. The grouped kernel
    # holds two heads' matrices in each program.
    ub_matrices = RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES if align_mode else RECOVERSSM_COMMIT_UB_MATRICES
    bytes_per_row = ub_matrices * block_k * matrix_element_size
    if grouped:
        bytes_per_row *= RECOVERSSM_COMMIT_HEAD_TILE
    max_rows = max(1, get_ub_size_bytes() // bytes_per_row - RECOVERSSM_COMMIT_UB_HEADROOM_ROWS)
    value_tile = min(value_tile, 1 << (max_rows.bit_length() - 1))
    block_v = min(triton.next_power_of_2(dv), value_tile)
    # Explicit flat indexing keeps request rows outermost on both 3.2/3.6
    # backends, balancing mixed boundary requests without a new static flag.
    grid = (triton.cdiv(dv, block_v) * num_layers * head_groups * batch,)
    commit_kernel[grid](
        state_ref_ptr=state,
        state_base_addrs_ptr=state_commit_cache_address_stride_table[0, 0],
        state_block_strides_ptr=state_commit_cache_address_stride_table[0, 1],
        replay_ref_ptr=replay,
        replay_base_addrs_ptr=state_commit_cache_address_stride_table[1, 0],
        replay_block_strides_ptr=state_commit_cache_address_stride_table[1, 1],
        state_indices_ptr=state_indices,
        commit_lens_ptr=commit_lens,
        final_state_indices_ptr=final_state_indices,
        boundary_state_indices_ptr=boundary_state_indices,
        boundary_recovery_lens_ptr=boundary_recovery_lens,
        null_block_id=0,
        stride_state_head=state.stride(1),
        stride_state_v=state.stride(2),
        stride_state_k=state.stride(3),
        stride_replay_head=replay.stride(1),
        stride_replay_pos=replay.stride(2),
        stride_replay_dim=replay.stride(3),
        stride_state_indices=state_indices.stride(0),
        num_layers=num_layers,
        K=dk,
        V=dv,
        BK=block_k,
        BV=block_v,
        NUM_HEADS=hv,
        ALIGN_MODE=align_mode,
        SPEC_QUERY_LEN=capacity,
        num_warps=4,
        enable_fp_fusion=False,
        **options,
    )


@triton.jit
def _reconstruct_gdn_pending_tile(
    state_ptrs,
    records,
    count,
    offs_k,
    offs_v,
    mask_k,
    mask_v,
    stride_replay_pos: tl.constexpr,
    stride_replay_dim: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    # Keep materialize and fused gather on the same FP32 reconstruction order.
    # The checkpoint is loaded after replay to limit its live tile lifetime.
    correction_sum = tl.zeros([BV, BK], tl.float32)
    decay_product = tl.full([BK], 1.0, tl.float32)
    for offset in range(count):
        correction, normalized_k, decay = _load_gdn_commit_record(
            records + (count - offset - 1) * stride_replay_pos,
            offs_k,
            offs_v,
            mask_k,
            mask_v,
            stride_replay_dim,
            K,
            V,
        )
        weighted_k = normalized_k * decay_product
        correction_sum = tl.fma(correction[:, None], weighted_k[None, :], correction_sum)
        decay_product *= decay
    initial = tl.load(state_ptrs, mask_v[:, None] & mask_k[None, :], 0.0).to(tl.float32)
    return initial * decay_product[None, :] + correction_sum


@triton.jit
def _materialize_gdn_pending_state_kernel(
    state_ptr,
    replay_ptr,
    pending_lens_ptr,
    state_indices_ptr,
    has_initial_state_ptr,
    state_strides: tl.constexpr,
    replay_strides: tl.constexpr,
    stride_pending_lens: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_has_initial_state: tl.constexpr,
    HAS_INITIAL_STATE_MASK: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_PENDING: tl.constexpr,
):
    pid_v, pid_h, pid_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    page = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    if page <= 0:
        return
    if HAS_INITIAL_STATE_MASK:
        if not tl.load(has_initial_state_ptr + pid_b * stride_has_initial_state):
            return
    count = tl.load(pending_lens_ptr + page * stride_pending_lens)
    valid_count = (count >= 0) & (count <= MAX_PENDING)
    tl.device_assert(valid_count, "GDN RecoverSSM invalid pending length during materialization")
    if count == 0:
        return
    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    state_ptrs = (
        state_ptr
        + page * state_strides[0]
        + pid_h * state_strides[1]
        + offs_v[:, None] * state_strides[2]
        + offs_k[None, :] * state_strides[3]
    )
    mask_state = mask_v[:, None] & mask_k[None, :]
    if not valid_count:
        # The following metadata reset must not hide a corrupt counter by
        # leaving a plausible stale checkpoint when assertions are disabled.
        tl.store(state_ptrs, float("nan"), mask_state)
        return
    count = count.to(tl.int32)
    records = replay_ptr + page * replay_strides[0] + pid_h * replay_strides[1]
    result = _reconstruct_gdn_pending_tile(
        state_ptrs,
        records,
        count,
        offs_k,
        offs_v,
        mask_k,
        mask_v,
        replay_strides[2],
        replay_strides[3],
        K,
        V,
        BK,
        BV,
    )
    tl.store(state_ptrs, result, mask_state)


@triton.jit(do_not_specialize=["num_rows"])
def _clear_gdn_pending_lens_kernel(
    pending_lens_ptr,
    state_indices_ptr,
    valid_offsets_ptr,
    num_rows,
    stride_pending_lens: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_valid_offsets: tl.constexpr,
    HAS_VALID_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pages = tl.load(state_indices_ptr + rows * stride_state_indices, rows < num_rows, 0).to(tl.int64)
    active = (rows < num_rows) & (pages > 0)
    if HAS_VALID_OFFSETS:
        offsets = tl.load(valid_offsets_ptr + rows * stride_valid_offsets, rows < num_rows, 0)
        active &= offsets > 0
    ptrs = pending_lens_ptr + pages * stride_pending_lens
    tl.store(ptrs, 0, active)


@triton.jit
def _gather_gdn_pending_state_kernel(
    state_ptr,
    replay_ptr,
    pending_lens_ptr,
    state_indices_ptr,
    has_initial_state_ptr,
    out_ptr,
    state_strides: tl.constexpr,
    replay_strides: tl.constexpr,
    stride_pending_lens: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_has_initial_state: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_PENDING: tl.constexpr,
):
    pid_v, pid_h, pid_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_state = mask_v[:, None] & mask_k[None, :]
    out_ptrs = out_ptr + (pid_b * NUM_HEADS + pid_h) * V * K + offs_v[:, None] * K + offs_k[None, :]
    page = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    has_initial_state = tl.load(has_initial_state_ptr + pid_b * stride_has_initial_state)
    if (page <= 0) | ~has_initial_state:
        # Fresh pages may contain arbitrary headers or records from a previous
        # request. Do not inspect either before deciding to produce zero state.
        tl.store(out_ptrs, 0.0, mask_state)
        return
    count = tl.load(pending_lens_ptr + page * stride_pending_lens)
    valid_count = (count >= 0) & (count <= MAX_PENDING)
    tl.device_assert(valid_count, "GDN RecoverSSM invalid pending length during gather")
    if not valid_count:
        tl.store(out_ptrs, float("nan"), mask_state)
        return
    state_ptrs = (
        state_ptr
        + page * state_strides[0]
        + pid_h * state_strides[1]
        + offs_v[:, None] * state_strides[2]
        + offs_k[None, :] * state_strides[3]
    )
    if count == 0:
        # A complete checkpoint needs no replay accumulator or record reads.
        result = tl.load(state_ptrs, mask_state, 0.0)
    else:
        records = replay_ptr + page * replay_strides[0] + pid_h * replay_strides[1]
        result = _reconstruct_gdn_pending_tile(
            state_ptrs,
            records,
            count.to(tl.int32),
            offs_k,
            offs_v,
            mask_k,
            mask_v,
            replay_strides[2],
            replay_strides[3],
            K,
            V,
            BK,
            BV,
        )
    # Reconstruction is FP32 even for BF16 output. This preserves the old
    # materialize-to-FP32, then gather-and-cast numerical order.
    tl.store(out_ptrs, result, mask_state)


def gather_gdn_pending_state(
    checkpoints: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    replay_state: torch.Tensor,
    pending_lens: torch.Tensor,
    spec_query_len: int,
    replay_capacity: int,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Gather current deferred states without modifying any cache or header.

    The result is contiguous ``[rows, HV, V, K]``. Fresh and null rows produce
    zero state without reading their cache pages. Positive initial-state page
    indices must be in range. Repeated indices are allowed because all cache
    accesses are read-only. The caller keeps the source state/records/counts
    stable until this operation finishes, then publishes prefill checkpoints
    and resets their headers through its final-state writer.
    """
    if checkpoints.ndim != 4:
        raise ValueError("GDN RecoverSSM checkpoint has incompatible shape")
    pages, hv, dv, dk = checkpoints.shape
    validate_gdn_state_replay(checkpoints, replay_state, hv, dv, dk, spec_query_len, replay_capacity)
    if checkpoints.dtype != torch.float32:
        raise ValueError("Deferred GDN RecoverSSM requires FP32 checkpoints")
    if pending_lens.shape != (pages,) or pending_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError("GDN RecoverSSM pending lengths must be an integer vector indexed by page")
    if state_indices.ndim != 1 or state_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("GDN RecoverSSM state indices must be an integer vector")
    rows = state_indices.numel()
    if has_initial_state.shape != (rows,) or has_initial_state.dtype != torch.bool:
        raise ValueError("GDN RecoverSSM initial-state mask must be a boolean vector indexed by row")
    if any(t.stride(0) < 1 for t in (pending_lens, state_indices, has_initial_state)):
        raise ValueError("GDN RecoverSSM page metadata must have positive strides")
    if any(t.device != checkpoints.device for t in (pending_lens, state_indices, has_initial_state)):
        raise ValueError("GDN RecoverSSM page metadata must share the cache device")
    dtype = checkpoints.dtype if output_dtype is None else output_dtype
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Deferred GDN RecoverSSM gather output must be FP32 or BF16")
    output = torch.empty((rows, hv, dv, dk), dtype=dtype, device=checkpoints.device)
    if rows == 0:
        return output
    block_v = min(triton.next_power_of_2(dv), RECOVERSSM_VALUE_TILE)
    _gather_gdn_pending_state_kernel[(triton.cdiv(dv, block_v), hv, rows)](
        state_ptr=checkpoints,
        replay_ptr=replay_state,
        pending_lens_ptr=pending_lens,
        state_indices_ptr=state_indices,
        has_initial_state_ptr=has_initial_state,
        out_ptr=output,
        state_strides=checkpoints.stride(),
        replay_strides=replay_state.stride(),
        stride_pending_lens=pending_lens.stride(0),
        stride_state_indices=state_indices.stride(0),
        stride_has_initial_state=has_initial_state.stride(0),
        NUM_HEADS=hv,
        K=dk,
        V=dv,
        BK=triton.next_power_of_2(dk),
        BV=block_v,
        MAX_PENDING=replay_capacity - spec_query_len,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


def materialize_gdn_pending_state(
    checkpoints: torch.Tensor,
    replay_state: torch.Tensor,
    pending_lens: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    spec_query_len: int,
    replay_capacity: int,
    has_initial_state: torch.Tensor | None = None,
) -> None:
    """Flush deferred pages before a path that requires materialized states.

    Positive page indices must be unique and in range. Both launches use
    caller-owned tensors directly, preserving graph addresses without a device
    address table allocation. Count publication follows all checkpoint writes.
    A false ``has_initial_state`` entry skips checkpoint and record reads for a
    fresh/reused page, but still clears its header for the incoming prefill.
    """
    if checkpoints.ndim != 4:
        raise ValueError("GDN RecoverSSM checkpoint has incompatible shape")
    pages, hv, dv, dk = checkpoints.shape
    validate_gdn_state_replay(checkpoints, replay_state, hv, dv, dk, spec_query_len, replay_capacity)
    if checkpoints.dtype != torch.float32:
        raise ValueError("Deferred GDN RecoverSSM requires FP32 checkpoints")
    if pending_lens.shape != (pages,) or pending_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError("GDN RecoverSSM pending lengths must be an integer vector indexed by page")
    if state_indices.ndim != 1 or state_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("GDN RecoverSSM state indices must be an integer vector")
    if pending_lens.stride(0) < 1 or state_indices.stride(0) < 1:
        raise ValueError("GDN RecoverSSM page metadata must have positive strides")
    if pending_lens.device != checkpoints.device or state_indices.device != checkpoints.device:
        raise ValueError("GDN RecoverSSM page metadata must share the cache device")
    rows = state_indices.numel()
    if has_initial_state is not None:
        if has_initial_state.shape != (rows,) or has_initial_state.dtype != torch.bool:
            raise ValueError("GDN RecoverSSM initial-state mask must be a boolean vector indexed by row")
        if has_initial_state.device != checkpoints.device or has_initial_state.stride(0) < 1:
            raise ValueError("GDN RecoverSSM initial-state mask must share the cache device and have a positive stride")
    if rows == 0:
        return
    block_v = min(triton.next_power_of_2(dv), RECOVERSSM_VALUE_TILE)
    max_pending = replay_capacity - spec_query_len
    _materialize_gdn_pending_state_kernel[(triton.cdiv(dv, block_v), hv, rows)](
        state_ptr=checkpoints,
        replay_ptr=replay_state,
        pending_lens_ptr=pending_lens,
        state_indices_ptr=state_indices,
        has_initial_state_ptr=has_initial_state,
        state_strides=checkpoints.stride(),
        replay_strides=replay_state.stride(),
        stride_pending_lens=pending_lens.stride(0),
        stride_state_indices=state_indices.stride(0),
        stride_has_initial_state=has_initial_state.stride(0) if has_initial_state is not None else 0,
        HAS_INITIAL_STATE_MASK=has_initial_state is not None,
        K=dk,
        V=dv,
        BK=triton.next_power_of_2(dk),
        BV=block_v,
        MAX_PENDING=max_pending,
        num_warps=4,
        enable_fp_fusion=False,
    )
    reset_gdn_pending_state(pending_lens, state_indices)


def reset_gdn_pending_state(
    pending_lens: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    valid_offsets: torch.Tensor | None = None,
) -> None:
    """Clear selected page headers after checkpoint writes have completed.

    Positive page indices must be in range; null and padded rows are ignored.
    The caller keeps this launch ordered after all writers to the same pages.
    Optional checkpoint-export offsets restrict resets to positive offsets.
    """
    if pending_lens.ndim != 1 or pending_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError("GDN RecoverSSM pending lengths must be an integer vector indexed by page")
    if state_indices.ndim != 1 or state_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("GDN RecoverSSM state indices must be an integer vector")
    if pending_lens.device != state_indices.device or pending_lens.stride(0) < 1 or state_indices.stride(0) < 1:
        raise ValueError("GDN RecoverSSM page metadata must share a device and have positive strides")
    rows = state_indices.numel()
    if valid_offsets is not None:
        if valid_offsets.shape != (rows,) or valid_offsets.dtype not in (torch.int32, torch.int64):
            raise ValueError("GDN RecoverSSM checkpoint offsets must be an integer vector indexed by row")
        if valid_offsets.device != pending_lens.device or valid_offsets.stride(0) < 1:
            raise ValueError("GDN RecoverSSM checkpoint offsets must share the cache device and have a positive stride")
    if rows == 0:
        return
    _clear_gdn_pending_lens_kernel[(triton.cdiv(rows, RECOVERSSM_METADATA_TILE),)](
        pending_lens_ptr=pending_lens,
        state_indices_ptr=state_indices,
        valid_offsets_ptr=valid_offsets,
        num_rows=rows,
        stride_pending_lens=pending_lens.stride(0),
        stride_state_indices=state_indices.stride(0),
        stride_valid_offsets=valid_offsets.stride(0) if valid_offsets is not None else 0,
        HAS_VALID_OFFSETS=valid_offsets is not None,
        BLOCK=RECOVERSSM_METADATA_TILE,
        num_warps=4,
    )
