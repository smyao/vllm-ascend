# Mamba State Gather and Scatter

## Description

- **Function**: `gather_ssm_states` gathers selected physical SSM cache rows
  into a contiguous tensor. `scatter_ssm_states_` writes updated rows back
  into the original cache allocation in place. With `pending_lens`, scatter
  also clears selected nonzero-page ReplaySSM pending counters in the same
  launch, after the caller has included all pending records in `source`.
- **Formula**: Let `S` have shape `[N, *inner_dims]`, let `I` contain `B`
  physical row IDs, and let `M` be the initial-state mask. For each request
  `b`, gather produces `O[b] = cast(S[I[b]], output_dtype)` when `M[b]` is
  true, and a zero row otherwise. Scatter performs
  `S[I[b]] = cast(source[b], S.dtype)`. When `pending_lens` is provided and
  `I[b] > 0`, scatter also assigns `pending_lens[I[b]] = 0`.
- **Algorithm flow**: Flatten the inner dimensions into a row of `R`
  elements. Launch a two-dimensional grid
  `[ceil(R / STATE_IO_BLOCK_SIZE), B]`, with `STATE_IO_BLOCK_SIZE = 1024`.
  Each program copies one tile of one selected row. Address calculation uses
  the physical row stride, and a mask protects the final partial tile.
  Gather also masks cache reads for requests without initial state.
  Only tile zero of each scattered row writes its pending counter. No tile
  reads that counter, so clearing it cannot change another tile's behavior.
  Subsequent consumers must wait for the entire kernel to complete; the
  counter store is not a cross-program completion flag.
- **Supported modes**: Ascend NPU execution through the installed Triton
  backend. Numerical tests cover direct execution and NPU graph replay for
  scatter with pending counters. Applicable device coverage remains subject
  to running those tests on the target hardware.

## Parameters

`output_dtype` and `pending_lens` are optional keyword-only parameters for
their respective function. `N` is the number of physical state rows, and
`B` is the number of selected rows.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `state` | Gather input; scatter input/output | Cache with shape `[N, *inner_dims]` | Floating-point tensor; numerical cases cover FP32 state | ND, contiguous inner dimensions, optionally padded row stride |
| `indices` | Input | Physical row IDs, shape `[B]` | INT32 or INT64 | 1D, strided input supported |
| `has_initial_state` | Gather input | Whether each request reads its cached initial state, shape `[B]` | BOOL | 1D, strided input supported |
| `output_dtype` | Gather attribute | Output dtype; defaults to `state.dtype` | `torch.dtype` or `None` | N/A |
| Gather return value | Output | Selected or zeroed rows, shape `[B, *inner_dims]` | `output_dtype` or `state.dtype` | Contiguous ND |
| `source` | Scatter input | Updated rows, shape `[B, *inner_dims]` | Floating-point tensor; numerical cases cover BF16 source | ND, contiguous inner dimensions |
| `pending_lens` | Optional scatter input/output | Pending record counts, shape `[N]`; selected nonzero-page entries are reset to zero, defaults to `None` | INT32 or INT64 | 1D, positive element stride, including page-strided header views |
| Scatter return value | Output | N/A; the function returns `None` and mutates `state` | N/A | N/A |

## Constraints

- `state` must have at least two dimensions and at least one physical row.
  For nonempty launches, inner dimensions must have a positive product.
- Only `state.stride(0)` may contain physical page padding. Every logical
  row must be contiguous, and `state.stride(0)` must be at least `R`.
  Arbitrary inner-dimension strides are not supported.
- `indices` must be one-dimensional INT32 or INT64 and reside on the same
  device as `state`. IDs refer to physical rows rather than token positions.
  IDs may be unsorted, and the indices tensor need not be contiguous.
- Callers must ensure row IDs are in range `[0, N)`. The wrapper does not
  read device index values on the host to validate bounds.
- Gather permits repeated row IDs. For deterministic scatter behavior,
  callers must provide unique destination IDs; duplicate destinations can
  race between programs and are not validated by the wrapper.
- `has_initial_state` must be a BOOL tensor with the same shape and device
  as `indices`. A false entry produces a zero output row without reading the
  corresponding cache row. Gather never modifies the cache.
- `source` must have shape `[B, *inner_dims]`, use the same device as `state`,
  and have contiguous inner dimensions. Its row stride is honored. Callers
  must avoid source/destination aliasing that creates cross-program hazards.
- `pending_lens`, when provided, must contain one counter per physical state
  row on the same device as `state`. Its element stride must be positive.
  Counters must not overlap the state payload or source. A page-strided view
  of headers in the same backing allocation as `state` is supported.
- Clearing counters means that `source` already contains the full accepted
  state, including any previously pending records. Scatter does not replay
  records itself. Null page zero still receives its state write, preserving
  the existing API, but its pending counter remains untouched.
- Gather converts values when storing to `output_dtype`; scatter converts
  values when storing to `state.dtype`. No arithmetic accumulation is used.
- Unselected cache rows and padding are preserved by scatter. Empty
  `indices` produce an empty gather result or a no-op scatter.
- The optional counter update preserves unselected headers, all replay
  records, header reservation bytes, and page padding. It adds no extra
  launch or tensor allocation. With `pending_lens=None`, a compile-time
  branch removes all counter device operations.
- Validation uses tensor metadata rather than reading NPU scalar values.
  Graph-mode integration must still be checked in the model runner with
  its actual shapes and allocation lifetimes.

## Origin and Differences

- **Origin**: New Triton helpers for the Ascend GDN fused-prefill path,
  replacing the combination of advanced indexing, initial-state clearing,
  and indexed write-back.
- **Differences**: Physical row strides are explicit. Only selected logical
  rows are copied, without copying page padding. Gather combines row
  selection, zero initialization, and output dtype conversion in one launch.
  Deferred GDN prefill uses scatter's optional counter update to publish its
  complete checkpoint without a separate header-reset launch.

## JIT Specialization

The row size and fixed tile size are compile-time parameters. The optional
pending-counter path has a `HAS_PENDING` compile-time branch; enabling it or
changing the counter dtype can compile a distinct variant. Counter contents,
selected page IDs, and the launch batch size do not form explicit
compile-time keys. Physical strides are runtime scalars and remain subject
to the backend's ordinary scalar specialization rules. There is no new
warmup registration; graph tests warm the matching variant before capture.

## Test Cases

The existing nightly cases combine dense/padded storage, INT32/INT64 indices,
and four state shapes, plus two invalid-layout checks.
The shapes include `1023`, `1024`, and `1025` elements per row, and the real
GDN state shape `[8, 128, 128]`. This covers tile boundaries, a multi-tile
tail, and a production-sized state row.

The PyTorch reference checks gathered rows, zero initialization, dtype
conversion, selected scatter destinations, an unselected row, and padding.
Comparisons use `rtol=0, atol=0` after applying the same dtype conversions,
because these are data-movement operations. Empty-cache and overlapping-row
validation errors are also checked.

Additional scatter tests cover INT32/INT64 pending counters, strided page
headers and indices, a multi-tile tail, and the Qwen 27B TP2 state shape
`[24, 128, 128]`. Each runs eagerly and through NPU graph replay, changing
selected page IDs between calls. A bit-exact comparison of the complete
backing allocation checks selected state writes and counter resets while
preserving null-page counters, unselected pages, records, and padding.
CPU contract tests validate rejected counter metadata, one-launch behavior,
the default branch, and empty batches without launching a device kernel.

From the repository root, with the Ascend environment initialized:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mamba_state_index.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/test_mamba_state_index.py
```

## Example

```python
import torch

from vllm_ascend.ops.triton.mamba.state_index import (
    gather_ssm_states,
    scatter_ssm_states_,
)

storage = torch.zeros((4, 20), device="npu", dtype=torch.float32)
state = storage[:, :16].view(4, 2, 8)
indices = torch.tensor([2, 0], device="npu", dtype=torch.int32)
has_initial_state = torch.tensor([True, False], device="npu")
initial = gather_ssm_states(
    state, indices, has_initial_state, output_dtype=torch.bfloat16
)
scatter_ssm_states_(state, indices, initial)
```
