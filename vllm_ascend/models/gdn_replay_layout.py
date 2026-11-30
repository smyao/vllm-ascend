# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dependency-light layout for a page's deferred GDN replay state.

The third cache component owns both its metadata and records. Its declared
size includes all internal alignment, so cache planning, copies and transfer
registration account for every persistent byte.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


GDN_REPLAY_ALIGNMENT_BYTES = 32
GDN_REPLAY_ELEMENT_BYTES = 4
GDN_REPLAY_HEADER_BYTES = GDN_REPLAY_ALIGNMENT_BYTES


@dataclass(frozen=True)
class GDNReplayLayout:
    num_value_heads: int
    num_speculative_tokens: int
    value_dim: int
    key_dim: int

    def __post_init__(self) -> None:
        if min(self.num_value_heads, self.num_speculative_tokens, self.value_dim, self.key_dim) < 1:
            raise ValueError("Deferred GDN replay dimensions and speculative token count must be positive")

    @property
    def query_len(self) -> int:
        return self.num_speculative_tokens + 1

    @property
    def flush_threshold(self) -> int:
        return self.num_speculative_tokens

    @property
    def capacity(self) -> int:
        # Between steps pending < threshold. All current candidates must fit
        # before sampling identifies the accepted prefix.
        return self.flush_threshold - 1 + self.query_len

    @property
    def record_width(self) -> int:
        return self.value_dim + self.key_dim + 1

    @property
    def header_elements(self) -> int:
        return GDN_REPLAY_HEADER_BYTES // GDN_REPLAY_ELEMENT_BYTES

    @property
    def head_stride_bytes(self) -> int:
        head_bytes = self.capacity * self.record_width * GDN_REPLAY_ELEMENT_BYTES
        return (head_bytes + GDN_REPLAY_ALIGNMENT_BYTES - 1) // GDN_REPLAY_ALIGNMENT_BYTES * GDN_REPLAY_ALIGNMENT_BYTES

    @property
    def head_stride_elements(self) -> int:
        return self.head_stride_bytes // GDN_REPLAY_ELEMENT_BYTES

    @property
    def storage_elements(self) -> int:
        return self.header_elements + self.num_value_heads * self.head_stride_elements

    @property
    def storage_shape(self) -> tuple[int]:
        return (self.storage_elements,)

    def unpack(self, storage: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        """Return ``(pending_len, records)`` without allocating or copying.

        Import torch only when a worker binds its allocated cache. Platform
        sizing and standalone geometry validation need no torch runtime.
        """
        import torch

        if storage.dtype != torch.float32 or storage.ndim != 2:
            raise ValueError("Deferred GDN replay storage must be a two-dimensional FP32 tensor")
        if storage.shape[1] != self.storage_elements or storage.stride(1) != 1:
            raise ValueError("Deferred GDN replay storage has incompatible page geometry")
        if storage.stride(0) < self.storage_elements:
            raise ValueError("Deferred GDN replay pages must not overlap")
        page_stride = storage.stride(0)
        base = storage.storage_offset()
        pending_len = torch.as_strided(
            storage.view(torch.int32),
            size=(storage.shape[0],),
            stride=(page_stride,),
            storage_offset=base,
        )
        records = torch.as_strided(
            storage,
            size=(storage.shape[0], self.num_value_heads, self.capacity, self.record_width),
            stride=(page_stride, self.head_stride_elements, self.record_width, 1),
            storage_offset=base + self.header_elements,
        )
        return pending_len, records
