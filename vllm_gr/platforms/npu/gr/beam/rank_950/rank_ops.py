# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Opt-in ID-only selection for the validated, immutable OneRec catalog."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from os import getpid
from pathlib import Path
from threading import get_ident
from typing import Any

import torch

COUNTS = (5939, 4723, 3518)
CAPACITY = 6016
WIDTH = 128
STAGES = {"rank1": (0,), "rank2": (1,), "rank12": (0, 1)}


@lru_cache(maxsize=1)
def load_ops():
    """Register only the library installed alongside this module, once per process."""
    lib = Path(__file__).resolve().parent / "build" / "gr950_binding.so"
    if not lib.is_file():
        return None
    # A second TORCH_LIBRARY registration for the same namespace is fatal.
    if str(lib) not in torch.ops.loaded_libraries and any(
        hasattr(torch.ops.gr950_rank, name) for name in ("first", "second")
    ):
        return None
    try:
        torch.ops.load_library(str(lib))
        if not all(
            torch._C._dispatch_has_kernel_for_dispatch_key("gr950_rank::" + name, "PrivateUse1")
            for name in ("first", "second")
        ):
            return None
    except (OSError, ImportError, RuntimeError):
        return None
    return torch.ops.gr950_rank.first.default, torch.ops.gr950_rank.second.default


def _vector(t, dtype, n, device):
    return (
        t.shape == (n,)
        and t.dtype == dtype
        and t.device == device
        and t.is_contiguous()
        and t.storage_offset() == 0
    )


def _check_catalog(backend, vocab, device):
    info = backend.info.table_metadata
    if (
        info.trie_count != 1
        or not 0 < info.max_prefix1_degree <= COUNTS[1]
        or vocab is None
        or vocab.vocab_size != CAPACITY
        or vocab.full_vocab_size != info.vocab_size
        or len(vocab.trie_tables) != 1
        or len(vocab.trie_tables[0]) != 6
        or len(vocab.stage_token_ids) != 3
        or len(vocab.prefix_token_maps) != 2
        or len(backend._root_tables) != 1
    ):
        return "catalog"
    first, offsets, values = vocab.trie_tables[0][:3]
    count = values.numel()
    if not (
        0 < count <= COUNTS[0] * COUNTS[1]
        and _vector(first, torch.int32, COUNTS[0], device)
        and _vector(offsets, torch.int32, CAPACITY + 1, device)
        and _vector(values, torch.int32, count, device)
        and all(_vector(t, torch.int64, n, device) for t, n in zip(vocab.stage_token_ids, COUNTS))
        and all(_vector(t, torch.int32, info.vocab_size, device) for t in vocab.prefix_token_maps)
    ):
        return "catalog_layout"
    temp = backend._rank_temperature
    if temp is None or not _vector(temp, torch.float32, 1, device) or temp.item() != 1.0:
        return "rank_temperature"
    # Check the actual uploaded compact tables at setup. Do not read back any
    # prompt, prefix, score, or candidate on the measured selection path.
    if not torch.equal(first.cpu(), torch.arange(COUNTS[0], dtype=torch.int32, device="cpu")):
        return "non_dense_first"
    starts = offsets.cpu().to(torch.int64)
    sizes = starts[1:] - starts[:-1]
    if (
        starts[0].item() != 0
        or starts[COUNTS[0]].item() != count
        or starts[-1].item() != count
        or sizes.min().item() < 0
        or sizes.max().item() != info.max_prefix1_degree
    ):
        return "offsets"
    # The compact table builder emits one sorted list per prefix. Verify
    # the actual CSR before enabling exact-tie heap traversal on a new table.
    ids = values.cpu()
    descending = ids[1:] <= ids[:-1]
    boundaries = starts[1:-1]
    descending[boundaries[(boundaries > 0) & (boundaries < count)] - 1] = False
    if descending.any().item():
        return "local_id_order"
    lo, hi = torch.aminmax(ids)
    if lo.item() < 0 or hi.item() >= COUNTS[1]:
        return "local_id_range"
    return None


@dataclass(frozen=True, slots=True)
class RankPlan:
    """Owned by one backend and one immutable catalog. Never cache request tensors."""

    vocab: Any
    temperature: Any
    native: Any
    device: Any
    ops: tuple[Any, Any]
    stages: tuple[int, ...]
    pid: int
    owner: int
    calls: list[int] = field(default_factory=lambda: [0, 0], compare=False)

    @classmethod
    def prepare(cls, backend, kind):
        from vllm_ascend_native.ops.xllm.loader import custom_ops
        from vllm_ascend_native.runtime.soc import ASCEND_950_SOC

        vocab = backend.stage_vocab
        if kind not in STAGES or vocab is None or not vocab.stage_token_ids:
            return None, "disabled"
        device = vocab.stage_token_ids[0].device
        if (
            device.type != "npu"
            or torch.npu.current_device() != device.index
            or torch.npu.get_soc_version() != ASCEND_950_SOC
        ):
            return None, "device"
        native = backend._op
        if native is None or native is not getattr(custom_ops(), "rec_constrained_topk", None):
            return None, "native_binding"
        ops = load_ops()
        if ops is None:
            return None, "binding_unavailable"
        reason = _check_catalog(backend, vocab, device)
        if reason is not None:
            return None, reason
        return cls(
            vocab,
            backend._rank_temperature,
            native,
            device,
            ops,
            STAGES[kind],
            getpid(),
            get_ident(),
        ), None

    def accepts(self, backend, logits, metadata, root):
        step = metadata.current_step
        if (
            step not in self.stages
            or self.owner != get_ident()
            or self.pid != getpid()
            or root != 0
            or metadata.top_k != WIDTH
            or metadata.trie_ids is not None
            or backend.stage_vocab is not self.vocab
            or backend._rank_temperature is not self.temperature
            or backend._op is not self.native
        ):
            return False
        rows = 1 if step == 0 else WIDTH
        prefixes = metadata.prefix_token_ids
        temperatures = metadata.temperatures
        return (
            logits.shape == (rows, CAPACITY)
            and logits.dtype == torch.bfloat16
            and logits.device == self.device
            and logits.is_contiguous()
            and prefixes.shape == (rows, 3)
            and prefixes.dtype == torch.int32
            and prefixes.device == self.device
            and prefixes.is_contiguous()
            and temperatures.shape in ((1,), (rows,))
            and temperatures.dtype == torch.float32
            and temperatures.device == self.device
            and temperatures.is_contiguous()
            and torch.npu.current_device() == self.device.index
        )

    def select(self, keys, local_prefixes, step):
        # No fallback after dispatch. A failed launch must abort the request.
        if step == 0:
            ids = self.ops[0](keys)
        else:
            offsets, values = self.vocab.trie_tables[0][1:3]
            ids = self.ops[1](keys, local_prefixes, offsets, values)
        self.calls[step] += 1
        return ids
