# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""In-place selection of slot zero on a qualified two-slot Decode bank."""

from __future__ import annotations

import os
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from threading import get_ident
from weakref import ReferenceType, ref

import torch

from .attention_950.direct import STORAGE, _eligible, matches_request
from .xllm.beam import warmup_first_slot_reorder


def _packed(bank):
    return (
        bank is not None
        and not bank.first_slot_layout
        and not bank.first_slot_ready
        and (bank.batch_size, bank.beam_width, bank.steps) == (1, 128, 2)
        and len(bank.caches) == 28
        and bank.storage.shape == STORAGE
        and bank.storage.device.type == "npu"
        and bank.storage.device.index == torch.npu.current_device()
        and bank.storage.dtype == torch.bfloat16
        and bank.storage.is_contiguous()
        and bank.storage.storage_offset() == 0
    )


@dataclass(slots=True)
class _FirstSlot950:
    bank: ReferenceType
    storage: ReferenceType
    backend: ReferenceType
    pid: int
    owner: int
    calls: int = 0

    def accepts(self, execution, view, decision, step):
        bank = execution.suffix
        manager = execution.runner.graph_manager
        meta = execution.previous
        prefix = decision.group_prefix_sums
        return (
            step == 0
            and self.owner == get_ident()
            and self.pid == os.getpid()
            and bank is self.bank()
            and _packed(bank)
            and bank.storage is self.storage()
            and manager is not None
            and manager.decode_bank(1, 128, 2) is bank
            and execution.session is not None
            and matches_request(execution, self.backend(), meta, view)
            and meta.session_id == view.session_id == execution.session.session_id
            and meta.owner_generation == view.owner_generation == execution.owner_generation
            and view.stage_index == 1
            and view.decode_step == 0
            and prefix is not None
            and prefix.shape == (1, 128)
            and prefix.device == bank.storage.device
            and prefix.dtype == torch.int32
            and prefix.is_contiguous()
        )

    def reorder(self, bank, decision):
        from .triton.first_slot_kv import reorder_first_slot

        # Admission cleared both slots. Group counts include invalid physical winners.
        reorder_first_slot(bank.storage, decision.group_prefix_sums)
        self.calls += 1


@contextmanager
def first_slot_950(execution):
    """Warm the exact idle bank without changing the startup policy for A2."""
    execution.assert_drained()
    if getattr(execution, "_first_slot_950", None) is not None:
        raise RuntimeError("First-slot reorder already active")
    manager = execution.runner.graph_manager
    if not _eligible(execution, manager):
        yield None
        return
    bank = manager.decode_bank(1, 128, 2)
    if not _packed(bank):
        yield None
        return
    descriptor = copy(bank)
    descriptor.first_slot_layout = True
    execution.runner.synchronize()
    with torch.inference_mode():
        warmup_first_slot_reorder(descriptor)
    execution.runner.synchronize()
    if not descriptor.first_slot_ready:
        yield None
        return

    plan = _FirstSlot950(
        ref(bank),
        ref(bank.storage),
        ref(execution.constraint_backend.current),
        os.getpid(),
        get_ident(),
    )
    execution._first_slot_950 = plan
    try:
        yield execution
        execution.assert_drained()
    finally:
        if getattr(execution, "_first_slot_950", None) is plan:
            execution._first_slot_950 = None
        execution.runner.synchronize()
