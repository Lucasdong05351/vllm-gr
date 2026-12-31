# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Opt-in, per-execution selection for the two aligned Ascend 950 decode steps."""

from os import getpid
from threading import get_ident
from typing import Any
from weakref import ref


def _history_ok(previous, is_last, torch):
    # NPU prefill always allocates an int64 history bank. At aligned width
    # 128 the first grouped selection never reads it when tracking is off.
    history = previous.parent_history
    return history is None or (
        is_last is False
        and history.shape == (1, 128, 1)
        and history.dtype == torch.int64
        and history.device == previous.sequences.device
        and history.is_contiguous()
    )


def _snapshot(decision, step, device, torch):
    state = decision.state
    if state.parent_history is not None or (decision.group_prefix_sums is None) != (step == 2):
        raise RuntimeError("unexpected beam history or group prefix")
    parts = [
        ("sequences", state.sequences, torch.int32, (1, 128, step + 1)),
        ("scores", state.scores, torch.float32, (1, 128)),
        ("valid", state.valid_mask, torch.bool, (1, 128)),
        ("parents", decision.parent_indices, torch.int32, (1, 128)),
    ]
    if step == 1:
        parts.append(("prefix", decision.group_prefix_sums, torch.int32, (1, 128)))
    result = {}
    for name, tensor, dtype, shape in parts:
        if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device:
            raise RuntimeError(f"unexpected beam {name} layout at step {step}")
        result[name] = tensor.cpu().contiguous().view(torch.uint8).clone()
    return result


class Selector950:
    """One drained engine owns the plan for the lifetime of its selected graph."""

    @classmethod
    def create(cls, execution, native, *, verify):
        runner = execution.runner
        manager = runner.graph_manager
        direct = getattr(manager, "_direct_950_active", None)
        slot = getattr(execution, "_first_slot_950", None)
        if (
            runner.device.type != "npu"
            or runner.beam_execution is not execution
            or type(verify) is not bool
            or execution._session_inputs_950 is None
            or slot is None
            or direct is None
            or direct.owner != get_ident()
            or manager.decode.get((1, 128)) is not direct.entry
            or manager.decode_bank(1, 128, 2) is not direct.entry.suffix_bank
        ):
            return None
        from vllm_ascend_native.ops.xllm import beam as xllm_beam

        if native is not xllm_beam.select_xllm_beams:
            raise RuntimeError("unexpected native beam selector")
        try:
            from . import beam_select950
        except ImportError:
            return None

        return cls(execution, manager, direct, slot, native, beam_select950, verify)

    def __init__(self, execution, manager, direct, slot, native, fused, verify):
        self.execution = ref(execution)
        self.owner = get_ident()
        self.pid = getpid()
        self.manager = manager
        self.direct = direct
        self.entry = direct.entry
        self.bank = self.entry.suffix_bank
        self.storage = self.bank.storage
        self.reuse = execution._session_inputs_950
        self.slot = slot
        self.native = native
        self.fused = fused
        self.verify = verify
        self.hits: dict[str, Any] = {"calls": [0, 0], "checks": [0, 0], "fallbacks": 0}

    def _owns(self, execution):
        return (
            self.execution() is execution
            and execution._selector_950 is self
            and self.owner == get_ident()
            and self.pid == getpid()
        )

    def assert_owner(self, execution):
        if not self._owns(execution):
            raise RuntimeError("beam selector owner changed")

    def _eligible(self, execution, metadata, view):
        session = execution.session
        return (
            self._owns(execution)
            and session is not None
            and session.session_id == metadata.session_id == view.session_id
            and execution.owner_generation == metadata.owner_generation == view.owner_generation
            and execution._session_inputs_950 is self.reuse
            and getattr(execution, "_first_slot_950", None) is self.slot
            and execution.runner.graph_manager is self.manager
            and getattr(self.manager, "_direct_950_active", None) is self.direct
            and self.direct.owner == self.owner
            and self.direct.entry is self.entry
            and self.manager.decode.get((1, 128)) is self.entry
            and self.entry.suffix_bank is self.bank is execution.suffix
            and self.bank.storage is self.storage
            and execution._active_backend is not None
            and execution._active_backend is self.direct.backend()
            and execution.trie_ids == (0,)
            and metadata.user_kv_plan is None
            and metadata.beam_params.max_tokens == 3
            and metadata.output_options.num_return_sequences == 128
            and view.batch_size == 1
            and view.num_prompt_tokens_by_request == (1024,)
            and view.input_width == view.output_width == view.candidate_top_k == 128
            and metadata.stage_index == view.stage_index == (2 if metadata.is_last_stage else 1)
            and metadata.decode_step == view.decode_step == metadata.stage_index - 1
        )

    def select(self, execution, metadata, view, candidates):
        previous = execution.beams
        args = previous, candidates.token_ids, candidates.logprobs, candidates.valid_mask
        last = metadata.is_last_stage
        track = metadata.output_options.include_parent_beam_indices
        mask = execution._active_backend is not None
        kwargs = {"is_last": last, "track_parents": track, "mask_candidates": mask}
        torch = self.fused.torch
        if not (
            self._eligible(execution, metadata, view)
            and self.fused.compatible(*args, last, track, mask)
            and _history_ok(previous, last, torch)
            and candidates.token_ids.device == self.storage.device
        ):
            self.hits["fallbacks"] += 1
            return self.native(*args, **kwargs)
        index = int(last)
        if self.verify:
            expected = _snapshot(
                self.native(*args, **kwargs), index + 1, self.storage.device, torch
            )
        result = self.fused.select(*args, **kwargs)
        self.hits["calls"][index] += 1
        if result.state.parent_history is not None:
            raise RuntimeError("fused selector produced parent history")
        if self.verify:
            actual = _snapshot(result, index + 1, self.storage.device, torch)
            for name, bits in expected.items():
                if not torch.equal(bits, actual[name]):
                    raise RuntimeError(f"beam {name} bit mismatch at step {index + 1}")
            self.hits["checks"][index] += 1
        return result
