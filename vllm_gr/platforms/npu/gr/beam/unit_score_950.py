# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Execution-local unit-temperature scoring for compact Ascend 950 catalogs."""

from functools import partial
from os import getpid
from threading import get_ident
from typing import Any
from weakref import ref

_SHAPES = ((1, 5939), (128, 4723), (128, 3518))


def _tensor(value, shape, dtype, device):
    return (
        value is not None
        and value.shape == shape
        and value.dtype == dtype
        and value.device == device
        and value.is_contiguous()
    )


def _compare(torch, actual, expected, label, step):
    if (
        actual.shape != expected.shape
        or actual.dtype != expected.dtype
        or actual.device != expected.device
        or not actual.is_contiguous()
        or not torch.equal(actual.cpu().view(torch.int32), expected.cpu().view(torch.int32))
    ):
        raise RuntimeError(f"unit score {label} bit mismatch at stage {step}")


class UnitScore950:
    """Never install a hook on the shared backend, module or engine class."""

    @classmethod
    def create(cls, execution, *, verify):
        # SessionInputs950 already checked the SoC, offline engine, model and
        # catalog. Its cache is specific to +0.0; a cache hit is NOT required.
        reuse = getattr(execution, "_session_inputs_950", None)
        if reuse is None or reuse.thread != get_ident() or type(verify) is not bool:
            return None
        runner = execution.runner
        tables = execution.constraint_backend
        backend = reuse.backend()
        if (
            runner.beam_execution is not execution
            or runner.device.type != "npu"
            or runner.device != reuse.device
            or runner.graph_manager is not reuse.graph()
            or tables is None
            or tables.version != reuse.version
            or backend is None
            or backend is not tables.current
            or backend._op is not reuse.native
            or backend.stage_vocab is None
            or backend.stage_vocab.vocab_size != 6016
            or len(backend.stage_vocab.stage_token_ids) != 3
        ):
            return None
        try:
            from . import catalog_scoring
        except ImportError:
            return None
        if (
            not callable(getattr(catalog_scoring, "_compact_log_softmax", None))
            or not callable(getattr(catalog_scoring, "score_compact_candidates", None))
            or not hasattr(catalog_scoring, "_gather_candidates")
            or catalog_scoring.torch.npu.current_device() != reuse.device.index
        ):
            return None
        return cls(execution, reuse, backend, catalog_scoring, verify)

    def __init__(self, execution, reuse, backend, scoring, verify):
        self.execution = ref(execution)
        self.owner = get_ident()
        self.pid = getpid()
        self.reuse = reuse
        self.maps = tuple(ref(ids) for ids in backend.stage_vocab.stage_token_ids)
        self.scoring = scoring
        self.verify = verify
        self.hits: dict[str, Any] = {"calls": [0, 0, 0], "checks": [0, 0, 0], "fallbacks": 0}
        self._request = self._ticket = None

    def _owns(self, execution):
        return (
            execution is not None
            and self.execution() is execution
            and execution._unit_score_950 is self
            and self.pid == getpid()
            and self.owner == get_ident()
        )

    def assert_owner(self, execution):
        if not self._owns(execution):
            raise RuntimeError("unit score owner changed")

    def _active(self, execution, backend):
        reuse = self.reuse
        return (
            execution._session_inputs_950 is reuse
            and execution.runner.device == reuse.device
            and execution.runner.graph_manager is reuse.graph()
            and backend is not None
            and backend is execution._active_backend is reuse.backend()
            and backend._op is reuse.native
            and execution._active_version == reuse.version
            and execution.trie_ids == (0,)
            and self.scoring.torch.npu.current_device() == reuse.device.index
        )

    def bind(self, execution, metadata, view):
        """Bind one validated dispatch stage, before backend row routing."""
        if not self._owns(execution):
            self.hits["fallbacks"] += 1
            return None
        session = execution.session
        params = metadata.beam_params
        step = metadata.stage_index
        temperature = execution._temperatures
        generation = execution.owner_generation
        request = self._request
        self._request = self._ticket = None
        if not (
            self._active(execution, execution._active_backend)
            and session is not None
            and session.session_id == metadata.session_id == view.session_id
            and generation == metadata.owner_generation == view.owner_generation
            and execution.request_ids == view.request_ids == metadata.request_ids
            and metadata.dispatch_id == view.dispatch_id == step
            and metadata.user_kv_plan is None
            and view.batch_size == 1
            and view.num_prompt_tokens_by_request == (1024,)
            and params.max_tokens == 3
            and params.beam_width == 128
            and params.dynamic_beam_widths in (None, (128, 128, 128))
            and params.per_parent_beam_widths in (None, (128, 128, 128))
            and metadata.output_options.num_return_sequences == 128
            and view.output_width == view.candidate_top_k == 128
            and type(step) is int
            and step in (0, 1, 2)
            and step == view.stage_index
            and metadata.is_last_stage is (step == 2)
            and view.kind == ("decode" if step else "prefill")
            and metadata.decode_step == view.decode_step == (step - 1 if step else None)
            and view.input_width == view.num_execution_rows == _SHAPES[step][0]
            and type(params.temperature) in (int, float)
            and params.temperature in (0.0, 1.0)
            and _tensor(temperature, (1,), self.scoring.torch.float32, self.reuse.device)
            and (
                step == 0
                or (
                    request is not None
                    and request[0] is session
                    and request[1] == generation
                    and request[2]() is temperature
                    and request[3] == params.temperature
                    and request[4] == step
                )
            )
        ):
            self.hits["fallbacks"] += 1
            return None
        # A stale callable cannot be revived by a later bind, even if a
        # post-fence cache reuses the exact same temperature tensor.
        self._ticket = object()
        self._request = session, generation, ref(temperature), params.temperature, step
        return partial(self._score, self._ticket)

    def _score(self, ticket, backend, metadata, window, token_ids, mask, stage_ids):
        scoring = self.scoring
        torch = scoring.torch
        temperature = metadata.temperatures
        native_args = window, token_ids, mask, temperature, stage_ids
        execution = self.execution()
        request = self._request
        step = metadata.current_step
        device = self.reuse.device
        valid_ticket = ticket is self._ticket and self._owns(execution)
        if valid_ticket:
            self._ticket = self._request = None
        if not (
            valid_ticket
            and execution is not None
            and request is not None
            and self._active(execution, backend)
            and execution.session is request[0]
            and execution.owner_generation == request[1]
            and temperature is execution._temperatures is request[2]()
            and _tensor(temperature, (1,), torch.float32, device)
            and type(step) is int
            and step == request[4]
            and metadata.top_k == 128
            and metadata.trie_ids is None
            and window.shape == _SHAPES[step]
            and window.stride() == (6016, 1)
            and window.dtype == torch.bfloat16
            and window.device == device
            and backend.stage_vocab is not None
            and backend.stage_vocab.vocab_size == 6016
            and len(backend.stage_vocab.stage_token_ids) == 3
            and stage_ids is self.maps[step]() is backend.stage_vocab.stage_token_ids[step]
            and _tensor(stage_ids, (window.shape[1],), torch.int64, device)
            and _tensor(token_ids, (window.shape[0], 128), torch.int32, device)
            and _tensor(mask, token_ids.shape, torch.bool, device)
        ):
            self.hits["fallbacks"] += 1
            return scoring.score_compact_candidates(*native_args)
        if self.verify:
            if temperature.item() != request[3]:
                raise RuntimeError("unit score temperature differs from dispatch")
            before = mask.cpu().clone()
            expected = scoring.score_compact_candidates(*native_args)
            expected_probs, expected_max = scoring._compact_log_softmax(window, temperature)

        rows, k = token_ids.shape
        width = window.shape[1]
        values = window.float()
        maxima = values.amax(dim=1, keepdim=True)
        logprobs = values.log_softmax(dim=1)
        scores = torch.empty_like(token_ids, dtype=torch.float32)
        tokens = torch.empty_like(token_ids)
        # Exactly the original gather, including -inf recovery, invalid slots,
        # local-to-global IDs, padded row stride and the broadcast divisor.
        scoring._gather_candidates[(rows,)](
            window,
            temperature,
            logprobs,
            maxima,
            token_ids,
            mask,
            stage_ids,
            scores,
            tokens,
            width,
            k,
            window.stride(0),
            0,
            scoring.INVALID_LOGIT,
            max(scoring.triton.next_power_of_2(width), 128),
            128,
        )
        self.hits["calls"][step] += 1
        if self.verify:
            _compare(torch, logprobs, expected_probs, "logprobs", step)
            _compare(torch, maxima, expected_max, "maxima", step)
            _compare(torch, tokens, expected[0], "tokens", step)
            _compare(torch, scores, expected[1], "scores", step)
            if not torch.equal(before, mask.cpu()):
                raise RuntimeError(f"unit score mask changed at stage {step}")
            self.hits["checks"][step] += 1
        if step < 2:
            self._request = (*request[:4], step + 1)
        return tokens, scores
