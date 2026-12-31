# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Scoped, opt-in OneRec inference on Ascend 950.

Build GRLLM with enable_bsnd_last_row=True and prefix caching off. Use only
scope.beam_search inside the scope, on the entering thread, without reloads,
concurrent users or calls through the original engine. The engine owns its
startup prefill graph and cached direct graph even after this scope exits.
"""

from __future__ import annotations

import os
import struct
import sys
from contextlib import ExitStack
from contextvars import ContextVar
from copy import deepcopy
from threading import get_ident

_SHAPE = (1, 128)
_LEASE = "_offline_950_scope"
_SCOPES: ContextVar[tuple[_Scope, ...]] = ContextVar("ascend_950_scopes", default=())


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _execution(worker):
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    if isinstance(worker, WorkerWrapperBase):
        worker = worker.worker
    return getattr(getattr(worker, "model_runner", None), "beam_execution", None)


def _fixed_widths(gr):
    # Defaults resolved during request admission can narrow the result or
    # change the candidate count even if the caller supplied no overrides.
    plan = gr.deployment
    return (
        gr.npu_xllm_beam_decision
        and gr.beam_max_width == 128
        and gr.beam_max_decode_steps == 3
        and gr.beam_candidate_width in (None, 128)
        and plan.beam_width in (None, (128, 128, 128))
        and plan.candidate_width in (None, (128, 128, 128))
        and plan.result_width in (None, 128)
    )


def _connect(llm):
    import torch
    from vllm import envs

    from vllm_ascend_native.runtime.soc import ASCEND_950_SOC
    from vllm_gr.entrypoints.llm import GRLLM
    from vllm_gr.v1.engine.core_client import GRInprocClient

    engine = llm.llm_engine
    client = engine.engine_core
    if (
        not isinstance(client, GRInprocClient)
        or envs.VLLM_ENABLE_V1_MULTIPROCESSING
        or getattr(llm.beam_search, "__func__", None) is not GRLLM.beam_search
        or not hasattr(torch, "npu")
        or not torch.npu.is_initialized()
        or torch.npu.device_count() != 1
        or torch.npu.get_soc_version() != ASCEND_950_SOC
    ):
        return None
    _require(not engine.has_unfinished_requests(), "engine has unfinished requests")
    executions = client.engine_core.model_executor.collective_rpc(_execution)
    if len(executions) != 1 or executions[0] is None:
        return None
    execution = executions[0]
    graph = execution.runner.graph_manager
    if graph is None or not getattr(graph, "last_row_enabled", False):
        return None
    from vllm_ascend_native.ops.attention_950.direct import direct_950
    from vllm_ascend_native.ops.first_slot_950 import first_slot_950
    from vllm_gr.sampling_params import BeamSearchParams

    from .runner import AscendBeamExecution

    if (
        type(execution) is not AscendBeamExecution
        or execution.constraint_backend is None
        or not execution.stage_lm_head
        or not _fixed_widths(execution.gr_config)
        or not graph.captured
        or _SHAPE not in graph.decode
        or execution.constraint_backend.current.info.table_metadata.trie_count != 1
    ):
        return None
    return execution, BeamSearchParams, direct_950, first_slot_950, torch.npu


def _valid(prompts, params, kind):
    # Public input excludes the begin token. Public max_tokens includes both
    # boundaries, so the physical shape is 1024 prefill rows and 3 stages.
    if type(prompts) is not list or len(prompts) != 1 or type(prompts[0]) is not dict:
        return False
    prompt = prompts[0]
    ids = prompt.get("prompt_token_ids")
    return (
        all(k in {"prompt_token_ids", "cache_salt", "type"} or v is None for k, v in prompt.items())
        and prompt.get("type", "token") in ("token", "tokens")
        and type(ids) is list
        and len(ids) == 1023
        and type(params) is kind
        and params.begin_token == "<|sid_begin|>"
        and params.end_token == "<|sid_end|>"
        and type(params.max_tokens) is int
        and params.max_tokens == 5
        and type(params.beam_width) is int
        and params.beam_width == 128
        and params.dynamic_beam_widths is None
        and params.per_parent_beam_widths is None
        and params.result_width is None
        and params.catalog_strategy is None
        and params.ignore_eos is True
        and params.include_stop_str_in_output is True
        and params.length_penalty == 1.0
        and type(params.temperature) in (int, float)
        and struct.pack("!d", params.temperature) == bytes(8)
    )


def _restore(owner, attr, plan, configure, off):
    _require(getattr(owner, attr) is plan, f"changed plan: {attr}")
    result = configure(off)
    expected = True if attr == "_session_inputs_950" else None
    _require(result is expected and getattr(owner, attr) is None, f"failed to disable {attr}")


class _Scope:
    def __init__(self, llm, enabled):
        self.llm = llm
        self.enabled = enabled
        self.reason = "disabled"
        self.completed = 0
        self._active = self._entered = self._closed = self._busy = self._failed = False
        self._stack = ExitStack()
        self._plans = []
        self._final = {}

    @property
    def active(self):
        return self._active

    def _thread(self):
        _require(self._entered and not self._closed, "inactive 950 scope")
        _require((os.getpid(), get_ident()) == self._owner, "950 owner changed")
        _require(not self._busy, "recursive or concurrent request")

    def _drained(self, *, entering=False):
        self._thread()
        self.execution.assert_drained()
        _require(
            self.llm.llm_engine is self.engine
            and self.engine.engine_core is self.client
            and not self.engine.has_unfinished_requests()
            and self.execution.runner is self.runner
            and self.runner.beam_execution is self.execution
            and self.runner.graph_manager is self.graph
            and self.graph.last_row_enabled
            and self.execution.constraint_backend is self.runner.constraint_backend is self.tables
            and self.tables.current is self.backend
            and self.tables.version == self.version
            and not self.tables._leases
            and self.execution._active_backend is None
            and (entering or getattr(self.execution, _LEASE, None) is self)
            and self.npu.current_device() == self.runner.device.index
            and self.npu.current_stream(self.runner.device) == self.stream,
            "engine not drained or ownership changed; close the engine",
        )
        for owner, attr, plan in self._plans:
            _require(getattr(owner, attr, None) is plan, f"950 plan changed: {attr}")

    def _remember(self, owner, attr, configure=None, off=False):
        plan = getattr(owner, attr, None)
        _require(plan is not None, f"missing 950 plan: {attr}")
        self._plans.append((owner, attr, plan))
        if configure is not None:
            self._stack.callback(_restore, owner, attr, plan, configure, off)
        return plan

    def _activate(self, direct_950, first_slot_950):
        ex, graph, backend = self.execution, self.graph, self.backend
        for layout, rows in (("BSND", 1024), ("BSND_LAST", 1)):
            graph_entry = graph.prefill.get((layout, 1024, 1))
            if (
                graph_entry is None
                or not graph_entry.ready
                or graph_entry.output.shape != (rows, 2048)
            ):
                return "prefill"
        self.runner.synchronize()
        reason = backend.configure_rank_only("rank12")
        if reason is not None:
            return "rank:" + reason
        rank = self._remember(backend, "_rank_plan", backend.configure_rank_only, None)
        _require(rank.stages == (0, 1), "missing rank stage")
        if not ex.configure_session_inputs_950(True):
            return "session"
        self.reuse = self._remember(ex, "_session_inputs_950", ex.configure_session_inputs_950)
        self.direct = self._stack.enter_context(direct_950(ex))
        if self.direct is None:
            return "direct"
        _require(
            self._remember(graph, "_direct_950_active") is self.direct
            and self.direct.original is self.original
            and graph.decode[_SHAPE] is self.direct.entry
            and self.direct.owner == get_ident()
            and self.direct.backend() is backend,
            "wrong direct graph",
        )
        slot = self._stack.enter_context(first_slot_950(ex))
        if slot is None:
            return "first_slot"
        _require(slot is ex, "first-slot execution mismatch")
        first = self._remember(ex, "_first_slot_950")
        _require(
            first.bank() is self.direct.entry.suffix_bank
            and first.backend() is backend
            and first.storage() is first.bank().storage
            and (first.pid, first.owner) == self._owner,
            "first-slot bank mismatch",
        )
        for name, attr, configure in (
            ("score", "_unit_score_950", ex.configure_unit_score_950),
            ("select", "_selector_950", ex.configure_selector_950),
        ):
            hits = configure(True, verify=False)
            if hits is None:
                return name
            plan = self._remember(ex, attr, configure)
            plan.assert_owner(ex)
            _require(plan.hits is hits and plan.verify is False, f"wrong {name} plan")
        self._drained()
        self._before = self._graphs()
        return None

    def _empty(self):
        _require(
            getattr(self.backend, "_rank_plan", None) is None
            and getattr(self.graph, "_direct_950_active", None) is None
            and self.graph.decode[_SHAPE] is self.original
            and all(
                getattr(self.execution, attr, None) is None
                for attr in (
                    "_session_inputs_950",
                    "_first_slot_950",
                    "_unit_score_950",
                    "_selector_950",
                )
            ),
            "existing 950 plan or graph not restored",
        )

    def __enter__(self):
        _require(not self._entered, "950 scope cannot be reused")
        scopes = _SCOPES.get()
        _require(all(s.llm is not self.llm for s in scopes), "nested 950 scope")
        self._entered = True
        self._owner = os.getpid(), get_ident()
        self._token = _SCOPES.set((*scopes, self))
        try:
            return self._open()
        except BaseException:
            self._closed = True
            _SCOPES.reset(self._token)
            raise

    def _open(self):
        if not self.enabled:
            return self
        self.reason = "unsupported"
        runtime = _connect(self.llm)
        if runtime is None:
            return self
        ex, self.kind, direct, slot, self.npu = runtime
        self.engine = self.llm.llm_engine
        self.client = self.engine.engine_core
        self.execution = ex
        self.runner = ex.runner
        self.tables = ex.constraint_backend
        self.backend = self.tables.current
        self.version = self.tables.version
        self.graph = self.runner.graph_manager
        self.original = self.graph.decode[_SHAPE]
        self.stream = self.npu.current_stream(self.runner.device)
        self._drained(entering=True)
        _require(
            not ex._failed
            and self.graph._task_update_error is None
            and getattr(self.graph, "_direct_950_failed", None) is None,
            "failed 950 engine must be closed",
        )
        _require(not hasattr(ex, _LEASE), "nested 950 scope")
        self._empty()
        _require(vars(ex).setdefault(_LEASE, self) is self, "nested 950 scope")
        try:
            self.reason = self._activate(direct, slot)
        except BaseException:
            self._release(*sys.exc_info())
            raise
        if self.reason is not None:
            self._release(None, None, None)
        else:
            self._active = True
        return self

    def _graphs(self):
        g = self.graph
        return dict(
            last_row=g.last_row_replays,
            bsnd=g.replays["BSND"],
            decode=g.replays["decode"],
            misses=g.misses,
            fallbacks=g.decode_fallbacks,
        )

    def stats(self):
        """Snapshot completed calls and per-path dispatch counts."""
        if not self.active:
            return deepcopy(self._final)
        self._thread()
        return deepcopy(
            dict(
                completed=self.completed,
                graph={k: v - self._before[k] for k, v in self._graphs().items()},
                session=self.reuse.counts,
                ranks=self.backend._rank_plan.calls,
                first_slot=self.execution._first_slot_950.calls,
                direct=dict(
                    self.direct.details,
                    captures=self.direct.captures,
                    fallbacks=self.direct.fallbacks,
                ),
                score=self.execution._unit_score_950.hits,
                select=self.execution._selector_950.hits,
            )
        )

    def beam_search(self, prompts, params, *, output_mode="full", **kwargs):
        self._thread()
        _require(not self._failed, "previous request failed; close the scope")
        if self.active:
            self._drained()
            if kwargs or output_mode != "full" or not _valid(prompts, params, self.kind):
                # Restore native plans before dispatching an unsupported request.
                # Never retry a call after the device has begun consuming it.
                self._release(None, None, None)
                self._active = False
                self.reason = "request"
            else:
                _require(self.graph.decode[_SHAPE] is self.direct.entry, "lost direct graph")
        self._busy = True
        try:
            result = self.llm.beam_search(prompts, params, output_mode=output_mode, **kwargs)
        except BaseException:
            self._failed = True
            raise
        finally:
            self._busy = False
        if self.active:
            self._drained()
            if self.graph.decode[_SHAPE] is self.original:
                # A native fallback may select the original suffix bank. Do
                # not run the next call with plans bound to the direct bank.
                self._release(None, None, None)
                self._active = False
                self.reason = "native"
        self.completed += 1
        return result

    def _release(self, kind, error, tb):
        try:
            try:
                self._drained()
                if self.active:
                    self._final = self.stats()
                self.runner.synchronize()
            finally:
                self._stack.__exit__(kind, error, tb)
            self._empty()
            delattr(self.execution, _LEASE)
            self._plans.clear()
            self.reuse = self.direct = None
        except BaseException as cleanup:
            self._failed = True
            if error is None:
                raise
            if hasattr(error, "add_note"):
                error.add_note(f"950 cleanup failed; close the engine: {cleanup!r}")

    def __exit__(self, kind, error, tb):
        self._thread()
        try:
            if self.active:
                self._release(kind, error, tb)
        finally:
            self._active = False
            self._closed = True
            _SCOPES.reset(self._token)
        return False


def enable_950(llm, *, enabled=False):
    """Return a single-use offline scope. Unsupported engines keep their existing configuration."""
    if type(enabled) is not bool:
        raise TypeError("enabled must be a boolean")
    return _Scope(llm, enabled)
