# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host coverage for the offline scope and the post-fence metadata cache."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_gr.platforms.npu.gr.beam import enable_950 as scope
from vllm_gr.platforms.npu.gr.beam.session_inputs_950 import SessionInputs950
from vllm_gr.platforms.npu.gr.options import read_execution_options

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_last_row_option_is_explicit_and_typed() -> None:
    config = NS(additional_config={})
    assert "enable_bsnd_last_row" not in read_execution_options(config)
    for v in [True, False, None, 1, "false"]:
        config.additional_config["ascend_gr"] = {"enable_bsnd_last_row": v}
        if type(v) is bool:
            assert read_execution_options(config)["enable_bsnd_last_row"] is v
        else:
            with pytest.raises(ValueError, match="boolean"):
                read_execution_options(config)


def test_disabled_scope_leaves_client_untouched_and_is_single_use() -> None:
    llm = Mock()
    with patch.object(scope, "_connect", side_effect=AssertionError):
        with scope.enable_950(llm) as scoped:
            assert not scoped.active
            assert (
                scoped.beam_search([], None, output_mode="compact") is llm.beam_search.return_value
            )
            llm.beam_search.assert_called_once_with([], None, output_mode="compact")
            with pytest.raises(RuntimeError, match="nested"):
                with scope.enable_950(llm):
                    pass
    with pytest.raises(RuntimeError, match="inactive"):
        scoped.beam_search([], None)
    with pytest.raises(RuntimeError, match="reused"):
        with scoped:
            pass
    with pytest.raises(TypeError, match="boolean"):
        scope.enable_950(llm, enabled=1)


def test_failing_request_is_never_retried() -> None:
    llm = Mock()
    llm.beam_search.side_effect = ValueError("bad request")
    with (
        patch.object(scope, "_connect", return_value=None),
        scope.enable_950(llm, enabled=True) as app,
    ):
        assert app.reason == "unsupported"
        with pytest.raises(ValueError, match="bad request"):
            app.beam_search([], None)
        with pytest.raises(RuntimeError, match="previous request"):
            app.beam_search([], None)
    assert llm.beam_search.call_count == 1


def test_unmatched_request_restores_plans_before_dispatch() -> None:
    llm = Mock()
    events: list[str] = []
    llm.beam_search.side_effect = lambda *a, **kw: events.append("call")
    with scope.enable_950(llm) as app:
        app._active = True
        app.kind = NS
        with (
            patch.object(app, "_drained"),
            patch.object(app, "_release", side_effect=lambda *a: events.append("release")),
        ):
            app.beam_search([], None)
            assert not app.active and app.reason == "request"
            app.beam_search([], None)
    assert events == ["release", "call", "call"]


def test_missing_rank_library_restores_execution_lease() -> None:
    backend = Mock(_rank_plan=None)
    backend.configure_rank_only.return_value = "binding_unavailable"
    tables = NS(current=backend, version="one", _leases={})
    graph = NS(
        last_row_enabled=True,
        decode={(1, 128): object()},
        _task_update_error=None,
        prefill={
            (layout, 1024, 1): NS(ready=True, output=NS(shape=(rows, 2048)))
            for layout, rows in [("BSND", 1024), ("BSND_LAST", 1)]
        },
    )
    runner = NS(
        graph_manager=graph, device=NS(index=0), constraint_backend=tables, synchronize=Mock()
    )
    ex = NS(
        runner=runner,
        constraint_backend=tables,
        _active_backend=None,
        _failed=False,
        assert_drained=Mock(),
    )
    runner.beam_execution = ex
    llm = NS(llm_engine=NS(engine_core=object(), has_unfinished_requests=lambda: False))
    runtime = (ex, NS, Mock(), Mock(), NS(current_device=lambda: 0, current_stream=lambda d: 1))
    with patch.object(scope, "_connect", return_value=runtime):
        for _ in range(2):
            with scope.enable_950(llm, enabled=True) as app:
                assert not app.active and app.reason == "rank:binding_unavailable"
                assert not hasattr(ex, scope._LEASE)
    assert backend.configure_rank_only.call_count == 2


class _Backend:
    _op = object()


class _Graph:
    captured = True
    misses = 0
    decode_fallbacks = 0

    def __init__(self) -> None:
        self.prefill = {("BSND", 1024, 1): NS(ready=True)}
        self.replays = {"BSND": 0, "decode": 0}

    def decode_bank(self, *args: int) -> Any:
        return object()


def _cache() -> tuple[Any, ...]:
    graph = _Graph()
    backend = _Backend()
    runner = NS(
        device=NS(index=0),
        graph_manager=graph,
        vllm_config=NS(cache_config=NS(enable_prefix_caching=False)),
    )
    reuse = SessionInputs950(runner, backend, "v1")
    owner = NS(
        runner=runner,
        _active_backend=backend,
        _active_version="v1",
        trie_ids=(0,),
        _temperatures=object(),
        _prefix_lens=object(),
        _decode_positions=(object(),),
        _terminal_pending=object(),
        _failed=False,
        _rejected_stage=None,
    )
    params = NS(
        beam_width=128,
        max_tokens=3,
        temperature=0.0,
        dynamic_beam_widths=None,
        per_parent_beam_widths=None,
    )
    output = NS(
        num_return_sequences=128, include_cumulative_logprob=True, include_parent_beam_indices=False
    )
    meta = NS(beam_params=params, output_options=output, user_kv_plan=None)
    view = NS(kind="prefill", num_prompt_tokens_by_request=(1024,), candidate_top_k=128)
    return reuse, owner, meta, view, graph


@pytest.mark.parametrize(
    "invalidate",
    ["none", "fault", "miss", "version", "stream", "temperature", "prefix", "terminal"],
)  # type: ignore[misc]
def test_reuse_requires_matching_owner_and_successful_fence(invalidate: str) -> None:
    reuse, owner, meta, view, graph = _cache()
    stream = Mock(return_value=1)
    with patch.object(
        torch, "npu", NS(current_device=lambda: 0, current_stream=stream), create=True
    ):
        assert not reuse.begin(owner, meta, view)
        assert reuse.values is None
        graph.replays.update(BSND=1, decode=2)
        if invalidate == "fault":
            owner._failed = True
        if invalidate == "miss":
            graph.misses = 1
        if invalidate == "terminal":
            owner._terminal_pending = None
        original = owner._temperatures
        reuse.publish(reuse.after_fence(owner))
        owner._temperatures = None
        if invalidate == "version":
            owner._active_version = "v2"
        if invalidate == "stream":
            stream.return_value = 2
        if invalidate == "temperature":
            meta.beam_params.temperature = 0.125
        if invalidate == "prefix":
            owner.runner.vllm_config.cache_config.enable_prefix_caching = True
        assert reuse.begin(owner, meta, view) is (invalidate == "none")
        assert owner._temperatures is (original if invalidate == "none" else None)
        assert reuse.values is None


@pytest.mark.parametrize("field", ["result_width", "candidate_width", "beam_width"])  # type: ignore[misc]
def test_implicit_startup_widths_cannot_switch_the_decode_bank(field: str) -> None:
    plan = NS(beam_width=(128,) * 3, candidate_width=(128,) * 3, result_width=None)
    gr = NS(
        deployment=plan,
        beam_max_width=128,
        beam_max_decode_steps=3,
        beam_candidate_width=None,
        npu_xllm_beam_decision=True,
    )
    assert scope._fixed_widths(gr)
    setattr(plan, field, 64 if field == "result_width" else (128, 64, 128))
    assert not scope._fixed_widths(gr)


def test_native_bank_fallback_does_not_leave_stale_plans() -> None:
    llm = Mock()
    with scope.enable_950(llm) as app:
        app._active = True
        app.kind = NS
        app.original = object()
        app.direct = NS(entry=object())
        app.graph = NS(decode={(1, 128): app.direct.entry})

        def native(*args: Any, **kwargs: Any) -> None:
            app.graph.decode[(1, 128)] = app.original

        llm.beam_search.side_effect = native
        with (
            patch.object(app, "_drained"),
            patch.object(app, "_release") as release,
            patch.object(scope, "_valid", return_value=True),
        ):
            app.beam_search([], None)
            assert not app.active and app.reason == "native"
            app.beam_search([], None)
            release.assert_called_once()
    assert llm.beam_search.call_count == 2
