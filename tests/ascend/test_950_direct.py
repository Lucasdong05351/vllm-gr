# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contracts for optional private Decode graphs and first-slot KV selection."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from tests.ascend import test_eager_execution
from vllm_ascend_native.ops import first_slot_950 as slot
from vllm_ascend_native.ops.attention_950 import direct
from vllm_ascend_native.ops.xllm import beam

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]
native_attention = test_eager_execution.native_attention


class _Node(SimpleNamespace):
    """Weak-referenceable stand-in for a graph or table owner."""


class _Tensor(torch.Tensor):  # type: ignore[misc]
    # Keep real PyTorch strides, storage identity and alias checks on the host.
    @property
    def device(self) -> Any:
        return SimpleNamespace(type="npu", index=0)


def _tensor(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype).as_subclass(_Tensor)


@pytest.mark.parametrize(  # type: ignore[misc]
    "problem", ["none", "alias", "format", "step", "stride", "shape"]
)
def test_output_checked_before_kv_append(native_attention: Any, problem: str) -> None:
    native_attention.module("torch_npu", get_npu_format=lambda x: 3 if problem == "format" else 2)
    query = _tensor(128, 16, 128)
    key = _tensor(8, 128, 128).transpose(0, 1)
    value = _tensor(128, 8, 128)
    output = _tensor(128, 16, 128)
    if problem == "alias":
        output = query.view_as(query)
    if problem == "stride":
        output = output.transpose(0, 2)
    if problem == "shape":
        key = key[:127]
    suffix = (_tensor(1, 128, 8, 2, 128), _tensor(1, 128, 8, 2, 128))
    meta = native_attention.metadata.BeamDecodeMetadata(
        _tensor(1, 8, dtype=torch.int32),
        _tensor(1, dtype=torch.int32),
        {"layer": suffix},
        0,
        step_tensor=None if problem == "step" else _tensor(1, dtype=torch.int32),
        beam_slots=_tensor(1, dtype=torch.int32),
    )
    calls = Mock()
    meta.direct_writer = lambda *args: direct._write(calls, calls.out, *args)
    impl = native_attention.attn.AscendAttentionImpl(16, 128, 0.25, 8)
    args = (
        SimpleNamespace(layer_name="layer"),
        query,
        key,
        value,
        _tensor(2, 8, 128, 8, 128),
        meta,
        output,
    )
    with pytest.raises(NotImplementedError):
        impl.forward(*args, output_scale=query)
    if problem != "none":
        with pytest.raises(RuntimeError, match="Unsupported XAttention"):
            impl.forward(*args)
        assert not calls.mock_calls
        return
    assert impl.forward(*args) is output
    assert [c[0] for c in calls.mock_calls] == ["cache_unshared_kv", "out"]
    assert calls.cache_unshared_kv.call_args.args[2].is_contiguous()
    assert calls.cache_unshared_kv.call_args.args[-1] is meta.step_tensor
    assert calls.out.call_args.args[-3] is meta.step_tensor
    assert calls.out.call_args.args[-1] is output


def _request() -> tuple[Any, Any]:
    common = dict(session_id=2, owner_generation=1, stage_index=1, decode_step=0)
    meta = _Node(
        **common,
        user_kv_plan=None,
        is_last_stage=False,
        beam_params=_Node(max_tokens=3, beam_width=128),
        output_options=_Node(num_return_sequences=128),
    )
    view = _Node(
        **common,
        batch_size=1,
        num_prompt_tokens_by_request=(1024,),
        input_width=128,
        output_width=128,
        candidate_top_k=128,
    )
    return meta, view


@pytest.fixture  # type: ignore[misc]
def engine(native_attention: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    # Do not retain graph modules bound to the fixture's temporary attention types.
    package = importlib.import_module("vllm_ascend_native.graph")
    with patch.dict(sys.modules), patch.dict(vars(package)):
        for name in ("decode", "prefill", "manager"):
            vars(package).pop(name, None)
            sys.modules.pop(f"{package.__name__}.{name}", None)
        graphs = importlib.import_module(f"{package.__name__}.manager")
        manager = graphs.AscendGraphManager.__new__(graphs.AscendGraphManager)
        manager.settings = _Node(offline=True, user_kv=False)
        manager.device = torch.device("cpu")
        manager.captured = True
        manager.capture_stream = manager.pool = object()
        manager._static_kernel_initialized = False
        manager.piecewise = None
        manager.steps, manager.cols = 2, 8
        manager.decode, manager.prefill = {}, {}
        manager.offline_beam = False
        native_attention.module("vllm", envs=_Node(VLLM_ENABLE_V1_MULTIPROCESSING=False))
        native_attention.module("vllm.model_executor.models.qwen3", Qwen3ForCausalLM=_Node)
        npu = _Node(
            current_device=lambda: 0,
            device_count=lambda: 1,
            is_initialized=lambda: True,
            get_soc_version=lambda: 260,
            memory_allocated=lambda: 0,
        )
        monkeypatch.setattr(torch, "npu", npu, raising=False)
        monkeypatch.setattr(direct, "_LIBRARY", Path(__file__))
        monkeypatch.setattr(direct, "_operator", Mock(return_value=(object(), object(), "a" * 64)))
        monkeypatch.setattr(direct, "_write", Mock())
        cfg = _Node(
            cache_config=_Node(enable_prefix_caching=False),
            parallel_config=_Node(world_size=1),
            model_config=_Node(
                max_model_len=2048, dtype=torch.bfloat16, quantization=None, enforce_eager=False
            ),
        )
        model = _Node(config=_Node(hidden_size=2048), model=_Node(layers=range(28)))
        backend = _Node()
        runner = _Node(
            vllm_config=cfg,
            graph_manager=manager,
            synchronize=Mock(),
            kv_cache=_Node(caches={}),
            get_model=lambda: model,
        )
        manager.runner = runner

        def bank(*args: Any) -> Any:
            return _Node(
                first_slot_layout=False,
                first_slot_ready=False,
                steps=2,
                batch_size=1,
                beam_width=128,
                storage=_tensor(*direct.STORAGE),
                caches=dict.fromkeys(range(28)),
            )

        monkeypatch.setattr(graphs.PackedSuffixKV, "from_cache", bank)

        def capture(entry: Any, meta: Any) -> None:
            def forward() -> None:
                if meta.direct_writer is not None:
                    for name in range(manager.layer_count):
                        meta.direct_writer(
                            None, _Node(layer_name=name), None, None, None, None, meta, None
                        )

            forward()
            entry.graph = Mock()
            forward()
            entry.output = _tensor(128, 2048)

        manager.layer_count = 28
        manager._capture = capture
        manager._capture_decode(1, 128)
        yield _Node(
            runner=runner,
            constraint_backend=_Node(current=backend),
            assert_drained=Mock(),
            _active_backend=backend,
            trie_ids=(0,),
            session=_Node(session_id=2),
            owner_generation=1,
        )


def test_graph_is_private_reusable_and_released(engine: Any) -> None:
    manager = engine.runner.graph_manager
    original = manager.decode[direct.SHAPE]
    meta, view = _request()
    for captures in (1, 0):
        with direct.direct_950(engine, allow_capture=bool(captures)) as plan:
            assert plan.captures == captures and plan.details["layers"] == 28
            assert plan.entry.metadata.direct_writer is None
            assert plan.entry.suffix_bank is not original.suffix_bank
            for length in (1024, 897, 1023, 1025, 1024):
                view.num_prompt_tokens_by_request = (length,)
                plan.select(manager, engine, meta, view)
                expected = plan.entry if length == 1024 else original
                assert manager.decode[direct.SHAPE] is expected
            assert plan.fallbacks == 3
            with pytest.raises(RuntimeError, match="already active"), direct.direct_950(engine):
                pytest.fail("nested graph")
        assert manager.decode[direct.SHAPE] is original
    manager._reset_graphs()
    original.graph.reset.assert_called_once_with()
    plan.entry.graph.reset.assert_called_once_with()
    assert manager._direct_950_cache is None


@pytest.mark.parametrize(  # type: ignore[misc]
    "reason", ["missing", "incompatible", "soc", "capture", "user_kv"]
)
def test_unavailable_keeps_native_graph(
    engine: Any, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = engine.runner.graph_manager
    original = manager.decode[direct.SHAPE]
    if reason == "missing":
        monkeypatch.setattr(direct, "_LIBRARY", Path(__file__).with_suffix(".missing"))
    if reason == "incompatible":
        monkeypatch.setattr(direct, "_operator", Mock(side_effect=OSError))
    if reason == "soc":
        monkeypatch.setattr(torch.npu, "get_soc_version", lambda: 220)
    if reason == "user_kv":
        manager.settings.user_kv = True
    with direct.direct_950(engine, allow_capture=reason != "capture") as plan:
        assert plan is None
    assert manager.decode[direct.SHAPE] is original
    original.graph.reset.assert_not_called()


def test_incomplete_graph_and_failed_fence_retain_bindings(engine: Any) -> None:
    manager = engine.runner.graph_manager
    original = manager.decode[direct.SHAPE]
    manager.layer_count = 27
    engine.runner.synchronize.side_effect = [None, RuntimeError("fence")]
    with pytest.raises(RuntimeError, match="fence"), direct.direct_950(engine):
        pytest.fail("incomplete capture must not be installed")
    failed = manager._direct_950_failed
    assert failed.metadata.direct_writer is None
    assert manager.decode[direct.SHAPE] is original
    failed.graph.reset.assert_not_called()
    with pytest.raises(RuntimeError, match="close the engine"), direct.direct_950(engine):
        pytest.fail("failed capture cannot be reused")
    engine.runner.synchronize.side_effect = None
    manager._reset_graphs()
    failed.graph.reset.assert_called_once_with()


def test_first_slot_only_reorders_the_warmed_bank(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = Mock()
    monkeypatch.setitem(
        sys.modules, "vllm_ascend_native.ops.triton.first_slot_kv", _Node(reorder_first_slot=launch)
    )
    with direct.direct_950(engine) as graph:
        bank = graph.entry.suffix_bank
        # Run the native warmup, redirecting only its small arange allocation to the CPU.
        monkeypatch.setattr(
            beam,
            "torch",
            _Node(
                int32=torch.int32,
                arange=lambda a, b, *, device, dtype: torch.arange(a, b, dtype=dtype),
            ),
        )
        with slot.first_slot_950(engine) as owner:
            assert owner is engine
            launch.assert_called_once()
            assert launch.call_args.args[0] is bank.storage
            assert launch.call_args.args[1].tolist() == [list(range(1, 129))]
            launch.reset_mock()
            plan = engine._first_slot_950
            assert plan.calls == 0
            assert not bank.first_slot_ready and not bank.first_slot_layout
            engine.suffix = bank
            engine.previous, view = _request()
            decision = _Node(group_prefix_sums=_tensor(1, 128, dtype=torch.int32))
            assert plan.accepts(engine, view, decision, 0)
            plan.reorder(bank, decision)
            launch.assert_called_once_with(bank.storage, decision.group_prefix_sums)
            assert plan.calls == 1
            launch.side_effect = RuntimeError("dispatch failed")
            with pytest.raises(RuntimeError, match="dispatch failed"):
                plan.reorder(bank, decision)
            assert plan.calls == 1
            assert not plan.accepts(engine, view, decision, 1)
            view.num_prompt_tokens_by_request = (1023,)
            assert not plan.accepts(engine, view, decision, 0)
            view.num_prompt_tokens_by_request = (1024,)
            engine.suffix = graph.original.suffix_bank
            assert not plan.accepts(engine, view, decision, 0)
            engine.suffix = bank
            decision.group_prefix_sums = _tensor(1, 128, dtype=torch.int64)
            assert not plan.accepts(engine, view, decision, 0)
        assert engine._first_slot_950 is None
