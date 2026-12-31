# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contracts for the optional Ascend 950 final Prefill projection."""

from __future__ import annotations

from contextlib import nullcontext
from contextvars import Context
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend_native.graph import bsnd_last_row as row

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _fragment() -> tuple[Any, Any, Any]:
    weights = [torch.empty(1, dtype=torch.bfloat16).expand(shape) for shape in row._WEIGHT_SHAPES]
    attention = torch.empty(1024, 16, 128, dtype=torch.bfloat16)
    residual = torch.empty(1024, 2048, dtype=torch.bfloat16)
    args = (attention, 1024, *weights[:2], residual, *weights[2:])
    plan = row.LastRowCapture(tuple(w.data_ptr() for w in weights))
    run = row.wrap_last_row(lambda *args: args, args, SimpleNamespace(start=1, end=1024))
    return plan, args, run


def test_last_row_is_local_to_both_warmup_and_capture() -> None:
    plan, args, run = _fragment()
    for _ in range(3):
        with plan.activate():
            for _ in range(27):
                plan.note_attention(args[0])
            assert run(*args)[1] == 1024
            plan.note_attention(args[0])
            assert Context().run(run, *args)[1] == 1024
            result = run(*args)
            assert result[1] == 1
            for i in (0, 4):
                assert result[i].shape == args[i][-1:].shape
                assert result[i].data_ptr() == args[i][-1:].data_ptr()
            assert all(result[i] is args[i] for i in (2, 3, 5, 6, 7))
            assert run(*args)[1] == 1024
        assert run(*args)[1] == 1024 and plan.matched
    with pytest.raises(RuntimeError, match="interrupted"), plan.activate():
        raise RuntimeError("interrupted")
    assert run(*args)[1] == 1024 and not plan.matched


@pytest.mark.parametrize("start,end", [(1, 1), (1, 512), (2, 20480), (1024, 1024)])  # type: ignore[misc]
def test_incompatible_compilation_range(start: int, end: int) -> None:
    _, args, run = _fragment()
    assert row.wrap_last_row(run, args, SimpleNamespace(start=start, end=end)) is run


@pytest.mark.parametrize("reason", ["weight", "alias", "shape", "stride", "dtype", "count", "rows"])  # type: ignore[misc]
def test_unmatched_fragment_does_not_narrow(reason: str) -> None:
    plan, args, run = _fragment()
    values = list(args)
    if reason == "weight":
        values[3] = args[7]
    elif reason == "alias":
        values[4] = args[0].view(1024, 2048)
    elif reason == "shape":
        values[0] = args[0].view(1024, 2048)
    elif reason == "stride":
        values[4] = torch.empty(2048, 1024, dtype=torch.bfloat16).T
    elif reason == "dtype":
        values[4] = args[4].view(torch.float16)
    elif reason == "rows":
        values[1] = 512
    with plan.activate():
        for _ in range(29 if reason == "count" else 28):
            plan.note_attention(args[0])
        assert all(x is y for x, y in zip(run(*values), values, strict=True))
    assert not plan.matched


@pytest.mark.parametrize(  # type: ignore[misc]
    "actual,ok", [(0.0, True), (-0.0, False), (1.0, False), (float("nan"), False)]
)
def test_qualification_snapshots_shared_storage_and_compares_bits(actual: float, ok: bool) -> None:
    shared = torch.zeros((1, 2048), dtype=torch.bfloat16)
    full = SimpleNamespace(output=shared.expand(1024, -1), graph=Mock())
    compact = SimpleNamespace(
        output=shared,
        graph=Mock(),
        last_row=row.LastRowCapture((), attention_calls=28, narrowed=True),
    )
    compact.graph.replay.side_effect = lambda: shared.fill_(actual)
    assert row.qualify_last_row(full, compact) is ok
    compact.last_row.matched = False
    assert not row.qualify_last_row(full, compact)
    full.graph.replay.assert_called_once()
    compact.graph.replay.assert_called_once()


@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [
        ("cache_config", SimpleNamespace(enable_prefix_caching=True)),
        ("parallel_config", SimpleNamespace(world_size=2)),
        ("model_config", SimpleNamespace(dtype=torch.float16)),
        ("model_config", SimpleNamespace(dtype=torch.bfloat16, quantization="awq")),
        ("lora_config", object()),
        ("speculative_config", object()),
    ],
)
def test_unsupported_configuration_skips_model_and_device(field: str, value: Any) -> None:
    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(world_size=1),
        model_config=SimpleNamespace(dtype=torch.bfloat16, quantization=None),
        lora_config=None,
        speculative_config=None,
    )
    setattr(config, field, value)
    assert row.plan_last_row(SimpleNamespace(vllm_config=config)) is None


def _request(n: int) -> tuple[Any, Any, Any]:
    return (
        torch.arange(n) % 251,
        torch.arange(n),
        SimpleNamespace(
            query_start_loc=(0, n),
            seq_lens=(n,),
            slot_mapping=torch.arange(128, 128 + n, dtype=torch.int32),
            block_table=torch.arange(1, 9, dtype=torch.int32).view(1, 8),
        ),
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [
        ("query_start_loc", (0, 512, 1024)),
        ("seq_lens", (1152,)),
        ("slot_mapping", None),
        ("slot_mapping", torch.arange(1024)),
        ("slot_mapping", torch.arange(1023, dtype=torch.int32)),
        ("block_table", None),
        ("block_table", torch.zeros((1, 7), dtype=torch.int32)),
        ("block_table", torch.zeros((2, 8), dtype=torch.int32)),
    ],
)
def test_reject_non_exact_geometry(field: str, value: Any) -> None:
    ids, positions, metadata = _request(1024)
    assert row.exact_last_row(ids, positions, metadata, (1023,))
    setattr(metadata, field, value)
    assert not row.exact_last_row(ids, positions, metadata, (1023,))


@pytest.fixture  # type: ignore[misc]
def manager() -> Any:
    pytest.importorskip("vllm")
    from vllm_ascend_native.graph.manager import AscendGraphManager, GraphSettings
    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    runner: Any = AscendModelRunner(
        SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=2048, dtype=torch.bfloat16),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        ),
        torch.device("cpu"),
    )
    runner._weights_valid = True
    runner.model = torch.nn.Identity()
    runner.beam_execution = SimpleNamespace(session=object())
    runner.synchronize = Mock()
    runner.kv_cache = SimpleNamespace(block_size=128, num_blocks=24)
    runner._mask = Mock(return_value=None)
    settings = GraphSettings(
        max_batch=1,
        batch_sizes=(1,),
        prefill_kv_bound=None,
        steps=2,
        widths=(128,),
        decode_graphs=True,
        width=128,
        batch=1,
        prefill_buckets=(1024,),
        bsnd_specs="1024,1",
        cached_specs=(),
        generation=3,
        offline=True,
        offline_beam=False,
        user_kv=False,
        repeat_prefill_shapes=(),
        user_kv_max_blocks=0,
        prefix_caching=False,
        piecewise_supported=lambda: False,
    )
    m: Any = AscendGraphManager(runner, settings, {"enable_bsnd_last_row": True}, constrained=True)
    runner.graph_manager = m

    def capture(entry: Any, metadata: Any) -> None:
        assert metadata.graph_prefill is entry
        rows = 1 if entry.last_row else 1024
        entry.output = torch.empty(rows, 2048, dtype=torch.bfloat16)
        entry.graph = Mock()
        entry.graph.replay.side_effect = lambda: entry.output.copy_(entry.ids[-rows:, None])

    m._capture = capture
    m._capture_prefill(*row.BSND_KEY)
    m._capture_prefill(*row.BSND_KEY, last_row=row.LastRowCapture((), 28, narrowed=True))
    return m


def test_capture_is_disabled_by_default_and_for_other_settings(manager: Any) -> None:
    constructor = type(manager)
    runner, settings, options = manager.runner, manager.settings, manager.options
    default = constructor(runner, settings, {}, constrained=True)
    assert not default.last_row_enabled
    assert "bsnd_last_row" not in default.startup_plan_factors()
    assert manager.startup_plan_factors()["bsnd_last_row"] is True
    online = constructor(runner, replace(settings, offline=False), options, constrained=True)
    assert "bsnd_last_row" not in online.startup_plan_factors()
    assert "bsnd_last_row_ready" not in default.status()
    assert not constructor(runner, settings, options, constrained=False).last_row_enabled
    assert manager.last_row_enabled
    for key in ("enable_static_kernel", "enable_super_kernel"):
        other = constructor(runner, settings, {**options, key: True}, constrained=True)
        assert not other.last_row_enabled
    for field, value in (("steps", 1), ("width", 64), ("offline", False), ("user_kv", True)):
        other = constructor(runner, replace(settings, **{field: value}), options, constrained=True)
        assert not other.last_row_enabled


def test_mixed_replay_and_full_indexing(manager: Any) -> None:
    for n, indices in ((1024, (1023,)), (900, (899,)), (1024, (4,)), (1024, (1023, 0))):
        ids, positions, metadata = _request(n)
        with patch("vllm.config.set_current_vllm_config", return_value=nullcontext()):
            result = manager.runner._forward(
                ids, positions, indices, metadata, logits_projection=lambda x: x
            )
        expected = ids[list(indices)].to(torch.bfloat16).view(-1, 1).expand(-1, 2048)
        assert torch.equal(result, expected)
    assert manager.replays["BSND"] == 4 and manager.last_row_replays == 1
    assert torch.equal(manager.prefill[row.LAST_ROW_KEY].slots, _request(1024)[2].slot_mapping)
    status = manager.status()
    assert status["prefill_shapes"] == [row.BSND_KEY]
    assert status["bsnd_last_row_ready"] and status["bsnd_last_row_replays"] == 1


@pytest.mark.parametrize("reason", ["disabled", "missing", "unready", "user_kv", "full", "index"])  # type: ignore[misc]
def test_native_fallback(manager: Any, reason: str) -> None:
    if reason == "disabled":
        manager.last_row_enabled = False
    if reason == "missing":
        del manager.prefill[row.LAST_ROW_KEY]
    if reason == "unready":
        manager.prefill[row.LAST_ROW_KEY].output = None
    manager._replay_prefill = Mock(return_value="full")
    assert (
        manager.replay(
            *_request(1024),
            logits_indices=None if reason == "index" else (1023,),
            user_kv_prefill=object() if reason == "user_kv" else None,
            require_full_decode=reason == "full",
        )
        == "full"
    )
    assert manager.last_row_replays == 0


def test_failed_device_replay_never_retries_with_live_kv(manager: Any) -> None:
    manager.prefill[row.LAST_ROW_KEY].graph.replay.side_effect = RuntimeError("device failure")
    with pytest.raises(RuntimeError, match="device failure"):
        manager.replay(*_request(1024), logits_indices=(1023,))
    assert manager.last_row_replays == manager.replays["BSND"] == 0
    manager.prefill[row.BSND_KEY].graph.replay.assert_not_called()


def test_qualification_rejects_and_releases_only_the_candidate(manager: Any) -> None:
    from vllm_ascend_native.graph import prefill

    del manager.prefill[row.LAST_ROW_KEY]
    manager._capture = Mock(wraps=manager._capture)
    with patch.object(prefill, "plan_last_row", return_value=row.LastRowCapture(())):
        manager._capture_last_row()
    compact = manager._capture.call_args.args[0]
    manager.runner.synchronize.assert_called_once()
    compact.graph.reset.assert_called_once()
    manager.prefill[row.BSND_KEY].graph.reset.assert_not_called()
    assert row.LAST_ROW_KEY not in manager.prefill and manager.prefill[row.BSND_KEY].ready
    assert not manager.status()["bsnd_last_row_ready"]


def test_reload_requalifies_and_releases_graphs(manager: Any) -> None:
    runner = manager.runner
    runner.beam_execution = Mock(spec=["assert_drained", "refresh_projection_weights"])
    runner.capture_startup_graphs = Mock()
    full, compact = manager.prefill.values()
    with patch("vllm.model_executor.model_loader.reload.inplace.reload_weights"):
        runner.reload_weights()
    runner.capture_startup_graphs.assert_called_once()
    full.graph.reset.assert_called_once()
    compact.graph.reset.assert_called_once()
    assert runner._weights_valid and not manager.prefill
