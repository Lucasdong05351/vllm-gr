# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-local Beam input reuse, with CPU tensors and replay counters."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.config import GRConfig
from vllm_gr.constraints.versioned_table import INITIAL_CONSTRAINT_VERSION
from vllm_gr.platforms.npu.gr.beam import input_reuse
from vllm_gr.platforms.npu.gr.beam.constraints import AscendConstraintBackend
from vllm_gr.platforms.npu.gr.config import resolve_options

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_provider_option() -> None:
    config = SimpleNamespace(additional_config={})
    GRConfig(beam_max_width=128, beam_max_decode_steps=3).write_to_vllm_config(config)
    assert resolve_options(config) == {}
    key = "enable_beam_input_reuse"
    for flag in (False, True):
        config.additional_config["ascend_gr"] = {key: flag}
        assert resolve_options(config) == {key: flag}
    for bad in (None, 1, "true"):
        config.additional_config["ascend_gr"] = {key: bad}
        with pytest.raises(ValueError, match=key):
            resolve_options(config)


def test_worker_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm")
    from vllm import envs

    from vllm_gr.v1.engine import core_client

    npu = SimpleNamespace(get_soc_version=lambda: 260)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, quantization=None, enforce_eager=False),
        parallel_config=SimpleNamespace(world_size=1),
        lora_config=None,
        speculative_config=None,
    )
    runner = SimpleNamespace(device=SimpleNamespace(type="npu"), vllm_config=config)
    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", False)
    assert not input_reuse._supported(runner)
    monkeypatch.setattr(core_client, "building_gr_inproc_core", lambda: True)
    assert input_reuse._supported(runner)
    for obj, key, value in (
        (envs, "VLLM_ENABLE_V1_MULTIPROCESSING", True),
        (npu, "get_soc_version", lambda: 220),
        (config.model_config, "dtype", torch.float16),
        (config.model_config, "enforce_eager", True),
        (config.model_config, "quantization", "int8"),
        (config.parallel_config, "world_size", 2),
        (config, "lora_config", object()),
        (config, "speculative_config", object()),
        (config, "kv_transfer_config", object()),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value, raising=False)
            assert not input_reuse._supported(runner)


class _Graph(SimpleNamespace):
    def replay(self) -> None:
        self.replays["BSND"] += 1
        self.replays["decode"] += 2


@pytest.fixture  # type: ignore[misc]
def request_state(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    graph = _Graph(
        settings=SimpleNamespace(offline=True, user_kv=False),
        captured=True,
        prefill={("BSND", 1024, 1): SimpleNamespace(ready=True)},
        decode_bank=lambda batch, width, steps: (batch, width, steps),
        replays={"BSND": 0, "decode": 0},
        misses=0,
        decode_fallbacks=0,
    )
    backend: Any = object.__new__(AscendConstraintBackend)
    backend._stage_vocab = object()
    backend._info = SimpleNamespace(table_metadata=SimpleNamespace(trie_count=1))
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        requests={},
        graph_manager=graph,
        graph_status=lambda: {},
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False)),
    )
    tables = SimpleNamespace(current=backend, release=Mock(), tables={})
    owner = SimpleNamespace(
        runner=runner,
        stage_lm_head=True,
        constraint_backend=tables,
        trie_ids=(0,),
        _active_backend=backend,
        _active_version=INITIAL_CONSTRAINT_VERSION,
        _terminal_pending=object(),
        _failed=False,
        _rejected_stage=None,
        _temperatures=torch.zeros(1),
        _prefix_lens=torch.tensor([1024], dtype=torch.int32),
        _decode_positions=(torch.full((128,), 1024), torch.full((128,), 1025)),
    )
    runner.beam_execution = owner
    params = SimpleNamespace(
        temperature=0.0,
        max_tokens=3,
        beam_width=128,
        dynamic_beam_widths=None,
        per_parent_beam_widths=(128,) * 3,
    )
    output = SimpleNamespace(
        num_return_sequences=128, include_cumulative_logprob=True, include_parent_beam_indices=False
    )
    metadata = SimpleNamespace(beam_params=params, output_options=output, user_kv_plan=None)
    view = SimpleNamespace(
        kind="prefill", num_prompt_tokens_by_request=(1024,), candidate_top_k=128
    )
    npu = SimpleNamespace(current_device=lambda: None, current_stream=lambda device: 3)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(input_reuse, "_supported", lambda runner: True)
    return SimpleNamespace(
        owner=owner,
        graph=graph,
        npu=npu,
        metadata=metadata,
        view=view,
        reuse=input_reuse.BeamInputReuse(owner),
    )


def _publish(state: SimpleNamespace) -> None:
    cache = state.reuse
    assert not cache.begin(state.owner, state.metadata, state.view)
    state.graph.replay()
    cache.publish(cache.after_fence(state.owner))
    assert cache.counts == dict(fills=1, hits=0, fallbacks=0, published=1)


@pytest.mark.parametrize(  # type: ignore[misc]
    "path, replacement",
    [
        ("metadata.beam_params.temperature", -0.0),
        ("metadata.beam_params.temperature", 1.0),
        ("metadata.beam_params.dynamic_beam_widths", (128, 64, 128)),
        ("metadata.beam_params.per_parent_beam_widths", (128, 128, 64)),
        ("metadata.beam_params.max_tokens", 1),
        ("metadata.user_kv_plan", object()),
        ("view.num_prompt_tokens_by_request", (1023,)),
        ("view.num_prompt_tokens_by_request", (1024, 1024)),
        ("view.candidate_top_k", 64),
        ("owner._active_version", "other"),
        ("owner._active_backend", object()),
        ("owner.trie_ids", (1,)),
        ("owner.runner.vllm_config.cache_config.enable_prefix_caching", True),
        ("graph.settings.offline", False),
        ("graph.captured", False),
        ("graph.prefill", {}),
        ("graph.decode_bank", lambda *args: None),
        ("npu.current_stream", lambda device: 4),
        ("npu.current_device", lambda: 1),
        ("reuse.thread", -1),
        ("reuse.pid", -1),
    ],
)
def test_mismatch_discards_entry(
    request_state: SimpleNamespace, path: str, replacement: Any
) -> None:
    s = request_state
    _publish(s)
    obj = s
    *fields, name = path.split(".")
    for field in fields:
        obj = getattr(obj, field)
    original = getattr(obj, name)
    setattr(obj, name, replacement)
    assert not s.reuse.begin(s.owner, s.metadata, s.view)
    assert s.reuse.counts["fallbacks"] == 1
    assert s.reuse.after_fence(s.owner) is None
    setattr(obj, name, original)
    assert not s.reuse.begin(s.owner, s.metadata, s.view)
    assert s.reuse.counts["fills"] == 2


@pytest.mark.parametrize(  # type: ignore[misc]
    "failure", ["retire", "failed", "rejected", "format", "miss", "decode", "partial", "replaced"]
)
def test_incomplete_request_cannot_republish(request_state: SimpleNamespace, failure: str) -> None:
    s = request_state
    _publish(s)
    assert s.reuse.begin(s.owner, s.metadata, s.view)
    assert s.reuse.values is None
    s.graph.replay()
    if failure == "retire":
        s.owner._terminal_pending = None
    elif failure == "failed":
        s.owner._failed = True
    elif failure == "rejected":
        s.owner._rejected_stage = (1, "rejected")
    elif failure == "miss":
        s.graph.misses += 1
    elif failure == "decode":
        s.graph.decode_fallbacks += 1
    elif failure == "partial":
        s.graph.replays["decode"] -= 1
    elif failure == "replaced":
        s.owner.runner.graph_manager = _Graph(**vars(s.graph))
    if failure == "format":
        with pytest.raises(ValueError, match="format"):
            try:
                raise ValueError("format")
            finally:
                assert s.reuse.after_fence(s.owner) is None
    else:
        assert s.reuse.after_fence(s.owner) is None
    assert s.reuse.counts == dict(fills=1, hits=1, fallbacks=0, published=1)
    assert s.reuse.values is None


def test_worker_reuse_and_lease_lifecycle(request_state: SimpleNamespace) -> None:
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu.gr.beam.runner import AscendBeamExecution
    from vllm_gr.platforms.npu.gr.runner import graph_status

    s = request_state
    runner, tables = s.owner.runner, s.owner.constraint_backend
    gr = SimpleNamespace(beam_sid_stage_vocab=False)
    options = {"stage_lm_head": True}
    runner.beam_execution = AscendBeamExecution(runner, gr, options, tables, output_handler=Mock())
    assert "beam_input_reuse" not in graph_status(runner)
    options["enable_beam_input_reuse"] = True
    execution = AscendBeamExecution(runner, gr, options, tables, output_handler=Mock())
    runner.beam_execution = execution

    def prepare(rid: str) -> None:
        execution.request_ids = (rid,)
        execution.trie_ids = (0,)
        execution._active_backend = tables.current
        execution._active_version = INITIAL_CONSTRAINT_VERSION
        execution._prepare_session_inputs(s.metadata, s.view)
        s.graph.replay()
        execution._terminal_pending = Mock()

    prepare("first")
    temp, lens, positions = (
        execution._temperatures,
        execution._prefix_lens,
        execution._decode_positions,
    )
    assert temp is not None and temp.tolist() == [0.0]
    assert lens is not None and lens.tolist() == [1024]
    assert [row.tolist() for row in positions] == [[1024] * 128, [1025] * 128]
    execution._prepare_prefix_table(("first",), ((2, 9),), torch.tensor([[2, 9]]))
    execution._complete_terminal(execution._terminal_pending)
    first = graph_status(runner)["beam_input_reuse"]
    prepare("second")
    assert execution._temperatures is temp and execution._prefix_lens is lens
    assert execution._decode_positions is positions
    assert execution._decode_block_table is None
    assert execution._refresh_prompt_table(((3, 4),)).tolist() == [[3, 4]]
    execution._complete_terminal(execution._terminal_pending)
    assert first == dict(fills=1, hits=0, fallbacks=0, published=1)
    assert graph_status(runner)["beam_input_reuse"] == dict(
        fills=1, hits=1, fallbacks=0, published=2
    )
    assert tables.release.call_count == 2
    execution.refresh_projection_weights()
    prepare("after-reload")
    assert execution._temperatures is not temp
    tables.release.side_effect = RuntimeError("lease failed")
    with pytest.raises(RuntimeError, match="lease failed"):
        execution._complete_terminal(execution._terminal_pending)
    assert execution.input_reuse is not None and execution.input_reuse.values is None
    execution.close()
    assert execution.input_reuse is None
