# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Contracts for optional compact ranking and aligned decode selection on Ascend 950."""

from __future__ import annotations

from dataclasses import replace
from os import getpid
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.npu import require_npu
from vllm_ascend_native.runtime.soc import ASCEND_950_SOC
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.platforms.npu.gr.beam.constraints import (
    AscendConstraintBackend,
    _build_constraint_stage_vocab,
)
from vllm_gr.platforms.npu.gr.beam.rank_950 import rank_ops
from vllm_gr.platforms.npu.gr.beam.selector_950 import Selector950, _snapshot
from vllm_gr.platforms.npu.gr.beam.unit_score_950 import UnitScore950


class _Tokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [int(token) for token in tokens]


def _table() -> Any:
    # Non-identity global IDs and a 129-way row exercise remapping, heap
    # replacement and padding without requiring a particular tokenizer artifact.
    triples = [[str(i + 1), str(6200 + i % 4723), str(11100 + i % 3518)] for i in range(5939)]
    triples.extend(["1", str(6200 + i), "11100"] for i in range(1, 129))
    return ConstraintTableArtifactCompiler(
        _Tokenizer(), 16384, tokenizer_digest="sha256:" + "a" * 64
    ).compile_catalog(triples)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_rank_catalog_checks_actual_compact_csr() -> None:
    table = _table()
    vocab = _build_constraint_stage_vocab(table, torch.tensor)
    assert vocab is not None
    backend = SimpleNamespace(
        info=SimpleNamespace(table_metadata=table.metadata),
        _root_tables=((),),
        _rank_temperature=torch.ones(1),
        stage_vocab=vocab,
    )
    cpu = torch.device("cpu")
    assert rank_ops._check_catalog(backend, vocab, cpu) is None
    assert rank_ops.RankPlan.prepare(backend, "rank12") == (None, "device")
    first, offsets, values = vocab.trie_tables[0][:3]
    assert offsets[1].item() == 129
    first[0] = 1
    assert rank_ops._check_catalog(backend, vocab, cpu) == "non_dense_first"
    first[0] = 0
    offsets[1] = -1
    assert rank_ops._check_catalog(backend, vocab, cpu) == "offsets"
    offsets[1] = 129
    values[0] = values[1]
    assert rank_ops._check_catalog(backend, vocab, cpu) == "local_id_order"
    values[0] = -1
    assert rank_ops._check_catalog(backend, vocab, cpu) == "local_id_range"


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_rank_plan_rejects_other_shapes_and_owners(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: None), raising=False)
    backend = SimpleNamespace(stage_vocab=object(), _rank_temperature=torch.ones(1), _op=Mock())
    plan = rank_ops.RankPlan(
        backend.stage_vocab,
        backend._rank_temperature,
        backend._op,
        torch.device("cpu"),
        (Mock(), Mock()),
        (0, 1),
        getpid(),
        get_ident(),
    )
    logits = torch.empty(1, 6016, dtype=torch.bfloat16)
    metadata = ConstraintMetadata(torch.zeros(1, 3, dtype=torch.int32), torch.ones(1), 0, 128)
    assert plan.accepts(backend, logits, metadata, 0)
    plan.ops[0].side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        plan.select(logits.float(), metadata.prefix_token_ids, 0)
    backend._op.assert_not_called()
    assert plan.calls == [0, 0]
    assert not plan.accepts(backend, logits, metadata, 1)
    assert not plan.accepts(backend, logits.float(), metadata, 0)
    assert not plan.accepts(backend, logits[:, :-1], metadata, 0)
    assert not plan.accepts(backend, logits, replace(metadata, top_k=127), 0)
    assert not plan.accepts(backend, logits, replace(metadata, current_step=2), 0)
    assert not replace(plan, owner=-1).accepts(backend, logits, metadata, 0)
    backend.stage_vocab = object()
    assert not plan.accepts(backend, logits, metadata, 0)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_rank_unsupported_hardware_and_missing_library_keep_native(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_ascend_native.ops.xllm import loader

    device = SimpleNamespace(type="npu", index=0)
    runtime = SimpleNamespace(current_device=lambda: 0, get_soc_version=lambda: -1)
    monkeypatch.setattr(torch, "npu", runtime, raising=False)
    vocab = SimpleNamespace(stage_token_ids=(SimpleNamespace(device=device),))
    binding = SimpleNamespace(rec_constrained_topk=Mock())
    monkeypatch.setattr(loader, "custom_ops", lambda: binding)
    missing = Mock(return_value=None)
    monkeypatch.setattr(rank_ops, "load_ops", missing)
    backend = SimpleNamespace(stage_vocab=vocab, _op=binding.rec_constrained_topk)
    assert rank_ops.RankPlan.prepare(backend, "rank12") == (None, "device")
    missing.assert_not_called()
    runtime.get_soc_version = lambda: ASCEND_950_SOC
    assert rank_ops.RankPlan.prepare(backend, "rank12") == (None, "binding_unavailable")
    missing.assert_called_once_with()
    assert backend._op is binding.rec_constrained_topk


def _unit_fixture(backend: Any, scoring: Any, device: torch.device) -> tuple[Any, Any, Any]:
    graph = object()
    reuse = SimpleNamespace(
        device=device,
        graph=lambda: graph,
        backend=lambda: backend,
        native=backend._op,
        version=1,
    )
    execution = Mock(
        runner=SimpleNamespace(graph_manager=graph, device=device),
        _session_inputs_950=reuse,
        _active_backend=backend,
        _active_version=1,
        trie_ids=(0,),
        _temperatures=torch.zeros(1, device=device),
        session=SimpleNamespace(session_id="one"),
        owner_generation=1,
        request_ids=("one",),
    )
    plan = UnitScore950(execution, reuse, backend, scoring, verify=True)
    execution._unit_score_950 = plan
    stage = SimpleNamespace(
        session_id="one",
        request_ids=execution.request_ids,
        owner_generation=1,
        stage_index=0,
        dispatch_id=0,
        decode_step=None,
        is_last_stage=False,
        kind="prefill",
        user_kv_plan=None,
        batch_size=1,
        num_prompt_tokens_by_request=(1024,),
        output_width=128,
        candidate_top_k=128,
        input_width=1,
        num_execution_rows=1,
        output_options=SimpleNamespace(num_return_sequences=128),
        beam_params=SimpleNamespace(
            temperature=0.0,
            beam_width=128,
            max_tokens=3,
            dynamic_beam_widths=None,
            per_parent_beam_widths=None,
        ),
    )
    return execution, plan, stage


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unit_score_stale_ticket_and_changed_temperature_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: None), raising=False)
    scoring = SimpleNamespace(torch=torch, score_compact_candidates=Mock())
    ids = torch.arange(5939)
    backend = SimpleNamespace(_op=Mock(), stage_vocab=SimpleNamespace(stage_token_ids=(ids,)))
    execution, plan, stage = _unit_fixture(backend, scoring, torch.device("cpu"))
    old = plan.bind(execution, stage, stage)
    current = plan.bind(execution, stage, stage)
    assert old is not None and current is not None
    # A later bind invalidates the first ticket even for the same temperature storage.
    metadata = ConstraintMetadata(
        torch.zeros(1, 3, dtype=torch.int32), execution._temperatures, 0, 128
    )
    args = (
        torch.empty(1, 5939),
        torch.zeros(1, 128, dtype=torch.int32),
        torch.ones(1, 128, dtype=torch.bool),
        ids,
    )
    assert old(backend, metadata, *args) is scoring.score_compact_candidates.return_value
    changed = replace(metadata, temperatures=metadata.temperatures.clone())
    assert current(backend, changed, *args) is scoring.score_compact_candidates.return_value
    assert scoring.score_compact_candidates.call_count == 2
    stage.beam_params.temperature = 0.5
    assert plan.bind(execution, stage, stage) is None
    assert plan.hits == {"calls": [0, 0, 0], "checks": [0, 0, 0], "fallbacks": 3}
    with pytest.raises(RuntimeError, match="owner changed"):
        plan.assert_owner(Mock())


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_selector_rejects_missing_plans_and_requires_physical_prefixes() -> None:
    runner = SimpleNamespace(device=SimpleNamespace(type="npu"), graph_manager=SimpleNamespace())
    execution = SimpleNamespace(runner=runner, _session_inputs_950=None)
    runner.beam_execution = execution
    assert Selector950.create(execution, Mock(), verify=False) is None
    decision = SimpleNamespace(state=SimpleNamespace(parent_history=None), group_prefix_sums=None)
    with pytest.raises(RuntimeError, match="group prefix"):
        _snapshot(decision, 1, torch.device("cpu"), torch)
    decision.group_prefix_sums = torch.zeros(1, 128, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="group prefix"):
        _snapshot(decision, 2, torch.device("cpu"), torch)


def _device() -> torch.device:
    require_npu()
    if torch.npu.get_soc_version() != ASCEND_950_SOC:
        pytest.skip("Ascend 950 required")
    return torch.device("npu", torch.npu.current_device())


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_rank_and_score_match_native_for_all_three_stages() -> None:
    device = _device()
    from vllm_gr.platforms.npu.gr.beam import catalog_scoring

    if not Path(rank_ops.__file__).with_name("build").joinpath("gr950_binding.so").is_file():
        pytest.skip("Optional Ascend 950 ranking library has not been built")
    backend = AscendConstraintBackend(
        _table(), device=device, max_top_k=128, max_rows=128, dtype=torch.bfloat16
    )
    try:
        backend.prepare_stage_vocab(True)
        execution, plan, stage = _unit_fixture(backend, catalog_scoring, device)
        cases = []
        for step, width in enumerate(rank_ops.COUNTS):
            rows = 1 if step == 0 else 128
            prefixes = torch.zeros(rows, 3, dtype=torch.int32)
            if step:
                prefixes[:, 0] = torch.arange(rows) + 1
                prefixes[-1, 0] = -1
            if step == 2:
                prefixes[:, 1] = torch.arange(rows) + 6200
            metadata = ConstraintMetadata(prefixes.to(device), execution._temperatures, step, 128)
            # Dense ties, a winner in the scalar tail and a higher padded suffix.
            logits = torch.arange(6016).remainder(17).repeat(rows, 1).bfloat16()
            logits[:, width - 1] = 32
            logits[:, width:] = 64
            logits = logits.to(device)
            roots = (0,) * rows
            cases.append(
                (logits, metadata, roots, backend.select_for_rows(logits, metadata, roots))
            )
        assert backend.configure_rank_only("rank12") is None
        with pytest.raises(RuntimeError, match="already active"):
            backend.configure_rank_only("rank12")
        for step, (logits, metadata, roots, expected) in enumerate(cases):
            stage.dispatch_id = stage.stage_index = step
            stage.decode_step = step - 1 if step else None
            stage.kind = "decode" if step else "prefill"
            stage.is_last_stage = step == 2
            stage.num_execution_rows = stage.input_width = logits.shape[0]
            scorer = plan.bind(execution, stage, stage)
            assert scorer is not None
            actual = backend.select_for_rows(logits, metadata, roots, unit_scorer=scorer)
            assert torch.equal(actual.valid_mask.cpu(), expected.valid_mask.cpu())
            assert torch.equal(actual.token_ids.cpu(), expected.token_ids.cpu())
            assert torch.equal(
                actual.logprobs.cpu().view(torch.int32), expected.logprobs.cpu().view(torch.int32)
            )
        assert plan.hits == {"calls": [1, 1, 1], "checks": [1, 1, 1], "fallbacks": 0}
        assert backend._rank_plan is not None
        assert backend._rank_plan.calls == [1, 1]
        assert backend.configure_rank_only(None) is None
        assert backend._rank_plan is None
    finally:
        backend.close()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_selector_keeps_group_mapping_and_rejects_invalid_parents() -> None:
    device = _device()
    from vllm_ascend_native.beam.state import BeamState
    from vllm_ascend_native.ops.xllm.beam import select_xllm_beams
    from vllm_gr.platforms.npu.gr.beam import beam_select950

    tokens = torch.arange(128, dtype=torch.int32).repeat(128, 1).to(device)
    scores = -(tokens % 13).float()
    mask = tokens % 5 != 0
    scores[:, 1] = torch.nan
    scores[:, 2] = torch.inf
    previous = BeamState(
        tokens[:1].unsqueeze(-1),
        torch.zeros(1, 128, device=device),
        None,
        mask[:1],
    )
    for step in (1, 2):
        args = previous, tokens, scores, mask
        expected = select_xllm_beams(*args, is_last=step == 2, track_parents=False)
        actual = beam_select950.select(*args, is_last=step == 2)
        before = _snapshot(expected, step, device, torch)
        after = _snapshot(actual, step, device, torch)
        assert all(torch.equal(before[name], after[name]) for name in before)
        previous = actual.state

    parents = tokens[:1].clone()
    parents[0, :2] = torch.tensor([-1, 128], dtype=torch.int32, device=device)
    valid, clean, sequences = beam_select950.finish(
        mask[:1], parents, torch.zeros(1, 128, device=device), previous.sequences, 3
    )
    assert not valid[0, :2].any()
    assert torch.isneginf(clean[0, :2]).all()
    assert not sequences[0, :2].any()
