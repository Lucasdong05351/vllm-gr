# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qualification and lifetime of the existing first-slot reorder on Ascend 950."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend_native.beam.state import PackedSuffixKV
from vllm_ascend_native.ops.xllm import beam


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_first_slot_option_rejects_non_boolean_values() -> None:
    from vllm_gr.platforms.npu.gr.options import read_execution_options

    options: dict[str, Any] = {}
    config = SimpleNamespace(additional_config={"ascend_gr": options})
    assert not read_execution_options(config)
    for value in (False, True):
        options["enable_first_slot_950"] = value
        assert read_execution_options(config) == options
    for invalid in (None, 0, 1, "false"):
        options["enable_first_slot_950"] = invalid
        with pytest.raises(ValueError, match="enable_first_slot_950 must be a boolean"):
            read_execution_options(config)


def _bank(*, layers: int = 28, batch: int = 1, width: int = 128) -> Any:
    return PackedSuffixKV(
        range(layers), batch, width, 8, 2, 128, device="meta", dtype=torch.bfloat16
    )


def _configure(bank: Any, *, enabled: bool = True, soc: int = 260, **changes: Any) -> None:
    # Only the NPU-specific layout check uses a device double. The real bank
    # and its actual metadata tensors survive every warmup and dispatch.
    tensor = bank.storage
    layout = SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        dtype=tensor.dtype,
        shape=tensor.shape,
        numel=tensor.numel,
        is_contiguous=tensor.is_contiguous,
        storage_offset=tensor.storage_offset,
    )
    vars(layout).update(changes)
    npu = SimpleNamespace(get_soc_version=lambda: soc, current_device=lambda: 0)
    with patch.object(bank, "storage", layout), patch.object(torch, "npu", npu, create=True):
        bank.configure_first_slot_reorder(enable_950=enabled)


@pytest.fixture  # type: ignore[misc]
def launches(monkeypatch: pytest.MonkeyPatch) -> Any:
    envs = SimpleNamespace(VLLM_ENABLE_V1_MULTIPROCESSING=False)
    kernel = Mock()
    native = Mock()
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=envs))
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend_native.ops.triton.first_slot_kv",
        SimpleNamespace(reorder_first_slot=kernel),
    )
    monkeypatch.setattr(beam, "require_ops", lambda *_: native)
    return kernel, native.select_unshared_kv, envs


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_only_exact_opted_in_layout_is_admitted(launches: Any) -> None:
    kernel, _, envs = launches
    for bank, changes in (
        (_bank(), {"enabled": False}),
        (_bank(), {"soc": 999}),
        (_bank(layers=27), {}),
        (_bank(batch=2), {}),
        (_bank(width=64), {}),
        (_bank(), {"dtype": torch.float16}),
        (_bank(), {"is_contiguous": lambda: False}),
        (_bank(), {"storage_offset": lambda: 1}),
        (_bank(), {"device": SimpleNamespace(type="npu", index=1)}),
    ):
        _configure(bank, **changes)
        assert not bank.first_slot_layout and bank.first_slot_950 is None
        beam.warmup_first_slot_reorder(bank)
    envs.VLLM_ENABLE_V1_MULTIPROCESSING = True
    bank = _bank()
    _configure(bank)
    assert not bank.first_slot_layout
    kernel.assert_not_called()
    envs.VLLM_ENABLE_V1_MULTIPROCESSING = False
    for enabled in (False, True):
        a2 = _bank(layers=2, batch=8)
        _configure(a2, enabled=enabled, soc=220)
        assert a2.first_slot_layout and a2.first_slot_950 is None


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reentry_warms_each_real_bank_once_and_counts_only_successes(launches: Any) -> None:
    kernel, native, envs = launches
    parents = torch.zeros((1, 128), dtype=torch.int32, device="meta")
    prefix = torch.ones_like(parents)
    for generation in range(2):
        bank = _bank()
        _configure(bank)
        counts = bank.first_slot_950
        for request in range(2):
            beam.warmup_first_slot_reorder(bank)
            assert bank.first_slot_ready and counts.warmups == 1
            assert counts.reorders == request
            bank.reset()
            beam.reorder_xllm_suffix(bank, parents, prefix, 0)
            assert kernel.call_args.args[0] is bank.storage
        assert counts.reorders == 2 and kernel.call_count == (generation + 1) * 3
    native.assert_not_called()
    beam.reorder_xllm_suffix(bank, parents, prefix, 1)
    beam.reorder_xllm_suffix(bank, parents, prefix.long(), 0)
    envs.VLLM_ENABLE_V1_MULTIPROCESSING = True
    beam.reorder_xllm_suffix(bank, parents, prefix, 0)
    assert native.call_count == 3 and counts.reorders == 2
    envs.VLLM_ENABLE_V1_MULTIPROCESSING = False
    kernel.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        beam.reorder_xllm_suffix(bank, parents, prefix, 0)
    assert native.call_count == 3 and counts.reorders == 2
    fresh = _bank()
    _configure(fresh)
    with pytest.raises(RuntimeError, match="launch failed"):
        beam.warmup_first_slot_reorder(fresh)
    assert not fresh.first_slot_ready and fresh.first_slot_950.warmups == 0


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_950_decode_bank_and_sparse_physical_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run real xLLM and Triton dispatches, replacing only model graph capture."""
    pytest.importorskip("torch_npu")
    from vllm import envs

    from vllm_ascend_native.beam.state import BeamState
    from vllm_ascend_native.graph.manager import AscendGraphManager, GraphSettings
    from vllm_ascend_native.ops.triton import first_slot_kv
    from vllm_ascend_native.runtime.soc import ASCEND_950_SOC

    if not torch.npu.is_available() or torch.npu.get_soc_version() != ASCEND_950_SOC:
        pytest.skip("Requires Ascend 950")
    device = torch.device("npu", torch.npu.current_device())
    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", False)
    settings = GraphSettings(
        max_batch=1,
        batch_sizes=(1,),
        prefill_kv_bound=None,
        steps=2,
        widths=(),
        decode_graphs=True,
        width=128,
        batch=1,
        prefill_buckets=(),
        bsnd_specs="",
        cached_specs=(),
        generation=3,
        offline=True,
        offline_beam=True,
        user_kv=False,
        repeat_prefill_shapes=(),
        user_kv_max_blocks=0,
        prefix_caching=False,
        piecewise_supported=lambda: False,
    )
    cached = torch.zeros(2, 1, 128, 8, 128, dtype=torch.bfloat16, device=device)
    runner = SimpleNamespace(
        device=device,
        kv_cache=SimpleNamespace(caches=dict.fromkeys(range(28), cached)),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=2048),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        ),
        synchronize=lambda: torch.npu.synchronize(device),
    )
    manager: Any = AscendGraphManager(runner, settings, {"enable_first_slot_950": True})
    launch = Mock(wraps=first_slot_kv.reorder_first_slot)
    monkeypatch.setattr(first_slot_kv, "reorder_first_slot", launch)

    def capture(entry: Any, metadata: Any) -> None:
        assert entry.suffix_bank.first_slot_ready
        assert launch.call_args.args[0] is entry.suffix_bank.storage
        assert metadata.suffix_caches is entry.suffix_bank.caches
        entry.graph, entry.output = Mock(), entry.ids

    manager._capture = capture
    previous = BeamState(
        torch.arange(128, dtype=torch.int32, device=device).reshape(1, 128, 1),
        torch.zeros(1, 128, device=device),
        None,
        torch.ones(1, 128, dtype=torch.bool, device=device),
    )
    tokens = torch.arange(128 * 128, dtype=torch.int32).reshape(128, 128)
    valid = torch.zeros_like(tokens, dtype=torch.bool)
    valid[73, :2] = True
    state, parents, prefix = beam.select_xllm_beams(
        previous,
        tokens.to(device),
        (-tokens.float() / 1024).to(device),
        valid.to(device),
        is_last=False,
        track_parents=False,
    )
    assert prefix is not None and state.valid_mask.sum().item() == 2
    # Invalid logical winners still own physical groups in the native reorder.
    ends = prefix.cpu()[0]
    assert ends[-1].item() == 128 and torch.all(ends[1:] >= ends[:-1])
    owners = torch.searchsorted(ends, torch.arange(128, dtype=torch.int32), right=True)
    for generation in range(2):
        manager._capture_decode(1, 128)
        bank = manager.decode_bank(1, 128, 2)
        assert manager.status()["first_slot_950_ready"]
        assert manager.status()["first_slot_950_reorders"] == 0
        raw = bank.storage.view(torch.int16)
        bits = torch.randint(
            0,
            0x7F80,
            raw.shape,
            dtype=torch.int16,
            generator=torch.Generator().manual_seed(73 + generation),
        )
        bits[..., 1, :].zero_()
        expected = bits.index_select(3, owners)
        with monkeypatch.context() as native:
            native.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", True)
            raw.copy_(bits)
            beam.reorder_xllm_suffix(bank, parents, prefix, 0)
            assert torch.equal(raw.cpu(), expected)
        for request in (1, 2):
            assert manager.decode_bank(1, 128, 2) is bank
            bank.reset()
            beam.warmup_first_slot_reorder(bank)
            raw.copy_(bits)
            beam.reorder_xllm_suffix(bank, parents, prefix, 0)
            assert torch.equal(raw.cpu(), expected)
            assert manager.status()["first_slot_950_warmups"] == 1
            assert manager.status()["first_slot_950_reorders"] == request
        assert launch.call_count == 3 * (generation + 1)
        manager.close()
        assert not manager.status()["first_slot_950_ready"]
