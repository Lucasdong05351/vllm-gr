# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Optional exact-shape final projection for cold OneRec Prefill on Ascend 950."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from ..runtime.soc import ASCEND_950_SOC

BSND_KEY = ("BSND", 1024, 1)
LAST_ROW_KEY = ("BSND_LAST", 1024, 1)
# o_proj, post_attention_layernorm, gate_up_proj, down_proj, final norm.
_WEIGHT_SHAPES = ((2048, 2048), (2048,), (12288, 2048), (2048, 6144), (2048,))
_active: ContextVar[LastRowCapture | None] = ContextVar("ascend_bsnd_last_row", default=None)


@dataclass(slots=True)
class LastRowCapture:
    """One startup capture. No references to live activations survive a forward."""

    weights: tuple[int, ...]
    attention_calls: int = 0
    attention_ptr: int = 0
    narrowed: bool = False
    matched: bool = True

    @contextmanager
    def activate(self):
        # Warmup and capture must each match independently.
        self.attention_calls = 0
        self.attention_ptr = 0
        self.narrowed = False
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)
            self.matched = self.matched and self.narrowed and self.attention_calls == 28

    def note_attention(self, output):
        self.attention_calls += 1
        self.attention_ptr = output.data_ptr()

    def select(self, args):
        # Require the exact vLLM 0.36 Qwen3 terminal fragment, including live
        # weight identities and the output of the last complete attention.
        if self.attention_calls != 28 or self.narrowed or len(args) != 8:
            return args
        attention, rows, out, post, residual, gate, down, norm = args
        weights = (out, post, gate, down, norm)
        if (
            type(rows) is not int
            or rows != 1024
            or not all(isinstance(t, torch.Tensor) for t in (attention, residual, *weights))
            or attention.shape != (1024, 16, 128)
            or residual.shape != (1024, 2048)
            or attention.dtype != torch.bfloat16
            or residual.dtype != attention.dtype
            or residual.device != attention.device
            or not attention.is_contiguous()
            or not residual.is_contiguous()
            or attention.data_ptr() != self.attention_ptr
            or residual.data_ptr() == self.attention_ptr
            or tuple(w.data_ptr() for w in weights) != self.weights
            or tuple(w.shape for w in weights) != _WEIGHT_SHAPES
            or any(w.device != attention.device or w.dtype != attention.dtype for w in weights)
        ):
            return args
        self.narrowed = True
        return attention[-1:], 1, out, post, residual[-1:], gate, down, norm


def wrap_last_row(runnable, example_inputs, compile_range):
    # Only reuse a dynamic fragment whose original range includes both lengths.
    # No rewriting of vLLM classes or of the graph used by ordinary requests.
    if len(example_inputs) != 8 or not (compile_range.start <= 1 and compile_range.end >= 1024):
        return runnable

    def run(*args):
        active = _active.get()
        return runnable(*(active.select(args) if active is not None else args))

    return run


def plan_last_row(runner):
    config = runner.vllm_config
    if (
        config.cache_config.enable_prefix_caching is not False
        or config.parallel_config.world_size != 1
        or config.model_config.dtype != torch.bfloat16
        or config.model_config.quantization is not None
        or config.lora_config is not None
        or config.speculative_config is not None
        or torch.npu.get_soc_version() != ASCEND_950_SOC
    ):
        return None
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    model = runner.get_model()
    if (
        type(model) is not Qwen3ForCausalLM
        or len(model.model.layers) != 28
        or model.config.hidden_size != 2048
        or getattr(model.model, "aux_hidden_state_layers", ())
    ):
        return None
    last = model.model.layers[-1]
    weights = (
        last.self_attn.o_proj.weight,
        last.post_attention_layernorm.weight,
        last.mlp.gate_up_proj.weight,
        last.mlp.down_proj.weight,
        model.model.norm.weight,
    )
    if tuple(w.shape for w in weights) != _WEIGHT_SHAPES or any(
        w.dtype != torch.bfloat16 or w.device.type != "npu" for w in weights
    ):
        return None
    return LastRowCapture(tuple(w.data_ptr() for w in weights))


def exact_last_row(ids, positions, metadata, logits_indices):
    """Host-only dispatch. A padded request must always use the original graph."""
    return (
        logits_indices == (1023,)
        and ids.shape == positions.shape == (1024,)
        and metadata.query_start_loc == (0, 1024)
        and metadata.seq_lens == (1024,)
        and metadata.slot_mapping is not None
        and metadata.slot_mapping.shape == (1024,)
        and metadata.slot_mapping.dtype == torch.int32
        and metadata.block_table is not None
        and metadata.block_table.ndim == 2
        and metadata.block_table.shape[0] == 1
        and metadata.block_table.shape[1] >= 8
        and metadata.block_table.dtype == torch.int32
    )


def qualify_last_row(full, compact):
    """Both graphs write the same scratch slots. Copy before shared-pool replay."""
    if (
        not compact.last_row.matched
        or not compact.last_row.narrowed
        or compact.last_row.attention_calls != 28
        or not isinstance(compact.output, torch.Tensor)
        or compact.output.shape != (1, 2048)
        or compact.output.dtype != torch.bfloat16
    ):
        return False
    full.graph.replay()
    expected = full.output[-1:].to(device="cpu", copy=True).contiguous()
    compact.graph.replay()
    actual = compact.output.cpu().contiguous()
    return bool(actual.isfinite().all()) and torch.equal(
        expected.view(torch.int16), actual.view(torch.int16)
    )
