# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Capture a private XAttention output binding on one idle Ascend 950 runner."""

from __future__ import annotations

import ctypes
import hashlib
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import get_ident
from typing import Any
from weakref import ReferenceType, ref

import torch

from ...runtime.soc import ASCEND_950_SOC
from ..xllm.loader import require_ops

SHAPE = (1, 128)
STORAGE = (2, 28, 1, 128, 8, 2, 128)
_LIBRARY = Path(__file__).resolve().parent / "native" / "attention_out.so"


@lru_cache(maxsize=1)
def _operator():
    """Load only the installed binding, before any capture or KV writes."""
    ops = require_ops("cache_unshared_kv", "x_attention")
    lib = ctypes.CDLL(str(_LIBRARY))
    lib.gr950_api_check.restype = ctypes.c_int
    lib.gr950_api_check.argtypes = []
    if lib.gr950_api_check() != 3:
        raise RuntimeError("Missing XAttention operator API")
    torch.ops.load_library(str(_LIBRARY))
    op = torch.ops.vllm_ascend_950.decode_out.default
    if not torch._C._dispatch_has_kernel_for_dispatch_key(
        "vllm_ascend_950::decode_out", "PrivateUse1"
    ):
        raise RuntimeError("Missing XAttention output kernel")
    return ops, op, hashlib.sha256(_LIBRARY.read_bytes()).hexdigest()


def _eligible(execution, manager):
    npu = getattr(torch, "npu", None)
    if not (
        manager is not None
        and manager.captured
        and manager.settings.offline
        and not manager.settings.user_kv
        and manager.pool is not None
        and manager.capture_stream is not None
        and manager.steps == 2
        and manager.piecewise is None
        and SHAPE in manager.decode
        and npu is not None
        and npu.is_initialized()
        and npu.device_count() == 1
        and npu.get_soc_version() == ASCEND_950_SOC
    ):
        return False

    from vllm import envs
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    cfg = execution.runner.vllm_config
    model = execution.runner.get_model()
    entry = manager.decode[SHAPE]
    return (
        not envs.VLLM_ENABLE_V1_MULTIPROCESSING
        and manager.runner is execution.runner
        and cfg.cache_config.enable_prefix_caching is False
        and cfg.parallel_config.world_size == 1
        and cfg.model_config.quantization is None
        and cfg.model_config.dtype == torch.bfloat16
        and not cfg.model_config.enforce_eager
        and getattr(cfg, "lora_config", None) is None
        and getattr(cfg, "speculative_config", None) is None
        and getattr(cfg, "kv_transfer_config", None) is None
        and execution.constraint_backend is not None
        and type(model) is Qwen3ForCausalLM
        and len(model.model.layers) == 28
        and model.config.hidden_size == 2048
        and entry.ready
        and entry.suffix_bank.storage.shape == STORAGE
        and entry.output.shape == (128, 2048)
        and entry.output.dtype == torch.bfloat16
        and entry.output.device.type == "npu"
        and entry.output.device.index == npu.current_device()
    )


def _write(ops, out_op, impl, layer, query, key, value, kv_cache, meta, output):
    import torch_npu

    sk, sv = meta.suffix_caches[layer.layer_name]
    slots, step = meta.beam_slots, meta.step_tensor
    pages, lens = meta.block_table, meta.prefix_lens
    if not (
        meta.decode_step == 0
        and slots is not None
        and step is not None
        and query.shape == output.shape == (128, 16, 128)
        and key.shape == value.shape == (128, 8, 128)
        and kv_cache.ndim == 5
        and kv_cache.shape[0] == 2
        and kv_cache.shape[1] > 0
        and kv_cache.shape[2:] == (128, 8, 128)
        and sk.shape == sv.shape == (1, 128, 8, 2, 128)
        and slots.shape == step.shape == lens.shape == (1,)
        and pages.ndim == 2
        and pages.shape[0] == 1
        and pages.shape[1] >= 8
    ):
        raise RuntimeError("Unsupported XAttention capture geometry")

    data = (query, key, value, kv_cache, sk, sv)
    indexes = (slots, step, pages, lens)
    if not (
        output.device.type == "npu"
        and output.is_contiguous()
        and output.storage_offset() == 0
        and all(t.dtype == torch.bfloat16 for t in (*data, output))
        and all(t.dtype == torch.int32 and t.is_contiguous() for t in indexes)
        and all(
            t.device == output.device and not torch._C._is_alias_of(t, output)
            for t in (*data, *indexes)
        )
        and all(t.is_contiguous() for t in (kv_cache, sk, sv))
        and torch_npu.get_npu_format(output) == 2
    ):
        raise RuntimeError("Unsupported XAttention output layout or alias")

    # Keep the native KV append and the one-based device step in the same stream.
    ops.cache_unshared_kv(sk, sv, key.contiguous(), value.contiguous(), slots, step)
    out_op(
        query.contiguous(),
        kv_cache[0],
        kv_cache[1],
        sk.view(128, 8, 2, 128),
        sv.view(128, 8, 2, 128),
        pages,
        lens,
        step,
        float(impl.scale),
        output,
    )
    return output


def _discard(manager, entry):
    # close() must retain all graph-owned storage when synchronization fails.
    manager._direct_950_failed = entry
    manager.runner.synchronize()
    if entry.graph is not None:
        entry.graph.reset()
    manager._direct_950_failed = None


def _capture(manager, original, binding):
    ops, out_op, digest = binding
    owner = get_ident()
    layers = []
    before = torch.npu.memory_allocated()

    def write(impl, layer, query, key, value, kv_cache, meta, output):
        entry = manager.decode[SHAPE]
        if get_ident() != owner or entry is original or meta is not entry.metadata:
            raise RuntimeError("Unexpected direct capture owner")
        result = _write(ops, out_op, impl, layer, query, key, value, kv_cache, meta, output)
        # The manager creates the graph only after warming up the model.
        if entry.graph is not None:
            layers.append(layer.layer_name)
        return result

    try:
        with torch.inference_mode():
            manager._capture_decode(*SHAPE, direct_writer=write)
        entry = manager.decode[SHAPE]
        if not (
            entry is not original
            and entry.ready
            and entry.graph is not original.graph
            and entry.output.shape == (128, 2048)
            and entry.output.dtype == torch.bfloat16
            and entry.suffix_bank.storage.shape == STORAGE
            and entry.suffix_bank.storage.data_ptr() != original.suffix_bank.storage.data_ptr()
            and len(layers) == 28
            and set(layers) == set(entry.suffix_bank.caches)
        ):
            raise RuntimeError("Incomplete direct XAttention graph")
        return entry, dict(
            layers=len(layers), sha256=digest, extra_bytes=torch.npu.memory_allocated() - before
        )
    except BaseException:
        failed = manager.decode.get(SHAPE)
        if failed is not None and failed is not original:
            _discard(manager, failed)
        raise
    finally:
        manager.decode[SHAPE] = original


def matches_request(execution, backend, meta, view):
    # A partial final page can have the same page count as the target.
    return (
        meta is not None
        and meta.decode_step == 0
        and meta.stage_index == 1
        and not meta.is_last_stage
        and meta.user_kv_plan is None
        and meta.beam_params.max_tokens == 3
        and meta.beam_params.beam_width == 128
        and meta.output_options.num_return_sequences == 128
        and view.batch_size == 1
        and view.num_prompt_tokens_by_request == (1024,)
        and view.input_width == view.output_width == view.candidate_top_k == 128
        and execution._active_backend is not None
        and execution._active_backend is backend
        and execution.trie_ids == (0,)
        and execution.runner.vllm_config.cache_config.enable_prefix_caching is False
    )


@dataclass
class DirectGraph:
    original: Any
    entry: Any
    details: dict
    backend: ReferenceType
    owner: int
    pid: int
    captures: int = 1
    fallbacks: int = 0

    def select(self, manager, execution, metadata, view):
        """Choose the suffix bank before its reset and keep it for both steps."""
        if (
            self.owner != get_ident()
            or self.pid != os.getpid()
            or manager._direct_950_active is not self
            or execution.runner.graph_manager is not manager
        ):
            raise RuntimeError("Direct graph owner changed")
        ok = matches_request(execution, self.backend(), metadata, view)
        if not ok:
            self.fallbacks += 1
        manager.decode[SHAPE] = self.entry if ok else self.original


@contextmanager
def direct_950(execution, *, allow_capture=True):
    """Enable direct writes only on a drained runner with a local operator."""
    execution.assert_drained()
    manager = execution.runner.graph_manager
    if getattr(manager, "_direct_950_active", None) is not None:
        raise RuntimeError("Direct graph already active")
    if getattr(manager, "_direct_950_failed", None) is not None:
        raise RuntimeError("Failed direct graph still bound, close the engine")
    if not _LIBRARY.is_file() or not _eligible(execution, manager):
        yield None
        return
    original = manager.decode[SHAPE]
    cached = getattr(manager, "_direct_950_cache", None)
    backend = execution.constraint_backend.current
    if cached is None:
        if not allow_capture:
            yield None
            return
        try:
            binding = _operator()
        except (ImportError, OSError, RuntimeError, AttributeError):
            # Before capture there are no partial KV updates or pending graph tasks.
            yield None
            return
        execution.runner.synchronize()
        entry, details = _capture(manager, original, binding)
        cached = DirectGraph(original, entry, details, ref(backend), get_ident(), os.getpid())
        manager._direct_950_cache = cached
    else:
        if (
            cached.original is not original
            or cached.backend() is not backend
            or cached.owner != get_ident()
            or cached.pid != os.getpid()
        ):
            yield None
            return
        execution.runner.synchronize()
        cached.captures = cached.fallbacks = 0
    manager.decode[SHAPE] = cached.entry
    manager._direct_950_active = cached
    success = False
    try:
        yield cached
        execution.assert_drained()
        execution.runner.synchronize()
        success = True
    finally:
        if getattr(manager, "_direct_950_active", None) is cached:
            manager._direct_950_active = None
            manager.decode[SHAPE] = original
            if not success:
                manager._direct_950_cache = None
                _discard(manager, cached.entry)
