# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""One worker-local entry for immutable Beam inputs after terminal completion."""

from __future__ import annotations

import os
import struct
import sys
from threading import get_ident
from weakref import ref

import torch

from vllm_ascend_native.runtime.soc import ASCEND_950_SOC
from vllm_gr.constraints.versioned_table import INITIAL_CONSTRAINT_VERSION


def _supported(runner):
    # This construction context is gone by the first Prefill.
    from vllm import envs

    from vllm_gr.v1.engine.core_client import building_gr_inproc_core

    config = runner.vllm_config
    model = config.model_config
    return (
        building_gr_inproc_core()
        and not envs.VLLM_ENABLE_V1_MULTIPROCESSING
        and runner.device.type == "npu"
        and torch.npu.get_soc_version() == ASCEND_950_SOC
        and config.parallel_config.world_size == 1
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and not model.enforce_eager
        and config.lora_config is None
        and config.speculative_config is None
        and getattr(config, "kv_transfer_config", None) is None
    )


def _matches(metadata, view):
    params = metadata.beam_params
    output = metadata.output_options
    return (
        metadata.user_kv_plan is None
        and view.kind == "prefill"
        and view.num_prompt_tokens_by_request == (1024,)
        and params.max_tokens == 3
        and params.beam_width == view.candidate_top_k == 128
        and params.dynamic_beam_widths in (None, (128, 128, 128))
        and params.per_parent_beam_widths in (None, (128, 128, 128))
        and output.num_return_sequences == 128
        and output.include_cumulative_logprob
        and not output.include_parent_beam_indices
        and struct.pack("!d", params.temperature) == bytes(8)  # Positive zero only.
    )


class BeamInputReuse:
    """Never retain request IDs, tokens, page mappings, KV, or table leases."""

    def __init__(self, owner):
        runner = owner.runner
        self.counts = dict(fills=0, hits=0, fallbacks=0, published=0)
        self.pid = os.getpid()
        self.device = runner.device
        self.backend = None
        tables = owner.constraint_backend
        if owner.stage_lm_head and tables is not None and _supported(runner):
            from .constraints import AscendConstraintBackend

            backend = tables.current
            if (
                type(backend) is AscendConstraintBackend
                and backend.stage_vocab is not None
                and backend.info.table_metadata.trie_count == 1
            ):
                self.backend = ref(backend)
        self.invalidate()

    def invalidate(self):
        self.graph = self.thread = self.stream = None
        self.expected = self.values = None

    def _eligible(self, owner, metadata, view):
        runner = owner.runner
        graph = runner.graph_manager
        if (
            self.backend is None
            or os.getpid() != self.pid
            or runner.beam_execution is not owner
            or owner._active_version != INITIAL_CONSTRAINT_VERSION
            or owner._active_backend is None
            or owner._active_backend is not self.backend()
            or owner.trie_ids != (0,)
            or graph is None
            or not graph.captured
            or not graph.settings.offline
            or graph.settings.user_kv
            or runner.vllm_config.cache_config.enable_prefix_caching is not False
            or not _matches(metadata, view)
            or runner.device != self.device
            or torch.npu.current_device() != self.device.index
        ):
            return False
        entry = graph.prefill.get(("BSND", 1024, 1))
        if entry is None or not entry.ready or graph.decode_bank(1, 128, 2) is None:
            return False
        stream = torch.npu.current_stream(self.device)
        if self.graph is None:
            self.graph, self.thread, self.stream = ref(graph), get_ident(), stream
        return graph is self.graph() and self.thread == get_ident() and self.stream == stream

    def begin(self, owner, metadata, view):
        # Take the entry out of circulation even on a miss or a failed request.
        values, self.values = self.values, None
        self.expected = None
        if not self._eligible(owner, metadata, view):
            self.counts["fallbacks"] += 1
            return False
        graph = owner.runner.graph_manager
        self.expected = (
            graph.replays["BSND"] + 1,
            graph.replays["decode"] + 2,
            graph.misses,
            graph.decode_fallbacks,
        )
        if values is None:
            self.counts["fills"] += 1
            return False
        owner._temperatures, owner._prefix_lens, owner._decode_positions = values
        self.counts["hits"] += 1
        return True

    def after_fence(self, owner):
        expected, self.expected = self.expected, None
        graph = owner.runner.graph_manager
        if (
            expected is not None
            and owner._terminal_pending is not None
            and not owner._failed
            and owner._rejected_stage is None
            and sys.exc_info()[0] is None
            and graph is not None
            and self.graph is not None
            and graph is self.graph()
            and expected
            == (
                graph.replays["BSND"],
                graph.replays["decode"],
                graph.misses,
                graph.decode_fallbacks,
            )
        ):
            return owner._temperatures, owner._prefix_lens, owner._decode_positions
        return None

    def publish(self, values):
        if values is not None:
            self.values = values
            self.counts["published"] += 1
