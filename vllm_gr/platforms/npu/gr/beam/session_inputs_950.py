# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""One entry of immutable, post-fence OneRec Beam metadata for offline Ascend 950."""

from __future__ import annotations

import struct
import sys
from threading import get_ident
from weakref import ref

import torch

from vllm_ascend_native.runtime.soc import ASCEND_950_SOC


def _ready(graph):
    if graph is None or not graph.captured:
        return False
    entry = graph.prefill.get(("BSND", 1024, 1))
    return entry is not None and entry.ready and graph.decode_bank(1, 128, 2) is not None


class SessionInputs950:
    """No request tokens, pages, KV storage, output objects or table leases."""

    @classmethod
    def create(cls, owner):
        from vllm import envs

        from vllm_ascend_native.ops.xllm.loader import custom_ops
        from vllm_gr.constraints.versioned_table import INITIAL_CONSTRAINT_VERSION

        from .constraints import AscendConstraintBackend

        runner = owner.runner
        config = runner.vllm_config
        tables = owner.constraint_backend
        if (
            envs.VLLM_ENABLE_V1_MULTIPROCESSING
            or runner.beam_execution is not owner
            or not owner.stage_lm_head
            or not _ready(runner.graph_manager)
            or runner.device.type != "npu"
            or runner.device.index != torch.npu.current_device()
            or torch.npu.get_soc_version() != ASCEND_950_SOC
            or config.parallel_config.world_size != 1
            or config.cache_config.enable_prefix_caching is not False
            or config.model_config.dtype != torch.bfloat16
            or config.model_config.quantization is not None
            or config.model_config.enforce_eager
            or config.lora_config is not None
            or config.speculative_config is not None
            or tables is None
            or tables.version != INITIAL_CONSTRAINT_VERSION
        ):
            return None
        backend = tables.current
        if (
            type(backend) is not AscendConstraintBackend
            or backend.info.table_metadata.trie_count != 1
            or backend.stage_vocab is None
            or backend._op is None
            or backend._op is not getattr(custom_ops(), "rec_constrained_topk", None)
        ):
            return None
        return cls(runner, backend, tables.version)

    def __init__(self, runner, backend, version):
        self.backend = ref(backend)
        self.native = backend._op
        self.version = version
        self.graph = ref(runner.graph_manager)
        self.thread = get_ident()
        self.device = runner.device
        self.stream = None
        self.expected = None
        self.values = None
        self.counts = dict(fills=0, hits=0, fallbacks=0, published=0)

    def begin(self, owner, metadata, view):
        # Consume the entry now. Only successful retirement may publish it again.
        values, self.values = self.values, None
        self.expected = None
        params = metadata.beam_params
        output = metadata.output_options
        backend = owner._active_backend
        runner = owner.runner
        graph = runner.graph_manager
        if (
            get_ident() != self.thread
            or runner.device != self.device
            or runner.vllm_config.cache_config.enable_prefix_caching is not False
            or graph is not self.graph()
            or not _ready(graph)
            or backend is None
            or backend is not self.backend()
            or backend._op is not self.native
            or owner._active_version != self.version
            or owner.trie_ids != (0,)
            or metadata.user_kv_plan is not None
            or view.kind != "prefill"
            or view.num_prompt_tokens_by_request != (1024,)
            or params.max_tokens != 3
            or params.beam_width != 128
            or params.dynamic_beam_widths not in (None, (128, 128, 128))
            or params.per_parent_beam_widths not in (None, (128, 128, 128))
            or view.candidate_top_k != 128
            or output.num_return_sequences != 128
            or not output.include_cumulative_logprob
            or output.include_parent_beam_indices
            or struct.pack("!d", params.temperature) != bytes(8)
            or torch.npu.current_device() != self.device.index
        ):
            self.counts["fallbacks"] += 1
            return False
        current = torch.npu.current_stream(self.device)
        if self.stream is None:
            self.stream = current
        elif self.stream != current:
            self.counts["fallbacks"] += 1
            return False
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
        self.values = None
        graph = owner.runner.graph_manager
        if (
            expected is None
            or owner._terminal_pending is None
            or owner._failed
            or owner._rejected_stage is not None
            or sys.exc_info()[0] is not None
            or graph is None
            or graph is not self.graph()
            or expected
            != (
                graph.replays["BSND"],
                graph.replays["decode"],
                graph.misses,
                graph.decode_fallbacks,
            )
        ):
            return None
        return owner._temperatures, owner._prefix_lens, owner._decode_positions

    def publish(self, values):
        if values is not None:
            self.values = values
            self.counts["published"] += 1
