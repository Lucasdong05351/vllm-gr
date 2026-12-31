# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Fixed two-step selector for a single offline OneRec request on Ascend 950."""

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton

from vllm_ascend_native.beam.state import BeamState
from vllm_ascend_native.ops.xllm.beam import BeamDecision
from vllm_ascend_native.ops.xllm.loader import require_ops

W = 128


@triton.jit
def _filtered_scores(Logprobs, Mask, Candidates, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(Logprobs + pos).to(tl.int32, bitcast=True)
    finite = (bits & 0x7F800000) != 0x7F800000
    valid = (tl.load(Mask + pos) != 0) & finite
    tl.store(Candidates + pos, tl.where(valid, bits, -8388608).to(tl.float32, bitcast=True))


@triton.jit
def _clean_by_beam(
    PreviousMask,
    Parents,
    Scores,
    Sequences,
    Valid,
    Clean,
    Tokens,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A lane owns one beam. Range-check the parent before any indirect read.
    beam = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    parent = tl.load(Parents + beam).to(tl.int32)
    bits = tl.load(Scores + beam).to(tl.int32, bitcast=True)
    in_bounds = (parent >= 0) & (parent < 128)
    safe = tl.where(in_bounds, parent, 0)
    prior = tl.load(PreviousMask + safe).to(tl.int32)
    finite = (bits & 0x7F800000) != 0x7F800000
    keep = in_bounds & (prior != 0) & finite
    for j in tl.static_range(STEPS):
        pos = beam * STEPS + j
        token = tl.load(Sequences + pos)
        tl.store(Tokens + pos, tl.where(keep, token, 0))
    tl.store(Valid + beam, keep)
    tl.store(Clean + beam, tl.where(keep, bits, -8388608).to(tl.float32, bitcast=True))


def compatible(previous, token_ids, logprobs, valid_mask, is_last, track_parents, mask_candidates):
    seq = previous.sequences
    return (
        type(is_last) is bool
        and track_parents is False
        and mask_candidates is True
        and seq.shape == (1, W, 2 if is_last else 1)
        and previous.scores.shape == previous.valid_mask.shape == (1, W)
        and token_ids.shape == logprobs.shape == valid_mask.shape == (W, W)
        and seq.dtype == token_ids.dtype == torch.int32
        and previous.scores.dtype == logprobs.dtype == torch.float32
        and previous.valid_mask.dtype == valid_mask.dtype == torch.bool
        and seq.device.type == "npu"
        and seq.device
        == previous.scores.device
        == previous.valid_mask.device
        == token_ids.device
        == logprobs.device
        == valid_mask.device
        and previous.valid_mask.is_contiguous()
        and valid_mask.is_contiguous()
        and logprobs.is_contiguous()
    )


def prepare(logprobs, mask):
    result = torch.empty_like(logprobs)
    _filtered_scores[(64,)](logprobs, mask, result, 256)
    return result


def finish(previous_mask, parents, scores, sequences, steps):
    if (
        steps not in (2, 3)
        or scores.shape != (1, W)
        or parents.shape != scores.shape
        or previous_mask.shape != scores.shape
        or sequences.shape != (1, W, steps)
        or previous_mask.dtype != torch.bool
        or scores.dtype != torch.float32
        or sequences.dtype != torch.int32
        or parents.dtype != torch.int32
        or previous_mask.device != scores.device
        or scores.device != parents.device
        or sequences.device != scores.device
        or not all(t.is_contiguous() for t in (parents, scores, sequences, previous_mask))
    ):
        raise ValueError("unexpected native selector layout")
    valid = torch.empty_like(previous_mask)
    clean = torch.empty_like(scores)
    tokens = torch.empty_like(sequences)
    _clean_by_beam[(4,)](previous_mask, parents, scores, sequences, valid, clean, tokens, steps, 32)
    return valid, clean, tokens


def select(
    previous, token_ids, logprobs, valid_mask, *, is_last, track_parents=False, mask_candidates=True
):
    if not compatible(
        previous, token_ids, logprobs, valid_mask, is_last, track_parents, mask_candidates
    ):
        raise ValueError("unverified selector inputs")
    step = previous.sequences.shape[-1]
    candidates = prepare(logprobs, valid_mask)
    sequence = F.pad(previous.sequences, (0, 1)).contiguous()
    args = previous.scores.reshape(-1, 1), token_ids.contiguous(), candidates, sequence, step, W
    if is_last:
        op = require_ops("beam_search_rec_final_select")
        _, parents, scores, sequences = op.beam_search_rec_final_select(*args)
        prefix = None
    else:
        op = require_ops("beam_search_group")
        _, parents, scores, prefix, sequences = op.beam_search_group(*args)
        prefix = prefix.reshape(1, W).to(torch.int32)
    # For batch=1 all offsets are zero. Keep physical outputs even when a logical beam is invalid.
    parents = parents.reshape(1, W).to(torch.int32)
    valid, clean, tokens = finish(
        previous.valid_mask, parents, scores.reshape(1, W), sequences, step + 1
    )
    return BeamDecision(BeamState(tokens, clean, None, valid), parents, prefix)
