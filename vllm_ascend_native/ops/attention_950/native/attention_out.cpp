// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <op_plugin/utils/op_api_common_base.h>
#include <torch/library.h>

#include <cmath>

namespace {
using at::Tensor;

// The graph owns all page indices, suffix caches and the one-based device step.
void write_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                     const Tensor& sk, const Tensor& sv, const Tensor& pages,
                     const Tensor& lens, const Tensor& step, double scale,
                     Tensor out) {
  TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1,
              "NPU required");
  TORCH_CHECK(
      q.dim() == 3 && q.size(0) == 128 && q.size(1) == 16 && q.size(2) == 128,
      "Unexpected query geometry");
  TORCH_CHECK(out.sizes() == q.sizes() && out.storage_offset() == 0,
              "Expected a fresh output");
  TORCH_CHECK(k.dim() == 4 && k.size(0) > 0 && k.size(1) == 128 &&
                  k.size(2) == 8 && k.size(3) == 128 && k.sizes() == v.sizes(),
              "Unexpected shared cache");
  TORCH_CHECK(sk.dim() == 4 && sk.size(0) == 128 && sk.size(1) == 8 &&
                  sk.size(2) == 2 && sk.size(3) == 128 &&
                  sk.sizes() == sv.sizes(),
              "Unexpected suffix cache");
  TORCH_CHECK(pages.dim() == 2 && pages.size(0) == 1 && pages.size(1) >= 8 &&
                  lens.dim() == 1 && lens.numel() == 1 && step.dim() == 1 &&
                  step.numel() == 1 && std::isfinite(scale),
              "Unexpected metadata");
  for (const auto* x : {&q, &k, &v, &sk, &sv, &pages, &lens, &step}) {
    TORCH_CHECK(x->device() == q.device() && x->is_contiguous(),
                "Unexpected device or stride");
    TORCH_CHECK(!x->is_alias_of(out), "Output aliases an input");
  }
  for (const auto* x : {&q, &k, &v, &sk, &sv}) {
    TORCH_CHECK(x->scalar_type() == at::kBFloat16, "Expected BF16");
  }
  for (const auto* x : {&pages, &lens, &step}) {
    TORCH_CHECK(x->scalar_type() == at::kInt, "Expected int32");
  }
  TORCH_CHECK(out.device() == q.device() && out.is_contiguous() &&
                  out.scalar_type() == at::kBFloat16,
              "Unexpected output layout");
  at::assert_no_internal_overlap(out);
  const c10::optional<Tensor> no_suffix_table = c10::nullopt;
  const c10::optional<Tensor> shared_table = pages;
  EXEC_NPU_CMD_EXT(aclnnXAttention, q, k, v, sk, sv, no_suffix_table, lens,
                   step, shared_table, scale, out);
}
}  // namespace

TORCH_LIBRARY(vllm_ascend_950, m) {
  m.def(
      "decode_out(Tensor query, Tensor k, Tensor v, Tensor sk, Tensor sv, "
      "Tensor pages, Tensor lens, Tensor step, float scale, Tensor(a!) out) -> "
      "()");
}
TORCH_LIBRARY_IMPL(vllm_ascend_950, PrivateUse1, m) {
  m.impl("decode_out", &write_attention);
}

extern "C" int gr950_api_check() {
  return (GetOpApiFuncAddr("aclnnXAttentionGetWorkspaceSize") != nullptr ? 1
                                                                         : 0) |
         (GetOpApiFuncAddr("aclnnXAttention") != nullptr ? 2 : 0);
}
