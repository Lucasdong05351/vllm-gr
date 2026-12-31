// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
// PrivateUse1 operators for bounded, row-major FP32 ranking keys on Ascend 950.
#include <ATen/ATen.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void launch_rank(void*, void*, void*);
extern "C" void launch_second(void*, void*, void*, void*, void*, void*, int);

namespace {
using at::Tensor;
constexpr int64_t kStride = 6016, kBeam = 128;

void check_tensor(const Tensor& t, at::Device device, at::ScalarType type) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type,
              "unexpected device or dtype");
  TORCH_CHECK(t.layout() == at::kStrided && t.is_contiguous() && !t.is_neg() &&
                  !t.is_conj(),
              "expected a dense, contiguous input");
  TORCH_CHECK(t.storage_offset() == 0 &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0,
              "expected aligned, zero-offset input");
}

void check_keys(const Tensor& keys, int64_t rows) {
  TORCH_CHECK(keys.device().type() == c10::DeviceType::PrivateUse1 &&
                  c10::impl::VirtualGuardImpl(c10::DeviceType::PrivateUse1)
                          .getDevice() == keys.device(),
              "expected current NPU device");
  TORCH_CHECK(
      keys.dim() == 2 && keys.size(0) == rows && keys.size(1) == kStride,
      "unexpected ranking matrix size");
  check_tensor(keys, keys.device(), at::kFloat);
}

Tensor first(const Tensor& keys) {
  check_keys(keys, 1);
  auto ids = at::empty({1, kBeam}, keys.options().dtype(at::kInt));
  auto stream = c10_npu::getCurrentNPUStream();
  c10_npu::NPUCachingAllocator::recordStream(keys.storage().data_ptr(), stream);
  auto raw = stream.stream(false);
  // Keep the owners alive until the host command has launched. The allocator
  // protects the inputs on the consumer stream until the device finishes.
  at_npu::native::OpCommand::RunOpApi(
      "GR950FirstRank",
      [raw, keys, ids]() -> int {
        launch_rank(raw, keys.data_ptr(), ids.data_ptr());
        return 0;
      },
      false);
  return ids;
}

Tensor second(const Tensor& keys, const Tensor& prefixes, const Tensor& offsets,
              const Tensor& values) {
  check_keys(keys, kBeam);
  TORCH_CHECK(
      prefixes.dim() == 2 && prefixes.size(0) == kBeam && prefixes.size(1) == 3,
      "expected prefixes [128, 3]");
  TORCH_CHECK(offsets.dim() == 1 && offsets.numel() == kStride + 1,
              "expected offsets [6017]");
  TORCH_CHECK(values.dim() == 1 && values.numel() > 0 &&
                  values.numel() <= 5939LL * 4723,
              "unexpected candidate array size");
  for (const auto* t : {&prefixes, &offsets, &values})
    check_tensor(*t, keys.device(), at::kInt);
  auto ids = at::empty({kBeam, kBeam}, keys.options().dtype(at::kInt));
  auto stream = c10_npu::getCurrentNPUStream();
  for (const auto* t : {&keys, &prefixes, &offsets, &values})
    c10_npu::NPUCachingAllocator::recordStream(t->storage().data_ptr(), stream);
  auto raw = stream.stream(false);
  auto count = static_cast<int>(values.numel());
  at_npu::native::OpCommand::RunOpApi(
      "GR950SecondRank",
      [raw, keys, prefixes, offsets, values, ids, count]() -> int {
        launch_second(raw, keys.data_ptr(), prefixes.data_ptr(),
                      offsets.data_ptr(), values.data_ptr(), ids.data_ptr(),
                      count);
        return 0;
      },
      false);
  return ids;
}
}  // namespace

TORCH_LIBRARY(gr950_rank, m) {
  m.def("first(Tensor keys) -> Tensor");
  m.def(
      "second(Tensor keys, Tensor prefixes, Tensor offsets, Tensor values) -> "
      "Tensor");
}
TORCH_LIBRARY_IMPL(gr950_rank, PrivateUse1, m) {
  m.impl("first", &first);
  m.impl("second", &second);
}
