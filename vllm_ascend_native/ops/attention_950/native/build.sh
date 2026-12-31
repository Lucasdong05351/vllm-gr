#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# Build with the same CANN, Torch and torch-npu installation as the worker.
set -euo pipefail
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
cd "$(dirname "$(readlink -f "$0")")"
export PYTHONDONTWRITEBYTECODE=1
torch_dir=$(python3 -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent)')
npu_dir=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch_npu").origin).resolve().parent)')
abi=$(python3 -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
py_include=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
tmp=$(mktemp -d ./build.XXXXXXXX)
trap 'rm -f "$tmp/attention_out.so"; rmdir "$tmp"' EXIT
"${CXX:-g++}" -DCURRENT_VERSION=V2R14 -std=c++20 -O0 -g0 -fPIC -shared \
    -D_GLIBCXX_USE_CXX11_ABI="$abi" attention_out.cpp -o "$tmp/attention_out.so" \
    -I"$torch_dir/include" -I"$torch_dir/include/torch/csrc/api/include" \
    -I"$npu_dir/include" -I"$npu_dir/include/third_party/op-plugin" \
    -I"$npu_dir/include/third_party/acl/inc" -I"$ASCEND_HOME_PATH/include" -I"$py_include" \
    -L"$npu_dir/lib" -L"$torch_dir/lib" -Wl,-rpath,"$npu_dir/lib:$torch_dir/lib" \
    -ltorch_npu -ltorch_cpu -lc10 -ltorch

python3 - "$tmp/attention_out.so" <<'PY'
import ctypes
import sys

import torch
import torch_npu

path = sys.argv[1]
torch.ops.load_library(path)
assert torch._C._dispatch_has_kernel_for_dispatch_key("vllm_ascend_950::decode_out", "PrivateUse1")
op = torch.ops.vllm_ascend_950.decode_out.default
assert "Tensor(a!) out" in str(op._schema) and not op._schema.returns
lib = ctypes.CDLL(path)
lib.gr950_api_check.argtypes = []
lib.gr950_api_check.restype = ctypes.c_int
assert lib.gr950_api_check() == 3 and not torch.npu.is_initialized()
print(op._schema)
PY
mv "$tmp/attention_out.so" attention_out.so
sha256sum attention_out.so
