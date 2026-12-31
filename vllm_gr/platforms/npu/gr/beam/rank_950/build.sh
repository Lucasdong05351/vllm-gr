#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -eo pipefail
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
cd "$(dirname "$(readlink -f "$0")")"
mkdir -p build/tmp
export TMPDIR="$PWD/build/tmp" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
PKG=$(python3 -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parents[1])')
ABI=$(python3 -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
PY_INCLUDE=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
for name in rank second; do
    bisheng -O2 --npu-arch=dav-3510 -fPIC -shared "$name.asc" -o "build/gr950_$name.so" \
      -L"$ASCEND_HOME_PATH/lib64" -lascendcl
done
g++ -std=c++20 -O1 -g0 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
 -DCURRENT_VERSION=V2R14 binding.cpp -o build/gr950_binding.so \
 -I"$PKG"/torch/include -I"$PKG"/torch/include/torch/csrc/api/include \
 -I"$PKG"/torch_npu/include -I"$PKG"/torch_npu/include/third_party/acl/inc \
 -I"$ASCEND_HOME_PATH"/include -I"$PY_INCLUDE" \
 -L"$PKG"/torch_npu/lib -L"$PKG"/torch/lib -Lbuild -Wl,-rpath,\$ORIGIN \
 -Wl,-rpath,"$PKG/torch_npu/lib:$PKG/torch/lib" -l:gr950_rank.so -l:gr950_second.so \
 -ltorch_npu -ltorch_cpu -lc10 -ltorch
sha256sum -- binding.cpp build.sh rank.asc second.asc build/gr950_*.so
python3 -Bu - <<'PY'
import torch, torch_npu
assert not torch.npu.is_initialized()
torch.ops.load_library('./build/gr950_binding.so')
for op in ('first', 'second'):
    print(getattr(torch.ops.gr950_rank, op).default._schema)
    assert torch._C._dispatch_has_kernel_for_dispatch_key('gr950_rank::' + op, 'PrivateUse1')
assert not torch.npu.is_initialized()
print('registration_ok')
PY
