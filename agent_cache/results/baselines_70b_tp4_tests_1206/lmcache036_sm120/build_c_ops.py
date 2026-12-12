"""Build LMCache 0.3.6's c_ops for sm_120 with torch's extension builder, CPU only (a test: ../README.md).

The same eight sources and the one extra flag as the sdist's setup.py (cuda_extension()), compiled and linked by
torch.utils.cpp_extension against this venv's torch 2.8.0; nothing of the archive is executed.
  <continuum venv python> -I build_c_ops.py <extracted lmcache-0.3.6 dir> <build dir>
Environment: CUDA_HOME (a 12.x toolkit), TORCH_CUDA_ARCH_LIST=12.0, CPATH (Python headers), CUDA_VISIBLE_DEVICES=''.
"""

import os
import sys
import time

from torch.utils import cpp_extension

SOURCES = ["pybind.cpp", "mem_kernels.cu", "cal_cdf.cu", "ac_enc.cu", "ac_dec.cu", "pos_kernels.cu", "mem_alloc.cpp",
           "utils.cpp"]


def main() -> None:
    src, build = sys.argv[1], sys.argv[2]
    os.makedirs(build, exist_ok=True)
    # torch's ATen/cuda headers include cuBLAS, cuSPARSE and cuSOLVER, which this venv ships as nvidia-* wheels
    nvidia = os.path.join(os.path.dirname(os.path.dirname(cpp_extension.__file__)), "..", "nvidia")
    includes = [os.path.realpath(os.path.join(nvidia, lib, "include")) for lib in ("cublas", "cusparse", "cusolver")]
    print("CUDA_HOME:", cpp_extension.CUDA_HOME, "arch flags:", cpp_extension._get_cuda_arch_flags(), flush=True)
    print("extra includes:", includes, flush=True)
    t0 = time.time()
    cpp_extension.load(
        name="c_ops",
        sources=[os.path.join(src, "csrc", s) for s in SOURCES],
        extra_cflags=["-D_GLIBCXX_USE_CXX11_ABI=1"],
        extra_cuda_cflags=["-D_GLIBCXX_USE_CXX11_ABI=1"],
        extra_include_paths=includes,
        build_directory=build,
        is_python_module=False,
        verbose=True,
    )
    print(f"BUILD OK in {time.time() - t0:.0f} s: {os.path.join(build, 'c_ops.so')}", flush=True)


if __name__ == "__main__":
    main()
