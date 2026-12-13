"""Build the §5.2.6 fused CUDA extension (separate build dir; env untouched)."""
import os
import torch
from torch.utils.cpp_extension import load
HERE = os.path.dirname(os.path.abspath(__file__))
mod = load(name="fast_query_cuda",
           sources=[os.path.join(HERE, "fast_query_kernel.cu")],
           extra_cuda_cflags=["-O3"],
           verbose=True)
print("built", mod)
