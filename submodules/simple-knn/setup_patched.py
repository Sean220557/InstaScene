#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

# Set CUDA architecture
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

# Patch BuildExtension to skip CUDA version check
class BuildExtensionPatched(BuildExtension):
    def build_extensions(self):
        # Skip CUDA version check by monkey-patching
        import torch.utils.cpp_extension as cpp_ext
        original_check = cpp_ext._check_cuda_version
        def dummy_check(*args, **kwargs):
            print("Skipping CUDA version check...")
            pass
        cpp_ext._check_cuda_version = dummy_check
        
        try:
            super().build_extensions()
        finally:
            # Restore original function
            cpp_ext._check_cuda_version = original_check

cxx_compiler_flags = []

if os.name == 'nt':
    cxx_compiler_flags.append("/wd4624")

setup(
    name="simple_knn",
    ext_modules=[
        CUDAExtension(
            name="simple_knn._C",
            sources=[
            "spatial.cu", 
            "simple_knn.cu",
            "ext.cpp"],
            extra_compile_args={"nvcc": [], "cxx": cxx_compiler_flags})
        ],
    cmdclass={
        'build_ext': BuildExtensionPatched
    }
)


