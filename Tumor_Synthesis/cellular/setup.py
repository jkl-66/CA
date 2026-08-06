import glob
import os
import runpy
import warnings
from typing import List, Optional

import torch
from setuptools import find_packages, setup
from torch.utils.cpp_extension import CUDA_HOME, CppExtension, CUDAExtension, BuildExtension

import sys

extra_compile_args = {"cxx": []}
define_macros = []

# Windows MSVC 用 /std:c++17, Linux GCC/Clang 用 -std=c++17
if sys.platform == "win32":
    extra_compile_args["cxx"].append("/std:c++17")
else:
    extra_compile_args["cxx"].append("-std=c++17")

CUDA_HOME = os.environ.get("CUDA_PATH", '/usr/local/cuda')

force_cuda = os.getenv("FORCE_CUDA", "0") == "1"
if (torch.cuda.is_available() and CUDA_HOME is not None) or force_cuda:
    extension = CUDAExtension
    # sources += source_cuda
    define_macros += [("WITH_CUDA", None)]
    nvcc_args = [
        "-DCUDA_HAS_FP16=1",
        "-D__CUDA_NO_HALF_OPERATORS__",
        "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__",
        "-allow-unsupported-compiler",
    ]
    nvcc_flags_env = os.getenv("NVCC_FLAGS", "")
    if nvcc_flags_env != "":
        nvcc_args.extend(nvcc_flags_env.split(" "))

    # It's better if pytorch can do this by default ..
    CC = os.environ.get("CC", None)
    if CC is not None:
        CC_arg = "-ccbin={}".format(CC)
        if CC_arg not in nvcc_args:
            if any(arg.startswith("-ccbin") for arg in nvcc_args):
                raise ValueError("Inconsistent ccbins")
            nvcc_args.append(CC_arg)

    extra_compile_args["nvcc"] = nvcc_args
else:
    print('Cuda is not available!')

    
this_dir = os.path.dirname(os.path.abspath(__file__))
extensions_dir = os.path.join(this_dir, "csrc")

ext_modules = [
    extension('Cellular._C', [
        os.path.join(extensions_dir, 'ext.cpp'),
        os.path.join(extensions_dir, 'cellular.cu'),
    ],
    include_dirs=[extensions_dir],
    define_macros=define_macros,
    extra_compile_args=extra_compile_args
    ),
    extension('Cellular._interaction', [
        os.path.join(extensions_dir, 'ext_interaction.cpp'),
        os.path.join(extensions_dir, 'interaction.cu'),
        os.path.join(extensions_dir, 'interaction_kernel.cu'),
    ],
    include_dirs=[extensions_dir],
    define_macros=define_macros,
    extra_compile_args=extra_compile_args
    ),
]

INSTALL_REQUIREMENTS = ['numpy', 'torch', ]

setup(
    name='Cellular',
    description='Cellular',
    license='MIT License',
    version='0.1',
    install_requires=INSTALL_REQUIREMENTS,
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExtension}
)