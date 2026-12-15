"""Optional native kernels; the pure Python/NumPy implementation remains usable."""

import sys
import numpy
from setuptools import Extension, setup


compile_args = ["/O2", "/fp:precise"] if sys.platform == "win32" else [
    "-O3", "-std=c11", "-ffp-contract=off",
]
link_args = []
if sys.platform == "darwin":
    link_args = ["-framework", "Accelerate"]
elif sys.platform != "win32":
    compile_args.append("-pthread")
    link_args.append("-pthread")

setup(ext_modules=[Extension(
    "reddemcee._ckernels", ["src/reddemcee/_ckernels.c"],
    include_dirs=[numpy.get_include()], extra_compile_args=compile_args,
    extra_link_args=link_args, optional=True,
)])
