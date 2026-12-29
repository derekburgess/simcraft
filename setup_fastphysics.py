"""Build the compiled hot-physics extension:  python setup_fastphysics.py build_ext --inplace"""
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy
import sys
import os
import sysconfig

# Cython's prange also builds as a serial loop without OpenMP.
compiler = os.environ.get("CC") or sysconfig.get_config_var("CC") or ""
omp = ["-fopenmp"] if sys.platform.startswith("linux") and "gcc" in compiler else []

setup(
    name="simcraft-fastphysics",
    ext_modules=cythonize(
        [Extension("sim.fastphysics", ["sim/fastphysics.pyx"], extra_compile_args=omp, extra_link_args=omp)],
        compiler_directives={"language_level": "3"},
    ),
    include_dirs=[numpy.get_include()],
)
