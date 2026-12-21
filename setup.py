#!/usr/bin/env python3
"""Setuptools packaging entry point for standalone gFAC (`pip install .` / `pip install -e .`)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext as _build_ext


class GFacBuildExt(_build_ext):
    """Compile vendored C/Fortran libfac + OpenMP C bridge + optional float64 CUDA kernels."""

    def run(self) -> None:
        here = Path(__file__).resolve().parent
        sys.path.insert(0, str(here))
        from gfac.build_ext import build

        cuda_arch = os.environ.get("GFAC_CUDA_ARCH", "sm_70")
        require_cuda = os.environ.get("GFAC_REQUIRE_CUDA", "0") == "1"
        build(cuda_arch=cuda_arch, require_cuda=require_cuda)

        if not self.inplace:
            pkg_src = here / "gfac"
            pkg_dst = Path(self.build_lib) / "gfac"
            pkg_dst.mkdir(parents=True, exist_ok=True)
            for so_file in pkg_src.glob("*.so"):
                shutil.copy2(so_file, pkg_dst / so_file.name)


setup(
    packages=find_packages(include=["gfac", "gfac.*"]),
    # Dummy Extension triggers platform-specific wheel tag & GFacBuildExt
    ext_modules=[Extension("gfac._bridge", sources=["gfac/_bridge.c"])],
    cmdclass={"build_ext": GFacBuildExt},
    include_package_data=True,
)
