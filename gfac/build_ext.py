#!/usr/bin/env python3
"""Standalone native extension builder for gFAC (zero external FAC/pfac/BLAS dependency).

Builds up to four shared modules inside `gfac/gfac/`:
  1. `_fac<ext_suffix>`              (vendored GPLv3 C + Fortran libfac foundation)
  2. `_bridge<ext_suffix>`           (zero-ASCII OpenMP C bridge linked via $ORIGIN to `_fac`)
  3. `_radial_host_test<ext_suffix>` (host C math unit tests for `_radial_math.h`)
  4. `_radial_cuda<ext_suffix>`      (strict IEEE-754 float64 CUDA kernels when `nvcc` is present)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig
from typing import Sequence


NO_OPT_FORTRAN = {
    ("coul", "d1mach.f"),
    ("coul", "clogam.f"),
    ("coul", "f11.f"),
    ("coul", "coulcc.f"),
    ("lapack", "dlamch.f"),
}

FORTRAN_SUBDIRS = (
    "blas",
    "lapack",
    "coul",
    "ode",
    "toms",
    "mpfun",
    "minpack",
    "quadpack",
    "ionis",
    "modqed",
)


def find_csrc_root(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if (p / "faclib" / "structure.h").is_file():
            return p
        raise FileNotFoundError(f"Cannot find faclib/structure.h under {p}")
    here = Path(__file__).resolve().parent
    csrc = here.parent / "csrc"
    if (csrc / "faclib" / "structure.h").is_file():
        return csrc
    raise FileNotFoundError(f"Cannot locate vendored csrc/ directory next to {here}")


def find_nvcc(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit if Path(explicit).is_file() else shutil.which(explicit)
    env_nvcc = os.environ.get("NVCC")
    if env_nvcc and Path(env_nvcc).is_file():
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in (
        "/data/app/cuda/cuda-12.4/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
    ):
        if Path(cand).is_file():
            return cand
    return None


def _probe_flag(compiler: str, flag: str, lang_ext: str = ".f") -> bool:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src = td_p / f"probe{lang_ext}"
        obj = td_p / "probe.o"
        if lang_ext == ".f":
            src.write_text("      SUBROUTINE GFAC_PROBE()\n      RETURN\n      END\n", encoding="utf-8")
        else:
            src.write_text("int gfac_probe(void) { return 0; }\n", encoding="utf-8")
        res = subprocess.run(
            [compiler, flag, "-c", str(src), "-o", str(obj)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return res.returncode == 0


def _compile_one(cmd: Sequence[str], src: Path, obj: Path, dep_mtime: float) -> bool:
    if obj.is_file() and obj.stat().st_mtime >= max(src.stat().st_mtime, dep_mtime):
        return False
    obj.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(list(cmd), check=True)
    return True


def build_vendored_fac(
    csrc_root: Path | None = None,
    cc: str = "gcc",
    fc: str = "gfortran",
    jobs: int = 0,
    force: bool = False,
) -> Path:
    here = Path(__file__).resolve().parent
    csrc = find_csrc_root(str(csrc_root) if csrc_root else None)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    fac_so_name = f"_fac{ext_suffix}"
    out_so = here / fac_so_name
    py_inc = sysconfig.get_path("include")

    tag = hashlib.sha1(f"{py_inc}|{cc}|{fc}|O3_gnu2_bsym".encode("utf-8")).hexdigest()[:10]
    cache_dir = here.parent / "_build_cache" / f"objs_{tag}"
    if force and cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    fc_extra: list[str] = []
    if _probe_flag(fc, "-std=legacy", ".f"):
        fc_extra.append("-std=legacy")
    if _probe_flag(fc, "-fallow-argument-mismatch", ".f"):
        fc_extra.append("-fallow-argument-mismatch")

    tls_flags = ["-mtls-dialect=gnu2"] if _probe_flag(cc, "-mtls-dialect=gnu2", ".c") else []
    fflags_opt = ["-O3", "-fPIC", "-fopenmp", "-pthread", *tls_flags, "-w", f"-I{csrc / 'modqed'}", f"-J{cache_dir}"] + fc_extra
    fflags_no = ["-O0", "-fPIC", "-fopenmp", "-pthread", *tls_flags, "-w", f"-I{csrc / 'modqed'}", f"-J{cache_dir}"] + fc_extra
    cflags = [
        "-O3",
        "-fPIC",
        "-fopenmp",
        "-pthread",
        *tls_flags,
        f"-I{py_inc}",
        f"-I{csrc}",
        f"-I{csrc / 'faclib'}",
        "-w",
    ]

    # Collect header mtime so header edits invalidate cached C objects
    hdr_mtime = max(
        (p.stat().st_mtime for p in (csrc / "faclib").glob("*.h")),
        default=0.0,
    )
    sysdef_p = csrc / "sysdef.h"
    if sysdef_p.is_file():
        hdr_mtime = max(hdr_mtime, sysdef_p.stat().st_mtime)

    tasks: list[tuple[list[str], Path, Path, float]] = []
    all_objs: list[Path] = []

    # 1. Fortran libraries
    for sub in FORTRAN_SUBDIRS:
        for src in sorted((csrc / sub).glob("*.f")):
            obj = cache_dir / sub / f"{src.stem}.o"
            flags = fflags_no if (sub, src.name) in NO_OPT_FORTRAN else fflags_opt
            cmd = [fc, *flags, "-c", str(src), "-o", str(obj)]
            tasks.append((cmd, src, obj, 0.0))
            all_objs.append(obj)

    # 2. faclib/f2c.f90 + faclib/*.c
    f2c_src = csrc / "faclib" / "f2c.f90"
    if f2c_src.is_file():
        f2c_obj = cache_dir / "faclib" / "f2c.o"
        cmd = [fc, "-O3", "-fPIC", "-fopenmp", "-pthread", *tls_flags, f"-J{cache_dir}", "-c", str(f2c_src), "-o", str(f2c_obj)]
        tasks.append((cmd, f2c_src, f2c_obj, 0.0))
        all_objs.append(f2c_obj)

    for src in sorted((csrc / "faclib").glob("*.c")):
        obj = cache_dir / "faclib" / f"{src.stem}.o"
        cmd = [cc, *cflags, "-c", str(src), "-o", str(obj)]
        tasks.append((cmd, src, obj, hdr_mtime))
        all_objs.append(obj)

    # 3. python/fac.c -> PyInit__fac
    fac_py_src = csrc / "python" / "fac.c"
    fac_py_obj = cache_dir / "python" / "fac.o"
    tasks.append(([cc, *cflags, "-c", str(fac_py_src), "-o", str(fac_py_obj)], fac_py_src, fac_py_obj, hdr_mtime))
    all_objs.append(fac_py_obj)

    n_workers = jobs if jobs > 0 else min(16, max(1, (os.cpu_count() or 4)))
    rebuilt = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_compile_one, cmd, src, obj, dep) for (cmd, src, obj, dep) in tasks]
        for fut in as_completed(futs):
            if fut.result():
                rebuilt += 1

    latest_obj_mtime = max(o.stat().st_mtime for o in all_objs)
    if force or rebuilt > 0 or (not out_so.is_file()) or out_so.stat().st_mtime < latest_obj_mtime:
        link_cmd = [
            fc,
            "-shared",
            "-fPIC",
            "-fopenmp",
            "-pthread",
            "-Wl,-Bsymbolic",
            f"-Wl,-soname,{fac_so_name}",
            *[str(o) for o in all_objs],
            "-o",
            str(out_so),
            "-lm",
        ]
        print(f"[gfac/build_ext] Linking {out_so.name} ({len(all_objs)} objects, {rebuilt} compiled)...", flush=True)
        subprocess.run(link_cmd, check=True)
        print(f"[gfac/build_ext] Built {out_so} ({out_so.stat().st_size} bytes)", flush=True)
    else:
        print(f"[gfac/build_ext] Up-to-date: {out_so}", flush=True)
    return out_so


def build_bridge(
    fac_so: Path,
    csrc_root: Path | None = None,
    cc: str = "gcc",
) -> Path:
    here = Path(__file__).resolve().parent
    src = here / "_bridge.c"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = here / f"_bridge{ext_suffix}"
    csrc = find_csrc_root(str(csrc_root) if csrc_root else None)
    py_inc = sysconfig.get_path("include")

    cmd = [
        cc,
        "-O3",
        "-fopenmp",
        "-fPIC",
        "-shared",
        f"-I{py_inc}",
        f"-I{here}",
        f"-I{csrc}",
        f"-I{csrc / 'faclib'}",
        "-Wall",
        "-Wno-unused-function",
        "-Wno-unused-variable",
        str(src),
        str(fac_so),
        "-Wl,-rpath,$ORIGIN",
        "-o",
        str(out),
        "-lm",
    ]
    print("[gfac/build_ext]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"[gfac/build_ext] Built {out} ({out.stat().st_size} bytes)", flush=True)
    return out


def build_host_test(cc: str = "gcc") -> Path:
    here = Path(__file__).resolve().parent
    src = here / "_radial_host_test.c"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = here / f"_radial_host_test{ext_suffix}"
    py_inc = sysconfig.get_path("include")

    cmd = [
        cc,
        "-O3",
        "-fPIC",
        "-shared",
        f"-I{py_inc}",
        f"-I{here}",
        "-Wall",
        "-Wno-unused-function",
        "-Wno-unused-variable",
        str(src),
        "-o",
        str(out),
        "-lm",
    ]
    print("[gfac/build_ext]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"[gfac/build_ext] Built {out} ({out.stat().st_size} bytes)", flush=True)
    return out


def build_cuda(
    nvcc: str | None = None,
    cuda_arch: str = "sm_70",
    require_cuda: bool = False,
    force: bool = False,
) -> Path | None:
    here = Path(__file__).resolve().parent
    src = here / "_radial_cuda.cu"
    if not src.is_file():
        if require_cuda:
            raise FileNotFoundError(f"Missing CUDA source: {src}")
        return None

    nvcc_bin = find_nvcc(nvcc)
    if not nvcc_bin:
        if require_cuda:
            raise FileNotFoundError("nvcc not found (load cuda module or pass --nvcc)")
        print("[gfac/build_ext] nvcc not found — skipping _radial_cuda (CPU/fallback mode).", flush=True)
        return None

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = here / f"_radial_cuda{ext_suffix}"
    hdr = here / "_radial_math.h"
    src_mtime = max(src.stat().st_mtime, hdr.stat().st_mtime if hdr.is_file() else 0.0)
    if not force and out.is_file() and out.stat().st_mtime >= src_mtime:
        print(f"[gfac/build_ext] Up-to-date: {out}", flush=True)
        return out
    py_inc = sysconfig.get_path("include")

    # Strict IEEE-754 float64: NEVER pass --use_fast_math
    cmd = [
        nvcc_bin,
        "-O3",
        f"-arch={cuda_arch}",
        "-Xcompiler",
        "-fPIC,-Wall,-Wno-unused-function,-Wno-unused-variable",
        "-shared",
        f"-I{py_inc}",
        f"-I{here}",
        str(src),
        "-o",
        str(out),
    ]
    print("[gfac/build_ext]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"[gfac/build_ext] Built {out} ({out.stat().st_size} bytes)", flush=True)
    return out


def build(
    csrc_root: Path | None = None,
    cc: str = "gcc",
    fc: str = "gfortran",
    nvcc: str | None = None,
    cuda_arch: str = "sm_70",
    require_cuda: bool = False,
    jobs: int = 0,
    force: bool = False,
) -> Path:
    fac_so = build_vendored_fac(csrc_root=csrc_root, cc=cc, fc=fc, jobs=jobs, force=force)
    bridge_out = build_bridge(fac_so=fac_so, csrc_root=csrc_root, cc=cc)
    if (Path(__file__).resolve().parent / "_radial_host_test.c").is_file():
        build_host_test(cc=cc)
    build_cuda(nvcc=nvcc, cuda_arch=cuda_arch, require_cuda=require_cuda, force=force)
    return bridge_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile standalone gFAC C, Fortran, and CUDA extensions.")
    ap.add_argument("--csrc-root", default=None, help="Path to vendored csrc/ tree")
    ap.add_argument("--cc", default=os.environ.get("CC", "gcc"), help="C compiler (default: gcc)")
    ap.add_argument("--fc", default=os.environ.get("FC", "gfortran"), help="Fortran compiler (default: gfortran)")
    ap.add_argument("--nvcc", default=None, help="Path to nvcc compiler (auto-detected if omitted)")
    ap.add_argument("--cuda-arch", default=os.environ.get("GFAC_CUDA_ARCH", "sm_70"), help="CUDA SM architecture (default: sm_70)")
    ap.add_argument("--require-cuda", action="store_true", help="Fail if nvcc is unavailable")
    ap.add_argument("-j", "--jobs", type=int, default=0, help="Parallel compile workers (0 = auto)")
    ap.add_argument("--force", action="store_true", help="Force full recompile of vendored csrc/")
    args = ap.parse_args()
    build(
        csrc_root=Path(args.csrc_root) if args.csrc_root else None,
        cc=args.cc,
        fc=args.fc,
        nvcc=args.nvcc,
        cuda_arch=args.cuda_arch,
        require_cuda=args.require_cuda,
        jobs=args.jobs,
        force=args.force,
    )


if __name__ == "__main__":
    main()
