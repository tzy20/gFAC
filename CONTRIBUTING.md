# Contributing to gFAC

Thank you for your interest in contributing to **gFAC**!

## Core Engineering & Physics Principles

1. **Strict IEEE-754 `float64` Precision**:
   - Never pass `--use_fast_math` to `nvcc`.
   - Any new GPU kernel or algorithmic optimization must demonstrate table-level numerical parity against the double-precision reference implementation across all active channels (and document any solver-level difference such as RK45 vs. LSODE continuum integration).
2. **Thermodynamic Closure**:
   - Every transition and collisional channel in `MultiIonPackage` must reference canonical `global_level_id` states and pass `multi.verify_thermodynamic_closure(tol_ev=1e-13)` with zero cycle residual.
3. **Deterministic Execution**:
   - Results must be invariant across OpenMP thread counts (`omp_threads=1` vs `omp_threads=N`) and across repeated GPU runs (eigenvector dominant-component positive gauge, canonical key sorting).
4. **Automatic Fallback Safety**:
   - When an uncommon upstream FAC option is active and not yet covered by a specialized GPU kernel, `gFAC` must automatically fall back to the exact OpenMP CPU path rather than silently returning approximate results.

## Building & Running Tests

```bash
# CPU + Host C Math Build & Unit Tests (< 5s incremental)
python -m gfac.build_ext
pytest tests/

# Full CUDA Build (requires CUDA toolkit >= 11.8, e.g. sm_70 / sm_80 / sm_90)
GFAC_CUDA_ARCH=sm_80 python -m gfac.build_ext --require-cuda
```

## Opening Issues & Pull Requests

- **Bug Reports**: Include a minimal self-contained Python script (`GFacSession(...)`), element/charge state, GPU model, CUDA/PyTorch versions, and observed vs. expected output.
- **Pull Requests**: Keep commits focused, ensure `gcc -Wall` and `nvcc` emit zero compiler warnings on `gfac/` C/CUDA files, and verify `pytest tests/` passes.
