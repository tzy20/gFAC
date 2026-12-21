# gFAC — GPU-Native, Zero-ASCII, Thermodynamically Closed Relativistic Atomic Data Engine

[![CI](https://github.com/tzy20/gFAC/actions/workflows/ci.yml/badge.svg)](https://github.com/tzy20/gFAC/actions/workflows/ci.yml)
[![License: GPL v3+](https://img.shields.io/badge/License-GPLv3%2B-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Precision: IEEE-754 float64](https://img.shields.io/badge/precision-IEEE--754%20float64-success.svg)](#accuracy--benchmarks-on-nvidia-tesla-v100)

**gFAC** (`import gfac`) is a standalone, GPU-accelerated relativistic atomic structure, radiative transition, and distorted-wave collisional data engine for astrophysics, high-energy-density physics (HEDP), X-ray free-electron laser (XFEL) plasma modeling, and non-LTE collisional-radiative simulations.

It retains the battle-tested relativistic Dirac–Fock–Slater central potential, configuration parser, and Racah–Wigner angular recoupling foundation of Ming Feng Gu's [**Flexible Atomic Code (FAC)**](https://github.com/flexible-atomic-code/fac) (vendored directly in [`csrc/`](csrc/) with zero external `pfac` or system BLAS/LAPACK dependency), while replacing its legacy CPU bottlenecks, `float32` binary intermediate caches, and multi-file ASCII output pipeline with **strict IEEE-754 `float64` CUDA radial & PyTorch GPU tensor kernels** and a **single-file, thermodynamically closed `.npz` data model**.

---

## Why gFAC?

| Legacy FAC (`sfac` / `pfac`) Pain Point | gFAC Architecture |
|---|---|
| **1970s single-threaded `DSPEV` packed eigensolver** for configuration-interaction blocks | Zero-copy Hamiltonian export to GPU **`torch.linalg.eigh` (`cuSOLVER` divide-and-conquer)** with deterministic gauge-sign fixing |
| **Non-deterministic level ordering across OpenMP runs** (`#pragma omp` lock contention on shared level array, plus `float32`/`float64` mixed `GetYk`/`BreitSYK` cache races) | Deterministic symmetry-ordered writeback and pure `float64` radial potential tables — **0-ULP bit-identical** across any OpenMP thread count |
| **$O(N^4)$ level-pair mixing loops** in `TransitionTable`, `RRTable`, `AITable`, `CETable`, and `CITable` | Exploits strict linearity of multipole & spline operators in the unmixed CSF basis to execute **$O(N^3)$ batched GPU matrix contractions** $\mathbf{C}_f^T \mathbf{Z}_g \mathbf{C}_i$ (**991×** faster on `Au49+` E1 transitions) |
| **CPU distorted-wave & continuum Dirac radial bottlenecks** (~97% of `CETable` and ~91% of `AITable` runtime) | Native **IEEE-754 `float64` CUDA kernels** (no `--use_fast_math`) for continuum Dirac (`Numerov` + adaptive `RK45` Milne phase/amplitude), distorted-wave Slater integrals (with homogeneous $1/r^{k+1}$ outer-tail factorization), spherical-Bessel bound-free multipoles, and 5-tuple deduplicated relativistic `BreitNW` Auger integrals |
| **6 fragmented 5-digit ASCII text tables + `float32` `.b` truncation + offline `.mw` text files** | Pure **`float64` in-memory tensors** across all 6 tables (`LEV`, `TR`, `RR/PI`, `AI`, `CE`, `CI`), GPU-vectorized **`autograd`-differentiable Maxwellian rate folding** $\Upsilon(T_e)$, and lossless single-file `.npz` serialization |
| **Broken thermodynamic cycles across multi-charge-state decks** (separate orbital potentials produce two incompatible energies for the same residual ion, violating Saha–Boltzmann detailed balance) | **`MultiIonPackage`** assigns a single canonical energy ladder and global integer level IDs across all charge states, with built-in cycle-closure verification ($\max |\oint \Delta E| < 10^{-13}\text{ eV}$) |
| **Global all-or-nothing `SetUTA(1)`** and error-prone `PlasmaScreen` $\text{\AA}^{-3}$ density units | First-class **Pure UTA**, **Same-Ion Hybrid `DLA + UTA`** (low-$n$ fine-structure levels on GPU + high-$n$ relativistic configuration averages in one ion), and **`PlasmaScreen` / IPD** with unambiguous CGS `ne_cm3=` input |

---

## Installation

### Requirements
- **OS**: Linux (`x86_64` / `aarch64`)
- **Compilers**: `gcc` and `gfortran` (with OpenMP support); optional `nvcc` (CUDA Toolkit ≥ 11.8 / 12.x) for GPU radial kernels (automatically falls back to OpenMP CPU radial solvers when `nvcc` or a CUDA GPU is absent)
- **Python**: `>= 3.10` with `numpy >= 1.22` and `torch >= 2.0`

**No external FAC, `pfac`, OpenBLAS, or LAPACK installation is required** — all 326 C and Fortran mathematical and atomic physics sources are self-contained inside `csrc/` and linked with `-Wl,-Bsymbolic` symbol isolation.

### Build & Install

```bash
git clone https://github.com/tzy20/gFAC.git
cd gFAC

# Standard editable install (auto-detects nvcc if CUDA is loaded)
pip install -e .

# Or explicitly compile C/Fortran + CUDA extensions in place (e.g. sm_70 for V100, sm_80 for A100, sm_90 for H100)
GFAC_CUDA_ARCH=sm_70 python -m gfac.build_ext --jobs 8 --require-cuda

# Run host math & standalone isolation unit tests
pytest -v
```

---

## Quickstart

### 1. Full 6-Table Detailed Level Accounting (DLA) + GPU Maxwell Folding

```python
import numpy as np
from gfac import GFacSession, MultiIonPackage

sess = GFacSession(atom="Au", device="cuda", omp_threads=4)
sess.closed("1s", "2s", "2p")

# Cu-like Au50+ and Ni-like Au51+ configurations
sess.config("cu_4", "3s2 3p6 3d10 4s1", "3s2 3p6 3d10 4p1", "3s2 3p6 3d10 4d1", "3s2 3p6 3d10 4f1")
sess.config("cu_ai", "3s2 3p5 3d10 4s2", "3s2 3p5 3d10 4s1 4p1")
sess.config("ni_g", "3s2 3p6 3d10")
sess.config("ni_34", "3s2 3p6 3d9 4s1", "3s2 3p6 3d9 4p1", "3s2 3p6 3d9 4f1")

sess.optimize_radial(["cu_4"], config_energy=True)

g50 = ["cu_4", "cu_ai"]
g51 = ["ni_g", "ni_34"]
te_grid_ev = np.geomspace(10.0, 10000.0, 64)

lev50, _, _ = sess.solve_structure(g50)
lev51, _, _ = sess.solve_structure(g51)

tr50, _ = sess.compute_transitions(lev50, low_groups=g50, up_groups=g50, multipole=-1)
rr, _   = sess.compute_rr(lev50, lev51, bound_groups=g50, free_groups=g51)
ai, _   = sess.compute_ai(lev50, lev51, bound_groups=g50, free_groups=g51)
ce, _   = sess.compute_ce(lev50, low_groups=g50, up_groups=g50, te_grid_ev=te_grid_ev)
ci, _   = sess.compute_ci(lev50, lev51, bound_groups=g50, free_groups=g51, te_grid_ev=te_grid_ev)

pkg = MultiIonPackage.from_ions(
    [sess.build_ion_package(lev50, transitions={-1: tr50}), sess.build_ion_package(lev51)],
    rr_tables=[rr],
    ai_tables=[ai],
    ce_tables=[ce],
    ci_tables=[ci],
)

# Verify exact thermodynamic cycle closure (< 1e-13 eV) across all 6 tables
closure = pkg.verify_thermodynamic_closure(tol_ev=1e-13)
assert closure["passed"], closure

pkg.save("Au50_51_6table.npz")
loaded = MultiIonPackage.load("Au50_51_6table.npz")
```

### 2. Pure Configuration-Average (`UTA`) and Same-Ion Hybrid `DLA + UTA`

Resolve dominant low-$n$ resonance lines at full relativistic fine-structure (`DLA`, `uta=False`) on the GPU while collapsing high-$n$ Rydberg and inner-shell spectator manifolds into relativistic Unresolved Transition Arrays (`UTA`, `uta=True`, retaining exact UTA centroid shifts `uta_de_ev`, Gaussian widths `uta_sdev_ev`, and CI scaling factors `uta_sci`) **within the same ion**:

```python
sess = GFacSession(atom="Au", device="cuda", omp_threads=4)
sess.set_uta(False)  # default to fine-structure DLA
sess.closed("1s", "2s", "2p")

# Fine-structure DLA for n=3, 4 spectroscopic core
sess.config("cu_core", "3s2 3p6 3d10 4s1", "3s2 3p6 3d10 4p1", "3s2 3p6 3d10 4f1", uta=False)
# Relativistic UTA super-levels for n=5, 6 spectator / Rydberg shells
sess.config("cu_ryd", "3s2 3p6 3d10 5*1", "3s2 3p6 3d10 6*1", uta=True)
sess.config("ni_core", "3s2 3p6 3d10", "3s2 3p6 3d9 4s1", uta=False)
sess.config("ni_ryd", "3s2 3p6 3d9 5*1", uta=True)

sess.optimize_radial(["cu_core"], config_energy=True)

lev50, _, _ = sess.solve_structure(["cu_core", "cu_ryd"])
lev51, _, _ = sess.solve_structure(["ni_core", "ni_ryd"])

# Automatically computes (DLA <-> DLA) on GPU and merges (DLA <-> UTA) & (UTA <-> UTA) in float64!
tr50, _ = sess.compute_transitions(lev50, multipole=-1)
rr, _   = sess.compute_rr(lev50, lev51)
ce, _   = sess.compute_ce(lev50, te_grid_ev=np.geomspace(10.0, 10000.0, 64))
```

For pure configuration-average mode across all groups, simply call `sess.set_uta(True)` before `sess.config(...)`.

### 3. Dense-Plasma Screening / Ionization Potential Depression (`PlasmaScreen`)

`gFAC` supports Stewart–Pyatt (`model=0`), Debye–Hückel (`model=1`), and ion-sphere (`model>=3`) self-consistent screened potentials on both bound and GPU continuum Dirac orbitals, with an explicit `ne_cm3=` keyword to prevent FAC's $10^{24}\times$ $\text{\AA}^{-3}$ unit trap:

```python
sess = GFacSession(atom="Au", device="cuda", omp_threads=4)
sess.plasma_screen(
    zps=50.0,          # ion charge state
    ne_cm3=2.0e23,     # free electron density in CGS cm^-3 (auto-converted to Å^-3)
    tps_ev=250.0,      # plasma electron temperature in eV
    model=0,           # 0 = Stewart-Pyatt, 1 = Debye-Huckel
    ups=50.0,          # effective perturber Z*
)
```

### 4. Differentiable GPU Maxwellian Rate Folding (`torch.autograd`)

```python
import torch
from gfac import fold_ce_maxwell_torch

te_ev = torch.tensor([50.0, 150.0, 500.0, 1500.0], dtype=torch.float64, device="cuda", requires_grad=True)
upsilon = fold_ce_maxwell_torch(
    e_knots_ev=torch.as_tensor(ce.e_grid_ev, dtype=torch.float64, device="cuda"),
    omega_knots=torch.as_tensor(ce.omega, dtype=torch.float64, device="cuda"),
    de_ev=torch.as_tensor(ce.de_ev, dtype=torch.float64, device="cuda"),
    Te_ev=te_ev,
    bethe=torch.as_tensor(ce.bethe, dtype=torch.float64, device="cuda"),
    born=torch.as_tensor(ce.born, dtype=torch.float64, device="cuda"),
)
upsilon.sum().backward()  # exact d(Upsilon)/d(Te) on GPU for implicit NLTE Jacobians
```

### 5. Legacy FAC `.inp` Script Converter & Direct Multi-Ion Runner (`gfac-inp`)

Already have legacy `sfac` `.inp` scripts? Convert a single `.inp` deck (or an entire `<El>0.inp .. <El>{Z-1}.inp` directory) into clean `GFacSession` Python code, or execute it directly on GPU into a unified $\Delta\text{SCF}$-closed `.npz`:

```bash
# Translate legacy .inp script(s) to standalone gFAC Python code (< 10 ms)
gfac-inp Ne0.inp --to-py -o run_ne0.py

# Execute a single .inp deck or multi-charge-state directory directly on GPU
gfac-inp ./Ne_recipes --run --out Ne_all.npz --device cuda --omp 4 --te-grid 10,10000,64
```

---

## Accuracy & Benchmarks on NVIDIA Tesla V100

Measured on `NVIDIA Tesla V100-SXM2-32GB` + 3 OpenMP CPU threads (`CUDA 12.4`, `PyTorch 2.6`, strict IEEE-754 `float64` throughout, head-to-head against native 3-thread OpenMP FAC `#867`):

| Atomic Process & Benchmark Case | Channels / Scale | Accuracy vs Native FAC (`float64`) | Measured Speedup (vs 3T Stock FAC) |
|---|---:|---|---|
| **Structure + E1 Transitions (`LEV` + `TR`)**<br>`Au49+` open-M-shell | 4,698 levels<br>405,810 E1 lines | `LEV` max diff $4.1 \times 10^{-9}\text{ eV}$<br>`TR` $gf$ median $6.2 \times 10^{-16}$, max $1.1 \times 10^{-14}$ | **`TR` 991×** (`1245.8s → 1.26s`)<br>**End-to-end 90.2×** (`1261.0s → 13.98s`) |
| **Photoionization & Radiative Recombination (`RR/PI`)**<br>`Au50+ ↔ Au51+` (14 subbands) | 2,358,000 channels | Tier-1 same-continuum max $9.4 \times 10^{-14}$<br>Full GPU $\sigma_{\text{PI}}$ median $1.7 \times 10^{-6}$, p99 $1.1 \times 10^{-5}$ | **`RR` 10.4×** (`56.72s → 5.45s`; pure GPU radial `0.23s`)<br>**Binary I/O 25.0×** |
| **Relativistic Auger Autoionization (`AI`, `BreitNW`)**<br>`Au50+ → Au51+` heavy M-hole | 1,552 channels | Dominant channels median $4.0 \times 10^{-6}$, p99 $2.3 \times 10^{-5}$ | **`AI` 8.5×–8.7×** (`27.7s → 3.17s`; 5-tuple deduplicated GPU kernel `1.76s`) |
| **Distorted-Wave Collisional Excitation & Ionization (`CE` + `CI` + 64-$T_e$ Maxwell)**<br>`Au50+ ↔ Au51+` production deck | 238,238 `CE` +<br>54,600 `CI` | Bethe `0.0`, Born $9.8 \times 10^{-12}$<br>`CE` $\Omega$ median $2.5 \times 10^{-6}$, p99 $1.8 \times 10^{-5}$<br>`CI` median $2.4 \times 10^{-7}$, p99 $8.8 \times 10^{-7}$<br>3,402 thermodynamic cycles residual **`0.0 eV`** | **`CE` 25.3×** (`593s → 23.46s`)<br>**64-$T_e$ Maxwell fold 75.2×** (`98.95s → 1.32s`)<br>**End-to-end 21.8×** (`683.1s → 31.30s`)<br>**Disk footprint 5.95× smaller** (`1175.6 MB → 197.5 MB`) |
| **`PlasmaScreen` (`m=0` Stewart–Pyatt & `m=1` Debye) + Pure `UTA` + Hybrid `DLA + UTA`**<br>`Au50+ ↔ Au51+` all 6 tables | Screened + Pure `UTA` +<br>Hybrid `97` levels (`71 DLA + 26 UTA`) | Screened GPU vs CPU: `RR`/`CE`/`CI` $\Upsilon$ p99 `< 2.0e-5` (SP $\Delta I_p = -189.8\text{ eV}$, Debye $\Delta I_p = -413.1\text{ eV}$)<br>Pure `UTA` vs stock FAC: all 6 tables max $< 5.0 \times 10^{-5}$ (`%.4E` storage precision)<br>Hybrid `DLA + UTA`: $\sum gf$ within `0.73%` (`173.60` vs `172.33`), cycle residual **`0.0 eV`** | **Stewart–Pyatt 12.8×** (`142.78s → 11.18s`)<br>**Debye–Hückel 15.9×** (`158.50s → 9.94s`)<br>Zero ASCII / `.b` / `.mw` intermediate files |

Reproduce all benchmark suites on any CUDA GPU:

```bash
python benchmarks/bench_au_mband_gpu.py --device cuda --omp 3
python benchmarks/bench_au_stage2_rr_ai_gpu.py --device cuda --omp 3
python benchmarks/bench_au_stage3_ce_ci_gpu.py --device cuda --omp 3
python benchmarks/bench_au_stage4_radial_gpu.py --device cuda --omp 3
python benchmarks/bench_uta_and_plasmascreen_gpu.py --device cuda --omp 3
```

---

## Repository Layout

```text
gfac/
├── gfac/
│   ├── __init__.py          # Public Python API exports
│   ├── session.py           # GFacSession (DLA, Pure UTA, Hybrid DLA+UTA, PlasmaScreen)
│   ├── schema.py            # LevelTable, 6-table dataclasses, MultiIonPackage (.npz + cycle audit)
│   ├── structure.py         # Batched GPU cuSOLVER Hamiltonian diagonalization
│   ├── transitions.py       # GPU O(N^3) factored bound-bound multipole transitions
│   ├── continuum.py         # GPU O(N^3) photoionization/recombination (RR) & Auger (AI)
│   ├── collisions.py        # GPU O(N^3) collisional excitation (CE) & ionization (CI: BED & CB)
│   ├── maxwell.py           # Autograd-differentiable GPU Gauss-Laguerre / Simpson Maxwellian folding
│   ├── radial_gpu.py        # Persistent VRAM pool & CUDA radial kernel orchestrator
│   ├── inp.py               # Legacy FAC .inp AST converter & multi-ion ΔSCF GPU runner (gfac-inp)
│   ├── _radial_math.h       # Portable IEEE-754 float64 Dirac, Slater, BreitNW, Bessel & spline math
│   ├── _radial_cuda.cu      # CUDA sm_70+ radial kernels
│   ├── _bridge.c            # Zero-ASCII OpenMP C bridge into vendored libfac
│   └── build_ext.py         # Parallel standalone C/Fortran/CUDA builder
├── csrc/                    # Vendored GPLv3 libfac C/Fortran core (FAC #867 + Netlib math libs)
├── tests/                   # Fast CPU/host mathematical & isolation unit tests
├── benchmarks/              # End-to-end GPU accuracy & speedup referee suites against stock FAC
├── CITATION.cff             # Citation metadata (gFAC + Gu 2008)
├── CONTRIBUTING.md          # Contribution & IEEE-754 numerical verification guidelines
├── LICENSE                  # GNU General Public License v3.0 or later
└── NOTICE                   # Upstream attribution notice
```

---

## Citation & Attribution

`gFAC` builds directly upon the relativistic atomic physics foundation of **Ming Feng Gu's Flexible Atomic Code (FAC)**. If you use `gFAC` in published research, **please cite both Ming Feng Gu's original FAC paper and `gFAC`** (see [`CITATION.cff`](CITATION.cff) and [`NOTICE`](NOTICE)):

1. **FAC Foundation**:
   > M. F. Gu, *"The flexible atomic code,"* Canadian Journal of Physics **86**, 675–689 (2008). https://doi.org/10.1139/p07-197
2. **gFAC**:
   > Z. Tang *et al.*, *"gFAC: GPU-Native, Zero-ASCII, Thermodynamically Closed Relativistic Atomic Data Engine"* (2026).

---

## License

Distributed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full terms and upstream copyright notices. Contributions, bug reports, and pull requests from the atomic, plasma, and astrophysical communities are warmly welcome!
