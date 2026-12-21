"""fac2.structure — Batched GPU cuSOLVER divide-and-conquer structure diagonalization.

Replaces FAC's 1970s packed single-threaded DSPEV and OpenMP-racy AddToLevels
(root cause of Issue #835) with:
  1. In-memory packed upper-triangular Hamiltonian extraction from libfac
  2. Size-bucketed batched float64 torch.linalg.eigh on CUDA (eliminating ~45
     sequential per-block cuSOLVER launch / sync stalls)
  3. Canonical eigenvector sign gauge (deterministic across runs and devices)
  4. Sequential ascending-isym AddToLevels commit (eliminates Issue #835)
"""
from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from gfac._loader import load_fac_and_bridge
from gfac.schema import LevelTable

# Padded batch bucket ceilings for multi-dimensional symmetry blocks.
# Blocks with dim > _MAX_BATCH_DIM run individually (already saturate GPU).
_BUCKET_SIZES: Tuple[int, ...] = (32, 64, 128, 256, 512, 1024)
_MAX_BATCH_DIM: int = _BUCKET_SIZES[-1]


def _pick_bucket(dim: int) -> int:
    for m in _BUCKET_SIZES:
        if dim <= m:
            return m
    return -1


def _canonicalize_eigenvector_signs_np(evecs_cols: np.ndarray) -> np.ndarray:
    """Fix arbitrary +/- eigenvector phase deterministically on (dim, dim) column-eigenvectors.

    For each column eigenvector v, pick the smallest basis index k whose |v[k]|
    is within (1 - 1e-12) of max(|v|), and flip the column if v[k] < 0.
    """
    abs_v = np.abs(evecs_cols)
    max_v = abs_v.max(axis=0, keepdims=True)
    mask = abs_v >= ((1.0 - 1e-12) * max_v)
    first_idx = np.argmax(mask, axis=0)
    lead_vals = evecs_cols[first_idx, np.arange(evecs_cols.shape[1])]
    signs = np.where(lead_vals < 0.0, -1.0, 1.0)
    return evecs_cols * signs[np.newaxis, :]


def _canonicalize_eigenvector_signs_torch(evecs_cols: torch.Tensor) -> torch.Tensor:
    """Vectorized canonical eigenvector sign gauge for (dim, dim) or (B, M, M) tensors."""
    abs_v = evecs_cols.abs()
    max_v = abs_v.max(dim=-2, keepdim=True).values
    mask = abs_v >= ((1.0 - 1e-12) * max_v)
    first_idx = mask.to(torch.int64).argmax(dim=-2, keepdim=True)
    lead_vals = torch.gather(evecs_cols, -2, first_idx)
    signs = torch.where(lead_vals < 0.0, -1.0, 1.0)
    return evecs_cols * signs


def diagonalize_packed_blocks(
    ham_blocks: Sequence[Dict[str, object]],
    device: str | torch.device = "cuda",
) -> Tuple[List[Tuple[int, bytes, bytes]], float]:
    """Diagonalize FAC packed upper-triangular symmetry blocks via bucketed batched eigh.

    FAC stores upper triangle column-by-column: index(i, j) = j*(j+1)/2 + i (0 <= i <= j < dim).
    In row-major 2D indexing, (row=j, col=i) with col <= row is the EXACT lower triangle of H!
    Since H is symmetric, filling the lower triangle and calling torch.linalg.eigh(..., UPLO='L')
    is exact with zero transpose.

    For padded blocks (dim < M), decoupled diagonal sentinels strictly above the Gershgorin
    upper bound (+ 100 Ha) are placed on [dim:, dim:], guaranteeing zero mixing with the
    physical [0:dim, 0:dim] subspace and ascending sort order placing physical states first.

    Returns (eigen_payload_sorted_by_isym, elapsed_eigh_s).
    """
    dev = torch.device(device)
    use_cuda = dev.type == "cuda"

    # Preserve deterministic ascending isym order
    sorted_blocks = sorted(ham_blocks, key=lambda b: int(b["isym"]))
    results_by_isym: Dict[int, Tuple[int, bytes, bytes]] = {}

    buckets: Dict[int, List[Dict[str, object]]] = {}
    large_blocks: List[Dict[str, object]] = []

    if use_cuda:
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    tril_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for blk in sorted_blocks:
        isym = int(blk["isym"])
        dim = int(blk["dim"])
        if dim == 1:
            w_np = np.frombuffer(blk["packed_upper"], dtype=np.float64).copy()
            v_np = np.ones((1, 1), dtype=np.float64)
            results_by_isym[isym] = (isym, w_np.tobytes(), v_np.tobytes())
            continue
        bsize = _pick_bucket(dim)
        if bsize > 0:
            buckets.setdefault(bsize, []).append(blk)
        else:
            large_blocks.append(blk)

    # 1. Process each padded size bucket in ONE batched GPU/CPU eigh call + ONE host transfer
    for M in sorted(buckets.keys()):
        blks = buckets[M]
        B = len(blks)
        # If a bucket has only 1 block, pad only to its own dim (avoid wasted FLOPs)
        M_eff = int(blks[0]["dim"]) if B == 1 else max(int(b["dim"]) for b in blks)
        buf = np.zeros((B, M_eff, M_eff), dtype=np.float64)
        dims: List[int] = []
        isyms: List[int] = []

        for bi, blk in enumerate(blks):
            isym = int(blk["isym"])
            dim = int(blk["dim"])
            dims.append(dim)
            isyms.append(isym)
            packed = np.frombuffer(blk["packed_upper"], dtype=np.float64)
            rc = tril_cache.get(dim)
            if rc is None:
                rc = np.tril_indices(dim)
                tril_cache[dim] = rc
            buf[bi, rc[0], rc[1]] = packed
            if dim < M_eff:
                # Tight Gershgorin upper bound + 100 Ha gap (avoids matrix-norm inflation)
                sub = buf[bi, :dim, :dim]
                diag_vals = np.diag(sub)
                abs_sub = np.abs(sub)
                # Mirror lower triangle to get exact row L1 off-diagonal sums
                row_off_l1 = (abs_sub.sum(axis=1) + abs_sub.sum(axis=0)) - 2.0 * np.abs(diag_vals)
                gersh_upper = float(np.max(diag_vals + row_off_l1))
                pad_base = gersh_upper + 100.0
                tail = np.arange(dim, M_eff, dtype=np.intp)
                buf[bi, tail, tail] = pad_base + np.arange(1, M_eff - dim + 1, dtype=np.float64)

        h_batch = torch.from_numpy(buf).to(device=dev, dtype=torch.float64)
        evals_b, evecs_b = torch.linalg.eigh(h_batch, UPLO="L")
        # Copy entire bucket back once, then slice physical [:dim, :dim] & canonicalize
        w_cpu = evals_b.detach().cpu().numpy()
        v_cpu = evecs_b.detach().cpu().numpy()

        for bi, (isym, dim) in enumerate(zip(isyms, dims)):
            w_np = np.ascontiguousarray(w_cpu[bi, :dim], dtype=np.float64)
            v_cols = _canonicalize_eigenvector_signs_np(v_cpu[bi, :dim, :dim])
            # FAC expects row i = eigenvector i -> transpose column-eigenvectors to row-major
            v_rowmajor = np.ascontiguousarray(v_cols.T, dtype=np.float64)
            results_by_isym[isym] = (isym, w_np.tobytes(), v_rowmajor.tobytes())

    # 2. Process very large blocks (dim > 1024) individually (already saturate V100 SMs)
    for blk in large_blocks:
        isym = int(blk["isym"])
        dim = int(blk["dim"])
        packed = np.frombuffer(blk["packed_upper"], dtype=np.float64)
        mat_np = np.zeros((dim, dim), dtype=np.float64)
        rc = tril_cache.get(dim)
        if rc is None:
            rc = np.tril_indices(dim)
            tril_cache[dim] = rc
        mat_np[rc[0], rc[1]] = packed
        h_mat = torch.from_numpy(mat_np).to(device=dev, dtype=torch.float64)
        evals, evecs_cols = torch.linalg.eigh(h_mat, UPLO="L")
        evecs_cols = _canonicalize_eigenvector_signs_torch(evecs_cols)
        w_np = evals.detach().cpu().numpy().astype(np.float64, copy=False)
        v_rowmajor = evecs_cols.T.contiguous().detach().cpu().numpy().astype(np.float64, copy=False)
        results_by_isym[isym] = (isym, w_np.tobytes(), v_rowmajor.tobytes())

    if use_cuda:
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0

    ordered_payload = [results_by_isym[int(b["isym"])] for b in sorted_blocks]
    return ordered_payload, elapsed


def solve_structure_gpu(
    atom: str,
    z_nuc: int,
    group_names: Sequence[str],
    device: str = "cuda",
) -> Tuple[LevelTable, Dict[int, Dict[str, object]], Dict[str, float]]:
    """Construct Hamiltonians in libfac, diagonalize on GPU in float64, commit deterministically.

    Returns:
      levels: LevelTable (float64)
      mixing_blocks: dict[iham] -> {
          "iham": int, "parity": int, "two_j": int, "nbasis": int, "nlevs": int,
          "C": torch.Tensor (nbasis, nlevs) float64 on `device`,
          "fac_ids": np.ndarray (nlevs,) int32,
          "energy_ha": torch.Tensor (nlevs,) float64 on `device`,
      }
      timings: dict of per-phase wall times in seconds
    """
    _, bridge = load_fac_and_bridge()
    dev = torch.device(device)
    use_cuda = dev.type == "cuda"

    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    nlev0, ham_blocks = bridge.construct_hamiltons(list(group_names))
    timings["construct_hamilton_s"] = time.perf_counter() - t0

    ham_blocks.sort(key=lambda b: int(b["isym"]))
    max_dim = max((int(b["dim"]) for b in ham_blocks), default=0)
    total_basis = sum(int(b["dim"]) for b in ham_blocks)

    eigen_payload, t_eigh = diagonalize_packed_blocks(ham_blocks, device=dev)
    timings["eigh_gpu_s"] = t_eigh

    t2 = time.perf_counter()
    meta, raw_mix = bridge.commit_eigen_and_extract_levels(nlev0, list(group_names), eigen_payload)
    timings["commit_extract_s"] = time.perf_counter() - t2

    nlev = int(meta["nlevels"])
    fac_id = np.frombuffer(meta["fac_id"], dtype=np.int32).copy()
    nele_arr = np.frombuffer(meta["nele"], dtype=np.int32).copy()
    nele_val = int(nele_arr[0]) if nlev > 0 else 0
    levels = LevelTable(
        atom=atom,
        z_nuc=z_nuc,
        nele=nele_val,
        e0_ha=float(meta["e0_ha"]),
        fac_id=fac_id,
        parity=np.frombuffer(meta["parity"], dtype=np.int32).copy(),
        two_j=np.frombuffer(meta["two_j"], dtype=np.int32).copy(),
        g_stat=np.frombuffer(meta["g_stat"], dtype=np.float64).copy(),
        energy_ha=np.frombuffer(meta["energy_ha"], dtype=np.float64).copy(),
        iham=np.frombuffer(meta["iham"], dtype=np.int32).copy(),
        ilev_in_ham=np.frombuffer(meta["ilev_in_ham"], dtype=np.int32).copy(),
        n_outer=np.frombuffer(meta["n_outer"], dtype=np.int32).copy(),
        full_shell_sig=list(meta["full_shell_sig"]),
        group_name=list(meta["group_name"]),
        is_uta=np.frombuffer(meta["is_uta"], dtype=np.uint8).astype(bool).copy(),
    )

    t3 = time.perf_counter()
    mixing_blocks: Dict[int, Dict[str, object]] = {}
    for ih_key, entry in raw_mix.items():
        ih = int(ih_key)
        nb = int(entry["nbasis"])
        nl = int(entry["nlevs"])
        c_np = np.frombuffer(entry["C_bytes"], dtype=np.float64).reshape(nb, nl).copy()
        fids = np.frombuffer(entry["fac_ids_bytes"], dtype=np.int32).copy()
        ens = np.frombuffer(entry["energy_ha_bytes"], dtype=np.float64).copy()
        mixing_blocks[ih] = {
            "iham": ih,
            "parity": int(entry["parity"]),
            "two_j": int(entry["two_j"]),
            "nbasis": nb,
            "nlevs": nl,
            "C": torch.from_numpy(c_np).to(device=dev, dtype=torch.float64),
            "fac_ids": fids,
            "energy_ha": torch.from_numpy(ens).to(device=dev, dtype=torch.float64),
        }
    if use_cuda:
        torch.cuda.synchronize(dev)
    timings["upload_mixing_s"] = time.perf_counter() - t3
    timings["n_sym_blocks"] = float(len(ham_blocks))
    timings["max_sym_dim"] = float(max_dim)
    timings["total_basis"] = float(total_basis)
    timings["total_structure_s"] = (
        timings["construct_hamilton_s"]
        + timings["eigh_gpu_s"]
        + timings["commit_extract_s"]
        + timings["upload_mixing_s"]
    )
    return levels, mixing_blocks, timings
