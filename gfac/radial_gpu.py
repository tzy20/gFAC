"""gfac.radial_gpu — Stage-4 GPU radial engine orchestrator (CUDA continuum Dirac & DW Slater/Qk/AI).

Caches persistent radial potential, bound orbitals, bound-bound Y_k(r)/r tables, and
grid-stride coalesced CUDA scratch pools on VRAM across all sub-bands of an ion stage,
driving the IEEE-754 float64 kernels in `gfac/_radial_cuda.cu`.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


def _import_radial_cuda():
    try:
        from gfac import _radial_cuda  # type: ignore[attr-defined]
        return _radial_cuda
    except Exception:
        return None


def is_radial_cuda_available(device: str | torch.device = "cuda") -> bool:
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    return _import_radial_cuda() is not None


def _bytes_to_gpu(buf: bytes, np_dtype: Any, device: torch.device, shape: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
    if len(buf) == 0:
        t_dtype = torch.from_numpy(np.empty(0, dtype=np_dtype)).dtype
        if shape is not None:
            return torch.empty(shape, dtype=t_dtype, device=device)
        return torch.empty(0, dtype=t_dtype, device=device)
    arr = np.frombuffer(buf, dtype=np_dtype).copy()
    if shape is not None:
        arr = arr.reshape(shape)
    return torch.from_numpy(arr).to(device=device)


def _np_to_gpu(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).to(device=device)


class GpuRadialContext:
    """Persistent per-potential GPU cache and scratch pool for Stage-4 CE & AI CUDA kernels."""

    def __init__(
        self,
        bridge: Any,
        device: str | torch.device = "cuda",
        max_dirac_workers: int = 4096,
        max_int_workers: int = 16384,
    ) -> None:
        self.bridge = bridge
        self.device = torch.device(device)
        self._cuda = _import_radial_cuda()
        self.max_dirac_workers = int(max_dirac_workers)
        self.max_int_workers = int(max_int_workers)

        self.gpu_supported: bool = False
        self.unsupported_reason: str = ""
        self._synced: bool = False

        self.maxrp: int = 0
        self.slot_len: int = 0
        self.n_bounds: int = 0
        self.max_rank: int = 0
        self.max_ilast_b: int = 0
        self.icut: int = 0
        self.n_grid_yk: int = 0
        self.max_kk: int = 0
        self.orb_pwa: int = 0
        self.qed_br: int = 0
        self.n_m_breit: int = 0
        self.n_bb_bsyk: int = 0

        self.pot_ints: Tuple[int, ...] = ()
        self.pot_doubles: Tuple[float, ...] = ()
        self.pot_tensors: Dict[str, torch.Tensor] = {}
        self.pot_ptrs: Tuple[int, ...] = ()

        self.ln_factorial: Optional[torch.Tensor] = None
        self.ln_integer: Optional[torch.Tensor] = None
        self.b_tensors: Dict[str, torch.Tensor] = {}
        self.bb_vk: Optional[torch.Tensor] = None
        self.bb_qr_prod: Optional[torch.Tensor] = None
        self.bb_c_tail: Optional[torch.Tensor] = None
        self.u_tail: Optional[torch.Tensor] = None
        self.bb_kk_bytes: bytes = b""
        self.bb_lookup_m1_gpu: Optional[torch.Tensor] = None
        self.bb_lookup_m1_bytes: bytes = b""
        self.bb_lookup_mm1_bytes: bytes = b""

        # Lazy bound-bound BreitSYK cache for AI when qed_br != 0
        self._bb_bsyk_raw: Optional[Tuple[bytes, bytes, bytes, bytes]] = None
        self.bb_bsyk_lookup_gpu: Optional[torch.Tensor] = None
        self.bb_syk_tab: Optional[torch.Tensor] = None

        # Persistent coalesced worker scratch pools (allocated once per maxrp)
        self._dirac_pool: Optional[torch.Tensor] = None
        self._int_d_pool: Optional[torch.Tensor] = None
        self._int_i_pool: Optional[torch.Tensor] = None
        self._pool_slot_len: int = 0

    def invalidate(self) -> None:
        """Drop cached potential/bound tables (call after OptimizeRadial or Reinit)."""
        self._synced = False
        self.gpu_supported = False
        self.pot_tensors.clear()
        self.b_tensors.clear()
        self.bb_vk = None
        self.bb_qr_prod = None
        self.bb_c_tail = None
        self.u_tail = None
        self.bb_kk_bytes = b""
        self.bb_lookup_m1_gpu = None
        self.bb_lookup_m1_bytes = b""
        self.bb_lookup_mm1_bytes = b""
        self._bb_bsyk_raw = None
        self.bb_bsyk_lookup_gpu = None
        self.bb_syk_tab = None

    def _ensure_pools(self, slot_len: int) -> None:
        if self._dirac_pool is not None and self._pool_slot_len >= slot_len:
            return
        if self.device.type == "cuda" and torch.cuda.is_available():
            total_vram = int(torch.cuda.get_device_properties(self.device).total_memory)
            if total_vram < (16 << 30) and self.max_int_workers > 8192:
                self.max_int_workers = 8192
        self._pool_slot_len = int(slot_len)
        # 12 double slots for continuum Dirac solver
        self._dirac_pool = torch.empty(
            (12 * slot_len * self.max_dirac_workers,), dtype=torch.float64, device=self.device
        )
        # 22 double slots + 2 int32 slots for distorted-wave Slater / GetYk integrator
        self._int_d_pool = torch.empty(
            (22 * slot_len * self.max_int_workers,), dtype=torch.float64, device=self.device
        )
        self._int_i_pool = torch.empty(
            (2 * slot_len * self.max_int_workers,), dtype=torch.int32, device=self.device
        )

    def ensure_synced(self) -> bool:
        """Synchronize live libfac POTENTIAL + bound orbitals + bound-bound Yk tables to VRAM."""
        if self._cuda is None or self.device.type != "cuda" or not torch.cuda.is_available():
            self.gpu_supported = False
            self.unsupported_reason = "CUDA or _radial_cuda extension unavailable"
            return False

        if self._synced:
            return self.gpu_supported

        info = self.bridge.export_radial_potential_and_bounds()
        self._synced = True
        if not info.get("gpu_supported", False):
            self.gpu_supported = False
            self.unsupported_reason = str(info.get("reason", "unsupported potential"))
            return False

        self.gpu_supported = True
        self.unsupported_reason = ""
        self.maxrp = int(info["maxrp"])
        self.slot_len = self.maxrp + 8
        self.n_bounds = int(info["n_bounds"])
        self.max_rank = int(info["max_rank"])
        self.max_ilast_b = int(info["max_ilast_b"])
        self.icut = int(info.get("icut", 0))
        self.n_grid_yk = min(self.maxrp, self.max_ilast_b + 8)
        self.max_kk = int(info["max_kk"])
        self.orb_pwa = int(info["orb_pwa"])
        self.qed_br = int(info.get("qed_br", 0))
        self.n_m_breit = int(info.get("n_m_breit", self.max_kk + 2))
        self.n_bb_bsyk = int(info.get("n_bb_bsyk", 0))

        self.pot_ints = tuple(int(x) for x in info["pot_ints"])
        self.pot_doubles = tuple(float(x) for x in info["pot_doubles"])

        pot_keys = (
            "rad", "rho", "dr_drho", "dr_drho2", "vtr", "Z", "ZPS",
            "a1dr", "a2dr", "a3dr", "VT", "dVT", "dVT2",
        )
        self.pot_tensors = {
            k: _bytes_to_gpu(info[k], np.float64, self.device) for k in pot_keys
        }
        self.pot_ptrs = tuple(int(self.pot_tensors[k].data_ptr()) for k in pot_keys)

        self.ln_factorial = _bytes_to_gpu(info["ln_factorial"], np.float64, self.device)
        self.ln_integer = _bytes_to_gpu(info["ln_integer"], np.float64, self.device)

        self.b_tensors = {
            "n":       _bytes_to_gpu(info["b_n"], np.int32, self.device),
            "kappa":   _bytes_to_gpu(info["b_kappa"], np.int32, self.device),
            "ilast":   _bytes_to_gpu(info["b_ilast"], np.int32, self.device),
            "kv":      _bytes_to_gpu(info["b_kv"], np.int32, self.device),
            "energy":  _bytes_to_gpu(info["b_energy"], np.float64, self.device),
            "qr_norm": _bytes_to_gpu(info["b_qr_norm"], np.float64, self.device),
            "large":   _bytes_to_gpu(info["b_large"], np.float64, self.device),
            "small":   _bytes_to_gpu(info["b_small"], np.float64, self.device),
        }

        self.bb_vk = _bytes_to_gpu(info["bb_vk"], np.float64, self.device)
        self.bb_qr_prod = _bytes_to_gpu(info["bb_qr_prod"], np.float64, self.device)
        self.bb_c_tail = _bytes_to_gpu(info.get("bb_c_tail", b""), np.float64, self.device)
        self.u_tail = _bytes_to_gpu(info.get("u_tail", b""), np.float64, self.device)
        self.bb_kk_bytes = info.get("bb_kk", b"")
        self.bb_lookup_m1_bytes = info["bb_lookup_m1"]
        self.bb_lookup_mm1_bytes = info["bb_lookup_mm1"]
        self.bb_lookup_m1_gpu = _bytes_to_gpu(self.bb_lookup_m1_bytes, np.int32, self.device)
        self._bb_bsyk_raw = (
            info.get("bb_bsyk_lookup", b""),
            info.get("bb_bsyk_a", b""),
            info.get("bb_bsyk_b", b""),
            info.get("bb_bsyk_m", b""),
        )
        self.bb_bsyk_lookup_gpu = None
        self.bb_syk_tab = None

        self._ensure_pools(self.slot_len)
        return True

    def _ensure_bb_breit_syk(self) -> None:
        if self.qed_br == 0 or self.n_bb_bsyk <= 0 or self.bb_syk_tab is not None:
            return
        if self._bb_bsyk_raw is None:
            return
        b_luk, b_a, b_b, b_m = self._bb_bsyk_raw
        self.bb_bsyk_lookup_gpu = _bytes_to_gpu(b_luk, np.int32, self.device)
        bsyk_a = _bytes_to_gpu(b_a, np.int32, self.device)
        bsyk_b = _bytes_to_gpu(b_b, np.int32, self.device)
        bsyk_m = _bytes_to_gpu(b_m, np.int32, self.device)
        self.bb_syk_tab = torch.empty((self.n_bb_bsyk, self.n_grid_yk), dtype=torch.float64, device=self.device)
        assert self._int_d_pool is not None and self._int_i_pool is not None
        bt = self.b_tensors
        n_w = min(self.n_bb_bsyk, self.max_int_workers)
        self._cuda.compute_bb_breit_syk_cuda(
            self.pot_ints, self.pot_doubles, self.pot_ptrs,
            int(self.n_bb_bsyk), int(self.n_grid_yk),
            int(bt["n"].data_ptr()), int(bt["kappa"].data_ptr()), int(bt["energy"].data_ptr()),
            int(bt["ilast"].data_ptr()), int(bt["kv"].data_ptr()), int(bt["qr_norm"].data_ptr()),
            int(bt["large"].data_ptr()), int(bt["small"].data_ptr()),
            int(bsyk_a.data_ptr()), int(bsyk_b.data_ptr()), int(bsyk_m.data_ptr()),
            int(self.bb_syk_tab.data_ptr()),
            int(self._int_d_pool.data_ptr()), int(self._int_i_pool.data_ptr()),
            int(self.slot_len), int(n_w),
        )
        del bsyk_a, bsyk_b, bsyk_m

    def _prepare_continua_gpu(
        self,
        prep: Dict[str, Any],
        n_c: int,
        gpu_continua: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_kappa = _bytes_to_gpu(prep["c_kappa"], np.int32, self.device)
        c_energy = _bytes_to_gpu(prep["c_energy"], np.float64, self.device)
        if gpu_continua:
            c_large = torch.empty((n_c, self.maxrp), dtype=torch.float64, device=self.device)
            c_small = torch.empty((n_c, self.maxrp), dtype=torch.float64, device=self.device)
            c_ilast = torch.empty((n_c,), dtype=torch.int32, device=self.device)
            c_kv = torch.empty((n_c,), dtype=torch.int32, device=self.device)
            c_qr = torch.empty((n_c,), dtype=torch.float64, device=self.device)
            if n_c > 0:
                n_w = min(n_c, self.max_dirac_workers)
                assert self._dirac_pool is not None
                self._cuda.solve_continua_cuda(
                    self.pot_ints, self.pot_doubles, self.pot_ptrs,
                    int(n_c),
                    int(c_kappa.data_ptr()), int(c_energy.data_ptr()),
                    int(c_large.data_ptr()), int(c_small.data_ptr()),
                    int(c_ilast.data_ptr()), int(c_kv.data_ptr()), int(c_qr.data_ptr()),
                    int(self._dirac_pool.data_ptr()),
                    int(self.slot_len), int(n_w),
                )
        else:
            c_large = _bytes_to_gpu(prep.get("lsode_large", b""), np.float64, self.device, shape=(n_c, self.maxrp))
            c_small = _bytes_to_gpu(prep.get("lsode_small", b""), np.float64, self.device, shape=(n_c, self.maxrp))
            c_ilast = _bytes_to_gpu(prep.get("lsode_ilast", b""), np.int32, self.device)
            c_kv = _bytes_to_gpu(prep.get("lsode_kv", b""), np.int32, self.device)
            c_qr = _bytes_to_gpu(prep.get("lsode_qr", b""), np.float64, self.device)
        return c_kappa, c_energy, c_large, c_small, c_ilast, c_kv, c_qr

    def run_ce_subband_gpu(
        self,
        c_tasks: List[Tuple[int, int, bytes, bytes]],
        emin_sb: float,
        emax_sb: float,
        ei_ha: float,
        k_sb: int,
        nele: int,
        gpu_continua: bool = True,
    ) -> Optional[Tuple[Dict[str, Any], torch.Tensor, torch.Tensor, Dict[str, float]]]:
        """Run CE continuum Dirac + DW Slater + Pk + QkTable entirely on GPU.

        Returns `(prep_dict, rqe_uniq_gpu, ty_uniq_gpu, timings)` or `None` to trigger CPU fallback.
        """
        if not self.ensure_synced():
            return None

        t_prep0 = time.perf_counter()
        prep = self.bridge.prep_ce_subband_gpu_inputs(
            c_tasks,
            float(emin_sb), float(emax_sb), float(ei_ha),
            int(k_sb), int(nele),
            0 if gpu_continua else 1,
            self.bb_lookup_m1_bytes,
            self.bb_lookup_mm1_bytes,
            int(self.n_bounds),
            int(self.max_kk),
            self.bb_kk_bytes,
        )
        t_prep = time.perf_counter() - t_prep0

        if prep.get("fallback", False):
            return None

        n_te = int(prep["n_te"])
        n_eg = int(prep["n_eg"])
        n_tup3 = int(prep["n_tup3"])
        n_qk5 = int(prep["n_qk5"])
        n_c = int(prep["n_c"])
        n_dir = int(prep["n_dir"])
        n_ex_yk = int(prep["n_ex_yk"])
        n_ex = int(prep["n_ex"])
        pws_nkl = int(prep["pws_nkl"])
        max_nk_stride = int(prep["max_nkappa_stride"])

        if n_qk5 == 0 or n_tup3 == 0:
            rqe_empty = torch.empty((0, n_te, n_eg + 1), dtype=torch.float64, device=self.device)
            ty_empty = torch.empty((0,), dtype=torch.int32, device=self.device)
            return prep, rqe_empty, ty_empty, {"prep_cpu_s": t_prep, "gpu_radial_s": 0.0}

        torch.cuda.synchronize(self.device)
        t_gpu0 = time.perf_counter()

        # 1. Continuum Dirac orbitals on GPU (or Tier-1 LSODE upload)
        c_kappa, c_energy, c_large, c_small, c_ilast, c_kv, c_qr = self._prepare_continua_gpu(
            prep, n_c, gpu_continua
        )
        assert self._int_d_pool is not None and self._int_i_pool is not None
        assert self.bb_vk is not None and self.bb_qr_prod is not None
        assert self.ln_factorial is not None and self.ln_integer is not None

        # 2. Direct distorted-wave Slater integrals on GPU (homogeneous outer tail split + inner)
        D_keys = _bytes_to_gpu(prep["D_keys"], np.int64, self.device)
        D_tab = torch.empty((n_dir,), dtype=torch.float64, device=self.device)
        if n_dir > 0:
            n_dtail = int(prep.get("n_dtail", 0))
            d_bb_slot = _bytes_to_gpu(prep["d_bb_slot"], np.int32, self.device)
            d_kf0_id = _bytes_to_gpu(prep["d_kf0_id"], np.int32, self.device)
            d_kf1_id = _bytes_to_gpu(prep["d_kf1_id"], np.int32, self.device)
            d_mode = _bytes_to_gpu(prep["d_mode"], np.int32, self.device)
            n_w = min(n_dir, self.max_int_workers)
            if self.icut > 0 and n_dtail > 0 and self.bb_c_tail is not None and self.u_tail is not None:
                d_tail_id = _bytes_to_gpu(prep["d_tail_id"], np.int32, self.device)
                dt_kk = _bytes_to_gpu(prep["dt_kk"], np.int32, self.device)
                dt_kf0_id = _bytes_to_gpu(prep["dt_kf0_id"], np.int32, self.device)
                dt_kf1_id = _bytes_to_gpu(prep["dt_kf1_id"], np.int32, self.device)
                dt_mode = _bytes_to_gpu(prep["dt_mode"], np.int32, self.device)
                D_tail = torch.empty((n_dtail,), dtype=torch.float64, device=self.device)
                self._cuda.compute_direct_slater_cuda(
                    self.pot_ints, self.pot_doubles, self.pot_ptrs,
                    int(n_dir),
                    int(self.bb_vk.data_ptr()), int(self.bb_qr_prod.data_ptr()),
                    int(c_kappa.data_ptr()), int(c_energy.data_ptr()),
                    int(c_ilast.data_ptr()), int(c_kv.data_ptr()), int(c_qr.data_ptr()),
                    int(c_large.data_ptr()), int(c_small.data_ptr()),
                    int(d_bb_slot.data_ptr()), int(d_kf0_id.data_ptr()),
                    int(d_kf1_id.data_ptr()), int(d_mode.data_ptr()),
                    int(D_tab.data_ptr()),
                    int(self._int_d_pool.data_ptr()), int(self._int_i_pool.data_ptr()),
                    int(self.slot_len), int(n_w),
                    int(self.icut), int(n_dtail),
                    int(self.bb_c_tail.data_ptr()), int(self.u_tail.data_ptr()),
                    int(dt_kk.data_ptr()), int(dt_kf0_id.data_ptr()),
                    int(dt_kf1_id.data_ptr()), int(dt_mode.data_ptr()),
                    int(d_tail_id.data_ptr()), int(D_tail.data_ptr()),
                )
                del d_tail_id, dt_kk, dt_kf0_id, dt_kf1_id, dt_mode, D_tail
            else:
                self._cuda.compute_direct_slater_cuda(
                    self.pot_ints, self.pot_doubles, self.pot_ptrs,
                    int(n_dir),
                    int(self.bb_vk.data_ptr()), int(self.bb_qr_prod.data_ptr()),
                    int(c_kappa.data_ptr()), int(c_energy.data_ptr()),
                    int(c_ilast.data_ptr()), int(c_kv.data_ptr()), int(c_qr.data_ptr()),
                    int(c_large.data_ptr()), int(c_small.data_ptr()),
                    int(d_bb_slot.data_ptr()), int(d_kf0_id.data_ptr()),
                    int(d_kf1_id.data_ptr()), int(d_mode.data_ptr()),
                    int(D_tab.data_ptr()),
                    int(self._int_d_pool.data_ptr()), int(self._int_i_pool.data_ptr()),
                    int(self.slot_len), int(n_w),
                )
            del d_bb_slot, d_kf0_id, d_kf1_id, d_mode

        # 3. Exchange bound-continuum Yk/r + exchange Slater integrals on GPU
        E_keys = _bytes_to_gpu(prep["E_keys"], np.int64, self.device)
        E_tab = torch.empty((n_ex,), dtype=torch.float64, device=self.device)
        if n_ex > 0 and n_ex_yk > 0:
            yk_b_id = _bytes_to_gpu(prep["yk_b_id"], np.int32, self.device)
            yk_c_id = _bytes_to_gpu(prep["yk_c_id"], np.int32, self.device)
            yk_k_half = _bytes_to_gpu(prep["yk_k_half"], np.int32, self.device)
            yk_mode = _bytes_to_gpu(prep["yk_mode"], np.int32, self.device)
            ex_vk = torch.empty((n_ex_yk, self.n_grid_yk), dtype=torch.float64, device=self.device)
            n_wyk = min(n_ex_yk, self.max_int_workers)
            bt = self.b_tensors
            self._cuda.compute_exchange_yk_cuda(
                self.pot_ints, self.pot_doubles, self.pot_ptrs,
                int(n_ex_yk), int(self.n_grid_yk),
                int(bt["n"].data_ptr()), int(bt["kappa"].data_ptr()), int(bt["energy"].data_ptr()),
                int(bt["ilast"].data_ptr()), int(bt["kv"].data_ptr()), int(bt["qr_norm"].data_ptr()),
                int(bt["large"].data_ptr()), int(bt["small"].data_ptr()),
                int(c_kappa.data_ptr()), int(c_energy.data_ptr()),
                int(c_ilast.data_ptr()), int(c_kv.data_ptr()), int(c_qr.data_ptr()),
                int(c_large.data_ptr()), int(c_small.data_ptr()),
                int(yk_b_id.data_ptr()), int(yk_c_id.data_ptr()),
                int(yk_k_half.data_ptr()), int(yk_mode.data_ptr()),
                int(ex_vk.data_ptr()),
                int(self._int_d_pool.data_ptr()), int(self._int_i_pool.data_ptr()),
                int(self.slot_len), int(n_wyk),
            )
            del yk_b_id, yk_c_id, yk_k_half, yk_mode

            e_yk_id = _bytes_to_gpu(prep["e_yk_id"], np.int32, self.device)
            e_b0_id = _bytes_to_gpu(prep["e_b0_id"], np.int32, self.device)
            e_b1_id = _bytes_to_gpu(prep["e_b1_id"], np.int32, self.device)
            e_kf0_id = _bytes_to_gpu(prep["e_kf0_id"], np.int32, self.device)
            e_kf1_id = _bytes_to_gpu(prep["e_kf1_id"], np.int32, self.device)
            e_mode = _bytes_to_gpu(prep["e_mode"], np.int32, self.device)
            n_wex = min(n_ex, self.max_int_workers)
            self._cuda.compute_exchange_slater_cuda(
                self.pot_ints, self.pot_doubles, self.pot_ptrs,
                int(n_ex), int(self.n_grid_yk),
                int(bt["n"].data_ptr()), int(bt["kappa"].data_ptr()), int(bt["energy"].data_ptr()),
                int(bt["ilast"].data_ptr()), int(bt["kv"].data_ptr()), int(bt["qr_norm"].data_ptr()),
                int(bt["large"].data_ptr()), int(bt["small"].data_ptr()),
                int(c_kappa.data_ptr()), int(c_energy.data_ptr()),
                int(c_ilast.data_ptr()), int(c_kv.data_ptr()), int(c_qr.data_ptr()),
                int(c_large.data_ptr()), int(c_small.data_ptr()),
                int(ex_vk.data_ptr()),
                int(e_yk_id.data_ptr()), int(e_b0_id.data_ptr()), int(e_b1_id.data_ptr()),
                int(e_kf0_id.data_ptr()), int(e_kf1_id.data_ptr()), int(e_mode.data_ptr()),
                int(E_tab.data_ptr()),
                int(self._int_d_pool.data_ptr()), int(self._int_i_pool.data_ptr()),
                int(self.slot_len), int(n_wex),
            )
            del ex_vk, e_yk_id, e_b0_id, e_b1_id, e_kf0_id, e_kf1_id, e_mode

        # Continuum orbitals no longer needed once D_tab and E_tab are computed
        del c_large, c_small, c_ilast, c_kv, c_qr, c_energy

        # 4. CERadialPk assembly on GPU
        pws_kl = _bytes_to_gpu(prep["pws_kl"], np.int32, self.device)
        pws_log_kl = _bytes_to_gpu(prep["pws_log_kl"], np.float64, self.device)
        c_id_map = _bytes_to_gpu(prep["c_id_map"], np.int32, self.device)
        tup3_k = _bytes_to_gpu(prep["tup3_k"], np.int32, self.device)
        tup3_k0 = _bytes_to_gpu(prep["tup3_k0"], np.int32, self.device)
        tup3_k1 = _bytes_to_gpu(prep["tup3_k1"], np.int32, self.device)
        tup3_bbs_m1 = _bytes_to_gpu(prep["tup3_bbs_m1"], np.int32, self.device)
        tup3_bbs_mm1 = _bytes_to_gpu(prep["tup3_bbs_mm1"], np.int32, self.device)

        n_pk_jobs = n_tup3 * n_eg
        pk_type = torch.empty((n_tup3,), dtype=torch.int32, device=self.device)
        pk_nkl = torch.empty((n_pk_jobs,), dtype=torch.int32, device=self.device)
        pk_nkappa = torch.empty((n_pk_jobs,), dtype=torch.int32, device=self.device)
        pk_kappa0 = torch.empty((n_pk_jobs, max_nk_stride), dtype=torch.int16, device=self.device)
        pk_kappa1 = torch.empty((n_pk_jobs, max_nk_stride), dtype=torch.int16, device=self.device)
        pk_pkd = torch.empty((n_pk_jobs, max_nk_stride, n_te), dtype=torch.float64, device=self.device)
        pk_pke = torch.empty((n_pk_jobs, max_nk_stride, n_te), dtype=torch.float64, device=self.device)
        overflow_flag = torch.zeros((1,), dtype=torch.int32, device=self.device)

        self._cuda.compute_ce_radial_pk_cuda(
            int(n_tup3), int(n_eg), int(n_te), 0, 1,
            int(pws_nkl), int(prep["pws_qr"]), int(prep["pws_max_kl"]), int(prep["pws_kl_cb"]),
            int(self.max_rank), int(self.orb_pwa), int(prep["allow_exchange"]),
            1000000, 1000000, int(prep["km_stride"]), int(max_nk_stride),
            int(pws_kl.data_ptr()), int(self.ln_factorial.data_ptr()),
            int(self.b_tensors["kappa"].data_ptr()), int(c_kappa.data_ptr()),
            int(c_id_map.data_ptr()),
            int(tup3_k.data_ptr()), int(tup3_k0.data_ptr()), int(tup3_k1.data_ptr()),
            int(tup3_bbs_m1.data_ptr()), int(tup3_bbs_mm1.data_ptr()),
            int(n_dir), int(D_keys.data_ptr()), int(D_tab.data_ptr()),
            int(n_ex), int(E_keys.data_ptr()), int(E_tab.data_ptr()),
            int(pk_type.data_ptr()), int(pk_nkl.data_ptr()), int(pk_nkappa.data_ptr()),
            int(pk_kappa0.data_ptr()), int(pk_kappa1.data_ptr()),
            int(pk_pkd.data_ptr()), int(pk_pke.data_ptr()),
            int(overflow_flag.data_ptr()),
        )
        del D_keys, D_tab, E_keys, E_tab, c_kappa, c_id_map, tup3_bbs_m1, tup3_bbs_mm1

        # 5. CERadialQkTable assembly on GPU -> rqe_uniq [n_qk5, n_te, n_eg + 1], ty_uniq [n_qk5]
        tegrid_t = torch.as_tensor(prep["tegrid_list"], dtype=torch.float64, device=self.device)
        egrid1_t = torch.as_tensor(prep["egrid1_list"], dtype=torch.float64, device=self.device)
        cb_table = _bytes_to_gpu(prep["cb_table"], np.float64, self.device)
        tup3_gos_slot = _bytes_to_gpu(prep["tup3_gos_slot"], np.int32, self.device)
        gos_g = _bytes_to_gpu(prep["gos_g"], np.float64, self.device)
        gos_x = _bytes_to_gpu(prep["gos_x"], np.float64, self.device)
        qk5_up = _bytes_to_gpu(prep["qk5_up"], np.int32, self.device)
        qk5_uq = _bytes_to_gpu(prep["qk5_uq"], np.int32, self.device)
        bf_k = _bytes_to_gpu(prep["bf_k"], np.float64, self.device)
        bf_lk = _bytes_to_gpu(prep["bf_logk"], np.float64, self.device)
        bf_fk = _bytes_to_gpu(prep["bf_fk"], np.float64, self.device)

        n_gos = int(prep.get("n_gos", 0))
        gos_splines = torch.empty(
            (max(n_gos, 1), 256 * 8), dtype=torch.float64, device=self.device
        )
        rqe_uniq = torch.empty((n_qk5, n_te, n_eg + 1), dtype=torch.float64, device=self.device)
        ty_uniq = torch.empty((n_qk5,), dtype=torch.int32, device=self.device)
        n_wqk = min(n_qk5, self.max_int_workers)

        self._cuda.compute_ce_radial_qktable_cuda(
            int(n_qk5), int(n_eg), int(n_te), 0, int(pws_nkl), int(max_nk_stride),
            2, 0.5, -0.5,
            int(prep["bf_bnk"]), int(prep["bf_nk"]),
            float(prep["bte"]), float(prep["bms"]), float(prep["bf_te"]),
            int(bf_k.data_ptr()), int(bf_lk.data_ptr()), int(bf_fk.data_ptr()),
            int(pws_kl.data_ptr()), int(pws_log_kl.data_ptr()),
            int(tegrid_t.data_ptr()), int(egrid1_t.data_ptr()),
            int(cb_table.data_ptr()), int(self.ln_factorial.data_ptr()), int(self.ln_integer.data_ptr()),
            int(self.b_tensors["kappa"].data_ptr()),
            int(tup3_k.data_ptr()), int(tup3_k0.data_ptr()), int(tup3_k1.data_ptr()),
            int(tup3_gos_slot.data_ptr()), int(gos_g.data_ptr()), int(gos_x.data_ptr()),
            int(pk_type.data_ptr()), int(pk_nkl.data_ptr()), int(pk_nkappa.data_ptr()),
            int(pk_kappa0.data_ptr()), int(pk_kappa1.data_ptr()),
            int(pk_pkd.data_ptr()), int(pk_pke.data_ptr()),
            int(qk5_up.data_ptr()), int(qk5_uq.data_ptr()),
            int(rqe_uniq.data_ptr()), int(ty_uniq.data_ptr()),
            int(n_wqk),
            int(n_gos), int(gos_splines.data_ptr()),
        )
        del gos_splines

        ovf = int(overflow_flag.item())
        torch.cuda.synchronize(self.device)
        t_gpu = time.perf_counter() - t_gpu0
        if ovf != 0:
            raise RuntimeError(
                f"fac2 Stage-4 CE kernel_ce_radial_pk overflowed max_nkappa_stride={max_nk_stride}"
            )

        return prep, rqe_uniq, ty_uniq, {"prep_cpu_s": t_prep, "gpu_radial_s": t_gpu}

    def run_ai_subband_gpu(
        self,
        c_tasks: List[Tuple[int, int, bytes, bytes]],
        emin_sb: float,
        emax_sb: float,
        k_sb: int,
        nele: int,
        gpu_continua: bool = True,
    ) -> Optional[Tuple[int, int, List[float], List[Any], Dict[str, float]]]:
        """Run AI continuum Dirac + AIRadialPk on GPU and assemble compact W tensors."""
        if not self.ensure_synced():
            return None

        t_prep0 = time.perf_counter()
        prep = self.bridge.prep_ai_subband_gpu_inputs(
            c_tasks, float(emin_sb), float(emax_sb), int(k_sb), int(nele),
            0 if gpu_continua else 1,
        )
        t_prep = time.perf_counter() - t_prep0

        e_set = int(prep["e_set"])
        n_eg = int(prep["n_eg"])
        egrid_list = list(prep["egrid_list"])
        n_c = int(prep["n_c"])
        n_pk = int(prep["n_pk"])
        km_stride = int(prep["km_stride"])

        torch.cuda.synchronize(self.device)
        t_gpu0 = time.perf_counter()

        if n_pk > 0 and n_c > 0:
            self._ensure_bb_breit_syk()
            c_kappa, c_energy, c_large, c_small, c_ilast, c_kv, c_qr = self._prepare_continua_gpu(
                prep, n_c, gpu_continua
            )
            ai_c_map = _bytes_to_gpu(prep["ai_c_id_map"], np.int32, self.device)
            pk_k0 = _bytes_to_gpu(prep["pk_k0"], np.int32, self.device)
            pk_k1 = _bytes_to_gpu(prep["pk_k1"], np.int32, self.device)
            pk_kb = _bytes_to_gpu(prep["pk_kb"], np.int32, self.device)
            pk_kf = _bytes_to_gpu(prep["pk_kappaf"], np.int32, self.device)
            pk_k = _bytes_to_gpu(prep["pk_k"], np.int32, self.device)
            ai_pk_gpu = torch.empty((n_pk, n_eg), dtype=torch.float64, device=self.device)

            n_m_br = int(prep.get("n_m_breit", self.n_m_breit))
            n_bc_bsyk = int(prep.get("n_bc_bsyk", 0))
            n_vrad = int(prep.get("n_vrad", 0))
            bc_luk_gpu: Optional[torch.Tensor] = None
            bc_b_gpu: Optional[torch.Tensor] = None
            bc_c_gpu: Optional[torch.Tensor] = None
            bc_m_gpu: Optional[torch.Tensor] = None
            cb_syk_tab: Optional[torch.Tensor] = None
            bc_syk_tab: Optional[torch.Tensor] = None
            if self.qed_br != 0 and n_bc_bsyk > 0:
                bc_luk_gpu = _bytes_to_gpu(prep["bc_bsyk_lookup"], np.int32, self.device)
                bc_b_gpu = _bytes_to_gpu(prep["bc_bsyk_b"], np.int32, self.device)
                bc_c_gpu = _bytes_to_gpu(prep["bc_bsyk_c"], np.int32, self.device)
                bc_m_gpu = _bytes_to_gpu(prep["bc_bsyk_m"], np.int32, self.device)
                cb_syk_tab = torch.empty((n_bc_bsyk, self.n_grid_yk), dtype=torch.float64, device=self.device)
                bc_syk_tab = torch.empty((n_bc_bsyk, self.n_grid_yk), dtype=torch.float64, device=self.device)

            vrad_keys_gpu: Optional[torch.Tensor] = None
            vr_a_gpu: Optional[torch.Tensor] = None
            vr_b_gpu: Optional[torch.Tensor] = None
            vr_d_gpu: Optional[torch.Tensor] = None
            vr_kf_gpu: Optional[torch.Tensor] = None
            vr_m_gpu: Optional[torch.Tensor] = None
            vrad_tab: Optional[torch.Tensor] = None
            if n_vrad > 0:
                vrad_keys_gpu = _bytes_to_gpu(prep["vrad_keys"], np.int64, self.device)
                vr_a_gpu = _bytes_to_gpu(prep["vr_a"], np.int32, self.device)
                vr_b_gpu = _bytes_to_gpu(prep["vr_b"], np.int32, self.device)
                vr_d_gpu = _bytes_to_gpu(prep["vr_d"], np.int32, self.device)
                vr_kf_gpu = _bytes_to_gpu(prep["vr_kf"], np.int32, self.device)
                vr_m_gpu = _bytes_to_gpu(prep["vr_m"], np.int32, self.device)
                vrad_tab = torch.empty((n_vrad,), dtype=torch.float64, device=self.device)

            assert self.ln_factorial is not None and self.bb_vk is not None and self.bb_lookup_m1_gpu is not None
            assert self._int_d_pool is not None and self._int_i_pool is not None
            bt = self.b_tensors
            n_w = min(max(n_vrad, n_pk * n_eg, n_bc_bsyk, 1), self.max_int_workers)
            self._cuda.compute_ai_radial_pk_cuda(
                self.pot_ints, self.pot_doubles, self.pot_ptrs,
                int(n_pk), int(n_eg), int(self.n_bounds), int(self.max_kk),
                int(self.max_rank), int(self.n_grid_yk), int(km_stride), int(self.qed_br),
                int(self.ln_factorial.data_ptr()), int(self.bb_vk.data_ptr()),
                int(self.bb_lookup_m1_gpu.data_ptr()),
                int(bt["n"].data_ptr()), int(bt["kappa"].data_ptr()), int(bt["energy"].data_ptr()),
                int(bt["ilast"].data_ptr()), int(bt["kv"].data_ptr()), int(bt["qr_norm"].data_ptr()),
                int(bt["large"].data_ptr()), int(bt["small"].data_ptr()),
                int(c_kappa.data_ptr()), int(c_energy.data_ptr()),
                int(c_ilast.data_ptr()), int(c_kv.data_ptr()), int(c_qr.data_ptr()),
                int(c_large.data_ptr()), int(c_small.data_ptr()),
                int(ai_c_map.data_ptr()),
                int(pk_k0.data_ptr()), int(pk_k1.data_ptr()), int(pk_kb.data_ptr()),
                int(pk_kf.data_ptr()), int(pk_k.data_ptr()),
                int(ai_pk_gpu.data_ptr()),
                int(self._int_d_pool.data_ptr()), int(self._int_i_pool.data_ptr()),
                int(self.slot_len), int(n_w),
                int(n_c), int(n_m_br), int(n_bc_bsyk),
                int(self.bb_bsyk_lookup_gpu.data_ptr()) if self.bb_bsyk_lookup_gpu is not None else 0,
                int(self.bb_syk_tab.data_ptr()) if self.bb_syk_tab is not None else 0,
                int(bc_luk_gpu.data_ptr()) if bc_luk_gpu is not None else 0,
                int(bc_b_gpu.data_ptr()) if bc_b_gpu is not None else 0,
                int(bc_c_gpu.data_ptr()) if bc_c_gpu is not None else 0,
                int(bc_m_gpu.data_ptr()) if bc_m_gpu is not None else 0,
                int(cb_syk_tab.data_ptr()) if cb_syk_tab is not None else 0,
                int(bc_syk_tab.data_ptr()) if bc_syk_tab is not None else 0,
                int(n_vrad),
                int(vrad_keys_gpu.data_ptr()) if vrad_keys_gpu is not None else 0,
                int(vr_a_gpu.data_ptr()) if vr_a_gpu is not None else 0,
                int(vr_b_gpu.data_ptr()) if vr_b_gpu is not None else 0,
                int(vr_d_gpu.data_ptr()) if vr_d_gpu is not None else 0,
                int(vr_kf_gpu.data_ptr()) if vr_kf_gpu is not None else 0,
                int(vr_m_gpu.data_ptr()) if vr_m_gpu is not None else 0,
                int(vrad_tab.data_ptr()) if vrad_tab is not None else 0,
            )
            del (
                bc_luk_gpu, bc_b_gpu, bc_c_gpu, bc_m_gpu, cb_syk_tab, bc_syk_tab,
                vrad_keys_gpu, vr_a_gpu, vr_b_gpu, vr_d_gpu, vr_kf_gpu, vr_m_gpu, vrad_tab,
            )
            ai_pk_bytes = ai_pk_gpu.detach().cpu().numpy().tobytes()
        else:
            ai_pk_bytes = b""

        torch.cuda.synchronize(self.device)
        t_gpu = time.perf_counter() - t_gpu0

        t_asm0 = time.perf_counter()
        w_blocks = self.bridge.build_ai_subband_from_gpu_pk(
            c_tasks, int(n_eg), prep["pk_keys_raw"], ai_pk_bytes
        )
        t_asm = time.perf_counter() - t_asm0

        return e_set, n_eg, egrid_list, w_blocks, {
            "prep_cpu_s": t_prep + t_asm,
            "gpu_radial_s": t_gpu,
        }

    def _eval_rr_qktable_gpu(
        self, prep: Dict[str, Any], gpu_continua: bool
    ) -> Tuple[torch.Tensor, float]:
        """Run continuum Dirac + relativistic Bessel E1 MultipoleRadialFR + RRRadialQkTable on GPU."""
        n_te = int(prep["n_te"])
        n_eg = int(prep["n_eg"])
        n_c = int(prep["n_c"])
        n_mp = int(prep["n_mp"])
        n_qk_uniq = int(prep["n_qk_uniq"])
        gauge = int(prep["gauge"])
        n_aw = int(prep["n_aw"])
        is_uta_aw = int(prep["is_uta_aw"])

        torch.cuda.synchronize(self.device)
        t_gpu0 = time.perf_counter()

        rqe_uniq = torch.zeros((n_qk_uniq, n_te, n_eg), dtype=torch.float64, device=self.device)
        if n_qk_uniq > 0 and n_c > 0:
            c_kappa, c_energy, c_large, c_small, c_ilast, c_kv, c_qr = self._prepare_continua_gpu(
                prep, n_c, gpu_continua
            )
            awgrid_t = _bytes_to_gpu(prep["awgrid_bytes"], np.float64, self.device)
            tegrid_t = torch.as_tensor(prep["tegrid_list"], dtype=torch.float64, device=self.device)
            mp_kb = _bytes_to_gpu(prep["mp_kb"], np.int32, self.device)
            mp_cid = _bytes_to_gpu(prep["mp_cid"], np.int32, self.device)
            qk_pref = _bytes_to_gpu(prep["qk_pref"], np.float64, self.device)
            qk_nch = _bytes_to_gpu(prep["qk_nch"], np.int32, self.device)
            qk_mp_p = _bytes_to_gpu(prep["qk_mp_p"], np.int32, self.device)
            qk_mp_q = _bytes_to_gpu(prep["qk_mp_q"], np.int32, self.device)
            mp_val = torch.empty((max(n_mp, 1), n_te), dtype=torch.float64, device=self.device)

            assert self.ln_factorial is not None
            assert self._int_d_pool is not None and self._int_i_pool is not None
            bt = self.b_tensors
            n_w = min(max(n_mp, 1), self.max_int_workers)
            self._cuda.compute_rr_qktable_cuda(
                self.pot_ints, self.pot_doubles, self.pot_ptrs,
                int(n_mp), int(n_qk_uniq), int(gauge), int(n_aw), int(is_uta_aw),
                int(n_te), int(n_eg),
                int(awgrid_t.data_ptr()), int(tegrid_t.data_ptr()), int(self.ln_factorial.data_ptr()),
                int(bt["n"].data_ptr()), int(bt["kappa"].data_ptr()), int(bt["energy"].data_ptr()),
                int(bt["ilast"].data_ptr()), int(bt["kv"].data_ptr()), int(bt["qr_norm"].data_ptr()),
                int(bt["large"].data_ptr()), int(bt["small"].data_ptr()),
                int(c_kappa.data_ptr()), int(c_energy.data_ptr()),
                int(c_ilast.data_ptr()), int(c_kv.data_ptr()), int(c_qr.data_ptr()),
                int(c_large.data_ptr()), int(c_small.data_ptr()),
                int(mp_kb.data_ptr()), int(mp_cid.data_ptr()), int(mp_val.data_ptr()),
                int(qk_pref.data_ptr()), int(qk_nch.data_ptr()),
                int(qk_mp_p.data_ptr()), int(qk_mp_q.data_ptr()), int(rqe_uniq.data_ptr()),
                int(self._int_d_pool.data_ptr()), int(self._int_i_pool.data_ptr()),
                int(self.slot_len), int(n_w),
            )
            del (
                c_kappa, c_energy, c_large, c_small, c_ilast, c_kv, c_qr,
                awgrid_t, tegrid_t, mp_kb, mp_cid, qk_pref, qk_nch, qk_mp_p, qk_mp_q, mp_val,
            )

        torch.cuda.synchronize(self.device)
        t_gpu = time.perf_counter() - t_gpu0
        return rqe_uniq, t_gpu

    def _eval_rr_qktable_batch_gpu(
        self, preps: List[Dict[str, Any]], gpu_continua: bool
    ) -> Tuple[List[torch.Tensor], float]:
        """Batch continuum Dirac + relativistic Bessel E1 MultipoleRadialFR + QkTable across subbands."""
        if not preps:
            return [], 0.0
        if len(preps) == 1:
            rqe0, dt0 = self._eval_rr_qktable_gpu(preps[0], gpu_continua)
            return [rqe0], dt0

        gauges = {int(p["gauge"]) for p in preps}
        n_c_tot = sum(int(p["n_c"]) for p in preps)
        if len(gauges) != 1 or n_c_tot > 8192:
            out_r: List[torch.Tensor] = []
            t_sum = 0.0
            for p in preps:
                rqe_s, dt_s = self._eval_rr_qktable_gpu(p, gpu_continua)
                out_r.append(rqe_s)
                t_sum += dt_s
            return out_r, t_sum

        gauge = int(preps[0]["gauge"])
        n_sb = len(preps)
        mp_te_stride = max(max(int(p["n_te"]) for p in preps), 1)
        n_mp_tot = sum(int(p["n_mp"]) for p in preps)
        n_qk_tot = sum(int(p["n_qk_uniq"]) for p in preps)

        torch.cuda.synchronize(self.device)
        t_gpu0 = time.perf_counter()

        rqe_list: List[torch.Tensor] = [
            torch.zeros(
                (int(p["n_qk_uniq"]), int(p["n_te"]), int(p["n_eg"])),
                dtype=torch.float64,
                device=self.device,
            )
            for p in preps
        ]

        if n_qk_tot > 0 and n_c_tot > 0:
            merged_c: Dict[str, Any] = {
                "c_kappa": b"".join(p["c_kappa"] for p in preps),
                "c_energy": b"".join(p["c_energy"] for p in preps),
            }
            if not gpu_continua:
                merged_c["lsode_large"] = b"".join(p.get("lsode_large", b"") for p in preps)
                merged_c["lsode_small"] = b"".join(p.get("lsode_small", b"") for p in preps)
                merged_c["lsode_ilast"] = b"".join(p.get("lsode_ilast", b"") for p in preps)
                merged_c["lsode_kv"] = b"".join(p.get("lsode_kv", b"") for p in preps)
                merged_c["lsode_qr"] = b"".join(p.get("lsode_qr", b"") for p in preps)

            c_kappa, c_energy, c_large, c_small, c_ilast, c_kv, c_qr = self._prepare_continua_gpu(
                merged_c, n_c_tot, gpu_continua
            )

            mp_kb_parts: List[np.ndarray] = []
            mp_cid_parts: List[np.ndarray] = []
            mp_sb_parts: List[np.ndarray] = []
            sb_n_aw_np = np.zeros(n_sb, dtype=np.int32)
            sb_is_uta_np = np.zeros(n_sb, dtype=np.int32)
            sb_n_te_np = np.zeros(n_sb, dtype=np.int32)
            sb_aw_np = np.zeros((n_sb, 16), dtype=np.float64)
            sb_te_np = np.zeros((n_sb, mp_te_stride), dtype=np.float64)

            keep_tensors: List[torch.Tensor] = []
            sb_qk_args: List[Tuple[int, int, int, int, int, int, int, int, int]] = []
            c_off = 0
            mp_off = 0
            for s, p in enumerate(preps):
                nc_s = int(p["n_c"])
                nmp_s = int(p["n_mp"])
                nqk_s = int(p["n_qk_uniq"])
                nte_s = int(p["n_te"])
                neg_s = int(p["n_eg"])
                naw_s = int(p["n_aw"])

                sb_n_aw_np[s] = naw_s
                sb_is_uta_np[s] = int(p["is_uta_aw"])
                sb_n_te_np[s] = nte_s
                if naw_s > 0:
                    sb_aw_np[s, :naw_s] = np.frombuffer(p["awgrid_bytes"], dtype=np.float64)
                if nte_s > 0:
                    sb_te_np[s, :nte_s] = np.asarray(p["tegrid_list"], dtype=np.float64)

                if nmp_s > 0:
                    mp_kb_parts.append(np.frombuffer(p["mp_kb"], dtype=np.int32).copy())
                    mp_cid_parts.append(np.frombuffer(p["mp_cid"], dtype=np.int32) + np.int32(c_off))
                    mp_sb_parts.append(np.full(nmp_s, s, dtype=np.int32))

                if nqk_s > 0 and nte_s > 0 and neg_s > 0:
                    t_pref = _bytes_to_gpu(p["qk_pref"], np.float64, self.device)
                    t_nch = _bytes_to_gpu(p["qk_nch"], np.int32, self.device)
                    t_mpp = _bytes_to_gpu(p["qk_mp_p"], np.int32, self.device)
                    t_mpq = _bytes_to_gpu(p["qk_mp_q"], np.int32, self.device)
                    keep_tensors.extend([t_pref, t_nch, t_mpp, t_mpq])
                    sb_qk_args.append(
                        (
                            nqk_s,
                            nte_s,
                            neg_s,
                            mp_off,
                            int(t_pref.data_ptr()),
                            int(t_nch.data_ptr()),
                            int(t_mpp.data_ptr()),
                            int(t_mpq.data_ptr()),
                            int(rqe_list[s].data_ptr()),
                        )
                    )
                c_off += nc_s
                mp_off += nmp_s

            if n_mp_tot > 0:
                mp_kb_t = _np_to_gpu(np.concatenate(mp_kb_parts), self.device)
                mp_cid_t = _np_to_gpu(np.concatenate(mp_cid_parts), self.device)
                mp_sb_t = _np_to_gpu(np.concatenate(mp_sb_parts), self.device)
            else:
                mp_kb_t = torch.empty((0,), dtype=torch.int32, device=self.device)
                mp_cid_t = torch.empty((0,), dtype=torch.int32, device=self.device)
                mp_sb_t = torch.empty((0,), dtype=torch.int32, device=self.device)

            sb_naw_t = _np_to_gpu(sb_n_aw_np, self.device)
            sb_uta_t = _np_to_gpu(sb_is_uta_np, self.device)
            sb_nte_t = _np_to_gpu(sb_n_te_np, self.device)
            sb_aw_t = _np_to_gpu(np.ascontiguousarray(sb_aw_np), self.device)
            sb_te_t = _np_to_gpu(np.ascontiguousarray(sb_te_np), self.device)
            mp_val_t = torch.empty((max(n_mp_tot, 1), mp_te_stride), dtype=torch.float64, device=self.device)

            assert self.ln_factorial is not None
            assert self._int_d_pool is not None and self._int_i_pool is not None
            bt = self.b_tensors
            b_ptrs = (
                int(bt["n"].data_ptr()), int(bt["kappa"].data_ptr()), int(bt["energy"].data_ptr()),
                int(bt["ilast"].data_ptr()), int(bt["kv"].data_ptr()), int(bt["qr_norm"].data_ptr()),
                int(bt["large"].data_ptr()), int(bt["small"].data_ptr()),
            )
            c_ptrs = (
                int(c_kappa.data_ptr()), int(c_energy.data_ptr()),
                int(c_ilast.data_ptr()), int(c_kv.data_ptr()), int(c_qr.data_ptr()),
                int(c_large.data_ptr()), int(c_small.data_ptr()),
            )
            m_ptrs = (
                int(self.ln_factorial.data_ptr()),
                int(mp_kb_t.data_ptr()), int(mp_cid_t.data_ptr()), int(mp_sb_t.data_ptr()),
                int(sb_naw_t.data_ptr()), int(sb_uta_t.data_ptr()), int(sb_nte_t.data_ptr()),
                int(sb_aw_t.data_ptr()), int(sb_te_t.data_ptr()),
            )
            n_w = min(max(n_mp_tot, 1), self.max_int_workers)
            self._cuda.compute_rr_qktable_batch_cuda(
                self.pot_ints, self.pot_doubles, self.pot_ptrs,
                b_ptrs, c_ptrs, m_ptrs,
                int(mp_val_t.data_ptr()), int(self._int_d_pool.data_ptr()), int(self._int_i_pool.data_ptr()),
                int(n_mp_tot), int(gauge), int(mp_te_stride), int(self.slot_len), int(n_w),
                sb_qk_args,
            )
            del (
                c_kappa, c_energy, c_large, c_small, c_ilast, c_kv, c_qr,
                mp_kb_t, mp_cid_t, mp_sb_t, sb_naw_t, sb_uta_t, sb_nte_t,
                sb_aw_t, sb_te_t, mp_val_t, keep_tensors,
            )

        torch.cuda.synchronize(self.device)
        t_gpu = time.perf_counter() - t_gpu0
        return rqe_list, t_gpu

    def run_rr_subband_gpu(
        self,
        c_tasks: List[Tuple[int, int, bytes, bytes]],
        multipole: int,
        emin_sb: float,
        emax_sb: float,
        emax0_ha: float,
        k_sb: int,
        nele: int,
        gpu_continua: bool = True,
    ) -> Optional[Tuple[Dict[str, Any], torch.Tensor, Dict[str, float]]]:
        """Run RR continuum Dirac + E1 MultipoleRadialFR + RRRadialQkTable on GPU."""
        if not self.ensure_synced():
            return None
        t_prep0 = time.perf_counter()
        prep = self.bridge.prep_rr_subband_gpu_inputs(
            c_tasks, int(multipole), float(emin_sb), float(emax_sb),
            float(emax0_ha), int(k_sb), int(nele),
            0 if gpu_continua else 1,
        )
        t_prep = time.perf_counter() - t_prep0
        if bool(prep.get("fallback", False)):
            return None
        rqe_uniq, t_gpu = self._eval_rr_qktable_gpu(prep, gpu_continua)
        return prep, rqe_uniq, {"prep_cpu_s": t_prep, "gpu_radial_s": t_gpu}

    def run_ci_subband_gpu(
        self,
        c_tasks: List[Tuple[int, int, bytes, bytes]],
        emin_sb: float,
        emax_sb: float,
        emax0_ha: float,
        k_sb: int,
        nele: int,
        gpu_continua: bool = True,
    ) -> Optional[Tuple[Dict[str, Any], torch.Tensor, Dict[str, float]]]:
        """Run CI continuum Dirac + E1 MultipoleRadialFR + RRRadialQkTable on GPU."""
        if not self.ensure_synced():
            return None
        t_prep0 = time.perf_counter()
        prep = self.bridge.prep_ci_subband_gpu_inputs(
            c_tasks, float(emin_sb), float(emax_sb),
            float(emax0_ha), int(k_sb), int(nele),
            0 if gpu_continua else 1,
        )
        t_prep = time.perf_counter() - t_prep0
        if bool(prep.get("fallback", False)):
            return None
        rqe_uniq, t_gpu = self._eval_rr_qktable_gpu(prep, gpu_continua)
        return prep, rqe_uniq, {"prep_cpu_s": t_prep, "gpu_radial_s": t_gpu}

    def run_rr_subbands_batch_gpu(
        self,
        sb_specs: List[Tuple[List[Tuple[int, int, bytes, bytes]], float, float, int]],
        multipole: int,
        emax0_ha: float,
        nele: int,
        gpu_continua: bool = True,
    ) -> Optional[Tuple[List[Tuple[Dict[str, Any], torch.Tensor]], Dict[str, float]]]:
        """Batch prep & GPU radial evaluation across all active RR subbands in one GPU wave."""
        if not self.ensure_synced():
            return None
        preps: List[Dict[str, Any]] = []
        t_prep0 = time.perf_counter()
        for c_tasks, emin_sb, emax_sb, k_sb in sb_specs:
            prep = self.bridge.prep_rr_subband_gpu_inputs(
                c_tasks, int(multipole), float(emin_sb), float(emax_sb),
                float(emax0_ha), int(k_sb), int(nele),
                0 if gpu_continua else 1,
            )
            if bool(prep.get("fallback", False)):
                self.bridge.cleanup_rec_subband(1)
                return None
            reset_grids = 1 if (not prep["te_set"] and not prep["e_set"] and not prep["usr_set"]) else 0
            self.bridge.cleanup_rec_subband(reset_grids)
            preps.append(prep)
        t_prep = time.perf_counter() - t_prep0
        rqe_list, t_gpu = self._eval_rr_qktable_batch_gpu(preps, gpu_continua)
        return list(zip(preps, rqe_list)), {"prep_cpu_s": t_prep, "gpu_radial_s": t_gpu}

    def run_ci_subbands_batch_gpu(
        self,
        sb_specs: List[Tuple[List[Tuple[int, int, bytes, bytes]], float, float, int]],
        emax0_ha: float,
        nele: int,
        prev_gauge: int,
        prev_mode: int,
        gpu_continua: bool = True,
    ) -> Optional[Tuple[List[Tuple[Dict[str, Any], torch.Tensor]], Dict[str, float]]]:
        """Batch prep & GPU radial evaluation across all active CI subbands in one GPU wave."""
        if not self.ensure_synced():
            return None
        preps: List[Dict[str, Any]] = []
        t_prep0 = time.perf_counter()
        for c_tasks, emin_sb, emax_sb, k_sb in sb_specs:
            prep = self.bridge.prep_ci_subband_gpu_inputs(
                c_tasks, float(emin_sb), float(emax_sb),
                float(emax0_ha), int(k_sb), int(nele),
                0 if gpu_continua else 1,
            )
            if bool(prep.get("fallback", False)):
                self.bridge.cleanup_ci_subband(0, int(prev_gauge), int(prev_mode))
                return None
            self.bridge.cleanup_ci_subband(0, int(prev_gauge), int(prev_mode))
            preps.append(prep)
        t_prep = time.perf_counter() - t_prep0
        rqe_list, t_gpu = self._eval_rr_qktable_batch_gpu(preps, gpu_continua)
        return list(zip(preps, rqe_list)), {"prep_cpu_s": t_prep, "gpu_radial_s": t_gpu}
