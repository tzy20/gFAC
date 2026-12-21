#!/usr/bin/env python3
"""gfac.inp — Convert and/or execute legacy FAC `.inp` scripts with standalone `gfac`.

Supports two workflows:
  1. Code generation (`--to-py`, pure AST translation, <10 ms, zero solver execution):
       gfac-inp ./Ne_recipes --to-py -o run_ne_gfac.py
       gfac-inp Ne0.inp --to-py

  2. Direct GPU execution into a unified single-file `MultiIonPackage` `.npz` (`--run`):
       gfac-inp ./Ne_recipes --run --out Ne_gfac.npz --device cuda --omp 4 --te-grid 10,10000,64

When given a directory of adjacent charge-state decks (`<El>0.inp .. <El>{Z-1}.inp`),
each deck `q` solves its own `OptimizeRadial` home ion `q` and cross-ion channels `q -> q+1`,
then remaps `q+1` final states bijectively onto deck `q+1`'s canonical home `LevelTable`
so the entire element ladder shares ONE global ΔSCF energy scale with 0.0 eV thermodynamic
cycle residual (`verify_thermodynamic_closure(tol_ev=1e-13)`).
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# AST-based `.inp` statement parser (handles multi-line calls, lists, kwargs)
# ---------------------------------------------------------------------------

@dataclass
class InpDeckIR:
    """Structured intermediate representation of one FAC `.inp` file."""

    source_path: str
    atom: str = ""
    closed_shells: List[str] = field(default_factory=list)
    # Ordered list of (action_name, args_tuple, kwargs_dict)
    ops: List[Tuple[str, Tuple[Any, ...], Dict[str, Any]]] = field(default_factory=list)
    structure_groups: List[List[str]] = field(default_factory=list)


_IGNORED_CALLS = {
    "InitializeMPI",
    "FinalizeMPI",
    "MemENTable",
    "PrintTable",
    "WallTime",
    " Verbose",
}


def _eval_ast_literal(node: ast.AST) -> Any:
    """Safely evaluate literal/list/tuple/unary-minus AST nodes in `.inp` statements."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast_literal(elt) for elt in node.elts]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _eval_ast_literal(node.operand)
        return -val if isinstance(node.op, ast.USub) else +val
    if isinstance(node, ast.BinOp):
        left = _eval_ast_literal(node.left)
        right = _eval_ast_literal(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
    raise ValueError(f"Unsupported non-literal expression in .inp: {ast.dump(node)}")


def parse_inp_file(path: Path) -> InpDeckIR:
    """Parse a FAC `.inp` deck via Python AST into `InpDeckIR`."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    ir = InpDeckIR(source_path=str(path))

    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            # Triple-quoted comment block (#862)
            continue
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
            raise ValueError(f"{path}:{getattr(stmt, 'lineno', '?')}: unsupported statement {ast.dump(stmt)}")
        call = stmt.value
        if not isinstance(call.func, ast.Name):
            raise ValueError(f"{path}:{call.lineno}: unsupported call target {ast.dump(call.func)}")
        fn = call.func.id
        if fn in _IGNORED_CALLS:
            continue
        pos = tuple(_eval_ast_literal(a) for a in call.args)
        kw = {k.arg: _eval_ast_literal(k.value) for k in call.keywords if k.arg is not None}

        if fn == "SetAtom":
            ir.atom = str(pos[0])
        elif fn == "Closed":
            for s in pos:
                for tok in str(s).split():
                    if tok:
                        ir.closed_shells.append(tok)
            ir.ops.append((fn, pos, kw))
        elif fn == "Structure":
            # Structure('lev.b', ['g0', 'v0', 'c0']) or Structure(['g0', ...])
            grp_arg = pos[1] if len(pos) >= 2 else pos[0]
            groups = [grp_arg] if isinstance(grp_arg, str) else [str(x) for x in grp_arg]
            ir.structure_groups.append(groups)
            ir.ops.append((fn, (groups,), kw))
        else:
            ir.ops.append((fn, pos, kw))

    if not ir.atom:
        raise ValueError(f"{path}: missing SetAtom(...) statement")
    if not ir.structure_groups:
        raise ValueError(f"{path}: missing Structure(...) statement")
    return ir


def discover_inp_decks(target: Path) -> List[Tuple[Optional[int], Path]]:
    """Return sorted list of `(charge_q_or_None, inp_path)` from a file or recipe directory."""
    if target.is_file():
        m = re.search(r"([A-Z][a-z]?)(\d+)\.inp$", target.name)
        q = int(m.group(2)) if m else None
        return [(q, target)]

    if not target.is_dir():
        raise FileNotFoundError(f"Target path does not exist: {target}")

    found: List[Tuple[int, Path]] = []
    # Check both `<dir>/<El><q>.inp` and `<dir>/<El><q>/fac.inp`
    for p in sorted(target.glob("*.inp")):
        m = re.match(r"^([A-Z][a-z]?)(\d+)\.inp$", p.name)
        if m:
            found.append((int(m.group(2)), p))
    if not found:
        for sub in sorted(target.iterdir()):
            if sub.is_dir():
                m = re.match(r"^([A-Z][a-z]?)(\d+)$", sub.name)
                inp = sub / "fac.inp"
                if m and inp.is_file():
                    found.append((int(m.group(2)), inp))
    if not found:
        raise FileNotFoundError(f"No <El><q>.inp or <El><q>/fac.inp files found in {target}")
    found.sort(key=lambda t: t[0])
    return [(q, p) for q, p in found]


# ---------------------------------------------------------------------------
# Code generator (`--to-py`)
# ---------------------------------------------------------------------------

def render_deck_to_python(decks: Sequence[Tuple[Optional[int], InpDeckIR]]) -> str:
    """Emit a clean, runnable Python script using `gfac.GFacSession`."""
    lines: List[str] = [
        "#!/usr/bin/env python3",
        '"""Auto-generated gFAC GPU script from FAC .inp recipe(s)."""',
        "from __future__ import annotations",
        "",
        "import argparse",
        "import numpy as np",
        "from gfac import GFacSession, IonPackage, MultiIonPackage",
        "",
    ]

    for idx, (q, ir) in enumerate(decks):
        fn_suffix = f"q{q}" if q is not None else f"deck{idx}"
        lines.append(f"def run_{fn_suffix}(device: str = 'cuda', omp_threads: int = 4, te_grid=None):")
        lines.append(f"    # Source: {ir.source_path}")
        lines.append(f"    sess = GFacSession({ir.atom!r}, device=device, omp_threads=omp_threads)")
        lev_vars: List[str] = []
        tr_vars: List[str] = []
        rr_vars: List[str] = []
        ai_vars: List[str] = []
        ce_vars: List[str] = []
        ci_vars: List[str] = []
        st_idx = 0
        cfg_energy_pending = False

        for op, pos, kw in ir.ops:
            if op == "Closed":
                args_s = ", ".join(repr(str(x)) for x in pos)
                lines.append(f"    sess.closed({args_s})")
            elif op == "SetUTA":
                m = int(pos[0])
                mci = int(pos[1]) if len(pos) > 1 else int(kw.get("mci", -1))
                lines.append(f"    sess.set_uta({bool(m)!r}, mci={mci})")
            elif op == "PlasmaScreen":
                args_s = ", ".join([repr(x) for x in pos] + [f"{k}={v!r}" for k, v in kw.items()])
                lines.append(f"    sess.plasma_screen({args_s})")
            elif op == "SetOption":
                lines.append(f"    sess.set_option({pos[0]!r}, {pos[1]!r})")
            elif op == "Config":
                grp = pos[0]
                specs = ", ".join(repr(s) for s in pos[1:])
                uta_kw = f", uta={bool(kw['uta'])!r}" if "uta" in kw else ""
                lines.append(f"    sess.config({grp!r}, {specs}{uta_kw})")
            elif op == "ConfigEnergy":
                mode = int(pos[0])
                if mode == 0:
                    cfg_energy_pending = True
                else:
                    cfg_energy_pending = False
            elif op == "OptimizeRadial":
                grps = [pos[0]] if isinstance(pos[0], str) else list(pos[0])
                lines.append(f"    sess.optimize_radial({grps!r}, config_energy={cfg_energy_pending!r})")
                cfg_energy_pending = False
            elif op == "Structure":
                grps = pos[0]
                vname = f"lev_{st_idx}"
                lines.append(f"    {vname}, _, _ = sess.solve_structure({grps!r})")
                lev_vars.append(vname)
                st_idx += 1
            elif op in ("TransitionTable", "TRTable"):
                lo_g = [pos[1]] if isinstance(pos[1], str) else list(pos[1])
                up_g = [pos[2]] if isinstance(pos[2], str) else list(pos[2])
                m = int(pos[3]) if len(pos) > 3 else -1
                vname = f"tr_{len(tr_vars)}"
                lines.append(f"    {vname}, _ = sess.compute_transitions({lev_vars[0]}, low_groups={lo_g!r}, up_groups={up_g!r}, multipole={m})")
                tr_vars.append(vname)
            elif op == "RRTable":
                b_g = [pos[1]] if isinstance(pos[1], str) else list(pos[1])
                f_g = [pos[2]] if isinstance(pos[2], str) else list(pos[2])
                m = int(pos[3]) if len(pos) > 3 else -1
                f_lev = lev_vars[1] if len(lev_vars) > 1 else lev_vars[0]
                vname = f"rr_{len(rr_vars)}"
                lines.append(f"    {vname}, _ = sess.compute_rr({lev_vars[0]}, {f_lev}, bound_groups={b_g!r}, free_groups={f_g!r}, multipole={m})")
                rr_vars.append(vname)
            elif op == "AITable":
                b_g = [pos[1]] if isinstance(pos[1], str) else list(pos[1])
                f_g = [pos[2]] if isinstance(pos[2], str) else list(pos[2])
                f_lev = lev_vars[1] if len(lev_vars) > 1 else lev_vars[0]
                vname = f"ai_{len(ai_vars)}"
                lines.append(f"    {vname}, _ = sess.compute_ai({lev_vars[0]}, {f_lev}, bound_groups={b_g!r}, free_groups={f_g!r})")
                ai_vars.append(vname)
            elif op == "CETable":
                lo_g = [pos[1]] if isinstance(pos[1], str) else list(pos[1])
                up_g = [pos[2]] if len(pos) > 2 and isinstance(pos[2], str) else (list(pos[2]) if len(pos) > 2 else lo_g)
                vname = f"ce_{len(ce_vars)}"
                lines.append(f"    {vname}, _ = sess.compute_ce({lev_vars[0]}, low_groups={lo_g!r}, up_groups={up_g!r}, te_grid_ev=te_grid)")
                ce_vars.append(vname)
            elif op == "CITable":
                b_g = [pos[1]] if isinstance(pos[1], str) else list(pos[1])
                f_g = [pos[2]] if isinstance(pos[2], str) else list(pos[2])
                f_lev = lev_vars[1] if len(lev_vars) > 1 else lev_vars[0]
                vname = f"ci_{len(ci_vars)}"
                lines.append(f"    {vname}, _ = sess.compute_ci({lev_vars[0]}, {f_lev}, bound_groups={b_g!r}, free_groups={f_g!r}, te_grid_ev=te_grid)")
                ci_vars.append(vname)
            elif op == "SetPEGrid":
                args_s = ", ".join(repr(x) for x in pos)
                lines.append(f"    sess.set_pe_grid({args_s})")
            elif op == "SetCEGrid":
                args_s = ", ".join(repr(x) for x in pos)
                lines.append(f"    sess.set_ce_grid({args_s})")
            elif op == "SetTEGrid":
                args_s = ", ".join(repr(x) for x in pos)
                lines.append(f"    sess.set_te_grid({args_s})")
            elif op == "SetCIQkMode":
                lines.append(f"    sess.set_ci_qk_mode({int(pos[0])})")
            elif op == "SetUsrCIEGrid":
                args_s = ", ".join(repr(x) for x in pos)
                lines.append(f"    sess.set_usr_cie_grid({args_s})")
            elif op == "SetCIEGrid":
                args_s = ", ".join(repr(x) for x in pos)
                lines.append(f"    sess.set_cie_grid({args_s})")
            elif op == "SetCEPWOptions":
                args_s = ", ".join(repr(x) for x in pos)
                lines.append(f"    sess.set_ce_pw_options({args_s})")
            else:
                args_s = ", ".join([repr(x) for x in pos] + [f"{k}={v!r}" for k, v in kw.items()])
                lines.append(f"    sess.fac.{op}({args_s})")

        ions_list = ", ".join(
            f"sess.build_ion_package({lv}, transitions={{-1: {tr_vars[0]}}})"
            if (i == 0 and tr_vars)
            else f"sess.build_ion_package({lv})"
            for i, lv in enumerate(lev_vars)
        )
        lines.append(
            f"    return MultiIonPackage.from_ions([{ions_list}], "
            f"rr_tables=[{', '.join(rr_vars)}], ai_tables=[{', '.join(ai_vars)}], "
            f"ce_tables=[{', '.join(ce_vars)}], ci_tables=[{', '.join(ci_vars)}])"
        )
        lines.append("")

    first_fn = f"run_q{decks[0][0]}" if decks[0][0] is not None else "run_deck0"
    lines.extend([
        "if __name__ == '__main__':",
        "    ap = argparse.ArgumentParser()",
        "    ap.add_argument('--out', default='gfac_out.npz')",
        "    ap.add_argument('--device', default='cuda')",
        "    ap.add_argument('--omp', type=int, default=4)",
        "    args = ap.parse_args()",
        f"    pkg = {first_fn}(device=args.device, omp_threads=args.omp)",
        "    assert pkg.verify_thermodynamic_closure()['passed']",
        "    pkg.save(args.out)",
        "    print(f'Saved {args.out}')",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Direct GPU execution & canonical multi-charge-state ladder unifier (`--run`)
# ---------------------------------------------------------------------------

def _as_str_list(x: Any) -> List[str]:
    if isinstance(x, str):
        return [x]
    return [str(v) for v in x]


def _merge_tr_tables(tables: Sequence[Any]) -> Dict[int, Any]:
    """Merge multiple `TransitionTableData` blocks by multipole, deduplicating `(upper_idx, lower_idx)`."""
    from gfac.schema import TransitionTableData

    by_m: Dict[int, List[Any]] = {}
    for t in tables:
        if t.n_transitions > 0:
            by_m.setdefault(int(t.multipole), []).append(t)
    out: Dict[int, Any] = {}
    for m, lst in by_m.items():
        if len(lst) == 1:
            out[m] = lst[0]
            continue
        lo = np.concatenate([t.lower_idx for t in lst])
        up = np.concatenate([t.upper_idx for t in lst])
        l_fid = np.concatenate([t.lower_fac_id for t in lst])
        u_fid = np.concatenate([t.upper_fac_id for t in lst])
        de = np.concatenate([t.de_ha for t in lst])
        st = np.concatenate([t.strength for t in lst])
        gf = np.concatenate([t.gf for t in lst])
        aul = np.concatenate([t.a_ul for t in lst])
        ude = np.concatenate([
            t.uta_de_ev if t.uta_de_ev is not None else np.zeros(t.n_transitions, dtype=np.float64)
            for t in lst
        ])
        usd = np.concatenate([
            t.uta_sdev_ev if t.uta_sdev_ev is not None else np.zeros(t.n_transitions, dtype=np.float64)
            for t in lst
        ])
        usc = np.concatenate([
            t.uta_sci if t.uta_sci is not None else np.ones(t.n_transitions, dtype=np.float64)
            for t in lst
        ])
        # Canonical sort & strict (up, lo) deduplication
        keys = (up.astype(np.int64) << 32) | (lo.astype(np.int64) & 0xFFFFFFFF)
        order = np.argsort(keys, kind="mergesort")
        keys_s = keys[order]
        uniq_mask = np.ones(keys_s.shape[0], dtype=bool)
        uniq_mask[1:] = keys_s[1:] != keys_s[:-1]
        keep = order[uniq_mask]
        out[m] = TransitionTableData(
            multipole=m,
            gauge=int(lst[0].gauge),
            mode=int(lst[0].mode),
            lower_idx=lo[keep],
            upper_idx=up[keep],
            lower_fac_id=l_fid[keep],
            upper_fac_id=u_fid[keep],
            de_ha=de[keep],
            strength=st[keep],
            gf=gf[keep],
            a_ul=aul[keep],
            uta_de_ev=ude[keep],
            uta_sdev_ev=usd[keep],
            uta_sci=usc[keep],
        )
    return out


def execute_single_deck(
    ir: InpDeckIR,
    *,
    device: str = "cuda",
    omp_threads: int = 4,
    te_grid_ev: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Execute one `InpDeckIR` in memory on GPU via `GFacSession`."""
    from gfac import GFacSession

    t0 = time.perf_counter()
    sess = GFacSession(ir.atom, device=device, omp_threads=omp_threads)
    levels_by_nele: Dict[int, Any] = {}
    group_to_nele: Dict[str, int] = {}
    tr_by_nele: Dict[int, List[Any]] = {}
    rr_list: List[Any] = []
    ai_list: List[Any] = []
    ce_list: List[Any] = []
    ci_list: List[Any] = []

    cfg_energy_before = False
    optimized = False

    def _resolve_lev(grps: Sequence[str]):
        neles = {group_to_nele[g] for g in grps if g in group_to_nele}
        if len(neles) != 1:
            raise ValueError(f"{ir.source_path}: groups {grps} do not map to a unique solved NELE ({neles})")
        return levels_by_nele[next(iter(neles))]

    for op, pos, kw in ir.ops:
        if op == "Closed":
            sess.closed(*(str(x) for x in pos))
        elif op == "SetUTA":
            m = int(pos[0])
            mci = int(pos[1]) if len(pos) > 1 else int(kw.get("mci", -1))
            sess.set_uta(bool(m), mci=mci)
        elif op == "PlasmaScreen":
            sess.plasma_screen(*pos, **kw)
        elif op == "SetOption":
            sess.set_option(str(pos[0]), pos[1])
        elif op == "Config":
            grp = str(pos[0])
            specs = [str(x) for x in pos[1:]]
            uta_opt = bool(kw["uta"]) if "uta" in kw else None
            sess.config(grp, *specs, uta=uta_opt)
        elif op == "ConfigEnergy":
            mode = int(pos[0])
            if mode == 0 and not optimized:
                cfg_energy_before = True
            elif mode == 1 and optimized:
                # Already handled inside optimize_radial(config_energy=True)
                pass
            else:
                sess.fac.ConfigEnergy(*pos)
        elif op == "OptimizeRadial":
            grps = _as_str_list(pos[0]) if pos else None
            sess.optimize_radial(grps, config_energy=cfg_energy_before)
            optimized = True
            cfg_energy_before = False
        elif op == "Structure":
            grps = list(pos[0])
            lev, _, _ = sess.solve_structure(grps)
            if lev.nele in levels_by_nele:
                raise ValueError(
                    f"{ir.source_path}: multiple Structure() calls for same NELE={lev.nele} "
                    "not yet merged in single-call solver; combine groups in Structure()."
                )
            levels_by_nele[int(lev.nele)] = lev
            for g in grps:
                group_to_nele[g] = int(lev.nele)
        elif op in ("TransitionTable", "TRTable"):
            lo_g = _as_str_list(pos[1])
            up_g = _as_str_list(pos[2]) if len(pos) > 2 else lo_g
            m = int(pos[3]) if len(pos) > 3 else int(kw.get("m", -1))
            lev = _resolve_lev(lo_g + up_g)
            tr_t, _ = sess.compute_transitions(lev, low_groups=lo_g, up_groups=up_g, multipole=m)
            tr_by_nele.setdefault(int(lev.nele), []).append(tr_t)
        elif op == "RRTable":
            b_g = _as_str_list(pos[1])
            f_g = _as_str_list(pos[2])
            m = int(pos[3]) if len(pos) > 3 else -1
            b_lev = _resolve_lev(b_g)
            f_lev = _resolve_lev(f_g)
            rr_t, _ = sess.compute_rr(b_lev, f_lev, bound_groups=b_g, free_groups=f_g, multipole=m)
            rr_list.append(rr_t)
        elif op == "AITable":
            b_g = _as_str_list(pos[1])
            f_g = _as_str_list(pos[2])
            c_cut = float(pos[3]) if len(pos) > 3 else 0.0
            b_lev = _resolve_lev(b_g)
            f_lev = _resolve_lev(f_g)
            ai_t, _ = sess.compute_ai(b_lev, f_lev, bound_groups=b_g, free_groups=f_g, ai_cut=c_cut)
            ai_list.append(ai_t)
        elif op == "CETable":
            lo_g = _as_str_list(pos[1])
            up_g = _as_str_list(pos[2]) if len(pos) > 2 else lo_g
            lev = _resolve_lev(lo_g + up_g)
            ce_t, _ = sess.compute_ce(lev, low_groups=lo_g, up_groups=up_g, te_grid_ev=te_grid_ev)
            ce_list.append(ce_t)
        elif op == "CITable":
            b_g = _as_str_list(pos[1])
            f_g = _as_str_list(pos[2])
            b_lev = _resolve_lev(b_g)
            f_lev = _resolve_lev(f_g)
            ci_t, _ = sess.compute_ci(b_lev, f_lev, bound_groups=b_g, free_groups=f_g, te_grid_ev=te_grid_ev)
            ci_list.append(ci_t)
        elif op == "SetPEGrid":
            sess.set_pe_grid(*pos)
        elif op == "SetCEGrid":
            sess.set_ce_grid(*pos)
        elif op == "SetTEGrid":
            sess.set_te_grid(*pos)
        elif op == "SetCIQkMode":
            sess.set_ci_qk_mode(int(pos[0]))
        elif op == "SetUsrCIEGrid":
            sess.set_usr_cie_grid(*pos)
        elif op == "SetCIEGrid":
            sess.set_cie_grid(*pos)
        elif op == "SetCEPWOptions":
            sess.set_ce_pw_options(*pos)
        elif op == "SetRRTEGrid":
            sess.set_rr_te_grid(*pos)
        elif op == "SetTransitionOptions":
            sess.set_transition_options(*pos)
        elif op == "SetTransitionCut":
            sess.set_transition_cut(float(pos[0]))
        elif op == "SetOrbNMax":
            sess.set_orb_nmax(int(pos[0]))
        else:
            getattr(sess.fac, op)(*pos, **kw)

    ion_pkgs: Dict[int, Any] = {}
    for nele, lev in sorted(levels_by_nele.items(), reverse=True):
        trs = _merge_tr_tables(tr_by_nele.get(nele, []))
        ion_pkgs[nele] = sess.build_ion_package(lev, transitions=trs)

    return {
        "source_path": ir.source_path,
        "ions_by_nele": ion_pkgs,
        "rr_tables": rr_list,
        "ai_tables": ai_list,
        "ce_tables": ce_list,
        "ci_tables": ci_list,
        "elapsed_s": time.perf_counter() - t0,
    }


def _bijective_level_map(src_lev: Any, dst_lev: Any) -> Tuple[np.ndarray, float]:
    """Build exact 1-to-1 bijection `remap[i_src] = i_dst` from residual `src_lev` onto home `dst_lev`.

    Matches within identical `(is_uta, parity, two_j)` symmetry sectors:
      1. First pairs levels sharing identical `(is_uta, parity, two_j, full_shell_sig)` in ascending
         excitation-energy order;
      2. Pairs any remaining levels in the same `(is_uta, parity, two_j)` sector (where orbital
         relaxation swapped the leading CSF label of a mixed state) in ascending energy order.
    """
    from gfac.schema import HARTREE_EV

    if src_lev.n_levels != dst_lev.n_levels:
        raise ValueError(
            f"Adjacent deck alignment mismatch for NELE={src_lev.nele}: "
            f"residual block has {src_lev.n_levels} levels vs home block {dst_lev.n_levels} levels"
        )
    n = src_lev.n_levels
    remap = np.full(n, -1, dtype=np.int32)

    src_e_rel = (src_lev.energy_ha - float(np.min(src_lev.energy_ha))) * HARTREE_EV
    dst_e_rel = (dst_lev.energy_ha - float(np.min(dst_lev.energy_ha))) * HARTREE_EV

    sectors_src: Dict[Tuple[bool, int, int], List[int]] = {}
    sectors_dst: Dict[Tuple[bool, int, int], List[int]] = {}
    for i in range(n):
        ks = (bool(src_lev.is_uta[i]), int(src_lev.parity[i]), int(src_lev.two_j[i]))
        kd = (bool(dst_lev.is_uta[i]), int(dst_lev.parity[i]), int(dst_lev.two_j[i]))
        sectors_src.setdefault(ks, []).append(i)
        sectors_dst.setdefault(kd, []).append(i)

    if set(sectors_src.keys()) != set(sectors_dst.keys()):
        raise ValueError(
            f"Symmetry sector mismatch for NELE={src_lev.nele}: "
            f"only_in_residual={set(sectors_src) - set(sectors_dst)}, "
            f"only_in_home={set(sectors_dst) - set(sectors_src)}"
        )

    for sec_key, s_idxs in sectors_src.items():
        d_idxs = sectors_dst[sec_key]
        if len(s_idxs) != len(d_idxs):
            raise ValueError(
                f"Symmetry sector {sec_key} count mismatch for NELE={src_lev.nele}: "
                f"{len(s_idxs)} vs {len(d_idxs)}"
            )
        s_sorted = sorted(s_idxs, key=lambda idx: float(src_e_rel[idx]))
        d_sorted = sorted(d_idxs, key=lambda idx: float(dst_e_rel[idx]))

        # Group by full_shell_sig inside this (is_uta, parity, two_j) sector
        s_by_sig: Dict[str, List[int]] = {}
        d_by_sig: Dict[str, List[int]] = {}
        for idx in s_sorted:
            s_by_sig.setdefault(src_lev.full_shell_sig[idx], []).append(idx)
        for idx in d_sorted:
            d_by_sig.setdefault(dst_lev.full_shell_sig[idx], []).append(idx)

        s_rem: List[int] = []
        d_rem: List[int] = []
        all_sigs = sorted(set(s_by_sig) | set(d_by_sig))
        for sig in all_sigs:
            sl = s_by_sig.get(sig, [])
            dl = d_by_sig.get(sig, [])
            k_com = min(len(sl), len(dl))
            for k in range(k_com):
                remap[sl[k]] = dl[k]
            s_rem.extend(sl[k_com:])
            d_rem.extend(dl[k_com:])

        if s_rem:
            s_rem.sort(key=lambda idx: float(src_e_rel[idx]))
            d_rem.sort(key=lambda idx: float(dst_e_rel[idx]))
            for si, di in zip(s_rem, d_rem):
                remap[si] = di

    if np.any(remap < 0) or np.unique(remap).size != n:
        raise RuntimeError(f"Non-bijective level remap produced for NELE={src_lev.nele}")

    max_rel_shift_ev = float(np.max(np.abs(src_e_rel - dst_e_rel[remap]))) if n > 0 else 0.0
    return remap, max_rel_shift_ev


def _remap_cross_ion_tables_to_canonical(
    home_lev: Any,
    resid_lev: Any,
    canon_free_lev: Any,
    remap: np.ndarray,
    rr_tables: Sequence[Any],
    ai_tables: Sequence[Any],
    ci_tables: Sequence[Any],
    *,
    device: str = "cuda",
) -> Tuple[List[Any], List[Any], List[Any]]:
    """Remap `free_idx` onto `canon_free_lev` and update thresholds for exact ΔSCF cycle closure."""
    import math
    import torch
    from gfac.maxwell import fold_ci_maxwell_torch
    from gfac.schema import (
        AITableData,
        AREA_AU20,
        CITableData,
        FINE_STRUCTURE_CONST,
        FINE_STRUCTURE_CONST2,
        HARTREE_EV,
        RRTableData,
    )

    c_phi = 2.0 * math.pi * FINE_STRUCTURE_CONST * AREA_AU20
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    new_rr: List[Any] = []
    for rr in rr_tables:
        if rr.n_channels == 0:
            new_rr.append(rr)
            continue
        f_new = remap[rr.free_idx]
        eth_new = canon_free_lev.energy_ha[f_new] - home_lev.energy_ha[rr.bound_idx]
        keep = eth_new > 0.0
        b_k = rr.bound_idx[keep]
        f_k = f_new[keep]
        eth_k = eth_new[keep]
        pe_ev = rr.pe_grid_ev[keep]
        rqu_k = rr.osc_strength[keep]
        pi_k = rr.cs_pi_20cm2[keep]
        # Recompute Milne detailed-balance cs_rr at canonical ΔSCF photon energy eph = ee + eth_k
        ee_ha = pe_ev / HARTREE_EV
        eph_ha = ee_ha + eth_k[:, None]
        gf_stat = canon_free_lev.g_stat[f_k][:, None]
        phi0 = c_phi * rqu_k
        aw_ph = FINE_STRUCTURE_CONST * eph_ha
        rr_k = np.where(
            ee_ha > 0.0,
            phi0 * (aw_ph * aw_ph) / np.maximum(2.0 * ee_ha * (1.0 + 0.5 * FINE_STRUCTURE_CONST2 * ee_ha) * gf_stat, 1e-300),
            0.0,
        )
        order = np.lexsort((b_k, f_k))
        new_rr.append(
            RRTableData(
                nele_bound=rr.nele_bound,
                nele_free=rr.nele_free,
                multipole=rr.multipole,
                qk_mode=rr.qk_mode,
                bound_idx=b_k[order],
                free_idx=f_k[order],
                bound_fac_id=home_lev.fac_id[b_k[order]],
                free_fac_id=canon_free_lev.fac_id[f_k[order]],
                eth_ha=eth_k[order],
                kl=rr.kl[keep][order],
                fit_params=rr.fit_params[keep][order],
                pe_grid_ev=pe_ev[order],
                osc_strength=rqu_k[order],
                cs_pi_20cm2=pi_k[order],
                cs_rr_20cm2=rr_k[order],
            )
        )

    new_ai: List[Any] = []
    for ai in ai_tables:
        if ai.n_channels == 0:
            new_ai.append(ai)
            continue
        f_new = remap[ai.free_idx]
        de_new = home_lev.energy_ha[ai.bound_idx] - canon_free_lev.energy_ha[f_new]
        keep = de_new > 0.0
        b_k = ai.bound_idx[keep]
        f_k = f_new[keep]
        de_k = de_new[keep]
        rt_k = ai.rate_s[keep]
        order = np.lexsort((f_k, b_k))
        new_ai.append(
            AITableData(
                nele_bound=ai.nele_bound,
                nele_free=ai.nele_free,
                bound_idx=b_k[order],
                free_idx=f_k[order],
                bound_fac_id=home_lev.fac_id[b_k[order]],
                free_fac_id=canon_free_lev.fac_id[f_k[order]],
                de_ha=de_k[order],
                rate_s=rt_k[order],
            )
        )

    new_ci: List[Any] = []
    for ci in ci_tables:
        if ci.n_channels == 0:
            new_ci.append(ci)
            continue
        f_new = remap[ci.free_idx]
        eth_new = canon_free_lev.energy_ha[f_new] - home_lev.energy_ha[ci.bound_idx]
        keep = eth_new > 0.0
        b_k = ci.bound_idx[keep]
        f_k = f_new[keep]
        eth_k = eth_new[keep]
        kl_k = ci.kl[keep]
        par_k = ci.ci_params[keep]
        eg_k = ci.e_grid_ev[keep]
        str_k = ci.strength[keep]
        xs_k = ci.cs_ci_20cm2[keep]
        order = np.lexsort((f_k, b_k))
        b_k = b_k[order]
        f_k = f_k[order]
        eth_k = eth_k[order]
        kl_k = kl_k[order]
        par_k = par_k[order]
        eg_k = eg_k[order]
        str_k = str_k[order]
        xs_k = xs_k[order]

        ups_k = None
        if ci.te_grid_ev is not None:
            if b_k.size > 0:
                ups_t = fold_ci_maxwell_torch(
                    e_knots_ev=torch.as_tensor(eg_k, dtype=torch.float64, device=dev),
                    omega_ci_knots=torch.as_tensor(str_k, dtype=torch.float64, device=dev),
                    ip_ev=torch.as_tensor(eth_k * HARTREE_EV, dtype=torch.float64, device=dev),
                    Te_ev=torch.as_tensor(ci.te_grid_ev, dtype=torch.float64, device=dev),
                    ci_params=torch.as_tensor(par_k, dtype=torch.float64, device=dev),
                    include_boltzmann=False,
                )
                ups_k = ups_t.detach().cpu().numpy()
            else:
                ups_k = np.empty((0, ci.te_grid_ev.shape[0]), dtype=np.float64)

        new_ci.append(
            CITableData(
                nele_bound=ci.nele_bound,
                nele_free=ci.nele_free,
                qk_mode=ci.qk_mode,
                bound_idx=b_k,
                free_idx=f_k,
                bound_fac_id=home_lev.fac_id[b_k],
                free_fac_id=canon_free_lev.fac_id[f_k],
                eth_ha=eth_k,
                kl=kl_k,
                ci_params=par_k,
                e_grid_ev=eg_k,
                strength=str_k,
                cs_ci_20cm2=xs_k,
                te_grid_ev=ci.te_grid_ev,
                upsilon=ups_k,
            )
        )

    return new_rr, new_ai, new_ci


def run_recipes_to_multi_ion(
    target: Path,
    *,
    device: str = "cuda",
    omp_threads: int = 4,
    te_grid_ev: Optional[np.ndarray] = None,
) -> Any:
    """Execute a single `.inp` or an entire `<El>0..{Z-1}.inp` directory into one `MultiIonPackage`."""
    from gfac import MultiIonPackage
    from gfac.schema import HARTREE_EV

    deck_paths = discover_inp_decks(target)
    parsed = [(q, parse_inp_file(p)) for q, p in deck_paths]

    if len(parsed) == 1:
        _, ir = parsed[0]
        res = execute_single_deck(ir, device=device, omp_threads=omp_threads, te_grid_ev=te_grid_ev)
        ions_sorted = [pkg for _, pkg in sorted(res["ions_by_nele"].items(), reverse=True)]
        pkg = MultiIonPackage.from_ions(
            ions_sorted,
            rr_tables=res["rr_tables"],
            ai_tables=res["ai_tables"],
            ce_tables=res["ce_tables"],
            ci_tables=res["ci_tables"],
            metadata={"mode": "single_deck", "source_path": ir.source_path, "elapsed_s": res["elapsed_s"]},
        )
        closure = pkg.verify_thermodynamic_closure(tol_ev=1e-13)
        if not closure["passed"]:
            raise RuntimeError(f"Thermodynamic closure failed on {ir.source_path}: {closure}")
        return pkg

    # Multi-deck element ladder: each deck q owns canonical home ion NELE_home
    deck_results: List[Tuple[Optional[int], Dict[str, Any]]] = []
    for q, ir in parsed:
        res = execute_single_deck(ir, device=device, omp_threads=omp_threads, te_grid_ev=te_grid_ev)
        deck_results.append((q, res))

    canonical_ions: Dict[int, Any] = {}
    in_deck_diag: Dict[str, Any] = {}

    for q, res in deck_results:
        neles_desc = sorted(res["ions_by_nele"].keys(), reverse=True)
        nele_home = neles_desc[0]
        canonical_ions[nele_home] = res["ions_by_nele"][nele_home]
        home_lev = canonical_ions[nele_home].levels

        # Record raw in-deck Koopmans/frozen-potential thresholds before ΔSCF unification
        iv_indeck = None
        if res["rr_tables"] and res["rr_tables"][0].n_channels > 0:
            rr0 = res["rr_tables"][0]
            g_mask = rr0.bound_idx == 0
            if np.any(g_mask):
                iv_indeck = float(np.min(rr0.eth_ev[g_mask]))
        in_deck_diag[str(q if q is not None else nele_home)] = {
            "nele_home": int(nele_home),
            "e_ground_ev": float(np.min(home_lev.energy_ha) * HARTREE_EV),
            "iv_indeck_ev": iv_indeck,
            "elapsed_s": float(res["elapsed_s"]),
        }

    # Include highest residual ion (e.g. bare nucleus NELE=0 from H-like deck)
    last_ions = deck_results[-1][1]["ions_by_nele"]
    for nele_r, pkg_r in last_ions.items():
        if nele_r not in canonical_ions:
            canonical_ions[nele_r] = pkg_r

    all_rr: List[Any] = []
    all_ai: List[Any] = []
    all_ce: List[Any] = []
    all_ci: List[Any] = []
    remap_shifts_ev: Dict[str, float] = {}

    for q, res in deck_results:
        neles_desc = sorted(res["ions_by_nele"].keys(), reverse=True)
        nele_home = neles_desc[0]
        all_ce.extend(res["ce_tables"])
        if len(neles_desc) < 2:
            continue
        nele_free = neles_desc[1]
        home_lev = canonical_ions[nele_home].levels
        resid_lev = res["ions_by_nele"][nele_free].levels
        canon_free_lev = canonical_ions[nele_free].levels

        if resid_lev is canon_free_lev:
            all_rr.extend(res["rr_tables"])
            all_ai.extend(res["ai_tables"])
            all_ci.extend(res["ci_tables"])
        else:
            remap, max_shift_ev = _bijective_level_map(resid_lev, canon_free_lev)
            remap_shifts_ev[f"nele_{nele_free}_from_q{q}"] = max_shift_ev
            rr_m, ai_m, ci_m = _remap_cross_ion_tables_to_canonical(
                home_lev,
                resid_lev,
                canon_free_lev,
                remap,
                res["rr_tables"],
                res["ai_tables"],
                res["ci_tables"],
                device=device,
            )
            all_rr.extend(rr_m)
            all_ai.extend(ai_m)
            all_ci.extend(ci_m)

    ions_ordered = [pkg for _, pkg in sorted(canonical_ions.items(), reverse=True)]
    multi = MultiIonPackage.from_ions(
        ions_ordered,
        rr_tables=all_rr,
        ai_tables=all_ai,
        ce_tables=all_ce,
        ci_tables=all_ci,
        metadata={
            "mode": "multi_deck_dscf_ladder",
            "source_dir": str(target),
            "n_decks": len(deck_results),
            "in_deck_diagnostics": in_deck_diag,
            "orbital_relaxation_max_rel_shift_ev": remap_shifts_ev,
        },
    )
    closure = multi.verify_thermodynamic_closure(tol_ev=1e-13)
    if not closure["passed"]:
        raise RuntimeError(f"Thermodynamic closure failed on unified ladder {target}: {closure}")
    return multi


def _parse_te_grid_spec(spec: Optional[str]) -> Optional[np.ndarray]:
    if not spec or spec.strip().lower() == "none":
        return None
    parts = [float(x) for x in spec.split(",")]
    if len(parts) == 3:
        t_min, t_max, n_pts = parts[0], parts[1], int(round(parts[2]))
        return np.geomspace(t_min, t_max, n_pts)
    return np.asarray(parts, dtype=np.float64)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert FAC .inp recipes to gFAC Python scripts or execute directly to .npz."
    )
    ap.add_argument("target", help="Path to a single .inp deck or a recipe directory (e.g. scripts/0_fac_recipes/Ne)")
    ap.add_argument("--to-py", action="store_true", help="Emit standalone GFacSession Python script (no solver run)")
    ap.add_argument("-o", "--out-py", default=None, help="Output .py path for --to-py (default: stdout)")
    ap.add_argument("--run", action="store_true", help="Execute recipe(s) on GPU via gfac and save MultiIonPackage .npz")
    ap.add_argument("--out", default=None, help="Output .npz path when --run is set")
    ap.add_argument("--device", default="cuda", help="Compute device for --run ('cuda' or 'cpu')")
    ap.add_argument("--omp", type=int, default=4, help="OpenMP threads for C angular/prep stages")
    ap.add_argument(
        "--te-grid",
        default="10,10000,64",
        help="Electron temperature grid 'tmin_ev,tmax_ev,npts' (log-spaced) or 'none' for GPU Maxwell folding",
    )
    args = ap.parse_args(argv)

    target_path = Path(args.target)
    if not args.to_py and not args.run:
        ap.error("Specify at least one of --to-py or --run")

    if args.to_py:
        decks = [(q, parse_inp_file(p)) for q, p in discover_inp_decks(target_path)]
        code = render_deck_to_python(decks)
        if args.out_py:
            Path(args.out_py).write_text(code, encoding="utf-8")
            print(f"[convert_inp_to_gfac] Wrote Python script ({len(decks)} deck(s)) -> {args.out_py}")
        else:
            sys.stdout.write(code)

    if args.run:
        if not args.out:
            ap.error("--run requires --out <output.npz>")
        te_grid = _parse_te_grid_spec(args.te_grid)
        t0 = time.perf_counter()
        multi = run_recipes_to_multi_ion(
            target_path,
            device=args.device,
            omp_threads=args.omp,
            te_grid_ev=te_grid,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        multi.save(out_p)
        dt = time.perf_counter() - t0
        closure = multi.verify_thermodynamic_closure(tol_ev=1e-13)
        print(
            f"[convert_inp_to_gfac] Saved {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {dt:.2f}s | "
            f"ions={len(multi.nele_list)}, levels={multi.global_level_id.size:,}, "
            f"RR={sum(t.n_channels for t in multi.rr_tables):,}, "
            f"AI={sum(t.n_channels for t in multi.ai_tables):,}, "
            f"CE={sum(t.n_channels for t in multi.ce_tables):,}, "
            f"CI={sum(t.n_channels for t in multi.ci_tables):,}, "
            f"max_cycle_residual={closure['max_cycle_residual_ev']:.2e} eV"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
