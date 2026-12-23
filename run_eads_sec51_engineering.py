"""
Section 5.1: Classical Continuous Constrained Engineering Design Benchmarks
===========================================================================
Evaluates EADS against the same 9 peer optimizers from Section 4
(JADE, SaDE, SHADE, CoBiDE, L-SHADE, LSHADE-cnEpSin, GSKA, jSO, IPOP-CMA-ES) on 5 classical
continuous constrained mechanical engineering design problems:
  1. WBD  : Welded Beam Design (D = 4, 7 inequality constraints)
  2. PVD  : Pressure Vessel Design - continuous relaxation (D = 4, 4 constraints)
  3. TCSD : Tension/Compression Spring Design (D = 3, 4 constraints)
  4. SRD  : Speed Reducer Design (D = 7, 11 constraints)
  5. TBTD : Three-Bar Truss Design (D = 2, 3 constraints)

Constraint handling:
  Scale-normalized exact exterior penalty function (linear + quadratic terms)
  shared identically across all 10 optimizers. Post-run evaluation audits exact
  raw objective values f(x), exact raw constraint values g_m(x), maximum
  violation max(0, max_m g_m(x)), and feasibility rate (FR%) across N_RUNS.

Outputs (saved under ./sec51_engineering_results/ by default):
  - Per-(problem, algorithm) JSON checkpoints for safe resume
  - sec51_compact_summary.json  (compact JSON for manuscript table/text sync)
  - sec51_summary_table.txt     (formatted text summary with Wilcoxon & Friedman)
  - sec51_convergence.pdf       (SciencePlots-styled convergence curves)

Usage:
  python run_eads_sec51_engineering.py --self-test
  python run_eads_sec51_engineering.py
  python run_eads_sec51_engineering.py --n-runs 30 --pop-size 50 --epoch 600
"""

import argparse
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Prevent thread oversubscription inside multiprocessing workers
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy import stats


# ==============================================================================
# 1. Classical Continuous Constrained Engineering Design Problems
# ==============================================================================
class EngineeringProblem:
    """Base interface for continuous constrained engineering design problems."""

    code = ""
    name = ""
    ndim = 0
    n_constraints = 0
    lb = None
    ub = None
    var_names = ()
    f_ref = 1.0
    known_best_x = None
    known_best_f = None

    def evaluate_raw(self, x):
        """Return (raw_objective: float, raw_constraints: np.ndarray, norm_constraints: np.ndarray)."""
        raise NotImplementedError

    def penalized_objective(self, x, penalty_coeff=1e6):
        """Scale-normalized exact exterior penalty (linear + quadratic violation)."""
        x_arr = np.asarray(x, dtype=float)
        f_val, _, g_norm = self.evaluate_raw(x_arr)
        viol = np.maximum(0.0, g_norm)
        pen = penalty_coeff * max(1.0, abs(self.f_ref)) * (np.sum(viol) + np.sum(viol ** 2))
        val = float(f_val + pen)
        if not np.isfinite(val):
            return 1e30
        return val

    def audit_solution(self, x, tol=1e-6):
        """Audit exact raw objective, constraint violations, and feasibility."""
        x_arr = np.asarray(x, dtype=float)
        f_val, g_raw, g_norm = self.evaluate_raw(x_arr)
        max_raw_viol = float(np.max(np.maximum(0.0, g_raw)))
        max_norm_viol = float(np.max(np.maximum(0.0, g_norm)))
        sum_norm_viol = float(np.sum(np.maximum(0.0, g_norm)))
        is_feasible = bool(max_norm_viol <= tol)
        return {
            "x": [float(v) for v in x_arr],
            "raw_objective": float(f_val),
            "raw_constraints": [float(v) for v in g_raw],
            "norm_constraints": [float(v) for v in g_norm],
            "max_raw_violation": max_raw_viol,
            "max_norm_violation": max_norm_viol,
            "sum_norm_violation": sum_norm_viol,
            "is_feasible": is_feasible,
        }


class WeldedBeamDesign(EngineeringProblem):
    """
    Welded Beam Design (WBD) - Coello Coello (2000) / IEEE CEC-2020 RC18 standard.
    Variables: x = [h, l, t, b]
    Known continuous optimum: f* = 1.7248523 at [0.20572964, 3.47048867, 9.03662391, 0.20572964].
    """

    code = "WBD"
    name = "Welded Beam Design"
    ndim = 4
    n_constraints = 7
    lb = np.array([0.1, 0.1, 0.1, 0.1], dtype=float)
    ub = np.array([2.0, 10.0, 10.0, 2.0], dtype=float)
    var_names = ("h", "l", "t", "b")
    f_ref = 1.7248523
    known_best_x = np.array([0.20572964, 3.47048867, 9.03662391, 0.20572964], dtype=float)
    known_best_f = 1.7248523

    def evaluate_raw(self, x):
        x1, x2, x3, x4 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        P = 6000.0
        L = 14.0
        E = 30.0e6
        G = 12.0e6
        tau_max = 13600.0
        sigma_max = 30000.0
        delta_max = 0.25

        f = 1.10471 * (x1 ** 2) * x2 + 0.04811 * x3 * x4 * (14.0 + x2)

        tau_p = P / (math.sqrt(2.0) * x1 * x2)
        M = P * (L + x2 / 2.0)
        R = math.sqrt((x2 ** 2) / 4.0 + ((x1 + x3) / 2.0) ** 2)
        J = 2.0 * (math.sqrt(2.0) * x1 * x2 * ((x2 ** 2) / 12.0 + ((x1 + x3) / 2.0) ** 2))
        tau_pp = M * R / J
        tau = math.sqrt(tau_p ** 2 + 2.0 * tau_p * tau_pp * (x2 / (2.0 * R)) + tau_pp ** 2)

        sigma = 6.0 * P * L / (x4 * (x3 ** 2))
        delta = 4.0 * P * (L ** 3) / (E * (x3 ** 3) * x4)
        Pc = (
            4.013 * E * math.sqrt((x3 ** 2) * (x4 ** 6) / 36.0) / (L ** 2)
        ) * (1.0 - (x3 / (2.0 * L)) * math.sqrt(E / (4.0 * G)))

        g_raw = np.array([
            tau - tau_max,
            sigma - sigma_max,
            x1 - x4,
            0.10471 * (x1 ** 2) + 0.04811 * x3 * x4 * (14.0 + x2) - 5.0,
            0.125 - x1,
            delta - delta_max,
            P - Pc,
        ], dtype=float)

        g_norm = np.array([
            (tau - tau_max) / tau_max,
            (sigma - sigma_max) / sigma_max,
            x1 - x4,
            (0.10471 * (x1 ** 2) + 0.04811 * x3 * x4 * (14.0 + x2) - 5.0) / 5.0,
            (0.125 - x1) / 0.125,
            (delta - delta_max) / delta_max,
            (P - Pc) / P,
        ], dtype=float)

        return float(f), g_raw, g_norm


class PressureVesselDesign(EngineeringProblem):
    """
    Pressure Vessel Design (PVD) - continuous relaxation.
    Variables: x = [T_s, T_h, R, L]
    Known continuous optimum: f* = 5885.33277 at [0.77816864, 0.38464916, 40.31961872, 200.0].
    """

    code = "PVD"
    name = "Pressure Vessel Design (Continuous)"
    ndim = 4
    n_constraints = 4
    lb = np.array([0.0625, 0.0625, 10.0, 10.0], dtype=float)
    ub = np.array([6.1875, 6.1875, 200.0, 200.0], dtype=float)
    var_names = ("T_s", "T_h", "R", "L")
    f_ref = 5885.3328
    known_best_x = np.array([0.77816864, 0.38464916, 40.31961872, 200.0], dtype=float)
    known_best_f = 5885.33277

    def evaluate_raw(self, x):
        x1, x2, x3, x4 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        f = (
            0.6224 * x1 * x3 * x4
            + 1.7781 * x2 * (x3 ** 2)
            + 3.1661 * (x1 ** 2) * x4
            + 19.84 * (x1 ** 2) * x3
        )
        g1 = -x1 + 0.0193 * x3
        g2 = -x2 + 0.00954 * x3
        g3 = -math.pi * (x3 ** 2) * x4 - (4.0 / 3.0) * math.pi * (x3 ** 3) + 1296000.0
        g4 = x4 - 240.0

        g_raw = np.array([g1, g2, g3, g4], dtype=float)
        g_norm = np.array([g1, g2, g3 / 1296000.0, g4 / 240.0], dtype=float)
        return float(f), g_raw, g_norm


class TensionCompressionSpringDesign(EngineeringProblem):
    """
    Tension/Compression Spring Design (TCSD).
    Variables: x = [d, D, N]
    Known continuous optimum: f* = 0.01266523 at [0.05168906, 0.35671774, 11.28896595].
    """

    code = "TCSD"
    name = "Tension/Compression Spring Design"
    ndim = 3
    n_constraints = 4
    lb = np.array([0.05, 0.25, 2.0], dtype=float)
    ub = np.array([2.0, 1.3, 15.0], dtype=float)
    var_names = ("d", "D", "N")
    f_ref = 0.01266523
    known_best_x = np.array([0.05168906, 0.35671774, 11.28896595], dtype=float)
    known_best_f = 0.01266523

    def evaluate_raw(self, x):
        x1, x2, x3 = float(x[0]), float(x[1]), float(x[2])
        f = (x3 + 2.0) * x2 * (x1 ** 2)

        denom_g2 = 12566.0 * (x2 * (x1 ** 3) - (x1 ** 4))
        if abs(denom_g2) < 1e-18:
            g2 = 1e6
        else:
            g2 = (4.0 * (x2 ** 2) - x1 * x2) / denom_g2 + 1.0 / (5108.0 * (x1 ** 2)) - 1.0

        g1 = 1.0 - ((x2 ** 3) * x3) / (71785.0 * (x1 ** 4))
        g3 = 1.0 - (140.45 * x1) / ((x2 ** 2) * x3)
        g4 = (x1 + x2) / 1.5 - 1.0

        g_raw = np.array([g1, g2, g3, g4], dtype=float)
        return float(f), g_raw, g_raw.copy()


class SpeedReducerDesign(EngineeringProblem):
    """
    Speed Reducer Design (SRD) - Golinski (1973) / IEEE CEC-2020 RC15 standard.
    Variables: x = [b, m, z, l1, l2, d1, d2]
    Known optimum: f* = 2994.471066 at [3.5, 0.7, 17.0, 7.3, 7.71531991, 3.35021467, 5.28665446].
    """

    code = "SRD"
    name = "Speed Reducer Design"
    ndim = 7
    n_constraints = 11
    lb = np.array([2.6, 0.7, 17.0, 7.3, 7.3, 2.9, 5.0], dtype=float)
    ub = np.array([3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5], dtype=float)
    var_names = ("b", "m", "z", "l1", "l2", "d1", "d2")
    f_ref = 2994.4711
    known_best_x = np.array([3.5, 0.7, 17.0, 7.3, 7.71531991, 3.35021467, 5.28665446], dtype=float)
    known_best_f = 2994.471066

    def evaluate_raw(self, x):
        x1, x2, x3, x4, x5, x6, x7 = [float(v) for v in x]
        f = (
            0.7854 * x1 * (x2 ** 2) * (3.3333 * (x3 ** 2) + 14.9334 * x3 - 43.0934)
            - 1.508 * x1 * (x6 ** 2 + x7 ** 2)
            + 7.4777 * (x6 ** 3 + x7 ** 3)
            + 0.7854 * (x4 * (x6 ** 2) + x5 * (x7 ** 2))
        )

        g_raw = np.array([
            27.0 / (x1 * (x2 ** 2) * x3) - 1.0,
            397.5 / (x1 * (x2 ** 2) * (x3 ** 2)) - 1.0,
            1.93 * (x4 ** 3) / (x2 * x3 * (x6 ** 4)) - 1.0,
            1.93 * (x5 ** 3) / (x2 * x3 * (x7 ** 4)) - 1.0,
            math.sqrt((745.0 * x4 / (x2 * x3)) ** 2 + 16.9e6) / (110.0 * (x6 ** 3)) - 1.0,
            math.sqrt((745.0 * x5 / (x2 * x3)) ** 2 + 157.5e6) / (85.0 * (x7 ** 3)) - 1.0,
            (x2 * x3) / 40.0 - 1.0,
            (5.0 * x2) / x1 - 1.0,
            x1 / (12.0 * x2) - 1.0,
            (1.5 * x6 + 1.9) / x4 - 1.0,
            (1.1 * x7 + 1.9) / x5 - 1.0,
        ], dtype=float)
        return float(f), g_raw, g_raw.copy()


class ThreeBarTrussDesign(EngineeringProblem):
    """
    Three-Bar Truss Design (TBTD).
    Variables: x = [A1, A2]
    Known optimum: f* = 263.8958434 at [0.78867513, 0.40824829].
    """

    code = "TBTD"
    name = "Three-Bar Truss Design"
    ndim = 2
    n_constraints = 3
    lb = np.array([1e-6, 1e-6], dtype=float)
    ub = np.array([1.0, 1.0], dtype=float)
    var_names = ("A1", "A2")
    f_ref = 263.8958
    known_best_x = np.array([0.78867513, 0.40824829], dtype=float)
    known_best_f = 263.8958434

    def evaluate_raw(self, x):
        x1, x2 = float(x[0]), float(x[1])
        L = 100.0
        P = 2.0
        sigma = 2.0

        f = (2.0 * math.sqrt(2.0) * x1 + x2) * L
        denom12 = math.sqrt(2.0) * (x1 ** 2) + 2.0 * x1 * x2
        denom3 = math.sqrt(2.0) * x2 + x1

        g1 = ((math.sqrt(2.0) * x1 + x2) / denom12) * P - sigma
        g2 = (x2 / denom12) * P - sigma
        g3 = (1.0 / denom3) * P - sigma

        g_raw = np.array([g1, g2, g3], dtype=float)
        g_norm = g_raw / sigma
        return float(f), g_raw, g_norm


PROBLEMS_REGISTRY = {
    "WBD": WeldedBeamDesign,
    "PVD": PressureVesselDesign,
    "TCSD": TensionCompressionSpringDesign,
    "SRD": SpeedReducerDesign,
    "TBTD": ThreeBarTrussDesign,
}


# ==============================================================================
# 2. Optimizer Registry (Exact Match to Section 4 Main Benchmark Suite)
# ==============================================================================
def load_optimizer_registry():
    """Import mealpy and local eads_test, returning ordered algorithm dict."""
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    try:
        from mealpy import FloatVar
        from mealpy.evolutionary_based import DE, SHADE
        from mealpy.human_based import GSKA
        from mealpy.sota_based import LSHADEcnEpSin
        from eads_test import EADS, CoBiDE, jSO, IPOP_CMA_ES
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import mealpy/eads_test under Python executable: {sys.executable}\n"
            f"Ensure eads_test.py is in the current directory and mealpy is installed.\n"
            f"Original traceback:\n{traceback.format_exc()}"
        ) from exc

    lshade_cls = (
        SHADE.DevL_SHADE
        if hasattr(SHADE, "DevL_SHADE")
        else (SHADE.OriginalL_SHADE if hasattr(SHADE, "OriginalL_SHADE") else SHADE.L_SHADE)
    )
    gska_cls = GSKA.DevGSKA if hasattr(GSKA, "DevGSKA") else GSKA.OriginalGSKA
    sade_cls = DE.SADE if hasattr(DE, "SADE") else DE.SaDE

    algs = {
        "JADE": DE.JADE,
        "SaDE": sade_cls,
        "SHADE": SHADE.OriginalSHADE,
        "CoBiDE": CoBiDE,
        "L-SHADE": lshade_cls,
        "LSHADE-cnEpSin": LSHADEcnEpSin.OriginalLSHADEcnEpSin,
        "GSKA": gska_cls,
        "jSO": jSO,
        "IPOP-CMA-ES": IPOP_CMA_ES,
        "EADS": EADS,
    }
    return algs, FloatVar, EADS


def instantiate_optimizer(alg_name, alg_cls, eads_cls, epoch, pop_size):
    """Instantiate optimizer with exact Section 4 hyperparameters."""
    if alg_name == "EADS" or (isinstance(alg_cls, type) and issubclass(alg_cls, eads_cls)):
        return alg_cls(epoch=epoch, pop_size=pop_size, H=4, arc_rate=1.0, s2_mode="v14_champion")
    return alg_cls(epoch=epoch, pop_size=pop_size)


# ==============================================================================
# 3. Single (Problem x Algorithm) Multiprocessing Worker
# ==============================================================================
def evaluate_pair_worker(task_args):
    """Run N_RUNS independent trials for one (problem, algorithm) pair and save JSON."""
    (
        prob_code,
        alg_name,
        epoch,
        pop_size,
        n_runs,
        penalty_coeff,
        feas_tol,
        results_dir,
        skip_existing,
    ) = task_args

    os.makedirs(results_dir, exist_ok=True)
    safe_alg = alg_name.replace("/", "_").replace(" ", "_")
    json_path = os.path.join(results_dir, f"{prob_code}__{safe_alg}.json")

    if skip_existing and os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                cached.get("problem_code") == prob_code
                and cached.get("alg_name") == alg_name
                and cached.get("n_runs") == n_runs
                and cached.get("epoch") == epoch
                and cached.get("pop_size") == pop_size
                and "runs" in cached
                and len(cached["runs"]) == n_runs
            ):
                return prob_code, alg_name, json_path, cached, 0.0, True
        except Exception:
            pass

    algs, FloatVar, eads_cls = load_optimizer_registry()
    alg_cls = algs[alg_name]
    problem = PROBLEMS_REGISTRY[prob_code]()

    t0 = time.time()
    fe_axis = [int((ep + 1) * pop_size) for ep in range(epoch)]

    def obj_func(x):
        return problem.penalized_objective(x, penalty_coeff=penalty_coeff)

    prob_dict = {
        "obj_func": obj_func,
        "bounds": FloatVar(lb=problem.lb.tolist(), ub=problem.ub.tolist(), name="x"),
        "minmax": "min",
        "log_to": None,
    }

    runs_detail = []
    penalized_fits = []
    raw_objectives = []
    feasible_flags = []
    run_curves = []

    for r in range(n_runs):
        seed_val = r * 100 + 7
        np.random.seed(seed_val)
        model = instantiate_optimizer(alg_name, alg_cls, eads_cls, epoch=epoch, pop_size=pop_size)
        g_best = model.solve(prob_dict, seed=seed_val)

        x_best = np.asarray(g_best.solution, dtype=float)
        pen_fit = float(g_best.target.fitness)
        audit = problem.audit_solution(x_best, tol=feas_tol)

        curve = [float(v) for v in model.history.list_global_best_fit]
        if len(curve) == 0:
            curve = [pen_fit] * epoch
        elif len(curve) < epoch:
            curve = curve + [curve[-1]] * (epoch - len(curve))
        elif len(curve) > epoch:
            curve = curve[:epoch]

        penalized_fits.append(pen_fit)
        raw_objectives.append(audit["raw_objective"])
        feasible_flags.append(audit["is_feasible"])
        run_curves.append(curve)

        runs_detail.append({
            "run_id": r + 1,
            "seed": int(seed_val),
            "penalized_fitness": pen_fit,
            **audit,
        })

    elapsed = time.time() - t0
    pen_arr = np.asarray(penalized_fits, dtype=float)
    raw_arr = np.asarray(raw_objectives, dtype=float)
    feas_mask = np.asarray(feasible_flags, dtype=bool)
    curves_arr = np.asarray(run_curves, dtype=float)

    # Identify best feasible solution (or lowest violation if none feasible)
    if np.any(feas_mask):
        feas_indices = np.where(feas_mask)[0]
        best_idx = int(feas_indices[np.argmin(raw_arr[feas_indices])])
        feas_raw = raw_arr[feas_indices]
        summary_stats = {
            "feasibility_rate_pct": float(100.0 * np.mean(feas_mask)),
            "n_feasible": int(np.sum(feas_mask)),
            "best": float(np.min(feas_raw)),
            "mean": float(np.mean(feas_raw)),
            "std": float(np.std(feas_raw, ddof=1)) if len(feas_raw) > 1 else 0.0,
            "median": float(np.median(feas_raw)),
            "worst": float(np.max(feas_raw)),
            "penalized_mean": float(np.mean(pen_arr)),
            "penalized_std": float(np.std(pen_arr, ddof=1)) if len(pen_arr) > 1 else 0.0,
        }
    else:
        viols = np.array([d["sum_norm_violation"] for d in runs_detail], dtype=float)
        best_idx = int(np.argmin(viols))
        summary_stats = {
            "feasibility_rate_pct": 0.0,
            "n_feasible": 0,
            "best": float(pen_arr[best_idx]),
            "mean": float(np.mean(pen_arr)),
            "std": float(np.std(pen_arr, ddof=1)) if len(pen_arr) > 1 else 0.0,
            "median": float(np.median(pen_arr)),
            "worst": float(np.max(pen_arr)),
            "penalized_mean": float(np.mean(pen_arr)),
            "penalized_std": float(np.std(pen_arr, ddof=1)) if len(pen_arr) > 1 else 0.0,
        }

    record = {
        "problem_code": prob_code,
        "problem_name": problem.name,
        "ndim": problem.ndim,
        "n_constraints": problem.n_constraints,
        "var_names": list(problem.var_names),
        "known_best_f": float(problem.known_best_f),
        "alg_name": alg_name,
        "epoch": int(epoch),
        "pop_size": int(pop_size),
        "max_fes": int(epoch * pop_size),
        "n_runs": int(n_runs),
        "penalty_coeff": float(penalty_coeff),
        "feas_tol": float(feas_tol),
        "elapsed_sec": float(elapsed),
        "summary": summary_stats,
        "best_solution": runs_detail[best_idx],
        "fe_axis": fe_axis,
        "median_curve": [float(v) for v in np.median(curves_arr, axis=0)],
        "mean_curve": [float(v) for v in np.mean(curves_arr, axis=0)],
        "runs": runs_detail,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    return prob_code, alg_name, json_path, record, elapsed, False


# ==============================================================================
# 4. Statistical Aggregation, Compact Summary, and SciencePlots Figure
# ==============================================================================
def paired_wilcoxon(eads_vals, peer_vals, alpha=0.05):
    """Two-sided paired Wilcoxon signed-rank test (EADS vs. peer; lower is better)."""
    a = np.asarray(eads_vals, dtype=float)
    b = np.asarray(peer_vals, dtype=float)
    diff = a - b
    if np.all(np.abs(diff) <= 1e-12):
        return 1.0, "="
    try:
        _, p_val = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        p_val = float(p_val)
    except Exception:
        p_val = 1.0
    if p_val < alpha:
        sym = "+" if np.mean(a) < np.mean(b) else "-"
    else:
        sym = "="
    return p_val, sym


def aggregate_and_report(records_map, problem_codes, alg_names, results_dir, usetex=False):
    """Build compact JSON summary, formatted text table, and convergence PDF."""
    compact = {
        "problems": problem_codes,
        "algorithms": alg_names,
        "per_problem": {},
        "wilcoxon_eads_vs_peers": {},
        "friedman_ranks": {},
    }

    rank_matrix = []
    win_tie_loss = {alg: [0, 0, 0] for alg in alg_names if alg != "EADS"}

    lines = []
    lines.append("=" * 110)
    lines.append("Section 5.1: Classical Continuous Constrained Engineering Design Benchmarks")
    lines.append("=" * 110)

    for pcode in problem_codes:
        prob_cls = PROBLEMS_REGISTRY[pcode]
        compact["per_problem"][pcode] = {
            "name": prob_cls.name,
            "ndim": prob_cls.ndim,
            "n_constraints": prob_cls.n_constraints,
            "known_best_f": float(prob_cls.known_best_f),
            "results": {},
        }

        eads_rec = records_map.get((pcode, "EADS"))
        eads_pen = [r["penalized_fitness"] for r in eads_rec["runs"]] if eads_rec else None

        # Rank algorithms on this problem by penalized_mean (strictly penalizes infeasibility)
        row_scores = []
        for alg in alg_names:
            rec = records_map[(pcode, alg)]
            row_scores.append(rec["summary"]["penalized_mean"])
        row_ranks = stats.rankdata(row_scores, method="average")
        rank_matrix.append(row_ranks)

        lines.append(
            f"\n[{pcode}] {prob_cls.name} (D={prob_cls.ndim}, m={prob_cls.n_constraints}, "
            f"known f*={prob_cls.known_best_f:.6g})"
        )
        lines.append(
            f"{'Algorithm':<16} {'Best':>14} {'Mean':>14} {'Std':>12} "
            f"{'Worst':>14} {'FR(%)':>7} {'p-val':>10} {'Sig':>4} {'Rank':>6}"
        )
        lines.append("-" * 110)

        for idx, alg in enumerate(alg_names):
            rec = records_map[(pcode, alg)]
            s = rec["summary"]
            if alg == "EADS" or eads_pen is None:
                p_val, sym = None, "--"
            else:
                peer_pen = [r["penalized_fitness"] for r in rec["runs"]]
                p_val, sym = paired_wilcoxon(eads_pen, peer_pen)
                if sym == "+":
                    win_tie_loss[alg][0] += 1
                elif sym == "=":
                    win_tie_loss[alg][1] += 1
                else:
                    win_tie_loss[alg][2] += 1

            compact["per_problem"][pcode]["results"][alg] = {
                **s,
                "friedman_rank": float(row_ranks[idx]),
                "wilcoxon_p": p_val,
                "wilcoxon_sym": sym,
                "best_x": rec["best_solution"]["x"],
                "best_max_raw_violation": rec["best_solution"]["max_raw_violation"],
                "best_max_norm_violation": rec["best_solution"]["max_norm_violation"],
                "best_is_feasible": rec["best_solution"]["is_feasible"],
                "elapsed_sec": rec["elapsed_sec"],
            }

            p_str = f"{p_val:.2e}" if p_val is not None else "--"
            lines.append(
                f"{alg:<16} {s['best']:>14.6e} {s['mean']:>14.6e} {s['std']:>12.3e} "
                f"{s['worst']:>14.6e} {s['feasibility_rate_pct']:>6.1f}% {p_str:>10} "
                f"{sym:>4} {row_ranks[idx]:>6.2f}"
            )

    rank_matrix = np.asarray(rank_matrix, dtype=float)
    mean_ranks = np.mean(rank_matrix, axis=0)

    lines.append("\n" + "=" * 110)
    lines.append("Aggregate Friedman Average Rank & Paired Wilcoxon (+ / = / -) Summary (EADS vs. Peers)")
    lines.append("=" * 110)
    for idx, alg in enumerate(alg_names):
        compact["friedman_ranks"][alg] = float(mean_ranks[idx])
        if alg != "EADS":
            w, t, l = win_tie_loss[alg]
            compact["wilcoxon_eads_vs_peers"][alg] = {"win": w, "tie": t, "loss": l}
            wtl_str = f"{w} / {t} / {l}"
        else:
            wtl_str = "Reference"
        lines.append(f"{alg:<16}  Friedman Rank: {mean_ranks[idx]:.2f}   |   EADS vs. Peer: {wtl_str}")

    summary_txt_path = os.path.join(results_dir, "sec51_summary_table.txt")
    compact_json_path = os.path.join(results_dir, "sec51_compact_summary.json")

    with open(summary_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(compact_json_path, "w", encoding="utf-8") as f:
        json.dump(compact, f, indent=2)

    print("\n".join(lines))
    print(f"\nSaved compact JSON : {compact_json_path}")
    print(f"Saved text summary : {summary_txt_path}")

    # Generate SciencePlots convergence figure
    try:
        plot_convergence_grid(records_map, problem_codes, alg_names, results_dir, usetex=usetex)
    except Exception as exc:
        print(f"[Warning] Skipped convergence figure generation: {exc}")


def plot_convergence_grid(records_map, problem_codes, alg_names, results_dir, usetex=False):
    """Plot median penalized convergence curves across the 5 engineering benchmarks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science"] if usetex else ["science", "no-latex"])
    except Exception:
        pass

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    n_probs = len(problem_codes)
    fig, axes = plt.subplots(1, n_probs, figsize=(3.2 * n_probs, 2.9), dpi=300)
    if n_probs == 1:
        axes = [axes]

    palette = {
        "JADE": "#1f77b4",
        "SaDE": "#ff7f0e",
        "SHADE": "#2ca02c",
        "CoBiDE": "#9467bd",
        "L-SHADE": "#8c564b",
        "LSHADE-cnEpSin": "#e377c2",
        "GSKA": "#7f7f7f",
        "jSO": "#008b8b",
        "IPOP-CMA-ES": "#bcbd22",
        "EADS": "#d62728",
    }

    for ax, pcode in zip(axes, problem_codes):
        for alg in alg_names:
            rec = records_map[(pcode, alg)]
            fe = np.asarray(rec["fe_axis"], dtype=float)
            med = np.asarray(rec["median_curve"], dtype=float)
            is_eads = alg == "EADS"
            ax.plot(
                fe,
                med,
                label=alg,
                color=palette.get(alg, "#333333"),
                linewidth=1.8 if is_eads else 1.0,
                linestyle="-" if is_eads else "--",
                zorder=10 if is_eads else 3,
            )
        ax.set_title(f"{pcode} ($D={PROBLEMS_REGISTRY[pcode].ndim}$)", fontsize=9)
        ax.set_xlabel("FEs", fontsize=8)
        ax.set_yscale("log")
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle=":", alpha=0.35)

    axes[0].set_ylabel("Median Penalized Objective", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
        ncol=min(8, len(alg_names)),
        frameon=False,
        fontsize=7.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_pdf = os.path.join(results_dir, "sec51_convergence.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure       : {out_pdf}")


# ==============================================================================
# 5. Built-in Mathematical Self-Test
# ==============================================================================
def run_self_test():
    """Verify all 5 benchmark equations against their literature-known optima."""
    print("Running mathematical self-test on all 5 engineering benchmarks...")
    all_ok = True
    for code, cls in PROBLEMS_REGISTRY.items():
        prob = cls()
        audit = prob.audit_solution(prob.known_best_x, tol=1e-4)
        rel_err = abs(audit["raw_objective"] - prob.known_best_f) / max(1e-12, abs(prob.known_best_f))
        ok = (rel_err < 1e-4) and audit["is_feasible"]
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] {code:<4} ({prob.name}): "
            f"f(x*)={audit['raw_objective']:.6f} (ref {prob.known_best_f:.6f}, rel_err={rel_err:.2e}), "
            f"max_norm_viol={audit['max_norm_violation']:.2e}"
        )
    if not all_ok:
        raise SystemExit("Self-test failed! Please inspect problem equations.")
    print("All 5 engineering benchmark formulations verified successfully.")


# ==============================================================================
# 6. CLI Entry Point
# ==============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Section 5.1 classical continuous constrained engineering benchmarks."
    )
    parser.add_argument("--self-test", action="store_true", help="Verify benchmark equations and exit.")
    parser.add_argument("--n-runs", type=int, default=30, help="Independent runs per (problem, algorithm). Default: 30.")
    parser.add_argument("--pop-size", type=int, default=50, help="Population size. Default: 50.")
    parser.add_argument("--epoch", type=int, default=600, help="Number of generations (FEs = pop_size * epoch). Default: 600.")
    parser.add_argument("--penalty", type=float, default=1e6, help="Scale-normalized exterior penalty multiplier. Default: 1e6.")
    parser.add_argument("--feas-tol", type=float, default=1e-6, help="Normalized constraint feasibility tolerance. Default: 1e-6.")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4), help="Max parallel worker processes.")
    parser.add_argument("--results-dir", type=str, default="sec51_engineering_results", help="Output directory.")
    parser.add_argument("--no-skip", action="store_true", help="Re-run even if matching JSON checkpoints already exist.")
    parser.add_argument("--problems", nargs="+", default=list(PROBLEMS_REGISTRY.keys()), choices=list(PROBLEMS_REGISTRY.keys()), help="Subset of problems to run.")
    parser.add_argument("--algs", nargs="+", default=None, help="Optional subset of algorithm names to run.")
    parser.add_argument("--usetex", action="store_true", help="Enable LaTeX text rendering in SciencePlots figure.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    # Always validate equations and dependencies upfront before spawning workers
    run_self_test()
    algs, _, _ = load_optimizer_registry()
    alg_names = list(algs.keys()) if args.algs is None else args.algs
    for a in alg_names:
        if a not in algs:
            raise ValueError(f"Unknown algorithm '{a}'. Available: {list(algs.keys())}")

    problem_codes = args.problems
    skip_existing = not args.no_skip
    max_fes = args.pop_size * args.epoch

    print(
        f"\nLaunching Section 5.1 benchmark suite: {len(problem_codes)} problems x {len(alg_names)} algorithms "
        f"x {args.n_runs} runs | Pop={args.pop_size}, Epoch={args.epoch} ({max_fes:,} FEs) | Workers={args.workers}"
    )

    tasks = [
        (
            pcode,
            alg,
            args.epoch,
            args.pop_size,
            args.n_runs,
            args.penalty,
            args.feas_tol,
            args.results_dir,
            skip_existing,
        )
        for pcode in problem_codes
        for alg in alg_names
    ]

    records_map = {}
    t_all = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(evaluate_pair_worker, t): (t[0], t[1]) for t in tasks}
        for idx, fut in enumerate(as_completed(future_map), start=1):
            pcode, alg, _, rec, elapsed, skipped = fut.result()
            records_map[(pcode, alg)] = rec
            tag = "CACHED" if skipped else f"{elapsed:5.1f}s"
            s = rec["summary"]
            print(
                f"  [{idx:02d}/{len(tasks):02d}] {pcode:<4} | {alg:<15} | {tag} | "
                f"Best={s['best']:.6e} | Mean={s['mean']:.6e} | FR={s['feasibility_rate_pct']:5.1f}%"
            )

    print(f"\nAll {len(tasks)} pairs completed in {time.time() - t_all:.1f}s.")
    aggregate_and_report(records_map, problem_codes, alg_names, args.results_dir, usetex=args.usetex)


if __name__ == "__main__":
    main()
