#!/usr/bin/env python3
"""
Step 2 Experimental Suite for the EADS Manuscript:
  1. Qualitative Search Diagnostics (Section 4.2 -> aux/fig2_diagnostics.pdf)
  2. Ablation Study of Core EADS Operators (Section 4.6 -> Table 6 / Table 8)
  3. Parameter Sensitivity Analysis (Section 4.7 -> Table 7 / Table 9)

Design guarantees:
  - Default ConfigurableEADS is bit-for-bit identical to EADS in eads_test.py.
  - Same paired random seeds (r * 100 + 7), IEEE CEC-2017 budgets (30D: N=100, G=600;
    50D: N=150, G=1000), 1e-8 zero-error truncation, and two-sided paired Wilcoxon test.
  - Per-(variant, function) JSON checkpointing with automatic resume (--skip-existing).
  - Reuses existing Full EADS JSONs from --existing-root if present (zero wasted compute).
  - Publication-quality SciencePlots styling for fig2_diagnostics.pdf (default no-latex,
    optional --usetex).

Usage examples:
  # 1) Fast (~20s): generate Figure 2 internal diagnostics first
  python run_eads_step2_experiments.py --mode diagnostics

  # 2) Run ablation study on CEC-2017 30D & 50D (reusing existing EADS results if in ".")
  python run_eads_step2_experiments.py --mode ablation --existing-root .

  # 3) Run parameter sensitivity analysis on CEC-2017 30D
  python run_eads_step2_experiments.py --mode sensitivity --existing-root .

  # 4) Run everything in one shot
  python run_eads_step2_experiments.py --mode all --existing-root .
"""

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Lock BLAS/OpenMP threads per worker process to prevent oversubscription
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

try:
    import scienceplots  # noqa: F401
    HAS_SCIENCEPLOTS = True
except ImportError:
    HAS_SCIENCEPLOTS = False

_BENCHMARK_IMPORT_ERR = None
try:
    from mealpy import FloatVar
    try:
        from mealpy import Optimizer
    except ImportError:
        from mealpy.optimizer import Optimizer
    from opfunu.cec_based import cec2017
    HAS_BENCHMARK_DEPS = True
except Exception as exc:
    HAS_BENCHMARK_DEPS = False
    Optimizer = object
    _BENCHMARK_IMPORT_ERR = traceback.format_exc()


# ==============================================================================
# Global Benchmark Configuration (Aligned with Table 3 of the Manuscript)
# ==============================================================================
CEC_ZERO_TOL = 1e-8
DEFAULT_N_RUNS = 30
DEFAULT_DIAG_RUNS = 10

DIM_BUDGETS = {
    30: {"epoch": 600, "pop_size": 100},
    50: {"epoch": 1000, "pop_size": 150},
}

CEC2017_FUNC_SPECS = [
    (1,  "F1: Shifted and Rotated Bent Cigar",           "F12017"),
    (2,  "F2: Shifted and Rotated Zakharov",             "F22017"),
    (3,  "F3: Shifted and Rotated Rosenbrock",           "F32017"),
    (4,  "F4: Shifted and Rotated Rastrigin",            "F42017"),
    (5,  "F5: Shifted and Rotated Schaffer F7",          "F52017"),
    (6,  "F6: Shifted and Rotated Lunacek Bi-Rastrigin", "F62017"),
    (7,  "F7: Shifted and Rotated Non-Cont. Rastrigin",  "F72017"),
    (8,  "F8: Shifted and Rotated Levy",                 "F82017"),
    (9,  "F9: Shifted and Rotated Schwefel",             "F92017"),
    (10, "F10: Hybrid Function 1",                       "F102017"),
    (11, "F11: Hybrid Function 2",                       "F112017"),
    (12, "F12: Hybrid Function 3",                       "F122017"),
    (13, "F13: Hybrid Function 4",                       "F132017"),
    (14, "F14: Hybrid Function 5",                       "F142017"),
    (15, "F15: Hybrid Function 6",                       "F152017"),
    (16, "F16: Hybrid Function 7",                       "F162017"),
    (17, "F17: Hybrid Function 8",                       "F172017"),
    (18, "F18: Hybrid Function 9",                       "F182017"),
    (19, "F19: Hybrid Function 10",                      "F192017"),
    (20, "F20: Composition Function 1",                  "F202017"),
    (21, "F21: Composition Function 2",                  "F212017"),
    (22, "F22: Composition Function 3",                  "F222017"),
    (23, "F23: Composition Function 4",                  "F232017"),
    (24, "F24: Composition Function 5",                  "F242017"),
    (25, "F25: Composition Function 6",                  "F252017"),
    (26, "F26: Composition Function 7",                  "F262017"),
    (27, "F27: Composition Function 8",                  "F272017"),
    (28, "F28: Composition Function 9",                  "F282017"),
    (29, "F29: Composition Function 10",                 "F292017"),
]

DIAGNOSTIC_FUNCS = [1, 4, 10, 20]

# Seven ablated variants + Full EADS baseline (matching Section 4.6)
ABLATION_VARIANTS = {
    "EADS (Full)":         {},
    "EADS-FullB":          {"use_full_eigen": True},
    "EADS-NoFullProbe":    {"enable_full_probe": False},
    "EADS-NoSparseProbe":  {"enable_sparse_probe": False},
    "EADS-SyncOnly":       {"replacement_mode": "sync"},
    "EADS-AsyncOnly":      {"replacement_mode": "async"},
    "EADS-WeightedMCR":    {"mcr_mode": "weighted"},
    "EADS-NoCauchy":       {"enable_cauchy": False},
}

# Five internal parameter sensitivity grids on CEC-2017 30D (matching Section 4.7)
SENSITIVITY_GRIDS = [
    {
        "param_key": "k_prin",
        "latex_name": r"Principal subspace rank $k_{\mathrm{prin}}$",
        "default": 2,
        "values": [1, 2, 3, 5, "D"],
        "kwargs_fn": lambda v: {"use_full_eigen": True} if v == "D" else {"k_prin": int(v)},
    },
    {
        "param_key": "rho_min",
        "latex_name": r"Spectral gate $\rho_{\mathrm{spec}}^{\min}$",
        "default": 0.20,
        "values": [0.10, 0.15, 0.20, 0.30, 0.40],
        "kwargs_fn": lambda v: {"rho_min": float(v)},
    },
    {
        "param_key": "tau_phase",
        "latex_name": r"Dual-phase switch $\tau_{\mathrm{phase}}$",
        "default": 0.45,
        "values": [0.25, 0.35, 0.45, 0.55, 0.65],
        "kwargs_fn": lambda v: {"tau_phase": float(v)},
    },
    {
        "param_key": "cov_interval",
        "latex_name": r"Covariance interval $G_e$",
        "default": 5,
        "values": [1, 3, 5, 10, 20],
        "kwargs_fn": lambda v: {"cov_interval": int(v)},
    },
    {
        "param_key": "H",
        "latex_name": r"Memory size $H$",
        "default": 4,
        "values": [3, 4, 5, 6],
        "kwargs_fn": lambda v: {"H": int(v)},
    },
]


# ==============================================================================
# Configurable EADS Optimizer (Bit-for-Bit Faithful to eads_test.EADS)
# ==============================================================================
class ConfigurableEADS(Optimizer):
    """
    Parameterized EADS supporting exact ablation variants, internal parameter
    sensitivity sweeps, and per-generation diagnostic logging.
    Under default arguments, every RNG draw and arithmetic step matches EADS in eads_test.py.
    """

    def __init__(
        self,
        epoch=600,
        pop_size=100,
        H=4,
        arc_rate=1.0,
        p_best_rate=0.05,
        k_prin=2,
        use_full_eigen=False,
        rho_min=0.20,
        tau_phase=0.45,
        cov_interval=5,
        enable_full_probe=True,
        enable_sparse_probe=True,
        replacement_mode="dual",  # "dual", "sync", "async"
        mcr_mode="hybrid",        # "hybrid" (90% uni + 10% rel), "weighted" (100% rel)
        enable_cauchy=True,
        log_diagnostics=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [10, 10000])
        self.H = max(3, min(int(H), 6))
        self.arc_rate = float(arc_rate)
        self.p_best_rate = float(p_best_rate)
        self.k_prin = int(k_prin)
        self.use_full_eigen = bool(use_full_eigen)
        self.rho_min = float(rho_min)
        self.tau_phase = float(tau_phase)
        self.cov_interval = max(1, int(cov_interval))
        self.enable_full_probe = bool(enable_full_probe)
        self.enable_sparse_probe = bool(enable_sparse_probe)
        self.replacement_mode = str(replacement_mode)
        self.mcr_mode = str(mcr_mode)
        self.enable_cauchy = bool(enable_cauchy)
        self.log_diagnostics = bool(log_diagnostics)
        self.sort_flag = True

    def initialize_variables(self):
        self.dim = self.problem.n_dims
        self.M_CR = np.full(self.H, 0.5)
        self.M_F = np.full(self.H, 0.5)
        self.k_mem = 0
        self.archive = []
        self.max_archive_size = int(self.pop_size * self.arc_rate)
        self.p_strat1 = 0.55
        self.p_eigen = 0.20
        self.B_matrix = np.eye(self.dim)
        k_eff = min(self.k_prin, self.dim)
        self.B_top_k = np.eye(self.dim, k_eff)
        self.spectral_ratio = 0.10
        self.diag_history = {
            "tau": [],
            "diversity": [],
            "spectral_ratio": [],
            "p_strat1": [],
            "p_eigen": [],
            "mean_M_CR": [],
            "mean_M_F": [],
            "best_fit": [],
        }

    def _bound_constraint(self, vec, parent_vec):
        lb = self.problem.lb
        ub = self.problem.ub
        vec = np.where(vec < lb, (parent_vec + lb) / 2.0, vec)
        vec = np.where(vec > ub, (parent_vec + ub) / 2.0, vec)
        return vec

    def _update_eigen_basis(self):
        n_elites = min(self.pop_size, max(self.dim + 1, int(0.35 * self.pop_size)))
        elites = np.array([agent.solution for agent in self.pop[:n_elites]])

        weights = np.log(n_elites + 0.5) - np.log(np.arange(1, n_elites + 1))
        weights = weights / np.sum(weights)
        mean_elite = np.sum(elites * weights[:, np.newaxis], axis=0)
        diff = elites - mean_elite
        cov = np.dot((diff * weights[:, np.newaxis]).T, diff)

        trace_c = float(np.trace(cov))
        trace_m = trace_c / self.dim if self.dim > 0 else 1.0
        cov_reg = 0.9999 * cov + 0.0001 * trace_m * np.eye(self.dim)
        try:
            eigen_vals, eigen_vectors = np.linalg.eigh(cov_reg)
            self.B_matrix = eigen_vectors
            k_eff = min(self.k_prin, self.dim)
            self.B_top_k = eigen_vectors[:, -k_eff:]
            sum_eig = float(np.sum(np.maximum(eigen_vals, 1e-16)))
            # Keep spectral concentration definition tied to top-2 variance share for consistent gating
            k_spec = min(2, self.dim)
            self.spectral_ratio = float(np.sum(eigen_vals[-k_spec:]) / sum_eig)
        except np.linalg.LinAlgError:
            self.B_matrix = np.eye(self.dim)
            k_eff = min(self.k_prin, self.dim)
            self.B_top_k = np.eye(self.dim, k_eff)
            self.spectral_ratio = 0.10

    def _compute_population_diversity(self) -> float:
        """Hussain et al. (2019) dimension-wise median diversity."""
        mat = np.array([agent.solution for agent in self.pop], dtype=float)
        med = np.median(mat, axis=0)
        return float(np.mean(np.abs(mat - med)))

    def evolve(self, epoch):
        progress = epoch / float(self.epoch)

        if epoch % self.cov_interval == 0 and progress >= 0.18:
            self._update_eigen_basis()

        S_CR, S_F, rel_delta_f = [], [], []
        strat1_wins, strat2_wins = 0, 0
        strat1_trials, strat2_trials = 0, 0
        eigen_wins, standard_wins = 0, 0
        eigen_trials, standard_trials = 0, 0

        p_rate = 0.10 - (0.10 - 0.03) * progress
        p_count = max(2, int(self.pop_size * p_rate))
        p_count_s2 = max(2, int(self.pop_size * (0.09 - 0.06 * progress)))

        if progress < 0.20:
            fw_ratio = 0.78
        elif progress < 0.50:
            fw_ratio = 0.92
        else:
            fw_ratio = 1.08

        if self.replacement_mode == "sync":
            use_inplace = False
        elif self.replacement_mode == "async":
            use_inplace = True
        else:
            use_inplace = (progress >= self.tau_phase)

        if not use_inplace:
            new_pop = list(self.pop)

        for i in range(self.pop_size):
            parent_sol = self.pop[i].solution
            parent_fit = self.pop[i].target.fitness
            r = self.generator.integers(0, self.H)
            cr = float(np.clip(self.generator.normal(self.M_CR[r], 0.1), 0.0, 1.0))
            while True:
                f_val = float(self.generator.standard_cauchy() * 0.1 + self.M_F[r])
                if f_val > 0:
                    f_val = min(1.0, f_val)
                    break

            fw_val = min(1.0, fw_ratio * f_val)

            pbest_idx = self.generator.integers(0, p_count)
            x_pbest = self.pop[pbest_idx].solution
            cands_r1 = [idx for idx in range(self.pop_size) if idx != i]
            r1 = self.generator.choice(cands_r1)
            x_r1 = self.pop[r1].solution

            pool = list(range(self.pop_size))
            if len(self.archive) > 0:
                pool += [self.pop_size + idx for idx in range(len(self.archive))]
            cands_r2 = [idx for idx in pool if idx != i and idx != r1]
            r2_arc = self.generator.choice(cands_r2)
            x_r2_arc = (
                self.pop[r2_arc].solution
                if r2_arc < self.pop_size
                else self.archive[r2_arc - self.pop_size]
            )

            use_strat1 = True if progress < 0.18 else (self.generator.uniform() < self.p_strat1)
            is_sparse_probe = False
            is_fullvec_probe = False

            if use_strat1:
                strat1_trials += 1
                v = parent_sol + fw_val * (x_pbest - parent_sol) + f_val * (x_r1 - x_r2_arc)
                cr_eff = cr
            else:
                strat2_trials += 1
                if self.enable_cauchy and progress >= 0.65 and self.generator.uniform() < 0.50:
                    r2_pop = self.generator.choice(cands_r1)
                    x_r2_pop = self.pop[r2_pop].solution
                    cauchy_step = self.generator.standard_cauchy(self.dim) * 0.025
                    v = x_pbest + f_val * (x_r1 - x_r2_pop) + cauchy_step * (x_r1 - parent_sol)
                    cr_eff = cr
                else:
                    pbest2_idx = self.generator.integers(0, p_count_s2)
                    x_pbest2 = self.pop[pbest2_idx].solution
                    v = parent_sol + fw_val * (x_pbest2 - parent_sol) + f_val * (x_r1 - x_r2_arc)

                    u_probe = self.generator.uniform()
                    if self.enable_sparse_probe and u_probe < 0.20:
                        cr_eff = float(np.clip(self.generator.normal(0.10, 0.04), 0.02, 0.18))
                        is_sparse_probe = True
                    elif self.enable_full_probe and (0.20 <= u_probe < 0.35):
                        cr_eff = 1.0
                        is_fullvec_probe = True
                    else:
                        cr_eff = cr

            v = self._bound_constraint(v, parent_sol)

            eff_p_eigen = self.p_eigen if (progress >= 0.22 and self.spectral_ratio >= self.rho_min) else 0.0
            use_eigen = (
                (not is_sparse_probe)
                and (not is_fullvec_probe)
                and (self.generator.uniform() < eff_p_eigen)
            )

            if is_fullvec_probe or cr_eff >= 0.999:
                u = v.copy()
            elif use_eigen:
                eigen_trials += 1
                dv = v - parent_sol
                mask = self.generator.uniform(size=self.dim) < cr_eff
                mask[self.generator.integers(0, self.dim)] = True
                if self.use_full_eigen or self.k_prin >= self.dim:
                    # Full-matrix eigen-coordinate crossover (Eq. 8)
                    dv_rot = np.dot(self.B_matrix.T, dv)
                    u = parent_sol + np.dot(self.B_matrix, np.where(mask, dv_rot, 0.0))
                else:
                    # Rank-k principal-residual decoupled crossover (Eq. 25)
                    proj_coeff = np.dot(self.B_top_k.T, dv)
                    dv_prin = np.dot(self.B_top_k, proj_coeff)
                    dv_res = dv - dv_prin
                    u = parent_sol + dv_prin + np.where(mask, dv_res, 0.0)
            else:
                if not is_sparse_probe:
                    standard_trials += 1
                mask = self.generator.uniform(size=self.dim) < cr_eff
                mask[self.generator.integers(0, self.dim)] = True
                u = np.where(mask, v, parent_sol)

            u = self._bound_constraint(u, parent_sol)
            new_agent = self.generate_agent(u)

            if self.compare_target(new_agent.target, self.pop[i].target, self.problem.minmax):
                diff = abs(parent_fit - new_agent.target.fitness)
                if not is_sparse_probe:
                    rel_imp = diff / (abs(parent_fit) + 1e-12)
                    rel_delta_f.append(rel_imp)
                    S_CR.append(1.0 if is_fullvec_probe else cr)
                    S_F.append(f_val)

                if use_strat1:
                    strat1_wins += 1
                else:
                    strat2_wins += 1

                if use_eigen:
                    eigen_wins += 1
                elif not is_sparse_probe and not is_fullvec_probe:
                    standard_wins += 1

                if self.max_archive_size > 0:
                    if len(self.archive) < self.max_archive_size:
                        self.archive.append(parent_sol.copy())
                    else:
                        rep_idx = self.generator.integers(0, self.max_archive_size)
                        self.archive[rep_idx] = parent_sol.copy()

                if use_inplace:
                    self.pop[i] = new_agent
                else:
                    new_pop[i] = new_agent

        if not use_inplace:
            self.pop = new_pop

        if progress >= 0.18 and (strat1_wins + strat2_wins) > 0:
            sr1 = (strat1_wins + 0.5) / (strat1_trials + 1.0)
            sr2 = (strat2_wins + 0.5) / (strat2_trials + 1.0)
            self.p_strat1 = 0.85 * self.p_strat1 + 0.15 * (sr1 / (sr1 + sr2))
            self.p_strat1 = float(np.clip(self.p_strat1, 0.30, 0.85))

        if progress >= 0.22 and (eigen_wins + standard_wins) > 0:
            sr_eig = (eigen_wins + 0.5) / (eigen_trials + 1.0)
            sr_std = (standard_wins + 0.5) / (standard_trials + 1.0)
            eig_cube = sr_eig ** 3
            std_cube = sr_std ** 3
            target_p_eig = eig_cube / (eig_cube + std_cube)
            self.p_eigen = 0.80 * self.p_eigen + 0.20 * target_p_eig
            self.p_eigen = float(np.clip(self.p_eigen, 0.03, 0.65))

        if len(S_CR) > 0:
            rel_arr = np.array(rel_delta_f, dtype=float)
            sum_rel = np.sum(rel_arr)
            if sum_rel > 1e-15:
                w_rel = rel_arr / sum_rel
                w_uni = np.full(len(S_CR), 1.0 / len(S_CR))
                if self.mcr_mode == "weighted":
                    # Pure fitness-improvement weighted SHADE memory (Eq. 5)
                    w_cr = w_rel
                else:
                    w_cr = 0.10 * w_rel + 0.90 * w_uni
                w_f = 0.25 * w_rel + 0.75 * w_uni
                cr_arr = np.array(S_CR, dtype=float)
                f_arr = np.array(S_F, dtype=float)
                new_mcr = float(np.sum(w_cr * cr_arr))
                new_mf = float(np.sum(w_f * (f_arr ** 2)) / np.sum(w_f * f_arr))
                self.M_CR[self.k_mem] = 0.75 * self.M_CR[self.k_mem] + 0.25 * new_mcr
                self.M_F[self.k_mem] = 0.75 * self.M_F[self.k_mem] + 0.25 * new_mf
                self.k_mem = (self.k_mem + 1) % self.H

        if self.log_diagnostics:
            best_now = min(agent.target.fitness for agent in self.pop)
            self.diag_history["tau"].append(float(progress))
            self.diag_history["diversity"].append(self._compute_population_diversity())
            self.diag_history["spectral_ratio"].append(float(self.spectral_ratio))
            self.diag_history["p_strat1"].append(float(self.p_strat1))
            self.diag_history["p_eigen"].append(float(self.p_eigen))
            self.diag_history["mean_M_CR"].append(float(np.mean(self.M_CR)))
            self.diag_history["mean_M_F"].append(float(np.mean(self.M_F)))
            self.diag_history["best_fit"].append(float(best_now))


# ==============================================================================
# Statistical Helpers (Exact Parity with generate_eads_paper_tables_and_figs.py)
# ==============================================================================
def clamp_zero(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    return np.where(a < CEC_ZERO_TOL, 0.0, a)


def paired_wilcoxon_test(ref_raw, comp_raw, ref_mean, comp_mean, alpha=0.05):
    ref_arr = clamp_zero(ref_raw)
    comp_arr = clamp_zero(comp_raw)

    if np.allclose(ref_arr, comp_arr, rtol=1e-4, atol=CEC_ZERO_TOL):
        return {"p": 1.0, "sym": "approx", "idx": 1}

    min_len = min(len(ref_arr), len(comp_arr))
    r_pair, c_pair = ref_arr[:min_len], comp_arr[:min_len]
    diff_pair = np.where(np.abs(r_pair - c_pair) < CEC_ZERO_TOL, 0.0, r_pair - c_pair)

    if np.all(diff_pair == 0.0):
        return {"p": 1.0, "sym": "approx", "idx": 1}

    try:
        n_nonzero = int(np.sum(diff_pair != 0.0))
        z_method = "wilcox" if n_nonzero >= 6 else "zsplit"
        _, p_val = stats.wilcoxon(diff_pair, zero_method=z_method, alternative="two-sided")
        p_val = float(p_val)
    except Exception:
        try:
            _, p_val = stats.mannwhitneyu(r_pair, c_pair, alternative="two-sided")
            p_val = float(p_val)
        except Exception:
            p_val = 1.0

    if np.isnan(p_val) or p_val >= alpha:
        return {"p": p_val, "sym": "approx", "idx": 1}

    if not np.isclose(ref_mean, comp_mean, rtol=1e-4, atol=CEC_ZERO_TOL):
        return {"p": p_val, "sym": "+" if ref_mean < comp_mean else "-", "idx": 0 if ref_mean < comp_mean else 2}

    med_r, med_c = float(np.median(r_pair)), float(np.median(c_pair))
    if not np.isclose(med_r, med_c, rtol=1e-4, atol=CEC_ZERO_TOL):
        return {"p": p_val, "sym": "+" if med_r < med_c else "-", "idx": 0 if med_r < med_c else 2}

    better = int(np.sum(r_pair < c_pair)) >= int(np.sum(r_pair > c_pair))
    return {"p": p_val, "sym": "+" if better else "-", "idx": 0 if better else 2}


def sanitize_token(text: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(text)).strip("_")
    return clean if clean else "item"


def make_pair_filename(func_num: int, variant_name: str) -> str:
    return f"F{func_num:02d}__{sanitize_token(variant_name)}.json"


def try_load_existing_eads(existing_root: Path, dim: int, func_num: int, n_runs: int):
    """Reuse already-completed Full EADS JSON from Step 1 benchmark folder if available."""
    if existing_root is None:
        return None
    bdir = existing_root / f"cec2017_results_dim{dim}"
    if not bdir.is_dir():
        return None
    pattern = f"F{func_num:02d}_*__EADS.json"
    matches = sorted(bdir.glob(pattern))
    for jf in matches:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if int(payload.get("n_runs", 0)) == n_runs and "result" in payload and "raw" in payload["result"]:
                raw_arr = clamp_zero(payload["result"]["raw"])
                mean_val = 0.0 if np.mean(raw_arr) < CEC_ZERO_TOL else float(np.mean(raw_arr))
                std_val = 0.0 if mean_val == 0.0 else float(np.std(raw_arr))
                elapsed = payload.get("elapsed_seconds", None)
                return {
                    "func_num": func_num,
                    "variant": "EADS (Full)",
                    "dim": dim,
                    "n_runs": n_runs,
                    "raw": raw_arr.tolist(),
                    "mean": mean_val,
                    "std": std_val,
                    "elapsed_seconds": float(elapsed) if elapsed is not None else None,
                    "reused_from": str(jf),
                }
        except Exception:
            continue
    return None


# ==============================================================================
# Parallel Workers
# ==============================================================================
def _eval_variant_on_func_worker(task):
    """Run one (variant, CEC-2017 function) pair for n_runs independent seeds."""
    variant_name, variant_kwargs, func_num, func_title, cls_name, dim, n_runs, out_dir, skip_existing = task
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / make_pair_filename(func_num, variant_name)

    if skip_existing and out_path.exists():
        try:
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            if cached.get("n_runs") == n_runs and len(cached.get("raw", [])) == n_runs:
                return variant_name, func_num, cached, True
        except Exception:
            pass

    budget = DIM_BUDGETS[dim]
    epoch, pop_size = budget["epoch"], budget["pop_size"]
    cec_cls = getattr(cec2017, cls_name)
    cec_obj = cec_cls(ndim=dim)
    f_global = float(cec_obj.f_global)
    lb_vec = cec_obj.lb.tolist()
    ub_vec = cec_obj.ub.tolist()

    def error_func(x):
        err = float(cec_obj.evaluate(x) - f_global)
        return 0.0 if err < 1e-16 else err

    prob_dict = {
        "obj_func": error_func,
        "bounds": FloatVar(lb=lb_vec, ub=ub_vec, name="delta"),
        "minmax": "min",
        "log_to": None,
    }

    t0 = time.time()
    raw_fits = []
    for r in range(n_runs):
        seed_val = r * 100 + 7
        np.random.seed(seed_val)
        model = ConfigurableEADS(epoch=epoch, pop_size=pop_size, **variant_kwargs)
        g_best = model.solve(prob_dict, seed=seed_val)
        final_err = 0.0 if g_best.target.fitness < CEC_ZERO_TOL else float(g_best.target.fitness)
        raw_fits.append(final_err)

    elapsed = time.time() - t0
    raw_arr = clamp_zero(raw_fits)
    mean_val = 0.0 if np.mean(raw_arr) < CEC_ZERO_TOL else float(np.mean(raw_arr))
    std_val = 0.0 if mean_val == 0.0 else float(np.std(raw_arr))

    payload = {
        "func_num": func_num,
        "func_title": func_title,
        "variant": variant_name,
        "variant_kwargs": variant_kwargs,
        "dim": dim,
        "epoch": epoch,
        "pop_size": pop_size,
        "n_runs": n_runs,
        "raw": raw_arr.tolist(),
        "mean": mean_val,
        "std": std_val,
        "elapsed_seconds": round(elapsed, 3),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return variant_name, func_num, payload, False


def _run_diagnostics_worker(task):
    """Run Full EADS with internal diagnostic logging on one representative function."""
    func_num, func_title, cls_name, dim, n_runs, out_dir, skip_existing = task
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"diag_F{func_num:02d}_D{dim}.json"

    if skip_existing and out_path.exists():
        try:
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            if cached.get("n_runs") == n_runs and "mean_curves" in cached:
                return func_num, cached, True
        except Exception:
            pass

    budget = DIM_BUDGETS[dim]
    epoch, pop_size = budget["epoch"], budget["pop_size"]
    cec_cls = getattr(cec2017, cls_name)
    cec_obj = cec_cls(ndim=dim)
    f_global = float(cec_obj.f_global)

    def error_func(x):
        err = float(cec_obj.evaluate(x) - f_global)
        return 0.0 if err < 1e-16 else err

    prob_dict = {
        "obj_func": error_func,
        "bounds": FloatVar(lb=cec_obj.lb.tolist(), ub=cec_obj.ub.tolist(), name="delta"),
        "minmax": "min",
        "log_to": None,
    }

    keys = ["diversity", "xpl_pct", "xpt_pct", "spectral_ratio", "p_strat1", "p_eigen", "mean_M_CR", "mean_M_F", "best_fit"]
    per_run = {k: [] for k in keys}
    tau_axis = None

    for r in range(n_runs):
        seed_val = r * 100 + 7
        np.random.seed(seed_val)
        model = ConfigurableEADS(epoch=epoch, pop_size=pop_size, log_diagnostics=True)
        model.solve(prob_dict, seed=seed_val)
        h = model.diag_history
        if tau_axis is None:
            tau_axis = h["tau"]
        div_arr = np.asarray(h["diversity"], dtype=float)
        div_max = max(float(np.max(div_arr)), 1e-16)
        xpl = (div_arr / div_max) * 100.0
        xpt = 100.0 - xpl

        per_run["diversity"].append(div_arr.tolist())
        per_run["xpl_pct"].append(xpl.tolist())
        per_run["xpt_pct"].append(xpt.tolist())
        for k in ["spectral_ratio", "p_strat1", "p_eigen", "mean_M_CR", "mean_M_F", "best_fit"]:
            per_run[k].append(h[k])

    mean_curves = {}
    sem_curves = {}
    summary_stats = {}
    for k in keys:
        mat = np.asarray(per_run[k], dtype=float)
        m = np.mean(mat, axis=0)
        s = np.std(mat, axis=0) / math.sqrt(max(1, n_runs))
        mean_curves[k] = m.tolist()
        sem_curves[k] = s.tolist()
        summary_stats[k] = {
            "init": round(float(m[0]), 4),
            "mid": round(float(m[len(m) // 2]), 4),
            "final": round(float(m[-1]), 4),
            "max": round(float(np.max(m)), 4),
            "mean_after_gate": round(float(np.mean(m[int(0.22 * len(m)):])), 4),
        }

    # Fraction of post-gate generations (tau >= 0.22) where spectral_ratio >= 0.20
    spec_mat = np.asarray(per_run["spectral_ratio"], dtype=float)
    g0 = int(0.22 * spec_mat.shape[1])
    gate_active_pct = float(np.mean(spec_mat[:, g0:] >= 0.20) * 100.0)
    summary_stats["spectral_gate_active_pct"] = round(gate_active_pct, 2)

    payload = {
        "func_num": func_num,
        "func_title": func_title,
        "dim": dim,
        "n_runs": n_runs,
        "tau": tau_axis,
        "mean_curves": mean_curves,
        "sem_curves": sem_curves,
        "summary_stats": summary_stats,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return func_num, payload, False


# ==============================================================================
# SciencePlots Styling & Figure 2 Plotting
# ==============================================================================
_STYLE_WARNED = False


def configure_scienceplots_style(use_tex: bool = False):
    global _STYLE_WARNED
    if HAS_SCIENCEPLOTS:
        plt.style.use(["science"] if use_tex else ["science", "no-latex"])
    else:
        if not _STYLE_WARNED:
            print("[WARN] SciencePlots not installed (pip install SciencePlots); using built-in journal fallback.")
            _STYLE_WARNED = True
        plt.style.use("default")

    rc_overrides = {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    if not use_tex:
        rc_overrides["font.serif"] = ["Times New Roman", "Nimbus Roman", "DejaVu Serif"]
    plt.rcParams.update(rc_overrides)


def plot_fig2_diagnostics(diag_map: dict, out_stem: Path, use_tex: bool = False):
    """Plot 4x4 SciencePlots internal diagnostic figure (Figure 2 in manuscript)."""
    configure_scienceplots_style(use_tex=use_tex)

    col_meta = [
        (1,  r"$F_1$ (Bent Cigar, Unimodal)"),
        (4,  r"$F_4$ (Rastrigin, Multimodal)"),
        (10, r"$F_{10}$ (Hybrid 1)"),
        (20, r"$F_{20}$ (Composition 1)"),
    ]
    avail_cols = [(fn, title) for fn, title in col_meta if fn in diag_map]
    if not avail_cols:
        return

    n_cols = len(avail_cols)
    fig, axes = plt.subplots(4, n_cols, figsize=(11.2, 7.6), sharex=True, dpi=300)
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    c_blue = "#0C5DA5"
    c_red = "#D62728"
    c_green = "#00B945"
    c_purple = "#845B97"
    c_orange = "#FF9500"
    c_gray = "#555555"

    for col, (fn, title) in enumerate(avail_cols):
        d = diag_map[fn]
        tau = np.asarray(d["tau"], dtype=float)
        mc = d["mean_curves"]
        sc = d["sem_curves"]

        # Row 0: Exploration vs. Exploitation (%)
        ax = axes[0, col]
        ax.set_title(title, pad=5)
        xpl, xpl_s = np.asarray(mc["xpl_pct"]), np.asarray(sc["xpl_pct"])
        xpt, xpt_s = np.asarray(mc["xpt_pct"]), np.asarray(sc["xpt_pct"])
        ax.plot(tau, xpl, color=c_blue, lw=1.4, ls="-", label=r"Exploration ($\mathrm{XPL}$)")
        ax.fill_between(tau, np.clip(xpl - xpl_s, 0, 100), np.clip(xpl + xpl_s, 0, 100), color=c_blue, alpha=0.14, lw=0)
        ax.plot(tau, xpt, color=c_red, lw=1.4, ls="--", label=r"Exploitation ($\mathrm{XPT}$)")
        ax.fill_between(tau, np.clip(xpt - xpt_s, 0, 100), np.clip(xpt + xpt_s, 0, 100), color=c_red, alpha=0.14, lw=0)
        ax.axvline(0.45, color=c_gray, lw=0.8, ls=":", alpha=0.85)
        ax.set_ylim(-2, 105)
        if col == 0:
            ax.set_ylabel("Ratio (%)")
            ax.legend(loc="center right", frameon=True, fancybox=False, edgecolor="#444444", framealpha=0.92)

        # Row 1: Spectral Concentration rho_spec
        ax = axes[1, col]
        rho, rho_s = np.asarray(mc["spectral_ratio"]), np.asarray(sc["spectral_ratio"])
        ax.plot(tau, rho, color=c_purple, lw=1.5, label=r"$\rho_{\mathrm{spec}}$")
        ax.fill_between(tau, np.maximum(rho - rho_s, 0.0), np.minimum(rho + rho_s, 1.0), color=c_purple, alpha=0.16, lw=0)
        ax.axhline(0.20, color=c_red, lw=0.9, ls="--", label=r"Gate $\rho_{\mathrm{spec}}^{\min}=0.20$")
        ax.axvline(0.22, color=c_gray, lw=0.8, ls=":", alpha=0.85)
        ax.fill_between(tau, 0.20, np.maximum(rho, 0.20), where=(tau >= 0.22) & (rho >= 0.20), color=c_purple, alpha=0.10, lw=0)
        ax.set_ylim(0.0, 1.02)
        if col == 0:
            ax.set_ylabel(r"Spectral $\rho_{\mathrm{spec}}$")
            ax.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="#444444", framealpha=0.92)

        # Row 2: Adaptive Operator Probabilities (p_strat1, p_eigen)
        ax = axes[2, col]
        ps1, ps1_s = np.asarray(mc["p_strat1"]), np.asarray(sc["p_strat1"])
        pe, pe_s = np.asarray(mc["p_eigen"]), np.asarray(sc["p_eigen"])
        ax.plot(tau, ps1, color=c_green, lw=1.4, ls="-", label=r"$p_{\mathrm{strat1}}$")
        ax.fill_between(tau, np.clip(ps1 - ps1_s, 0, 1), np.clip(ps1 + ps1_s, 0, 1), color=c_green, alpha=0.14, lw=0)
        ax.plot(tau, pe, color=c_orange, lw=1.4, ls="-.", label=r"$p_{\mathrm{eigen}}$")
        ax.fill_between(tau, np.clip(pe - pe_s, 0, 1), np.clip(pe + pe_s, 0, 1), color=c_orange, alpha=0.14, lw=0)
        ax.set_ylim(0.0, 0.92)
        if col == 0:
            ax.set_ylabel("Operator prob.")
            ax.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="#444444", framealpha=0.92)

        # Row 3: Memory Evolution (mean M_CR, mean M_F)
        ax = axes[3, col]
        mcr, mcr_s = np.asarray(mc["mean_M_CR"]), np.asarray(sc["mean_M_CR"])
        mf, mf_s = np.asarray(mc["mean_M_F"]), np.asarray(sc["mean_M_F"])
        ax.plot(tau, mcr, color=c_red, lw=1.45, ls="-", label=r"$\bar{M}_{CR}$")
        ax.fill_between(tau, np.clip(mcr - mcr_s, 0, 1), np.clip(mcr + mcr_s, 0, 1), color=c_red, alpha=0.14, lw=0)
        ax.plot(tau, mf, color=c_blue, lw=1.35, ls="--", label=r"$\bar{M}_{F}$")
        ax.fill_between(tau, np.clip(mf - mf_s, 0, 1), np.clip(mf + mf_s, 0, 1), color=c_blue, alpha=0.14, lw=0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel(r"Normalized progress $\tau = g / G_{\max}$")
        if col == 0:
            ax.set_ylabel(r"Memory ($\bar{M}_{CR}, \bar{M}_F$)")
            ax.legend(loc="lower right", frameon=True, fancybox=False, edgecolor="#444444", framealpha=0.92)

        for row in range(4):
            axes[row, col].grid(True, which="major", linestyle=":", linewidth=0.45, alpha=0.45, color="#888888")
            axes[row, col].tick_params(which="both", direction="in", top=True, right=True)

    fig.tight_layout(h_pad=0.55, w_pad=0.65)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Ablation & Sensitivity Aggregation + LaTeX Table Writers
# ==============================================================================
def aggregate_variant_comparison(records_by_variant: dict, variant_order: list, baseline_key: str = "EADS (Full)"):
    """Compute Friedman ranks and paired Wilcoxon W/T/L of baseline vs. each variant."""
    func_nums = [fn for fn, _, _ in CEC2017_FUNC_SPECS]
    valid_funcs = [
        fn for fn in func_nums
        if all(fn in records_by_variant.get(v, {}) for v in variant_order)
    ]

    rank_rows = []
    wtl_vs_base = {v: [0, 0, 0] for v in variant_order if v != baseline_key}

    for fn in valid_funcs:
        means_rounded = [
            0.0 if records_by_variant[v][fn]["mean"] < CEC_ZERO_TOL
            else float(f"{records_by_variant[v][fn]['mean']:.5e}")
            for v in variant_order
        ]
        rank_rows.append(stats.rankdata(means_rounded, method="average"))

        base = records_by_variant[baseline_key][fn]
        for v in variant_order:
            if v == baseline_key:
                continue
            comp = records_by_variant[v][fn]
            w_res = paired_wilcoxon_test(base["raw"], comp["raw"], base["mean"], comp["mean"])
            wtl_vs_base[v][w_res["idx"]] += 1

    avg_ranks = np.mean(np.array(rank_rows), axis=0) if rank_rows else np.zeros(len(variant_order))
    friedman = {v: round(float(avg_ranks[i]), 2) for i, v in enumerate(variant_order)}
    return {
        "n_valid_funcs": len(valid_funcs),
        "friedman_ranks": friedman,
        "wilcoxon_base_vs_variant": wtl_vs_base,
    }


def write_ablation_latex_table(ablation_stats: dict, out_path: Path):
    """Write Table 6 (Ablation study on CEC-2017 30D & 50D) in Elsevier tabularx style."""
    variant_order = list(ABLATION_VARIANTS.keys())
    lines = [
        "% Auto-generated by run_eads_step2_experiments.py",
        "% Required packages: tabularx, array, booktabs",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Ablation study of core EADS operators on IEEE CEC-2017 ($D = 30$ and $D = 50$, 30 runs). Wilcoxon ($+/\approx/-$) counts denote wins, ties, and losses of Full EADS against each ablated variant at $\alpha = 0.05$.}",
        r"\label{tab:ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\renewcommand{\tabularxcolumn}[1]{m{#1}}",
        r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}m{3.4cm} >{\centering\arraybackslash}X >{\centering\arraybackslash}X >{\centering\arraybackslash}X >{\centering\arraybackslash}X}",
        r"\toprule",
        r"Variant & 30D Friedman rank & 30D Wilcoxon ($+/\approx/-$) & 50D Friedman rank & 50D Wilcoxon ($+/\approx/-$) \\",
        r"\midrule",
    ]

    st30 = ablation_stats.get("30D")
    st50 = ablation_stats.get("50D")
    best30 = min(st30["friedman_ranks"].values()) if st30 else None
    best50 = min(st50["friedman_ranks"].values()) if st50 else None

    for v in variant_order:
        is_base = (v == "EADS (Full)")
        v_lbl = r"\textbf{EADS (Full)}" if is_base else v
        if st30 and v in st30["friedman_ranks"]:
            r30 = st30["friedman_ranks"][v]
            r30_s = f"\\textbf{{{r30:.2f}}}" if abs(r30 - best30) < 1e-9 else f"{r30:.2f}"
            w30_s = "--" if is_base else "{}/{}/{}".format(*st30["wilcoxon_base_vs_variant"][v])
        else:
            r30_s, w30_s = "--", "--"

        if st50 and v in st50["friedman_ranks"]:
            r50 = st50["friedman_ranks"][v]
            r50_s = f"\\textbf{{{r50:.2f}}}" if abs(r50 - best50) < 1e-9 else f"{r50:.2f}"
            w50_s = "--" if is_base else "{}/{}/{}".format(*st50["wilcoxon_base_vs_variant"][v])
        else:
            r50_s, w50_s = "--", "--"

        lines.append(f"{v_lbl} & {r30_s} & {w30_s} & {r50_s} & {w50_s} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sensitivity_latex_table(sens_stats: dict, out_path: Path):
    """Write Table 7 (Parameter sensitivity on CEC-2017 30D) in Elsevier tabularx style."""
    lines = [
        "% Auto-generated by run_eads_step2_experiments.py",
        "% Required packages: tabularx, array, booktabs",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Parameter sensitivity analysis of EADS on IEEE CEC-2017 ($D = 30$, 30 runs). Friedman average ranks are computed across each parameter's candidate grid over 29 functions; bold indicates the best rank in each row.}",
        r"\label{tab:sensitivity}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\renewcommand{\tabularxcolumn}[1]{m{#1}}",
        r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}m{4.0cm} >{\centering\arraybackslash}m{3.4cm} >{\centering\arraybackslash}X >{\centering\arraybackslash}m{1.8cm}}",
        r"\toprule",
        r"Parameter & Candidate grid & Friedman rank per candidate & Default \\",
        r"\midrule",
    ]

    for spec in SENSITIVITY_GRIDS:
        pk = spec["param_key"]
        row_info = sens_stats.get(pk)
        grid_str = r"$\{" + ", ".join(str(v) for v in spec["values"]) + r"\}$"
        def_str = f"${spec['default']}$"
        if row_info:
            ranks_map = row_info["friedman_ranks"]
            best_r = min(ranks_map.values())
            parts = []
            for v in spec["values"]:
                r_val = ranks_map[str(v)]
                s_val = f"\\textbf{{{r_val:.2f}}}" if abs(r_val - best_r) < 1e-9 else f"{r_val:.2f}"
                parts.append(f"{v}: {s_val}")
            ranks_str = ", ".join(parts)
        else:
            ranks_str = "--"
        lines.append(f"{spec['latex_name']} & {grid_str} & {ranks_str} & {def_str} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ==============================================================================
# Mode Runners
# ==============================================================================
def run_diagnostics_mode(out_dir: Path, n_diag_runs: int, max_workers: int, skip_existing: bool, use_tex: bool):
    print("\n" + "=" * 72)
    print(f"[STEP 2.1] Running Qualitative Search Diagnostics (CEC-2017 30D, {n_diag_runs} runs)")
    print("=" * 72)
    diag_dir = out_dir / "diagnostics_json"
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    spec_map = {fn: (title, cls_name) for fn, title, cls_name in CEC2017_FUNC_SPECS}
    tasks = [
        (fn, spec_map[fn][0], spec_map[fn][1], 30, n_diag_runs, str(diag_dir), skip_existing)
        for fn in DIAGNOSTIC_FUNCS
    ]

    diag_map = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
        futs = [ex.submit(_run_diagnostics_worker, t) for t in tasks]
        for fut in as_completed(futs):
            fn, payload, cached = fut.result()
            diag_map[fn] = payload
            tag = "CACHED" if cached else "DONE"
            st = payload["summary_stats"]
            print(
                f"  [{tag}] F{fn:02d}: gate_active={st['spectral_gate_active_pct']:.1f}% | "
                f"rho_spec(mid/fin)={st['spectral_ratio']['mid']:.3f}/{st['spectral_ratio']['final']:.3f} | "
                f"M_CR(fin)={st['mean_M_CR']['final']:.3f}"
            )

    fig_stem = figs_dir / "fig2_diagnostics"
    plot_fig2_diagnostics(diag_map, fig_stem, use_tex=use_tex)
    print(f"  [SAVED] {fig_stem}.pdf and {fig_stem}.png")
    return {f"F{fn}": diag_map[fn]["summary_stats"] for fn in DIAGNOSTIC_FUNCS if fn in diag_map}


def run_ablation_mode(
    out_dir: Path,
    existing_root: Path,
    n_runs: int,
    max_workers: int,
    skip_existing: bool,
    dims: list,
):
    print("\n" + "=" * 72)
    print(f"[STEP 2.2] Running Ablation Study on CEC-2017 dims={dims} ({n_runs} runs)")
    print("=" * 72)
    ablation_summary = {}

    for dim in dims:
        print(f"\n>>> Ablation Study: CEC-2017 {dim}D")
        dim_dir = out_dir / f"ablation_dim{dim}"
        records_by_variant = {v: {} for v in ABLATION_VARIANTS}

        # Reuse Step 1 Full EADS JSONs when available
        missing_full = []
        for fn, title, cls_name in CEC2017_FUNC_SPECS:
            reused = try_load_existing_eads(existing_root, dim, fn, n_runs)
            if reused is not None:
                records_by_variant["EADS (Full)"][fn] = reused
            else:
                missing_full.append((fn, title, cls_name))

        reused_cnt = len(records_by_variant["EADS (Full)"])
        if reused_cnt > 0:
            print(f"  [REUSE] Loaded {reused_cnt}/29 Full EADS results from {existing_root}/cec2017_results_dim{dim}")

        tasks = []
        for v_name, v_kwargs in ABLATION_VARIANTS.items():
            for fn, title, cls_name in CEC2017_FUNC_SPECS:
                if v_name == "EADS (Full)" and fn in records_by_variant["EADS (Full)"]:
                    continue
                tasks.append((v_name, v_kwargs, fn, title, cls_name, dim, n_runs, str(dim_dir), skip_existing))

        print(f"  [INFO] Dispatching {len(tasks)} tasks across {max_workers} worker(s) ...")
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_eval_variant_on_func_worker, t) for t in tasks]
            for fut in as_completed(futs):
                v_name, fn, payload, cached = fut.result()
                records_by_variant[v_name][fn] = payload
                done_cnt += 1
                if done_cnt % 29 == 0 or done_cnt == len(tasks):
                    print(f"    Progress ({dim}D): {done_cnt}/{len(tasks)} completed")

        st = aggregate_variant_comparison(records_by_variant, list(ABLATION_VARIANTS.keys()), baseline_key="EADS (Full)")
        ablation_summary[f"{dim}D"] = st
        print(f"  [RESULT {dim}D] Friedman ranks: {st['friedman_ranks']}")
        for v, wtl in st["wilcoxon_base_vs_variant"].items():
            print(f"    Full EADS vs {v:20s}: {wtl[0]}/{wtl[1]}/{wtl[2]}")

    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    write_ablation_latex_table(ablation_summary, tables_dir / "table6_ablation.tex")
    print(f"  [SAVED] {tables_dir / 'table6_ablation.tex'}")
    return ablation_summary


def run_sensitivity_mode(
    out_dir: Path,
    existing_root: Path,
    n_runs: int,
    max_workers: int,
    skip_existing: bool,
):
    print("\n" + "=" * 72)
    print(f"[STEP 2.3] Running Parameter Sensitivity Analysis (CEC-2017 30D, {n_runs} runs)")
    print("=" * 72)
    dim = 30
    sens_dir = out_dir / "sensitivity_dim30"

    # Load or compute Full EADS baseline (reused as the default candidate in every parameter row)
    full_records = {}
    for fn, title, cls_name in CEC2017_FUNC_SPECS:
        reused = try_load_existing_eads(existing_root, dim, fn, n_runs)
        if reused is not None:
            full_records[fn] = reused

    if len(full_records) > 0:
        print(f"  [REUSE] Loaded {len(full_records)}/29 Full EADS default results from {existing_root}/cec2017_results_dim30")

    tasks = []
    if len(full_records) < len(CEC2017_FUNC_SPECS):
        for fn, title, cls_name in CEC2017_FUNC_SPECS:
            if fn not in full_records:
                tasks.append(("EADS_default", {}, fn, title, cls_name, dim, n_runs, str(sens_dir), skip_existing))

    # Build unique non-default candidate tasks
    cand_variant_names = {}
    for spec in SENSITIVITY_GRIDS:
        pk = spec["param_key"]
        for v in spec["values"]:
            if v == spec["default"]:
                continue
            v_tag = f"sens_{pk}_{v}"
            cand_variant_names[(pk, str(v))] = v_tag
            v_kwargs = spec["kwargs_fn"](v)
            for fn, title, cls_name in CEC2017_FUNC_SPECS:
                tasks.append((v_tag, v_kwargs, fn, title, cls_name, dim, n_runs, str(sens_dir), skip_existing))

    print(f"  [INFO] Dispatching {len(tasks)} sensitivity tasks across {max_workers} worker(s) ...")
    all_recs = {}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_eval_variant_on_func_worker, t) for t in tasks]
        for fut in as_completed(futs):
            v_name, fn, payload, cached = fut.result()
            if v_name == "EADS_default":
                full_records[fn] = payload
            else:
                all_recs.setdefault(v_name, {})[fn] = payload
            done_cnt += 1
            if done_cnt % 29 == 0 or done_cnt == len(tasks):
                print(f"    Progress (Sensitivity 30D): {done_cnt}/{len(tasks)} completed")

    # Compute Friedman ranks & Wilcoxon vs default within each parameter row
    sens_summary = {}
    for spec in SENSITIVITY_GRIDS:
        pk = spec["param_key"]
        row_recs = {}
        order = []
        default_str = str(spec["default"])
        for v in spec["values"]:
            vs = str(v)
            order.append(vs)
            if v == spec["default"]:
                row_recs[vs] = full_records
            else:
                row_recs[vs] = all_recs.get(cand_variant_names[(pk, vs)], {})

        st = aggregate_variant_comparison(row_recs, order, baseline_key=default_str)
        sens_summary[pk] = {
            "default": spec["default"],
            "values": [str(v) for v in spec["values"]],
            "friedman_ranks": st["friedman_ranks"],
            "wilcoxon_default_vs_candidate": st["wilcoxon_base_vs_variant"],
        }
        print(f"  [RESULT {pk:12s}] Friedman ranks: {st['friedman_ranks']}")

    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    write_sensitivity_latex_table(sens_summary, tables_dir / "table7_sensitivity.tex")
    print(f"  [SAVED] {tables_dir / 'table7_sensitivity.tex'}")
    return sens_summary


# ==============================================================================
# Main CLI Entrypoint
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Step 2 EADS diagnostics, ablation, and parameter sensitivity suite.")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["diagnostics", "ablation", "sensitivity", "all"],
        help="Which Step 2 module to execute.",
    )
    parser.add_argument("--out", type=str, default="step2_outputs", help="Output directory for JSONs, tables, and Figure 2.")
    parser.add_argument(
        "--existing-root",
        type=str,
        default=".",
        help="Directory containing Step 1 cec2017_results_dim30/50 folders to reuse Full EADS results.",
    )
    parser.add_argument("--n-runs", type=int, default=DEFAULT_N_RUNS, help="Independent runs for ablation & sensitivity (default 30).")
    parser.add_argument("--diag-runs", type=int, default=DEFAULT_DIAG_RUNS, help="Independent runs for Figure 2 diagnostics (default 10).")
    parser.add_argument("--ablation-dims", type=int, nargs="+", default=[30, 50], choices=[30, 50], help="Dimensions for ablation study.")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4), help="Max parallel worker processes.")
    parser.add_argument("--no-skip", action="store_true", help="Force re-running even if cached JSON files exist.")
    parser.add_argument("--usetex", action="store_true", help="Enable full LaTeX text rendering in SciencePlots.")
    args = parser.parse_args()

    if not HAS_BENCHMARK_DEPS:
        raise RuntimeError(
            f"Failed to import mealpy/opfunu under Python executable: {sys.executable}\n"
            f"Original traceback:\n{_BENCHMARK_IMPORT_ERR}"
        )

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_root = Path(args.existing_root).resolve() if args.existing_root else None
    skip_existing = not args.no_skip

    compact_path = out_dir / "step2_compact_summary.json"
    compact = json.loads(compact_path.read_text(encoding="utf-8")) if compact_path.exists() else {}

    if args.mode in ("diagnostics", "all"):
        compact["diagnostics_30D"] = run_diagnostics_mode(
            out_dir, args.diag_runs, args.workers, skip_existing, args.usetex
        )

    if args.mode in ("ablation", "all"):
        compact["ablation"] = run_ablation_mode(
            out_dir, existing_root, args.n_runs, args.workers, skip_existing, args.ablation_dims
        )

    if args.mode in ("sensitivity", "all"):
        compact["sensitivity_30D"] = run_sensitivity_mode(
            out_dir, existing_root, args.n_runs, args.workers, skip_existing
        )

    compact_path.write_text(json.dumps(compact, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 72)
    print(f"[DONE] Step 2 outputs written to: {out_dir}")
    print(f"       Compact summary: {compact_path} ({compact_path.stat().st_size / 1024:.1f} KB)")
    print("=" * 72)


if __name__ == "__main__":
    main()
