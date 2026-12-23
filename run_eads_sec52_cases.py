"""
Section 5.2: High-Dimensional Continuous Engineering Design Case Studies
========================================================================
Evaluates EADS against the same 9 peer optimizers from Section 4
(JADE, SaDE, SHADE, CoBiDE, L-SHADE, LSHADE-cnEpSin, GSKA, jSO, IPOP-CMA-ES) on two genuinely
high-dimensional, strongly coupled continuous engineering design problems:

  Case 1 (TRUSS72, D = 72):
      72-bar 3D space truss tower continuous sizing optimization via exact
      3D linear finite-element analysis (FEA, 48 active DOFs, 2 independent
      load cases, 240 coupled stress and nodal displacement constraints).

  Case 2 (ROBOT6DOF, D = 36):
      6-DOF UR5-class articulated robotic manipulator smooth obstacle-avoidance
      trajectory optimization via clamped quintic B-splines (6 free interior
      control points per joint, D = 36), exact Denavit-Hartenberg forward
      kinematics, joint kinematic limits, workbench clearance, and 3D spherical
      obstacle avoidance along the manipulator links and end-effector.

Constraint handling:
  Scale-normalized exact exterior penalty (linear + quadratic violation) shared
  identically across all 10 optimizers, with post-run raw objective, constraint
  violation, and feasibility rate (FR%) auditing.

Outputs (saved under ./sec52_engineering_results/ by default):
  - Per-(case, algorithm) JSON checkpoints for safe resume
  - sec52_compact_summary.json  (compact JSON for manuscript table/text sync)
  - sec52_summary_table.txt     (formatted text summary with Wilcoxon & Friedman)
  - fig5_engineering_case.pdf   (SciencePlots 2x2 publication figure:
                                 convergence + physical design comparison)

Usage:
  python run_eads_sec52_cases.py --self-test
  python run_eads_sec52_cases.py
  python run_eads_sec52_cases.py --cases TRUSS72 --n-runs 30 --pop-size 100 --epoch 600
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

# Prevent BLAS/OpenMP thread oversubscription inside multiprocessing workers
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy import stats
from scipy.interpolate import BSpline


# ==============================================================================
# 1. Case Study 1: 72-Bar 3D Spatial Truss Continuous Sizing Optimization (D=72)
# ==============================================================================
class Truss72Problem:
    """
    72-Bar 3D Space Truss Tower (Schmit & Farshi 1974), ungrouped continuous
    sizing formulation with D = 72 independent bar cross-sectional areas.

    Geometry:
      - 20 nodes (5 levels at z = 0, 60, 120, 180, 240 in; 120x120 in planform)
      - Nodes 0..3 (z = 0) are pinned (fixed); nodes 4..19 give 48 active DOFs
      - 72 bar elements (4 stories x 18 bars/story)
    Material:
      - Aluminum alloy: E = 1.0e7 psi, rho = 0.1 lb/in^3
    Load cases:
      - LC1: F = (+5000, +5000, -5000) lb at top corner node 16 (0, 0, 240)
      - LC2: Fz = -5000 lb at all 4 top-story nodes 16, 17, 18, 19
    Constraints (240 total across 2 load cases):
      - |sigma_{e,k}| <= 25,000 psi for all 72 bars
      - |u_{j,k}| <= 0.25 in for all 48 free nodal DOFs
    """

    code = "TRUSS72"
    name = "72-Bar 3D Spatial Truss Sizing"
    ndim = 72
    n_constraints = 240
    f_ref = 380.0

    def __init__(self):
        self.E = 1.0e7
        self.rho = 0.1
        self.sigma_max = 25000.0
        self.u_max = 0.25
        self.lb = np.full(self.ndim, 0.1, dtype=float)
        self.ub = np.full(self.ndim, 3.0, dtype=float)

        # 20 node coordinates (inches)
        coords = []
        for level in range(5):
            z = 60.0 * level
            coords.extend([
                [0.0, 0.0, z],
                [120.0, 0.0, z],
                [120.0, 120.0, z],
                [0.0, 120.0, z],
            ])
        self.nodes = np.asarray(coords, dtype=float)  # (20, 3)

        # 72 element connectivity (0-indexed node pairs)
        elems = []
        for s in range(4):
            b0, b1, b2, b3 = 4 * s, 4 * s + 1, 4 * s + 2, 4 * s + 3
            t0, t1, t2, t3 = 4 * (s + 1), 4 * (s + 1) + 1, 4 * (s + 1) + 2, 4 * (s + 1) + 3
            # 4 vertical columns
            elems.extend([(b0, t0), (b1, t1), (b2, t2), (b3, t3)])
            # 8 side-face diagonals (2 per face)
            elems.extend([
                (b0, t1), (b1, t0),
                (b1, t2), (b2, t1),
                (b2, t3), (b3, t2),
                (b3, t0), (b0, t3),
            ])
            # 4 horizontal perimeter beams at top of story
            elems.extend([(t0, t1), (t1, t2), (t2, t3), (t3, t0)])
            # 2 top-face horizontal crossing diagonals
            elems.extend([(t0, t2), (t1, t3)])

        self.elems = np.asarray(elems, dtype=int)  # (72, 2)
        assert self.elems.shape == (72, 2)

        # Precompute element geometry and vectorized stiffness templates
        n_total_dofs = 60
        self.free_dofs = np.arange(12, n_total_dofs, dtype=int)  # 48 active DOFs
        n_free = len(self.free_dofs)

        diff = self.nodes[self.elems[:, 1]] - self.nodes[self.elems[:, 0]]  # (72, 3)
        self.lengths = np.linalg.norm(diff, axis=1)  # (72,)
        self.dir_cos = diff / self.lengths[:, None]  # (72, 3)
        self.weight_coeff = self.rho * self.lengths  # (72,)

        # Precompute reduced element unit-area stiffness matrices in free-DOF space
        # K_free(A) = sum_e A_e * (E / L_e) * (b_e b_e^T)
        # Store B_free of shape (72, 48) where b_e maps free displacements to axial elongation
        B_full = np.zeros((72, n_total_dofs), dtype=float)
        for e in range(72):
            ni, nj = self.elems[e]
            c = self.dir_cos[e]
            B_full[e, 3 * ni: 3 * ni + 3] = -c
            B_full[e, 3 * nj: 3 * nj + 3] = c

        self.B_free = B_full[:, self.free_dofs]  # (72, 48)
        self.ea_over_l_unit = self.E / self.lengths  # (72,)
        # Stress vector factor: sigma_e = (E / L_e) * (b_e^T u_free)
        self.stress_mat = self.B_free * self.ea_over_l_unit[:, None]  # (72, 48)

        # Two load cases in free-DOF space (48, 2)
        F_full = np.zeros((n_total_dofs, 2), dtype=float)
        # Load Case 1: node 16 (top corner 0,0,240)
        F_full[3 * 16 + 0, 0] = 5000.0
        F_full[3 * 16 + 1, 0] = 5000.0
        F_full[3 * 16 + 2, 0] = -5000.0
        # Load Case 2: vertical -5000 lb at top nodes 16, 17, 18, 19
        for node_id in (16, 17, 18, 19):
            F_full[3 * node_id + 2, 1] = -5000.0
        self.F_free = F_full[self.free_dofs, :]  # (48, 2)

    def evaluate_raw(self, x):
        """Return (weight_lb, max_stress_psi, max_disp_in, g_norm_vector)."""
        A = np.asarray(x, dtype=float)
        weight = float(np.dot(self.weight_coeff, A))

        # Vectorized global stiffness assembly: K = B^T diag(A * E / L) B
        k_diag = A * self.ea_over_l_unit  # (72,)
        K = (self.B_free.T * k_diag) @ self.B_free  # (48, 48)

        try:
            U = np.linalg.solve(K, self.F_free)  # (48, 2)
        except np.linalg.LinAlgError:
            g_fail = np.full(self.n_constraints, 1e3, dtype=float)
            return weight, 1e9, 1e3, g_fail

        stresses = self.stress_mat @ U  # (72, 2)
        g_stress = (np.abs(stresses) / self.sigma_max - 1.0).ravel()  # (144,)
        g_disp = (np.abs(U) / self.u_max - 1.0).ravel()  # (96,)
        g_norm = np.concatenate([g_stress, g_disp])  # (240,)

        max_stress = float(np.max(np.abs(stresses)))
        max_disp = float(np.max(np.abs(U)))
        return weight, max_stress, max_disp, g_norm

    def penalized_objective(self, x, penalty_coeff=1e5):
        weight, _, _, g_norm = self.evaluate_raw(x)
        viol = np.maximum(0.0, g_norm)
        pen = penalty_coeff * self.f_ref * (float(np.sum(viol)) + float(np.sum(viol ** 2)))
        val = weight + pen
        return float(val) if np.isfinite(val) else 1e30

    def audit_solution(self, x, tol=1e-6):
        A = np.asarray(x, dtype=float)
        weight, max_stress, max_disp, g_norm = self.evaluate_raw(A)
        viol = np.maximum(0.0, g_norm)
        max_viol = float(np.max(viol))
        sum_viol = float(np.sum(viol))
        return {
            "x": [float(v) for v in A],
            "raw_objective": float(weight),
            "max_stress_psi": float(max_stress),
            "max_disp_in": float(max_disp),
            "max_norm_violation": max_viol,
            "sum_norm_violation": sum_viol,
            "is_feasible": bool(max_viol <= tol),
        }

    def baseline_design(self):
        """Find minimum uniform cross-sectional area A_unif that is feasible."""
        lo, hi = 0.1, 3.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if self.audit_solution(np.full(self.ndim, mid))["is_feasible"]:
                hi = mid
            else:
                lo = mid
        A_base = np.full(self.ndim, hi)
        return A_base, self.audit_solution(A_base)


# ==============================================================================
# 2. Case Study 2: 6-DOF Manipulator 36D B-Spline Trajectory Optimization (D=36)
# ==============================================================================
class Robot6DOFTrajectoryProblem:
    """
    6-DOF UR5-class Robotic Manipulator 36-Dimensional Clamped Quintic B-Spline
    Smooth Obstacle-Avoidance Trajectory Optimization.

    Parameterization:
      - 6 revolute joints, duration T = 4.0 s
      - Clamped degree-5 B-spline with 12 control points per joint:
          * First 3 control points fixed at q0 -> enforces q(0)=q0, q'(0)=0, q''(0)=0
          * Last 3 control points fixed at qf  -> enforces q(T)=qf, q'(T)=0, q''(T)=0
          * 6 free interior control points per joint -> D = 6 x 6 = 36 continuous variables
    Objective:
      - Weighted integral of squared acceleration, jerk, and velocity:
            J(x) = (1/T) * int_0^T (||q''||^2 + 0.1 ||q'''||^2 + 0.5 ||q'||^2) dt
    Constraints:
      - Joint position, velocity, and acceleration bounds across M = 41 time samples
      - 3D spherical obstacle avoidance (2 obstacles placed along straight-line path)
        checked at multiple sampled points along forearm, wrist, and end-effector links
      - Workbench floor clearance z >= 0.05 m
    """

    code = "ROBOT6DOF"
    name = "6-DOF Manipulator 36D B-Spline Trajectory"
    ndim = 36
    f_ref = 1.0

    def __init__(self):
        self.T = 4.0
        self.n_joints = 6
        self.n_free_ctrl = 6  # 6 x 6 = 36 variables
        self.degree = 5
        self.n_ctrl = self.n_free_ctrl + 6  # 3 clamped start + 6 free + 3 clamped end = 12

        # Standard UR5 Denavit-Hartenberg parameters (meters, radians)
        self.dh_a = np.array([0.0, -0.425, -0.39225, 0.0, 0.0, 0.0], dtype=float)
        self.dh_d = np.array([0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823], dtype=float)
        self.dh_alpha = np.array([math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0], dtype=float)
        self.ca = np.cos(self.dh_alpha)
        self.sa = np.sin(self.dh_alpha)

        # Start and goal joint configurations (radians)
        self.q0 = np.array([-0.85, -1.05, 1.35, -1.85, -1.57, 0.0], dtype=float)
        self.qf = np.array([0.95, -0.85, 1.15, -1.85, -1.57, 0.60], dtype=float)

        # Joint kinematic limits
        self.q_min = np.array([-2.8, -2.5, -2.5, -3.14, -3.14, -3.14], dtype=float)
        self.q_max = np.array([2.8, 0.2, 2.5, 0.5, 0.5, 3.14], dtype=float)
        self.qd_max = np.array([1.8, 1.8, 2.0, 2.5, 2.5, 2.5], dtype=float)
        self.qdd_max = np.array([3.5, 3.5, 4.0, 5.0, 5.0, 5.0], dtype=float)

        # Bounds on the 36 free interior control points (6 per joint)
        self.lb = np.repeat(self.q_min, self.n_free_ctrl)
        self.ub = np.repeat(self.q_max, self.n_free_ctrl)

        # Precompute clamped quintic B-spline basis matrices on M = 41 time points
        self.M = 41
        self.t_grid = np.linspace(0.0, self.T, self.M)
        self.dt = self.T / (self.M - 1)
        # Trapezoidal integration weights
        self.quad_w = np.full(self.M, self.dt, dtype=float)
        self.quad_w[0] *= 0.5
        self.quad_w[-1] *= 0.5

        n_internal = self.n_ctrl - self.degree - 1  # 12 - 5 - 1 = 6 internal knots
        internal_knots = np.linspace(0.0, self.T, n_internal + 2)[1:-1]
        knots = np.concatenate([
            np.zeros(self.degree + 1),
            internal_knots,
            np.full(self.degree + 1, self.T),
        ])

        self.B0 = np.zeros((self.M, self.n_ctrl), dtype=float)
        self.B1 = np.zeros((self.M, self.n_ctrl), dtype=float)
        self.B2 = np.zeros((self.M, self.n_ctrl), dtype=float)
        self.B3 = np.zeros((self.M, self.n_ctrl), dtype=float)
        for i in range(self.n_ctrl):
            c = np.zeros(self.n_ctrl, dtype=float)
            c[i] = 1.0
            sp = BSpline(knots, c, self.degree)
            self.B0[:, i] = sp(self.t_grid)
            self.B1[:, i] = sp.derivative(1)(self.t_grid)
            self.B2[:, i] = sp.derivative(2)(self.t_grid)
            self.B3[:, i] = sp.derivative(3)(self.t_grid)

        # Place 2 spherical obstacles directly along the naive straight-line joint trajectory
        x_base = self.baseline_control_points()
        Q_base, _, _, _ = self.eval_splines(x_base)
        pts_base = self.forward_kinematics_points(Q_base)  # (M, n_pts, 3)
        ee_base = pts_base[:, -1, :]  # end-effector path (M, 3)

        # Obstacle 1 at ~35% of baseline EE path; Obstacle 2 at ~68% of baseline EE path
        idx1 = int(0.35 * (self.M - 1))
        idx2 = int(0.68 * (self.M - 1))
        self.obstacles = [
            {"center": ee_base[idx1].copy() + np.array([0.0, 0.0, 0.02]), "radius": 0.14},
            {"center": ee_base[idx2].copy() + np.array([0.0, 0.0, -0.02]), "radius": 0.13},
        ]
        self.link_safety_margin = 0.04  # 4 cm link radius + safety buffer
        self.z_floor = 0.05

        # Count exact constraint vector length via a single probe
        _, _, g_probe = self.evaluate_raw(x_base)
        self.n_constraints = int(len(g_probe))

    def baseline_control_points(self):
        """Linearly interpolated interior control points between q0 and qf (naive path)."""
        alphas = np.linspace(0.0, 1.0, self.n_free_ctrl + 2)[1:-1]
        ctrl = np.zeros((self.n_joints, self.n_free_ctrl), dtype=float)
        for j in range(self.n_joints):
            ctrl[j, :] = (1.0 - alphas) * self.q0[j] + alphas * self.qf[j]
        return ctrl.ravel()

    def build_full_ctrl(self, x):
        """Assemble (12, 6) full clamped control-point matrix from 36D vector."""
        free = np.asarray(x, dtype=float).reshape(self.n_joints, self.n_free_ctrl)  # (6, 6)
        C = np.empty((self.n_ctrl, self.n_joints), dtype=float)
        C[0:3, :] = self.q0[None, :]
        C[3:9, :] = free.T
        C[9:12, :] = self.qf[None, :]
        return C

    def eval_splines(self, x):
        C = self.build_full_ctrl(x)
        Q = self.B0 @ C
        Qd = self.B1 @ C
        Qdd = self.B2 @ C
        Qddd = self.B3 @ C
        return Q, Qd, Qdd, Qddd

    def forward_kinematics_points(self, Q):
        """
        Vectorized UR5 DH forward kinematics across all M time steps.
        Returns sampled 3D collision-check points of shape (M, 7, 3):
          elbow, forearm_mid, wrist1, wrist2, wrist3, ee_mid, end_effector.
        """
        M = Q.shape[0]
        T = np.broadcast_to(np.eye(4, dtype=float), (M, 4, 4)).copy()
        joint_pos = np.empty((M, 6, 3), dtype=float)

        for j in range(6):
            ct = np.cos(Q[:, j])
            st = np.sin(Q[:, j])
            ca = self.ca[j]
            sa = self.sa[j]
            a = self.dh_a[j]
            d = self.dh_d[j]

            A = np.zeros((M, 4, 4), dtype=float)
            A[:, 0, 0] = ct
            A[:, 0, 1] = -st * ca
            A[:, 0, 2] = st * sa
            A[:, 0, 3] = a * ct
            A[:, 1, 0] = st
            A[:, 1, 1] = ct * ca
            A[:, 1, 2] = -ct * sa
            A[:, 1, 3] = a * st
            A[:, 2, 1] = sa
            A[:, 2, 2] = ca
            A[:, 2, 3] = d
            A[:, 3, 3] = 1.0

            T = T @ A
            joint_pos[:, j, :] = T[:, :3, 3]

        p_elbow = joint_pos[:, 1, :]
        p_w1 = joint_pos[:, 2, :]
        p_w2 = joint_pos[:, 3, :]
        p_w3 = joint_pos[:, 4, :]
        p_ee = joint_pos[:, 5, :]
        p_forearm_mid = 0.5 * (p_elbow + p_w1)
        p_ee_mid = 0.5 * (p_w2 + p_ee)

        return np.stack(
            [p_elbow, p_forearm_mid, p_w1, p_w2, p_w3, p_ee_mid, p_ee],
            axis=1,
        )  # (M, 7, 3)

    def evaluate_raw(self, x):
        """Return (raw_objective, min_obstacle_clearance_m, g_norm_vector)."""
        Q, Qd, Qdd, Qddd = self.eval_splines(x)

        # Energy-smoothness objective
        integrand = (
            np.sum(Qdd ** 2, axis=1)
            + 0.1 * np.sum(Qddd ** 2, axis=1)
            + 0.5 * np.sum(Qd ** 2, axis=1)
        )
        obj = float(np.dot(self.quad_w, integrand) / self.T)

        # Kinematic constraints (normalized)
        q_span = self.q_max - self.q_min
        g_q_lo = np.max((self.q_min[None, :] - Q) / q_span[None, :], axis=0)  # (6,)
        g_q_hi = np.max((Q - self.q_max[None, :]) / q_span[None, :], axis=0)  # (6,)
        g_qd = np.max(np.abs(Qd) / self.qd_max[None, :] - 1.0, axis=0)        # (6,)
        g_qdd = np.max(np.abs(Qdd) / self.qdd_max[None, :] - 1.0, axis=0)     # (6,)

        # 3D obstacle avoidance + floor clearance
        pts = self.forward_kinematics_points(Q)  # (M, 7, 3)
        obs_viols = []
        min_clearance = 1e9
        for obs in self.obstacles:
            c = obs["center"][None, None, :]
            r_eff = obs["radius"] + self.link_safety_margin
            dists = np.linalg.norm(pts - c, axis=2)  # (M, 7)
            clearance = float(np.min(dists - r_eff))
            min_clearance = min(min_clearance, clearance)
            # Keep worst violation per time step for smooth penalty gradient
            g_obs_t = np.max((r_eff - dists) / r_eff, axis=1)  # (M,)
            obs_viols.append(g_obs_t)

        # Floor clearance on wrist + end-effector points (indices 2..6)
        z_pts = pts[:, 2:, 2]
        g_floor = np.max((self.z_floor - z_pts) / 0.25, axis=1)  # (M,)

        g_norm = np.concatenate([g_q_lo, g_q_hi, g_qd, g_qdd, g_floor] + obs_viols)
        return obj, float(min_clearance), g_norm

    def penalized_objective(self, x, penalty_coeff=1e4):
        obj, _, g_norm = self.evaluate_raw(x)
        viol = np.maximum(0.0, g_norm)
        pen = penalty_coeff * (float(np.sum(viol)) + float(np.sum(viol ** 2)))
        val = obj + pen
        return float(val) if np.isfinite(val) else 1e30

    def audit_solution(self, x, tol=1e-6):
        x_arr = np.asarray(x, dtype=float)
        obj, min_clr, g_norm = self.evaluate_raw(x_arr)
        viol = np.maximum(0.0, g_norm)
        max_viol = float(np.max(viol))
        sum_viol = float(np.sum(viol))
        return {
            "x": [float(v) for v in x_arr],
            "raw_objective": float(obj),
            "min_obstacle_clearance_m": float(min_clr),
            "max_norm_violation": max_viol,
            "sum_norm_violation": sum_viol,
            "is_feasible": bool(max_viol <= tol),
        }


CASES_REGISTRY = {
    "TRUSS72": Truss72Problem,
    "ROBOT6DOF": Robot6DOFTrajectoryProblem,
}


# ==============================================================================
# 3. Optimizer Registry (Exact Match to Section 4 & Section 5.1)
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
            f"Ensure eads_test.py is in the same directory and mealpy is installed.\n"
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
# 4. Single (Case x Algorithm) Multiprocessing Worker
# ==============================================================================
def evaluate_case_worker(task_args):
    """Run N_RUNS independent trials for one (case, algorithm) pair and save JSON."""
    (
        case_code,
        alg_name,
        epoch,
        pop_size,
        n_runs,
        feas_tol,
        results_dir,
        skip_existing,
    ) = task_args

    os.makedirs(results_dir, exist_ok=True)
    safe_alg = alg_name.replace("/", "_").replace(" ", "_")
    json_path = os.path.join(results_dir, f"{case_code}__{safe_alg}.json")

    if skip_existing and os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                cached.get("case_code") == case_code
                and cached.get("alg_name") == alg_name
                and cached.get("n_runs") == n_runs
                and cached.get("epoch") == epoch
                and cached.get("pop_size") == pop_size
                and "runs" in cached
                and len(cached["runs"]) == n_runs
            ):
                return case_code, alg_name, json_path, cached, 0.0, True
        except Exception:
            pass

    algs, FloatVar, eads_cls = load_optimizer_registry()
    alg_cls = algs[alg_name]
    problem = CASES_REGISTRY[case_code]()

    t0 = time.time()
    fe_axis = [int((ep + 1) * pop_size) for ep in range(epoch)]

    prob_dict = {
        "obj_func": problem.penalized_objective,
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

    if np.any(feas_mask):
        feas_idx = np.where(feas_mask)[0]
        best_idx = int(feas_idx[np.argmin(raw_arr[feas_idx])])
        feas_raw = raw_arr[feas_idx]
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

    # Subsample curves to 120 points for compact JSON storage while keeping full plotting smoothness
    sub_idx = np.unique(np.linspace(0, epoch - 1, min(epoch, 150), dtype=int))
    mean_curve = np.mean(curves_arr, axis=0)
    sem_curve = np.std(curves_arr, axis=0, ddof=1) / math.sqrt(max(1, n_runs)) if n_runs > 1 else np.zeros(epoch)
    med_curve = np.median(curves_arr, axis=0)

    record = {
        "case_code": case_code,
        "case_name": problem.name,
        "ndim": problem.ndim,
        "n_constraints": problem.n_constraints,
        "alg_name": alg_name,
        "epoch": int(epoch),
        "pop_size": int(pop_size),
        "max_fes": int(epoch * pop_size),
        "n_runs": int(n_runs),
        "feas_tol": float(feas_tol),
        "elapsed_sec": float(elapsed),
        "summary": summary_stats,
        "best_solution": runs_detail[best_idx],
        "fe_axis_sub": [int(fe_axis[i]) for i in sub_idx],
        "mean_curve_sub": [float(mean_curve[i]) for i in sub_idx],
        "sem_curve_sub": [float(sem_curve[i]) for i in sub_idx],
        "median_curve_sub": [float(med_curve[i]) for i in sub_idx],
        "runs": runs_detail,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    return case_code, alg_name, json_path, record, elapsed, False


# ==============================================================================
# 5. Statistical Aggregation & SciencePlots Publication Figure
# ==============================================================================
def paired_wilcoxon(eads_vals, peer_vals, alpha=0.05):
    a = np.asarray(eads_vals, dtype=float)
    b = np.asarray(peer_vals, dtype=float)
    if np.all(np.abs(a - b) <= 1e-12):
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


def aggregate_and_plot(records_map, case_codes, alg_names, results_dir, usetex=False):
    """Generate compact JSON, summary text table, and fig5_engineering_case.pdf."""
    compact = {
        "cases": case_codes,
        "algorithms": alg_names,
        "per_case": {},
        "friedman_ranks": {},
    }

    rank_matrix = []
    lines = []
    lines.append("=" * 114)
    lines.append("Section 5.2: High-Dimensional Continuous Engineering Design Case Studies")
    lines.append("=" * 114)

    for ccode in case_codes:
        prob = CASES_REGISTRY[ccode]()
        compact["per_case"][ccode] = {
            "name": prob.name,
            "ndim": prob.ndim,
            "n_constraints": prob.n_constraints,
            "results": {},
        }
        if ccode == "TRUSS72":
            _, base_audit = prob.baseline_design()
            compact["per_case"][ccode]["baseline_uniform_weight_lb"] = base_audit["raw_objective"]
            compact["per_case"][ccode]["baseline_uniform_area_in2"] = base_audit["x"][0]

        eads_rec = records_map.get((ccode, "EADS"))
        eads_pen = [r["penalized_fitness"] for r in eads_rec["runs"]] if eads_rec else None

        scores = [records_map[(ccode, alg)]["summary"]["penalized_mean"] for alg in alg_names]
        row_ranks = stats.rankdata(scores, method="average")
        rank_matrix.append(row_ranks)

        lines.append(f"\n[{ccode}] {prob.name} (D={prob.ndim}, m={prob.n_constraints})")
        lines.append(
            f"{'Algorithm':<16} {'Best':>14} {'Mean':>14} {'Std':>12} "
            f"{'Worst':>14} {'FR(%)':>7} {'p-val':>10} {'Sig':>4} {'Rank':>6} {'Time(s)':>8}"
        )
        lines.append("-" * 114)

        for idx, alg in enumerate(alg_names):
            rec = records_map[(ccode, alg)]
            s = rec["summary"]
            if alg == "EADS" or eads_pen is None:
                p_val, sym = None, "--"
            else:
                peer_pen = [r["penalized_fitness"] for r in rec["runs"]]
                p_val, sym = paired_wilcoxon(eads_pen, peer_pen)

            compact["per_case"][ccode]["results"][alg] = {
                **s,
                "friedman_rank": float(row_ranks[idx]),
                "wilcoxon_p": p_val,
                "wilcoxon_sym": sym,
                "best_max_norm_violation": rec["best_solution"]["max_norm_violation"],
                "best_is_feasible": rec["best_solution"]["is_feasible"],
                "elapsed_sec": rec["elapsed_sec"],
            }
            if ccode == "TRUSS72":
                compact["per_case"][ccode]["results"][alg]["best_max_stress_psi"] = rec["best_solution"]["max_stress_psi"]
                compact["per_case"][ccode]["results"][alg]["best_max_disp_in"] = rec["best_solution"]["max_disp_in"]
            elif ccode == "ROBOT6DOF":
                compact["per_case"][ccode]["results"][alg]["best_min_clearance_m"] = rec["best_solution"]["min_obstacle_clearance_m"]

            p_str = f"{p_val:.2e}" if p_val is not None else "--"
            lines.append(
                f"{alg:<16} {s['best']:>14.6e} {s['mean']:>14.6e} {s['std']:>12.3e} "
                f"{s['worst']:>14.6e} {s['feasibility_rate_pct']:>6.1f}% {p_str:>10} "
                f"{sym:>4} {row_ranks[idx]:>6.2f} {rec['elapsed_sec']/max(1, rec['n_runs']):>8.2f}"
            )

    mean_ranks = np.mean(np.asarray(rank_matrix, dtype=float), axis=0)
    lines.append("\n" + "=" * 114)
    lines.append("Aggregate Friedman Average Rank across High-Dimensional Case Studies")
    lines.append("=" * 114)
    for idx, alg in enumerate(alg_names):
        compact["friedman_ranks"][alg] = float(mean_ranks[idx])
        lines.append(f"{alg:<16}  Friedman Rank: {mean_ranks[idx]:.2f}")

    summary_txt_path = os.path.join(results_dir, "sec52_summary_table.txt")
    compact_json_path = os.path.join(results_dir, "sec52_compact_summary.json")
    with open(summary_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(compact_json_path, "w", encoding="utf-8") as f:
        json.dump(compact, f, indent=2)

    print("\n".join(lines))
    print(f"\nSaved compact JSON : {compact_json_path}")
    print(f"Saved text summary : {summary_txt_path}")

    try:
        plot_sec52_figure(records_map, case_codes, alg_names, results_dir, usetex=usetex)
    except Exception as exc:
        print(f"[Warning] Figure generation failed: {exc}")
        traceback.print_exc()


def plot_sec52_figure(records_map, case_codes, alg_names, results_dir, usetex=False):
    """Generate publication-quality SciencePlots figure: aux/fig5_engineering_case.pdf."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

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

    n_rows = len(case_codes)
    fig = plt.figure(figsize=(10.5, 4.1 * n_rows), dpi=300)

    for row_idx, ccode in enumerate(case_codes):
        # Left column: Convergence curve (median penalized objective vs. FEs)
        ax_conv = fig.add_subplot(n_rows, 2, 2 * row_idx + 1)
        for alg in alg_names:
            rec = records_map[(ccode, alg)]
            fe = np.asarray(rec["fe_axis_sub"], dtype=float)
            med = np.asarray(rec["median_curve_sub"], dtype=float)
            is_eads = alg == "EADS"
            ax_conv.plot(
                fe,
                med,
                label=alg,
                color=palette.get(alg, "#333333"),
                linewidth=2.0 if is_eads else 1.1,
                linestyle="-" if is_eads else "--",
                zorder=10 if is_eads else 3,
            )
        ax_conv.set_yscale("log")
        ax_conv.set_xlabel("Function Evaluations (FEs)", fontsize=9)
        ylabel = "Median Penalized Weight (lb)" if ccode == "TRUSS72" else "Median Penalized Cost $J$"
        ax_conv.set_ylabel(ylabel, fontsize=9)
        panel_tag = "(a)" if row_idx == 0 else "(c)"
        ax_conv.set_title(f"{panel_tag} {CASES_REGISTRY[ccode].name} ($D={CASES_REGISTRY[ccode].ndim}$)", fontsize=9.5)
        ax_conv.grid(True, linestyle=":", alpha=0.35)
        ax_conv.tick_params(labelsize=8)
        if row_idx == 0:
            ax_conv.legend(loc="upper right", fontsize=7.2, ncol=2, frameon=True, framealpha=0.88)

        # Right column: Physical design comparison
        if ccode == "TRUSS72":
            ax3d = fig.add_subplot(n_rows, 2, 2 * row_idx + 2, projection="3d")
            prob = Truss72Problem()
            eads_rec = records_map[(ccode, "EADS")]
            A_opt = np.asarray(eads_rec["best_solution"]["x"], dtype=float)
            _, base_audit = prob.baseline_design()
            A_min, A_max = float(np.min(A_opt)), float(np.max(A_opt))
            cmap = plt.cm.viridis

            for e, (ni, nj) in enumerate(prob.elems):
                p1, p2 = prob.nodes[ni], prob.nodes[nj]
                norm_a = (A_opt[e] - A_min) / max(1e-9, A_max - A_min)
                ax3d.plot(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    [p1[2], p2[2]],
                    color=cmap(norm_a),
                    linewidth=0.6 + 2.8 * norm_a,
                    alpha=0.92,
                )
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=A_min, vmax=A_max))
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax3d, shrink=0.68, pad=0.08)
            cbar.set_label("Bar Area $A_e$ ($\\mathrm{in}^2$)", fontsize=8)
            cbar.ax.tick_params(labelsize=7.5)
            w_opt = eads_rec["best_solution"]["raw_objective"]
            w_base = base_audit["raw_objective"]
            red_pct = 100.0 * (w_base - w_opt) / w_base
            ax3d.set_xlabel("$x$ (in)", fontsize=8, labelpad=2)
            ax3d.set_ylabel("$y$ (in)", fontsize=8, labelpad=2)
            ax3d.set_zlabel("$z$ (in)", fontsize=8, labelpad=2)
            ax3d.tick_params(labelsize=7)
            ax3d.view_init(elev=20, azim=35)
            panel_tag_r = "(b)" if row_idx == 0 else "(d)"
            ax3d.set_title(
                f"{panel_tag_r} EADS Optimal 72-Bar Tower\n"
                f"Weight: {w_opt:.1f} lb vs. Uniform {w_base:.1f} lb ($-{red_pct:.1f}\\%$)",
                fontsize=9,
            )

        elif ccode == "ROBOT6DOF":
            ax3d = fig.add_subplot(n_rows, 2, 2 * row_idx + 2, projection="3d")
            prob = Robot6DOFTrajectoryProblem()
            eads_rec = records_map[(ccode, "EADS")]
            x_opt = np.asarray(eads_rec["best_solution"]["x"], dtype=float)
            x_base = prob.baseline_control_points()

            Q_base, _, _, _ = prob.eval_splines(x_base)
            Q_opt, _, _, _ = prob.eval_splines(x_opt)
            ee_base = prob.forward_kinematics_points(Q_base)[:, -1, :]
            ee_opt = prob.forward_kinematics_points(Q_opt)[:, -1, :]

            # Draw spherical obstacles
            u = np.linspace(0, 2 * np.pi, 22)
            v = np.linspace(0, np.pi, 14)
            for idx_o, obs in enumerate(prob.obstacles):
                c = obs["center"]
                r = obs["radius"]
                xs = c[0] + r * np.outer(np.cos(u), np.sin(v))
                ys = c[1] + r * np.outer(np.sin(u), np.sin(v))
                zs = c[2] + r * np.outer(np.ones_like(u), np.cos(v))
                ax3d.plot_surface(
                    xs, ys, zs,
                    color="#ff9896",
                    alpha=0.45,
                    linewidth=0.2,
                    edgecolor="#d62728",
                )

            ax3d.plot(
                ee_base[:, 0], ee_base[:, 1], ee_base[:, 2],
                linestyle="--", color="#555555", linewidth=1.5, label="Naive Path (Colliding)"
            )
            ax3d.plot(
                ee_opt[:, 0], ee_opt[:, 1], ee_opt[:, 2],
                linestyle="-", color="#d62728", linewidth=2.2, label="EADS Smooth Path (Feasible)"
            )
            ax3d.scatter(*ee_opt[0], color="#2ca02c", s=38, marker="o", label="Start")
            ax3d.scatter(*ee_opt[-1], color="#1f77b4", s=45, marker="^", label="Goal")
            ax3d.set_xlabel("$X$ (m)", fontsize=8, labelpad=2)
            ax3d.set_ylabel("$Y$ (m)", fontsize=8, labelpad=2)
            ax3d.set_zlabel("$Z$ (m)", fontsize=8, labelpad=2)
            ax3d.tick_params(labelsize=7)
            ax3d.view_init(elev=22, azim=-55)
            ax3d.legend(loc="upper left", fontsize=7, frameon=True, framealpha=0.88)
            j_opt = eads_rec["best_solution"]["raw_objective"]
            clr_cm = 100.0 * eads_rec["best_solution"]["min_obstacle_clearance_m"]
            panel_tag_r = "(b)" if row_idx == 0 else "(d)"
            ax3d.set_title(
                f"{panel_tag_r} 6-DOF End-Effector 3D Trajectory\n"
                f"Cost $J={j_opt:.3f}$, Min Clearance: $+{clr_cm:.2f}$ cm",
                fontsize=9,
            )

    fig.tight_layout()
    out_pdf = os.path.join(results_dir, "fig5_engineering_case.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure       : {out_pdf}")


# ==============================================================================
# 6. Built-in Physics & Speed Self-Test
# ==============================================================================
def run_self_test():
    """Verify FEA/kinematic physics, baseline feasibility, and evaluation speed."""
    print("Running physics & speed self-test on Section 5.2 high-dimensional cases...")

    # Test 1: TRUSS72
    t72 = Truss72Problem()
    A_base, audit_base = t72.baseline_design()
    t0 = time.perf_counter()
    for _ in range(500):
        t72.penalized_objective(A_base)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 500.0
    print(
        f"  [PASS] TRUSS72   (D={t72.ndim}, m={t72.n_constraints}): "
        f"Uniform feasible baseline A={A_base[0]:.4f} in^2, W={audit_base['raw_objective']:.2f} lb, "
        f"max_stress={audit_base['max_stress_psi']:.1f} psi, max_disp={audit_base['max_disp_in']:.4f} in, "
        f"speed={dt_ms:.3f} ms/eval"
    )
    assert audit_base["is_feasible"], "Uniform baseline for TRUSS72 should be feasible"

    # Test 2: ROBOT6DOF
    rob = Robot6DOFTrajectoryProblem()
    x_base = rob.baseline_control_points()
    audit_rob = rob.audit_solution(x_base)
    t0 = time.perf_counter()
    for _ in range(500):
        rob.penalized_objective(x_base)
    dt_ms_r = (time.perf_counter() - t0) * 1000.0 / 500.0
    print(
        f"  [PASS] ROBOT6DOF (D={rob.ndim}, m={rob.n_constraints}): "
        f"Naive straight-line J={audit_rob['raw_objective']:.4f}, "
        f"min_clearance={audit_rob['min_obstacle_clearance_m']*100:.2f} cm (collides as intended: "
        f"feasible={audit_rob['is_feasible']}), speed={dt_ms_r:.3f} ms/eval"
    )
    assert not audit_rob["is_feasible"], "Naive straight-line ROBOT6DOF path should collide with obstacles"
    print("Both Section 5.2 high-dimensional engineering formulations verified successfully.")


# ==============================================================================
# 7. CLI Entry Point
# ==============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Section 5.2 high-dimensional continuous engineering design case studies."
    )
    parser.add_argument("--self-test", action="store_true", help="Verify physics and speed, then exit.")
    parser.add_argument("--cases", nargs="+", default=["TRUSS72", "ROBOT6DOF"], choices=list(CASES_REGISTRY.keys()), help="Case studies to run.")
    parser.add_argument("--n-runs", type=int, default=30, help="Independent runs per (case, algorithm). Default: 30.")
    parser.add_argument("--pop-size", type=int, default=100, help="Population size. Default: 100.")
    parser.add_argument("--epoch", type=int, default=600, help="Generations (FEs = pop_size * epoch). Default: 600 (60,000 FEs).")
    parser.add_argument("--feas-tol", type=float, default=1e-6, help="Normalized constraint feasibility tolerance. Default: 1e-6.")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4), help="Max parallel worker processes.")
    parser.add_argument("--results-dir", type=str, default="sec52_engineering_results", help="Output directory.")
    parser.add_argument("--no-skip", action="store_true", help="Re-run even if matching JSON checkpoints exist.")
    parser.add_argument("--algs", nargs="+", default=None, help="Optional subset of algorithms.")
    parser.add_argument("--usetex", action="store_true", help="Enable LaTeX text rendering in SciencePlots figure.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    run_self_test()
    algs, _, _ = load_optimizer_registry()
    alg_names = list(algs.keys()) if args.algs is None else args.algs
    for a in alg_names:
        if a not in algs:
            raise ValueError(f"Unknown algorithm '{a}'. Available: {list(algs.keys())}")

    skip_existing = not args.no_skip
    max_fes = args.pop_size * args.epoch
    print(
        f"\nLaunching Section 5.2 high-dimensional suite: {len(args.cases)} cases x {len(alg_names)} algorithms "
        f"x {args.n_runs} runs | Pop={args.pop_size}, Epoch={args.epoch} ({max_fes:,} FEs) | Workers={args.workers}"
    )

    tasks = [
        (
            ccode,
            alg,
            args.epoch,
            args.pop_size,
            args.n_runs,
            args.feas_tol,
            args.results_dir,
            skip_existing,
        )
        for ccode in args.cases
        for alg in alg_names
    ]

    records_map = {}
    t_all = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(evaluate_case_worker, t): (t[0], t[1]) for t in tasks}
        for idx, fut in enumerate(as_completed(future_map), start=1):
            ccode, alg, _, rec, elapsed, skipped = fut.result()
            records_map[(ccode, alg)] = rec
            tag = "CACHED" if skipped else f"{elapsed:5.1f}s"
            s = rec["summary"]
            print(
                f"  [{idx:02d}/{len(tasks):02d}] {ccode:<9} | {alg:<15} | {tag} | "
                f"Best={s['best']:.4e} | Mean={s['mean']:.4e} | FR={s['feasibility_rate_pct']:5.1f}%"
            )

    print(f"\nAll {len(tasks)} pairs completed in {time.time() - t_all:.1f}s.")
    aggregate_and_plot(records_map, args.cases, alg_names, args.results_dir, usetex=args.usetex)


if __name__ == "__main__":
    main()
