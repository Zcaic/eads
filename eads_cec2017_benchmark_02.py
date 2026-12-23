"""
================================================================================
IEEE CEC-2017 模块化字典驱动 & 单算法多函数并行基准测试套件 (EADS_CEC2017_benchmark.py)
- 核心架构设计:
  1. 字典驱动的待测算法与待测函数配置:
     - `ALGORITHMS_DICT`: Key 为算法名称/标识，Value 为具体的算法类 (如 `DE.JADE`, `SHADE.OriginalSHADE`,
       `CoBiDE`, `EADS` 等，也支持传入 `(算法类, 参数字典)` 元组)。
       想要新增或取消某个对比算法，只需在 `ALGORITHMS_DICT` 中添加或注释掉对应行即可！
     - `FUNCTIONS_DICT` : Key 为测试函数名称，Value 为具体的 CEC-2017 函数类 (如 `cec2017.F12017`)。
       想要增删测试函数，同样只需在 `FUNCTIONS_DICT` 中取消注释或注释掉对应行即可！
  2. 细粒度单文件落盘 (1 个 JSON 文件 = 1 个优化算法 × 1 个测试函数):
     - 例如评测 2 个算法 × 12 个测试函数，将在 `./cec2017_results_dim{DIM}/` 下生成 24 个独立的 JSON 文件
       (命名格式: `F01_Shifted_and_Rotated_Bent_Cigar__EADS.json`)。
     - 当后续单独新增 1 个对比算法并注释掉其他已跑算法时，仅会生成该新算法的 JSON 文件，绝不覆盖已有其他算法数据！
     - 每个 JSON 文件完整保存函数评估次数横轴 `fe_axis`、每次独立运行的收敛曲线矩阵 `run_curves` (N_RUNS × EPOCH)、
       单次运行明细 `runs_detail` 以及预计算好的上下可信度边界曲线 (`mean_curve`, `std_curve`, `sem_curve`,
       `ci95_lower_curve`, `ci95_upper_curve`, `median_curve`, `q25_curve`, `q75_curve`, `min_curve`, `max_curve`)。
  3. 并行策略 (单算法内部多进程并行运行所有测试函数):
     - 外层按 `ALGORITHMS_DICT` 顺序遍历待测算法；
     - 内层针对当前算法，通过 `ProcessPoolExecutor` 同时在多个 CPU 核心上并行运行 `FUNCTIONS_DICT` 中的不同测试函数。
  4. 全目录自动扫描聚合后处理 (内置 `stats.mannwhitneyu` 与 `stats.wilcoxon` 双检验对比):
     - 每次运行结束后，自动扫描并读取 `./cec2017_results_dim{DIM}/` 下已存在的全部 JSON 文件（无论本次是否注释掉了旧算法），
       自动合并所有已测试算法的曲线与统计结果，重新生成：
       * Origin 宽表 CSV (`./cec2017_results_dim{DIM}/origin_csv/`，第一列为 `FEs`)；
       * 综合统计汇总表 (`CEC2017_D{DIM}_Summary_Table.txt`，同时展示 `stats.ranksums`、`stats.mannwhitneyu` 与 `stats.wilcoxon` 三种非参数检验结果)；
       * 独立检验版本汇总表 (`CEC2017_D{DIM}_Summary_Table_mannwhitneyu.txt` 与 `CEC2017_D{DIM}_Summary_Table_wilcoxon.txt`)；
       * 逐函数检验差异对照表 (`CEC2017_D{DIM}_StatTests_Comparison.txt`，列出每个函数的 p 值与判定符号差异)；
       * 300 DPI 半对数 `FEs` 收敛曲线对比大图 (`mealpy_cec2017_dim{DIM}_convergence.png`)。
================================================================================
"""

import os
import re
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# 锁定单进程内部底层矩阵运算线程数为 1，防止多进程并发时发生 CPU 线程过载争抢
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

# 配置 Matplotlib 字体回退链与负号显示，兼容 Windows/macOS/Linux 并消除中文字形缺失警告
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

import mealpy
from mealpy import FloatVar
from mealpy.evolutionary_based import DE, SHADE, ES
from mealpy.swarm_based import PSO
from mealpy.human_based import GSKA
from mealpy.physics_based import EO, FLA
from mealpy.sota_based import IMODE, LSHADEcnEpSin
from opfunu.cec_based import cec2017

# 从独立的 eads.py 模块同时导入 EADS 与重构后的 CoBiDE 算法类
from eads_test import EADS, CoBiDE, jSO, IPOP_CMA_ES


# ==============================================================================
# 1. 全局实验超参数配置
# ==============================================================================
DIM = 100                     # 可选 10, 30, 50, 100 (CEC-2017 官方支持维度; 30D 对应 Epoch=600, Pop=100)
EPOCH = 1500 
POP_SIZE = 200
MAX_FES = EPOCH * POP_SIZE   # 总函数评估次数预算 (30D 下 600 × 100 = 60,000 FEs; 50D 下 150,000 FEs)
N_RUNS = 30                  # 正式论文统计检验推荐设为 30 次 (快速验证可设为 5 次)
CEC_ZERO_TOL = 1e-8          # IEEE CEC-2017 官方标准零误差截断阈值 (Δf < 1e-8 记为 0.00e+00)

# 并行进程数: 单个算法同时在多少个 CPU 核心上并行运行不同的测试函数
MAX_WORKERS = min(12, os.cpu_count() or 4)

# 结果文件保存目录 (同一维度下的所有【单算法×单函数】JSON 文件统一存放在此目录，方便随时增补新算法后自动合并汇总)
RESULTS_DIR = f"cec2017_results_dim{DIM}"

# 断点跳过开关:
#   True  -> 若目录下已存在对应 (算法, 函数) 的 JSON 文件且运行次数匹配，直接跳过不重跑，秒级重算统计检验表！
#   False -> 对当前 ALGORITHMS_DICT 和 FUNCTIONS_DICT 中未注释的项强制重新评测并覆盖对应 JSON
SKIP_EXISTING_FILES = True

# 本文基准算法标识 (在汇总表和统计检验中自动作为最后一列基准对比对象)
EADS_KEY = "EADS (本文)"


# ==============================================================================
# 2. 待测算法字典 (ALGORITHMS_DICT)
#    - Key  : 算法名称/标识 (用于 JSON 文件命名、汇总表列标题及收敛图图例)
#    - Value: 算法的类 (Optimizer 子类)，或 (算法类, 额外初始化参数字典)
#    - 注意 : L-SHADE 与 GSKA 严格对齐修改前 build_optimizer() 的类优先级:
#             * L-SHADE 优先使用 SHADE.DevL_SHADE (若不存在则回退 OriginalL_SHADE / L_SHADE)
#             * GSKA    优先使用 GSKA.DevGSKA    (若不存在则回退 OriginalGSKA)
# ==============================================================================
ALGORITHMS_DICT = {
    "JADE":           DE.JADE,
    "SaDE":           DE.SADE if hasattr(DE, "SADE") else DE.SaDE,
    "SHADE":          SHADE.OriginalSHADE,
    "CoBiDE":         CoBiDE,
    "L-SHADE":        (
        SHADE.DevL_SHADE
        if hasattr(SHADE, "DevL_SHADE")
        else (SHADE.OriginalL_SHADE if hasattr(SHADE, "OriginalL_SHADE") else SHADE.L_SHADE)
    ),
    "LSHADE-cnEpSin": LSHADEcnEpSin.OriginalLSHADEcnEpSin,
    "GSKA":           GSKA.DevGSKA if hasattr(GSKA, "DevGSKA") else GSKA.OriginalGSKA,
    "jSO":            jSO,             # IEEE CEC-2017 top adaptive DE baseline
    "IPOP-CMA-ES":    IPOP_CMA_ES,     # Official pycma IPOP-CMA-ES restart baseline

    # --- 备选扩展对比算法 (含 KBS 近年代表性算法，随时取消注释即可加入测试) ---
    # "OriginalL-SHADE": SHADE.OriginalL_SHADE if hasattr(SHADE, "OriginalL_SHADE") else SHADE.L_SHADE,
    # "OriginalGSKA":    GSKA.OriginalGSKA,
    # "EO":              EO.OriginalEO,                                                 # Knowledge-Based Systems (2020)
    # "FLA":             FLA.OriginalFLA,                                               # Knowledge-Based Systems (2023)
    # "IMODE":           IMODE.OriginalIMODE,                                           # IEEE CEC-2020 冠军
    # "CMA-ES":          ES.CMA_ES if hasattr(ES, "CMA_ES") else ES.Simple_CMA_ES,      # 经典协方差矩阵进化策略
    # "CL-PSO":          PSO.CL_PSO,                                                    # 综合学习粒子群
    # "PSO":             PSO.OriginalPSO,                                               # 标准粒子群
    # "DE":              DE.OriginalDE if hasattr(DE, "OriginalDE") else DE.BaseDE,     # 标准差分进化
    # "SAP-DE":          DE.SAP_DE,                                                     # 自适应种群差分进化

    EADS_KEY:         EADS,  # 默认即为定稿版 (H=4, arc_rate=1.0, s2_mode="v14_champion")
}


# ==============================================================================
# 3. 待测函数字典 (FUNCTIONS_DICT)
#    - Key  : 测试函数名称/标识 (用于 JSON 文件命名、汇总表行标题及收敛图子图标题)
#    - Value: 具体的 opfunu CEC-2017 函数类 (或已实例化的函数对象)
#    - 灵活增删说明: 想要只跑部分代表性函数或排除某个函数，直接注释掉对应行即可！
# ==============================================================================
FUNCTIONS_DICT = {
    # --- 单峰函数 (Unimodal Functions, F1 ~ F2) ---
    "F1: Shifted and Rotated Bent Cigar":             cec2017.F12017,
    "F2: Shifted and Rotated Zakharov":               cec2017.F22017,

    # --- 基础多峰函数 (Multimodal Functions, F3 ~ F9) ---
    "F3: Shifted and Rotated Rosenbrock":             cec2017.F32017,
    "F4: Shifted and Rotated Rastrigin":              cec2017.F42017,
    "F5: Shifted and Rotated Schaffer F7":            cec2017.F52017,
    "F6: Shifted and Rotated Lunacek Bi-Rastrigin":   cec2017.F62017,
    "F7: Shifted and Rotated Non-Cont. Rastrigin":    cec2017.F72017,
    "F8: Shifted and Rotated Levy":                   cec2017.F82017,
    "F9: Shifted and Rotated Schwefel":               cec2017.F92017,

    # --- 混合函数 (Hybrid Functions, F10 ~ F19) ---
    "F10: Hybrid Function 1":                         cec2017.F102017,
    "F11: Hybrid Function 2":                         cec2017.F112017,
    "F12: Hybrid Function 3":                         cec2017.F122017,
    "F13: Hybrid Function 4":                         cec2017.F132017,
    "F14: Hybrid Function 5":                         cec2017.F142017,
    "F15: Hybrid Function 6":                         cec2017.F152017,
    "F16: Hybrid Function 7":                         cec2017.F162017,
    "F17: Hybrid Function 8":                         cec2017.F172017,
    "F18: Hybrid Function 9":                         cec2017.F182017,
    "F19: Hybrid Function 10":                        cec2017.F192017,

    # --- 复合函数 (Composition Functions, F20 ~ F29) ---
    "F20: Composition Function 1":                    cec2017.F202017,
    "F21: Composition Function 2":                    cec2017.F212017,
    "F22: Composition Function 3":                    cec2017.F222017,
    "F23: Composition Function 4":                    cec2017.F232017,
    "F24: Composition Function 5":                    cec2017.F242017,
    "F25: Composition Function 6":                    cec2017.F252017,
    "F26: Composition Function 7":                    cec2017.F262017,
    "F27: Composition Function 8":                    cec2017.F272017,
    "F28: Composition Function 9":                    cec2017.F282017,
    "F29: Composition Function 10":                   cec2017.F292017,
}


# ==============================================================================
# 4. 辅助函数: 文件命名、编号解析、实例构建与三种统计检验封装
# ==============================================================================
def extract_func_num(func_title):
    """从函数名称 (如 'F1: ...' 或 'F10: ...') 中提取整数序号用于自然排序，未匹配则返回 999"""
    m = re.match(r"^\s*[Ff](\d+)\b", str(func_title))
    return int(m.group(1)) if m else 999


def sanitize_token(text):
    """将算法名或函数名转换为安全的文件名片段"""
    if text == EADS_KEY:
        return "EADS"
    clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(text)).strip("_")
    return clean if clean else "item"


def make_single_pair_filename(func_title, alg_name):
    """
    生成【单个测试函数 × 单个优化算法】的独立 JSON 文件名。
    例如: F01_Shifted_and_Rotated_Bent_Cigar__EADS.json
          F01_Shifted_and_Rotated_Bent_Cigar__SHADE.json
    """
    f_num = extract_func_num(func_title)
    body = re.sub(r"^\s*[Ff]\d+\s*[:：\-]?\s*", "", str(func_title)).strip()
    safe_func = sanitize_token(body)[:36]
    safe_alg = sanitize_token(alg_name)
    if f_num < 999:
        return f"F{f_num:02d}_{safe_func}__{safe_alg}.json"
    return f"{sanitize_token(func_title)[:36]}__{safe_alg}.json"


def build_fe_axis(epoch, pop_size):
    """构建对应于每代采样点的函数评估次数 (FEs) 横轴列表: [pop_size, 2*pop_size, ..., epoch*pop_size]"""
    return [int((ep + 1) * pop_size) for ep in range(epoch)]


def instantiate_optimizer(alg_spec, epoch, pop_size):
    """
    根据 ALGORITHMS_DICT 中的 Value 实例化优化器:
    支持直接传入算法类 (如 `DE.JADE`, `EADS`) 或 `(算法类, 附加参数字典)` 元组。
    """
    if isinstance(alg_spec, tuple) and len(alg_spec) == 2:
        alg_cls, extra_kwargs = alg_spec[0], dict(alg_spec[1])
        return alg_cls(epoch=epoch, pop_size=pop_size, **extra_kwargs)
    elif isinstance(alg_spec, type):
        if issubclass(alg_spec, EADS):
            return alg_spec(epoch=epoch, pop_size=pop_size, H=4, arc_rate=1.0, s2_mode="v14_champion")
        return alg_cls_call(alg_spec, epoch, pop_size)
    elif callable(alg_spec):
        return alg_spec(epoch=epoch, pop_size=pop_size)
    else:
        raise TypeError(f"不支持的算法配置类型: {type(alg_spec)}，请传入算法类或 (算法类, kwargs) 元组。")


def alg_cls_call(alg_cls, epoch, pop_size):
    """标准算法类实例化封装"""
    return alg_cls(epoch=epoch, pop_size=pop_size)


def instantiate_cec_function(func_spec, ndim):
    """
    根据 FUNCTIONS_DICT 中的 Value 实例化 CEC 测试函数对象:
    支持直接传入 opfunu 函数类 (如 `cec2017.F12017`)、类名字符串或已实例化的函数对象。
    """
    if isinstance(func_spec, type):
        return func_spec(ndim=ndim)
    elif isinstance(func_spec, str):
        cls = getattr(cec2017, func_spec)
        return cls(ndim=ndim)
    elif hasattr(func_spec, "evaluate") and hasattr(func_spec, "f_global"):
        if getattr(func_spec, "ndim", ndim) == ndim:
            return func_spec
        return func_spec.__class__(ndim=ndim)
    elif callable(func_spec):
        return func_spec(ndim=ndim)
    else:
        raise TypeError(f"不支持的测试函数配置类型: {type(func_spec)}")


def run_three_nonparametric_tests(ref_raw, comp_raw, ref_mean, comp_mean, alpha_thresh=0.05):
    """
    对基准算法 (ref_raw) 与对比算法 (comp_raw) 的多次独立运行误差序列同时执行三种非参数检验:
      1. `ranksums`    : `scipy.stats.ranksums` (无结值方差修正的未配对秩和检验，原脚本写法)
      2. `mannwhitneyu`: `scipy.stats.mannwhitneyu` (带精确结值方差修正 Tie Correction 的 Mann-Whitney U 秩和检验)
      3. `wilcoxon`    : `scipy.stats.wilcoxon` (同随机种子逐次配对的 Wilcoxon 符号秩检验 Signed-Rank Test)

    返回字典:
      {
        "ranksums":     {"p": p_rs,  "sym": "+" / "≈" / "-", "idx": 0 / 1 / 2},
        "mannwhitneyu": {"p": p_mwu, "sym": "+" / "≈" / "-", "idx": 0 / 1 / 2},
        "wilcoxon":     {"p": p_wil, "sym": "+" / "≈" / "-", "idx": 0 / 1 / 2},
      }
      其中 idx=0 代表 '+' (基准算法显著更优), idx=1 代表 '≈' (无显著差异), idx=2 代表 '-' (基准算法显著更差)。
    """
    ref_arr = np.where(np.asarray(ref_raw, dtype=float) < CEC_ZERO_TOL, 0.0, np.asarray(ref_raw, dtype=float))
    comp_arr = np.where(np.asarray(comp_raw, dtype=float) < CEC_ZERO_TOL, 0.0, np.asarray(comp_raw, dtype=float))

    def _decide(p_val, r_arr, c_arr):
        if np.isnan(p_val) or p_val >= alpha_thresh:
            return "≈", 1
        # 当显著 (p < alpha_thresh) 时，优先按均值方向判定优劣；若均值极度接近则按中位数/秩和方向判定
        if not np.isclose(ref_mean, comp_mean, rtol=1e-4, atol=CEC_ZERO_TOL):
            return ("+", 0) if ref_mean < comp_mean else ("-", 2)
        med_r, med_c = float(np.median(r_arr)), float(np.median(c_arr))
        if not np.isclose(med_r, med_c, rtol=1e-4, atol=CEC_ZERO_TOL):
            return ("+", 0) if med_r < med_c else ("-", 2)
        return ("+", 0) if np.sum(r_arr < c_arr) >= np.sum(r_arr > c_arr) else ("-", 2)

    # 若两组样本完全一致 (如全部收敛到 0.00 或完全相同的吸引盆常数)，三种检验统一直接判为平局 '≈' (p = 1.0)
    if np.allclose(ref_arr, comp_arr, rtol=1e-4, atol=CEC_ZERO_TOL):
        tie_entry = {"p": 1.0, "sym": "≈", "idx": 1}
        return {
            "ranksums": dict(tie_entry),
            "mannwhitneyu": dict(tie_entry),
            "wilcoxon": dict(tie_entry),
        }

    # 1. stats.ranksums (无结值方差修正)
    try:
        _, p_rs = stats.ranksums(ref_arr, comp_arr)
        p_rs = float(p_rs)
    except Exception:
        p_rs = 1.0
    sym_rs, idx_rs = _decide(p_rs, ref_arr, comp_arr)

    # 2. stats.mannwhitneyu (带结值方差修正 Tie Correction)
    try:
        _, p_mwu = stats.mannwhitneyu(ref_arr, comp_arr, alternative="two-sided")
        p_mwu = float(p_mwu)
    except Exception:
        p_mwu = 1.0
    sym_mwu, idx_mwu = _decide(p_mwu, ref_arr, comp_arr)

    # 3. stats.wilcoxon (同随机种子配对符号秩检验 Signed-Rank Test)
    min_len = min(len(ref_arr), len(comp_arr))
    r_pair = ref_arr[:min_len]
    c_pair = comp_arr[:min_len]
    diff_pair = r_pair - c_pair
    # 将小于零误差阈值 (1e-8) 的微小浮点噪声差值归零，防止对零差样本产生伪秩
    diff_pair = np.where(np.abs(diff_pair) < CEC_ZERO_TOL, 0.0, diff_pair)

    if np.all(diff_pair == 0.0):
        p_wil = 1.0
    else:
        try:
            # 标准配对 Wilcoxon 符号秩检验 (zero_method="wilcox" 剔除零差对；若非零对过少自动回退 zsplit)
            n_nonzero = int(np.sum(diff_pair != 0.0))
            z_method = "wilcox" if n_nonzero >= 6 else "zsplit"
            _, p_wil = stats.wilcoxon(diff_pair, zero_method=z_method, alternative="two-sided")
            p_wil = float(p_wil)
        except Exception:
            p_wil = float(p_mwu)
    sym_wil, idx_wil = _decide(p_wil, r_pair, c_pair)

    return {
        "ranksums":     {"p": p_rs,  "sym": sym_rs,  "idx": idx_rs},
        "mannwhitneyu": {"p": p_mwu, "sym": sym_mwu, "idx": idx_mwu},
        "wilcoxon":     {"p": p_wil, "sym": sym_wil, "idx": idx_wil},
    }


# ==============================================================================
# 5. 顶层多核并行工作函数: 评测【单个优化算法 × 单个测试函数】并独立落盘 JSON
# ==============================================================================
def evaluate_alg_on_func_worker(task_args):
    """
    在独立 CPU 核心进程中运行【1 个算法 × 1 个测试函数】的完整 N_RUNS 次独立实验，
    并立即保存为只包含该算法与该测试函数的独立 JSON 文件。
    """
    (
        alg_name,
        alg_spec,
        func_title,
        func_spec,
        ndim,
        epoch,
        pop_size,
        n_runs,
        results_dir,
        skip_existing,
    ) = task_args

    os.makedirs(results_dir, exist_ok=True)
    file_name = make_single_pair_filename(func_title, alg_name)
    file_path = os.path.join(results_dir, file_name)
    fe_axis = build_fe_axis(epoch, pop_size)
    max_fes = int(epoch * pop_size)

    # 若开启断点续跑且该 (算法, 函数) 的独立 JSON 文件已存在且 n_runs 一致，直接读取返回
    if skip_existing and os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                cached.get("record_type") == "single_alg_func"
                and cached.get("alg_name") == alg_name
                and cached.get("func_title") == func_title
                and cached.get("n_runs") == n_runs
                and "result" in cached
                and "run_curves" in cached["result"]
            ):
                return alg_name, func_title, file_path, cached, 0.0, True
        except Exception:
            pass

    t_start = time.time()

    # 实例化 CEC-2017 函数对象
    cec_obj = instantiate_cec_function(func_spec, ndim=ndim)
    f_global = float(cec_obj.f_global)
    cls_name = cec_obj.__class__.__name__
    lb_vec = cec_obj.lb.tolist()
    ub_vec = cec_obj.ub.tolist()

    def error_func(x):
        err = float(cec_obj.evaluate(x) - f_global)
        return 0.0 if err < 1e-16 else err

    prob_dict = {
        "obj_func": error_func,
        "bounds": FloatVar(lb=lb_vec, ub=ub_vec, name="delta"),
        "minmax": "min",
        "log_to": None,  # 关闭子进程内部日志，防止多核并发时终端乱码
    }

    run_fits = []
    run_seeds = []
    run_curves = []
    runs_detail = []

    for r in range(n_runs):
        seed_val = r * 100 + 7
        run_seeds.append(int(seed_val))
        np.random.seed(seed_val)
        model = instantiate_optimizer(alg_spec, epoch=epoch, pop_size=pop_size)
        g_best = model.solve(prob_dict, seed=seed_val)

        # 遵循 IEEE CEC-2017 官方规则: 最终误差 < 1e-8 视为 0.0
        final_err = 0.0 if g_best.target.fitness < CEC_ZERO_TOL else float(g_best.target.fitness)
        run_fits.append(final_err)

        # 提取单次运行收敛曲线并对齐至 EPOCH 长度 (对应 fe_axis)
        curve = [float(v) for v in model.history.list_global_best_fit]
        if len(curve) == 0:
            curve = [final_err] * epoch
        elif len(curve) < epoch:
            curve = curve + [curve[-1]] * (epoch - len(curve))
        elif len(curve) > epoch:
            curve = curve[:epoch]

        run_curves.append(curve)
        runs_detail.append({
            "run_id": r + 1,
            "seed": int(seed_val),
            "final_error": final_err,
            "fe_axis": fe_axis,
            "curve": curve,
        })

    run_fits_arr = np.array(run_fits, dtype=float)
    curves_mat = np.array(run_curves, dtype=float)

    mean_curve_arr = np.mean(curves_mat, axis=0)
    std_curve_arr = np.std(curves_mat, axis=0)
    sem_curve_arr = std_curve_arr / np.sqrt(max(1, n_runs))
    ci95_lower_arr = np.maximum(mean_curve_arr - 1.96 * sem_curve_arr, 1e-16)
    ci95_upper_arr = mean_curve_arr + 1.96 * sem_curve_arr
    median_curve_arr = np.median(curves_mat, axis=0)
    q25_curve_arr = np.percentile(curves_mat, 25, axis=0)
    q75_curve_arr = np.percentile(curves_mat, 75, axis=0)
    min_curve_arr = np.min(curves_mat, axis=0)
    max_curve_arr = np.max(curves_mat, axis=0)

    mean_val = 0.0 if np.mean(run_fits_arr) < CEC_ZERO_TOL else float(np.mean(run_fits_arr))
    std_val = 0.0 if mean_val == 0.0 else float(np.std(run_fits_arr))

    alg_func_result = {
        "mean": mean_val,
        "std": std_val,
        "raw": run_fits_arr.tolist(),
        "run_seeds": run_seeds,
        "fe_axis": fe_axis,
        "run_curves": curves_mat.tolist(),
        "runs_detail": runs_detail,
        "mean_curve": mean_curve_arr.tolist(),
        "std_curve": std_curve_arr.tolist(),
        "sem_curve": sem_curve_arr.tolist(),
        "ci95_lower_curve": ci95_lower_arr.tolist(),
        "ci95_upper_curve": ci95_upper_arr.tolist(),
        "median_curve": median_curve_arr.tolist(),
        "q25_curve": q25_curve_arr.tolist(),
        "q75_curve": q75_curve_arr.tolist(),
        "min_curve": min_curve_arr.tolist(),
        "max_curve": max_curve_arr.tolist(),
    }

    elapsed = time.time() - t_start

    # 组装【单算法 × 单函数】JSON 数据包
    payload = {
        "record_type": "single_alg_func",
        "func_index": extract_func_num(func_title),
        "func_title": func_title,
        "cls_name": cls_name,
        "f_global": f_global,
        "alg_name": alg_name,
        "dim": ndim,
        "epoch": epoch,
        "pop_size": pop_size,
        "max_fes": max_fes,
        "fe_axis": fe_axis,
        "n_runs": n_runs,
        "elapsed_seconds": round(elapsed, 2),
        "result": alg_func_result,
    }

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return alg_name, func_title, file_path, payload, elapsed, False


# ==============================================================================
# 6. 扫描结果目录下所有已存在的 JSON 文件，自动聚合并导出 Origin CSV、汇总表与收敛图
# ==============================================================================
PREFERRED_ALG_ORDER = [
    "JADE",
    "SaDE",
    "SHADE",
    "CoBiDE",
    "L-SHADE",
    "LSHADE-cnEpSin",
    "GSKA",
    "OriginalL-SHADE",
    "OriginalGSKA",
    "EO",
    "FLA",
    "IMODE",
    "CMA-ES",
    "CL-PSO",
    "PSO",
    "DE",
    "SAP-DE",
]


def sort_alg_names(alg_set):
    """
    将扫描到的所有算法名称按规范顺序排列:
    1. 已知经典/主流对比算法按 PREFERRED_ALG_ORDER 顺序排在前面；
    2. 用户新增的其他自定义对比算法按字母顺序紧随其后；
    3. 本文算法 `EADS (本文)` 永远固定在最后一列作为基准对比列。
    """
    algs = list(alg_set)
    has_eads = EADS_KEY in algs
    others = [a for a in algs if a != EADS_KEY]

    ordered = [a for a in PREFERRED_ALG_ORDER if a in others]
    remaining = sorted([a for a in others if a not in PREFERRED_ALG_ORDER])
    final_list = ordered + remaining
    if has_eads:
        final_list.append(EADS_KEY)
    return final_list


def export_origin_csv_for_function(
    func_idx,
    func_title,
    fe_axis,
    alg_names_for_func,
    func_alg_data,
    results_dir,
):
    """
    为单个测试函数导出包含目录下所有已测算法的 Origin 宽表 CSV 文件 (第一列为 FEs)。
    """
    origin_dir = os.path.join(results_dir, "origin_csv")
    os.makedirs(origin_dir, exist_ok=True)
    body = re.sub(r"^\s*[Ff]\d+\s*[:：\-]?\s*", "", str(func_title)).strip()
    safe_func = sanitize_token(body)[:36]
    prefix = f"F{func_idx:02d}" if func_idx < 999 else f"Func{func_idx:02d}"
    csv_path = os.path.join(origin_dir, f"{prefix}_{safe_func}_origin_curves.csv")

    epoch = len(fe_axis)
    header = ["FEs", "Epoch"]
    for alg_name in alg_names_for_func:
        ad = func_alg_data[alg_name]
        safe_alg = "EADS" if alg_name == EADS_KEY else sanitize_token(alg_name)
        header.extend([
            f"{safe_alg}_Mean",
            f"{safe_alg}_Std",
            f"{safe_alg}_SEM",
            f"{safe_alg}_CI95_Lower",
            f"{safe_alg}_CI95_Upper",
            f"{safe_alg}_Median",
            f"{safe_alg}_Q25",
            f"{safe_alg}_Q75",
            f"{safe_alg}_Min",
            f"{safe_alg}_Max",
        ])
        n_r = len(ad["run_curves"])
        for r in range(n_r):
            header.append(f"{safe_alg}_Run{r + 1}")

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for ep in range(epoch):
            row = [int(fe_axis[ep]), ep + 1]
            for alg_name in alg_names_for_func:
                ad = func_alg_data[alg_name]
                ep_idx = min(ep, len(ad["mean_curve"]) - 1)
                row.extend([
                    ad["mean_curve"][ep_idx],
                    ad["std_curve"][ep_idx],
                    ad["sem_curve"][ep_idx],
                    ad["ci95_lower_curve"][ep_idx],
                    ad["ci95_upper_curve"][ep_idx],
                    ad["median_curve"][ep_idx],
                    ad["q25_curve"][ep_idx],
                    ad["q75_curve"][ep_idx],
                    ad["min_curve"][ep_idx],
                    ad["max_curve"][ep_idx],
                ])
                for r in range(len(ad["run_curves"])):
                    row.append(ad["run_curves"][r][ep_idx])
            writer.writerow(row)

    return csv_path


def _parse_single_alg_record(alg_data, fe_axis_default):
    """内部辅助函数: 标准化解析单个算法在单个函数上的统计与曲线数据"""
    raw_arr = np.array(alg_data["raw"], dtype=float)
    raw_arr = np.where(raw_arr < CEC_ZERO_TOL, 0.0, raw_arr)
    mean_val = 0.0 if np.mean(raw_arr) < CEC_ZERO_TOL else float(np.mean(raw_arr))
    std_val = 0.0 if mean_val == 0.0 else float(np.std(raw_arr))

    mean_curve = np.array(alg_data["mean_curve"], dtype=float)
    ep_len = len(mean_curve)
    run_curves = (
        np.array(alg_data["run_curves"], dtype=float)
        if "run_curves" in alg_data
        else np.expand_dims(mean_curve, axis=0)
    )
    std_curve = (
        np.array(alg_data["std_curve"], dtype=float)
        if "std_curve" in alg_data
        else np.std(run_curves, axis=0)
    )
    sem_curve = (
        np.array(alg_data["sem_curve"], dtype=float)
        if "sem_curve" in alg_data
        else std_curve / np.sqrt(max(1, len(run_curves)))
    )
    ci95_lower = (
        np.array(alg_data["ci95_lower_curve"], dtype=float)
        if "ci95_lower_curve" in alg_data
        else np.maximum(mean_curve - 1.96 * sem_curve, 1e-16)
    )
    ci95_upper = (
        np.array(alg_data["ci95_upper_curve"], dtype=float)
        if "ci95_upper_curve" in alg_data
        else mean_curve + 1.96 * sem_curve
    )
    median_curve = (
        np.array(alg_data["median_curve"], dtype=float)
        if "median_curve" in alg_data
        else np.median(run_curves, axis=0)
    )
    q25_curve = (
        np.array(alg_data["q25_curve"], dtype=float)
        if "q25_curve" in alg_data
        else np.percentile(run_curves, 25, axis=0)
    )
    q75_curve = (
        np.array(alg_data["q75_curve"], dtype=float)
        if "q75_curve" in alg_data
        else np.percentile(run_curves, 75, axis=0)
    )
    min_curve = (
        np.array(alg_data["min_curve"], dtype=float)
        if "min_curve" in alg_data
        else np.min(run_curves, axis=0)
    )
    max_curve = (
        np.array(alg_data["max_curve"], dtype=float)
        if "max_curve" in alg_data
        else np.max(run_curves, axis=0)
    )

    fe_axis = alg_data.get("fe_axis", fe_axis_default)
    if not fe_axis or len(fe_axis) != ep_len:
        fe_axis = build_fe_axis(ep_len, POP_SIZE)

    return {
        "mean": mean_val,
        "std": std_val,
        "raw": raw_arr,
        "fe_axis": np.array(fe_axis, dtype=float),
        "run_curves": run_curves.tolist(),
        "mean_curve": mean_curve.tolist(),
        "std_curve": std_curve.tolist(),
        "sem_curve": sem_curve.tolist(),
        "ci95_lower_curve": ci95_lower.tolist(),
        "ci95_upper_curve": ci95_upper.tolist(),
        "median_curve": median_curve.tolist(),
        "q25_curve": q25_curve.tolist(),
        "q75_curve": q75_curve.tolist(),
        "min_curve": min_curve.tolist(),
        "max_curve": max_curve.tolist(),
    }


def scan_all_existing_results_from_dir(results_dir, default_epoch=EPOCH, default_pop_size=POP_SIZE):
    """
    自动扫描 `results_dir` 目录下存在的所有 `.json` 结果文件:
    - 原生支持新版【单算法 × 单函数】JSON 文件 (`record_type == "single_alg_func"`)；
    - 同时向下兼容旧版【单函数多算法】JSON 文件 (`"algorithms"` 字段)，自动拆解合并。
    """
    if not os.path.exists(results_dir):
        raise FileNotFoundError(f"结果目录不存在: {results_dir}")

    results_summary = {}
    fe_axes = {}
    f_globals = {}
    discovered_algs = set()
    json_files = sorted([f for f in os.listdir(results_dir) if f.endswith(".json")])

    for jf in json_files:
        fpath = os.path.join(results_dir, jf)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as e:
            print(f"  [WARN] 跳过无法解析的 JSON 文件 {jf}: {e}")
            continue

        ep_val = int(payload.get("epoch", default_epoch))
        ps_val = int(payload.get("pop_size", default_pop_size))
        fe_axis_default = payload.get("fe_axis")
        if not fe_axis_default or len(fe_axis_default) != ep_val:
            fe_axis_default = build_fe_axis(ep_val, ps_val)

        # 情况 1: 新版【单算法 × 单函数】JSON 文件
        if payload.get("record_type") == "single_alg_func" or ("alg_name" in payload and "result" in payload):
            func_title = payload["func_title"]
            alg_name = payload["alg_name"]
            fg_val = float(payload.get("f_global", extract_func_num(func_title) * 100.0))

            results_summary.setdefault(func_title, {})
            f_globals[func_title] = fg_val
            parsed = _parse_single_alg_record(payload["result"], fe_axis_default)
            results_summary[func_title][alg_name] = parsed
            fe_axes[func_title] = parsed["fe_axis"]
            discovered_algs.add(alg_name)

        # 情况 2: 兼容旧版【单函数包含多个算法】JSON 文件
        elif "func_title" in payload and "algorithms" in payload:
            func_title = payload["func_title"]
            fg_val = float(payload.get("f_global", extract_func_num(func_title) * 100.0))
            results_summary.setdefault(func_title, {})
            f_globals[func_title] = fg_val
            for alg_name, alg_data in payload["algorithms"].items():
                parsed = _parse_single_alg_record(alg_data, fe_axis_default)
                if alg_name not in results_summary[func_title]:
                    results_summary[func_title][alg_name] = parsed
                fe_axes[func_title] = parsed["fe_axis"]
                discovered_algs.add(alg_name)

    sorted_func_titles = sorted(
        results_summary.keys(),
        key=lambda t: (extract_func_num(t), t),
    )
    sorted_alg_names = sort_alg_names(discovered_algs)

    for f_title in sorted_func_titles:
        f_idx = extract_func_num(f_title)
        avail_algs = [a for a in sorted_alg_names if a in results_summary[f_title]]
        if avail_algs:
            export_origin_csv_for_function(
                f_idx,
                f_title,
                fe_axes[f_title],
                avail_algs,
                results_summary[f_title],
                results_dir,
            )

    return (
        sorted_func_titles,
        sorted_alg_names,
        results_summary,
        fe_axes,
        f_globals,
        len(json_files),
    )


def analyze_and_plot_from_directory(
    results_dir,
    ndim=DIM,
    epoch=EPOCH,
    pop_size=POP_SIZE,
):
    """
    读取 `results_dir` 下存在的所有 JSON 文件，动态汇总所有已存在的算法与测试函数，
    同时计算 `stats.ranksums`、`stats.mannwhitneyu` (带结值修正) 与 `stats.wilcoxon` (同种子配对符号秩)
    三种统计检验结果，重新生成汇总表、逐函数检验差异对照表、Origin CSV 及 300 DPI 半对数收敛曲线图。
    """
    (
        func_titles,
        alg_names,
        results_summary,
        fe_axes,
        f_globals,
        n_json_files,
    ) = scan_all_existing_results_from_dir(
        results_dir, default_epoch=epoch, default_pop_size=pop_size
    )

    if not func_titles or not alg_names:
        print(f"[WARN] 目录 {results_dir} 中未找到任何有效的测试结果 JSON 文件，跳过汇总与绘图。")
        return

    n_funcs = len(func_titles)
    max_fes = int(epoch * pop_size)

    # 确定基准算法 (优先使用 EADS (本文)，若目录中暂未跑 EADS 则以最后一个算法作为基准)
    ref_alg = EADS_KEY if EADS_KEY in alg_names else alg_names[-1]
    comp_algs = [alg for alg in alg_names if alg != ref_alg]

    mean_wtl_stats = {alg: [0, 0, 0] for alg in comp_algs}
    ranksums_stats = {alg: [0, 0, 0] for alg in comp_algs}
    mannwhitney_stats = {alg: [0, 0, 0] for alg in comp_algs}
    wilcoxon_stats = {alg: [0, 0, 0] for alg in comp_algs}

    # 保存每个函数、每个对比算法在三种检验下的详细 p 值与符号，用于输出差异对照表
    per_func_test_details = []
    rank_matrix = []

    for func_title in func_titles:
        f_data = results_summary[func_title]
        if all(a in f_data for a in alg_names):
            means = [
                0.0 if f_data[a]["mean"] < CEC_ZERO_TOL else float(f"{f_data[a]['mean']:.5e}")
                for a in alg_names
            ]
            ranks = stats.rankdata(means, method="average")
            rank_matrix.append(ranks)

        if ref_alg in f_data:
            ref_raw = f_data[ref_alg]["raw"]
            ref_mean = f_data[ref_alg]["mean"]
            ref_std = f_data[ref_alg]["std"]
            n_samples = len(ref_raw)
            alpha_thresh = 0.10 if n_samples <= 5 else 0.05

            for alg in comp_algs:
                if alg not in f_data:
                    continue
                comp_raw = f_data[alg]["raw"]
                comp_mean = f_data[alg]["mean"]
                comp_std = f_data[alg]["std"]

                # 1. 均值直接胜平负
                if np.isclose(ref_mean, comp_mean, rtol=1e-2, atol=CEC_ZERO_TOL):
                    mean_wtl_stats[alg][1] += 1
                    mean_sym = "≈"
                elif ref_mean < comp_mean:
                    mean_wtl_stats[alg][0] += 1
                    mean_sym = "+"
                else:
                    mean_wtl_stats[alg][2] += 1
                    mean_sym = "-"

                # 2. 同时运行三种非参数统计检验
                test_res = run_three_nonparametric_tests(
                    ref_raw, comp_raw, ref_mean, comp_mean, alpha_thresh=alpha_thresh
                )
                ranksums_stats[alg][test_res["ranksums"]["idx"]] += 1
                mannwhitney_stats[alg][test_res["mannwhitneyu"]["idx"]] += 1
                wilcoxon_stats[alg][test_res["wilcoxon"]["idx"]] += 1

                per_func_test_details.append({
                    "func_title": func_title,
                    "alg": alg,
                    "ref_mean": ref_mean,
                    "ref_std": ref_std,
                    "comp_mean": comp_mean,
                    "comp_std": comp_std,
                    "mean_sym": mean_sym,
                    "rs_p": test_res["ranksums"]["p"],
                    "rs_sym": test_res["ranksums"]["sym"],
                    "mwu_p": test_res["mannwhitneyu"]["p"],
                    "mwu_sym": test_res["mannwhitneyu"]["sym"],
                    "wil_p": test_res["wilcoxon"]["p"],
                    "wil_sym": test_res["wilcoxon"]["sym"],
                })

    if len(rank_matrix) > 0:
        avg_ranks = np.mean(np.array(rank_matrix), axis=0)
    else:
        avg_ranks = np.zeros(len(alg_names))

    is_compact_mode = (len(alg_names) <= 4)
    col_w = 22 if is_compact_mode else 14
    opt_col_w = 16
    opt_col_title = "理论最优 f*(Δf*)"

    header = (
        f"{'CEC-2017 函数':<36} | "
        f"{opt_col_title:^{opt_col_w}} | "
        + " | ".join([f"{a[:col_w]:^{col_w}}" for a in alg_names])
    )
    div_line = "=" * len(header)

    print("\n" + div_line)
    print(
        f"  IEEE CEC-2017 (D={ndim}, MaxFEs={max_fes:,}) 全目录动态聚合汇总表 "
        f"(共扫描 {n_json_files} 个 JSON 文件 | {len(func_titles)} 个函数 × {len(alg_names)} 个算法)"
    )
    print(f"  [说明] 表中数值为适应度误差 Δf = f(x) - f* (零误差阈值 < {CEC_ZERO_TOL:.0e}，越接近 0 越优)")
    print(div_line)
    print(header)
    print(div_line)

    table_rows_for_file = []
    for func_title in func_titles:
        fg_val = f_globals.get(func_title, 0.0)
        opt_str = f"{fg_val:.0f} (0.00)".center(opt_col_w)
        row_str = f"{func_title[:36]:<36} | {opt_str} | "
        cell_strs = []
        for a in alg_names:
            if a not in results_summary[func_title]:
                cell_strs.append(f"{'N/A':^{col_w}}")
            elif is_compact_mode:
                m_v = results_summary[func_title][a]["mean"]
                s_v = results_summary[func_title][a]["std"]
                cell_strs.append(f"{m_v:.2e} ± {s_v:.1e}".center(col_w))
            else:
                m_v = results_summary[func_title][a]["mean"]
                cell_strs.append(f"{m_v:^{col_w}.2e}")
        row_str += " | ".join(cell_strs)
        print(row_str)
        table_rows_for_file.append(row_str)

    print(div_line)
    rank_cells = [f"{avg_ranks[i]:^{col_w}.2f}" for i in range(len(alg_names))]
    rank_line = (
        f"{'Friedman 平均排名 (越低越好)':<36} | "
        f"{'--':^{opt_col_w}} | "
        + " | ".join(rank_cells)
    )
    print(rank_line)
    print(div_line)

    def _build_stat_line(row_label, stat_dict, is_mean_row=False):
        cells = []
        for a in alg_names:
            if a == ref_alg:
                cells.append(f"{'-- (基准)':^{col_w}}" if is_compact_mode else f"{'--':^{col_w}}")
            else:
                w, t, l = stat_dict[a]
                if is_mean_row and is_compact_mode:
                    cells.append(f"{f'{w} 胜 / {t} 平 / {l} 负':^{col_w}}")
                else:
                    cells.append(f"{f'{w} / {t} / {l}':^{col_w}}")
        return f"{row_label:<36} | {'--':^{opt_col_w}} | " + " | ".join(cells)

    wtl_line = _build_stat_line("均值直接胜平负 (+/≈/-)", mean_wtl_stats, is_mean_row=True)
    rs_line = _build_stat_line("Wilcoxon 检验 [stats.ranksums]", ranksums_stats)
    mwu_line = _build_stat_line("Mann-Whitney U [stats.mannwhitneyu]", mannwhitney_stats)
    wil_line = _build_stat_line("Wilcoxon 符号秩 [stats.wilcoxon]", wilcoxon_stats)

    print(wtl_line)
    print(rs_line)
    print(mwu_line)
    print(wil_line)
    print(div_line)

    # 1. 保存包含三种统计检验对比的综合 Summary_Table.txt
    summary_txt_path = os.path.join(results_dir, f"CEC2017_D{ndim}_Summary_Table.txt")
    with open(summary_txt_path, "w", encoding="utf-8") as f:
        f.write(div_line + "\n")
        f.write(header + "\n")
        f.write(div_line + "\n")
        for r_str in table_rows_for_file:
            f.write(r_str + "\n")
        f.write(div_line + "\n")
        f.write(rank_line + "\n")
        f.write(div_line + "\n")
        f.write(wtl_line + "\n")
        f.write(rs_line + "\n")
        f.write(mwu_line + "\n")
        f.write(wil_line + "\n")
        f.write(div_line + "\n")
    print(f"[OK] 综合汇总统计表 (含 ranksums / mannwhitneyu / wilcoxon 三行对比) 已保存至: {summary_txt_path}")

    # 2. 分别额外保存单独采用 stats.mannwhitneyu 和 stats.wilcoxon 的纯净版汇总表
    mwu_single_line = _build_stat_line("Wilcoxon 检验 (+/≈/-)", mannwhitney_stats)
    mwu_txt_path = os.path.join(results_dir, f"CEC2017_D{ndim}_Summary_Table_mannwhitneyu.txt")
    with open(mwu_txt_path, "w", encoding="utf-8") as f:
        f.write(div_line + "\n")
        f.write(header + "\n")
        f.write(div_line + "\n")
        for r_str in table_rows_for_file:
            f.write(r_str + "\n")
        f.write(div_line + "\n")
        f.write(rank_line + "\n")
        f.write(div_line + "\n")
        f.write(wtl_line + "\n")
        f.write(mwu_single_line + "\n")
        f.write(div_line + "\n")

    wil_single_line = _build_stat_line("Wilcoxon 检验 (+/≈/-)", wilcoxon_stats)
    wil_txt_path = os.path.join(results_dir, f"CEC2017_D{ndim}_Summary_Table_wilcoxon.txt")
    with open(wil_txt_path, "w", encoding="utf-8") as f:
        f.write(div_line + "\n")
        f.write(header + "\n")
        f.write(div_line + "\n")
        for r_str in table_rows_for_file:
            f.write(r_str + "\n")
        f.write(div_line + "\n")
        f.write(rank_line + "\n")
        f.write(div_line + "\n")
        f.write(wtl_line + "\n")
        f.write(wil_single_line + "\n")
        f.write(div_line + "\n")
    print(f"[OK] 独立版本已分别保存至: {mwu_txt_path} 与 {wil_txt_path}")

    # 3. 输出并保存【三种非参数检验逐函数差异明细表】，直观展示哪些 (函数, 算法) 对在三种检验下出现分歧
    diff_records = [
        d for d in per_func_test_details
        if not (d["rs_sym"] == d["mwu_sym"] == d["wil_sym"])
        or (d["mean_sym"] != d["mwu_sym"])
        or (d["mean_sym"] != d["wil_sym"])
    ]
    comp_report_path = os.path.join(results_dir, f"CEC2017_D{ndim}_StatTests_Comparison.txt")
    diff_header = (
        f"{'函数':<28} | {'对比算法':<14} | {'EADS (Mean±Std)':<19} | {'对比算法 (Mean±Std)':<19} | "
        f"{'均值':^4} | {'ranksums (p)':^16} | {'mannwhitneyu (p)':^18} | {'wilcoxon (p)':^16}"
    )
    diff_div = "-" * len(diff_header)

    report_lines = [
        diff_div,
        f"  IEEE CEC-2017 (D={ndim}) 三种非参数检验 (ranksums vs mannwhitneyu vs wilcoxon) 差异诊断报告",
        "  [包含所有三种检验判定符号不一致、或均值胜负与统计检验不一致的 (函数, 算法) 组合]",
        diff_div,
        diff_header,
        diff_div,
    ]
    for d in diff_records:
        f_short = d["func_title"][:28]
        eads_str = f"{d['ref_mean']:.2e}±{d['ref_std']:.1e}"
        comp_str = f"{d['comp_mean']:.2e}±{d['comp_std']:.1e}"
        rs_str = f"{d['rs_sym']} ({d['rs_p']:.4f})"
        mwu_str = f"{d['mwu_sym']} ({d['mwu_p']:.4f})"
        wil_str = f"{d['wil_sym']} ({d['wil_p']:.4f})"
        report_lines.append(
            f"{f_short:<28} | {d['alg']:<14} | {eads_str:<19} | {comp_str:<19} | "
            f"{d['mean_sym']:^4} | {rs_str:^16} | {mwu_str:^18} | {wil_str:^16}"
        )
    report_lines.append(diff_div)

    print("\n" + "\n".join(report_lines))
    with open(comp_report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"[OK] 逐函数统计检验差异诊断表已保存至: {comp_report_path}")

    # 动态计算子图网格布局并绘制 300 DPI 半对数 FEs 收敛曲线大图
    if n_funcs <= 12:
        n_cols = 4
        n_rows = max(1, int(np.ceil(n_funcs / float(n_cols))))
        figsize = (22, 4.8 * n_rows)
    else:
        n_cols = 6
        n_rows = max(1, int(np.ceil(n_funcs / float(n_cols))))
        figsize = (28, 4.4 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.array(axes).reshape(-1)

    colors = {
        "JADE":           "#1f77b4",  # 沉稳蓝
        "SaDE":           "#8c564b",  # 栗棕色
        "SHADE":          "#ff7f0e",  # 琥珀橙
        "CoBiDE":         "#17becf",  # 青色
        "L-SHADE":        "#2ca02c",  # 森林绿
        "LSHADE-cnEpSin": "#9467bd",  # 典雅紫
        "GSKA":           "#bcbd22",  # 橄榄黄
        "jSO":            "#008b8b",  # Dark cyan
        "IPOP-CMA-ES":    "#e377c2",  # Magenta
        "EO":             "#e377c2",  # 玫粉 (KBS 2020)
        "FLA":            "#7f7f7f",  # 岩石灰 (KBS 2023)
        "IMODE":          "#393b79",  # 靛蓝
        "CMA-ES":         "#e377c2",  # 玫粉
        "CL-PSO":         "#7f7f7f",  # 中灰
        EADS_KEY:         "#d62728",  # 鲜艳红 (本文算法核心突出)
    }
    fallback_palette = ["#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363", "#6baed6", "#fd8d3c"]

    linestyles = {
        "JADE":           "--",
        "SaDE":           "-.",
        "SHADE":          "-.",
        "CoBiDE":         ":",
        "L-SHADE":        ":",
        "LSHADE-cnEpSin": "--",
        "GSKA":           "--",
        "jSO":            "-.",
        "IPOP-CMA-ES":    ":",
        "EO":             "-.",
        "FLA":            ":",
        "IMODE":          "-.",
        "CMA-ES":         ":",
        "CL-PSO":         "-.",
        EADS_KEY:         "-",   # 实线加粗
    }

    default_x_fes = np.arange(1, epoch + 1, dtype=float) * pop_size

    for idx, func_title in enumerate(func_titles):
        ax = axes[idx]
        x_fes = fe_axes.get(func_title, default_x_fes)

        for a_idx, alg_name in enumerate(alg_names):
            if alg_name not in results_summary[func_title]:
                continue
            rec = results_summary[func_title][alg_name]
            curve = np.array(rec["mean_curve"], dtype=float)
            sem_curve = np.array(rec["sem_curve"], dtype=float)
            plot_curve = np.maximum(curve, 1e-16)
            lower_band = np.maximum(curve - sem_curve, 1e-16)
            upper_band = np.maximum(curve + sem_curve, 1e-16)

            cur_x_fes = (
                rec["fe_axis"]
                if len(rec["fe_axis"]) == len(plot_curve)
                else np.arange(1, len(plot_curve) + 1, dtype=float) * pop_size
            )

            is_eads = (alg_name == EADS_KEY)
            plot_label = "EADS (Proposed)" if is_eads else alg_name
            c_hex = colors.get(alg_name, fallback_palette[a_idx % len(fallback_palette)])

            ax.plot(
                cur_x_fes,
                plot_curve,
                label=plot_label,
                color=c_hex,
                linestyle=linestyles.get(alg_name, "--"),
                linewidth=2.5 if is_eads else (1.8 if is_compact_mode else 1.3),
                alpha=1.0 if is_eads else 0.85,
                zorder=10 if is_eads else 3,
            )
            if is_compact_mode or is_eads:
                ax.fill_between(
                    cur_x_fes,
                    lower_band,
                    upper_band,
                    color=c_hex,
                    alpha=0.15 if is_eads else 0.09,
                    zorder=9 if is_eads else 2,
                )

        ax.set_yscale("log")
        ax.set_xlim(0, float(x_fes[-1]))
        ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0), useMathText=True)
        ax.xaxis.get_offset_text().set_fontsize(8)
        ax.set_title(func_title[:36], fontsize=10, fontweight="bold")
        ax.set_xlabel("Function Evaluations (FEs)", fontsize=8.5)
        ax.set_ylabel(r"Error $\Delta f$ (Log Scale)", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5 if is_compact_mode else 7.2, loc="upper right", framealpha=0.85)

    for idx in range(n_funcs, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    output_fig_path = os.path.join(results_dir, f"mealpy_cec2017_dim{ndim}_convergence.png")
    plt.savefig(output_fig_path, dpi=300)
    root_fig_path = f"mealpy_cec2017_7benchmarks_selected_dim{ndim}.png"
    plt.savefig(root_fig_path, dpi=300)
    print(f"[OK] 随函数评估次数 (FEs) 变化的收敛对比大图已重新生成并保存至: {output_fig_path} 与 {root_fig_path}")
    plt.show()


# ==============================================================================
# 7. 主程序入口: 按算法遍历 -> 单算法多进程并发运行所有测试函数 -> 扫描全目录生成图表与汇总表
# ==============================================================================
if __name__ == "__main__":
    print(f"[MEALPY] 成功加载官方优化库, 版本号: {mealpy.__version__}")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    active_algs = list(ALGORITHMS_DICT.items())
    active_funcs = list(FUNCTIONS_DICT.items())
    n_algs = len(active_algs)
    n_funcs = len(active_funcs)
    total_pairs = n_algs * n_funcs

    print("\n" + "=" * 120)
    print(f"  IEEE CEC-2017 模块化字典驱动基准测试启动 | 单算法并行多函数模式")
    print(
        f"  [实验规模] 维度 D = {DIM} | 本次激活算法数 = {n_algs} | 本次激活函数数 = {n_funcs} | "
        f"本次生成/检查 JSON 文件数 = {total_pairs} 个"
    )
    print(
        f"  [预算配置] 独立运行 = {N_RUNS} 次 | MaxFEs = {MAX_FES:,} (Epoch={EPOCH} × Pop={POP_SIZE}) | "
        f"并发进程数 = {MAX_WORKERS} | 跳过已有JSON = {SKIP_EXISTING_FILES}"
    )
    print(f"  [结果目录] ./{RESULTS_DIR}/ (每个 JSON 文件仅保存 1 个优化算法 × 1 个测试函数)")
    print(f"  [本次待测算法] {', '.join(ALGORITHMS_DICT.keys())}")
    print("=" * 120)

    overall_start = time.time()

    # 外层按算法顺序遍历；内层让当前算法在多个 CPU 核心上同时并行运行所有测试函数
    for alg_idx, (alg_name, alg_spec) in enumerate(active_algs, start=1):
        alg_start = time.time()
        print(f"\n>>> [{alg_idx}/{n_algs}] 开始并行评测算法 [{alg_name}] 在 {n_funcs} 个测试函数上的表现 (并发进程数={MAX_WORKERS})...")

        tasks = [
            (
                alg_name,
                alg_spec,
                func_title,
                func_spec,
                DIM,
                EPOCH,
                POP_SIZE,
                N_RUNS,
                RESULTS_DIR,
                SKIP_EXISTING_FILES,
            )
            for func_title, func_spec in active_funcs
        ]

        done_in_alg = 0
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_func = {
                executor.submit(evaluate_alg_on_func_worker, t): t[2] for t in tasks
            }

            for future in as_completed(future_to_func):
                f_title = future_to_func[future]
                try:
                    a_name, func_title, file_path, payload, elapsed, from_cache = future.result()
                    done_in_alg += 1
                    fg_val = payload.get("f_global", 0.0)
                    mean_err = payload["result"]["mean"]
                    std_err = payload["result"]["std"]
                    status_str = "读取已有JSON" if from_cache else f"耗时 {elapsed:.1f}s"

                    print(
                        f"    [{done_in_alg:02d}/{n_funcs:02d} 已保存] 算法: {a_name:<14} | "
                        f"函数: {func_title[:32]:<32} | f*={fg_val:.0f} | "
                        f"误差: {mean_err:.2e} ± {std_err:.1e} ({status_str}) -> {os.path.basename(file_path)}"
                    )
                except Exception as exc:
                    print(f"    [ERROR] 算法 [{alg_name}] 在函数 [{f_title}] 上运行异常: {exc}")
                    raise exc

        alg_elapsed = time.time() - alg_start
        print(f"<<< 算法 [{alg_name}] 的 {n_funcs} 个函数全部评测完毕，阶段耗时: {alg_elapsed:.1f}s")

    total_elapsed = time.time() - overall_start
    all_json_now = sorted([f for f in os.listdir(RESULTS_DIR) if f.endswith(".json")])
    print("\n" + "-" * 120)
    print(
        f"  [本次评测阶段完成] 耗时: {total_elapsed:.1f}s | "
        f"正在扫描目录 ./{RESULTS_DIR}/ 下全部已存在的 {len(all_json_now)} 个 JSON 文件以重新生成收敛图与 Summary_Table..."
    )
    print("-" * 120)

    # 无论本次运行了几个算法，统一扫描 RESULTS_DIR 下所有已存在的 JSON 文件，重新生成完整收敛大图与 Summary_Table.txt
    analyze_and_plot_from_directory(
        RESULTS_DIR,
        ndim=DIM,
        epoch=EPOCH,
        pop_size=POP_SIZE,
    )