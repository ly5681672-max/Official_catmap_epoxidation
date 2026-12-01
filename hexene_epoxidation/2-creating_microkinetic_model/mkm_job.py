import sys
from pathlib import Path
from math import isfinite
import argparse
from types import MethodType
import shutil
import random
import csv
import time
from datetime import datetime
import numpy as _np
import matplotlib as mpl
import mpmath as _mp

catmap_source = Path(__file__).resolve().parents[2] / "catmap_official_source"
if not (catmap_source / "catmap" / "__init__.py").is_file():
    raise FileNotFoundError(
        "Expected the project CatMAP source at {}".format(catmap_source)
    )
sys.path.insert(0, str(catmap_source))

from catmap import ReactionModel, analyze
from multisite_solver import install_multisite_occupancy
# ═════════════════════════════════════════════
#  脚本总览：加载 .mkm → 自动定网格 → 网格求解 → DRC → 出图 → 导出 CSV → 归档
#  · 物理参数（机理/温度/压力/容差/标度关系）在 .mkm 改
#  · 网格密度、出图样式、导出与归档策略在本文件改
# ═════════════════════════════════════════════

# ─────────────────────────────────────────────
#  工具函数
# ─────────────────────────────────────────────
def auto_descriptor_ranges(model, margin=0.2):
    """从各催化剂的 DFT 能量自动生成描述符网格范围（.mkm 里 descriptor_ranges=None 时必需）。
    margin：端点外扩比例，0 → 两端正好是最差/最好催化剂；越大范围越宽但真实点在网格里越稀疏。
    返回 [[d1_min,d1_max],[d2_min,d2_max]]，顺序与 descriptor_names 一致。"""
    ranges = []
    for name in model.descriptor_names:
        data = model.species_definitions[name].get("formation_energy")
        if not isinstance(data, (list, tuple)):
            raise ValueError(f"{name}: 缺少逐催化剂能量数据")
        if len(data) != len(model.surface_names):
            raise ValueError(f"{name}: 能量数量与催化剂数量不一致")   # 与 .mkm 的 surface_names 长度必须对齐

        values = []
        for surface, energy in zip(model.surface_names, data):
            try:
                value = float(energy)
            except (ValueError, TypeError):
                raise ValueError(f"{surface}: {name} 缺少有效能量")
            if not isfinite(value):
                raise ValueError(f"{surface}: {name} 能量不是有限数值")
            values.append(value)

        low, high = min(values), max(values)
        if high <= low:
            raise ValueError(f"{name}: 数据没有有效跨度，无法自动确定范围")

        padding = (high - low) * margin
        ranges.append([low - padding, high + padding])
    return ranges


def save_run_to_archive(output_dir):
    """把脚本同级文件 + 输出图目录整个复制到 runs/run_<时间>_<随机3位>/，作为现场快照。
    想排除 .pkl / DEBUG 产物就在下面的 for 循环里加过滤。"""
    runs_dir = Path(__file__).resolve().parent / 'runs'
    runs_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    rand_suffix = random.randint(0, 999)                            # 防同秒撞名
    run_name = f"run_{now.strftime('%Y%m%d_%H%M%S')}_{rand_suffix:03d}"
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    base = Path(__file__).resolve().parent
    script_file = Path(__file__).resolve()
    for f in base.iterdir():
        if f.is_file():
            shutil.copy2(f, run_dir / f.name)                       # ← 排除规则加在这里
    shutil.copytree(output_dir, run_dir / output_dir.name, dirs_exist_ok=True)
    print(f"运行结果已保存到: {run_dir}")
    print(f"脚本快照已保存: {run_dir / script_file.name}")


def to_float(v):
    """mpmath 值 → float；下溢（如 1e-200）记 0.0。"""
    try:
        return float(v)
    except (OverflowError, ValueError):
        return 0.0


_JACOBIAN_H = _mp.mpf('1e-6')          # 相对步长：θ 跨 1e-200~1，绝对步长必错
_JACOBIAN_FLOOR = _mp.mpf('1e-180')    # 仅兜住 θ 恰为 0 的情形（须 < 10^-decimal_precision 之上）


def relative_numerical_jacobian(f, x, matrix, h=None, diff_idxs=None):
    """覆盖度自适应 FD 雅可比，替换 CatMAP 默认的 delta = max(|h*x_j|, h=1e-10)。

    官方默认对 θ≈1e-200 的物种给出 1e-10 的步长（大 190 个量级），
    使 Newton 方向失真并触发 'Stagnated or diverging residual'。
    """
    step = _JACOBIAN_H if h is None else _mp.mpf(h)
    x = matrix(x)
    fx = matrix(f(x))
    m, n = len(fx), len(x)
    J = matrix(m, n)
    if diff_idxs is None:
        diff_idxs = range(n)
    for j in diff_idxs:
        xj = x.copy()
        base = abs(xj[j])
        delta = base * step if base > 0 else _JACOBIAN_FLOOR
        xj[j] += delta
        Jj = (matrix(f(xj)) - fx) / delta
        for i in range(m):
            J[i, j] = Jj[i]
    return J


def multisite_rate_control(solver, rxn_parameters, max_initial_guesses):
    """Evaluate DRC with parameter-consistent residuals and alternate coverage seeds."""
    original_get_residual = solver.get_residual
    original_get_coverage = solver.get_coverage
    original_get_turnover_frequency = solver.get_turnover_frequency
    base_coverage = list(solver._coverage)
    failed_perturbations = []

    def residual_for_current_parameters(
        self, coverages, validate_coverages=True, refresh_rate_constants=True
    ):
        if validate_coverages and not self.use_numbers_solver:
            coverages = self.constrain_coverages(coverages)
        self._coverage = coverages
        if refresh_rate_constants:
            self.get_rate_constants(self._rxn_parameters, coverages)
        residuals = self.steady_state_function(coverages)
        if self.use_numbers_solver:
            return self._math.lsqnorm(residuals)
        return max(abs(value) for value in residuals)

    def retry_get_coverage(self, parameters, c0=None, **kwargs):
        guesses = []
        if c0 is not None:
            guesses.append(c0)
        guesses.extend(self.get_initial_coverage(parameters))
        last_error = None
        for guess in guesses[:max_initial_guesses]:
            try:
                return original_get_coverage(parameters, c0=guess, **kwargs)
            except ValueError as error:
                last_error = error
        failed_perturbations.append((list(parameters), last_error))
        raise ValueError(
            "Could not solve a perturbed DRC steady state after {} initial "
            "guesses: {}".format(min(len(guesses), max_initial_guesses), last_error)
        ) from last_error

    def turnover_from_base_coverage(self, parameters, *args, **kwargs):
        self._coverage = list(base_coverage)
        return original_get_turnover_frequency(parameters, *args, **kwargs)

    object.__setattr__(
        solver,
        "get_residual",
        MethodType(residual_for_current_parameters, solver),
    )
    object.__setattr__(
        solver, "get_coverage", MethodType(retry_get_coverage, solver)
    )
    object.__setattr__(
        solver,
        "get_turnover_frequency",
        MethodType(turnover_from_base_coverage, solver),
    )
    try:
        result = solver.get_rate_control(rxn_parameters)
        if failed_perturbations:
            # 官方 get_rate_control 会把失败列当 0 处理（伪 0 的 DRC 图不可信），
            # 这里整点置 NaN，让 MatrixMap 显出空洞并保留计数
            n_col = len(solver.adsorbate_names) + len(solver.transition_state_names)
            print("  DRC 扰动求解失败 {} 列，本点置 NaN；首个原因: {}".format(
                len(failed_perturbations), failed_perturbations[0][1]))
            result = [[float('nan')] * n_col for _ in solver.gas_names]
        return result
    finally:
        object.__setattr__(solver, "get_residual", original_get_residual)
        object.__setattr__(solver, "get_coverage", original_get_coverage)
        object.__setattr__(
            solver,
            "get_turnover_frequency",
            original_get_turnover_frequency,
        )


def export_tof_and_coverage(model, output_dir):
    """在每个催化剂的实际描述符坐标求稳态，并导出 TOF 与覆盖度。"""
    tof_cvg_file = output_dir / 'TOF_and_coverage.csv'

    surface_descriptors = {}                                        # 催化剂名 → 描述符坐标
    for i, surface in enumerate(model.surface_names):
        desc_vals = []
        for desc_name in model.descriptor_names:
            energies = model.species_definitions[desc_name].get("formation_energy")
            if not energies or i >= len(energies):
                raise ValueError(
                    "{}: missing descriptor energy {} for {}".format(
                        surface, desc_name, surface
                    )
                )
            value = float(energies[i])
            if not isfinite(value):
                raise ValueError(
                    "{}: non-finite descriptor energy {} for {}".format(
                        surface, desc_name, surface
                    )
                )
            desc_vals.append(value)
        surface_descriptors[surface] = tuple(desc_vals)

    coverage_map = getattr(model, "coverage_map", None)

    def nearest_coverage_guess(target):
        """最近网格覆盖度只用于初猜；最终值由精确描述符坐标重新求解。"""
        _, coverages = min(
            coverage_map,
            key=lambda entry: sum(
                (float(value) - target[i]) ** 2
                for i, value in enumerate(entry[0])
            ),
        )
        return list(coverages)

    rows = []
    for surface, desc_vals in surface_descriptors.items():
        row = [surface]
        row += [f"{v:.6f}" for v in desc_vals]

        descriptors = list(desc_vals)
        rxn_parameters = model.scaler.get_rxn_parameters(descriptors) #每个催化剂的真实描述符转换为反应参数
        model.solver._descriptors = descriptors
        initial_guesses = []
        if coverage_map:
            initial_guesses.append(nearest_coverage_guess(desc_vals))
        initial_guesses.extend(
            model.solver.get_initial_coverage(rxn_parameters)
        )

        coverages = None
        last_error = None
        for initial_coverage in initial_guesses[:model.max_initial_guesses]:
            try:
                # The nearest grid point is only a seed; get_coverage solves
                # again at this catalyst's exact descriptor coordinates.
                coverages = model.solver.get_coverage(
                    rxn_parameters, c0=initial_coverage
                )
                break
            except ValueError as error:
                last_error = error
        if coverages is None:
            raise ValueError(
                "Could not solve the exact descriptor point for {} after "
                "{} initial guesses: {}".format(
                    surface, min(len(initial_guesses), model.max_initial_guesses),
                    last_error,
                )
            ) from last_error

        steady_state_residual = max(
            abs(value) for value in model.solver.steady_state_function(coverages)
        )
        rates = model.solver.get_rate(
            rxn_parameters,
            coverages=coverages,
            verify_coverages=False,
        )
        tof_data = model.solver.get_turnover_frequency(
            rxn_parameters,
            rates=rates,
            verify_coverages=False,
        )

        row.append(f"{to_float(steady_state_residual):.6e}")
        row += [f"{to_float(v):.6e}" for v in tof_data]
        row += [f"{to_float(v):.6e}" for v in coverages]
        rows.append(row)

    header = ['surface']
    header += ['descriptor_' + n.removesuffix('_s') for n in model.descriptor_names]
    header += ['steady_state_residual']
    header += ['TOF_' + g for g in model.gas_names]
    header += ['coverage_' + a for a in model.adsorbate_names]
    with open(tof_cvg_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"\nTOF 和覆盖率数据已保存到: {tof_cvg_file}")
    print(f"共导出 {len(rows)} 个催化剂表面的数据")


# ─────────────────────────────────────────────
#  模型加载与配置
# ─────────────────────────────────────────────
arg_parser = argparse.ArgumentParser()
arg_parser.add_argument(
    "--exact-points-only",
    action="store_true",
    help="solve and export only the catalysts' exact descriptor points",
)
run_options = arg_parser.parse_args()

mkm_file = 'alkene_epoxidation.mkm'                        # 换机理/工况就改这个文件名
model = ReactionModel(setup_file=mkm_file)                 # .mkm 被 exec() 执行；没写出的参数走 CatMAP 默认
install_multisite_occupancy(model)                         # 显式按 Oa/TM/Ob/P 占位向量守恒

# analytical_jacobian=False 时 Newton 走 FD 雅可比；换掉带 1e-10 绝对下限的官方实现
import catmap.solvers.steady_state_solver as _sss_module
_sss_module.numerical_jacobian = relative_numerical_jacobian

descriptor_pair = "_".join(name.removesuffix("_s") for name in model.descriptor_names)   # ['Ha_s','O_s'] → Ha_O
output_dir = Path(__file__).resolve().parent / f"descriptor_{descriptor_pair}"            # 换描述符后目录名自动变
output_dir.mkdir(parents=True, exist_ok=True)

print(f"当前描述符: {model.descriptor_names}")
print(f"图表输出目录: {output_dir}")

_t_total_start = time.perf_counter()
_t_checkpoints = [('模型加载', _t_total_start)]


def _t_mark(label):
    _t_checkpoints.append((label, time.perf_counter()))

model.descriptor_ranges = auto_descriptor_ranges(model, margin=0.2)   # 覆盖 .mkm 的 None；删掉此行则不会产出任何 map
_t_mark('描述符范围')
print("自动描述符范围:")
for name, bounds in zip(model.descriptor_names, model.descriptor_ranges):
    print(f"  {name}: {bounds}")

if run_options.exact_points_only:
    # Initialize CatMAP's numerical backend and model components without
    # launching descriptor-grid mapping or the much more expensive DRC map.
    model.run(descriptor_ranges=None, resolution=None)
    model.solver.compile()
    export_tof_and_coverage(model, output_dir)
    print("仅精确描述符点计算完成；未运行网格、绘图或 DRC。")
    raise SystemExit(0)


# ─────────────────────────────────────────────
#  第一次运行：基础速率图
#  · .mkm 默认 output_variables=['coverage','rate'] → 得到 coverage_map / rate_map
#  · 从 .mkm 载入不会自动读 .pkl，run() 必定重算（.pkl 只能当额外初猜）
# ─────────────────────────────────────────────
for _variable in ('production_rate', 'turnover_frequency'):
    if _variable not in model.output_variables:
        model.output_variables.append(_variable)
model.run()                                                # 求解整个 descriptor grid 的完整速率/覆盖度输出
_t_mark('完整描述符网格求解')

vm = analyze.VectorMap(model)                              # 纯绘图器：内部 copy(model) 存快照，不做计算

vm.plot_variable = 'rate'                                  # 数据源 = rate_map
vm.log_scale = True                                        # 速率跨几十个量级 → 对数色标
vm.min = 1e-140                                            # 色标下限（非过滤阈值）；图太白→调大，被截断→调小
vm.max = 1e-1
vm.plot(save=str(output_dir / 'rate.pdf'))

vm.unique_only = False                                     # 关去重：所有单元反应都画
vm.plot(save=str(output_dir / 'all_rates.pdf'))
vm.unique_only = True                                      # 开启去重（默认 False）：数值完全相同的子图只画一张


# ── DRC 网格：每个点使用其自身稳态覆盖度作为初猜 ──
print("正在计算 rate_control_map（DRC）...")
_resolution = model.resolution
if hasattr(_resolution, '__len__'):
    _resx, _resy = int(_resolution[0]), int(_resolution[1])   # resolution 支持标量或 [x,y] 两种写法
else:
    _resx = _resy = int(_resolution)
_d1_vals = _np.linspace(model.descriptor_ranges[0][0], model.descriptor_ranges[0][1], _resx)
_d2_vals = _np.linspace(model.descriptor_ranges[1][0], model.descriptor_ranges[1][1], _resy)
_coverage_by_point = {
    tuple(round(float(value), 12) for value in point): list(coverages)
    for point, coverages in model.coverage_map
}
_rate_control_map = []
_drc_failed_points = []
_total_pts = _resx * _resy
for _i, _d1 in enumerate(_d1_vals):
    for _j, _d2 in enumerate(_d2_vals):
        _desc = [_d1, _d2]
        _point_key = tuple(round(float(value), 12) for value in _desc)
        if _point_key not in _coverage_by_point:
            print("  coverage_map 缺该点，DRC 置 NaN: {}".format(_desc))
            _drc_failed_points.append(_desc)
            _rate_control_map.append([_desc, [[float('nan')] * len(model.parameter_names)
                                              for _ in model.gas_names]])
            continue
        _params = model.scaler.get_rxn_parameters(_desc)
        model.solver._descriptors = _desc
        model.solver._rxn_parameters = _params
        model.solver._coverage = list(_coverage_by_point[_point_key])
        try:
            _rc = multisite_rate_control(
                model.solver, _params, model.max_initial_guesses
            )
        except ValueError as error:
            print("  DRC 点失败 {} : {}".format(_desc, error))
            _drc_failed_points.append(_desc)
            _rc = [[float('nan')] * len(model.parameter_names) for _ in model.gas_names]
        _rate_control_map.append([_desc, _rc])
        if (_i * _resy + _j + 1) % 25 == 0:
            print(f"  DRC 进度: {_i * _resy + _j + 1}/{_total_pts}")
model.rate_control_map = _rate_control_map
model.output_labels['rate_control'] = [model.gas_names, model.parameter_names]
print(f"rate_control_map 构建完成: {len(_rate_control_map)} 个点，失败 {len(_drc_failed_points)} 个")
_t_mark('DRC 网格求解')

vm.threshold = 1e-160                                        # 低于此值当 0
vm.include_empty = True                                      # 全 0 的子图也画，避免"图不见了"
vm.plot_variable = 'production_rate'
# 该网格速率约为 1e-120–1e-50；15 个精确点的环氧化物 TOF 最高约 1e-5。
vm.min = 1e-120
vm.max = 1e-5
vm.log_scale = True
vm.plot(save=str(output_dir / 'production_rate.pdf'))

# 描述符轴标签 + 留白：vm/mm 共用，纯显示文字，不影响计算
_descriptor_labels = [f"{n.removesuffix('_s')} reactivity [eV]" for n in model.descriptor_names]
_subplots_adjust = {'left': 0.2, 'right': 0.8, 'bottom': 0.15}   # 给 colorbar 和标题留白
vm.descriptor_labels = _descriptor_labels
vm.subplots_adjust_kwargs = _subplots_adjust

# pretty_production_rate.pdf：单独显示环氧化物生成率，避免混合气相物种掩盖活性趋势
# vm.plot(save=...) 内部只有 fig.savefig(save)，不能传 bbox_inches，所以先拿 fig 再手动保存
if 'C6H12O_g' not in model.output_labels['production_rate']:
    raise ValueError("C6H12O_g is missing from production_rate output labels")
vm.include_labels = ['C6H12O_g']
vm.colormap = mpl.colormaps['jet']
_fig = vm.plot(save=False)
_project_dir = Path(__file__).resolve().parents[3]
if str(_project_dir) not in sys.path:
    sys.path.insert(0, str(_project_dir))
from exact_rate_overlay import load_points, overlay
_truth = _project_dir / 'verification_runs/exact_numerical_roots_1e-3.csv'
_points = load_points(model, _truth)
overlay(_fig, _points, output_dir / 'exact_catalyst_points.csv')
_fig.savefig(str(output_dir / 'pretty_production_rate.pdf'), bbox_inches='tight')
vm.include_labels = None
vm.colormap = mpl.colormaps['YlGnBu_r']

vm.plot_variable = 'coverage'                                # 数据源换成 coverage_map
vm.log_scale = False
vm.min = 0
vm.max = 1                                                   # 覆盖度天然 0~1，用线性色标
vm.plot(save=str(output_dir / 'coverage.pdf'))

coverage_descriptor = 'C6H12OHaOHb_s'          # 环氧化物无独立吸附态，最接近的是 R3 共吸附复合物
if coverage_descriptor in model.adsorbate_names:
    _ci = list(model.adsorbate_names).index(coverage_descriptor)
    # coverage_map 里是 mpmath.mpf；不 to_float 直接给 vm，np.clip(float64,0,mpf) 会退化 object 使 contourf 崩
    _vals = [to_float(row[_ci]) for _, row in vm.coverage_map]
    _hi = max(_vals) if _vals else 1.0
    vm.include_labels = [coverage_descriptor]
    vm.log_scale = False
    vm.min = 0.0
    vm.max = _hi if _hi > 0 else 1.0            # 自适应且保持 float；全 0 时退化为 1，避免 levels 非单调
    vm.plot(save=str(output_dir / f"{coverage_descriptor.removesuffix('_s')}_coverage.pdf"))
else:
    print(f"跳过单物种覆盖率图：{coverage_descriptor} 不在 {model.adsorbate_names}")

sa = analyze.ScalingAnalysis(model)                          # 标度关系拟合质量（各吸附态 E 对描述符的散点+拟合线）
sa.plot(save=str(output_dir / 'scaling.pdf'))
_t_mark('生产速率与覆盖率图')


# ─────────────────────────────────────────────
#  DRC 分析（Degree of Rate Control）
# ─────────────────────────────────────────────
mm = analyze.MatrixMap(model)                                # VectorMap 子类：每个网格点是一个矩阵；第二次 run 后创建，无需回填 map
mm.plot_variable = 'rate_control'
mm.log_scale = False
mm.min = -2
mm.max = 2                                                   # 对称色标：正 = 促进 (DRC>0)，负 = 抑制 (DRC<0)
mm.unique_only = False
mm.descriptor_labels = _descriptor_labels
mm.subplots_adjust_kwargs = _subplots_adjust
mm.plot(save=str(output_dir / 'rate_control.pdf'))
_t_mark('DRC分析')


# ─────────────────────────────────────────────
#  数据导出 & 归档
# ─────────────────────────────────────────────
export_tof_and_coverage(model, output_dir)                   # 写 TOF_and_coverage.csv
_t_mark('数据导出')

save_run_to_archive(output_dir)                              # 早于 .log 写入，runs/ 里那份 log 不含本次耗时
_t_mark('归档保存')


# ─────────────────────────────────────────────
#  运行时间统计：总耗时 + 各阶段耗时，追加到 .log 并打印
#  · 阶段标签沿用「区间起点」标签（名为「模型加载」那行其实是「算描述符范围」的耗时）
# ─────────────────────────────────────────────
_t_total_end = time.perf_counter()
_t_log_file = output_dir / f"{Path(mkm_file).stem}.log"
_t_text = f"总耗时: {_t_total_end - _t_total_start:.2f} 秒\n" + "\n".join(
    f"  {_t_checkpoints[_i - 1][0]}: {_t_checkpoints[_i][1] - _t_checkpoints[_i - 1][1]:.2f} 秒"
    for _i in range(1, len(_t_checkpoints))) + "\n"
with open(_t_log_file, 'a', encoding='utf-8') as _f:
    _f.write(_t_text)
print("\n运行时间统计:\n" + _t_text)
