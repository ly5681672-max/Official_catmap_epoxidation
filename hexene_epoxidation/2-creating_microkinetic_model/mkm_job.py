from catmap import ReactionModel, analyze
from pathlib import Path
from math import isfinite
import shutil
import random
import csv
import time
from datetime import datetime


# ═════════════════════════════════════════════
#  脚本总览：加载 .mkm → 自动定网格 → 两次 run → 出图 → 导出 CSV → 归档 → 计时
#  · 物理参数（机理/温度/压力/容差/标度关系）一律去 alkene_epoxidation.mkm 改
#  · 网格密度、出图样式、数据导出、归档策略在本文件改；每个函数 docstring 标注了可调项与影响
# ═════════════════════════════════════════════

# ─────────────────────────────────────────────
#  工具函数
# ─────────────────────────────────────────────
def auto_descriptor_ranges(model, margin=0.8):
    """用各催化剂的真实 DFT 能量自动生成描述符网格范围；.mkm 里 descriptor_ranges=None 时必须有它。
    margin = 端点外扩比例：0 → 网格两端正好是最差/最好催化剂；调大 → 范围更宽但真实点在网格中更稀疏。
    返回 [[d1_min,d1_max],[d2_min,d2_max]]，顺序与 descriptor_names 严格一致。"""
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
    """现场快照：复制脚本同级所有文件（.mkm/energies/pkl/log）+ 输出图目录 → runs/run_<时间>_<随机3位>/。
    想排除大文件（.pkl、DEBUG 产物）就在下面的 for 循环里加过滤条件。"""
    runs_dir = Path(__file__).resolve().parent / 'runs'
    runs_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    rand_suffix = random.randint(0, 999)                            # 防同一秒内两次运行撞名
    run_name = f"run_{now.strftime('%Y%m%d_%H%M%S')}_{rand_suffix:03d}"
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    base = Path(__file__).resolve().parent
    script_file = Path(__file__).resolve()
    for f in base.iterdir():
        if f.is_file():
            shutil.copy2(f, run_dir / f.name)                       # ← 排除规则写在这里
    shutil.copytree(output_dir, run_dir / output_dir.name, dirs_exist_ok=True)   # dirs_exist_ok 需 Py≥3.8
    print(f"运行结果已保存到: {run_dir}")
    print(f"脚本快照已保存: {run_dir / script_file.name}")


def to_float(v):
    """mpmath 值 → 普通 float；1e-200 这类下溢统一记 0.0（CSV 里的极小速率即由此截断）。"""
    try:
        return float(v)
    except (OverflowError, ValueError):
        return 0.0


def export_tof_and_coverage(model, output_dir):
    """把「按描述符网格」存储的结果反查成「按催化剂」的一行一条记录，写 TOF_and_coverage.csv。
    CatMAP 的 map 里只有 (描述符点, 数值列表)、没有催化剂名，所以必须用最近邻把真实催化剂落回网格点。
    CSV 列顺序由 model.gas_names / model.adsorbate_names 决定，不能在此单独调整。"""
    tof_cvg_file = output_dir / 'TOF_and_coverage.csv'

    surface_descriptors = {}                                        # 催化剂名 → 它在描述符空间的坐标
    for i, surface in enumerate(model.surface_names):
        desc_vals = []
        for desc_name in model.descriptor_names:
            energies = model.species_definitions[desc_name].get("formation_energy")
            if energies and i < len(energies):
                desc_vals.append(float(energies[i]))
            else:
                desc_vals.append(None)
        if all(v is not None for v in desc_vals):
            surface_descriptors[surface] = tuple(desc_vals)

    tof_lookup = {}                                                 # map 展平成 {描述符坐标: 数值列表}
    for pt, tof_vals in model.turnover_frequency_map:
        key = tuple(to_float(x) for x in pt)
        tof_lookup[key] = [to_float(v) for v in tof_vals]
    cvg_lookup = {}
    for pt, cvg_vals in model.coverage_map:
        key = tuple(to_float(x) for x in pt)
        cvg_lookup[key] = [to_float(v) for v in cvg_vals]

    def find_nearest(target, lookup):
        """最近邻匹配：取欧氏距离平方最小的网格点。margin=0.8 时最值两个催化剂是精确命中，中间点为近似。"""
        if not lookup:
            return None
        best_key = None
        best_dist = float('inf')
        for key in lookup:
            dist = sum((a - b) ** 2 for a, b in zip(target, key))
            if dist < best_dist:
                best_dist = dist
                best_key = key
        return lookup[best_key]

    with open(tof_cvg_file, 'w', newline='') as f:
        writer = csv.writer(f)

        header = ['surface']
        header += ['descriptor_' + n.removesuffix('_s') for n in model.descriptor_names]
        header += ['TOF_' + g for g in model.gas_names]              # 顺序 = gas_names
        header += ['coverage_' + a for a in model.adsorbate_names]   # 顺序 = adsorbate_names
        writer.writerow(header)

        count = 0
        for surface, desc_vals in surface_descriptors.items():
            row = [surface]
            row += [f"{v:.6f}" for v in desc_vals]

            tof_data = find_nearest(desc_vals, tof_lookup)
            cvg_data = find_nearest(desc_vals, cvg_lookup)

            if tof_data:
                row += [f"{v:.6e}" for v in tof_data]
            else:
                row += ['N/A'] * len(model.gas_names)

            if cvg_data:
                row += [f"{v:.6e}" for v in cvg_data]
            else:
                row += ['N/A'] * len(model.adsorbate_names)

            writer.writerow(row)
            count += 1

    print(f"\nTOF 和覆盖率数据已保存到: {tof_cvg_file}")
    print(f"共导出 {count} 个催化剂表面的数据")

    print("\n── 各催化剂 TOF 摘要 ──")
    for surface, desc_vals in surface_descriptors.items():
        tof_data = find_nearest(desc_vals, tof_lookup)
        if tof_data:
            parts = [f"{g}={v:.3e}" for g, v in zip(model.gas_names, tof_data) if v > 0]
            tof_str = ", ".join(parts) if parts else "全部为0"
            print(f"  {surface}: {tof_str}")

    print("\n── 各催化剂覆盖率摘要 ──")
    for surface, desc_vals in surface_descriptors.items():
        cvg_data = find_nearest(desc_vals, cvg_lookup)
        if cvg_data:
            parts = [f"{a}={v:.3e}" for a, v in zip(model.adsorbate_names, cvg_data) if v > 1e-30]   # 显示阈值：想全看改成 0
            cvg_str = ", ".join(parts) if parts else "可忽略"
            print(f"  {surface}: {cvg_str}")


# ─────────────────────────────────────────────
#  模型加载与配置
# ─────────────────────────────────────────────
mkm_file = 'alkene_epoxidation.mkm'                        # 换机理/工况就改这个文件名
model = ReactionModel(setup_file=mkm_file)                 # .mkm 被 exec() 执行；没写出的参数走 CatMAP 默认

descriptor_pair = "_".join(name.removesuffix("_s") for name in model.descriptor_names)   # ['Ha_s','O_s'] → Ha_O
output_dir = Path(__file__).resolve().parent / f"descriptor_{descriptor_pair}"            # 换描述符后目录名自动变
output_dir.mkdir(parents=True, exist_ok=True)

print(f"当前描述符: {model.descriptor_names}")
print(f"图表输出目录: {output_dir}")

_t_total_start = time.perf_counter()
_t_checkpoints = [('模型加载', _t_total_start)]


def _t_mark(label):
    _t_checkpoints.append((label, time.perf_counter()))

model.descriptor_ranges = auto_descriptor_ranges(model, margin=0.8)   # 覆盖 .mkm 的 None；删掉此行则不会产出任何 map
_t_mark('描述符范围')
print("自动描述符范围:")
for name, bounds in zip(model.descriptor_names, model.descriptor_ranges):
    print(f"  {name}: {bounds}")


# ─────────────────────────────────────────────
#  第一次运行：基础速率图
#  · output_variables 用 .mkm 默认 ['coverage','rate'] → 得到 coverage_map / rate_map
#  · 从 .mkm 加载的模型没有 stdout 属性，run() 必定重算，.pkl 只当初猜
# ─────────────────────────────────────────────
model.run()                                                # 求解量 = resolution² 个描述符点（当前 15×15=225）
_t_mark('第1次运行(run)')

vm = analyze.VectorMap(model)                              # 纯绘图器：内部 copy(model) 存快照，不做任何计算

vm.plot_variable = 'rate'                                  # 数据源 = rate_map；可换 'coverage'/'production_rate' 等
vm.log_scale = True                                        # 速率跨几十个量级，必须对数色标
vm.min = 1e-140                                            # 色标下限（非过滤阈值）；图太白→调大，被截断→调小
vm.max = 1e-1
vm.plot(save=str(output_dir / 'rate.pdf'))

vm.unique_only = False                                     # 关去重 → 9 条单元反应全画
vm.plot(save=str(output_dir / 'all_rates.pdf'))
vm.unique_only = True                                      # 复原：数值完全相同的子图只画一张


# ─────────────────────────────────────────────
#  第二次运行：production_rate + turnover_frequency + rate_control
#  · 故意分两次：第二次沿用第一次的解作初猜，只为补齐新增变量，比一次跑完省
#  · 这些变量若和 .mkm 的 output_variables 重复，本段可整体删除
# ─────────────────────────────────────────────
model.output_variables += ['production_rate', 'turnover_frequency', 'rate_control']   # 累加，coverage/rate 仍在
model.run()
_t_mark('第2次运行(run)')

# ── 手动构建 rate_control_map（官方 mapper 没有 get_rate_control_map，不补就是空数据 / 空白 PDF）──
# 代价：每个网格点内部要按 (吸附态+过渡态) 逐维做数值 Jacobian ≈ 多解 11 次，是全流程最慢的一段
# 想提速：先降 .mkm 的 resolution，或给下面的循环加 "已有 map 就跳过" 的判断
import numpy as _np
print("正在计算 rate_control_map（DRC）...")
_resolution = model.resolution
if hasattr(_resolution, '__len__'):
    _resx, _resy = int(_resolution[0]), int(_resolution[1])   # resolution 支持标量或 [x,y] 两种写法
else:
    _resx = _resy = int(_resolution)
_d1_vals = _np.linspace(model.descriptor_ranges[0][0], model.descriptor_ranges[0][1], _resx)   # 重建与 mapper 相同的网格
_d2_vals = _np.linspace(model.descriptor_ranges[1][0], model.descriptor_ranges[1][1], _resy)
_rate_control_map = []
_total_pts = _resx * _resy
for _i, _d1 in enumerate(_d1_vals):
    for _j, _d2 in enumerate(_d2_vals):
        _desc = [_d1, _d2]
        _params = model.scaler.get_rxn_parameters(_desc)      # 描述符 → 反应参数
        _rc = model.solver.get_rate_control(_params)         # 无 try/except：单点不收敛会中断整个网格
        _rate_control_map.append([_desc, _rc])
        if (_i * _resy + _j + 1) % 100 == 0:                 # 进度打印密度；网格小可改成 10
            print(f"  DRC 进度: {_i * _resy + _j + 1}/{_total_pts}")
model.rate_control_map = _rate_control_map
model.output_labels['rate_control'] = [model.adsorbate_names, model.elementary_rxns]
# ⚠ 标签维度必须等于 DRC 矩阵形状：get_rate_control 返回 n_gas × n_parameter（本例 4×10 → 40 张子图）
#   若 rate_control.pdf 标题错位/空白，就改回源码默认 [model.gas_names, model.parameter_names]
print(f"rate_control_map 构建完成: {len(_rate_control_map)} 个点")
_t_mark('DRC map构建')

vm.production_rate_map = model.production_rate_map           # 必须手工回填：vm 的快照停在第一次 run，看不到新 map
vm.threshold = 1e-160                                        # 低于此值当 0
vm.include_empty = True                                      # 全 0 的子图也画，避免"图不见了"
vm.plot_variable = 'production_rate'
vm.min = 1e-160                                              # 液相生产率极小，下限不够小 → 整图被裁成同色
vm.max = 1e-30
vm.log_scale = True
vm.include_descriptors = False                               # 关默认 errorbar 标记（会画成大白菱形）；要标点请自己 scatter
vm.plot(save=str(output_dir / 'production_rate.pdf'))

vm.descriptor_labels = [                                     # 纯显示文字，不影响计算
    f"{name.removesuffix('_s')} reactivity [eV]"
    for name in model.descriptor_names
]
vm.subplots_adjust_kwargs = {'left': 0.2, 'right': 0.8, 'bottom': 0.15}   # 给 colorbar 和标题留白
vm.plot(save=str(output_dir / 'pretty_production_rate.pdf'))

vm.plot_variable = 'coverage'                                # 数据源换成 coverage_map
vm.log_scale = False
vm.min = 0
vm.max = 1                                                   # 覆盖度天然 0~1，用线性色标
vm.plot(save=str(output_dir / 'coverage.pdf'))

coverage_descriptor = 'C6H12OHaOHb_s'          # 环氧化物无独立吸附态，最接近的是 R3 共吸附复合物
if coverage_descriptor in model.adsorbate_names:
    _ci = list(model.adsorbate_names).index(coverage_descriptor)
    # 关键：coverage_map 里是 mpmath.mp m f，必须 to_float 压成 float 再喂给 vm；
    # 直接写 vm.max = None 会让 plot_separate 把 mpf 塞进 self.max，
    # np.clip(float64, 0, mpf) → object 数组 → contourf 内 np.isfinite 报 TypeError
    _vals = [to_float(row[_ci]) for _, row in vm.coverage_map]
    _hi = max(_vals) if _vals else 1.0
    vm.include_labels = [coverage_descriptor]
    vm.log_scale = False
    vm.min = 0.0
    vm.max = _hi if _hi > 0 else 1.0            # 自适应但保持 float 类型；全 0 时退化为 1 以免 levels 非单调
    vm.plot(save=str(output_dir / f"{coverage_descriptor.removesuffix('_s')}_coverage.pdf"))
else:
    print(f"跳过单物种覆盖率图：{coverage_descriptor} 不在 {model.adsorbate_names}")

# vm 的属性写在 _rxm 上、old_dict 恢复无效 → 必须手动复位，否则会污染后续绘图
vm.include_labels = None
vm.min, vm.max = 0.0, 1.0

sa = analyze.ScalingAnalysis(model)                          # 标度关系拟合质量（各吸附态 E 对描述符的散点+拟合线）
sa.plot(save=str(output_dir / 'scaling.pdf'))
_t_mark('生产速率与覆盖率图')


# ─────────────────────────────────────────────
#  DRC 分析（Degree of Rate Control）
# ─────────────────────────────────────────────
mm = analyze.MatrixMap(model)                                # VectorMap 子类，处理"每个点是一个矩阵"的输出；在第二次 run 之后创建，无需回填 map
mm.plot_variable = 'rate_control'
mm.log_scale = False
mm.min = -2
mm.max = 2                                                   # 对称色标：红 = 促进(DRC>0)，蓝 = 抑制(DRC<0)
mm.unique_only = False
mm.descriptor_labels = [
    f"{name.removesuffix('_s')} reactivity [eV]"
    for name in model.descriptor_names
]
mm.subplots_adjust_kwargs = {'left': 0.2, 'right': 0.8, 'bottom': 0.15}
mm.plot(save=str(output_dir / 'rate_control.pdf'))
_t_mark('DRC分析')


# ─────────────────────────────────────────────
#  数据导出 & 归档
# ─────────────────────────────────────────────
export_tof_and_coverage(model, output_dir)                   # 写 TOF_and_coverage.csv
_t_mark('数据导出')

save_run_to_archive(output_dir)                              # 注意：归档在写 log 之前，runs/ 里那份 log 不含本次耗时
_t_mark('归档保存')


# ─────────────────────────────────────────────
#  运行时间统计（写入 .log 文件）
#  记录方式：每 _t_mark 一次就多一个时间点，报表按"相邻两点之差"排格子
#  ⚠ 标签比实际内容早一步：名为「模型加载」的行其实是「算描述符范围」的耗时，
#     「描述符范围」那行才是第 1 次 run。要让标签和内容对应，把下面两处 _t_checkpoints[_i-1] 取的标签改用 _t_checkpoints[_i]
# ─────────────────────────────────────────────
_t_total_end = time.perf_counter()
_t_log_file = output_dir / f"{Path(mkm_file).stem}.log"


def _t_fmt(sec):
    """秒 → mm:ss（超过 1 小时显示 hh:mm:ss）。"""
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


with open(_t_log_file, 'a', encoding='utf-8') as _f:
    _f.write('\n' + '═' * 60 + '\n')
    _f.write('  运行时间统计\n')
    _f.write('═' * 60 + '\n')
    _f.write(f'  开始时间: {datetime.fromtimestamp(_t_total_start).strftime("%Y-%m-%d %H:%M:%S")}\n')
    _f.write(f'  结束时间: {datetime.fromtimestamp(_t_total_end).strftime("%Y-%m-%d %H:%M:%S")}\n')
    _f.write(f'  总耗时:   {_t_fmt(_t_total_end - _t_total_start)} ({_t_total_end - _t_total_start:.2f} 秒)\n')
    _f.write('─' * 60 + '\n')
    _f.write('  各阶段耗时:\n')
    for _i in range(1, len(_t_checkpoints)):
        _label, _t0 = _t_checkpoints[_i - 1]
        _,    _t1 = _t_checkpoints[_i]
        _dt = _t1 - _t0
        _f.write(f'    {_label:<22s}  {_t_fmt(_dt):>8s}  ({_dt:>7.2f} 秒)\n')
    _f.write('═' * 60 + '\n')

print(f"\n运行时间统计已追加到: {_t_log_file}")
print(f"总耗时: {_t_fmt(_t_total_end - _t_total_start)} ({_t_total_end - _t_total_start:.2f} 秒)")
for _i in range(1, len(_t_checkpoints)):
    _label, _t0 = _t_checkpoints[_i - 1]
    _,    _t1 = _t_checkpoints[_i]
    print(f"  {_label:<22s}  {_t1 - _t0:>7.2f} 秒")

