
"""
R3 初态、过渡态、末态共吸附能量转换模块

功能：
1. 保留已经确认的 R3 初态共吸附转换；
2. 保留已经确认的 TS 能量转换；
3. 新增末态共吸附能量转换，使用与初态相同的能量参考；
4. 输出 IS、TS、FS 三个状态的统一参考能量；
5. 输出共吸附相互作用能及能量闭合审计 CSV。

重要：
E_FS_CatMAP_IS_reference_eV 是 R3 专属复合末态能量，
不能直接覆盖 C6H12O* 和 HaOHb* 的全局 formation_energy。
"""

import csv
import math
from pathlib import Path
from ase.symbols import string2symbols


# ============================================================
# 1. 通用形成能计算
# ============================================================

def _formation_energy(total, formula, slab, refs):
    """
    根据 DFT 总能量、裸板能量和原子参考能计算形成能。

    E_form = E_total - E_slab - sum(n_i * E_i)
    """

    value = float(total) - float(slab)

    for atom in string2symbols(formula):

        if atom not in refs:
            raise KeyError(
                f"缺少元素 {atom} 的原子参考能"
            )

        value -= float(refs[atom])

    return value


# ============================================================
# 2. 独立吸附态形成能
# ============================================================

def _sum_independent_formation_energies(
    items,
    slab_total,
    references
):
    """
    计算多个独立吸附物种的形成能之和。

    items 格式：
    [
        ('HaOOH', total_energy, 'H2O2'),
        ('C6H12', total_energy, 'C6H12')
    ]
    """

    values = {}

    for name, total, formula in items:

        values[name] = _formation_energy(
            total=total,
            formula=formula,
            slab=slab_total,
            refs=references
        )

    return values, sum(values.values())


# ============================================================
# 3. R3 共吸附能量转换
# ============================================================

def convert_r3(
    *,
    coadsorbed_is_total,
    coadsorbed_fs_total,
    ts_total,
    slab_total,
    references,
    independent_adsorbates,
    final_independent_adsorbates,
    initial_formula="C6H14O2",
    ts_formula="C6H14O2",
    final_formula="C6H14O2",
    output_csv="coadsorption_R3_energy_audit.csv",
):
    """
    R3 反应：

    IS:
    HaOOH* + C6H12*

    TS:
    HaOOH-C6H12*

    FS:
    C6H12O* + HaOHb*

    IS 和 FS 均使用真实共吸附 DFT 总能量。

    最终将三个状态统一映射到 CatMAP 独立初态参考基准。

    返回：
    E_IS_CatMAP_reference
    E_TS_CatMAP_reference
    E_FS_CatMAP_IS_reference
    """

    # --------------------------------------------------------
    # 3.1 输入数据检查
    # --------------------------------------------------------

    if coadsorbed_is_total is None:
        raise ValueError(
            "缺少 R3 共吸附初态 DFT 总能量"
        )

    if coadsorbed_fs_total is None:
        raise ValueError(
            "缺少 R3 共吸附末态 DFT 总能量"
        )

    if ts_total is None:
        raise ValueError(
            "缺少 R3 TS DFT 总能量"
        )

    is_atoms = sorted(
        string2symbols(initial_formula)
    )

    ts_atoms = sorted(
        string2symbols(ts_formula)
    )

    fs_atoms = sorted(
        string2symbols(final_formula)
    )

    if not (
        is_atoms == ts_atoms == fs_atoms
    ):
        raise ValueError(
            "R3 IS、TS、FS 元素组成不一致"
        )

    # --------------------------------------------------------
    # 3.2 IS：初态共吸附能量
    # --------------------------------------------------------

    E_IS_co = _formation_energy(
        total=coadsorbed_is_total,
        formula=initial_formula,
        slab=slab_total,
        refs=references
    )

    IS_individual, E_IS_ind = (
        _sum_independent_formation_energies(
            independent_adsorbates,
            slab_total,
            references
        )
    )

    # 初态共吸附相互作用能
    E_IS_interaction = E_IS_co - E_IS_ind

    # --------------------------------------------------------
    # 3.3 TS：保持已经确认的转换
    # --------------------------------------------------------

    E_TS_raw = _formation_energy(
        total=ts_total,
        formula=ts_formula,
        slab=slab_total,
        refs=references
    )

    # 真实 DFT 总能量差
    E_IS_to_TS_DFT = (
        float(ts_total)
        - float(coadsorbed_is_total)
    )

    # 沿用已确认的初态转换公式
    E_TS_CatMAP = (
        E_TS_raw - E_IS_interaction
    )

    # 独立初态参考下的 TS 能量核验
    E_TS_check = (
        E_IS_ind + E_IS_to_TS_DFT
    )

    E_TS_error = E_TS_CatMAP - E_TS_check

    if not math.isclose(
        E_TS_CatMAP,
        E_TS_check,
        rel_tol=1e-10,
        abs_tol=1e-8
    ):
        raise ArithmeticError(
            f"TS 转换核验失败，误差：{E_TS_error} eV"
        )

    # --------------------------------------------------------
    # 3.4 FS：末态真实共吸附能量
    # --------------------------------------------------------

    E_FS_co = _formation_energy(
        total=coadsorbed_fs_total,
        formula=final_formula,
        slab=slab_total,
        refs=references
    )

    FS_individual, E_FS_ind = (
        _sum_independent_formation_energies(
            final_independent_adsorbates,
            slab_total,
            references
        )
    )

    # 末态共吸附相互作用能
    E_FS_interaction = E_FS_co - E_FS_ind

    # --------------------------------------------------------
    # 3.5 关键修正：FS 转换到 CatMAP 初态参考
    # --------------------------------------------------------

    # IS、TS、FS 使用完全相同的参考平移量
    #
    # 参考平移量：
    # E_IS_ind - E_IS_co = -E_IS_interaction
    #
    # 因此：
    # E_FS_CatMAP = E_FS_co + E_IS_ind - E_IS_co

    E_reference_shift = (
        E_IS_ind - E_IS_co
    )

    E_FS_CatMAP = (
        E_FS_co + E_reference_shift
    )

    # 等价表达式：
    E_FS_CatMAP_check = (
        E_FS_co - E_IS_interaction
    )

    if not math.isclose(
        E_FS_CatMAP,
        E_FS_CatMAP_check,
        rel_tol=1e-10,
        abs_tol=1e-8
    ):
        raise ArithmeticError(
            "FS 参考转换公式核验失败"
        )

    # --------------------------------------------------------
    # --------------------------------------------------------
    # 3.6 三个状态的能量关系核算
    # --------------------------------------------------------

    E_IS_CatMAP = E_IS_ind

    # TS 已经完成初态共吸附参考转换
    E_TS_CatMAP = E_TS_raw - E_IS_interaction

    # FS 使用真实末态共吸附能量，
    # 并采用与 IS、TS 相同的参考平移
    E_FS_CatMAP = E_FS_co - E_IS_interaction

    # 统一采用 FS - TS、FS - IS 的方向
    E_TS_minus_IS = E_TS_CatMAP - E_IS_CatMAP

    E_FS_minus_IS = E_FS_CatMAP - E_IS_CatMAP

    E_FS_minus_TS = E_FS_CatMAP - E_TS_CatMAP

    # 原始 DFT 能量差核验
    E_FS_minus_TS_DFT = (
            float(coadsorbed_fs_total)
            - float(ts_total)
    )

    # 转换前后能量差必须一致
    E_FS_conversion_error = (
            E_FS_minus_TS - E_FS_minus_TS_DFT
    )

    if not math.isclose(
            E_FS_minus_TS,
            E_FS_minus_TS_DFT,
            rel_tol=1e-10,
            abs_tol=1e-8
    ):
        raise ArithmeticError(
            "R3 末态转换错误："
            f"{E_FS_conversion_error:.12g} eV"
        )

    # 输出结果
    print("\n========== R3 能量关系核验 ==========")

    print(f"TS - IS: {E_TS_minus_IS:.12f} eV")
    print(f"FS - IS: {E_FS_minus_IS:.12f} eV")
    print(f"FS - TS: {E_FS_minus_TS:.12f} eV")

    print(
        f"FS conversion error: "
        f"{E_FS_conversion_error:.12f} eV"
    )

    # --------------------------------------------------------
    # 3.7 返回结果
    # --------------------------------------------------------

    result = {

        # IS
        "E_IS_coadsorbed_formation_eV": E_IS_co,

        "E_IS_independent_sum_eV": E_IS_ind,

        "E_IS_coadsorption_interaction_eV": (
            E_IS_interaction
        ),

        "E_IS_CatMAP_reference_eV": E_IS_CatMAP,

        # TS
        "E_TS_raw_formation_eV": E_TS_raw,

        "E_TS_CatMAP_formation_eV": E_TS_CatMAP,

        "E_IS_to_TS_DFT_eV": E_IS_to_TS_DFT,

        "E_TS_conversion_error_eV": E_TS_error,

        # FS
        "E_FS_coadsorbed_formation_eV": E_FS_co,

        "E_FS_independent_sum_eV": E_FS_ind,

        "E_FS_coadsorption_interaction_eV": (
            E_FS_interaction
        ),

        "E_FS_CatMAP_IS_reference_eV": (
            E_FS_CatMAP
        ),

        # 统一参考下的能量关系
        "E_TS_minus_IS_eV": E_TS_minus_IS,

        "E_FS_minus_IS_eV": E_FS_minus_IS,

        "E_FS_minus_TS_eV": E_FS_minus_TS,

        "E_FS_minus_TS_DFT_eV": E_FS_minus_TS_DFT,

        "E_FS_conversion_error_eV": E_FS_conversion_error,

        "E_reference_shift_eV": E_reference_shift,

        # 独立物种能量
        "IS_individual_formation_energies_eV": (
            IS_individual
        ),

        "FS_individual_formation_energies_eV": (
            FS_individual
        ),
    }

    # --------------------------------------------------------
    # 3.8 输出 CSV 审计表
    # --------------------------------------------------------

    fields = [
        "parameter",
        "value_eV"
    ]

    audit_values = [
        ("E_IS_coadsorbed_formation", E_IS_co),
        ("E_IS_independent_sum", E_IS_ind),
        ("E_IS_coadsorption_interaction", E_IS_interaction),
        ("E_IS_CatMAP_reference", E_IS_CatMAP),

        ("E_TS_raw_formation", E_TS_raw),
        ("E_TS_CatMAP_formation", E_TS_CatMAP),
        ("E_IS_to_TS_DFT", E_IS_to_TS_DFT),
        ("E_TS_conversion_error", E_TS_error),

        ("E_FS_coadsorbed_formation", E_FS_co),
        ("E_FS_independent_sum", E_FS_ind),
        ("E_FS_coadsorption_interaction", E_FS_interaction),
        ("E_FS_CatMAP_IS_reference", E_FS_CatMAP),

        ("E_TS_minus_IS", E_TS_minus_IS),
        ("E_FS_minus_IS", E_FS_minus_IS),
        ("E_FS_minus_TS", E_FS_minus_TS),
        ("E_FS_minus_TS_DFT", E_FS_minus_TS_DFT),

        ("E_FS_conversion_error", E_FS_conversion_error),
        ("E_reference_shift", E_reference_shift),
    ]
    with Path(output_csv).open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for name, value in audit_values:

            writer.writerow({
                "parameter": name,
                "value_eV": f"{value:.12f}"
            })

    # --------------------------------------------------------
    # 3.9 输出终端核算结果
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("R3 初态共吸附能量")
    print("=" * 60)

    print(f"IS coadsorbed:       {E_IS_co:.12f} eV")
    print(f"IS independent sum:  {E_IS_ind:.12f} eV")
    print(f"IS interaction:      {E_IS_interaction:.12f} eV")

    print("\n" + "=" * 60)
    print("R3 TS 能量转换（保持原方案）")
    print("=" * 60)

    print(f"TS raw:              {E_TS_raw:.12f} eV")
    print(f"TS converted:        {E_TS_CatMAP:.12f} eV")
    print(f"TS conversion error: {E_TS_error:.12f} eV")

    print("\n" + "=" * 60)
    print("R3 末态共吸附能量转换")
    print("=" * 60)

    print(f"FS coadsorbed:       {E_FS_co:.12f} eV")
    print(f"FS independent sum:  {E_FS_ind:.12f} eV")
    print(f"FS interaction:      {E_FS_interaction:.12f} eV")
    print(f"Reference shift:     {E_reference_shift:.12f} eV")

    print(f"\nFS CatMAP reference: {E_FS_CatMAP:.12f} eV")

    print("\n" + "=" * 60)
    print("R3 三状态统一参考能量")
    print("=" * 60)

    print(f"IS: {E_IS_CatMAP:.12f} eV")
    print(f"TS: {E_TS_CatMAP:.12f} eV")
    print(f"FS: {E_FS_CatMAP:.12f} eV")

    print("\n" + "=" * 60)
    print("R3 能量关系核验")
    print("=" * 60)

    print(f"TS - IS: {E_TS_minus_IS:.12f} eV")
    print(f"FS - IS: {E_FS_minus_IS:.12f} eV")
    print(f"FS - TS: {E_FS_minus_TS:.12f} eV")

    print(
        f"FS conversion error: "
        f"{E_FS_conversion_error:.12f} eV"
    )

    print("\n" + "=" * 60)

    if E_FS_CatMAP < E_TS_CatMAP:
        print("结果：FS 低于 TS，末态共吸附稳定作用已反映在转换结果中。")
    else:
        print("结果：FS 不低于 TS，请检查原始 DFT 数据及参考态。")

    if E_FS_CatMAP < E_IS_CatMAP:
        print("结果：FS 低于 IS。")
    else:
        print("结果：FS 不低于 IS。")

    print("=" * 60)

    print(
        f"\nR3 能量审计文件：{Path(output_csv).resolve()}"
    )

    return result
