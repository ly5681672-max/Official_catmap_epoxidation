
"""
CatMAP 共吸附能量转换模块

支持：
R3：OOH* + C6H12* -> TS_R3
R5：Hb* + O* -> TS_R5

目的：
将真实共吸附 NEB 初态参考下的 TS 形成能，
转换到 CatMAP 独立吸附态参考下。

原始 DFT 数据只读，不修改。
"""

import csv
import math
from pathlib import Path
from ase.symbols import string2symbols


def formation_energy(total_energy, formula, slab_total, references):
    """按照 generate_input.py 的原子参考能定义计算形成能。"""

    energy = float(total_energy) - float(slab_total)

    for atom in string2symbols(formula):
        if atom not in references:
            raise KeyError(f"缺少元素 {atom} 的原子参考能")
        energy -= float(references[atom])

    return energy


def convert_coadsorption_steps(
    steps,
    slab_total,
    references,
    output_csv="coadsorption_energy_audit.csv",
):
    """
    批量转换不同反应步骤的共吸附 NEB 能量。

    steps 中每个步骤需要提供：
    name
    initial_total
    initial_formula
    ts_total
    ts_formula
    independent_adsorbates:
        [(物种名称, DFT总能量, 化学式), ...]
    """

    results = {}

    for step in steps:

        name = step["name"]

        # 1. 共吸附初态形成能
        E_IS_co = formation_energy(
            step["initial_total"],
            step["initial_formula"],
            slab_total,
            references,
        )

        # 2. 各独立吸附态形成能
        independent_energies = {}

        for species, total, formula in step["independent_adsorbates"]:

            independent_energies[species] = formation_energy(
                total,
                formula,
                slab_total,
                references,
            )

        E_IS_independent = sum(independent_energies.values())

        # 3. 共吸附相互作用能
        E_interaction = E_IS_co - E_IS_independent

        # 4. 原始 TS 形成能
        E_TS_raw = formation_energy(
            step["ts_total"],
            step["ts_formula"],
            slab_total,
            references,
        )

        # 5. 真实 NEB 正向活化能
        E_activation = (
            float(step["ts_total"])
            - float(step["initial_total"])
        )

        # 6. 转换到 CatMAP 独立吸附态参考
        E_TS_catmap = E_TS_raw - E_interaction

        # 7. 独立公式核验
        E_TS_check = E_IS_independent + E_activation

        error = E_TS_catmap - E_TS_check

        if not math.isclose(
            E_TS_catmap,
            E_TS_check,
            rel_tol=1e-10,
            abs_tol=1e-8,
        ):
            raise ArithmeticError(
                f"{name} TS 能量转换不一致：{error} eV"
            )

        results[name] = {
            "E_IS_co_form_eV": E_IS_co,
            "E_IS_independent_form_eV": E_IS_independent,
            "E_interaction_eV": E_interaction,
            "E_TS_raw_form_eV": E_TS_raw,
            "E_activation_NEB_eV": E_activation,
            "E_TS_CatMAP_eV": E_TS_catmap,
            "conversion_check_eV": E_TS_check,
            "conversion_error_eV": error,
            "independent_energies": independent_energies,
        }

    # 8. 输出统一审计 CSV：每个反应步骤一行
    fields = [
        "reaction_step",
        "coadsorbed_IS_DFT_total_eV",
        "TS_DFT_total_eV",
        "IS_co_formation_eV",
        "IS_independent_formation_sum_eV",
        "coadsorption_interaction_eV",
        "TS_raw_formation_eV",
        "NEB_forward_activation_eV",
        "TS_CatMAP_formation_eV",
        "conversion_check_eV",
        "conversion_error_eV",
        "independent_species_formation_energies_eV",
    ]

    output_path = Path(output_csv)

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for step in steps:

            name = step["name"]
            result = results[name]

            independent_text = "; ".join(
                f"{species}={energy:.9f}"
                for species, energy
                in result["independent_energies"].items()
            )

            writer.writerow({
                "reaction_step": name,
                "coadsorbed_IS_DFT_total_eV":
                    step["initial_total"],
                "TS_DFT_total_eV":
                    step["ts_total"],
                "IS_co_formation_eV":
                    result["E_IS_co_form_eV"],
                "IS_independent_formation_sum_eV":
                    result["E_IS_independent_form_eV"],
                "coadsorption_interaction_eV":
                    result["E_interaction_eV"],
                "TS_raw_formation_eV":
                    result["E_TS_raw_form_eV"],
                "NEB_forward_activation_eV":
                    result["E_activation_NEB_eV"],
                "TS_CatMAP_formation_eV":
                    result["E_TS_CatMAP_eV"],
                "conversion_check_eV":
                    result["conversion_check_eV"],
                "conversion_error_eV":
                    result["conversion_error_eV"],
                "independent_species_formation_energies_eV":
                    independent_text,
            })

    print(f"\n共吸附能量审计完成：{output_path.resolve()}")

    for name, result in results.items():
        print(f"\n========== {name} ==========")

        for key, value in result.items():
            if key != "independent_energies":
                print(f"{key}: {value}")

    return results
