# CatMAP 输入文件生成：R3 初态/末态共吸附核算 + TXT/CSV + TableParser 验证
# 仅对 R3 进行共吸附能量处理；其他物种和反应的形成能保持原始计算值。

from ase.symbols import string2symbols
import csv
import os
from pathlib import Path
from coadsorption_energy_conversion_R3 import convert_r3


# ======================== 原始 DFT 总能量（只读） ========================
abinitio_energies = {
    # 气相
    'H2O2_gas': -18.122091,
    'C6H12_gas': -95.031223,
    'C6H12O_gas': -101.037771,
    'H2O_gas': -14.204457,

    # 独立吸附态
    'HaOOH_111': -895.950859,
    'C6H12_111': -972.8458475,
    'C6H12O_111': -979.032324,
    'HaOHb_111': -889.962692,
    'Ha_111': -880.276037,
    'OH_111': -889.6677455,
    'H2O_111': -892.2370175,

    # 过渡态
    'HaOOH-C6H12_111': -992.100931,
    'HaO-Hb_111': -889.946725,

    # 裸板
    'slab_111': -877.574536,
}


# ======================== R3 两端共吸附 DFT 总能量 ========================

# R3 共吸附初态：Slab + HaOOH + C6H12
R3_COADSORBED_IS_TOTAL = -990.926295

# R3 共吸附末态：Slab + C6H12O + HaOHb
R3_COADSORBED_FS_TOTAL = -993.379

R3_TS_KEY = 'HaOOH-C6H12_111'

# IS、TS、FS 的完整元素组成均为 C6H14O2
R3_IS_FORMULA = 'C6H14O2'
R3_TS_FORMULA = 'C6H14O2'
R3_FS_FORMULA = 'C6H14O2'

# 必须根据 DFT 几何结构确认复合态占据位点数；未知时不猜测。
R3_FS_N_SITES = None
R3_FS_COMPLEX_NAME = 'C6H12OHaOHb'
R3_FS_COMPLEX_KEY = f'{R3_FS_COMPLEX_NAME}_111'


# ======================== 原子参考能 ========================

ref_dict = {}

ref_dict['O'] = (
    abinitio_energies['H2O2_gas']
    - abinitio_energies['H2O_gas']
)

ref_dict['H'] = 0.5 * (
    abinitio_energies['H2O_gas'] - ref_dict['O']
)

ref_dict['C'] = (
    abinitio_energies['C6H12_gas']
    - 12 * ref_dict['H']
) / 6

ref_dict['111'] = abinitio_energies['slab_111']


# ======================== 特殊物种化学式映射 ========================

# Ha/Hb 表示不同吸附位置上的 H，不是不同化学元素。
formula_map = {
    'Ha': 'H',
    'Hb': 'H',
    'HaOOH': 'H2O2',
    'HaOHb': 'H2O',
    'HaOOH-C6H12': 'C6H14O2',
    'HaO-Hb': 'H2O',
}


# ======================== 通用形成能计算 ========================

def get_formation_energies(energy_dict, references):
    result = {}

    for key, total in energy_dict.items():
        if '_' not in key:
            raise ValueError(f'物种 key 缺少 site 信息：{key}')

        name, site = key.rsplit('_', 1)

        if name == 'slab':
            continue

        value = float(total)

        # 表面吸附态和 TS 减去裸板能；气相不减裸板
        if site == '111':
            value -= references['111']

        formula = formula_map.get(name, name.replace('-', ''))

        try:
            atoms = string2symbols(formula)
        except Exception as exc:
            raise ValueError(
                f'无法解析物种 {name}，化学式={formula}，key={key}'
            ) from exc

        for atom in atoms:
            if atom not in references:
                raise KeyError(f'{key} 的元素 {atom} 缺少原子参考能')
            value -= references[atom]

        # 保留精度；不在此处对非 R3 物种做任何修正
        result[key] = value

    return result


formation_energies = get_formation_energies(
    abinitio_energies,
    ref_dict
)


# ======================== 输出文件覆盖保护 ========================

txt_file_name = 'tita_energies.txt'
csv_file_name = 'tita_energies.csv'
audit_file_name = 'tita_coadsorption_R3_energy_audit.csv'

planned_outputs = [
    txt_file_name,
    csv_file_name,
    audit_file_name
]

existing_outputs = [
    str(x) for x in planned_outputs if Path(x).exists()
]

if existing_outputs and os.environ.get('ALLOW_ENERGY_OVERWRITE') != '1':
    raise FileExistsError(
        '拒绝覆盖已有文件：'
        + ', '.join(existing_outputs)
        + '。确认后设置环境变量 ALLOW_ENERGY_OVERWRITE=1。'
    )


# ======================== R3 两端共吸附转换与核算 ========================

r3 = convert_r3(
    coadsorbed_is_total=R3_COADSORBED_IS_TOTAL,
    coadsorbed_fs_total=R3_COADSORBED_FS_TOTAL,
    ts_total=abinitio_energies[R3_TS_KEY],
    slab_total=abinitio_energies['slab_111'],
    references={k: ref_dict[k] for k in ('H', 'C', 'O')},

    # R3 初态的两个独立吸附物种
    independent_adsorbates=[
        (
            'HaOOH',
            abinitio_energies['HaOOH_111'],
            'H2O2'
        ),
        (
            'C6H12',
            abinitio_energies['C6H12_111'],
            'C6H12'
        ),
    ],

    # R3 末态的两个独立吸附物种
    final_independent_adsorbates=[
        (
            'C6H12O',
            abinitio_energies['C6H12O_111'],
            'C6H12O'
        ),
        (
            'HaOHb',
            abinitio_energies['HaOHb_111'],
            'H2O'
        ),
    ],

    initial_formula=R3_IS_FORMULA,
    ts_formula=R3_TS_FORMULA,
    final_formula=R3_FS_FORMULA,
    output_csv=audit_file_name,
)

# 只写回已经确认的 R3 TS 初态参考转换结果。
# 不把 R3 末态共吸附修正写入 C6H12O* 或 HaOHb* 的全局能量，
# 避免改变 R4/R5 的能量关系。
formation_energies[R3_TS_KEY] = r3['E_TS_CatMAP_formation_eV']

# R3 末态共吸附复合体作为独立状态写入；不修改两个独立物种的能量。
formation_energies[R3_FS_COMPLEX_KEY] = (
    r3['E_FS_CatMAP_IS_reference_eV']
)


# ======================== 输出形成能 ========================

print('\n========== CatMAP formation_energy ==========')
for key, value in formation_energies.items():
    print(f'{key:26s} {value:.12f} eV')

print('\n========== R3 末态映射的重要说明 ==========')
print(
    'R3 共吸附 FS 在 CatMAP 独立 IS 参考下的能量：'
    f"{r3['E_FS_CatMAP_IS_reference_eV']:.12f} eV"
)
print(
    'R3 复合末态已写入能量表：'
    f'{R3_FS_COMPLEX_NAME}* = '
    f"{formation_energies[R3_FS_COMPLEX_KEY]:.12f} eV"
)
print('C6H12O* 与 HaOHb* 的独立形成能保持原值。')
if R3_FS_N_SITES is None:
    print(
        '警告：R3_FS_N_SITES 尚未由 DFT 几何结构确认。'
        '能量表可以生成，但不能据此宣称位点守恒已验证。'
    )


# ======================== 振动频率 ========================

frequency_dict = {
    'H2O2_gas': [],
    'C6H12_gas': [],
    'C6H12O_gas': [],
    'H2O_gas': [],

    'HaOOH_111': [],
    'C6H12_111': [],
    'C6H12O_111': [],
    'HaOHb_111': [],
    'Ha_111': [],
    'OH_111': [],
    'H2O_111': [],

    'HaOOH-C6H12_111': [],
    'HaO-Hb_111': [],
    R3_FS_COMPLEX_KEY: [],
}


# ======================== 生成 TXT ========================

def make_input_file(file_name, energy_dict, frequencies):
    header = [
        'surface_name',
        'site_name',
        'species_name',
        'formation_energy',
        'frequencies',
        'reference'
    ]

    rows = []

    for key, energy in energy_dict.items():
        name, site = key.rsplit('_', 1)

        if name == 'slab':
            continue

        surface = 'None' if site == 'gas' else 'tita'

        rows.append([
            surface,
            site,
            name,
            f'{energy:.12f}',
            str(frequencies.get(key, [])),
            'DFT; R3 TS converted using confirmed IS coadsorption reference.'
        ])

    rows.sort(key=lambda row: (row[1], row[2]))

    with open(file_name, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(
            f,
            delimiter='\t',
            lineterminator='\n'
        )
        writer.writerow(header)
        writer.writerows(rows)

    print(f'生成输入文件：{Path(file_name).resolve()}')


# ======================== 生成 CSV ========================

def make_csv_file(file_name, energy_dict, frequencies):
    header = [
        'surface_name',
        'site_name',
        'species_name',
        'formation_energy',
        'frequencies',
        'reference'
    ]

    with open(file_name, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()

        for key, energy in energy_dict.items():
            name, site = key.rsplit('_', 1)

            if name == 'slab':
                continue

            freq = frequencies.get(key, [])

            writer.writerow({
                'surface_name': 'None' if site == 'gas' else 'tita',
                'site_name': site,
                'species_name': name,
                'formation_energy': f'{energy:.12f}',
                'frequencies': ';'.join(map(str, freq)),
                'reference': (
                    'DFT; R3 TS converted using confirmed IS '
                    'coadsorption reference.'
                ),
            })

    print(f'生成 CSV：{Path(file_name).resolve()}')


# ======================== 生成文件 ========================

make_input_file(txt_file_name, formation_energies, frequency_dict)
make_csv_file(csv_file_name, formation_energies, frequency_dict)


# ======================== CatMAP TableParser 解析测试 ========================

try:
    from catmap.model import ReactionModel
    from catmap.parsers import TableParser

    rxm = ReactionModel()
    rxm.surface_names = ['tita']

    rxm.adsorbate_names = (
        'HaOOH_s',
        'C6H12_s',
        'C6H12O_s',
        'HaOHb_s',
        'Ha_s',
        'OH_s',
        'H2O_s',
    )

    rxm.transition_state_names = (
        'HaOOH-C6H12_s',
        'HaO-Hb_s',
        f'{R3_FS_COMPLEX_NAME}_s',
    )

    rxm.gas_names = (
        'H2O2_g',
        'C6H12_g',
        'C6H12O_g',
        'H2O_g',
    )

    rxm.site_names = ('s',)

    rxm.species_definitions = {
        's': {'site_names': ['111']},

        'HaOOH_s': {'composition': {'H': 2, 'O': 2}},
        'C6H12_s': {'composition': {'C': 6, 'H': 12}},
        'HaOOH-C6H12_s': {
            'composition': {'C': 6, 'H': 14, 'O': 2}
        },
        'C6H12O_s': {'composition': {'C': 6, 'H': 12, 'O': 1}},
        'HaOHb_s': {'composition': {'H': 2, 'O': 1}},
        'HaO-Hb_s': {'composition': {'H': 2, 'O': 1}},
        'Ha_s': {'composition': {'H': 1}},
        'OH_s': {'composition': {'H': 1, 'O': 1}},
        'H2O_s': {'composition': {'H': 2, 'O': 1}},
        f'{R3_FS_COMPLEX_NAME}_s': {
            'composition': {'C': 6, 'H': 14, 'O': 2}
        },
    }

    # CatMAP 多位点吸附体需显式定义 n_sites；未知时不作假设。
    if R3_FS_N_SITES is not None:
        if not isinstance(R3_FS_N_SITES, int) or R3_FS_N_SITES < 1:
            raise ValueError('R3_FS_N_SITES 必须是正整数或 None。')
        rxm.species_definitions[f'{R3_FS_COMPLEX_NAME}_s']['n_sites'] = R3_FS_N_SITES

    parser = TableParser(rxm)
    parser.input_file = txt_file_name
    parser.parse()

    print('\nCatMAP TableParser 解析成功。')

    for key, value in rxm.species_definitions.items():
        print(key, value)

except Exception as exc:
    print('CatMAP 解析测试失败：', exc)
    raise
