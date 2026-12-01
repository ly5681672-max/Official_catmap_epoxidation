"""按 energies_dft_multisite.txt 复算各基元步局部垒与 energetic span。

与 CatMAP 一致：无显式 TS 的单元反应取 TS = max(IS, FS)。
运行: python step_span_audit.py
"""
from pathlib import Path
import csv

TABLE = Path(__file__).resolve().parent / 'energies_dft_multisite.txt'

# 态 = (吸附物种列表, 气体列表)；位点能量按 CatMAP 约定记 0
STATES = [
    ('S0_start',      [],                        ['H2O2', 'C6H12']),
    ('S1_HaOOH',      ['HaOOH'],                 []),
    ('S2_IS_R3',      ['HaOOH', 'C6H12'],         []),
    ('TS_R3',         ['HaOOH-C6H12'],            []),
    ('S3_prod_coads', ['C6H12OHaOHb'],            []),
    ('TS_R4',         ['C6H12OHaOHb'],            ['C6H12O'], True),
    ('S4_HaOHb',      ['HaOHb'],                  ['C6H12O']),
    ('TS_R5',         ['HaO-Hb'],                 ['C6H12O']),
    ('S5_Ha_OH',      ['Ha', 'OH'],               ['C6H12O']),
    ('S6_H2O',        ['H2O'],                    ['C6H12O']),
    ('S7_out',        [],                         ['C6H12O', 'H2O']),
]


def load():
    gas, surf = {}, {}
    with TABLE.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            value = float(row['formation_energy'])
            if row['site_name'] == 'gas':
                gas[row['species_name']] = value
            elif row['surface_name'] not in ('None', ''):
                surf.setdefault(row['surface_name'], {})[row['species_name']] = value
    return gas, surf


def energy(state, gas, ads):
    if len(state) == 4:                      # 无显式 TS：TS = max(IS, FS)
        return max(energy(state[:3], gas, ads),
                   energy((state[1], state[2]), gas, ads))
    species, gases = state[0], state[1]
    total = sum(ads.get(sp, 0.0) for sp in species)
    return total + sum(gas.get(sp, 0.0) for sp in gases)


gas, surf = load()
header = ['surface'] + [s[0] for s in STATES] + ['Ea_R3_local', 'TDIS', 'span']
print('\t'.join(header))
for name, ads in sorted(surf.items()):
    e = [energy(s, gas, ads) for s in STATES]
    dict_e = {s[0]: v for s, v in zip(STATES, e)}
    ea_local = dict_e['TS_R3'] - dict_e['S2_IS_R3']
    wells = [v for k, v in dict_e.items() if not k.startswith('TS')]
    barriers = [v for k, v in dict_e.items() if k.startswith('TS')]
    tdis = min(wells)
    span = max(b - tdis for b in barriers)
    print('\t'.join([name] + [f'{v:.3f}' for v in e]
                    + [f'{ea_local:.3f}', f'{tdis:.3f}', f'{span:.3f}']))
