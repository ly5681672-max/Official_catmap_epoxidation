"""扫描 15 个精确点的 kf/kr 动态范围（不解 Newton）。

目的：
  1. 量化每面 log10(max|k|/min|k|)，判定 decimal_precision=150 是否够用
     （判据：span_decades + 预处理放大 40 + 精度余量 40 < decimal_precision）；
  2. 暴露 R2 平衡把 P 池占满的面：free-P 分数 = 1/(1+K_R2*a)，
     若 <=1e-12 则 R7/R8 无空位，该面结构上零活性，不是求解器问题；
  3. 核对每面 8 步 dE 之和 == -2.089 eV（总反应能），排掉能量表漏项。
"""
import os
import sys
import math
from pathlib import Path

catmap_source = Path(__file__).resolve().parents[2] / "catmap_official_source"
sys.path.insert(0, str(catmap_source))

from catmap import ReactionModel
from multisite_solver import install_multisite_occupancy
import mkm_job as _jobs


def main():
    base = Path(__file__).resolve().parent
    os.chdir(base)
    _jobs.remove_stale_cache()
    _jobs.install_relative_jacobian()
    model = ReactionModel(setup_file="alkene_epoxidation.mkm")
    model.log_file = "scan_rate_constants.log"
    install_multisite_occupancy(model)
    model.run(descriptor_ranges=None, resolution=None)
    solver = model.solver
    solver.compile()

    names = list(model.adsorbate_names)
    nr = len(model.elementary_rxns)
    dp = float(model.decimal_precision)
    kT = 8.617333e-5 * float(model.temperature)
    print("T={} K  kBT={:.6f} eV  kBT/h={:.4e} s^-1  decimal_precision={:.0f}".format(
        model.temperature, kT, kT / 4.135667e-15, dp))

    i_r2 = next((i for i, rx in enumerate(model.elementary_rxns)
                 if 'C6H12_s' in rx[-1]), None)
    a_hex = float(model.species_definitions['C6H12_g']['pressure'])
    print("\n{:<6s} {:>10s} {:>10s} {:>7s} {:>7s} {:>10s}  {}".format(
        "face", "max|k|", "min|k|", "dec", "need", "free-P", "per-rxn dE [eV]"))
    bad = []
    for face in model.surface_names:
        idx = model.surface_names.index(face)
        desc = [float(model.species_definitions[n]["formation_energy"][idx])
                for n in model.descriptor_names]
        rxn = model.scaler.get_rxn_parameters(desc)
        solver.get_rate_constants(rxn, [0] * len(names))
        kf = [float(v) for v in solver._kf]
        kr = [float(v) for v in solver._kr]
        ks = [abs(v) for v in kf + kr if v != 0.0]
        des = [kT * math.log(abs(kr[i]) / abs(kf[i])) for i in range(nr)]
        dec = math.log10(max(ks) / min(ks))
        need = dec + 80.0                       # 预处理 40 + 精度余量 40
        k_r2 = abs(kf[i_r2] / kr[i_r2]) if i_r2 is not None else 1.0
        free_p = 1.0 / (1.0 + k_r2 * a_hex) if k_r2 * a_hex < 1e250 else 0.0
        flag = ""
        if need > dp:
            flag += " dps不足"
        if free_p < 1e-12:
            flag += " P池焊死"
        if abs(sum(des) + 2.089) > 1e-6:
            flag += " dE不闭合({:+.4f})".format(sum(des) + 2.089)
        print("{:<6s} {:10.2e} {:10.2e} {:7.1f} {:7.0f} {:10.2e}  {}{}".format(
            face, max(ks), min(ks), dec, need, free_p,
            " ".join("{:+.3f}".format(d) for d in des), flag))
        if flag:
            bad.append((face, flag.strip()))

    print("\n需要处理的面：")
    for face, flag in bad:
        print("  {:<6s}{}".format(face, flag))
    print("判读：`dps不足` = 换参数无解，必须抬 decimal_precision 或修能量表；"
          "`P池焊死` = 结构零活性，该面的正确稳态就是 TOF->0 的退化角点。")


if __name__ == "__main__":
    main()
