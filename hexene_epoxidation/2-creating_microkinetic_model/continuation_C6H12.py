"""E(C6H12_s) 参数延拓：把"P 池封锁"从一堵墙变成一条可积分的路径。

思路：先解一个温和的替身面（目标面 + 把 C6H12_s 能量换成已收敛锚点面的值），
再沿该列把能量线性推回真值，每步用上一步的覆盖度当 c0。终点偏移严格为 0，
所以 λ=1 的向量逐位就是真实催化剂 —— 本脚本不改动 energies 表 / .mkm 的任何数值。

用法（PowerShell，本目录）：
    G:\\anaconda\\python.exe continuation_C6H12.py                     # 默认 tico
    G:\\anaconda\\python.exe continuation_C6H12.py tico tife tiw       # 三个 P 封锁面
    G:\\anaconda\\python.exe continuation_C6H12.py ti --param HaOHb_s  # 换一列能量做延拓
产物：continuation_<face>.csv（每一步一行）
"""
import os
import sys
import csv
import argparse
from pathlib import Path
import numpy as np

catmap_source = Path(__file__).resolve().parents[2] / "catmap_official_source"
sys.path.insert(0, str(catmap_source))

from catmap import ReactionModel
from multisite_solver import install_multisite_occupancy
import mkm_job as _jobs
import convergence_audit as audit

DEFAULT_STEPS = 24          # 1.0 eV / 24 = 0.042 eV/步 => kf 每步只变 ~4.3 倍
MAX_BISECT = 6              # 单步失败时最多把 δ 折半 6 次（0.042 -> 0.0007 eV）


def build_model():
    base = Path(__file__).resolve().parent
    os.chdir(base)                       # input_file / data_file 都是相对路径
    _jobs.remove_stale_cache()
    _jobs.install_relative_jacobian()    # 否则用官方 1e-10 绝对步长
    model = ReactionModel(setup_file="alkene_epoxidation.mkm")
    model.log_file = "continuation.log"  # 必须早于 run()
    install_multisite_occupancy(model)
    model.run(descriptor_ranges=None, resolution=None)   # 只建环境，不画网格
    solver = model.solver
    solver.compile()
    audit.TIER["resid_rel"] = float(getattr(model, "multisite_accept_rel", 1e-8))
    return model, solver


def desc_of(model, surface):
    i = model.surface_names.index(surface)
    return [float(model.species_definitions[n]["formation_energy"][i])
            for n in model.descriptor_names]


def one_point(model, solver, params, c0, desc):
    """解一次；返回 (roots_ok, rel_raw, cov, tofs, aux, verdict, stage)。

    roots_ok=True 的含义是 checked_get_coverage 没有抛异常，即同时过了
    rel_raw<=multisite_accept_rel 与 raw<=resid_vs_tof*|TOF| 两道门。
    """
    solver._descriptors = list(desc)
    cov, ok = None, False
    try:
        cov = solver.get_coverage(params, c0=list(c0))
        ok = cov is not None
        if not ok:
            raise AssertionError("get_coverage returned None")
    except AssertionError:
        raise
    except Exception:
        cov = getattr(solver, "_multisite_rejected", None)   # 求解器主动交出的中途点
    if cov is None:
        return None
    try:
        rel, alge, cov, tofs, resid, verdict, stage = audit._evaluate(
            model.solver, model, params, cov, c0)
    except Exception as error:
        return (False, float("nan"), cov, [], {"free": {}, "flux": float("nan"),
                "moved": float("nan"), "cap": 0.0, "over_cap": float("inf"),
                "cap_step": "-", "cap_kind": "-", "saturated": [], "tof_prod": 0.0,
                "tof_over_kf": float("nan")}, "EVAL_FAIL", type(error).__name__)
    aux = audit._metrics(solver, model, cov, tofs, c0)      # _kf 刚被 _evaluate 刷过
    return ok, rel, cov, tofs, aux, verdict, stage


def march(model, solver, target, anchor, pname, steps):
    names = list(model.adsorbate_names) + list(model.transition_state_names)
    if pname not in names:
        raise SystemExit("{} 不在 parameter_names 里：{}".format(pname, names))
    i_c = names.index(pname)
    desc_t, desc_a = desc_of(model, target), desc_of(model, anchor)
    p_true = list(model.scaler.get_rxn_parameters(desc_t))      # 真实面（λ=1 的终点）
    p_anch = list(model.scaler.get_rxn_parameters(desc_a))
    e_end, e_start = float(p_true[i_c]), float(p_anch[i_c])
    print("  parameter 长度={} i_c={} ({})  {} : {:.4f} -> {:.4f} eV  跨度 {:.3f} eV".format(
        len(p_true), i_c, pname, pname, e_start, e_end, e_end - e_start))

    def params_at(lam):
        p = list(p_true)
        p[i_c] = e_start + (e_end - e_start) * lam
        return p

    def report(lam, r, width):
        ok, rel, cov, tofs, aux, verdict, stage = r
        dE = model.solver  # noqa: F841  (仅为可读性；实际 ΔE 由 kf/kr 反解见下)
        free = aux["free"]
        print("  lam={:5.3f} E_{:<8s}={:+.3f} rel={:.2e} flux={:.1e} TOF={:.3e} "
              "freeP={:.1e} {} {} {}".format(
            lam, pname, params_at(lam)[i_c], rel, aux["flux"], aux["tof_prod"],
            free.get("P", float("nan")), "root" if ok else "no-root",
            verdict, (stage or "")[:width]))
        return [lam, params_at(lam)[i_c], rel, aux["flux"], aux["tof_prod"],
                free.get("Oa"), free.get("TM"), free.get("Ob"), free.get("P"),
                "root" if ok else "no-root", verdict, (stage or "")[:200]]

    # ── 阶段 0：先解替身面（目标面 + 锚点的这列能量），多初猜兜底 ──
    seeds = {"boltzmann": list(solver.get_initial_coverage(params_at(0.0)))}
    got = audit.solve_surface(model, solver, desc_t, seeds, ())
    cov = got[0]
    print("  阶段0 替身面: strategy={} verdict={} rel={:.2e}".format(
        got[1], got[2], float(got[6])))
    if cov is None:                       # 替身面也冷解不出来 -> 退回锚点的真根当种子
        got_a = audit.solve_surface(model, solver, desc_a,
                                    {"boltzmann": list(solver.get_initial_coverage(
                                        model.scaler.get_rxn_parameters(desc_a)))}, ())
        cov = got_a[0]
        print("  阶段0 退路: 用 {} 的解起跳 verdict={} rel={:.2e}".format(
            anchor, got_a[2], float(got_a[6])))
    if cov is None:
        print("  没有可用种子，放弃")
        return None
    r = one_point(model, solver, params_at(0.0), cov, desc_t)
    if r is None:
        print("  阶段0 评估失败")
        return None
    row0 = report(0.0, r, 60)
    cov = r[2]
    rows = [row0]

    # ── 阶段 1：线性推进 + 局部折半（简易 arclength）──
    lam, step, width = 0.0, 1.0 / steps, 46
    while lam < 1.0 - 1e-9:
        step = min(step, 1.0 - lam)
        r, trial = None, lam + step
        for _ in range(MAX_BISECT + 1):
            r = one_point(model, solver, params_at(trial), cov, desc_t)
            if r is not None and r[0]:
                break
            step /= 2.0
            trial = lam + step
            if step < 1e-6:
                break
        if r is None or not r[0]:
            print("  断链于 lam={:.3f}（δ={:.2e} eV 仍不可解）最后可信 lam={:.3f}".format(
                trial, abs(e_end - e_start) * step, lam))
            print("  => 交付：TOF 上界取该 lam 的值，并给出『ΔE({}) 在 {:.3f} eV 以内可解』"
                  "的判据".format(pname, params_at(lam)[i_c]))
            break
        lam = trial
        cov = r[2]
        rows.append(report(lam, r, width))
        step = min(step * 2.0, 1.0 / 8)          # 顺利就放大步长，但别贪
        if abs(lam - 1.0) < 1e-9:
            ok, rel, cov, tofs, aux, verdict, stage = r
            print("  ★ lam=1 抵达真实面: rel_raw={:.3e} flux={:.2e} verdict={} "
                  "TOF={:.4e} s^-1".format(rel, aux["flux"], verdict, aux["tof_prod"]))
            if verdict == "OK":
                print("  ★★ 该面拿到可用稳态解，可以进排序")
            else:
                print("  仍不过审计门：原因 -> " + (stage or "")[:160])
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("faces", nargs="*", default=["tico"])
    ap.add_argument("--anchor", default="tini")            # 唯一已收敛面
    ap.add_argument("--param", default="C6H12_s")          # 沿哪一列能量延拓
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    opts = ap.parse_args()

    model, solver = build_model()
    for face in opts.faces:
        print("\n=== continuation {} <- {} 沿 E({}) ===".format(face, opts.anchor, opts.param))
        rows = march(model, solver, face, opts.anchor, opts.param, opts.steps)
        if rows:
            out = Path(__file__).resolve().parent / "continuation_{}.csv".format(face)
            with open(out, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["lam", "E_" + opts.param, "rel_raw", "flux", "TOF_C6H12O",
                            "free_Oa", "free_TM", "free_Ob", "free_P",
                            "root_gate", "verdict", "stage"])
                w.writerows(rows)
            print("  写出: {}".format(out.name))
