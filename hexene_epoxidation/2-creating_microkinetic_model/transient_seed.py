"""
transient_seed.py —— 用刚性时间推进直接给 15 个真实面造真根，彻底绕开 λ 延拓。

为什么换方法：延拓网格的唯一作用是造 warm 种子，而目标面与 tini 的 E(C6H12_s)
相差 0.12~4.04 eV（= 4~140 个 kBT），任何 λ 网格上 Newton 都跨不过去，于是
产出一堆 nstep=0 的种子回显。这里不求"沿路径的根"，只求 λ=1 那一个点。

为什么时间推进的终点必是真根：
  1) RHS 用 solver.raw_steady_state_function —— 官方未预处理的 dθ/dt，单位 s^-1，
     不经过 /max(theta,1e-40) 的左预处理，所以"残差小"就是物理上真的不动了；
  2) 轨道由反应网络自身保证位池守恒（_validate_reaction_site_balance 已逐式校验），
     不靠 constrain_coverages 投影，因此不会造出"投影不动点"；
  3) 停止判据直接复用 G1：multisite_raw_relative <= 1e-8（等价 max|dθ/dt|<=6.94e4 s^-1），
     与 convergence_audit/verify_root 同一把尺子，不新增任何判据。
落到 attracting 不动点后，再交给现有 LogNewtonRoot 精修，最后由 verify_root 六门验收。

产物（列与现有 CSV 严格一致，verify_root.py 会自动增量合并并按 rank_row 择优）：
    continuation_full_<face>_cap1e-03_transient.csv   每面一行，lam=1.0000
    transient_roots.csv                               瞬态过程 + 验收结论总表
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass

import mpmath as mp

catmap_source = Path(__file__).resolve().parents[2] / "catmap_official_source"
sys.path.insert(0, str(catmap_source))

import continuation_C6H12 as cont
import convergence_audit as audit
import verify_root as vr

U_MIN, U_MAX = -340.0, 0.5       # ln(theta) 上下界：1e-148 ~ 1.6（越界只夹紧不报错）
BASE = {"tini": 2.387004e-02, "timn": 1.4732e-12}   # 已全链过门的基准面，自检用


def flat_start(solver, model, flat):
    """洁净+微填充初值：所有吸附物种取 flat，逐池 loading 必须 <1，否则直接拒绝。"""
    ads = list(model.adsorbate_names)
    occ = solver._multisite_occupancy
    totals = solver._multisite_site_totals
    th0 = [mp.mpf(flat)] * len(ads)
    for site, total in totals.items():
        loading = sum(flat * occ[a].count(site) for a in ads)
        if loading >= float(total):
            raise SystemExit("flat={} 会让位池 {} 超载（loading={:.3f} >= {}）；"
                             "把 --flat 调小".format(flat, site, loading, total))
    return th0


def boltz_start(solver, model, params):
    """退路：官方 boltzmann 初猜投影后的版本（与 flat 等价作用，仅用于对照）。"""
    seeds = list(solver.get_initial_coverage(params))
    return list(solver.constrain_coverages(seeds[0]))


def make_ode(solver, n, jac_step, mem_max):
    """返回 (rhs_u, jac_u)：在 u=ln(theta) 空间积分，du/dt = f(theta)/theta。

    必须在 log 空间：本模型 θ 跨 1e-148~1，θ 空间任何可行的 atol 都会把稀物种当 0，
    而它们的相对演化恰恰决定残差。log 空间里 atol=1e-6 就是"θ 相对变化 1e-6"。
    """
    raw = solver.raw_steady_state_function
    state = {"u": None, "calls": 0}

    def to_theta(u):
        lo = np.clip(np.asarray(u, dtype=float), U_MIN, U_MAX)
        return [mp.exp(mp.mpf(str(v))) for v in lo]

    def g(u):
        th = to_theta(u)
        rows = raw(th)
        out = np.empty(n)
        for i in range(n):
            t = th[i] if th[i] > 0 else mp.mpf("1e-340")
            v = float(mp.mpf(rows[i]) / t)
            out[i] = min(max(v, -1e300), 1e300)      # 防 float 溢出把 Radau 炸成 nan
        state["calls"] += 1
        if state["calls"] % mem_max == 0:
            memo = getattr(solver, "_steady_state_memoize", None)
            if isinstance(memo, dict):
                memo.clear()      # 官方按 tuple(coverages) 记忆，长积分会把内存吃光
        return out

    def j(u, gu):
        h = mp.mpf(str(jac_step))
        J = np.empty((n, n))
        for col in range(n):
            up = np.array(u, dtype=float)
            up[col] += float(h)                    # log 空间相对步：对 1e-148 的物种同样有效
            J[:, col] = (g(up) - gu) / float(h)
        return J

    return g, j, to_theta, state


def integrate(model, solver, params, desc, args):
    """几何窗口推进，直到 G1 达标 / 时间上界 / 判停。返回 (best_theta, rel, t, log)。"""
    g, j, to_theta, state = make_ode(solver, len(model.adsorbate_names),
                                     args.jacstep, args.memclear)
    from scipy.integrate import solve_ivp

    th = (boltz_start(solver, model, params) if args.seed == "boltzmann"
          else flat_start(solver, model, args.flat))
    u = np.array([float(mp.log(v)) for v in th])
    t, best = 0.0, (float(solver.multisite_raw_relative(th)), list(th), 0.0)
    log = []
    Tend = args.t0
    stagnant = 0
    while t < args.tmax:
        Tend = min(args.tmax, max(Tend, t * args.grow if t > 0 else args.t0))
        try:
            sol = solve_ivp(g, (t, float(Tend)), u, method=args.method,
                            jac=(lambda tt, uu: j(uu, g(uu))) if args.jac == "fd" else None,
                            rtol=args.rtol, atol=args.atol)
        except Exception as error:
            log.append("t=%.1e 积分异常 {}".format(error.__class__.__name__) % t)
            break
        if not sol.success:
            log.append("t=%.1e 积分器停止: %s" % (t, sol.message[:90]))
        u = np.array(sol.y[:, -1], dtype=float) if sol.y.shape[1] else u
        t = float(sol.t[-1]) if len(sol.t) else t
        th = to_theta(u)
        rel = float(solver.multisite_raw_relative(th))
        if rel < best[0]:
            best, stagnant = (rel, list(th), t), 0
        else:
            stagnant += 1
        mx = max(abs(float(v)) for v in solver.raw_steady_state_function(th))
        log.append("t=%.3e  rel_raw=%.3e  max|f|=%.3e s^-1  %s" % (
            t, rel, mx, "OK" if sol.success else "STOP"))
        print("  [{:6.1f}s] t={:.3e} rel_raw={:.3e} max|dtheta/dt|={:.3e} s^-1{}".format(
            time.time() - state["t0"], t, rel, mx, "" if sol.success else "  (积分器停)"),
            flush=True)
        if rel <= args.reltol:
            break                          # 已达 G1，多余的时间窗没有意义
        if stagnant >= args.patience:
            log.append("连续 {} 个窗口 rel_raw 无改善 -> 判停".format(stagnant))
            print("  判停：{} 个窗口无改善".format(stagnant))
            break
        Tend = Tend * args.grow
    return best[1], best[0], best[2], log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("faces", nargs="*", default=None)
    ap.add_argument("--anchor", default="tini")
    ap.add_argument("--param", default="C6H12_s")
    ap.add_argument("--method", default="Radau", help="Radau/BDF/LSODA")
    ap.add_argument("--seed", choices=("flat", "boltzmann"), default="flat")
    ap.add_argument("--flat", default="1e-3")
    ap.add_argument("--rtol", type=float, default=1e-8)
    ap.add_argument("--atol", type=float, default=1e-6, help="log 空间绝对容差")
    ap.add_argument("--reltol", type=float, default=1e-8, help="停止判据 = G1 门限")
    ap.add_argument("--t0", type=float, default=1e-9, help="第一个时间窗终点 [s]")
    ap.add_argument("--tmax", type=float, default=1e12, help="积分时间上界 [s]")
    ap.add_argument("--grow", type=float, default=10.0, help="时间窗几何放大倍数")
    ap.add_argument("--patience", type=int, default=6, help="连续几个窗口无改善即判停")
    ap.add_argument("--jac", choices=("fd", "none"), default="fd")
    ap.add_argument("--jacstep", type=float, default=1e-6, help="log 空间 FD 步长")
    ap.add_argument("--memclear", type=int, default=2000)
    ap.add_argument("--dps", type=int, default=0, help="临时下调 mp.dps（下限锁 110）")
    ap.add_argument("--no-polish", dest="polish", action="store_false", default=True)
    opts = ap.parse_args()

    model, solver = cont.build_model()
    faces = opts.faces or list(model.surface_names)
    names = list(model.adsorbate_names) + list(model.transition_state_names)
    i_c = names.index(opts.param)
    gfile = "transient_roots.csv"
    hdr = ["face", "t_end_s", "rel_raw_ode", "maxf_ode", "TOF_ode",
           "rel_raw_polished", "TOF_polished", "root_gate", "fail_gate", "all_fails",
           "gate_class", "n_newton_step", "over_cap_x", "flux", "free_P", "note"]
    rows_out = []
    print("\n=== transient_seed: {} 面，{} 个 ODE 变量，method={} 判停 rel_raw<={:.1e} "
          "tmax={:.1e} s ===".format(len(faces), len(model.adsorbate_names),
                                     opts.method, opts.reltol, opts.tmax))
    with cont._Tune(solver, dps=opts.dps):
        with open(gfile, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(hdr)
            for face in faces:
                P = cont.make_paths(model, face, opts.anchor, opts.param, "full")
                params, desc = P["params_at"](1.0), P["desc_at"](1.0)
                solver._descriptors = list(desc)
                solver.get_rate_constants(params, [mp.mpf(opts.flat)] * len(names[:1]))
                print("\n--- {}  E_{}={:.4f} eV ---".format(face, opts.param, params[i_c]))
                t0 = time.time()
                th, rel, t_end, log = integrate(model, solver, params, desc, opts)
                mx = float("nan")
                try:
                    mx = max(abs(float(v)) for v in solver.raw_steady_state_function(th))
                except Exception:
                    pass
                tof_ode = float("nan")
                try:
                    _rel, _alge, _cvg, tofs, _res, _v, _s = audit._evaluate(
                        solver, model, params, th, th)
                    tof_ode = float(tofs[model.gas_names.index("C6H12O_g")])
                except Exception:
                    pass
                # Newton 精修 + 六门打分，全部走现有通路（one_point 内部会自己取
                # _multisite_rejected 兜底），本脚本不复制任何判据逻辑。
                r = cont.one_point(model, solver, params, th, desc) if opts.polish else None
                if r is None:
                    print("  精修未产出候选，只记瞬态点")
                    row = [1.0, float(params[i_c]), rel, rel * cont._max_k(solver),
                           tof_ode, float("nan"), float("nan"),
                           "no-root", "-", "-", "-", 0, 0.0,
                           "transient-only"]
                    ok, cat, gf, af = False, "", "G6", ["G6"]
                    note = "polish 无候选；" + ";".join(log[-2:])
                    nst, cap, flux, freeP = "", "", "", ""
                else:
                    row = cont.report(solver, P["params_at"], opts.param, i_c, t0,
                                      1.0, r, 40)
                    d = dict(zip(cont.COLS, row))
                    ok, cat, gf = vr.gate(d)
                    af, _m = vr.gates(d)
                    note = "rel_ode={:.2e} t_end={:.2e}s".format(rel, t_end)
                    nst, cap, flux, freeP = (d["n_newton_step"], d["over_cap_x"],
                                             d["flux"], d["free_P"])
                    sink = cont.Sink("continuation_full_{}_cap1e-03_transient.csv".format(face))
                    sink.row(row)
                    sink.close()
                verdict = ("T1 真根" if (ok and not cat) else
                           "T1- 过门但不可交付({})".format(cat) if ok else
                           "T3 未过门 首门={}".format(gf))
                base = BASE.get(face)
                chk = ""
                if base and tof_ode == tof_ode:
                    dev = abs(tof_ode - base) / max(base, 1e-30)
                    chk = " 自检 {:+.1%}".format(dev)
                print("  {:50s} -> {}{}".format(verdict[:50], " ".join(af[:4]), chk))
                print("  用时 {:.1f} s".format(time.time() - t0))
                rows_out.append([face, "%.3e" % t_end, "%.3e" % rel, "%.3e" % mx,
                                 "%.6e" % tof_ode,
                                 "%.3e" % float(row[2]) if row[2] == row[2] else "nan",
                                 "%.6e" % float(row[5]) if row[5] == row[5] else "nan",
                                 row[13], gf, "|".join(af), cat or "-",
                                 nst, cap, flux, freeP, note])
                w.writerow(rows_out[-1])
                fh.flush()
    print("\n已写 {}（{} 行）+ 每面 continuation_full_<face>_cap1e-03_transient.csv".format(
        gfile, len(rows_out)))
    print("下一步：G:\\anaconda\\python.exe -X utf8 verify_root.py   （按 rank_row 择优合并）")
    print("注意：T1-（DEADLOCK/NEGATIVE）物理上是根，属交付档 T2『惰性』，不要再投机时。")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
