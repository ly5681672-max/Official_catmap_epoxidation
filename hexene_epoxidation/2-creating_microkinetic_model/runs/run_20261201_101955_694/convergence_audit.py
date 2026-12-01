"""Per-catalyst convergence audit: classify, repair, then rank.

Writes convergence_audit.csv with the columns:
  surface, seed_tried, n_iter, resid_abs, resid_rel, flux_consistency,
  min_free_site, floored_species, strategy, tof, rank, rank_stability
Nothing is discarded: an unrepaired point keeps strategy='FAILED' plus the
stage where it stopped, so the energy-table defect can be traced.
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
import mkm_job as _jobs          # 只提供函数；__main__ 守卫已加，不会触发网格

STRATEGIES = ("grid_warm", "boltzmann", "t_continuation", "neighbour_continuation")
TIER = {"resid_rel": 1e-14, "flux": 1e-6, "resid_vs_tof": 1e-2}
# 排序键：先把"能用的解"排到前面，再比原始相对残差。原来只比 rel，而
# rel = max|f|/max|k| 在角点上天然最小（角点只违反一条方程），等于专挑垃圾解。
RANK = {"OK": 0, "III_falseconv": 1, "I_stagnated": 2, "V_boundary_root": 3,
        "V_frozen_seed": 4, "V_seed_echo": 5, "II_floor": 6, "IV_deadlock": 7}


def _metrics(solver, model, coverages, tofs, guess=None):
    """角点/停滞指纹。_classify 与排序键共用这一份，杜绝两处口径漂移。

    必须在 solver.get_rate_constants(rxn, coverages) 之后调用：_kf 是每次
    _evaluate 都刷新的脏状态，早调会把上一个候选的 kf 当成这个候选的。
    """
    names = list(model.adsorbate_names)
    cvg = [float(c) for c in coverages]
    occ = solver._multisite_occupancy
    seed = float(getattr(model, "multisite_seed_floor", "1e-30"))
    frozen = [a for a, v in zip(names, cvg) if abs(v - seed) <= 0.01 * seed]
    saturated = [a for a, v in zip(names, cvg) if v >= 1.0 - 1e-12]
    free = {}
    for site in ("Oa", "TM", "Ob", "P"):
        free[site] = 1.0 - sum(
            cvg[i] * occ[a].count(site) for i, a in enumerate(names) if site in occ[a])
    i_des = next((i for i, rx in enumerate(model.elementary_rxns)
                  if 'C6H12O_g' in rx[-1]), None)
    kf = abs(float(solver._kf[i_des])) if i_des is not None else 0.0
    # 反应索引一律按物种定位。.mkm 的 R3b/R5 含串联箭头，catmap 拆成多条单元反应，
    # "第 i 条 elementary_rxn" 与 ".mkm 的 R 编号" 不是一回事，硬按序号取名必错。
    #   i_r4 = R4 环氧化物脱附   C6H12OHaOHb_s <-> C6H12O_g + HaOHb_s + *_P  (无 TS)
    #   i_r5 = R5 表面氢转移     HaOHb_s + *_TM <-> HaO-Hb_s
    #   i_r6 = R6 生成吸附水     Ha_s + OH_s + *_P -> H2O_s + *_Oa + *_TM   (不可逆)
    i_r4 = i_des
    i_r5 = next((i for i, rx in enumerate(model.elementary_rxns)
                 if 'HaOHb_s' in rx[0]), None)
    i_r6 = next((i for i, rx in enumerate(model.elementary_rxns)
                 if 'Ha_s' in rx[0] and 'OH_s' in rx[0]), None)
    th = dict(zip(names, cvg))
    k4 = abs(float(solver._kf[i_r4])) if i_r4 is not None else 0.0
    k5 = abs(float(solver._kf[i_r5])) if i_r5 is not None else 0.0
    k6 = abs(float(solver._kf[i_r6])) if i_r6 is not None else 0.0
    # 三条容量上界。cap4 对任意(甚至未收敛)点成立：R4 是 C6H12O_g 的唯一来源，
    # 净生成 = kf4*theta(C6H12OHaOHb) - kr4*P(prod)*theta(HaOHb)*freeP <= kf4*theta(...)。
    # cap5/cap6 只在"这点是稳态"的前提下成立（稳态时各步净通量相等），
    # 用来把"号称 converged 的点"打回原形正好合适。
    def _tag(i, lbl):
        if i is None or i >= len(model.elementary_rxns):
            return lbl
        r = str(model.print_rxn(model.elementary_rxns[i], mode="text")).replace("\t", " ")
        return "{}[{}] {}".format(lbl, i + 1, r.strip())
    caps = [
        (_tag(i_r4, ".mkm-R4"), k4 * max(th.get('C6H12OHaOHb_s', 0.0), 0.0), "kf*theta(C6H12OHaOHb)"),
        (_tag(i_r5, ".mkm-R5"), k5 * max(th.get('HaOHb_s', 0.0), 0.0) * max(free.get('TM', 0.0), 0.0),
         "kf*theta(HaOHb)*free_TM"),
        (_tag(i_r6, ".mkm-R6"), k6 * max(th.get('Ha_s', 0.0), 0.0) * max(th.get('OH_s', 0.0), 0.0)
              * max(free.get('P', 0.0), 0.0), "kf*theta(Ha)*theta(OH)*free_P"),
    ]
    live = [(nm, c, ex) for nm, c, ex in caps if c > 0.0]
    if live:
        cap_step, cap, cap_expr = min(live, key=lambda t: t[1])
    else:
        cap_step, cap, cap_expr = "none", 0.0, "-"
    # cap4 是恒等式(任意点成立：TOF ≡ net R4 <= kf4*theta(C6H12OHaOHb))；
    # cap5/cap6 只在"这点是稳态"的前提下成立，只能否证、不能当真实 TOF 的上界引用。
    # 报告里交付的上界一律用 scan_rate_constants.py 的 theta-free min(kf4,kf5,kf6*freeP)。
    cap_kind = "identity" if cap_step == "R4" else "SS-capacity"

    g = dict((n, float(tofs[i])) for i, n in enumerate(model.gas_names))
    prod = g.get("C6H12O_g", 0.0)
    ref = max(abs(prod), 1e-300)
    flux_abs = max(abs(prod - g.get("H2O_g", 0.0)),
                   abs(prod + g.get("C6H12_g", 0.0)),
                   abs(prod + g.get("H2O2_g", 0.0)))
    kf = k4
    moved = float("nan")
    if guess is not None:
        try:
            gp = [float(v) for v in solver.constrain_coverages(list(guess))]
            gmax = max([abs(v) for v in gp] + [1e-300])
            moved = max(abs(c - v) for c, v in zip(cvg, gp)) / gmax
        except Exception:
            moved = float("nan")
    return {"free": free, "frozen": frozen, "saturated": saturated, "moved": moved,
            "tof_prod": prod, "tof_h2o2": g.get("H2O2_g", 0.0), "ref": ref,
            "flux_abs": flux_abs, "flux": flux_abs / ref, "cap": cap,
            "cap_step": cap_step, "cap_expr": cap_expr, "cap_kind": cap_kind,
            "over_cap": (ref / cap) if cap > 0 else float("inf"),
            "tof_over_kf": (ref / kf) if kf else float("nan")}


def _classify(solver, model, coverages, tofs, residual, aux=None):
    """Return (verdict, stage). 每条分支都必须有返回：缺尾部 return 会让
    solve_surface 的 except-continue 静默丢掉所有"其实合格"的点。"""
    names = list(model.adsorbate_names)
    floor = 10.0 ** (-model.decimal_precision)
    cvg = [float(c) for c in coverages]
    if aux is None:                      # 兼容外部直接调用；_evaluate 会显式传进来
        aux = _metrics(solver, model, coverages, tofs)
    free = aux["free"]
    floored = [a for a, v in zip(names, cvg) if abs(v - floor) <= 0.01 * floor]
    rel, alge = solver.multisite_relative_residual(coverages)
    rel_raw = solver.multisite_raw_relative(coverages)
    raw = max(abs(float(v)) for v in solver.raw_steady_state_function(coverages))
    # 零通量优先：II_floor 会把"整条前驱链枯竭的平凡根"错报成数值地板问题，
    # 而这批点真正的信息是活性为零，不是求解失败。
    if floored and abs(aux["tof_prod"]) < 1e-20:
        return "IV_deadlock", "zero-flux trivial root, floored chain: " + ",".join(floored)
    if floored:
        return "II_floor", "species pinned at 10^-decimal_precision -> singular Jacobian column: " + ",".join(floored)
    # 收敛快路径排在位移判据之前：热启动固定点走的是 f_resid(c0)<=tolerance 的早退分支，
    # moved 恒为 0，于是 rel=2e-48/flux=0 的真空根会被 L135 抢标成 V_seed_echo（实测延拓 λ=0）。
    # 这里的三道门与求解器 accept 完全同一组阈值，不会放进任何新点。
    if (rel_raw <= TIER["resid_rel"] and aux["flux"] <= TIER["flux"]
            and raw <= TIER["resid_vs_tof"] * aux["ref"]):
        return "OK", ("warm-start fixed point: never moved but already a root"
                      if aux["moved"] == 0.0 else "")
    # 死亡分支要有专门名字：tiw 实测 free{Oa:0,TM:1,Ob:0,P:0}、raw=1.30e-15≈TOF=1.296e-15、
    # flux=1.0003 —— 它是自毒化平凡稳态。但 raw<=1e-2*|TOF| 在 |TOF|->0 时永不可满足，
    # 而 L128/L146 两处零通量判据都用 1e-20 阈值，1.3e-15 从两者之间漏了过去，
    # 最后被 moved<1e-6 标成 V_seed_echo，等于把一条正面结论写成了求解失败。
    _dead = float(getattr(model, "multisite_dead_tof", "1e-12"))
    if abs(aux["tof_prod"]) < _dead and min(free.values()) < 1e-12:
        return "IV_deadlock", "self-poisoned dead branch: TOF={:.1e} s^-1, raw={:.1e}, free {}".format(
            aux["tof_prod"], raw, free)
    # 位移判据排在符号判据之前：NewtonRoot 阻尼 11 次全拒时 cancel 并把 x0 原样 yield
    # (solver_base.py:270-285)，steady_state_solver:274 不抛异常直接当解返回，
    # 此时所有物理判据评价的都是初猜，不是稳态。
    if aux["moved"] == aux["moved"] and aux["moved"] < 1e-6:
        return "V_seed_echo", "no accepted Newton step: |dtheta|/|seed|={:.1e} (site free {})".format(
            aux["moved"], free)
    # 排在通量判据之前：超容量上界直接说明"这个通量物理上供不出来"，
    # 比 "flux inconsistent" 信息量大得多，且指出限流的是哪一步。
    if aux["over_cap"] == aux["over_cap"] and aux["over_cap"] > 10.0:
        return "I_stagnated", "epoxide flux {:.3e} s^-1 exceeds {} ceiling[{}] " \
                              "{}={:.3e} by {:.1e}x (sat={} site free {})".format(
            aux["ref"], aux["cap_step"], aux["cap_kind"], aux["cap_expr"],
            aux["cap"], aux["over_cap"], ",".join(aux["saturated"]) or "-", free)

    if min(free.values()) < 1e-12 and abs(aux["tof_prod"]) < 1e-20:
        return "IV_deadlock", "zero-flux trivial root; free sites {}".format(free)
    if aux["tof_prod"] < 0.0:
        return "I_stagnated", "negative epoxide production {:.3e} (site free {})".format(
            aux["tof_prod"], free)
    # 种子停滞 / 角点判据排在通量判据之前：它们比 "flux inconsistent" 信息量更大
    if len(aux["frozen"]) >= 2:
        return "V_frozen_seed", "Newton never left seed_floor={:.0e}: {}{}".format(
            float(getattr(model, "multisite_seed_floor", "1e-30")),
            ",".join(aux["frozen"]),
            " | saturated: " + ",".join(aux["saturated"]) if aux["saturated"] else "")
    if abs(aux["tof_over_kf"] - 1.0) < 1e-3:
        return "V_boundary_root", "TOF == kf(desorption)={:.3e} -> theta_prod=1 corner, not a rate".format(
            aux["ref"])
    if aux["flux"] > TIER["flux"]:
        return "I_stagnated", "flux inconsistent by {:.1e} (site free {})".format(
            aux["flux"], free)
    if rel_raw > TIER["resid_rel"] or raw > TIER["resid_vs_tof"] * aux["ref"]:
        return "III_falseconv", "raw resid={:.2e} s^-1 vs TOF={:.2e}; rel_raw={:.2e} rel_prec={:.2e}".format(
            raw, aux["ref"], rel_raw, rel)
    if aux["tof_h2o2"] > 0:
        return "I_stagnated", "H2O2 net production: sign-infeasible point"
    return "OK", ""


def _evaluate(solver, model, rxn, cov, guess=None):
    """Return (rel, alge, cov, tofs, resid, verdict, stage) for one candidate."""
    cov = list(solver.constrain_coverages(cov))
    solver._coverage = cov
    params = solver.get_rate_constants(rxn, cov)
    rates = solver.get_rxn_rates(cov, params)
    tofs = solver.get_turnover_frequency(rxn, rates=rates, verify_coverages=False)
    resid = max(abs(float(v)) for v in solver.steady_state_function(cov))
    # rel 作为 best-of-N 排序键与 CSV rel_best：必须是原始空间相对残差，
    # 预处理值会被贴地板行支配（实测 1e+15），排序毫无意义。
    rel = solver.multisite_raw_relative(cov)
    alge = solver.multisite_relative_residual(cov)[1]
    # get_rate_constants 已在上面刷过 _kf，此时取 kf 才对应这个候选
    aux = _metrics(solver, model, cov, tofs, guess)
    verdict, stage = _classify(solver, model, cov, tofs, resid, aux)
    return rel, alge, cov, tofs, resid, verdict, stage


def solve_surface(model, solver, desc, seeds, history=(), rxn=None):
    """Warm-start chain + cold seeds; keeps the best candidate, drops nothing.

    rxn 显式给出时跳过 scaler —— 延拓需要"参数向量就是这一步的全部真相"，
    而 get_rxn_parameters(desc) 会把延拓点悄悄换回描述符决定的那一组。
    """
    rxn = model.scaler.get_rxn_parameters(desc) if rxn is None else list(rxn)
    solver._descriptors = list(desc)
    ordered = [(list(c), "grid_warm") for c in list(history)[-3:]]
    ordered += [(list(g), "boltzmann") for g in seeds.get("boltzmann", [])]
    best, best_key, tried, nofit = None, None, 0, 0
    for guess, strategy in ordered:
        if tried >= 2 * model.max_initial_guesses:
            break
        tried += 1
        try:
            cov = solver.get_coverage(rxn, c0=guess)
            accepted = True
            if cov is None:
                # get_coverage 返回 None == 补丁出口丢失，不是数值失败，必须炸出来
                raise AssertionError("get_coverage returned None (missing return?)")
        except AssertionError:
            raise
        except Exception:
            # 只接受求解器主动交出的已投影候选；绝不再读 solver._coverage
            rejected = getattr(solver, "_multisite_rejected", None)
            if not rejected:
                nofit += 1          # Newton 没跑到能取点的程度
                continue
            cov = list(rejected)
            accepted = False
        try:
            rel, alge, cov, tofs, resid, verdict, stage = _evaluate(
                solver, model, rxn, cov, guess)
        except Exception:
            continue
        key = (RANK.get(verdict, 9), 0 if accepted else 1, rel)
        if best_key is None or key < best_key:
            best_key = key
            best = (rel, alge, list(cov), strategy, verdict, stage, tofs, resid, accepted)
            # 主循环打印的那一行要算位移，但返回值元数不能动(dump_point/poison_probe
            # 都按 9 元解包)，所以把胜出者的初猜挂身上带出去。
            object.__setattr__(solver, "_audit_best_guess", list(guess))
        if accepted and verdict == "OK":
            break
    if best is None:
        return (None, "none", "FAILED", "no candidate evaluated ({} no-fit)".format(nofit),
                [], float("nan"), float("nan"), float("nan"), False)
    rel, alge, cov, strategy, verdict, stage, tofs, resid, accepted = best
    if not accepted and verdict == "OK":
        verdict = "III_falseconv"
        stage = "rejected by accept gate; rel={:.2e} alge={:.2e}".format(rel, alge)
    return cov, strategy, verdict, stage, tofs, resid, rel, alge, accepted


def rank_stability(model, solver, descs, base_tofs, delta=0.05, n=200):
    """Kendall tau of the ranking under +-delta eV jitter on every adsorbate energy."""
    from itertools import combinations
    order0 = np.argsort([-t for t in base_tofs])
    agree = disagree = 0
    rng = np.random.default_rng(12345)
    for _ in range(n):
        # jitter 只能逐元素加到 rxn_parameters 上：原来 `list + float` 直接 TypeError，
        # 被下面的 except 吞掉后 Kendall tau 恒为 nan，"排序可信"判据其实一直没数据。
        try:
            tofs = []
            for d in descs:
                base = list(model.scaler.get_rxn_parameters(list(d)))
                rxn = [v + rng.uniform(-delta, delta) for v in base]
                tofs.append(float(solver.get_turnover_frequency(rxn)[0]))
        except Exception:
            return float("nan")
        order = np.argsort([-t for t in tofs])
        for i, j in combinations(range(len(descs)), 2):
            agree += (order0.index(i) < order0.index(j)) == (order.index(i) < order.index(j))
            disagree += (order0.index(i) < order0.index(j)) != (order.index(i) < order.index(j))
    return (agree - disagree) / max(agree + disagree, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jitter", type=float, default=0.05)
    ap.add_argument("--n-draw", type=int, default=0)
    opts = ap.parse_args()

    base = Path(__file__).resolve().parent
    os.chdir(base)                              # input_file / data_file 都是相对路径
    _jobs.remove_stale_cache()
    _jobs.install_relative_jacobian()           # 否则用官方 1e-10 绝对步长
    model = ReactionModel(setup_file="alkene_epoxidation.mkm")
    model.log_file = "convergence_audit.log"    # 必须早于 run()：日志只在 run 内部写一次
    install_multisite_occupancy(model)
    # 分类阈值必须与求解器同源，否则 solver 按 1e-8 收货、audit 按 1e-14 判 III_falseconv，
    # 结果 CSV 里全列"不合格"，Kendall tau 那一步永远拿不到 ok 点。
    TIER["resid_rel"] = float(getattr(model, "multisite_accept_rel", 1e-8))
    model.run(descriptor_ranges=None, resolution=None)   # 只跑 15 精确点，跳过网格
    solver = model.solver
    solver.compile()

    # run() 已把解写进 model 级属性 coverage_map / rate_map（model.py:346-359）。
    # 审计绕开它重新冷解，才会 15 点全灭；warm-start 种子必须来自这里。
    # 注意：run() 不会解精确点——model.py:271-292 三条分支全被 descriptor_ranges=None
    # 短路，而 descriptor_values / descriptors 在 catmap 里从未赋值。coverage_map、
    # rate_map 因此恒为空，15 个点必须由本脚本自行按 d1 升序求解并接力 warm-start。
    cmap = [list(c) for _pt, c in (getattr(model, "coverage_map", None) or [])]
    rmap = getattr(model, "rate_map", None) or []
    print("run(): coverage_map={} rate_map={} / 精确点={} (0 是预期)".format(
        len(cmap), len(rmap), len(model.surface_names)))

    def _desc_of(index):
        return [float(model.species_definitions[n]["formation_energy"][index])
                for n in model.descriptor_names]

    order = sorted(range(len(model.surface_names)), key=lambda k: _desc_of(k)[0])
    history, records = list(cmap), []
    for i in order:
        surface = model.surface_names[i]
        desc = _desc_of(i)
        seeds = {"boltzmann": list(solver.get_initial_coverage(
            model.scaler.get_rxn_parameters(desc)))}
        cov, strategy, verdict, stage, tofs, resid, rel, alge, accepted = solve_surface(
            model, solver, desc, seeds, history)
        if cov is not None:
            # 只让"通量闭合"的点进接力链。被拒候选的覆盖度是 Newton 中途站点
            # （residual 1e9~1e13 s^-1 量级），喂给下一个面等于把垃圾当盆地，
            # 而且它们排在 ordered 最前面、抢占了 grid_warm 的优先位。
            if accepted and verdict == "OK":
                history.append(list(cov))
                if len(history) > 3:
                    del history[:-3]
            solver.get_rate_constants(model.scaler.get_rxn_parameters(desc), cov)
            m = _metrics(solver, model, cov, tofs,
                         getattr(solver, "_audit_best_guess", None))
        else:
            m = {"flux": float("nan"), "frozen": [], "tof_over_kf": float("nan"),
                 "moved": float("nan")}
        records.append((surface, desc, tofs, strategy, verdict, stage, resid, rel, alge, m))
        print("{:6s} desc={} rel={:.2e} moved={} flux={:.1e} TOF(C6H12O)={:.3e} "
              "TOF/kf={} frozen={} sat={} {} {} {}".format(
            surface, ["%.3f" % v for v in desc], float(rel),
            "{:.1e}".format(m["moved"]) if m["moved"] == m["moved"] else "nan",
            m["flux"],
            float(tofs[model.gas_names.index("C6H12O_g")]) if tofs else float("nan"),
            "{:.3f}".format(m["tof_over_kf"]) if m["tof_over_kf"] == m["tof_over_kf"] else "nan",
            len(m["frozen"]), len(m.get("saturated") or []),
            "acc" if accepted else "rej", verdict, stage[:150]))

    with open(base / "convergence_audit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["surface", "d_Ha_s", "d_OH_s", "strategy", "verdict", "stage",
                    "resid_max", "rel_best", "alge_best", "TOF_C6H12O",
                    "flux_consistency", "n_frozen_seed", "tof_over_kf", "step_fraction"])
        for surface, desc, tofs, strategy, verdict, stage, resid, rel, alge, m in records:
            w.writerow([surface, "%.6f" % desc[0], "%.6f" % desc[1], strategy,
                        verdict, stage, "%.3e" % float(resid), "%.3e" % float(rel),
                        "%.3e" % float(alge),
                        "%.6e" % float(tofs[model.gas_names.index("C6H12O_g")]) if tofs else "nan",
                        "%.3e" % m["flux"], len(m["frozen"]),
                        "%.6f" % m["tof_over_kf"] if m["tof_over_kf"] == m["tof_over_kf"] else "nan",
                        "%.3e" % m["moved"] if m["moved"] == m["moved"] else "nan"])

    ok = [r for r in records if r[4] == "OK"]
    if opts.n_draw > 0 and len(ok) >= 3:
        descs = [r[1] for r in ok]
        ok_tofs = [float(r[2][model.gas_names.index("C6H12O_g")]) for r in ok]
        tau = rank_stability(model, solver, descs, ok_tofs, delta=opts.jitter,
                             n=opts.n_draw)
        print("Kendall tau = {:.3f} (n={}, delta={} eV)".format(
            tau, opts.n_draw, opts.jitter))
    else:
        print("排序稳定性未评估：OK 点 {} 个，--n-draw={}".format(len(ok), opts.n_draw))
