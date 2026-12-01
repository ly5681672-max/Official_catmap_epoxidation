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
import json
import time
import argparse
from pathlib import Path
import numpy as np

# 必须早于 catmap import：model.py:1193 的 print(CITATION_INFORMATION) 含 'ø'，
# 输出被管道/重定向接管时 sys.stdout 退回 cp936 -> UnicodeEncodeError 直接炸在 run() 之前。
# errors="replace" 只把无法表示的字符换成 '?'，不改控制台编码，任何启动方式都安全。
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass

catmap_source = Path(__file__).resolve().parents[2] / "catmap_official_source"
sys.path.insert(0, str(catmap_source))

from catmap import ReactionModel
from multisite_solver import install_multisite_occupancy, LogNewtonRoot, _attempt_scale
import mkm_job as _jobs
import convergence_audit as audit

DEFAULT_STEPS = 24          # 1.0 eV / 24 = 0.042 eV/步 => kf 每步只变 ~4.3 倍
MAX_BISECT = 6              # 单步失败时最多把 δ 折半 6 次（0.042 -> 0.0007 eV）
REL_CAP = 1e-3              # 跟得住的分支：原始相对残差不劣于此（物理门留给终点）
WORSE = 8.0                 # 单步允许比上一步恶化这么多倍

COLS = ["lam", "E_param", "rel_raw", "raw_s^-1", "flux", "TOF_C6H12O",
        "free_Oa", "free_TM", "free_Ob", "free_P",
        "over_cap_x", "cap_step", "cap_kind",
        "root_gate", "verdict", "n_newton_step", "moved", "track_ok", "stage"]


class Sink:
    """逐行 flush。本次 15 行路径就是因为末行 format 抛异常而整表没落盘。"""

    def __init__(self, path, append=False):
        self.fh = open(path, "a" if append else "w", newline="",
                       encoding="utf-8") if path else None
        self.w = csv.writer(self.fh) if self.fh else None
        if self.w and not append:
            self.w.writerow(COLS)

    def row(self, vals):
        if self.w:
            self.w.writerow(vals)
            self.fh.flush()

    def close(self):
        if self.fh:
            self.fh.close()
            self.fh = self.w = None        # march 内已 close，__main__ 的 finally 会再关一次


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
    prev_last = getattr(LogNewtonRoot, "LAST", None)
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
    # LAST 未被新建 == 走了 f_resid(c0)<=tolerance 的早退分支，nstep 属于上一次求解；
    # 且 get_coverage 内部还会跑多个种子，这里的 n_step 只代表最后一个种子的 driver。
    last = getattr(LogNewtonRoot, "LAST", None)
    aux["n_step"] = ((len(last.history) - 1)
                     if (last is not None and last is not prev_last) else -1)
    aux["note"] = (getattr(last, "last_note", "") or "")[:120]
    return ok, rel, cov, tofs, aux, verdict, stage


def trackable(r, prev_rel, rel_cap=REL_CAP, stall_iter=0):
    """延拓判据：分支跟得住 != 物理上可交付。

    用 roots_ok 当步进门是构造性错误 —— 目标面正因为过不了这两道门才需要延拓。
    这里只要求 rel_raw 受控、且 Newton 确实动了；终点再交回审计门评级。
    """
    ok, rel, cov, tofs, aux, verdict, stage = r
    if cov is None or rel != rel:
        return False
    if ok:
        return True
    # 原来写的是 rel > prev_rel：prev_rel 被 min() 冻在 1e-49，任何点都"更差"，
    # 于是 Newton 一动不了就判死 —— 上次断在 lam~0.747 其实是这条，不是残差超标。
    # 正确语义：只有"种子挪不动 且 残差本身就不合格"才算断链。
    if aux.get("moved", float("nan")) == 0.0 and rel > rel_cap:
        return False          # 热启动通路失效且这点不可用
    # 冻点搬运：Newton 零接受步时 θ 根本没跟着参数走，报告的是"同一点在新参数下的
    # 打分"，不是分支上的解 —— 实测 tico lam>=0.750 连续 10 行 freeP 恒为 2.9e-04、
    # nstep=0，由 capx 反推的 R5 容量单调降到 2.7e-4，而 tico 真面（dump）是 4.6 s^-1，
    # 差 4 个量级且方向相反 => 该段与真实面不连续，λ* 是步长假象。
    # n_step=-1 是早退分支（已经是根），只在 not ok 时判死，不会误伤收敛点。
    if aux.get("n_step", 1) <= 0 and not ok:
        return False          # 分支已死：只准报告到这里
    # ── 新增：死循环根因 ──
    # not ok 且 n_step 顶到 maxiter-1 == "Newton 把预算烧光也没到根" 的陈化点。
    # 实测 run_tico_96.log 在 lam=0.720 以每轮 2e-4 的速度爬向 1.0（每步 300 次全
    # 用完），rel≈2e-5 又刚好 <= REL_CAP，老判据一路放行 => 永远跑不完。
    if not ok and stall_iter and aux.get("n_step", 0) >= stall_iter - 1:
        return False          # 烧满迭代 = 断链，不是"跟得住"
    return rel <= max(rel_cap, WORSE * prev_rel)


class _Tune:
    """临时下调求解开销，退出时逐项还原（异常也还原）。只动内存，不改 .mkm / 能量表。

    生效性已逐个核实：
      - max_rootfinding_iterations: multisite_solver.py:257 读 self.<key>  -> 生效
      - mp.dps: catmap/model.py:178 设 mp.mp.dps = decimal_precision+25 = 175，全局量 -> 生效
        但 multisite_solver.py:541-542 记录 kappa(J)~1e53，低于 ~80 位会
        "matrix is numerically singular"，所以硬锁下限 110。
      - max_initial_guesses 在 solver 代码路径里零引用（只出现在 mappers/min_resid_mapper.py）
        —— 设它不会省任何时间，别加。
    """

    def __init__(self, solver, maxiter=0, dps=0):
        self.solver, self.old_dps = solver, None
        self.old = {}
        if maxiter:
            self.old["max_rootfinding_iterations"] = getattr(solver, "max_rootfinding_iterations", None)
            solver.max_rootfinding_iterations = int(maxiter)
        if dps:
            import mpmath
            self.old_dps = mpmath.mp.dps
            mpmath.mp.dps = max(int(dps), 110)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is not None:
                setattr(self.solver, k, v)
        if self.old_dps is not None:
            import mpmath
            mpmath.mp.dps = self.old_dps
        return False


def save_state(path, lam, cov, rel):
    """存热启动链的断点。float(c) 只丢尾数：本模型 θ 跨 1e-150~1，
    双精度足以覆盖 308 个数量级，且这里只需要一个"够好的种子"。"""
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"lam": lam, "rel": rel, "E": None,
                       "cov": [float(c) for c in cov]}, fh)
    except Exception as error:
        print("  存档失败({}) —— 进程被杀就只能从头再跑".format(type(error).__name__))


def load_state(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            st = json.load(fh)
        return float(st["lam"]), list(st["cov"]), float(st["rel"])
    except Exception as error:
        print("  存档不可用({}) -> 回到冷启动".format(type(error).__name__))
        return None


def _num(tok, what="--span"):
    """允许算术式（0.771*0.8）；绝不接受 < > —— PowerShell 会当重定向直接拒解析。"""
    tok = str(tok).strip()
    try:
        return float(tok)
    except ValueError:
        pass
    if not tok or any(c not in "0123456789.+-*/eE() " for c in tok):
        raise SystemExit('{} 只接受数字或算术式（不要写 <L> 这类占位符），收到 "{}"'.format(what, tok))
    try:
        return float(eval(tok, {"__builtins__": {}}, {}))
    except Exception:
        raise SystemExit('{} 解析失败: "{}"'.format(what, tok))


def make_paths(model, target, anchor, pname, mode):
    """λ->(parameter 向量, descriptor 向量)。march 与 scan 必须共用，否则口径漂移。"""
    names = list(model.adsorbate_names) + list(model.transition_state_names)
    if pname not in names:
        raise SystemExit("{} 不在 parameter_names 里：{}".format(pname, names))
    i_c = names.index(pname)
    desc_t, desc_a = desc_of(model, target), desc_of(model, anchor)
    if target not in model.surface_names:
        raise SystemExit("未知面名 '{}'；可用: {}".format(target, model.surface_names))
    p_true = list(model.scaler.get_rxn_parameters(desc_t))
    p_anch = list(model.scaler.get_rxn_parameters(desc_a))
    e_end, e_start = float(p_true[i_c]), float(p_anch[i_c])
    if mode == "full":
        def params_at(lam):
            return [a + (b - a) * lam for a, b in zip(p_anch, p_true)]
        def desc_at(lam):
            return [a + (b - a) * lam for a, b in zip(desc_a, desc_t)]
    else:
        def params_at(lam):
            p = list(p_true)
            p[i_c] = e_start + (e_end - e_start) * lam
            return p
        def desc_at(lam):
            return list(desc_t)
    return {"i_c": i_c, "e_start": e_start, "e_end": e_end, "desc_t": desc_t,
            "desc_a": desc_a, "params_at": params_at, "desc_at": desc_at}


def report(solver, params_at, pname, i_c, t0, lam, r, width, tracked=1):
    """模块级，march/scan 共用（原来嵌在 march 里，scan 用不到）。"""
    ok, rel, cov, tofs, aux, verdict, stage = r
    free, epar = aux["free"], params_at(lam)[i_c]
    print("  [{:6.1f}s] lam={:7.4f} E_{:<8s}={:+.3f} rel={:.2e} raw={:.2e} "
          "flux={:.1e} TOF={:.3e} freeP={:.1e} capx={:.1e}({}/{}) nstep={} {} {} {}".format(
        time.time() - t0, lam, pname, epar, rel, rel * _attempt_scale(solver),
        aux["flux"], aux["tof_prod"], free.get("P", float("nan")), aux["over_cap"],
        aux["cap_step"], aux["cap_kind"], aux.get("n_step", -1),
        "root" if ok else "no-root", verdict, (stage or "")[:width]))
    return [lam, epar, rel, rel * _attempt_scale(solver), aux["flux"], aux["tof_prod"],
            free.get("Oa"), free.get("TM"), free.get("Ob"), free.get("P"),
            aux["over_cap"], aux["cap_step"], aux["cap_kind"],
            "root" if ok else "no-root", verdict, aux.get("n_step", ""),
            aux.get("moved", ""), tracked, (stage or "")[:200]]


def march(model, solver, target, anchor, pname, steps, mode="full", reseed=True,
          rel_cap=REL_CAP, sink=None, budget=0.0, span=None, state=None,
          maxiter=0, dps=0, min_step=1e-4):
    sink = sink or Sink(None)
    t0 = time.time()
    P = make_paths(model, target, anchor, pname, mode)
    params_at, desc_at, i_c = P["params_at"], P["desc_at"], P["i_c"]
    e_end, e_start = P["e_end"], P["e_start"]
    print("  parameter 长度={} i_c={} ({})  mode={}  {} : {:.4f} -> {:.4f} eV  跨度 {:.3f} eV"
          .format(len(params_at(0.0)), i_c, pname, mode, pname, e_start, e_end, e_end - e_start))
    lo, hi = (0.0, 1.0) if not span else (_num(span[0]), _num(span[1]))
    stall = int(maxiter or getattr(solver, "max_rootfinding_iterations", 0) or 0)
    print("  窗口 lam∈[{:.3f},{:.3f}]  预算 {}s  maxiter/dps = {}/{}  reseed={}  "
          "nstep>={}(=烧满迭代) 即判死".format(
        lo, hi, "无限" if not budget else int(budget), stall or "?", dps or 175,
        reseed, max(stall - 1, 0)))

    def rep(lam, r, width, tracked=1):
        return report(solver, params_at, pname, i_c, t0, lam, r, width, tracked)

    def can(r):
        return trackable(r, rel_prev, rel_cap, stall_iter=stall)

    with _Tune(solver, maxiter=maxiter, dps=dps):
        # ── 阶段 0：优先从存档续跑，避免进程被杀后整条链重来 ──
        st = load_state(state) if state else None
        if st is not None and st[0] >= lo:
            lam0, cov, rel_prev = st
            best_rel, rows = rel_prev, []
            print("  续跑: 从存档 lam={:.5f} rel={:.2e} 起跳，跳过阶段0".format(lam0, rel_prev))
        else:
            lam0 = lo
            seeds0 = {"boltzmann": list(solver.get_initial_coverage(params_at(lam0)))}
            got = audit.solve_surface(model, solver, desc_at(lam0), seeds0, (),
                                      rxn=params_at(lam0))
            cov, rel_prev = got[0], float(got[6])
            print("  阶段0 lam={:.3f}: strategy={} verdict={} rel={:.2e} (rxn 显式)".format(
                lam0, got[1], got[2], rel_prev))
            if cov is None:
                print("  没有可用种子，放弃")
                return None
            r = one_point(model, solver, params_at(lam0), cov, desc_at(lam0))
            if r is None:
                print("  阶段0 评估失败")
                return None
            rows = [rep(lam0, r, 60)]
            sink.row(rows[0])
            cov, rel_prev, best_rel, alive0 = r[2], r[1], r[1], lam0
        lam_alive, lam_cap = lam0, lam0
        # 原来无条件读 r：续跑分支里 r 根本没定义 -> NameError（--resume 一用就炸）
        if st is None and not r[0] and r[4].get("moved", 1.0) == 0.0:
            print("  警告: 起点热启动点 Newton 不动 —— 延拓起点可疑")

        # ── 阶段 1 ──
        lam, step, width = lam0, (hi - lo) / steps, 46
        while lam < hi - 1e-9:
            if budget and time.time() - t0 > budget:
                print("  预算 {}s 用尽，停在 lam={:.5f} —— 这不是断链，加 --resume 续跑即可"
                      .format(int(budget), lam))
                break
            step = min(step, hi - lam)
            r, trial, tried = None, lam + step, abs(e_end - e_start) * step
            for _ in range(MAX_BISECT + 1):
                r = one_point(model, solver, params_at(trial), cov, desc_at(trial))
                if r is not None and can(r):
                    break
                step /= 2.0
                trial = lam + step
                tried = abs(e_end - e_start) * step
                if step < 1e-7 or (budget and time.time() - t0 > budget):
                    break
            if r is None or not can(r):
                if reseed:      # 每次 reseed = 最多 24 次完整求解，是本次超时的主凶
                    got2 = audit.solve_surface(model, solver, desc_at(trial),
                            {"boltzmann": list(solver.get_initial_coverage(
                                params_at(trial)))}, (cov,), rxn=params_at(trial))
                    r2 = one_point(model, solver, params_at(trial), got2[0], desc_at(trial)) \
                         if got2[0] is not None else None
                    if r2 is not None and can(r2):
                        r = r2
            if r is None or not can(r):
                if r is not None:
                    print("  [不可跟的终点 lam={:.5f}]".format(trial), end="")
                    rows.append(rep(trial, r, 40, tracked=0))
                    sink.row(rows[-1])
                print("  断链：最后尝试 lam={:.5f} (delta={:.2e} eV)；"
                      "最后可信 lam={:.5f} E_{}={:+.4f} eV (REL_CAP={:.1e})".format(
                          trial, tried, lam, pname, params_at(lam)[i_c], rel_cap))
                print("  两个边界：存活 lam*={:.5f} (E={:+.4f}, d={:.3f}) vs "
                      "阈值 lam*={:.5f} (E={:+.4f}, d={:.3f}) —— 只有前者可进报告".format(
                    lam_alive, params_at(lam_alive)[i_c], 1.0 - lam_alive,
                    lam_cap, params_at(lam_cap)[i_c], 1.0 - lam_cap))
                break
            lam_prev, lam = lam, trial
            cov, rel_prev = r[2], r[1]
            best_rel = min(best_rel, r[1])
            lam_cap = trial
            if r[0] or r[4].get("n_step", 0) > 0:
                lam_alive = trial
            rows.append(rep(lam, r, width))
            sink.row(rows[-1])
            save_state(state, lam, cov, rel_prev)      # 每步存断点，被杀也不重来
            step = min(step * 2.0, 1.0 / 8)
            if lam - lam_prev < min_step:
                print("  停滞：单步只推进 {:.1e} < --minstep {:.1e} => 判为断链（不是收敛）。"
                      "存活 lam={:.5f} E_{}={:+.4f} eV".format(
                    lam - lam_prev, min_step, lam, pname, params_at(lam)[i_c]))
                break
            if abs(lam - 1.0) < 1e-9:
                ok, rel, cov, tofs, aux, verdict, stage = r
                print("  ★ lam=1 抵达真实面: rel_raw={:.3e} raw={:.2e} flux={:.2e} "
                      "verdict={} TOF={:.4e} s^-1".format(
                          rel, rel * _attempt_scale(solver), aux["flux"], verdict, aux["tof_prod"]))
                print("  ★★ 交付判级取决于审计门: {}".format("可用，进排序" if verdict == "OK"
                                                                else "仍不过门 -> " + (stage or "")[:160]))
    print("  用时 {:.1f} min，{} 行".format((time.time() - t0) / 60.0, len(rows)))
    sink.close()
    return rows


def scan(model, solver, target, anchor, pname, lams, mode="full", sink=None,
         maxiter=0, dps=0, budget=0.0, warm=False):
    """λ 网格冷扫描：每个 λ 独立从 boltzmann 初猜解，默认不带上一步的 θ。

    代替 march 的理由（两条实测证据）：
      1) march 的热启动链会被污染 —— lam≈0.15 处冷解 rel=4.5e-48(真根)，
         同一 λ 的链条点 rel=9.8e-05(nstep=299，迭代烧光)，差 43 万倍；
      2) 成本：zoom1.log 实测冷解一个 λ(12 个种子全跑) 约 0.7 s，
         march 一个 no-root 步要 7 次尝试 x 12 种子 x 300 迭代。
    输出与 march 同列，可直接对比；这里回答的是"该 λ 处存不存在根"。
    """
    P = make_paths(model, target, anchor, pname, mode)
    params_at, desc_at, i_c = P["params_at"], P["desc_at"], P["i_c"]
    sink = sink or Sink(None)
    t0, rows, hist = time.time(), [], []
    with _Tune(solver, maxiter=maxiter, dps=dps):
        for k, lam in enumerate(lams):
            if budget and time.time() - t0 > budget:
                print("  预算 {}s 用尽，停在第 {} 个点（加 --budget 更大值续扫）"
                      .format(int(budget), k))
                break
            seeds = {"boltzmann": list(solver.get_initial_coverage(params_at(lam)))}
            got = audit.solve_surface(model, solver, desc_at(lam), seeds,
                                      tuple(hist[-2:]) if warm else (), rxn=params_at(lam))
            if got[0] is None:
                print("  [{:6.1f}s] lam={:7.4f} 冷解 -> 无候选（{}）".format(
                    time.time() - t0, lam, got[3]))
                continue
            r = one_point(model, solver, params_at(lam), got[0], desc_at(lam))
            if r is None:
                print("  [{:6.1f}s] lam={:7.4f} 冷解有候选但评估失败".format(
                    time.time() - t0, lam))
                continue
            print("  lam={:7.4f} 冷解 strategy={} best-verdict={}".format(
                lam, got[1], got[2]))
            rows.append(report(solver, params_at, pname, i_c, t0, lam, r, 40))
            sink.row(rows[-1])
            if r[0]:
                hist.append(r[2])
            lam_root = max([x[0] for x in rows if x[13] == "root"] or [float("nan")])
            print("         -> 目前最后的真根 lam={:.4f}".format(lam_root))
    n_root = sum(1 for x in rows if x[13] == "root")
    print("  冷扫描结束：{} 点，root-gate 通过 {} 点，用时 {:.1f} min".format(
        len(rows), n_root, (time.time() - t0) / 60.0))
    sink.close()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("faces", nargs="*", default=["tico"])
    ap.add_argument("--anchor", default="tini")            # 唯一已收敛面
    ap.add_argument("--param", default="C6H12_s")          # 沿哪一列能量延拓
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--mode", choices=("full", "col"), default="full",
                    help="full=整条 parameter 向量 anchor->target（λ=0 已知有根）；"
                         "col=只挪 --param 那一列（起点即替身面，已知 Newton 不动）")
    ap.add_argument("--no-reseed", dest="reseed", action="store_false", default=True)
    ap.add_argument("--relcap", type=float, default=REL_CAP,
                    help="可跟踪判据的 rel_raw 上限；λ* 依赖它，必须扫 1e-2/1e-3/1e-4 报灵敏度")
    ap.add_argument("--budget", type=float, default=0.0,
                    help="墙钟预算秒数；到点优雅停止并保留 CSV/存档（0=不限）")
    ap.add_argument("--span", default="",
                    help='lam 窗口，如 "0.15,0.60"（PowerShell 必须加引号）；也接受算术式')
    ap.add_argument("--state", default="", help="断点存档文件名，配 --resume 续跑")
    ap.add_argument("--resume", action="store_true", help="从 --state 存档继续，不重跑阶段0")
    ap.add_argument("--maxiter", type=int, default=0, help="临时下调 max_rootfinding_iterations")
    ap.add_argument("--dps", type=int, default=0, help="临时下调 mp.dps（下限锁 110）")
    ap.add_argument("--minstep", type=float, default=1e-4,
                    help="march 停滞阈值：单步 lam 增量小于此值即判断链（防爬死）")
    ap.add_argument("--scan", type=int, default=0,
                    help=">0: 不走热启动链，沿 lam 均匀网格逐点冷解（推荐，便宜且无链污染）")
    ap.add_argument("--warm", action="store_true", help="scan 时携带最近 2 个已收敛点作 warm 种子")
    opts = ap.parse_args()

    model, solver = build_model()
    raw = opts.span.replace(";", ",").replace(" ", ",") if opts.span else ""
    span = [x for x in raw.split(",") if x.strip()] if raw else None
    if span and len(span) != 2:
        raise SystemExit('--span 需要两个值，如 --span "0.15,0.60"（PowerShell 里必须加引号，'
                         "否则逗号被当成数组分隔符）")
    lo, hi = (0.0, 1.0) if not span else (_num(span[0]), _num(span[1]))
    lams = ([lo + (hi - lo) * k / (max(int(opts.scan), 2) - 1.0)
             for k in range(max(int(opts.scan), 2))]) if opts.scan else None

    for face in opts.faces:
        if face not in model.surface_names:
            print("跳过：未知面名 '{}'（PowerShell 把 --span 的第二个值当位置参数吞了？）"
                  "；可用: {}".format(face, model.surface_names))
            continue
        print("\n=== continuation {} <- {} 沿 E({}) mode={} REL_CAP={:.1e} {}===".format(
            face, opts.anchor, opts.param, opts.mode, opts.relcap,
            "冷扫描({}点) lam∈[{:.3f},{:.3f}] ".format(len(lams), lo, hi) if lams else "延拓 "))
        out = Path(__file__).resolve().parent / "continuation_{}_{}_cap{:.0e}{}{}.csv".format(
            opts.mode, face, opts.relcap,
            "_scan{}".format(len(lams)) if lams else "",
            "_resume" if (opts.resume and not lams) else "")
        sink = Sink(out, append=bool(opts.resume and opts.state and not lams))
        st = (str(Path(__file__).resolve().parent / opts.state) if opts.state else None) \
            if (opts.resume and not lams) else None
        try:
            if lams:
                rows = scan(model, solver, face, opts.anchor, opts.param, lams,
                            mode=opts.mode, sink=sink, maxiter=opts.maxiter,
                            dps=opts.dps, budget=opts.budget, warm=opts.warm)
            else:
                rows = march(model, solver, face, opts.anchor, opts.param, opts.steps,
                             mode=opts.mode, reseed=opts.reseed, rel_cap=opts.relcap,
                             sink=sink, budget=opts.budget, span=span, state=st,
                             maxiter=opts.maxiter, dps=opts.dps, min_step=opts.minstep)
        finally:
            sink.close()
        print("  写出: {}".format(out.name))
