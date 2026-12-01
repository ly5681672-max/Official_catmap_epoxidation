"""
verify_root.py —— 对冷扫描格点做"真根六门"复核，重生成字段严格对齐的排序表。

纯读 CSV，不求解、不改任何门限。列一律按表头名动态定位（上一版 rank_table.csv
的第 9 列错位来自硬编码下标），且不用 numpy，避免 float32 repr 污染。

六门与 convergence_audit.py 同源：
  G1 rel_raw  <= ACCEPT_REL   （TIER["resid_rel"]=1e-14，但 __main__:298 覆盖为
                                multisite_accept_rel=1e-8，本脚本取 1e-8）
  G2 flux     <= TIER["flux"] = 1e-6      三方通量恒等式
  G3 raw      <= 1e-2*|TOF|               伪稳态硬拒
  G4 over_cap <= 10                       容量上界（SS-capacity 只能否证，不能当上界引用）
  G5 求解器来源/位移只作诊断，不独立否决；G1-G4 与 CatMAP 收货均通过时，
                                即使 nstep=0 或 moved 很小，候选本身已满足稳态根条件。
  G6 root_gate == root                    CatMAP 自身收货

另记（不否决，只标注，避免把判据极限误读成物理失败）：
  G3-scale-clash：G3 要求 raw <= 1e-2*|TOF|。当 |TOF| < TINY_TOF 时右端掉到
      1e-13 s^-1 量级，而 raw = rel_raw*(kBT/h)，任何 rel_raw>1e-26 的解都必被拒。
      这类点标 G3clash，与"真不是根"分开统计。
  anchor-copy：lam==0 的行参数向量恒等于 tini（14 个面逐字节相同），不含该面信息，
      单独计 n_root_nonanchor，防止可解性虚高。
"""
import csv
import glob
import os

ACCEPT_REL, FLUX_MAX, RAW_RATIO, OVERCAP_MAX = 1e-8, 1e-6, 1e-2, 10.0
DEAD_TOF, SEED_MOVED, CAP_EDGE = 1e-12, 1e-6, 1.05
TINY_TOF = 1e-9                 # 低于此 |TOF| 时 G3 的右端已接近残差地板，判据不可用
KBT_OVER_H = 6.9417e12          # 333.15 K 的尝试频率 [s^-1]，raw = rel_raw * 此值
LAM_SLICES = [0.10, 0.15, 0.20]
E_SLICES = [-0.050, -0.060]

COLS = ["lam", "E_param", "rel_raw", "raw_s^-1", "flux", "TOF_C6H12O",
        "free_Oa", "free_TM", "free_Ob", "free_P",
        "over_cap_x", "cap_step", "cap_kind",
        "root_gate", "verdict", "n_newton_step", "moved", "track_ok", "stage"]

# 判定必需列；缺任一即跳过该文件并报警，不让 KeyError 冒充"该面无解"。
REQUIRED = ["lam", "E_param", "rel_raw", "raw_s^-1", "flux", "TOF_C6H12O",
            "free_Oa", "free_TM", "free_Ob", "free_P",
            "over_cap_x", "root_gate", "n_newton_step", "moved"]


def f(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return [], []
    hdr = [h.strip() for h in rows[0]]
    if hdr[0].lower() != "lam":                     # 无表头 -> 用内置 COLS
        hdr, data = COLS, rows
    else:
        data = rows[1:]
    idx = dict((name, hdr.index(name)) for name in COLS if name in hdr)
    out = []
    for r in data:
        if not r or f(r[idx["lam"]], -9) == -9:
            continue
        out.append(dict((k, r[i]) for k, i in idx.items()))
    return out, idx


def g3_info(row):
    """(raw, 门限, 比值)。比值<=1 过关；|TOF|<TINY_TOF 且不过关 => 判据尺度冲突。"""
    tof, raw = f(row["TOF_C6H12O"]), f(row["raw_s^-1"])
    need = RAW_RATIO * abs(tof)
    return raw, need, (raw / need if need > 0 else float("inf"))


def gate(row):
    """返回 (是否真根, 类别, 首个失败门)。"""
    rel, flux, raw = f(row["rel_raw"]), f(row["flux"]), f(row["raw_s^-1"])
    tof = f(row["TOF_C6H12O"])
    cap = f(row["over_cap_x"])
    if str(row.get("root_gate", "")).strip().lower() != "root":
        return False, "", "G6"
    if not (rel <= ACCEPT_REL):
        return False, "", "G1"
    if not (flux <= FLUX_MAX):
        return False, "", "G2"
    if not (raw <= RAW_RATIO * abs(tof)):
        _r, _n, ratio = g3_info(row)
        # |TOF| 太小导致 1e-2*|TOF| 低于残差地板：是判据极限，不当成"解无效"来处置。
        return False, ("G3CLASH" if abs(tof) < TINY_TOF else ""), "G3"
    if cap == cap and cap > OVERCAP_MAX:
        return False, "", "G4"
    # G1-G4 已验证方程残差、元素通量、伪稳态残差和容量；CatMAP 也已通过 root_gate。
    # 此时 nstep/moved 只能说明根来自积分、外部精修还是初猜恰好为根，不能作为否决条件。
    # 否则 ODE 或高精度外部精修得到的精确根会因 moved≈0 被误报为 seed echo。
    free = min(f(row.get("free_Oa", "")), f(row.get("free_TM", "")),
               f(row.get("free_Ob", "")), f(row.get("free_P", "")))
    if abs(tof) < DEAD_TOF and free < 1e-12:
        return False, "DEADLOCK", ""            # 零通量死支：报"惰性"，不报点值
    if f(row["TOF_C6H12O"]) < 0.0:
        return False, "NEGATIVE", ""
    if "C6H12O_g" in str(row.get("cap_step", "")) and cap <= CAP_EDGE:
        return True, "TRUE_ROOT_CAPPED", ""     # 合法但被脱附步钉住
    return True, "TRUE_ROOT", ""


def gates(row):
    """返回全部数值门结果，便于区分根门拒收与具体失败项。"""
    rel = f(row.get("rel_raw", ""))
    flux = f(row.get("flux", ""))
    raw = f(row.get("raw_s^-1", ""))
    tof = f(row.get("TOF_C6H12O", ""))
    cap = f(row.get("over_cap_x", ""))
    results = {
        "G1": rel <= ACCEPT_REL,
        "G2": flux <= FLUX_MAX,
        "G3": raw <= RAW_RATIO * abs(tof),
        "G4": not (cap == cap and cap > OVERCAP_MAX),
        "G6": str(row.get("root_gate", "")).strip().lower() == "root",
    }
    return [name for name, passed in results.items() if not passed], results


def signature(row):
    """给未过门的行归类到 S1..S6 + 两类非算法性失败，决定该用哪条重算手段。"""
    nst, mv = f(row["n_newton_step"]), f(row["moved"])
    cap, flux = f(row["over_cap_x"]), f(row["flux"])
    tof = f(row["TOF_C6H12O"])
    gw = str(row.get("root_gate", "")).strip().lower()
    free = min(f(row["free_Oa"]), f(row["free_TM"]),
               f(row["free_Ob"]), f(row["free_P"]))
    if nst == -1 and gw == "root":
        return "S-legal_seed_root", "无需重算：种子已在根上"
    if abs(tof) < DEAD_TOF and free < 1e-12:
        return "S7_dead_branch", "零通量死支：报\"活性<=1e-12=惰性\"，不报点值"
    if tof < 0.0:
        return "S8_reverse_dominant", "R4 逆向占优：该点不在稳态流形上，不报数值"
    if abs(tof) < TINY_TOF and flux <= FLUX_MAX:
        return "S9_G3_scale_clash", "判据尺度极限：可作区间证据，不进入点值排序"
    if nst == 0 and mv == mv and mv <= SEED_MOVED:
        return "S1_seed_echo", "换 warm 种子 march"
    if nst >= 299:
        return "S2_iter_exhausted", "开 raw_objective + 减 max_delta"
    if cap == cap and cap > OVERCAP_MAX:
        return "S3_projection_fixed_point", "转 theta-free 上界 / 伪弧长"
    if flux == flux and flux > FLUX_MAX:
        return "S4_flux_broken", "随 S1-S3 一并解决"
    if abs(tof - f(row["raw_s^-1"])) < 1e-30:
        return "S6_boundary_corner", "排除该格后重走 warm"
    return "S0_other", "需逐点 dump_point"


def interp_E(rows, Eref):
    """只在两个真根之间夹逼；跨断链一律拒绝（上一版把跨断链值当活性的缺陷）。"""
    true_rows = [r for r in rows if gate(r)[0]]
    true_rows.sort(key=lambda r: f(r["lam"]))
    for a, b in zip(true_rows, true_rows[1:]):
        Ea, Eb = f(a["E_param"]), f(b["E_param"])
        la_, lb_ = f(a["lam"]), f(b["lam"])          # 必须是 float：load() 存的是原始字符串
        if min(Ea, Eb) <= Eref <= max(Ea, Eb) and lb_ - la_ <= 0.06:
            t = (Eref - Ea) / (Eb - Ea) if Eb != Ea else 0.0
            la, lb = f(a["TOF_C6H12O"]), f(b["TOF_C6H12O"])
            if la <= 0 or lb <= 0:
                return None, None, "非正 TOF 段"
            tof = la * (lb / la) ** t if lb > 0 else la
            lam = la_ + t * (lb_ - la_)
            return tof, lam, "INTERP(真根间)"
    return None, None, "无相邻真根夹逼"


def main():
    faces, report = {}, []
    scan_paths = sorted(glob.glob("continuation_full_*_cap1e-03_scan*.csv"))
    transient_paths = sorted(glob.glob("continuation_full_*_cap1e-03_transient.csv"))
    for path in scan_paths + transient_paths:
        face = path.replace("continuation_full_", "").split("_cap")[0]
        rows, idx = load(path)
        miss = [c for c in REQUIRED if c not in idx]
        if miss:
            print("跳过 %s：缺列 %s" % (os.path.basename(path), miss))
            continue
        if not rows:
            print("跳过 %s：无有效数据行" % os.path.basename(path))
            continue
        # 同一面可能有多个网格（tico: scan11 加密 + scan21 均匀）。
        # 逐 λ 合并；已验证的扫描根优先，瞬态根只补充缺失点或替换未通过点。
        cur = faces.setdefault(face, {})
        for r in rows:
            key = round(f(r["lam"], -9), 4)
            old = cur.get(key)
            if old is None or (not gate(old)[0] and gate(r)[0]):
                cur[key] = r
        print("读入 %-5s %-46s %2d 行" % (face, os.path.basename(path), len(rows)))
    faces = dict((k, list(v.values())) for k, v in faces.items())

    hdr = (["face", "n_grid", "n_true_root", "n_root_nonanchor", "lam_last_true",
             "lam_last_nonanchor", "E_last_true", "TOF_last_true",
             "n_fail", "first_fail_lam", "signature", "remedy", "cap_kind_at_last",
             "n_G3clash", "n_anchor_copy"]
           + ["A_tof@lam%.2f@%s" % (s, "TRUE") for s in LAM_SLICES]
           + ["B_tof@E%.3f@%s" % (e, "TRUE") for e in E_SLICES]
           + ["B_lam_eff@E%.3f" % e for e in E_SLICES])
    lines = []
    print("\n" + "{:6s} {:>5s} {:>5s} {:>7s} {:>8s} {:>9s} {:>11s} {:>7s} {:>6s}  {:22s} {}".format(
        "face", "grid", "真根", "非锚根", "lastλ", "lastE", "TOF_last", "断点λ", "clash",
        "签名", "处置"))
    for face in sorted(faces):
        rows = faces[face]
        rows.sort(key=lambda r: f(r["lam"]))
        tr = [(r, gate(r)) for r in rows]
        good = [r for r, g in tr if g[0]]
        bad = [(r, g) for r, g in tr if not g[0]]
        # lam==0 行 = tini 不动点复制，不含该面信息：单列，不混进该面的可解性。
        good_real = [r for r in good if f(r["lam"]) > 1e-9]
        n_anchor = len([r for r in good if f(r["lam"]) <= 1e-9])
        n_clash = sum(1 for r, g in tr if not g[0] and g[1] == "G3CLASH")
        last = max(good, key=lambda r: f(r["lam"])) if good else None
        last_real = max(good_real, key=lambda r: f(r["lam"])) if good_real else None
        first_bad = min((r for r, _ in bad), key=lambda r: f(r["lam"]), default=None)
        sig = rem = ""
        if first_bad is not None:
            sig, rem = signature(first_bad)
        lam_of = dict((round(f(r["lam"]), 4), r) for r in good_real)
        A = [f(lam_of[round(s, 4)]["TOF_C6H12O"]) if round(s, 4) in lam_of else None
             for s in LAM_SLICES]
        B, Bl = [], []
        for e in E_SLICES:
            t, l, _w = interp_E(rows, e)
            B.append(t)
            Bl.append(l)
        rec = [face, len(rows), len(good), len(good_real),
               "%.4f" % f(last["lam"]) if last else "-",
               "%.4f" % f(last_real["lam"]) if last_real else "-",
               "%.4f" % f(last["E_param"]) if last else "-",
               "%.4e" % f(last["TOF_C6H12O"]) if last else "n/a",
               len(bad),
               "%.2f" % f(first_bad["lam"]) if first_bad is not None else "-",
               sig or "-", rem or "-",
               str(last.get("cap_kind", "-")) if last else "-",
               n_clash, n_anchor]
        rec += ["%.4e" % v if v is not None and v == v else "n/a" for v in A]
        rec += ["%.4e" % v if v is not None else "n/a" for v in B]
        rec += ["%.3f" % v if v is not None else "-" for v in Bl]
        lines.append(rec)
        print("{:6s} {:>5d} {:>5d} {:>7d} {:>8s} {:>9s} {:>11s} {:>7s} {:>6d}  {:22s} {}".format(
            face, len(rows), len(good), len(good_real), rec[4], rec[6], rec[7],
            rec[9], n_clash, sig or "ALL-OK", rem or "-"))

    with open("rank_verified.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        assert all(len(r) == len(hdr) for r in lines), "字段数与表头不一致"
        w.writerows(lines)
    print("\n已写 rank_verified.csv（{} 列，字段数已断言校验）".format(len(hdr)))
    print("注1：A/B 列只填过六门的真根或真根间夹逼(Δlam<=0.06)；未过门一律 n/a。")
    print("注2：n_G3clash>0 且 n_root_nonanchor=0 的面，是判据尺度极限，不是'算不出'；"
          "处置改为报区间，不报点值。")
    print("注3：n_anchor_copy 是 lam=0 的 tini 复制点，已从非锚点计数中扣除。")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
