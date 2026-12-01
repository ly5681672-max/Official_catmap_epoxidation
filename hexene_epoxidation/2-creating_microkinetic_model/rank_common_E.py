# -*- coding: utf-8 -*-
"""rank_common_E.py —— 读现有 scan CSV 产出两口径 15 面对照表。不求解、不改任何输入。

口径A(同 lam): 整套参数向量距 tini 同样远 => 扰动强度可比, 但各面 E(C6H12_s) 不等。
口径B(同 E)  : 等能量, 但 lam_eff 不同; lam_eff 过小的格退化成 tini 锚点值 -> 自动标出。
"""
import csv, glob, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAM_SLICES = [0.10, 0.15, 0.20]
E_SLICES = [-0.050, -0.060]
DEGEN_LAM = 0.05      # lam_eff < 0.05 => 该点实质就是 tini 的解, 无鉴别力
NEAR_TOL = 0.015      # 无夹逼对时允许取 |dE| <= 0.015 eV 的最近根


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None          # 过滤 nan


def load(face):
    """只保留过了 root_gate 且 TOF>0 的格点; 同 lam 重复时保留先出现的(数值一致)。"""
    rows, seen = [], set()
    for path in sorted(HERE.glob("continuation_full_%s_cap1e-03_scan*.csv" % face)):
        with open(path, encoding="utf-8") as fh:
            for d in csv.DictReader(fh):
                lam, E, tof = num(d["lam"]), num(d["E_param"]), num(d["TOF_C6H12O"])
                if lam is None or E is None or tof is None or tof <= 0.0:
                    continue
                if d["root_gate"].strip() != "root":
                    continue
                key = round(lam, 4)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"lam": lam, "E": E, "tof": tof})
    rows.sort(key=lambda r: r["lam"])
    return rows


def step_of(rows):
    ds = [b["lam"] - a["lam"] for a, b in zip(rows, rows[1:]) if b["lam"] > a["lam"]]
    return min(ds) if ds else 0.05


def at_lam(rows, lam, step):
    for r in rows:
        if abs(r["lam"] - lam) <= 0.5 * step + 1e-9:
            return r["tof"], "grid"
    return None, "无根"


def at_E(rows, Eref, step):
    for a, b in zip(rows, rows[1:]):
        if a["E"] == b["E"]:
            continue
        lo, hi = min(a["E"], b["E"]), max(a["E"], b["E"])
        if not (lo - 1e-12 <= Eref <= hi + 1e-12):
            continue
        frac = (a["E"] - Eref) / (a["E"] - b["E"])
        la = math.log10(a["tof"])
        tof = 10 ** (la + frac * (math.log10(b["tof"]) - la))
        lam_eff = a["lam"] + frac * (b["lam"] - a["lam"])
        tag = "夹逼" if abs(b["lam"] - a["lam"]) <= step + 1e-9 else "跨断链夹逼"
        if lam_eff < DEGEN_LAM:
            tag += "+退化(≈tini)"
        return tof, lam_eff, tag
    if rows:
        near = min(rows, key=lambda r: abs(r["E"] - Eref))
        if abs(near["E"] - Eref) <= NEAR_TOL:
            return near["tof"], near["lam"], ("最近根"
                    + ("+退化(≈tini)" if near["lam"] < DEGEN_LAM else ""))
    return None, None, "未达"


def main():
    faces, audit = [], {}
    apath = HERE / "convergence_audit.csv"
    if apath.exists():
        with open(apath, encoding="utf-8") as fh:
            rd = csv.reader(fh)
            next(rd, None)
            for r in rd:
                if len(r) > 12 and r[0].strip():
                    faces.append(r[0].strip())
                    audit[r[0].strip()] = (r[4], r[7], r[9], r[12])
    if not faces:
        faces = sorted({p.name.split("_")[2] for p in HERE.glob("continuation_full_*_scan*.csv")})
    print("面数: %d" % len(faces))

    header = ["face", "n_root", "lam_last_root", "E_last_root", "TOF_last_root",
              "true_verdict", "true_rel", "true_TOF"]
    for L in LAM_SLICES:
        header += ["A_tof@lam%.2f" % L, "A_E@lam%.2f" % L]
    for E in E_SLICES:
        header += ["B_tof@E%.3f" % E, "B_lam_eff", "B_flag"]
    out = HERE / "rank_table.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        cache = {f: load(f) for f in faces}
        for f in faces:
            rows, step = cache[f], step_of(cache[f])
            last = rows[-1] if rows else None
            v = audit.get(f, ("-", "-", "-", "-"))
            line = [f, len(rows),
                    "%.4f" % last["lam"] if last else "-",
                    "%.4f" % last["E"] if last else "-",
                    "%.4e" % last["tof"] if last else "-"] + list(v)
            for L in LAM_SLICES:
                tof, kind = at_lam(rows, L, step)
                E = next((r["E"] for r in rows if abs(r["lam"] - L) <= 0.5 * step + 1e-9), None)
                line += ["%.4e" % tof if tof else kind,
                         "%.4f" % E if E is not None else "-"]
            for E in E_SLICES:
                tof, lam_eff, flag = at_E(rows, E, step)
                line += ["%.4e" % tof if tof else flag,
                         "%.3f" % lam_eff if lam_eff is not None else "-"]
                if tof and lam_eff is not None:
                    line[-2:-1] = ["%.3f%s" % (lam_eff, "*" if "退化" in flag or "断链" in flag else "")]
                line += [flag]
            w.writerow(line)
            print("  %-5s root=%2d  lam*=%-6s  A(0.15)=%-10s  B(-0.050)=%-12s %s" % (
                f, len(rows), line[2], line[11],
                line[15], line[17]))

    print("\n写出:", out)
    print("* = lam_eff<%.2f 退化成 tini 值, 或夹逼对跨过断链格点 -> 不得用于排序" % DEGEN_LAM)
    print("口径A 只可比『同扰动强度』; 口径B 只可比『同 E(C6H12_s)』; 两者不可混排。")


if __name__ == "__main__":
    main()
