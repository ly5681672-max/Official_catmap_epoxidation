"""Single-surface diagnostic: coverages, pool loadings, per-row residual, accept path."""
import os
import sys
from pathlib import Path

import numpy as np

catmap_source = Path(__file__).resolve().parents[2] / "catmap_official_source"
sys.path.insert(0, str(catmap_source))

from catmap import ReactionModel
from multisite_solver import install_multisite_occupancy
import mkm_job as _jobs
import convergence_audit as audit


def main(surface):
    base = Path(__file__).resolve().parent
    os.chdir(base)
    _jobs.remove_stale_cache()
    _jobs.install_relative_jacobian()
    model = ReactionModel(setup_file="alkene_epoxidation.mkm")
    model.log_file = "dump_point.log"
    install_multisite_occupancy(model)
    model.run(descriptor_ranges=None, resolution=None)
    solver = model.solver
    solver.compile()

    names = list(model.adsorbate_names)
    occ = solver._multisite_occupancy
    index = model.surface_names.index(surface)
    desc = [float(model.species_definitions[n]["formation_energy"][index])
            for n in model.descriptor_names]
    rxn = model.scaler.get_rxn_parameters(desc)
    solver._descriptors = list(desc)

    # (1) 不变式/锚点注册表：空字典就意味着投影里没有不变式可对齐
    print("configured constraints =", model.multisite_invariant_constraints)
    print("_multisite_algebraic_rows =", dict(getattr(solver, "_multisite_algebraic_rows", {})))
    print("_multisite_pool_rows =",
          {s: r for s, (r, _c) in getattr(solver, "_multisite_pool_rows", {}).items()})
    print("internally_constrain_coverages =",
          getattr(model, "internally_constrain_coverages", None))
    print("gates on solver: rel={} alge={} precond_floor={}".format(
        getattr(solver, "multisite_accept_rel", None),
        getattr(solver, "multisite_accept_alge", None),
        getattr(solver, "multisite_precondition_floor", None)))

    # (2) 直接走一次求解，看异常出自哪条分支、有没有交出候选
    seed = list(solver.get_initial_coverage(rxn))
    for tag, guess in (("cold_seed", seed),
                       ("projected_seed", list(solver.constrain_coverages(seed)))):
        try:
            solver.get_coverage(rxn, c0=list(guess))
            print("{:>16s} -> ACCEPTED".format(tag))
        except Exception as err:
            rej = getattr(solver, "_multisite_rejected", None)
            print("{:>16s} -> {} {} | candidate handed out: {}".format(
                tag, type(err).__name__, str(err)[:80], "YES" if rej else "NO"))

    # (3) 审计给出的 best 候选，逐物种 + 逐池展开
    seeds = {"boltzmann": [list(g) for g in solver.get_initial_coverage(rxn)]} \
        if isinstance(solver.get_initial_coverage(rxn), np.ndarray) else \
        {"boltzmann": [seed]}
    cov, strategy, verdict, stage, tofs, resid, rel, alge = audit.solve_surface(
        model, solver, desc, seeds)
    if not cov:
        print("no candidate:", stage)
        return
    raw_cov = [float(c) for c in cov]
    proj = [float(c) for c in solver.constrain_coverages(cov)]
    rows = list(solver.steady_state_function(cov))
    raw = list(solver.raw_steady_state_function(cov))

    ks = [abs(float(k)) for k in list(solver._kf) + list(solver._kr)]
    print("max|k|={:.3e} min|k|={:.3e}  <- rel 就是除以这个 max|k|".format(max(ks), min(ks)))
    print("{:>3s} {:<26s} {:>12s} {:>12s} {:>12s} {:<14s}".format(
        "i", "species", "theta_best", "theta_proj", "|f|_prec", "footprint"))
    for i, name in enumerate(names):
        print("{:>3d} {:<26s} {:>12.4e} {:>12.4e} {:>12.4e} {:<14s}".format(
            i, name, raw_cov[i], proj[i], abs(float(rows[i])), str(occ[name])))

    print("pool loadings (best -> projected):")
    for site, total in solver._multisite_site_totals.items():
        load = sum(raw_cov[i] * occ[a].count(site) for i, a in enumerate(names))
        load_p = sum(proj[i] * occ[a].count(site) for i, a in enumerate(names))
        print("   {:>3s} total={} loading={:.10g} -> {:.10g}".format(
            site, total, load, load_p))

    print("gas TOFs:")
    for i, gas in enumerate(model.gas_names):
        print("   {:<12s} {:+.6e}".format(gas, float(tofs[i])))
    print("top raw |f| [s^-1]:")
    for i in np.argsort([-abs(float(v)) for v in raw])[:6]:
        print("   row {:>3d} {:<26s} raw={:+.4e} theta={:.4e}".format(
            i, names[i], float(raw[i]), raw_cov[i]))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("surface", nargs="?", default="tico")
    main(ap.parse_args().surface)
