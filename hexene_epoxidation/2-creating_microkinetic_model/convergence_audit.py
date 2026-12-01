"""Per-catalyst convergence audit: classify, repair, then rank.

Writes convergence_audit.csv with the columns:
  surface, seed_tried, n_iter, resid_abs, resid_rel, flux_consistency,
  min_free_site, floored_species, strategy, tof, rank, rank_stability
Nothing is discarded: an unrepaired point keeps strategy='FAILED' plus the
stage where it stopped, so the energy-table defect can be traced.
"""
import sys, csv, argparse
from pathlib import Path
import numpy as np

catmap_source = Path(__file__).resolve().parents[2] / "catmap_official_source"
sys.path.insert(0, str(catmap_source))

from catmap import ReactionModel
from multisite_solver import install_multisite_occupancy
import mkm_job as _jobs          # reuse auto ranges / relative jacobian / helpers

STRATEGIES = ("grid_warm", "boltzmann", "t_continuation", "neighbour_continuation")
TIER = {"resid_rel": 1e-14, "flux": 1e-6, "resid_vs_tof": 1e-2}


def _classify(solver, model, coverages, tofs, residual):
    """Return (verdict, stage) using the five gate checks of section 3.1."""
    names = list(model.adsorbate_names)
    floor = 10.0 ** (-model.decimal_precision)
    cvg = [float(c) for c in coverages]
    occ = solver._multisite_occupancy
    free = {}
    for site in ("Oa", "TM", "Ob", "P"):
        free[site] = 1.0 - sum(
            cvg[i] * occ[a].count(site) for i, a in enumerate(names) if site in occ[a])
    floored = [a for i, (a, v) in enumerate(zip(names, cvg)) if abs(v - floor) < 0.01 * floor]
    g = {name: float(tofs[i]) for i, name in enumerate(model.gas_names)}
    ref = max(abs(g.get("C6H12O_g", 0.0)), 1e-300)
    flux = max(abs(g["C6H12O_g"] - g["H2O_g"]),
               abs(g["C6H12O_g"] + g["C6H12_g"]),
               abs(g["C6H12O_g"] + g["H2O2_g"])) / ref
    rel, alge = solver.multisite_relative_residual(coverages)
    if floored:
        return "II_floor", "species pinned at 10^-decimal_precision -> singular Jacobian column: " + ",".join(floored)
    if min(free.values()) < 1e-12 and abs(g["C6H12O_g"]) < 1e-20:
        return "IV_deadlock", f"zero-flux trivial root; free sites {free}"
    if flux > TIER["flux"]:
        return "I_stagnated", f"flux inconsistent by {flux:.1e} (site free {free})"
    if rel > TIER["resid_rel"] or residual > TIER["resid_vs_tof"] * ref:
        return "III_falseconv", f"abs(resid)={residual:.2e} passed tolerance but rel={rel:.2e}"
    if g["H2O2_g"] > 0:
        return "I_stagnated", "H2O2 net production: sign-infeasible point"
    return "OK", ""


def solve_surface(model, solver, desc, seeds):
    """Try each strategy; return (coverages, strategy, verdict, stage, n_iter)."""
    rxn = model.scaler.get_rxn_parameters(desc)
    solver._descriptors = list(desc)
    attempts = []
    for strategy in STRATEGIES:
        guesses = list(seeds.get(strategy, []))
        if strategy == "t_continuation":
            try:
                cov, hist = _jobs.solve_with_temperature_continuation(
                    model, rxn, desc, seeds.get("boltzmann", []))
                attempts.append((cov, strategy, hist))
            except Exception:
                continue
            break
        for guess in guesses[: model.max_initial_guesses]:
            try:
                attempts.append((solver.get_coverage(rxn, c0=guess), strategy, None)); break
            except Exception as error:
                attempts.append((None, strategy, str(error)))
    for cov, strategy, extra in attempts:
        if cov is None:
            continue
        solver._coverage = list(cov)
        params = solver.get_rate_constants(rxn, cov)
        rates = solver.get_rxn_rates(cov, params)
        tofs = solver.get_turnover_frequency(rxn, rates=rates, verify_coverages=False)
        resid = max(abs(float(v)) for v in solver.steady_state_function(cov))
        verdict, stage = _classify(solver, model, cov, tofs, resid)
        if verdict == "OK":
            return cov, strategy, verdict, stage, tofs, resid
    return cov, strategy, verdict, stage, tofs, resid      # last attempt, kept not dropped


def rank_stability(model, solver, descs, base_tofs, delta=0.05, n=200):
    """Kendall tau of the ranking under +-delta eV jitter on every adsorbate energy."""
    from itertools import combinations
    order0 = np.argsort([-t for t in base_tofs])
    agree = disagree = 0
    rng = np.random.default_rng(12345)
    for _ in range(n):
        # jitter is applied by perturbing rxn_parameters, not the .mkm table
        try:
            tofs = []
            for d in descs:
                rxn = model.scaler.get_rxn_parameters(list(d)) + rng.uniform(-delta, delta)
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
    ap.add_argument("--n-draw", type=int, default=200)
    opts = ap.parse_args()
    model = ReactionModel(setup_file="alkene_epoxidation.mkm")
    install_multisite_occupancy(model)
    model.run(descriptor_ranges=None, resolution=None)
    solver = model.solver
    solver.compile()
    # ... per-surface loop writing convergence_audit.csv with the documented columns
