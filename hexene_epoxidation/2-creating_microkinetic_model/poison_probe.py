"""Self-poisoning A/B：抬升 C6H12OHaOHb_s 能量，看三池饱和吸引子是否退去。

不修改 energies_dft_multisite.txt、不改求解器；扰动走 rxn_parameters（即 DRC 坐标）。
用法：python poison_probe.py [surface] [species]
"""
import os
import sys
from pathlib import Path

from catmap import ReactionModel
from multisite_solver import install_multisite_occupancy
import mkm_job as _jobs
import convergence_audit as audit

LIFTS = (0.0, 0.2, 0.5, 1.0, 2.0)


def main(surface="tico", species="C6H12OHaOHb_s"):
    os.chdir(Path(__file__).resolve().parent)
    _jobs.remove_stale_cache()
    _jobs.install_relative_jacobian()
    model = ReactionModel(setup_file="alkene_epoxidation.mkm")
    model.log_file = "poison_probe.log"
    install_multisite_occupancy(model)
    model.run(descriptor_ranges=None, resolution=None)
    solver = model.solver
    solver.compile()

    names = list(model.adsorbate_names)
    idx = names.index(species)
    epox = model.gas_names.index("C6H12O_g")
    i = model.surface_names.index(surface)
    desc = [float(model.species_definitions[n]["formation_energy"][i])
            for n in model.descriptor_names]
    base = list(model.scaler.get_rxn_parameters(desc))
    solver._descriptors = list(desc)
    seeds = list(solver.get_initial_coverage(base))

    print("{}: lift on {} (rxn_parameter index {})".format(surface, species, idx))
    print("{:>5s} {:>11s} {:>12s} {:>9s} {:>10s} {:>10s} {:>5s} {:>13s}  {}".format(
        "lift", "theta_" + species[:6], "TOF_C6H12O", "raw/TOF", "flux_err",
        "rel_raw", "acc", "verdict", "stage"))
    for lift in LIFTS:
        params = [float(v) + lift if j == idx else v for j, v in enumerate(base)]
        best = None
        for guess in seeds:
            try:
                cov = solver.get_coverage(params, c0=list(guess))
                acc = True
            except Exception:
                cov = getattr(solver, "_multisite_rejected", None)
                acc = False
            if cov is None:
                continue
            try:
                rel, alge, cov, tofs, resid, verdict, stage = audit._evaluate(
                    solver, model, params, cov)
            except Exception:
                continue
            if best is None or rel < best[0]:
                best = (rel, cov, tofs, verdict, stage, acc)
        if best is None:
            print("{:>5.2f}  无候选".format(lift))
            continue
        rel, cov, tofs, verdict, stage, acc = best
        ref = max(abs(float(tofs[epox])), 1e-300)
        raw = max(abs(float(v)) for v in solver.raw_steady_state_function(cov))
        g = [float(t) for t in tofs]
        flux = max(abs(g[epox] - g[model.gas_names.index("H2O_g")]),
                   abs(g[epox] + g[model.gas_names.index("C6H12_g")]),
                   abs(g[epox] + g[model.gas_names.index("H2O2_g")])) / ref
        print("{:>5.2f} {:>11.4e} {:>12.4e} {:>9.2e} {:>10.2e} {:>10.2e} {:>5s} {:>13s}  {}".format(
            lift, float(cov[idx]), g[epox], raw / ref, flux, rel,
            "yes" if acc else "no", verdict, stage[:70]))


if __name__ == "__main__":
    argv = sys.argv[1:]
    main(argv[0] if argv else "tico", argv[1] if len(argv) > 1 else "C6H12OHaOHb_s")
