"""Calculate a DRC grid from the latest archived mkm_job.py model snapshot."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CATMAP_SOURCE = HERE.parents[1] / 'catmap_official_source'
if not (CATMAP_SOURCE / 'catmap' / '__init__.py').is_file():
    raise FileNotFoundError(CATMAP_SOURCE)
sys.path.insert(0, str(CATMAP_SOURCE))

from catmap import ReactionModel, analyze
from multisite_solver import install_multisite_occupancy
from mkm_job import install_relative_jacobian, multisite_rate_control


def main():
    runs = HERE / 'runs'
    snapshots = sorted(runs.glob('run_*/alkene_epoxidation.log'),
                       key=lambda p: p.parent.stat().st_mtime, reverse=True)
    if not snapshots:
        raise FileNotFoundError('No archived model log found; run mkm_job.py first.')
    snapshot = snapshots[0].parent
    log_file = snapshot / 'alkene_epoxidation.log'
    data_file = snapshot / 'data.pkl'
    if not data_file.is_file():
        raise FileNotFoundError(f'Archived CatMAP data is missing: {data_file}')

    model = ReactionModel(setup_file=str(log_file))
    install_multisite_occupancy(model)
    install_relative_jacobian()
    model.solver.compile()

    if not getattr(model, 'coverage_map', None):
        raise RuntimeError('Archived model contains no coverage_map.')
    resolution = model.resolution
    if hasattr(resolution, '__len__'):
        nx, ny = int(resolution[0]), int(resolution[1])
    else:
        nx = ny = int(resolution)
    xs = np.linspace(model.descriptor_ranges[0][0], model.descriptor_ranges[0][1], nx)
    ys = np.linspace(model.descriptor_ranges[1][0], model.descriptor_ranges[1][1], ny)
    coverage_by_point = {
        tuple(round(float(v), 12) for v in point): list(cvg)
        for point, cvg in model.coverage_map
    }
    result = []
    failed = 0
    total = nx * ny
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            desc = [x, y]
            key = tuple(round(float(v), 12) for v in desc)
            ncols = len(model.adsorbate_names) + len(model.transition_state_names)
            if key not in coverage_by_point:
                rc = [[float('nan')] * ncols for _ in model.gas_names]
                failed += 1
            else:
                params = model.scaler.get_rxn_parameters(desc)
                model.solver._descriptors = desc
                model.solver._rxn_parameters = params
                model.solver._coverage = coverage_by_point[key]
                try:
                    rc = multisite_rate_control(model.solver, params, model.max_initial_guesses)
                except Exception as exc:
                    print(f'DRC point failed {desc}: {exc}')
                    rc = [[float('nan')] * ncols for _ in model.gas_names]
                    failed += 1
            result.append([desc, rc])
            if (i * ny + j + 1) % 25 == 0:
                print(f'DRC progress: {i * ny + j + 1}/{total}')

    model.rate_control_map = result
    model.output_labels['rate_control'] = [model.gas_names, model.parameter_names]
    output_dir = HERE / ('descriptor_' + '_'.join(n.removesuffix('_s') for n in model.descriptor_names))
    output_dir.mkdir(parents=True, exist_ok=True)
    mm = analyze.MatrixMap(model)
    mm.plot_variable = 'rate_control'
    mm.log_scale = False
    mm.min, mm.max = -2, 2
    mm.unique_only = False
    mm.descriptor_labels = [f'{n.removesuffix("_s")} reactivity [eV]' for n in model.descriptor_names]
    mm.subplots_adjust_kwargs = {'left': 0.2, 'right': 0.8, 'bottom': 0.15}
    mm.plot(save=str(output_dir / 'rate_control.pdf'))
    print(f'DRC completed: {len(result)} points; failed {failed}; output {output_dir / "rate_control.pdf"}')


if __name__ == '__main__':
    main()
