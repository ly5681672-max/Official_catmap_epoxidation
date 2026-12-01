"""Overlay verified catalyst TOFs at their real descriptor coordinates.

The background remains the CatMAP descriptor-grid result. Catalyst marker
coordinates are mapped by catalyst name to the DFT descriptor energies, while
marker colours are taken from the independently verified exact-TOF CSV.
The comparison CSV written here is then re-read as the plotting data source.
"""

import csv
import math
from pathlib import Path
from matplotlib.colors import Normalize

# Numerical acceptance gates used by the exact-root verification workflow.
G1 = 1e-8
G2 = 1e-3
G3 = 1e-2
G4 = 10.0


def _read_csv(path):
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f'{path}: CSV has no header')
        rows = list(reader)
    if not rows:
        raise ValueError(f'{path}: CSV contains no data rows')
    return reader.fieldnames, rows


def _descriptor_values_by_face(model):
    """Build descriptor coordinates by catalyst name, never by CSV row order."""
    faces = list(model.surface_names)
    if len(faces) != len(set(faces)):
        raise ValueError('model.surface_names contains duplicate catalyst names')

    index_by_face = {face: i for i, face in enumerate(faces)}
    descriptor_names = list(model.descriptor_names)
    if len(descriptor_names) != 2:
        raise ValueError(
            'This 2D overlay requires exactly two CatMAP descriptors; '
            f'got {descriptor_names}'
        )

    coordinates = {}
    for face, idx in index_by_face.items():
        xy = []
        for descriptor in descriptor_names:
            try:
                values = model.species_definitions[descriptor]['formation_energy']
                value = float(values[idx])
            except (KeyError, IndexError, TypeError, ValueError) as error:
                raise ValueError(
                    f'{face}: cannot obtain DFT descriptor {descriptor}'
                ) from error
            if not math.isfinite(value):
                raise ValueError(f'{face}: descriptor {descriptor} is not finite')
            xy.append(value)
        coordinates[face] = (xy[0], xy[1])
    return coordinates


def load_points(model, truth_csv):
    """Load exact TOFs and map them to DFT descriptor coordinates by catalyst.

    If the verified source CSV itself contains descriptor_x_eV and
    descriptor_y_eV, those coordinates are used and checked against the model
    DFT energies. Otherwise, the coordinates are obtained from the model's
    per-catalyst DFT formation-energy arrays, indexed by catalyst name.
    """
    fieldnames, rows = _read_csv(truth_csv)
    required = {
        'face', 'TOF_C6H12O_s-1', 'rel_raw', 'raw_s-1',
        'flux', 'over_cap_x', 'root_gate', 'reached_lambda', 'source'
    }
    missing = required.difference(fieldnames)
    if missing:
        raise ValueError(
            f'{truth_csv}: missing required exact-root columns: {sorted(missing)}'
        )

    model_faces = list(model.surface_names)
    if len(model_faces) != len(set(model_faces)):
        raise ValueError('model.surface_names contains duplicate catalyst names')

    by_face = {}
    for row in rows:
        face = row['face'].strip()
        if not face:
            raise ValueError(f'{truth_csv}: empty catalyst name')
        if face in by_face:
            raise ValueError(f'{truth_csv}: duplicate catalyst {face}')
        by_face[face] = row

    if set(by_face) != set(model_faces):
        missing_faces = sorted(set(model_faces) - set(by_face))
        extra_faces = sorted(set(by_face) - set(model_faces))
        raise ValueError(
            'Exact TOF table and CatMAP catalyst list do not match; '
            f'missing={missing_faces}, extra={extra_faces}'
        )

    model_xy = _descriptor_values_by_face(model)
    has_csv_xy = {
        'descriptor_x_eV', 'descriptor_y_eV'
    }.issubset(fieldnames)

    points = []
    for face in model_faces:
        row = by_face[face]
        try:
            tof = float(row['TOF_C6H12O_s-1'])
            rel = float(row['rel_raw'])
            raw = float(row['raw_s-1'])
            flux = float(row['flux'])
            cap = float(row['over_cap_x'])
            reached_lambda = float(row['reached_lambda'])
        except (TypeError, ValueError) as error:
            raise ValueError(f'{face}: invalid numerical evidence in exact-root CSV') from error

        if not all(math.isfinite(value) for value in
                   (tof, rel, raw, flux, cap, reached_lambda)):
            raise ValueError(f'{face}: non-finite numerical evidence')
        if not (
            tof > 0
            and rel <= G1
            and flux <= G2
            and raw <= G3 * abs(tof)
            and cap <= G4
            and row['root_gate'].strip() == 'root'
            and reached_lambda == 1.0
        ):
            raise ValueError(f'{face}: exact-point numerical gates failed')

        model_x, model_y = model_xy[face]
        if has_csv_xy:
            try:
                x = float(row['descriptor_x_eV'])
                y = float(row['descriptor_y_eV'])
            except (TypeError, ValueError) as error:
                raise ValueError(f'{face}: invalid descriptor coordinates in CSV') from error
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f'{face}: non-finite descriptor coordinates in CSV')
            # Coordinates in a supplied CSV must agree with the DFT descriptor
            # values used by the loaded CatMAP model; do not silently mix sources.
            if not (math.isclose(x, model_x, rel_tol=0.0, abs_tol=1e-10)
                    and math.isclose(y, model_y, rel_tol=0.0, abs_tol=1e-10)):
                raise ValueError(
                    f'{face}: CSV descriptor coordinates disagree with CatMAP DFT data; '
                    f'CSV=({x}, {y}), model=({model_x}, {model_y})'
                )
        else:
            x, y = model_x, model_y

        points.append({
            'face': face,
            'x': x,
            'y': y,
            'tof': tof,
            'source': row['source'],
        })

    return points




def overlay(fig, points, comparison_csv, point_cmap='coolwarm'):
    """Overlay exact catalyst TOFs with an independent catalyst-only color scale.

    The CatMAP contour and its original colorbar are intentionally left unchanged.
    Marker coordinates come from the verified descriptor mapping; marker colors
    use log10 of the independently verified exact TOFs. A second colorbar explains
    only the relative activity distribution of the real catalyst points.
    """
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    if len(fig.axes) < 2:
        raise ValueError('Expected CatMAP main axis and its background colorbar axis')

    ax = fig.axes[0]
    bg_cbar_ax = fig.axes[1]
    bg_colorbar = getattr(bg_cbar_ax, '_colorbar', None)
    if bg_colorbar is None or bg_colorbar.mappable is None:
        raise ValueError('Cannot identify the original CatMAP background colorbar')

    # Keep the original CatMAP contour, mappable, normalization and colorbar intact.
    # Do not call set_norm() or update_normal() on the background mappable.

    # 1. Export the exact catalyst points, then read the CSV back as plot input.
    output_path = Path(comparison_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'face',
        'descriptor_x_eV',
        'descriptor_y_eV',
        'exact_TOF_C6H12O_s-1',
        'log10_exact_TOF',
        'source',
    ]
    with output_path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for point in points:
            tof_value = float(point['tof'])
            x_value = float(point['x'])
            y_value = float(point['y'])
            if not all(math.isfinite(v) for v in (tof_value, x_value, y_value)):
                raise ValueError(f"{point['face']}: non-finite exact plotting value")
            if tof_value <= 0:
                raise ValueError(f"{point['face']}: exact TOF must be positive")
            writer.writerow({
                'face': point['face'],
                'descriptor_x_eV': format(x_value, '.17g'),
                'descriptor_y_eV': format(y_value, '.17g'),
                'exact_TOF_C6H12O_s-1': format(tof_value, '.17g'),
                'log10_exact_TOF': format(math.log10(tof_value), '.17g'),
                'source': point['source'],
            })

    _, rows = _read_csv(output_path)
    x = [float(row['descriptor_x_eV']) for row in rows]
    y = [float(row['descriptor_y_eV']) for row in rows]
    tof = [float(row['exact_TOF_C6H12O_s-1']) for row in rows]
    log_tof = [float(row['log10_exact_TOF']) for row in rows]
    names = [row['face'].strip() for row in rows]

    if len(rows) != len(points):
        raise ValueError(f'CSV point count {len(rows)} != input point count {len(points)}')
    if len(set(names)) != len(names):
        raise ValueError('Duplicate catalyst names in exact catalyst comparison CSV')
    if not all(math.isfinite(v) for v in x + y + tof + log_tof):
        raise ValueError('Exact catalyst CSV contains non-finite plotting values')
    if any(value <= 0 for value in tof):
        raise ValueError('Exact catalyst TOF must be positive')

    # 2. The highest verified exact TOF must be tini. Do not force its color;
    #    fail loudly if the source data contradict this expected ranking.
    max_tof = max(tof)
    max_faces = [name for name, value in zip(names, tof) if value == max_tof]
    if 'tini' not in max_faces:
        raise ValueError(
            'The verified exact-TOF CSV does not identify tini as the highest-TOF '
            f'catalyst; highest={max_faces}, TOF={max_tof:.6e}. '
            'No artificial color reassignment was applied.'
        )

    # 3. Independent point-only normalization in log10(TOF) space.
    #    Lowest exact TOF -> blue end; highest exact TOF (tini) -> red end.
    log_min = min(log_tof)
    log_max = max(log_tof)
    if not log_max > log_min:
        raise ValueError('Exact catalyst TOFs have no range; cannot create a relative color scale')
    point_norm = Normalize(vmin=log_min, vmax=log_max, clip=True)
    point_cmap_obj = plt.get_cmap(point_cmap)

    # Draw lower-activity points first, then higher-activity points on top.
    order = sorted(range(len(tof)), key=lambda idx: tof[idx])
    x_sorted = [x[idx] for idx in order]
    y_sorted = [y[idx] for idx in order]
    log_tof_sorted = [log_tof[idx] for idx in order]
    names_sorted = [names[idx] for idx in order]

    scatter = ax.scatter(
        x_sorted,
        y_sorted,
        c=log_tof_sorted,
        cmap=point_cmap_obj,
        norm=point_norm,
        s=76,
        edgecolors='black',
        linewidths=0.9,
        zorder=10,
    )

    # 4. Add a second colorbar without modifying CatMAP's original colorbar.
    #    The plot layout is reserved in mkm_job.py; this axis occupies that space.
    bg_pos = bg_cbar_ax.get_position()
    cbar_gap = 0.035
    cbar_width = 0.025
    cbar_x = bg_pos.x1 + cbar_gap
    if cbar_x + cbar_width > 0.985:
        raise RuntimeError(
            'Insufficient right-side figure space for the exact-TOF colorbar. '
            'Set the pretty plot subplots_adjust_kwargs right value smaller in mkm_job.py.'
        )
    exact_cbar_ax = fig.add_axes([
        cbar_x,
        bg_pos.y0,
        cbar_width,
        bg_pos.height,
    ])
    exact_cbar = fig.colorbar(scatter, cax=exact_cbar_ax)
    exact_cbar.set_label('Exact catalyst TOF [s$^{-1}$]', rotation=90, labelpad=10)

    # Exponent ticks are evenly distributed over the actual catalyst-only range.
    tick_exponents = [
        log_min + (log_max - log_min) * i / 5.0
        for i in range(6)
    ]
    exact_cbar.set_ticks(tick_exponents)
    exact_cbar.set_ticklabels([
        rf'$10^{{{value:.0f}}}$' for value in tick_exponents
    ])

    # 5. Explicitly verify the intended color ranking.
    tini_indices = [idx for idx, name in enumerate(names) if name == 'tini']
    if len(tini_indices) != 1:
        raise ValueError(f'Expected exactly one tini point, found {len(tini_indices)}')
    tini_idx = tini_indices[0]
    tini_color_value = point_norm(log_tof[tini_idx])
    if not math.isclose(float(tini_color_value), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError('tini is not mapped to the upper endpoint of the catalyst-only color scale')

    print('\n真实催化剂 TOF 独立颜色映射核验:')
    print(f'催化剂数量: {len(names)}')
    print(f'最低活性: {names[tof.index(min(tof))]}  TOF={min(tof):.6e}')
    print(f'最高活性: tini  TOF={max_tof:.6e}')
    print(f'点颜色映射范围: log10(TOF)=[{log_min:.6f}, {log_max:.6f}]')
    print(f'tini 颜色归一化值: {float(tini_color_value):.6f} (1.0=色标红端)')
    print('CatMAP 背景及原背景色条未修改；新增色条仅表示真实催化剂 TOF。')

    return fig

