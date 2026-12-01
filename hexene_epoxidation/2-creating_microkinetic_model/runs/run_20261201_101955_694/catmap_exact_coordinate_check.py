# -*- coding: utf-8 -*-
"""Compare verified catalyst TOFs with CatMAP single-point solves at exact descriptors.

This is a diagnostic only. It does not alter energies, reaction expressions,
solver tolerances, descriptor coordinates, or the verified exact TOF values.

The single-point solve is seeded from the nearest already-converged CatMAP grid
coverage. Because the supplied exact-TOF CSV does not contain the independent
root's coverage vector, equality of root branches cannot be certified here.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import mpmath as mp


def _read_exact_points(csv_path: Path) -> list[dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"face", "descriptor_x_eV", "descriptor_y_eV"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path}: missing columns {sorted(missing)}")
        tof_col = (
            "exact_TOF_C6H12O_s-1"
            if "exact_TOF_C6H12O_s-1" in (reader.fieldnames or [])
            else "TOF_C6H12O_s-1"
        )
        if tof_col not in (reader.fieldnames or []):
            raise ValueError(
                f"{csv_path}: expected exact_TOF_C6H12O_s-1 or TOF_C6H12O_s-1"
            )
        rows = []
        for row in reader:
            face = row["face"].strip()
            x = float(row["descriptor_x_eV"])
            y = float(row["descriptor_y_eV"])
            exact_tof = float(row[tof_col])
            if not face or not all(math.isfinite(v) for v in (x, y, exact_tof)):
                raise ValueError(f"Invalid row in {csv_path}: {row}")
            if exact_tof <= 0:
                raise ValueError(f"{face}: exact TOF must be positive")
            rows.append({
                "face": face,
                "x": x,
                "y": y,
                "exact_tof": exact_tof,
                "source": row.get("source", ""),
            })
    if not rows:
        raise ValueError(f"{csv_path}: no catalyst rows")
    names = [r["face"] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError(f"{csv_path}: duplicate catalyst names")
    return rows


def _model_descriptor_xy_by_face(model) -> dict[str, tuple[float, float]]:
    if len(model.descriptor_names) != 2:
        raise ValueError(f"Expected 2 descriptors, got {model.descriptor_names}")
    result = {}
    for i, face in enumerate(model.surface_names):
        vals = []
        for descriptor in model.descriptor_names:
            vals.append(float(model.species_definitions[descriptor]["formation_energy"][i]))
        result[face] = (vals[0], vals[1])
    return result


def _nearest_grid_seed(model, x: float, y: float):
    """Return nearest converged coverage_map point using range-normalized distance."""
    coverage_map = getattr(model, "coverage_map", None)
    if not coverage_map:
        raise RuntimeError("model.coverage_map is empty; run model.run() first")

    ranges = model.descriptor_ranges
    span_x = float(ranges[0][1]) - float(ranges[0][0])
    span_y = float(ranges[1][1]) - float(ranges[1][0])
    if span_x <= 0 or span_y <= 0:
        raise ValueError(f"Invalid descriptor ranges: {ranges}")

    best = None
    for grid_xy, coverages in coverage_map:
        gx, gy = float(grid_xy[0]), float(grid_xy[1])
        distance = math.sqrt(((gx - x) / span_x) ** 2 + ((gy - y) / span_y) ** 2)
        if best is None or distance < best[0]:
            best = (distance, gx, gy, list(coverages))
    return best


def _mp_string(value, digits=18) -> str:
    try:
        return mp.nstr(value, digits)
    except Exception:
        return str(value)


def run_exact_coordinate_check(model, exact_points_csv: Path, output_dir: Path) -> tuple[Path, Path]:
    """Solve CatMAP at the exact descriptor coordinates using nearest grid coverages.

    Primary outputs:
      - TOF_exact_vs_catmap_same_coordinate.csv
      - catmap_exact_coordinate_coverages.csv

    The CatMAP root is a new single-point solve initialized from the nearest
    converged grid coverage. Root-branch identity vs. the independent exact root
    remains UNVERIFIED unless the latter's coverage vector is also supplied.
    """
    exact_points_csv = Path(exact_points_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    points = _read_exact_points(exact_points_csv)
    model_xy = _model_descriptor_xy_by_face(model)
    model_faces = set(model.surface_names)
    csv_faces = {p["face"] for p in points}
    if csv_faces != model_faces:
        raise ValueError(
            "Catalyst list mismatch: "
            f"missing={sorted(model_faces-csv_faces)}, extra={sorted(csv_faces-model_faces)}"
        )

    gas_name = "C6H12O_g"
    if gas_name not in model.gas_names:
        raise ValueError(f"{gas_name} is not in model.gas_names={model.gas_names}")
    gas_idx = list(model.gas_names).index(gas_name)

    solver = model.solver
    solver.compile()

    comparison_path = output_dir / "TOF_exact_vs_catmap_same_coordinate.csv"
    coverage_path = output_dir / "catmap_exact_coordinate_coverages.csv"

    comparison_fields = [
        "face", "descriptor_x_eV", "descriptor_y_eV",
        "exact_TOF_C6H12O_s-1", "catmap_TOF_signed_C6H12O_s-1",
        "catmap_production_rate_C6H12O_s-1", "delta_log10_exact_minus_catmap",
        "ratio_exact_over_catmap", "nearest_grid_x_eV", "nearest_grid_y_eV",
        "nearest_grid_seed_distance_normalized", "steady_state_residual_inf",
        "solver_tolerance", "numeric_converged", "root_branch_status", "exact_source",
    ]
    coverage_fields = ["face", "descriptor_x_eV", "descriptor_y_eV", "nearest_grid_x_eV", "nearest_grid_y_eV"] + list(model.adsorbate_names)

    comparison_rows = []
    coverage_rows = []

    for n, point in enumerate(points, start=1):
        face = point["face"]
        x, y = point["x"], point["y"]
        mx, my = model_xy[face]
        if not (math.isclose(x, mx, rel_tol=0.0, abs_tol=1e-10)
                and math.isclose(y, my, rel_tol=0.0, abs_tol=1e-10)):
            raise ValueError(
                f"{face}: CSV descriptor ({x}, {y}) differs from model DFT descriptor ({mx}, {my})"
            )

        distance, gx, gy, seed_coverage = _nearest_grid_seed(model, x, y)
        descriptors = [x, y]
        rxn_parameters = model.scaler.get_rxn_parameters(descriptors)

        # Explicitly bind solver state to this exact descriptor point.
        solver._descriptors = descriptors
        solver._rxn_parameters = rxn_parameters

        # Solve at the exact coordinates, seeded by the nearest converged grid root.
        coverage = list(solver.get_coverage(rxn_parameters, c0=seed_coverage))
        solver._descriptors = descriptors
        solver._rxn_parameters = rxn_parameters
        solver._coverage = list(coverage)

        # Evaluate rates from this solved coverage without solving a second time.
        reaction_rates = solver.get_rate(
            rxn_parameters,
            coverages=list(coverage),
            verify_coverages=False,
        )
        tof_vector = solver.get_turnover_frequency(
            rxn_parameters,
            rates=reaction_rates,
            verify_coverages=False,
        )
        signed_tof = tof_vector[gas_idx]
        production_rate = max(signed_tof, 0)

        # Re-evaluate the steady-state residual at the returned coverage.
        solver._descriptors = descriptors
        solver._rxn_parameters = rxn_parameters
        solver._coverage = list(coverage)
        solver.get_rate_constants(rxn_parameters, coverage)
        residual_vector = solver.steady_state_function(coverage)
        residual_inf = max(abs(v) for v in residual_vector) if residual_vector else mp.mpf("0")
        tolerance = getattr(solver, "tolerance", None)
        converged = tolerance is not None and residual_inf <= tolerance

        exact_tof = point["exact_tof"]
        catmap_float = float(production_rate)
        if catmap_float > 0:
            delta = math.log10(exact_tof) - math.log10(catmap_float)
            ratio = 10.0 ** delta if -300 < delta < 300 else ("inf" if delta >= 300 else "0")
            delta_text = f"{delta:.12g}"
            ratio_text = str(ratio)
        else:
            delta_text = ""
            ratio_text = ""

        comparison_rows.append({
            "face": face,
            "descriptor_x_eV": f"{x:.17g}",
            "descriptor_y_eV": f"{y:.17g}",
            "exact_TOF_C6H12O_s-1": f"{exact_tof:.17g}",
            "catmap_TOF_signed_C6H12O_s-1": _mp_string(signed_tof),
            "catmap_production_rate_C6H12O_s-1": _mp_string(production_rate),
            "delta_log10_exact_minus_catmap": delta_text,
            "ratio_exact_over_catmap": ratio_text,
            "nearest_grid_x_eV": f"{gx:.17g}",
            "nearest_grid_y_eV": f"{gy:.17g}",
            "nearest_grid_seed_distance_normalized": f"{distance:.12g}",
            "steady_state_residual_inf": _mp_string(residual_inf),
            "solver_tolerance": _mp_string(tolerance) if tolerance is not None else "",
            "numeric_converged": str(bool(converged)),
            "root_branch_status": "UNVERIFIED: independent exact-root coverage vector not supplied",
            "exact_source": point["source"],
        })

        cov_row = {
            "face": face,
            "descriptor_x_eV": f"{x:.17g}",
            "descriptor_y_eV": f"{y:.17g}",
            "nearest_grid_x_eV": f"{gx:.17g}",
            "nearest_grid_y_eV": f"{gy:.17g}",
        }
        cov_row.update({name: _mp_string(value) for name, value in zip(model.adsorbate_names, coverage)})
        coverage_rows.append(cov_row)

        print(
            f"[{n:02d}/{len(points)}] {face}: exact={exact_tof:.4e}, "
            f"CatMAP@exactXY={catmap_float:.4e}, residual={_mp_string(residual_inf, 8)}, "
            f"converged={bool(converged)}"
        )

    with comparison_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=comparison_fields)
        writer.writeheader()
        writer.writerows(comparison_rows)

    with coverage_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=coverage_fields)
        writer.writeheader()
        writer.writerows(coverage_rows)

    print("\n同坐标 CatMAP 单点对照完成。")
    print(f"速率对照表: {comparison_path}")
    print(f"CatMAP 单点覆盖度: {coverage_path}")
    print("注意：这些覆盖度是 CatMAP 最近网格初值求得的根；未与独立核验根覆盖度比较，不能宣称根分支已匹配。")
    return comparison_path, coverage_path
