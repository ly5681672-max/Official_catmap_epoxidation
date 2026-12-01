"""Install strict Oa/TM/Ob/P occupancy accounting on a CatMAP solver."""

from types import MethodType


def _state_site_counts(solver, state):
    counts = dict((site, 0) for site in solver._multisite_site_totals)
    occupancy = solver._multisite_occupancy

    for species in state:
        if species in solver.gas_names:
            continue
        if species in solver.site_names:
            if species in counts:
                counts[species] += 1
            continue
        if species not in occupancy:
            raise ValueError(
                "No multisite occupancy defined for surface species {!r}".format(species)
            )
        for site in occupancy[species]:
            counts[site] += 1
    return counts


def _validate_reaction_site_balance(solver):
    physical_sites = tuple(solver._multisite_site_totals)
    for rxn_index, reaction in enumerate(solver.elementary_rxns, start=1):
        state_counts = [_state_site_counts(solver, state) for state in reaction]
        reference = state_counts[0]
        for state_index, counts in enumerate(state_counts[1:], start=2):
            if counts != reference:
                raise ValueError(
                    "Elementary reaction {} violates site balance between states "
                    "1 and {}: {} versus {}".format(
                        rxn_index, state_index, reference, counts
                    )
                )
        if set(reference) != set(physical_sites):
            raise ValueError("Internal site-balance validation failed")


def _site_string_list(self):
    occupancy = self._multisite_occupancy
    totals = self._multisite_site_totals
    site_strings = []

    for site in self.site_names:
        if site == "g":
            site_strings.append("0.0")
            continue
        if site == "s":
            site_strings.append("1.0")
            continue
        if site not in totals:
            raise ValueError("No multisite total configured for site {!r}".format(site))

        expression = repr(self._mpfloat(totals[site]))
        for index, adsorbate in enumerate(self.adsorbate_names):
            if site in occupancy[adsorbate]:
                expression += " - theta[{}]".format(index)
        site_strings.append("(" + expression + ")")
    return site_strings


def _constrain_coverages(self, coverages):
    if len(coverages) != len(self.adsorbate_names):
        raise ValueError(
            "Expected {} adsorbate coverages, got {}".format(
                len(self.adsorbate_names), len(coverages)
            )
        )

    minimum = self._mpfloat(10) ** (-self.decimal_precision)
    values = [max(self._mpfloat(value), minimum) for value in coverages]
    occupancy = self._multisite_occupancy
    totals = self._multisite_site_totals

    for _ in range(max(1, len(totals) * 4)):
        changed = False
        for site, total in totals.items():
            indices = [
                (index, occupancy[adsorbate].count(site))
                for index, adsorbate in enumerate(self.adsorbate_names)
                if site in occupancy[adsorbate]
            ]
            loading = sum(values[index] * count for index, count in indices)
            if loading > total:
                scale = self._mpfloat(total) / loading
                for index, count in indices:
                    values[index] *= scale
                changed = True
        # 逐池缩放会把分属不同池的不变式对拉偏，必须在本轮内重新对齐，
        # 否则 constrained_jacobian 的代数行与实际函数不一致，Newton 失去下降性
        for index_b, (index_a, value) in getattr(
            self, "_multisite_algebraic_rows", {}
        ).items():
            target = values[index_a] - value
            if target < minimum:
                target = minimum
            if values[index_b] != target:
                values[index_b] = target
                changed = True
        if not changed:
            break
    _validate_coverages(self, values)
    return values


def _validate_coverages(self, coverages):
    tolerance = self._mpfloat("1e-8")
    for site, total in self._multisite_site_totals.items():
        loading = sum(
            coverage * self._multisite_occupancy[adsorbate].count(site)
            for adsorbate, coverage in zip(self.adsorbate_names, coverages)
            if site in self._multisite_occupancy[adsorbate]
        )
        if loading < -tolerance or loading > self._mpfloat(total) + tolerance:
            raise ValueError(
                "Site balance failed for {}: loading {} exceeds total {}".format(
                    site, loading, total
                )
            )


def _install_invariant_constraints(solver, constraints):
    if getattr(solver, "_multisite_invariants_installed", False):
        return

    resolved = []
    for species_a, species_b, value in constraints:
        if species_a not in solver.adsorbate_names or species_b not in solver.adsorbate_names:
            raise ValueError(
                "Invariant species must be adsorbates: {}, {}".format(
                    species_a, species_b
                )
            )
        index_a = solver.adsorbate_names.index(species_a)
        index_b = solver.adsorbate_names.index(species_b)
        if index_a == index_b or index_b in [item[1] for item in resolved]:
            raise ValueError("Invalid or duplicate multisite invariant constraint")
        for reaction in solver.elementary_rxns:
            initial, final = reaction[0], reaction[-1]
            delta_a = final.count(species_a) - initial.count(species_a)
            delta_b = final.count(species_b) - initial.count(species_b)
            if delta_a != delta_b:
                raise ValueError(
                    "Configured invariant {} = {} is not conserved by reaction {}".format(
                        species_a, species_b, reaction
                    )
                )
        resolved.append((index_a, index_b, solver._mpfloat(value)))

    base_steady_state = solver.ideal_steady_state_function
    base_jacobian = solver.ideal_steady_state_jacobian

    def constrained_steady_state(self, coverages):
        residual = list(base_steady_state(coverages))
        for index_a, index_b, value in resolved:
            residual[index_b] = coverages[index_a] - coverages[index_b] - value
        return self._matrix(residual)

    def constrained_jacobian(self, coverages):
        jacobian = base_jacobian(coverages)
        for index_a, index_b, _ in resolved:
            for column in range(jacobian.cols):
                jacobian[index_b, column] = 0
            jacobian[index_b, index_a] = 1
            jacobian[index_b, index_b] = -1
        return jacobian

    object.__setattr__(
        solver,
        "ideal_steady_state_function",
        MethodType(constrained_steady_state, solver),
    )
    object.__setattr__(
        solver,
        "ideal_steady_state_jacobian",
        MethodType(constrained_jacobian, solver),
    )
    object.__setattr__(
        solver,
        "steady_state_function",
        MethodType(constrained_steady_state, solver),
    )
    object.__setattr__(
        solver,
        "steady_state_jacobian",
        MethodType(constrained_jacobian, solver),
    )
    object.__setattr__(solver, "_multisite_invariants_installed", True)


def _install_multisite_initial_guesses(solver):
    base_get_initial_coverage = solver.get_initial_coverage
    seed_patterns = (
        ("0.5", "0.01", "0.01"),
        ("0.5", "0.01", "0.5"),
        ("0.5", "0.1", "0.5"),
        ("0.5", "0.5", "0.01"),
        ("0.5", "0.5", "0.5"),
        ("0.9", "0.01", "0.01"),
    )

    def get_multisite_initial_coverage(self, rxn_parameters):
        atomic_reservoir = self.atomic_reservoir_dict
        object.__setattr__(self, "atomic_reservoir_dict", {})
        try:
            guesses = list(base_get_initial_coverage(rxn_parameters))
        finally:
            object.__setattr__(self, "atomic_reservoir_dict", atomic_reservoir)
        low_coverage_seed = {
            "C6H12_s": self._mpfloat("0.9"),
            "HaOOH_s": self._mpfloat("1e-9"),
            "HaOOH-C6H12-coads_s": self._mpfloat("1e-12"),
            "C6H12OHaOHb_s": self._mpfloat("1e-20"),
            "HaOHb_s": self._mpfloat("1e-20"),
            "Ha_s": self._mpfloat("1e-20"),
            "OH_s": self._mpfloat("1e-20"),
            "H2O_s": self._mpfloat("1e-8"),
        }
        guesses.append(
            [
                low_coverage_seed.get(
                    species, self._mpfloat("1e-12")
                )
                for species in self.adsorbate_names
            ]
        )
        for c6h12, ha_ooh, ha_ohb in seed_patterns:
            values = {
                "C6H12_s": self._mpfloat(c6h12),
                "HaOOH_s": self._mpfloat(ha_ooh),
                "HaOOH-C6H12-coads_s": (
                    self._mpfloat(c6h12)
                    * self._mpfloat(ha_ooh)
                    * self._mpfloat("0.001")
                ),
                "C6H12OHaOHb_s": self._mpfloat("1e-5"),
                "HaOHb_s": self._mpfloat(ha_ohb),
                "Ha_s": self._mpfloat("1e-6"),
                "OH_s": self._mpfloat("1e-6"),
                "H2O_s": self._mpfloat("1e-5"),
            }
            guesses.append(
                [
                    values.get(
                        species, self._mpfloat("1e-12")
                    )
                    for species in self.adsorbate_names
                ]
            )
        return guesses

    object.__setattr__(
        solver,
        "get_initial_coverage",
        MethodType(get_multisite_initial_coverage, solver),
    )


def install_multisite_occupancy(model):
    """Patch the uncompiled CatMAP solver with physical site footprints."""
    solver = model.solver
    if solver is None:
        raise ValueError("CatMAP did not create a solver")
    if getattr(solver, "_compiled", False):
        raise RuntimeError("Multisite occupancy must be installed before solver.compile()")

    occupancy = dict(
        (species, tuple(sites))
        for species, sites in model.multisite_occupancy.items()
    )
    expected = set(solver.adsorbate_names) | set(solver.transition_state_names)
    missing = expected - set(occupancy)
    extra = set(occupancy) - expected
    if missing or extra:
        raise ValueError(
            "Multisite occupancy map mismatch; missing={}, extra={}".format(
                sorted(missing), sorted(extra)
            )
        )

    totals = dict(model.multisite_site_totals)
    for species, sites in occupancy.items():
        if not sites or len(sites) != len(set(sites)):
            raise ValueError("Invalid site footprint for {}".format(species))
        unknown = set(sites) - set(totals)
        if unknown:
            raise ValueError(
                "Unknown sites in footprint for {}: {}".format(
                    species, sorted(unknown)
                )
            )

    solver._multisite_occupancy = occupancy
    solver._multisite_site_totals = totals
    _validate_reaction_site_balance(solver)

    object.__setattr__(solver, "site_string_list", MethodType(_site_string_list, solver))
    object.__setattr__(solver, "constrain_coverages", MethodType(_constrain_coverages, solver))
    _install_multisite_initial_guesses(solver)
    base_get_coverage = solver.get_coverage
    base_compile = solver.compile

    def compile_with_multisite(self):
        result = base_compile()
        _install_invariant_constraints(
            self, model.multisite_invariant_constraints
        )
        return result

    object.__setattr__(solver, "compile", MethodType(compile_with_multisite, solver))

    def checked_get_coverage(self, *args, **kwargs):
        coverages = base_get_coverage(*args, **kwargs)
        _validate_coverages(self, coverages)
        residual = max(
            abs(value) for value in self.steady_state_function(coverages)
        )
        if not residual <= self.tolerance:
            raise ValueError(
                "CatMAP returned a nonconverged multisite steady state: "
                "residual {} exceeds tolerance {}".format(
                    residual, self.tolerance
                )
            )
        return coverages

    object.__setattr__(solver, "get_coverage", MethodType(checked_get_coverage, solver))
