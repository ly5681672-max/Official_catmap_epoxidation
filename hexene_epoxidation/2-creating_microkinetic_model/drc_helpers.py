"""mkm_job.py / mkm_drc.py 共用的求解器补丁与 DRC 实现。

单独成模块的原因：mkm_job.py 是平铺脚本（没有 if __name__ == '__main__' 保护），
任何 `from mkm_job import ...` 都会把整份脚本再执行一遍
（建模型 + 网格求解 + 全部 DRC + 出图 + 归档）。
"""
from types import MethodType

import mpmath as _mp

_JACOBIAN_H = _mp.mpf('1e-2')          # 相对步长：θ 跨 1e-200~1，绝对步长必错
_JACOBIAN_FLOOR = _mp.mpf('1e-30')     # 仅兜住 θ 恰为 0 的情形


def relative_numerical_jacobian(f, x, matrix, h=None, diff_idxs=None):
    """覆盖度自适应 FD 雅可比，替换 CatMAP 默认的 delta = max(|h*x_j|, h=1e-10)。"""
    step = _JACOBIAN_H if h is None else _mp.mpf(h)
    x = matrix(x)
    fx = matrix(f(x))
    m, n = len(fx), len(x)
    J = matrix(m, n)
    if diff_idxs is None:
        diff_idxs = range(n)
    for j in diff_idxs:
        xj = x.copy()
        base = abs(xj[j])
        delta = base * step if base > 0 else _JACOBIAN_FLOOR
        xj[j] += delta
        Jj = (matrix(f(xj)) - fx) / delta
        for i in range(m):
            J[i, j] = Jj[i]
    return J


def install_relative_jacobian():
    """把 relative_numerical_jacobian 装进 steady_state_solver；须在 run()/compile() 之前调用。"""
    import catmap.solvers.steady_state_solver as _sss_module
    _sss_module.numerical_jacobian = relative_numerical_jacobian
    return _sss_module


def multisite_rate_control(solver, rxn_parameters, max_initial_guesses):
    """Evaluate DRC with parameter-consistent residuals and alternate coverage seeds."""
    original_get_residual = solver.get_residual
    original_get_coverage = solver.get_coverage
    original_get_turnover_frequency = solver.get_turnover_frequency
    base_coverage = list(solver._coverage)
    failed_perturbations = []

    def residual_for_current_parameters(
        self, coverages, validate_coverages=True, refresh_rate_constants=True
    ):
        if validate_coverages and not self.use_numbers_solver:
            coverages = self.constrain_coverages(coverages)
        self._coverage = coverages
        if refresh_rate_constants:
            self.get_rate_constants(self._rxn_parameters, coverages)
        residuals = self.steady_state_function(coverages)
        if self.use_numbers_solver:
            return self._math.lsqnorm(residuals)
        return max(abs(value) for value in residuals)

    def retry_get_coverage(self, parameters, c0=None, **kwargs):
        guesses = []
        if c0 is not None:
            guesses.append(c0)
        guesses.extend(self.get_initial_coverage(parameters))
        last_error = None
        for guess in guesses[:max_initial_guesses]:
            try:
                return original_get_coverage(parameters, c0=guess, **kwargs)
            except ValueError as error:
                last_error = error
        failed_perturbations.append((list(parameters), last_error))
        raise ValueError(
            "Could not solve a perturbed DRC steady state after {} initial "
            "guesses: {}".format(min(len(guesses), max_initial_guesses), last_error)
        ) from last_error

    def turnover_from_base_coverage(self, parameters, *args, **kwargs):
        self._coverage = list(base_coverage)
        return original_get_turnover_frequency(parameters, *args, **kwargs)

    object.__setattr__(
        solver,
        "get_residual",
        MethodType(residual_for_current_parameters, solver),
    )
    object.__setattr__(
        solver, "get_coverage", MethodType(retry_get_coverage, solver)
    )
    object.__setattr__(
        solver,
        "get_turnover_frequency",
        MethodType(turnover_from_base_coverage, solver),
    )
    try:
        result = solver.get_rate_control(rxn_parameters)
        if failed_perturbations:
            n_col = len(solver.adsorbate_names) + len(solver.transition_state_names)
            print("  DRC 扰动求解失败 {} 列，本点置 NaN；首个原因: {}".format(
                len(failed_perturbations), failed_perturbations[0][1]))
            result = [[float('nan')] * n_col for _ in solver.gas_names]
        return result
    finally:
        object.__setattr__(solver, "get_residual", original_get_residual)
        object.__setattr__(solver, "get_coverage", original_get_coverage)
        object.__setattr__(
            solver,
            "get_turnover_frequency",
            original_get_turnover_frequency,
        )
