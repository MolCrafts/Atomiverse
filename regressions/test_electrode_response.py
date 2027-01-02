"""Two Gaussian plates at fixed potentials have an analytic charge response and lagged covariance.

Scalfi et al., Phys. Chem. Chem. Phys. 22, 10480 (2020), arXiv:1911.09351.
The two-site reduction and trajectory follow pin_electrode_response.py and
check_electrode_response.py in regressions/md/electrode-observables at
b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7.
"""

from dataclasses import dataclass
from math import erf, fsum, hypot, pi, sqrt

import atomiverse as atv
import molpy
import numpy as np
from catalog import cases
from model import Case


@dataclass(frozen=True)
class ElectrodeResponse(Case):
    name: str
    ion: bool
    every: int
    needs = ("ATV_BUILD_MD",)

    def frame(self):
        n = 3 if self.ion else 2
        atoms = molpy.Block()
        for axis in "xy":
            atoms.insert(axis, np.full(n, 20.0))
            atoms.insert("v" + axis, np.zeros(n))
        atoms.insert("z", np.array([18.0, 22.0, 19.0])[:n])
        atoms.insert("vz", np.array([0.0, 0.0, 1.0])[:n])
        atoms.insert("type_id", np.arange(1, n + 1, dtype=np.uint32))
        atoms.insert("mass", np.ones(n))
        atoms.insert("charge", np.array([0.0, 0.0, 0.5])[:n])
        frame = molpy.Frame()
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(40.0)
        atv.units.annotate(frame, "metal")
        return frame


ROWS = [
    ElectrodeResponse("electrode-response-vacuum", False, 1),
    ElectrodeResponse("electrode-response-ion", True, 1),
    ElectrodeResponse("electrode-response-ion-stride-two", True, 2),
]


def _reference(ion, every):
    """Minimize the quadratic energy along (Q, -Q) using the free-flight ion position."""
    k = 8.9875517923e9 * 1.602176634e-19 / 1e-10  # V Å/e
    u, v, r = 1.0, 1.5, 4.0  # inverse widths [1/Å] and separation [Å]
    a, d = (k * sqrt(2 / pi) * eta for eta in (u, v))
    b = k * erf(r * u * v / hypot(u, v)) / r
    gap = hypot(a - d, 2 * b)
    proxy = max(a, d) / min(a, d)
    condition = (a + d + gap) / (a + d - gap)
    trace = []
    for step in range(9):
        x = 1 + (step + 1) * 0.1  # distance from the first plate after drift [Å]
        phi = k * 0.5 * (erf(u * x) / x - erf(v * (r - x)) / (r - x)) if ion else 0.0
        q = (-1 - phi) / (a + d - 2 * b)
        trace.append(q)
        # The first drift is sampled at either stride. Center on the entire retained window.
        window = trace[::every][-3:]
        n = len(window)
        mean = fsum(window) / n
        delta = [value - mean for value in window]
        covariance = [0.0, 0.0, 0.0]
        for lag in range(n):
            pairs = n - lag
            covariance[lag] = fsum(delta[i] * delta[i + lag] for i in range(pairs)) / pairs
        yield q, proxy, condition, n, covariance


@cases("row", ROWS)
def test_gaussian_electrode_response(row, check):
    frame = row.frame()
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.1))  # ps
    driver.set_evaluator(atv.md.FixEfield(0, 0, 0))
    driver.enable_profiling("off")
    bo = atv.md.ConstPotBO(1.0)
    bo.add_electrode(1, 0.0)
    bo.add_electrode(2, 1.0, 1.5)
    obs = atv.md.ElastanceObserver(bo)
    corr = atv.md.ChargeChargeAutocorr(bo, every=row.every, max_lag=2)
    driver.set_observer(bo).set_observer(obs).set_observer(corr)
    driver.run(frame, 0)
    check("initial_samples", abs(corr.n_samples), 0, "samples")

    for prefix, (q, proxy, condition, n, covariance) in enumerate(_reference(row.ion, row.every), start=1):
        driver.run(frame, 1)
        check(f"{prefix}_samples", abs(corr.n_samples - n), 0, "samples")
        for name, actual, expected, unit in (
            ("charge_0", bo.total_charge(0), q, "e"),
            ("charge_1", bo.total_charge(1), -q, "e"),
            ("neutrality", bo.neutrality_residual, 0, "e"),
            ("matrix_proxy", bo.matrix_condition, proxy, "1"),
            ("condition", obs.last_condition, condition, "1"),
            ("capacitance", bo.capacitance, abs(q), "e/V"),
            ("observer_capacitance", obs.last_capacitance, abs(q), "e/V"),
            ("C0", corr.C0, covariance[0], "e²"),
            ("C_lag_0", corr.C_lag(0), covariance[0], "e²"),
            ("C_lag_1", corr.C_lag(1), covariance[1], "e²"),
            ("C_lag_2", corr.C_lag(2), covariance[2], "e²"),
        ):
            # Even the small nonzero lag-one terms must meet the original relative tolerance.
            bound = 1e-9 * abs(expected) if expected else 1e-12
            check(f"{prefix}_{name}", abs(actual - expected), bound, unit)
