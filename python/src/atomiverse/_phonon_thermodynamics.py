"""Thermal sums over a weighted crystal phonon mesh."""

import numpy as np
from molpy.core.constants import BOLTZMANN, ELEMENTARY_CHARGE, PLANCK, SPEED_OF_LIGHT

_HC = 100 * PLANCK * SPEED_OF_LIGHT / ELEMENTARY_CHARGE  # eV per cm⁻¹
_KB = BOLTZMANN / ELEMENTARY_CHARGE  # eV/K


def _real_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real")
    array = np.asarray(array, dtype=np.float64, order="C")
    finite = np.isfinite(array)
    if not finite.all():
        if name == "frequencies_cm" and array.ndim == 2:
            i, j = divmod(int(finite.argmin()), array.shape[1])
            raise ValueError(f"nonfinite frequencies_cm at q={i}, branch={j}")
        raise ValueError(f"{name} must be finite")
    return array


def phonon_thermodynamics(frequencies_cm, qfrac, weights, temperatures, *, gamma_tolerance_cm=None):
    """Return harmonic Helmholtz energy and constant-volume heat capacity per cell.

    Pass a (Q, 3N) spectrum in cm⁻¹ and (Q, 3) fractional reciprocal points,
    e.g. from PhononDispersionResult, with Q nonnegative integration weights
    of positive sum. The two float64 vectors (eV/cell, eV/(cell K)) follow
    the input vector of temperatures in K. At 0 K only zero-point energy remains.

    All modes must be positive, even at zero weight. To assert free translations,
    pass a finite nonnegative gamma_tolerance_cm. Exactly three modes within
    that absolute tolerance of zero are then required and omitted at each Γ
    (within 1e-12 of integers in all coordinates). Their weight is lost.
    Frequencies alone cannot establish translational character.
    """
    spectrum = _real_array(frequencies_cm, "frequencies_cm")
    q = _real_array(qfrac, "qfrac")
    w = _real_array(weights, "weights")
    temps = _real_array(temperatures, "temperatures")
    if spectrum.ndim != 2 or not spectrum.size or spectrum.shape[1] % 3:
        raise ValueError("frequencies_cm must have nonempty shape (Q, 3N)")
    nq, branches = spectrum.shape
    if q.shape != (nq, 3):
        raise ValueError("qfrac must have shape (Q, 3)")
    if w.shape != (nq,) or np.any(w < 0) or not w.max():
        raise ValueError("weights must have shape (Q,) with nonnegative entries and positive sum")
    if temps.ndim != 1 or not temps.size or np.any(temps < 0):
        raise ValueError("temperatures must be a nonempty vector of nonnegative values in K")

    invalid = spectrum <= 0
    omitted = np.zeros_like(invalid)
    if gamma_tolerance_cm is not None:
        tol = _real_array(gamma_tolerance_cm, "gamma_tolerance_cm")
        if tol.ndim or tol < 0:
            raise ValueError("gamma_tolerance_cm must be a nonnegative scalar")
        gamma = np.all(np.abs(q - np.rint(q)) <= 1e-12, axis=1)
        omitted[gamma] = np.abs(spectrum[gamma]) <= tol
        ambiguous = gamma & (omitted.sum(axis=1) != 3)
        if ambiguous.any():
            i = ambiguous.argmax()
            raise ValueError(
                f"q={i} requires exactly three Γ translations, found branches {np.flatnonzero(omitted[i])}"
            )
        invalid[omitted] = False
    if invalid.any():
        i, j = divmod(int(invalid.argmax()), branches)
        raise ValueError(f"nonpositive frequency at q={i}, branch={j}")

    w = w / w.max()
    w /= w.sum()
    free = np.zeros_like(temps)
    cv = np.zeros_like(temps)
    positive = np.flatnonzero(temps)
    # Reuse the same three floating-point buffers across temperatures in each block.
    rows = max(1, 32768 // branches)
    for start in range(0, nq, rows):
        block = slice(start, start + rows)
        s, weight = spectrum[block], w[block]
        skip = omitted[block]
        work = s * _HC
        work[skip] = 0
        free += 0.5 * np.sum(weight * work.sum(axis=1))
        x, d = np.empty_like(s), np.empty_like(s)
        for index in positive:
            t = temps[index]
            # Divide before scaling to keep tiny spacings representable. Above
            # x=800 both thermal terms round to zero, also for omitted modes.
            with np.errstate(over="ignore", under="ignore"):
                np.divide(s, t, out=x)
                x *= _HC / _KB
                np.minimum(x, 800, out=x)
                x[skip] = 800
                # Keep exp(-x/2) for Cv even when its square underflows.
                np.multiply(x, -0.5, out=work)
                np.exp(work, out=work)
                # d = 1 - exp(-x). For cold blocks log1p preserves the small
                # thermal correction. For soft modes expm1 avoids cancellation.
                minimum = x.min()
                if minimum >= np.log(2):
                    np.square(work, out=d)
                    np.negative(d, out=d)
                    x *= work
                    np.log1p(d, out=work)
                    d += 1
                    x /= d
                else:
                    if minimum < np.finfo(float).tiny:
                        tiny = x < np.finfo(float).tiny
                        x[tiny] = np.finfo(float).tiny
                    np.negative(x, out=d)
                    np.expm1(d, out=d)
                    d *= -1
                    x /= d
                    x *= work
                    np.log(d, out=work)
                    if minimum < np.finfo(float).tiny:
                        work[tiny] = np.log(s[tiny]) + np.log(_HC / _KB) - np.log(t)
                free[index] += (_KB * t) * np.sum(weight * work.sum(axis=1))
                np.square(x, out=x)
                cv[index] += _KB * np.sum(weight * x.sum(axis=1))
    return free, cv
