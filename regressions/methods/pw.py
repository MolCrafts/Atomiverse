"""Plane waves: systems, calls and rows."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import atomiverse as atv
from model import FORCE, HARTREE, STRESS, SYMMETRY, Method, energy_only, evaluator
from systems import (
    hydrogen_cell,
    silicon_cell,
)


def _projected_bands(frame):
    si = atv.pw.UpfPseudopotential(str(Path(__file__).resolve().parents[2] / "tests/data/pw/Si_lda_nc.upf"))
    method = atv.pw.PW(potentials=[si], ecut_ry=15, xc="PZ81")
    method.set_grid([32] * 3)
    method.set_mixing(0.4)
    method.set_convergence(1e-8)
    return atv.pw.ProjectedBands().compute(method, frame).energy_ha * HARTREE


def pw_mp3():
    upf = Path(__file__).resolve().parents[2] / "tests/data/pw/Si_lda_nc.upf"
    method = atv.pw.PW(potentials=[atv.pw.UpfPseudopotential(str(upf))], ecut_ry=10, xc="LSDA")
    method.set_k_points(atv.pw.MonkhorstPack((2, 2, 2), gamma_centered=True, time_reversal=False))
    method.set_smearing("methfessel_paxton", width_ry=0.15, order=3)
    method.set_extra_bands(16)
    method.set_grid([24] * 3)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    return method


def silicon_pw(volume, nx=2, *, ecut_ry=20, density_factor=None, xc="PBE", offsets=None):
    """Scale the cutoff with volume so uniform strain leaves the plane-wave basis unchanged."""
    cutoff = ecut_ry * (silicon_cell().volume / volume) ** (2 / 3)
    pw = atv.pw.PW(
        potentials=[atv.pw.GthPseudopotential(14, "GTH-PBE-q4")],
        ecut_ry=cutoff,
        ecutrho_ry=None if density_factor is None else density_factor * cutoff,
        xc=xc,
    )
    if offsets is None:
        pw.set_k_points(atv.pw.MonkhorstPack((nx, 2, 2), gamma_centered=True))
    else:
        pw.set_k_points(atv.pw.MonkhorstPack((nx, 2, 3), offsets=offsets))
    pw.set_convergence(1e-10)
    pw.set_max_iter(100)
    return pw


def _bare_coulomb_ions():
    # In hydrogen_cell the nearest orbital or density shell is over 0.024 Ry
    # away in wavefunction cutoff units, beyond all sampled strains.
    pw = atv.pw.PW(potentials=[atv.pw.CoulombIon(1)], ecut_ry=31.73, xc="PBE", rounded_pw92=True)
    pw.set_grid((64, 64, 64))
    pw.set_mixing(0.35)
    pw.set_convergence(1e-10)
    pw.set_max_iter(250)
    return pw


def _pw(frame, want, *, xc="PBE", offsets=None):
    evaluator(lambda: silicon_pw(frame.box.volume(), xc=xc, offsets=offsets))(frame, want)


_TS_GRID = 32


def _ts_cell():
    """Displace the second sublattice by one reduced-grid interval.

    Center both sites on quadrature points so a small strain does not
    move a shell through the hard cutoff of the free-atom density.
    """
    cell = silicon_cell()
    cell.xyz[1] = cell.cell @ [0.25 + 2 / _TS_GRID, 0.25, 0.25]
    return cell


def _pw_ts(frame, want):
    """Keep the reciprocal basis and the Hirshfeld quadrature fixed under uniform strain."""

    def make():
        cutoff = 12 * (silicon_cell().volume / frame.box.volume()) ** (2 / 3)
        si = atv.pw.UpfPseudopotential(str(Path(__file__).resolve().parents[2] / "tests/data/pw/Si_nlcc.upf"))
        method = atv.pw.PW(potentials=[si], ecut_ry=cutoff, xc="PBE", dispersion=atv.pw.TS())
        method.set_k_points(atv.pw.MonkhorstPack((2, 1, 1), gamma_centered=True, time_reversal=False))
        method.set_grid([_TS_GRID] * 3)
        method.set_mixing(0.25)
        method.set_convergence(1e-10)
        method.set_max_iter(150)
        return method

    evaluator(make)(frame, want)


# fmt: off
METHODS = [
    # plane waves
    Method("bare-coulomb-ions", hydrogen_cell, evaluator(_bare_coulomb_ions), frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PW",), grid=3e-5),
    Method("projected-bands", silicon_cell, energy_only(_projected_bands), frozenset({SYMMETRY}), ("ATV_BUILD_PW",), grid=3e-5),
    Method("mp3", silicon_cell, evaluator(pw_mp3), frozenset({FORCE}), ("ATV_BUILD_PW",)),
    Method("pw", silicon_cell, _pw, frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PW",), grid=3e-5, strain="volume"),
    Method("pw-offsets", silicon_cell, partial(_pw, offsets=(1, 0, 1)), frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PW",), grid=3e-5, strain="volume"),
    Method("pw-blyp", silicon_cell, partial(_pw, xc="BLYP"), frozenset({STRESS}), ("ATV_BUILD_PW",), strain="volume"),
    Method("pw-pw92", silicon_cell, partial(_pw, xc="PW92"), frozenset({STRESS}), ("ATV_BUILD_PW",), strain="volume"),
    Method("ts", _ts_cell, _pw_ts, frozenset({FORCE, STRESS}), ("ATV_BUILD_PW",), grid=3e-5, strain="volume"),
]
# fmt: on
