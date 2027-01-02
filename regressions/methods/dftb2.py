"""DFTB2, its time-dependent and its range-separated form: systems, calls and rows."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import atomiverse as atv
import numpy as np
from atomiverse._binding import _cpp
from model import (
    _CRYSTAL,
    _ISOLATED,
    _SQM,
    FORCE,
    HARTREE,
    SIZE,
    STRESS,
    SYMMETRY,
    Method,
    _skew_water,
    _tilted_methylene,
    classical,
    energy_only,
    evaluator,
)
from systems import (
    hydrogen_cell,
    methanoate,
    phosphine_sulfide,
    water,
    water_box,
)


def dftb2(boundary: str, temperature: float = 0):
    method = atv.semiempirical.DFTB2(
        atv.semiempirical.DftbSkSet.mio,
        boundary=getattr(atv.semiempirical.DftbBoundary, boundary),
        electronic_temperature=temperature,
    )
    method.set_convergence(1e-11)
    method.set_max_iter(200)
    return method


def _molecular():
    se = atv.semiempirical
    device = "cuda" if hasattr(_cpp, "_CudaDFTB2") else "cpu"
    method = se.DFTB2(se.DftbSkSet.mio, se.DftbBoundary.cluster, charge=-1, device=device)
    method.set_convergence(1e-11)
    return method


def _dftb2_sk_import():
    directory = Path(__file__).resolve().parents[2] / "tests/data/skf/a"
    se = atv.semiempirical
    method = se.DFTB2(sk_set=se.SlaterKosterSet(directory), boundary=se.DftbBoundary.cluster)
    method.set_convergence(1e-11)
    return method


def _dftb2_hubbard():
    method = dftb2("lattice")
    u = [0.0] * 96
    u[1], u[8] = 1.0, 4.0
    method.set_spin(u_eff=u)
    return method


def _dftb2_field():
    method = dftb2("cluster")
    method.set_electric_field((0.04, -0.08, 0.08))
    return method


def _dftb2_point_charges():
    method = dftb2("cluster")
    method.set_point_charges([[2.7, -0.55, 1.2], [-1.4, 2.1, -0.85]], [0.4, -0.3])
    return method


def _dftb2_external_potential(frame, want):
    # Resample the laboratory potential [eV] at every displaced geometry [Å].
    x, y, z = (frame["atoms"][axis] for axis in "xyz")
    v = 0.10 * x - 0.08 * y + 0.06 * z + 0.04 * x * y + 0.03 * (z * z - x * x)
    g = np.column_stack((0.10 + 0.04 * y - 0.06 * x, -0.08 + 0.04 * x, 0.06 + 0.06 * z))
    method = dftb2("cluster")
    method.set_external_potential(v, g)
    evaluator(lambda: method)(frame, want)


def _dftb2_u_kmesh():
    method = dftb2("lattice")
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    u = [0.0] * 96
    u[8] = 2.0
    method.set_spin(u_eff=u)
    return method


def _dftb2_spin_fermi():
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster, multiplicity=3, electronic_temperature=20000)
    method.set_spin(se.kDftbSpinConstantsPbeHa)
    method.set_convergence(1e-11)
    return method


def _dftb2_fermi_periodic():
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, electronic_temperature=30000)
    method.set_convergence(1e-11)
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    return method


def dftb2_3ob_spin(temperature=0.0):
    se = atv.semiempirical
    method = se.DFTB2(
        se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster, multiplicity=3, electronic_temperature=temperature
    )
    method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=True)
    method.set_convergence(1e-10)
    method.set_max_iter(300)
    return method


def dftb2_3ob_charge():
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster, charge=-1)
    method.set_convergence(1e-11)
    method.set_max_iter(300)
    return method


def _dftb2_d4():
    method = dftb2_3ob_charge()
    method.set_dispersion(atv.semiempirical.DftbD4(three_body=True))
    return method


def _dftb_d3(three_body: bool):
    method = dftb2("lattice")
    # Keep the finite differences between the image shells at 8.106 and 8.197 Å.
    method.set_dispersion(atv.semiempirical.DftbD3(periodic=True, three_body=three_body, cutoff=8.15))
    return method


def dftb2_gbsa():
    method = dftb2("cluster")
    method.set_solvation(atv.semiempirical.GBSA(78.4, {1: 1.2, 8: 1.52}, 0.002))
    return method


def dftb2_shell_scc():
    method = dftb2("cluster")
    method.set_shell_resolved_scc(True)
    return method


def dftb2_u_shell(temperature: float = 0):
    method = dftb2("cluster", temperature)
    method.set_hubbard_correction({8: ("sp", 2.0), 1: ("s", 1.0)})
    return method


def dftb2_onsite(temperature: float = 0, boundary: str = "cluster"):
    method = dftb2(boundary, temperature)
    row = atv.semiempirical.DftbOnsiteIntegral
    method.set_onsite_correction(
        [row(1, [0], [0]), row(8, [0, 0.08672, 0.08672, -0.00523], [0, 0.14969, 0.14969, 0.03834])]
    )
    return method


def dftb2_onsite_spin():
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster, multiplicity=3)
    method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=True)
    method.set_onsite_correction(
        [
            se.DftbOnsiteIntegral(1, [0], [0]),
            se.DftbOnsiteIntegral(6, [0, 0.04973, 0.04973, -0.01203], [0, 0.10512, 0.10512, 0.02643]),
        ]
    )
    method.set_convergence(1e-11)
    method.set_max_iter(300)
    return method


def dftb2_3ob_kmesh(temperature=0.0):
    method = dftb2_3ob_periodic(temperature)
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    return method


def dftb2_3ob_periodic(temperature=0.0):
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, electronic_temperature=temperature)
    method.set_convergence(1e-11)
    method.set_max_iter(200)
    method.set_ewald(12.0, 1e-12)
    return method


def _dftb2_probe_energy(frame):
    # Energy [eV] of a probe electron at the centroid, without polarizing the molecule.
    method = dftb2("cluster")
    method.calc_energy(frame)
    centroid = [np.mean(frame["atoms"][axis]) for axis in "xyz"]
    return HARTREE * method.electrostatic_potential([centroid])[0]


def _dftb2_direct_gap(frame):
    method = dftb2("lattice")
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    method.calc_energy(frame)
    valence, conduction = method.bands([[0.17, 0.23, -0.31]])[0]
    return conduction - valence


def _lc_dftb_forces():
    method = dftb2("cluster")
    method.set_range_separation(0.3)
    return method


def _lc_dftb(frame):
    method = dftb2("cluster")
    method.set_range_separation(0.3)
    method.calc_energy(frame)
    return method.last_energy()


def _td_dftb_mesh(frame):
    method = dftb2("lattice")
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    return method.td_casida(frame, 1).energy_ev[0]


# fmt: off
METHODS = [
    Method("dftb2", water, evaluator(lambda: dftb2("cluster")), _ISOLATED, (_SQM,)),
    Method("dftb2-molecular-neighbors", lambda: replace(water(), units="metal"), classical(3.0, lambda: dftb2("cluster")), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-molecular", methanoate, evaluator(_molecular), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-3ob-charge", methanoate, evaluator(dftb2_3ob_charge), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-charge-derivatives", water, evaluator(lambda: dftb2("cluster")), frozenset({SYMMETRY}), (_SQM,)),
    Method("dftb2-cm5", methanoate, evaluator(dftb2_3ob_charge), frozenset({SYMMETRY}), (_SQM,)),
    Method("dftb2-3ob-kmesh", water_box, evaluator(dftb2_3ob_kmesh), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb2-3ob-kmesh-fermi", water_box, evaluator(lambda: dftb2_3ob_kmesh(20000)), frozenset({FORCE, STRESS}), (_SQM,)),
    Method("dftb2-3ob-periodic", water_box, evaluator(dftb2_3ob_periodic), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb2-3ob-periodic-fermi", water_box, evaluator(lambda: dftb2_3ob_periodic(20000)), frozenset({FORCE, STRESS}), (_SQM,)),
    Method("dftb2-3ob-spin", _tilted_methylene, evaluator(dftb2_3ob_spin), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-3ob-spin-fermi", _tilted_methylene, evaluator(lambda: dftb2_3ob_spin(20000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("td-dftb-kpoints", hydrogen_cell, energy_only(_td_dftb_mesh), frozenset({SYMMETRY}), (_SQM,)),
    Method("dftb2-electrostatic-potential", water, energy_only(_dftb2_probe_energy), frozenset({SYMMETRY}), (_SQM,)),
    Method("dftb2-bands", hydrogen_cell, energy_only(_dftb2_direct_gap), frozenset({SYMMETRY}), (_SQM,)),
    Method("dftb2-fermi-periodic", hydrogen_cell, evaluator(_dftb2_fermi_periodic), frozenset({FORCE, STRESS}), (_SQM,)),
    Method("lc-dftb", water, energy_only(_lc_dftb), frozenset({SYMMETRY, SIZE}), (_SQM,)),
    Method("lc-dftb-forces", water, evaluator(_lc_dftb_forces), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-hubbard", _skew_water, evaluator(_dftb2_hubbard), frozenset({STRESS}), (_SQM,)),
    Method("dftb2-ps", phosphine_sulfide, evaluator(lambda: dftb2("cluster")), _ISOLATED, (_SQM,), separation=800.0),
    Method("dftb2-gbsa", water, evaluator(dftb2_gbsa), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-shell-scc", water, evaluator(dftb2_shell_scc), _ISOLATED, (_SQM,)),
    # Axial strains keep the laboratory field fixed when the cell is put in triangular form.
    Method("dftb2-external-potential", water_box, _dftb2_external_potential, frozenset({FORCE, STRESS}), (_SQM,), strain="axes"),
    Method("dftb2-point-charges", water_box, evaluator(_dftb2_point_charges), frozenset({FORCE, STRESS}), (_SQM,), strain="axes"),
    Method("dftb2-field", water_box, evaluator(_dftb2_field), frozenset({FORCE, STRESS}), (_SQM,), strain="axes"),
    Method("dftb2-spin-fermi", _tilted_methylene, evaluator(_dftb2_spin_fermi), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-onsite", water, evaluator(dftb2_onsite), _ISOLATED, (_SQM,)),
    Method("dftb2-onsite-spin", _tilted_methylene, evaluator(dftb2_onsite_spin), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-onsite-fermi", water, evaluator(lambda: dftb2_onsite(20000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-onsite-gamma", _skew_water, evaluator(lambda: dftb2_onsite(boundary="lattice")), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb2-sk-import", water, evaluator(_dftb2_sk_import), _ISOLATED, (_SQM,)),
    Method("dftb2-periodic", water_box, evaluator(lambda: dftb2("lattice")), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb2-d4", methanoate, evaluator(_dftb2_d4), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-u-kmesh", water_box, evaluator(_dftb2_u_kmesh), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-u-kmesh-stress", _skew_water, evaluator(_dftb2_u_kmesh), frozenset({STRESS}), (_SQM,)),
    Method("dftb2-u-shell", water, evaluator(dftb2_u_shell), _ISOLATED, (_SQM,)),
    Method("dftb2-fll-fermi", water, evaluator(lambda: dftb2_u_shell(20000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-d3-bj", _skew_water, evaluator(lambda: _dftb_d3(False)), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb2-d3-atm", _skew_water, evaluator(lambda: _dftb_d3(True)), _CRYSTAL - {SIZE}, (_SQM,)),
]
# fmt: on
