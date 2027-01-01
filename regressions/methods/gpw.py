"""GPW and GAPW: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
import molpy
import numpy as np
from model import FORCE, HARTREE, SIZE, STRESS, SYMMETRY, Method, energy_only, evaluator
from systems import (
    System,
    hydrogen_cell,
    water,
)


def _gapw(frame, *, pbe_xc=False):
    atoms = frame["atoms"]
    tags = np.asarray(atoms["tag"], dtype=np.int32)
    z = np.asarray(atoms["atomic_number"], dtype=np.float64)
    density = molpy.Block()
    density.insert("tag", tags.copy())
    for key in ("i", "j"):
        density.insert(key, np.zeros_like(tags))
    density.insert("hard", z * 0.8)
    density.insert("soft", z * 0.3)
    frame["gapw"] = density
    kinds = [atv.gpw.GapwKind(number, [(0, 0.5)], number, 2.0, 1.0, 0) for number in (1, 8)]
    method = atv.gpw.GpwDft([], 600, "PBE", density_treatment="GAPW")
    method.set_gapw_augmentation(kinds, term=atv.gpw.GapwTerm.pbe_xc if pbe_xc else atv.gpw.GapwTerm.hartree)
    method.build(frame)
    return method.calc_energy(frame).energy_ha * HARTREE


def _gapw_rks(frame):
    method = atv.gpw.GapwRks(600)
    method.build(frame)
    return method.calc_energy(frame).energy_ha * HARTREE


def _gpw(dispersion=None, *, cutoff_ry=400):
    method = atv.gpw.GpwDft([atv.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")], cutoff_ry, "PBE")
    method.set_convergence(1e-9, residual=1e-8)
    method.set_dispersion(dispersion)
    return method


def _gpw_h2_plus():
    method = _gpw(cutoff_ry=600)
    method.set_local_pp_on_grid(False)
    method.set_eps_default(1e-12)
    method.set_charge(1)
    method.set_spin(1, 0)
    return method


def _gpw_mlwf(frame, _want):
    method = _gpw()
    method.set_grid(1, 40)
    method.set_local_pp_on_grid(False)
    method.set_eps_default(1e-12)
    method.build(frame)
    w = atv.gpw.PeriodicWannier()
    w.set_max_iter(1000)
    w.set_convergence(1e-9)
    centers, spreads = [], []
    for projected in (False, True):
        if projected:
            w.set_projection(1.0, [[np.mean(frame["atoms"][axis]) for axis in "xyz"]])
        else:
            w.set_projection(None)
        result = w.compute(method, frame)
        assert result.scf_converged and result.converged and result.n_wann == 1
        centers.append(result.centers[0])
        spreads.append(result.total_spread)
    return np.array(centers), np.array(spreads)


def _gpw_u_gap(frame):
    shell = atv.gpw.GaussianBasisSet(
        1,
        0,
        [1],
        [8.3744350009, 1.8058681460, 0.4852531032, 0.1658235797],
        [[-0.0238943732], [-0.1397943259], [-0.2530970874], [-0.6955307423]],
    )
    h = atv.gpw.Kind(1, atv.gpw.GaussianBasis(1, "SZV-GTH-PADE", [shell]), "GTH-PBE-q1")
    method = atv.gpw.GpwDft([h], 400, "PBE")
    method.set_convergence(1e-9, residual=1e-8)
    method.set_spin(1, 1)
    method.set_plus_u([atv.gpw.PlusU(1, 0, 1.0, atv.gpw.PlusUProjector.NetMulliken)])
    method.set_local_pp_on_grid(False)
    method.build(frame)
    bands = atv.gpw.Bands()
    bands.set_path([(0, 0, 0), (0.5, 0, 0)])
    result = bands.compute(method, frame)
    assert result.scf_converged and result.gap_ha > 0
    return result.gap_ha * HARTREE


def _gpw_custom_kind():
    shells = atv.gpw.GaussianBasisSet(
        1,
        0,
        [2],
        [8.3744350009, 1.8058681460, 0.4852531032, 0.1658235797],
        [[-0.0238943732, 0], [-0.185, 0], [-0.2530970874, 0], [-0.6955307423, 1]],
    )
    basis = atv.gpw.GaussianBasis(1, "trial", [shells])
    channel = atv.gpw.GthNonlocalChannel(0, 0.35, [[0.2, -0.075], [-0.075, 0.1]])
    potential = atv.gpw.GthPotential(1, "trial", 1, 0.2, [-4.17890044, 0.72446331], [channel])
    method = atv.gpw.GpwDft([atv.gpw.Kind(1, basis, potential)], 400, "PBE")
    method.set_local_pp_on_grid(False)
    method.set_eps_default(1e-12)
    method.set_convergence(1e-10, residual=1e-10)
    return method


def _gpw_pdos(frame):
    """First moment of the occupied hydrogen s spectrum, in eV per cell."""
    method = _gpw()
    method.set_k_points(atv.gpw.KPointList([(0, 0, 0)], weights=[1]))
    method.build(frame)
    dos = atv.gpw.Dos()
    dos.set_k_points(None)
    dos.set_shell_projection(True)
    dos.set_n_bands(method.n_occ)
    result = dos.compute(method, frame)
    assert result.shell_channels == [[1, 0]]
    np.testing.assert_allclose(result.shell_weights, 1, atol=1e-10, rtol=0)
    assert np.all(abs(np.array(result.shell_dos[0][0]) - result.dos) <= 1e-10 * np.maximum(1, result.dos))
    return 2 * HARTREE * float(np.dot(result.eigenvalues_ha[0][0], np.array(result.shell_weights[0][0])[:, 0]))


def _gpw_g0w0(frame):
    method = _gpw()
    method.set_k_points(atv.gpw.KPointList([(0, 0, 0), (0, 1 / 3, 0), (0, -1 / 3, 0)], [1, 1, 1]))
    method.build(frame)
    assert method.calc_energy(frame).converged
    result = method.g0w0(exchange=atv.gpw.G0W0Exchange.periodic)
    assert result.converged
    return result.indirect_gap_ev


def _gpw_xdm(frame):
    method = _gpw(atv.gpw.XDM([atv.gpw.XDMReference(1)]))
    method.set_nonperiodic(True)
    method.build(frame)
    return method.calc_energy(frame).e_disp * HARTREE


def _hydrogen_cluster(n):
    xyz = np.array([[1, 1, 1], [1.7, 1.2, 1.1], [2.7, 2.6, 2.5], [3.3, 2.9, 2.7]])
    return System(np.ones(n, dtype=int), xyz[:n], cell=4.2 * np.eye(3))


def _gpw_scs_mp2(frame):
    method = _gpw()
    method.build(frame)
    assert method.calc_energy(frame).converged
    return method.mp2(os_scale=1.2, ss_scale=1 / 3).e_corr * HARTREE


def _gpw_ump2(frame):
    method = _gpw()
    method.set_spin(2, 1)
    method.set_k_points(atv.gpw.MonkhorstPack((3, 1, 1), time_reversal=False))
    method.build(frame)
    assert method.calc_energy(frame).converged
    return method.mp2().e_corr * HARTREE


def _gpw_dispersion_bands(frame):
    method = _gpw(dispersion=atv.gpw.D3(becke_johnson=True))
    method.build(frame)
    bands = atv.gpw.Bands()
    bands.set_path([(0, 0, 0), (0.5, 0, 0)])
    path = bands.compute(method, frame)
    assert path.scf_converged
    return path.energy_ha * HARTREE


def _gpw_rpa(frame):
    method = _gpw()
    method.build(frame)
    reference = method.calc_energy(frame)
    assert reference.converged
    return method.direct_rpa().e_corr * HARTREE


CENTER_SYMMETRY = "center-symmetry"


# fmt: off
METHODS = [
    Method("gapw-augmentation", water, energy_only(_gapw), frozenset({SIZE}), ("ATV_BUILD_GPW",)),
    Method("gapw-rks", hydrogen_cell, energy_only(_gapw_rks), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gapw-xc", water, energy_only(lambda f: _gapw(f, pbe_xc=True)), frozenset({SIZE}), ("ATV_BUILD_GPW",)),
    Method("gpw", hydrogen_cell, evaluator(_gpw), frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4, strain="axes"),
    Method("gpw-charged", hydrogen_cell, evaluator(_gpw_h2_plus), frozenset({FORCE, SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-xdm", hydrogen_cell, energy_only(_gpw_xdm), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-custom-kind", hydrogen_cell, evaluator(_gpw_custom_kind), frozenset({FORCE, SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("pdos", hydrogen_cell, energy_only(_gpw_pdos), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("mlwf", hydrogen_cell, _gpw_mlwf, frozenset({CENTER_SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-g0w0", hydrogen_cell, energy_only(_gpw_g0w0), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-scs-mp2", lambda: _hydrogen_cluster(4), energy_only(_gpw_scs_mp2), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-ump2", lambda: _hydrogen_cluster(3), energy_only(_gpw_ump2), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-rpa", hydrogen_cell, energy_only(_gpw_rpa), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-d2", hydrogen_cell, evaluator(lambda: _gpw(dispersion=atv.pw.D2())), frozenset({FORCE, STRESS}), ("ATV_BUILD_GPW",), grid=1e-4, strain="axes"),
    Method("gpw-u-bands", hydrogen_cell, energy_only(_gpw_u_gap), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-dispersion-bands", hydrogen_cell, energy_only(_gpw_dispersion_bands), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-vv10", hydrogen_cell, evaluator(lambda: _gpw(dispersion=atv.gpw.NonlocalCorrelation.vv10, cutoff_ry=100)), frozenset({FORCE}), ("ATV_BUILD_GPW",)),
]
# fmt: on
