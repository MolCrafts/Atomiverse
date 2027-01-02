"""AM1 charges and forces at the MOPAC geometries.

AM1: Dewar,
Zoebisch, Healy, Stewart, J. Am. Chem. Soc. 1985, 107, 3902-3909, DOI
10.1021/ja00299a024. Its reference values are hard-coded and cited:

===================================  =========================================
Pinned quantity                      Source (hard-coded golden)
===================================  =========================================
CH4 Mulliken q(C) = -0.262125 e,     MOPAC AM1 reference 23.2.5,
q(H) = +0.065531 e at h = 0.629118   ``AM1 1SCF XYZ``, transcribed
Å per axis component (C-H ~ 1.0897
Å)
Water AM1 optimum r(O-H) = 0.961267  OpenMOPAC / MOPAC 7.00 ``AM1 PRECISE EF``
Å, angle(HOH) = 103.53103 deg        transcript
===================================  =========================================

The water coordinates are derived here from the pinned internal
coordinates, never transcribed from a rounded Cartesian table.
"""

from __future__ import annotations

import numpy as np
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _BOX_MOPAC, _c2v_water_coords, _make_ch4_frame, _make_water_frame

_ORACLE_C = -0.262125  # [e]
_ORACLE_H = 0.065531  # [e]
_TOL_RESULT_CHARGE = 5.0e-5  # [e]


# ── AM1 water fixtures ──

#: MOPAC 7.00 `AM1 PRECISE EF` optimized internal coordinates of water.
_R_OH_MOPAC = 0.961267  # [Å]
_HOH_MOPAC_DEG = 103.53103  # [degrees]


#: MOPAC stopped at
#: RMS gradient 0.00141 kcal/mol/Å, so the published optimum must also be a
#: stationary point of ATV's own AM1 surface.
_TOL_STATIONARY_EV_A = 5.0e-3  # [eV/Å]
#: O-H stretch used for the displacement-response case (well above the SCF
#: energy tolerance, well below anharmonicity).
_STRETCH_A = 0.01  # [Å]


# ── CH4 single point ────────────────────────────────────────────────


def test_am1_methane_charges_match_mopac() -> None:
    frame = _make_ch4_frame()
    method = atv.semiempirical.AM1()
    atv.single_point(frame, method)
    assert "scalars" not in frame and "stress" not in frame
    assert isinstance(frame.meta["energy"], float)
    np.testing.assert_allclose(method.last_charges(), [_ORACLE_C] + [_ORACLE_H] * 4, rtol=0, atol=_TOL_RESULT_CHARGE)


# ── AM1 forces around the MOPAC optimum ─────────────────────────────


def test_am1_forces_vanish_at_mopac_optimum() -> None:
    frame = _make_water_frame(_c2v_water_coords(_R_OH_MOPAC, _HOH_MOPAC_DEG), _BOX_MOPAC)
    assert np.abs(atv.semiempirical.AM1().calc_forces(frame)).max() <= _TOL_STATIONARY_EV_A


def test_am1_stretched_bond_force_points_back_at_oxygen() -> None:
    # O is at the origin and H1 on +x, so the stretch is a pure elongation.
    coords = _c2v_water_coords(_R_OH_MOPAC, _HOH_MOPAC_DEG)
    coords[1, 0] += _STRETCH_A
    forces = atv.semiempirical.AM1().calc_forces(_make_water_frame(coords, _BOX_MOPAC))
    assert forces[1, 0] < -_TOL_STATIONARY_EV_A
