"""LAMMPS 2025-07-22, units lj, periodic 12-cube and the bath_frame atoms.

Shifted lj/cut 2.5, epsilon=sigma=1, skin 0.3, timestep 0.002, fix nve,
fix bath all temp/berendsen 1.5 1.5 0.02 or 2 0.25 0.02. Run 6 start 0
stop 6, thermo_modify norm no. Pins from thermo pe/ke/temp, extract_fix
bath (global scalar) and gather_atoms in tag order.
"""

import atomiverse as atv
import numpy as np
import pytest
from _bath import bath_frame
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

PINS = {
    "fixed": {
        "pe": -1.3527757713201667,
        "ke": 3.7704735099827733,
        "temp": 1.256824503327591,
        "work": -0.6750122763981378,
        "x": [
            2.0127996204332455,
            2.0127328865857406,
            2.0126602232830018,
            3.2371706845018946,
            2.237405255607939,
            2.112388413268089,
            2.2500296950648604,
            3.37486185780632,
            2.4999513634489103,
        ],
        "v": [
            1.1371466533424122,
            1.1257813516763948,
            1.1133100190355185,
            -1.1421245959452968,
            -1.1022039606666794,
            -1.1050112907784753,
            0.004977942602884616,
            -0.023577391009715204,
            -0.008298728257043135,
        ],
        "f": [
            2.561391276071838,
            1.6545797403689684,
            0.6290318530797672,
            -2.9428845619783304,
            0.2542436072841643,
            0.04217738038553101,
            0.38149328590649245,
            -1.9088233476531327,
            -0.6712092334652981,
        ],
    },
    "ramp": {
        "pe": -1.35087098279804,
        "ke": 2.9115283992707672,
        "temp": 0.9705094664235892,
        "work": 0.1820286159871782,
        "x": [
            2.012546410671869,
            2.0124817306961322,
            2.012411304313073,
            3.2374248071502674,
            2.2376521602920185,
            2.1126358355050234,
            2.2500287821778646,
            3.374866109011849,
            2.4999528601819034,
        ],
        "v": [
            0.9995335215610766,
            0.9893526270799465,
            0.9781788561292936,
            -1.0039899250975322,
            -0.9682324560929566,
            -0.9707450754702855,
            0.004456403536455741,
            -0.021120170986989754,
            -0.007433780659008108,
        ],
        "f": [
            2.560685235213208,
            1.653521199776191,
            0.6293809082087846,
            -2.94265243529606,
            0.2536671841272258,
            0.041286162655976705,
            0.3819672000828518,
            -1.9071883839034167,
            -0.6706670708647613,
        ],
    },
}


@pytest.mark.parametrize("chunks", [(6,), (0, 6), (0, 1, 2, 3)])
@pytest.mark.parametrize("case,start,stop", [("fixed", 1.5, None), ("ramp", 2.0, 0.25)])
def test_shifted_lj_by_tag(chunks, case, start, stop):
    frame = bath_frame(interacting=True)
    md = atv.md.MD(device="cpu", units="lj")
    # Verlet must override the bath's constructor timestep.
    md.set_thermostat(atv.md.thermostat.Berendsen(start, 0.02, 0.001, T_stop=stop))
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    if len(chunks) > 2:
        md.set_run_span(0, 6)
    for n in chunks:
        md.run(frame, n)
    pin = PINS[case]
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], [1, 2, 3])
    for key, prefix in [("x", ""), ("v", "v"), ("f", "f")]:
        actual = np.column_stack([atoms[prefix + c] for c in "xyz"])[order]
        np.testing.assert_allclose(actual.ravel(), pin[key], rtol=1e-8, atol=0)
    meta = frame.meta
    assert meta["energy"] == pytest.approx(pin["pe"], rel=1e-8)
    assert meta["kinetic"] == pytest.approx(pin["ke"], rel=1e-8)
    assert meta["kinetic"] / 3 == pytest.approx(pin["temp"], rel=1e-8)
    assert meta["thermostat_energy"] == pytest.approx(pin["work"], rel=1e-8)
    assert meta["conserved"] == pytest.approx(pin["pe"] + pin["ke"] + pin["work"], rel=1e-8)
    v = np.reshape(pin["v"], (3, 3))
    tensor = v.T @ v
    voigt = tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    np.testing.assert_allclose(meta["stress_kinetic"], voigt, rtol=1e-8, atol=0)
