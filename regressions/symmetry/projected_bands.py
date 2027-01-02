"""Site and orbital weights under translation and site exchange."""

from pathlib import Path

import atomiverse as atv
import numpy as np
from catalog import cases
from catalog import method as lookup_method
from systems import System


@cases("row", [lookup_method("projected-bands")])
def test_projected_bands_follow_translated_site_permutation(row, check):
    half = 2.18
    system = System(np.array([14, 6]), np.array([[0.0] * 3, [half / 2] * 3]), (1 - np.eye(3)) * half)
    # Translate by exact FFT-grid steps to avoid aliasing the sampled XC potential.
    shift = np.array([1, 2, 3]) * half / 16
    data = Path(__file__).resolve().parents[2] / "tests/data/pw"
    providers = [atv.pw.UpfPseudopotential(str(data / name)) for name in ("Si_no_f.upf", "C.pbe-hgh.UPF")]
    pw = atv.pw.PW(potentials=providers, ecut_ry=20, xc="PBE", rounded_pw92=True)
    pw.set_grid([32] * 3)
    pw.set_mixing(0.4)
    pw.set_convergence(1e-9)
    pw.set_max_iter(100)
    projection = atv.pw.ProjectedBands()
    original = projection.compute(pw, system.frame())
    moved = projection.compute(pw, system.swapped(0, 1).moved(shift).frame())
    assert moved.atomic_numbers == [6] * 4 + [14] * 4
    check("site_populations", abs(moved.populations - original.populations[:, ::-1]), 1e-4, "e")
    # The Gamma valence triplet can rotate. Sum its weights at fixed site and harmonic.
    for result in (original, moved):
        assert np.ptp(result.eigenvalues_ha[0, 0, 1:]) < 5e-7
    expected = np.add.reduceat(original.weights[0, 0], [0, 1], axis=0).reshape(2, 2, 4)
    actual = np.add.reduceat(moved.weights[0, 0], [0, 1], axis=0).reshape(2, 2, 4)
    check("orbital_weights", abs(actual - expected[:, ::-1]), 1e-4, "1")
