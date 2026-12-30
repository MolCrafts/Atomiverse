"""Shell projections of the SCF orbitals returned by gpw.Dos.compute."""

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_GPW")


def test_compute_complex_mesh_cap_and_ownership():
    from test_gpw import hydrogen

    frame = hydrogen()
    method = atv.gpw.GpwDft([atv.gpw.Kind(1, "DZVP-MOLOPT-GTH", "GTH-PBE-q1")], 80, "PBE")
    method.set_k_points(atv.gpw.KPointList([(0, 0, 0), (0.25, 0, 0)], weights=[1, 3]))
    method.build(frame)
    dos = atv.gpw.Dos()
    dos.set_k_points(None)
    assert not dos.shell_projection
    plain = dos.compute(method, frame)
    assert not plain.shell_dos and not plain.shell_weights and not plain.shell_channels
    dos.set_shell_projection(True)
    dos.set_n_bands(2)
    dos.set_energy_axis(101, (-1, 1))
    result = dos.compute(method, frame)
    assert result.k_weights == [0.25, 0.75]
    assert result.shell_channels == [[1, 0], [1, 1]]
    np.testing.assert_allclose(
        result.eigenvalues_ha, [[row[:2] for row in plain.eigenvalues_ha[0]]], atol=1e-10, rtol=0
    )
    assert result.scf_converged and result.nspin == 1 and result.n_kpts == 2
    assert np.shape(result.shell_weights) == (1, 2, 2, 2)
    assert np.shape(result.shell_dos) == (1, 2, 101)
    assert (result.energy_ha[0], result.energy_ha[-1]) == (-1, 1)
    assert np.min(result.shell_weights) >= 0
    np.testing.assert_allclose(np.sum(result.shell_weights, axis=-1), 1, atol=1e-10, rtol=0)
    states = np.sum(result.shell_weights[0], axis=(1, 2))
    assert 2 * np.dot(result.k_weights, states) == pytest.approx(4, rel=1e-10)
    total = np.sum(result.shell_dos[0], axis=0)
    assert np.all(abs(total - result.dos) <= 1e-10 * np.maximum(1, result.dos))
    dos.set_n_bands(None)
    assert dos.compute(method, frame).n_bands > 2
    assert result.n_bands == 2
    with pytest.raises(AttributeError):
        result.shell_weights = []
    method.set_max_iter(1)
    method.build(frame)
    with pytest.raises(RuntimeError, match="converged"):
        dos.compute(method, frame)
