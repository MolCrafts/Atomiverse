"""Public all-electron restricted GAPW boundary."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from gapw_rks_reference import WATER_4A

skip_module_unless("ATV_BUILD_GPW")


def hydrogen(numbers=(1, 1)):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(3.5)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for key, values in zip("xyz", ([1.25, 2.0], [1.7, 1.7], [1.75, 1.75]), strict=True):
        atoms.insert(key, np.array(values))
    frame["atoms"] = atoms
    return frame


@pytest.mark.parametrize("args", [(0,), (np.inf,), (600.0, 0.0), (600.0, 1e-10, 0)])
def test_constructor_rejects_invalid_limits(args):
    with pytest.raises(ValueError, match="positive"):
        atv.gpw.GapwRks(*args)


def test_build_invalidates_composition_on_failure():
    m = atv.gpw.GapwRks()
    f = hydrogen()
    m.build(f)
    with pytest.raises(ValueError, match="even"):
        m.build(hydrogen((8, 1)))
    with pytest.raises(ValueError, match="build"):
        m.calc_energy(f)
    with pytest.raises(ValueError, match="H, C or O"):
        m.build(hydrogen((7, 7)))


def test_calc_energy_preserves_frame_on_failed_scf():
    f = hydrogen()
    f.meta["energy"] = 42.0
    m = atv.gpw.GapwRks(600, max_iter=1)
    m.build(f)
    with pytest.raises(RuntimeError, match="converge"):
        m.calc_energy(f)
    assert f.meta["energy"] == 42.0


def test_calc_energy_counts_closed_shell_and_publishes_ev():
    f = hydrogen()
    m = atv.gpw.GapwRks(600)
    m.build(f)
    result = m.calc_energy(f)
    assert result.converged
    assert len(result.occupied_ha) == 1
    assert abs(result.trace_ps - 2.0) < 1e-10
    assert abs(result.electrons_grid - 2.0) < 1e-6
    assert f.meta["energy"] == pytest.approx(27.211386 * result.energy_ha, rel=1e-7)
    with pytest.raises(AttributeError):
        result.trace_ps = 0


def test_calc_energy_matches_periodic_water():
    # CP2K 2026.2 GAPW PBE DZVP-ALL/ALL, EPS_SCF 1e-8, four grids 600/60 Ry.
    # See WATER_4A for quadrature, projector thresholds and the output lines.
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(4.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    xyz = np.array([[2.0, 2.0, 2.0], [1.98, 2.78, 1.42], [1.89, 1.26, 1.38]])
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms

    method = atv.gpw.GapwRks(600, 1e-8)
    method.build(frame)
    result = method.calc_energy(frame)
    energy, levels = WATER_4A
    assert result.converged
    assert abs(result.energy_ha - energy) <= 1e-5
    assert len(result.occupied_ha) == len(levels)
    # The spread of the errors is the maximum over all pairwise splittings.
    assert np.ptp(np.asarray(result.occupied_ha) - levels) <= 1e-5
    assert abs(result.trace_ps - 10) <= 1e-6
    assert abs(result.electrons_grid - 10) <= 1e-6
