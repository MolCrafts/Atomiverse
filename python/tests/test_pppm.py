"""Public PPPM mesh selection and reuse in a changing cell."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_KSPACE", "ATV_BUILD_MD")

from atomiverse.longrange import CoulLong, KSpacePPPM
from atomiverse.md import MD
from atomiverse.neighbor import NeighborList


@pytest.fixture
def ions():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.from_lengths_tilts([12, 13, 14], [2.1, -1.7, 1.3])
    atoms = molpy.Block()
    for key, coords in zip("xyz", ([2.0, 7.0], [3.0, 6.0], [4.0, 9.0])):
        atoms.insert(key, np.array(coords))
        atoms.insert("v" + key, np.zeros(2))
    atoms.insert("mass", np.ones(2))
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
    atoms.insert("charge", np.array([1.0, -1.0]))
    frame["atoms"] = atoms
    return frame


@pytest.mark.parametrize(
    "requested, resolved",
    [
        ((20, 21, 22), (20, 24, 24)),
        ((5, 5, 5), (6, 6, 6)),
    ],
)
def test_from_accuracy_resolves_fixed_mesh(ions, requested, resolved):
    p = KSpacePPPM.from_accuracy(
        ions, 1e-4, 3.4, units="lj", order=5, alpha=0.62, mesh=requested
    )
    assert (p.order, p.alpha, tuple(p.mesh)) == (5, 0.62, resolved)


def test_deform_continues_with_selected_grid(ions):
    p = KSpacePPPM.from_accuracy(ions, 1e-4, 3.4, order=5, units="lj")
    for chunks in ((2,), (1, 1, 0)):
        frame = ions.copy()
        md = MD(device="cpu", dt=0.001, units="lj")
        md.set_neighbor(NeighborList(3.4, 0.3))
        md.set_evaluator(CoulLong(p.alpha, 3.4))
        md.set_evaluator(p)
        md.set_deform("erate", 1.0, 0.001, axis=0)
        for steps in chunks:
            md.run(frame, steps)
        np.testing.assert_allclose(
            frame.box.matrix[0], np.array([12, 2.1, -1.7]) * 1.002, rtol=1e-12
        )
        if len(chunks) == 1:
            expected = frame.meta["energy"]
        else:
            assert frame.meta["energy"] == pytest.approx(expected, rel=1e-12)
