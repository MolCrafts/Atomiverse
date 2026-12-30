"""Public point-ion identity and PW species admission."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp

if hasattr(_cpp, "PW"):

    @pytest.mark.parametrize("z", [0, 119])
    def test_coulomb_ion_rejects_invalid_atomic_number(z):
        with pytest.raises(ValueError, match="atomic number"):
            atv.pw.CoulombIon(z)

    def test_coulomb_ion_has_immutable_nuclear_charge():
        ion = atv.pw.CoulombIon(atomic_number=2)
        assert isinstance(ion, atv.pw.NormConservingPotential)
        assert ion.atomic_number == ion.valence == 2
        with pytest.raises(AttributeError):
            ion.valence = 1
        with pytest.raises(AttributeError):
            ion.atomic_number = 1

    def test_build_matches_bare_ion_to_frame_species():
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        frame.box = molpy.Box.cube(4.0)
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array([2], dtype=np.uint32))
        for axis in "xyz":
            atoms.insert(axis, np.array([1.0]))
        frame["atoms"] = atoms
        atv.pw.PW(potentials=[atv.pw.CoulombIon(2)], ecut_ry=10).build(frame)
        with pytest.raises(ValueError, match="missing NC potential for Z=2"):
            atv.pw.PW(potentials=[atv.pw.CoulombIon(1)], ecut_ry=10).build(frame)
