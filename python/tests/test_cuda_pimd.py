"""Public harmonic polymer dispatch and Frame ownership."""

import numpy as np
import pytest
from _domains import skip_module_unless
from atomiverse._binding import require_cpp

skip_module_unless("ATV_BUILD_PATH", "ATV_BUILD_MD")

from atomiverse.path import Pimd


def test_constructor_selects_only_requested_backend():
    with pytest.raises(ValueError, match="Unknown device"):
        Pimd(device="other")
    assert hasattr(Pimd(device="cpu"), "set_local_pile")
    if hasattr(require_cpp(), "_CudaPimd"):
        polymer = Pimd(steps_per_block=2**32, device="cuda")
        assert isinstance(polymer, require_cpp()._CudaPimd)
        assert not hasattr(polymer, "set_local_pile")
    else:
        with pytest.raises(ValueError, match="unavailable"):
            Pimd(device="cuda")


@pytest.mark.skipif(not hasattr(require_cpp(), "_CudaPimd"), reason="needs CUDA build")
def test_run_preserves_internal_spread_and_rejects_edits(argon_frame):
    x = np.array(argon_frame["atoms"]["x"], copy=True)
    radii = []
    for shift in (0.0, 1e15):
        atoms = argon_frame["atoms"]
        atoms.insert("x", x + shift)
        argon_frame["atoms"] = atoms
        polymer = Pimd(5, 1.5, 0.005, seed=29, units="lj", device="cuda")
        polymer.run(argon_frame, 1)
        polymer.run(argon_frame, 1)
        radii.append(polymer.radius_of_gyration_sq())
    np.testing.assert_allclose(radii, radii[0], rtol=1e-14, atol=0)
    atoms = argon_frame["atoms"]
    atoms.insert("x", x)
    argon_frame["atoms"] = atoms
    with pytest.raises(ValueError, match="same unchanged Frame"):
        polymer.run(argon_frame, 1)
