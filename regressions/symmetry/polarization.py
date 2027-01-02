"""Crystal polarization modulo the polarization quantum."""

import atomiverse as atv
import numpy as np
from catalog import GpwBerry, cases
from methods.pw import silicon_pw
from model import Case
from systems import hydrogen_cell, silicon_cell


class Berry(Case):
    name = "berry"
    needs = ("ATV_BUILD_PW",)


@cases("row", [Berry()])
def test_neutral_crystal_polarization_survives_translation_and_exchange(row, check):
    system = silicon_cell()
    # Keep the distorted Si pair inside the insulating regime.
    system.xyz[1] = system.cell @ [0.25, 0.25, 0.255]
    method = silicon_pw(system.volume)
    berry = atv.pw.BerryPolarization()
    berry.set_strings(2, 4)

    def polarization(geometry):
        result = berry.compute(method, geometry.frame())
        assert result.scf_converged
        return np.asarray(result.p_frac)

    initial = polarization(system)
    for label, geometry in (("translation", system.moved([0.37, -0.21, 0.53])), ("exchange", system.swapped(0, 1))):
        delta = polarization(geometry) - initial
        # Restricted Si has even ionic valence and a quantum of 2 e.
        check(label, abs(delta - 2 * np.rint(delta / 2)), 1e-4, "e")


@cases("row", [GpwBerry()])
def test_neutral_polarization_is_translation_invariant_modulo_the_quantum(row, check):
    system = hydrogen_cell()
    initial = row.polarization(system)
    # One H crosses the top face, shifting the branch of the ionic term.
    translated = row.polarization(system.moved([0.0, 0.0, 2.8]))
    delta = (translated.p_frac[2] - initial.p_frac[2]) / initial.quantum
    check("translation", abs(delta - round(delta)), 1e-5, "quantum")
