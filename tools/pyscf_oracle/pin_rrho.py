"""Print PySCF harmonic spectra and RRHO corrections for supplied Cartesian blocks."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyscf
from pyscf import gto
from pyscf.data import nist
from pyscf.hessian import thermo


def prepare(case):
    mol = gto.M(
        atom=list(zip(case["Z"], case["xyz"], strict=True)),
        unit="Angstrom",
        spin=case["multiplicity"] - 1,
        verbose=0,
    )
    np.testing.assert_array_equal(mol.atom_mass_list(isotope_avg=True), case["mass"])
    np.testing.assert_equal(mol.multiplicity, case["multiplicity"])
    # Each entry in the deck denotes a scalar times the Cartesian identity.
    blocks = np.asarray(case["blocks"])[..., None, None] * np.eye(3)
    return mol, blocks * (nist.BOHR**2 * nist.E_CHARGE / nist.HARTREE2J)


def analyze(case, mol, hessian):
    modes = thermo.harmonic_analysis(mol, hessian, imaginary_freq=False)
    result = thermo.thermo(
        SimpleNamespace(mol=mol, e_tot=0.0),
        modes["freq_au"],
        temperature=case["temperature"],
        pressure=case["pressure_bar"] * 1e5,
        qrrho=False,
        qrrho_enthalpy=False,
    )
    return modes["freq_wavenumber"], result


def pin(case):
    frequencies, result = analyze(case, *prepare(case))
    np.testing.assert_equal(result["sym_number"][0], case["sigma"])
    return {
        "pyscf": pyscf.__version__,
        "input": case,
        "units": {"xyz": "Angstrom", "mass": "amu", "blocks": "eV/Angstrom^2"},
        "frequency_cm1": frequencies.tolist(),
        "thermo": {
            key: [float(value), unit]
            for key, (value, unit) in result.items()
            if key in ("temperature", "pressure", "sym_number", "ZPE", "E0")
            or key.startswith(("E_", "H_", "S_", "G_"))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    for deck in json.loads(parser.parse_args().input.read_text()):
        print(json.dumps(pin(deck), allow_nan=False))
