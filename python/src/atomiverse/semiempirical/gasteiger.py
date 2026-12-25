"""Graph-based Gasteiger–Marsili partial charges."""

import math
import operator

import molpy
import numpy as np
from molpy.ff.charge import GasteigerModel


class GasteigerCharges:
    """Assign PEOE charges to one connected molecule with explicit hydrogens.

    Pass the integer molecular charge in e as ``charge`` or supply formal charges
    on the graph (absent formal charges count as zero). The GAS type seeds
    must agree with that total. Charges are never rescaled.
    """

    def __init__(self, charge: int | None = None, *, device: str = "cpu"):
        if device != "cpu":
            raise ValueError(f"GasteigerCharges does not support device {device!r}")
        self._charge = None if charge is None else operator.index(charge)
        self._model = GasteigerModel()

    def assign(self, molecule: molpy.Atomistic) -> np.ndarray:
        """Return owned float64 charges in e, preserving graph order and annotations."""
        if not isinstance(molecule, molpy.Atomistic):
            raise TypeError("GasteigerCharges.assign expects a molpy.Atomistic graph")
        if not molecule.n_bonds or molecule.topology().n_components != 1:
            raise ValueError("GasteigerCharges requires one connected graph with explicit bonds")
        expected = molecule.net_formal_charge() if self._charge is None else self._charge
        charges = np.array(self._model.assign(molecule), dtype=np.float64, copy=True)
        if charges.shape != (molecule.n_atoms,) or not np.isfinite(charges).all():
            raise ValueError("GasteigerCharges requires one finite charge per atom")
        total = math.fsum(charges)
        if abs(total - expected) > 1e-10:
            raise ValueError(f"GAS charges sum to {total:g} e, expected {expected} e")
        return charges
