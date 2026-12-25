"""Graph-based Gasteiger–Marsili partial charges."""

import copy
import math
import operator

import molpy
import numpy as np
from molpy.ff.charge import GasteigerModel
from molpy.ff.typifier import AtdTypifier

from atomiverse._binding import require_cpp


class GasteigerCharges:
    """Assign PEOE charges to one connected molecule with explicit hydrogens.

    Pass the integer molecular charge in e as ``charge`` or supply formal charges
    on the graph (absent formal charges count as zero). The GAS type seeds
    must agree with that total. Charges are never rescaled.
    """

    def __init__(self, charge: int | None = None, *, device: str = "cpu"):
        if device not in ("cpu", "cuda"):
            raise ValueError(f"GasteigerCharges does not support device {device!r}")
        self._charge = None if charge is None else operator.index(charge)
        self._equalize = None
        if device == "cuda":
            self._equalize = getattr(require_cpp(), "_cuda_gasteiger", None)
            if self._equalize is None:
                raise ValueError("CUDA Gasteiger assignment is unavailable in this build")
            self._model = AtdTypifier(parameter_set="gas")
        else:
            self._model = GasteigerModel()

    def assign(self, molecule: molpy.Atomistic) -> np.ndarray:
        """Return owned float64 charges in e, preserving graph order and annotations."""
        if not isinstance(molecule, molpy.Atomistic):
            raise TypeError("GasteigerCharges.assign expects a molpy.Atomistic graph")
        if not molecule.n_bonds or molecule.topology().n_components != 1:
            raise ValueError("GasteigerCharges requires one connected graph with explicit bonds")
        expected = molecule.net_formal_charge() if self._charge is None else self._charge
        if self._equalize is None:
            values = self._model.assign(molecule)
        else:
            # Match GasteigerModel's connectivity perception on an untyped copy.
            work = copy.copy(molecule)
            work.clear_atom_property("type")
            for bond in work.bonds:
                if "type" in bond:
                    del bond["type"]
            try:
                typed = self._model.typify(work)
            except ValueError as error:
                raise ValueError(f"GAS atom type assignment failed: {error}") from error
            frame = typed.to_frame()
            bonds = frame["bonds"]
            values = self._equalize(
                list(map(str, frame["atoms"]["type"])),
                list(map(int, bonds["atomi"])),
                list(map(int, bonds["atomj"])),
            )
        charges = np.array(values, dtype=np.float64, copy=True)
        if charges.shape != (molecule.n_atoms,) or not np.isfinite(charges).all():
            raise ValueError("GasteigerCharges requires one finite charge per atom")
        total = math.fsum(charges)
        if abs(total - expected) > 1e-10:
            raise ValueError(f"GAS charges sum to {total:g} e, expected {expected} e")
        return charges
