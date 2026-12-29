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
        self._device = device
        self._charge = None if charge is None else operator.index(charge)
        self._equalize = None
        if device == "cuda":
            self._equalize = getattr(require_cpp(), "_cuda_gasteiger", None)
            if self._equalize is None:
                raise ValueError("CUDA Gasteiger assignment is unavailable in this build")
        self._typifier = AtdTypifier(parameter_set="gas")
        self._model = GasteigerModel() if device == "cpu" else None

    @property
    def device(self) -> str:
        """Backend of this assignment, ``"cpu"`` or ``"cuda"``."""
        return self._device

    def _expected_charge(self, molecule):
        topology = molecule.topology()
        if not molecule.n_bonds or topology.n_components != 1:
            raise ValueError("GasteigerCharges requires one connected graph with explicit bonds")
        # molpy collapses repeated edges when constructing the topology.
        if topology.n_bonds != molecule.n_bonds:
            raise ValueError("GasteigerCharges requires distinct bonds")
        return molecule.net_formal_charge() if self._charge is None else self._charge

    def _typed_frame(self, molecule):
        # Match GasteigerModel's connectivity perception on an untyped copy.
        work = copy.copy(molecule)
        work.clear_atom_property("type")
        for bond in work.bonds:
            if "type" in bond:
                del bond["type"]
        try:
            typed = self._typifier.typify(work)
        except ValueError as error:
            raise ValueError(f"GAS atom type assignment failed: {error}") from error
        return typed.to_frame()

    def _evaluate(self, driver, frame):
        """Use a private GAS type namespace and publish only validated charges."""
        from atomiverse.units import _reference

        molecule = molpy.Atomistic.from_frame(frame)
        charges = self._charges(molecule, driver)
        if "units_style" in frame.meta:
            reference = _reference(frame)
            args = reference._args() if reference else (None, "")
            charges *= require_cpp()._unit_scales("real", frame.meta["units_style"], *args)[2]
        frame["atoms"]["charge"] = charges

    def _charges(self, molecule, driver=None):
        expected = self._expected_charge(molecule)
        if self._equalize is not None:
            typed = self._typed_frame(molecule)
            bonds = typed["bonds"]
            equalize = self._equalize if driver is None else driver.run_gasteiger
            values = equalize(
                list(map(str, typed["atoms"]["type"])),
                list(map(int, bonds["atomi"])),
                list(map(int, bonds["atomj"])),
            )
        elif driver is None:
            values = self._model.assign(molecule)
        else:
            values = self._driver_charges(driver, self._typed_frame(molecule))

        charges = np.array(values, dtype=np.float64, copy=True)
        if charges.shape != (molecule.n_atoms,) or not np.isfinite(charges).all():
            raise ValueError("GasteigerCharges requires one finite charge per atom")
        total = math.fsum(charges)
        if abs(total - expected) > 1e-10:
            raise ValueError(f"GAS charges sum to {total:g} e, expected {expected} e")
        return charges

    @staticmethod
    def _driver_charges(driver, typed):
        atoms, bonds = typed["atoms"], typed["bonds"]
        gas_id = require_cpp()._gas_type_id
        work = molpy.Frame()
        # GAS is coordinate independent. Use the bridge to return physical
        # runs in e. A unitless LJ run has no physical charge conversion.
        work.meta["units_style"] = "lj" if driver.units_style == "lj" else "real"
        work["atoms"] = {
            **{key: np.asarray(atoms[key], dtype=np.float64) for key in ("x", "y", "z")},
            "type_id": np.array([gas_id(str(t)) for t in atoms["type"]], dtype=np.uint64),
        }
        work["bonds"] = {
            **{key: np.asarray(bonds[key], dtype=np.uint64) for key in ("atomi", "atomj")},
            "type_id": np.zeros(len(bonds["atomi"]), dtype=np.uint64),
        }
        driver.run(work)
        return work["atoms"]["charge"]

    def assign(self, molecule: molpy.Atomistic) -> np.ndarray:
        """Return owned float64 charges in e, preserving graph order and annotations."""
        if not isinstance(molecule, molpy.Atomistic):
            raise TypeError("GasteigerCharges.assign expects a molpy.Atomistic graph")
        return self._charges(molecule)
