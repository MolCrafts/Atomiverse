#!/usr/bin/env python3
"""AM1 semiempirical single point on methane: energy, ΔHf and Mulliken charges.

Demonstrates the always-available electronic-structure surface that needs
no optional build flag (AM1 ships on every wheel):

* ``single_point(frame, method)`` — one solve at one fixed geometry,
  the counterpart of C++ ``cpu::single_point``;
* the two result channels: the public ``molpy.Frame`` (total energy [eV]
  in ``frame.meta``, per-atom Mulliken charges [e] written back into the
  ``charge`` column) and the further results on the method's ``last_*()``
  entries (heat of formation, iteration count);
* what AM1 is for — a fitted NDDO model of the valence electrons, cheap
  enough to run interactively yet giving real partial charges.

The geometry is the tetrahedral CH4 the MOPAC AM1 pin was taken at (H at
±0.629118 Å per axis, i.e. C-H = 1.0897 Å); ``python/tests/semiempirical/test_am1.py``
grades these same charges against that pinned MOPAC reference. This script
only checks the physics that must hold for any neutral closed-shell
molecule, so it stays a demonstration and not a second copy of the pin.

MolCrafts stack only (molpy + numpy) — no ASE, no matplotlib. Headless,
single process, well under a second. It self-checks its own result and
**exits nonzero** when a check fails, so it can be smoke-run.

Run — development tree, extension built into ``build-py``::

    cd /path/to/Atomiverse
    PYTHONPATH="$PWD/build-py:$PWD/python/src" python examples/python/am1_ch4.py

Run — installed wheel (pure-Python phase 1, then the native phase 2)::

    pip install atomiverse
    python -m atomiverse config am1 --src /path/to/Atomiverse
    python -m atomiverse compile -j 8
    python -m atomiverse install
    python am1_ch4.py

Units: Å, eV, Hartree, kcal/mol, e.
"""

from __future__ import annotations

import sys

import atomiverse as atv
import molpy
import numpy as np

#: Tetrahedral CH4: carbon at the origin, the four hydrogens along the
#: body diagonals at ±_H per axis, giving C-H = sqrt(3)·_H = 1.0897 Å.
_H: float = 0.629118  # [Å]

#: Element symbols and masses of the five sites, C first.
_SYMBOLS: tuple[str, ...] = ("C", "H", "H", "H", "H")
_ATOMIC_NUMBERS: tuple[int, ...] = (6, 1, 1, 1, 1)
_MASSES: tuple[float, ...] = (12.011, 1.008, 1.008, 1.008, 1.008)  # [amu]

#: Isolation cell — AM1 is a molecular method, so the box only keeps the
#: frame well formed; nothing periodic happens in it.
_BOX: float = 20.0  # [Å]

#: Mulliken charges of a neutral molecule sum to zero by construction; the
#: only deviation is floating-point round-off in the population trace.
_TOL_NEUTRALITY: float = 1e-6  # [e]


def build_ch4_frame() -> molpy.Frame:
    """Tetrahedral methane as a ``molpy.Frame``.

    The ``atomic_number`` column [Z] is how the method knows which
    element's AM1 parameters to apply; ``mass`` is carried so the same
    frame could be handed to MD (Born-Oppenheimer dynamics) unchanged.

    @return A five-atom frame in a cubic cell of edge ``_BOX``.
    """
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, _H, -_H, -_H, _H], dtype=np.float64))
    atoms.insert("y", np.array([0.0, _H, -_H, _H, -_H], dtype=np.float64))
    atoms.insert("z", np.array([0.0, _H, _H, -_H, -_H], dtype=np.float64))
    atoms.insert("mass", np.array(_MASSES, dtype=np.float64))
    atoms.insert("atomic_number", np.array(_ATOMIC_NUMBERS, dtype=np.uint32))

    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(_BOX)
    return frame


def main() -> int:
    frame = build_ch4_frame()
    print("=== AM1 single point on CH4 (C-H = 1.0897 Å) ===")

    method = atv.semiempirical.AM1(charge=0)
    atv.single_point(frame, method)

    # Two views of the same solve: the frame carries the energy and charges,
    # the last_*() methods repeat them and add further results.
    energy_ev = frame.meta["energy"]
    frame_charges = np.asarray(frame["atoms"]["charge"], dtype=np.float64)
    # The checks below read last_charges(): those charges are always double,
    # while the frame column is StorageReal and is single precision on an
    # ATV_REAL_STORAGE=float wheel.
    charges = method.last_charges()
    result = method.last_result()
    levels = result.orbital_energies_ev
    occupations = result.occupations
    print("Orbital energies [eV]", levels)
    print("Occupations [e]", occupations)
    print(f"HOMO-LUMO gap     {result.homo_lumo_gap_ev:14.6f} eV")

    print(f"converged        : in {method.last_scc_iterations()} iterations")
    print(f"total energy     : {energy_ev:14.6f} eV")
    print(f"heat of formation: {method.last_heat_of_formation():14.6f} eV")
    print("Mulliken charges [e] (frame charge column):")
    for symbol, charge in zip(_SYMBOLS, frame_charges, strict=True):
        print(f"  {symbol:<2}  {charge:+.6f}")
    print(f"  sum {charges.sum():+.3e}")

    failures: list[str] = []
    if occupations.sum() != 8 or levels.shape != (8,) or not np.isfinite(result.homo_lumo_gap_ev):
        failures.append("Expected eight valence electrons and a finite gap in the eight methane orbitals")
    if not np.isfinite(energy_ev):
        failures.append(f"total energy is not finite: {energy_ev!r} eV")
    if not abs(charges.sum()) < _TOL_NEUTRALITY:
        failures.append(f"Mulliken charges of neutral CH4 sum to {charges.sum()!r} e, not 0 within {_TOL_NEUTRALITY} e")
    if not charges[0] < 0.0:
        # Carbon is the more electronegative partner in a C-H bond, so it
        # takes the negative end of the four bond dipoles.
        failures.append(f"carbon carries a non-negative charge: {charges[0]!r} e")

    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    if failures:
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
