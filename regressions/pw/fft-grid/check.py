"""Replay the unequal-grid Si2 pin through the public PW interface."""

import json
import re
from pathlib import Path

import molpy
import numpy as np
from atomiverse.pw import PW, GthPseudopotential

from tools.qe_oracle.pin_periodic_dispersion import LIMITS, digest, load, maxima


def main():
    pin = load(Path(__file__).with_name("pins.jsonl"))["si2-skew"]
    deck = Path("tools/qe_oracle/inputs/pw-fft-grid/si2-skew.in")
    pseudo = Path(
        "regressions/pw/pbe-family/qe-inputs/si2-rks-pbesol/Si_GTH_PBE_q4.gth"
    )
    for path in (deck, pseudo):
        if digest(path) != pin["sha256"][path.name]:
            raise ValueError(f"{path.name} differs from the pinned QE input")

    text = deck.read_text()
    dimensions = dict(re.findall(r"\b(nr[123]s?)\s*=\s*(\d+)\b", text))
    grid = tuple(int(dimensions[f"nr{i}"]) for i in range(1, 4))
    if grid != tuple(int(dimensions[f"nr{i}s"]) for i in range(1, 4)):
        raise ValueError("QE dense and smooth FFT grids differ")

    lines = text.splitlines()
    cell = np.loadtxt(
        lines, skiprows=lines.index("CELL_PARAMETERS angstrom") + 1, max_rows=3
    )
    positions = np.loadtxt(
        lines,
        skiprows=lines.index("ATOMIC_POSITIONS angstrom") + 1,
        max_rows=2,
        usecols=(1, 2, 3),
    )
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    # QE lists one lattice vector per row. Frame stores them as columns.
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.T.tolist()))
    np.testing.assert_array_equal(frame.box.matrix, cell.T)
    atoms = molpy.Block()
    for key, values in zip("xyz", positions.T):
        atoms.insert(key, values.copy())
    atoms.insert("atomic_number", np.full(2, 14, dtype=np.uint32))
    atoms.insert("mass", np.full(2, 28.0855))
    frame["atoms"] = atoms

    pw = PW(
        potentials=[GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=8, k_mesh=1, xc="PBE"
    )
    pw.fft_grid = grid
    pw.smearing = "none"
    pw.tol = 1e-9
    pw.max_iter = 200
    initial = pw.run(frame)
    forces = np.asarray(pw.forces(frame)) * (0.529177210903 / 27.211386245988)
    first = pw.last_result
    stress = np.asarray(pw.stress(frame))
    second = pw.last_result
    if not (initial.converged and first.converged and second.converged):
        raise RuntimeError(f"Unconverged PW solve: {initial}, {first}, {second}")

    actual = {
        "energy": first.energy_ha,
        "forces": forces.flatten().tolist(),
        "stress": stress.tolist(),
    }
    errors = maxima(actual, pin)
    delta = {
        key: (np.asarray(value) - pin[key]).tolist() for key, value in actual.items()
    }
    print(
        json.dumps(
            {
                "qe": pin["version"],
                "grid": list(pw.fft_grid),
                "iterations": [initial.iterations, first.iterations, second.iterations],
                "actual": actual,
                "stress_energy_ha": second.energy_ha,
                "delta": delta,
                "max_abs": errors,
            },
            allow_nan=False,
        )
    )
    np.testing.assert_allclose(initial.energy_ha, first.energy_ha, rtol=0, atol=1e-9)
    np.testing.assert_allclose(second.energy_ha, first.energy_ha, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        second.energy_ha, pin["energy"], rtol=0, atol=LIMITS["energy"]
    )
    for key, error in errors.items():
        if error > LIMITS[key]:
            raise AssertionError(f"{key}: {error} exceeds {LIMITS[key]}")


if __name__ == "__main__":
    main()
