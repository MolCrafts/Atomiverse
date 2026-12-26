"""Compare public RESP fits with AmberTools qout in elementary charges."""

import json
from pathlib import Path

import molpy
import numpy as np

from atomiverse.scf import RESPCharges

CASES = Path(__file__).resolve().parent


def inputs(case):
    deck = (CASES / f"{case}.in").read_text().splitlines()
    total, n = map(int, deck[6].split())
    species = [int(row.split()[0]) for row in deck[7 : 7 + n]]
    esp = CASES / f"{deck[0]}.esp"
    rows = np.loadtxt(esp, skiprows=1, max_rows=n)
    probes = np.loadtxt(esp, skiprows=1 + n)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electron"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(species, dtype=np.uint32))
    for name, column in zip("xyz", rows.T):
        atoms.insert(name, column.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(100.0)
    # LAMMPS electron style uses bohr and volts.
    return (
        (probes[:, 0] * 27.211386245988).tolist(),
        probes[:, 1:].tolist(),
        frame,
        total,
    )


if __name__ == "__main__":
    for line in (CASES / "pins.jsonl").read_text().splitlines():
        pin = json.loads(line)
        args = inputs(pin["case"])
        fit = RESPCharges(qwt=pin["qwt"], ihfree=bool(pin["ihfree"]))
        q = fit.fit_potential(*args)
        print(
            json.dumps(
                dict(
                    case=pin["case"],
                    ambertools=pin["ambertools"],
                    charges=q,
                    max_error=max(abs(np.subtract(q, pin["charges"]))),
                    total_error=abs(sum(q) - args[-1]),
                )
            ),
            flush=True,
        )
        np.testing.assert_allclose(q, pin["charges"], rtol=0, atol=1e-5)
        np.testing.assert_allclose(sum(q), args[-1], rtol=0, atol=1e-10)
