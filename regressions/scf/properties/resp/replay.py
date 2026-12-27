"""Compare public RESP fits with AmberTools qout in elementary charges."""

import argparse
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
    if not esp.exists():
        esp = esp.with_suffix(".esp.gz")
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


def check(pin, args, charges, cpu):
    q = np.asarray(charges)
    expected = np.asarray(cpu)
    diff = abs(q - expected)
    rel = diff / np.where(expected == 0, 1, abs(expected))
    print(
        json.dumps(
            {
                "case": pin["case"],
                "backend": "cpu" if charges is cpu else "cuda",
                "ambertools": pin["ambertools"],
                "qwt": pin["qwt"],
                "ihfree": pin["ihfree"],
                "charges": charges,
                "cpu": cpu,
                "amber_errors": abs(q - pin["charges"]).tolist(),
                "cpu_relative": rel.tolist(),
                "max_error": max(abs(q - pin["charges"])),
                "max_relative": max(rel),
                "total_error": abs(sum(charges) - args[-1]),
            }
        ),
        flush=True,
    )
    np.testing.assert_allclose(q, pin["charges"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(sum(charges), args[-1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(q, expected, rtol=1e-9, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    options = parser.parse_args()
    if options.cuda:
        from atomiverse.scf import CudaRESPCharges

    water = {}
    for line in (CASES / "pins.jsonl").read_text().splitlines():
        pin = json.loads(line)
        case = pin["case"]
        args = inputs(case)
        settings = {"qwt": pin["qwt"], "ihfree": bool(pin["ihfree"])}
        cpu = RESPCharges(**settings).fit_potential(*args)
        check(pin, args, cpu, cpu)
        q = cpu
        if options.cuda:
            q = CudaRESPCharges(**settings).fit_potential(*args)
            check(pin, args, q, cpu)
        if case.startswith("water"):
            water[case] = np.array(q)
    for control in ("water_free", "water_all"):
        if max(abs(water[control] - water["water"])) <= 1e-5:
            raise AssertionError(f"{control} failed to distinguish default RESP")
