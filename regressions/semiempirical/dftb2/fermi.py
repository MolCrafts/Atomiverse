"""Replay DFTB+ 26.1 molecular free energies, populations and analytic forces."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

HA = 27.211386245988
BOHR = 0.529177210903
KB = 1.380649e-23 / 1.602176634e-19


def molecule(row):
    xyz = np.asarray(row["xyz"], dtype=float)
    z = np.array([{"H": 1, "C": 6, "O": 8}[s] for s in row["symbols"]], dtype=np.uint32)
    frame = molpy.Frame(
        {"atoms": {"atomic_number": z, **dict(zip("xyz", xyz.T.copy()))}}
    )
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(float(np.ptp(xyz) + 20))
    method = av.DFTB2(
        getattr(av.DftbSkSet, row["sk"]), electronic_temperature=row["width"] * HA / KB
    )
    method.boundary = av.DftbBoundary.cluster
    method.scc_tol = row["scc_tol"]
    method.max_scc = 200
    return method, frame


def check(row):
    d, f = molecule(row)
    width = row["width"]
    for solve in (d.run, d.forces):
        forces = solve(f)
        assert d.last_scc_residual() <= d.scc_tol
        for key, value, tol in [
            ("F", f.meta["energy"] / HA, 1e-8),
            ("F", d.last_energy() / HA, 1e-8),
            ("U", d.internal_energy / HA, 1e-8),
            ("TS", width * d.entropy, 1e-8),
            ("entropy", d.entropy, 1e-8 / width if width else 0),
            ("charges", f["atoms"]["charge"], 1e-8),
            ("occupations", d.occupations, 1e-8),
            ("electrons", d.electron_count, 1e-8),
        ]:
            error = np.max(np.abs(np.asarray(value) - row[key]))
            print(row["program"], row["sk"], width, key, error)
            np.testing.assert_allclose(value, row[key], atol=tol, rtol=0)
    force = np.ravel(forces) * BOHR / HA
    print(row["program"], "force", max(abs(force - row["forces"])))
    np.testing.assert_allclose(force, row["forces"], atol=1e-7, rtol=0)


if __name__ == "__main__":
    records = list(
        map(json.loads, Path(__file__).with_suffix(".jsonl").read_text().splitlines())
    )
    assert max(r["TS"] for r in records) > 1e-4
    for row in records:
        check(row)
