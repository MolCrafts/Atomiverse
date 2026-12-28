"""Isolate BJ, BJ+ATM and their difference from the same SCC baseline."""

import json

import atomiverse as av
import molpy
import numpy as np
from dftb2_k import HERE, INPUTS, method

BOHR = 0.529177210903
HA = 27.211386245988


def main():
    lines = (HERE / "atm-d3.jsonl").read_text().splitlines()
    for off, on in zip(lines[::2], lines[1::2], strict=True):
        bj, atm = json.loads(off), json.loads(on)
        name = bj["input"]
        assert atm["input"] == name and (bj["mode"], atm["mode"]) == ("off", "on")
        carbon = name == "benzene.gen"
        periodic = name.endswith(".gen")
        folder = "dftb2-atm" if carbon else "dftb2-dispersion-d3-periodic"
        path = INPUTS / folder / name
        n = int(path.read_text().split()[0])
        xyz = np.loadtxt(path, skiprows=2, max_rows=n, usecols=(-3, -2, -1))
        z = [6] * 6 + [1] * 6 if carbon else [8, 1, 1] * 2
        lengths = (
            np.loadtxt(path, skiprows=n + 3).diagonal()
            if periodic
            else np.full(3, 30.0)
        )
        values = []
        for enabled, triples in [(False, False), (True, False), (True, True)]:
            frame = molpy.Frame(
                {
                    "atoms": {
                        "atomic_number": np.array(z, dtype=np.uint32),
                        **dict(zip("xyz", xyz.T.copy())),
                    }
                }
            )
            frame.box = molpy.Box.ortho(lengths.tolist())
            frame.meta["units_style"] = "metal"
            d = method()
            d.k_mesh = (1, 1, 1)
            if not periodic:
                d.boundary = av.DftbBoundary.cluster
            d.d3_periodic = periodic
            d.d3 = enabled
            d.d3_atm = triples
            d.d3_cutoff = 60 * BOHR
            av.Evaluate(units="metal").set_evaluator(d).run(frame)
            assert 0 <= d.last_scc_residual() <= 1e-11
            f = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
            result = dict(energy=d.last_e_disp() / HA, gradient=-f.ravel() * BOHR / HA)
            if periodic:
                result["virial"] = (
                    -np.prod(lengths)
                    * np.array(d.last_stress())[[0, 3, 4, 3, 1, 5, 4, 5, 2]]
                    / HA
                )
            values.append(result)
        for i, j, p, q in [(1, 0, bj, None), (2, 0, atm, None), (2, 1, atm, bj)]:
            errors = {}
            for k, v in values[i].items():
                target = np.asarray(p[k]) - (np.asarray(q[k]) if q else 0)
                errors[k] = float(np.max(abs(v - values[j][k] - target)))
            print(
                json.dumps(
                    dict(
                        program="simple-dftd3 " + p["version"],
                        case=name,
                        mode="difference" if q else p["mode"],
                        errors=errors,
                    )
                )
            )
            assert errors["energy"] <= 1e-7 and errors["gradient"] <= 1e-6
            if periodic:
                assert errors["virial"] <= 1e-5


if __name__ == "__main__":
    main()
