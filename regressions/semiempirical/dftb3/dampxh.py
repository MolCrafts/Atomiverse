"""Check molecular 3ob through public Frame calls against DFTB+ 26.1."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parents[2] / "tools/tb_oracle/inputs/dftbplus/dftb3-dampxh"
BOHR = 1 / 1.8897261245650618
HA = 27.211386245988


def molecule(case, inputs=INPUTS):
    lines = (inputs / case / "geo.gen").read_text().splitlines()
    names = lines[1].split()
    count, kind = lines[0].split()
    data = np.loadtxt(lines[2 : 2 + int(count)])
    numbers = {"H": 1, "C": 6, "N": 7, "O": 8}
    z = [numbers[names[int(i) - 1]] for i in data[:, 1]]
    coords = data[:, 2:] / 0.529177249
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(z, dtype=np.uint32))
    for axis, values in zip("xyz", coords.T):
        atoms.insert(axis, values * BOHR)
    frame["atoms"] = atoms
    if kind == "S":
        cell = np.loadtxt(lines[-3:]).T * BOHR / 0.529177249
        frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    else:
        frame.box = molpy.Box.cube(100.0)
    return frame


def method(boundary=av.DftbBoundary.cluster):
    d = av.DFTB3(av.DftbSkSet.threeob, boundary)
    d.hubbard_du_ha = av.k3obHubbardDerivsHa
    d.scc_tol = 1e-10
    d.max_scc = 200
    return d


def check(pin="dampxh.tag", inputs=INPUTS, boundary=av.DftbBoundary.cluster):
    energies = {}
    passed = True
    for record in (HERE / pin).read_text().split("CASE ")[1:]:
        case = record.splitlines()[0]
        frame = molecule(case, inputs)
        d = method(boundary)
        d.run(frame)
        energies[case] = frame.meta["energy"]
        force = d.forces(frame)
        q = np.asarray(frame["atoms"]["charge"])
        energy = frame.meta["energy"]
        tags = record.split(":real:")
        ref_e = float(tags[1].splitlines()[1]) * HA
        ref_f = np.loadtxt(tags[2].splitlines()[1:-1]) * HA / BOHR
        ref_q = np.fromstring(" ".join(tags[3].splitlines()[1:]), sep=" ")
        assert q.shape == ref_q.shape and force.shape == ref_f.shape
        errors = dict(
            energy_ev=max(abs(energy - ref_e), abs(energies[case] - ref_e)),
            charge_e=max(abs(q - ref_q)),
            force_ev_a=np.max(abs(force - ref_f)),
            net_e=abs(q.sum()),
            net_ev_a=max(abs(force.sum(axis=0))),
        )
        print(
            json.dumps(
                dict(
                    case=case,
                    oracle="DFTB+ 26.1",
                    atoms=len(q),
                    iterations=d.last_scc_iterations(),
                    residual=d.last_scc_residual(),
                    **errors,
                )
            )
        )
        passed &= all(
            x <= limit
            for x, limit in zip(errors.values(), (1e-6, 1e-7, 1e-5, 1e-10, 1e-10))
        )
    assert passed, f"DFTB3 comparison failed for {pin}"
    return energies


if __name__ == "__main__":
    check()
