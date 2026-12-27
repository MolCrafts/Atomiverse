"""Replay molecular SCC-DFTB2 pins through the public Python API."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

from tools.tb_oracle.pin_dftb2_k import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "tools/tb_oracle/inputs/dftbplus/molecular"


def main():
    for line in (HERE / "molecular.jsonl").read_text().splitlines():
        pin = json.loads(line)
        geo = ROOT / pin["geometry"]
        for path in (geo, ROOT / "dftb_in.hsd"):
            assert digest(path) == pin["sha256"][path.name]
        data = np.loadtxt(geo, skiprows=2)
        numbers = np.array([6, 8, 7, 1], dtype=np.uint32)[data[:, 1].astype(int) - 1]
        frame = molpy.Frame(
            {
                "atoms": {
                    "atomic_number": numbers,
                    **dict(zip("xyz", data[:, 2:].T.copy())),
                }
            }
        )
        frame.box = molpy.Box.cube(20)
        frame.meta["units_style"] = "electronic"
        method = av.DFTB2(getattr(av.DftbSkSet, pin["sk"]), charge=pin["charge"])
        method.boundary = av.DftbBoundary.cluster
        method.scc_tol = 1e-11
        method.max_scc = 100
        method.run(frame)
        energy = method.last_energy()
        forces = np.ravel(method.forces(frame))
        charges = -np.array(method.last_mulliken_dq())
        assert method.last_scc_residual() <= method.scc_tol
        print(
            pin["program"],
            pin["sk"],
            geo.name,
            method.last_scc_iterations(),
            abs(energy - pin["energy_eV"]),
            max(abs(forces - pin["forces_eV_A"])),
            max(abs(charges - pin["charges_e"])),
        )
        for ref in (pin, pin["tight"]):
            np.testing.assert_allclose(
                [energy, method.last_energy()], ref["energy_eV"], atol=1e-6, rtol=0
            )
            np.testing.assert_allclose(forces, ref["forces_eV_A"], atol=1e-5, rtol=0)
            np.testing.assert_allclose(charges, ref["charges_e"], atol=1e-7, rtol=0)


if __name__ == "__main__":
    main()
