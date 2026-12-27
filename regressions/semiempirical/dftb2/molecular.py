"""Replay molecular SCC-DFTB2 pins through the public Python API."""

import argparse
import json
from itertools import product
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

from tools.tb_oracle.pin_dftb2_k import HA, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "tools/tb_oracle/inputs/dftbplus/molecular"


def cluster(geo):
    data = np.loadtxt(geo, skiprows=2)
    numbers = np.array(
        [
            {"C": 6, "H": 1, "O": 8, "N": 7}[x]
            for x in geo.read_text().splitlines()[1].split()
        ],
        dtype=np.uint32,
    )[data[:, 1].astype(int) - 1]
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
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda", action="store_true", help="also check FP64 CUDA parity"
    )
    args = parser.parse_args()
    # Total energy [Ha] from detailed.out, DFTB+ 26.1.
    for case, sk, hartree, bound in (
        ("h2_mio_scc", av.DftbSkSet.mio, -0.6749509324, 1e-3),
        ("h2o_mio_scc", av.DftbSkSet.mio, -4.0776668457, 1e-4),
        ("ch4_3ob_dftb2", av.DftbSkSet.threeob, -3.2291103259, 0.05),
    ):
        method = av.DFTB2(sk)
        method.boundary = av.DftbBoundary.cluster
        method.scc_tol = 1e-10
        frame = cluster(ROOT.parent / case / "geo.gen")
        method.run(frame)
        np.testing.assert_allclose(
            method.last_energy(), hartree * HA, atol=bound, rtol=0
        )
        if case == "h2o_mio_scc":
            forces = np.asarray(method.forces(frame)).copy()
            for atom, axis in [(0, 0), (1, 1)]:
                energies = []
                for delta in [-1e-4, 1e-4]:
                    shifted = cluster(ROOT.parent / case / "geo.gen")
                    shifted["atoms"]["xyz"[axis]][atom] += delta
                    method.run(shifted)
                    energies.append(method.last_energy())
                np.testing.assert_allclose(
                    forces[atom, axis],
                    (energies[0] - energies[1]) / 2e-4,
                    atol=1e-5,
                    rtol=0,
                )
    expected = set(product(("mio", "threeob"), ("formamide.gen", "protonated.gen")))
    for line in (HERE / "molecular.jsonl").read_text().splitlines():
        pin = json.loads(line)
        geo = ROOT / pin["geometry"]
        for path in (geo, ROOT / "dftb_in.hsd"):
            assert digest(path) == pin["sha256"][path.name]
        expected.remove((pin["sk"], geo.name))
        for device in ("cpu", "cuda") if args.cuda else ("cpu",):
            options = {"device": device} if device == "cuda" else {}
            frame = cluster(geo)
            method = av.DFTB2(
                getattr(av.DftbSkSet, pin["sk"]), charge=pin["charge"], **options
            )
            method.boundary = av.DftbBoundary.cluster
            method.scc_tol = 1e-11
            method.max_scc = 100
            method.run(frame)
            energy = method.last_energy()
            forces = np.ravel(method.forces(frame)).copy()
            charges = -np.array(method.last_mulliken_dq())
            assert method.last_scc_residual() <= method.scc_tol
            print(
                device,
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
                np.testing.assert_allclose(
                    forces, ref["forces_eV_A"], atol=1e-5, rtol=0
                )
                np.testing.assert_allclose(charges, ref["charges_e"], atol=1e-7, rtol=0)
            results = (energy, method.last_energy(), forces, charges)
            if device == "cpu":
                baseline = results
            else:
                for actual, cpu in zip(results, baseline, strict=True):
                    np.testing.assert_allclose(actual, cpu, atol=0, rtol=1e-9)

    assert not expected


if __name__ == "__main__":
    main()
