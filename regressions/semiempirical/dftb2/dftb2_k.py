"""Compare public periodic SCC-DFTB2 solves to DFTB+ 26.1 in electronic units."""

import hashlib
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parents[2] / "tools/tb_oracle/inputs/dftbplus"
GEO = INPUTS / "dftb2-ewald-gamma/geo.gen"
DECK = INPUTS / "dftb2-kpoints/polar.hsd"


def water_cell(repeat=1):
    data = np.loadtxt(GEO, skiprows=2, max_rows=24)
    basis = np.loadtxt(GEO, skiprows=27)
    length = basis[0, 0]
    np.testing.assert_array_equal(basis, np.eye(3) * length)
    translations = np.indices((repeat,) * 3).reshape(3, -1).T @ basis
    xyz = (data[:, 2:] + translations[:, None, :]).reshape(-1, 3)
    z = np.tile(np.where(data[:, 1] == 1, 8, 1), len(translations)).astype(np.uint32)
    frame = molpy.Frame(
        {"atoms": {"atomic_number": z, **dict(zip("xyz", xyz.T.copy()))}}
    )
    frame.box = molpy.Box.cube(length * repeat)
    frame.meta["units_style"] = "electronic"
    return frame


def method(fold=True, cutoff=10.0):
    d = av.DFTB2(av.DftbSkSet.mio)
    d.boundary = av.DftbBoundary.lattice
    d.k_mesh = (3, 1, 1)
    d.k_time_reversal = fold
    d.scc_tol = d.ewald_accuracy = 1e-11
    d.max_scc = 200
    d.mix_beta = 0.3
    d.ewald_cutoff = cutoff
    return d


def main():
    pin = json.loads((HERE / "dftb2-k-pin.json").read_text())
    for path in (GEO, DECK):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pin["sha256"][path.name]
    frame = water_cell()
    energy = pin["energy_eV"]
    force = np.reshape(pin["forces_eV_A"], (24, 3))
    tensor = np.reshape(pin["stress_eV_A3"], (3, 3), order="F")
    for mode in ("simple", "symmetric"):
        low, high = pin[mode + "_xy_Ha"]
        xy = -(high - low) * pin["eV_per_Ha"] / (2e-4 * 7**3)
        np.testing.assert_allclose(xy, tensor[0, 1], rtol=0, atol=1e-5)
    results = []
    for fold, cutoff in [(True, 10.0), (False, 10.0), (True, 14.0)]:
        d = method(fold, cutoff)
        f = d.forces(frame)
        np.testing.assert_allclose(f, force, rtol=0, atol=1e-5)
        np.testing.assert_allclose(d.last_energy(), energy, rtol=0, atol=1e-6)
        assert d.last_scc_residual() <= d.scc_tol
        s = np.array(d.stress(frame))
        stress = s[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
        np.testing.assert_allclose(stress, tensor, rtol=0, atol=1e-5)
        np.testing.assert_allclose(d.last_energy(), energy, rtol=0, atol=1e-6)
        assert d.last_scc_residual() <= d.scc_tol
        assert max(map(abs, d.last_mulliken_dq())) > 0.1
        np.testing.assert_allclose(
            [d.last_e_scc(), d.last_e_rep()],
            np.array([pin["scc_Ha"], pin["repulsive_Ha"]]) * pin["eV_per_Ha"],
            atol=1e-3,
            rtol=0,
        )
        results.append(np.r_[d.last_energy(), f.ravel(), s])
        print(
            json.dumps(
                dict(
                    reference=pin["program"],
                    atoms=24,
                    fold=fold,
                    cutoff=cutoff,
                    energy_error=d.last_energy() - energy,
                    force_error=np.max(abs(f - force)),
                    stress_error=np.max(abs(stress - tensor)),
                    iterations=d.last_scc_iterations(),
                    residual=d.last_scc_residual(),
                    scc=d.last_e_scc(),
                    repulsive=d.last_e_rep(),
                )
            )
        )
    np.testing.assert_allclose(results[0], results[1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(results[0], results[2], rtol=0, atol=1e-7)
    d = method()
    d.k_mesh = (1, 1, 1)
    d.run(frame)
    for control in (d.last_energy(), pin["wrong_weights_eV"]):
        assert abs(control - energy) > 1e-6
    print(
        json.dumps(
            dict(
                reference=pin["program"],
                gamma_error=d.last_energy() - energy,
                wrong_weight_error=pin["wrong_weights_eV"] - energy,
            )
        )
    )


if __name__ == "__main__":
    main()
