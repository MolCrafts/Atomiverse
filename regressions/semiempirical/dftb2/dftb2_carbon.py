"""Check displaced diamond against the DFTB+ 26.1 multi-k pin."""

import hashlib
import json

import molpy
import numpy as np

from dftb2_k import DECK, HERE, method


def diamond_cell(repeat):
    # Shift the second fcc sublattice so that forces are nonzero.
    fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    basis = np.vstack((fcc, fcc + 0.25)) * 3.567
    basis[4:, 0] += 0.01
    origins = np.indices((repeat,) * 3).reshape(3, -1).T * 3.567
    xyz = (origins[:, None, :] + basis).reshape(-1, 3)
    atoms = dict(zip("xyz", xyz.T.copy()))
    atoms["atomic_number"] = np.full(len(xyz), 6, dtype=np.uint32)
    frame = molpy.Frame({"atoms": atoms})
    length = 3.567 * repeat
    frame.box = molpy.Box.cube(length)
    frame.meta["units_style"] = "electronic"
    return frame


def main():
    pin = json.loads((HERE / "dftb2-carbon-energy.json").read_text())
    for suffix in ("hsd", "gen"):
        path = DECK.with_name("diamond." + suffix)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pin["sha256"][path.name]
    frame = diamond_cell(4)
    d = method()
    d.k_mesh = (2, 2, 2)
    forces = d.forces(frame)
    ref = np.reshape(pin["forces_eV_A"], (512, 3))
    np.testing.assert_allclose(forces, ref, atol=1e-5, rtol=0)
    energy = d.last_energy()
    assert abs(energy - pin["unscaled_eV"]) > 1e-6
    np.testing.assert_allclose(energy, pin["energy_eV"], atol=1e-6, rtol=0)
    assert d.last_scc_residual() <= d.scc_tol
    np.testing.assert_allclose(
        d.last_mulliken_dq(), -np.array(pin["charges"]), atol=1e-11, rtol=0
    )
    # Neutral equivalent sites make the SCC potential vanish.
    terms = [d.last_e_band(), d.last_e_scc(), d.last_e_rep()]
    np.testing.assert_allclose(
        terms,
        np.array([pin["h0_Ha"], pin["scc_Ha"], pin["repulsive_Ha"]]) * pin["eV_per_Ha"],
        atol=1e-6,
        rtol=0,
    )
    stress = np.asarray(d.stress(frame))[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
    tensor = np.reshape(pin["stress_eV_A3"], (3, 3), order="F")
    np.testing.assert_allclose(stress, tensor, atol=1e-5, rtol=0)
    np.testing.assert_allclose(d.last_energy(), pin["energy_eV"], atol=1e-6, rtol=0)
    assert d.last_scc_residual() <= d.scc_tol
    print(
        json.dumps(
            dict(
                program=pin["program"],
                atoms=512,
                energy_error_eV=energy - pin["energy_eV"],
                unscaled_error_eV=energy - pin["unscaled_eV"],
                terms_eV=terms,
                max_force_error_eV_A=np.max(abs(forces - ref)),
                stress_eV_A3=stress.tolist(),
                max_stress_error_eV_A3=np.max(abs(stress - tensor)),
                residual=d.last_scc_residual(),
                iterations=d.last_scc_iterations(),
            )
        )
    )


if __name__ == "__main__":
    main()
