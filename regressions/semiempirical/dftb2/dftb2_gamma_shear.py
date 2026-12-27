"""Verify Γ-point DFTB2 mechanical stress against DFTB+ 26.1."""

import hashlib
import json

import atomiverse as av
import numpy as np
from dftb2_k import GEO, HERE, method, water_cell


def main():
    pin = json.loads((HERE / "dftb2-gamma-shear.json").read_text())
    for path in (GEO, GEO.with_name("shear.hsd")):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pin["sha256"][path.name]
    tensor = np.reshape(pin["stress_eV_A3"], (3, 3), order="F")
    forces = np.reshape(pin["forces_eV_A"], (24, 3))
    for axes, i, j in (("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2)):
        low, high = pin[f"simple_{axes}_Ha"]
        shear = -(high - low) * pin["eV_per_Ha"] / (2e-4 * 7**3)
        np.testing.assert_allclose(shear, tensor[i, j], atol=1e-5, rtol=0)
        assert abs(2 * shear - tensor[i, j]) > 1e-5

    for call in ("forces", "stress", "Evaluate"):
        frame = water_cell()
        d = method()
        d.k_mesh = (1, 1, 1)
        if call == "Evaluate":
            frame.meta["units_style"] = "metal"
            av.Evaluate(units="metal").set_evaluator(d).run(frame)
            f = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
        elif call == "forces":
            f = d.forces(frame)
        else:
            np.testing.assert_array_equal(d.stress(frame), d.last_stress())
        np.testing.assert_allclose(d.last_energy(), pin["energy_eV"], atol=1e-6, rtol=0)
        assert 0 <= d.last_scc_residual() <= d.scc_tol
        assert max(map(abs, d.last_mulliken_dq())) > 0.1
        errors = {"energy_eV": abs(d.last_energy() - pin["energy_eV"])}
        if call != "stress":
            np.testing.assert_allclose(f, forces, atol=1e-5, rtol=0)
            errors["forces_eV_A"] = np.max(abs(f - forces))
        if call != "forces":
            s = np.asarray(d.last_stress())[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
            np.testing.assert_allclose(s, tensor, atol=1e-5, rtol=0)
            errors["stress_eV_A3"] = np.max(abs(s - tensor))
        print(
            json.dumps(
                dict(
                    reference=pin["program"],
                    atoms=24,
                    call=call,
                    iterations=d.last_scc_iterations(),
                    residual=d.last_scc_residual(),
                    max_errors=errors,
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
