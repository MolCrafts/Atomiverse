"""Replay standalone open-shell AM1. Closed shells have their own python_nddo.py."""
import argparse
import json
from pathlib import Path
import sys

import atomiverse as av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_nddo_checks import Z, check_pin, frame_for, near

ARCHIVE = Path(__file__).resolve().parents[3] / "tools/tb_oracle/inputs/mopac"


def replay(name, pin, mult, device):
    if device == "cuda":
        reference = replay(name, pin, mult, "cpu")
    samples = []
    pinned = "alpha" in pin
    steps = ["cold forces", "cold run", "warm run", "warm forces"]
    if pinned:
        steps.append("restored forces")
    for step in [*steps, "retry forces"]:
        if step.startswith("cold"):
            frame = frame_for(pin)
            method = av.AM1(multiplicity=mult, device=device,
                            max_iter=1000000 if name == "H" else 1000,
                            density_tol=1e-10, energy_tol=1e-12)
        elif step == "restored forces":
            displaced = frame_for(pin)
            displaced["atoms"]["x"][0] += 0.05
            with np.testing.assert_raises_regex(RuntimeError, "did not converge"):
                method.forces(displaced)
            assert method.has_density()

        if step == "retry forces":
            method = av.AM1(multiplicity=mult, device=device, max_iter=1,
                            density_tol=1e-10, energy_tol=1e-12)
            with np.testing.assert_raises_regex(RuntimeError, "did not converge"):
                method.forces(frame)
            assert not method.last_result().converged
            assert not method.has_density()
            print(json.dumps(dict(case=name, device=device, step="failed forces",
                                  converged=False, has_density=False)))
            if pinned:
                method.max_iter = 2
                with np.testing.assert_raises_regex(RuntimeError, "did not converge"):
                    method.run(frame)
                assert not method.has_density()
            method.max_iter = 1000
        if step.endswith("forces"):
            forces = method.forces(frame).copy()
            assert np.isfinite(forces).all()
        else:
            method.run(frame)
            forces = None
        assert method.has_density()
        result = method.last_result()
        assert result.converged
        energy = result.total_energy_ev
        charges = np.array(result.mulliken_charges)
        heat = result.heat_of_formation_kcal_mol
        populations = np.array([1 if e == "H" else Z[e] - 2 for e in pin["elements"]]) - charges
        if pinned:
            if step.startswith("cold"):
                assert result.iterations > 2
                method.max_iter = 2
            elif step != "retry forces":
                assert result.iterations <= 2
            check_pin(method, frame, pin, force=forces is not None)
            near(populations, pin["populations_e"], 1e-7)
            if forces is not None:
                near(forces, pin["forces_ev_angstrom"], 1e-5)
        else:
            # Fully occupied alpha space and no beta electrons give P = I.
            near(charges, np.zeros(len(pin["elements"])), 1e-10)
            if name == "H":
                near(energy, -11.396427, 1e-10)
                if forces is not None:
                    near(forces, np.zeros((1, 3)), 1e-10)
        if device == "cuda":
            ref_energy, ref_heat, ref_charges, ref_populations, ref_forces = reference[len(samples)]
            near(heat, ref_heat, 1e-6)
            near(populations, ref_populations, 1e-8)
            near(energy, ref_energy, 1e-8)
            near(charges, ref_charges, 1e-8)
            np.testing.assert_allclose(energy, ref_energy, rtol=1e-9, atol=0)
            if forces is not None:
                near(forces, ref_forces, 1e-7)
                nz = ref_forces != 0
                np.testing.assert_array_equal(forces[~nz], ref_forces[~nz])
                np.testing.assert_allclose(forces[nz], ref_forces[nz], rtol=1e-9, atol=0)
        samples.append((energy, heat, charges, populations, forces))
        print(json.dumps(dict(case=name, device=device, step=step,
                              alpha=pin.get("alpha", len(charges)), beta=pin.get("beta", 0),
                              density_limit=1e-13, energy_tol_ev=method.energy_tol,
                              converged=result.converged, has_density=method.has_density(),
                              oracle=pin.get("oracle_version", "analytic"), energy_ev=energy,
                              heat=result.heat_of_formation_kcal_mol, iterations=result.iterations,
                              charges=charges.tolist(), populations=populations.tolist(),
                              forces=None if forces is None else forces.tolist())))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    pins = json.loads((ARCHIVE / "uhf-23.2.5/pins.json").read_text())
    occupations = {"ch2": (4, 2), "ch3": (4, 3), "nh2": (4, 3), "aminoalkoxy": (16, 15),
                   "aminoperoxy": (19, 18)}
    assert pins.keys() == occupations.keys()
    if args.device == "cuda":
        # Only standalone AM1 admits the neutral CH2 triplet replayed below.
        with np.testing.assert_raises_regex(ValueError, "neutral closed-shell"):
            av.RM1(multiplicity=3, device="cuda")
        with np.testing.assert_raises_regex(ValueError, "zero charge"):
            av.AM1(charge=1, multiplicity=3, device="cuda")
        triplet = av.AM1(multiplicity=3, device="cuda")
        with np.testing.assert_raises_regex(ValueError, "requires more electrons"):
            triplet.run(frame_for(dict(elements=["H"], coordinates_angstrom=[[0, 0, 0]])))
        with np.testing.assert_raises_regex(ValueError, "electron parity"):
            triplet.run(frame_for(pins["ch3"]))
        large = pins["aminoperoxy"]
        with np.testing.assert_raises_regex(ValueError, "at most 32 orbitals"):
            triplet.run(frame_for(dict(elements=large["elements"] + ["H"],
                                       coordinates_angstrom=large["coordinates_angstrom"] + [[7, 1, 0]])))
        evaluation = av.Evaluate(device="cuda", units="metal").set_evaluator(triplet)
        with np.testing.assert_raises_regex(ValueError, "requires standalone run or forces"):
            evaluation.run(frame_for(pins["ch2"]))
    for name, pin in pins.items():
        assert (pin["alpha"], pin["beta"]) == occupations[name]
        replay(name, pin, 1 + pin["alpha"] - pin["beta"], args.device)
    for n, name in enumerate(("H", "H2"), 1):
        pin = dict(elements=["H"] * n, coordinates_angstrom=[[0, 0, 0], [0.9, 0, 0]][:n])
        replay(name, pin, n + 1, args.device)


if __name__ == "__main__":
    main()
