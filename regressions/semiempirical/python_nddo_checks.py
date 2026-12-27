"""Shared native NDDO Python end-to-end checks, called by method cases.

Oracle data and method selection belong to each case. This module exercises
real SCF, public result channels and composition; it implements no solver.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np
from atomiverse._binding import _cpp

Z = {"H": 1, "C": 6, "N": 7, "O": 8}
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}


def frame_for(pin):
    frame, atoms = molpy.Frame(), molpy.Block()
    # Metal preserves the pins in eV and Å. The MD timestep is 0.01 fs in ps.
    frame.meta["units_style"] = "metal"
    xyz = np.asarray(pin["coordinates_angstrom"], dtype=np.float64)
    for axis, key in enumerate(("x", "y", "z")):
        atoms.insert(key, np.ascontiguousarray(xyz[:, axis]))
    for key in ("vx", "vy", "vz", "fx", "fy", "fz"):
        atoms.insert(key, np.zeros(len(xyz), dtype=np.float64))
    atoms.insert("atomic_number", np.array([Z[e] for e in pin["elements"]], dtype=np.uint32))
    atoms.insert("mass", np.array([MASS[e] for e in pin["elements"]], dtype=np.float64))
    frame["atoms"] = atoms
    frame.meta["units_style"] = "electronic"
    return frame


def columns(frame, keys):
    return np.column_stack([np.asarray(frame["atoms"][key]) for key in keys])


def near(actual, expected, tolerance):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)


def method_for(pin, device):
    return getattr(av, pin["method"])(max_iter=1000, density_tol=1e-10,
                                     energy_tol=1e-12, device=device)


def check_pin(method, frame, pin, force=True):
    result = method.last_result()
    assert result.converged
    near(frame.meta["energy"], pin["total_energy_ev"], 1e-6)
    near(result.total_energy_ev, pin["total_energy_ev"], 1e-6)
    near(result.mulliken_charges, pin["mulliken_charges_e"], 1e-7)
    near(result.heat_of_formation_kcal_mol, pin["heat_of_formation_kcal_mol"], 1e-6)
    near(np.asarray(frame["atoms"]["charge"]), result.mulliken_charges, 1e-12)
    if force:
        near(columns(frame, ("fx", "fy", "fz")), pin["forces_ev_angstrom"], 1e-5)
        near(np.asarray(result.forces_ev_a).reshape(-1, 3), pin["forces_ev_angstrom"], 1e-5)


def exhaust_budget(method, frame, budget):
    method.max_iter = budget
    before = columns(frame, ("fx", "fy", "fz")).copy()
    try:
        method.forces(frame)
    except (RuntimeError, ValueError) as error:
        assert "budget" in str(error).lower() or "iteration" in str(error).lower()
    else:
        raise AssertionError(f"unexpected convergence with budget {budget}")
    near(columns(frame, ("fx", "fy", "fz")), before, 0)
    if budget > 0:  # Zero is rejected during control validation, before SCF.
        result = method.last_result()
        assert not result.converged and result.iterations == budget
        assert len(result.forces_ev_a) == 0


def boundaries(pin, device):
    method, frame = method_for(pin, device), frame_for(pin)
    force = method.forces(frame)
    check_pin(method, frame, pin)
    # Each backend determines its own first converged iteration from a cold start.
    k = method.last_result().iterations
    assert k > 1
    cold = method_for(pin, device)
    exhaust_budget(cold, frame_for(pin), k - 1)
    assert not cold.has_density()
    # At k - 1 these fixtures already meet the energy pin despite the SCF failure.
    near(cold.last_result().total_energy_ev, pin["total_energy_ev"], 1e-6)
    if device == "cuda":
        near(cold.last_result().heat_of_formation_kcal_mol, pin["heat_of_formation_kcal_mol"], 1e-6)
    for budget in (k, k + 1):
        cold, fresh = method_for(pin, device), frame_for(pin)
        cold.max_iter = budget
        cold.forces(fresh)
        assert cold.last_result().iterations == k
        check_pin(cold, fresh, pin)
    print(f"PASS {device} {pin['method']} {pin['elements']} cold convergence k={k}")
    if device == "cuda":
        # Same absolute limits as the C++ NDDO CPU twin.
        cpu = method_for(pin, "cpu")
        cpu.forces(frame_for(pin))
        twin, result = cpu.last_result(), method.last_result()
        near(result.total_energy_ev, twin.total_energy_ev, 1e-8)
        near(result.heat_of_formation_kcal_mol, twin.heat_of_formation_kcal_mol, 1e-6)
        near(result.mulliken_charges, twin.mulliken_charges, 1e-8)
        near(result.forces_ev_a, twin.forces_ev_a, 1e-7)
        print(json.dumps({
            "method": pin["method"], "elements": pin["elements"],
            "density_tol": 1e-10,
            "heat_difference": result.heat_of_formation_kcal_mol - twin.heat_of_formation_kcal_mol,
            "charge_difference": (np.asarray(result.mulliken_charges) - twin.mulliken_charges).tolist(),
            "energy_difference": result.total_energy_ev - twin.total_energy_ev,
            "force_difference": (np.asarray(result.forces_ev_a) - twin.forces_ev_a).tolist(),
        }))
        np.testing.assert_allclose(result.total_energy_ev, twin.total_energy_ev,
                                   rtol=1e-9, atol=0, equal_nan=False)

        np.testing.assert_allclose(result.forces_ev_a, twin.forces_ev_a,
                                   rtol=1e-9, atol=0, equal_nan=False)

        # Forces are first order in the remaining density error. Use fresh
        # solves so neither backend inherits the earlier stopping density.
        precise = []
        for backend in ("cpu", "cuda"):
            solver = method_for(pin, backend)
            solver.density_tol = 1e-14
            fresh = frame_for(pin)
            solver.forces(fresh)
            check_pin(solver, fresh, pin)
            precise.append(solver.last_result())
        reference, actual = precise
        print(json.dumps({
            "method": pin["method"], "elements": pin["elements"],
            "density_tol": 1e-14,
            "energy_difference": actual.total_energy_ev - reference.total_energy_ev,
            "force_difference": (np.asarray(actual.forces_ev_a) - reference.forces_ev_a).tolist(),
        }))
        np.testing.assert_allclose(actual.total_energy_ev, reference.total_energy_ev,
                                   rtol=1e-9, atol=0, equal_nan=False)
        np.testing.assert_allclose(actual.forces_ev_a, reference.forces_ev_a,
                                   rtol=1e-9, atol=0, equal_nan=False)
    preserved = np.array(force, copy=True)
    assert method.run(frame) is None
    check_pin(method, frame, pin, force=False)
    near(columns(frame, ("fx", "fy", "fz")), preserved, 0)
    near(force, preserved, 0)  # the returned array owns its memory
    assert len(method.last_result().forces_ev_a) == 0
    evaluation = av.Evaluate(device=device, units="metal").set_evaluator(method)
    evaluation.run(frame)
    check_pin(method, frame, pin)
    # The method keeps its public result and remains valid after owner cleanup.
    del evaluation
    gc.collect()
    method.forces(frame)
    check_pin(method, frame, pin)
    # Even an accepted density cannot bypass the first infinite energy change.
    for budget in (1, 0):
        exhaust_budget(method, frame, budget)
        assert method.has_density()
        method.max_iter = 1000
        method.forces(frame)
        check_pin(method, frame, pin)
    av.single_point(frame, method, device=device)
    check_pin(method, frame, pin)


def copy_state(frame):
    """Independent Frame storage, including the old force passed to a restart."""
    copied, atoms = molpy.Frame(), molpy.Block()
    copied.meta["units_style"] = frame.meta["units_style"]
    for key in ("x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz", "mass", "atomic_number"):
        atoms.insert(key, np.array(frame["atoms"][key], copy=True))
    copied["atoms"] = atoms
    copied.box = frame.box
    copied.meta["units_style"] = frame.meta["units_style"]
    return copied


def same_observables(frame, reference):
    near(frame.meta["energy"], reference.meta["energy"], 1e-8)
    near(columns(frame, ("fx", "fy", "fz", "charge")),
         columns(reference, ("fx", "fy", "fz", "charge")), 1e-6)


def md_edits(pin, device, driver, method, frame, pins):
    # Keep the same Python Frame and native MD owner across every edit.
    x = np.array(frame["atoms"]["x"], copy=True)
    x[1] += .013
    frame["atoms"].insert("x", x)
    vz = np.array(frame["atoms"]["vz"], copy=True)
    vz[0] -= .3
    frame["atoms"].insert("vz", vz)
    reference = copy_state(frame)
    # Metal units use ps, so 0.01 fs is 1e-5 ps.
    restart = av.MD(dt=1e-5, device=device, units="metal")
    restart.set_evaluator(method_for(pin, device))
    driver.run(frame, 1)
    restart.run(reference, 1)
    near(columns(frame, ("x", "y", "z", "vx", "vy", "vz")),
         columns(reference, ("x", "y", "z", "vx", "vy", "vz")), 1e-8)
    same_observables(frame, reference)
    del restart
    gc.collect()
    # CPU molecular methods accept a box; this CUDA slice explicitly rejects it.
    # Restoring the original isolated boundary must permit the same owner to retry.
    frame.box = molpy.Box.cube(20.)
    if device == "cuda":
        unchanged = columns(frame, ("x", "y", "z", "vx", "vy", "vz"))
        try:
            driver.run(frame, 0)
        except (ValueError, RuntimeError) as error:
            assert any(word in str(error).lower() for word in ("box", "periodic", "cell"))
        else:
            raise AssertionError("CUDA periodic box was silently accepted")
        near(columns(frame, ("x", "y", "z", "vx", "vy", "vz")), unchanged, 0)
    else:
        reference = copy_state(frame)
        method_for(pin, device).forces(reference)
        driver.run(frame, 0)
        same_observables(frame, reference)
    frame.box = None
    reference = copy_state(frame)
    method_for(pin, device).forces(reference)
    driver.run(frame, 0)
    same_observables(frame, reference)

    name = pin["method"].lower()
    co = pins[name + "-co"]
    frame["atoms"] = frame_for(co)["atoms"]
    driver.run(frame, 0)  # changed atom count and orbital identity
    check_pin(method, frame, co)
    for key in ("atomic_number", "mass"):
        frame["atoms"].insert(key, np.array(frame["atoms"][key], copy=True)[::-1].copy())
    reference = copy_state(frame)
    method_for(pin, device).forces(reference)
    driver.run(frame, 0)  # same count, changed elements
    same_observables(frame, reference)
    ammonia = pins[name + "-ammonia"]
    frame["atoms"] = frame_for(ammonia)["atoms"]
    driver.run(frame, 0)
    check_pin(method, frame, ammonia)
    print(f"PASS {device} {pin['method']} Python same-owner MD x/v, box/retry, count/element edits")


def composition(pin, device, pins):
    if hasattr(_cpp, "MD") and (device == "cpu" or hasattr(_cpp, "_CudaMD")):
        split_frame, whole_frame = frame_for(pin), frame_for(pin)
        # Keep MD input, edits and restart velocities in the run units (Å/ps).
        for frame in (split_frame, whole_frame):
            frame.meta["units_style"] = "metal"
        split_method, whole_method = method_for(pin, device), method_for(pin, device)
        split = av.MD(dt=1e-5, device=device, units="metal")
        whole = av.MD(dt=1e-5, device=device, units="metal")
        split.set_evaluator(split_method)
        whole.set_evaluator(whole_method)
        split.run(split_frame, 0)
        check_pin(split_method, split_frame, pin)
        split.run(split_frame, 2)
        split.run(split_frame, 2)
        whole.run(whole_frame, 4)
        near(columns(split_frame, ("x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz")),
             columns(whole_frame, ("x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz")), 1e-8)
        near(split_frame.meta["energy"], whole_frame.meta["energy"], 1e-8)
        assert split_method.last_result().converged
        md_edits(pin, device, split, split_method, split_frame, pins)
        del split, whole
        gc.collect()
        # Parent teardown releases the original method for a standalone solve.
        split_method.forces(split_frame)
        check_pin(split_method, split_frame, pins[pin["method"].lower() + "-ammonia"])
        print(f"PASS {device} {pin['method']} Python MD initial + 2+2 vs 4")
    else:
        print(f"SKIP {device} MD binding not built")
    if hasattr(_cpp, "Minimize") and (device == "cpu" or hasattr(_cpp, "_CudaMinimize")):
        frame, method = frame_for(pin), method_for(pin, device)
        # CUDA SD scales acceleration, so 0.01 fs² becomes 1e-8 ps² in metal.
        # LBFGS uses Å²/eV and has no time factor.
        optimizer = (av.LBFGS(alpha0=.01) if device == "cpu" else
                     av.SteepestDescent(alpha=1e-8, device=device))
        minimize = av.Minimize(units="metal", device=device)
        minimize.set_optimizer(optimizer)
        minimize.set_evaluator(method)
        minimize.add_criterion(av.ForceConverged(1e-10))
        minimize.run(frame, 0)
        check_pin(method, frame, pin)
        initial_energy = float(frame.meta["energy"])
        outcome = minimize.run(frame, 3)
        assert 0 < outcome.iterations <= 3
        assert np.isfinite(frame.meta["energy"]) and frame.meta["energy"] < initial_energy
        final_energy = float(frame.meta["energy"])
        final_force = columns(frame, ("fx", "fy", "fz"))
        del minimize
        gc.collect()
        method.forces(frame)
        near(frame.meta["energy"], final_energy, 1e-8)
        near(columns(frame, ("fx", "fy", "fz")), final_force, 1e-6)
        print(f"PASS {device} {pin['method']} Python Minimize initial + 3 finite descent steps")
    else:
        print(f"SKIP {device} Minimize binding not built")


def main(pins_path: Path, methods: tuple[str, ...]):
    all_pins = json.loads(pins_path.read_text())
    pins = {name: pin for name, pin in all_pins.items() if pin["method"] in methods}
    for method in methods:
        assert all(method.lower() + "-" + molecule in pins
                   for molecule in ("water", "co", "ammonia")), method
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="cpu")
    args = parser.parse_args()
    devices = ("cpu", "cuda") if args.device == "both" else (args.device,)
    for device in devices:
        for name, pin in pins.items():
            boundaries(pin, device)
            print(f"PASS {device} {name} Python run/forces/Evaluate/retry external E/q/F")
        for method in methods:
            composition(pins[method.lower() + "-water"], device, pins)
