"""Replay the strict RHF chain pins via independent public energy and force calls."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))


def observations(path, study=False):
    keys = {}
    for line in path.read_text().splitlines():
        case = json.loads(line)
        json.dumps(case, allow_nan=False)
        key = (case["waters"], case.get("width"))
        if study:
            key += (case["mode"], case["threads"])
        if key in keys:
            raise ValueError(f"Duplicate observation {key}")
        keys[key] = case
    return keys


def check_forces(case, actual, results):
    expected = np.asarray(case["forces_au"])
    waters = case["waters"]
    if expected.shape != (3 * waters, 3) or not np.isfinite(expected).all():
        raise ValueError("Invalid reference forces")
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("Expected finite forces for every atom and axis")
    # Reflection in y fixes every O. Reflection about the midpoint
    # fixes all atoms of the central monomer in an odd chain.
    zero = np.zeros_like(expected, dtype=bool)
    if "width" not in case:
        zero[::3, 1] = True
        if waters % 2:
            center = 3 * (waters // 2)
            zero[center : center + 3, 0] = True
    if (expected[~zero] == 0).any():
        raise ValueError("Zero denominator outside a symmetry plane")
    diff = abs(actual - expected)
    relative = diff[~zero] / abs(expected[~zero])
    worst = tuple(np.argwhere(~zero)[relative.argmax()])
    if "width" in case:
        results["width"] = case["width"]
    else:
        # A reflected pair must have opposite x forces. By the triangle
        # inequality |a+b| <= r (|a|+|b|) for any such fit at relative error r.
        # Exclude the central plane, where both the exact forces vanish.
        left = expected.reshape(waters, 3, 3)[: waters // 2, :, 0]
        right = expected.reshape(waters, 3, 3)[::-1][: waters // 2, :, 0]
        bound = abs(left + right) / (abs(left) + abs(right))
        pair = np.unravel_index(bound.argmax(), bound.shape)
        results.update(
            pin_reflection_bound=bound[pair],
            pin_reflection_atoms=[
                int(3 * pair[0] + pair[1]),
                int(3 * (waters - 1 - pair[0]) + pair[1]),
            ],
        )
    results.update(
        worst_atom=int(worst[0]),
        axis="xyz"[worst[1]],
        actual_au=actual[worst],
        expected_au=expected[worst],
        max_abs_au=diff.max(),
        max_relative=relative.max(),
        symmetry_differences_au=(actual - expected)[zero].tolist(),
    )
    return diff.max() <= 1e-6 and relative.max() <= 1e-9


def check(case, method):
    import molpy
    from atomiverse import scf

    from benchmarks.scf.hf import BOHR_IN_ANGSTROM, HARTREE_IN_EV

    numbers, positions = zip(*case["atoms_angstrom"], strict=True)
    waters = case["waters"]
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(max(40.0, 4.0 * waters + 20))
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("mass", np.tile([15.999, 1.008, 1.008], waters))
    for axis, column in zip("xyz", np.array(positions).T, strict=True):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    results = {"waters": waters, "method": method.__name__, "pyscf": case["pyscf"]}
    passed = True
    for operation in ("run", "forces"):
        rhf = method(
            "STO-3G", charge=case["charge"], tol=case["tol"], max_iter=case["max_cycle"]
        )
        if rhf.level_shift != case["level_shift"]:
            raise ValueError("RHF level shift differs from pin")
        if method is scf.RHF:
            rhf.init_guess = case["guess"]
            rhf.conv_tol_grad = case["commutator_tol"]
            rhf.conv_tol_dm = case["density_tol"]
        try:
            value = getattr(rhf, operation)(frame)
        except RuntimeError as exc:
            # A failed standalone CUDA solve has no energy to retrieve.
            # Still exercise the independent force solve and later sizes.
            results[operation] = {"error": str(exc)}
            passed = False
            continue
        error = abs(rhf.energy() - case["energy_ha"])
        results[operation] = {
            "converged": rhf.converged(),
            "cycles": rhf.iterations(),
            "energy_ha": rhf.energy(),
            "error_ha": error,
        }
        passed &= rhf.converged() and error <= min(1e-8, abs(case["energy_ha"]) * 1e-9)
        if operation == "forces":
            actual = np.asarray(value) * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
            passed &= check_forces(case, actual, results)
    print(json.dumps({**results, "passed": bool(passed)}, allow_nan=False), flush=True)
    return passed


if __name__ == "__main__":
    from atomiverse import scf

    if len(sys.argv) > 3 or (len(sys.argv) > 1 and sys.argv[1] not in ("cpu", "cuda")):
        sys.exit("usage: check.py [cpu|cuda [reference.jsonl]]")
    method = scf.CudaRHF if sys.argv[1:2] == ["cuda"] else scf.RHF
    directory = Path(__file__).parent
    records = observations(
        Path(sys.argv[2]) if len(sys.argv) == 3 else directory / "pyscf.jsonl"
    )
    if records.keys() != observations(directory / "inputs.jsonl").keys():
        sys.exit("Incomplete or unexpected reference cases")
    outcomes = [check(case, method) for case in records.values()]
    sys.exit(0 if all(outcomes) else 1)
