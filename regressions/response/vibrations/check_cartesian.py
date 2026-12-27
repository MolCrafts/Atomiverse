"""Record public Cartesian analyses and check the records against independent pins."""

import json
import sys
from pathlib import Path

import numpy as np


def molecular_frame(numbers, xyz):
    import molpy

    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for key, values in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("atomic_number", np.asarray(numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(50)
    return frame


def record(case, h, device, reverse):
    from atomiverse.vibration import Hessian

    rows = np.arange(len(case["Z"]))
    if reverse:
        rows = rows[::-1]
    order = np.arange(len(h)).reshape(-1, 3)[rows].ravel()
    frame = molecular_frame(np.array(case["Z"])[rows], np.array(case["xyz"])[rows])
    result = Hessian(device=device).run_from_cartesian(frame, h[np.ix_(order, order)])
    fields = "zpe u_tot h_tot g_tot g_thermal s_elec s_rot s_vib s_trans s_tot"
    print(
        json.dumps(
            dict(
                id=case["id"],
                reverse=reverse,
                device=device,
                n_atoms=result.n_atoms,
                linear=result.is_linear,
                imaginary=result.n_imaginary,
                thermo=[getattr(result, name) for name in fields.split()],
                hessian=result.hessian[np.ix_(order, order)].tolist(),
                frequencies=result.frequencies.tolist(),
                modes=result.normal_modes[order].tolist(),
            )
        ),
        flush=True,
    )


def replay(devices, files):
    from check_fd_hessian import (
        HERE,
        check_modes,
        curvature,
        reference,
        refined_curvature,
        spring_pins,
    )

    results = [
        iter(
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.startswith("{")
        )
        for path in files
    ]
    for deck in [
        HERE / "fd_hessian.json",
        HERE.parents[2] / "tools/openmm_oracle/inputs/fd_hessian_general.json",
    ]:
        general = deck.stem == "fd_hessian_general"
        pins = spring_pins(deck.stem, ("", "_half", "_quarter") if general else ("",))
        for case in json.loads(deck.read_text()):
            samples = pins[case["id"]]
            if general:
                records = {
                    (p["coordinate"], p["delta_angstrom"]): p
                    for p in samples
                    if "energy_ev" in p
                }
                xyz = np.asarray(case["xyz"], dtype=float)
                h, _ = refined_curvature(case, records, xyz)
                exact, bound = reference(case, records, xyz)
            else:
                h, bound = curvature(case)
                if "curvature" in case:
                    block = np.asarray(case["curvature"])
                    h = np.block([[block, -block], [-block, block]])
                exact = h
            for reverse in (False, True):
                for device in devices:
                    record(case, h, device, reverse)
                for i, stream in enumerate(results):
                    data = next(stream)
                    np.testing.assert_equal(
                        (data["id"], data["reverse"]), (case["id"], reverse)
                    )
                    np.testing.assert_equal(data["n_atoms"], len(case["Z"]))
                    np.testing.assert_equal(data["linear"], len(case["Z"]) == 2)
                    np.testing.assert_array_equal(data["thermo"], np.zeros(10))
                    np.testing.assert_array_equal(data["hessian"], h)
                    freq, modes = np.array(data["frequencies"]), np.array(data["modes"])
                    np.testing.assert_equal(
                        data["imaginary"], np.count_nonzero(freq < 0)
                    )
                    groups, error = check_modes(
                        case,
                        samples,
                        h,
                        freq,
                        modes,
                        exact,
                        bound,
                        precomputed=not general,
                    )
                    if i == 0:
                        host_freq, host_modes = freq, modes
                    else:
                        np.testing.assert_allclose(freq, host_freq, rtol=1e-9, atol=0)
                        start = 0
                        for _, basis in groups:
                            stop = start + basis.shape[1]
                            a, b = modes[:, start:stop], host_modes[:, start:stop]
                            np.testing.assert_array_less(
                                np.linalg.norm(a @ a.T - b @ b.T, 2), 1e-9
                            )
                            start = stop
                    print(case["id"], reverse, data["device"], error)
    for stream in results:
        np.testing.assert_equal(next(stream, None), None)


if __name__ == "__main__":
    if sys.argv[1] in ("cpu", "cuda"):
        replay([sys.argv[1]], [])
    else:
        replay([], list(map(Path, sys.argv[1:])))
