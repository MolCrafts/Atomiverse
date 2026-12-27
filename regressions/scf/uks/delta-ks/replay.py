"""Replay water and acetone promotions through the public UKS interface."""

import json
from pathlib import Path
from time import perf_counter
import molpy
import numpy as np
from atomiverse.scf import UKS


def solve(pin, **metadata):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(40.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(pin["numbers"], dtype=np.uint32))
    for i, name in enumerate("xyz"):
        atoms.insert(name, np.array(pin["xyz"])[:, i].copy())
    frame["atoms"] = atoms
    method = UKS(
        basis=pin["basis"].upper(),
        n_alpha=pin["counts"][0],
        n_beta=pin["counts"][1],
        xc="LSDA",
        tol=1e-12,
        max_iter=200,
    )
    method.grid = "MatchPySCF"
    method.init_guess = "minao"
    method.damping = 0.0
    method.diis_space = 8
    method.conv_tol_grad = 1e-8
    start = perf_counter()
    result = method.delta_scf(frame, pin["hole"], pin["particle"])
    elapsed = perf_counter() - start
    print(
        json.dumps(
            dict(
                **metadata,
                seconds=elapsed,
                ground=result.e_ground,
                excited=result.e_excited,
                frame=frame.meta["energy"],
                iterations=[result.ground_iterations, result.iterations],
                q=[result.hole_character, result.particle_character],
            )
        ),
        flush=True,
    )
    assert result.converged and result.particle_character > result.hole_character
    np.testing.assert_allclose(
        [result.e_ground, result.e_excited, result.delta_e_ev / 27.211386245988],
        [pin["ground"], pin["excited"], pin["gap"]],
        atol=1e-7,
        rtol=0,
    )
    np.testing.assert_allclose(
        frame.meta["energy"], result.e_excited * 27.211386245988, atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        [result.hole_character, result.particle_character],
        pin["projections"],
        atol=1e-6,
        rtol=0,
    )
    np.testing.assert_allclose(method.spin_square(), pin["s2"], atol=1e-6, rtol=0)
    masks = np.array([method.occupations_alpha, method.occupations_beta])
    np.testing.assert_array_equal(masks, pin["masks"])
    np.testing.assert_array_equal(masks.sum(axis=1), pin["counts"])
    return method, frame, result


if __name__ == "__main__":
    for line in Path(__file__).with_name("pyscf.jsonl").read_text().splitlines():
        solve(json.loads(line))
