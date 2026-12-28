"""Check the restricted Si MLWF result from the repository root."""

import json
import runpy
from itertools import permutations, product
from pathlib import Path

import numpy as np
from atomiverse.pw import PeriodicWannier


def bond_error(centers, cell):
    signs = [s for s in product((-1, 1), repeat=3) if np.prod(s) == 1]
    targets = np.array(signs) * (5.43 / 8)
    delta = np.asarray(centers)[:, None, :] - targets
    fractional = delta @ np.linalg.inv(cell)
    # Search adjacent images after removing arbitrary whole-cell translations.
    images = np.array(list(product((-1, 0, 1), repeat=3)))
    vectors = ((fractional - np.rint(fractional))[:, :, None, :] + images) @ cell
    distances = np.linalg.norm(vectors, axis=-1).min(axis=-1)
    return min(
        max(distances[i, j] for i, j in enumerate(p)) for p in permutations(range(4))
    )


def check(result, pin, cell):
    assert result.scf_converged
    assert result.n_wann == len(result.centers) == len(result.spreads) == 4
    assert np.isfinite(result.spreads).all() and min(result.spreads) >= 0
    assert np.isfinite(result.total_spread_initial) and result.total_spread_initial > 0
    assert 0 <= result.total_spread < 0.25 * result.total_spread_initial
    np.testing.assert_allclose(sum(result.spreads), result.total_spread, rtol=1e-12)
    error = bond_error(result.centers, cell)
    assert error < 0.90, error
    energy_error = abs(result.energy_ry - pin["energy_ry"]) / 2
    assert energy_error <= 1e-5, energy_error
    return dict(max_error_ang=error, energy_error_ha=energy_error)


def check_cubic(pin):
    import molpy
    from atomiverse.pw import PW, UpfPseudopotential

    size = pin["atoms"]
    data = runpy.run_path("tools/qe_oracle/pin_wannier.py")["cubic"](size)
    method = PW(
        potentials=[UpfPseudopotential("tests/data/pw/Si_lda_nc.upf")],
        ecut_ry=15,
        k_mesh=2,
        xc="LSDA",
    )
    method.mix_beta = 0.3
    method.max_iter = 100
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix(data["cell"]))
    atoms = molpy.Block()
    for key, col in zip("xyz", (np.array(data["positions"]) @ data["cell"]).T):
        atoms.insert(key, col.copy())
    atoms.insert("atomic_number", np.full(size, 14, dtype=np.uint32))
    atoms.insert("mass", np.full(size, 28.0855))
    frame["atoms"] = atoms
    method.fft_grid = [data["grid"]] * 3
    method.tol = 1e-9
    # Axial weights scale as the square of the cell length.
    step = 0.02 * (5.43 / data["cell"][0][0]) ** 2
    w = PeriodicWannier(trial_centers=data["trials"], step=step, tol=1e-8)
    r = w.compute(method, frame)
    assert r.scf_converged and r.converged and r.n_wann == size * 2
    assert 0 < r.invariant_spread <= r.total_spread
    bohr = 0.52917721092
    length = data["cell"][0][0]
    delta = np.asarray(r.centers)[:, None, :] - np.asarray(pin["centers_ang"])
    distances = np.linalg.norm(delta - length * np.rint(delta / length), axis=-1) / bohr
    # Unique nearest images certify the minimum-cost assignment.
    assert len(set(distances.argmin(axis=1))) == size * 2
    center_error = distances.min(axis=1).max()
    inv_error = abs(r.invariant_spread - pin["invariant_ang2"]) / bohr**2
    method.build(frame)
    ground = method.run(frame)
    assert ground.converged
    energy_error = (
        max(abs(e - pin["energy_ry"]) for e in [r.energy_ry, ground.energy]) / 2
    )
    forces = np.asarray(method.forces(frame)) * bohr / 27.211386245988
    force_error = np.max(abs(forces - np.asarray(pin["forces_ry_bohr"]) / 2))
    stress = np.asarray(method.stress(frame))
    tensor = stress[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
    stress_error = np.max(
        abs(tensor - np.asarray(pin["stress_ry_bohr3"]) * 13.605693122994 / bohr**3)
    )
    print(
        json.dumps(
            dict(
                atoms=size,
                qe=pin["qe"],
                wannier90=pin["wannier90"],
                center_bohr=center_error,
                invariant_bohr2=inv_error,
                energy_ha=energy_error,
                force_ha_bohr=force_error,
                stress_ev_ang3=stress_error,
            )
        )
    )
    assert center_error <= 1e-5 and inv_error <= 1e-6
    assert energy_error <= 1e-5 and force_error <= 1e-4 and stress_error <= 2e-3


if __name__ == "__main__":
    here = Path(__file__).parent
    pin = json.loads((here / "qe-wannier90.jsonl").read_text())
    system = runpy.run_path(str(here.parent / "berry-phase/replay.py"))["system"]
    method, frame, cell = system("si2", 1, 0)
    assert bond_error(pin["centers_ang"], cell) < 0.90
    mlwf = PeriodicWannier()
    mlwf.k_mesh = 2
    mlwf.max_iter = 200
    mlwf.tol = 1e-10
    mlwf.step = 0.15
    mlwf.use_projection = True
    mlwf.proj_alpha_ang = 1.0
    result = mlwf.compute(method, frame)
    print(
        json.dumps(
            dict(
                check(result, pin, cell),
                centers=result.centers,
                spreads=result.spreads,
                initial=result.total_spread_initial,
                total=result.total_spread,
                energy_ry=result.energy_ry,
                iterations=result.iterations,
                converged=result.converged,
            )
        )
    )
    for line in (here / "cubic.jsonl").read_text().splitlines():
        check_cubic(json.loads(line))
