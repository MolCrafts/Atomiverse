"""Compare fresh Python UHF results and the C++ determinant stream with PySCF."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pyscf
from check import prepare, solve
from pin_scf import _mol
from pyscf import scf


def close(actual, expected, atol):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False)


def compare(pin, line):
    name = pin["geometry"]
    method, frame = prepare(pin)
    a, b, overlap = method.initial_density(frame, with_overlap=True)
    metric = np.array(pin["overlap"])
    scale = np.sqrt(np.diag(overlap) / np.diag(metric))
    pair_scale = np.outer(scale, scale)
    close(overlap / pair_scale, metric, 1e-9)
    seed = np.array([a, b]) * pair_scale
    close(seed, pin["seed"], 1e-9)
    close(
        np.einsum("sij,ji->s", seed, metric),
        np.einsum("sij,ji->s", pin["seed"], metric),
        1e-9,
    )

    method = solve(pin)
    q, spin = method.mulliken()
    na, nb = pin["nelec"]
    close(
        np.r_[q, spin, q.sum(), spin.sum()],
        np.r_[pin["charges"], pin["spins"], pin["charge"], na - nb],
        1e-8,
    )
    close(method.energy(), pin["energy_ha"], 1e-8)
    close(method.spin_square(), pin["spin_square"], 1e-9)

    label, energy, values = line.split(maxsplit=2)
    if label != name:
        raise ValueError(f"Expected {name}, got {label}")
    close(float(energy), method.energy(), 1e-8)
    n = pin["nao"]
    blocks = np.fromstring(values, sep=" ").reshape(2, 1 + 2 * n, n)
    occ = blocks[:, 0]
    close(occ, pin["occupations"], 1e-12)
    coeff = blocks[:, 1 : n + 1] * scale[:, None]
    dm = blocks[:, n + 1 :] * pair_scale
    mol = _mol(name, pin["basis"], pin["charge"], na - nb, pin["cart"])
    mf = scf.UHF(mol)
    mf.direct_scf_tol = pin["direct_scf_tol"]
    close(mf.make_rdm1(coeff, occ), dm, 1e-12)
    close(mf.mulliken_pop(mol, dm, s=metric, verbose=0)[1], q, 1e-8)
    close(scf.uhf.mulliken_spin_pop(mol, dm, s=metric, verbose=0)[1], spin, 1e-8)
    occupied = [c[:, f > 0] for c, f in zip(coeff, occ, strict=True)]
    close(mf.spin_square(occupied, metric)[0], pin["spin_square"], 1e-9)
    distances = []
    for c, ref in zip(occupied, pin["occupied"], strict=True):
        singular = np.linalg.svd(c.T @ metric @ ref, compute_uv=False)
        close(singular, 1, 1e-9)
        # Evaluate the small distance without subtracting nearly equal norms.
        root = np.linalg.cholesky(metric)
        x, y = root.T @ c, root.T @ ref
        distance = np.linalg.norm(x @ x.T - y @ y.T)
        close(distance, 0, 1e-8)
        distances.append(distance)

    vhf = mf.get_veff(mol, dm)
    close(mf.energy_tot(dm, vhf=vhf), pin["energy_ha"], 1e-8)
    gradient = np.linalg.norm(mf.get_grad(coeff, occ, mf.get_fock(vhf=vhf, dm=dm)))
    print(
        json.dumps(
            dict(
                geometry=name,
                pyscf=pyscf.__version__,
                gradient=gradient,
                projector_errors=distances,
                cycles=method.iterations(),
                energy_ha=method.energy(),
                spin_square=method.spin_square(),
                seed_error=np.max(abs(seed - pin["seed"])),
                population_error=max(
                    np.max(abs(q - pin["charges"])), np.max(abs(spin - pin["spins"]))
                ),
            ),
            allow_nan=False,
        ),
        flush=True,
    )
    if not gradient < pin["grad"]:
        raise AssertionError(f"{name} physical gradient {gradient}")


if __name__ == "__main__":
    with gzip.open(Path(__file__).with_name("pins.jsonl.gz"), "rt") as pins:
        rows = (row for row in sys.stdin if row.startswith("oh"))
        for record, row in zip(pins, rows, strict=True):
            compare(json.loads(record), row)
