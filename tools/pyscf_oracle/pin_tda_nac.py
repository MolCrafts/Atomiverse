"""Independent singlet CIS finite-displacement pins. Run from the repository root."""

import json

import numpy as np
import pyscf
from pyscf import fci, gto, scf, tdscf
from scipy.optimize import linear_sum_assignment

CASES = {
    "water-distorted": (
        [8, 1, 1],
        [[0, 0, 0], [0.92, 0.12, 0.25], [-0.34, 0.81, 0.39]],
    ),
    "ch2o-distorted": (
        [6, 8, 1, 1],
        [[0, 0, 0], [1.21, 0.03, 0.01], [-0.61, 0.94, 0.09], [-0.52, -0.88, 0.06]],
    ),
    "water-planar": ([8, 1, 1], [[0, 0, 0], [0.96, 0, 0], [-0.31, 0.88, 0]]),
}
STEPS = [0.004, 0.002, 0.001, 0.0005]


class ScaledDIIS(scf.diis.CDIIS):
    # Keep small residuals above the absolute DIIS Gram eigenvalue cutoff.
    def push_err_vec(self, xerr):
        super().push_err_vec(1e6 * xerr)


def solve(z, r, tight, records, basis="sto-3g"):
    mol = gto.M(
        atom=list(zip(z, r)), basis=basis, cart=True, unit="Angstrom", verbose=0
    )
    mf = scf.RHF(mol)
    mf.DIIS = ScaledDIIS
    mf.conv_tol, mf.conv_tol_grad = (1e-14, 1e-11) if tight else (1e-12, 1e-10)
    mf.max_cycle = 200
    mf.kernel()
    td = tdscf.TDA(mf)
    td.conv_tol = 1e-11 if tight else 1e-9
    td.max_cycle = 200
    td.lindep = 1e-16
    p = mol.nelec[0] * (mol.nao - mol.nelec[0])
    # lr_eigh caps the initial block at nroots for small spaces.
    e, xy = td.kernel(nstates=p, x0=np.eye(p)) if p <= 512 else td.kernel(nstates=4)
    e, xy = e[:4], xy[:4]
    assert mf.converged and len(e) == 4 and all(td.converged), (
        mf.converged,
        e,
        td.converged,
        r,
    )
    x = np.array([a for a, b in xy])
    u = x.reshape(4, -1) * np.sqrt(2)
    residual = np.linalg.norm(td.gen_vind()[0](u) - e[:, None] * u, axis=1).max()
    grad = np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ))
    records.append([mf.cycles, grad, residual, np.diff(e).min()])
    assert residual < td.conv_tol and np.diff(e).min() > 1e-6
    return mol, mf.mo_coeff, e, x


def overlap(left, right, direct):
    mol, c, _, x = left
    other, d, _, y = right
    m = np.ascontiguousarray(c.T @ gto.intor_cross("int1e_ovlp", mol, other) @ d)
    _, o, v = x.shape
    if not direct:
        b = m[:o, :o]
        inv = np.linalg.inv(b)
        l = m[o:, :o] @ inv
        t = inv @ m[:o, o:]
        w = m[o:, o:] - l @ m[:o, o:]
        return (
            2
            * np.linalg.det(b) ** 2
            * (
                np.einsum("kia,sia->ks", x, inv.T @ y @ w.T)
                + 2
                * np.outer(np.einsum("kia,ai->k", x, l), np.einsum("kia,ia->k", y, t))
            )
        )
    ref = (1 << o) - 1
    strings = [ref]
    signs = []
    for i in range(o):
        for a in range(o, o + v):
            strings.append(ref ^ (1 << i) ^ (1 << a))
            signs.append(fci.cistring.cre_des_sign(a, i, ref))
    h = np.array(
        [[fci.addons.det_overlap(i, j, o + v, m) for j in strings] for i in strings]
    )
    # Equal-spin substitutions and the two opposite-spin substitutions.
    pairs = h[0, 0] * h[1:, 1:] + np.outer(h[1:, 0], h[0, 1:])
    exact = 2 * (x.reshape(4, -1) * signs) @ pairs @ (y.reshape(4, -1) * signs).T
    np.testing.assert_allclose(exact, overlap(left, right, False), atol=2e-13, rtol=0)
    return exact


def stencil(z, r, steps, tight=False, direct=True, basis="sto-3g"):
    records = []
    origin = solve(z, r, tight, records, basis)
    if direct:
        np.testing.assert_allclose(
            overlap(origin, origin, True), np.eye(4), atol=1e-12, rtol=0
        )
    derivatives = []
    minimum = 1.0
    assignments = set()
    for h in steps:
        values = []
        for delta in np.eye(r.size).reshape(-1, *r.shape) * h:
            aligned = []
            for displaced in (r + delta, r - delta):
                other = solve(z, displaced, tight, records, basis)
                matrix = overlap(origin, other, direct)
                _, idx = linear_sum_assignment(-abs(matrix))
                assignments.add(tuple(idx.tolist()))
                matrix = matrix[:, idx]
                minimum = min(minimum, abs(matrix.diagonal()).min())
                assert minimum > 0.8
                aligned.append(matrix * np.sign(matrix.diagonal()))
            values.append((aligned[0] - aligned[1]) / (2 * h))
        derivatives.append(values)
    cycles, grad, residual, gaps = np.array(records).T
    return np.array(derivatives), dict(
        energies_Ha=origin[2].tolist(),
        min_gap_Ha=min(gaps),
        min_overlap=minimum,
        assignments=sorted(assignments),
        cycles=cycles.astype(int).tolist(),
        max_gradient=max(grad),
        max_residual=max(residual),
    )


def pins():
    for case, (z, xyz) in CASES.items():
        raw, info = stencil(z, np.array(xyz), STEPS)
        tight, replay = stencil(z, np.array(xyz), STEPS[-1:], True)
        for j in (1, 2):

            def pair(data):
                return (data[:, :, 0, j] - data[:, :, j, 0]) / 2

            vectors = pair(raw)
            rich = (4 * vectors[1:] - vectors[:-1]) / 3
            ref = rich[-1]
            sign = np.sign(ref[abs(ref) > 1e-8][0])
            errors = np.abs(np.diff(vectors, axis=0)).max(axis=1)
            assert np.all(
                (errors[:-1] / errors[1:] > 3.5) & (errors[:-1] / errors[1:] < 4.5)
            )
            # The independent central RHF/TDA solve has its own pair phase.
            repeat = pair(tight)[0]
            repeat *= np.sign(repeat[abs(repeat) > 1e-8][0]) * sign
            assert info["max_gradient"] < 1e-10 and replay["max_gradient"] < 1e-11
            bound = 4 * (
                abs(vectors[1] - ref)
                + abs(rich[-1] - rich[-2]) / 15
                + abs(repeat - vectors[-1])
                + np.finfo(float).eps * len(z) * 100 / STEPS[-1]
            )
            print(
                json.dumps(
                    dict(
                        case=case,
                        z=z,
                        xyz=xyz,
                        pyscf=pyscf.__version__,
                        j=j,
                        info=info,
                        tight=replay,
                        tight_vector=(sign * repeat).tolist(),
                        raw_ij=raw[:, :, 0, j].tolist(),
                        raw_ji=raw[:, :, j, 0].tolist(),
                        symmetric_max=abs(raw[:, :, 0, j] + raw[:, :, j, 0])
                        .max(axis=1)
                        .tolist(),
                        vector=(sign * ref).tolist(),
                        bound=bound.tolist(),
                        norm=np.linalg.norm(ref),
                        norm_bound=np.linalg.norm(bound),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    pins()
