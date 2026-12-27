"""Check the factored CIS overlap against PySCF spin determinants."""

import numpy as np

from tools.pyscf_oracle.pin_tda_nac import CASES, STEPS, determinant_overlap, stencil


def contracted_overlap(m, x, y):
    o = x.shape[1]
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
            + 2 * np.outer(np.einsum("kia,ai->k", x, l), np.einsum("kia,ia->k", y, t))
        )
    )


def checked_overlap(m, x, y):
    exact = determinant_overlap(m, x, y)
    np.testing.assert_allclose(exact, contracted_overlap(m, x, y), atol=2e-13, rtol=0)
    return exact


if __name__ == "__main__":
    for z, xyz in CASES.values():
        stencil(z, np.array(xyz), STEPS, overlap=checked_overlap)
        stencil(z, np.array(xyz), STEPS[-1:], tight=True, overlap=checked_overlap)
