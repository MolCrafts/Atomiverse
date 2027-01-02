"""Translation of projected molecular orbitals."""

import atomiverse as atv
import numpy as np
from catalog import OrbitalTransfer, cases
from systems import water


@cases("row", [OrbitalTransfer()])
def test_orbital_projection_is_translation_invariant(row, check):
    a = water()
    b = a.moved(np.array([[0.012, -0.018, 0.033], [0.016, 0.031, -0.022], [0.028, 0.019, 0.059]]))
    source, target = a.frame(), b.frame()
    mf = atv.scf.RHF(row.source, tol=1e-11, max_iter=200)
    mf.set_convergence(1e-11, residual=1e-8)
    mf.calc_energy(source)
    c = mf.occupied_coefficients()
    transfer = atv.scf.OrbitalProjection(row.source, row.target)
    t = transfer.cross_overlap(source, target)
    reverse = atv.scf.OrbitalProjection(row.target, row.source).cross_overlap(target, source)
    s = atv.scf.OrbitalProjection(row.target, row.target).cross_overlap(target, target)
    y, rank, columns = transfer.project(source, target, c)
    check("reciprocity", abs(t - reverse.T), 1e-12, "1")
    check("rank", abs(rank - len(s)) + abs(columns - c.shape[1]), 0, "count")
    check("normal_equations", abs(s @ y - t @ c), 1e-10, "1")
    shift = [0.37, -0.21, 0.53]
    moved_a, moved_b = a.moved(shift).frame(), b.moved(shift).frame()
    shifted, _, _ = transfer.project(moved_a, moved_b, c)
    check("translated_overlap", abs(transfer.cross_overlap(moved_a, moved_b) - t), 1e-12, "1")
    check("translated_coefficients", abs(shifted - y), 1e-10, "1")
