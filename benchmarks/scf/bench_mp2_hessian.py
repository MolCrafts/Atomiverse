"""Closed-shell MP2 force constants from independent analytic gradients."""
from benchmarks.framework.specification import Check, Method
from benchmarks.scf.hf import NotConverged, eight_water_chain, row

_rows = []
for basis, suffix in [("STO-3G", "sto3g"), ("6-31G", "631g")]:
    case = row("RHF", suffix, "hessian", basis, ["water"], guess="minao")
    case.id = f"rmp2.{suffix}.hessian"
    case.label = f"Cartesian MP2/{basis} Hessian"
    case.capability = "post-hf.rmp2.hessian"
    case.cuda_only = False
    case.participants = [p for p in case.participants if p.backend == "cpu"]
    case.model.update(correlation="MP2", frozen=0, conv_tol_grad=1e-10, step_bohr=1e-4)
    asymmetric = case.systems[0].model_copy(deep=True)
    asymmetric.id = "water_asymmetric"
    asymmetric.label = "Distorted water"
    asymmetric.positions_angstrom[1][0] += 0.17
    asymmetric.positions_angstrom[2][2] -= 0.09
    case.systems.append(asymmetric)
    case.checks = [Check(observable="hessian", unit="Ha/Bohr²", atol=1e-5,
                         justification="Central differences of PySCF MP2 gradients at ±0.0001 Bohr.")]
    _rows.append(case)

# A six-vector history avoids a singular CDIIS subspace on the displaced chain.
_chain = _rows[0].model_copy(deep=True)
_chain.id = "rmp2.sto3g.chain.hessian"
_chain.label = "Eight-water MP2/STO-3G Hessian"
_chain.systems = [eight_water_chain()]
_chain.model["diis_space"] = 6
_rows.append(_chain)

SPEC = Method(id="mp2_hessian", rows=_rows)


def pyscf_hessian(system, model):
    """Return signed gradients and their central differences in atomic units."""
    import numpy as np
    import pyscf
    from pyscf import gto, mp, scf

    mol = gto.M(atom=list(zip(system.atomic_numbers, system.positions_angstrom)),
                basis=model["basis"], cart=True, charge=system.charge, verbose=0)
    xyz = mol.atom_coords()
    step = model["step_bohr"]
    gradients = []
    cycles = []
    for j in range(xyz.size):
        pair = []
        for sign in (1, -1):
            coords = xyz.copy()
            coords.flat[j] += sign * step
            displaced = mol.set_geom_(coords, unit="Bohr", inplace=False)
            mf = scf.RHF(displaced)
            mf.chkfile = None
            mf.init_guess = model["init_guess"]
            mf.conv_tol = model["conv_tol"]
            mf.conv_tol_grad = model["conv_tol_grad"]
            mf.max_cycle = model["max_cycle"]
            mf.diis_space = model["diis_space"]
            mf.diis_start_cycle = model["diis_start_cycle"]
            mf.kernel()
            if not mf.converged:
                raise NotConverged(f"RHF failed at coordinate {j}, sign {sign}")
            cycles.append(mf.cycles)
            pair.append(mp.MP2(mf).run().nuc_grad_method().kernel())
        gradients.append(pair)
    gradients = np.asarray(gradients)
    raw = (gradients[:, 0] - gradients[:, 1]).reshape(xyz.size, -1).T / (2 * step)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite MP2 curvature")
    return dict(pyscf=pyscf.__version__, nao=mol.nao, converged=True, iterations=cycles,
                gradients=gradients.tolist(), raw=raw.tolist(),
                max_antisymmetry=float(abs(raw - raw.T).max()),
                hessian=((raw + raw.T) / 2).tolist())


if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
