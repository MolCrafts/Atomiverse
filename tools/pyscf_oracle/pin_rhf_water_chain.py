"""Pin physical RHF energies and analytic forces for parallel water chains."""

import argparse
import json
import math
import multiprocessing
import os
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyscf
from pyscf import gto, lib, scf
from pyscf.grad import rhf
from pyscf.scf import _vhf, jk
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.perf.scf.pin_pyscf import atoms


def resolved_core(mol, derivative=False):
    """Sum PySCF all-electron point-charge integrals before rounding."""
    prefix = "int1e_ip" if derivative else "int1e_"
    core = mol.intor(prefix + "kin").astype(np.longdouble)
    for atom, charge in enumerate(mol.atom_charges()):
        with mol.with_rinv_at_nucleus(atom):
            core -= np.longdouble(charge) * mol.intor(prefix + "rinv")
    # grad.rhf.get_hcore differentiates the bra centre, not the electron.
    return -core if derivative else core


def core_derivatives(gradient, mol, *, primitive=False):
    """Keep PySCF's in-place operator and bra sum in extended precision."""
    if primitive:
        target, coefficients = mol.decontract_basis(aggregate=True)
        transform = csr_matrix(coefficients.T, dtype=np.longdouble)
    else:
        target = mol.copy()
    intor = target.intor

    def extended_intor(*args, **kwargs):
        return intor(*args, **kwargs).astype(np.longdouble, copy=False)

    target.intor = extended_intor
    derivative = rhf.hcore_generator(gradient, target)
    if not primitive:
        return derivative

    def contracted(atom):
        return np.stack(
            [(transform @ (transform @ axis).T).T for axis in derivative(atom)]
        )

    return contracted


def shell_gradient_jk(mol, dm):
    """Accumulate PySCF derivative J and K over the shared k shell."""
    opt = _vhf._VHFOpt(
        mol,
        "int2e_ip1",
        "CVHFgrad_jk_prescreen",
        dmcondname="CVHFnr_dm_cond1",
        direct_scf_tol=1e-20,
    )
    opt.q_cond = rhf._calc_q_cond(mol, opt)
    # Screening uses the full density. Never pass a rectangular slice to
    # the native condition estimator, which expects a square AO matrix.
    opt.set_dm(dm, mol._atm, mol._bas, mol._env)
    opt._dmcondname = None
    loc = mol.ao_loc_nr()
    total = np.zeros((2, 3, mol.nao, mol.nao), dtype=np.longdouble)
    for k in range(mol.nbas):
        columns = dm[:, loc[k] : loc[k + 1]]
        total -= jk.get_jk(
            mol,
            (columns, columns),
            ("ijkl,lk->ij", "ijkl,jk->il"),
            intor="int2e_ip1",
            comp=3,
            vhfopt=opt,
            shls_slice=(0, mol.nbas, 0, mol.nbas, k, k + 1, 0, mol.nbas),
        )
    return total


def solve(settings, waters, width=None):
    """Apply the same strict checks in the SCF loop and after canonicalization."""
    geometry = atoms("water", waters)
    if width is not None:
        geometry = [
            (number, (3.2 * (w % width), y + 3.2 * (w // width), z))
            for i, (number, (_, y, z)) in enumerate(geometry)
            for w in [i // 3]
        ]
    mode = getattr(settings, "mode", None)
    symmetry = bool(mode and width is None)
    positions = np.array([xyz for _, xyz in geometry])
    if symmetry:
        centered = positions - [positions[:, 0].mean(), 0, 0]
        indices = np.arange(len(geometry)).reshape(-1, 3)
        species = np.array([z for z, _ in geometry])
        for mapping, signs in (
            (indices[::-1], [-1, 1, 1]),
            (indices[:, [0, 2, 1]], [1, -1, 1]),
        ):
            np.testing.assert_array_equal(species[mapping.ravel()], species)
            np.testing.assert_array_equal(centered[mapping.ravel()], centered * signs)
        np.testing.assert_array_equal(
            centered[:, None] - centered, positions[:, None] - positions
        )
        geometry = list(zip(species.tolist(), centered.tolist(), strict=True))
    mol = gto.M(
        symmetry="C2v" if symmetry else False,
        atom=geometry,
        unit="Angstrom",
        basis=settings.basis,
        cart=True,
        spin=0,
        charge=0,
        verbose=0,
    )
    mf = scf.RHF(mol)
    if mode:
        mf.direct_scf_tol = 1e-16
        core = resolved_core(mol).astype(float)
        mf.get_hcore = lambda mol=None: core

        # Promote both energy traces without changing native J/K buffers.
        def energy_tot(dm, h1e, vhf):
            return scf.hf.energy_tot(mf, dm.astype(np.longdouble), h1e, vhf)

        mf.energy_tot = energy_tot
        if mode == "direct":
            mf.max_memory = 0
        else:
            # RHF.get_veff switches to full-density contractions when
            # self._eri is set. Keep the cache on a separate J/K provider
            # so both paths use PySCF's incremental density updates.
            mol.incore_anyway = True
            provider = scf.RHF(mol)
            mf.get_jk = provider.get_jk
    mf.chkfile = None
    mf.init_guess = settings.guess
    mf.conv_tol = settings.tol
    mf.conv_tol_grad = settings.commutator_tol / math.sqrt(2)
    mf.max_cycle = settings.max_cycle
    mf.level_shift = settings.level_shift
    mf.damp = 0
    mf.conv_check = True
    history = []

    def check(state):
        delta = abs(state["e_tot"] - state["last_hf_e"])
        density = state["norm_ddm"]
        # Finish on the physical Fock once DIIS differences approach roundoff.
        if density < math.sqrt(settings.density_tol):
            mf.diis_start_cycle = mf.max_cycle
        residual = math.sqrt(2) * state["norm_gorb"]
        history.append(
            {
                "energy": float(state["e_tot"]),
                "delta": float(delta),
                "density": density,
                "commutator": residual,
            }
        )
        return (
            delta < settings.tol
            and density < settings.density_tol
            and residual < settings.commutator_tol
        )

    mf.check_convergence = check
    # PySCF returns immediately if its extra diagonalization fails. Continue
    # from that determinant, counting rejected checks against the same budget.
    record = {
        "pyscf": pyscf.__version__,
        "threads": pyscf.lib.num_threads(),
        "history": history,
        "waters": waters,
        **({"width": width} if width is not None else {}),
        "atoms_angstrom": geometry,
        "basis": mol.basis,
        "cart": mol.cart,
        "charge": mol.charge,
        "spin": mol.spin,
        "guess": mf.init_guess,
        "tol": mf.conv_tol,
        "density_tol": settings.density_tol,
        "commutator_tol": settings.commutator_tol,
        "max_cycle": settings.max_cycle,
        "level_shift": mf.level_shift,
        "damp": mf.damp,
    }
    if mode:
        record["mode"] = mode
    seed = None
    while len(history) < settings.max_cycle:
        mf.max_cycle = settings.max_cycle - len(history)
        start = len(history)
        mf.kernel(dm0=seed)
        if len(history) == start + mf.cycles + 1:
            history[-1]["canonical_check"] = True
        if len(history) > settings.max_cycle:
            return dict(record, error="Canonical check exceeded cycle budget")
        if mf.converged and len(history) == start + mf.cycles + 1:
            break
        seed = mf.make_rdm1()
    else:
        return dict(record, error="SCF cycle budget exhausted")
    gradient = mf.nuc_grad_method()
    diagnostics = {}
    if mode:
        # Limit promotion to grad_elec's reductions. The native J/K interface
        # requires doubles, and NumPy itself must stay unchanged.
        if np.finfo(np.longdouble).nmant <= 52:
            raise RuntimeError("Precision study requires extended long double")
        extended = SimpleNamespace(**vars(np))
        extended.zeros = partial(np.zeros, dtype=np.longdouble)
        extended.einsum = partial(np.einsum, dtype=np.longdouble)
        gradient.get_hcore = partial(resolved_core, derivative=True)
        gradient.hcore_generator = partial(core_derivatives, gradient)
        dm = mf.make_rdm1()
        primary = shell_gradient_jk(mol, dm)
        gradient.get_jk = lambda mol, dm: primary
        with lib.temporary_env(rhf, numpy=extended):
            electronic = gradient.grad_elec()
            # Change only the derivative J/K contraction, holding the
            # orbitals and all other gradient operations fixed.
            alternate_threads = 8 if record["threads"] == 1 else 1

            def alternate_jk(*args, **kwargs):
                with lib.with_omp_threads(alternate_threads):
                    return shell_gradient_jk(*args, **kwargs)

            with lib.temporary_env(gradient, get_jk=alternate_jk):
                alternate = gradient.grad_elec()

            # Change only the origin of the core derivative integrals.
            coords = mol.atom_coords().astype(np.longdouble)
            shifted = coords.copy()
            shifted[:, 0] += 0.125
            moved = mol.set_geom_(
                shifted.astype(float), unit="Bohr", symmetry=False, inplace=False
            )
            np.testing.assert_array_equal(moved.atom_coords(), shifted)
            with lib.temporary_env(
                gradient, hcore_generator=lambda _: core_derivatives(gradient, moved)
            ):
                translated = gradient.grad_elec()
            with lib.temporary_env(
                gradient,
                hcore_generator=partial(core_derivatives, gradient, primitive=True),
            ):
                primitive = gradient.grad_elec()
        with lib.temporary_env(mol, atom_coords=lambda: coords):
            nuclear = gradient.grad_nuc()
        if electronic.dtype != np.longdouble or nuclear.dtype != np.longdouble:
            raise RuntimeError("PySCF gradient lost extended precision")
        raw = np.asarray(-(electronic + nuclear), dtype=float)
        forces = gradient.symmetrize(raw) if symmetry else raw
        alternate_raw = np.asarray(-(alternate + nuclear), dtype=float)
        translated_raw = np.asarray(-(translated + nuclear), dtype=float)
        primitive_raw = np.asarray(-(primitive + nuclear), dtype=float)
        fock = mf.get_hcore() + mf.get_veff(mol, dm)
        fds = fock @ dm @ mf.get_ovlp()
        diagnostics = dict(
            group=mol.groupname,
            cached=mf.get_jk.__self__._eri is not None,
            reduction_bits=np.finfo(np.longdouble).nmant + 1,
            screening=mf.direct_scf_tol,
            derivative_screening=1e-20,
            raw_au=raw.tolist(),
            alternate_jk_threads=alternate_threads,
            alternate_jk_au=(
                gradient.symmetrize(alternate_raw) if symmetry else alternate_raw
            ).tolist(),
            translated_core_au=(
                gradient.symmetrize(translated_raw) if symmetry else translated_raw
            ).tolist(),
            primitive_core_au=(
                gradient.symmetrize(primitive_raw) if symmetry else primitive_raw
            ).tolist(),
            correction_au=(forces - raw).tolist(),
            net_au=forces.sum(axis=0).tolist(),
            torque_au=np.cross(mol.atom_coords(), forces).sum(axis=0).tolist(),
            physical_commutator=np.linalg.norm(fds - fds.T),
        )
        if symmetry:
            left = raw.reshape(waters, 3, 3)[: waters // 2, :, 0]
            right = raw.reshape(waters, 3, 3)[::-1][: waters // 2, :, 0]
            diagnostics["bounds"] = (
                abs(left + right) / (abs(left) + abs(right))
            ).tolist()
    else:
        forces = -gradient.kernel()
    return {
        **record,
        **diagnostics,
        "cycles": len(history) - 1,
        "first": history[0],
        "last": history[-2],
        "canonical": history[-1],
        "energy_ha": float(mf.e_tot),
        "forces_au": forces.tolist(),
    }


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--guess", default="minao")
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--density-tol", type=float, default=1e-12)
    parser.add_argument("--commutator-tol", type=float, default=1e-6)
    parser.add_argument("--max-cycle", type=int, default=200)
    parser.add_argument("--level-shift", type=float, default=0)
    return parser.parse_args()


def run_case(settings, line):
    return solve(settings, **json.loads(line))


if __name__ == "__main__":
    args = arguments()
    failed = False
    with (
        multiprocessing.get_context("spawn").Pool(
            int(os.environ.get("PIN_WORKERS", 1)), maxtasksperchild=1
        ) as pool,
        args.out.open("x") as output,
    ):
        for case in pool.imap(
            partial(run_case, args), args.inputs.read_text().splitlines()
        ):
            failed |= "error" in case
            record = json.dumps(case, allow_nan=False)
            print(record, file=output, flush=True)
            print(record, flush=True)
    sys.exit(int(failed))
