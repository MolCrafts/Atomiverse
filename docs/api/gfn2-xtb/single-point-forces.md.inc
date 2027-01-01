## Single point with forces

Use an isolated molecule containing H, C, N, O, F, P and S in any
combination. Supply atomic numbers and positions in Å. Use a box large
enough that no pair wraps across a face. The defaults are a neutral molecule
and a singlet, which requires an even valence electron count that fits the
basis. This example evaluates a distorted phosphine sulfide (H₃PS).

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([15, 16, 1, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([30.974, 32.06, 1.008, 1.008, 1.008]))
atoms.insert("x", np.array([0.0, 0.08, 1.360, -0.695, -0.635]))
atoms.insert("y", np.array([0.0, -0.06, 0.035, 1.153, -1.201]))
atoms.insert("z", np.array([0.0, 1.94, -0.47, -0.51, -0.44]))
frame["atoms"] = atoms

method = atv.semiempirical.GFN2(charge=0)
forces = method.calc_forces(frame)
print(frame.meta["energy"], frame["atoms"]["charge"])
print(forces)
print(method.last_scc_iterations(), method.last_scc_residual())
```

With these units the energy is in eV, Mulliken charges in e and forces in
eV/Å, in input order. `method.calc_energy(frame)` writes energy and charges only.
`method.last_energy()` (in the Frame's energy unit) and
`method.last_charges()` (e) describe the last successful solve. The SCC loop mixes populations and atomic multipoles
with `mix_beta` (default 0.4, greater than zero and at most one). The maximum
change in atomic units must fall below `tol` (default 1e-8) within
`max_iter` iterations (default 50) or the solve raises `RuntimeError`.

The iteration count includes intermediate orbital predictions. Before
accepting convergence, GFN2 recomputes the D4 charge shift and diagonalizes
the Fock matrix at the same input. The reported residual, energy and
forces use this final solve.

In C++, set `eval.set_units("metal")` on `cpu::Evaluate` for Å and eV.
Register `cpu::semiempirical::GFN2{charge, multiplicity}` on `evaluate::Phase::evaluate`.
For a finite-difference Hessian, enable forces and register the method
on `vib::Phase::force` of `cpu::vib::Hessian`.

For an extended molecule, choose a box side greater than twice its
largest Cartesian span. Raise the iteration limit if needed, for example
`method.set_max_iter(250)` for the Gly53 aldehyde.
The energy includes charge-dependent D4 pairs out to 50 Bohr and neutral
three-body dispersion with each edge limited to 25 Bohr. Contributions
decrease smoothly to zero over the last 0.05 Bohr of each range.
This affects both the total energy and the forces on long chains.

Gly24 and Gly53 aldehyde energies, Mulliken charges and all signed force
components were compared with xtb 6.8.0, including the two water components affected
by the 6.7.1 orientation error. The [reference record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/gfn2-xtb/REFERENCE.md)
explains how the reference was checked.
