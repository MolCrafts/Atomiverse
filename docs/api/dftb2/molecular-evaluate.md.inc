## Evaluating a closed-shell molecule {#dftb2-molecular-evaluate}

Use the same device for the method and the driver. For an isolated molecule
choose `cluster`, even when the Frame has a box. This example assumes a water
molecule with coordinates in angstroms and a box large enough to contain it.
See the [semiempirical roadmap](../../roadmap/semiempirical.md) for coverage.

```python
import atomiverse as atv

se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, se.DftbBoundary.cluster, device="cuda")
method.set_convergence(1e-11)  # e
method.set_max_iter(100)
driver = atv.Evaluate(device="cuda", units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.1))  # cutoff and skin in angstroms
driver.set_evaluator(method).run(frame)
print(frame.meta["energy"])  # eV
print(method.last_charges())  # gross charges in e
print(method.last_scc_iterations(), method.last_scc_residual())  # count, e
```

Read the forces from `fx`, `fy` and `fz` in the atoms block (eV per angstrom).
The Coulomb potential needs every atom. Choose a cutoff larger than the
greatest distance between atoms. A missing or incomplete neighbor list
raises an error. Standalone `calc_forces(frame)` and `calc_energy(frame)`
register a list for the current geometry.

For an ion, pass the signed net `charge` in elementary charges. A positive
charge removes electrons. The closed-shell calculation at 0 K needs an
even number of valence electrons after this adjustment. Set the tolerance,
iteration limit and mixing fraction before building the driver. If the
residual fails to fall below the tolerance, evaluation raises
`RuntimeError`. Inspect the geometry before increasing the iteration limit.
