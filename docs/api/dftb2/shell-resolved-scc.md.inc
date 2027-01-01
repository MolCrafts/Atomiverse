## Resolve molecular charge by shell

The default SCC model assigns one potential to each atom. In a mio-1-1
cluster you can instead resolve the s and p populations. This lets an atom
redistribute charge between shells even when its net charge stays fixed.

```python
import atomiverse as atv

se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.set_shell_resolved_scc(True)
forces = method.calc_forces(frame)  # eV/Å in metal units
populations = method.last_shell_populations()  # electrons
charges = method.last_charges()  # e
```

Each atom contributes its gross s population followed by the sum over
its three p orbitals. Hydrogen contributes only s. The neutral references
are H (1), C (2, 2), N (2, 3) and O (2, 4) electrons. The SCC kernel
uses the Hubbard energy of each shell, including the interaction between
s and p on the same atom. The convergence tolerance bounds the largest
change in any shell population. Atomic charge is the neutral count minus
the sum of the gross populations.

Spin resolution and the additive Dudarev correction remain separate settings.
The on-site correction and TD response require atomic SCC. A driver must
provide a full neighbor list spanning the molecule because the Coulomb
interaction has no finite cutoff. A direct call prepares this list for you.
Calling `set_shell_resolved_scc(False)` restores atomic SCC and clears
the predictor history and the last shell populations.
