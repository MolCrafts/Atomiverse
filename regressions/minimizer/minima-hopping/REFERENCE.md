# Minima hopping on an isolated class2 bond

Goedecker, [JCP 120, 9911 (2004)](https://doi.org/10.1063/1.1724816),
escape trial and downward preference, supplies the two feedback rules.
See also ASE 3.26.0, `ase/optimize/minimahopping.py`, particularly
`_molecular_dynamics` and `_check_results`. The independent integration and
quench use OpenMM 8.6.1, `ReferenceVerletDynamics::update` and
`LocalEnergyMinimizer::minimize`. For the Metropolis search see the
[separate basin-hopping pin](../basin-hopping/REFERENCE.md).

From this directory run the commands below with OpenMM, then with Atomiverse
and molpy installed.

```sh
python -B pin.py > reference.jsonl
python -B replay.py
```

For unit masses and displacement $y=r-1$ in Å, the potential in eV is
$18y^2-32y^3+15y^4$. Its derivative $60y(y-0.6)(y-1)$ puts the barrier
at 1.6 Å and 1.512 eV between minima at 1 and 2 Å with energies 0 and 1 eV.
OpenMM uses nm and kJ/mol. Both launches start at stationary points, so
the initial Verlet half-step velocity equals the prescribed velocity.
The step is 0.00002 ps. Record the last sample before the rise and require
exact agreement on the confirmation step. Require coordinates within
1e-7 Å, energies within 1e-9 relative or 1e-12 eV at zero, and restored
forces within 1e-9 eV/Å of zero.

An outward 1 eV launch returns. Starting again at 1.8 eV with a 0.99 eV
threshold rejects the first uphill move. The next launch has 1.8/1.1 eV
and the threshold is 0.99/0.98 eV, so it accepts the same well. An inward
launch with 1.8/1.1² eV revisits the first well. Replaying prefixes makes
each decision observable. The best Frame stays in the inner well. A separate
downhill run checks promotion. The equality and rediscovery unit test fails
if a rejection enters history or the discovery factor is inverted.

A descending segment copies coordinates only for the requested valley.
A constant amount of scalar state and one coordinate buffer suffice.
Each accepted geometry stores positions relative to the first atom.
After the energy filter, compare in right-handed frames from the farthest
atom and the greatest perpendicular offset, choosing both tags on the
reference. This removes translation and proper rotation in linear time
per comparison. Collinear structures use axial projections and a transverse
tolerance. Worst-case history lookup and storage are linear in atoms times
the number of accepted minima.

For a larger input use `dimers(2048, 1, 0)`, one outward direction
`dimers(2048, 1, 1)` and `search(1.8*2048, 2*2048)`. The corresponding
OpenMM call is `trajectory(1, 1, 1.8, 2048, "CPU")`. Each bond has the
same force magnitude, so the RMS force per particle is also the maximum.
Both request 1e-9 eV/Å. Atomiverse additionally checks displacements and
energy changes. Time the initial quench through the final quench, excluding
input construction and OpenMM context creation.
