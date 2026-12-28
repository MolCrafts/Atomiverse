# REST2 exchange at fixed temperature

The external reference is OpenMM 8.6.1.dev-b399af4 on the double-precision
Reference platform. Each line in `openmm.jsonl` records its full revision,
the input slots, tags, group energies, total forces and four trial energies
in metal units. For example, the combined forward exchange gives
−0.19440938101418676, −0.17799949582490984, −0.2912675647352608 and
−0.1301122492729029 eV in order i(x), j(y), i(y), j(x).

Run from the repository root with OpenMM for the pin and the installed
Atomiverse package for replay.

```bash
case_dir=regressions/path/rest2
python "$case_dir/pin_rest2.py" --platform Reference --input "$case_dir/input.json" --output "$case_dir/openmm.jsonl"
python "$case_dir/replay.py"
OMP_NUM_THREADS=4 python "$case_dir/time_attempt.py"
```

Replay also runs two consecutive proposals per slot ordering through
`REST2.run`. The first draw is zero and exchanges the configurations.
For the second draw the reversed slot record supplies the probability and
decision, with the two slots interchanged in each energy pair.

The deck in `tools/openmm_oracle/rest2.py` uses periodic CustomNonbondedForce
and CustomBondForce. See OpenMM revision b399af4725573963b46d6c1083fdcf7a37615857,
`platforms/reference/src/ReferenceKernels.cpp` (the two custom kernels'
initialize and execute methods) and `SimTKReference/ReferenceCustomNonbondedIxn.cpp`
and `ReferenceCustomBondIxn.cpp` (calculateOneIxn and calculateBondIxn).
The Reference deck adds zero-valued global parameters multiplying the
solute, mixed and solvent masks. Their OpenMM energy derivatives give
A, B and C in eV independently for each configuration before exchange.
Lepton differentiates the energies. Each endpoint multiplies its term by
1 for solvent or √λ for solute. No switching or tail correction is used.
The harmonic coefficient multiplies half the squared extension. Bonded
pairs are excluded from both nonbonded terms.

The CPU walk groups unscaled energies by the sum of the endpoint masks.
With totals C, B and A for sums 0, 1 and 2, both energies follow from
U(λ) = C + √λ B + λ A. The same constant weights multiply the Newton forces
and virials. The current slot uses PairLoop and the receiving slot accumulates
thread-local forces during the same traversal. At fixed density and cutoff
the pair work is linear in atom count, with O(threads × atoms) force storage.
Bond validation orders the edges in O(bonds log bonds).
Accept when the draw is strictly below min(1, exp(−D)), where D is the
proposed minus original energy sum divided by kBT. Equivalently the numerator
is (λi − λj)(Ay − Ax) + (√λi − √λj)(By − Bx). The solvent energy cancels.

Require 1e-8 relative agreement for each nonzero energy, probability, force
and virial component, exact constructed zeros and exact decisions. For this
compact deck all minimum images are consistent with unwrapping around the
first tag. The configurational virial follows from the sum of displacement
outer products with the pinned forces. As a negative control, replace √λ
by λ in the cross-channel weight and rerun the replay. The mixed pair must fail.

The timing deck uses 46,656 particles, 5,832 bonds, 9 Å cutoff, 3.3 Å
mean spacing and two perturbed configurations. It alternates a persistent
OpenMM CPU context with public Python attempts. Both request energy and
forces. OpenMM CPU uses packed float coordinates, so the accuracy gate uses
the Reference records above.

The four-replica benchmark in `benchmarks/compare/rest2/run.py` uses 12,105
particles per replica, including a villin Cα chain, with a 9 Å cutoff.
OpenMM's CPU `CpuCustomNonbondedForce::calculatePairIxn` processes pairs
from the context's neighbor list. REST2 batches configurations with matching
tag order into one Verlet run. Its initial force evaluation visits the first
configuration. The integrator then loads the second set of coordinates
without advancing physical time. The neighbor list includes a skin of 5%
of the cutoff. When every displacement is at most half the skin, the triangle
inequality guarantees that every newly interacting pair was in the list.
Larger moves trigger a rebuild. Both passes apply the physical cutoff and
accumulate independent forces and virials. Permuted rows use independent
lists. Replay checks the same OpenMM records in both row orders.

Across calls, REST2 retains one geometric half list when the cutoff plus
skin is below half the shortest box side. Each listed image then identifies
a unique owner pair. Reuse requires unchanged box lengths and row count,
and displacement strictly below half the skin for every row relative to
the original build. The cached traversal takes the current minimum image
and checks the physical cutoff again. It reads current charges, membership
and exclusions and reduces thread-local forces for both slots. No energy
or force is reused. The retained list costs O(atoms + candidate pairs).
