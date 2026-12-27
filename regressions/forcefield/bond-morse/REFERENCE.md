# Morse bonds in metal units

The external reference is single-rank LAMMPS 22 July 2025 Update 4
(version 20250722), with `bond_style morse` and `pair_style zero`.
From the repository root, run the first command in the LAMMPS Python
environment and the second with Atomiverse and molpy installed.

```sh
python tools/lammps_oracle/pin_bond_morse.py > regressions/forcefield/bond-morse/lammps-20250722.jsonl
python regressions/forcefield/bond-morse/proof.py
# With a double precision CUDA build
python regressions/forcefield/bond-morse/proof.py --cuda
```

The pin expands `tools/lammps_oracle/inputs/bond_morse/in.single`.
Each JSON line records the box side and positions in Å, atom tags,
bonds as (type, first tag, second tag), and coefficients in type order
(D0 in eV, alpha in inverse Å, r0 in Å). The deck uses unit masses,
one atom type and periodic boundaries. The records contain the printed
`ebond` and `pe` (energy) in eV, gathered forces by tag in eV/Å, and
the six bond pressure components times volume divided by LAMMPS
`nktv2p` in eV, ordered xx, yy, zz, xy, xz, yz.

For displacement **d** from the second endpoint to the first in the
nearest periodic image, let r = |**d**| and q = exp(−alpha (r − r0)).
LAMMPS [BondMorse::compute and single](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/MOLECULE/bond_morse.cpp)
give U = D0 (1 − q)² and **F** = −2 D0 alpha (1 − q) q **d** / r.
At overlap U is retained and **F** is zero. The
[Bond::ev_tally](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/bond.cpp)
virial is the outer product of **d** and **F**. Each resolved bond
contributes once. Caching endpoint rows and coefficient indices keeps
the force pass linear in the number of bonds. Within each force chunk,
xsimd batches the distance, exponential and force multiplier calculations.
An overlap uses a safe denominator and a zero multiplier. Endpoint updates
retain tuple order so shared atoms receive every contribution. The energy
sums reduce across lanes before adding the scalar remainder and use the
same 1e-8 relative tolerance as the scalar calculation.

CUDA MD requests pressure with `set_thermo(1, keywords=["pe", "press"])` so
the step-zero calculation includes the virial.

The replay converts one-based types and endpoints to zero-based Frame
types and rows. Both Evaluate and zero-step MD check compressed and
stretched oblique dimers, axial equilibrium, a periodic crossing, a
two-type chain and overlap. A nine-bond chain combines overlap, equilibrium
and oblique displacements across vector batches and a scalar remainder. Each energy, force and virial component
must be finite and within 1e-8 relative error, with exact zeros.
The CUDA replay also checks each component against CPU at 1e-9 relative
with exact zeros. Removing the second type must raise an error. Doubling
only its depth must fail the mixed-chain energy check on each device.

The CUDA kernel assigns one thread to each resolved bond and uses the
same minimum-image displacement and exponential for every requested
quantity. Equal and opposite fixed-point atomics handle shared endpoints.
A CUB block reduction combines energy and the six virials when stress is
requested. Energy alone uses a scalar reduction. Inactive lanes supply
zeros. This takes linear work and no per-bond scratch allocation.

Run `OMP_NUM_THREADS=1 python benchmarks/compare/bond-morse/compare.py`
for five alternating CPU and LAMMPS runs. Append `--cuda` to alternate CPU
and CUDA with the same input without loading LAMMPS.

For the chain melt in `benchmarks/compare/bond-morse/compare.py`,
`MD.run` includes Frame topology setup. For each root atom, the special
list contains the atoms at shortest bond distances 1, 2 and 3. A
breadth-first traversal marks each discovered row with the current
root index, so cycles cannot add duplicates. Sorting each new shell by
row before converting rows to tags preserves the order of a full row
scan. For a root with shell sizes s₁, s₂ and s₃, the work is proportional
to the adjacency entries examined through depth two plus the cost of
sorting each shell, O(Σ sᵢ log(1 + sᵢ)). With bounded bond degree,
setup is linear in the number of atoms.
