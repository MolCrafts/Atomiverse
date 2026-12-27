# External forces on massless sites

Run the first command with LAMMPS 22 July 2025 Update 4 (Python distribution
2025.7.22.4.0 with EXTRA-FIX and MOLECULE). Run the second with Atomiverse,
molpy and NumPy. Both start in the repository root.

```sh
python tools/lammps_oracle/pin_virtual_sites_force_order.py
python regressions/md/virtual-sites-force-order/replay.py
```

`pins.jsonl` records the first command's stdout in metal units (Å, eV,
eV/Å, e, V/Å). Line 1 comes from `inputs/virtual_sites_force_order/in.water`
under `tools/lammps_oracle` and the subsequent field commands in the pin
script. Lines 2–4 and 5–7 use `pin_wall_lj.pin` and `inputs/wall-lj/in.wall`
for LJ 9-3 and 12-6 respectively. Each triple contains x-low, x-high and
z-high faces. The last uses the negative cross coefficient. Wall records
contain raw O, H1, H2, M forces and the signed reaction on the plane.

The field reference uses LAMMPS tag `stable_22Jul2025_update4`,
`src/fix_efield.cpp` (`FixEfield::setup`, `post_force`) and
`src/EXTRA-FIX/fix_efield_tip4p.cpp` (`FixEfieldTIP4P::init`, `post_force`).
The pair style in `src/MOLECULE/pair_lj_cut_tip4p_cut.cpp` carries the
geometry. Intramolecular interactions are excluded and the stiffnesses
and LJ epsilon vanish. The field-off forces must vanish. The oxygen row
carries the M charge in LAMMPS. Atomiverse uses an explicit M with charge
−1.04 e, each hydrogen +0.52 e and neutral oxygen. In metal units
$F_i=q_i E$ and $U=-\sum_i F_i\cdot r_i$ for unwrapped positions.
Writing $x=0.9572\cos(104.52^\circ/2)$, the bisector is along +x.
Neutrality gives zero resultant. The torque about O follows by summing
$r_i\times F_i$ and equals $2(0.52)(x-0.15)(0,-E_z,E_y)$.

LAMMPS `src/fix_wall_lj93.cpp` and `src/fix_wall_lj126.cpp`
(`precompute`, `wall_particle`) evaluate shifted planar potentials on
explicit rows. The checker applies virtual work to their printed forces.
For $u=H_1-O$, $v=H_2-O$ and $M=O+au+bv+c(u\times v)$,
differentiating $F_M\cdot\delta M$ gives increments
$aF_M+c(v\times F_M)$ and $bF_M+c(F_M\times u)$ on H1 and H2.
O gets the balance of $F_M$. Use $a=b=0.15/(2x)$ and $c=0$ for the
weighted site, or $a=b=0.1$ and $c=-0.3$ Å⁻¹ for the cross case.
The existing scatter takes linear time in the site count. It runs once
on the sum of pair and external loads, preserving direct parent loads.

The gate is relative error at most 1e-8 per nonzero component and absolute
error at most 1e-12 for analytic zeros. Cleared site forces must be exactly
zero. The replay reorders tags, checks initial parent forces, energy,
torque and wall reactions, combines the field and walls and checks site
clearing after a continued Verlet step. SHAKE and RATTLE also compare the
field against equivalent direct parent charges obtained from the field
pin divided by its nonzero x field component. These checks supplement
the OpenMM snapshots in the sibling `virtual-sites` case.

Pass `--cuda` to the replay to repeat each case on a local FP64 device.
The default post-force orders are 100 for external loads, 110 for the
single reverse pass and 120 for distance constraints. The replay requests
the CUDA virial with a pressure recorder and compares all six components,
positions, velocities, forces, energies and reactions to CPU at 1e-9
relative tolerance (1e-12 absolute for analytic zeros). For either z wall
alone, reflection about the oxygen's xz plane exchanges the hydrogens,
preserves the constructed site and leaves the potential invariant. The
oxygen y force and velocity and the yz moment are therefore zero on
both snapshots. The replay checks each against zero on both devices.
A negative control
that restores order 50 leaves force on M in both the field-only and
wall-only tests in `python/tests/test_virtual_sites_force_order.py`.

At both snapshots the replay evaluates the shifted wall energy and its
negative gradient at the returned positions. The wall contributes
$\sum d F_{\rm inward}$ to the normal virial. The uniform field has no
direct virial. For $n=u\times v$ the derivative of the cross product under
a linear deformation $A$ follows from
$(Au)\times(Av)=\det(A)A^{-T}n$. The additional symmetric moment is
$c[(n\cdot F_M)I-n F_M^T-F_M n^T]$. Evaluating it directly avoids
cancellation between parent moments for planar configurations.
The CUDA kernel maps one thread to each site, adds parent forces through
the shared fixed-point accumulator and reduces moments by block.

## Bulk comparison

Run `OMP_NUM_THREADS=1 python benchmarks/compare/virtual-sites-force-order/compare.py`
with both Python packages available. A jittered 23³ lattice of waters at
3.106 Å spacing gives about 1 g/cm³. Each sample evaluates a fresh static
snapshot with periodic boundaries, 9 Å truncated Coulomb, 1 Å skin,
14.399645 eV Å/e² and all intramolecular interactions excluded. There is
no integration or iterative convergence criterion. The field uses 36,501
implicit-site LAMMPS atoms and 48,668 explicit Atomiverse rows. The
wall uses 48,668 rows in both engines. Its explicit LAMMPS M rows have
a positive placeholder mass required by LAMMPS at zero steps. The timed
reference includes gathering local indices by tag and partitioning their
forces. Both clocks include the public force call and neighbor setup.
Input construction and comparison are outside the clocks. One warmup
pair precedes five alternating pairs. Every sample checks energy and all
force components.

With `--device cuda`, the comparison alternates device and host MD calls
in the same process without importing LAMMPS. It checks each sample
against the host at 1e-9 relative tolerance, with exact zeros for M.
