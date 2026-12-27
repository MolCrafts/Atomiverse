# Parallel water chains, RHF/STO-3G

The external records in `pyscf.jsonl` come from PySCF 2.15.1. Reproduce
them from the repository root with eight OpenMP and BLAS threads.

```bash
d=regressions/scf/rhf/water-chain
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
python -B tools/pyscf_oracle/pin_rhf_water_chain.py \
  --inputs "$d/inputs.jsonl" --out raw-replay.jsonl \
  --basis sto-3g --guess minao --tol 1e-12 --density-tol 1e-12 \
  --commutator-tol 1e-6 --max-cycle 200 --level-shift 0
python -B "$d/check.py" cpu
```

Each input selects a neutral singlet chain from
`benchmarks/perf/scf/pin_pyscf.py::atoms`. The three atoms of each
monomer share an x coordinate, increasing by 4 Å per monomer. The dimer
exercises the convergence controls. The 22–23 water failures, 24-water control and 25–30 water
sweep use the same Cartesian basis and orientation. The compact 22-water control
places monomer w (zero-based) at x = 3.2 (w mod 5) Å and adds
3.2 floor(w / 5) Å to y. Its incomplete last row breaks both chain
reflections, so every component receives the relative check.

## Pin and convergence

PySCF's `scf/hf.py::kernel` builds the physical Fock after each density
update. The callback requires all three strict inequalities, including
on the final diagonalization.

- Absolute total energy change below 1e-12 Ha.
- Frobenius norm of the change in spin-summed AO density below 1e-12.
- Orthonormal commutator norm below 1e-6. For a doubly occupied
  projector the two off-diagonal blocks have opposite signs and equal
  norms, so this is √2 times PySCF's occupied–virtual gradient norm.

The reference starts from MINAO with zero damping and shift. Once the
density change falls below the square root of its tolerance the reference
finishes with unmixed Focks to avoid extrapolating nearly dependent
residuals. A rejected final check resumes from the last determinant and
counts against the 200-cycle budget. Each output line contains the first,
last and canonical checks, total energy in Ha and the negative of
`grad/rhf.py::Gradients.kernel` in Ha/Bohr. For example, the 30-water
record gives −2248.851158771694 Ha.

## Replay and limits

The replay uses fresh methods for `run` and `forces` to avoid a warm start.
It converts eV/Å to Ha/Bohr with the constants in `benchmarks/scf/hf.py`.
Both energies must pass 1e-9 relative and 1e-8 Ha absolute. Every force
must meet the existing 1e-6 Ha/Bohr absolute check, and each nonzero
component must also meet 1e-9 relative with no denominator floor.

Reflection across y = 0 exchanges the two hydrogens and fixes each
oxygen, so every oxygen y force vanishes. In odd chains reflection about
the central monomer's x plane fixes all three central atoms, so their x
forces vanish too. The replay prints the signed differences for these
zeros and the worst remaining component (zero-based atom index).

The strict relative force check currently fails even though the energy
and absolute force checks pass. Small longitudinal forces near the center
are sensitive to cancellation. Independent PySCF runs also differ by more
than 1e-9 relative there. The replay exits unsuccessfully for any failed
case after printing the whole sweep.

### Checking the precision of a pin

The replay reports `pin_reflection_atoms` and `pin_reflection_bound`.
For two corresponding atoms in opposite monomers let the printed x
forces be a and b. Reflection requires exact forces f and −f. If each
relative error is at most r, the triangle inequality gives
|a+b| ≤ |a−f| + |b+f| ≤ r (|a|+|b|). The largest lower bound over
noncentral pairs measures how well a reflection-symmetric answer could
possibly match this pin. It leaves the comparison and verdict unchanged.

For example, in the 30-water record the x forces on atoms 43 and 46
are 1.2638506745061423e-9 and −1.2638504610267345e-9 Ha/Bohr.
This pair alone requires r ≥ 8.4455e-8. The discrepancy in the reference
does not explain the entire observed CPU error.

With a CUDA-enabled installation, run `python -B "$d/check.py" cuda`
for the same coordinates and energy tolerance. The standalone CUDA
constructor exposes no separate density or orbital threshold. The
replay records exceptions for each operation and continues the sweep.

### Repeatability on identical coordinates

Repeating the pin command above with only the 30-water input gave
−1.2638500538003986e−9 Ha/Bohr for atom 46 along x after 23 cycles.
The archived 22-cycle solve gave −1.2638504610267345e−9 Ha/Bohr.
Both PySCF 2.15.1 canonical checks passed, with density changes of
5.6675e−13 and 6.1648e−13 respectively. Applying the triangle inequality
to the difference of these two values gives a minimum relative error
of 1.61105e−7 for any single answer compared with both runs. The replay
continues to compare against the archived value at 1e−9.

## Independent precision study

Use fresh output paths. The raw command above saves the entire iteration
history and exits unsuccessfully if any solve exhausts its budget. The study
records failed solves too. Each case runs in a fresh process. Set
`PIN_WORKERS` to limit concurrent processes (default one).

```bash
d=regressions/scf/rhf/water-chain
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8 \
python -B tools/pyscf_oracle/pin_rhf_water_chain_precision.py \
  --inputs "$d/inputs.jsonl" --out precision.jsonl
python -B -m unittest discover -s "$d"
python -B "$d/compare.py" raw-replay.jsonl precision.jsonl
```

For each chain translate x by its mean. Verify all pair displacements,
species and permutations under x reversal (reverse monomer order) and
y reversal (swap the two H atoms). Retain the original axes. PySCF
`grad.rhf.grad_elec` contracts derivatives of the core, Coulomb, exchange
and overlap integrals with the density and energy-weighted density.
Negate its sum with `grad_nuc`. Apply PySCF `grad.rhf.symmetrize` to this
force, equivalent to averaging I, Rx, Ry and RxRy acting on both atom
indices and vectors. Store the unprojected values, pair bounds, correction,
net force, torque and norm of FDS − SDF from a rebuilt physical Fock.
The compact case stays in C1 without projection.

PySCF 2.15.1 ran at one and eight OpenMP threads with BLAS set to one,
using screened direct J/K (threshold 1e-16) and cached packed integrals.
Compare every ordered pair at the replay limits. The comparison exits
unsuccessfully on disagreement or incomplete convergence. The controls
exercise the same force comparison using the archive and deliberate
corruptions. For an independently certified set the replay command is
`python -B "$d/check.py" cpu certified.jsonl`.

**Certification failed.** In two double-precision sweeps only the dimer passed all pairwise
checks. In the second sweep the 30-water projected x force on atom 43
was 1.2638506120560976e-9 (one thread, direct) and
1.2638497776541056e-9 (one thread, cached) Ha/Bohr. The respective
physical commutator norms were 1.0677623753624142e-12 and
1.0832429645583114e-12. The relative difference was 6.6021e-7.
The compact cached one-thread solve exhausted 200 cycles in both sweeps.
The other compact runs differed by up to 2.6360e-9 relative in the second
sweep. The initial eight-thread raw compact solve also exhausted 200 cycles.
Its repeat converged in 142 cycles before the final check. All 11 raw
CPU replays missed the relative force limit.

No certified file is published. Establishing the small longitudinal
components requires independent higher-precision analytic gradients.
PySCF's libcint interface uses double-precision inputs and outputs.
Increasing precision after the derivative contractions cannot recover
digits lost there.

### Isolating nuclear repulsion

PySCF 2.15.1 can evaluate `grad_nuc` in extended precision without
changing the electronic calculation. On the second sweep, replacing
only this term changed a 30-water projected force component by up to
5.2230e-9 relative to the total component. The one-thread direct and
cached observations still differed by 6.6021e-7 relative. All chains
from 22 through 30 waters missed the 1e-9 limit after the correction.

To repeat this diagnostic, run the following from the regression
directory with the original double-precision sweep from
`98dd777e5` as `precision.jsonl`. The coordinates
are promoted after conversion to Bohr to hold the geometry fixed.
The correction has the sign of the old gradient minus the new one
because force is minus gradient. It is common to both observations
and leaves their absolute difference unchanged up to rounding.
This isolates sensitivity to nuclear arithmetic. It cannot restore
precision lost in the electronic derivatives or the original sum.

```python
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib
from pyscf.grad import rhf

from check import check_forces, observations

study = observations(Path("precision.jsonl"), True)
for waters in range(22, 31):
    direct = study[waters, None, "direct", 1]
    cached = study[waters, None, "cached", 1]
    mol = gto.M(atom=direct["atoms_angstrom"], basis="sto-3g",
                cart=True, symmetry="C2v", verbose=0)
    nuclear = rhf.grad_nuc(mol)
    coords = mol.atom_coords().astype(np.longdouble)
    with lib.temporary_env(mol, atom_coords=lambda: coords):
        extended = rhf.grad_nuc(mol)
    assert np.finfo(extended.dtype).nmant > 52
    delta = rhf.symmetrize(mol, (nuclear - extended).astype(float))
    corrected = np.asarray(direct["forces_au"]) + delta
    shift, spread = {}, {}
    check_forces(direct, corrected, shift)
    check_forces(dict(direct, forces_au=corrected),
                 np.asarray(cached["forces_au"]) + delta, spread)
    print(pyscf.__version__, waters, shift["max_relative"], spread["max_relative"])
```


### Extended electronic reductions

The current precision command runs PySCF 2.15.1's own `grad_elec` with
extended precision for its NumPy contractions and gradient accumulator.
The override is local to the PySCF gradient module in each worker.
It also promotes the Bohr coordinates for `grad_nuc` and combines both
gradients before rounding to double for projection. The raw command
continues to use PySCF defaults. The field `reduction_bits` counts
significand bits including the leading bit.

With 64 significand bits, only the dimer passed. All nine long chains
converged in all four configurations but failed pairwise agreement.
For 30 waters, the one-thread cached and direct x forces on atom 43 were
1.2638497992026106e-9 and 1.2638505904496106e-9 Ha/Bohr. Their relative
difference was 6.26061e-7. Both cached compact solves exhausted 200 cycles
and the two direct solves differed by 1.48362e-9 relative.

The density, derivative integrals and native derivative J/K contractions
still use double precision. This experiment rules out promotion of the
final contractions alone as a remedy. It does not isolate which earlier
operation limits the accuracy.

### Extended SCF energy traces

The precision command now also passes an extended density operand to
PySCF 2.15.1 `scf.hf.energy_tot` for both electronic energy traces.
The convergence callback computes the absolute change before rounding
the energy and change separately for JSON. Subtracting the serialized
energies can therefore give a different change. The SCF density used for
J/K and the derivative integrals remain double precision.

With eight OpenMP threads initially, one OpenBLAS and MKL thread and
16 workers, the one- and eight-thread direct and cached sweep passed
only for the dimer. All nine long chains converged but failed the force
gate. The worst relative discrepancy for 30 waters was 4.23405e-7.
The compact eight-thread cached run passed its canonical check after
41 cycles. The one-thread cached run needed a check beyond the budget
of 200 and was rejected. The other three compact observations disagreed
by up to 5.31056e-9 relative. These runs do not certify replacement pins.

### Incremental cached J/K and fixed-density derivative check

The precision command above now uses a second PySCF RHF object to
own the packed integrals for the cached path. Its bound `get_jk` supplies
the original solver. This keeps the solver's own `_eri` empty so that
`scf.hf.SCF.get_veff` uses the same incremental update on both paths.
Linearity gives V[D] = V[D₀] + V[D − D₀] for V = J − K/2. The
physical commutator still uses a fresh full-density contraction.

For each converged determinant the driver calls PySCF `grad_elec` twice.
Only the second `Gradients.get_jk` call changes OpenMP thread count
(one to eight or eight to one). The same nuclear gradient and projection
apply to both. The study saves the second force as `alternate_jk_au`.
The comparator checks it against the first with the same component
limits, separately from comparisons between independently solved cases.
Regenerate the study file before using this check.

All 44 PySCF 2.15.1 solves passed both convergence checks. The compact
cached solves took 48 and 28 ordinary cycles at one and eight threads.
Only the dimer passed certification. For 30 waters the one-thread cached
and direct x forces on atom 43 were 1.2638497968370858e-9 and
1.2638504802320953e-9 Ha/Bohr, differing by 5.40725e-7 relative.
Holding the eight-thread direct orbitals fixed gave 1.2638501836184816e-9
and 1.2638501076185034e-9 Ha/Bohr with eight and one derivative threads.
The relative difference of 6.01337e-8 alone exceeds the limit.
The compact case also failed this fixed-density check at 1.18620e-9.

PySCF's `scf/_vhf.py` converts the real density to double for the
contraction and `gto/moleintor.py` supplies double Cartesian integrals.
Extended final reductions cannot establish the missing precision in
those inputs or contractions. No replacement record is certified.

### Shell-resolved derivative contractions

The SCF threshold does not set gradient screening. PySCF 2.15.1
`grad/rhf.py::get_jk` creates a separate `_VHFOpt` with default
threshold 1e-14. The precision driver now sets this threshold to 1e-20
and uses `scf/jk.py::get_jk` with one k shell per call. For each shell
the two PySCF scripts contract the same density columns D[:, k] with
the derivative integral (∇i j | k l), summing over l for J and j for K.
Summing the negative results over k gives the two matrices expected by
`grad.rhf.get_veff`. Screening uses the full density once, before slicing.
The unrestricted shell ranges for j and l require s1 symmetry. This
retains quartic work before screening and quadratic matrix storage.

The shell sums use extended precision. Individual integrals and each
PySCF contraction still use double precision. To check the decomposition
against unsliced PySCF on an asymmetric water molecule, run

```bash
python -B -m unittest discover -s tools/pyscf_oracle -p test_pin_rhf_water_chain.py
```

Regenerate the precision observations for the comparator. All 44 solves
converged with PySCF 2.15.1. At fixed density, only chains of 22 and 30
waters failed, with maximum relative differences of 1.77477e-9 and
1.35647e-9. The compact control gave 5.11034e-11 at fixed density but
4.37859e-9 across solves. For 30 waters the cached one- and eight-thread
solves gave x forces on atom 43 of 1.2638498052255045e-9 and
1.2638506253570427e-9 Ha/Bohr, a relative difference of 6.48915e-7.
Only the dimer passed all comparisons. These observations rule out
derivative thread scheduling alone as the explanation. They do not
certify a replacement reference.

### Nuclear attraction and a change of origin

The precision command also resolves the one-electron core by nucleus.
For point charges the core is T − Σₐ Zₐ Vₐ, where PySCF's
`with_rinv_at_nucleus(a)` selects Vₐ for `int1e_rinv`. Sum in extended
precision and round once for the SCF solver. For the bra derivative use
`int1e_ipkin` and `int1e_iprinv` with the opposite sign, retaining
extended precision for the sum. PySCF's `grad.rhf.hcore_generator`
still supplies the operator derivative and both AO legs. This costs one
AO matrix per nucleus in work and one matrix at a time in storage.
The unit test above compares both sums to the unsplit PySCF calls.

At fixed orbitals, translate all centres used by the core derivative
by ⅛ Bohr along x. Verify that each shifted coordinate is represented
exactly. Keep the overlap, derivative J/K and nuclear repulsion terms
unchanged. A common translation leaves every relative displacement in
the core integrals unchanged. Compare the resulting `translated_core_au`
to the primary force with the same componentwise checks as the thread
control. This tests sensitivity to the choice of origin alone.

All 44 PySCF 2.15.1 solves converged. The largest relative change from
translation was 1.44031e-13. Changing derivative threads at fixed
density still gave 1.29175e-9 for 22 waters and 1.29014e-9 for 30.
Independent one-thread cached and direct solves for 28 waters gave
1.6648819695998469e-9 and 1.6648826400063738e-9 Ha/Bohr on atom 40
along x, differing by 4.02675e-7 relative despite identical reported
energies. The compact control differed by up to 5.84118e-9 across
solves. Only the dimer passed all checks. The separate sums leave the
individual libcint integrals, SCF diagonalization and native J/K in
double precision. The result does not certify a new pin.

### Primitive versus contracted core derivatives

PySCF 2.15.1 `grad.rhf.hcore_generator` adds the bra contribution
in place to the operator derivative. A double-precision destination
rounds the extended sum before the density contraction. The study now
promotes the integral arrays on a private molecule copy before that
addition. The ordinary raw replay is unchanged.

The precision command above also computes `primitive_core_au` at
the same orbitals. PySCF's `Mole.decontract_basis(aggregate=True)`
returns primitive functions and the matrix C mapping them to the
original basis. Because C is independent of nuclear position, each
core derivative in the original basis is Cᵀ h′ C. Apply both sparse
matrix products in extended precision before PySCF contracts with
the original density. This requires quadratic storage in the number
of primitives and quadratic transformation work per atom for STO-3G,
whose number of primitives per contracted function is fixed.
Both paths still receive double-precision primitive integrals from
libcint. This check measures contraction sensitivity only.

All 44 PySCF 2.15.1 solves converged. Across the eleven geometries the
largest relative changes at fixed density were 5.62477e-10 for primitive
contraction (30 waters), 2.86027e-13 for translation (compact control)
and 1.46736e-9 for derivative J/K thread count (24 waters). For 26 waters
the direct one- and eight-thread solves gave x forces on atom 37 of
2.2383061276960094e-9 and 2.2383070312496918e-9 Ha/Bohr, respectively.
They differ by 4.03677e-7 relative. Only the dimer passed every check.
The archived raw data remain the sole pins. Certification still requires
independent resolution of the SCF and derivative J/K discrepancies.
