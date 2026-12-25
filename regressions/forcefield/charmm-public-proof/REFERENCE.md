# Six isolated force-field comparisons

The external reference is LAMMPS 22 Jul 2025 Update 4 (20250722), one
MPI rank, metal units. From the repository root, with that LAMMPS Python
module installed, regenerate the output lines with

```sh
python -B tools/lammps_oracle/pin_charmm_public_proof.py > lammps-20250722.jsonl
```

Each line in [the archive](lammps-20250722.jsonl) identifies one input and
its measured outputs. The script fills
`tools/lammps_oracle/inputs/charmm_public_proof/in.single` and, for the
attraction, `in.r4`. It runs zero steps with unit masses in a periodic cube.
The outputs are unnormalized potential energy (eV), Cartesian forces by
increasing atom ID (eV/Å), and the extensive configurational virial
(xx, yy, zz, xy, xz, yz in eV). Multiply the six components of
`compute pressure NULL virial` by volume divided by the running LAMMPS
`nktv2p` constant. This retains the Born pressure tail.

## Replay coverage

Require 47 distinct records in each client output. Compare each backend
directly with LAMMPS, then compare CUDA with CPU within each language.
Also compare C++ with Python on each backend at the same 1e-9 relative
tolerance. Match by case ID and atom tag before comparing components.

| Style | Records | Independent variations |
| --- | ---: | --- |
| CHARMM | 2 | Oblique chain and its reflection, n=3 and δ=37° |
| OPLS | 10 | Four basis amplitudes and one signed mixture at two angles |
| FENE | 1 | Oblique spring inside the WCA range |
| Cosine | 2 | Acute and obtuse angles |
| r⁻⁴ | 14 | Five dimers and three weights for each of three bonded shells |
| Born | 18 | Three geometries, two volumes and raw, shifted or tail-corrected energy |

The generator also requires LAMMPS to reject simultaneous shift and tail
corrections in `pair.cpp`, `Pair::init`. This input has no numerical
record. Atomiverse allows these flags independently, so the comparison
covers only settings that LAMMPS accepts.

## Public clients

Compile [proof.cpp](proof.cpp) as C++20 linked to `atomiverse`. For CUDA
compile the same source as CUDA C++20 with `RADIAL_CUDA` defined and
separable compilation enabled. Both use `Evaluate::run(Frame&)`. With the
archive as standard input, the following command produces the client's
whitespace-delimited input. Only geometry, identities and parameters enter
the calculation.

```sh
python -c '
import json, sys
for line in sys.stdin:
    p = json.loads(line)
    atoms = zip(p["types"], p["positions"], strict=True)
    print(p["id"], p["style"], p["side"], len(p["tags"]),
          *(x for t, xyz in atoms for x in (t, *xyz)), *p["params"])
' < lammps-20250722.jsonl > cases
ATV_LOG_LEVEL=off ./proof < cases
```

Use `--time` for a 4×4×4 replication with unchanged density and topology.
For paired timing, feed both executables the same six lines from `cases`:
`charmm-oblique`, `opls-oblique-mixed`, `fene-oblique`, `cosine-acute`,
`r4-14-fractional` and `born-typed-40-tail`. The client builds once per
case, warms up with one evaluation and reports the median wall time of
nine more calls to `Evaluate::run` in milliseconds.

[proof.py](proof.py) reads the adjacent archive directly. Run
`python proof.py cpu` and `python proof.py cuda` with the matching extension.
Python calls `Evaluate(device=device, units=units).run(frame)` on CPU and CUDA.
For both torsions it installs the evaluators returned by `forcefield.compile`
before the run.

Run `python proof.py compare` to evaluate each of the 47 inputs on both
devices and emit the CUDA record after checking tags and componentwise
parity. This direct FP64 check uses zero absolute tolerance, including
for the small central force in the obtuse angle. Compare the emitted
records separately against LAMMPS as described below.

Compare the full set of unique IDs and tags, rejecting nonfinite or
missing components. Require relative error at most 1e-8 against LAMMPS and
1e-9 for CUDA against CPU in FP64, separately for energy, each force and
each virial component. Require exact zeros for inactive interactions and
allow 1e-12 absolute in native units for isolated mathematical zeros.
In particular, the right-angle OPLS second and fourth harmonics have
zero derivative (sin π and sin 2π). LAMMPS prints residuals up to
4.90e-16 in these forces and virials.

Keep the relative test for atom 2 in `cosine-obtuse`. LAMMPS gives
Fx = −1.326203116111882e−5 eV/Å. At that magnitude even the nearest
multiple of the coarse force increment (2.4131195750697917e−13 eV/Å)
differs by more than 1e−9 relative. An absolute tolerance for this
component would hide the loss of precision.

The [FP64 force accumulator](../small-force-resolution/REFERENCE.md#force-calculation-and-representation)
retains 24 additional bits below the coarse increment. With only the
coarse word, CUDA returned −1.3262031006587075e−5 eV/Å, a relative error
of 1.17e−8 against CPU. Keeping the residual through cancellation gives
−1.326203116112056e−5 eV/Å.

C++ and Python agreed exactly on each backend for all 47 FP64 records.
The largest relative errors for energy, force components and virial
components, respectively, were 9.03e−15, 1.12e−14 and 6.03e−14 or less
for CUDA against CPU. Against LAMMPS, both backends stayed below
3.37e−13, 1.32e−13 and 1.10e−13, respectively.

The negative controls distinguish errors in the energy from errors in
its derivatives. Removing the OPLS constant or Born shift changes only
energy. Halving the Born pressure tail changes only diagonal virials.
The other controls reverse the CHARMM phase or cosine sign, perturb
each OPLS amplitude, add WCA energy to FENE, remove the r⁻⁴ tangent or
omit the shell weight from its energy.

## CUDA evaluation

The torsion, bond and angle kernels in `src/cuda/potentials/` assign one
thread to each topology tuple. Each thread looks up its coefficients,
differentiates the energy below and accumulates the resulting forces on
the tuple's atoms. The block reduces energy and the six independent
components of ∑ᵢ (rᵢ−r₀) ⊗ Fᵢ. The choice of local origin r₀ cancels
because the tuple's forces sum to zero. Work scales with the number of
tuples for these fixed-size terms.

For the two nonbonded cases, the cluster tiles visit candidate pairs
from the neighbor list. The r⁻⁴ case masks excluded and fractionally
weighted pairs out of the ordinary walk. A sparse pass contributes the
fractional pairs once with their shell weights. Born looks up each pair
in a dense type table. Setup sums the volume-independent tail factors
over ordered type pairs in O(number of types²) work. The device divides
those sums by the current volume, so the tail adds constant work per
evaluation. The pair walk scales with the candidate tile count plus the
number of sparse exceptions.

## Parameters and source correspondence

Source paths refer to [LAMMPS stable_22Jul2025_update4](https://github.com/lammps/lammps/tree/stable_22Jul2025_update4/src).
Bonded cases use zero pair energy and one consecutive tuple in tag order.

- `MOLECULE/dihedral_charmm.cpp`, `DihedralCharmm::compute` and `coeff`.
  Parameters are K, multiplicity, phase in degrees and zero pair weight.
  Reflecting the geometry reverses the signed angle in K[1+cos(nφ−δ)].
  The C++ client converts the phase to radians. The force on atom i is
  Kn sin(nφ−δ) ∇ᵢφ, so reversing the phase changes the force pattern.
- `MOLECULE/dihedral_opls.cpp`, `DihedralOPLS::coeff` and `compute`.
  Each harmonic contributes Kₙ[1+(−1)ⁿ⁺¹cos(nφ)]/2 for n = 1,…,4.
  Expanding cos(nφ) in cos φ gives
  ascending coefficients [(K1+2K2+K3)/2, (K1−3K3)/2, −K2+4K4, 2K3, −4K4].
  The four basis vectors and signed mixture test the translated polynomial
  including its constant. Python exercises molpy's conversion independently.
- `MOLECULE/bond_fene.cpp`, `BondFENE::compute`. K, R0, ε, σ use ε=0
  inside the WCA range. With q = 1−r²/R0² above 0.1, the spring contributes
  −KR0² log(q)/2 and the force on atom i is −K(rᵢ−rⱼ)/q.
  `MOLECULE/angle_cosine.cpp`, `AngleCosine::compute`, uses K(1+cos θ)
  on acute and obtuse arms. For unit vectors u and v pointing from the
  center to the ends, the force on the first end is −K[v−(u·v)u]/ℓ,
  where ℓ is the first arm length. Exchange the arms for the second
  force. The center receives the negative sum of both forces.
- `LEPTON/pair_lepton.cpp`, `PairLepton::eval` and `compute`. Parameters
  are S, σ, cutoff, three LJ special weights and the number of consecutive
  bonds starting at tag 1 (zero for unbonded dimers). With A=Sσ⁴, subtracting
  the value and tangent at the cutoff gives −A/r⁴−4Ar/rc⁵+5A/rc⁴.
  Lepton differentiates this expression directly. Below rc the outward
  radial force is 4A(1/rc⁵−1/r⁵). The LJ shell weight scales both energy
  and force. Both vanish at and beyond rc. Only type 1 pairs
  interact. The 12, 13 and 14 inputs have consecutive zero-energy bonds
  with type 2 spectators between endpoints. The other dimers are unbonded.
- `pair_born.cpp`, `PairBorn::init_one` and `compute`. Parameters are cutoff,
  shift and tail flags, then A, ρ, σ, C, D for 11 and, when present, 12
  and 22. The dimer follows `metalwalls_oracle/inputs/lammps/in.born_dimer`.
  For U(r) = A exp[(σ−r)/ρ] − C/r⁶ + D/r⁸, shifting subtracts U(rc)
  per interacting pair and leaves the virial unchanged. With d = rᵢ−rⱼ
  and r = |d|, the force on i is
  d[Ar exp((σ−r)/ρ)/ρ − 6C/r⁶ + 8D/r⁸]/r². For each ordered
  type pair i,j, integrate from rc to infinity with b = 2πNᵢNⱼ/V. The tail
  adds b∫r²U(r)dr to energy and −(b/3)∫r³U′(r)dr to each diagonal virial.
  Check that multiplying each increment by volume gives the same result
  in both boxes. Shear and all forces must agree across all three modes.
  See `compute_pressure.cpp`,
  `ComputePressure::compute_vector` and `virial_compute`.
