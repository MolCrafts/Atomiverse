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
The client reports the median of nine wall times after one warmup.
[proof.py](proof.py) reads the adjacent archive directly. Run
`python proof.py cpu` and `python proof.py cuda` with the matching extension.
Python uses zero-step CPU MD and CUDA `Evaluate` to request the full virial.
Both drivers install the evaluators returned by `forcefield.compile` for
the two torsions.

Compare the full set of unique IDs and tags, rejecting nonfinite or
missing components. Require relative error at most 1e-8 against LAMMPS and
1e-9 for CUDA against CPU in FP64, separately for energy, each force and
each virial component. Require exact zeros for inactive interactions and
allow 1e-12 absolute in native units for isolated mathematical zeros.
In particular, the right-angle OPLS second and fourth harmonics have
zero derivative (sin π and sin 2π). LAMMPS prints residuals up to
4.90e-16 in these forces and virials.

## Parameters and source correspondence

Source paths refer to [LAMMPS stable_22Jul2025](https://github.com/lammps/lammps/tree/stable_22Jul2025/src).
Bonded cases use zero pair energy and one consecutive tuple in tag order.

- `MOLECULE/dihedral_charmm.cpp`, `DihedralCharmm::compute` and `coeff`.
  Parameters are K, multiplicity, phase in degrees and zero pair weight.
  Reflecting the geometry reverses the signed angle in K[1+cos(nφ−δ)].
  The C++ client converts the phase to radians.
- `MOLECULE/dihedral_opls.cpp`, `DihedralOPLS::coeff` and `compute`.
  Each of K1 through K4 is halved. Expanding cos(nφ) in cos φ gives
  ascending coefficients [(K1+2K2+K3)/2, (K1−3K3)/2, −K2+4K4, 2K3, −4K4].
  The four basis vectors and signed mixture test the translated polynomial
  including its constant. Python exercises molpy's conversion independently.
- `MOLECULE/bond_fene.cpp`, `BondFENE::compute`. K, R0, ε, σ use ε=0
  inside the WCA range and 1−r²/R0² above 0.1.
  `MOLECULE/angle_cosine.cpp`, `AngleCosine::compute`, uses K(1+cos θ)
  on acute and obtuse arms. Parameters follow the CG electrolyte input.
- `LEPTON/pair_lepton.cpp`, `PairLepton::eval` and `compute`. Parameters
  are S, σ, cutoff and three LJ special weights. With A=Sσ⁴, subtracting
  the value and tangent at the cutoff gives −A/r⁴−4Ar/rc⁵+5A/rc⁴.
  Lepton differentiates this expression directly. Only type 1 pairs
  interact. The 12, 13 and 14 inputs have consecutive zero-energy bonds
  with type 2 spectators between endpoints. The other dimers are unbonded.
- `pair_born.cpp`, `PairBorn::init_one` and `compute`. Parameters are cutoff,
  shift and tail flags, then A, ρ, σ, C, D for 11 and, when present, 12
  and 22. The dimer follows `metalwalls_oracle/inputs/lammps/in.born_dimer`.
  Shifting subtracts the cutoff energy per interacting pair. The tail
  increments in energy and each diagonal virial scale as inverse volume
  at fixed populations, counting both orders of unlike types. Neither
  operation changes forces. See `compute_pressure.cpp`,
  `ComputePressure::compute_vector` and `virial_compute`. The final deck
  must fail the shift and tail exclusion in `pair.cpp`, `Pair::init`.
