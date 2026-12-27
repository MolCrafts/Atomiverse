# A terminal transfer with bending energy

The hand-specified five-bead deck in
`tools/openmm_oracle/inputs/generalized_reptation.json` uses distinct tags and
zero-based row endpoints. Row 0 leaves a trimer across the x boundary and
attaches to a dimer across the y boundary. The reverse exchanges their roles.
The bond-only control drops both angle terms. In reduced units map one
length to 1 Å and one energy to 1 eV, with thermal energy 1 eV.

## Reproduce

From the repository root, with the Python extension and OpenMM available,
compile `trace.cpp` here and `benchmarks/compare/generalized-reptation-openmm/scores.cpp`
as separate C++20 programs with the CPU test compile flags and Atomiverse
libraries. Set `TRACE` and `SCORES` to their executable paths.

```sh
export PYTHONPATH="tools/openmm_oracle:${PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENMM_CPU_THREADS=4
python -B tools/openmm_oracle/pin_generalized_reptation.py --input tools/openmm_oracle/inputs/generalized_reptation.json --platform Reference > regressions/mc/generalized-reptation/openmm.jsonl
python -B regressions/mc/generalized-reptation/replay.py "$TRACE"
python -B benchmarks/compare/generalized-reptation-openmm/compare.py "$SCORES" 5
```

The pin records OpenMM 8.6.1.dev-b399af4 Reference energies as
[bond, angle, total] in eV. Each graph gets its own Context. OpenMM's
`ReferenceHarmonicBondIxn::calculateBondIxn` and
`ReferenceAngleBondIxn::calculateBondIxn` under
`platforms/reference/src/SimTKReference` use periodic displacements.
For $K_b(r-r_0)^2+K_a(\theta-\theta_0)^2$, OpenMM's half-prefactor and
nm units require multiplying the bond constant by 200 and the angle
constant by 2 before converting eV to kJ/mol. Angles are in radians.

The C++ client delegates to Metropolis and prints the trial graph before
disposal. Replay rescores each valid proposal and advances its reference
only on acceptance. Require relative error at most 1e-9 for nonzero energy
changes, exact structural zeros and absolute log-ratio error at most 1e-12.
Appending `omit-angle` or `invert` to the replay command must fail the
energy or log-ratio check respectively.

## Proposal and cost

Following Hastings (1970), [Biometrika 57, 97–109](https://doi.org/10.1093/biomet/57.1.97),
retain same-chain and short-donor choices as null trials. Both directions
choose an ordered pair with probability 1/[E(E−1)]. The reverse picks the
moved bead and its former neighbor. Cartesian translation has unit Jacobian.
For the old and new minimum-image vectors u and v, the log proposal correction
is (|v|²−|u|²)/(2σ²). The prescribed vectors give +0.415 and −0.415.
Only the replaced bond and angle change in the isolated deck.

After linear validation, each trial scans the endpoints and walks the donor
chain in O(N) time. A leaf transfer leaves all distances between other beads
unchanged. At most three old and three new neighbors change their entries
for the leaf. The seven-row transaction therefore costs O(1) and maintains
row order within each shell. All configured evaluators still score the graph.

The benchmark starts 128 periodic random walks of 64 beads in a cube of
side 20. Seed 191 prescribes 20 terminal transfers, committed unconditionally
to keep scoring independent of acceptance. The CPU timer spans the first
proposal through the last trial score, including topology edits. Python
replays the moved coordinates and endpoints on independent chain lists,
reconstructs every bond and angle and prepares one OpenMM CPU context per
trial outside timing. Each batch alternates with 20 OpenMM energy queries.
Run zero warms both paths and fixes the sequence checked on every repeat.
Each total energy must agree within 1e-9 relative. These direct sums have
no solver iterations or convergence thresholds.
