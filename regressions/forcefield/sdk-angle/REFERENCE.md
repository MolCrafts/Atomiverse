# SDK angle and bonded SPICA repulsion

The single-rank reference is LAMMPS 22 Jul 2025 Update 4 (Python package
2025.7.22.4.0), CG-SPICA enabled. From the repository root, run the first
command with LAMMPS installed and the second with Atomiverse and molpy.

```sh
python tools/lammps_oracle/pin_sdk_angle.py > regressions/forcefield/sdk-angle/lammps.jsonl
python regressions/forcefield/sdk-angle/proof.py
```

The template in `tools/lammps_oracle/inputs/sdk-angle/in.angle` uses a
periodic cube of side 20, LJ units, zero-energy bonds, cutoff 2.5 and
unnormalized thermodynamics. JSON rows give the input in tag order starting
at 1. Atom types and triple indices start at zero. Each triple has two bonds
to the center and uses the corresponding row of (K, degrees, repscale).
The last three entries of each pair row give the label, ε and σ.

The pin reads `pe`, `eangle`, `evdwl`, tag-ordered forces and the six
components of virial-only pressure times volume divided by nktv2p
(xx, yy, zz, xy, xz, yz) after `run 0`. The replay uses fresh Frames with
`Evaluate.run(frame)` and `MD.run(frame, 0)`. Each nonzero component must
match within 1e-8 relative. Analytic zeros use 1e-12 absolute as in the SDK
pair archive. The endpoint-only minimum and above-minimum cases require
exact zeros. As a negative control, omitting repulsion must fail the
combined energy check on each driver.

## Observable and implementation

See [LAMMPS CG-SPICA](https://github.com/lammps/lammps/tree/stable_22Jul2025_update4/src/CG-SPICA)
in `angle_spica.h` (sdk registration), `angle_spica.cpp`
(`AngleSPICA::init_style`, `compute`, `ev_tally13`), `lj_spica_common.h`
and `pair_lj_spica.cpp` (`PairLJSPICA::init_one`). The run uses the
molecular image in `compute`. The diagnostic `single` can choose a different
endpoint image.

For minimum-image legs u and v from the center, the bend is K(θ−θ₀)²
with θ from the clamped normalized dot product. The gradient divides by
max(sin θ, 0.001). Set d = u−v, r = |d| and U = A/rⁿ − B/rᵐ where
A = Cεσⁿ and B = Cεσᵐ. For (9,6), (12,4), (12,5), (12,6) the respective
C values are 6.75, 2.59807621135332, 3.20377984125109 and 4.
Below r* = σ(n/m)^(1/(n−m)), add U(r)−U(r*) to angle energy and opposite
forces ±(nA/rⁿ − mB/rᵐ)d/r² to the endpoints. Using the combined endpoint
forces in u⊗Fᵢ + v⊗Fₖ therefore includes the radial virial exactly once.
The symmetric table takes O(T²) space for T atom types. Type validation
and a fused angle traversal cost O(atoms + angles) per evaluation.
Multiplications and square roots of inverse squared distance supply all powers.

The angle takes its own explicit endpoint table so it can run without a
nonbonded list or an active ordinary 1–3 pair. We use a global switch because
LAMMPS enables full repulsion for all types when any scale is positive.
Compare `fraction` with `combined`, and `mixed` with `disabled`. Only
`ordinary` retains the separate 1–3 pair energy. The other isolated decks
exclude it, so the replay can omit the pair evaluator.

## Liquid benchmark

Run `benchmarks/compare/angle-charmm/bulk.py MODE --style sdk --atoms 50001`
in one scratch directory with one OpenMP thread. Use LAMMPS for `prepare`
and `check-lammps`, then Atomiverse for `check-cpu`. The latter checks
total and angle energies and each force at 1e-8 relative and prints the
initial fraction below r*. Alternate `lammps` and `cpu` five times.
The shared 500-step equilibrated liquid has density 0.8, harmonic bonds
(200, 1), SDK angles (25, 70°), 9–6 coefficients ε = σ = 1, cutoff 2.5,
skin 0.3 and special weights (0, 0, 1). Each run advances 100 NVE steps of
0.002 from the same positions and velocities.
