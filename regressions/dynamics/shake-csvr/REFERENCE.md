# SHAKE on an oblique X–H bond

Run `python -B tools/lammps_oracle/pin_shake.py` at the repository root with
the LAMMPS 22 July 2025 Python module (20250722), one MPI rank. The script
fills `tools/lammps_oracle/inputs/shake/in.dimer` for each geometry. These
records cover deterministic NVE with SHAKE. No thermostat is active.

## Inputs

All quantities use reduced LJ units. The periodic cube has side 24.

| Tag | Mass | Position | Velocity |
| --- | ---: | --- | --- |
| 1 | 12.011 | (6, 6, 6) | (0.01, 0.02, −0.03) |
| 2 | 1.008 | (6.872, 6.3924, 6.5232) | (0.04, −0.06, −0.02) |
| 3 | 12.011 | (9.8, 8.1, 8.4) | (−0.02, 0.03, 0.01) |

The X–H displacement is 1.09 times (0.8, 0.36, 0.48), perpendicular to
the relative velocity. For `shake-image`, translate all three sites by
17.5 along x and wrap to (23.5, 0.372, 3.3) in tag order. Tag 2 has x
image flag +1 so that the bond crosses the periodic face.

Bond type 1 joins tags 1 and 2 with zero harmonic stiffness and equilibrium
length 1.09. Their mutual LJ interaction is excluded. Both interact with
tag 3 through shifted LJ with ε = 0.0104, σ = 3.4 and cutoff 8.5.
The deck applies `fix shake 1e-8 500 0 b 1` followed by `fix nve` at a
timestep of 0.1. Each case samples setup (`run 0`) and the end of one
uninterrupted `run 10 pre no` using that same setup.

## LAMMPS output

Each key ends in the step number. Each array contains total potential
energy, nine force components including SHAKE, nine wrapped coordinates,
and six extensive virials (xx, yy, zz, xy, xz, yz). Each atom block uses
xyz triples in ascending tag order. The virials include the constraint
contribution and exclude kinetic energy. The script converts the six
`compute pressure NULL virial` components by multiplying by volume and
dividing by `nktv2p`.


Compare each nonzero energy and force component at 1e-8 relative to LAMMPS.
Compare energy, forces and all six virial components between backends at
1e-9 relative in FP64. For an exactly zero reference use the same numeric
limit as an absolute error in LJ units. The 0.1 timestep limits amplification
of coordinate roundoff by the inverse squared timestep.

```jsonl
{"shake/0": [-0.013847190145429933, 0.009834307688603956, 0.00475041582069533, 0.006000577647261928, -0.004741256481415344, -0.0018769479304094243, -0.002765794662317675, -0.005093051207188611, -0.0028734678902859064, -0.003234782984944253, 6.0, 6.0, 6.0, 6.872, 6.3924, 6.5232, 9.8, 8.1, 8.4, -0.0234879702391109, -0.006770796937493059, -0.009210542931190814, -0.012555876578403463, -0.014703948288329173, -0.007878342093876388]}
{"shake/10": [-0.013810766698141734, 0.010293462682187381, 0.004234895454468369, 0.006261178471357539, -0.004928771575054268, -0.001083643327468642, -0.002749989517585447, -0.005364691107133112, -0.003151252126999727, -0.003511188953772092, 6.010415378495944, 6.020190723622398, 5.97025319945668, 6.909613840313217, 6.331592587227469, 6.501827282354573, 9.77978487535172, 8.12987703693665, 8.409862003223079, -0.02465344683821848, -0.006985602033790683, -0.01002775063909903, -0.012852644057633002, -0.01570775488427192, -0.008263859139903686]}
{"shake-image/0": [-0.013847190145429933, 0.009834307688519393, 0.004750415820657277, 0.006000577647211191, -0.00474125648133079, -0.001876947930371375, -0.002765794662266941, -0.005093051207188602, -0.0028734678902859016, -0.003234782984944248, 23.5, 6.0, 6.0, 0.372, 6.3924, 6.5232, 3.3, 8.1, 8.4, -0.023487970239037155, -0.006770796937478121, -0.00921054293116426, -0.012555876578370264, -0.014703948288284916, -0.007878342093856468]}
{"shake-image/10": [-0.013810766698141741, 0.010293462682434439, 0.0042348954545539125, 0.006261178471503558, -0.004928771575286872, -0.0010836433275492035, -0.0027499895177229327, -0.005364691107133036, -0.003151252126999681, -0.003511188953772041, 23.510415378495942, 6.020190723622398, 5.970253199456682, 0.4096138403132187, 6.331592587227469, 6.501827282354574, 3.2797848753517185, 8.12987703693665, 8.409862003223079, -0.024653446838433915, -0.006985602033816456, -0.01002775063917426, -0.012852644057707545, -0.015707754884399246, -0.008263859139947734]}
```

## Public MD comparison

Compile `client.cpp` as C++20 against `atomiverse` for CPU or as CUDA
C++20 for both backends. Pass `cpu` or `cuda` as its sole argument.
It requests pressure so the configurational virial is available, then
prints the same records in tag order. Compare each record by key.

The force convention follows LAMMPS stable_22Jul2025,
`src/RIGID/fix_shake.cpp`, functions `setup`, `unconstrained_update`,
`post_force` and `shake`. In these units predict each position as
\(x^*=x+\Delta t\,v+hF/m\), with \(h=\Delta t^2/2\) for startup
and \(h=\Delta t^2\) with half-step velocities. Let \(r\) and \(s\)
be the current and predicted minimum-image separation vectors and
\(w=1/m_i+1/m_j\). For a single bond the equation
\(|s+\lambda w r|^2=d^2\) has coefficients
\(a=w^2 r^2, b=2w s\cdot r, c=s^2-d^2\).
Use the smaller root in the form
\(-2c/(b+\operatorname{copysign}(\sqrt{b^2-4ac},b))\).
The reaction is \(\pm\lambda r/h\) and the virial is
\(\lambda r\otimes r/h\). A singular update or negative discriminant
leaves the residual for the convergence check.

## Drift after rescaling

LAMMPS `src/EXTRA-FIX/fix_temp_csvr.cpp`, functions `end_of_step` and
`resamplekin`, rescales velocities after the force prediction. The
stochastic streams differ, so the independent observable for the metal-unit
mixture in `python/tests/test_cuda_md_shake_csvr.py` is the 1.09 Å
minimum-image length. For two atoms in the same COM-biased group the
relative drift changes by \(\Delta t(\alpha-1)(v_i-v_j)\).
With 64 constraints, the two group temperatures use 317 and 189 degrees
of freedom. At a squared-distance relative tolerance of 1e-8 and 500
iterations, require every final length within 1e-6 Å, both late means
strictly between 47 and 53 K, the uncorrected DOF reading below 45 K,
and all 50 late samples within 1e-6 relative between backends.

Atomiverse rechecks the drift before the next Verlet kick using the
full-step velocities and the total force including the earlier reaction.
For a residual outside tolerance, the same solve gives the displacement
still required. Applying \(\pm\lambda r/(m\Delta t)\) to the velocities
produces that displacement and conserves pair momentum. This impulse
does not alter the previous force virial or CSVR's recorded kinetic
energy transfer. The work is linear in the number of isolated bonds and
linear per sweep for coupled clusters. One CUDA thread handles each
disjoint cluster using the existing prediction and multiplier buffers.
