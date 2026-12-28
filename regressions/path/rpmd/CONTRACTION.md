# Ring-polymer contraction reference cases

Generate the external records from this directory with OpenMM 8.6.1.

```sh
python -B pin_contraction.py contraction.json > contraction.jsonl
```

The Reference implementation is in OpenMM revision
`b399af4725573963b46d6c1083fdcf7a37615857`,
`plugins/rpmd/platforms/reference/src/ReferenceRpmdKernels.cpp`
(`ReferenceIntegrateRPMDStepKernel::initialize`, `computeForces`, and `execute`).
The public integrator is in `plugins/rpmd/openmmapi/src/RPMDIntegrator.cpp`.
Group 0 acts on all P physical copies. Group 1 acts on M copies.
The two unequal masses are in Da, distances in nm, time in ps, and energy
in kJ/mol. Both bond groups use OpenMM stiffness 2K for energy K(r−r₀)².
The thermostat is disabled. At 300 K the spring frequency per bead is
39.27610880121271 ps⁻¹ from the two-copy calibration.

Records with a `group` field give the ordinary Context's force and energy
on one prescribed copy at time zero. The other records contain physical
positions and velocities from RPMDIntegrator at the indicated physical
time and refinement factor. Per-copy integrator energies and forces
would include uncontracted interactions and cannot serve as slow pins.

## Independent mode checks

For each Cartesian component the input is a centroid plus harmonics
with cosine and sine coefficients from the deck divided by the frequency
index. Sample through floor(P/2) on the physical grid and through
floor(M/2) on the contracted grid. This directly prescribes the expected
slow coordinates without applying the implementation's transform.

For odd M below P, combining each conjugate pair in the truncated Fourier
series gives

    C[a,b] = (1 + 2 Σ_{k=1}^{(M−1)/2} cos(2πk(a/M − b/P))) / P
    Q = Cq
    U = (P/M) Σ_a V(Q[a])
    F = (P/M) Cᵀ f

The last line follows by differentiation. The two precomputed row-major
maps cost O(PM) storage and O(PM²) setup. Projection and expansion cost
O(NPM) per refresh for N atoms. The centroid uses a mean and broadcast,
and M=P copies the entire signal including the even Nyquist mode.
Both special cases cost O(NP). Keep the extensive kinetic energy and
all P spring links. Each physical copy receives U/P in addition to
its own ordinary energy.

For zero rest length and relative displacement d, the energy is
K(P/M)‖Cd‖². The first endpoint force is −2K times d stripped of its
discarded harmonics by orthogonality. For masses m and step h the
centroid relative state advances by powers of the matrix

    [ 1−h²w²/2           h          ]
    [ −hw²(1−h²w²/4)    1−h²w²/2   ]

where w²=4(Kfast+Kslow)/m. Removing P/M from force expansion must fail
the scaled work identity. Keeping one extra harmonic must fail the
discarded-mode check.

Use 1e−9 relative for nonzero analytic values and 1e−12 absolute for
exact zeros. Compare matching OpenMM trajectories in max norm per
field at factors 1, 2 and 4. Require coarse to quarter-step error at
most 4/3 of coarse to half-step error plus 1e−9 times peak magnitude.
Successive differences and peak absolute drift of the effective
Hamiltonian must shrink by factors in [3.8, 4.2] on halving the step.

Run `python -B check_contraction.py` here with the public package installed.
The replay interpolates the isolated OpenMM force samples by their discrete
Fourier coefficients. It also checks zero-rest forces, their mean and the
extensive potential against the analytic polynomial with an additional
absolute ceiling of 1e−10. The trajectory comparison uses the same
1e−9 relative and 1e−12 exact-zero bounds as the physical RPMD replay.
