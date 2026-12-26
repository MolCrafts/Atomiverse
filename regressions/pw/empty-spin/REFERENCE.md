# Collinear LSDA with an initially empty minority

The ten `pins/*/input.in` decks and adjacent `pin.json` records are external
Quantum ESPRESSO 7.6 results. Each record includes the PWSCF banner, hashes
of the binary, deck, GTH potential, output and XML, the printed `! total
energy` (Ry, including the smearing correction), all total `force =` rows
(Ry/Bohr), and the first three columns of `total stress` (Ry/Bohr³).
The XML `ks_energies` records give the ordered crystal points, plane-wave
counts, weights and individual occupations (alpha then beta). The fixed H₂
control uses one explicit crystal point (0, 0, 0) with weight one. This
keeps all 103 complex modes at Γ and makes the printed forces reproducible.
With QE 7.6's packed Γ representation the forces varied by 4e-8 Ha/Bohr
between runs. The smeared Γ cases retain the packed representation with
52 stored modes, equivalent to 103 complex modes. The explicit
{0, ½}³ mesh uses 103, 108, 112, 108, 106, 108, 108 and 108 modes.

All cases use H GTH-PBE-q1, SLA+VWN, 6/24 Ry cutoffs, a 72³ FFT and
XC grid, no symmetry, mixing 0.35 and at most 250 iterations. QE uses
a 1e-12 Ry threshold and Davidson with 1e-12 initial tolerance. The native
density tolerance is 1e-9. Fixed triplet H₂ uses two bands and zero beta
occupations. Periodic H starts fully polarized with four bands per spin and
one chemical potential. Controls use Fermi–Dirac at .02 Ry and Gaussian at
.002 Ry on both meshes. The latter has exactly zero beta occupations.

| MP1 deck | QE 7.6 total energy (Ry) | QE 7.6 weighted beta population |
| --- | ---: | ---: |
| lsda-mp-atom-gamma-0.025 | -0.91013283 | -1.527633404646285e-10 |
| lsda-mp-atom-mesh-0.025 | -0.86397744 | -6.471170649637161e-6 |
| lsda-mp-atom-gamma-0.04 | -0.91011389 | -8.715324422684736e-5 |
| lsda-mp-atom-mesh-0.04 | -0.86367705 | -0.0014124776231617653 |

## Signed-density convention

QE 7.6 printed `! total energy = -0.86367705 Ry` and
`smearing contrib. (-TS) = 0.00025697 Ry` for the .04 Ry mesh.
The XML gives 10 SCF steps, μ = −0.1680390364891959 Ha,
band energy −0.2275370768748728 Ha and demet 0.0001284874709097772 Ha.
The weighted spin populations are 1.0014124776231697 and
−0.0014124776231617653 electrons. Refill the XML eigenvalues with one
shared μ and spin degeneracy one. Apply the k weight once per orbital.

For spin densities a, b let n = a + b and m = a − b. QE 7.6
`XClib/xc_wrapper_lda_lsda.f90` and `qe_drivers_lda_lsda.f90` use
ζ = clip(m/|n|, −1, 1), with zero energy and potentials for
|n| ≤ 1e−10 Bohr⁻³. Evaluate Slater + VWN5 at |n|(1 ± ζ)/2.
Opposite signs give full polarization, and two negative inputs give
(−b, −a). These identities avoid division and cancellation at the
endpoint. As in `PW/src/v_of_rho.f90`, integrate n times the energy
per particle and contract the potentials with the original a and b.
This takes constant work per grid sample in the existing XC sweep.
Clipping the polarization gives the QE potentials, which need not be
the derivatives of the clipped energy outside the physical domain.
Both independent strain checks therefore remain important.

## Comparison

Use absolute limits of 1e-5 Ha for free energy, 1e-4 Ha/Bohr per force,
2e-3 eV/Å³ per compression-positive stress component (xx, yy, zz, xy,
xz, yz), and 1e-4 for each occupation and magnetization. The checker reports the
weighted minority populations as `beta` and `qe_beta`. Both must be negative
for these MP1 pins, positive for Fermi–Dirac and exactly zero for fixed
and Gaussian filling. Both
strain steps (2e-5 and 1e-5) use the same stress limit. The 4.20 Å
first lattice vector crosses the density cutoff at both steps. The
`--stable` decks use 4.21 Å, for which `check_shells` from the adjacent
MP1 case preserves both density and wavefunction integer mode sets.

QE 7.6 `PW/src/weights.f90` and `gweights.f90` fill both spectra together.
As in `sum_band.f90` and `stres_knl.f90`, the final sweep uses signed
weights wₖ f for orbital densities and kinetic tensors. Only a channel
with every occupation zero can omit its orbital density. At stationary
filling the occupation variation gives μ dN = 0. The tensor assembled as
in `stress.f90` therefore needs no extra entropy pressure. The unstrained
sweep replaces twelve strained Hamiltonian evaluations.

Build `probe.cpp` as a standalone C++20 client linked to `atomiverse`
with PW enabled. From the repository root, with one OpenMP and BLAS thread,
regenerate a selected pin and compare it (use fresh output directories).

```sh
case_dir=regressions/pw/empty-spin
name=lsda-mp-atom-mesh-0.04
mkdir decks logs
python3 "$case_dir/decks.py" decks --stable
python3 tools/qe_oracle/inputs/pw-spin-smear-stress/capture.py "$(command -v pw.x)" \
  --deck "decks/$name.in" --potential regressions/pw/mp1-stress/H_GTH_PBE_q1.gth --out captures
python3 "$case_dir/check.py" ./empty_probe "captures/$name/pin.json" logs
```

For offline replay, use the archived pin and its adjacent input deck.

```sh
case_dir=regressions/pw/empty-spin
name=lsda-mp-atom-mesh-0.04
mkdir archived-logs
python3 "$case_dir/check.py" ./empty_probe "$case_dir/pins/$name/pin.json" archived-logs
```

The probe runs public stress and forces on independent inputs and checks
them against a third combined request with an analytic final-band witness.
The `fd` invocation runs the independent full-SCF deformations. The
`stress` invocation isolates one public call for tracing.

## Excluded trials

Unconstrained H₂ can relax to zero magnetization. No collapsed solution
counts here. At .002 Ry MP1 the original H decks have tiny nonzero QE
tails where the native occupations vanish. No exactly empty MP1 pin is
claimed. The PBE-family
sweep also encountered final eigenproblem residual failures and energy
disagreements. These trials do not qualify additional settings.

## Fourier support of the spin orbitals

The local part of QE's `h_psi` needs only V(G−G′). The Fourier coefficient
of the density in `sum_band` is
ρ(Q) = Ω⁻¹ Σₙₖ wₖ fₙₖ Σ_G cₙₖ*(G)cₙₖ(G+Q).
For each axis let D bound the absolute retained density indices and E bound
the index span of each k sphere. A transform length greater than twice
max(D, E) prevents a periodic image of a difference from contributing to a
retained mode. The solver uses a shorter smooth even length when available
and otherwise keeps the supplied length. Each orbital transform then costs
O(M log M) for M points on this grid. Signed weights survive even when
their sum vanishes. The full grid still sets the nonlinear XC quadrature,
the independent final eigenpair check and the frozen-density stress.
