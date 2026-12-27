# Collinear LSDA and spin GGA with an initially empty minority

The ten LSDA and sixteen GGA `pins/*/input.in` decks and adjacent `pin.json` records are external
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

The LSDA cases use H GTH-PBE-q1, SLA+VWN, 6/24 Ry cutoffs, a 72³ FFT and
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

## Signed spin GGA at MP order one

The four functionals PBE, PBEsol, revPBE and RPBE use the same cell, GTH
potential, cutoffs, grid and convergence settings as LSDA. Atomic H uses
.04 Ry at Γ and .025 and .04 Ry on the mesh. H₂ uses PBE on the .04 Ry
mesh. Each calculation starts fully polarized and fills four bands per
spin with a common chemical potential. The QE XML gives negative minority
populations for all twelve H cases. H₂ has both positive and negative
minority occupations and a positive weighted sum (+.0034024034023246445).
The three .002 Ry mesh decks are separate failed classification controls.

For GTH with an empty spin seed, use the Gaussian density of QE 7.6
`upflib/gth.f90` (`gth_grid_for_rho`, `atmlength`, ABINIT group).
For species s the initial Fourier coefficient is
Zₛ exp(−ℓₛ²|G|²/2) Σⱼ exp(−iG·Rⱼ)/Ω, with j over atoms of that species.
This analytic transform costs one structure factor per mode and species.
The normalizer at G = 0 is unchanged. A uniform initial density gave
different magnetic states under small strains. The H₂ .04 Ry and revPBE H .025 Ry controls
use three Pulay vectors, with mixing .35 as in all other cases. Five
vectors collapsed the H₂ magnetization and switched the revPBE H state under strain. The remaining
native controls use five vectors.

The point evaluation follows QE 7.6 XClib. Local exchange and PW92
correlation use the signed integration rule above with the original
`qe_funct_corr_lda_lsda.f90:pw_spin` coefficients. In
`qe_drivers_gga.f90:gcx_spin`, exchange adds only the enhancement over
Slater for each original channel with density and gradient magnitude
above 1e−10 and n > 1e−10. In `gcc_spin`, reject gradient correlation
when n or |∇n| is at most 1e−6 or |m/n| > 1. Otherwise limit |m/n| to
1−1e−6 for `qe_funct_corr_gga.f90:pbec_spin`. All thresholds use atomic
units. The point work is constant. Reuse PW92 radial terms for the
capped polarization. Form the flux hₛ = 2(∂Eₓ/∂|∇ρₛ|²)∇ρₛ +
2(∂E꜀/∂|∇n|²)∇n. The spectral projection subtracts div hₛ as in
`PW/src/gradcorr.f90`. The contraction uses the original valence
densities. The virial uses the same fluxes as the potential.

For the unit-test endpoint, link `point.cpp` with the GNU Fortran build
of QE 7.6 XClib. The density is .04 Bohr⁻³ at full polarization and
the minority gradient is .01 Bohr⁻⁴. Columns are energy density, the
two potentials and, for the endpoint, the common correlation flux.

```sh
cd regressions/pw/empty-spin
c++ point.cpp -L"$(dirname "$(command -v pw.x)")/../lib" -lqe_xclib -fopenmp -lgfortran -o point
./point
```

```text
QE 7.6 local -0.013726600509598378 -0.45276250200344215 -0.19279332738966373
QE 7.6 endpoint -0.013702503528684837 -0.45353857613770654 -0.14149084572202716 0.004726303869900108
```

## Comparison

Use absolute limits of 1e-5 Ha for free energy, 1e-4 Ha/Bohr per force,
2e-3 eV/Å³ per compression-positive stress component (xx, yy, zz, xy,
xz, yz), and 1e-4 for each occupation and magnetization. The checker reports the
weighted minority populations as `beta` and `qe_beta`. Both must be negative
for these LSDA MP1 pins, positive for Fermi–Dirac and exactly zero for fixed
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
in `stress.f90` therefore needs no extra entropy pressure. For LSDA the unstrained
sweep replaces twelve strained Hamiltonian evaluations.

Build `probe.cpp` as a standalone C++20 client linked to `atomiverse`
with PW enabled. From the repository root, with one OpenMP and BLAS thread,
regenerate a selected pin and compare it (use fresh output directories).

```sh
case_dir=regressions/pw/empty-spin
name=lsda-mp-atom-mesh-0.04
mkdir decks
python3 "$case_dir/decks.py" decks --stable
python3 tools/qe_oracle/inputs/pw-spin-smear-stress/capture.py "$(command -v pw.x)" \
  --deck "decks/$name.in" --potential regressions/pw/mp1-stress/H_GTH_PBE_q1.gth --out captures
python3 "$case_dir/check.py" ./empty_probe "captures/$name/pin.json"
```

For offline replay, use the archived pin and its adjacent input deck.

```sh
case_dir=regressions/pw/empty-spin
name=pbe-mp-atom-mesh-0.04
python3 "$case_dir/replay.py" "$case_dir/pins/$name/pin.json"
python3 "$case_dir/check.py" ./empty_probe "$case_dir/pins/$name/pin.json"
```

The probe runs public stress and forces on independent inputs and checks
them against a third combined request. LSDA requires the analytic tensor
witness. GGA uses numerical stress and extracts the final bands separately
from the converged density. The final residual limit is 1e−10 Ha per band.
The `fd` invocation runs independent full SCFs for both signs of each of
six strains at each step. The `stress` invocation isolates one public call.
The checker compares the minority population sign, exact emptiness and
presence of each occupation sign against the pin. The separate Python
client checks public observables only. A passing public energy cannot
certify the sign of an exponentially small occupation.

## Excluded trials

Collapsed H₂ solutions do not qualify. At .002 Ry on the mesh, QE 7.6
gives minority populations of −6.33629430860281e−85 for PBE H,
−6.7404011627099e−85 for PBEsol H and −8.80836972966704e−85 for PBE H₂.
The native occupations vanish. These are classification failures even
when the energy, forces and stress agree. No change to the shared smearing
tail convention is included.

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
