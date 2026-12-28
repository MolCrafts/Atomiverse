# Collinear LSDA and spin GGA with an initially empty minority

The LSDA and GGA `pins/*/input.in` decks and adjacent `pin.json` records are external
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
The three .002 Ry mesh decks below also test the far-tail convention.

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
six strains at each step. For PBE-family MP1, converge the central spin
density first. Otherwise the H .025 Ry mesh can change magnetic state
and the H₂ .04 Ry mesh can fail to converge in yz shear. Match Miller
indices after kinetic sorting and scale both seed densities by Ω₀/Ω.
New modes start at zero. This costs O(G log G) per strain. Each sample
still rebuilds its cutoff sphere and converges its own SCF with fresh
orbitals and mixing history. The `stress` invocation isolates one public call.
The checker compares the minority population sign, exact emptiness and
presence of each occupation sign against the pin. The separate Python
client checks public observables only. A passing public energy cannot
certify the sign of an exponentially small occupation.

## Extreme MP1 tails

Collapsed H₂ solutions do not qualify. At .002 Ry on the mesh, QE 7.6
gives minority populations of −6.33629430860281e−85 for PBE H,
−6.7404011627099e−85 for PBEsol H and −8.80836972966704e−85 for PBE H₂.
Use `replay.py` for the direct SCF population, electron count, entropy energy
and unweighted occupations. The printed QE entropy contribution rounds to
zero here. The absolute entropy-energy limit is 2e−5 Ry (the free-energy
limit in Ry). Check every minority occupation sign alongside the absolute
occupation gate. The independent final-band witness remains `check.py`.

For x = (ε − μ)/σ, QE 7.6 `wgauss(-x,1)` and `-w1gauss(-x,1)` reduce to
f = G − xg/2 and s = (1/4 − x²/2)g, with g = exp(−min(200,x²))/√π.
G is erfc(x)/2 strictly below √200 and zero otherwise. One linear pass
computes both terms after the shared chemical-potential search, weighting
each spin orbital once for N and −σΣws. The count must agree within 1e−10.
Only collinear PW MP1 uses this convention. The shared mathematical law
keeps its exact empty tail. See the [routine pins](../../../tools/qe_oracle/inputs/pw-smearing/README.md)
for comparisons at identical x, independent of SCF and μ differences.

## Signed MP1 forces and frozen bands

As in QE's `PW/src/c_bands.f90` and `KS_Solvers/Davidson/cegterg.f90`,
each spin and k point has its own trial space. The frozen solve rebuilds
Hamiltonian images from the matching SCF vectors plus independent seeds.
When atomic orbitals cannot supply B bands, the kinetic pool starts with
B + 3⌈B^(2/3)⌉ low-energy modes, bounded by the plane-wave count and
completed under reflection where applicable. In three dimensions the
padding scales with the surface area of the kinetic sphere. This reduces
the size of the projected matrix before the first Davidson expansion.
For intermediate spin SCF steps, the band tolerance starts at 1e−3 Ha
and tightens monotonically to one tenth of the density residual, down to
the final target of 0.1 times the SCF tolerance. Acceptance requires that
target and an independent seed pool. The frozen solve keeps its separate
certification threshold.
At a restart on sweep j (zero based), retain the corrections if the worst
squared residual is at least r₀²(t²/r₀²)^(j/39), where t = 5e−11 Ha.
The geometric schedule detects clusters that lose progress on a thin
restart. Storage for m directions of length G is O(Gm + m²), with m
bounded by G and the 40-sweep budget. The projected solve costs O(m³).
An independent application of H checks every band to 1e−10 Ha and
requires |‖ψ‖²−1| ≤ 1e−8.

Run the force-only comparison after building the probe as above. Use
the same names with `decks.py --stable` and the capture command above
to regenerate the QE inputs.

```bash
case_dir=regressions/pw/empty-spin
for name in {pbe,pbesol}-mp-atom-gamma-0.04 \
            {pbe,pbesol}-mp-atom-mesh-{0.002,0.025,0.04} \
            pbe-mp-pair-mesh-{0.002,0.04}
do
    python3 "$case_dir/forces.py" ./empty_probe "$case_dir/pins/$name/pin.json"
done
```

After `PW.forces(frame)`, compare `last_result.scf_occupations` and
`last_result.n_dn` directly with the QE XML. Require minority signs to
match even below the 1e−4 absolute occupation and population limits.
The separate frozen solve checks the recomputed bands independently.
The public Python forces and energy must agree with the independent
`bands` invocation within 1e−9 in atomic units. All ten polarized pins
pass the limits above, including every occupation sign and the weighted
minority sign. Maximum errors are 1.09e−8 Ha, 4.47e−7 Ha/Bohr,
1.22e−5 per occupation and 2.91e−6 in magnetization. At .002 Ry the QE
minority counts are −6.33629430860281e−85 for PBE H, −6.7404011627099e−85
for PBEsol H and −8.80836972966704e−85 for PBE H₂. The uncorrected
fill reports zero for all three. The .04 Ry H₂ mesh can also stop in QE
with a charge error. Only a converged polarized capture qualifies.

The native sweep covers both functionals, H and H₂, Γ and 2×2×2, and
all three widths. Across 864 bands the largest residual was 4.99e−11 Ha
and every squared norm passed the 1e−8 limit. Seven captured QE
solutions collapsed to zero moment (all six Γ H₂ cases and PBE H₂
on the .025 Ry mesh). Seven more lacked converged QE references
(Γ H at .002 and .025 Ry for both functionals and the three PBEsol H₂
meshes). These fourteen cases test native certification only.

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

## Fixed PBE triplet mesh at 4.20 Å

Regenerate the original input without any generator options. The second
deck changes only the initial polarization. Use `pbe-mesh-polarized`
as the energy and force reference.

GTH supplies no atomic pseudocharge, so PW starts with a uniform total
density (only G = 0). Fixed occupations bypass the Gaussian seed used
for first-order Methfessel–Paxton smearing. Both electrons occupy the
alpha channel, leaving the initial beta density zero. In QE 7.6,
`starting_magnetization(1)=1.0` matches this initial spin polarization.
The two programs can start with different spatial density profiles.

Restarting QE from its own converged density gives the same energy as
this polarized start. Keep `pbe-mesh` as the cold-start control.
Both use two bands, the explicit eight points, 6/24 Ry and a 72³ grid.
The per-point basis counts are 103, 108, 110, 106, 104, 108, 108 and 104.
Each QE XML occupation row is [1, 1, 0, 0].

```sh
case_dir=regressions/pw/empty-spin
mkdir pbe-decks
python3 "$case_dir/decks.py" pbe-decks
sed '/nspin=2/a\ starting_magnetization(1)=1.0,' pbe-decks/pbe-mesh.in > pbe-decks/pbe-mesh-polarized.in
python3 tools/qe_oracle/inputs/pw-spin-smear-stress/capture.py "$(command -v pw.x)" \
  --deck pbe-decks/pbe-mesh.in pbe-decks/pbe-mesh-polarized.in \
  --potential regressions/pw/mp1-stress/H_GTH_PBE_q1.gth --out pbe-captures
./empty_probe compare <<'INPUT'
2 2 2 6 0 pbe fixed 5
4.2 0 0 .3 4 0 .2 .1 3.8
1.2 1.1 1 2.8 1.9 1.6
INPUT
```

The analytic witness prints two unit occupations per alpha block and
eight empty beta blocks (zero occupied rows). Use the public Python
example in the plane-wave tutorial for an independent force call. Compare
`result.energy_ha` and `forces` to each adjacent `pin.json` as follows
from the repository root.

```python
import json
from pathlib import Path

for name in ("pbe-mesh", "pbe-mesh-polarized"):
    pin = json.loads((Path("regressions/pw/empty-spin/pins") / name / "pin.json").read_text())
    de = abs(result.energy_ha - pin["energy_ha"])
    df = np.max(np.abs(forces - pin["forces_ha_bohr"]))
    print(name, de, df, de <= 1e-5 and df <= 1e-4)
```

| Input | QE 7.6 energy (Ha) | QE first force (Ha/Bohr), opposite on H₂ partner | Absolute energy error (Ha) | Maximum force error (Ha/Bohr) |
| --- | ---: | --- | ---: | ---: |
| Original | −0.87942870 | (−0.01449442, −0.010693195, −0.00879256) | 1.94101e-5 | 6.20771e-4 |
| Fully polarized start | −0.879446705 | (−0.01494621, −0.01012782, −0.008171825) | 1.40506e-6 | 1.70073e-7 |

The original comparison **fails**. Both the earlier full-grid calculation
and compact band solve give −0.879448110057 Ha. The matched reference
passes both limits. Neither comparison qualifies stress because the
4.20 Å lattice crosses a density shell under strain.

### Diagnosing the difference

In the original QE 7.6 output the energy changes from −1.76416995 Ry
at iteration 10 to −1.75885740 Ry at iteration 11 despite an estimated
SCF accuracy below 5.6e-13 Ry. The final one-electron, Hartree, XC and
Ewald contributions are −0.19148200, 0.37422798, −1.10954340 and
−0.83205999 Ry. The printed total SCF force correction is 0.002389 Ry/Bohr.
QE's `PW/src/forces.f90` adds this term before removing the mean force.
For H₁ its correction is (0.00126151, −0.00072100, −0.00091727) Ry/Bohr.
With the polarized start QE converges in 13 iterations and prints zero
total SCF correction.

The original 851 density indices and all eight wavefunction index sets
match. The smallest singular value of the two occupied subspaces' overlap
at any point is 0.999976. The reciprocal density difference has norm
6.19e-5 Bohr⁻³. Both final beta fields vanish at every grid point.
Substituting QE's final `rhotot_g` by Miller index into the native spin-up
field gives XC −0.5547729831 Ha, Hartree 0.1871139246 Ha and potential
double counting −0.7145581782 Ha. With this same density, the native
first force is (−0.0151089132, −0.0103341081, −0.0083361650) Ha/Bohr.
This agrees with QE's ionic plus local terms before the SCF correction
(−0.07876211 + 0.04854429, −0.05299874 + 0.03233053,
−0.03803982 + 0.02136750) Ry/Bohr after division by two. The discrepancy
does not justify changing the analytic force or spin-XC endpoint law.

## Post-force minority levels

Use the seven `certified/*/input.in` decks with the capture command above,
substituting the archived input for the generated deck. Each adjacent
record includes all QE 7.6 XML eigenvalues in Ha, including levels with
zero filling. The replay clients require one finite eigenvalue per occupation
for every k point under `certified/`. Older captures outside that directory
may omit spectra. Run from the repository root with the PW Python package
and the standalone probe described above.

```sh
case_dir=regressions/pw/empty-spin
for pin in "$case_dir"/certified/*/pin.json; do
    python3 "$case_dir/replay.py" "$pin"
    python3 "$case_dir/forces.py" ./empty_probe "$pin"
    python3 "$case_dir/check.py" ./empty_probe "$pin"
done
```

QE 7.6 PW/src/electrons.f90 iterates the spin densities. PW/src/c_bands.f90
uses Davidson, PW/src/weights.f90 solves for the shared chemical potential
and PW/src/pw_restart_new.f90 writes the last SCF bands. Match crystal
coordinates modulo integers. Compare every minority level within 1e−5 Ha,
every signed occupation within 1e−4 and each minority sign exactly, including
zero. Populations sum the unweighted occupations with one k weight each.
The force calculation already solves the Hamiltonian at the accepted density
and checks orbital norms and residuals. Transferring the global eigenvalues
and filling takes two vector moves without another solve or reduction.
Read the result before requesting stress. The existing force, energy, entropy,
stress and strain tolerances still apply.

The original `spectra` inputs use 1e−12 Ry convergence with default
empty-state accuracy. They miss the level gate by absolute errors of
1.37e−5 Ha for H Γ, 1.84e−5 Ha for H₂ at .04 Ry and 7.72e−3 Ha for H₂
at .002 Ry. Tightening the Atomiverse density threshold to 1e−11 does
not resolve those discrepancies. For the level comparison use
`diago_full_acc=.true.` and `conv_thr=1d-16` so that unoccupied states
also converge. The maximum minority error across the matched solutions
is 2.55e−7 Ha. The Gaussian .002 Ry control uses `rounded_pw92=True` to
evaluate QE spin potentials even for an exactly empty minority.

For H on the mesh at .025 Ry retain the original `diago_thr_init=1d-12`.
Changing this initial threshold to 1d-16 leads QE to another polarized
solution (`alternate`, minority −5.79e−86 instead of −8.83e−10 electrons,
energy −0.44892785 Ha). Its levels differ by up to 0.344 Ha. The other
six full-accuracy decks use 1d-16 for the initial threshold.
