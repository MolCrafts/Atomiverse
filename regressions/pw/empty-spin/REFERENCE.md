# Collinear LSDA and PBE with an initially empty minority

The nine LSDA `pins/*/input.in` decks and adjacent `pin.json` records are external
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

All LSDA cases use H GTH-PBE-q1, SLA+VWN, 6/24 Ry cutoffs, a 72³ FFT and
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
name=lsda-mp-atom-mesh-0.025
mkdir decks logs
python3 "$case_dir/decks.py" decks --stable
python3 tools/qe_oracle/inputs/pw-spin-smear-stress/capture.py "$(command -v pw.x)" \
  --deck "decks/$name.in" --potential regressions/pw/mp1-stress/H_GTH_PBE_q1.gth --out captures
python3 "$case_dir/check.py" ./empty_probe "captures/$name/pin.json" logs
```

For offline replay, use the archived pin and its adjacent input deck.

```sh
case_dir=regressions/pw/empty-spin
name=lsda-mp-atom-mesh-0.025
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
claimed. The 4.21 Å mesh at .04 Ry gives QE 7.6 −0.86367705 Ry and misses
the energy limit by an absolute error of 1.36e-4 Ha. The PBE-family
sweep also encountered final eigenproblem residual failures and energy
disagreements. These trials do not qualify additional settings.

## Fixed PBE triplet mesh at 4.20 Å

Regenerate the original input without any generator options. The second
deck changes only the initial polarization and is a diagnostic control.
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
2 2 2 6 0 pbe fixed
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
and compact band solve give −0.879448110057 Ha. The polarized control
passes separately. Neither comparison qualifies stress because the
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

### Band transform

For each spin, the local Hamiltonian matrix element between modes G
and G′ uses V(G−G′). The existing `compact_band_grid` bounds every
component of the density sphere and every within-k difference strictly
below Nyquist on each shortened axis. The Davidson FFT therefore
computes the same matrix elements in O(N log N) work per orbital for N
band grid points. The density accumulation, PBE gradients and divergence
retain the requested full grid, as in QE `sum_band_k` and `gradcorr`.
