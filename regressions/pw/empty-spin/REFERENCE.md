# Collinear forces with an initially empty minority

The nine `pins/lsda-*/input.in` decks and adjacent `pin.json` records are external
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

## PBE and PBEsol MP1 force trials

Generate the stable decks as above and repeat the capture command with
`name=pbe-mp-atom-gamma-0.04`, for example. The matrix crosses PBE and
PBEsol, H and H₂, Γ and the full 2×2×2 mesh, and widths 0.002, 0.025 and
0.04 Ry. Keep the same potential, cutoffs, grids, mixing and tolerances
as above, with four bands per spin. Set the initial moment to one per H
and solve for one chemical potential. Replay a polarized capture with
the Python package and the standalone probe built from the same sources.

```sh
case_dir=regressions/pw/empty-spin
name=pbe-mp-atom-gamma-0.04
ATV_LOG_LEVEL=debug python3 "$case_dir/forces.py" ./empty_probe "$case_dir/pins/$name/pin.json"
```

`forces.py` compares public free energy and each force with QE and the
independent `bands` invocation. It checks the SCF and frozen moments,
electron count, k weights, plane-wave counts and all occupation signs
and values. The absolute limits above apply. A nonzero exit reports
a failed comparison. This force-only sweep makes no stress claim.

QE 7.6 produced 17 captures. The other seven had no converged reference.
Both functionals failed for H at Γ at 0.002 and 0.025 Ry after 250
iterations. PBEsol H₂ on the mesh stopped in `electrons` at all three
widths. Of the 17, all six Γ H₂ cases and PBE mesh H₂ at 0.025 Ry
collapsed to zero moment and are excluded from polarized evidence.

None of the ten remaining comparisons passes every check.

- At 0.002 Ry the mesh energies and forces agree for H with both
  functionals and H₂ with PBE. QE reports negative populations of order
  1e-85 while the native MP tails vanish.
- For H at Γ at 0.04 Ry the absolute energy errors are 0.012527 Ha (PBE)
  and 0.010806 Ha (PBEsol). On the mesh at 0.025 and 0.04 Ry the errors
  range from 0.01144 to 0.01308 Ha. The 0.04 Ry mesh also misses the
  occupation bound for both functionals.
- For PBE H₂ on the mesh at 0.04 Ry QE gives a **positive** minority
  population of 0.003403606. The native value is −0.000126288 and
  the largest force error is 0.00023596 Ha/Bohr.

### Frozen eigenproblem

QE 7.6 `PW/src/electrons.f90:electrons_scf` calls `c_bands` and uses
Davidson (`KS_Solvers/Davidson/cegterg.f90` at general k).
`PW/src/gweights.f90` and `sum_band.f90` retain signed MP occupations
in the density. `PW/src/forces.f90` prints the total ionic forces.

For a normalized SCF trial ψ, the frozen residual at energy ε′ is
`r′ = r + (H′ − H)ψ − (ε′ − ε)ψ`. Reuse local spin-major trials and
the independent atomic or kinetic directions, recompute their images,
then solve in the joint space. For a clustered spectrum a thin restart
can repeatedly lose the directions separating the upper roots. At a
capacity boundary after sweep j (zero based), retain the space if the
largest residual exceeds or equals `r₀ (tol / r₀)^(j/39)`. The space then
grows only by unconverged corrections, up to the sphere size. For m
directions and G plane waves the basis and images cost O(Gm) storage
and the projected eigensolve costs O(m³). The 40-sweep budget and
5e-11 Ha solve target stay fixed. Reapply H to every band to check
residual ≤ 1e-10 Ha and squared norm within 1e-8 of unity. Diagnostic
logging reports new Hamiltonian applications, restarts and per-band
residuals. All 24 native calls finish this check. Before retaining the
trials, PBE Γ H at 0.025 and 0.04 Ry, both Γ H₂ cases at 0.002 Ry,
PBE mesh H₂ at 0.002 Ry and PBEsol mesh H₂ at 0.025 Ry failed it.
