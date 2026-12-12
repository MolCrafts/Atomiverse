# Magnetic SiH at Γ, free-spin Fermi–Dirac filling

`input.in` and the two GTH-PBE files are the exact inputs to the archived
Quantum ESPRESSO 7.6 `pw.x` run. The potentials are the H and Si records from
`../pbe-family/qe-inputs/{h3-uks-pbesol,si2-rks-pbesol}`. This is a low-cutoff
cross-code fixture, not a basis convergence study. The skew cell, displaced
H, five bands per spin, 6/24 Ry cutoffs, 72³ QE grids, PBE and 0.02 Ry width
are fixed. Each species starts at polarization 0.2 (one electron in total);
there is no constraint on the final moment.

`qe.out.gz` is the complete stdout. `reference.json` records the executable,
input and uncompressed output SHA256s and the printed quantities. After 21
iterations QE reports `! total energy = -8.42456946 Ry`, including −TS of
−0.01850144 Ry, and a moment of 0.98 Bohr magnetons. The **non-local** force
on Si is (0.25634034, 0.18428855, 0.09023745) Ry/Bohr. H has no projectors.
This nonzero contraction requires a nonzero occupied Si projector overlap;
it is not an inference from a nonzero *total* force. The force comparison
uses the first two total-force rows, not the decomposition.

## Algorithm provenance

QEF/q-e tag `qe-7.6`, `PW/src/weights.f90` (`weights`, `weights_only`),
`gweights.f90` (`gweights`, `gweights_only`) and `efermig.f90` (`efermig`)
use a single unconstrained electron count across both spin spectra, unit
capacity and a 1e-10 electron stopping criterion. `Modules/wgauss.f90`
(`wgauss`, −99) retains the FD occupation through argument magnitude 200;
the separate 36 bound in `Modules/w1gauss.f90` (`w1gauss`) applies only to
entropy. The native sweep converts 0.02 Ry to 0.01 Ha once. Its μ and entropy
are auxiliary diagnostics, not a correction to the accepted SCF free energy.

`PW/src/sum_band.f90` (`sum_band`, `sum_band_gamma`, `get_rho_gamma`) uses
the weighted orbitals in each channel. `PW/src/stres_knl.f90` (`stres_knl`)
and `stres_us.f90` (`stres_us`, `stres_us_gamma`) contract those occupations
with kinetic and projector derivatives. In the norm-conserving case Q=0.
`Modules/becmod.f90` (`calbec_gamma`, `calbec_gamma_acc`) corrects for Γ
half-space storage, not spin; no such doubling applies to full-complex
coefficients. `PW/src/stress.f90` (`stress`) sums these with local, Hartree,
XC and Ewald tensors. No occupation-response strain solve is required at
stationary fixed N and temperature.

## Reproduction

From the staged repository in a compute job with a fresh `$JOB` directory:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tools=tools/qe_oracle/inputs/pw-spin-smear-stress
python3 "$tools/capture.py" /usr/local/bin/pw.x --matrix --out "$JOB/qe-h3-matrix"
python3 "$tools/capture_deck.py" /usr/local/bin/pw.x regressions/pw/sih-uks-fd \
  --require-projector --out "$JOB/qe-sih-uks-fd"
for deck in regressions/pw/pbe-family/qe-inputs/h3-*; do
  python3 "$tools/capture_deck.py" /usr/local/bin/pw.x "$deck" --out "$JOB/qe-${deck##*/}"
done
```

Build `compare.cpp` as a standalone C++20 executable linked to `atomiverse`
in the staged copy, not a CTest. Capture its stdout in `$JOB/native.log` and
run `python3 regressions/pw/sih-uks-fd/gate.py "$JOB/native.log" "$JOB"`.
The gate reports signed native-minus-QE errors and rejects missing cases.
Limits: 1e-5 Ha for free energy, 1e-4 Ha/Bohr per force component, and
2e-3 eV/Å³ per compression-positive xx, yy, zz, xy, xz, yz component.
Divide QE energies and forces by two; multiply its Ry/Bohr³ tensor by
13.605693122994 × 1.8897261245650618³ with no engineering shear factor.
