# Slater exchange with original Perdew–Zunger correlation

External reference: Quantum ESPRESSO PWSCF 7.6, tag `qe-7.6` (9f93dde).
Each directory under `qe-inputs` holds the exact input and complete
`qe.out`. The SHA-256 hashes of the executable, decks, outputs and in-tree
pseudopotentials accompany each record in `qe_pins.jsonl`. Reproduce from
the repository root with the benchmark Python dependencies installed.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m tools.qe_oracle.pin_pz81 run \
  --pw "$(command -v pw.x)" --inputs regressions/pw/pz81/qe-inputs \
  --output regressions/pw/pz81/qe_pins.jsonl \
  al2-rks-pz al2-rks-vwn h3-uks-pz h3-uks-vwn h2-empty-pz
```

All five calculations use a skew cell, Γ only, no symmetry, a 72 × 72 × 72
dense and smooth grid and a QE convergence threshold of 10⁻¹² Ry. The
Al₂ NC-UPF cases use 16/64 Ry wavefunction/density cutoffs and eight bands.
The H GTH-PBE-q1 cases use 6/24 Ry with five bands for H₃ and two for H₂.
These are matched finite-basis comparisons. The paired decks differ only in
`input_dft`. Both pairs use Fermi–Dirac smearing at 0.02 Ry. Magnetic H₃
starts at 1/3 per H and relaxes with a common chemical potential. H₂ has
fixed occupations and an empty beta channel.

| QE 7.6 case | Final ! total energy (Ha) | −TS (Ry) | Electrons | Moment (μB) |
|---|---:|---:|---:|---:|
| al2-rks-pz | −3.93508309 | −0.05347027 | 6 | restricted |
| al2-rks-vwn | −3.93315952 | −0.05344870 | 6 | restricted |
| h3-uks-pz | −1.428805885 | −0.01077614 | 3 | 0.91 |
| h3-uks-vwn | −1.42925889 | −0.00950455 | 3 | 0.93 |
| h2-empty-pz | −0.84882895 | fixed | 2 | 2.00 |

The parser takes the final `! total energy` (including the printed smearing
contribution), ordered total forces and the first three columns of the total
stress block. Divide Ry by two for Ha. Stress uses QE's compression-positive
sign, with components xx, yy, zz, xy, xz, yz converted from Ha/Bohr³ to
eV/Å³ by the periodic adapter. The raw output preserves all nine entries.

## Point law and comparison

QE XClib's `xc_lda` and `xc_lsda` dispatch to `slater` or `slater_spin`
and `pz`, `pz_polarized`, `pz_spin` in `qe_funct_corr_lda_lsda.f90`
(original iflag 1, Perdew and Zunger, PRB 23, 5048, 1981). The PZ report
has IDs (1,1,0,0,0,0) and SLA+VWN+NOGX+NOGC has (1,2,0,0,0,0), optionally
followed by zero. The latter selects VWN5. See `PW/src/v_of_rho.f90`
(`v_xc`), `electrons.f90`, `forces.f90` and `stress.f90` for assembly.

At each grid point the projected spin densities give total n and polarization
ζ. Set r = (3/(4πn))^(1/3) and D = r d/dr. Each correlation fit is
A ln r + B + C r ln r + D₀ r below one and γ/(1 + β₁√r + β₂r) otherwise.
With f = [(1+ζ)^(4/3) + (1−ζ)^(4/3) − 2]/[2^(4/3) − 2], use
ε = ε₀ + f(ε₁−ε₀) and vσ = ε − Dε/3 + (σ−ζ)f′(ε₁−ε₀).
Slater exchange adds the spin-scaled contribution separately.
The local virial is the integral of Σρσvσ − nε on each diagonal.
Work is linear in grid size with constant storage per point. Equal spins
require one fit. Unequal spins share the logarithm or square root.

PW retains its projected vacuum cutoff of 10⁻¹² Bohr⁻³ (QE uses 10⁻¹⁰).
For majority a and signed minority b < 0, continue the energy density as
e(a,0) + b v_b(a,0). The majority correction is −b Dv_b/(3a), evaluated
analytically with the curvature of the polarized fit. This preserves the
one-sided potential at b = 0 and avoids masking an empty channel.

The five `dft.pw.pz81` rows drive public PW forces and stress at tolerance
10⁻⁹ for H and 10⁻¹² for Al with explicit deck grids. The tighter Al
residual resolves the small out-of-plane force. Absolute limits are 10⁻⁵ Ha for energy,
10⁻⁴ Ha/Bohr per force, 0.002 eV/Å³ per stress, 10⁻⁵ Ry for −TS,
10⁻⁸ electrons for population and 0.005 μB for signed moment. Each pair
separates by more than twice the energy limit. The restricted frozen
virial unit independently checks the tensor against affine derivatives,
since an XC swap can fit inside the external stress tolerance.

The CUDA Γ Fermi–Dirac rows use the same local law in the SCF and frozen
virial. Each grid thread reads one total density or two signed spin
densities and stores the potentials and energy divided by the projected
total density (zero in vacuum). The two-stage quadrature multiplies by
that same total. The potential contraction uses the signed densities.
Both operations take linear work and reuse the local FFT and reduction
buffers. For fixed collinear occupations the resident graph assigns unit
weights to the first Nσ bands of each spin and zero to the rest. The band
sum costs O(bands), with zero entropy and no chemical potential search.
The energy contracts the input density with its own Hartree and XC
potentials before Pulay mixing. The convergence norm uses the unmixed
output minus that input.

## Occupations and qualification

Each thread evaluates one spin orbital. For a trial chemical potential μ
the block sums of g/(1+exp((ε−μ)/w)) give the population, with g = 2
for restricted orbitals and 1 for each collinear channel. Bisection uses
the sum of absolute level energies plus 64w as a symmetric outer bound.
For x = |ε−μ|/w, each contribution to −TS is
−gw [log(1+exp(−x)) + x/(1+exp(x))]. This costs linear work per trial
and avoids logarithms of rounded zero occupations. Fixed spin bypasses
the search. Only filling fields are reset between iterations so an
earlier device error remains visible.

Read the measured population from `ATV_PW_OCCUPATIONS` and compare it
with QE's `number of electrons`. Check FP64 against the corresponding
CPU sample independently with `compare_values` at zero absolute and
10⁻⁹ relative tolerance on every observable. Exchanging either pair's
reference energies must fail. A diagonal XC virial error of 0.01 eV/Å³
must fail the stress check.

The native performance cases `pw.pz81-derivatives-cpu` and
`pw.pz81-derivatives` accept `--variant al2` and `--variant h3`.
For replication factor n (`--size`), the skew cell repeats n times
along each of its first two vectors. The grid grows to 72n × 72n × 72
and the band count scales with the number of copies. A sample includes
method construction, forces and stress. Only n = 1 uses the molecular
cell's QE energy pin. Replication can change the magnetic ground state.

At the QE population threshold of 10⁻¹⁰ electrons the Al₂ out-of-plane
force still resolves the occupation error. Restricted PW refines the
bracketed FD chemical potential once in both the SCF and the final
derivative solve. With f the spinless fraction, the correction is
w (N − Σ 2g f) / Σ 2g f(1−f), where g is the k-point weight.
Skip it if the slope vanishes or the proposed step reaches 10⁻³ w,
so a saturated insulating spectrum keeps its original chemical potential.
This costs one linear pass and no orbital work.

## Projected Davidson solve

For an active panel of order m, a cooperative grid rotates disjoint
column pairs in a round-robin schedule. An odd panel adds a dummy
column that never rotates. For each round the product U of these
unitary rotations updates X ← XU and H ← U†HU. Grid barriers separate
the right and left products so each matrix entry has one writer per
phase. Each sweep visits every pair once and costs O(m³) arithmetic.
The off-diagonal threshold remains 10⁻¹⁴. Ranking the diagonal by
value and then column index costs O(m²) and selects the lowest Ritz
vectors for both the orbital and Hamiltonian panels. The rotations
reuse the direction and overlap buffers before Davidson expansion.

Restricted smeared SCF retains each iteration's Ritz vectors alongside
the independent seed pool. Two projection passes remove their overlap
with earlier columns. As in the CPU BandTolerance schedule, the trial
threshold begins at max(τ, 10⁻³ Ha) and tightens to max(τ, min(previous
threshold, 0.1 × density residual)). Convergence requires a solve at the
final band threshold τ. The device computes this update from the prior
iteration's unmixed residual.
