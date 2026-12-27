# Point charges on a doubly periodic surface

## Analytic reference

D. E. Parry, *The electrostatic potential in the surface region of an ionic
crystal*, Surface Science **49**, 433–440 (1975), corrected in **54**, 195
(1976). The independently evaluated observable is the extensive Coulomb energy
of a neutral cell of area A, with all planar lattice translations R and no
normal translations. For a separation (ρ,z), r² = |ρ+R|² + z², and g = |G|,
the ordered-pair kernel is

```text
Σ_R' erfc(αr)/r
+ Σ_{G≠0} π cos(G·ρ)/(Ag) Σ_{u=±z} exp(gu) erfc(g/(2α)+αu)
− 2π/A [z erf(αz) + exp(−α²z²)/(α√π)].
```

The prime removes only the diagonal at R = 0. Multiply by kₑ qᵢ qⱼ/2,
sum over i,j and subtract kₑ α Σ qᵢ²/√π. The G = 0 term retains the
finite part after the divergent constant cancels by neutrality. The two
terms at ±z both count when z = 0.

The deck evaluates this expression directly. It takes negative symmetric
derivatives in individual Cartesian coordinates and in six affine strains,
with h = 10^(−floor(digits/3)) and fixed integer mode sets. Straining the
planar periods and tilt changes the area and reciprocal vectors. For shear
ab, coordinate a changes by ε times coordinate b. Output order is energy,
then xyz forces in input order, then xx yy zz xy xz yz extensive virials.
The sign is compression positive.

From the repository root with mpmath 1.4.1, reproduce [the printed records](pins.jsonl)
using the following command.

```sh
D=tools/metalwalls_oracle
python -B "$D/inputs/literature/parry_2d.py" \
  --cases "$D/inputs/literature/parry_2d_cases.json" \
  --digits 70 --check-digits 100 --check-shells --check-alpha |
  python -B "$D/pin_parry_2d.py"
```

Each record includes the program version, settings and the separate zero-mode
energy at α = 0.24. Settings give decimal digits, real shell and α. Integer
indices in each direction run through ±3 in real space and ±6 in reciprocal
space, enlarged to ±4 and ±8 at 100 digits. Repeat at α = 0.28. Total
observables must agree to 1e−12 relative, with 1e−18 absolute for symmetry
zeros. Only compare the split-dependent zero term at equal α.

## Public replay

Link [ewald-2d.cpp](ewald-2d.cpp) against atomiverse with POTENTIALS,
NEIGHBOR and EVALUATE enabled. Run
`ATV_LOG_LEVEL=off ./ewald_2d_proof < regressions/longrange/ewald-2d/input.txt`.
Each header gives case, units, Lz, α, cutoff, reciprocal threshold and atom
count. The following rows are x y z q. Planar periods are 12 and 10.
The lj cases have kₑ = 1. The metal dimer uses Å, e, eV and
kₑ = 8.9875517923e9 × 1.602176634e−9 eV Å/e².

Compare each output row after the label with the corresponding `values`
array, matching the prefix before the hyphen. Forces are sorted by tag.
Require FP64 relative error ≤ 1e−9 on **each** nonzero value and absolute
error ≤ 1e−12 in the case units on analytic zeros. The tiny printed
derivatives below 1e−18 on the symmetric planes and aligned dimers are
zeros by reflection. Check zero total force and trace(W) = U independently.

- `ions` crosses a planar boundary and includes two equal-height ions.
  `planes` has opposite charges on two aligned rectangular planes.
- `far` and `far80` place opposite ions two lengths apart if z is wrapped.
  At separations 90 and 80 the nonzero modes decay exponentially. The
  energy difference tends to 2π(90−80)/120 and the attractive force
  tends to 2π/120. The separation-independent energy cancels.
- `vacuum` changes only Lz. `translate` shifts all ions by (2,1,7).
  `image` moves one ion by (12,−10,0). `tail` tightens the reciprocal
  threshold from 1e−16 to 1e−20. Repeat with half-width quadrature panels.
  Omitting G = 0 or halving reciprocal weights must fail. Accepting z
  ghosts must fail the short-cell far cases.

## Structure factors

MetalWalls [c8ad175d](https://gitlab.com/ampere2/metalwalls/-/tree/c8ad175d/src)
uses structure factors in `coulomb_lr.f90` (energy and melt_forces),
`ewald.f90` (define_kpoints), a separate plane term in `coulomb_keq0.F90`,
screened pairs in `coulomb_sr_PBC.inc` and self subtraction in
`coulomb_self.f90`. The pins above use Parry directly.

For s = g² + t² and β = 1/(4α²), the planar Fourier transform of the
screened long-range kernel is (2/A) ∫ exp(−βs) cos(tz)/s dt over the
real line. Summing charge pairs first gives (kₑ/A) Σ_G ∫ exp(−βs)
|S|²/s dt with S = Σ qᵢ exp(i(G·ρᵢ + t(zᵢ−z₀))). At G = 0 subtract
one from each exponential using −2 sin²(u/2) for the real part.
Neutrality leaves S unchanged and S/t tends to the imaginary dipole.

The grid retains the full planar disk and doubles positive t by conjugacy.
Both cutoffs are 2α√(−log accuracy). Sixteen-point Gauss–Legendre panels
start at the smallest planar wave number in width and grow subject to
width ≤ 2α and width × occupied span ≤ 8. No vacuum height enters.
For each weighted energy U, planar W_ab = U [δ_ab − 2G_aG_b(β + 1/s)].
Differentiate the phase for forces and use Σ(zᵢ−z₀)Fᵢa for W_az.
The single-rank half list contributes only images matching the open z separation. No slab
correction, background, bonded exclusions or electrode charge solve enters.
Install the evaluator once without another Coulomb pair or reciprocal term.

For N ions, M planar modes, T normal nodes and P workers, reciprocal work
is O(NMT), with O(N(T+P)+M+T) storage. The normal phases are cached,
and each worker reuses one planar phase vector across all nodes.

## Device replay and decomposition

In a CUDA build run the same client with argument `cuda` on the same deck.
Compare both outputs with the pins and with each other at the limits above.
The two native timing cases are `md.ewald-2d-cpu` and `md.ewald-2d-cuda`
with variant `planes`.

The three-dimensional neighbor search provides a superset because wrapping
z can only decrease the minimum distance. The screened tile walk retains
the original z difference and applies the cutoff again. For the reciprocal
sum, flatten the quadrature into (G,t) records at setup. Each block reduces
one complex structure factor, with the zero-plane records using the stable
subtraction above. A second pass reduces weighted norms and planar strains.
Atom blocks share tiles of weighted complex factors. Each of P partitions
sums disjoint tiles of k Im[exp(i k·rᵢ) conj(S)] times the mode weight,
where k = (G,t) and the weight includes kₑ. One thread per ion combines
partitions, multiplies by 2qᵢ and adds the normal moments and self energy.
The same reduction combines these partials with the real-space tallies.
Reciprocal work is O(NMT) and storage is O(MT + NP) with P ≤ 256.

## Open-z MD crossing

Keep the cell and charges fixed. The Frame stores wrapped coordinates and
image counts. Both solver paths reconstruct Zᵢ = zᵢ + Lz imageᵢ,z once
per force evaluation, using O(N) scratch reserved at build. CPU accepts
a half-list displacement when it differs from Zᵢ − Zⱼ by less than half
a cell height. Other copies differ by whole cell heights. CUDA indexes
the reconstructed array by the original Frame rows in each tile. The
normal phases and virial moments use the same coordinates as the real term.
The grid allows one screening length 1/α of extra span beyond the initial
max(Z) − min(Z). Rebuild before exceeding this allowance. A common
translation consumes none of it.

Use the public MD driver with velocity Verlet, dt = 0.001, lj units,
unit masses, charges +1 and −1 at (2,2,1) and (2,2,91), a 12 × 10 × 92
cell, cutoff 4.7, skin 0.2, α = 1.35 and accuracy 1e−16. Request energy
and pressure each step. Run zero steps for the `far` reference, then
start fresh and run one step from rest for `md1`. Repeat from the initial
positions with both z velocities set to 2000 for `cross`. The second
ion ends near Z = 93, stored as z ≈ 1 with image count 1. Changing only
Lz to 120 must reproduce the same `cross` observables with image count 0.

The [MD reference configurations](../../../tools/metalwalls_oracle/inputs/literature/parry_2d_md_cases.json)
use the initial Parry forces in Z(t+dt) = Z(t) + v dt + F dt²/(2m).
Regenerate [the MD records](md-pins.jsonl) with the same command above,
substituting `parry_2d_md_cases.json` for `parry_2d_cases.json`.
Apply the same tolerances to energy, forces and all six virials.

## Python replay

With an FP64 extension built with POTENTIALS, NEIGHBOR, EVALUATE and MD,
run the [public Python client](ewald-2d.py) from the repository root.

```sh
OMP_NUM_THREADS=2 python regressions/longrange/ewald-2d/ewald-2d.py
OMP_NUM_THREADS=2 python regressions/longrange/ewald-2d/ewald-2d.py --device both
```

The default runs CPU alone. Use `--device cuda` for one GPU, or `--device both`
to run the same deck on fresh frames and check CUDA against CPU as well as
each against Parry. The paired check uses 1e−9 relative per nonzero component
and 1e−12 absolute for the reflection zeros identified above.

Each JSON record gives the device, case, maximum relative error on nonzero
components and values in pin order. Storage order is reversed before
evaluation. Both vacuum heights are checked against the same pin.
CUDA MD requests the virial with `set_pressure_series` and discards the series.
The client reads the extensive configurational virial from
`frame.meta["stress"]` directly. It also checks the reconstructed height
before and after passing each crossing frame to a fresh `Evaluate`.

On CPU, all 25 static, four MD and two crossing reevaluations passed the bounds
above. The largest relative error was 3.12 × 10⁻¹². The final control for
the short cell clears `iz` and requires the energy to miss the crossing
pin. It gave −0.48624 instead of 4.35828 in reduced units.
