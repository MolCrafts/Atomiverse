# Hydrogen chains and diazene with restricted Hartree–Fock

Reconstruct the **classical** curves in Figs. 2–3 of [Arute et al.,
*Science* **369**, 1084–1089 (2020)](https://doi.org/10.1126/science.abb9811).
Every calculation starts from a fresh neutral singlet in STO-3G. There is
no symmetry constraint beyond double occupation of each occupied spatial
orbital. The example uses real double precision on one CPU thread.

## Run from the repository root

Use the [build prerequisites](../../../docs/developer/project-contract.md)
and a matching molpy checkout next to Atomiverse, or set `ATV_MOLPY_PATH`
to its location. Use a fresh Release build directory.

```sh
cmake --preset cpu-unit-hf -B build-hf -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DATV_MOLPY_PATH="${ATV_MOLPY_PATH:-$PWD/../molpy}" \
  -DATV_BUILD_HF=ON -DATV_BUILD_EXAMPLES=ON -DATV_BUILD_TESTS=ON \
  -DATV_BUILD_CUDA=OFF -DATV_BUILD_HIP=OFF
cmake --build build-hf --target hf_hydrogen_diazene test_hf_hydrogen_diazene --parallel 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
ctest --test-dir build-hf -R '^HydrogenDiazene$' --no-tests=error --output-on-failure
build-hf/examples/hf_hydrogen_diazene --quick > quick.jsonl
build-hf/examples/hf_hydrogen_diazene --full > full.jsonl
python3 examples/literature/hf-hydrogen-diazene/compare.py full.jsonl overlay.png
```

Only the last command needs Python (3.10+, NumPy and Matplotlib). Quick
runs H6 at 0.9 Å and both row-5 diazenes with and without the constraint.
Full writes 42 primary results and 18 separate controls. Each JSON line
has a unique `(series, scan, model)` key. The scan string is in Å for H
and degrees for S10/S11. The model is `all` for chains and controls and
`frozen` for the reduced curves. A failed solve exits nonzero.

`E_Ha` includes the nuclear repulsion `Enn_Ha`. In a frozen run
`offset_Ha = Enn_Ha + core_Ha` and `E_Ha = offset_Ha + active_Ha`.
`P` is the **total** spin-summed AO density, `Pc` the fixed part, `S`
the overlap and `minao` the initial density. The occupied `pairs` have
occupation two and all other orbitals have occupation zero. `cycles`
counts the final RHF loop, excluding the two core updates.

The HOMO–LUMO gap (`gap_Ha`) comes from the physical Fock matrix at
the exported density. Frozen runs use its projection into the active
space. The residual is in Ha and refers to the same optimized space.
For all-electron RHF the driver tests the incoming density, then
advances the determinant. To export that accepted
density, the example replays the cold solve for `cycles − 1` updates.
The reported count excludes the replay. This extra work is included in
the wall time. The separate `ao_Ha` and `ao_residual_Ha` checks rebuild
the physical operator from the exported density.

## Inputs and what the paper specifies

Supplement §J, pp. 40–41, gives the six bond lengths and the two-cycle
core prescription. The supplementary PDF has SHA-256
`66de3d6d256c02ee021ad123ec2d282e05d8c76d984384facf399ef73ee446b5`.
For each of H6, H8, H10 and H12 the atoms lie on the z axis at
`(i − (N−1)/2) d` for zero-based i. The spacings d are 0.5, 0.9, 1.3,
1.7, 2.1 and 2.5 Å. The 60 Å box is isolated.

[The geometry table](geometries.h) transcribes S10 (out-of-plane
dihedral, p. 42) and S11 (in-plane NNH scan, p. 43) in H–N–N–H order.
Each group of three numbers is x, y, z in Å. Keep all five decimal places.
Use the printed labels, including 183.522°, 182.0° and 256.105°, without
wrapping, fitting angles or optimizing coordinates. Both paths go from
cis-like to trans-like structures. Each has its own endpoints.

## Reconstruction and independent reference

The supplement leaves the initial guess, mixing and convergence criteria
unspecified. The following choices define this reconstruction. Work in
atomic units using 0.52917721092 Å/bohr. Start with projected MINAO
atomic orbitals, solving `S C = S_cross` and weighting by atomic
populations without rescaling the density. Use

```text
h = T + Vne                  G(P) = J(P) − K(P)/2
F(P) = h + G(P)              E(P) = Enn + Tr[P (h + F(P))]/2 .
```

For chains fill the lowest N/2 orbitals. For each diazene control relax
all eight pairs in twelve spatial orbitals. Use CDIIS from zero-based
cycle 1 with eight history entries, no damping or shift. Require both
|ΔE| < 1e−11 Ha and the Frobenius norm of Xᵀ(FPS − SPF)X < 1e−8 Ha,
where XᵀSX = I. Stop with an error after 300 cycles.

For each reduced point start over. Apply exactly two unmixed updates
`F(P) → C → 2 Cocc Coccᵀ`. Take the two lowest columns B from the second
diagonalization and retain the other ten as A. There is no subsequent
canonicalization of the core. Start the active density D with six
doubly occupied orbitals in that order. In the orthonormal active space,

```text
Pc = 2 B Bᵀ                 E0 = E(Pc)
h' = Aᵀ F(Pc) A             P = Pc + A D Aᵀ
F' = Aᵀ F(P) A              E = E0 + Tr[D (h' + F')]/2 .
```

[The C++ calculation](rhf.h) uses the public RHF determinant. One
unmixed step gives the Fock matrix at its input density through
`F = (SC) diag(ε) (SC)ᵀ`. This identity requires a complete basis.
Contracting in AO space before projection gives the same active
two-electron term by linearity of G. This avoids a separate four-index
transform. The example calls `native::eri_block` once per unique
Cartesian shell quartet and uses the eight ERI permutations to fill the
matrix with entries (ij|kl) − (ik|jl)/2. Multiplication by the flattened
valence density gives G(A D Aᵀ). For n AOs this costs O(n⁴) memory and
work per contraction. It suits these small molecules. The active loop drops the oldest DIIS pair on a singular
solve. Only rotations inside A must be stationary. The program also
checks the full AO energy at the constrained density to 1e−9 Ha.

[The reference table](reference.csv) contains independent PySCF 2.15.1
totals in Ha rounded to 12 decimal places. These are reconstructed
calculations, separate from the published values. To regenerate them
use the same input and criteria above with the following PySCF calls.

1. Construct `gto.M` with `unit="Angstrom", basis="sto-3g", charge=0,
   spin=0, symmetry=False`. Set `lib.num_threads(1)`. Use `scf.RHF`,
   `get_init_guess(key="minao")` and `kernel(dm0=...)`. Set
   `conv_check=False` to suppress the extra cycle and implement the two
   gates in `check_convergence` using `e_tot`, `last_hf_e`, `x_orth`,
   `fock`, `dm` and `s1e` from the callback. Use `diis_space=8`,
   `diis_start_cycle=1` and `max_cycle=300`.
2. For the core alone use `max_cycle=2`, `diis=False`, zero damping and
   level shift, `conv_check=False` and an always-false convergence test.
   Sort `mo_coeff` by `mo_energy`. Use `mcscf.CASCI(ref, 10, 12, ncore=2)`
   only for its integral accessors. `get_h1eff(C)` gives h′ and E0.
   `ao2mo.restore(8, space.get_h2eff(C), 10)` gives packed active ERIs.
   No CI calculation is performed.
3. Give an empty molecule 12 electrons. Supply h′, I, E0 and those ERIs
   through `scf.hf.RHF`'s `get_hcore`, `get_ovlp`, `energy_nuc` and
   `_eri`. Run with the diagonal D above and record `e_tot`.
   Check `ref.energy_tot(dm=Pc + A @ red.make_rdm1() @ A.T)`.
   Use independent fresh RHF instances for the controls.

## Numerical checks

The full comparison requires a unique entry for every geometry and
model, total-energy differences ≤ 1e−7 Ha and a signed TS separation
discrepancy ≤ 0.1 mHa. It also checks the active plus constant energy,
electron trace, idempotency, positive gap and variational ordering.
For frozen runs it checks that the occupied space contains both orbitals
represented by the supplied `Pc`. The compact table has no core projectors,
so this check alone cannot identify those orbitals.

The frozen and relaxed occupied projectors must stay within
1e−3 in Frobenius norm in the overlap metric. This branch check is specific
to these scans. The independent reference distances range from 5.62e−5 to
2.72e−4. A change of one occupied orbital can give a distance of order one.

The table reports maxima against the unrounded independent calculation.
Align AO norms in atom order (N 1s, 2s, 2p x/y/z). Compare occupied
projectors S¹ᐟ² P S¹ᐟ² / 2, which are insensitive to orbital signs and
rotations within the occupied space.

| Set | Points | Max absolute total error (Ha) | Max projector distance |
|---|---:|---:|---:|
| H6, H8, H10, H12 | 24 | 6.65e−13 | 1.12e−10 |
| Diazene, fixed core | 18 | 5.97e−13 | 1.06e−7 |
| Diazene, all-electron control | 18 | 6.26e−13 | 8.83e−11 |

In the reviewed run we also compared each core projector with the one
from the independent two-cycle PySCF calculation, using the same metric
with `Pc` in place of `P`. The maximum distance across 18 points was 1.37e−13.
All occupied overlap singular values exceed 0.99999999999999. Using the
rounded CSV changes the reported errors by at most 5e−13 Ha per point.

| Sampled maximum | Atomiverse (Ha) | PySCF (Ha) |
|---|---:|---:|
| S10 row 5, 95.641° | −108.418133016471 | −108.418133016471 |
| S11 row 5, 182.0° | −108.450989675652 | −108.450989675652 |

Both separations are +32.85665918 mHa (magnitude 32.85665918 mHa).
Their unrounded difference is below 2e−10 mHa.

## Reading the curves

The overlay uses absolute totals for the chains. Every length has its
lowest **sampled** energy at 0.9 Å (−3.16074336, −4.19917835,
−5.23857365 and −6.27848980 Ha for H6 through H12, respectively). The totals grow less negative on
stretching from there. The curves enforce spin pairing even at 2.5 Å,
so they do not describe dissociation into independent open-shell atoms.

For diazene both paths and both codes use the **same** zero, the
reduced PySCF S10 row 9 total of −108.556668103818 Ha. Lines connect
samples in printed order. A transition state (TS) here means the
highest sampled energy on a path. No saddle search or interpolation
has been applied.

The first structure is higher than the last by 11.5872 mHa on S10 and
12.0190 mHa on S11. The same-side hydrogens of the cis-like structure
are closer together (2.044 and 1.998 Å) than in the trans-like structure
(2.737 and 2.731 Å). This is consistent with greater crowding and a
higher H–H nuclear repulsion. The total includes electronic relaxation
and every nuclear pair. The endpoint structures differ between tables,
so separate zeroing would change the apparent TS separation.

### Why the separation differs from 40.2 mHa

The fresh-start reconstruction gives **+32.856659 mHa** for out minus
in, 7.343341 mHa below the cited magnitude of 40.2 mHa. The independent
all-electron controls give +32.857530 mHa. Relaxing the core lowers
individual totals by 0.049–1.127 µHa, far too little to account for the
difference.

* Rounding the two PySCF maxima to five decimals in Ha before subtraction
  gives 32.86 mHa. To test coordinate rounding, displace one Cartesian
  component at a time by ±0.000005 Å for rows 4–6 of both paths. Rebuild
  the core and optimize again for each of the 144 displaced structures.
  Both peaks remain on row 5. Pairing the extreme peak energies gives
  32.855585–32.857734 mHa. This samples sensitivity to rounding and does
  not bound simultaneous changes in all components.
* A PySCF superposition of atomic densities (`atom`) in place of MINAO
  gives 32.856572 mHa. The one-electron and Hückel guesses each fail
  to converge at S11 rows 1 and 2 within 300 cycles. Those scans are
  incomplete and excluded from the primary comparison.
* As a separate branch test, project the neighboring converged AO density
  into the current active basis (Aᵀ S Pneighbor S A) and occupy the six
  largest eigenvectors. Starting S10 row 5 from row 4 in both codes reaches a higher
  restricted solution at −108.410081180 Ha. Combining that point with
  the fresh S11 peak yields 40.908496 mHa, still 0.708496 mHa above
  40.2 mHa. At S10 row 4 the reverse start also reaches a different
  solution. This demonstrates dependence on orbital history. It does
  not identify which determinant the paper used.


## Timing boundaries

For a matched comparison, pin both programs to the same single core.
Use a Release build and `lib.num_threads(1)` in PySCF. Verify the actual
thread counts. With coordinates in memory, time from fresh Frame or
molecule construction through the returned total and density. Include
integrals, both core cycles, active relaxation and any replay. Exclude
the subsequent AO checks, comparison and plotting. Measure six spacings
per chain and nine structures per diazene path. Time controls separately.
Alternate the two programs for five repeats after one warm-up. Sum point
times in resident processes. In a separate series, measure each sweep
from launching a fresh process through writing the results and exiting.
For throughput divide the number of geometries by the median sweep time.
