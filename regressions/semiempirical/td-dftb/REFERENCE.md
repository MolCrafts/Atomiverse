# Restricted TD-DFTB excitation energies

## External reference

DFTB+ release 26.1 (conda build nompi 101), mio-1-1. The isolated, neutral
H₄ rectangle (0.74 × 1.90 Å) and asymmetric water use restricted SCC at
0 K, tolerance 1e-12 e, at most 120 iterations and no dispersion.
The two lowest roots in each channel must each agree within **1e-4 eV**
absolute. Oscillator strengths must agree within **1e-6** absolute.
The requested states are resolved in both decks. Check each channel
separately in ascending order, including the symmetry-dark first root.

Replay each deck and spin in 20, 4 and 6 Å boxes at fixed Cartesian
coordinates. Cluster calculations use only the zero translation for
the Hamiltonian, overlap, repulsion and their derivatives. Periodic
calculations retain image sums. The compact boxes expose accidental
image contributions even when the charge kernel is isolated.
The 20 Å water Frame energy must also match the
[DFTB+ 24.1 water pin](../dftb2/REFERENCE.md) of −110.9590 ± 0.05 eV.

From the repository root with the mio-1-1 directory in `SK`, DFTB+ on
PATH and the Python package available, run

```bash
python tools/tb_oracle/pin_td_dftb.py --sk-dir "$SK" \
  --case tools/tb_oracle/inputs/dftbplus/td_dftb_h4 \
  --case tools/tb_oracle/inputs/dftbplus/td_dftb_h2o \
  --channels singlet triplet --roots 2 |
  ATV_LOG_LEVEL=warn python regressions/semiempirical/td-dftb/public.py
```

Each input directory contains `geo.gen` and the triplet `dftb_in.hsd`.
For singlets the launcher removes the spin constants and changes the
symmetry. The triplet kernel uses one constant per element, H −0.072 Ha
and O −0.028 Ha. Full Casida response uses Stratmann with cached charges,
without TDA or selection windows. The parser checks SCC and Stratmann
convergence and the count and symmetry in `EXC.DAT`. That file rounds
to three decimals. Use `results.tag` for the numerical comparison.

DFTB+ 26.1 printed these `exc_energies_sqr :real:1:2` and
`exc_oscillator :real:1:2` values. Take the positive square root of each
squared energy and multiply by 27.211386245988 eV/Ha (CODATA 2018).

| Deck | Spin | Squared energies (Ha²) | Energies (eV) | Strengths |
| --- | --- | --- | --- | --- |
| H₄ | singlet | 0.249696444327049, 0.318006038332905 | 13.597430443385, 15.345051492759 | 6.50903992022239e-30, 0.0491361681944047 |
| H₄ | triplet | 0.152802418141750, 0.181169098181789 | 10.636917244502, 11.582244487174 | 0, 0 |
| H₂O | singlet | 0.439483003228102, 0.535533497358530 | 18.039384219974, 19.913334423788 | 1.0787602235119e-31, 0.141578816341931 |
| H₂O | triplet | 0.439483003228101, 0.504884529477993 | 18.039384219974, 19.335112287534 | 0, 0 |

Ground-state DFTB+ 26.1 tags, common to both spin channels

```text
H4 eigenvalues (Ha)
-0.370943111696962 -0.303778597099936 0.177237394279954 0.283988896197999
H4 gross_atomic_charges (e)
-2.22044604925031e-16 8.88178419700125e-16 -8.88178419700125e-16 2.22044604925031e-16
H2O eigenvalues (Ha)
-0.850375851146254 -0.413991134560947 -0.317409157636672 -0.260060934499078 0.402874208051158 0.586727343760804
H2O gross_atomic_charges (e)
-0.589790032052458 0.294939883001061 0.294850149051396
```

The client checks gaps within 1e-4 eV and negative Mulliken population
changes against gross charges within 1e-6 e. The pin prints SHA-256 for
every SK file. The mio-1-1 files used here have these digests

```text
H-H.skf a1af8e00eac30f9bda0b883c3db053a611f1de77ce2045ebc32fa6f65391c26a
H-O.skf b6d5e6fcfc5388599b53560880f15e10aebe3c1e518f63d39593b6e0f94ea6e3
O-H.skf e1a11aece87fdddafbfe0f9f5c52fa48b083e630ab78d314840c38088f8097aa
O-O.skf eace60d806b8c77325e595495a2a472feacf7157482bfb9a6ef8785f888938cf
```

## Response and analytic checks

See Niehaus et al., [Phys. Rev. B 63, 085108 (2001)](https://doi.org/10.1103/PhysRevB.63.085108)
and DFTB+ 26.1 [linrespcommon.F90](https://github.com/dftbplus/dftbplus/blob/26.1/src/dftbp/timedep/linrespcommon.F90)
(`getSqrOcc`, `actionAplusB`, `actionAminusB`). The restricted occupation
factor is √((2−0)/2) = 1. With D the positive diagonal of orbital gaps
and Q the pair-by-atom Mulliken transition charges, A−B = D and
A+B = D + 4λ Q G Qᵀ. G is the SCC γ matrix for singlets or diag(W) for
triplets. The symmetric squared-energy operator is therefore

\[
 X=\sqrt D Q,\qquad Y=XG,\qquad \Omega=D^2+4\lambda YX^T.
\]

The dense implementation reuses the SCC overlap in Q and evaluates both
triangles with BLAS. For P pairs and N atoms the contractions cost
O(PN² + P²N) for singlets and O(P²N) for triplets. Diagonalization costs
O(P³) with P ≤ 512. The oracle uses `buildAndDiagExcMatrixStratmann` and
`writeExcitations` in `linrespgrad.F90`. Half coupling reproduces the old
factor of two and must fail on a coupled root in each deck and channel.

For normalized eigenvector F, the singlet length dipole is
√(2/ω) Σₚ Fₚ √Dₚ Σₐ Qₚₐ Rₐ. The dimensionless strength is
(2/3) ω |μ|² in atomic units. Triplets are dark.

H₂ has only one pair, too few for the DFTB+ solver. At 0.74 Å the normalized
bonding and antibonding orbitals give opposite charges ±q with
|q| = 1/(2√(1−S₁₂²)) > ½. For U = 0.4195 Ha, R in bohr and x = 3.2 U R,
the equal-exponent Slater interaction is
γ₁₂ = [1 − exp(−x)(1 + 11x/16 + 3x²/16 + x³/48)]/R.
Thus ω² = Δ(Δ + 8q²g), with g = U−γ₁₂ or W and all energies in
consistent units. Check both roots to 1e-6 eV, triplet below the gap,
singlet above it, and singlet red shift at 1.20 Å. Both the C++ case and the public Python replay check
the archived gap (15.44081455 eV) and both excitation snapshots (singlet
16.39162450 eV, triplet 13.67637744 eV) within 1e-6 eV. Setting
`coupling_scale=0.5` reproduces the archived 2K term from the full 4K
response. These drift checks are independent of the calculated charges.

The public client also replays the archived distorted water geometry
(1.05, 0, 0) and (−0.26, 1, 0) Å relative to oxygen. Require uncoupled
roots within 1e-10 eV of orbital gaps, transition-charge sums within
1e-10 e of zero and maximum matrix asymmetry ≤ 1e-12 eV².
