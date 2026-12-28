# Molecular ωB97M-V

Run `python tools/pyscf_oracle/pin_vv10.py` from the repository root.
The geometry in `tools/pyscf_oracle/pins/gaussian_complete_water.json` is in
Bohr. Use spherical def2-TZVPPD, neutral RKS and doublet cation UKS, MINAO,
energy tolerance 1e-12 Ha and orbital gradient tolerance 1e-8. Both
integrals use the same unpadded, unsorted level-3 grid with no density
pruning by the SCF driver. Compare total and nonlocal energies separately
within 1e-7 Ha. The live energy rows require 1e-8 Ha for the total.
Keep the original disabled comparisons in ../wb97m unchanged.

The last two entries of each enabled record are V[0,0] and Tr(P V).
The final record isolates the operator at fixed density, with one AO,
P = 1, values (1, 0.7), x derivatives (0.1, 0.3), y and z derivatives zero,
points (0,0,0) and (1,2,-1), and weights (0.8,1.3). The operator is the
derivative with respect to P. Its 1e-15 Ha absolute tolerance covers
roundoff in the two-point sum.

```jsonl
{"pyscf": "2.15.1", "libxc": "7.2.2", "charge": 0, "nlc": false, "coeff": "(((6.0, 0.01), 1),)", "points": 33698, "cycles": 13, "total_Ha": -76.47872177441522, "nlc_Ha": 0.0, "potential_probes": []}
{"pyscf": "2.15.1", "libxc": "7.2.2", "charge": 0, "nlc": true, "coeff": "(((6.0, 0.01), 1),)", "points": 33698, "cycles": 13, "total_Ha": -76.4361502694984, "nlc_Ha": 0.042570653798592574, "potential_probes": [0.004823702933144718, 0.04005421824706076]}
{"pyscf": "2.15.1", "libxc": "7.2.2", "charge": 1, "nlc": false, "coeff": "(((6.0, 0.01), 1),)", "points": 33698, "cycles": 47, "total_Ha": -76.00808455990831, "nlc_Ha": 0.0, "potential_probes": []}
{"pyscf": "2.15.1", "libxc": "7.2.2", "charge": 1, "nlc": true, "coeff": "(((6.0, 0.01), 1),)", "points": 33698, "cycles": 47, "total_Ha": -75.96895119081542, "nlc_Ha": 0.03913293783645161, "potential_probes": [0.0048189745540714165, 0.037153327089937835]}
{"version": "2.15.1", "energy": 0.0068347180469902034, "potential": 0.0067787221754854205}
```

## Calculation

PySCF 2.15.1 uses dft/rks.py and dft/uks.py get_veff, dft/numint.py
nr_nlc_vxc and _vv10nlc, and lib/dft/nr_numint.c VXC_vv10nlc.
Use the total density n, s = |∇n|², q = wn and the single LibXC term
(b,C) = (6,0.01) with multiplier one. Discard n < 1e-8 on both legs.
Set A = C s²/n⁴, ω = √(A + 4πn/3), κ = 1.5πb(n/(9π))^(1/6),
β = (3/b²)^(3/4)/32. For each ordered pair including self, let d be
squared separation, g = κᵢ + ωᵢd and h = κⱼ + ωⱼd. SIMD batches reuse
r = 1/(gh(g+h)) and T = qⱼr. Sum F = −1.5 ΣT, U = ΣTh(2g+h)r and
W = ΣdTh(2g+h)r. This costs quadratic time in active points and linear
grid storage without a pair table.

E = Σq(β + F/2). By symmetry both legs contribute equally, giving
vₙ = β + F + 1.5[Uκ/6 + W(2πn/3 − 2A)/ω] and
vₛ = 1.5WC s/(n³ω), finite even at zero gradient. Contract
w[vₙφ/2 + 2vₛ∇n·∇φ] against φ and add the transpose for both spins.
The scalar energy enters once. The fixed-density test must fail when
only this potential is removed.

## Grid comparison

The unsorted water grid has 33,698 points in PySCF. MatchPySCF removes
weights of magnitude at most 1e-30 after Becke partitioning. Nearest-point
matching to PySCF gives 33,671 distinct matches, maximum separation
1.09e-15 Bohr and maximum absolute weight difference 1.57e-13 Bohr³.
The 27 unmatched PySCF weights have magnitude at most 2.55e-15 Bohr³.
The two implementations round the near-zero partition factors differently.
