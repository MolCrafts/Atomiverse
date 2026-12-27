# Singlet CIS derivative couplings

From the repository root use PySCF 2.15.1 with NumPy and SciPy for the first two
commands and the HF Python package with molpy for the last. Use one OpenMP
and one BLAS thread. The input geometries (Å) and printed results are in
`pins.jsonl`, one record per molecule and ordered pair.

```sh
python tools/pyscf_oracle/pin_tda_nac.py > regressions/scf/tddft/tda-nac/pins.jsonl
PYTHONPATH=. python regressions/scf/tddft/tda-nac/check_overlap.py
python regressions/scf/tddft/tda-nac/check.py
```

## Independent reference and limits

Neutral closed-shell water and formaldehyde use Cartesian STO-3G.
PySCF RHF uses energy tolerance 1e-12 Ha and orbital gradient tolerance
1e-10, with a 200-cycle cap. Scaling all DIIS errors equally keeps small
directions above the Gram matrix cutoff. PySCF `tdscf/rhf.py:TDA.kernel`
solves the complete singles space and retains four roots. We check the
residual norm of the action from `gen_vind` against 1e-9 Ha. The tight
replay uses 1e-14, 1e-11 and 1e-11 Ha respectively. The records include
maximum measured gradients and residuals, cycle counts and minimum gaps.

For each displacement `gto/mole.py:intor_cross` provides the moving AO
overlap. Transform it with the two RHF coefficient matrices. In this MO
metric `fci/addons.py:det_overlap` gives each spin determinant overlap.
Apply `fci/cistring.py:cre_des_sign` for sorted orbital strings and sum
alpha and beta substitutions with PySCF amplitudes X. Check the identity
at the origin and match roots by maximum total absolute overlap. Multiply
each displaced column by the sign of its matched diagonal. Require every
matched magnitude above 0.8 and gaps above 1e-6 Ha.

For each coordinate compute A(h) = (O(+h) − O(−h))/(2h), saving both
directions and the symmetric residual. Differentiating orthonormality
gives D(h) = (Aij − Aji)/2. Use h = 0.004, 0.002, 0.001 and 0.0005 Å.
Successive maximum differences must decrease by factors between 3.5 and
4.5. Let R(h) = (4D(h/2) − D(h))/3. The pin is R(0.001), phased once
per pair so the first absolute component above 1e-8 Å⁻¹ is positive.
The tight replay is phased independently by the same rule.

The frozen absolute component bound is four times the sum of

- |D(0.002) − R(0.001)| for the production stencil,
- |R(0.001) − R(0.002)|/15 for fourth-order extrapolation,
- the absolute tight replay difference at 0.0005 Å,
- 100 times double precision epsilon per atom divided by 0.0005 Å for cancellation.

The norm bound is the Euclidean norm of those bounds. In planar water,
reflection through the xy plane makes z components vanish for the same
parity pair (0,1) and x and y vanish for opposite parity (0,2). These
components use the same bounds. The replay also rejects the previous
log-gap derivative on distorted water, checks exact pair reversal and
checks conversion to inverse nanometres.

## Production contraction

Partition the cross MO overlap as [B P; Q R] in occupied, virtual order.
With L = Q B⁻¹, T = B⁻¹ P and W = R − L P, a row and column replacement
in one spin gives det(B) times (Lai Tjb + (B⁻¹)ji Wab). Separate spin
replacements add another Lai Tjb. Thus for normalized spatial amplitudes
U = √2 X the overlap is

    det(B)² Σia,jb UI,ia UJ,jb [(B⁻¹)ji Wab + 2 Lai Tjb].

Only explicit determinants generate the pins. The separate replay in
`check_overlap.py` compares this contraction with explicit spin determinants
to 2e-13 absolute. One LU factorization and matrix products cost
O(n³ + k ov(o+v) + k²ov) for n = o+v orbitals and k roots. The production
matcher uses the unique entry above 0.8 in absolute value in each requested
row. Orthonormality excludes any competitor in that row or column.
One central and 6N displaced RHF/TDA solves include orbital relaxation.
The diagonal force difference lacks the off-diagonal overlap information.

## Integral reuse and timing

For a fixed basis, (ab|cd) depends only on the four shell centers.
After screening the displaced geometry, copy surviving quartets with
four stationary centers from the central RHF cache in working AO order.
Recompute all other surviving quartets. Moving m of n shells requires at
most n⁴ − (n − m)⁴ integral evaluations before symmetry and screening,
with O(n⁴) packed storage traffic. The central solve stays alive throughout
the stencil. Without a central cache, each displacement builds from scratch.

Each geometry uses its own RHF packed Coulomb cache for both occupied–virtual
integral transformations when available. This retains RHF Schwarz screening
and avoids a second integral build and an additional 8n⁴ bytes for n working
AOs. Without a cache the solver constructs dense integrals as before.
Setting `mf.max_memory_mb = 0` before the RHF run in `check.py` exercises
this path with the same component bounds.

Run `python benchmarks/compare/tda-nac-pyscf/compare.py` with both packages
installed to time the complete 127-solve stencil on seven asymmetric waters.
The timing uses the checked factored overlap on the PySCF side. Explicit
determinants remain the reference for the accuracy checks above.
