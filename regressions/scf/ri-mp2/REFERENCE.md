# Closed-shell RI-MP2 energies

## External reference

PySCF 2.15.1, spherical orbital and auxiliary functions. Run from the project
root with PySCF and the benchmark dependencies installed.

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  python -B -m tools.pyscf_oracle.pin_ri_mp2
```

The input deck is [pin_ri_mp2.py](../../../tools/pyscf_oracle/pin_ri_mp2.py).
[pyscf.jsonl](pyscf.jsonl) contains its four output lines, including all five
energies in Hartree and the complete geometry in Å. Lines 1 and 2 are water
with def2-SVP (24 AOs), RI-JK and zero or one frozen spatial orbital.
Line 3 changes line 1 to def2-TZVP (43 AOs) at the geometry of the
[RI-JK RHF pin](../rhf/REFERENCE.md). Line 4 changes line 1 to RI-J with
exact exchange. All cases use 113 spherical def2-universal-jkfit functions.
The PySCF data file SHA256 matches the source hash in
`include/atomiverse/cpu/scf/basis_data/def2_jkfit.h`.

The [adapter](../../../benchmarks/scf/hf.py) calls RHF with
`density_fit(auxbasis="def2-universal-jkfit", only_dfj=mode == "J")`,
then `dfmp2.DFRMP2(mf, frozen=frozen).kernel(with_t2=False)`. It requires
convergence with a core Hamiltonian guess, 200 cycles at most, energy
tolerance 1e-12 Ha and gradient tolerance 1e-8. Compare the RHF, total,
correlation, opposite-spin and same-spin energies individually with absolute
tolerance 1e-8 Ha and zero relative tolerance. Use the same settings on
`scf.RHF`, then `scf.MP2(rhf, frozen=frozen).run(frame)` as in the
[tutorial](../../../docs/tutorial/methods/scf-mp2.md#density-fitted-closed-shell-mp2).
The live benchmark also checks the correlated Frame total in eV.

## Contraction

PySCF's `df/incore.py:cholesky_eri` and `df/df.py:DF.build` form the fit.
Its `mp/dfmp2.py:_init_mp_df_eris` transforms the reference fit and
`kernel` contracts occupied pairs with `lib/mp/mp2.c:MP2_contract_d`.

For the Coulomb metric \(V=LL^T\), Atomiverse borrows the current RHF
tensor \(B=(\mu\nu|Q)L^{-T}\). After mapping spherical coefficients to
Cartesian AOs, two matrix products per auxiliary panel give
\(X_{iaP}=C_i^T B_P C_a\) for active occupied indices only. For each
\(i\ge j\), form \(G=X_i X_j^T\). With
\(D_{ab}=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b\), sum
\(wG_{ab}^2/D_{ab}\) for opposite spin and
\(wG_{ab}(G_{ab}-G_{ba})/D_{ab}\) for same spin. Swapping occupied
indices transposes \(G\) and leaves both sums invariant, so \(w=2\) off
the diagonal and 1 on it.

With \(n,o,v,q\) Cartesian AOs, active occupied, virtual and auxiliary
functions, the transform costs \(O(qno(n+v))\) and pair products cost
\(O(o^2v^2q)\). Beyond the fit and coefficients, storage is \(O(ovq)\)
plus \(O(v^2+32o(n+v))\) per worker. No amplitudes are retained.

As in PySCF's `df/incore.py:cholesky_eri` with AO pair symmetry,
whitening acts on one copy of each unordered shell pair, keeping
diagonal blocks intact. If the existing
Schwarz bound screens a pair for every auxiliary shell, its entire row is
zero before and after multiplication by \(W^T\). With \(r\) surviving
AO rows the product costs \(O(rq^2)\). Expanding both symmetric entries into
the full tensor costs \(O(n^2q)\) and preserves the exchange and MP2 layout.

In the fitted SCF exchange step, each tile of Cartesian rows \(\mu\) uses
the smallest interval \(I\) containing all surviving column indices
\(\nu\) in that tile, including reflected pairs. Thus
\(T^P_{\mu i}=\sum_{\nu\in I} B^P_{\mu\nu} C_{\nu i}\) drops only
zeros. With mean interval width \(w\) weighted by tile height and \(c\)
density factors, the transform costs \(O(qncw)\). Each worker processes a
disjoint range of auxiliary slices and accumulates the positive and
negative contributions to exchange with symmetric rank updates costing
\(O(qn^2c)\) overall. The reduction changes summation order, so the same
five energy tolerances above apply. Each worker stores one exchange matrix
and one panel of transformed coefficients.
