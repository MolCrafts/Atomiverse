# Total singlet CIS forces

## External reference

PySCF 2.15.1 supplies the signed total gradients in
`pyscf.jsonl`, field `total_gradients_ha_bohr`, keys `1` and `2`.
Line 1 is water/STO-3G and line 2 is formaldehyde/6-31G*. Both are neutral,
spin zero and Cartesian. See `tools/pyscf_oracle/pin_scf.py` for the
`water` and `ch2o-tda` geometry inputs. From the repository root, regenerate
with PySCF and then replay with the HF Python package.

```sh
bash regressions/scf/tddft/cis-grad/pin.sh > regressions/scf/tddft/cis-grad/pyscf.jsonl
python regressions/scf/tddft/cis-grad/check.py
```

PySCF `tdscf/rhf.py:TDA.kernel` uses the entire positive spectrum (10 and
208 roots) to avoid the small-subspace convergence issue in the adjacent
CIS archive. The first three energies in eV are 13.187731, 15.144521,
16.770708 and 4.668970, 9.950466, 10.300167, respectively. Both selected
roots are isolated in each deck. `grad/tdrhf.py:Gradients.kernel(state=s+1)`
includes nuclear repulsion. State zero there would select the ground state.
The pin lowers the Krylov squared linear-dependence cutoff during
`scf/cphf.py:solve_nos1` because the default machine-epsilon floor stopped
formaldehyde at residuals near 1e-8. The true preconditioned residual must
meet 1e-10. Each line records the achieved residuals.

Absolute gates, fixed before comparison, are 1e-6 Ha for RHF energy,
1e-4 eV for excitation energies, 1e-3 for oscillator strengths, 1e-5 a.u.
for phase-aligned transition dipoles and **1e-5 Ha/Bohr per force component**.
The replay negates the gradient once. It also requires rejection of a swapped
root, reversed sign and a missing force-unit conversion.

## Contraction

Following PySCF `grad/tdrhf.py:grad_elec`, write the normalized virtual-by-
occupied amplitude as U = √2 X. The MO difference blocks are −UᵀU and UUᵀ.
Transform them to the AO density D and form T = Cv U Coᵀ. With G = 2J − K,
the two PySCF transition channels combine to √2 G(T) by linearity because
the antisymmetric Coulomb term vanishes. Keeping T nonsymmetric retains
antisymmetric exchange. For V = Cᵀ G(T) C, solve

    (A+B) Z = 2 [U Vooᵀ − Vvvᵀ U − Cvᵀ G(D) Co].

Set R = D + sym(Cv Z Coᵀ), where sym averages a matrix and its transpose.
The core derivative multiplies P + R, with P = 2 Co Coᵀ. The overlap term
subtracts the energy-weighted density including the occupied response.
The derivative ERI contraction adds R:G′(P)/2 + T:G′(T) to the RHF
contribution. Average the coefficient over the eight ERI permutations
before applying shell multiplicities. All coordinates share one adjoint
and a single screened shell traversal. Packed pair transformations cost
O(n⁵) and the packed cache and orbital blocks use O(n⁴) memory for n AOs.
No derivative ERI tensor is stored.
