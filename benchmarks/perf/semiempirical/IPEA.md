# IPEA force calls on borane and silane

This small-molecule comparison uses the distorted BH₃ and SiH₄ coordinates in
`IPEA.CalcForcesMatchesBoraneAndSilaneRedox`. For each geometry, evaluate
the singlet neutral and doublet cation and anion independently at 300 K.
Measure energy, charges and forces together. Use prepared calculators and
coordinates, with no restart from an earlier density.

On one AMD EPYC 9965 thread, alternate the programs for five rounds.
After one warm-up, time 200 repetitions per round to resolve the short
calls. The table gives the best time divided by 200 for all six states.

| Program and call | Time (ms) |
| --- | ---: |
| Atomiverse Python `IPEA.calc_forces` | 2.6344 |
| tblite 0.8.0 Python `IPEA1-xTB` singlepoint | 12.6573 |
| xtb 6.8.0 `xtb_singlepoint` via Python with `param_ipea-xtb.txt` | 7.3189 |

Use a charge tolerance of 2 × 10⁻⁷ e, energy tolerance of 10⁻⁸ Hartree
(reference accuracy 0.01), 250 iterations and mixing fraction 0.4.
Before and after each round check free energies, Mulliken charges and
signed force components against tblite 0.8.0 within 10⁻⁴ eV, 10⁻⁴ e
and 10⁻³ eV/Å. The SiH₄ anion reaches the strongly polarized solution
described in the [IPEA tutorial](../../../docs/tutorial/methods/semiempirical-ipea-xtb.md#borane-and-silane-ions).
