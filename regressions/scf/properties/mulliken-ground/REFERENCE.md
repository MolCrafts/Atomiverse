# Ground-state Mulliken charges and spin

Run from the repository root with PySCF 2.15.1 for the pin and an HF-enabled
Atomiverse Python installation for the replay.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python tools/pyscf_oracle/pin_mulliken.py > regressions/scf/properties/mulliken-ground/pins.jsonl
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python regressions/scf/properties/mulliken-ground/check.py
```

The deck uses the water, O₂ (1.2075 Å) and OH (0.969660 Å) presets in
`tools/pyscf_oracle/pin_scf.py`. Water is a neutral RHF singlet, O₂ a
neutral UHF triplet and OH a neutral UHF doublet. Each uses Cartesian
6-31G* and spherical cc-pVDZ. Both solvers start with MINAO (equal initial
spin densities), energy tolerance 1e-12 Ha, orbital gradient tolerance
1e-10 and 200 cycles. The gate is **1e-8 absolute** per charge in e and
per spin population in electrons, also for total charge and total spin
against the molecular charge and alpha minus beta electron count.

PySCF `scf/hf.py` and `scf/uhf.py` supply `make_rdm1`, `get_ovlp`,
`mulliken_pop` and `mulliken_spin_pop`. For RHF the spin routine gets
two halves of the total density. The working overlap is the physical AO
overlap, including the Cartesian-to-spherical transformation where applicable.

For each spin channel the observer forms the occupied density from the
published orbitals and occupations. It sums
`p(A) = sum_{i on A,j} D[i,j] S[j,i]` over the working functions of
each shell. Each worker forms one density tile at a time by BLAS products
of orbital panels with equal positive occupation. It contracts the tile with
the overlap immediately. An exactly zero overlap tile contributes nothing
and needs no product. For n AOs and k occupied orbitals this costs at most
O(n²(k+1)) work with O(n+k) storage plus fixed scratch per thread. The charge
is `Z - p(alpha) - p(beta)` and the spin is `p(alpha) - p(beta)` by
linearity. RHF uses one density twice. A spherical d shell contributes
five functions, so the next atom starts one index earlier than in Cartesian
order. Replacing the overlap by the identity in the contraction must fail
the water component check.

The oxygen cc-pVDZ numerical data are from T. H. Dunning Jr.,
J. Chem. Phys. **90**, 1007 (1989), as distributed in PySCF 2.15.1
(`gto/basis/cc-pvdz.dat`, EMSL Basis Set Exchange). Reproduce the H and O
table with `python tools/gen_basis_data.py cc-pvdz ccpvdz H O | clang-format`.
