# Restricted CVS-EOM-IP-CCSD

From this directory with PySCF 2.15.1 and SciPy installed, reproduce the
four Cartesian STO-3G records with the following commands.

```bash
set -o pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python pyscf_input.py | python ../../../../tools/pyscf_oracle/pin_cvs_eom.py > pyscf.jsonl
```

Run `python check.py` with Atomiverse and molpy installed. For each of the
four lowest real roots, require an absolute energy error at most 1e-8 Ha
and a unit right-vector residual at most 1e-9 Ha. The JSON lines give
geometries in Å, canonical MO energies in ascending order, RHF energy and
gradient tolerances, CCSD energy and update tolerances, ground energies,
retained indices and roots in Ha. Repeated entries count separately.
Both references use up to 300 cycles. The all-occupied water case also
checks the ordinary PySCF 2.14.0 IP in the parent record.

## Projection and cost

PySCF 2.15.1 `cc/eom_rccsd.py` supplies `EOMIP.make_imds` and
`ipccsd_matvec` with no partition. The deck independently selects unit
columns of the full operator and diagonalizes the gathered matrix with
SciPy. Each residual uses another matvec. The energy is
E(N−1) − E_CCSD(N). Only the projected residual is required to vanish.

For o occupied, v virtual and c selected orbitals, P selects singles
i < c and ordered doubles (i,j,a) with i < c or j < c. PySCF uses
o + (io+j)v + a. Atomiverse places the virtual index first, followed by
the same ordered pairs in row order. This permutation preserves the
spectrum and Euclidean norm of the residual of PᵀJP. There are
p = c(2o−c) pairs and c + pv rows. At c = o every coordinate survives.

The implementation uses the restricted equations in PySCF
`cc/rintermediates.py` (Loo, Lvv, cc_Fov, Wooov, Woooo, Wovvo,
Wovov and Wovoo). All internal ground contractions include valence
orbitals. For fixed spectator i the partner panel has o rows for
a core spectator or c otherwise. Direct terms act on 2r(i,j,a) −
r(j,i,a), exchange acts on both orientations. The final term contracts
u(c) = Σ_kld (2 W_lkdc − W_kldc) r_kld before subtracting
Σ_c u(c) t_ijcb. The intermediate build costs O(o³v³ + o⁴v² + o²v³).
Each action costs O(p²v + pov²) with O(pv) scratch. The restarted
Davidson space stores both V and JV, computes both borders of VᵀJV,
and uses the projected diagonal for corrections. When the full space
fits the subspace budget it starts with all coordinate directions.
Each accepted vector is normalized and checked by a fresh action.
