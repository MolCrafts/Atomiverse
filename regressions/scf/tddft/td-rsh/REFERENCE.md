# Restricted CAM-B3LYP Tamm–Dancoff response

PySCF 2.15.1, Cartesian STO-3G water, level 3 without density pruning.
The JSON lines include the geometry in Å and all three roots per channel.
Run from the repository root with PySCF installed to regenerate them.

```bash
for channel in singlet triplet; do
  python tools/pyscf_oracle/pin_scf.py rks-tda --geom water --basis sto-3g --cart \
    --xc HYB_GGA_XC_CAM_B3LYP --channel "$channel" --nstates 3 \
    --conv-tol 1e-10 --td-conv-tol 1e-9 --td-max-cycle 300 |
    python -c 'import sys,json; d=json.load(sys.stdin); assert d["converged"] and all(d["td_converged"]); print(json.dumps(d))'
done > regressions/scf/tddft/td-rsh/td-rsh.jsonl
```

With Atomiverse installed, run
`PYTHONPATH=regressions/scf/tddft python regressions/scf/tddft/td-rsh/replay.py`.
The absolute limit is 1e-6 Ha per excitation. Triplet strengths and dipoles vanish.

PySCF's tdscf/rhf.py TDA.gen_vind and scf/_response_functions.py
_gen_rhf_response contract twice the transition density with half the
exchange kernel. In the orbital basis this gives
−0.19(ij|ab) − 0.46(ij|ab)erf in both channels, with erf(0.33r)/r in
atomic units. Only singlets add 2(ia|jb). The cached quarter transform
costs O(N⁵) once per channel. Without cached integrals the same block
comes from the attenuated Coulomb potential of each symmetric occupied
pair projected onto the virtuals. Both store O(nocc² nvirt²) elements.
The semilocal term uses the spin sum or difference of the local XC
Hessian. Caching orbital values and gradients permits applying the product
rule and its transpose in O(grid × nocc × nvirt) work per trial.
