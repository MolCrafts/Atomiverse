# Gaussian raw XC density pins

Generate offline using the oracle environment:

```sh
/root/work/.x86_64/bin/python tools/pyscf_oracle/pin_gaussian_xc_density.py \
  --basis def2-tzvppd --cases H2O H2O+ --include-indefinite \
  --include-empty-beta --output tools/pyscf_oracle/pins/gaussian_xc_density.json
```

The JSON records versions, the SHA256 of PySCF's numint source, geometry,
AO labels/order, grid coordinates, spin density matrices, AO values/first
derivatives and five-row raw MGGA outputs. Its generated C++ companion is
consumed directly by unit tests; tests do not import Python or call PySCF.
Both artifacts must be regenerated together.

Physical matrices are converged RHF (H2O, split equally between spins) and
UHF (H2O+, populated alpha and beta) densities. Synthetic matrices include a
deterministic orthogonal rotation of signed eigenvalues and an exactly zero
beta channel. Ordinary, near-nuclear and diffuse-tail points are in Bohr.
The real symmetric, hermi=1, with_lapl=False path is transplanted from
PySCF numint.eval_rho, _dot_ao_dm and _contract_rho; no raw clipping occurs.

Raw contraction, native AO evaluation plus Cartesian-to-spherical
transformation, and rho/sigma/tau at the functional boundary use an absolute
1e-8 a.u. gate. Functional-specific regularization is untouched.
This primitive acceptance does not qualify full SCF energies/forces,
SPICE observables or CUDA. It is independent of SPICE download availability.
