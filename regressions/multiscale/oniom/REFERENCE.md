# multiscale/oniom

The original C++ case is archived. The independent Python replay below reads the external observations directly.


## qmmm_oniom_h2_ar

**Method:** Two-layer subtractive ONIOM (Svensson et al., *J. Phys. Chem.*
**100**, 19357 (1996)):

\[
E = E_{\mathrm{high}}(\mathrm{H_2}) + E_{\mathrm{low}}(\mathrm{H_2+Ar})
  - E_{\mathrm{low}}(\mathrm{H_2})
\]

- high: DFTB2 vacuum on QM mask (H₂)
- low: shifted 12-6 LJ with H and Ar diagonals (Lorentz–Berthelot H–Ar)

**Pin:** algebraic identity \(E = E_h + E_{\ell,r} - E_{\ell,m}\) to \(10^{-10}\)
eV (same binary, same step) — not a third-party total-energy oracle. Nonzero
\(E_{\mathrm{low}}(\mathrm{model})\) witnesses that the model subtraction is
active (H–H LJ diagonal present).

## Engine lifecycle and NDDO mechanical coupling

The existing `qmmm_oniom_h2_ar` section also checks repeated DFTB2 preparation
and borrowing across parent Evaluate lifetimes. AM1/RM1 mechanical coupling
uses the distorted water geometry in the executed OpenMOPAC 23.2.5 fixtures,
plus one Ar MM site. The QM contribution is compared with the public standalone
method; the three QM–Ar Lennard-Jones pairs use a closed-form shifted-energy
and force reference with Lorentz–Berthelot mixing. A separate potential adds
0.75 eV and 0.125 eV/Å to verify accumulation.

Initial-force and trial evaluations do not create or advance an accepted
electronic guess, including with the explicit cold-start policy enabled for
probes. Four subsequent normal geometries match an unprobed method in SCF
iteration count, energy (1e-10 eV) and every force component (1e-9 eV/Å).
A deliberately exhausted SCF leaves accepted history usable for retry. The
same borrowed engine is exercised through a second parent Runtime and after
that parent's destruction. These are composition checks, not additional
external oracle values or broader method/element coverage.

## H₂ and two Ar sites, independent three-term observations

The deck in `tools/openmm_oracle/inputs/oniom_two.json` fixes the geometry
in Å, zero-based model rows 0 and 2, charges, LJ diagonals in eV and Å,
and a common cutoff. There are no bonds or periodic images.

`pin.jsonl` lines 1 and 2 contain the raw PySCF 2.15.1 and OpenMM
8.6.1.dev-b399af4 Reference outputs with low Coulomb off and on.
PySCF `scf.hf.RHF.kernel` gives −1.113948278531005 Ha at the specified
1e-12 Ha SCF tolerance. `grad.rhf.Gradients.kernel` supplies the nuclear
gradient in Ha/Bohr including nuclear repulsion. Both cases use that
same isolated STO-3G molecule. OpenMM `CustomNonbondedForce` evaluates
the full system and model in separate contexts. The two energy pairs
(full, model) in kJ/mol are (−2.31927734105425, −1.5437347076585692)
and (−14.578018720201253, −5.846699888119552). Each State includes
Cartesian forces in kJ/mol/nm.

Below cutoff the LJ term is \(4\epsilon(u^2-u-v^2+v)\) with
\(u=(\sigma/r)^6\), \(v=(\sigma/r_c)^6\), arithmetic mean σ and
geometric mean ε. The optional \(k q_i q_j/r\) uses
\(k=14.399645478487878\) eV Å/e². Both terms vanish outside the cutoff.
Switching and long-range corrections are off.

For model extraction \(P\), differentiation of the Svensson energy
above gives \(F=F_{L,R}+P^T(F_H-F_{L,M})\). Only the two hydrogen
rows receive the correction. Ar rows separately witness the full
classical forces. Restricting the input to hydrogen alone makes
\(P=I\) and cancels both classical terms. This differs from the
matched-engine unit test where high and model low cancel. Assembly
is linear in the number of rows after the three evaluations.
The comparison negates the gradient and uses 27.211386245988 eV/Ha,
0.52917721092 Å/Bohr and 96.48533212331002 kJ/mol per eV.
Each component energy, total energy and every force coordinate must
agree to relative 1e-8 with zero absolute allowance. The internal
energy identity retains 1e-10 eV absolute tolerance. Reversing the model
sign must fail both external energy and force bounds on the mixed case.

Regenerate the observations and replay separately from the repository root.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/openmm_oracle/pin_oniom_two.py tools/openmm_oracle/inputs/oniom_two.json --platform Reference > regressions/multiscale/oniom/pin.jsonl
python regressions/multiscale/oniom/compare.py
```
