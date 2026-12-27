# Three-layer mechanical ONIOM

Following Svensson et al., J. Phys. Chem. 100, 19357 (1996), start with
L(R), replace L(I) with M(I), then replace M(S) with H(S). Thus in order
H(S), M(S), M(I), L(I), L(R) the signs are + − + − +. S and I use independent
vacuum capped geometries. Classical terms include real rows only, with shifted
Lorentz–Berthelot LJ, optional truncated Coulomb and no exclusions or images.
Each evaluation costs three RHF solves and two classical pair scans. Projection
is linear in selected atoms and cuts.

For cap h on bond a–b the Cartesian map is h = (1−g)a + gb. The transpose
Jacobian therefore adds (1−g) times the signed cap force to a and g times it
to b. The deck specifies positions and endpoint maps independently of the
product. Convert Hartree to eV with 27.211386245988 and gradients to forces
with −27.211386245988/0.52917721092. Divide kJ/mol by 96.48533212331002
and kJ/mol/nm by ten times that value.

## Acceptance fixed before measurement

Use the two-layer bound b(x) = 1e−8 |x|, no absolute floor, for each energy.
By the triangle inequality the total energy budget is Σ b(Ej) and each force
budget is Σjk |Jj,ka| b(Fj,kα), including each cap separately. Require the
internal signed energy identity within 1e−10 eV. Equal masks additionally
require direct 1e−8 relative agreement on the total and every force component,
with exact zeros. Replay the original two-layer gate unchanged. Equal masks
cancel the middle pair for equivalent engines. With unequal DIIS history
sizes (6 and 8), require both solves and the same external bounds. Identical H and M cancel both inner observations.
Reverse the inner subtraction, drop a cap and exchange its weights as controls.

PySCF scf/hf.py kernel, RHF.get_jk and grad/rhf.py GradientsBase.kernel
supply vacuum closed-shell energies and nuclear gradients. Both codes use
MINAO, DIIS, 1e−12 Ha energy change, 1e−9 gradient residual, 100 cycles
and no independent density stopping test. OpenMM CustomNonbondedForce
and Context.getState supply the two classical observations.

For the uncharged equal masks, the two-layer replay also uses the STO-3G
middle observation (`electronic[1]`) as the high model with damping 0 and 0.1.
The capped H₂ has atoms at (0, 0, 0) and (0.78, 0.26, 0.13) Å. Its energy
is −1.1057376273113817 Ha. The first gradient component is
−0.08676094356965053 Ha/Bohr. With zero low-model force, the projected
first force is 0.65 × 0.08676094356965053 × 27.211386245988 / 0.52917721092
+ 3.74529376683523 / 964.8533212331002 = 2.9038093348173555 eV/Å.
The direct relative gate applies to every component at both settings.

From the repository root run

```sh
python -B tools/openmm_oracle/pin_oniom_three.py tools/openmm_oracle/inputs/oniom_three.json --platform Reference > regressions/multiscale/oniom_three/pin.jsonl
python -B regressions/multiscale/oniom_three/compare.py
python -B regressions/multiscale/oniom/compare.py
```
