## gfn2-quadrupole-aes — quadrupole AES energy, near-eq H₂O {#gfn2-quadrupole-aes}

### Summary

GFN2 total energy of near-eq water, which includes the charge–quadrupole AES
\(E_{q\Theta}\) and the quadrupole AXC terms.

### Implementation

```cpp
cpu::semiempirical::GFN2 gfn2;
gfn2.set_convergence(1e-8);
gfn2.calc_energy(frame);                     // near-eq geometry

const double E_eV = frame.meta.get(kEnergy);
const double xtb_eV = -5.070383095219 * units::kHartreeInEv;
```

### Validation (vs xtb)

xtb 6.7.1 (`xtb mol.xyz --gfn 2 --chrg 0 --uhf 0`) gives
**−5.070383095219 Eh**; the terms are listed under [Oracle](#oracle).
Atomiverse differs by \(7.3\times10^{-8}\) eV. xtb takes 0.155 s with one
thread, of which the SCC takes 0.115 s.
