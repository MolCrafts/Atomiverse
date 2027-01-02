## gfn2-xtb-forces — analytic nuclear forces, stretched H₂O {#gfn2-xtb-forces}

### Summary

Closed-form nuclear gradient of GFN2-xTB on the stretched water. Because AES
and the self-consistent D4 are in the SCC Fock ([`gfn2-aes-fock`](#gfn2-aes-fock)),
\(\mathbf{F}=-\nabla E\) is the exact derivative of the converged energy —
Hellmann–Feynman + Pulay on \(\partial S\), CN' and \(\Pi(R)\) chains through
\(H^0\), IES \(\partial\gamma/\partial R\), pair repulsion, fixed-charge D4,
and the AES kernel plus frozen-\(P\) \(\partial\boldsymbol{\mu}/\partial R\),
\(\partial\Theta/\partial R\) — written to `frame.span(kAtom_f*)` in eV/Å.
This is the quantity of xtb `--gfn 2 --grad`, **not** a \(6N\) re-SCC
finite-difference.

### Ionic forces

`GFN2::calc_forces(frame)` returns the forces. xtb
prints \(\nabla E\) [Eh/\(a_0\)]; Atomiverse stores \(\mathbf{F}=-\nabla E\) [eV/Å]:

\[
\mathbf{F}_A = -\frac{\partial E}{\partial\mathbf{R}_A}
=
\mathbf{F}_A^{H^{0}}
+ \mathbf{F}_A^{\mathrm{IES}}
+ \mathbf{F}_A^{\mathrm{rep}}
+ \mathbf{F}_A^{\mathrm{D4}}
+ \mathbf{F}_A^{\mathrm{AES}},
\]

with equal and opposite contributions for each molecular pair.
Both the coordination sum and its derivative use the same distinct
neighbors. For a pair at distance \(r\), the same count \(f(r)\) enters
both coordination numbers. With \(u_i=\partial E/\partial\mathrm{CN}'_i\)
from the shell levels and AES damping, the force on \(i\) from this chain is
\(-(u_i+u_j) f'(r)(\mathbf R_i-\mathbf R_j)/r\). The partner receives its
negative. D4 has its own coordination function.

| Term | Contraction (schematic) |
| ---- | ----------------------- |
| Electronic \(H^0\) + Pulay | \(2\,\mathrm{Tr}\!\bigl((P\odot H^0-W)\,\partial S/\partial R\bigr)\) plus shell-polynomial \(\partial\Pi/\partial R\); \(W=\sum_i n_i\varepsilon_i\,c_ic_i^\top\) |
| Self-energy CN' chain | \(\sum_A (\partial E_{H^0}/\partial\varepsilon_A)\,(\partial\varepsilon_A/\partial\mathrm{CN}'_A)\,(\partial\mathrm{CN}'_A/\partial R)\) |
| IES \(\gamma\) (fixed \(q\)) | \(\sum_{ij} q_i q_j\,(\partial\gamma_{ij}/\partial R)\) |
| Repulsive | \(\partial E_{\mathrm{rep}}/\partial R\) of the GFN2 \(Z_{\mathrm{eff}} e^{-\alpha r^{k_{\exp}}}/r\) pair (\(k_{\exp}=1.5\), light–light \(1.0\)) |
| D4 | Two-body + ATM D4 forces at the fixed SCC charges; the charge response is carried by the Fock |
| AES kernel + multipoles | tblite `get_multipole_gradient_0d`: explicit charge–dipole, dipole–dipole, charge–quadrupole geometry + CN'\(\to R_{\mathrm{mp}}\) damping chain, plus frozen-\(P\) \(\partial\boldsymbol{\mu}/\partial R\), \(\partial\Theta/\partial R\) through the dipole / quadrupole integrals (incl. AXC) |

Because the SCC energy is stationary in \(P\), no response term appears:
\(\mathrm{d}E/\mathrm{d}R=\partial E/\partial R|_P-\operatorname{Tr}(W\,\partial S/\partial R)\).

### Implementation

```cpp
cpu::semiempirical::GFN2 gfn2;       // charge 0
cpu::Evaluate eval;
eval.set_units("metal");             // Å, eV
eval.set_neighbor(cpu::NeighborList<>{2.0, 0.3}); // Å, including stretched H–H distance
eval.on(evaluate::Phase::evaluate).add_ref(gfn2);
eval.build();
eval.run(frame);                     // stretched geometry
// Energy: frame.meta.get(kEnergy) [eV]; forces: kAtom_fx / fy / fz [eV/Å]
```

### Validation (xtb)

The xtb values are the stretched-geometry tables under [Oracle](#oracle).

| Quantity | xtb 6.7.1 | Difference of Atomiverse |
| -------- | --------: | -----------------------: |
| \(E\) | **−5.058625058504 Eh** | \(5.5\times10^{-8}\) eV |
| \(F_{O,x}\) | **+3.869155970641 eV/Å** | \(2.6\times10^{-6}\) eV/Å |

The xtb 6.7.1 value of \(F_{H1,y}\) (−0.7986 eV/Å) has the orientation error
described under [Oracle](#oracle); Atomiverse gives −0.0083 eV/Å. The analytic
forces agree with central differences of the energy (\(h=10^{-4}\) Å) within
\(5.4\times10^{-7}\) eV/Å.

### Performance

The analytic path is one SCC + one gradient; a \(6N\) FD would need 18 energy
solves. xtb takes 0.018 s with one thread.
