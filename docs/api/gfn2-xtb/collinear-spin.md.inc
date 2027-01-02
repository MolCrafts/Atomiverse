### Collinear spin polarization

At 0 K with nonzero \(\lambda=\)`spin_scale`, occupy the lowest \(b+u\) alpha and
\(b\) beta orbitals with unit weights. Above 0.1 K, use the Fermi weights
of each spin channel in its density. Only the sum of the two densities
enters the ordinary GFN2 terms. Following [Moradi et al., Eqs. 2–3](https://arxiv.org/abs/2405.05761),
form the shell populations from \(D=P_\alpha-P_\beta\),

\[
m_i=\sum_{\mu\in i,\nu}D_{\mu\nu} S_{\mu\nu},\quad
v_A=\lambda W_A m_A,\qquad E_{\rm spin}=\tfrac12\sum_A m_A^\top v_A .
\]

The on-site matrices \(W_A\) in Hartree couple s, p and, where present, d
shells. The contraction costs linear work in the atom count. Symmetrizing
the density derivative adds \(\pm S_{\mu\nu}(v_i+v_j)/2\) to the common
Fock matrix. Both channels reuse one overlap factorization. A pair counted
once adds \(D_{\mu\nu}(v_i+v_j)\partial S_{\mu\nu}\) to the gradient and
both occupied spectra contribute to the Pulay term. The relaxed energy
change also includes the response of the ordinary terms.

The SCC mixer includes shell magnetizations. A final diagonalization of
both channels checks the maximum residual. For molecular comparisons,
`set_convergence(2e-9)` bounds every component, while tblite 0.8.0 at
accuracy 0.0001 uses an RMS threshold of \(2\times10^{-9}\) and energy
change below \(10^{-10}\) Hartree.
