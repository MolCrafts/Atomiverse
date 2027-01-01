## gfn2-aes-fock — AES and D4 in the SCC Fock, stretched H₂O {#gfn2-aes-fock}

### Summary

AES — charge–dipole, dipole–dipole, charge–quadrupole, and dipole/quadrupole
AXC on the cumulative atomic multipoles of every atom (H included) — and the
self-consistent D4 enter the **SCC Fock** as \(\partial E/\partial P\). The SCC
energy is therefore stationary in \(P\), and the closed-form
\(\mathbf{F}=-\nabla E\) of [`gfn2-xtb-forces`](#gfn2-xtb-forces) is the exact
derivative of the energy. In every SCC iteration, multipoles \(\to\)
potential \(\{v, \mathbf{v}^\mu, \mathbf{v}^\Theta\}\) \(\to\) \(H\).
The calls and the comparison with xtb are those of
[`gfn2-xtb-forces`](#gfn2-xtb-forces).

### AES and D4 potential in the Fock

tblite `coulomb/multipole.f90` `get_potential` differentiates
\(E_{\mathrm{AES}}+E_{\mathrm{AXC}}\) w.r.t. \(\{q, \boldsymbol{\mu},
\Theta\}\) at frozen geometry / damping radii (pair kernel and AXC under
[Anisotropic electrostatics](#anisotropic-electrostatics)); the
self-consistent D4 adds \(\partial E_{\mathrm{D4}}/\partial q_A\) to the
charge channel. Per pair (and symmetrically for \(B\) with
\(\mathbf{R}\to-\mathbf{R}\), \(\mathbf{R}=\mathbf{R}_A-\mathbf{R}_B\)):

\[
\begin{aligned}
v_A
  &\mathrel{+}= g_3\,\boldsymbol{\mu}_B\!\cdot\mathbf{R}
              + g_5\,\mathbf{R}\!\cdot\Theta_B\!\cdot\mathbf{R},\\
\mathbf{v}^\mu_A
  &\mathrel{+}= -g_3\,q_B\,\mathbf{R}
              + g_5\bigl(\boldsymbol{\mu}_B\,r^2
                - 3\,\mathbf{R}\,(\boldsymbol{\mu}_B\!\cdot\mathbf{R})\bigr),\\
\mathbf{v}^\Theta_A
  &\mathrel{+}= g_5\,q_B\,\mathbf{R}\mathbf{R},
\end{aligned}
\]

and on site \(v_A \mathrel{+}= \partial E_{\mathrm{D4}}/\partial q_A\),
\(\mathbf{v}^\mu_A \mathrel{+}= 2d_A\boldsymbol{\mu}_A\),
\(\mathbf{v}^\Theta_A \mathrel{+}= \partial E_{\mathrm{AXC}}/\partial\Theta_A\).
AXC on packed \(\Theta\) uses the tblite off-diagonal scale 2 in the
energy, hence 4 in the potential (diag \(2 q^{\mathrm{kern}}\Theta_{ii}\)).

tblite `scf/potential.f90` `add_vmp_to_h1` then folds those channels into
the SCC Hamiltonian (`build_fock` in `gfn2.cpp`), for
\(\kappa\in A\) in shell \(l\), \(\nu\in B\) in shell \(l'\):

\[
\begin{aligned}
H_{\kappa\nu}
  &= H^0_{\kappa\nu}
  + \tfrac12 S_{\kappa\nu}\,(v_l+v_{l'})\\
  &\quad - \tfrac12\sum_\alpha
      \bigl[
        v^\mu_{A,\alpha}\langle\kappa|r_\alpha-R_{A,\alpha}|\nu\rangle
      + v^\mu_{B,\alpha}\langle\nu|r_\alpha-R_{B,\alpha}|\kappa\rangle
      \bigr]\\
  &\quad - \tfrac12\sum_k
      \bigl[
        v^\Theta_{A,k}\,\theta^{A}_{k,\kappa\nu}
      + v^\Theta_{B,k}\,\theta^{B}_{k,\nu\kappa}
      \bigr],
\end{aligned}
\]

with \(\theta^A\) the traceless \(R_A\)-centred quadrupole integrals and
\(v_l=\partial E/\partial\Delta n_l
=\sum_{l''}\gamma_{ll''}\Delta n_{l''}-\Gamma_l\Delta n_l^2-v_A\) (IES,
\(E^{(3)}\) in the shell charge, AES + D4 charge channel). Every atom
carries all three channels. After the generalized eigen, \(\Delta n\),
\(\boldsymbol{\mu}\) and \(\Theta\) are rebuilt from the new \(P\), mixed
together, and the loop repeats until their largest change is below
`tol`. \(H=\partial E/\partial P\), so the converged energy is
stationary in \(P\), and
\(\mathrm{d}E/\mathrm{d}R=\partial E/\partial R|_P-\operatorname{Tr}(W\,\partial S/\partial R)\).
