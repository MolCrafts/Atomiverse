### Anisotropic electrostatics {#anisotropic-electrostatics}

Moments are cumulative atomic multipoles of \(P\) on **every** atom (H
included), with the operator centred on the bra atom \(A\) of \(\kappa\):

\[
q_A = -\sum_{l\in A}\Delta n_l,
\qquad
\mu_{A,\alpha}
  = -\sum_{\kappa\in A}\sum_{\nu} P_{\kappa\nu}
    \langle\kappa|r_\alpha-R_{A,\alpha}|\nu\rangle,
\]

\[
\Theta_{A,\alpha\beta}
  = -\sum_{\kappa\in A}\sum_{\nu} P_{\kappa\nu}
    \bigl\langle\kappa\bigr|
      \tfrac32(r-R_A)_\alpha(r-R_A)_\beta
      -\tfrac12\delta_{\alpha\beta}\lvert r-R_A\rvert^2
    \bigl|\nu\bigr\rangle,
\]

with \(\Delta n_l=\mathrm{pop}_l-n^0_l\) the Mulliken shell population minus
its reference occupation. The \(R_A\)-centred integrals come from origin-0
\(S\), \(D^\alpha\), \(Q_{\alpha\beta}\): \(D^\alpha-R_{A,\alpha}S\) and the
Cartesian origin shift
\(q^{\mathrm{shift}}_{\alpha\beta}
 = Q_{\alpha\beta}-R_{\alpha}D_{\beta}-R_{\beta}D_{\alpha}+R_{\alpha}R_{\beta}S\),
mapped to the **traceless** \(3/2\) form
\(\tfrac32 q^{\mathrm{shift}}_{\alpha\beta}
 -\tfrac12\delta_{\alpha\beta}\operatorname{Tr}q^{\mathrm{shift}}\)
(tblite packed \((xx,xy,yy,xz,yz,zz)\)).

Pair damping uses a CN'-dependent AES radius (tblite `damped_multipole` 0d):

\[
R_{A}
  = R_{\mathrm{mp},A}
  + \frac{R_{\max}-R_{\mathrm{mp},A}}
        {1+\exp\bigl(-k_{\mathrm{aes}}(\mathrm{CN}_{A}
          -\mathrm{CN}_{\mathrm{mp},A}-\mathrm{shift})\bigr)},
\]

with \(k_{\mathrm{aes}}=4\), \(\mathrm{shift}=1.2\), \(R_{\max}=5\) Bohr, and
the same double-exponential CN' as \(H^0\). For pair \(AB\) with
\(r=\lvert\mathbf{r}\rvert\), \(\mathbf{r}=\mathbf{R}_{A}-\mathbf{R}_{B}\),
\(R_{\mathrm{avg}}=(R_{A}+R_{B})/2\),

\[
f_{n}(r)
  = \bigl(1+6(R_{\mathrm{avg}}/r)^{a_n}\bigr)^{-1},
\qquad a_3=3,\; a_5=4,
\qquad g_n=f_n/r^n.
\]

The energy assembled by `GFN2` (tblite `get_energy` / `amat_sq` /
`amat_sd`) is, for every pair \(A\neq B\),

\[
\begin{aligned}
E_{q\mu}
  &= g_{3}\,(q_{A}\boldsymbol{\mu}_{B}-q_{B}\boldsymbol{\mu}_{A})\!\cdot\mathbf{r},\\
E_{\mu\mu}
  &= g_{5}\bigl(
        (\boldsymbol{\mu}_{A}\!\cdot\boldsymbol{\mu}_{B})\,r^{2}
      - 3(\boldsymbol{\mu}_{A}\!\cdot\mathbf{r})(\boldsymbol{\mu}_{B}\!\cdot\mathbf{r})
      \bigr),\\
E_{q\Theta}
  &= g_{5}\bigl(
        q_{A}\,\mathbf{r}\!\cdot\Theta_{B}\!\cdot\mathbf{r}
      + q_{B}\,\mathbf{r}\!\cdot\Theta_{A}\!\cdot\mathbf{r}
      \bigr).
\end{aligned}
\]

\(\Theta\) is already the traceless \(3/2\) form, so no extra factor enters;
charge–quadrupole is even in \(\mathbf{r}\). On-site AXC (off-diagonal packed
quadrupole scaled by 2, tblite):

\[
E_{\mathrm{AXC}}
  = \sum_{A}
    \Bigl(
      d_{A}\lvert\boldsymbol{\mu}_{A}\rvert^{2}
    + q_{A}\bigl(
        \Theta_{xx}^{2}+2\Theta_{xy}^{2}+\Theta_{yy}^{2}
        +2\Theta_{xz}^{2}+2\Theta_{yz}^{2}+\Theta_{zz}^{2}
      \bigr)
    \Bigr).
\]

Dipole–quadrupole and quadrupole–quadrupole pair ranks are not GFN2 terms and
are not assembled.
