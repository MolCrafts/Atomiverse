### Method

Restricted closed-shell SCC-DFTB2 with a Monkhorst–Pack k-mesh beyond Γ
(`set_k_points`; requires `boundary = lattice`). With k-point
weights \(w_k\) (\(\sum_k w_k = 1\)), complex Bloch matrices \(H^{0k}\),
\(S^k\) and density \(P^k\),

\[
E = \sum_k w_k\,\mathrm{Re}\,\mathrm{Tr}\bigl(P^k H^{0k}\bigr)
  + E^{(2)}[\{\Delta q\}] + E_{\mathrm{rep}},
\qquad
E^{(2)} = \tfrac12\sum_{AB}\Delta q_A\,\gamma_{AB}\,\Delta q_B,
\]

with \(\Delta q_A\) the **k-weighted** Mulliken fluctuation; the SCC shift
\(\varepsilon_A = \sum_B \gamma_{AB}\,\Delta q_B\) is real, k-independent, and
added onsite at every \(\mathbf{k}\). For fractional wavevector
\(\boldsymbol{\kappa}\) and \(\mathbf{T}=n_0\mathbf{a}_1+n_1\mathbf{a}_2+n_2\mathbf{a}_3\),

\[
H^{0k}_{\mu\nu}
  = \sum_{\mathbf{T}} e^{2\pi i\,\boldsymbol{\kappa}\cdot\mathbf{n}}\,
    H^{0,\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big),
\quad
S^{k}_{\mu\nu}
  = \sum_{\mathbf{T}} e^{2\pi i\,\boldsymbol{\kappa}\cdot\mathbf{n}}\,
    S^{\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big),
\]

with the Γ-path shell enumeration (`fill_sk_block_phased`). Mesh (CP2K / DFTB+ convention, `MonkhorstPack{.mesh = {N_0, N_1, N_2}}`,
sampled by `cpu::electronic::sample_kpoints`):
\(\kappa_d = (2r - N_d - 1)/(2 N_d)\), \(r = 1,\ldots,N_d\), uniform weight
\(1/(N_0 N_1 N_2)\) before folding. `gamma_centered = true` shifts every axis with an even
\(N_d\) by \(1/(2 N_d)\), so that the mesh contains Γ. `time_reversal = true` (default) folds
\(\pm\mathbf{k}\) pairs with doubled weight — exact for real-Hamiltonian
closed-shell densities. The default mesh `{1,1,1}` keeps the real Γ solver.
For this example Γ carries weight 1/3 and the folded pair at ±1/3
carries 2/3. The DFTB+ 26.1 reference uses all three points explicitly.
Multi-k mio also accepts collinear spin with spin constants.
[Periodic 3ob](#periodic-3ob) requires a neutral closed shell.
At positive temperature, \(P^k=C^k\operatorname{diag}(n_{ki})C^{k\dagger}\)
uses unweighted occupations between 0 and 2 electrons. At Γ and on a mesh,
the solver measures energies and the common chemical potential relative
to the last occupied level at 0 K, in units of \(k_B T\). This preserves
the electron count when nearly degenerate bands share electrons at low
temperature. The energy above
is the internal energy. Subtract the electronic entropy term to obtain the
[Mermin free energy](#electronic-temperature). Atomic equal-filling +U uses
the weighted populations at 0 K.
