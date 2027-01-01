## dftb2-periodic-forces — Γ-PBC SCC-DFTB2 analytic forces — off-eq 1-D C chain {#dftb2-periodic-forces}

### Method

Closed-form nuclear forces for Γ-point periodic SCC-DFTB2 under the **same
lattice-image walk** used for the energy (\(H^0\), \(S\), \(\gamma\),
repulsive), so \(F=-\nabla E\) of the lattice-summed energy rather than a
min-image contraction. Matrices walk lattice translations with \(|\mathbf{T}|\)
up to the maximum pair cutoff (element `r_cut`; `enumerate_lattice` /
`lattice_images_for`):

\[
H^0_{\mu\nu} = \sum_{\mathbf{T}} H^{0,\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big),
\quad
S_{\mu\nu} = \sum_{\mathbf{T}} S^{\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big).
\]

The force terms are those of [`dftb2-analytic-forces`](#dftb2-analytic-forces),
accumulated over every lattice image of \(B\) within \(r_\mathrm{cut}\) (with
the symmetric \(A\leftarrow B+\mathbf{T}\) bookkeeping, matching the energy). Self-images (\(A=A+\mathbf{T}\),
\(\mathbf{T}\ne\mathbf{0}\)) carry **zero** nuclear force (\(|\mathbf{T}|\) is
geometry-independent) but enter the virial.

### Recorded check

Two C atoms at (0, 0, 0) and (1.20, 0, 0) Å, orthorhombic \(L_x=2.8\),
\(L_y=L_z=12.0\) Å, so left/right image contacts sit at 1.20 Å and 1.60 Å
(plus farther shells inside \(r_\mathrm{cut}\approx 4.5\) Å) and
\(F_x\neq 0\); `calc_forces(frame)`, `tol = 1e-10`, `max_iter = 50`,
no dispersion.

| Quantity | Expected | Tol | Notes |
| -------- | -------: | --- | ----- |
| \(\|\sum_i F_{i,d}\|\) [eV/Å] | 0 | \(10^{-6}\) | each Cartesian |
| \(F_{0,x}\), \(F_{1,x}\) vs re-SCC FD [eV/Å] | identity | **\(1\times 10^{-5}\)** | \(h=10^{-4}\) Å, lattice-summed \(E\) |
| \(\lvert E_{\mathrm{PBC}}-E_{\mathrm{mol}}\rvert\) [eV] | \(> 0.05\) | — | the same dimer in a 20 Å cubic box |

The equilibrium \(r=1.4\) chain of [dftb2-periodic-gamma](#dftb2-periodic-gamma)
has vanishing force by symmetry and is not used.
