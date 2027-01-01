## Method

**GFN2-xTB energy** (Bannwarth et al., *J. Chem. Theory Comput.* **15**, 1652
(2019), DOI 10.1021/acs.jctc.8b01176) — molecular SCC at zero spin scale:

\[
E = \operatorname{Tr}(P H^{0})
  + E_{\mathrm{IES}}
  + E^{(3)}
  + E_{\mathrm{rep}}
  + E_{\mathrm{D4}}
  + E_{\mathrm{AES}} + E_{\mathrm{field}}.
\]

| Term | Role |
| ---- | ---- |
| \(\operatorname{Tr}(P H^{0})\) | Occupied density on the extended-Hückel \(H^0\) (CN'-shifted self-energies, distance polynomial \(\Pi(R)\)); \(S\) from STO-\(n\)G |
| \(E_{\mathrm{IES}}\) | Shell-resolved (DFTB2-style) isotropic electrostatics, \(\gamma_{AB}\) with \(g_{\exp}=2\) |
| \(E^{(3)}\) | On-site cubic \(\frac13\sum_l \Gamma_l q_l^3\) in the shell charge \(q_l\) |
| \(E_{\mathrm{rep}}\) | Screened \(Z_{\mathrm{eff}}\) pair repulsion |
| \(E_{\mathrm{field}}\) | [Uniform field](#static-electric-field) coupled to charges and dipoles, zero by default |
| \(E_{\mathrm{D4}}\) | Self-consistent Grimme D4 (\(C_6\) scaled by the SCC Mulliken charges) — **Fock potential** \(\partial E/\partial q\); GFN2 damping \(s_6=1\), \(s_8=2.7\), \(a_1=0.52\), \(a_2=5\), \(s_9=5\) |
| \(E_{\mathrm{AES}}\) | Anisotropic electrostatics (charge–dipole \(f_3\), charge–quadrupole and dipole–dipole \(f_5\)) + dipole/quadrupole AXC on the cumulative multipoles of every atom (H included) — **Fock potential** |

Parameter path: static tables → double-exponential CN' (\(k_a=10\),
\(k_b=20\), 2 Bohr shift, \(4/3\)-scaled Pyykkö radii) → \(H^0\) with
\(\Pi(R)=\prod\bigl(1+k\,(R/(R_A+R_B))^{1/2}\bigr)\) (\(\Pi\) radius
O = 0.64 Å) and \(S\) → generalized eigen → Mulliken shell \(q\) and
cumulative multipoles \(\boldsymbol{\mu}, \Theta\) → SCC mix of the IES,
\(E^{(3)}\), AES and D4 potentials → band + IES + \(E^{(3)}\) + repulsion +
D4 + AES. The tables are in `basis_data/gfn2_xtb_tables.h`. Unsupported
\(Z\) throws.

\(H^{0}\) is the CN-shifted STO-\(n\)G valence Hamiltonian (tblite
`get_hamiltonian` scales \(k_{s}=1.85\), \(k_{p}=2.23\),
\(w_{\mathrm{exp}}=0.5\)). At 0 K the molecular charge is subtracted
from the reference valence population to obtain \(N\). For multiplicity
\(M=2S+1\), set \(u=M-1\) and \(b=(N-u)/2\). At zero spin scale, in order of increasing
energy, the first \(b\) spatial orbitals have weight 2, the next \(u\)
have weight 1 and the rest have weight 0. Both spins share one Hamiltonian.
These weights \(f_i\) enter both \(P=\sum_i f_i c_i c_i^\top\) and the Pulay
term through \(W=\sum_i f_i \varepsilon_i c_i c_i^\top\).
