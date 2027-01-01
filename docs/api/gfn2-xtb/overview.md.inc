GFN2-xTB (Bannwarth, Ehlert, Grimme, *J. Chem. Theory Comput.* **15**, 1652
(2019)) is the third-generation extended tight-binding Hamiltonian. Beyond
the isotropic shell-resolved SCC of GFN1 it carries anisotropic electrostatics
(AES): cumulative atomic dipoles **and** traceless quadrupoles interact
through a damped multipole kernel, with on-site anisotropic XC (AXC) kernels
\(d_{\mathrm{kernel}}\) and \(q_{\mathrm{kernel}}\), plus a self-consistent D4
dispersion. AES and D4 enter the SCC Fock as \(\partial E/\partial P\), so the
converged energy is stationary in \(P\) and the closed-form gradient is its
exact derivative. GFN-xTB is **not** DFTB3: the Hamiltonian and the tables
differ.
