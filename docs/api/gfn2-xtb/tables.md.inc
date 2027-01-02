### Tables

| Piece | Atomiverse | Reference |
| ----- | ---------- | --------- |
| H/Li/B/C/N/O/F/Na/P/S/Cl/Br/I element rows (ζ, ε, Hubbard, \(d/q_{\mathrm{kernel}}\), AES radii) | `basis_data/gfn2_xtb_tables.h` | xtb `param_gfn2-xtb.txt` / tblite `gfn2.f90` |
| AES damping exponents (\(a_3=3\), \(a_5=4\)) | same header | tblite 0d molecular kernel |
| D4 damping | self-consistent D4 with GFN2 atom and hydrogen reference charges at the SCC charges + GFN2 \(s_{6,8,9},a_{1,2}\) | xtb GFN2 D4 |
| Other elements | **unsupported** (throw) | xtb is all-element |

O `qkernel` is tabulated and non-zero (\(-3.10828\times10^{-3}\) Eh); the
unit test `Gfn2XtbTables.ElementsTabulateOxygenMultipoleKernels` checks it.

Fluorine contributes seven electrons in one 2s and three 2p orbitals.
The parameters follow tblite 0.8.0 and xtb 6.8.0. The mctc-lib 0.7.0
coordination radius (0.64 Å) differs from the Hamiltonian polynomial
radius (0.60 Å). The AES damping radius is 2.4 Bohr. D4 uses the F and
HF reference charges from dftd4 4.3.1.

For Br and I the coordination radii are 1.14 Å and 1.32 Å. The
Hamiltonian polynomials use 1.17 Å and 1.36 Å, respectively. Their AES
damping radii are 4.0 and 5.0 Bohr. The Br, HBr, I and HI reference
charges come from dftd4 4.3.1.

| Path | Role |
| ---- | ---- |
| `gfn2.h` | Public `GFN2` |
| `src/cpu/semiempirical/gfn2.cpp` | SCC with AES + self-consistent D4 in the Fock (`aes_eval`, `build_fock`) + analytic \(\nabla E\) (HF+Pulay, CN', \(\Pi\), IES, rep, D4, AES kernel + multipole-integral derivatives) |
| `src/cpu/scf/dftd4.cpp` | `internal::fixed_charge_dispersion`: D4 at given charges, \(\partial E/\partial q\), fixed-\(q\) forces |
