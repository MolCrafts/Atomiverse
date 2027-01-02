## Common setup

**SK sets.** `DftbSkSet::MioSketch` is DFTB.org **mio-1-1** H/C/N/O — onsite
energies, Hubbard \(U\), the full two-centre SK grids and the spline
repulsive for every ordered pair, transcribed from the released `.skf`
(`basis_data/dftb_mio_sk_tables.h`). Despite the name, no pair is a sketch.
Python calls it `DftbSkSet.mio`.
`DftbSkSet::ThreeOb` is DFTB.org **3ob-3-1** organic CHNO
(`basis_data/dftb_3ob_tables.h`), `DftbSkSet.threeob` in Python. There is no runtime `.skf` parser; tables
store length in Bohr and energy in Ha, converted at the use site. Elements
outside H/C/N/O throw.

**Boundary.** `boundary = DftbBoundary::cluster` is an isolated molecule
(DFTB+ `C` geometry: no lattice images in \(H^0\), \(S\), \(\gamma\) or the
repulsive); `lattice` (the default) image-sums \(H^0\)/\(S\)/repulsive inside
the SK cutoff and Ewald-sums \(\gamma\) (DFTB+ `S`/`F` geometry). Every
molecular section below sets `cluster` explicitly; a large box is not a
substitute.

**SCC and energy.** Anderson charge mixing (`mix_beta`, default 0.3) until
\(\max|\Delta q|\) (and \(|\Delta m|\) when open shell) is below `tol`;
exhausting `max_iter` throws. The total energy is assembled as
\(E = \mathrm{Tr}(\rho H^0) + E^{(2)} (+ E_{\mathrm{spin}}) + E_{\mathrm{rep}}\),
which equals the band-sum form
\(\sum_i n_i\varepsilon_i - \tfrac12\sum_{AB}\Delta q_A\gamma_{AB}\Delta q_B + E_{\mathrm{rep}}\)
once the SCC shift is double-count subtracted.

**Analytic forces and stress.** Closed form at the converged SCC density —
Hellmann–Feynman on \(\partial H^0\), Pulay energy-weighted density on
\(\partial S\) plus the SCC (and spin) shift on \(\partial S\), the
fixed-\(\Delta q\) \(\gamma\) gradient, and the repulsive derivative — in one
walk over the bonds (`add_pair_gradient` in
`src/cpu/semiempirical/dftb2_pairs.h`) that also gives the strain derivative.
Every further interaction (spin, field, solvent, on-site, long-range exchange) is
one term in its own header `dftb2_term_<name>.h` with its potential, energy and
gradient. The charge loop (`dftb2_scf.cpp`) does not name the parameter set. A
converged SCC-DFTB2 density is stationary, so no coupled-perturbed term is
needed and analytic vs re-SCC central FD is exact up to truncation. This is
the DFTB+ force-module boundary (Hourahine et al., *J. Chem. Phys.* **152**,
124101 (2020)).

**Units.** Public surface eV, Å, eV/Å, eV/Å³, Mulliken populations in e.
Masses (H 1.008, C 12.011, O 15.999) are Frame columns only, not in the
Hamiltonian.
1 Ha = 27.211386245988 eV (`kHartreeInEv`, DFTB+ printout / CODATA);
1 Ha/Bohr = 51.42206747467393 eV/Å.

**Build.** Set `ATV_BUILD_SEMIEMPIRICAL`, and `ATV_BUILD_EVALUATE` to mount the
method on `cpu::Evaluate`.

**Reference program.** Every DFTB number on this page comes from **DFTB+** (24.1
unless stated). Where no DFTB+ number exists for a geometry, the check compares
the analytic result with re-SCC finite differences of the same energy, and the
oracle line says `literature`.
