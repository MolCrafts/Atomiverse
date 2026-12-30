# Unrestricted Kohn–Sham DFT (UKS)

Unrestricted Kohn–Sham DFT uses separate \(\alpha\)/\(\beta\) spatial MOs and
densities (\(n_\alpha \neq n_\beta\) for open shells) with an
exchange–correlation functional integrated on a molecular quadrature grid.
The public method is `cpu::scf::UKS{basis, n_alpha, n_beta, xc}` (settings
`set_convergence`, `set_max_iter`, `set_grid`, …) with `calc_energy(frame)` and analytic
`calc_forces(frame)`; the nuclear Hessian is the companion
`cpu::scf::Hessian<cpu::scf::UKS>{uks}.run(frame, &guess)`
(`cpu/scf/response.h`).

For linear-response excitations see [scf-tddft.md](scf-tddft.md). Atomiverse
needs a CPU build with `-DATV_BUILD_HF=ON`.

Record of the comparison with the reference program: [`regressions/scf/uks/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uks).

## M06-2X for the OH doublet

Use five alpha electrons and four beta electrons for neutral OH.
M06-2X uses both spin densities and both orbital kinetic energy
densities, with 54% exact exchange in each spin channel. The analytic
forces include the response of the molecular quadrature grid.

At grid points where one spin density is at or below $10^{-15}$ electrons/Bohr³,
M06-2X omits that spin’s semilocal exchange and same-spin correlation.
Opposite-spin correlation still uses the floored density, so its derivatives
can be nonzero even for an empty spin channel. For floored densities
with $2 n_{\min}/(n_\alpha+n_\beta) \le 2^{-52}$, the spin interpolation
holds the minority power fixed and omits the minority contribution to
the polarized reference in the opposite-spin term. This fractional cutoff
leaves same-spin correlation active above the absolute density floor.

The two π orbitals are degenerate about the bond axis. On a finite
angular grid, different orientations of the occupied beta orbital
can give slightly different stationary energies and forces. When comparing
calculations, match the orbital orientation and compare the energy and
forces from the same stationary solution. Check angular convergence
by increasing the number of Lebedev points per shell.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
bohr = np.array([[0, 0, 0], [0, 0, 1.83]])
for axis, column in zip("xyz", bohr.T, strict=True):
    atoms.insert(axis, column / 1.8897261245650618)
atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
frame["atoms"] = atoms

method = atv.scf.UKS("def2-SVP", 5, 4, xc="M06-2X", tol=1e-11, max_iter=200)
method.set_grid("Fine")
method.set_init_guess("minao")
method.set_damping(0.0)
method.set_diis(8)
method.set_convergence(1e-11, residual=1e-8)
forces = method.calc_forces(frame)
print(method.energy(), forces)  # Ha and eV/Å
```

For energy alone, read `method.calc_energy(frame).energy_ha`. To check
angular convergence, use `method.set_grid(100, 770)` before the solve
for an unpruned grid of 100 radial shells and 770 Lebedev points per
shell on every atom. M06-2X requires molecular RKS or UKS. ROKS and
periodic grids lack the required kinetic density path.
See the [DFT roadmap](../../roadmap/dft.md) for backend coverage.

## Vertical excitation with frozen IMOM

Choose an occupied orbital and a virtual orbital by their zero-based
indices in the same ground-state spin channel. The keyword `spin`
accepts `"alpha"` (default) or `"beta"`. IMOM requires at least one
occupied alpha orbital even when you promote a beta electron. For a
one-electron system, assign the electron to alpha and use the default.

This water cation has five alpha electrons and four beta electrons.
Orbital 4 is available for the beta promotion below, but already occupied
in the alpha channel.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
xyz = np.array([[0.05, 0.02, 0.11], [0.03, 0.80, -0.47], [-0.06, -0.72, -0.51]])  # Å
for axis, name in enumerate("xyz"):
    atoms.insert(name, xyz[:, axis].copy())
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
frame["atoms"] = atoms
method = atv.scf.UKS("STO-3G", 5, 4, "LSDA", charge=1, tol=1e-11, max_iter=200)
method.set_grid("Fine")
method.set_init_guess("minao")
method.set_damping(0.0)
method.set_diis(8)
method.set_convergence(method.tol, residual=1e-8)
result = method.delta_scf(frame, from_mo=3, to_mo=4, spin="beta")
print(result.e_ground, result.e_excited)  # Hartree
print(result.delta_e_ev, frame.meta["energy"])  # gap and excited energy in eV
print(method.occupations_alpha, method.occupations_beta)
```

The vertical gap is about 2.287 eV. Each call starts a fresh ground-state
calculation at the supplied geometry. The initial maximum overlap method
(IMOM, Barca, Gilbert and Gill, 2018) freezes both occupied reference
spaces after the promotion. Both spin densities relax. At each iteration
each spin occupies the orbitals with the largest squared projections onto
its reference. Final MO indices can change as levels reorder.

Inspect `result.particle_character` and `result.hole_character` for the
projections of the original particle and hole onto the final occupied
space of the selected spin. Spin flips and VV10 are unsupported.
The method rejects nonconvergence, a nonpositive gap or a
particle projection no larger than the hole projection. These checks
cannot uniquely identify a state in a degenerate manifold. The excited
determinant can mix spin states. Use `method.spin_square()` to check it.

## Semilocal optB88 for triplet oxygen

`OptB88VdW` selects optB88 exchange and original PW92 local correlation
(LibXC 139 and 12). The molecular energy excludes nonlocal vdW-DF
correlation, dispersion corrections and exact exchange. `Fine`, the
default, is the level-3 grid.

Both the energy and orbital-gradient criteria must pass for convergence.

```python
import molpy
import numpy as np
from atomiverse.scf import UKS

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2075]])  # Å
for axis, name in enumerate("xyz"):
    atoms.insert(name, xyz[:, axis].copy())
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
frame["atoms"] = atoms
method = UKS(basis="STO-3G", xc="OptB88VdW", n_alpha=9, n_beta=7, tol=1e-12, max_iter=200)
method.set_grid("Fine")
method.set_init_guess("minao")
method.set_damping(0.0)
method.set_diis(8, start=1)
method.set_convergence(method.tol, residual=1e-8)
forces = method.calc_forces(frame)
print(method.energy(), forces)  # Hartree and eV/Å
```

For energy alone, call `method.calc_energy(frame)` and read `method.energy()`.

## uks-hessian-o2-sto3g — UKS nuclear Hessian, O₂ / LSDA / STO-3G {#uks-hessian-o2-sto3g}

### Cartesian Hessian in Python

Triplet oxygen has nine alpha and seven beta electrons. The following
call returns the full 6 × 6 energy Hessian in eV/Å² from one SCF.
A tight residual tolerance helps resolve weak transverse curvatures.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2075]])
for axis, name in enumerate("xyz"):
    atoms.insert(name, xyz[:, axis].copy())
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
frame["atoms"] = atoms

ks = atv.scf.UKS("STO-3G", 9, 7, "LSDA", tol=1e-12, max_iter=200)
ks.set_grid("Fine")
ks.set_init_guess("minao")
ks.set_convergence(ks.tol, residual=1e-8)
ks.set_level_shift(0.2)  # Hartree
response = atv.scf.Hessian(ks)
assert response.grid_response is True
h = response.run(frame)
print(ks.energy(), h.shape, h[2, 5])
```

The element `h[2, 5]` couples the two z coordinates. The returned array owns
its data. The call updates the frame energy and preserves coordinates and
force columns. Check the electronic state before interpreting the result.
With this MINAO guess the energy should be near −147.193806 Hartree.
The level shift affects convergence only. The response uses the unshifted
physical orbital energies.

### Moving-grid derivatives

For built-in LSDA (Slater exchange and VWN5 correlation), use direct
Coulomb integrals, Cartesian all-electron basis functions and a stationary
integer-occupation reference in field-free vacuum. The analytic calculation
excludes embedding, dispersion, relativistic corrections and added exact
exchange. Other supported UKS cases, including ECPs and hybrids, use
central differences of analytic forces at ±0.0001 Bohr, initialized from
the converged spin densities. Density fitting, solvent, MOM and VV10 are
unsupported. An SCF or response failure raises an exception.

Let \(Q=\phi\phi^T\), \(\rho_s=P_s:Q\) and \(e=\rho\epsilon_{xc}\).
Write \(v=\partial e/\partial\rho_s\) and \(f\) for the two-spin Hessian of
\(e\). For nuclear coordinates \(x,y\), the explicit contribution per point is

\[
 w_{xy}e+w_x v^T\rho_y+w_y v^T\rho_x+
 w(v^T\rho_{xy}+\rho_x^T f\rho_y).
\]

The point follows its parent atom, so a basis function on that atom has
zero explicit derivative there. Differentiating the normalized Becke
products includes both the parent motion and changes in cell boundaries.
The skeleton Fock derivative includes
\((w_x v_s+w(f\rho_x)_s)Q+w v_s Q_x\).

For a fixed quadrature, use
`fixed = atv.scf.Hessian(ks, grid_response=False).run(frame)` with the
analytic UKS LSDA reference above. In C++ use
`Hessian<UKS>{ks, false}.run(frame)`. Read the constructor setting through
the read-only Python property `response.grid_response` or the C++ getter
`response.grid_response()`. A fixed grid holds the points and weights
at the reference geometry, so \(w_x=w_{xy}=0\) and only the basis centers
move in \(Q_x\) and \(Q_{xy}\). The orbital response still relaxes both
spins. A rigid translation can then change the numerical energy. Use the
default moving grid for comparison with derivatives of `calc_forces`.
A fixed grid is unavailable on the finite-difference path.

For trial spin densities \(D\), the coupled response uses

\[
 G_s[D]=J[D_\alpha+D_\beta]+\sum_g w_g Q_g
 \sum_t f_{st,g}(Q_g:D_t).
\]

The overlap change supplies \(M_s=-P_s S_x P_s\). Projecting the skeleton
Fock derivative plus \(G[M]\) and the orbital-energy overlap term into
virtual–occupied space gives \(B_x\). Solving the orbital-gap plus induced
potential equations for \(U_x\) adds \(2B_x^T U_y\) to the metric and
fixed-density terms. The dense solve budgets 24 bytes per matrix element
for the matrix and factorization workspace, up to 5% of the memory set
by `ks.set_max_memory_mb(mb)`. With an occupied–virtual gap below 0.001
Hartree, the solver requires this dense workspace and reports the required
bytes if it exceeds the budget. Otherwise, large spaces and low budgets
use batched matrix-free response. For example, `ks.set_max_memory_mb(0)`
selects this route for the triplet oxygen example above.
The result is checked for finite entries and symmetry before averaging
the two triangles. Use `atv.vibration.Hessian().run_from_cartesian(frame, h)`
for a separate mass-weighted analysis with atomic masses on the frame.

### Validation

For OH and triplet O₂, the reference differentiates PySCF 2.15.1 UKS
gradients with `grid_response=True` at ±0.001 Bohr, using the same
Cartesian STO-3G basis and level-3 quadrature. The absolute tolerance
is \(2\times10^{-5}\) Ha/Bohr² for every element. Halving the step changed
the reference by less than \(6\times10^{-7}\) Ha/Bohr². The fixed-grid
analytic reference omits the moving-weight and point derivatives.

### References

- A. D. Becke, *J. Chem. Phys.* **88**, 2547 (1988).
- J. A. Pople et al., *Int. J. Quantum Chem. Symp.* **13**, 225 (1979).
- B. G. Johnson et al., *Chem. Phys. Lett.* **220**, 377 (1994).
