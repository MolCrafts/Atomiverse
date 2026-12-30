# Periodic Hartree–Fock

For a truncated real-space lattice at Γ, use `cpu::scf::RHF{basis}` with
`set_periodic(true)`. For a Monkhorst–Pack mesh, use `KRHF` or `KUHF`.
See the [HF roadmap](../../roadmap/hartree-fock.md) for backend coverage.
The standalone example [`scf/periodic-hf/kuhf.cpp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/periodic-hf/kuhf.cpp) exercises
both energy overloads.

## periodic-kpoint-hf — Periodic k-point Hartree–Fock {#periodic-kpoint-hf}

Restricted and unrestricted Hartree–Fock with a Monkhorst–Pack mesh on
a three-dimensional periodic cell. The Coulomb and exchange matrices use
FFT density fitting (discrete Fourier transform of the AO
products, Coulomb kernel `4π/G²`, Ewald probe charge on the exchange
`G = 0` term). The nuclear repulsion is the Ewald sum.

### Call

`KRHF` and `KUHF` are `Driver<scf::Phase>` presets, the same shape as
`cpu::md::MD`. The constructor binds stages `fock`, `mix`, `diagonalize`,
`density`, and `check`. Mix is the identity (no DIIS). The absolute energy
change is published on `ConvergenceMetrics`; a Criterion judges it and
`Driver::converged()` is that verdict. The method does not assign
convergence. Basis, charge, `tol`, and `max_iter` are constructor
arguments. `set_k_points` chooses the mesh; without it the solve samples Γ
alone. `KUHF` also takes mesh-total `n_alpha` and `n_beta`
(`KUHF.nelec`; spin is not scaled by the number of k-points). Its fock
stage builds `J = Ja+Jb` and `vhf = J−K` per spin (`KUHF.get_veff`);
occupation fill is 1 (`get_occ`).

Supply a periodic Frame with positions [Å] and species in `kAtom_atomic_number`.
`calc_energy(Frame&)` overwrites `kEnergy` and `kEnergyElectronic` [eV].
`calc_energy(const Frame&)` writes nothing. `energy()` is the total in Hartree,
nuclear repulsion included. `iterations()` is the count of that run.
With integer occupations, `calc_forces(frame)` solves the SCF and returns
an independent `(n_atoms, 3)` array in eV/Å. The C++ `GradientResult` also
carries the total cell energy in eV. Both methods write the total energy to
`energy` and `energy_electronic` and the forces to `fx`, `fy`, `fz` in the
Frame's unit style. Mounted evaluators add their contributions when the
parent requests forces. An energy-only call preserves the force columns.

Use all-electron s and Cartesian p functions. Higher angular momenta are
unsupported. A positive restricted Fermi width disables forces and stress because
the stationary derivative at fixed temperature is that of the free energy.
The zero-width criterion requires both the energy change below `tol` (Ha)
and the norm of the occupied–virtual orbital gradient below 1e-8.

```python
import atomiverse as atv
import molpy
import numpy as np

bohr = 1 / 1.8897261245650618  # Å
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(4 * bohr)
atoms = molpy.Block()
xyz = np.array([[0.13, 0.28, 0.31], [0.42, 0.51, 1.66]]) * bohr
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, column.copy())
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
frame["atoms"] = atoms

mesh = atv.scf.MonkhorstPack((2, 1, 1), time_reversal=False)
for method in (atv.scf.KRHF("STO-3G", tol=1e-11), atv.scf.KUHF("STO-3G", 2, 2, tol=1e-11)):
    method.set_k_points(mesh)
    method.set_fft_mesh((31, 31, 31))
    print(method.calc_forces(frame))
    print(method.calc_stress(frame))  # xx, yy, zz, xy, xz, yz in eV/Å³
```

`set_fft_mesh` fixes three positive odd dimensions. Omit it to estimate
them from the Gaussian exponents. Tight all-electron cores may need very
fine meshes. Check convergence by refining the mesh and inspecting the
raw sum of forces. A finite grid can break translation symmetry.

Exchange stores one FFT grid per ordered pair of k points. Both setters
require $N_k^2 N_{\mathrm{FFT}} \le 2^{31}-1$, where each count is the
product of the three mesh dimensions. With automatic quadrature,
`set_k_points` checks $N_k^2$ alone. Setup checks the estimated grid and
the basis size once the Frame is available.

Changing either mesh clears the convergence flag, energy, iteration count
and any restricted occupations. If a setter rejects a mesh, it raises
`ValueError` and leaves both meshes and the last solve intact.

The mesh is the `MonkhorstPack` of the other periodic methods. An axis with an
even number of points avoids Γ unless `gamma_centered` is set. The exchange sums
over every pair of k points, so `time_reversal` must be `false`; a folded mesh is
refused. A list of points is not accepted either: the Ewald correction of the
exchange is that of the cell repeated by a uniform mesh.

The default mesh `{1, 1, 1}` is the single Γ point of this kernel (not the
truncated real-space lattice of `RHF::set_periodic(true)`).

### Fixed-cell gradient

At fixed lattice, mesh and absolute k points the stationary overlap
constraint contributes $-\mathrm{Tr}(W S')$ with $W = D F D/f$ per spin
and k point. The filling $f$ is two for restricted and one for unrestricted
orbitals. Both $D$ and $F$ come from the accepted energy trace.
The kinetic and overlap derivatives sum translated shell pairs with their
Bloch phases. The explicit ionic derivative contracts the Fourier density
with $i\mathbf G Z_A e^{-i\mathbf G\cdot R_A}4\pi/G^2$ at nonzero $G$.
The nuclear Ewald derivative enters once per cell.

The Coulomb and exchange maps are self-adjoint under the full mesh trace.
This cancels the half in the two-electron energy. Contracting one differentiated
AO leg and taking twice the real part includes its conjugate. A final exchange
pass reuses the ordinary pair potential for all three directions, retaining
the zero-mode exchange correction. For $M$ grid points, $K$ k points and
$n$ orbitals the solver can cache the Gram matrix of Coulomb-weighted Fourier
products. If the Ewald weight is negative, its zero mode enters separately
as a signed outer product. This costs $O(K^2 n^4)$ storage and contractions per iteration.
It streams pair potentials instead when the cache and temporary panel would
exceed 512 MiB.

For negative Madelung correction $M_{\rm Mad}$ at integer filling,
the exchange term raises occupied levels and can reverse the orbital
ordering between steps. The orbital update applies a Saunders–Hillier
level shift $-M_{\rm Mad}$ to virtual levels in the previous orthonormal
orbital basis. This diagonal addition costs $O(Kn)$ and leaves the
occupied–virtual residual unchanged. Energy and forces use the full
unshifted Fock matrix.

### Cell stress

For integer occupations, `calc_stress(frame)` solves the full mesh and returns
the mechanical stress $-\partial E/(\Omega\,\partial\epsilon)$ in Frame
pressure units (eV/Å³ for `electronic`, bar for `metal`). Positive normal
stress denotes compression. The six entries are xx, yy, zz, xy, xz and yz,
with physical shear. The call overwrites `energy`, `energy_electronic` and
the extensive `stress` in Frame energy units. Positions, box and forces
are preserved. An unconverged solve raises an exception before publication.

The derivative keeps fractional positions, reduced k points and integer
FFT dimensions fixed. Use `set_fft_mesh` for energy comparisons between
strained cells so that the automatic grid estimate cannot change the
quadrature. Check mesh convergence separately.

With lattice columns $H$, the deformation $H'=(I+\epsilon)H$ leaves
Bloch and ionic structure phases fixed. The ordered kinetic and overlap
trace uses the displacement between each pair of translated centers before
summing the images. At each moving grid point the basis contribution is
$\nabla\phi(u)\cdot\epsilon u$ for displacement $u$ from the translated
center. Each wrapped reciprocal vector $Q$ contributes
$\delta v=2v Q^T\epsilon Q/|Q|^2$ for $v=4\pi/|Q|^2$. Exchange at zero
uses the derivative of $K\Omega M_{\rm Mad}$, including the signed Ewald
probe and its neutralizing background. The ion and probe sums include
$\delta\log\eta=-\mathrm{tr}(\epsilon)/6$.

For each ordered pair of occupied orbitals within a spin, one forward
transform supplies all six kernel derivatives. One inverse transform
returns the pair potential for the orbital derivative. Projecting this
derivative back to the basis combines all occupied pairs before evaluating
the six moving-grid moments. The extra work is two transforms per pair,
with pair buffers shared across successive pairs on each thread.

### Finite-temperature restricted filling

Pass the Fermi width `sigma_ha = kBT` in Hartree as the last argument.
The default width of zero retains the integer filling.

```cpp
using namespace ATV;
cpu::Frame frame(2);
const double bohr = units::kBohrInAngstrom;
frame.box = cpu::Box::orthorhombic(4 * bohr, 4 * bohr, 4 * bohr);
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_atomic_number)[i] = 1;
    frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 0;
    frame.span(kAtom_z)[i] = i * 1.4 * bohr;
}
cpu::scf::KRHF warm{cpu::scf::BasisSet::STO3G, 0, 1e-12, 40, 0.10};
warm.set_k_points({.mesh = {1, 1, 2}, .gamma_centered = true, .time_reversal = false});
warm.calc_energy(frame);
double a_ha = warm.free_energy();
auto mu_ha = warm.chemical_potential();
```

Each `occupations()[k][band]` counts both spins. Divide by the mesh size
before summing to recover `electron_count()` per cell. The chemical
potential is absent at zero width and for a fully occupied spectrum.
At positive width the criterion checks the change in Helmholtz free
energy against `tol` and the largest occupation change against 1e-10.
The free energy per cell equals `energy() - sigma_ha * entropy()`, with
entropy in units of kB. Both Frame fields retain the internal energy in eV.

The complete example in [`scf/periodic-hf/krhf-fermi.cpp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/periodic-hf/krhf-fermi.cpp)
checks both Frame overloads against PySCF, including an H₄ chain spanning
three quarters of the cell. Use a standalone run for CUDA smearing.
Nested CUDA calculations require zero width.

### Integer reference values

H₂ / STO-3G in a 4 Bohr cube (shorter than the STO-3G pair reach) has
PySCF total energies −1.4471748215213558 Ha for `KRHF` on the Γ-centered
2×1×1 mesh, and −0.7658470471886634 Ha for triplet `KUHF` on that
mesh (`cell.spin = 2`, Nα = 3, Nβ = 1). `KRHF` with
the Γ-centered 1×1×2 mesh (along the bond) gives −1.3541438798330374 Ha. Without
`gamma_centered` the points are ±1/4, and `KRHF` gives −1.4751374324036237 Ha for
2×1×1 and −1.425968883468805 Ha for 1×1×2. These values come from
PySCF 2.14.0 `pyscf.pbc.scf` (default `FFTDF`, `exxdiv='ewald'`); the tolerance is 1e-6 Ha.
