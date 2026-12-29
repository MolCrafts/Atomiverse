# Periodic Hartree–Fock

For a truncated real-space lattice at Γ, use `cpu::scf::RHF{basis}` with
`set_periodic(true)`. For a Monkhorst–Pack mesh, use `KRHF` or `KUHF`.
See the [HF roadmap](../../roadmap/hartree-fock.md) for backend coverage.
The standalone example [`scf/periodic-hf/kuhf.cpp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/periodic-hf/kuhf.cpp) exercises
both overloads of `run` on the geometries in the accompanying `REFERENCE.md`.

## periodic-kpoint-hf — Periodic k-point Hartree–Fock {#periodic-kpoint-hf}

Restricted and unrestricted Hartree–Fock with a Monkhorst–Pack mesh on
an orthorhombic cell. The Coulomb and exchange matrices are the PySCF
FFT density-fitting kernels (discrete Fourier transform of the AO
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

Frame in is an orthorhombic cell: positions [Å], species in `kAtom_atomic_number`.
`calc_energy(Frame&)` overwrites `kEnergy` and `kEnergyElectronic` [eV].
`calc_energy(const Frame&)` writes nothing. `energy()` is the total in Hartree,
nuclear repulsion included. `iterations()` is the count of that run.
`calc_forces(Frame&)` throws `krhf_nuclear_forces`. An outer driver that mounts
the method with `on(phase).add` accumulates energy instead of overwriting it.
Shells with l > 0 throw `krhf_ao_lgt0`. CPU `requires_full_frame()` is true.
`KUHF::calc_forces` throws `kuhf_nuclear_forces`.

```cpp
cpu::Frame frame = /* orthorhombic cell, positions in Å, species in kAtom_atomic_number */;
cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-10, /*max_iter=*/40};
const ATV::electronic::MonkhorstPack mesh{{2, 1, 1}, /*gamma_centered=*/true, /*time_reversal=*/false};
krhf.set_k_points(mesh);
krhf.calc_energy(frame);                              // overwrite kEnergy, kEnergyElectronic [eV]
double e_ev = frame.meta.get(kEnergy);        // eV
double e_ha = krhf.energy();                  // Hartree
bool ok = krhf.converged();                   // Driver verdict

// Mesh totals, not a per-k copy. Triplet H₂ with cell.spin = 2 on a
// 2-point mesh is Nα = 3, Nβ = 1 (PySCF KUHF.nelec).
cpu::scf::KUHF kuhf{cpu::scf::BasisSet::STO3G, /*n_alpha=*/3, /*n_beta=*/1, 0, 1e-10, 40};
kuhf.set_k_points(mesh);
kuhf.calc_energy(frame);

// Both Frame energy fields hold this method's total contribution in eV.
double triplet_ha = kuhf.energy();

// Restricted calculation with the same mesh and Frame.
ATV::cuda::scf::KRHF gpu{cpu::scf::BasisSet::STO3G};
gpu.set_k_points(mesh);
gpu.calc_energy(frame);
```

The mesh is the `MonkhorstPack` of the other periodic methods. An axis with an
even number of points avoids Γ unless `gamma_centered` is set. The exchange sums
over every pair of k points, so `time_reversal` must be `false`; a folded mesh is
refused. A list of points is not accepted either: the Ewald correction of the
exchange is that of the cell repeated by a uniform mesh.

The default mesh `{1, 1, 1}` is the single Γ point of this kernel (not the
truncated real-space lattice behind `RHF::periodic`). Shells with
angular momentum above s throw (`krhf_ao_lgt0`). `forces` throws
(`krhf_nuclear_forces`) — there is no analytic nuclear gradient on
this path. `provides_force()` is false.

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
mesh (`cell.spin = 2`, Nα = 3, Nβ = 1). The archive also records `KRHF` with
the Γ-centered 1×1×2 mesh (along the bond) at −1.3541438798330374 Ha. Without
`gamma_centered` the points are ±1/4, and `KRHF` gives −1.4751374324036237 Ha for
2×1×1 and −1.425968883468805 Ha for 1×1×2. These values come from
PySCF 2.14.0 `pyscf.pbc.scf` (default `FFTDF`, `exxdiv='ewald'`), gated at
`|E − E_pin| ≤ 1e-6` Ha.
