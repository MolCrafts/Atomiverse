# Switching Backends

This chapter explains a practical rule that appears all over Atomiverse: the
problem description stays on the CPU side, while the execution backend changes.
If you understand that one rule, moving between the tutorial examples and the
CUDA drivers stops feeling like a rewrite and starts feeling like a change of
execution model.

## The Stable Part: `cpu::Frame`

In user-facing code, the system is described in `cpu::Frame`. Positions,
masses, atom types, and optional topology live there first. That is true even
when the eventual calculation runs on CUDA. The backend decision changes how
the calculation is executed, not how the physical system is described.

This is easiest to see for RHF. The [tutorial Practice block](../tutorial/ch02-rhf.md)
builds the molecule in `cpu::Frame` and calls `cpu::scf::RHF`. The CUDA path
starts from the same `cpu::Frame`; only the evaluator and solver backend change.

## Same Shape On Both Devices

The switch is one type name. Parameters are constructor arguments or members
on the concrete method, and `Frame` is the only token that crosses:

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-10};
rhf.calc_energy(frame);                       // frame.meta.get(kEnergy) [eV]
```

```cpp
ATV::cuda::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-10};
rhf.calc_energy(frame);                       // same Frame, same key, same units
```

### Choosing the angular convention

Use `cpu::scf::BasisSet::Def2TZVPPD` for spherical orbitals or
`cpu::scf::BasisSet::Def2TZVPPDCartesian` to keep every Cartesian component.
Both choices use the same radial contractions and core potentials. The
choice applies to every shell. A g shell has nine spherical functions or
15 Cartesian functions, so switching conventions changes the variational
space and can change the energy. Match the convention when comparing
energies or forces to another program.

Small force components can remain sensitive to orbital changes after
the energy has converged. For Cartesian g shells, CPU `RHF.calc_forces(frame)`
requires the orbital residual to fall below the smaller of `1e-11` and
the orbital tolerance (`residual_tol()`, `sqrt(tol)` by default).
This cap does not apply to energy-only calls. Increase `max_iter` if
the tighter check requires more iterations.

CUDA `RHF.calc_forces(frame)` uses the same convergence checks as CUDA RHF
energy calculations. The density residual and the absolute energy
change in Hartree must each fall below `tol`, and the orbital residual
must fall below `sqrt(tol)`. Both def2-TZVPPD conventions further cap
the commutator norm at `1e-11`. For other bases, `tol=1e-12` gives an orbital
residual limit of `1e-6`.

For all-electron CUDA RHF through g, count Cartesian functions even
when requesting spherical results. The dense integral index requires
at most 215 Cartesian functions. Device memory can impose a lower
limit because the four-index tensor and shell workspace must fit together.
These kernels use FP64 in every precision mode. For example, with an
existing neutral, closed-shell molecular Frame in metal units,

```cpp
ATV::cuda::scf::RHF method{
    ATV::cpu::scf::BasisSet::Def2TZVPPDCartesian, 0, 1e-12, 200};
const auto result = method.calc_forces(frame);
```

With an HF build, select the same conventions in Python by name.

```python
from atomiverse.scf import RHF

spherical = RHF(basis="def2-TZVPPD")
cartesian = RHF(basis="def2-TZVPPD-Cartesian")
print(spherical.basis, cartesian.basis)
```

### Open shells

Open shell is the same shape. `n_alpha` and `n_beta` are constructor
arguments, and `run` / `forces` still take one `cpu::Frame`:

```cpp
ATV::cuda::scf::UHF uhf{cpu::scf::BasisSet::STO3G, /*n_alpha=*/1,
                   /*n_beta=*/0, /*charge=*/1};
uhf.calc_energy(frame);                       // frame.meta.get(kEnergy) [eV]
cpu::scf::GradientResult g = uhf.calc_forces(frame); // kAtom_fx/fy/fz [eV/Å]
```

Integrals, the SCF iteration, and the density are private workspace inside the
method on either device — there is no integral bag to hand around and no
`*Config` to fill in. Forces are `calc_forces(frame)` on either device.

The CPU path is the best one for learning, debugging, and validating the
mathematics: the code is compact and the linear algebra stays close to the
physics. The CUDA path keeps the calculation device-resident; for the shells
its kernels cover, no scientific data returns to the host mid-SCF.

!!! warning "Check the method and basis before switching"

    Consult the [Hartree–Fock roadmap](../roadmap/hartree-fock.md) for
    angular momentum, effective core potential, and gradient coverage.
    Unsupported bases raise an exception. Device RHF keeps the integrals
    on the GPU throughout the solve.

Either method also binds as an evaluator inside an outer driver, again with the
same call on both devices:

```cpp
ATV::cuda::Evaluate eval;
eval.set_evaluator(ATV::cuda::scf::RHF{cpu::scf::BasisSet::STO3G});
eval.build();
eval.run(frame);
```

`cuda::scf::RHF` and `cuda::scf::UHF` are each `cuda::Driver<scf::Phase>` with the stages
`fock → mix → diagonalize → density → check`. It is not itself a Component.
`set_evaluator` mounts it in one Plan slot. That slot's single call runs the
SCF loop. The outer Evaluate or MD plan still sees one component.

That is the main backend switch in Atomiverse. The physical problem is
described once; only the device that executes it changes.

## A Good Progression

When you are building a new workflow or debugging a result, start on the CPU
side first. Work through the tutorial Practice snippets for RHF, UHF, and UKS
on CPU, then move one representative case to CUDA with the same `cpu::Frame`.

This progression keeps two concerns separate. First, you confirm that the
method and the inputs are right. Second, you change the backend and check that
the execution model still reproduces the same physics.

So the two backend modes serve different purposes:

- CPU solvers are the clearest reference path.
- CUDA drivers are the staged high-performance execution path.

The important thing is that you do not need two mental models of the
underlying system. You need one model of the physical problem and two ways to
execute it.
