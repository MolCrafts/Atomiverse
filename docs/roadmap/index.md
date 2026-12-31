# Scientific Methods Roadmap

What Atomiverse can compute: method × backend × status. A row is marked
implemented only when the method is reachable from the public API **and** its
results are pinned to a reference. The tables follow the **`dev`** branch;
`master` is the released snapshot.

<molcrafts-roadmap src="../assets/roadmap/roadmap.json" full></molcrafts-roadmap>

Each roadmap chapter has a **tutorial twin** with the theory and the practice.

| Roadmap | Tutorial twin |
| ------- | ------------- |
| [Hartree–Fock](hartree-fock.md) | [HF](../tutorial/ch02-rhf.md), [open shell](../tutorial/ch03-open-shell.md), [basis](../tutorial/ch04-basis-sets.md), [SCF](../tutorial/ch18-scf-techniques.md) |
| [DFT](dft.md) | [KS DFT](../tutorial/ch05-kohn-sham-dft.md), [hybrids](../tutorial/ch06-hybrid-dft.md), [PW](../tutorial/ch08-plane-wave.md), [GPW](../tutorial/ch09-gpw.md) |
| [Post-Hartree–Fock](post-hf.md) | [Correlation](../tutorial/ch07-correlation.md) |
| [Excited States](excited-states.md) | [Electronic excitations](../tutorial/electronic-excitations.md) |
| [Semiempirical](semiempirical.md) | [AM1 / SE](../tutorial/ch17-semiempirical-am1.md) |
| [Force Fields](force-fields.md) | [Many-body potentials](../tutorial/ch16-many-body-potentials.md), [classical MD](../tutorial/ch10-classical-md.md) |
| [Molecular Dynamics](molecular-dynamics.md) | [MD](../tutorial/ch10-classical-md.md), [ensembles](../tutorial/ch11-ensembles.md), [vibrations](../tutorial/ch14-vibrations.md) |
| [Electrodes](electrodes.md) | [Electrodes](../tutorial/electrodes.md) |
| [Geometry Optimization](optimization.md) | [Geometry optimization](../tutorial/ch12-geometry-optimization.md) |
| [Sampling](sampling.md) | [Sampling](../tutorial/sampling.md) |
| [Multiscale](multiscale.md) | [Environment](../tutorial/molecular-environment.md), [charges](../tutorial/ch20-hf-properties-environment.md) |
| [Finite Elements](finite-elements.md) | none yet; [guide](../user-guide/finite-elements.md) |
| [Observables](observables.md) | [Trajectory analysis](../tutorial/ch13-observables.md) |

Tutorial-only foundations (no status table): [systems](../tutorial/ch01-foundations.md),
[math](../tutorial/mathematical-tools.md), [workflows](../tutorial/ch00-architecture.md),
[comparing models](../tutorial/ch15-cross-method.md).

Settings and reference values of one method: [method pages](../tutorial/methods/catalog.md).
Usage: [User Guide — methods](../user-guide/methods.md).

## Status

Each chapter records the evidence behind its marks. Links to evidence point to
the commit that held the comparison with another program.

| Symbol | Meaning |
| ------ | ------- |
| ○ | Not implemented on that backend |
| ◐ | Partial: foothold, restricted envelope, or incomplete external pin |
| ✓ | Public API + end-to-end pin (external oracle or analytic) |
| ⚡ | ✓ plus a timed comparison with a production program |

**✓** requires a unit test against a cited number of the literature or of another
program, and a row in `regressions/catalog.py` where the method has energies or forces.

**⚡** marks the Lennard–Jones 12-6 pair style on both backends (against
LAMMPS and Kokkos in [`benchmarks/compare/lj-lammps`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/compare/lj-lammps)) and molecular
[RHF and UHF](hartree-fock.md) on CPU (against PySCF). Correct code without
such a comparison stays ✓.

**○** does not mean “planned” or “rejected”.

### Dominance rule

A method that a strictly better algorithm dominates (same purpose, same or
lower cost, no winning regime) is **not listed**, even if the code has it to
reproduce old protocols (Berendsen, for example).

## Backends

| Backend | Role |
| ------- | ---- |
| **CPU** | Primary portable path (OpenMP / MPI; xsimd where used) |
| **CUDA** | Device path for selected MD and SCF/PW/GPW kernels (GH200) |
| **AMD / HIP** | ◐ MI250X on ROCm 6.3.4. The build compiles every CUDA source and its unit tests. The tests pass in `double`, `mixed` and `single`: the single-GPU ones, and those of `cuda::md::MultiGpu` on two and four GCDs of one node. Conditional graph nodes and cooperative kernels are emulated, with one host wait for each pass of a loop ([known debt](../developer/project-contract.md#known-debt-do-not-extend)). Speed against CUDA is not measured. |
| **Kokkos** | Serial (CPU) execution-space foothold only. Not a method column. |

A CUDA ✓ requires the **principal** work of that method to run on device.
A CPU fallback does not count. Kokkos is not a table column — tables stay
**CPU \| CUDA \| Notes**. `ATV_BUILD_KOKKOS` builds one target,
`atomiverse_kokkos`: the shifted LJ 12-6 pair kernel on `Kokkos::Serial`
(LAMMPS `lj/cut/kk` host `parallel_reduce`). That kernel is ◐, not a ✓,
and it is not an MD backend.
