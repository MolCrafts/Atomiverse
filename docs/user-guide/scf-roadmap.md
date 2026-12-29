# SCF Reading Map

Which [Tutorial](../tutorial/index.md) chapters to open for electronic
structure, and which headers go with them. Installation and concepts are in
[Getting started](getting-started.md) and [Core concepts](concepts.md).

Every self-consistent method follows the same steps:

1. start from a density guess
2. build an effective matrix from the density
3. diagonalize the matrix
4. rebuild the density
5. stop when the energy and the density stop changing

What changes from chapter to chapter is not the loop but the physical meaning
of the matrix.

## Recommended reading order

| Chapter | What it adds | Header to read with it |
|---|---|---|
| [Basis Sets](../tutorial/ch04-basis-sets.md) | orbitals as finite expansions | [`basis_set.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/scf/basis_set.h) |
| [Hartree–Fock Theory](../tutorial/ch02-rhf.md) | the closed-shell RHF single point | [`rhf.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/scf/rhf.h) and the loop it shares, [`mean_field_method.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/scf/mean_field_method.h) |
| [Open-Shell Systems](../tutorial/ch03-open-shell.md) | separate alpha and beta orbitals, spin contamination, ROHF and GHF | [`uhf.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/scf/uhf.h) |
| [Self-Consistency](../tutorial/ch18-scf-techniques.md) | initial guesses, mixing, second-order SCF | [`mix_stage.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/scf/stages/mix_stage.h) |
| [Density Functional Theory](../tutorial/ch05-kohn-sham-dft.md) | exchange–correlation functionals on a grid | [`xc_functional.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/xc/xc_functional.h) |
| [Plane Waves](../tutorial/ch08-plane-wave.md) | periodic solids: plane waves, pseudopotentials, k-points, Ewald sums | [`pw.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/planewave/pw.h) |
| [Gaussian and Plane Waves](../tutorial/ch09-gpw.md) | Gaussian orbitals with a plane-wave density | [`gpw.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/gpw/gpw.h) |

## The loop in the code

A concrete method such as `cpu::scf::RHF` **is** a `cpu::Driver<scf::Phase>`.
Its loop has five typed stages: `fock`, `mix`, `diagonalize`, `density` and
`check`. The stage components are in `cpu/scf/stages/`.

If you are learning a method or checking a result, start with the CPU classes:
the linear algebra and the SCF logic sit close together. The
[Developer Manual](../developer/index.md) explains `Driver`, `Plan` and
`Component` in detail; read it after the Hartree–Fock chapter.
