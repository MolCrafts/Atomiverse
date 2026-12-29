# External References

Analytic limits, independent implementations, and experiment provide different
kinds of evidence. The first checks a defined mathematical property, the
second compares numerical solutions of matched models, and the third tests
the adequacy of a physical model. None replaces the others.

The source revision, geometry, charge and spin, boundaries, basis or potential
data, numerical controls, units, and stopping reason belong with every result.
For sampled quantities, include equilibration and uncertainty analysis.

Rules for the **Results** block of every tutorial chapter: how to cite PySCF
(or other references) without making them build dependencies.

## 1. External codes are not build dependencies

Reference energies, properties, and basis parameters are computed offline.
The values are constants in the unit tests, or files in `tests/data/`, and
appear in the tables of this manual. CMake, ctest, and unit tests must not
import, invoke, or read PySCF or its data files. Name the program, its version,
and the input in a comment beside each constant.

## 2. Every tabulated reference should be independently reproducible

Each pinned value should record:

| Item | Example |
|---|---|
| Geometry and units | H₂O; O(0, 0, 0.1173), H(0, ±0.7572, −0.4692) Å |
| Basis and angular convention | 6-31G* (Cartesian d) / def2-SVP (spherical) |
| Convergence settings | `conv_tol=1e-12` |
| Program version | PySCF 2.14.0 |
| Call sequence | `mf = scf.RHF(mol); mf.kernel()` |

## 3. Units and tolerances

- Energy: Hartree internally; many user-facing paths convert to eV.
- Property tolerances depend on the quantity—for example
  \(10^{-8}\)–\(10^{-6}\,\mathrm{Ha}\) for energies,
  \(10^{-6}\)–\(10^{-5}\) a.u. for dipoles, \(\sim 1\,\mathrm{cm}^{-1}\) for
  frequencies, \(\sim 0.1\,\mathrm{kcal\,mol}^{-1}\) for solvation energies.
  Use the tolerances stated in each chapter table.

## 4. Tables and figures

Scalar results belong in tables. Continuous data (convergence histories, basis
ladders) may use figures when a figure clarifies the argument; figures should
not merely restate numbers already in a table.

## 5. Basis tables

The basis sets are static headers in `include/atomiverse/cpu/scf/basis_data/`.
The tests in `tests/cpu/scf/basis_data/` check their shell structure and
selected exponents and coefficients, most of them against the PySCF basis
library.

### Further reading

- Sun et al., *WIREs Comput. Mol. Sci.* **8**, e1340 (2018) (PySCF).
