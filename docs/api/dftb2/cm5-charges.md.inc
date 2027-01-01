## Molecular CM5 charges

After a cluster calculation with mio or 3ob, use `last_cm5_charges()` to
read one net charge per atom in Frame order. The unit is the elementary
charge e. A negative value means an excess of electrons.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
            "x": np.array([0.0, 0.757, -0.742]),
            "y": np.array([0.0, 0.0, 0.062]),
            "z": np.array([0.0, 0.586, 0.612]),
        }
    }
)
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)  # Å
se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.calc_energy(frame)
print(method.last_charges())  # Mulliken charges [e]
print(method.last_cm5_charges())  # CM5 charges [e]
```

The [CM5 pair correction](https://doi.org/10.1021/ct200866d) uses the
continuous molecular geometry, including any image flags. Here its
starting charges are the converged atomic Mulliken charges. For each
pair, atom \(i\) gains \(T_{ij}\exp[-\alpha(r_{ij}-R_i-R_j)]\) and
atom \(j\) loses the same amount. The covalent radii \(R_i\) and separation
\(r_{ij}\) are in Å and \(\alpha=2.474\) Å⁻¹. The sum stays equal to the
molecular charge. This step leaves the SCC cycle, energy, forces and
stress unchanged. The Frame charge column and `last_charges()` still
give Mulliken charges. When you mount DFTB2 alongside other evaluators,
`Evaluate` keeps the input rows in place so both charge arrays follow the
same atom order as the returned Frame. In C++, this also applies when
you pass the method to `set_evaluator_ref` through a `cpu::DriverNode&` reference.

For lattices, `last_cm5_charges()` always returns an empty array.
See the [DFTB roadmap](../../roadmap/semiempirical.md#2-dftb) for backend coverage.

For the water geometry above, the mio-1-1 oxygen charge changes from
about −0.58745 e (Mulliken) to −0.92119 e (CM5). The reference calculations
used [DFTB+ 26.1](https://doi.org/10.1021/acs.jpca.5c01146) at 0 K with
atomic SCC and the CM5 analysis enabled. They cover water, formamide and
ammonium with [mio-1-1](https://doi.org/10.1103/PhysRevB.58.7260) and
[3ob-3-1](https://github.com/dftbparams/3ob/tree/v3.1.0).
The 3ob parameters are © 2017 Marcus Elstner, Karlsruher Institut für
Technologie, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
For H, C, N and O, cite [Gaus, Goez and Elstner, J. Chem. Theory Comput.
9, 338–354 (2013)](https://doi.org/10.1021/ct300849w).
