### Resolve s and p spin separately

For an isolated open-shell mio or 3ob molecule, pass `shell_resolved=True`
to `set_spin` to use the full symmetric spin matrix of each element. This example uses
neutral doublet NO with six alpha and five beta electrons.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([7, 8], dtype=np.uint32),
            "x": np.array([0.0, 1.20]),
            "y": np.zeros(2),
            "z": np.zeros(2),
        }
    }
)
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"

d = atv.semiempirical.DFTB2(
    atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster, multiplicity=2
)
d.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa, shell_resolved=True)
d.set_convergence(1e-10)
print(d.calc_forces(frame))
print(d.last_energy(), d.last_mulliken_spin(), d.last_scc_residual())
```

The coordinates are in Å. The first call returns forces in eV/Å. The next
line prints energy in eV, one spin per atom in electrons (about 0.68118 on
N and 0.31882 on O), and the maximum SCC residual in electrons.

Supply the spin constants in Hartree. Hydrogen needs one s shell. C, N and O
need an s shell and one p shell shared by all three p orbitals. For shell
spin \(m_{Al}=\sum_{\mu\in Al}[(P^\alpha-P^\beta)S]_{\mu\mu}\),
the spin shift is \(u_A=W_A m_A\) and the energy contribution is
\(\tfrac12\sum_A m_A^T u_A\) after conversion to eV. SCC checks every
shell spin and every atomic charge against `tol`. The reported atomic
spin sums the shell spins. Closed shells ignore the flag at 0 K and reject it above 0 K.
