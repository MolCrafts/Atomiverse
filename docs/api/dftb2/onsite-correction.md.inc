## Molecular on-site correction

The [Domínguez, Niehaus and Frauenheim correction](https://doi.org/10.1021/acs.jpca.5b01732)
lets a valence shell polarize even at fixed atomic charge. Use a restricted
mio-1-1 cluster at 0 K with H, C, N or O. Supply both parallel and opposite
spin integrals in Hartree for every species, including explicit zeros for H.
Each matrix is symmetric and flattened in row order
\(ss,sp,ps,pp\) for C, N and O, or just \(ss\) for H. Both \(ss\) entries
must be zero. The option excludes Hubbard U, periodic dispersion, stress
and time-dependent response.

```python
import atomiverse as atv
import molpy
import numpy as np

se = atv.semiempirical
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
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.set_convergence(1e-11)
method.set_max_iter(300)
method.set_onsite_correction(
    [
        se.DftbOnsiteIntegral(1, [0], [0]),
        se.DftbOnsiteIntegral(8, [0, 0.08672, 0.08672, -0.00523], [0, 0.14969, 0.14969, 0.03834]),
    ]
)
forces = method.calc_forces(frame)  # eV/Å
energy = method.last_energy()  # eV
charges = method.last_charges()  # e
method.set_onsite_correction(None)
method.calc_energy(frame)
print(energy - method.last_energy())  # relaxed energy change in eV
```

The read-only `onsite_correction` property gives a copy of the table.
Changing it through the setter clears charge prediction history.
For spin-summed density \(P\) and overlap \(S\), each iteration mixes
the independent entries of \(B_A=[(PS+SP)/2]_{AA}\). The SCC residual
is the largest absolute input–output change across all block entries
and all atomic charges. Each charge change includes the full trace change,
so several small diagonal changes can add up to exceed the tolerance.
The atomic kernel uses
\(\Delta q_A=\mathrm{tr}(B_A)-N_A^0\), the negative of the reported charge.
A charge prediction starts with spherical shells and zero coherences.

Expand \(K=U^{\uparrow\uparrow}+U^{\uparrow\downarrow}\) by shell and form
\(T_A=K_A\odot B_A\), subtracting each shell's mean diagonal from that
shell's diagonal. This removes the spherical neutral contribution.
With block-diagonal \(T\), the extra Hamiltonian is \((TS+ST)/2\).
The energy gains \(\tfrac12\sum_A T_A:B_A\) at the converged density.
The on/off difference also includes density relaxation.
The projection is self-adjoint, so the explicit overlap derivative adds
\((TP+PT)/2\) to the usual negative energy-weighted density.
Only local column contractions are needed, quadratic in basis size
with linear additional storage.
