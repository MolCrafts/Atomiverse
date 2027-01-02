## dftb2-kpoints — Periodic polar water on a 3×1×1 mesh {#dftb2-kpoints}

This example uses the mio tables at 0 K for eight water molecules in a
7 Å cube. The bands have a common gap. With mio or [3ob](#periodic-3ob)
at positive electronic temperature, the number of electrons at each point
can vary while the weighted total stays fixed.

```python
import atomiverse as atv
import molpy
import numpy as np

xyz = np.array(
    [  # O, H, H of one molecule a line, in Å
        [-0.07328, -0.000708, 0.110177, 0.180961, -0.634755, -0.56432, 0.682443, 0.037806, 0.700939],
        [-0.05143, -0.298269, 3.242605, 0.614178, -0.4893, 2.577719, 0.053564, -0.99477, 3.89488],
        [-0.240768, 3.621005, -0.083841, 0.109444, 2.758813, -0.319588, -1.141482, 3.445652, 0.198231],
        [-0.162678, 3.601382, 3.535073, -0.524768, 3.91907, 2.704672, -0.732742, 2.869314, 3.781454],
        [3.376286, -0.126788, 0.128257, 4.053371, 0.362301, -0.344975, 3.716981, -0.205139, 1.022342],
        [3.335858, -0.046264, 3.518694, 2.614148, 0.398649, 3.969011, 3.257113, 0.233439, 2.603727],
        [3.53441, 3.652803, -0.118345, 2.748935, 3.182555, 0.170614, 3.740677, 3.272393, -0.975283],
        [3.437252, 3.34803, 3.687764, 3.825691, 2.479489, 3.815637, 2.502001, 3.176051, 3.556126],
    ]
).reshape(-1, 3)
atoms = dict(zip("xyz", xyz.T.copy()))
atoms["atomic_number"] = np.array([8, 1, 1] * 8, dtype=np.uint32)
frame = molpy.Frame({"atoms": atoms})
frame.box = molpy.Box.cube(7.0)
frame.meta["units_style"] = "electronic"

d = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
d.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
d.set_convergence(1e-11)
d.set_ewald(cutoff=10.0, accuracy=1e-11)
d.set_max_iter(200)
forces = d.calc_forces(frame)
stress = d.calc_stress(frame)
print(d.last_energy(), d.last_scc_residual(), forces[0], stress)
```

Each call solves the SCC problem. Expect about −888.066508 eV and a
residual below 1e-11 e. Forces have shape (24, 3) in eV/Å. The returned
stress contains xx, yy, zz, xy, xz, yz in eV/Å³. Use the shear values
directly as tensor entries. The virial on the Frame includes the cell
volume. Pass `time_reversal=False` to `MonkhorstPack` to evaluate all three points.
