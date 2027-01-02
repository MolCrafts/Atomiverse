## Electronic temperature

For a stretched molecule, the frontier levels can be close enough that both
contribute to the density. Set the electronic temperature in kelvin when
constructing the method. This temperature stays fixed during the solve and
does not thermostat the nuclei.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.ones(2, dtype=np.uint32),
            "x": np.array([0.0, 2.1]),
            "y": np.zeros(2),
            "z": np.zeros(2),
        }
    }
)
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "electronic"
d = atv.semiempirical.DFTB2(
    atv.semiempirical.DftbSkSet.mio,
    boundary=atv.semiempirical.DftbBoundary.cluster,
    electronic_temperature=3000.0,
)
d.set_convergence(1e-12)
forces = d.calc_forces(frame)
print(d.last_occupations(), d.last_electron_count(), d.last_entropy())
print(d.last_internal_energy(), d.last_energy(), frame.meta["energy"])
# DFTB+ Total Electronic energy in eV (without +U)
print(d.last_internal_energy() - d.last_e_rep() - d.last_e_disp())
```

The default electronic temperature is 0 K. Above 0 K, open-shell mio
and 3ob clusters use a separate chemical potential for each spin.
The charge fixes the total number of electrons, including for
[molecular ions](#ionic-3ob). The multiplicity fixes the difference
between the alpha and beta counts. For example, neutral doublet NO
keeps six alpha and five beta electrons even when individual occupations
are fractional.

Use the full shell spin matrices for NO at a bond length of 1.15 Å.

```python
se = atv.semiempirical
no = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([7, 8], dtype=np.uint32),
            "x": np.array([0.0, 1.15]),
            "y": np.zeros(2),
            "z": np.zeros(2),
        }
    }
)
no.box = molpy.Box.cube(20.0)
no.meta["units_style"] = "electronic"
method = se.DFTB2(
    sk_set=se.DftbSkSet.threeob,
    boundary=se.DftbBoundary.cluster,
    multiplicity=2,
    electronic_temperature=5000.0,
)
method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=True)
forces = method.calc_forces(no)
alpha, beta = method.last_occupations().reshape(2, -1)
print(alpha.sum(), beta.sum())  # electrons
```

Omit `shell_resolved=True` to use one spin constant per atom.
Each row lists occupations from 0 to 1 electron in increasing orbital
energy order. The entropy includes both rows. Forces differentiate
the free energy at fixed alpha and beta counts.

Thermal filling on a lattice requires a singlet.
[Periodic 3ob](#periodic-3ob) also requires a neutral cell.
The [molecular on-site correction](#molecular-on-site-correction) also
supports thermal filling for restricted mio clusters with atomic SCC.
Periodic dispersion, +U and TD-DFTB are incompatible with thermal filling.
Molecular D3 contributes equally to both energies.

`last_electron_count()` gives the total valence electrons [e] of both
spins per molecule or cell. At 0 K, `last_occupations()` is empty for
open shells and meshes beyond Γ. The count is still available after
convergence and returns to zero if the next evaluation fails.

For a periodic mio calculation, supply the cell and choose a mesh.
Omitting `set_k_points` gives Γ alone. This example uses a stretched
hydrogen pair with three points along the first reciprocal vector.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.ones(2, dtype=np.uint32),
            "x": np.array([0.0, 2.1]),
            "y": np.zeros(2),
            "z": np.zeros(2),
        }
    }
)
frame.box = molpy.Box.ortho([4.5, 8.0, 8.0])
frame.meta["units_style"] = "electronic"
method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, electronic_temperature=3000.0)
method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
stress = method.calc_stress(frame)
occupations = method.last_occupations().reshape(2, 2)
print(np.average(occupations.sum(axis=1), weights=[2, 1]))
print(method.last_electron_count(), method.last_internal_energy(), method.last_energy())
print(stress)  # xx, yy, zz, xy, xz, yz in eV/Å³
```

All k points share one chemical potential. The restricted occupations
include both spins and lie in [0, 2]. Each sampled point contributes a
block in increasing band energy order. The mesh runs with the last axis
varying fastest. By default the first of each inversion pair carries both
weights, so the example retains −1/3 and Γ with weights 2/3 and 1/3.
With `time_reversal=False`, all three points have weight 1/3.
Only the weighted count \(N=\sum_k w_k\sum_i n_{ki}\) is fixed.

For a thermal mio mesh beyond Γ, Anderson mixing screens trial charge
updates with an estimate of the static response from the first spectrum.
This estimate uses atomic projectors in the Cholesky basis and a common
chemical potential. The convergence test still uses the largest unscreened
Mulliken charge residual. Energies and derivatives use the full eigensystem
of the accepted iteration.

At positive electronic temperature, changing the mesh or its time-reversal
setting clears the method's previous results, including stress and SCC
diagnostics. Evaluate the frame again to get results for the new mesh.
Setting the same mesh keeps the results.

`last_entropy()` reports \(s=S/k_B\). The internal energy
`last_internal_energy()` and the Mermin free energy
`last_energy()` use the Frame's energy unit. Supported evaluation calls
publish \(F=U-k_BT s\) and the gross atomic charges in electrons. At fixed temperature
and electron count the occupation term in the derivative is
\(\mu\,dN=0\). Thus forces are the negative gradient of F, and mechanical
stress is minus its strain derivative per volume at fixed fractional k.
