## Molecular on-site correction

The [Domínguez, Niehaus and Frauenheim correction](https://doi.org/10.1021/acs.jpca.5b01732)
lets a valence shell polarize even at fixed atomic charge. Use a
mio-1-1 cluster with atomic SCC and H, C, N or O. Supply both parallel and opposite
spin integrals in Hartree for every species, including explicit zeros for H.
Each matrix is symmetric and flattened in row order
\(ss,sp,ps,pp\) for C, N and O, or just \(ss\) for H. Both \(ss\) entries
must be zero. The option excludes long-range exchange, both forms of
Hubbard U, periodic D3 and time-dependent response. Stress is available
for [Gamma cells](#on-site-correction-in-a-gamma-cell) only.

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
rows = method.onsite_correction  # keep a copy for the thermal example
method.set_onsite_correction(None)
method.calc_energy(frame)
print(energy - method.last_energy())  # relaxed energy change in eV
```

To see fractional occupations, reuse the water geometry and integrals above
at an electronic temperature of 20,000 K. Converge each state separately
at the same temperature and electron count.

```python
hot = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster, electronic_temperature=20000)
hot.set_convergence(1e-11)
hot.set_max_iter(300)
hot.calc_energy(frame)
free_off = hot.last_energy()  # eV
hot.set_onsite_correction(rows)
forces = hot.calc_forces(frame)  # eV/Å
print(hot.last_energy() - free_off)  # relaxed free energy change in eV
print(hot.last_internal_energy(), hot.last_entropy())  # eV, k_B
print(hot.last_occupations(), hot.last_charges())  # e
```

Above 0 K, each SCC iteration uses the Fermi occupations of the shifted
levels to form the density. The correction contributes to the internal
energy \(U\). The Frame reports the Mermin free energy \(F=U-TS\), and
the forces are \(-\nabla F\) at fixed electron count and temperature.
See [Electronic temperature](#electronic-temperature) for the units and
the cancellation of the occupation derivative.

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

### Collinear open shells at 0 K

Set the multiplicity and supply spin constants as well as the on-site
integrals. For example, use the oxygen row above for triplet oxygen.

```python
oxygen = molpy.Frame(
    {"atoms": {"atomic_number": np.array([8, 8], dtype=np.uint32),
               "x": np.array([0., 1.23]), "y": np.zeros(2), "z": np.zeros(2)}}
)
oxygen.box = molpy.Box.cube(20.0)
oxygen.meta["units_style"] = "metal"
triplet = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster, multiplicity=3)
triplet.set_spin(se.kDftbSpinConstantsPbeHa)
triplet.set_onsite_correction([rows[1]])
forces = triplet.calc_forces(oxygen)  # eV/Å
print(triplet.last_energy(), triplet.last_mulliken_spin())  # eV, e
```

For spin densities \(P_\alpha\) and \(P_\beta\), mix the blocks of
\(P_\alpha+P_\beta\) and \(P_\alpha-P_\beta\) together. The second block
uses \(U^{\uparrow\uparrow}-U^{\uparrow\downarrow}\) with the same
spherical projection. Its potential enters the two Hamiltonians with
opposite signs. Each overlap derivative uses the corresponding spin density.
The spin traces also enter the convergence check. Use
`set_spin(..., shell_resolved=True)` to resolve the spin by shell while
keeping atomic charge SCC.

## On-site correction in a Gamma cell

Use the same rows for a neutral, restricted mio-1-1 lattice at 0 K.
Leave the k points at Gamma. A shifted or multi-point mesh and a
fixed-density band path cannot use this correction.

```python
frame.box = molpy.Box.cube(5.1)  # Angstrom
frame.meta["units_style"] = "electronic"
crystal = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.lattice)
crystal.set_convergence(1e-11)
crystal.set_max_iter(300)
crystal.set_onsite_correction(rows)
forces = crystal.calc_forces(frame)  # eV/Å
stress = crystal.calc_stress(frame)  # eV/Å³, xx, yy, zz, xy, xz, yz
```

At Gamma the overlap in each population block includes every periodic
image inside the Slater-Koster cutoff. Strain changes these overlaps,
including those with images of the same atom. The stress includes their
derivatives and the Ewald contribution. It is positive under compression.
A driver needs a full neighbor list covering the interaction cutoff.
