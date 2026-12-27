# Electronic structure on the CPU

Mean-field methods, their results, the plane-wave and GPW solvers, the semiempirical methods, and the extension point for exchange-correlation functionals.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

--8<-- "electronic-symbols.txt"

For the correlation energy and full singlet spectrum, see the
[Direct RPA Python example](../tutorial/methods/scf-green-function.md#direct-rpa-in-python).

After `rhf.run(frame)`, use `Stability<RHF>{rhf}.run()` for real orbital
stability. The [RHF tutorial](../tutorial/ch02-rhf.md#check-whether-a-converged-rhf-state-is-stable)
shows the Python equivalent.

::: ATV::cpu::scf::Stability

::: ATV::cpu::scf::StabilityResult

## UCCSD ground-state energy

For the all-electron UCCSD ground state, pass a UHF reference with explicit
alpha and beta populations. Keep it alive through the solve. This example
uses a MINAO guess for triplet oxygen at 1.2075 Å.

```python
import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 15.999]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.2075]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
mf = scf.UHF("STO-3G", 9, 7, tol=1e-12)
mf.init_guess = "minao"
mf.conv_tol_grad = 1e-8
cc = scf.UCCSD(mf)
result = cc.run(frame)
print(result.e_tot, result.e_corr, cc.residual_l2, cc.residual_max)
```

Both energies are in Hartree. The last two numbers are the L2 norm and
largest absolute component of an unmixed amplitude update. A successful
solve writes the total energy in eV to this Frame. Failure leaves its
previous energy intact. Use `frozen=0`. See the
[UCCSD roadmap](../roadmap/post-hf.md) for basis and backend limits.

## Coupled cluster

::: ATV::cpu::scf::CCSD

::: ATV::cuda::scf::CCSD< UHF >

::: ATV::cpu::scf::CCSDResult

UHF starts from Hcore by default. Select `method.init_guess = "minao"`
in Python or `method.init_guess = ATV::cpu::scf::InitGuess::MINAO` in C++
before calling `run(frame)`. The [initial guess example](../tutorial/ch18-scf-techniques.md#initial-guesses)
shows how to inspect both spin densities with `method.initial_density(frame)`,
read the first energy and interpret the projected charge.

::: ATV::cpu::scf::MomStyle

::: ATV::cpu::scf::DeltaScfResult

For an all-electron calculation, call `uhf.delta_scf(frame, from, to)`,
then pass `uhf.result_handle()` and the same frame to `cpu::lowdin_charge`
and `cpu::lowdin_spin` for the excited-state populations.

The two-argument C++ charge function uses the full atomic number. With
an effective core potential (ECP), it overstates the net charge by the
number of replaced core electrons. Python's `uhf.delta_scf(..., lowdin=True)`
subtracts those electrons from the nuclear charge before computing the
net charge. For neutral Rb with def2-ECP, Python therefore uses 9 instead
of 37 and returns zero net charge. The spin population needs no core
correction.

In Python, `RHF.mulliken()` and `UHF.mulliken()` return
`(charges, spin_populations)` from the most recent converged determinant.
Both arrays have shape `(n_atoms,)`, dtype `float64` and the original Frame
order. Charges are in elementary charges, with effective nuclear charges
for ECP centers. Spin populations count alpha minus beta electrons.
The observer uses the physical overlap in the working Cartesian or
spherical basis. Calling it before a solve or after a failed or
unconverged solve raises `RuntimeError`. See the
[water example](../user-guide/python.md#mulliken-charges-and-spin-populations).

::: ATV::cpu::lowdin_charge

::: ATV::cpu::lowdin_spin

## Spin-conserving UHF excitations

Spin-conserving UHF response uses `TDA<UHF> td{mf}` after `mf.run(frame)`.
Call `td.run(n_states)` for energies and length-gauge properties, then
`td.amplitudes()` for the jointly normalized alpha and beta blocks.

In Python, `UHFTDA` retains the UHF reference. The dense calculation
allows at most 512 occupied–virtual pairs across both spins, even when
requesting just one root. The following example requests the lowest three
roots above 0.001 Ha for triplet oxygen.

```python
import atomiverse as av
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 15.999]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.2075]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
mf = av.UHF("STO-3G", 9, 7, tol=1e-12, max_iter=200)
mf.init_guess = "minao"
mf.conv_tol_grad = 1e-12
mf.run(frame)
roots = av.UHFTDA(mf).run(n_states=3)
print(roots.energy_ev, roots.oscillator_strength, roots.transition_dipole_au)
```

## Excited-state results and methods

::: ATV::cpu::scf::ExcitationChannel

::: ATV::cpu::scf::ExcitedStatesResult

::: ATV::cpu::scf::TDA

`TDA<RHF>::forces(frame, state, h, analytic)` returns total forces for
an isolated molecular singlet, ordered by atom then Cartesian component.
The Python call `av.TDA(rhf).forces(frame)` selects the first singlet
(index zero) and returns an owned array in Frame force units. It solves
fresh RHF without publishing probe results. The reference must describe
canonical all-electron vacuum RHF. The analytic calculation requires a
packed Coulomb cache within the RHF memory budget. See the
[example](../tutorial/electronic-excitations.md#forces-on-an-excited-state).

For two distinct zero-based excited singlets, use
`av.TDA(rhf).nac_vectors(frame, state_i=0, state_j=1)` or
`nac_strength` with the same arguments. The vector is an owned float64
array of shape `(N, 3)`. The strength is its Euclidean norm. Both use
inverse Frame length (Å⁻¹ for `electronic`). The C++ vector is flattened
in atom order. C++ callers should omit the former unused fourth argument
to `nac_strength`. Both calls solve fresh molecular RHF at each geometry,
leaving the Frame and retained reference unchanged. See the
[water example](../tutorial/electronic-excitations.md#singlet-derivative-couplings)
for phase and root tracking.

For [open-shell LSDA](../user-guide/python.md#spin-conserving-uks-excitations),
Python `atomiverse.scf.UKSTDA(mf)` retains the UKS reference.
After convergence, `run(n_states)` returns an owned `ExcitedStatesResult`.
Its array properties return independent NumPy copies of the energies in eV
(`energy_ev`), dimensionless `oscillator_strength`, and length-gauge dipoles
(`transition_dipole_au`, shape `(n_states, 3)`, in e·Bohr).
The `channel` value `ExcitationChannel.singlet` is a placeholder for UKS.
Both `tda` and `alda` are true. Dipole signs depend on the eigenvector phase.

Python `UHF.spin_square()` and `UKS.spin_square()` read the converged
determinant after `run(frame)` or `forces(frame)`. The return value is a
single dimensionless ⟨S²⟩. On both classes, `spin_contamination()` returns
⟨S²⟩ − S(S + 1) for S = |Nα − Nβ|/2. Both calls raise `RuntimeError`
when the result is unavailable.
See the [OH doublet example](../user-guide/python.md#checking-spin-in-an-unrestricted-calculation).
