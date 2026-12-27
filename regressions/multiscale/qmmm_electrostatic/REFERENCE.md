# Nuclear interaction with selected MM charges

OpenMM 8.6.1.dev-b399af4 (Reference platform, revision
`b399af4725573963b46d6c1083fdcf7a37615857`) printed the energies in kJ/mol
and all force components in kJ/mol/nm in [openmm.jsonl](openmm.jsonl).
Regenerate from the repository root with OpenMM and NumPy installed.

```sh
python tools/openmm_oracle/pin_qmmm_electrostatic.py \
  tools/openmm_oracle/inputs/qmmm_electrostatic.json --platform Reference \
  > regressions/multiscale/qmmm_electrostatic/openmm.jsonl
```

The [deck](../../../tools/openmm_oracle/inputs/qmmm_electrostatic.json)
uses zero-based rows, Å and elementary charges. QM force-field charges
remain zero. Only the oracle substitutes the atomic number for the QM
particle charge. The electronic conversion in
`include/atomiverse/core/unit_constants.h` gives
\(K = 27.211386245988 / 1.8897261245650618\) in eV Å per squared elementary
charge. Multiply by 96.48533212331002 and divide by ten for OpenMM.

For each nucleus A and selected site C, let \(d=R_A-R_C\) and \(r=|d|\).
The cross energy is \(K Z_A q_C/r\). The nuclear force is
\(K Z_A q_C d/r^3\) and the site receives its negative.
OpenMM's `ReferenceCalcCustomNonbondedForceKernel::createExpressions`
differentiates the expression. `ReferenceCustomNonbondedIxn::calculatePairIxn`
traverses the explicit interaction group without periodicity or switching.
No same-region, link, LJ or electronic terms enter these observations.
For relaxed RHF embedding use the [PySCF water gradients](../qmmm/REFERENCE.md)
including electronic response, with the existing 1e-5 Hartree/Bohr component
bound and 1e-9 eV/Å net-force bound.

* Lines 1 and 2 place a site at +2 Å on x. For charges ±0.5 the energy
  is ±K/4 and the nuclear x force is ∓K/8 in electronic units. Both
  transverse components vanish exactly on both particles.
* Line 3 includes each site within 2 Å of **any** nucleus. Row 0 is near
  only row 1 and row 2 lies exactly at the boundary from row 3. Both
  interact with both nuclei. A pair cutoff would discard two interactions.
  Neutral row 4 and out-of-range row 5 have exactly zero force.

For a coupling-only comparison, divide energy by 96.48533212331002 and
forces by 964.8533212331002. Require 1e-8 relative agreement for every
nonzero energy and force component, exact zeros as listed, and at most
1e-9 eV/Å for both the norm of the independently summed forces and the
component's residual norm. Reversing the first site's charge must fail
against line 1. These pins alone establish no Atomiverse result.

## Public replay

With the HF Python package installed, run from the repository root.

```sh
python regressions/multiscale/qmmm_electrostatic/compare.py
```

The client checks the Frame returned by `Evaluate.run`, including a charge
reversal against the repulsion pin. It also drives RHF/STO-3G at a
1e-12 Hartree energy tolerance with the PySCF 2.14.0 water geometry and
gradients from [the electronic case](../qmmm/qmmm_es_h2o_pyscf.cpp).

The nuclear engine partitions the selected sites among workers. Each
worker computes the inverse separation once per pair, accumulates the
site reaction locally and stores the opposite contributions in a private
array of nuclear forces. Summing these arrays recovers the gradient of
the same interaction group. For M selected sites, N capped nuclei and T
workers this takes O(MN + TN) work and O(M + TN) storage after selection.
