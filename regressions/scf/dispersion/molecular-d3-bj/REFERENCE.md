# Isolated two-body D3(BJ)

Use absolute tolerances of 1e-8 Ha for energy and 1e-7 Ha/Bohr for each
force component, including zeros. Require exact zeros for the isolated
atom and the pair beyond 60 Bohr. Keep the separate [PySCF 2.14.0 water
gate](../REFERENCE.md) of 1e-6 Ha around −0.0003594686557095473 Ha.
For FP64 backend comparisons use 1e-9 relative to each nonzero CPU value
and 1e-14 absolute in atomic units for each CPU zero.

Treat only oxygen Fy in `pyscf_water.xyz` as an analytical symmetry
zero for PBE and ωB97M, each at the input coordinates
and after the common +1.25 Å y translation. Reflection in the plane
y = y_O fixes oxygen, exchanges the identical hydrogens and reverses
oxygen Fy. It preserves every distance, both cutoff decisions and the
Hamiltonian. Thus oxygen Fy vanishes even when a floating-point sum
leaves a residual. Require |Fy| ≤ 1e-14 Ha/Bohr independently on CPU
and CUDA for these four values. Retain the unrounded results and apply
the usual componentwise comparison everywhere else.

## External records

The standalone simple-dftd3 1.7.0 executable supplies the same library
calculation used by PySCF's dispersion plugin. The plugin was unavailable
for these new pins. From the repository root, with s-dftd3 on PATH, run

```sh
for xc in pbe wb97m; do
  python tools/pyscf_oracle/pin_molecular_d3_zero.py --damping bj --functional "$xc" \
    --inputs tools/pyscf_oracle/inputs/molecular_d3_zero \
    --output "regressions/scf/dispersion/molecular-d3-bj/$xc.jsonl"
done
```

Each invocation runs `s-dftd3 INPUT.xyz --bj FUNCTIONAL --grad gradient.txt
--json result.json --noedisp` in an empty directory. [PBE](pbe.jsonl) and
[ωB97M](wb97m.jsonl) preserve the version, rational damping parameters,
energy in Hartree and gradients in Hartree/Bohr grouped into XYZ triples.
Both sets include the extra `molecular_d3_bj/pyscf_water.xyz` geometry.
For that input simple-dftd3 1.7.0 prints −0.0003594686557095129 Ha for PBE.
All cases use s9 = 0. There is no ATM term, periodic image, stress, basis
or density dependence.

## Public replay

Build the [Evaluate client](../molecular-d3-zero/REFERENCE.md#public-replay)
and feed each record's atom count and rows of elemental Z and x, y, z in Å
on stdin. Set `ATV_LOG_LEVEL=off`. The arguments are `bj s6 s8 a1 a2
cn_cutoff pair_cutoff`, with both cutoffs in Bohr. For example, run

```sh
d3_evaluate bj 1 0.7875 0.4289 4.4407 40 60 <<'XYZ'
3
8 0 0 0.1173
1 0 0.7572 -0.4692
1 0 -0.7572 -0.4692
XYZ
```

Use `bj 1 0.3908 0.5660 3.1280 40 60` for ωB97M. Plain `bj` uses PBE
defaults. Append `single` for one pass. Otherwise check both the input and
its y translation by 1.25 Å. Subtract the pinned energy from the first
output value and add the flattened gradient to the remaining force values.
Check each signed residual before rounding. Repeat with all 404
[dual-oracle cases](../../../../tests/cpu/scf/pins/wb97m_d3bj.h), converting
positions from Bohr to Å and checking PySCF and original Grimme separately.
See [their provenance](../../../../tools/pyscf_oracle/wb97m_d3bj_cpu.md).

For the PBE mixed deck, zero damping (no arguments) and ωB97M parameters
must each fail the energy check. Omitting the coordination derivative
must fail the PBE dimer force check even when energy passes.

## Calculation

In [simple-dftd3 1.7.0](https://github.com/dftd3/simple-dftd3/tree/84cb7cddd8d6669c4ecd59b06d53e0d373656239/src/dftd3),
`ncoord.f90` computes coordination and its derivatives, `model.f90`
interpolates C6 with `weight_references` and `get_atomic_c6`, and
`damping/rational.f90:get_dispersion_derivs` evaluates the pair derivative.
The molecular workspace visits each unordered pair once per pass. For
\(q=C_8/C_6\) and \(R=a_1\sqrt q+a_2\) the pair energy is
\(-C_6[s_6/(r^6+R^6)+s_8q/(r^8+R^8)]\). The last pass contracts both
endpoint energy derivatives with the coordination derivative, including
neighbors beyond the pair cutoff when the coordination cutoff is larger.
The CPU traversal takes quadratic time and linear workspace for fixed
element tables.

For CUDA, use the same arguments with `d3_evaluate_cuda`. The full cluster
list supplies directed candidates without classical exclusions. One warp
handles each cluster. Each lane owns an atom, sums half the pair energy
and its full endpoint derivative, then applies both endpoint sensitivities
in the coordination pass. The reverse row supplies the opposite force
without scatter. With bounded reference counts this costs O(N + P) time
for P candidate atom pairs and O(N) extra space beyond tables and list.
Each evaluator stores its own ordered table of q, R⁶ and R⁸.

Both damping variants publish energy only when requested. Each CUDA
block reduces its atoms' half-pair energies with CUB, with zero for
unused lanes in the final block. One atomic addition per block converts
the sum to run units and preserves other evaluators' contributions.
