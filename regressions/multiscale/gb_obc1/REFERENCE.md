# OBC-I with ACE at zero salt

OpenMM 8.6.1.dev-b399af4 (b399af4725573963b46d6c1083fdcf7a37615857),
Reference platform, supplies the double precision observations in
`openmm.jsonl`. Reproduce them from the repository root with

```sh
python tools/openmm_oracle/pin_gb_obc2.py tools/openmm_oracle/inputs/gb_obc2.json --model obc1 --platform Reference > regressions/multiscale/gb_obc1/openmm.jsonl
```

The [shared deck](../../../tools/openmm_oracle/inputs/gb_obc2.json)
contains 13 cases in nm and elementary charges. The
[OBC-I supplement](../../../tools/openmm_oracle/inputs/gb_obc1.json)
adds a nonperiodic pair exactly 0.5 nm apart at a 0.5 nm cutoff.
Lines 13 and 14 show zero pair forces and isolated radii at the periodic
and nonperiodic boundaries. Bonded and neutral sites participate.
OpenMM's `app/internal/customgbforces.py` defines the expressions in
`GBSAOBC1Force.__init__` and `_createEnergyTerms`. Pass raw charge,
radius and scale to `addParticle`, then call `finalize` once. Use
dielectrics 1 and 78.3, kappa zero and the same cutoff in the expression
and neighbor search.

## Calculation and observables

Let a = R − 0.009 and b = sa. For i screened by j, take a from i
and b from j. Use minimum images only for periodic cutoffs.
For r + b > a inside the cutoff, set l = 1/max(a, |r − b|) and
u = 1/(r + b). Otherwise the integral and derivative vanish.

```text
I = (l-u)/2 + ((b²-r²)(l²-u²) + 2 log(u/l))/(8r)
-dI/dr = (1+b²/r²)(l²-u²)/8 + log(u/l)/(4r²) - [a<b-r] l²
ψ = a Σ I
t = tanh(0.8ψ + 2.909125ψ³)
B = 1/(1/a - t/R)
dB/dΣI = B² a (1-t²) (0.8 + 8.727375ψ²)/R
```

The last derivative term in −dI/dr accounts for omitting the OBC-II
containment correction. Each atom contributes Kq²/(2B) and
28.3919551(R + 0.14)²(R/B)⁶. Each unordered pair adds
Kqᵢqⱼ(1/f − 1/rc), where f² = r² + A exp(−r²/(4A)), A = BᵢBⱼ
and 1/rc is zero for uncut pairs. Three half-list passes compute
screening, direct forces and energy derivatives with respect to B,
then the chain forces from both directed integrals. The work scales
with visited pairs plus per-thread atom reductions.

The isolated unit charge on line 1 gives −617.842727238733 kJ/mol at
B = 0.111 nm, hence K = −137.16108544699873 kJ nm/mol. Each probe
charges just one atom with ACE off, giving B = K/(2E). The client
scales both permittivities by the ratio of the run prefactor in these
units to K. The three channels use all terms, ACE disabled, or all
charges zero. Energies and virials use kJ/mol, forces kJ/mol/nm.
All clusters unwrap around atom zero, so the compression-positive virial
is Σ (xᵢ − x₀) ⊗ Fᵢ in xx, yy, zz, xy, xz, yz order.

## Public replay

Use a double precision installation with POTENTIALS, NEIGHBOR and EVALUATE.
The client restores changed positions and charges after priming each
31–33 atom cluster. Compare total, polar and ACE energies, each tagged
radius, every force component and all six virials. Require 1e-8 relative
per nonzero component and 1e-10 absolute only for analytical zeros.

```sh
d=regressions/multiscale/gb_obc2
export ATV_LOG_LEVEL=error
python "$d/compare.py" "$d/evaluate_python.py" --model obc1
GB_PERMUTE=1 python "$d/compare.py" "$d/evaluate_python.py" --model obc1
# Negative control must fail at contained total component 0 (line 3).
python "$d/compare.py" "$d/evaluate_python.py" --model obc1 --evaluator obc2
```

For timing, run `OMP_NUM_THREADS=8 python benchmarks/compare/gb-obc2/compare.py --model obc1`.
The 50,653-site lattice uses the OpenMM CPU platform for timing.
The accuracy comparison uses Reference because CPU uses float buffers.

## CUDA Python replay

Use the [three-pass cluster traversal](../gb_obc2/REFERENCE.md#cuda-comparison)
with the OBC-I polynomial and directed screening derivatives above. The
strict cutoff excludes the boundary even when the neighbor list contains
the pair. The client checks each channel against Reference at the bounds
above and against the FP64 CPU result at 1e-9 relative, allowing 1e-10
absolute only for analytical zeros.

```sh
d=regressions/multiscale/gb_obc2
python "$d/compare.py" "$d/evaluate_python.py" --model obc1 --device cuda
GB_PERMUTE=1 python "$d/compare.py" "$d/evaluate_python.py" --model obc1 --device cuda
python "$d/repeated_evaluate.py" --model obc1 --device cuda
OMP_NUM_THREADS=8 python benchmarks/compare/gb-obc2/compare.py --model obc1 --cuda
```

Adding `--evaluator obc2` to the first comparison must fail on the
contained pair. The repeated replay also rejects swapped types at fixed tags.
