# Configurational bias with stationary branches

The two independent references are periodic OpenMM energies and a finite
Metropolis–Hastings calculation. Run from the repository root with the
matching Python package and a C++20 build with MC and potentials enabled.
Compile `trace.cpp` as a standalone client with the same definitions and
libraries as the CPU tests. The random tape uses GCC 13.3.0 and libstdc++ 13.
Distribution implementations can differ across standard libraries.

```sh
c++ -std=c++20 regressions/mc/cbmc/draws.cpp -o draws
./draws
python tools/openmm_oracle/pin_cbmc.py --platform Reference --input tools/openmm_oracle/inputs/cbmc.json > openmm.jsonl
python regressions/mc/cbmc/replay.py openmm.jsonl ./trace
```

## Input and energy

The seven-site deck uses LJ units with one length mapped to 1 nm, one
energy to 1 kJ/mol and thermal energy equal to the reduced temperature.
Tags 42 and 18 move. Tag 25 anchors the bridge and is an off-path neighbor
for terminal growth. Tags 12, 77 and 94 are stationary. Every pair interacts
within 2.5, including bonded partners. The harmonic constant in OpenMM is
twice the Atomiverse coefficient. Group 0 contains all six periodic bonds.
Group 1 uses a custom shifted LJ potential or ordinary unshifted NonbondedForce,
both without long-range corrections. See OpenMM b399af4,
`ReferenceCalcHarmonicBondForceKernel::execute` and
`ReferenceCalcNonbondedForceKernel::execute` in
`platforms/reference/src/ReferenceKernels.cpp`.

The initial configuration and the old final-stage candidate have analytically
zero bond energy because every bond is at its rest length. The tiny positive
printed bond terms are roundoff. Require every full energy within 1e-8
relative, every wrapped coordinate within 1e-13 absolute, each unclipped log
ratio within 1e-10 absolute, and exact acceptance counts.

## Paired pools

Unwrap the chain from x = 11.8 so the initial moving x coordinates are
12.4 and 13.0 and the endpoint is at 13.6. The independent tape starts
from seed 191 after a single path draw. For stage one read a suffix vector,
two forward vectors, a selection uniform and a reverse vector. Repeat
without the suffix for stage two, then read the acceptance uniform.
Each pool in the JSON input contains F0, F1, R0, R1 with both moving sites
specified, in that order. R0 uses the old bead. The first forward candidate
is selected in each stage by the normalized weights.

For a terminal step from a, the mean is a and the per-axis variance is
$σ^2$. For a bridge with r bonds remaining to b, conditioning independent
normal bonds on their sum subtracts $σ^2/r$ from each first-bond variance
and adds $(b-a)/r$ to the mean. Multiply the standard normal vectors by the
resulting standard deviation and add the mean at each step. Complete each
stage-one trial with the same suffix vector conditioned on its first bead.
No stationary site is sampled.

With $s_k=\exp(-β_{bias}U_k)/\sum_h\exp(-β_{bias}U_h)$, the paired
stage contribution for selected bead y and old bead x is

$$
\frac{\|y-μ_F\|^2-\|x-μ_R\|^2}{2v} + \log s_{R,0} - \log s_{F,j}.
$$

The first term is the log ratio of the old and new Gaussian densities at
common variance v. Path selection, unused draws and shared auxiliary
noise cancel in the reversed experiment. Sum both contributions and
subtract $(U_{final}-U_{initial})/T$ once. Exchanging pools and endpoints
negates this quantity. Accept if the log uniform is smaller. See Rosenbluth
and Rosenbluth (1955), DOI 10.1063/1.1741967, and Hastings (1970),
DOI 10.1093/biomet/57.1.97.

The replay scores the explicit configurations through fresh public MC
drivers and feeds those energies to the native proposal trace. It checks
the actual pool coordinates, compares against the independent calculation
using the printed pins, and repeats the decision through Python MC.
Removing the last branch bond, displacing its stationary end or dropping
reverse selection must each violate the corresponding bound.

From the repository root, run both endpoint modes with the compiled
`scores.cpp` client and an environment containing Atomiverse and OpenMM.

```sh
export OMP_NUM_THREADS=1 OPENMM_CPU_THREADS=1
for mode in terminal bridge; do
    PYTHONPATH=".:$PYTHONPATH" python benchmarks/compare/cbmc-openmm/compare.py ./scores "$mode"
done
```

Each mode scores eight two-bead candidates on 46,656 atoms in periodic
branched 16-mers. Both use the same seeded Gaussian draws. The bridge
conditions each draw on the fixed endpoint. After warmup, each `cpu` and
`oracle` pair gives seconds for the entire pool in Atomiverse and OpenMM
CPU. OpenMM Reference checks the energies separately. Each
`public_mc_attempt_s` measures one complete Python MC attempt, including
proposal generation and the decision.

## OpenMM Reference output

```jsonl
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "initial", "stage": 0, "direction": "-", "candidate": 0, "shifted": true, "units": "kJ/mol", "bonded": 1.3065508742723008e-30, "lj": -0.0016127632268352243}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 1, "direction": "F", "candidate": 0, "shifted": true, "units": "kJ/mol", "bonded": 3.790967316576454, "lj": -0.007482088797800778}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 1, "direction": "F", "candidate": 1, "shifted": true, "units": "kJ/mol", "bonded": 5.806246846122693, "lj": -0.0059156212100116385}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 1, "direction": "R", "candidate": 0, "shifted": true, "units": "kJ/mol", "bonded": 1.6731415625525408, "lj": -0.005217532124963822}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 1, "direction": "R", "candidate": 1, "shifted": true, "units": "kJ/mol", "bonded": 6.96993647910549, "lj": -0.0045782996944794055}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 2, "direction": "F", "candidate": 0, "shifted": true, "units": "kJ/mol", "bonded": 1.2701641344290624, "lj": -0.008358741296554218}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 2, "direction": "F", "candidate": 1, "shifted": true, "units": "kJ/mol", "bonded": 6.483038010448789, "lj": -0.0036964139361442814}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 2, "direction": "R", "candidate": 0, "shifted": true, "units": "kJ/mol", "bonded": 1.7256332301709633e-30, "lj": -0.0016127632268352265}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 2, "direction": "R", "candidate": 1, "shifted": true, "units": "kJ/mol", "bonded": 3.6901798117599314, "lj": -0.010296045958893484}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 1, "direction": "F", "candidate": 0, "shifted": true, "units": "kJ/mol", "bonded": 0.2645309587883968, "lj": -0.004329151379688101}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 1, "direction": "F", "candidate": 1, "shifted": true, "units": "kJ/mol", "bonded": 0.5962081915663735, "lj": 0.7407828031316074}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 1, "direction": "R", "candidate": 0, "shifted": true, "units": "kJ/mol", "bonded": 0.07073573556071999, "lj": -0.0019087134290818686}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 1, "direction": "R", "candidate": 1, "shifted": true, "units": "kJ/mol", "bonded": 0.6957777136448594, "lj": -0.008783499256105306}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 2, "direction": "F", "candidate": 0, "shifted": true, "units": "kJ/mol", "bonded": 0.4291853624724271, "lj": -0.010593369238801003}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 2, "direction": "F", "candidate": 1, "shifted": true, "units": "kJ/mol", "bonded": 0.6675890890640797, "lj": 0.33527658897034013}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 2, "direction": "R", "candidate": 0, "shifted": true, "units": "kJ/mol", "bonded": 1.7256332301709633e-30, "lj": -0.0016127632268352265}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 2, "direction": "R", "candidate": 1, "shifted": true, "units": "kJ/mol", "bonded": 0.5681614738413558, "lj": -0.014059730199704723}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "initial", "stage": 0, "direction": "-", "candidate": 0, "shifted": false, "units": "kJ/mol", "bonded": 1.3065508742723008e-30, "lj": -0.001613749500878227}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 1, "direction": "F", "candidate": 0, "shifted": false, "units": "kJ/mol", "bonded": 3.790967316576454, "lj": -0.007483075071843782}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 1, "direction": "F", "candidate": 1, "shifted": false, "units": "kJ/mol", "bonded": 5.806246846122693, "lj": -0.005916607484054642}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 1, "direction": "R", "candidate": 0, "shifted": false, "units": "kJ/mol", "bonded": 1.6731415625525408, "lj": -0.005218518399006823}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 1, "direction": "R", "candidate": 1, "shifted": false, "units": "kJ/mol", "bonded": 6.96993647910549, "lj": -0.004579285968522409}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 2, "direction": "F", "candidate": 0, "shifted": false, "units": "kJ/mol", "bonded": 1.2701641344290624, "lj": -0.008359727570597221}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 2, "direction": "F", "candidate": 1, "shifted": false, "units": "kJ/mol", "bonded": 6.483038010448789, "lj": -0.0036974002101872842}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 2, "direction": "R", "candidate": 0, "shifted": false, "units": "kJ/mol", "bonded": 1.7256332301709633e-30, "lj": -0.0016137495008782287}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "terminal", "stage": 2, "direction": "R", "candidate": 1, "shifted": false, "units": "kJ/mol", "bonded": 3.6901798117599314, "lj": -0.010297032232936487}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 1, "direction": "F", "candidate": 0, "shifted": false, "units": "kJ/mol", "bonded": 0.2645309587883968, "lj": -0.0043301376537311035}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 1, "direction": "F", "candidate": 1, "shifted": false, "units": "kJ/mol", "bonded": 0.5962081915663735, "lj": 0.7407818168575646}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 1, "direction": "R", "candidate": 0, "shifted": false, "units": "kJ/mol", "bonded": 0.07073573556071999, "lj": -0.001909699703124871}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 1, "direction": "R", "candidate": 1, "shifted": false, "units": "kJ/mol", "bonded": 0.6957777136448594, "lj": -0.008784485530148309}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 2, "direction": "F", "candidate": 0, "shifted": false, "units": "kJ/mol", "bonded": 0.4291853624724271, "lj": -0.010594355512844007}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 2, "direction": "F", "candidate": 1, "shifted": false, "units": "kJ/mol", "bonded": 0.6675890890640797, "lj": 0.33527560269629614}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 2, "direction": "R", "candidate": 0, "shifted": false, "units": "kJ/mol", "bonded": 1.7256332301709633e-30, "lj": -0.0016137495008782287}
{"version": "8.6.1.dev-b399af4", "platform": "Reference", "case": "bridge", "stage": 2, "direction": "R", "candidate": 1, "shifted": false, "units": "kJ/mol", "bonded": 0.5681614738413558, "lj": -0.014060716473747733}
```
