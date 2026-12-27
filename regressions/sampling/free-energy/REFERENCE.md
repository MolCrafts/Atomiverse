# sampling/free-energy

Archived Kirkwood integration, paired perturbation windows and steered ion pull.


## Reference — Kirkwood TI on soft LJ dimer

Fixed-geometry soft-core LJ dimer:

\[
\Delta U = \int_0^1 \frac{\partial U}{\partial\lambda}\,d\lambda = U(1)-U(0).
\]

- Kirkwood, *J. Chem. Phys.* **3**, 300 (1935)
- Soft map: Beutler et al., *Chem. Phys. Lett.* **222**, 529 (1994)

Parameters: ε=0.5 eV, σ=3 Å, r=3 Å, r_c=8 Å, α=0.5, p=1. Trapezoid N=400.


## Reference — constant-force steered ion pull

oracle: lammps
oracle_version: 30 Mar 2026 - Development (patch_30Mar2026-1074-g7f680de296); binary `/home/jicli594/.local/x86_64/bin/lmp`

### Physical system

Two atoms in a cubic orthorhombic box, **no pair potential**
(LAMMPS `pair_style zero`). Constant external force applied with
`fix addforce` on the type-1 ion only. Metal units throughout.

| Quantity | Value |
| --- | --- |
| Box | \(L = 20\) Å cubic, PBC |
| \(\mathbf{F}^{\mathrm{add}}\) | \((0,\,0,\,0.05)\) eV/Å on type 1 |
| Atom 1 (ion, type 1) | \(q=+1\), \(m=39.948\) amu, \(\mathbf{r}=(10,10,5)\) Å |
| Atom 2 (bg, type 2) | \(q=0\), \(m=39.948\) amu, \(\mathbf{r}=(10,10,15)\) Å |
| Image flags | all zero at start |
| Integrator (Gate B) | NVE, \(dt=1\) fs (= LAMMPS metal `timestep 0.001`), 100 steps, \(v_0=0\) |

### Offline pin (LAMMPS)

Produced with
`tools/metalwalls_oracle/inputs/lammps/constant-force-pull-ion/in.addforce_pin`
(`lmp -in in.addforce_pin`).

#### Gate A — `run 0` forces + bias energy

| Atom | type | \(F_x\) | \(F_y\) | \(F_z\) [eV/Å] |
| ---: | ---: | ---: | ---: | ---: |
| 1 (ion) | 1 | 0 | 0 | 0.05 |
| 2 (bg) | 2 | 0 | 0 | 0 |

- Bias energy (LAMMPS fix scalar `f_1`): \(U = -0.25\) eV  
  Formula: \(U = -\sum_{i\in\mathrm{group}} \mathbf{F}^{\mathrm{add}}\cdot\mathbf{r}_i^{\mathrm{u}}\)  
  (source: `fix_addforce.cpp` constant path, `foriginal[0] -= F·unwrap`).
- Pair PE = 0 (`pair_style zero`).

#### Gate B — short NVE (100 steps, \(dt=1\) fs)

| Quantity | Value |
| --- | --- |
| \(z_{\mathrm{ion}}\) final | \(5.060381832778068\) Å |
| \(\Delta z\) | \(0.0603818327780683\) Å |
| Work proxy \(W=F_z\Delta z\) | \(0.00301909163890342\) eV |
| Bias energy final `f_1` | \(-0.2530190916389034\) eV |
| \(z_{\mathrm{bg}}\) | \(15\) Å (unmoved) |
| \(F_z\) ion (still) | \(0.05\) eV/Å |

Tolerances used by the regression: force/energy Gate A \(10^{-12}\);
Gate B \(z\) \(5\times10^{-6}\) Å, work/U \(5\times10^{-7}\) eV
(accounts for `force_to_accel` rounding vs LAMMPS metal `ftm2v`).

Gate B seeds \(\mathbf{F}\) on the Frame before `MD::run` so the first
VelocityVerlet half-step matches LAMMPS `setup`/`run 0` force evaluation
(ATV step order is integrate-then-force).

### What Atomiverse asserts

`reg_constant-force-pull-ion` builds the same Frame and checks:

1. **Gate A:** `cpu::Evaluate` + `cpu::md::FixAddForce{0,0,0.05,type=1}` —
   per-atom forces and total bias energy vs table.
2. **Gate B:** `cpu::md::MD` + `VelocityVerlet{1.0}` + same `FixAddForce` —
   final \(z\) of the ion, work proxy \(W=F_z\Delta z\), bias energy, and
   background immobility vs pin.

Dual gate: **force+energy** and **short-MD displacement / work** (not a
self-golden of ATV output).

### Fair wall (perf gate)

Comparable pure-addforce workload (pair zero / inert, NVE, addforce on one type):

| Engine | Workload | Wall [s] (OMP=1) |
| --- | --- | ---: |
| LAMMPS (`lmp`) | 1000 atoms (type-1 group), 5000 steps, `pair zero` + `fix addforce 0 0 0.05` + `fix nve`, dt=1 fs | **0.455** (Loop time) |
| Atomiverse | 1000 atoms, 5000 steps, `FixAddForce{0,0,0.05,type=1}` + VV, dt=1 fs | **0.055** (chrono around `MD::run`) |

`ratio_atv_over_oracle = T_atv / T_lammps = 0.055 / 0.455 ≈ 0.12` (≤ 10).  
within_10x: true. Host: same login node, single-thread, 2026-07-24.

Notes: ATV MD step order is integrate-then-force; fair trajectory match seeds
\(F\) on the Frame before `run` (LAMMPS `setup` role). The bench seeds the same
way and does not include that one-time seed in the timed region beyond the first
step's natural recompute.

### Provenance

- LAMMPS docs: <https://docs.lammps.org/fix_addforce.html>
- Source: `src/fix_addforce.cpp` (constant force path).
- Queue: shared classical MD ○ / EDL transport twin (`constant-force-pull-ion`).
- Not `fix smd` (spring / constant-velocity CV) — deferred.

## Paired soft-core perturbation windows

Run `python tools/openmm_oracle/pin_fep.py --platform Reference --format jsonl`
from the repository root to reproduce the records below. Replay them with
`python regressions/sampling/free-energy/fep_public.py`. Each values array
gives U(A), U(B), U(B) − U(A), U′(A), U′(B) in eV. Distances are in Å,
charges in e and the box is cubic. Every value must be finite and within
1e-8 relative error, with exact agreement for prescribed zeros.

Add `--device cuda` to the replay to run each window on both devices.
For FP64 the five values, forces sorted by atom tag and six extensive virial
entries must agree with CPU within 1e-9 relative error, with exact zeros.
On each backend the final energy, forces and virial must also match a
standalone `Evaluate` at B to that tolerance.

At fixed coordinates both couplings use the same raw distance cutoff.
One neighbor build therefore suffices. Two walks over the same candidate
pairs compute U(A), U′(A) and U(B), U′(B) with linear work in the list
length. The first energy is saved before clearing the Frame accumulators,
so the final forces and virial are those of B alone. On CUDA a stream-ordered
device copy preserves A until retrieval. The Python CUDA Evaluate driver
issues the initial rebuild directly because the pass ends before a second
skin check could reuse a conditional graph. A new call rebuilds from the
current Frame. Each walk packs the same neighbor
masks and evaluates the Beutler law on tiles. Slot identity distinguishes
coincident atoms from padding and self pairs. At coincidence the softened
force is zero. At a singular endpoint an interacting pair sets a fault that
survives the accumulator reset. A zero charge removes the Coulomb term.

For bulk timings use `PYTHONPATH=. python benchmarks/compare/fep-openmm/compare.py cpu openmm`
with both packages installed and equal `OMP_NUM_THREADS` and
`OPENMM_CPU_THREADS`. Use `cuda cpu` for device calibration. The default
`--lattice sc` uses 36³ simple cubic cells (46,656 sites). Append
`--lattice fcc` to either command for 16³ face-centered cubic cells
(16,384 sites). Both use jitter seeded with 42, reduced density 0.8,
an 8 Å cutoff, a 1 Å
Atomiverse skin and couplings 0.2 and 0.7. Discard repeat zero and compare
the best of five alternating complete window calls. No integration or
iterative solve is involved.

OpenMM revision b399af4725573963b46d6c1083fdcf7a37615857 uses
`CustomNonbondedForce::addEnergyParameterDerivative` in
`openmmapi/src/CustomNonbondedForce.cpp` and
`ReferenceCalcCustomNonbondedForceKernel::createExpressions` in
`platforms/reference/src/ReferenceKernels.cpp` to differentiate the deck.
For 0 ≤ r < cutoff with a positive softened denominator the appearance energy is λ times the difference between
the softened potential and the **unsoftened** cutoff value. The shift
therefore contributes to both derivatives. The Coulomb constant is
14.399645478487878 eV Å/e² and 1 eV converts to 96.48533212331002 kJ/mol.

```jsonl
{"version": "8.6.1.dev-b399af4", "case": "dimer", "platform": "Reference", "positions": [[0, 0, 0], [3, 0, 0]], "box": 50, "charges": null, "power": 1, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0, "b": 1, "values": [0.0, 0.005546361644517713, 0.005546361644517713, -0.4388980827999251, 1.0055463616445142]}
{"version": "8.6.1.dev-b399af4", "case": "interior", "platform": "Reference", "positions": [[0, 0, 0], [2.8, 1, 0.3]], "box": 50, "charges": null, "power": 2, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0.2, "b": 0.7, "values": [-0.06949251727856352, -0.02541035386351822, 0.044082163415045304, -0.24429756136868544, 0.34873191012778065]}
{"version": "8.6.1.dev-b399af4", "case": "interior", "platform": "Reference", "positions": [[0, 0, 0], [2.8, 1, 0.3]], "box": 50, "charges": null, "power": 2, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0.7, "b": 0.2, "values": [-0.02541035386351822, -0.06949251727856352, -0.044082163415045304, 0.34873191012778065, -0.24429756136868544]}
{"version": "8.6.1.dev-b399af4", "case": "interior", "platform": "Reference", "positions": [[0, 0, 0], [2.8, 1, 0.3]], "box": 50, "charges": null, "power": 2, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0.7, "b": 1, "values": [-0.02541035386351822, 0.05407195557440314, 0.07948230943792137, 0.34873191012778065, 0.05407195557440314]}
{"version": "8.6.1.dev-b399af4", "case": "interior", "platform": "Reference", "positions": [[0, 0, 0], [2.8, 1, 0.3]], "box": 50, "charges": null, "power": 2, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0.7, "b": 0.7, "values": [-0.02541035386351822, -0.02541035386351822, 0.0, 0.34873191012778065, 0.34873191012778065]}
{"version": "8.6.1.dev-b399af4", "case": "image", "platform": "Reference", "positions": [[0, 0, 0], [47, 1, 1]], "box": 50, "charges": null, "power": 1, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0.1, "b": 0.8, "values": [-0.04871108804509983, -0.39496891652665655, -0.34625782848155673, -0.48945069107978684, -0.48539860492180004]}
{"version": "8.6.1.dev-b399af4", "case": "cut", "platform": "Reference", "positions": [[0, 0, 0], [8, 0, 0]], "box": 50, "charges": null, "power": 1, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0, "b": 1, "values": [0.0, 0.0, 0.0, 0.0, 0.0]}
{"version": "8.6.1.dev-b399af4", "case": "outside", "platform": "Reference", "positions": [[0, 0, 0], [8.1, 0, 0]], "box": 50, "charges": null, "power": 2, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0.2, "b": 0.9, "values": [0.0, 0.0, 0.0, 0.0, 0.0]}
{"version": "8.6.1.dev-b399af4", "case": "opposite", "platform": "Reference", "positions": [[0, 0, 0], [47, 1, 0]], "box": 50, "charges": [1, -0.5], "power": 1, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0, "b": 1, "values": [0.0, -1.3768060181428505, -1.3768060181428505, -1.2618754281982523, -1.515120637671163]}
{"version": "8.6.1.dev-b399af4", "case": "like", "platform": "Reference", "positions": [[0, 0, 0], [3, 1, 2]], "box": 50, "charges": [-1, -0.25], "power": 2, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0.2, "b": 1, "values": [0.09982653781141711, 0.5121278622170781, 0.412301324405661, 0.5053299308695623, 0.5121278622170781]}
{"version": "8.6.1.dev-b399af4", "case": "overlap-lj", "platform": "Reference", "positions": [[0, 0, 0], [0, 0, 0]], "box": 50, "charges": null, "power": 1, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0, "b": 0.5, "values": [0.0, 12.00277318082226, 12.00277318082226, 4.0055463616445195, 80.00554636164452]}
{"version": "8.6.1.dev-b399af4", "case": "overlap-coul", "platform": "Reference", "positions": [[0, 0, 0], [0, 0, 0]], "box": 50, "charges": [1, -0.5], "power": 1, "epsilon": 0.5, "sigma": 3, "cutoff": 8, "alpha": 0.5, "a": 0, "b": 0.5, "values": [0.0, -1.061879116244788, -1.061879116244788, -1.7938647507132253, -2.627714244972088]}
```
