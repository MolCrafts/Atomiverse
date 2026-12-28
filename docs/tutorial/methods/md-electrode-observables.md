# Electrode observables

## Measure the response of two plates

Use a separate `ConstPotBO` for each live MD driver. Register it first,
then register each observer instance once. Distinct observers can read
the same solution. Each electrode selects a unique Frame `type_id` at an
applied voltage. The run raises an error if any selected type is absent.
Supply a `charge` column in e even for initially uncharged
plates. In this vacuum example the zero field leaves the two sites at rest.

```python
import molpy
import numpy as np
from atomiverse import units
from atomiverse.md import (
    MD,
    ChargeChargeAutocorr,
    ConstPotBO,
    ElastanceObserver,
    FixEfield,
)
from atomiverse.md.integrator import VelocityVerlet

frame = molpy.Frame()
atoms = molpy.Block()
for axis in "xy":
    atoms.insert(axis, np.full(2, 20.0))
atoms.insert("z", np.array([18.0, 22.0]))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
atoms.insert("charge", np.zeros(2))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
units.annotate(frame, "metal")

bo = ConstPotBO(eta=1.0)  # inverse angstroms
bo.add_electrode(1, 0.0).add_electrode(2, 1.0, eta=1.5)
corr = ChargeChargeAutocorr(bo, every=2, max_lag=2)
response = ElastanceObserver(bo)
sim = MD(device="cpu", units="metal")
sim.set_integrator(VelocityVerlet(0.1))  # ps
sim.set_evaluator(FixEfield(0, 0, 0))
sim.set_observer(bo).set_observer(corr).set_observer(response)
sim.run(frame, 0)
sim.run(frame, 7)
print(bo.total_charge(0), response.last_capacitance)  # about -0.04646 e, 0.04646 e/V
print(bo.matrix_condition, response.last_condition)  # 1.5, about 1.94409
print(corr.n_samples, corr.C0, corr.C_lag(1))  # 3, zero variance and covariance
```

Keep the electrode geometry fixed. Configure all groups and neutrality
before running. By default the electrode charges sum to zero. With
`bo.global_electroneutrality = True` the sum also includes electrolyte
charges. Set `bo.electroneutrality = False` to disable projection.
A [prescribed group charge](md-constant-charge.md) also disables projection
for all groups.
The driver retains the live components locally. They cannot be serialized
into an MPI task.

Initialization solves the charges without sampling. Continued runs on the
same Frame keep the step index and history. Group zero is the first plate.
Sampling occurs at zero-based indices divisible by `every`.
Here indices 2, 4 and 6 remain after index 0 leaves the window.
For the retained \(n\) samples (at most `max_lag + 1`) with mean \(\bar Q\),
the covariance is

\[
C(\ell)=\frac{1}{n-\ell}\sum_{i=0}^{n-\ell-1}(Q_i-\bar Q)(Q_{i+\ell}-\bar Q).
\]

`C0` is the population variance in e². `C_lag` takes a delay in samples
and returns zero for negative or unavailable lags. Both constructor
parameters must be positive integers.

`last_condition` is the largest eigenvalue divided by the smallest for
the positive definite elastance matrix, including mutual coupling.
`matrix_condition` uses only the extreme diagonal entries. For two plates
`last_capacitance` reports the magnitude of the last plate's charge divided
by the absolute voltage difference (zero for zero difference). A moving
ion can change this ratio at fixed voltage. Differential capacitance
requires a separate measurement.

## Other electrode observables

> The archived regression commands below are historical.

Analysis and bookkeeping Components for classical constant-potential electrode
cells. They never solve electrode charges: they read whatever `kAtom_charge`
holds on the Frame (typically after `cpu::md::ConstPotBO` has updated it at
`pre_force`) and publish observables to component members and Frame meta. All
are Components on `cpu::md::MD` (or `cpu::Evaluate`) — no Driver category, and
no charge solve inside `KSpace*`. Parameters are constructor arguments; there is
no `*Config` bag and no factory.

- `cpu::CapacitanceChargeFluctuation` — `Observer`, default `end_of_step` @ +50,
  bound with `set_observer_ref`: differential and integral capacitance from
  electrode-charge statistics.
- `cpu::electrodes::ChargingWork` — `Potential`, bound with `set_evaluator`:
  the charging-work energy \(-\sum_i \Psi_i Q_i\).
- `cpu::PotentialProfile` — `Observer`, default `end_of_step` @ +45, bound with
  `set_observer_ref`: the planar electrostatic potential profile \(\Psi(z)\).

Pass only imposed potentials to `ChargingWork`. Omit groups whose total charge
is prescribed, as in [mixed control](md-constant-potential.md#mixed-control).
The archived case also includes the section
`thermo-integration-capacitance` (`REQUIRES KSPACE MD`, see `case.cmake`), which
has no section on this page.

Record of the comparison with the reference program: [`regressions/md/electrode-observables/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electrode-observables).

## Common setup

- **Build:** each section below requires only the `MD` module (CPU login shell
  with `buildenv-gcc/2026.03-mpich`, as in the top-level build instructions).
- **Oracle: literature** for every section. These are textbook identities for
  constant-potential electrodes; LAMMPS core has no comparable named compute
  (the pin host also lacked the ELECTRODE package) and no MetalWalls binary was
  installed for a live twin, so the LAMMPS-first priority does not apply. Each
  offline pin is the closed-form evaluation of the published formula on a
  synthetic parallel-plate assignment. Never live MetalWalls or LAMMPS in ctest.
- **Units:** \(Q\) [e], \(\Psi\) [V], energy [eV], with
  \(1\,e\cdot 1\,\mathrm{V} = 1\,\mathrm{eV}\).
- **Performance: `perf_exempt`** for every section — each Component is
  \(O(N)\) charge arithmetic on a toy system, and there is no MetalWalls or
  LAMMPS twin binary for these named post-processes on the agent host, so a fair
  wall ratio against an oracle binary is not applicable
  (`ratio_atv_over_oracle` n/a, `within_10x` exempt). A fair twin would need a
  MetalWalls analysis-script harness or a custom LAMMPS post-process with the
  same inputs and constants.
- **MPI:** per-electrode / per-bin charge sums are all-reduced when a domain
  decomposition is active (`owned_count` + `MPI_Allreduce`); energies use the
  existing energy `Reduce`.
- **Out of scope for all sections:** the electrode charge solve itself
  (`ConstPotBO`, E1–E2 of the MetalWalls map), Coulomb / Gaussian-electrode
  terms, and production electrolyte trajectories. The capability map is
  [metalwalls-capability-map.md](https://github.com/MolCrafts/Atomiverse/blob/78e444926ce90bfb51985d702f1ecd644ab5c866/.claude/notes/metalwalls-capability-map.md) (E1 for charging work, E10 for
  the observers).

A production MD run puts the BO charge update ahead of the observers:

```cpp
cpu::md::ConstPotBO bo(eta);           // [1/Å]
bo.add_electrode(1, 0.0);              // type, Ψ [V]
bo.add_electrode(2, psi_top);
bo.electroneutrality = true;

cpu::md::MD sim;
// … neighbor, Coulomb/PME, integrator …
sim.on(md::Phase::pre_force).add_ref(bo, -50);
sim.set_evaluator(cpu::electrodes::ChargingWork({1, 2}, {0.0, psi_top}));
sim.set_observer_ref(cap);             // CapacitanceChargeFluctuation / PotentialProfile
sim.build();
sim.run(frame, nsteps);
```

### References

- A. Marin-Laflèche et al., *J. Open Source Softw.* **5**(53), 2373 (2020)
  (MetalWalls), DOI [10.21105/joss.02373](https://doi.org/10.21105/joss.02373)
- L. Scalfi et al., *Phys. Chem. Chem. Phys.* **22**, 10480 (2020); arXiv:1911.09351

## capacitance-charge-fluctuation — Capacitance from electrode charge fluctuations {#capacitance-charge-fluctuation}

### Summary

Differential and integral capacitance of a constant-potential electrode cell
from electrode total-charge statistics. `cpu::CapacitanceChargeFluctuation` is a
charge observer that samples \(Q = \sum_{i\in e_0} q_i\) each launch
(primary electrode = type-list index 0), accumulates moments, and publishes

\[
C_{\mathrm{diff}} = \mathrm{Var}(Q)/(k_{\mathrm{B}}T),\qquad
C_{\mathrm{int}} = \langle Q\rangle/\Delta\Psi
\]

in e/V on members and on Frame meta (`kCapacitanceDiff`,
`kCapacitanceIntegral`). The gate pins the closed-form literature formula on a
four-sample synthetic \(Q\) series (proxy for a short const-pot MD charge
trace).

### Method

At fixed applied electrode potential, the differential capacitance of a
parallel-plate electrochemical cell follows from electrode charge fluctuations
(Limmer et al. 2013; Scalfi et al. 2020; MetalWalls analysis tools):

\[
C_{\mathrm{diff}}
  = \frac{\langle Q^2\rangle - \langle Q\rangle^2}{k_{\mathrm{B}}T}
  = \frac{\mathrm{Var}(Q)}{k_{\mathrm{B}}T}
  \qquad[\mathrm{e}/\mathrm{V}],
\]

with \(Q\) the total charge on the primary electrode [e], \(T\) [K], and

\[
k_{\mathrm{B}} = \frac{1.380649\times 10^{-23}}{1.602176634\times 10^{-19}}\,\mathrm{eV\,K^{-1}}
\]

(CODATA 2018, `units::kB_ev_per_k`), so \(k_{\mathrm{B}}T\) is in eV.
The observer updates the mean and sum of squared deviations with Welford’s
algorithm. This preserves small fluctuations and gives exactly zero differential
capacitance for constant charge. For \(N\) samples the population variance is

\[
\mathrm{Var}(Q) = \frac{1}{N}\sum_s (Q_s-\langle Q\rangle)^2.
\]

When a fixed potential difference \(\Delta\Psi\) [V] is known and nonzero, the
integral capacitance is

\[
C_{\mathrm{int}} = \frac{\langle Q\rangle}{\Delta\Psi}
  \qquad[\mathrm{e}/\mathrm{V}].
\]

If \(\Delta\Psi = 0\), the integral route is disabled (`C_int` = NaN; meta key
`kCapacitanceIntegral` is not written).

| Item | Setting |
| ---- | ------- |
| Geometry | Parallel-plate toy: 4 left wall atoms (type 1), 4 right (type 2); no electrolyte |
| Box | cubic \(L = 20\) Å |
| \(T\) | \(300\) K |
| \(\Delta\Psi\) | \(1.0\) V |
| \(Q_L\) samples [e] | \(0.4,\;0.6,\;0.4,\;0.6\) (equal per-atom share on each wall; \(Q_R = -Q_L\)) |
| \(N\) | \(4\) |
| Primary electrode | type list index 0 → type **1** (left wall) |
| Binding | `cpu::md::MD` with `VelocityVerlet{0.0}` and a zero `FixAddForce` as the energy source; observer at default `end_of_step` @ +50; one `run(frame, 1)` per sample after setting the wall totals |

The archived physical example uses a rounded Boltzmann constant.

\[
\langle Q\rangle = 0.5\,\mathrm{e},\qquad
\mathrm{Var}(Q) = 0.01\,\mathrm{e}^2,
\]

\[
k_{\mathrm{B}}T = 8.617333262\times 10^{-5}\times 300 = 0.025851999786\,\mathrm{eV},
\]

\[
C_{\mathrm{diff}}^{\mathrm{pin}} = \frac{0.01}{0.025851999786}
  = 0.38681727072485284\,\mathrm{e/V},\qquad
C_{\mathrm{int}}^{\mathrm{pin}} = 0.5\,\mathrm{e/V}.
\]

**Out of scope:** area-normalized capacitance [µF/cm²], series/parallel
multi-electrode decomposition, free-energy thermodynamic integration of \(C\),
block averaging / bootstrap error bars and finite-sample bias corrections.

### Usage

Register the observer once. It reads the charges already on the Frame at
the end of each step, so a zero-step run adds no sample. This example
assigns equal shares of each wall charge to four stationary atoms.

```python
import molpy
import numpy as np
from atomiverse import units
from atomiverse.md import CapacitanceChargeFluctuation
from atomiverse.md import MD, FixEfield
from atomiverse.md.integrator import VelocityVerlet

atoms = molpy.Block()
atoms.insert("x", np.tile(np.arange(4, dtype=float), 2))
atoms.insert("y", np.zeros(8))
atoms.insert("z", np.repeat([0.0, 10.0], 4))
atoms.insert("mass", np.full(8, 12.0))
atoms.insert("type_id", np.repeat([1, 2], 4).astype(np.uint32))
frame = molpy.Frame()
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
units.annotate(frame, "metal")

cap = CapacitanceChargeFluctuation([1, 2], temperature_K=300, delta_psi_V=1)
sim = MD(units="metal").set_observer(cap)
sim.set_integrator(VelocityVerlet(0.1))
sim.set_evaluator(FixEfield(0, 0, 0))
for charge in (0.4, 0.6, 0.4, 0.6):
    frame["atoms"].insert("charge", np.repeat([charge / 4, -charge / 4], 4))
    sim.run(frame, 1)

print(cap.n_samples, cap.mean_charge, cap.charge_variance)  # 4, 0.5 e, 0.01 e²
print(cap.differential_capacitance, cap.integral_capacitance)  # ≈0.38681727, 0.5 e/V
```

Use distinct type IDs. Reversing the order changes the sign of the mean
and integral capacitance in this example. Use `cap.total_charge(i)` for
the latest total at zero-based index `i`. The Frame stores the first three
totals in `electrode_charge`, padded with zeros, and the two estimates in
`capacitance_diff` and `capacitance_integral`. Omitting `delta_psi_V` or
setting it to zero leaves the integral metadata untouched and returns NaN
for `cap.integral_capacitance`. Call `cap.reset()` to start a new sampling
window with the same parameters.

The archived C++ example uses reduced units.

```cpp
cpu::CapacitanceChargeFluctuation obs(
    /*electrode_types=*/{1, 2},  // index 0 = primary Q
    /*temperature_K=*/300.0,
    /*delta_psi_V=*/1.0);

cpu::md::MD sim;
sim.set_integrator(cpu::md::VelocityVerlet{0.0});
sim.set_evaluator(cpu::md::FixAddForce{0.0, 0.0, 0.0, /*type=*/1});
sim.set_observer_ref(obs);
sim.build();
for (int s = 0; s < 4; ++s) {
    set_wall_total_Q(frame, QL[s], -QL[s]);
    sim.run(frame, 1);
}

// Results in reduced units
const double mean_Q = obs.mean_charge();
const double var_Q  = obs.charge_variance();
const double C_diff = obs.differential_capacitance();    // Var/(kB T)
const double C_int  = obs.integral_capacitance();        // mean_Q / ΔΨ
// Frame meta: kCapacitanceDiff, kCapacitanceIntegral, kElectrodeCharge
```

Files: `capacitance_charge_fluctuation.h` (public class),
`src/cpu/observe/capacitance_charge_fluctuation.cpp` (sum \(Q\), moments, meta
write-back), `frame_schema.h` (`kCapacitanceDiff`, `kCapacitanceIntegral`,
`kElectrodeCharge`), unit tests in
`tests/cpu/observe/test_capacitance_charge_fluctuation.cpp`.

### Validation (oracle: literature)

Limmer et al., *J. Chem. Phys.* **139**, 184704 (2013) (charge-fluctuation
\(C\)); Scalfi et al. (2020); MetalWalls analysis tools.

| Quantity | Atomiverse gate / pin | Literature closed form | Tol | Notes |
| -------- | --------------------: | ---------------------: | --- | ----- |
| \(N\) samples | **4** | 4 | exact | synthetic series length |
| \(\langle Q\rangle\) [e] | **0.5** | 0.5 | **1e-12** | mean of \(\{0.4,0.6,0.4,0.6\}\) |
| \(\mathrm{Var}(Q)\) [e²] | **0.01** | 0.01 | **1e-12** | population variance |
| \(C_{\mathrm{diff}}\) [e/V] | **0.3868172707183361** | \(0.01/(k_B\cdot 300)\) | **1e-12** | `units::kB_ev_per_k` |
| \(C_{\mathrm{int}}\) [e/V] | **0.5** | \(0.5/1.0\) | **1e-12** | \(\Delta\Psi = 1\) V |
| meta `kCapacitanceDiff` | same as \(C_{\mathrm{diff}}\) | same | **1e-12** | Frame write-back |
| meta `kCapacitanceIntegral` | same as \(C_{\mathrm{int}}\) | same | **1e-12** | Frame write-back |

The Python example uses `metal` units and the exact SI definitions of
the Boltzmann constant and elementary charge. The archived C++ check
uses reduced units with `k_B = 1`, giving `0.01 / 300`. The regression
checks the rounded physical value above and the reduced and metal
values independently to an absolute tolerance of `1e-14`.

### Limitations

- **Primary electrode only for moments.** Capacitance moments use type-list
  index 0; other electrodes are summed for diagnostics (`total_charge(e)`,
  `kElectrodeCharge` pack ≤3) but do not enter \(\mathrm{Var}(Q)\).
- **Synthetic pin, not a production trajectory.** The gate uses four
  hand-assigned \(Q\) samples — it validates algebra and electrode selection,
  not sampling quality, equilibration, or areal \(C\) of a real electrolyte.
- **Population variance, no block error.** No running SEM, bootstrap, or
  decorrelation window; long correlated const-pot series need external analysis.
- **No areal normalization.** Results are in e/V (total device), not µF/cm².

## charging-work-energy — Electrode charging work \(-\sum_i \Psi_i Q_i\) {#charging-work-energy}

### Summary

Under constant applied electrode potentials, the classical potential energy of
an electrochemical cell includes a charging-work term exchanged with the
external circuit: \(E_{\mathrm{charge}} = -\sum_i \Psi_i Q_i\).
`cpu::electrodes::ChargingWork` is a `Potential` that reads fixed per-type
applied potentials \(\Psi\) [V] and current per-atom charges \(Q\) [e] from the
Frame, and accumulates energy [eV] into `kEnergy` and the dedicated channel
`kEnergyChargingWork`. It writes no nuclear forces. The gate pins the
closed-form MetalWalls / Scalfi identity on a fixed parallel-plate assignment
to \(-0.4\) eV within \(1\times 10^{-12}\) eV.

### Method

MetalWalls total energy under constant potential (Marin-Laflèche et al. 2020,
eq. 6):

\[
V(Q) = V_c(Q) - \sum_{i=1}^{N} \Psi_i Q_i .
\]

\(V_c(Q)\) is the Coulomb energy of the full charge distribution and the second
term is the work to charge the electrodes at applied potentials \(\Psi_i\).
Scalfi et al. (2020; arXiv:1911.09351 eq. 12) identify
\(q^{\mathrm{T}}\Psi = Q_L\Delta\psi\) as that work for a symmetric
two-electrode cell and place \(-\,q^{\mathrm{T}}\Psi\) in the
constant-potential Boltzmann weight. This section pins only the second term;
Coulomb \(V_c\) and the Born–Oppenheimer charge solve belong to the
constant-potential regressions (`const-pot-bo-parallel-plate`, …).

**Pin geometry** (symmetric parallel plate, fixed charges as a proxy for
post-const-pot \(Q\)):

| Region | type | \(N\) | \(Q_i\) [e] | \(\Psi\) [V] |
| ------ | ---: | ----: | ----------: | -----------: |
| Left wall | 1 | 4 | \(+0.10\) | \(+0.50\) |
| Right wall | 2 | 4 | \(-0.10\) | \(-0.50\) |

Positions: left \(z = 0\), right \(z = 10\) Å; cubic box \(L = 20\) Å (unused by
the bookkeeping term).

\[
E_{\mathrm{charge}}
  = -\bigl(4\cdot 0.50\cdot 0.10 + 4\cdot(-0.50)\cdot(-0.10)\bigr)
  = -0.4~\mathrm{eV}.
\]

Scalfi check: \(Q_L = 0.4\,\mathrm{e}\), \(\Delta\psi = 1.0\,\mathrm{V}\),
\(q^{\mathrm{T}}\Psi = Q_L\Delta\psi = 0.4\),
\(E = -q^{\mathrm{T}}\Psi = -0.4\) eV.

| Item | Setting |
| ---- | ------- |
| Operator | \(E = -\sum_i \Psi_i Q_i\) over electrode atoms only |
| Atom selection | by integer `kAtom_type` → fixed \(\Psi\) map |
| Charge source | Frame `kAtom_charge` (caller-owned; no solve) |
| Energy channels | `kEnergy` (add) + `kEnergyChargingWork` (add) |
| Forces | none |
| Domain | owned atoms (`nlocal`); global total via the energy `Reduce` when multi-rank |

### Usage

For local Python `Evaluate` or `MD` runs, use `units="metal"` and supply both `type_id`
(UInt) and `charge` (in e). Each distinct electrode type takes one potential
in volts. The evaluator ignores other types and leaves forces unchanged.
Register it after any charge update. The MPI launcher cannot transport this
evaluator. Use the same `device` for the work and the driver. Choose `"cpu"`
(the default) or `"cuda"` for a single GPU in a CUDA build.

A common shift of \(c\) volts changes the work by \(-c\sum_g Q_g\) eV.
Only the selected electrode charges enter this sum. The neutral plate pair
below is invariant. If the electrodes carry +0.25 and −0.5 e, adding 2 V to
both potentials raises the work by 0.5 eV even if spectator ions neutralize
the cell.

This example evaluates two plates without advancing the atoms. Each plate
holds 0.4 e in magnitude, so the two contributions of −0.2 eV give −0.4 eV.

```python
import molpy
import numpy as np
from atomiverse.md import ChargingWork, MD
from atomiverse.md.integrator import VelocityVerlet

atoms = molpy.Block()
atoms.insert("type_id", np.repeat(np.array([1, 2], dtype=np.uint32), 4))
atoms.insert("charge", np.repeat([0.1, -0.1], 4))
atoms.insert("mass", np.full(8, 12.011))
atoms.insert("x", np.tile(np.arange(4, dtype=float), 2))
atoms.insert("z", np.repeat([0.0, 10.0], 4))
for key in ("y", "vx", "vy", "vz"):
    atoms.insert(key, np.zeros(8))
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

device = "cpu"
work = ChargingWork(electrode_types=[1, 2], potential_V=[0.5, -0.5], device=device)
md = MD(device=device, units="metal")
md.set_integrator(VelocityVerlet(0.001))
md.set_evaluator(work)
md.run(frame, 0)
print(frame.meta["energy"], frame.meta["energy_charging_work"], work.last_work)
```

For one evaluation without an integrator, use the same frame and potentials.

```python
from atomiverse import Evaluate

work = ChargingWork([1, 2], [0.5, -0.5], device=device)
evaluation = Evaluate(device=device, units="metal")
evaluation.set_evaluator(work)
evaluation.run(frame)
print(frame.meta["energy"], frame.meta["energy_charging_work"], work.last_work)
```

The equivalent C++ evaluation uses the same fixed charges.

```cpp
cpu::Frame frame(8);
for (int i = 0; i < 4; ++i) {
    frame.span(kAtom_x)[i] = static_cast<double>(i);
    frame.span(kAtom_y)[i] = 0.0;
    frame.span(kAtom_z)[i] = 0.0;
    frame.span(kAtom_type)[i] = 1;
    frame.span(kAtom_charge)[i] = 0.10;   // e
    frame.span(kAtom_mass)[i] = 12.011;
    frame.span(kAtom_tag)[i] = i + 1;
}
for (int i = 4; i < 8; ++i) {
    frame.span(kAtom_x)[i] = static_cast<double>(i - 4);
    frame.span(kAtom_y)[i] = 0.0;
    frame.span(kAtom_z)[i] = 10.0;
    frame.span(kAtom_type)[i] = 2;
    frame.span(kAtom_charge)[i] = -0.10;  // e
    frame.span(kAtom_mass)[i] = 12.011;
    frame.span(kAtom_tag)[i] = i + 1;
}
frame.box = cpu::Box::cubic(20.0);

cpu::Evaluate eval;
eval.set_evaluator(
    cpu::electrodes::ChargingWork(/*types=*/{1, 2},
                                 /*psi_V=*/{0.5, -0.5}));  // V
eval.build();
eval.run(frame);

const double e_tot = frame.meta.get(kEnergy);                 // −0.4 eV
const double e_cw  = frame.meta.get(kEnergyChargingWork);     // −0.4 eV
```

On classical MD, bind the same Component after the const-pot charge update so
\(Q\) on the Frame is current (see **Common setup**). Files: `charging_work.h`,
`src/cpu/electrodes/charging_work.cpp` (launch: \(-\sum\Psi_i Q_i\), meta
write), unit tests in `tests/cpu/electrodes/test_charging_work.cpp` (parallel
plate, Scalfi form, ZeroEnergy clear).

### Validation (oracle: literature)

`oracle_version`: MetalWalls JOSS 5(53) 2373 (2020) eq.6; Scalfi et al. PCCP 22
10480 (2020) / arXiv:1911.09351 eq.12. Public path: `cpu::Evaluate` +
`ChargingWork` only; tolerance absolute \(1\times 10^{-12}\) eV (exact rational
arithmetic).

| Quantity | Atomiverse / pin | Literature identity | Tol | Notes |
| -------- | ---------------: | ------------------: | --- | ----- |
| \(E_{\mathrm{charge}}\) (`kEnergy`) | **−0.4 eV** | **−0.4 eV** | **\(1\times 10^{-12}\) eV** | gate |
| \(E_{\mathrm{charge}}\) (`kEnergyChargingWork`) | **−0.4 eV** | **−0.4 eV** | **\(1\times 10^{-12}\) eV** | dedicated channel |
| Scalfi \(E = -Q_L\Delta\psi\) | −0.4 eV | \(Q_L=0.4\), \(\Delta\psi=1.0\) | \(1\times 10^{-12}\) eV | unit-test cross-check |

### Limitations

- **No Coulomb \(V_c\).** MetalWalls total \(V(Q) = V_c - \sum\Psi Q\) is not
  assembled here; pair/PME/Gaussian-electrode terms live elsewhere.
- **Type-keyed \(\Psi\).** Applied potentials are fixed per atom type at
  construction; re-tagging electrode membership mid-run is not supported.
- **No forces.** Charging work does not contribute nuclear forces; electrode
  freeze / piston / stress are other map items.
- **Literature oracle**, not a LAMMPS ELECTRODE binary pin — by design for this
  formula identity.

## potential-profile-observer — Slab electrostatic potential profile \(\Psi(z)\) {#potential-profile-observer}

### Summary

Planar slab electrostatic potential profile \(\Psi(z)\) for classical electrode
/ electric-double-layer (EDL) slabs. `cpu::PotentialProfile` is a
charge observer that bins `kAtom_charge` along \(z\) into a planar
density \(\rho(z)\) and integrates the planar Poisson equation in MD metal units
to \(E_z(z)\) [V/Å] and \(\Psi(z)\) [V]. Gauge: \(\Psi(z_{\min})=0\),
\(E_z(z_{\min})=0\) at the left edge of the bin window. The gate pins the
discrete piecewise-constant Poisson scheme on a synthetic two-sheet capacitor
against the closed-form continuum identity \(E_{\mathrm{gap}}=4\pi
k_{\mathrm{e}}\sigma\).

### Method

For planar symmetry the field and potential satisfy

\[
\frac{\mathrm{d} E_z}{\mathrm{d} z}
  = 4\pi\,k_{\mathrm{e}}\,\rho(z)
  = \frac{\rho(z)}{\varepsilon_0},
\qquad
E_z = -\frac{\mathrm{d}\Psi}{\mathrm{d} z},
\]

with

\[
k_{\mathrm{e}} = 14.399645\,\mathrm{eV\cdot Å\cdot e^{-2}}
\]

(rounded for the archived metal example), \(\rho\) [e/Å³], \(E_z\) [V/Å],
\(\Psi\) [V]. Ideal infinite parallel-plate capacitor with surface charge
\(\pm\sigma\):

\[
E_{\mathrm{gap}} = 4\pi k_{\mathrm{e}}\,\sigma
  \qquad\text{(between plates; \(0\) outside)}.
\]

**Discrete scheme.** Charges on owned atoms are histogrammed into
\(n_{\mathrm{bins}}\) bins over \([z_{\min}, z_{\max})\). Per bin,

\[
\rho_i = \frac{Q_i}{A\,\Delta z},\qquad
A = L_x L_y,\qquad
\Delta z = \frac{z_{\max}-z_{\min}}{n_{\mathrm{bins}}}.
\]

Assuming piecewise-constant \(\rho\) in each bin, the left-edge field and
potential are advanced analytically; samples at bin centres are

\[
E_i = E_{\mathrm{left}} + 4\pi k_{\mathrm{e}}\,\rho_i\,\tfrac{\Delta z}{2},
\]

\[
\Psi_i = \Psi_{\mathrm{left}}
  - \Bigl(
      E_{\mathrm{left}}\,\tfrac{\Delta z}{2}
      + \tfrac12\,4\pi k_{\mathrm{e}}\,\rho_i\,
        \bigl(\tfrac{\Delta z}{2}\bigr)^2
    \Bigr),
\]

then the right edge is advanced by a full bin step. The reported potential drop
is \(\Delta\Psi = \Psi(z_{\max})-\Psi(z_{\min})\) with left-edge gauge zero.

| Item | Setting |
| ---- | ------- |
| Geometry | Two point sheets (proxy for planar walls): \(Q=+1\,e\) at \(z=5.5\) Å, \(Q=-1\,e\) at \(z=14.5\) Å |
| Box | orthorhombic \(L_x=L_y=10\) Å, \(L_z=20\) Å |
| Area \(A\) | \(100\) Å² |
| Bin window | \(z\in[0,20)\) Å |
| \(n_{\mathrm{bins}}\) | \(20\) |
| \(\Delta z\) | \(1\) Å |
| \(\sigma = Q/A\) | \(0.01\) e/Å² |
| Binding | `cpu::md::MD` with `VelocityVerlet{0.0}` and a zero `FixAddForce`; observer at default `end_of_step` @ +45; one `run(frame, 1)` |

Closed form / discrete pin:

\[
E_{\mathrm{gap}}^{\mathrm{pin}}
  = 4\pi\times 14.399645\times 0.01
  = 1.80951275785204\,\mathrm{V/Å},
\]

\[
\Psi(z_{\max})^{\mathrm{pin}}
  = -E_{\mathrm{gap}}\times 9
  = -16.28561482066836\,\mathrm{V}
\]

(centre-to-centre plate separation \(9\) Å under this binning). Mid-gap field
is bin 9 (\(z=9.5\)); vacuum bins 0 and 19 have \(E_z=0\); \(\rho\) at the
charged bins is \(\pm 0.01\) e/Å³.

**Out of scope:** non-\(z\) axes, cylindrical / spherical profiles, full 3D
Poisson; time-averaged running \(\langle\rho\rangle\), \(\langle\Psi\rangle\)
over MD trajectories (single-shot / per-launch profiles only).

### Measure a capacitor in Python

Set `frame.box` to an orthorhombic box before running local MD. The observer
needs a finite, positive cross-sectional area \(L_x L_y\) to convert charge
to density. `PotentialProfile` raises `ValueError` at construction unless both
bounds are finite and the bin count and computed width are finite and positive.

Give each atom an explicit
`charge`, even for a neutral atom. The zero applied field keeps the two
charges stationary. The observer measures the field from the binned
charges without applying it to the atoms.

```python
import molpy
import numpy as np
from atomiverse.md import MD, FixEfield, PotentialProfile
from atomiverse.md.integrator import VelocityVerlet

atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.array([1.0, -1.0]))
for key in ("x", "y"):
    atoms.insert(key, np.full(2, 5.0))
atoms.insert("z", np.array([5.5, 14.5]))
for key in ("vx", "vy", "vz"):
    atoms.insert(key, np.zeros(2))
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame["atoms"] = atoms
frame.box = molpy.Box.ortho([10.0, 10.0, 20.0])

profile = PotentialProfile(n_bins=20, z_min=0.0, z_max=20.0)
sim = MD(device="cpu", units="metal")
sim.set_integrator(VelocityVerlet(0.001))
sim.set_evaluator(FixEfield(0.0, 0.0, 0.0))
sim.set_observer(profile)
sim.run(frame, 1)
print(profile.z_center(5), profile.rho[5], profile.field[5], profile.psi[5])
print(profile.potential_drop, frame.meta["potential_drop"])
```

In `metal`, distances are in Å, density in e/Å³, field in V/Å and
potential in V. Both field and potential start at zero at `z_min`.
The 20 bins cover `[0, 20)` with `dz = 1`. Both sheet centers sample
half the gap field of 1.8095128179806 V/Å. The right edge minus left
edge gives −16.2856153618254 V with the current SI conversion.
The archived table below uses the rounded constant. In reduced `lj`
units the Coulomb constant is one and the drop is −1.1309733552923256.

For a local GPU run, change the constructor to
`MD(device="cuda", units="metal")`. Use the same profile and setters.
The observer reads the current box at each step. If the xy area becomes
nonpositive or nonfinite, the GPU run raises `ValueError` at retrieval
even if the area recovered before the final step.
The observer cannot be serialized as an MPI task. A zero-step run takes
no sample. With multiple windows, each observer retains its own results
and the last registered window supplies the Frame drop.

MD keeps the observer alive. Each step replaces the profiles and the
scalar drop. Each read of `rho`, `field` or `psi` gives an independent
list that survives subsequent steps and deletion of the observer.
Keep a reference to the observer to read it after releasing the driver.

### Validation (oracle: literature)

Planar Poisson / parallel-plate continuum (Jackson, *Classical
Electrodynamics*, ch. 1); MetalWalls potential-profile analysis tools; Scalfi
et al. (2020) EDL profiles. The pin is the closed-form \(E_{\mathrm{gap}} = 4\pi
k_{\mathrm{e}}\sigma\) plus the discrete piecewise-constant \(\rho\) integration
on the two-sheet geometry above.

| Quantity | Atomiverse gate / pin | Literature closed form | Tol | Notes |
| -------- | --------------------: | ---------------------: | --- | ----- |
| Continuum \(E_{\mathrm{gap}}\) [V/Å] | **1.80951275785204** | \(4\pi k_{\mathrm{e}}\sigma\) | **1e-14** | rounded constant identity |
| \(E_z\) mid-gap bin 9 [V/Å] | **1.80951275785204** | same \(E_{\mathrm{gap}}\) | **1e-12** | \(z=9.5\) Å |
| \(E_z\) vacuum left bin 0 | **0** | 0 outside plates | **1e-12** | left of \(+Q\) sheet |
| \(E_z\) vacuum right bin 19 | **0** | 0 outside plates | **1e-12** | right of \(-Q\) sheet |
| \(\Psi\) bin 0 [V] | **0** | gauge \(\Psi(z_{\min})=0\) | **1e-12** | left-edge zero |
| \(\Psi\) bin 19 [V] | **−16.28561482066836** | \(-E_{\mathrm{gap}}\times 9\) | **1e-12** | potential drop |
| `potential_drop()` [V] | same as \(\Psi\) bin 19 | same | **1e-12** | member |
| meta `kPotentialDrop` [V] | same | same | **1e-12** | Frame write-back |
| \(\rho\) bin 5 [e/Å³] | **0.01** | \(Q/(A\Delta z)\) | **1e-12** | left sheet |
| \(\rho\) bin 14 [e/Å³] | **−0.01** | \(-Q/(A\Delta z)\) | **1e-12** | right sheet |
| \(\Psi\) drop vs \(-E\times 9\) | identity | algebraic | **1e-12** | centre-to-centre 9 Å |

Tolerance is machine-eps scale: exact double arithmetic of the discrete scheme
plus the shared `units::coulomb` constant. It catches wrong area, inverted
Poisson sign, gauge mistakes, or bin-edge / bin-centre off-by-one errors.
Recorded constants: `PIN_E_GAP 1.80951275785204`, `PIN_PSI_DROP
-16.28561482066836`, `PIN_RHO_LEFT 0.01`, `PIN_RHO_RIGHT -0.01`.

Offline repro (same \(k_e\) as `units::coulomb`):

```bash
python3 - <<'PY'
import math
ke = 14.399645
sigma = 0.01
E_gap = 4.0 * math.pi * ke * sigma
print(E_gap, -E_gap * 9.0)
PY
# → 1.80951275785204  -16.28561482066836
```

### Limitations

- **\(z\)-axis only.** No \(x\)/\(y\) profiles, no cylindrical / spherical
  Poisson.
- **Synthetic pin, not a production EDL trajectory.** The gate uses two static
  point sheets — it validates planar Poisson algebra and units, not sampling
  quality, electrolyte layering, or long-run \(\langle\Psi(z)\rangle\).
- **Per-launch snapshot.** No built-in running or block average of \(\rho\) or
  \(\Psi\); time averages need external accumulation.
- **Left-edge gauge.** \(\Psi(z_{\min})=0\) and \(E_z(z_{\min})=0\) assume a
  vacuum / neutralized reference at the left window edge; asymmetric or charged
  systems need a gauge choice consistent with that assumption.

## Sum fixed charges by electrode type

Use `ElectrodeChargeObserver` to measure the charges already on the Frame.
Supply a nonempty list of distinct `type_id` values. Each completed step
replaces the totals in request order. An absent type contributes zero.
Only the constant-potential solver requires each of its groups to be populated.

```python
import molpy
import numpy as np
from atomiverse import units
from atomiverse.md import ElectrodeChargeObserver
from atomiverse.md import MD, FixEfield
from atomiverse.md.integrator import VelocityVerlet

frame = molpy.Frame()
atoms = molpy.Block()
for axis in "xy":
    atoms.insert(axis, np.full(4, 20.0))
atoms.insert("z", np.array([16.0, 18.0, 22.0, 24.0]))
atoms.insert("mass", np.ones(4))
atoms.insert("type_id", np.array([2, 2, 5, 7], dtype=np.uint32))
atoms.insert("charge", np.array([0.25, 0.25, -0.75, 0.25]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
units.annotate(frame, "metal")

device = "cuda"  # use "cpu" for a local CPU run
obs = ElectrodeChargeObserver([5, 9, 7, 2], device=device)
sim = MD(device=device, units="metal")
sim.set_integrator(VelocityVerlet(0.1))
sim.set_evaluator(FixEfield(0, 0, 0))
sim.set_observer(obs)
sim.run(frame, 1)
print(obs.total_charges)  # [-0.75, 0.0, 0.25, 0.5] in e
print(obs.electrode_type(3), obs.total_charge(3))  # 2 0.5
```

`total_charges` returns a snapshot of all `n_electrodes` totals. Indices
start at zero. The Frame entry `frame.meta["electrode_charge"]` holds only
the first three totals, padded with zeros for shorter lists. A zero-step
run takes no sample. If you register several observers, each keeps its
own totals and the last one registered writes the shared Frame entry.

Both getters use the driver's run units. Frame metadata uses the Frame's
source units. Here both use `metal`, so all charges are in elementary
charges (e). With the same Frame and an `si` driver, the getters return
coulombs and the metadata stays in e.

### Retain charge samples and compute fluctuations

With the Frame from the example above, choose a positive step stride.
The default `capture_every=0` keeps only the current totals. Samples start
at completed step zero. Reusing the same Frame preserves both cadence and
history across runs, even when you replace its charge column. A different
Frame starts a new history. Read the snapshots after the run. Use a separate
observer for each live MD driver when capture is enabled.

```python
from molpy.compute import Correlator

history = ElectrodeChargeObserver([5, 9, 7, 2], capture_every=2, device=device)
run = MD(units="metal", device=device).set_observer(history)
run.set_integrator(VelocityVerlet(0.1))
run.set_evaluator(FixEfield(0, 0, 0))
run.run(frame, 3)
frame["atoms"].insert("charge", np.array([0.2, 0.2, -0.65, 0.25]))
run.run(frame, 4)
assert history.sample_steps == [0, 2, 4, 6]
q = np.asarray(history.sample_charges, dtype=np.float64)
cov = Correlator("product", 3, mean="subtract", reduction="per_item").compute(a=q[:, :, None], dt=2 * 0.1).values
print(cov[:, 0])  # type 5, lags 0 through 3 in e²
print(cov[0] / (300 * 1.380649e-23 / 1.602176634e-19))  # e/V at 300 K
```

Each column follows the requested type order. Lag zero is the population
variance. Dividing by the thermal energy gives only the fluctuation
contribution to differential capacitance. Integral capacitance and the
constant-potential response require separate calculations. For a finite
window, slice the final rows before calling the correlator.

History grows with the number of samples times the number of groups.
Native callers using capture must call `observer.prepare(steps, continued)`
before each run, passing false for a fresh trajectory. Native
`sample_charges()` stores the rows consecutively.

Use a local driver because this observer cannot be serialized into an MPI task.

CUDA Python MD captures fixed charges on one GPU. Each run needs device
space for up to `ceil(steps / capture_every)` rows of double-precision
totals and 64-bit step labels. Only completed rows return to the host. It refreshes the charge
input between runs and preserves double precision for these sums even in
mixed and single precision. Native CUDA MD with a charge solver samples
the current device charges at their stored precision. Read the observer
after the run returns.

## Number density by atom type {#species-density-profile}

Use `SpeciesDensityProfile` to see how ions layer near a flat electrode.
Pass distinct force-field IDs from `atoms.type_id` in the order you want
the rows. No charges or electrode solver are required. Register the observer
on a local driver. It cannot be serialized into an MPI task.

This stationary slab puts two type-7 atoms in the first bin and one
type-2 atom in the second. The type-7 atom at the upper edge is excluded.

```python
import molpy
import numpy as np
from atomiverse.md import MD, FixGravity, SpeciesDensityProfile
from atomiverse.md.integrator import VelocityVerlet

atoms = molpy.Block()
atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
atoms.insert("type_id", np.array([7, 7, 2, 7], dtype=np.uint32))
atoms.insert("mass", np.ones(4))
atoms.insert("x", np.arange(1.0, 5.0))
atoms.insert("y", np.ones(4))
atoms.insert("z", np.array([2.0, 3.0, 5.0, 10.0]))
for axis in "xyz":
    atoms.insert("v" + axis, np.zeros(4))
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.ortho([10.0, 10.0, 12.0])
frame["atoms"] = atoms

profile = SpeciesDensityProfile([7, 2], n_bins=4, z_min=2, z_max=10)
sim = MD(device="cpu", units="metal")
sim.set_integrator(VelocityVerlet(0.001))
sim.set_evaluator(FixGravity(0, 0, 0, 1))
sim.set_observer(profile)
sim.run(frame, 1)
assert profile.binned_counts == [2, 1]
assert profile.z_center(0) == 3.0
assert profile.density[0][0] == 0.01
assert profile.mean_density == profile.density
profile.reset()
```

The window is `[z_min, z_max)`. Each step divides each bin count by the
current slab volume \(L_x L_y\,\Delta z\), with \(\Delta z\) given by
`profile.dz`. In metal units lengths are in Å and densities in Å⁻³.
`binned_counts` gives one total per type inside the window.
`density` and `mean_density` are independent lists of rows in
`species_types` order, with bins in increasing z. Empty bins contribute
zero. The mean includes each step since construction or `reset()`, even
across calls to `run`. Reset clears the mean and `n_samples` while keeping
the last density and counts.
