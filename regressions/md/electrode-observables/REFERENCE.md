# md/electrode-observables

Archived case sources and independent oracle records. The Python response case runs with the command below.


## Reference — capacitance from electrode charge fluctuations (parallel plate)

### oracle

```text
oracle: literature
oracle_version: Limmer et al. J. Chem. Phys. 139, 184704 (2013) eq. (charge fluctuation C); Scalfi et al. Phys. Chem. Chem. Phys. 22, 10480 (2020); MetalWalls JOSS 5(53) 2373 (2020) charge-fluctuation analysis tools
```

No MetalWalls binary and no LAMMPS ELECTRODE / built-in charge-fluctuation \(C\)
compute on the agent host. The offline pin is the closed-form evaluation of the
literature fluctuation formula on a synthetic electrode-\(Q\) sample series
(proxy for a short const-pot MD charge time series).

### Physical statement

At fixed applied electrode potential, the differential capacitance of a
parallel-plate electrochemical cell follows from electrode charge fluctuations
(Limmer et al.; Scalfi / MetalWalls post-processing):

\[
C_{\mathrm{diff}}
  = \frac{\langle Q^2\rangle - \langle Q\rangle^2}{k_{\mathrm{B}}T}
  = \frac{\mathrm{Var}(Q)}{k_{\mathrm{B}}T}
  \qquad[\mathrm{e}/\mathrm{V}],
\]

with \(Q\) the total charge on one electrode [e], \(T\) [K], and
\(k_{\mathrm{B}} = 8.617333262\times 10^{-5}\,\mathrm{eV\,K^{-1}}\)
(rounded for the archived physical calculation) so that \(k_{\mathrm{B}}T\) is in eV and
\(1\,e\cdot 1\,\mathrm{V} = 1\,\mathrm{eV}\).

When a fixed potential difference \(\Delta\Psi\) [V] is known, the integral
capacitance is

\[
C_{\mathrm{int}} = \frac{\langle Q\rangle}{\Delta\Psi}
  \qquad[\mathrm{e}/\mathrm{V}].
\]

### Offline pin procedure (synthetic \(Q\) series)

Geometry: parallel-plate toy — 4 left wall atoms (type 1), 4 right (type 2),
box \(L=20\) Å. Electrolyte atoms are absent (not needed for charge accounting).
Each sample assigns equal per-atom charges so that wall totals are \(Q_L\) and
\(Q_R=-Q_L\).

| Quantity | Value |
| --- | ---: |
| \(T\) | \(300\) K |
| \(\Delta\Psi\) | \(1.0\) V |
| \(Q_L\) samples [e] | \(0.4,\;0.6,\;0.4,\;0.6\) |
| \(N\) | \(4\) |

Closed form:

\[
\langle Q\rangle = 0.5\,\mathrm{e},\qquad
\mathrm{Var}(Q) = 0.01\,\mathrm{e}^2,
\]

\[
k_{\mathrm{B}}T = 8.617333262\times 10^{-5}\times 300 = 0.025851999786\,\mathrm{eV},
\]

\[
C_{\mathrm{diff}}^{\mathrm{pin}} = \frac{0.01}{0.025851999786}
  = 0.38681727072485284\,\mathrm{e/V},
\]

\[
C_{\mathrm{int}}^{\mathrm{pin}} = \frac{0.5}{1.0} = 0.5\,\mathrm{e/V}.
\]

Archived Python output with the rounded constant

```text
PIN_MEAN_Q      0.5
PIN_VAR_Q       0.01
PIN_C_DIFF      0.38681727072485284
PIN_C_INT       0.5
```

### Public Python replay

Run from the repository root with Atomiverse and molpy installed.

```bash
case_dir=regressions/md/electrode-observables
python3 "$case_dir/pin_capacitance_charge_fluctuation.py" | \
    python3 "$case_dir/check_capacitance_charge_fluctuation.py"
```

The pin uses exact fractions and squared deviations from the mean. The
replay uses the eight stationary atoms of `capacitance-charge-fluctuation.cpp`
in a 20 Å cube. Four sites per wall at x = 0, 1, 2, 3 Å and y = 0 lie
at z = 0 and 10 Å. Each receives one quarter of its wall charge. A zero
field and VelocityVerlet advance one step per assignment. A fifth step
reuses the last charges. Separate runs reverse the requested types and
disable integral capacitance at zero voltage.

For the four original samples the Limmer identity gives these independent
values (Python 3.12.3). The replay checks each printed differential value
to absolute tolerance 1e-14.

| Convention | Boltzmann constant | Differential capacitance |
| --- | ---: | ---: |
| Archived C++ reduced units | 1 | 0.000033333333333333335 |
| Archived physical calculation | 8.617333262e-5 eV/K | 0.38681727072485284 e/V |
| Python `metal`, exact SI definitions | 1.380649e-23 / 1.602176634e-19 eV/K | 0.3868172707183361 e/V |

Each prefix must match its sample count exactly. The mean, population
variance, both wall totals, capacitances and Frame metadata must match
the metal record within 1e-12 absolute and zero relative tolerance.
At zero voltage the integral getter must be NaN and its key absent
on the fresh Frame.

### Why literature (not LAMMPS / live MetalWalls)

- LAMMPS core has no built-in electrode charge-fluctuation capacitance compute;
  the local `lmp` binary also lacks ELECTRODE.
- MetalWalls analysis tools implement this formula; no MW binary is installed
  on the agent host for a live twin.
- The formula identity is textbook for constant-potential electrodes (Limmer
  2013; Scalfi 2020; MetalWalls JOSS 2020).

### Perf

```text
perf_exempt: true
perf_exempt_reason: >
  Analysis Observer is O(N_electrode) charge sums + O(1) moment updates over
  four synthetic samples. No MetalWalls or LAMMPS twin binary for this named
  capacitance post-process on the agent host; fair wall vs an oracle binary is
  not applicable.
```

ratio_atv_over_oracle: n/a
within_10x: exempt


## Reference — charging work \(-\sum_i \Psi_i Q_i\) (parallel plate)

oracle: literature
oracle_version: MetalWalls JOSS 5(53) 2373 (2020) eq.6; Scalfi et al. PCCP 22 10480 (2020) / arXiv:1911.09351 eq.12

### Physical statement

Under constant applied electrode potentials, the classical potential energy
includes the **charging work** exchanged with the external circuit. MetalWalls
(Marin-Laflèche et al., *JOSS* **5**, 2373 (2020), DOI 10.21105/joss.02373)
writes

\[
V(Q) = V_c(Q) - \sum_{i=1}^{N} \Psi_i Q_i
\tag{JOSS eq. 6}
\]

where \(V_c\) is the Coulomb energy of the charge distribution and the second
term is the work to charge the electrodes. Scalfi et al. (*PCCP* **22**,
10480 (2020)) identify \(q^{\mathrm{T}}\Psi = Q_L\Delta\psi\) as that work and
use \(-\,q^{\mathrm{T}}\Psi\) in the constant-potential Boltzmann weight.

This regression pins **only** the second term (the bookkeeping Component
`cpu::electrodes::ChargingWork`). Coulomb \(V_c\) and the BO charge solve are
other E1 specs.

### Geometry (offline pin)

Symmetric parallel-plate toy with **fixed** charges (proxy for post-const-pot
\(Q\)):

| Region | type | \(N\) | \(Q_i\) [e] | \(\Psi\) [V] |
| ------ | ---: | ----: | ----------: | -----------: |
| Left wall | 1 | 4 | \(+0.10\) | \(+0.50\) |
| Right wall | 2 | 4 | \(-0.10\) | \(-0.50\) |

Positions: left \(z = 0\), right \(z = 10\) Å; cubic box \(L = 20\) Å (unused
by the bookkeeping term).

### Closed-form pin

\[
E_{\mathrm{charge}}
  = -\bigl(4\cdot 0.50\cdot 0.10 + 4\cdot(-0.50)\cdot(-0.10)\bigr)
  = -0.4~\mathrm{eV}.
\]

Scalfi check: \(Q_L = 0.4\,\mathrm{e}\), \(\Delta\psi = 1.0\,\mathrm{V}\),
\(q^{\mathrm{T}}\Psi = Q_L\Delta\psi = 0.4\), \(E = -q^{\mathrm{T}}\Psi = -0.4\) eV.

**Units:** ATV metal — \(Q\) [e], \(\Psi\) [V], energy [eV]
(\(1\,e\cdot 1\,\mathrm{V} = 1\,\mathrm{eV}\)).

### Tolerance

Absolute \(1\times 10^{-12}\) eV (exact rational arithmetic).

### What is asserted

```text
| frame.meta.get(kEnergy) − (−0.4) | ≤ 1e-12 eV
| frame.meta.get(kEnergyChargingWork) − (−0.4) | ≤ 1e-12 eV
```

via public `cpu::Evaluate` + `cpu::electrodes::ChargingWork` only.

### Public Python Evaluate and MD replay

Run `python -m pytest -q python/tests/test_charging_work.py` with the MD
extension. Register `ChargingWork([1, 2], [0.5, -0.5])` on the plate with
`Evaluate(units="metal")` and `run(frame)`, or `MD(units="metal")` with
`VelocityVerlet(0.001)` and `run(frame, 0)`. Check energy, `energy_charging_work` and
`last_work` twice with absolute tolerance 1e-12 eV and zero relative tolerance.

For the mixed case, types 1, 2 and 3 carry +0.25, −0.5 and +3 e.
The applied potentials are +0.75 and −0.25 V for types 1 and 2.
The unlisted case keeps only type 3 with +3 e and the same mapping.
At fixed charge this term has no position derivative. Adding it to a
uniform field must leave every force unchanged.

Use the same `device` on the driver and evaluator. Repeat with reversed
plate potentials and with 2 V added to each original potential. For the
shifted mixed case, set the type 3 spectator to +0.25 e so that the frame is
neutral. The selected total remains −0.25 e. Equation (6) groups the owned
charges by type, \(W=-\sum_g\Psi_g Q_g\), so the shift adds +0.5 eV.

The unsorted mapping has types (7, 2, 11), totals (+0.25, −0.5, +0.125) e
and potentials (+0.75, −0.25, +2) V. A fourth atom of type 99 carries +0.125 e.
Use tags (1, 2, 3, 4) at x = (0, 1, 2, 3) Å and y = z = 0, then permute the
records to tags (4, 3, 1, 2). Start at rest with masses 12.011 u. Run two
0.001 ps steps with a field (0.2, −0.1, 0.05) V/Å. Adding the work changes
the energy by −0.5625 eV within 1e-12 eV. Forces by tag and all six virial
entries must be unchanged. Compare FP64 results across devices within 1e-9
relative, requiring exact zero for zero forces and virials.

For a partial final block, repeat the quartet 256 times and append one
type 7 atom with charge +0.25 e. The 1025-atom work is exactly
256 × (−0.5625) − 0.1875 = −144.1875 eV. All terms and partial sums are
exact binary fractions, so check all three energy outputs for equality.

The literature deck evaluates equation (6) with exact rational inputs.
From the repository root, pipe its records into the pin parser.

```sh
python tools/metalwalls_oracle/inputs/literature/charging_work.py |
  python tools/metalwalls_oracle/pin_charging_work.py
```

```text
MetalWalls JOSS 5, 2373 (2020), eq. 6 plate eV -0.4
MetalWalls JOSS 5, 2373 (2020), eq. 6 reversed eV 0.4
MetalWalls JOSS 5, 2373 (2020), eq. 6 neutral_shift_2V eV -0.4
MetalWalls JOSS 5, 2373 (2020), eq. 6 mixed eV -0.3125
MetalWalls JOSS 5, 2373 (2020), eq. 6 mixed_shift_2V eV 0.1875
MetalWalls JOSS 5, 2373 (2020), eq. 6 unlisted eV 0.0
MetalWalls JOSS 5, 2373 (2020), eq. 6 three_groups_types_7_2_11 eV -0.5625
```

### Perf

perf_exempt: true

reason: The oracle is a closed form. Compare CUDA against CPU separately.
Both distribute each group potential over its atoms and scan all owned rows,
including spectators. With \(N\) rows and \(G\) groups the CPU hash lookup
costs expected \(O(N)\) per evaluation. CUDA uses \(O(N\log(G+1))\) work
with a sorted sparse table, parallel binary searches and block reductions.

ratio_atv_over_oracle: n/a
within_10x: exempt


## thermo-integration-capacitance

oracle: literature
oracle_version: Reed/Scalfi Gaussian electrode linear-response capacitance;
Beutler et al. Chem. Phys. Lett. 222, 529 (1994) soft-core Kirkwood TI
oracle_kind: closed-form linear capacitor + soft-core TI identity

### Physics (map E10)

Soft-core / λ **thermodynamic integration workflow** for electrode capacitance:

1. **Differential C** of an empty const-pot parallel plate: \(C = Q/\Delta\Psi\)
   independent of \(\Psi\) for linear Gaussian BO.
2. **Kirkwood identity** on `PairCoulSoft`: \(\int_0^1 \partial U/\partial\lambda\,d\lambda = U(1)-U(0)\).
3. **Charging free energy** \(A = \tfrac12 C\Psi^2 = \tfrac12 Q\Psi\), consistent
   with `ChargingWork` \(W = -\sum_i \Psi_i Q_i\).

### Assertions

| gate | check |
|------|-------|
| A | C(0.5 V) ≈ C(1 V) within 1%; Q ∝ Ψ |
| B | soft-Coulomb TI identity ≤ 1e-5 eV |
| C | W = −QΨ; A = ½ QΨ |

### Perf

`perf_exempt` — algebraic + fixed-geometry TI, not a wall-clock twin.


## Reference — slab electrostatic potential profile \(\Psi(z)\) (E10)

### oracle

```text
oracle: literature
oracle_version: planar Poisson / parallel-plate capacitor (Jackson Classical Electrodynamics ch.1 continuum); MetalWalls JOSS 5(53) 2373 (2020) potential-profile analysis tools; Scalfi et al. Phys. Chem. Chem. Phys. 22, 10480 (2020) EDL profiles
```

No MetalWalls binary and no LAMMPS built-in planar Poisson \(\Psi(z)\) compute
on the agent host. The offline pin is the closed-form planar Poisson
integration (MD metal units) on a synthetic two-sheet parallel-plate geometry
(proxy for a const-pot electrode slab charge density profile).

### Physical statement

For planar symmetry the electrostatic potential satisfies

\[
\frac{\mathrm{d} E_z}{\mathrm{d} z}
  = 4\pi\,k_{\mathrm{e}}\,\rho(z)
  = \frac{\rho(z)}{\varepsilon_0},
\qquad
E_z = -\frac{\mathrm{d}\Psi}{\mathrm{d} z},
\]

with \(k_{\mathrm{e}} = 14.399645\,\mathrm{eV\cdot Å\cdot e^{-2}}\)
(archived rounded metal constant), \(\rho\) [e/Å³], \(E_z\) [V/Å],
\(\Psi\) [V]. Gauge: \(\Psi(z_{\min})=0\), \(E_z(z_{\min})=0\).

Ideal infinite parallel-plate capacitor with surface charge \(\pm\sigma\):

\[
E_{\mathrm{gap}} = 4\pi k_{\mathrm{e}}\,\sigma
  \qquad\text{(between plates; 0 outside)}.
\]

### Offline pin geometry

| Quantity | Value |
| --- | ---: |
| \(L_x = L_y\) | \(10\) Å |
| \(L_z\) | \(20\) Å |
| Area \(A\) | \(100\) Å² |
| Bin window | \(z\in[0,20)\) Å |
| \(n_{\mathrm{bins}}\) | \(20\) |
| \(\Delta z\) | \(1\) Å |
| Left sheet | \(Q=+1\,e\) at \(z=5.5\) Å (bin 5) |
| Right sheet | \(Q=-1\,e\) at \(z=14.5\) Å (bin 14) |
| \(\sigma = Q/A\) | \(0.01\) e/Å² |

### Closed-form / discrete pin

\[
E_{\mathrm{gap}}^{\mathrm{pin}}
  = 4\pi\times 14.399645\times 0.01
  = 1.80951275785204\,\mathrm{V/Å}.
\]

Piecewise-constant \(\rho\) integration (implementation algorithm) with the
two sheets as uniform density in bins 5 and 14:

| Quantity | Pin value |
| --- | ---: |
| \(E_z\) mid-gap (bin 9, \(z=9.5\)) | \(1.80951275785204\) V/Å |
| \(E_z\) vacuum left (bin 0) | \(0\) |
| \(E_z\) vacuum right (bin 19) | \(0\) |
| \(\Psi\) bin 0 | \(0\) V |
| \(\Psi\) bin 19 (= potential drop) | \(-16.28561482066836\) V \(= -E_{\mathrm{gap}}\times 9\) |
| \(\rho\) bin 5 | \(0.01\) e/Å³ |
| \(\rho\) bin 14 | \(-0.01\) e/Å³ |

Recorded offline (Python, archived metal convention):

```text
PIN_E_GAP           1.80951275785204
PIN_PSI_DROP        -16.28561482066836
PIN_RHO_LEFT        0.01
PIN_RHO_RIGHT       -0.01
```

Continuum cross-check: mid-gap \(E\) matches \(4\pi k_{\mathrm{e}}\sigma\)
exactly under this binning; potential drop equals \(E_{\mathrm{gap}}\) times
center-to-center plate separation (\(9\) Å).

### Independent all-bin pin for Python MD

The archived C++ case `potential-profile-observer.cpp` runs in reduced
`lj` units. The historical metal table above uses a rounded constant.
For current `metal`, convert the SI Coulomb constant with the elementary
charge and the ångström as in `core/unit_constants.h`. The public replay
is `python/tests/test_potential_profile.py` with one stationary step and
then reversed charges. Compare every center, density, field, potential
and both copies of the edge drop with zero relative tolerance.

For each uniform slab, C integrates its unit-width indicator and F integrates
C. Subtract the two translated solutions at each center independently of
the other bins. The field is half the gap field at both sheet centers.
The edge drop is minus the gap field times the nine-unit separation.

```bash
python3 -B - <<'PY'
import json, math, platform
print(json.dumps({'oracle':'Jackson ch. 1, uniform planar slabs','python':platform.python_version()}))
for style, ke in [('lj',1.0),('metal_archived',14.399645),('metal_SI',8.9875517923e9*1.602176634e-19/1e-10)]:
    g=4*math.pi*ke*0.01
    def C(x): return min(1.0,max(0.0,x))
    def F(x): return (max(0.0,x)**2-max(0.0,x-1.0)**2)/2
    z=[i+0.5 for i in range(20)]
    print(json.dumps(dict(style=style,ke=ke,z=z,rho=[0.01*((i==5)-(i==14)) for i in range(20)],field=[g*(C(x-5)-C(x-14)) for x in z],psi=[-g*(F(x-5)-F(x-14)) for x in z],gap=g,potential_drop=-9*g,atol=1e-12,rtol=0)))
PY
```

```jsonl
{"oracle": "Jackson ch. 1, uniform planar slabs", "python": "3.12.16"}
{"style": "lj", "ke": 1.0, "z": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5, 17.5, 18.5, 19.5], "rho": [0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0], "field": [0.0, 0.0, 0.0, 0.0, 0.0, 0.06283185307179587, 0.12566370614359174, 0.12566370614359174, 0.12566370614359174, 0.12566370614359174, 0.12566370614359174, 0.12566370614359174, 0.12566370614359174, 0.12566370614359174, 0.06283185307179587, 0.0, 0.0, 0.0, 0.0, 0.0], "psi": [-0.0, -0.0, -0.0, -0.0, -0.0, -0.015707963267948967, -0.12566370614359174, -0.25132741228718347, -0.3769911184307752, -0.5026548245743669, -0.6283185307179586, -0.7539822368615504, -0.8796459430051422, -1.0053096491487339, -1.1152653920243767, -1.1309733552923256, -1.1309733552923256, -1.1309733552923256, -1.1309733552923256, -1.1309733552923256], "gap": 0.12566370614359174, "potential_drop": -1.1309733552923256, "atol": 1e-12, "rtol": 0}
{"style": "metal_archived", "ke": 14.399645, "z": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5, 17.5, 18.5, 19.5], "rho": [0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0], "field": [0.0, 0.0, 0.0, 0.0, 0.0, 0.90475637892602, 1.80951275785204, 1.80951275785204, 1.80951275785204, 1.80951275785204, 1.80951275785204, 1.80951275785204, 1.80951275785204, 1.80951275785204, 0.90475637892602, 0.0, 0.0, 0.0, 0.0, 0.0], "psi": [-0.0, -0.0, -0.0, -0.0, -0.0, -0.226189094731505, -1.80951275785204, -3.61902551570408, -5.42853827355612, -7.23805103140816, -9.0475637892602, -10.85707654711224, -12.66658930496428, -14.47610206281632, -16.059425725936855, -16.28561482066836, -16.28561482066836, -16.28561482066836, -16.28561482066836, -16.28561482066836], "gap": 1.80951275785204, "potential_drop": -16.28561482066836, "atol": 1e-12, "rtol": 0}
{"style": "metal_SI", "ke": 14.399645478487878, "z": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5, 17.5, 18.5, 19.5], "rho": [0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0], "field": [0.0, 0.0, 0.0, 0.0, 0.0, 0.9047564089903, 1.8095128179806, 1.8095128179806, 1.8095128179806, 1.8095128179806, 1.8095128179806, 1.8095128179806, 1.8095128179806, 1.8095128179806, 0.9047564089903, 0.0, 0.0, 0.0, 0.0, 0.0], "psi": [-0.0, -0.0, -0.0, -0.0, -0.0, -0.226189102247575, -1.8095128179806, -3.6190256359612, -5.428538453941799, -7.2380512719224, -9.047564089903, -10.857076907883599, -12.666589725864199, -14.4761025438448, -16.059426259577826, -16.2856153618254, -16.2856153618254, -16.2856153618254, -16.2856153618254, -16.2856153618254], "gap": 1.8095128179806, "potential_drop": -16.2856153618254, "atol": 1e-12, "rtol": 0}
```

### Local device replay

Run `python -m pytest python/tests/test_potential_profile.py` with the CUDA
extension to exercise both local MD drivers. The independent pin above
also ran with Python 3.12.3. Negating the charges negates every density,
field, potential and drop in each record by linearity. Use `metal_SI`
for current metal units and keep `metal_archived` for the historical table.
Check every signed bin and both drops within 1e-12 absolute, including
zero values, and field[9] within 1e-14. Compare nonzero FP64 results to
the CPU within 1e-9 relative.

For both signs and both current unit styles, the local CPU and CUDA
replays agreed in every bin and both copies of the drop. Against the
closed form, maximum absolute errors were 0 for density, 2.23e-16 or
less for field, 1.78e-15 or less for potential and 0 for the edge drop.
All expected zeros were exact. Reversing only the center potential sign
in the device sampler caused the unchanged potential assertion to fail
in both styles.

The device bins owned charges by atomic addition over the half-open window.
For bin width \(h\), divide by the current box area times \(h\) and form
\(d_i=4\pi k_e\rho_i h\). An exclusive sum gives the left field
\(L_i=\sum_{j<i}d_j\). The center field \(E_i=L_i+d_i/2\) is the
average of the linear field in that bin, so an exclusive sum of
\(-hE_i\) gives the left potential \(P_i\). Integrating over the first
half bin gives \(\psi_i=P_i-h(E_i/2-d_i/8)\). The last right edge is
\(P_i-hE_i\). Both scans therefore implement the same zero left boundary
as the closed form, with linear work in atoms plus bins and linear scratch
space in bins. Only the final sample is retrieved.

### Tolerances

| Check | Tol | Rationale |
| --- | ---: | --- |
| \(E_{\mathrm{gap}}\), \(\Psi\) drop, \(\rho\) bins | \(1\times 10^{-12}\) absolute | Exact double arithmetic of discrete scheme |
| Continuum \(E\) identity | \(1\times 10^{-14}\) absolute | Gap field with the corresponding unit constant |

### Perf

```text
perf_exempt: true
perf_exempt_reason: The independent oracle is a closed-form solution for two uniform slabs. Only the external timing comparison is exempt.
```

## Gaussian electrode response through Python MD

Oracle follows the constant-potential quadratic energy of Scalfi et al.,
PCCP **22**, 10480 (2020), [arXiv:1911.09351](https://arxiv.org/abs/1911.09351).
This is an analytic pin evaluated with CPython 3.12.3 standard-library
math. It has no reference executable to time (`perf_exempt`).

```bash
cd regressions/md/electrode-observables
python3 -B pin_electrode_response.py | python3 -B check_electrode_response.py
```

Use metal units and a 40 Å cube, unit masses and x = y = 20 Å.
Types 1 and 2 at z = 18 and 22 Å are stationary Gaussian electrodes,
initially uncharged, at 0 and 1 V with inverse widths 1 and 1.5 Å⁻¹.
No image sum, Thomas–Fermi correction, applied field or mechanical forces.
In the driven case a type 3 point charge of 0.5 e starts at z = 19 Å
with velocity 1 Å/ps along z. After drift at step s its z is
19 + 0.1(s + 1) Å. Project neutrality on the electrodes alone.

With k = 8.9875517923e9 × 1.602176634e−19 / 1e−10 in V Å/e,
convolution of two normalized Gaussians at separation r gives
b = k erf(r η₀ η₁ / hypot(η₀,η₁)) / r. Its equal-width limit at
zero distance gives a,d = k √(2/π) ηᵢ. The two eigenvalues are
(a+d ± hypot(a−d,2b))/2. Their ratio includes the coupling b.
The diagonal proxy is max(a,d)/min(a,d).

Putting (Q,−Q) into the energy gives (a+d−2b)Q²/2 minus
(Ψ₀−Ψ₁−φ₀+φ₁)Q, where φᵢ = k Σⱼ qⱼ erf(ηᵢ rᵢⱼ)/rᵢⱼ.
Minimizing fixes Q as the linear coefficient in parentheses divided
by a+d−2b. The observed |Q|/|ΔΨ| [e/V] equals 1/(a+d−2b) in vacuum.
The ion changes the ratio even at fixed differential response.

Retain the last three group-zero samples at s divisible by the stride.
For n retained samples use their mean μ and sum (Qᵢ−μ)(Qᵢ₊ₗ−μ)
over n−l pairs, dividing by n−l. Return zero for unavailable lags.
The pin uses direct finite sums. The observer stores a ring with O(1)
insertion and O(n) work per lag, caching the centered window's mean.
The spectral observer reuses a dense scratch copy and computes only
eigenvalues in O(m³) once per matrix assembly for m sites.

Compare each nonzero value to 1e−9 relative, each zero to 1e−12 absolute.
The pin prints JSON Lines including accepted indices and the retained window.
Below are the printed observables (charge in e, capacitance in e/V and
covariances in e²). Condition = 1.944092713109559 and proxy = 1.5 throughout.
C0 is also the population variance. Identical vacuum records are grouped.

```text
ion stride step Q capacitance C0 C1 C2
0 1 0-8 -0.04646120690863767 0.04646120690863767 0.0 0.0 0.0
1 1 0 -0.19878441024004548 0.19878441024004548 0.0 0.0 0.0
1 1 1 -0.18075194264916772 0.18075194264916772 8.12924718540142e-05 -8.129247185401419e-05 0.0
1 1 2 -0.16290408339300227 0.16290408339300227 0.0002145682024549552 -1.893346513625043e-09 -0.0003218485169894055
1 1 3 -0.14533916974312114 0.14533916974312114 0.00020901519516121087 -4.447678673088549e-09 -0.00031351389738447014
1 1 4 -0.12810570943732175 0.12810570943732175 0.00020182724173319207 -6.103406627942901e-09 -0.0003027286557865323
1 1 5 -0.11120650088568794 0.11120650088568794 0.00019417938745715184 -6.206901953487501e-09 -0.0002912566673818208
1 1 6 -0.09460361193082348 0.09460361193082348 0.00018706996762823234 -4.87807241275293e-09 -0.000280595195297523
1 1 7 -0.07822338467625141 0.07822338467625141 0.00018131708016046451 -2.754346265394253e-09 -0.000271970111548166
1 1 8 -0.06196077506458927 0.06196077506458927 0.0001775932349964812 -7.68550551315912e-10 -0.00026638831539361915
1 2 0 -0.19878441024004548 0.19878441024004548 0.0 0.0 0.0
1 2 1 -0.18075194264916772 0.18075194264916772 0.0 0.0 0.0
1 2 2 -0.16290408339300227 0.16290408339300227 0.00032184946366266233 -0.00032184946366266233 0.0
1 2 3 -0.14533916974312114 0.14533916974312114 0.00032184946366266233 -0.00032184946366266233 0.0
1 2 4 -0.12810570943732175 0.12810570943732175 0.0008326448257523306 -6.503455884045109e-08 -0.001248837169510815
1 2 5 -0.11120650088568794 0.11120650088568794 0.0008326448257523306 -6.503455884045109e-08 -0.001248837169510815
1 2 6 -0.09460361193082348 0.09460361193082348 0.0007775857521389114 -9.335181292803125e-08 -0.001166191924582511
1 2 7 -0.07822338467625141 0.07822338467625141 0.0007775857521389114 -9.335181292803125e-08 -0.001166191924582511
1 2 8 -0.06196077506458927 0.06196077506458927 0.0007292330754648425 -4.101826932816534e-08 -0.0010937675766586076
```

## Fixed-charge electrode totals through Python MD

The independent closed form is \(Q_e = \sum_{i:\,t_i=T_e} q_i\) in elementary
charges over owned atoms. For each distinct requested type the pin filters
the input anew and uses Python `math.fsum`. The observer visits each atom
once and stops at the first matching type. Both take at most \(O(NE)\) work
for \(N\) atoms and \(E\) electrodes. Type 11 is electrolyte and type 13 is
absent. The fourth record changes charges on the third record's Frame.
Compare every total and each entry of the zero-padded first three totals
with absolute tolerance \(10^{-12}\) e and zero relative tolerance.

Run from the repository root with the package installed.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 regressions/md/electrode-observables/pin_electrode_charge.py |
    python3 -B regressions/md/electrode-observables/check_electrode_charge.py
```

The replay defaults to `--device cpu`. Use `--device cuda` to probe the
same public entry point or `--device both` to compare independent trajectories
in FP64. A missing device implementation fails the probe. The paired replay
requires relative agreement within \(10^{-9}\) for nonzero entries. Empty
groups and padding must be exactly zero. Each sample checks every indexed
getter and the full snapshot separately from the three Frame entries.

To test sensitivity, swap entries 3 and 4 (zero-based) of the third record's
`totals` without changing `prefix`. The replay must reject the snapshot.
Separately swap entries 0 and 1 of its `prefix` alone to check Frame publication.

The pin printed these records.

```jsonl
{"python": "3.12.16", "units": "e", "types": [7, 2, 11, 7, 4, 9, 2, 1], "charges": [0.3, -0.6, 1.0, -0.1, 0.7, -0.8, 0.1, 0.4], "electrodes": [7], "totals": [0.19999999999999998], "prefix": [0.19999999999999998, 0.0, 0.0]}
{"python": "3.12.16", "units": "e", "types": [7, 2, 11, 7, 4, 9, 2, 1], "charges": [0.3, -0.6, 1.0, -0.1, 0.7, -0.8, 0.1, 0.4], "electrodes": [2, 7], "totals": [-0.5, 0.19999999999999998], "prefix": [-0.5, 0.19999999999999998, 0.0]}
{"python": "3.12.16", "units": "e", "types": [7, 2, 11, 7, 4, 9, 2, 1], "charges": [0.3, -0.6, 1.0, -0.1, 0.7, -0.8, 0.1, 0.4], "electrodes": [9, 7, 13, 1, 2, 4], "totals": [-0.8, 0.19999999999999998, 0.0, 0.4, -0.5, 0.7], "prefix": [-0.8, 0.19999999999999998, 0.0]}
{"python": "3.12.16", "units": "e", "types": [7, 2, 11, 7, 4, 9, 2, 1], "charges": [-0.4, 0.2, -1.0, 0.1, -0.9, 0.6, 0.3, -0.7], "electrodes": [9, 7, 13, 1, 2, 4], "totals": [0.6, -0.30000000000000004, 0.0, -0.7, 0.5, -0.9], "prefix": [0.6, -0.30000000000000004, 0.0]}
```

CUDA sorts the E requested IDs once with their original output indices.
Each owned atom binary-searches this table. Matching lanes in a warp
reduce by output index and atomically add their FP64 partials. Each
selected row contributes exactly once, so this computes the same sum in
O(N log(E + 1)) work per step. CUDA Python MD keeps one additional O(N)
FP64 column for fixed charges when the force column is narrower.

## Species density in a changing slab

The planar number density used for interfacial profiles (Merlet et al.,
J. Phys. Chem. C **115**, 16613, 2011) has a closed form for prescribed
layer populations. Each row below is a population divided by the current
slab volume in Å³. Average the normalized rows with equal weight, including
zeros. The pin evaluates rational numbers directly without binning positions.

Run `python3 -B regressions/md/electrode-observables/pin_species_density.py`.
Replay with `python -m pytest python/tests/test_species_density_profile.py`.
In metal units use stationary unit masses with types (7, 7, 7, 2, 7, 3),
x = (1, 2, 3, 4, 5, 6), y = 1 and z = (2, 3, 6, 5, 10, 8) Å.
On step two change the second z to 4 Å and double the x length. Bins
include the lower edge and exclude the upper edge. Type 3 is unselected.
Require exact counts and sample numbers, and relative error at most
1e-12 or absolute error at most 1e-14 Å⁻³ per density and mean entry.
Reusing the first volume on step two incorrectly gives 0.005 instead of
0.0025 Å⁻³ in the first bin of type 7.

```jsonl
{"python": "3.12.16", "sample": 1, "types": [7, 2], "edges": [2, 4, 6, 8, 10], "box": [10, 10, 12], "layers": [[2, 0, 1, 0], [0, 1, 0, 0]], "counts": [3, 1], "density": [[0.01, 0.0, 0.005, 0.0], [0.0, 0.005, 0.0, 0.0]], "mean": [[0.01, 0.0, 0.005, 0.0], [0.0, 0.005, 0.0, 0.0]]}
{"python": "3.12.16", "sample": 2, "types": [7, 2], "edges": [2, 4, 6, 8, 10], "box": [20, 10, 12], "layers": [[1, 1, 1, 0], [0, 1, 0, 0]], "counts": [3, 1], "density": [[0.0025, 0.0025, 0.0025, 0.0], [0.0, 0.0025, 0.0, 0.0]], "mean": [[0.00625, 0.00125, 0.00375, 0.0], [0.0, 0.00375, 0.0, 0.0]]}
```

## Ordered charge history and fluctuation analysis

From this directory run

```bash
python3 -B pin_electrode_capture.py | python3 -B check_electrode_capture.py --device both
```

The independent oracle uses exact fractions and the Limmer relation above.
The closed form has no reference runtime (`perf_exempt`). CPython 3.12.3
and molpy 0.20.1 reproduce these pins. For types 1 through 4 prescribe
`[q, -q, 2q, 1/8]` e with q = 2/5, 3/5, 2/5, 3/5 e. Request type 9
(absent) as well and repeat in reverse order. Check a fifth 3/5 sample
separately. For the four primary samples the mean is 0.5 e and the
centered lag products are [0.01, -0.01, 0.01, -0.01] e². The fluctuation
term at 300 K is 0.3868172707183361 e/V. This excludes integral capacitance
and the additional constant-potential response of Scalfi et al.

For each lag k subtract the retained mean from both factors and divide
the sum by M−k valid origins. The replay uses molpy per-item products,
including the last three stride-two samples of the moving-ion sequence
from `pin_electrode_response.records`. Only the prescribed charges enter MD.
The constant nine-step case checks labels [0, 2, 4, 6, 8] across different
run partitions. Reversed columns, a dropped sample and shifted labels
must each fail. Charge and capacitance absolute bounds are 1e-12, tightened
to 1e-14 for the four-sample conversion. Covariances use 1e-9 relative
except for analytic zeros (1e-12 absolute). Absent totals are exactly zero.

The observer copies G reduced totals per retained step after global
summation. Type lookup scans small lists and binary searches a sorted
(type, original column) index for large lists, preserving the summation
order per group. Capture adds O(MG) time and storage without a second
atom pass.

On CUDA, the reduction uses a sorted type index and combines matching
lanes before accumulating into double-precision totals. At device step s
divisible by stride d, threads copy disjoint columns into row
`s / d - ceil(start / d)`, where start is the first step of this run.
This counts the accepted steps preceding s even after an off-cadence
restart. The graph reads a stable descriptor containing the current
buffers. Retrieval appends only completed rows.
