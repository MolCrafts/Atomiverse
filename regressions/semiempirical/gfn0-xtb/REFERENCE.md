# semiempirical/gfn0-xtb

## Public GFN0 energy, EEQ charges and analytic forces

The standalone `public.cpp` client links against `atomiverse` with C++20.
The older sections below describe archived cases from the retired runner.
To refresh the external pins offline and run the client from the project root
with xTB 6.8.0 on PATH and XTBPATH pointing to its parameter directory, use

```bash
cases=(tools/tb_oracle/inputs/xtb/{ch3oh_gfn0,h2o_gfn0_offeq_grad,nh3_gfn0_offeq_grad,formamide_gfn0_offeq_grad,nh4_gfn0_grad})
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 tools/tb_oracle/pin_gfn0.py "${cases[@]}"
verify_gfn0 "${cases[@]}"
```

Each directory holds `mol.xyz` in Å and `xtb-6.8.0.pin`. The first two
lines identify the program, version, case, atom count, charge and energy
in Eh. Each following atom row preserves XYZ order and gives the element,
`xtbout.json` partial charge [e] and signed `gradient` triple [Eh/bohr].
The remaining lines reproduce the command, printed energy breakdown and
electronic temperature. Occupations printed at 300 K are integer for these
closed-shell cases.

| xTB 6.8.0 case | Net charge [e] | TOTAL ENERGY [Eh] |
|---|---:|---:|
| Methanol | 0 | -7.597234517339 |
| Water | 0 | -4.366816418333 |
| Ammonia | 0 | -4.573133309834 |
| Formamide | 0 | -9.981047570876 |
| Ammonium | +1 | -3.343754380338 |

In xTB v6.8.0, `src/peeq_module.f90` (`peeq`) calls
`src/xtb/eeq.f90` (`chargeEquilibration`) after the D4 calculation.
These constrained charges shift the Hamiltonian and populate `wfn%q`,
printed by `src/main/json.F90`. The separate D4 charges stay internal.
The XYZ conversion uses the shared Bohr length, consistent with the
coordinates printed in the gradient file. The fitted Hamiltonian retains
its own eV conversion.

The client runs `cpu::Evaluate::run` in metal units, first on displaced
coordinates and then on the pin geometry, in both energy-only and force
modes. Absolute limits are 1e-3 eV for total energy, 1e-7 e per charge
(xTB prints eight decimals) and 1e-4 eV/Å per signed force component,
including zeros. The archived comparison convention is
`F = -gradient * 27.211386245988 / 0.52917726`. Charge sums must agree
within 1e-10 e and net forces within 1e-9 eV/Å per axis. Energy-only calls
start with zero forces. Disabling force retrieval on the driver preserves
the input force columns. Disabling forces on the method leaves the driver’s
zeroed accumulators unchanged. The client also checks the 6.7.1 methanol energy
and water energy and force pins below. Halving the GFN0 BJ damping
parameter a2 from 4.6 to 2.3 in a disposable build must break the methanol
energy or force comparison.


### Python replay

With the semiempirical Python extension and matching molpy installed, run
from the repository root against the checked-in pins.

```bash
cases=(tools/tb_oracle/inputs/xtb/{ch3oh_gfn0,h2o_gfn0_offeq_grad,nh3_gfn0_offeq_grad,formamide_gfn0_offeq_grad,nh4_gfn0_grad})
python regressions/semiempirical/gfn0-xtb/public.py "${cases[@]}"
# With a CUDA extension and device
python regressions/semiempirical/gfn0-xtb/public.py --cuda "${cases[@]}"
```

Each device uses an independent Frame and a concrete `av.GFN0(device=...)`.
The client compares `last_energy()` with the Frame energy and copies each
result before reuse. For both geometries and both force settings, `--cuda`
reports two checks per observable. Every component must meet
`abs(CUDA - CPU) <= 1e-9 * abs(CPU)`, including exact agreement at zero.
The separate C++ check allows an additional absolute 1e-12 in metal units.
A failure of either check makes the replay fail.

The client reuses one `Evaluate` per molecule and device, displaces the first atom by
0.025 Å along x and restores it, and seeds every charge with 42 e before
each call. It applies the same absolute limits above to the restored
geometry and checks conservation at both geometries. Switching off
`with_forces` must clear the previous forces. To check the energy gate,
change only the total on line 2 of a scratch copy of the methanol pin
to −7.5 Eh and pass the copied case directory to the client.

For a molecule with a common coordinate on any Cartesian axis, reflection
in that plane preserves the Hamiltonian and overlap. In the s,p basis
only the p orbital along that axis changes sign. The occupied density and
energy-weighted density are block diagonal in reflection parity, so the
CPU gradient omits opposite-parity orbital pairs. Finding the planes takes
a linear scan. The pair test is constant time and uses exact coordinate
equality. In particular, all three water z forces vanish for both in-plane
geometries, without a force threshold.

For CPU overlap screening, a primitive pair with exponents \(a,b\)
has a common factor \(\exp[-abR^2/(a+b)]\) in both its overlap and
gradient. Beyond exponent 80 this factor is below \(2\times10^{-35}\).
The fixed s and p basis contributes at most cubic powers of distance
to the derivative. Both contractions omit these terms. Using the minimum
exponent in each orbital gives a conservative check for the whole pair.
This keeps the quadratic orbital pair traversal but avoids evaluating
Gaussian products at long range. EEQ and dispersion retain their own
distance dependence. The larger case below checks the resulting energy
and gradient against the same xTB limits.

The larger gradient input follows `benchmarks/perf/semiempirical/gfn0_water.h`.
Repeat the pinned planar water at offsets
`4 * (i % 4, (i // 4) % 4, i // 16)` Å for zero-based indices 0 through
255, in O/H/H order. Use an isolated neutral singlet, the xTB command
above with `--norestart`, and check that all occupations at 300 K are
zero or two. Each calculation solves one occupied subspace without SCC.
Compare the xTB internal SCF wall time with the public Python
`driver.run(frame)` call including Frame exchange.

### CUDA comparison and algorithm

Compile the same client as CUDA C++20 and link it with the CUDA build of
`atomiverse`. This enables a second public driver, `cuda::Evaluate`, for
the same arguments. The comparison uses FP64 and checks both drivers
against each pin. At the displaced and original coordinates it also checks
energy, charges and every signed force against CPU with
\(|x_\text{CUDA}-x_\text{CPU}| \le 10^{-12} + 10^{-9}|x_\text{CPU}|\)
in eV, e and eV/Å respectively. The absolute term covers numerical zeros.
The client alternates displaced and original geometries twice. Before each
call it replaces every input charge with 99 e. It disables forces separately
on the method and on the CUDA driver, then enables both. The JSON output
reports maximum absolute differences in energy, charge and force order.
For timing, use the separate `semiempirical.gfn0-forces.{cpu,cuda}` cases
with `fresh` or `reuse`. Size counts water molecules (three atoms, eight AOs).

The device uses directed atom pairs. Each row owns the derivative on its
atom and contributes half the symmetric pair energy. Hamiltonian and D4
charges solve separate bordered systems \(Jq=x\), each with its own
charge constraint, pivoted LU factors and response. For a scalar contribution
\(E(q)\), solving \(J^T\lambda=\partial E/\partial q\) yields the response
\(\lambda^T(dx-dJ\,q)\) by differentiating the constraint. Symmetry permits
reusing the same factors. The stationary electrostatic term adds
\(q^T dJ\,q/2-q^T dx\). This avoids forming the full charge Jacobian.

A warp contracts each AO pair using the CPU Gaussian primitives. Cholesky
\(S=LL^T\) gives the symmetric problem \(L^{-1}HL^{-T}U=U\varepsilon\)
and \(C=L^{-T}U\). Up to 32 AOs the solver uses sorted batched Jacobi.
For larger orders the shared CUDA linalg solver distributes disjoint Jacobi
rotations across a cooperative grid. Sorted eigenvectors stay in the density
buffer and the input Hamiltonian storage becomes the density workspace.

Above the shared-memory Jacobi limit, only the occupied projector is
needed. For \(F=L^{-1}HL^{-T}\), seed \(X=(I-F/\|F\|_1)/2\).
Following Niklasson’s trace-correcting SP2 algorithm, square \(X\) when
its trace exceeds the occupied count and use \(2X-X^2\) otherwise.
Both polynomials preserve eigenvalue order on [0,1]. Near the target
trace alternate the polynomials to control roundoff. After 36 symmetric
products, require a trace error at most \(10^{-10}\) and each entry of
\(X^2-X\) within \(2\times10^{-14}\) of zero. Otherwise the device runs
Jacobi and takes \(X=U_o U_o^T\) from the sorted occupied vectors.
In either case \(2\mathrm{tr}(FX)\) sums the doubly occupied energies,
and transforming \(2X\) and \(2FX\) by \(L^{-T}(\cdot)L^{-1}\) gives
the same densities as xtb’s occupied orbital sums. The products take
cubic work and quadratic storage.

A second contraction evaluates \(\mathrm{tr}(P\,dH-W\,dS)\) from the
occupied density and energy-weighted density. The charge and coordination
derivatives feed the radial contractions. With fixed basis size per atom,
pair work and storage are quadratic and the dense solves and each Jacobi
sweep are cubic in atom count.

## Reference — methanol GFN0-xTB energy vs xtb

```text
oracle: xtb
oracle_version: 6.7.1
```

### Method

GFN0-xTB (non-self-consistent first-order xTB):

1. Erf coordination number (k=7.5, cut maxCN=8)
2. Electronegativity-equilibration (EEQ) charges and isotropic electrostatics
3. CN- and charge-shifted EHT Hamiltonian; Slater overlap via STO-nG
4. One generalized eigenproblem \(H C = S C\varepsilon\), integer occupation
5. Classical repulsion, two-body D4(BJ) with GFN0 damping, polar-bond SRB

Reference: Pracht, Caldeweyher, Ehlert, Grimme, ChemRxiv (2019),
DOI 10.26434/chemrxiv.8326202.v1. **Not** DFTB+; **not** OpenMOPAC;
**not** GFN2 (the on-disk `ch3oh_gfn2` transcript is a different Hamiltonian).

For the CPU EHT force contribution, let \(Jz=x\) be the constrained
EEQ solve, including the charge multiplier in \(z\). Solve
\(J^T\lambda=(\partial E_{\rm EHT}/\partial q,0)\) with the same pivoted
LU factors. Differentiating the charge equation gives the energy derivative
\(-\lambda^T[(\partial J)z-\partial x]\) for each nuclear coordinate.
After factorization this takes quadratic work for the solve and all
contractions, avoiding the cubic product for the full charge Jacobian.
The stationary electrostatic derivative and D4 charge model are separate.

### Offline oracle run

Binary: xtb 6.7.1 (`xtb/6.7.1-gcc-2025b-eb` on the pin host; compiled
2026-06-09). Command:

```text
XTBPATH=.../share/xtb OMP_NUM_THREADS=1 \
  xtb mol.xyz --gfn 0 --chrg 0 --uhf 0 --acc 1.0
```

Twin: `tools/tb_oracle/inputs/xtb/ch3oh_gfn0/` (`mol.xyz` + `xtb.out.txt`).
Nothing is executed at ctest time.

| Quantity | Value | Unit |
| -------- | ----- | ---- |
| Total energy | **−7.597234498685** | Eh |
| H0 (EHT) | −7.632347129465 | Eh |
| Repulsion | +0.079267751055 | Eh |
| Electrostatics (IES) | −0.030781820638 | Eh |
| Dispersion (D4) | −0.000545824477 | Eh |
| Short-range corr. | −0.012827475160 | Eh |
| Wall (xtb, 1 thread) | 0.009 | s |

### Geometry

Gas-phase methanol, charge 0, singlet. Cubic box 30 Å (isolation only).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| C    | 0.0000 | 0.0000 | 0.0000 |
| O    | 1.4270 | 0.0000 | 0.0000 |
| H    | −0.3639 | 1.0297 | 0.0000 |
| H    | −0.3639 | −0.51485 | 0.89175 |
| H    | −0.3639 | −0.51485 | −0.89175 |
| H    | 1.7505 | 0.0000 | 0.9059 |

### Pins

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| \(E\) | **−7.597234498685** | Eh | \(1\times10^{-3}\) eV |

**Tolerance rationale.** \(1\times10^{-3}\) eV is the family floor used on
absolute TB energy pins in this loop. xtb prints \(10^{-12}\) Eh
(\(\approx 3\times10^{-11}\) eV). Observed residual on the pin host:
\(|E_{\mathrm{ATV}}-E_{\mathrm{pin}}| \approx 3.6\times10^{-8}\) eV
(\(1.3\times10^{-12}\) Eh).

### Perf

xtb wall **0.009 s** (1 thread, cold). ATV wall **0.58 ms** on the same
geometry in the regression binary → \(T_{\mathrm{atv}}/T_{\mathrm{xtb}}
\approx 0.065 \le 10\).


## Reference — off-eq water GFN0-xTB analytic forces vs xtb

```text
oracle: xtb
oracle_version: 6.7.1
```

### Method

GFN0-xTB nuclear gradient of the Pracht 2019 non-SCC energy

\[
E = E_{\mathrm{H0}} + E_{\mathrm{rep}} + E_{\mathrm{IES}} + E_{\mathrm{D4}} + E_{\mathrm{SRB}}
\]

already shipped by `reg_gfn0-beyond-toy`. Forces are the **closed-form**
\(\mathbf{F}=-\nabla E\) (Hellmann–Feynman + Pulay + EEQ/CN chains + pair
repulsion + two-body D4 + SRB). The 6N central-FD product path is deleted.

Reference: Pracht, Caldeweyher, Ehlert, Grimme, ChemRxiv (2019),
DOI 10.26434/chemrxiv.8326202.v1. Gradient module boundary: pprcht/gfn0
(`build_dSH0`, `chargeEquilibration`, `gfn0_repulsion`, `gfn0_shortranged`).
**Not** DFTB+; **not** OpenMOPAC; **not** GFN2.

### Offline oracle run

Binary: xtb 6.7.1 (`xtb/6.7.1-gcc-2025b-eb` on the pin host). Command:

```text
XTBPATH=.../share/xtb OMP_NUM_THREADS=1 \
  xtb mol.xyz --gfn 0 --chrg 0 --uhf 0 --acc 1.0 --grad
```

Twin: `tools/tb_oracle/inputs/xtb/h2o_gfn0_offeq_grad/`
(`mol.xyz` + `xtb.out.txt` + `gradient.txt`). Nothing is executed at ctest
time. xtb prints \(\nabla E\) [Eh/a0]; ATV stores \(F=-\nabla E\) [eV/Å]
with \(a_0=0.52917726\) Å (GFN0) and \(1\,\mathrm{Ha}=27.211386245988\) eV.

| Quantity | Value | Unit |
| -------- | ----- | ---- |
| Total energy | **−4.366816412151** | Eh |
| \(\|\nabla E\|\) | 0.007179285426 | Eh/a0 |
| Wall (xtb, 1 thread) | 0.007 | s |

#### xtb \(\nabla E\) [Eh/a0] (`gradient` file)

| Atom | \(\partial E/\partial x\) | \(\partial E/\partial y\) | \(\partial E/\partial z\) |
| ---- | ------------------------- | ------------------------- | ------------------------- |
| O | −3.4755123224283e−4 | −9.4449534348479e−4 | ~0 |
| H1 | −3.8500960780473e−3 | +3.4420757341719e−3 | ~0 |
| H2 | +4.1976473102901e−3 | −2.4975803906871e−3 | ~0 |

### Geometry

Gas-phase water, charge 0, singlet, **off equilibrium** so \(|F|\neq 0\).
Cubic box 20 Å (isolation only).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| O    | 0.00  | 0.00  | 0.00  |
| H    | 0.96  | 0.00  | 0.00  |
| H    | −0.24 | 0.93  | 0.00  |

### Pins

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| \(E\) | **−4.366816412151** | Eh | \(1\times10^{-3}\) eV |
| \(F_{O,x}\) | **+0.017871801258** | eV/Å | \(1\times10^{-4}\) |
| \(F_{H1,y}\) | **−0.176998634239** | eV/Å | \(1\times10^{-4}\) |

\(F = -\nabla E \times (27.211386245988\,\mathrm{eV/Eh}) / 0.52917726\,\mathrm{Å}\).

**Tolerance rationale.** Energy floor is the family \(10^{-3}\) eV TB pin.
Force tol \(10^{-4}\) eV/Å is well above xtb's printed \(10^{-16}\) Eh/a0
noise on \(F_z\). Measured on the pin host (Release, `OMP_NUM_THREADS=1`):
\(|E_{\mathrm{ATV}}-E_{\mathrm{pin}}|=3.4\times10^{-8}\) eV,
\(|F_{O,x}-F_{\mathrm{pin}}|=2.6\times10^{-6}\) eV/Å,
analytic vs energy FD \(6.5\times10^{-7}\) eV/Å at \(h=10^{-4}\) Å.

Water has no SRB term (H is outside Z∈[5,9]). Methanol SRB + C–O is covered
by the energy pin `reg_gfn0-beyond-toy` plus the unit FD identity on this
off-eq water (EHT + EEQ + repulsion + D4).

### Perf

xtb wall **0.007 s** (1 thread). ATV wall **0.645 ms** →
\(T_{\mathrm{atv}}/T_{\mathrm{xtb}}\approx 0.092\le 10\). Analytic path is
one EEQ + one diagonalization (replaces 18 energy solves).


## Reference — water GFN0-xTB FD Hessian vs xtb

```text
oracle: xtb
oracle_version: 6.7.1
```

### Method

GFN0-xTB nuclear Hessian of the Pracht 2019 non-SCC energy, assembled as a
**6N central finite difference of the already-shipped analytic gradient**
(\(h = 10^{-3}\) Å, `cpu::vib::Hessian` + `cpu::semiempirical::GFN0` with
`with_forces = true`). Not a closed-form \(\partial^2 E/\partial R_i\partial R_j\)
kernel; not GFN1/2; not `libxtb`.

Reference: Pracht, Caldeweyher, Ehlert, Grimme, ChemRxiv (2019),
DOI 10.26434/chemrxiv.8326202.v1. xtb 6.7.1 `--hess` is the same numerical
shape (analytic G, numerical H; step 0.005 Bohr). **Not** DFTB+; **Not**
OpenMOPAC.

### Offline oracle run

Binary: xtb 6.7.1 (`xtb/6.7.1-gcc-2025b-eb` on the pin host). Command:

```text
XTBPATH=.../share/xtb OMP_NUM_THREADS=1 \
  xtb mol.xyz --gfn 0 --chrg 0 --uhf 0 --acc 1.0 --hess
```

Twin: `tools/tb_oracle/inputs/xtb/h2o_gfn0_hess/`
(`mol.xyz` + `xtb.out.txt` + `hessian.txt` + `vibspectrum.txt`). Nothing is
executed at ctest time. xtb prints \(H\) [Eh/a0²] and projected ω [cm⁻¹];
ATV stores \(H\) [eV/Å²] with \(a_0=0.52917726\) Å (GFN0) and
\(1\,\mathrm{Ha}=27.211386245988\) eV.

| Quantity | Value | Unit |
| -------- | ----- | ---- |
| Total energy | **−4.366816412151** | Eh |
| \(\omega\) (projected) | **1563.14, 3497.87, 3505.03** | cm⁻¹ |
| \(H_{O_x,O_x}\) | **0.4793058695** | Eh/a0² |
| xtb Hessian step | 0.005 | Bohr |
| Wall (xtb printed, 1 thread) | 0.007 | s |
| Wall (`/usr/bin/time`) | 0.02 | s |

xtb reports “incompletely optimized geometry” (same off-eq water as
`reg_gfn0-xtb-forces`); all three vibrational eigenvalues are real.

### Geometry

Gas-phase water, charge 0, singlet. Cubic box 20 Å (isolation only).
Same Cartesian as `reg_gfn0-xtb-forces`.

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| O    | 0.00  | 0.00  | 0.00  |
| H    | 0.96  | 0.00  | 0.00  |
| H    | −0.24 | 0.93  | 0.00  |

### Pins

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| \(E\) | **−4.366816412151** | Eh | \(1\times10^{-3}\) eV |
| \(\omega_1\) (bend) | **1563.14** | cm⁻¹ | 10 |
| \(\omega_2\) (sym stretch) | **3497.87** | cm⁻¹ | 10 |
| \(\omega_3\) (asym stretch) | **3505.03** | cm⁻¹ | 10 |
| \(H_{O_x,O_x}\) | **46.57588** | eV/Å² | 0.2 |

\(H[\mathrm{eV}/\mathrm{Å}^2] = H[\mathrm{Eh}/a_0^2]\times 27.211386245988 / (0.52917726)^2\).

**Tolerance rationale.** Energy floor is the family \(10^{-3}\) eV TB pin
(same geometry as `reg_gfn0-xtb-forces`). Frequency / Cartesian-\(H\) tols
absorb the FD-step mismatch (xtb \(0.005\,a_0 \approx 0.00265\) Å vs ATV
\(10^{-3}\) Å) plus IUPAC-2013 vs xtb isotope masses (\(\sim 0.3\,\mathrm{cm}^{-1}\)
on H stretches). Measured on the pin host (Release, `OMP_NUM_THREADS=1`):
\(|E_{\mathrm{ATV}}-E_{\mathrm{pin}}|=3.4\times10^{-8}\) eV,
\(\Delta\omega = 0.05/2.73/1.87\) cm⁻¹,
\(|H_{O_x,O_x}-H_{\mathrm{pin}}|=3.8\times10^{-2}\) eV/Å².
Structural gates: 9×9 finite symmetric Hessian, nonlinear rotor, 3 real
modes, \(n_{\mathrm{imag}}=0\).

### Perf

xtb process wall **0.02 s** (1 thread; `/usr/bin/time` of `--hess`). ATV
`Hessian::run` wall **~1.2 ms** →
\(T_{\mathrm{atv}}/T_{\mathrm{xtb}}\approx 0.06\le 10\).
