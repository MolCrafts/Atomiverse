# mc/metropolis

The C++ cases are archived. Run the NPT, Widom and grand-canonical Python
replays independently from the repository root.


## Reference — NPT (isothermal–isobaric) MC of the truncated-and-shifted LJ vapor

### Public replay

Run from the repository root with Python, NumPy, molpy and Atomiverse installed.
Only the second command imports the simulation packages.

```bash
python3 -B regressions/mc/metropolis/npt_volume_pin.py
python3 -B regressions/mc/metropolis/npt_volume.py
```

The first command prints the analytic pin read by the second.

```json
{
  "reference": "Frenkel & Smit 2e section 5.4, McQuarrie 12-30",
  "python": "3.12.16",
  "units": "lj",
  "N": 125,
  "sigma": 3.4,
  "epsilon": 120.0,
  "T": 180.0,
  "P": 0.09067779360879301,
  "rc": 8.5,
  "panels": 200000,
  "B2": -69.9661170553623,
  "B2_reduced": -1.7801271385956217,
  "quadrature_difference": 0.0,
  "signature": 1985.0505050505049,
  "mean": 241370.59900444333,
  "competing_mean": 239385.5484993928,
  "width": 22282.136656024693,
  "initial_volume": 212406.12712391012,
  "dv_max": 21588.842685751133
}
```

### Volume measure and reference moments

Frenkel & Smit, *Understanding Molecular Simulation* (2nd ed., 2002),
§5.4, eqs. 5.4.7 and 5.4.11 give the weight
V^N exp[−(U + PV)/T] in scaled coordinates with k_B = 1. For a proposal
uniform in V, reject V′ ≤ 0. Otherwise scale the box and positions by
(V′/V)^(1/3) and accept with probability
min(1, exp[−(ΔU + PΔV)/T + N ln(V′/V)]). A symmetric translation uses
min(1, exp[−ΔU/T]).

Integrating the ideal weight over volume gives a gamma law of shape N+1
and scale a = T/P. The exact ideal mean is (N+1)a and the standard deviation
is √(N+1)a. The extra one comes from integration. The move exponent stays N.

For the dilute vapor we use the archived first-order estimate
μ = (N+1)a + NB₂ from P = ρT(1 + B₂ρ + …) (McQuarrie,
*Statistical Mechanics*, eqs. 12-25 and 12-30). The pin integrates
B₂ = −2π ∫₀^rc expm1(−u(r)/T) r² dr by composite Simpson quadrature
with 200000 panels and checks the result against 400000 to 1e−12 relative.
Below rc, u(r) = 4ε[(σ/r)^12 − (σ/r)^6] minus its unshifted value at rc.
Above rc the potential vanishes. Both integrand endpoints are zero.

### Acceptance checks

- Both cumulative acceptance fractions must exceed 0.01.
- Require |mean − μ| ≤ 3 SE + 0.002 μ and separately
  |mean − μ| < |mean − (Na + NB₂)|. A tie fails.
- Require |population width / (√(N+1)a) − 1| ≤ 0.15.
- At every sample require 125 atoms, the expected trial count and a finite
  positive Frame volume matching `current_volume()` within 1e−10 relative.
- Recompute the final exported Frame using a fresh `Evaluate` and require
  |current_energy − E| ≤ 1e−9 |E| + 1e−12. The archived observation of
  zero difference was stronger than this executable bound.

The replay rejects nonfinite results and checks that frozen volumes at μ,
a mean at the competing prediction with SE = a/3, and a unit energy error
each fail only their respective gate.

Until 2026-07-28 the MC plan let `atom_modify
sort` renumber frame rows *inside* a trial; `mc::Transaction` records its
changeset by row, so a rejected move then spliced a saved row over an
unrelated atom. Two atoms landed on top of each other, the chain's reference
energy stayed at −0.109 eV while the configuration it held was worth
+20 091 eV, and every subsequent trial was rejected against an overlap the
sampler could not see. The chain froze at trial ~15 000 of 340 000 with no
error, no NaN, and a plausible-looking ⟨V⟩ 1.24 % off the prediction. See
`tests/cpu/montecarlo/test_mc.cpp`.

### State point

Use explicit `lj` units with k_B = 1 throughout. The numerical values are
ε = 120, σ = 3.4, T = 180, P = 0.0297 ε/σ³ and mass = 39.948.
Start at V = 0.88 μ with seed 1337, lattice sites at cell centers and
neighbor skin 1.0. The same handle advances ten trials per exported sample.

| Quantity | Value |
|---|---|
| Potential | LJ 12-6, cut AND shifted at r_c = 2.5σ |
| ε, σ | 120, 3.4 |
| T* | 1.5 (supercritical) |
| N | 125 (5³ simple-cubic start) |
| P* = Pσ³/ε | 0.0297 (targets ρσ³ ≈ 0.02) |
| Moves | 50% single-particle translation (0.4σ), 50% volume (δV = ⟨V⟩/√N) |
| Chain | 20 000 equilibration + 400 000 production trials |

Accumulate deviations from μ to limit cancellation. The population width
uses all 40000 samples. For the mean, group them into 40 consecutive batches
of 1000 to account for serial correlation. With batch means mᵢ and overall
mean m, SE = √[Σ(mᵢ − m)² / (39 × 40)]. The 0.2% allowance covers truncation
of the virial series.


## Reference — Widom hard-sphere free volume

### Formula

Widom (1963), *J. Chem. Phys.* **39**, 2808, DOI 10.1063/1.1734110:

\[
\mu_{\mathrm{ex}} = -k_B T \ln\langle e^{-\beta\Delta U}\rangle
\]

Fixed host: one hard sphere of diameter \(\sigma\) at the origin in a cubic
cell of edge \(L>2\sigma\) (exclusion ball does not wrap into itself).
Test particle overlaps if \(r<\sigma\):

\[
P_{\mathrm{insert}} = 1 - \frac{4\pi\sigma^3}{3L^3}\,,
\qquad
\mu_{\mathrm{ex}} = -k_B T\ln P_{\mathrm{insert}}.
\]

This is a **snapshot** free-volume golden (not bulk HS fluid CS μ).

### Parameters

| Quantity | Value |
|---|---|
| σ | 2.0 Å |
| L | 12.0 Å |
| T | 298.15 K |
| n_trials | 500000 |

### Pass

| Quantity | Tolerance |
|---|---|
| ⟨e⟩ vs \(P_{\mathrm{insert}}\) | 0.005 absolute |
| μ_ex vs analytic | \(0.002\,k_B T\) |


### Public Python snapshot pin

Run `python -B regressions/mc/metropolis/widom_snapshot.py` with the MC
extension and matching molpy. This replay uses the numerical parameters above
as reduced LJ quantities with $k_B=1$, seed 20260723. The one-host weights
are Bernoulli with mean $p=P_{\mathrm{insert}}$. Require exactly $M=500000$
attempts, overlaps included, and an absolute mean error at most
$5\sqrt{p(1-p)/M}$, tighter than 0.005. Require an absolute chemical
potential error below $0.002 T$. The control uses exclusion distance 1
instead of 2 and must fail the mean gate. An empty host has unit weight and
zero excess potential exactly.

Reproduce the analytic pin independently with Python's standard library.

```bash
python3 -B -c 'import json,math,sys; L=12.0; sigma=2.0; T=298.15; M=500000; p=1-4*math.pi*sigma**3/(3*L**3); se=math.sqrt(p*(1-p)/M); print(json.dumps(dict(reference="Widom 1963 DOI 10.1063/1.1734110",python=sys.version.split()[0],units="lj",ideal_avg=1.0,ideal_mu=0.0,L=L,sigma=sigma,T=T,trials=M,seed=20260723,p=p,se=se,lower=p-5*se,upper=p+5*se,mu_ex=-T*math.log(p),mu_abs_tol=0.002*T)))'
```

```json
{"reference": "Widom 1963 DOI 10.1063/1.1734110", "python": "3.12.16", "units": "lj", "ideal_avg": 1.0, "ideal_mu": 0.0, "L": 12.0, "sigma": 2.0, "T": 298.15, "trials": 500000, "seed": 20260723, "p": 0.9806074527556186, "se": 0.00019502039050189535, "lower": 0.9796323508031091, "upper": 0.981582554708128, "mu_ex": 5.838686236569438, "mu_abs_tol": 0.5962999999999999}
```

## Reference — μVT (grand-canonical) MC of the truncated-and-shifted LJ vapor

### What is checked

⟨N⟩ from grand-canonical Monte Carlo at two activities, against the **exact
Mayer activity expansion** of the same potential:

ρ(z) = z + 2·b₂·z² + O(z³) = z − 2·B₂(T)·z² + O(z³)

- T. L. Hill, *An Introduction to Statistical Thermodynamics* (Dover 1986),
  §15-3, eq. (15-24): the activity expansion ρ = Σ_j j·b_j·z^j with b₁ = 1 and
  b₂ = −B₂.
- D. A. McQuarrie, *Statistical Mechanics* (University Science Books 2000),
  eq. (12-30): B₂(T) = −2π ∫₀^∞ [e^{−βu(r)} − 1] r² dr.
- The μVT acceptance rules themselves are Frenkel & Smit, *Understanding
  Molecular Simulation* (2nd ed. 2002), §5.6.1, Algorithms 13–14, with the
  activity z ≡ e^{βμ}/Λ³ (their eq. 5.6.9) and Λ = h/√(2πmk_BT).

Matching ⟨N⟩(z) at **two** activities pins the full μVT machinery
quantitatively — the V/(Λ³(N+1)) and Λ³N/V prefactors, the μ convention, the
thermal de Broglie wavelength, the variable-N frame bookkeeping, and
insert/delete rollback. This is the "⟨N⟩ response to μ must satisfy the
analytic μVT relation" detailed-balance criterion of the spec.

### Why an analytic reference and not a NIST state point

The engine's `PairLJCut` is **cut-and-shifted** (energy shift at r_c, no tail
correction). The NIST SRSW μVT benchmarks are computed for r_c = 3σ **with
long-range corrections** (or with *linear-force* shifting), i.e. a different
Hamiltonian — those numbers do not apply to this potential. Rather than
silently compare across conventions, B₂ is evaluated by quadrature **for
exactly the sampled potential** (u_s(r) = u_LJ(r) − u_LJ(r_c), zero beyond
r_c), making the reference convention-exact. Simpson quadrature with 2·10⁵
panels is converged far below the statistical tolerance.

### State points

| Quantity | Value |
|---|---|
| Potential | LJ 12-6, cut AND shifted at r_c = 2.5σ |
| ε/k_B, σ | 120 K, 3.4 Å (argon-flavoured) |
| T* | 1.5 (supercritical — no phase boundary anywhere near) |
| Box | L = 12σ, V = 1728σ³ |
| z·σ³ | 0.010 and 0.030 (⟨N⟩ ≈ 18 and 57) |
| Moves | 50% single-particle translation, 50% insert/delete |

### Tolerance

After 50,000 equilibration trials, record the population every ten trials
for 40,000 samples. For mean M and population variance S² = mean(N²) − M²,
use the archived correlation estimate SE = √(S²/40000) √(1 + M/10).
Each chain must satisfy both checks independently.

- |M − Npred| ≤ 5 SE + A, with Npred = 1728 (z* − 2 B₂* z*²).
- Cumulative insertion and deletion acceptance ratios must each exceed 0.01,
  including equilibration.

The allowance A = 7.5 B₂*² z*³ V* accounts for the first omitted term
3 b₃ z³ V. The archive uses |b₃| ≤ 2.5 B₂² from b₃ = 2 b₂² − B₃/2
(Hill §15-3), with B₂*² ≈ 3.17 and B₃* ≈ +2 at this temperature.

### Generate the pins and replay the chains

With Python, molpy and Atomiverse with MC enabled, run

```sh
python -B regressions/mc/metropolis/gcmc_population_pin.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B regressions/mc/metropolis/gcmc_population.py
```

The first command needs only the Python standard library. Python 3.12.3
gave B₂* = −1.7801271385956514 with 200,000 Simpson panels and
−1.78012713859563 with 400,000 (required relative agreement 1e−12).
The pins use the first value. In the archived `lj` convention k_B = h = mvv2e = 1,
m = 39.948 and T = 180, so Λ = 0.0047046388726666956 and the total chemical
potential is μ = T log((z*/σ³) Λ³).

| z* | μ | Npred | A | Initial N | Seed |
|---|---|---|---|---|---|
| 0.010 | −4383.740748487518 | 17.895211939098658 | 0.041068330079159054 | 14 | 97 |
| 0.030 | −4185.990536527259 | 57.37690745188791 | 1.1088449121372943 | 45 | 98 |

The second command starts each chain on a simple cubic lattice at
floor(0.8 Npred). Each public `GCMC` driver keeps one Frame between calls
to `run`. The translation limit is 0.4σ and the neighbor skin is 1.0.
Each JSON line reports one chain. A translation-only control repeats each
seed and schedule with exchange disabled. It must keep its initial population,
make zero exchange attempts and miss the population bound. Expect
`"passed": false` for both controls. An incomplete run or nonfinite result
fails the replay even for a control.

## Widom insertion with a shifted Lennard-Jones ghost

From the repository root, generate the reference and replay the public API.

```bash
python -B tools/openmm_oracle/pin_widom.py tools/openmm_oracle/inputs/widom.json --platform Reference > regressions/mc/metropolis/widom_lj.jsonl
python -B regressions/mc/metropolis/widom_snapshot.py --cuda
```

Omit `--cuda` for CPU alone. The deck records the first three MT19937-64
draws for seed 1, the host coordinates and the expected minimum-image
offsets. The site is the vector of draws divided by $2^{64}$ and multiplied
by the box length. Use one nm and one kJ/mol per reduced length and energy
unit. OpenMM 8.6.1.dev-b399af4 evaluates a periodic CustomNonbondedForce
with one ghost–host interaction group, switching and long-range correction
disabled. Its potential energy is the insertion energy directly.

For one trial require $\mu_{ex}=\Delta U$ within 1e-14 relative for a single
pair and 1e-9 for multiple hosts, with exact zero at the cutoff. The unshifted
energy must fail the same comparison inside the cutoff. Compare the mean
weight with $\exp(-\Delta U/T)$ and both outputs between devices within
1e-9 relative. The replay also checks the analytic hard-sphere pin above.

For batched CPU snapshots, link host rows by periodic cell once and visit
only the neighboring cells for each site. Any pair inside the cutoff lies
in the same or an adjacent cell along each axis, including across a face.
For $N$ hosts, $M$ trials and mean neighborhood population $k$, this takes
$O(N + Mk)$ work and $O(N)$ extra space. Single trials, boxes where every
cell is a neighbor and allocation-free observer launches scan rows directly.

The CUDA snapshot uses the CPU seed stream and sorts private coordinates
by periodic cell on the device. The bin width is at least the interaction
range unless the entire axis fits in one bin. Each trial visits up to 27 distinct
bins. When the estimated neighborhood contains at least 32 hosts, a warp
shares the bins and votes on overlaps. Otherwise each thread handles a trial.
Hard spheres use integer success counts. The host fills a pinned staging
buffer in seed order and uploads into alternating device buffers. A separate
stream evaluates the previous batch while the next one is generated and
copied. This bounds trial storage independently of the number of attempts.
For $d \leftarrow d - L\,\mathrm{round}(d/L)$ and $u=(\sigma/|d|)^6$,
sum $4\epsilon(u^2-u)$ minus its cutoff value strictly inside the cutoff.
A coincidence or a hard-sphere overlap contributes zero weight.
For finite trials retain the minimum energy $m$ and
$S=\sum_i\exp((m-\Delta U_i)/T)$. To combine batches rescale each sum by
$\exp((m_{new}-m_{old})/T)$ before addition. Counting all $M$ attempts
gives $\mu_{ex}=m-T\log(S/M)$ even when the mean weight rounds to zero
or infinity. With no finite trial the mean is zero and the potential is NaN.
For $N$ hosts the fixed-width radix sort and range table cost $O(N)$.
Insertion costs $O(M)$ at fixed bulk density and cutoff with bounded
mean cell occupancy, or $O(MN)$ if all hosts share one bin.
