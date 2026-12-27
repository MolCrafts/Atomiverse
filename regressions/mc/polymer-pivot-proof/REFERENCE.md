# Rigid pivot and canonical acceptance

This analytic case uses the public Python MC driver. Run from the repository
root with the double precision extension and matching molpy installed.

```sh
case_dir=regressions/mc/polymer-pivot-proof
python3 -B "$case_dir/pin.py" > "$case_dir/pin.jsonl"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B "$case_dir/replay.py" "$case_dir/pin.jsonl"
```

The standard-library pin records the input, inclusive seed ranges and gates.
Each seed starts a fresh frame and sampler at 300 K in metal units. The
coordinate and tag arrays follow F, P, A, B, C, D. The two orders permute
those arrays before wrapping into the 10 Å cube. Topology uses the resulting
rows, while the cut uses tags 42 → 18. All five bonds are 3 Å, so every
bond image is unique. P to D is 6 Å, so taking a direct minimum image
there would select the wrong copy.

## Geometry and axis distribution

Removing P–A leaves F and P fixed. For each moving site with unwrapped
displacement v from P, Rodrigues' formula gives its new position

$$
P + v\cos\theta + (u\times v)\sin\theta + u(u\cdot v)(1-\cos\theta).
$$

The bond-only experiment has zero harmonic energy before and after every
rotation. The output vectors A−P, B−A, C−A divided by 3 Å give the columns
of R. Check orthogonality, determinant +1, all four positions including
the independent D, and all ten distances among P and the moving sites.
The absolute bound is 1e-10 (Å for lengths), with exact fixed positions.
Repeat the first seed in the other row order outside the statistics.

Normalizing three independent standard normals gives a spherical axis.
The skew part of R gives twice the principal sine times the axis.
Near π the largest eigenvector of the symmetric part supplies its
direction, with sign chosen by the skew part. Folding negative angles
reverses the axis without changing its distribution. An unresolved
identity (skew vector norm at most 1e-12 away from the near-π branch)
fails the sample after counting. No draws are discarded.

Each coordinate is uniform on [−1,1], with even moments 1/(2n+1).
Thus the first, second and fourth powers have means 0, 1/3, 1/5 and
variances 1/3, 4/45, 16/225. Reflection gives zero cross means.
Squaring the unit norm gives 1 = 3/5 + 6 E[x²y²], hence variance 1/15
for each product in xy, yz, zx order.

## Acceptance

The second experiment uses only the F–P–A cosine angle for energy.
Its initial value is zero. With K = kBT in eV and z the projection of
the axis on the initial P–A unit vector, Rodrigues' formula gives
ΔE = K(1−z²)(1−cos θ). For independent z uniform on [−1,1] and θ
uniform on [−π,π], the beta integrals for X = ΔE/(2K) give

$$
E[X^n] = \frac{2^{2n}(n!)^2}{(2n+1)!}
          \frac{(2n)!}{2^{2n}(n!)^2} = \frac{1}{2n+1}.
$$

These moments determine the distribution on [0,1], so X has the law of
a squared uniform variate. The reverse rotation is equally probable.
The canonical Metropolis rule (Frenkel & Smit, *Understanding Molecular
Simulation*, second edition, §5.4) therefore gives

$$
p = \int_0^1 e^{-2u^2}\,du =
\sqrt{\pi/8}\,\mathrm{erf}(\sqrt{2}) = 0.5981440066613041.
$$

Use all 20,000 decisions. For each statistic in either experiment
the absolute bound is $5\sqrt{\mathrm{Var}/20000}$. The acceptance variance
is p(1−p). Check energy from the measured angle within 1e-12 eV and
require exact agreement between driver and Frame. For each accepted move,
repeat the rigid rotation and distance checks above. Only the bond-only
experiment contributes to the axis statistics because acceptance depends
on the axis. On rejection compare
the zero-trial snapshot including all block columns, box, energies and
any published force or virial fields exactly. The replay uses constant
storage with respect to the trial count.
