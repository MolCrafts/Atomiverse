# Competing clocks in discrete-state kinetic Monte Carlo

Run from the repository root with the MC Python extension and matching molpy
installed. The first command regenerates the single analytic record using
only the Python standard library. The second prints one JSON line per case
and exits successfully only when all three have the expected results.

```sh
case_dir=regressions/mc/kmc-clock-proof
python3 "$case_dir/pin.py" > "$case_dir/pin.jsonl"
python3 "$case_dir/replay.py" "$case_dir/pin.jsonl"
```

## Input and observations

Start in state 0. In source order x = 0, 1, 2, 3, append edges to
(x+1), (x+2), (x+3) modulo 4 with rates (1, 0, 3) per ps. Local channel
i = 0, 1, 2 has global table index 3x+i. Each state offers the same
ordered rates, so local choices and waits are IID across events even
though the state changes.

Use independent seeds 17011, 29009, 43003 and 61001 with 25,000 events
each. For each seed keep a fresh one-atom Frame and one KMC driver with
StateTransitions and LinearKineticSolver. Only the latest event is visible,
so call `driver.run(frame, n_events=1)` repeatedly on the same pair.
The atom is a spectator. Rates stay constant between events. This case
covers a single rank and discrete labels without spatial displacements.

Require one event per call, the correct source index and destination,
zero selections of channel 1, a finite positive wait and a finite strictly
increasing clock equal to its previous value plus that wait. Require distinct
first waits across seeds. The replay reports counts, final state and elapsed
physical time per stream, then pooled counts and signed errors in standard
errors (SE).

## Analytic pin and acceptance

D. T. Gillespie, *Exact Stochastic Simulation of Coupled Chemical Reactions*,
J. Phys. Chem. **81** (1977), 2340–2361,
[doi:10.1021/j100540a008](https://doi.org/10.1021/j100540a008), direct method.

Independent exponential clocks all survive to t with probability
$S(t)=\prod_i e^{-k_i t}=e^{-Kt}$, where $K=\sum_i k_i=4$ per ps.
The joint density of first arrival via i at t is $k_i e^{-Kt}$.
Integration gives probabilities $k_i/K=(0.25,0,0.75)$ independent of
the wait. The mean and standard deviation of the wait are both 0.25 ps.

Pool N = 100,000 events. Each absolute error must be at most five SE.

- For each positive channel probability p use $\sqrt{p(1-p)/N}$.
  For mean time use $1/(K\sqrt N)$.
- Dividing the joint density by $k_i/K$ gives the conditional density
  $K e^{-Kt}$ for either positive channel. Compare each channel's mean
  wait to $1/K$ with SE $1/(K\sqrt{n_i})$ using its observed count
  $n_i>0$. This catches reuse of the same uniform draw for the channel
  and the wait, which can preserve both marginal distributions.
- At survival levels s = 0.9, 0.5, 0.1, 0.01 count waits strictly above
  $t_s=-\log(s)/K$ and divide by N. Use $\sqrt{s(1-s)/N}$.
  The thresholds in ps are 0.02634012891445657, 0.17328679513998632,
  0.5756462732485114 and 1.1512925464970227.
- Compare the observed wait at one-based rank $r=\lceil N(1-s)\rceil$
  to the same threshold. By memorylessness the successive spacings
  are independent exponentials with rates jK as the number j of remaining
  clocks decreases from N to N−r+1. Adding variances gives rank SE
  $\sqrt{\sum_{j=N-r+1}^N j^{-2}}/K$. The pin uses integer percentages
  to avoid floating-point rank rounding.

Repeat with unchanged reference and seeds. Normalized rates (0.25, 0, 0.75)
per ps must fail the pooled and conditional means, survival and quantile
checks while passing both branch checks. Equal positive rates (2, 0, 2) per ps must fail both
branch checks while passing all clock checks. Malformed traces abort the replay.

For every seed and rate vector, compare the final state, event ID, clock
and last wait exactly between one-event calls with `device="cpu"` and one
uninterrupted call with the default device. Require absent displacement
throughout the discrete trace. As a negative control, replace the first
observed ID with the disabled row from the same source and supply its
matching destination. The checker must reject it for the zero rate alone.

## CUDA replay

Run `python3 "$case_dir/replay.py" "$case_dir/pin.jsonl" cuda` with the
CUDA extension. Use the same gate, including the negative controls, with
two history calls split at event 13 and a separate uninterrupted scalar call.
Philox uses one block per event, indexed by lane and cumulative event count.
Compare distributions across generators and exact continuation within each.

The device scans positive rates by source once in O(edges) work. The last
prefix in each nonempty row is its total K. The first prefix strictly
greater than U K assigns an interval of length k_i to channel i, while
−log(V)/K has survival exp(−Kt) for an independent uniform V. Selection
takes O(log degree) per event. Empty rows terminate without a draw.
Lanes run independently with at most two chunks of 256 events outstanding.
