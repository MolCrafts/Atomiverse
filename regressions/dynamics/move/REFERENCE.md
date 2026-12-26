# Prescribed linear motion with projected forces

External reference from LAMMPS 22 July 2025 (20250722, single rank).
Run `python tools/lammps_oracle/pin_move.py` with the LAMMPS Python module.
The input is `tools/lammps_oracle/inputs/move/in.linear`. All values use
reduced LJ units. Compare each nonzero FP64 component to LAMMPS at relative
error ≤ 1e-8 and between backends at ≤ 1e-9. Allow absolute error ≤ 1e-12
only for reference zeros. Projected forces must be exactly zero.

The public C++ MD client prints the potential energy, four force triples,
four position triples, four image triples, four velocity triples and the
configurational virial (xx, yy, zz, xy, xz, yz), in tag order. Compare
positions as x + 10 image on each axis. LAMMPS also prints the three
components of the total moving-group force before projection. These must
be nonzero and balance the sum of the two mobile forces. The virial is
the pressure tensor from `compute pressure NULL virial` times the volume
divided by the LAMMPS pressure conversion factor.

Compare `linear` at step 10 and `split` at setup and steps 1, 3, 6 and
10. Compare `reordered` against the same split records. The client
also checks that replacing a moving tag between segments is rejected.

## Algorithm

LAMMPS stable_22Jul2025, src/fix_move.cpp (FixMove constructor,
initial_integrate, final_integrate and per-atom copy/exchange callbacks)
and src/fix_setforce.cpp (setup, post_force and compute_vector).
LAMMPS integrates only mobile atoms with NVE. The client applies Verlet
to all atoms, then overwrites the selected drift at initial_integrate +200
and clears their forces at post_force +150, including setup. The final
half kick therefore leaves the prescribed velocity unchanged.

For step index s and initial completed count b the target is
r₀ + v (s − b + 1) dt. Store r₀ = x₀ + H image₀ by tag and subtract
H image from the target before ordinary boundary handling. Each crossing
is counted once. Full-frame storage costs O(selected atoms) and expected
work per phase is O(local atoms). The ordinary LJ neighbor traversal
and its energy and virial are unchanged.

## Wrapping and continuation

The [versioned records](lammps-20250722.jsonl) include the original
`linear` and `split` output below and two additional runs. Compile
`client.cpp` as C++ for the CPU replay or as CUDA for both replays.
Pass `cpu` or `cuda` to select the MD driver. The same borrowed FixMove
instance handles both phases throughout each run.

* Compare `linear`, `split` and reversed input (`reordered`) by unwrapped
  position. CPU Verlet leaves wrapping to neighbor rebuilds. CUDA Verlet
  wraps every drift. For example, at step 3 the pairs (10.005, 0) and
  (0.005, 1) both mean x = 10.005 in the length-10 box.
* Compare `permuted` against `rebuild` from `in.linear` with
  `neigh_modify every 1 delay 0 check no` after setup. Compare `cross`
  against `in.cross`. At steps 0, 1, 3, 6 and 10 check the wrapped
  coordinates too and require all twelve integer images to match exactly.
  CPU sorts each rebuild. The CUDA skin is shorter than one prescribed
  drift, so tile slots rebuild while physical Frame rows remain stable.
* In `cross`, tag 1 initially has vy = −800. Its tentative Verlet drift
  crosses the lower y face, but the prescribed trajectory crosses only
  the upper x face. Tag 2 crosses the lower y face and retains its
  initial z image of −1. The setup projection must preserve velocities.

The CUDA implementation starts from the same unwrapped origins. It
discards the tentative Verlet images and wraps the absolute target with
the current cell, which gives x + H image = r₀ + v (s − b + 1) dt.
A device step counter advances the trajectory during graph replay.
For N rows and M moving atoms, sorting origins once costs O(M log M)
after an O(N) scan. A row index and sorted origins use O(N + M) space.
An unchanged row takes one lookup. A changed tag takes O(log M) comparisons.
Force projection clears the entire fixed-point value independently of
the interaction energy and virial.

## FP64 replay

All 21 tag-ordered states per driver met the component tolerances above.
Maximum relative errors against LAMMPS 20250722 were 2.24e-14 or less
for CPU and 3.38e-14 or less for CUDA. The maximum between drivers was
below 8.39e-15. Both matched all images at the common wrapping cadence.
The checks rejected a one-step offset, exchanged moving coordinates,
missing force projection and an incorrect image counter.

## Printed oracle

```jsonl
{"linear/10": [-1.870365550914857, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.4064905292878185, -0.7241024623097349, 1.0232620674293282, -0.8399845726163466, 1.6669612787884192, -0.9073923192062013, 10.019, 2.99, 4.005, 2.22, 3.99, 4.505, 1.0999450626609093, 3.3008604290512604, 4.20131549669833, 1.7018026077586041, 2.3003855126777495, 4.801245733339573, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0.4, -0.2, 0.1, 0.4, -0.2, 0.1, 0.020035926330145552, 0.004766581731032627, 0.04297979830121099, 0.02208598155198577, 0.0354411230175536, 0.0098186738176427, -3.029727139686204, -2.47916036673648, -0.6770934423519875, -0.4085635167632956, -1.1052438934370274, 0.6329058128446966, -0.5665059566714719, -0.9428588164786844, -0.11586974822312698]}
{"split/0": [-1.870337618349284, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.012786741099986, -0.7856784085255006, 0.9597798531507244, -0.8367439268298484, 1.6632951929588027, -0.9054968389097111, 9.999, 3.0, 4.0, 2.2, 4.0, 4.5, 1.1, 3.3, 4.2, 1.7, 2.3, 4.8, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0.01, 0.02, -0.03, 0.04, -0.06, -0.02, -0.02, 0.03, 0.01, 0.05, -0.02, 0.04, -3.506641763076075, -2.5485074342642355, -0.6937064549165155, -0.5636093104382187, -1.1934208340184356, 0.59925183434423, -0.1760428142701378, -0.877616784433302, -0.054283014241013394]}
{"split/1": [-1.8701305857704487, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.047337654219896, -0.7807014196452366, 0.9649573506990674, -0.8365561587106383, 1.6626398455462494, -0.9051443188781199, 10.001000000000001, 2.999, 4.0005, 2.202, 3.999, 4.5005, 1.0999084398895091, 3.300143452679929, 4.200057998165443, 1.700243027133943, 2.2999138607932745, 4.8001924541930086, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0.4, -0.2, 0.1, 0.4, -0.2, 0.1, -0.01656645934113353, 0.02738936695304877, 0.013207895339749653, 0.04721116652409919, -0.014456774935824913, 0.036982264737020286, -3.462659879437437, -2.541171000663727, -0.6919865315899079, -0.5500606543874532, -1.1851252154119527, 0.6019356214919205, -0.21078149550925795, -0.8819384259010127, -0.05981303182094744]}
{"split/3": [-1.8698514452388642, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.119806447837395, -0.7699333642521505, 0.9761012404246457, -0.8365177380158051, 1.661996288105526, -0.904793043913128, 0.005000000000000782, 2.997, 4.0015, 2.206, 3.997, 4.5015, 1.0997782811877228, 3.300391410451089, 4.200222333037571, 1.7006872548551728, 2.2998247071430433, 4.800532109280328, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0.4, -0.2, 0.1, 0.4, -0.2, 0.1, -0.009344499693435482, 0.022220134037877558, 0.019677652235336025, 0.04163444175634025, -0.0033750277061357285, 0.030949338185173793, -3.371965919423356, -2.5267422396489363, -0.6885749800026084, -0.5216011572508881, -1.1681441397292693, 0.6077612845593909, -0.28328870982158993, -0.8920629238533752, -0.07130819651151776]}
{"split/6": [-1.8697769291270294, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2366525120045184, -0.7517873692482441, 0.9947815616895168, -0.8373135959161256, 1.6627313762146465, -0.9051685002225411, 0.011000000000001009, 2.994, 4.003, 2.212, 3.994, 4.503, 1.0997246427013554, 3.300667357626373, 4.2005911075043, 1.7012490206872233, 2.2998987363367442, 4.8009284876068685, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0.4, -0.2, 0.1, 0.4, -0.2, 0.1, 0.0024307307079848126, 0.014609788531426896, 0.029530329850761095, 0.03326604816216251, 0.013247083574026059, 0.021900340897076973, -3.2295979098516634, -2.50575660487581, -0.6835514439597032, -0.47560927954351273, -1.141780163151957, 0.6176422286777161, -0.39933891608839267, -0.9109440069664023, -0.0896130614669757]}
{"split/10": [-1.870365550914857, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.4064905292878183, -0.724102462309735, 1.0232620674293285, -0.8399845726163468, 1.6669612787884194, -0.9073923192062016, 0.019000000000000128, 2.99, 4.005, 2.22, 3.99, 4.505, 1.0999450626609093, 3.3008604290512604, 4.20131549669833, 1.7018026077586041, 2.3003855126777495, 4.801245733339573, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0.4, -0.2, 0.1, 0.4, -0.2, 0.1, 0.020035926330145608, 0.0047665817310326404, 0.04297979830121099, 0.022085981551985785, 0.035441123017553616, 0.0098186738176427, -3.029727139686205, -2.479160366736481, -0.6770934423519883, -0.40856351676329616, -1.1052438934370272, 0.6329058128446969, -0.5665059566714716, -0.9428588164786845, -0.11586974822312687]}
```
