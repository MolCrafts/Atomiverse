# Independent three-parent virtual sites

## External reference

Run the following from the source root with OpenMM 8.6.1 and NumPy.

```sh
python tools/openmm_oracle/pin_virtual_sites.py tools/openmm_oracle/inputs/virtual_sites.json
```

The deck gives two whole molecules in Å. Each has three parents, one
anchor, a weighted site and two out-of-plane sites. All four physical
particles have mass 12 Da. Periodic harmonic bonds use
$E=K(r-r_0)^2$. OpenMM takes twice the spring coefficient in kJ/mol/nm²
and ten times the cross coefficient in nm⁻¹. One eV per particle is
96.48533212331002 kJ/mol.

For the CUDA replay compile the same file as CUDA C++20. Each thread
processes one independent site. For n = u × v, the cross term transforms
under a deformation A as det(A) times the inverse transpose of A acting
on n. Its extra force moment is c[(n·F)I − F⊗n − n⊗F]. Blocks reduce
these six components before adding them to the system virial. Both
kernels cost O(sites), with atomic deposits on shared parents. CUDA wraps
sites each drift with image flags relative to parent zero.

Compile `replay.cpp` as a C++20 client linked to `atomiverse`. Save its
JSON lines as `snapshots.jsonl` and pass that path as a second argument
after the deck to repeat the reference at each moving configuration.
Zero-step positions always come from the independent deck. At subsequent
steps only physical positions enter OpenMM. The order for each box is
0, 1, 4 (continued), 4 (uninterrupted with reversed input row order).
The driver uses metal units, a 0.0005 ps step and a spatial sort on
every rebuild. Two separate zero-step checks compare the shifted LJ
energy of a displaced site and anchor to the closed form
$4[(2/r)^{12}-(2/r)^6]$ minus its value at 4 Å, using the pinned
weighted and negative-cross site positions below.

OpenMM 8.6.1
[ReferenceVirtualSites.cpp](https://github.com/openmm/openmm/blob/8.6.1/platforms/reference/src/SimTKReference/ReferenceVirtualSites.cpp)
constructs a dependency order, places sites in `computePositions` and
propagates forces in reverse in `distributeForces`.
[ReferenceKernels.cpp](https://github.com/openmm/openmm/blob/8.6.1/platforms/reference/src/ReferenceKernels.cpp)
invokes distribution in `ReferenceCalcForcesAndEnergyKernel::finishComputation`.
The deck uses independent sites only. Rejecting site parents removes any
ordering dependence. Stable tags resolve rows after a sort. With minimum
image displacements $u,v$ from parent zero, use $s=r_0+au+bv+c(u×v)$.
Weighted3 sets $a=b=α/2$ and $c=0$. The site inherits the parent image
at setup. Once binned, its stored coordinate includes the lattice shift
$H(I_0-I_s)$ to preserve the neighbor image.

For site force $F$, virtual work $F·δs$ gives parent increments
$g_1=aF+c(v×F)$, $g_2=bF+c(F×u)$ and $g_0=F-g_1-g_2$.
Replacing the site's force moment by its parents' adds
$u⊗g_1+v⊗g_2-(s-r_0)⊗F$. The linear terms cancel, so only the
out-of-plane term costs any virial arithmetic. Both passes take linear
time in site count with expected constant-time tag lookups.

Compare FP64 positions in a common molecular image, energy, every
physical force component and the six virials to relative tolerance
1e-9. OpenMM retains site forces. Exclude those rows from its total
force, torque and moment, and check cleared site forces separately.
Use absolute tolerance 1e-12 for analytical zeros in the printed units.
Check continued versus uninterrupted coordinates and velocities with
the same tolerances. OpenMM supplies no site virial. Its physical force
moment uses whole coordinates in xx, yy, zz, xy, xz, yz order. For each
component ij, change coordinate j by ±1e-5 times coordinate i, recompute
sites and check the negative central energy derivative within 1e-7 eV
for truncation and cancellation. The compact clusters keep the same
periodic bond images under strain.

## Public driver comparison

All eight FP64 snapshots passed the bounds above. Across both cells, the
maximum CUDA differences from OpenMM Reference 8.6.1 were 5.87e-14 eV in
energy, 2.76e-14 eV/Å in physical force and 1.27e-13 eV in virial (upper
bounds rounded up). Against CPU the corresponding bounds were 9.06e-14 eV,
2.94e-14 eV/Å and 1.50e-13 eV. The two LJ initialization checks passed.

## Printed zero-step records

```jsonl
{"case": "orthogonal", "step": 0, "openmm": "8.6.1", "platform": "Reference", "tags": [61, 8, 92, 17, 44, 73, 31, 107, 115, 169, 143, 188, 109, 121], "xyz_A": [[19.8, 4.0, 5.0], [20.8, 4.3, 5.2], [19.6, 5.1, 4.7], [21.200000000000003, 5.4, 6.800000000000001], [19.96, 4.28, 4.98], [19.803400000000003, 4.534599999999999, 5.479599999999999], [20.088600000000003, 4.295400000000001, 4.412400000000001], [19.5, 10.0, 6.000000000000001], [20.4, 9.8, 6.400000000000001], [19.7, 11.2, 6.1], [20.9, 9.3, 7.9], [19.720000000000006, 10.2, 6.100000000000001], [19.523000000000003, 10.3374, 6.6312], [19.983, 10.346599999999999, 5.600800000000001]], "force_eV_A": [[4.139888319914404, 3.96827936464685, 3.191649266705755], [-0.936001444032771, 0.5258913218086163, 1.878343885025699], [1.2688626273651642, -0.3869042447346003, 2.12447603466376], [-4.472749503246797, -4.107266441720864, -7.194469186395214], [1.2926221952498214, 1.1675297247417749, 1.8972358027053844], [0.6056400982844258, 0.37528350354814816, 0.5725957223075746], [1.6399681569682072, 1.629934160686598, 3.523113164996669], [4.028162222902369, -1.0968319366591197, 3.8940907500451747], [-0.8930947669646755, -0.3701417859726646, 1.6214666302286875], [0.7856101585732654, -1.787658224607853, 1.2212533277681616], [-3.9206776145109576, 3.2546319472396377, -6.736810708042023], [1.1493855081027955, -0.8766499638072197, 1.7532999276144414], [0.6259631488128559, -0.47158618052175577, 0.5767770829439026], [1.3000027617949852, -1.4837327050105016, 3.259505288897527]], "energy_eV": 11.828560041136086, "total_eV_A": [8.881784197001252e-16, 2.220446049250313e-15, 8.881784197001252e-16], "torque_eV": [0.0, 1.4210854715202004e-14, 0.0], "virial_eV": [-13.587235192920208, -10.36740416647731, -25.240946929316923, -1.281075373815123, -16.346772541359723, -1.3148518944099827], "strain_plus_minus_eV": [[11.828695914281099, 11.828424169577238], [11.82866371572598, 11.828456367642648], [11.828812452558651, 11.828307633620067], [11.828572852557702, 11.828547231050223], [11.828723509859392, 11.828396574408558], [11.82857319033882, 11.828546893300944]]}
{"case": "tilted", "step": 0, "openmm": "8.6.1", "platform": "Reference", "tags": [61, 8, 92, 17, 44, 73, 31, 107, 115, 169, 143, 188, 109, 121], "xyz_A": [[19.8, 4.0, 5.0], [20.8, 4.3, 5.2], [19.6, 5.1, 4.7], [21.200000000000003, 5.4, 6.800000000000001], [19.96, 4.28, 4.98], [19.803400000000003, 4.534599999999999, 5.479599999999999], [20.088600000000003, 4.295400000000001, 4.412400000000001], [19.5, 10.0, 6.000000000000001], [20.4, 9.8, 6.400000000000001], [19.7, 11.2, 6.1], [20.9, 9.3, 7.9], [19.720000000000006, 10.2, 6.100000000000001], [19.523000000000003, 10.3374, 6.6312], [19.983, 10.346599999999999, 5.600800000000001]], "force_eV_A": [[4.139888319914404, 3.96827936464685, 3.191649266705755], [-0.936001444032771, 0.5258913218086163, 1.878343885025699], [1.2688626273651642, -0.3869042447346003, 2.12447603466376], [-4.472749503246797, -4.107266441720864, -7.194469186395214], [1.2926221952498214, 1.1675297247417749, 1.8972358027053844], [0.6056400982844258, 0.37528350354814816, 0.5725957223075746], [1.6399681569682072, 1.629934160686598, 3.523113164996669], [4.028162222902369, -1.0968319366591197, 3.8940907500451747], [-0.8930947669646755, -0.3701417859726646, 1.6214666302286875], [0.7856101585732654, -1.787658224607853, 1.2212533277681616], [-3.9206776145109576, 3.2546319472396377, -6.736810708042023], [1.1493855081027955, -0.8766499638072197, 1.7532999276144414], [0.6259631488128559, -0.47158618052175577, 0.5767770829439026], [1.3000027617949852, -1.4837327050105016, 3.259505288897527]], "energy_eV": 11.828560041136086, "total_eV_A": [8.881784197001252e-16, 2.220446049250313e-15, 8.881784197001252e-16], "torque_eV": [0.0, 1.4210854715202004e-14, 0.0], "virial_eV": [-13.587235192920208, -10.36740416647731, -25.240946929316923, -1.281075373815123, -16.346772541359723, -1.3148518944099827], "strain_plus_minus_eV": [[11.828695914281099, 11.828424169577238], [11.82866371572598, 11.828456367642648], [11.828812452558651, 11.828307633620067], [11.828572852557702, 11.828547231050223], [11.828723509859392, 11.828396574408558], [11.82857319033882, 11.828546893300944]]}
```
