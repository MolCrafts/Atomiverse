# PCFF+ system 27589, CPU and CUDA single points

Input is `htpmd-clean/nemd/all-50ns/inputs/27589/initial.data`, SHA-256 `4e681c05ca8bb38a18dbb32e7a9eaded6abf000f0ee289ce8fc1b789a31900b4`. All 5,196 atoms and the original topology participate. The pair replay sets each bonded energy to zero. The label log `all-50ns/runs/27589/E0.03/log-1796129696.lammps` prints a 12-bit Coulomb table, α = 0.27389933 Å⁻¹, grid 20 × 20 × 20 and order 5.

## Reproduce the reference

LAMMPS 22 Jul 2025 Update 4, plain CLASS2 and PPPM styles, x86_64, one MPICH rank and one OpenMP thread. Atomiverse used double storage and work precision, one CPU thread, CLASS2 and KSPACE, and molpy `49a97c82`. Both engines used real units, a periodic cell and special LJ/Coulomb factors (0, 0, 1).

```sh
lmp_mpi -in pair.in -var data "$DATA" -var case full12 -var pair lj/class2/coul/long \
  -var cut 9.5 -var tail yes -var table 12 -var longrange 1
```

| Case | pair | cut (Å) | tail | table | longrange |
| --- | --- | ---: | --- | ---: | ---: |
| full12 | lj/class2/coul/long | 9.5 | yes | 12 | 1 |
| full0 | lj/class2/coul/long | 9.5 | yes | 0 | 1 |
| recip | lj/class2/coul/long | 0.1 | no | 0 | 1 |
| lj | lj/class2 | 9.5 | no | 0 | 0 |
| ljtail | lj/class2 | 9.5 | yes | 0 | 0 |

`pair.in` reads the original pair parameters and replaces the four bonded styles with `zero`. It emits ID-sorted Cartesian forces and extensive energy. Pressure is configurational only, converted to extensive virial with V / 68568.415. In the reciprocal replay, LAMMPS prints zero for both real-space terms.

The archived Atomiverse case is `pair_27589.single_point(pathlib.Path(data), ...)`. The full branch uses its defaults. The other three calls use `tail=False`, then also `zero_epsilon=True`, then also `cutoff=0.1`. Each call fixes the same mesh, order and α. Subtracting these replays gives the tail, bare LJ and screened Coulomb independently. Forces are matched by file tag for all 15,588 Cartesian components.

## LAMMPS thermodynamic output

Each line gives step, volume, evdwl (including tail), etail, ecoul, elong, pe and the six configurational pressure components in atm, ordered xx yy zz xy xz yz.

```text
full12  0  56316.78269316574 -1356.1972773360917 -372.41121757490453 16653.383798466453 -68329.877570946759 -53032.691049816392 -6645.4760642143337 -4540.295971159986 -7332.740822238693 -1284.2776413159092 1392.261130578182 -430.74013621115859
full0  0  56316.78269316574 -1356.1972773360917 -372.41121757490453 16653.380913719931 -68329.877570946759 -53032.693934562922 -6645.4780284621802 -4540.2976725563376 -7332.7426318778535 -1284.2778290673032 1392.2607372154048 -430.74034702064387
recip  0  56316.78269316574 0 0 0 -68329.877570946759 -68329.877570946759 -232.54033626541272 -229.14138108675999 -244.260920086917 3.8695896744497493 1.8171132506658176 -13.462018550875307
lj  0  56316.78269316574 -983.78605976118718 0 0 0 -983.78605976118718 15079.860296885514 16426.333306829009 15582.843780407464 -262.275496734017 515.55587841506747 -211.43628568677588
ljtail  0  56316.78269316574 -1356.1972773360917 -372.41121757490453 0 0 -1356.1972773360917 14182.475577729841 15528.948587673338 14685.459061251793 -262.275496734017 515.55587841506747 -211.43628568677588
```

## Error budget

Each gate uses an absolute floor plus a relative factor times the reference norm. Floors for energy, force and virial are 10⁻⁷ kcal/mol, 10⁻⁷ kcal/mol/Å and 10⁻⁶ kcal/mol. Relative factors are 10⁻⁹ for bare LJ and tail, 10⁻⁷ for PPPM, 3×10⁻⁵ for screened Coulomb and total with table 12, and 3×10⁻⁶ for their table-off diagnostic. Each force RMS uses the RMS of all components. Each virial gate uses the largest reference component magnitude for that term.

All 90 comparisons passed. Switching the LAMMPS table from 12 to 0 changed ecoul by −0.00288475 kcal/mol. Atomiverse evaluates analytic erfc and uses its physical unit-system Coulomb constant. The reciprocal-only energy difference is 0.000678930 kcal/mol and the maximum force difference is 7.02484×10⁻⁸ kcal/mol/Å.
The table-off real-space force residual (2.9×10⁻⁵ kcal/mol/Å, about 10⁻⁶ relative) comes from LAMMPS’s EWALD_P polynomial erfc at `src/CLASS2/pair_lj_class2_coul_long.cpp:135` (e8c4c278a8) versus Atomiverse’s fdlibm erfc.


## Table 12


| Observable | ATV | LAMMPS | Absolute error | Gate | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| bare LJ E | -983.786059761 | -983.786059761 | 2.47269e-10 | 1.08379e-06 | pass |
| bare LJ F max (worst tag 2774, z) | 35.2502886109 | 35.2502886109 | 1.0747e-13 | 1.3525e-07 | pass |
| bare LJ F RMS | 3.52342011638 | 3.52342011638 | 8.54451e-15 | 1.03523e-07 | pass |
| bare LJ Wxx | 12385.4287048 | 12385.4287048 | 8.0945e-10 | 1.44913e-05 | pass |
| bare LJ Wyy | 13491.3172965 | 13491.3172965 | 3.31056e-10 | 1.44913e-05 | pass |
| bare LJ Wzz | 12798.5403618 | 12798.5403618 | 4.09273e-10 | 1.44913e-05 | pass |
| bare LJ Wxy | -215.412769207 | -215.412769207 | 9.33369e-11 | 1.44913e-05 | pass |
| bare LJ Wxz | 423.437647945 | 423.437647945 | 5.07043e-11 | 1.44913e-05 | pass |
| bare LJ Wyz | -173.657380799 | -173.657380799 | 5.22959e-12 | 1.44913e-05 | pass |
| tail E | -372.411217575 | -372.411217575 | 1.25056e-12 | 4.72411e-07 | pass |
| tail F max (worst tag 1, x) | 0 | 0 | 0 | 1e-07 | pass |
| tail F RMS | 0 | 0 | 0 | 1e-07 | pass |
| tail Wxx | -737.042269693 | -737.042269693 | 9.09495e-13 | 1.73704e-06 | pass |
| tail Wyy | -737.042269693 | -737.042269693 | 2.27374e-12 | 1.73704e-06 | pass |
| tail Wzz | -737.042269693 | -737.042269693 | 2.72848e-12 | 1.73704e-06 | pass |
| tail Wxy | 0 | 0 | 0 | 1.73704e-06 | pass |
| tail Wxz | 0 | 0 | 0 | 1.73704e-06 | pass |
| tail Wyz | 0 | 0 | 0 | 1.73704e-06 | pass |
| real Coul E | 16653.4000615 | 16653.3837985 | 0.0162631 | 0.499602 | pass |
| real Coul F max (worst tag 1313, x) | 63.8164868067 | 63.8164821092 | 3.52156e-05 | 0.00191459 | pass |
| real Coul F RMS | 9.56736348608 | 9.56736229798 | 5.76112e-06 | 0.000287121 | pass |
| real Coul Wxx | -16915.4699534 | -16915.4749016 | 0.00494826 | 0.536504 | pass |
| real Coul Wyy | -16295.1188168 | -16295.1233344 | 0.00451764 | 0.536504 | pass |
| real Coul Wzz | -17883.4215093 | -17883.4261952 | 0.00468593 | 0.536504 | pass |
| real Coul Wxy | -842.571081616 | -842.571547398 | 0.000465782 | 0.536504 | pass |
| real Coul Wxz | 718.564988608 | 718.565321948 | 0.00033334 | 0.536504 | pass |
| real Coul Wyz | -169.062811236 | -169.062530035 | 0.000281201 | 0.536504 | pass |
| kspace E | -68329.8782499 | -68329.8775709 | 0.00067893 | 0.00683309 | pass |
| kspace F max (worst tag 3164, z) | 6.33873347586 | 6.33873340561 | 7.02484e-08 | 7.33873e-07 | pass |
| kspace F RMS | 0.822072636152 | 0.822072627042 | 9.11054e-09 | 1.82207e-07 | pass |
| kspace Wxx | -190.990614702 | -190.990612585 | 2.11664e-06 | 2.10617e-05 | pass |
| kspace Wyy | -188.198976273 | -188.198974188 | 2.0857e-06 | 2.10617e-05 | pass |
| kspace Wzz | -200.616994128 | -200.616991905 | 2.22332e-06 | 2.10617e-05 | pass |
| kspace Wxy | 3.17818113811 | 3.17818110288 | 3.52221e-08 | 2.10617e-05 | pass |
| kspace Wxz | 1.49243603197 | 1.49243601543 | 1.65399e-08 | 2.10617e-05 | pass |
| kspace Wyz | -11.0566589842 | -11.0566588617 | 1.22534e-07 | 2.10617e-05 | pass |
| total E | -53032.6754657 | -53032.6910498 | 0.0155841 | 1.59098 | pass |
| total F max (worst tag 1313, x) | 73.7500572286 | 73.7500380654 | 3.52157e-05 | 0.0022126 | pass |
| total F RMS | 10.3364895587 | 10.3364884155 | 5.75989e-06 | 0.000310195 | pass |
| total Wxx | -5458.07413299 | -5458.07907914 | 0.00494615 | 0.180677 | pass |
| total Wyy | -3729.04276621 | -3729.04728176 | 0.00451555 | 0.180677 | pass |
| total Wzz | -6022.54041131 | -6022.54509502 | 0.00468371 | 0.180677 | pass |
| total Wxy | -1054.80566969 | -1054.8061355 | 0.000465817 | 0.180677 | pass |
| total Wxz | 1143.49507258 | 1143.49540591 | 0.000333324 | 0.180677 | pass |
| total Wyz | -353.77685102 | -353.776569697 | 0.000281323 | 0.180677 | pass |

## Table off

| Observable | ATV | LAMMPS | Absolute error | Gate | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| bare LJ E | -983.786059761 | -983.786059761 | 2.47269e-10 | 1.08379e-06 | pass |
| bare LJ F max (worst tag 2774, z) | 35.2502886109 | 35.2502886109 | 1.0747e-13 | 1.3525e-07 | pass |
| bare LJ F RMS | 3.52342011638 | 3.52342011638 | 8.54451e-15 | 1.03523e-07 | pass |
| bare LJ Wxx | 12385.4287048 | 12385.4287048 | 8.0945e-10 | 1.44913e-05 | pass |
| bare LJ Wyy | 13491.3172965 | 13491.3172965 | 3.31056e-10 | 1.44913e-05 | pass |
| bare LJ Wzz | 12798.5403618 | 12798.5403618 | 4.09273e-10 | 1.44913e-05 | pass |
| bare LJ Wxy | -215.412769207 | -215.412769207 | 9.33369e-11 | 1.44913e-05 | pass |
| bare LJ Wxz | 423.437647945 | 423.437647945 | 5.07043e-11 | 1.44913e-05 | pass |
| bare LJ Wyz | -173.657380799 | -173.657380799 | 5.22959e-12 | 1.44913e-05 | pass |
| tail E | -372.411217575 | -372.411217575 | 1.25056e-12 | 4.72411e-07 | pass |
| tail F max (worst tag 1, x) | 0 | 0 | 0 | 1e-07 | pass |
| tail F RMS | 0 | 0 | 0 | 1e-07 | pass |
| tail Wxx | -737.042269693 | -737.042269693 | 9.09495e-13 | 1.73704e-06 | pass |
| tail Wyy | -737.042269693 | -737.042269693 | 2.27374e-12 | 1.73704e-06 | pass |
| tail Wzz | -737.042269693 | -737.042269693 | 2.72848e-12 | 1.73704e-06 | pass |
| tail Wxy | 0 | 0 | 0 | 1.73704e-06 | pass |
| tail Wxz | 0 | 0 | 0 | 1.73704e-06 | pass |
| tail Wyz | 0 | 0 | 0 | 1.73704e-06 | pass |
| real Coul E | 16653.4000615 | 16653.3809137 | 0.0191478 | 0.0499602 | pass |
| real Coul F max (worst tag 2726, y) | 63.8164868067 | 63.8164663686 | 2.89884e-05 | 0.000191549 | pass |
| real Coul F RMS | 9.56736348608 | 9.56736202049 | 6.27089e-06 | 2.88021e-05 | pass |
| real Coul Wxx | -16915.4699534 | -16915.4765149 | 0.00656154 | 0.0536513 | pass |
| real Coul Wyy | -16295.1188168 | -16295.1247318 | 0.00591503 | 0.0536513 | pass |
| real Coul Wzz | -17883.4215093 | -17883.4276815 | 0.00617223 | 0.0536513 | pass |
| real Coul Wxy | -842.571081616 | -842.571701602 | 0.000619986 | 0.0536513 | pass |
| real Coul Wxz | 718.564988608 | 718.564998871 | 1.02626e-05 | 0.0536513 | pass |
| real Coul Wyz | -169.062811236 | -169.062703178 | 0.000108058 | 0.0536513 | pass |
| kspace E | -68329.8782499 | -68329.8775709 | 0.00067893 | 0.00683309 | pass |
| kspace F max (worst tag 3164, z) | 6.33873347586 | 6.33873340561 | 7.02484e-08 | 7.33873e-07 | pass |
| kspace F RMS | 0.822072636152 | 0.822072627042 | 9.11054e-09 | 1.82207e-07 | pass |
| kspace Wxx | -190.990614702 | -190.990612585 | 2.11664e-06 | 2.10617e-05 | pass |
| kspace Wyy | -188.198976273 | -188.198974188 | 2.0857e-06 | 2.10617e-05 | pass |
| kspace Wzz | -200.616994128 | -200.616991905 | 2.22332e-06 | 2.10617e-05 | pass |
| kspace Wxy | 3.17818113811 | 3.17818110288 | 3.52221e-08 | 2.10617e-05 | pass |
| kspace Wxz | 1.49243603197 | 1.49243601543 | 1.65399e-08 | 2.10617e-05 | pass |
| kspace Wyz | -11.0566589842 | -11.0566588617 | 1.22534e-07 | 2.10617e-05 | pass |
| total E | -53032.6754657 | -53032.6939346 | 0.0184689 | 0.159098 | pass |
| total F max (worst tag 2726, y) | 73.7500572286 | 73.750045917 | 2.89648e-05 | 0.00022135 | pass |
| total F RMS | 10.3364895587 | 10.3364884424 | 6.26995e-06 | 3.11095e-05 | pass |
| total Wxx | -5458.07413299 | -5458.08069242 | 0.00655943 | 0.0180686 | pass |
| total Wyy | -3729.04276621 | -3729.04867916 | 0.00591294 | 0.0180686 | pass |
| total Wzz | -6022.54041131 | -6022.54658131 | 0.00617 | 0.0180686 | pass |
| total Wxy | -1054.80566969 | -1054.80628971 | 0.000620022 | 0.0180686 | pass |
| total Wxz | 1143.49507258 | 1143.49508283 | 1.0246e-05 | 0.0180686 | pass |
| total Wyz | -353.77685102 | -353.776742839 | 0.000108181 | 0.0180686 | pass |

The force error columns give norms of the componentwise differences. The engine columns give the corresponding norms of each force array.

## Bond and angle single points

Seven x86 CPU LAMMPS 22 Jul 2025 Update 4 replays isolate the bond, full angle, quartic angle, BondBond (bb), BondAngle (ba), quartic + bb and quartic + ba. All use the same source data, one rank and real units. Each angle keeps its original equilibrium angle and the active groups’ reference lengths. The 5,089 bonds and 8,061 ordered angles use source type IDs. All pair, reciprocal, dihedral and improper forces are zero.

```sh
case=ba  # bond, angle, quartic, bb, ba, quartic_bb, quartic_ba
python bond_angle_subset.py "$DATA" "$case" > "$case.inc"
lmp_mpi -in bond_angle.in -var data "$DATA" -var case "$case" -var subset "$case.inc"
```

The Atomiverse replay is `bond_angle_27589.single_point(pathlib.Path(data), case)`. It reads the molpy M1 pair, bond and angle coefficients, compiles all three styles, and registers the selected bonded evaluator for CPU MD run 0. The total potential equals its parent energy in every replay.

The [63 measured comparisons](bond-angle-comparison.md) cover energy, maximum and RMS force errors over all 15,588 tag-matched components and all six extensive virial components. The relative factor is 10⁻⁹ with the energy, force and virial floors listed above. Largest absolute errors were 2.73e-11 kcal/mol, 3e-12 kcal/mol/Å (bond, atom 2179, z), and 2.09e-11 kcal/mol in virial. All 63 gates also passed with four Atomiverse OpenMP threads.

LAMMPS output columns are step, volume, pe, ebond, eangle and the six configurational pressure components in atm.

```text
bond  0  56316.78269316574 2392.2774970580285 2392.2774970580285 0 851.95258577308698 333.16706943971775 4084.1369591982466 1216.7827388128132 -369.53847089470997 144.91275139361514
angle  0  56316.78269316574 6096.7707436073506 0 6096.7707436073506 3263.8520082550822 1300.9271211956475 2968.5908578331473 606.8503818363846 -643.18083426960618 65.214274626979943
quartic  0  56316.78269316574 5888.9702596558554 0 5888.9702596558554 994.63989024688601 -1119.9345840355516 125.29469378866165 590.77500485285248 -106.26538127262776 499.72550720271175
bb  0  56316.78269316574 -16.046820421435275 0 -16.046820421435275 1613.526134999885 1699.3637256744184 1660.0046768805857 -129.39316903856752 136.80704535137397 -36.321777893078654
ba  0  56316.78269316574 223.84730437296867 0 223.84730437296867 655.6859830082916 721.49797955677911 1183.2914871639005 145.46854602209811 -673.72249834834724 -398.18945468265537
quartic_bb  0  56316.78269316574 5872.9234392344242 0 5872.9234392344242 2608.1660252467727 579.42914163886599 1785.299370669248 461.38183581428348 30.541664078744972 463.40372930963599
quartic_ba  0  56316.78269316574 6112.81756402882 0 6112.81756402882 1650.3258732551833 -398.4366044787721 1308.5861809525613 736.24355087495326 -779.98787962097879 101.5360525200572
```

## Dihedral single points

System 27589 has 9,495 ordered torsions, 5,196 atoms and 100 zero BondBond13 amplitudes. Seven x86 LAMMPS `run 0` evaluations cover the full dihedral, primary torsion, and the five individual cross groups. The [four-atom pin](bb13-pin.data) adds unequal end stretches, signed phase offsets and a BondBond13 coefficient of −4.25 kcal/(mol Å²) with equilibrium lengths 1.12 and 1.86 Å. It runs twice, once with all amplitudes and once with BondBond13 alone. Both engines use real units and one MPI rank.

```sh
# Run in a scratch directory with CASE_DIR pointing to this regression directory.
term=mbt  # full, primary, mbt, ebt, at, aat, bb13
python "$CASE_DIR/dihedral_subset.py" "$term" > "$term.inc"
lmp_mpi -in "$CASE_DIR/dihedral.in" -var data "$DATA" -var case "$term" -var subset "$term.inc"
# For the four-atom pin, set DATA="$CASE_DIR/bb13-pin.data" and use full or bb13.
```

[Atomiverse input](dihedral_27589.py) uses `single_point(pathlib.Path(data), term)`. It reads M1 coefficients, zeros the other amplitudes by name, compiles by source type ID and runs only the CPU dihedral evaluator. The LAMMPS deck uses the source coefficients and independent positional `dihedral_coeff` overrides. Its thermo columns are step, volume, total energy, dihedral energy and six configurational pressure components. Multiplying pressure by volume and dividing by 68568.415 converts atm to extensive virial in kcal/mol for these boxes.

All [81 comparisons](dihedral-comparison.md) passed with both one and four Atomiverse OpenMP threads. Each case checks total against parent energy, compares Cartesian forces by file ID (15,588 components for 27589, 12 for the pin) and checks each virial component. The gates use the relative factor 10⁻⁹ and the bonded floors above. The isolated four-atom BondBond13 energy is −0.0221208439211 kcal/mol and the maximum force magnitude by component is 0.875397631141 kcal/mol/Å.

## Improper and complete single points

System 27589 has 3,677 ordered impropers (central atom second, as in LAMMPS). [full.in](full.in) runs four x86 LAMMPS `run 0` cases from the source coefficients: `improper` (Wilson + AngleAngle), `wilson` (AngleAngle amplitudes zeroed), `aa` (Wilson `K` zeroed), with all other styles set to `zero`, and `full`, every term at the label settings (12-bit Coulomb table, PPPM order 5, mesh 20³, α = 0.27389933 Å⁻¹, tail on).

```sh
lmp_mpi -in "$CASE_DIR/full.in" -var data "$DATA" -var case "$c"   # c = full, improper, wilson, aa
```

[Atomiverse input](full_27589.py) uses `single_point(pathlib.Path(data), case)`: it reads the M1 coefficients, zeros the same amplitudes by name, compiles all six evaluators and runs the requested ones through public CPU MD.

All [41 comparisons](improper-full-comparison.md) pass. The improper cases use the bonded gates (relative 10⁻⁹); energies agree to 5×10⁻¹³ kcal/mol and forces to 4×10⁻¹³ kcal/mol/Å. In the full case each bonded term keeps the 10⁻⁹ gate and agrees to 2×10⁻¹¹ kcal/mol. Pair, total, force and virial use the table-12 gate (relative 3×10⁻⁵). Total potential energy is −59501.7795 (Atomiverse) vs −59501.7951 kcal/mol (LAMMPS), worst force component 3.5×10⁻⁵ kcal/mol/Å (tag 1313 x), worst virial component 0.005 kcal/mol, all from the Coulomb table difference attributed in the pair section.

## CUDA pair

`cuda::PairLJClass2CoulLong` evaluates the same table, special weights and tail as the CPU style through the shared laws in `include/atomiverse/potentials/class2/`. [cuda_pair_27589.cpp](cuda_pair_27589.cpp) is an out-of-library driver built against a CUDA + CLASS2 library (double storage and work precision). It reads the frame written by [export_mrec.py](export_mrec.py), the `Pair Coeffs` of the data file and the `lj` / `ljtail` LAMMPS outputs of `pair.in` (`lmp_mpi -in pair.in ... -var case lj > lj.stdout`).

```sh
python export_mrec.py "$DATA" 27589.mrec
cuda_pair_27589 27589.mrec "$DATA" "$LAMMPS_DIR"
```

With charges set to zero, the CUDA and CPU styles each run against LAMMPS `lj/class2` 9.5 without and with the tail (relative gate 10⁻⁹). With charges, CUDA runs against the CPU style with Ewald at α = 0.27389933 Å⁻¹ and accuracy 10⁻⁸ on both (relative gate 10⁻⁷, the Ewald parity of `test_energy_terms`). All [15 comparisons](cuda-pair-comparison.md) pass on one GH200: CUDA agrees with LAMMPS to 5×10⁻¹² kcal/mol in energy, 2×10⁻¹² kcal/mol/Å in force and 4×10⁻¹¹ kcal/mol in virial. The charged CUDA and CPU runs agree to 6×10⁻¹⁰ kcal/mol.

## CUDA bonded terms

`cuda::BondClass2`, `AngleClass2`, `DihedralClass2` and `ImproperClass2` run one kernel template over `potentials::class2::Tuple<Row>`, the same legs and laws the CPU styles use. [cuda_bonded_27589.cpp](cuda_bonded_27589.cpp) reads the frame from [export_mrec.py](export_mrec.py), the compiled M1 rows from [export_class2_rows.py](export_class2_rows.py) and the `full` LAMMPS output of `full.in`.

```sh
python export_class2_rows.py "$DATA" rows.txt
cuda_bonded_27589 27589.mrec rows.txt full.stdout
```

Each style runs alone on CUDA and on the CPU with the same rows. All [16 comparisons](cuda-bonded-comparison.md) pass on one GH200 at the bonded gates (relative 10⁻⁹). CUDA agrees with the CPU to 1×10⁻¹¹ kcal/mol in energy, 2×10⁻¹² kcal/mol/Å in force (all 15,588 components, matched by tag) and 2×10⁻¹¹ kcal/mol in virial. Each CUDA term energy agrees with the LAMMPS label single point to 4×10⁻¹¹ kcal/mol. The CPU forces were already matched against LAMMPS term by term, so the CUDA forces inherit that check. LAMMPS warns about torsions with a projected cos φ beyond 1.05; the CPU style repeats that warning, and the CUDA style clamps without warning.

## Four-atom screened walk

This independent case needs no 27589 files. From the repository root, run
`python -B tools/lammps_oracle/pin_screened_walk.py` with LAMMPS 20250722
and compare stdout with [screened_walk.json](screened_walk.json).
The [deck](../../../tools/lammps_oracle/inputs/screened_walk/screened_walk.in)
and [chain](../../../tools/lammps_oracle/inputs/screened_walk/screened_walk.data)
use reduced LJ units, a periodic cube of side 16, ε = σ = 1, cutoff 7,
zero bond energy, no shift or tail and no Coulomb table. The ordinary
replay sets all weights to one. The scaled replay uses LJ weights
(0.25, 0.5, 0.75) and Coulomb weights (0.875, 0.625, 0.375) for bond
distances one through three.

| LAMMPS style | Ordinary pe | Scaled pe | Scaled − ordinary pe |
| --- | ---: | ---: | ---: |
| lj/class2/coul/long | -1.2908222035600074 | -0.3268692857393198 | 0.9639529178206876 |
| lj/cut/coul/long | -1.891101368160131 | -0.4784902695298476 | 1.4126110986302833 |

The JSON records extensive energies (evdwl, ecoul, elong, pe), xyz forces
in ascending tag order and configurational pressure times volume in
xx, yy, zz, xy, xz, yz order. Both differences have Δecoul =
1.3442298077374684e-6 and Δelong = 0. The small charges keep the
table-off polynomial error below the tolerance on the total observables.
Subtracting at fixed geometry cancels the reciprocal sum and the erfc
approximation, isolating the weighted LJ change and plain Coulomb correction.

LAMMPS stable_22Jul2025 reads both weights from each packed neighbor in
[PairLJClass2CoulLong::compute](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/CLASS2/pair_lj_class2_coul_long.cpp#L114-L116)
and [PairLJCutCoulLong::compute](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/KSPACE/pair_lj_cut_coul_long.cpp#L120-L122).
The CPU walk uses the published CSR entry to index a parallel tier byte.
It visits each listed pair once, scaling LJ by its weight and subtracting
(1 − w) qᵢqⱼ/r from screened Coulomb for Coulomb weight w.

Compile [screened_walk.cpp](screened_walk.cpp) against Atomiverse with
CLASS2 enabled as C++20 for CPU or CUDA C++20 with `SCREENED_CUDA` for
CUDA. Run without arguments. Each public `Evaluate::run` uses a covering
neighbor list and direct Ewald with α = 0.32. LAMMPS fixes kmax at 8
on each axis. Atomiverse uses exp(−64.5(π/(16α))²) so the spherical
cutoff includes exactly the nonzero integer modes with squared norm ≤ 64.
Compare the first value (pe), twelve force components and six virials
individually, both directly and after subtracting ordinary from scaled.
Relative tolerances are 1e-8 against LAMMPS and 1e-9 for CUDA against CPU
in double precision.
